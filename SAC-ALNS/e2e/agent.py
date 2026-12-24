"""
End-to-end DSAC agent: a shared GAT encoder trained by the critic loss (Q1 + Q2); the actor and the entropy
loss use z.detach(); a target encoder (Polyak, same tau) for the Q target. The encoder always stays in eval mode
(no dropout) like FrozenGraphEncoder, so its output is identical when exported and evaluated with sacd.evaluate.

Network input (as in frozen_gat, sacd/model.py): [z_norm(z) || phi], the z block through LayerNorm × z_scale.
"""
import copy
import json
import os

import numpy as np
import torch
from torch.optim import Adam

from GAT.dataset import collate_graphs
from sacd.agent.base import BaseAgent
from sacd.agent.sacd import SacdAgent, REWARD_ID
from sacd.model import CateoricalPolicy, TwinnedQNetwork
from sacd.state import phi_names
from sacd.utils import disable_gradients, soft_update
from e2e.export import export_encoder


class E2EAgent(SacdAgent):

    def __init__(self, env, test_env, log_dir, encoder, z_norm, base_ckpt, base_artifact_id,
                 num_steps=100000, batch_size=128, lr=0.0003, memory_size=100000, gamma=0.99,
                 multi_step=1, target_entropy_ratio=0.3, start_steps=2000, update_interval=1,
                 target_update_interval=1, tau=0.005, use_per=False, dueling_net=False,
                 hidden_dim=256, num_eval_episodes=None, log_interval=10, eval_interval=5000,
                 cuda=False, seed=0, eval_modes=("argmax", "stochastic"),
                 encoder_lr=1e-4, z_scale=0.11, max_edges_per_chunk=250000):
        assert tau > 0, "e2e needs soft target updates (tau > 0)"
        BaseAgent.__init__(
            self, env, test_env, log_dir, num_steps, batch_size, memory_size, gamma,
            multi_step, target_entropy_ratio, start_steps, update_interval,
            target_update_interval, tau, use_per, num_eval_episodes,
            log_interval, eval_interval, cuda, seed, f'e2e_gat:{base_artifact_id}', eval_modes)
        self.mode = 'e2e_gat'
        self.store = env.state_builder.store
        self.base_ckpt = base_ckpt
        self.base_artifact_id = base_artifact_id
        self.phi_dim = env.obs_dim - 1
        num_actions = env.num_actions

        self.encoder = encoder.to(self.device).eval()
        self.encoder.requires_grad_(True)
        self.target_encoder = copy.deepcopy(self.encoder).eval()
        disable_gradients(self.target_encoder)
        self.z_dim = self.encoder.embedding_dim
        self.z_mean = torch.as_tensor(np.asarray(z_norm["mean"], np.float32), device=self.device)
        self.z_std = torch.as_tensor(np.maximum(np.asarray(z_norm["std"], np.float32), 1e-6), device=self.device)
        self.z_scale = float(z_scale)
        self.max_edges = int(max_edges_per_chunk)   # GPU memory limit: edges per encoder pass
        self._n_edges = {}

        feat_dim = self.z_dim + self.phi_dim
        zkw = dict(z_dim=self.z_dim, z_scale=self.z_scale)
        self.policy = CateoricalPolicy(feat_dim, num_actions, hidden_dim, **zkw).to(self.device)
        self.online_critic = TwinnedQNetwork(feat_dim, num_actions, hidden_dim, dueling_net, **zkw).to(self.device)
        self.target_critic = TwinnedQNetwork(feat_dim, num_actions, hidden_dim, dueling_net, **zkw).to(self.device).eval()
        self.target_critic.load_state_dict(self.online_critic.state_dict())
        disable_gradients(self.target_critic)

        self.policy_optim = Adam(self.policy.parameters(), lr=lr)
        self.q1_optim = Adam(self.online_critic.Q1.parameters(), lr=lr)
        self.q2_optim = Adam(self.online_critic.Q2.parameters(), lr=lr)
        self.encoder_optim = Adam(self.encoder.parameters(), lr=encoder_lr)

        self.target_entropy_ratio = target_entropy_ratio
        self.target_entropy = -np.log(1.0 / num_actions) * target_entropy_ratio
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha = self.log_alpha.exp()
        self.alpha_optim = Adam([self.log_alpha], lr=lr)
        self._act_cache = {}

        self.config = dict(
            mode=self.mode, obs_dim=feat_dim, num_actions=num_actions, hidden_dim=hidden_dim,
            dueling_net=dueling_net, gamma=gamma, multi_step=multi_step, tau=tau, lr=lr,
            encoder_lr=encoder_lr, batch_size=batch_size, update_interval=update_interval, seed=seed,
            encoder_artifact_id=None, base_encoder_artifact_id=base_artifact_id, base_gat_checkpoint=base_ckpt,
            action_registry=self.env.registry.to_dict(), registry_id=self.env.registry.registry_id(),
            objective_id=self.env.objective_cfg.get("id"), horizon=self.env.M,
            target_entropy_ratio=target_entropy_ratio, target_entropy=float(self.target_entropy),
            reward_id=REWARD_ID, reward=self.env.reward_cfg, phi_names=phi_names(self.env.registry),
            z_mode='raw', z_dim=self.z_dim, z_scale=self.z_scale)

    # ------------------------------------------------------------ features
    def _embed(self, encoder, refs):
        """Normalised z for a list of refs (the encoder runs once per ref)."""
        uniq, inv = np.unique(np.asarray(refs, dtype=np.int64), return_inverse=True)
        b = collate_graphs([self.store.graph(int(r)) for r in uniq])
        d = self.device
        z = encoder(b["x"].to(d), b["edge_index"].to(d), b["edge_attr"].to(d), b["batch"].to(d), b["depot"].to(d))
        z = (z - self.z_mean) / self.z_std
        return z[torch.as_tensor(inv, device=d)]

    def featurize(self, states, encoder=None):
        enc = self.encoder if encoder is None else encoder
        refs = states[:, self.phi_dim].round().long().cpu().numpy()
        return torch.cat([self._embed(enc, refs), states[:, :self.phi_dim]], dim=1)

    def _edges(self, ref):
        n = self._n_edges.get(ref)
        if n is None:
            n = self._n_edges[ref] = int(self.store.graph(ref)["edge_index"].shape[1])
        return n

    def _chunks(self, states):
        """Split the batch rows into groups so the total edge count (distinct graphs) per group is <= max_edges.
        The encoder keeps several [edges, heads*hidden] tensors for backward: 128 large graphs ~1 million edges exceed 24 GB of GPU memory."""
        refs = states[:, self.phi_dim].round().long().cpu().numpy()
        order = np.argsort(refs, kind="stable")
        chunks, cur, edges, last = [], [], 0, None
        for i in order:
            r = int(refs[i])
            add = 0 if r == last else self._edges(r)
            if cur and r != last and edges + add > self.max_edges:
                chunks.append(np.array(cur)); cur, edges = [], 0
            cur.append(i); edges += add; last = r
        if cur:
            chunks.append(np.array(cur))
        return [torch.as_tensor(c, device=self.device) for c in chunks]

    def featurize_nograd(self, states, encoder=None):
        out = torch.empty(len(states), self.z_dim + self.phi_dim, device=self.device)
        with torch.no_grad():
            for idx in self._chunks(states):
                out[idx] = self.featurize(states[idx], encoder)
        return out

    def _act_features(self, state):
        """Features of 1 state for action selection (no gradient); cached by (ref, learning_steps)."""
        ref = int(round(float(state[self.phi_dim])))
        key = (ref, self.learning_steps)
        z = self._act_cache.get(key)
        if z is None:
            with torch.no_grad():
                z = self._embed(self.encoder, [ref])
            self._act_cache = {key: z}
        phi = torch.as_tensor(state[None, :self.phi_dim], dtype=torch.float32, device=self.device)
        return torch.cat([z, phi], dim=1)

    def _to_tensors(self, state, mask):
        m = torch.as_tensor(mask[None], dtype=torch.bool, device=self.device)
        return self._act_features(state), m

    # ------------------------------------------------------------ learning
    def learn(self):
        self.learning_steps += 1
        batch = self.memory.sample(self.batch_size)
        states, actions, rewards, next_states, terminated, discounts, masks, next_masks = batch

        with torch.no_grad():
            next_online = self.featurize_nograd(next_states)
            next_target = self.featurize_nograd(next_states, self.target_encoder)
            _, next_probs, next_logp = self.policy.sample(next_online, next_masks)
            nq1, nq2 = self.target_critic(next_target)
            next_v = (next_probs * (torch.min(nq1, nq2) - self.alpha * next_logp)).sum(dim=1, keepdim=True)
            target_q = rewards + (1.0 - terminated) * discounts * next_v

        # Critic loss = mean over the whole batch, computed per group (edge limit) with accumulated gradients:
        # sum_groups sum_rows (.)^2 / B == batch mean, so the gradient equals a single pass (up to rounding).
        for opt in (self.q1_optim, self.q2_optim, self.encoder_optim):
            opt.zero_grad()
        B = len(states)
        feats = torch.empty(B, self.z_dim + self.phi_dim, device=self.device)
        q1 = torch.empty(B, 1, device=self.device)
        q1_loss = q2_loss = 0.0
        for idx in self._chunks(states):
            f = self.featurize(states[idx])                          # with gradient into the encoder
            c1, c2 = self.online_critic(f)
            a = actions[idx].long()
            c1, c2 = c1.gather(1, a), c2.gather(1, a)
            l1 = (c1 - target_q[idx]).pow(2).sum() / B
            l2 = (c2 - target_q[idx]).pow(2).sum() / B
            (l1 + l2).backward()                                     # Q1 and Q2 have separate parameters: like 2 separate steps
            feats[idx], q1[idx] = f.detach(), c1.detach()
            q1_loss, q2_loss = q1_loss + l1.detach(), q2_loss + l2.detach()
        self.q1_optim.step()
        self.q2_optim.step()
        self.encoder_optim.step()

        f = feats.detach()
        _, probs, logp = self.policy.sample(f, masks)
        with torch.no_grad():
            c1, c2 = self.online_critic(f)
            q = torch.min(c1, c2)
        entropies = -torch.sum(probs * logp, dim=1, keepdim=True)
        policy_loss = (-(q * probs).sum(dim=1, keepdim=True) - self.alpha * entropies).mean()
        self.policy_optim.zero_grad()
        policy_loss.backward()
        self.policy_optim.step()

        entropy_loss = self.calc_entropy_loss(entropies.detach(), 1.)
        self.alpha_optim.zero_grad()
        entropy_loss.backward()
        self.alpha_optim.step()
        self.alpha = self.log_alpha.exp()

        self.update_target()

        if self.learning_steps % self.log_interval == 0:
            w, s = self.writer, self.learning_steps
            w.add_scalar('loss/Q1', q1_loss.item(), s)
            w.add_scalar('loss/Q2', q2_loss.item(), s)
            w.add_scalar('loss/policy', policy_loss.item(), s)
            w.add_scalar('loss/alpha', entropy_loss.item(), s)
            w.add_scalar('stats/alpha', self.alpha.item(), s)
            w.add_scalar('stats/mean_Q1', q1.detach().mean().item(), s)
            w.add_scalar('stats/entropy', entropies.mean().item(), s)
            w.add_scalar('stats/entropy_ratio', entropies.mean().item() / np.log(self.env.num_actions), s)
            w.add_scalar('stats/graph_cache_hit', self.store.hits / max(1, self.store.hits + self.store.misses), s)

    def update_target(self):
        soft_update(self.target_critic, self.online_critic, self.tau)
        soft_update(self.target_encoder, self.encoder, self.tau)

    # ------------------------------------------------------------ save / load
    def save_models(self, save_dir):
        os.makedirs(save_dir, exist_ok=True)
        art = export_encoder(self.encoder, self.base_ckpt, os.path.join(save_dir, 'encoder'),
                             extra={"e2e_steps": int(self.steps)})
        self.config['encoder_artifact_id'] = art                     # sacd.evaluate checks it against encoder/
        super().save_models(save_dir)                                # policy, critic, optim, agent_config
        torch.save({'target_encoder': self.target_encoder.state_dict(),
                    'encoder_optim': self.encoder_optim.state_dict()},
                   os.path.join(save_dir, 'encoder_training_state.pth'))

    def load_models(self, save_dir):
        with open(os.path.join(save_dir, 'agent_config.json'), encoding='utf-8') as f:
            saved = json.load(f)
        for key in ['mode', 'obs_dim', 'num_actions', 'registry_id', 'base_encoder_artifact_id',
                    'objective_id', 'reward_id', 'phi_names', 'z_dim', 'z_scale']:
            if saved.get(key) != self.config[key]:
                raise ValueError(f"Checkpoint mismatch on '{key}': {saved.get(key)} != {self.config[key]}")
        self.encoder.load_state_dict(torch.load(os.path.join(save_dir, 'encoder', 'encoder_state_dict.pt'),
                                                map_location=self.device))
        st = torch.load(os.path.join(save_dir, 'encoder_training_state.pth'), map_location=self.device)
        self.target_encoder.load_state_dict(st['target_encoder'])
        self.encoder_optim.load_state_dict(st['encoder_optim'])
        self.policy.load(os.path.join(save_dir, 'policy.pth'))
        self.online_critic.load(os.path.join(save_dir, 'online_critic.pth'))
        self.target_critic.load(os.path.join(save_dir, 'target_critic.pth'))
        state = torch.load(os.path.join(save_dir, 'training_state.pth'), map_location='cpu')
        with torch.no_grad():
            self.log_alpha.copy_(state['log_alpha'].to(self.device))
        self.alpha = self.log_alpha.exp()
        for name in ('policy_optim', 'q1_optim', 'q2_optim', 'alpha_optim'):
            getattr(self, name).load_state_dict(state[name])
        self._act_cache = {}
        return dict(saved, steps=state['steps'], learning_steps=state['learning_steps'],
                    episodes=state['episodes'])

    def save_checkpoint(self):
        super().save_checkpoint()                                    # model/final + replay.npz
        final = os.path.join(self.model_dir, 'final')
        tmp = os.path.join(final, 'graph_store_tmp.pkl')
        self.store.save(tmp)
        os.replace(tmp, os.path.join(final, 'graph_store.pkl'))

    def resume(self, run_dir):
        self.store.load(os.path.join(run_dir, 'model', 'final', 'graph_store.pkl'))
        super().resume(run_dir)
