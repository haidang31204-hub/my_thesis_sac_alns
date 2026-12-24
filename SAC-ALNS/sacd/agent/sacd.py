import json
import os
import numpy as np
import torch
from torch.optim import Adam

from .base import BaseAgent
from sacd.model import TwinnedQNetwork, CateoricalPolicy
from sacd.utils import disable_gradients, soft_update
from sacd.env import REWARD_ID
from sacd.state import phi_names


class SacdAgent(BaseAgent):
    """
    SAC-Discrete that selects a joint action (destroy, repair, degree) for ALNS.

    frozen_encoder:
        None             -> standalone mode, state = phi (sacd/state.phi_names, 30 dims)
        FrozenGraphEncoder -> frozen_gat mode, state = [z || phi] (128 + 30 dims).
                            The encoder runs inside the env and is NOT part of any optimiser.
    """

    def __init__(self, env, test_env, log_dir, num_steps=100000, batch_size=128,
                 lr=0.0003, memory_size=100000, gamma=0.99, multi_step=1,
                 target_entropy_ratio=0.98, start_steps=2000,
                 update_interval=1, target_update_interval=1, tau=0.005,
                 use_per=False, dueling_net=False, hidden_dim=256,
                 num_eval_episodes=None, log_interval=10, eval_interval=5000,
                 cuda=False, seed=0, frozen_encoder=None,
                 eval_modes=("argmax", "stochastic"), z_mode="raw", z_scale=None):
        self.mode = 'standalone' if frozen_encoder is None else 'frozen_gat'
        self.encoder_artifact_id = None if frozen_encoder is None else frozen_encoder.artifact_id
        state_tag = self.mode if frozen_encoder is None \
            else f'frozen_gat:{self.encoder_artifact_id}'
        if z_mode != 'raw':                        # docs/gat.md section 7
            state_tag += f':{z_mode}'
        self.z_mode = z_mode
        self.z_dim = env.state_builder.z_dim
        self.z_scale = None if self.z_dim == 0 else float(z_scale)
        super().__init__(
            env, test_env, log_dir, num_steps, batch_size, memory_size, gamma,
            multi_step, target_entropy_ratio, start_steps, update_interval,
            target_update_interval, tau, use_per, num_eval_episodes,
            log_interval, eval_interval, cuda, seed, state_tag, eval_modes)

        obs_dim, num_actions = self.env.obs_dim, self.env.num_actions
        zkw = dict(z_dim=self.z_dim, z_scale=self.z_scale or 1.0)
        self.policy = CateoricalPolicy(obs_dim, num_actions, hidden_dim, **zkw).to(self.device)
        self.online_critic = TwinnedQNetwork(
            obs_dim, num_actions, hidden_dim, dueling_net, **zkw).to(self.device)
        self.target_critic = TwinnedQNetwork(
            obs_dim, num_actions, hidden_dim, dueling_net, **zkw).to(self.device).eval()

        self.target_critic.load_state_dict(self.online_critic.state_dict())
        disable_gradients(self.target_critic)

        self.policy_optim = Adam(self.policy.parameters(), lr=lr)
        self.q1_optim = Adam(self.online_critic.Q1.parameters(), lr=lr)
        self.q2_optim = Adam(self.online_critic.Q2.parameters(), lr=lr)

        # Target entropy = ratio * log|A| (log|A| = entropy of the uniform distribution over |A| actions).
        # The ratio has to be tuned (docs/dsac.md section 1): 0.98 (Christodoulou 2019) almost forces
        # a uniform policy over the 72 actions; {0.3, 0.5, 0.7, 0.98} tried via train.py --target_entropy_ratio.
        self.target_entropy_ratio = target_entropy_ratio
        self.target_entropy = -np.log(1.0 / num_actions) * target_entropy_ratio

        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha = self.log_alpha.exp()
        self.alpha_optim = Adam([self.log_alpha], lr=lr)

        if frozen_encoder is not None:
            from GAT.checkpoint import assert_encoder_excluded
            assert_encoder_excluded(
                frozen_encoder,
                [self.policy_optim, self.q1_optim, self.q2_optim, self.alpha_optim])

        self.config = dict(
            mode=self.mode, obs_dim=obs_dim, num_actions=num_actions,
            hidden_dim=hidden_dim, dueling_net=dueling_net, gamma=gamma,
            multi_step=multi_step, tau=tau, lr=lr, seed=seed,
            encoder_artifact_id=self.encoder_artifact_id,
            action_registry=self.env.registry.to_dict(),
            registry_id=self.env.registry.registry_id(),
            objective_id=self.env.objective_cfg.get("id"),
            horizon=self.env.M,
            target_entropy_ratio=target_entropy_ratio,
            target_entropy=float(self.target_entropy),
            reward_id=REWARD_ID,
            reward=self.env.reward_cfg,
            phi_names=phi_names(self.env.registry),
            z_mode=self.z_mode, z_dim=self.z_dim, z_scale=self.z_scale)

    # ------------------------------------------------------------ acting
    def _to_tensors(self, state, mask):
        s = torch.as_tensor(state[None], dtype=torch.float32, device=self.device)
        m = torch.as_tensor(mask[None], dtype=torch.bool, device=self.device)
        return s, m

    def explore(self, state, mask):
        s, m = self._to_tensors(state, mask)
        with torch.no_grad():
            action, _, _ = self.policy.sample(s, m)
        return action.item()

    def exploit(self, state, mask):
        s, m = self._to_tensors(state, mask)
        with torch.no_grad():
            action = self.policy.act(s, m)
        return action.item()

    def act_eval(self, state, mask, stochastic, generator=None):
        """argmax: the most probable action. stochastic: draw an action from π(a|s) with a
        dedicated generator (not torch's global RNG, so training is unaffected)."""
        s, m = self._to_tensors(state, mask)
        with torch.no_grad():
            if not stochastic:
                return self.policy.act(s, m).item()
            probs = torch.softmax(self.policy.logits(s, m), dim=1)
            # CPU generator (same random stream as a CPU run) -> sample on the CPU even when the network is on the GPU
            return torch.multinomial(probs.cpu(), 1, generator=generator).item()

    def update_target(self):
        if self.tau > 0:
            soft_update(self.target_critic, self.online_critic, self.tau)
        else:
            self.target_critic.load_state_dict(self.online_critic.state_dict())

    # ------------------------------------------------------------ losses
    def calc_current_q(self, states, actions):
        curr_q1, curr_q2 = self.online_critic(states)
        return curr_q1.gather(1, actions.long()), curr_q2.gather(1, actions.long())

    def calc_target_q(self, rewards, next_states, terminated, discounts, next_masks):
        with torch.no_grad():
            _, action_probs, log_action_probs = self.policy.sample(next_states, next_masks)
            next_q1, next_q2 = self.target_critic(next_states)
            next_q = (action_probs * (
                torch.min(next_q1, next_q2) - self.alpha * log_action_probs
            )).sum(dim=1, keepdim=True)
        assert rewards.shape == next_q.shape
        return rewards + (1.0 - terminated) * discounts * next_q

    def calc_critic_loss(self, batch, weights):
        states, actions, rewards, next_states, terminated, discounts, masks, next_masks = batch
        curr_q1, curr_q2 = self.calc_current_q(states, actions)
        target_q = self.calc_target_q(rewards, next_states, terminated, discounts, next_masks)

        errors = torch.abs(curr_q1.detach() - target_q)
        mean_q1 = curr_q1.detach().mean().item()
        mean_q2 = curr_q2.detach().mean().item()

        q1_loss = torch.mean((curr_q1 - target_q).pow(2) * weights)
        q2_loss = torch.mean((curr_q2 - target_q).pow(2) * weights)
        return q1_loss, q2_loss, errors, mean_q1, mean_q2

    def calc_policy_loss(self, batch, weights):
        states, _, _, _, _, _, masks, _ = batch
        _, action_probs, log_action_probs = self.policy.sample(states, masks)

        with torch.no_grad():
            q1, q2 = self.online_critic(states)
            q = torch.min(q1, q2)

        # Masked actions have prob = 0 and do not contribute to the entropy or the expected Q.
        entropies = -torch.sum(action_probs * log_action_probs, dim=1, keepdim=True)
        q = torch.sum(q * action_probs, dim=1, keepdim=True)

        policy_loss = (weights * (- q - self.alpha * entropies)).mean()
        return policy_loss, entropies.detach()

    def calc_entropy_loss(self, entropies, weights):
        assert not entropies.requires_grad
        return -torch.mean(self.log_alpha * (self.target_entropy - entropies) * weights)

    # ------------------------------------------------------------ save/load
    def save_models(self, save_dir):
        super().save_models(save_dir)
        self.policy.save(os.path.join(save_dir, 'policy.pth'))
        self.online_critic.save(os.path.join(save_dir, 'online_critic.pth'))
        self.target_critic.save(os.path.join(save_dir, 'target_critic.pth'))
        torch.save({
            'log_alpha': self.log_alpha.detach().cpu(),
            'policy_optim': self.policy_optim.state_dict(),
            'q1_optim': self.q1_optim.state_dict(),
            'q2_optim': self.q2_optim.state_dict(),
            'alpha_optim': self.alpha_optim.state_dict(),
            'steps': self.steps,
            'learning_steps': self.learning_steps,
            'episodes': self.episodes,
        }, os.path.join(save_dir, 'training_state.pth'))
        with open(os.path.join(save_dir, 'agent_config.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(self.config, steps=self.steps,
                           best_eval_improvement_pct={m: (None if v == -np.inf else round(v, 4))
                                                      for m, v in self.best_eval.items()}),
                      f, indent=2)

    def load_models(self, save_dir):
        with open(os.path.join(save_dir, 'agent_config.json'), encoding='utf-8') as f:
            saved = json.load(f)
        for key in ['mode', 'obs_dim', 'num_actions', 'registry_id', 'encoder_artifact_id',
                    'objective_id', 'reward_id', 'phi_names']:
            if saved.get(key) != self.config[key]:
                raise ValueError(f"Checkpoint mismatch on '{key}': "
                                 f"{saved.get(key)} != {self.config[key]}")
        if saved.get('z_mode', 'raw') != self.z_mode:        # older checkpoints without the key = raw
            raise ValueError(f"Checkpoint mismatch on 'z_mode': {saved.get('z_mode', 'raw')} != {self.z_mode}")
        self.policy.load(os.path.join(save_dir, 'policy.pth'))
        self.online_critic.load(os.path.join(save_dir, 'online_critic.pth'))
        self.target_critic.load(os.path.join(save_dir, 'target_critic.pth'))
        state = torch.load(os.path.join(save_dir, 'training_state.pth'), map_location='cpu')
        with torch.no_grad():
            self.log_alpha.copy_(state['log_alpha'].to(self.device))
        self.alpha = self.log_alpha.exp()
        self.policy_optim.load_state_dict(state['policy_optim'])
        self.q1_optim.load_state_dict(state['q1_optim'])
        self.q2_optim.load_state_dict(state['q2_optim'])
        self.alpha_optim.load_state_dict(state['alpha_optim'])
        return dict(saved, steps=state['steps'], learning_steps=state['learning_steps'],
                    episodes=state['episodes'])
