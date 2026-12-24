"""
DSAC training loop over ALNS episodes.

1 episode = M ALNS iterations on 1 instance (drawn at random from the train split).
Evaluation (docs/dsac.md section 10): run the policy on every validation instance with TWO action
selection modes, argmax and stochastic (sampling from π). The checkpoint metric is the mean improvement
over the stage-1 solution, (F0 − F_best) / F0, higher is better; each mode has its own
checkpoint, model/best_argmax and model/best_stochastic. Results are reported against
roulette and RAN run under the same conditions on the same instances (sacd/reference.py).
"""
from abc import ABC, abstractmethod
import csv
import os
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from sacd.memory import MultiStepMemory, PrioritizedMultiStepMemory
from sacd.utils import update_params, RunningMeanStats


class BaseAgent(ABC):

    def __init__(self, env, test_env, log_dir, num_steps=100000, batch_size=128,
                 memory_size=100000, gamma=0.99, multi_step=1,
                 target_entropy_ratio=0.98, start_steps=2000,
                 update_interval=1, target_update_interval=1, tau=0.005,
                 use_per=False, num_eval_episodes=None, log_interval=10,
                 eval_interval=5000, cuda=False, seed=0, state_tag=None,
                 eval_modes=("argmax", "stochastic")):
        super().__init__()
        self.env = env
        self.test_env = test_env

        torch.manual_seed(seed)
        np.random.seed(seed)
        self.env.seed(seed)
        self.test_env.seed(2**31 - 1 - seed)
        self.seed = seed

        self.device = torch.device(
            "cuda" if cuda and torch.cuda.is_available() else "cpu")

        obs_dim, num_actions = self.env.obs_dim, self.env.num_actions
        if use_per:
            beta_steps = (num_steps - start_steps) / update_interval
            self.memory = PrioritizedMultiStepMemory(
                memory_size, obs_dim, num_actions, self.device, gamma,
                multi_step, state_tag=state_tag, beta_steps=beta_steps)
        else:
            self.memory = MultiStepMemory(
                memory_size, obs_dim, num_actions, self.device, gamma,
                multi_step, state_tag=state_tag)

        self.log_dir = log_dir
        self.model_dir = os.path.join(log_dir, 'model')
        self.summary_dir = os.path.join(log_dir, 'summary')
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.summary_dir, exist_ok=True)

        self.writer = SummaryWriter(log_dir=self.summary_dir)
        self.train_return = RunningMeanStats(log_interval)
        self.episode_csv = os.path.join(log_dir, 'train_episodes.csv')
        self.eval_csv = os.path.join(log_dir, 'eval.csv')

        self.steps = 0
        self.learning_steps = 0
        self.episodes = 0
        self.eval_modes = list(eval_modes)
        assert self.eval_modes and set(self.eval_modes) <= {"argmax", "stochastic"}, eval_modes
        self.best_eval = {m: -np.inf for m in self.eval_modes}   # best % improvement per mode
        self.reference = None                                   # roulette / RAN references on val
        self.num_steps = num_steps
        self.batch_size = batch_size
        self.gamma = gamma
        self.start_steps = start_steps
        self.update_interval = update_interval
        self.target_update_interval = target_update_interval
        self.tau = tau
        self.use_per = use_per
        self.num_eval_episodes = num_eval_episodes or len(test_env.instance_ids)
        self.log_interval = log_interval
        self.eval_interval = eval_interval
        self.action_counts = np.zeros(num_actions, dtype=np.int64)

    def run(self):
        while self.steps < self.num_steps:
            self.train_episode()
        if self.steps % self.eval_interval != 0:          # avoid evaluating twice at the same step
            self.evaluate()
            self.save_checkpoint()

    # ------------------------------------------------------------ resume (docs/dsac.md 10.5)
    def save_checkpoint(self):
        """model/final = latest state for resuming: weights, optimisers, α, counters,
        best scores and the replay buffer (replay.npz). The buffer is written to a temporary file and then renamed,
        so a shutdown during the write does not leave a corrupt file."""
        final = os.path.join(self.model_dir, 'final')
        self.save_models(final)
        tmp = os.path.join(final, 'replay_tmp.npz')
        self.memory.save(tmp)
        os.replace(tmp, os.path.join(final, 'replay.npz'))

    def resume(self, run_dir):
        """Resume an interrupted run from <run_dir>/model/final (last save, every
        eval_interval steps): weights + optimisers + α, step / episode / learning-step counters,
        best score of each eval mode, replay buffer (if present); roulette / RAN references are read back from
        val_reference.csv. Log rows written after that save are truncated to avoid duplicates; tensorboard
        drops points after that step (purge_step)."""
        final = os.path.join(run_dir, 'model', 'final')
        info = self.load_models(final)
        self.steps = int(info['steps'])
        self.learning_steps = int(info['learning_steps'])
        self.episodes = int(info['episodes'])
        for m, v in (info.get('best_eval_improvement_pct') or {}).items():
            if m in self.best_eval and v is not None:
                self.best_eval[m] = float(v)
        replay = os.path.join(final, 'replay.npz')
        if os.path.exists(replay):
            self.memory.load(replay)
            print(f"Loaded replay buffer: {len(self.memory)} samples")
        else:
            print("No replay.npz (checkpoint saved before resume support existed): "
                  "the buffer starts empty and learning resumes once it holds batch_size samples")
        from sacd.reference import val_reference
        ref_path = os.path.join(self.log_dir, 'val_reference.csv')
        if os.path.exists(ref_path):
            self.reference = val_reference(self.test_env, ref_path)   # read back, not recomputed
        for name in ('train_episodes.csv', 'eval.csv', 'eval_instances.csv'):
            self._truncate_csv(os.path.join(self.log_dir, name), self.steps)
        self.writer.close()
        self.writer = SummaryWriter(log_dir=self.summary_dir, purge_step=self.steps + 1)
        # new RNG per step so the rest of the run does not replay the instance / action sequence from the start
        seed = self.seed * 1_000_003 + self.steps
        torch.manual_seed(seed)
        np.random.seed(seed % 2**32)
        self.env.seed(seed)
        print(f"Resuming from step {self.steps} (episode {self.episodes}) to {self.num_steps}; best: "
              + ", ".join(f"{m} {v:.2f}%" for m, v in self.best_eval.items()))

    @staticmethod
    def _truncate_csv(path, max_steps):
        if not os.path.exists(path):
            return
        with open(path, newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return
        keep = [r for r in rows if int(float(r['steps'])) <= max_steps]
        if len(keep) == len(rows):
            return
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(keep)
        print(f"  {os.path.basename(path)}: dropped {len(rows) - len(keep)} rows written after step {max_steps}")

    def is_update(self):
        return self.steps % self.update_interval == 0 \
            and self.steps >= self.start_steps \
            and len(self.memory) >= self.batch_size

    @abstractmethod
    def explore(self, state, mask):
        pass

    @abstractmethod
    def exploit(self, state, mask):
        pass

    @abstractmethod
    def act_eval(self, state, mask, stochastic, generator=None):
        """Action at evaluation time: argmax, or a sample from π with a dedicated generator."""
        pass

    @abstractmethod
    def update_target(self):
        pass

    @abstractmethod
    def calc_critic_loss(self, batch, weights):
        pass

    @abstractmethod
    def calc_policy_loss(self, batch, weights):
        pass

    @abstractmethod
    def calc_entropy_loss(self, entropies, weights):
        pass

    def train_episode(self):
        self.episodes += 1
        episode_return = 0.
        episode_steps = 0
        n_failed = n_accepted = 0

        state, mask = self.env.reset()
        while episode_steps < self.env.M:                  # exactly M ALNS iterations
            if self.steps < self.start_steps:
                action = int(np.random.choice(np.flatnonzero(mask)))   # random among valid actions
            else:
                action = self.explore(state, mask)

            next_state, reward, terminated, truncated, info = self.env.step(action)
            next_mask = info['mask']

            # Rewards are not clipped.
            self.memory.append(state, action, reward, next_state, terminated,
                               mask, next_mask, episode_end=terminated or truncated)

            self.steps += 1
            episode_steps += 1
            episode_return += reward
            n_failed += int(info['failed'])
            n_accepted += int(info['accepted'])
            self.action_counts[action] += 1
            state, mask = next_state, next_mask

            if self.is_update():
                self.learn()

            if self.tau == 0 and self.steps % self.target_update_interval == 0:
                self.update_target()

            if self.steps % self.eval_interval == 0:
                self.evaluate()
                self.save_checkpoint()

            if terminated or truncated:
                break

        self.train_return.append(episode_return)
        row = {
            'episode': self.episodes, 'steps': self.steps,
            'instance_id': info['instance_id'], 'return': episode_return,
            'initial_cost': info['initial'], 'best_cost': info['best'],
            'improvement_pct': 100.0 * (info['initial'] - info['best']) / max(info['initial'], 1e-6),
            'n_vehicles': info['n_vehicles'], 'distance': info['distance'],
            'overtime': info['overtime'],
            'accept_rate': n_accepted / episode_steps,
            'fail_rate': n_failed / episode_steps,
        }
        self._write_csv(self.episode_csv, row)
        for key in ['return', 'best_cost', 'improvement_pct', 'accept_rate', 'fail_rate']:
            self.writer.add_scalar(f'train/{key}', row[key], self.steps)

        if self.episodes % self.log_interval == 0:
            print(f"Episode: {self.episodes:<5} steps: {self.steps:<7} "
                  f"return(avg): {self.train_return.get():<8.3f} "
                  f"best: {info['best']:<9.3f} (init {info['initial']:.3f}) "
                  f"accept: {row['accept_rate']:.2f} fail: {row['fail_rate']:.2f}")

    def learn(self):
        self.learning_steps += 1

        if self.use_per:
            batch, weights = self.memory.sample(self.batch_size)
        else:
            batch = self.memory.sample(self.batch_size)
            weights = 1.

        q1_loss, q2_loss, errors, mean_q1, mean_q2 = \
            self.calc_critic_loss(batch, weights)
        policy_loss, entropies = self.calc_policy_loss(batch, weights)
        entropy_loss = self.calc_entropy_loss(entropies, weights)

        update_params(self.q1_optim, q1_loss)
        update_params(self.q2_optim, q2_loss)
        update_params(self.policy_optim, policy_loss)
        update_params(self.alpha_optim, entropy_loss)

        self.alpha = self.log_alpha.exp()

        if self.tau > 0:
            self.update_target()

        if self.use_per:
            self.memory.update_priority(errors)

        if self.learning_steps % self.log_interval == 0:
            w, s = self.writer, self.learning_steps
            w.add_scalar('loss/Q1', q1_loss.detach().item(), s)
            w.add_scalar('loss/Q2', q2_loss.detach().item(), s)
            w.add_scalar('loss/policy', policy_loss.detach().item(), s)
            w.add_scalar('loss/alpha', entropy_loss.detach().item(), s)
            w.add_scalar('stats/alpha', self.alpha.detach().item(), s)
            w.add_scalar('stats/mean_Q1', mean_q1, s)
            w.add_scalar('stats/mean_Q2', mean_q2, s)
            w.add_scalar('stats/entropy', entropies.detach().mean().item(), s)
            # entropy / log|A|: 1 = uniform over all actions; directly comparable with target_entropy_ratio
            w.add_scalar('stats/entropy_ratio', entropies.detach().mean().item() / np.log(self.env.num_actions), s)

    def evaluate(self):
        """Run the policy on every validation instance (fixed, in order), once per action
        selection mode. The first call also computes the roulette / RAN references (sacd/reference.py).

        For instance i the env seed is 10_000 + i in EVERY evaluation and every mode, so the random
        parts of ALNS (removed customers, SA) are the same; stochastic mode samples actions with a
        separate torch.Generator using the same seed and does not touch the training RNG."""
        from sacd.reference import EVAL_SEED_BASE, val_reference
        ids = self.test_env.instance_ids
        if self.reference is None:
            print('Computing roulette / RAN references on the validation set (once)...', flush=True)
            self.reference = val_reference(self.test_env, os.path.join(self.log_dir, 'val_reference.csv'))
            ref = list(self.reference.values())
            for m in ('roulette', 'random'):
                impr = float(np.mean([100.0 * (r['F0'] - r[m]) / max(r['F0'], 1e-6) for r in ref]))
                self.writer.add_scalar(f'eval_reference/{m}_mean_improvement_pct', impr, 0)
                print(f'  {m:8s}: mean improvement {impr:.2f}% after {self.test_env.M} iterations')

        row = {'steps': self.steps}
        for mode in self.eval_modes:
            stochastic = mode == 'stochastic'
            per = []
            for i in range(self.num_eval_episodes):
                iid = ids[i % len(ids)]
                self.test_env.seed(EVAL_SEED_BASE + i)          # same RNG at every evaluation
                gen = torch.Generator(device='cpu').manual_seed(EVAL_SEED_BASE + i)
                state, mask = self.test_env.reset(instance_id=iid)
                total = 0.0
                for _ in range(self.test_env.M):
                    action = self.act_eval(state, mask, stochastic, gen)
                    state, reward, terminated, truncated, info = self.test_env.step(action)
                    mask = info['mask']
                    total += reward
                    if terminated or truncated:
                        break
                ref = self.reference[iid]
                per.append({'iid': iid, 'F0': info['initial'], 'best': info['best'], 'return': total,
                            'roulette': ref['roulette'], 'random': ref['random']})

            impr = float(np.mean([100.0 * (p['F0'] - p['best']) / max(p['F0'], 1e-6) for p in per]))
            gap_r = float(np.mean([100.0 * (p['best'] - p['roulette']) / p['roulette'] for p in per]))
            gap_n = float(np.mean([100.0 * (p['best'] - p['random']) / p['random'] for p in per]))
            win_r = float(np.mean([p['best'] < p['roulette'] - 1e-6 for p in per]))
            win_n = float(np.mean([p['best'] < p['random'] - 1e-6 for p in per]))
            cost = float(np.mean([p['best'] for p in per]))
            ret = float(np.mean([p['return'] for p in per]))

            if impr > self.best_eval[mode]:                 # HIGHER % improvement = better
                self.best_eval[mode] = impr
                self.save_models(os.path.join(self.model_dir, f'best_{mode}'))

            w = self.writer
            w.add_scalar(f'eval_{mode}/mean_improvement_pct', impr, self.steps)
            w.add_scalar(f'eval_{mode}/gap_vs_roulette_pct', gap_r, self.steps)
            w.add_scalar(f'eval_{mode}/gap_vs_random_pct', gap_n, self.steps)
            w.add_scalar(f'eval_{mode}/win_rate_vs_roulette', win_r, self.steps)
            w.add_scalar(f'eval_{mode}/mean_best_cost', cost, self.steps)
            w.add_scalar(f'eval_{mode}/mean_return', ret, self.steps)
            row.update({f'{mode}_improvement_pct': round(impr, 4),
                        f'{mode}_gap_vs_roulette_pct': round(gap_r, 4),
                        f'{mode}_gap_vs_random_pct': round(gap_n, 4),
                        f'{mode}_win_rate_vs_roulette': round(win_r, 4),
                        f'{mode}_win_rate_vs_random': round(win_n, 4),
                        f'{mode}_mean_best_cost': round(cost, 4),
                        f'{mode}_mean_return': round(ret, 4),
                        f'{mode}_best_so_far': round(self.best_eval[mode], 4)})
            for p in per:
                self._write_csv(os.path.join(self.log_dir, 'eval_instances.csv'), {
                    'steps': self.steps, 'mode': mode, 'instance_id': p['iid'],
                    'F0': round(p['F0'], 4), 'best': round(p['best'], 4),
                    'roulette': round(p['roulette'], 4), 'random': round(p['random'], 4)})

        self._write_csv(self.eval_csv, row)
        print('-' * 70)
        for mode in self.eval_modes:
            print(f"Eval @ {self.steps:<7} [{mode:10s}] improvement {row[f'{mode}_improvement_pct']:6.2f}%  "
                  f"vs roulette {row[f'{mode}_gap_vs_roulette_pct']:+6.2f}% "
                  f"(wins {100 * row[f'{mode}_win_rate_vs_roulette']:.0f}%)  "
                  f"vs RAN {row[f'{mode}_gap_vs_random_pct']:+6.2f}%  "
                  f"(best {self.best_eval[mode]:.2f}%)")
        print('-' * 70)
        return row

    @staticmethod
    def _write_csv(path, row):
        new = not os.path.exists(path)
        with open(path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                writer.writeheader()
            writer.writerow(row)

    @abstractmethod
    def save_models(self, save_dir):
        os.makedirs(save_dir, exist_ok=True)

    def close(self):
        self.env.close()
        self.test_env.close()
        self.writer.close()
