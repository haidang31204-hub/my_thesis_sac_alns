"""
Vòng train DSAC theo episode ALNS.

1 episode = M vòng ALNS trên 1 instance (lấy ngẫu nhiên từ train split).
Đánh giá = chạy greedy trên toàn bộ instance validation, chỉ số chính là
F_best trung bình (càng thấp càng tốt); checkpoint "best" lưu theo chỉ số này.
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
                 eval_interval=5000, cuda=False, seed=0, state_tag=None):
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
        self.best_eval_cost = np.inf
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
        if self.steps % self.eval_interval != 0:          # tránh eval 2 lần cùng một bước
            self.evaluate()
        self.save_models(os.path.join(self.model_dir, 'final'))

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
        while episode_steps < self.env.M:                  # đúng M vòng ALNS
            if self.steps < self.start_steps:
                action = int(np.random.choice(np.flatnonzero(mask)))   # random trong action hợp lệ
            else:
                action = self.explore(state, mask)

            next_state, reward, terminated, truncated, info = self.env.step(action)
            next_mask = info['mask']

            # Không clip reward.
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
                self.save_models(os.path.join(self.model_dir, 'final'))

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
            # entropy / log|A|: 1 = chọn đều mọi action; so trực tiếp với target_entropy_ratio
            w.add_scalar('stats/entropy_ratio', entropies.detach().mean().item() / np.log(self.env.num_actions), s)

    def evaluate(self):
        """Greedy trên instance validation (cố định, theo thứ tự)."""
        costs, inits, returns = [], [], []
        ids = self.test_env.instance_ids
        for i in range(self.num_eval_episodes):
            iid = ids[i % len(ids)]
            self.test_env.seed(10_000 + i)                 # cùng RNG mỗi lần eval
            state, mask = self.test_env.reset(instance_id=iid)
            total = 0.0
            for _ in range(self.test_env.M):
                action = self.exploit(state, mask)
                state, reward, terminated, truncated, info = self.test_env.step(action)
                mask = info['mask']
                total += reward
                if terminated or truncated:
                    break
            costs.append(info['best'])
            inits.append(info['initial'])
            returns.append(total)

        mean_cost = float(np.mean(costs))
        mean_impr = float(np.mean([100.0 * (a - b) / max(a, 1e-6)
                                   for a, b in zip(inits, costs)]))
        if mean_cost < self.best_eval_cost:
            self.best_eval_cost = mean_cost
            self.save_models(os.path.join(self.model_dir, 'best'))

        self.writer.add_scalar('eval/mean_best_cost', mean_cost, self.steps)
        self.writer.add_scalar('eval/mean_improvement_pct', mean_impr, self.steps)
        self.writer.add_scalar('eval/mean_return', float(np.mean(returns)), self.steps)
        self._write_csv(self.eval_csv, {
            'steps': self.steps, 'mean_best_cost': mean_cost,
            'mean_improvement_pct': mean_impr,
            'mean_return': float(np.mean(returns)),
            'best_so_far': self.best_eval_cost})
        print('-' * 70)
        print(f'Eval @ {self.steps:<7} mean best cost: {mean_cost:.3f}  '
              f'improvement: {mean_impr:.2f}%  (best so far {self.best_eval_cost:.3f})')
        print('-' * 70)
        return mean_cost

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
