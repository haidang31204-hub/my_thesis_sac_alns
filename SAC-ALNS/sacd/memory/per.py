import numpy as np
import torch

from .base import MultiStepMemory
from .segment_tree import SumTree, MinTree


class PrioritizedMultiStepMemory(MultiStepMemory):

    def __init__(self, capacity, state_dim, num_actions, device, gamma=0.99,
                 multi_step=1, state_tag=None, alpha=0.6, beta=0.4,
                 beta_steps=2e5, min_pa=0.0, max_pa=1.0, eps=0.01):
        super().__init__(capacity, state_dim, num_actions, device, gamma,
                         multi_step, state_tag)
        self.alpha = alpha
        self.beta = beta
        self.beta_diff = (1.0 - beta) / max(beta_steps, 1)
        self.min_pa = min_pa
        self.max_pa = max_pa
        self.eps = eps
        self._cached = None

        it_capacity = 1
        while it_capacity < capacity:
            it_capacity *= 2
        self.it_sum = SumTree(it_capacity)
        self.it_min = MinTree(it_capacity)

    def _pa(self, p):
        return np.clip((p + self.eps) ** self.alpha, self.min_pa, self.max_pa)

    def _append(self, state, action, reward, next_state, terminated, discount,
                mask, next_mask, p=None):
        # New samples get the max priority so they are sampled at least once.
        pa = self.max_pa if p is None else self._pa(p)
        self.it_min[self._p] = pa
        self.it_sum[self._p] = pa
        super()._append(state, action, reward, next_state, terminated, discount,
                        mask, next_mask)

    def _sample_idxes(self, batch_size):
        total_pa = self.it_sum.sum(0, self._n)
        rands = np.random.rand(batch_size) * total_pa
        indices = [self.it_sum.find_prefixsum_idx(r) for r in rands]
        self.beta = min(1., self.beta + self.beta_diff)
        return np.asarray(indices)

    def sample(self, batch_size):
        assert self._cached is None, 'Update priorities before sampling.'
        self._cached = self._sample_idxes(batch_size)
        batch = self._sample(self._cached)
        weights = self._calc_weights(self._cached)
        return batch, weights

    def _calc_weights(self, indices):
        min_pa = self.it_min.min()
        weights = [(self.it_sum[i] / min_pa) ** -self.beta for i in indices]
        return torch.FloatTensor(weights).to(self.device).view(-1, 1)

    def _extra_state(self):
        n = self._n
        return {'per_pa': np.array([self.it_sum[i] for i in range(n)], dtype=np.float64),
                'per_beta': np.float64(self.beta)}

    def _load_extra_state(self, z):
        for i, pa in enumerate(z['per_pa']):
            self.it_sum[i] = float(pa)
            self.it_min[i] = float(pa)
        self.beta = float(z['per_beta'])
        self._cached = None

    def update_priority(self, errors):
        assert self._cached is not None
        ps = errors.detach().cpu().abs().numpy().flatten()
        pas = self._pa(ps)
        for index, pa in zip(self._cached, pas):
            assert 0 <= index < self._n
            assert 0 < pa
            self.it_sum[index] = pa
            self.it_min[index] = pa
        self._cached = None
