"""
Replay buffer for float32 state vectors (no Atari uint8 frames).

Each complete ALNS iteration = exactly 1 entry (including rejected ones / failed repairs).
Stored columns:
    state, next_state  [obs_dim]       float32
    action, reward
    terminated         1 = no bootstrap
    discount           actual gamma^k (k = number of merged steps, for n-step returns)
    mask, next_mask    [num_actions]   bool
A buffer only holds states of ONE kind (standalone or one GAT checkpoint):
see the `state_tag` attribute.
"""
from collections import deque
import numpy as np
import torch


class MultiStepBuff:

    def __init__(self, maxlen=3):
        self.maxlen = int(maxlen)
        self.reset()

    def append(self, state, action, reward, mask):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.masks.append(mask)

    def get(self, gamma=0.99):
        assert len(self.rewards) > 0
        k = len(self.rewards)
        state = self.states.popleft()
        action = self.actions.popleft()
        mask = self.masks.popleft()
        reward = np.sum([r * (gamma ** i) for i, r in enumerate(self.rewards)])
        self.rewards.popleft()
        return state, action, reward, mask, gamma ** k

    def reset(self):
        self.states = deque(maxlen=self.maxlen)
        self.actions = deque(maxlen=self.maxlen)
        self.rewards = deque(maxlen=self.maxlen)
        self.masks = deque(maxlen=self.maxlen)

    def is_empty(self):
        return len(self.rewards) == 0

    def is_full(self):
        return len(self.rewards) == self.maxlen

    def __len__(self):
        return len(self.rewards)


class ReplayMemory(dict):

    def __init__(self, capacity, state_dim, num_actions, device, state_tag=None):
        super().__init__()
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.device = device
        self.state_tag = state_tag          # e.g. "standalone" or "frozen_gat:<artifact_id>"
        self.reset()

    def reset(self):
        cap = self.capacity
        self['state'] = np.zeros((cap, self.state_dim), dtype=np.float32)
        self['next_state'] = np.zeros((cap, self.state_dim), dtype=np.float32)
        self['action'] = np.zeros((cap, 1), dtype=np.int64)
        self['reward'] = np.zeros((cap, 1), dtype=np.float32)
        self['terminated'] = np.zeros((cap, 1), dtype=np.float32)
        self['discount'] = np.zeros((cap, 1), dtype=np.float32)
        self['mask'] = np.zeros((cap, self.num_actions), dtype=bool)
        self['next_mask'] = np.zeros((cap, self.num_actions), dtype=bool)
        self._n = 0
        self._p = 0

    def _append(self, state, action, reward, next_state, terminated, discount,
                mask, next_mask):
        p = self._p
        self['state'][p] = state
        self['next_state'][p] = next_state
        self['action'][p] = action
        self['reward'][p] = reward
        self['terminated'][p] = float(terminated)
        self['discount'][p] = discount
        self['mask'][p] = mask
        self['next_mask'][p] = next_mask
        self._n = min(self._n + 1, self.capacity)
        self._p = (self._p + 1) % self.capacity

    def sample(self, batch_size):
        indices = np.random.randint(low=0, high=len(self), size=batch_size)
        return self._sample(indices)

    def _sample(self, indices):
        dev = self.device
        states = torch.from_numpy(self['state'][indices]).to(dev)
        actions = torch.from_numpy(self['action'][indices]).to(dev)
        rewards = torch.from_numpy(self['reward'][indices]).to(dev)
        next_states = torch.from_numpy(self['next_state'][indices]).to(dev)
        terminated = torch.from_numpy(self['terminated'][indices]).to(dev)
        discounts = torch.from_numpy(self['discount'][indices]).to(dev)
        masks = torch.from_numpy(self['mask'][indices]).to(dev)
        next_masks = torch.from_numpy(self['next_mask'][indices]).to(dev)
        return (states, actions, rewards, next_states, terminated, discounts,
                masks, next_masks)

    def __len__(self):
        return self._n

    # ---------------------------------------------------- save / load for resuming (docs/dsac.md 10.5)
    KEYS = ('state', 'next_state', 'action', 'reward', 'terminated', 'discount', 'mask', 'next_mask')

    def save(self, path):
        """Write the filled part of the buffer (np.savez, uncompressed) together with the ring pointer."""
        n = self._n
        np.savez(path, _n=n, _p=self._p, state_tag=str(self.state_tag),
                 **{k: self[k][:n] for k in self.KEYS}, **self._extra_state())

    def load(self, path):
        z = np.load(path, allow_pickle=False)
        if str(z['state_tag']) != str(self.state_tag):
            raise ValueError(f"Replay buffer has a different state kind: {z['state_tag']} != {self.state_tag}")
        n = int(z['_n'])
        if z['state'].shape[1] != self.state_dim or z['mask'].shape[1] != self.num_actions:
            raise ValueError("Replay buffer has a different obs_dim or number of actions")
        if n > self.capacity:
            raise ValueError(f"Replay buffer holds {n} samples > capacity {self.capacity}")
        self.reset()
        for k in self.KEYS:
            self[k][:n] = z[k]
        self._n = n
        self._p = int(z['_p']) % self.capacity
        self._load_extra_state(z)

    def _extra_state(self):
        return {}

    def _load_extra_state(self, z):
        pass


class MultiStepMemory(ReplayMemory):

    def __init__(self, capacity, state_dim, num_actions, device, gamma=0.99,
                 multi_step=1, state_tag=None):
        super().__init__(capacity, state_dim, num_actions, device, state_tag)
        self.gamma = gamma
        self.multi_step = int(multi_step)
        self.buff = MultiStepBuff(maxlen=self.multi_step)

    def append(self, state, action, reward, next_state, terminated, mask,
               next_mask, episode_end, **kwargs):
        """episode_end = terminated or truncated (to flush the n-step buffer)."""
        if self.multi_step == 1:
            self._append(state, action, reward, next_state, terminated,
                         self.gamma, mask, next_mask, **kwargs)
            return

        self.buff.append(state, action, reward, mask)
        if self.buff.is_full():
            s, a, r, m, disc = self.buff.get(self.gamma)
            self._append(s, a, r, next_state, terminated, disc, m, next_mask, **kwargs)
        if episode_end:
            while not self.buff.is_empty():
                s, a, r, m, disc = self.buff.get(self.gamma)
                self._append(s, a, r, next_state, terminated, disc, m, next_mask, **kwargs)
            self.buff.reset()
