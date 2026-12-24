from collections import deque
import numpy as np
import torch


def update_params(optim, loss, retain_graph=False):
    optim.zero_grad()
    loss.backward(retain_graph=retain_graph)
    optim.step()


def disable_gradients(network):
    # Disable calculations of gradients.
    for param in network.parameters():
        param.requires_grad = False


@torch.no_grad()
def soft_update(target, source, tau):
    """target <- (1 - tau) * target + tau * source (Polyak)."""
    for t, s in zip(target.parameters(), source.parameters()):
        t.data.mul_(1.0 - tau).add_(s.data, alpha=tau)


class RunningMeanStats:

    def __init__(self, n=10):
        self.n = n
        self.stats = deque(maxlen=n)

    def append(self, x):
        self.stats.append(x)

    def get(self):
        return np.mean(self.stats)
