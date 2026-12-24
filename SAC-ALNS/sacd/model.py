"""
Networks for DSAC on the state vector (phi or [z || phi]).

No GAT here: the GAT (if used) is frozen and runs inside the env.
The policy takes a mask: blocked actions get logit = -1e9 -> probability 0.
"""
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.distributions import Categorical

MASK_VALUE = -1e9


def initialize_weights_he(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.kaiming_uniform_(m.weight)
        if m.bias is not None:
            torch.nn.init.constant_(m.bias, 0)


class BaseNetwork(nn.Module):
    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path, map_location="cpu"))


class MLPBase(BaseNetwork):
    """z_dim > 0 (z_mode delta_ln, docs/gat.md section 7): the first z_dim dimensions of the state go through LayerNorm (learnable)
    and are multiplied by a fixed z_scale so the z block does not dominate phi in the first layer. z_dim = 0: unchanged."""

    def __init__(self, input_dim, hidden_dim=256, z_dim=0, z_scale=1.0):
        super().__init__()
        self.z_dim = int(z_dim)
        self.z_scale = float(z_scale)
        self.z_norm = nn.LayerNorm(self.z_dim) if self.z_dim > 0 else None
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        ).apply(initialize_weights_he)

    def forward(self, states):
        if self.z_norm is not None:
            z = self.z_norm(states[:, :self.z_dim]) * self.z_scale
            states = torch.cat([z, states[:, self.z_dim:]], dim=1)
        return self.net(states)


class QNetwork(BaseNetwork):

    def __init__(self, input_dim, num_actions, hidden_dim=256, dueling_net=False, z_dim=0, z_scale=1.0):
        super().__init__()
        self.base = MLPBase(input_dim, hidden_dim, z_dim, z_scale)
        if not dueling_net:
            self.head = nn.Linear(hidden_dim, num_actions)
        else:
            self.a_head = nn.Linear(hidden_dim, num_actions)
            self.v_head = nn.Linear(hidden_dim, 1)
        self.dueling_net = dueling_net

    def forward(self, states):
        h = self.base(states)
        if not self.dueling_net:
            return self.head(h)
        a = self.a_head(h)
        v = self.v_head(h)
        return v + a - a.mean(1, keepdim=True)


class TwinnedQNetwork(BaseNetwork):

    def __init__(self, input_dim, num_actions, hidden_dim=256, dueling_net=False, z_dim=0, z_scale=1.0):
        super().__init__()
        self.Q1 = QNetwork(input_dim, num_actions, hidden_dim, dueling_net, z_dim, z_scale)
        self.Q2 = QNetwork(input_dim, num_actions, hidden_dim, dueling_net, z_dim, z_scale)

    def forward(self, states):
        return self.Q1(states), self.Q2(states)


class CateoricalPolicy(BaseNetwork):
    """Name kept as in the original implementation (including the typo) so imports do not change."""

    def __init__(self, input_dim, num_actions, hidden_dim=256, z_dim=0, z_scale=1.0):
        super().__init__()
        self.base = MLPBase(input_dim, hidden_dim, z_dim, z_scale)
        self.head = nn.Linear(hidden_dim, num_actions)

    def logits(self, states, masks=None):
        out = self.head(self.base(states))
        if masks is not None:
            out = out.masked_fill(~masks, MASK_VALUE)
        return out

    def act(self, states, masks=None):
        return torch.argmax(self.logits(states, masks), dim=1, keepdim=True)

    def sample(self, states, masks=None):
        logits = self.logits(states, masks)
        action_probs = F.softmax(logits, dim=1)
        log_action_probs = F.log_softmax(logits, dim=1)   # finite even for masked actions
        actions = Categorical(probs=action_probs).sample().view(-1, 1)
        return actions, action_probs, log_action_probs


CategoricalPolicy = CateoricalPolicy
