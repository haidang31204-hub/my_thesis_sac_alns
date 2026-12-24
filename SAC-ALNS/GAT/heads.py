"""
Auxiliary heads for pretraining: predict the outcome of an action from the state.

The action only enters the heads, NOT the encoder (DSAC needs z_t before choosing an action).
In phase B the heads are dropped and only the encoder is kept.
"""
import torch
import torch.nn as nn
from torch.nn import functional as F


class AuxHeads(nn.Module):

    def __init__(self, num_actions, embedding_dim=128, action_dim=32):
        super().__init__()
        self.action_emb = nn.Embedding(num_actions, action_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 2))   # [feasibility_logit, predicted_scaled_delta]

    def forward(self, z, action_id):
        out = self.mlp(torch.cat([z, self.action_emb(action_id)], dim=-1))
        return out[:, 0], out[:, 1]


def pretrain_loss(logits, pred_delta, feasible, delta, target_scale,
                  lambda_delta=1.0):
    """BCE on feasibility + Huber on delta ONLY for feasible records (filtered before the loss)."""
    if target_scale <= 0:
        raise ValueError("target_scale must be positive")
    feas_loss = F.binary_cross_entropy_with_logits(logits, feasible.float())
    ok = feasible.bool()
    if ok.any():
        target = delta[ok] / target_scale
        if not torch.isfinite(target).all():
            raise ValueError("Feasible samples must have finite delta labels")
        reg_loss = F.huber_loss(pred_delta[ok], target)
    else:
        reg_loss = pred_delta.sum() * 0.0
    return feas_loss + lambda_delta * reg_loss, feas_loss, reg_loss
