"""
Diagnose which input block the DSAC network relies on (GAT z or phi), from checkpoint model/final + replay.npz.
Read-only, a few seconds per run. Used for docs/gat.md section 7.

Measured for each run:
  - share of input variance and of pre-ReLU variance in the first layer (policy, Q1) coming from z / phi
    (delta_ln: computed after the z-block LayerNorm, i.e. what the network sees);
  - replacing one block by its mean -> % of states whose argmax action changes, KL (drop z, drop phi, drop each phi group);
  - variance of z within / between episodes, % of steps where z does not change.

    python -m sacd.diag_input logs/frozen_gat/<run> logs/standalone/<run> ...
"""
import argparse
import json
import os

import numpy as np
import torch

from sacd.model import CateoricalPolicy, TwinnedQNetwork


def load_run(run):
    m = os.path.join(run, "model", "final")
    with open(os.path.join(m, "agent_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    r = np.load(os.path.join(m, "replay.npz"))
    n = int(r["_n"])
    zkw = dict(z_dim=cfg.get("z_dim", 0), z_scale=cfg.get("z_scale") or 1.0)
    pol = CateoricalPolicy(cfg["obs_dim"], cfg["num_actions"], cfg["hidden_dim"], **zkw)
    pol.load(os.path.join(m, "policy.pth"))
    cri = TwinnedQNetwork(cfg["obs_dim"], cfg["num_actions"], cfg["hidden_dim"], cfg["dueling_net"], **zkw)
    cri.load(os.path.join(m, "online_critic.pth"))
    return cfg, r["state"][:n], r["mask"][:n].astype(bool), r["terminated"][:n, 0], pol.eval(), cri.eval()


def net_input(base, S):
    """State as seen by the first Linear layer (after the z-block LayerNorm if any)."""
    with torch.no_grad():
        x = torch.as_tensor(S)
        if base.z_norm is not None:
            x = torch.cat([base.z_norm(x[:, :base.z_dim]) * base.z_scale, x[:, base.z_dim:]], 1)
    return x.numpy()


def preact_share(base, S, nz):
    X = net_input(base, S)
    X = X - X.mean(0)
    W = base.net[0].weight.detach().numpy()
    vz = (X[:, :nz] @ W[:, :nz].T).var(0).mean()
    vp = (X[:, nz:] @ W[:, nz:].T).var(0).mean()
    return vz / (vz + vp)


def episode_ids(term):
    ep = np.cumsum(np.r_[0, term[:-1] > 0])
    return ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--sample", type=int, default=5000)
    a = ap.parse_args()
    for run in a.runs:
        cfg, S, M, T, pol, cri = load_run(run)
        names = cfg["phi_names"]
        D = cfg["obs_dim"]
        nz = D - len(names)
        print(f"\n== {run}  (z_mode {cfg.get('z_mode', 'raw')}, {len(S)} state, obs {D})")
        if nz:
            X = net_input(pol.base, S)
            v = X.var(0)
            print(f"  layer-1 input variance from z: {v[:nz].sum() / v.sum():.1%}")
            print(f"  layer-1 pre-ReLU variance from z: policy {preact_share(pol.base, S, nz):.1%}, "
                  f"Q1 {preact_share(cri.Q1.base, S, nz):.1%}")
            ep = episode_ids(T)
            z = S[:, :nz]
            mu = np.zeros_like(z)
            for e in np.unique(ep):
                k = ep == e
                mu[k] = z[k].mean(0)
            same_ep = ep[1:] == ep[:-1]
            unchanged = (np.abs(np.diff(z, axis=0)).max(1) < 1e-6) & same_ep
            print(f"  z (raw input): within-episode variance {(z - mu).var(0).sum() / z.var(0).sum():.1%}, "
                  f"steps with unchanged z {unchanged.sum() / same_ep.sum():.1%}")
        idx = np.random.default_rng(0).choice(len(S), min(len(S), a.sample), replace=False)
        x, mk = torch.as_tensor(S[idx]), torch.as_tensor(M[idx])
        mean = torch.as_tensor(S.mean(0))
        with torch.no_grad():
            p0 = torch.softmax(pol.logits(x, mk), 1)
        a0 = p0.argmax(1)
        ent = -(p0 * torch.log(p0 + 1e-12)).sum(1).mean()
        print(f"  policy entropy {ent:.2f} nats, mean top-1 probability {p0.max(1).values.mean():.2f}")
        groups = [("z (whole block)", list(range(nz)))] if nz else []
        groups += [("phi (whole block)", list(range(nz, D))),
                   ("phi last_*", [nz + i for i, s in enumerate(names) if s.startswith("last_")]),
                   ("phi freq_*", [nz + i for i, s in enumerate(names) if s.startswith("freq_")]),
                   ("phi 12 base", [nz + i for i in range(12)])]
        for label, cols in groups:
            y = x.clone()
            y[:, cols] = mean[cols]
            with torch.no_grad():
                p = torch.softmax(pol.logits(y, mk), 1)
            kl = (p0 * (torch.log(p0 + 1e-12) - torch.log(p + 1e-12))).sum(1).mean()
            print(f"  drop {label:14s}: argmax changes {(p.argmax(1) != a0).float().mean():.1%}, KL {kl:.3f}")


if __name__ == "__main__":
    main()
