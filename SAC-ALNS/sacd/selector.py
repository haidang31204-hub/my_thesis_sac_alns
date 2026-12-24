"""
PolicySelector: uses a trained DSAC policy as the operator selector inside EXACTLY the baseline ALNS loop
(alns.vrp.twostage.lns). DSAC and roulette therefore differ only in the action-selection step;
SA, cooling, early stopping, budget, trace and output files are identical (docs/alns.md section 9.8).

State as in training (sacd/env.py): phi from SearchContext (sacd/state.phi_names) (+ z from the frozen GAT if used),
structural mask (sacd/state.build_mask). The horizon M of SearchContext = maximum iterations of the
run, so the progress features (t / M, T / T0, no improvement / M) have the same scale as in training.
"""
import numpy as np
import torch

from sacd.state import SearchContext, build_mask, build_phi


class PolicySelector:

    def __init__(self, policy, state_builder, data, bridge, env_cfg, stochastic=False,
                 device="cpu"):
        self.policy = policy.eval()
        self.state_builder = state_builder.fork()      # separate z_0 for this run
        self.data = data
        self.bridge = bridge
        self.registry = bridge.registry
        self.env_cfg = env_cfg
        self.stochastic = stochastic
        self.device = device
        self.ctx = None

    def _reset(self, view):
        cur = view["cur"]
        self.state_builder.reset()
        self.ctx = SearchContext(view["iters"], self.registry, self.env_cfg["history_window"],
                                 self.env_cfg["n_ref"], self.env_cfg["eps"])
        self.ctx.reset(view["F_cur"], view["T0"], self.data["dimension"] - 1,
                       cur.max_routes or len(cur.routes), len(cur.routes))

    def pick(self, rng, view):
        if self.ctx is None:
            self._reset(view)
        cur = view["cur"]
        phi = build_phi(self.ctx)
        # z from the frozen GAT is cached per incumbent: rejected iterations do not re-embed
        obs = self.state_builder.build(self.data, cur, None, phi)
        mask = build_mask(self.bridge, cur)
        s = torch.as_tensor(obs[None], dtype=torch.float32, device=self.device)
        m = torch.as_tensor(mask[None], dtype=torch.bool, device=self.device)
        with torch.no_grad():
            if self.stochastic:
                a, _, _ = self.policy.sample(s, m)
            else:
                a = self.policy.act(s, m)
        return self.registry.decode(int(a.item()))

    def update(self, d, r, outcome, info):
        self.ctx.update(info["accepted"], info["failed"], info["F_prev"], info["F_cur"],
                        info["F_best"], info["improved_best"], info["T"], info["n_vehicles"],
                        info["result"], (d, r, info["k"]))
