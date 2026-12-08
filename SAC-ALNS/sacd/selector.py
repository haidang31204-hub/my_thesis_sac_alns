"""
PolicySelector: dùng chính sách DSAC đã train làm bộ chọn operator trong ĐÚNG vòng lặp ALNS của
baseline (alns.vrp.twostage.lns). Nhờ vậy DSAC và roulette chỉ khác nhau ở bước chọn action;
SA, làm nguội, dừng sớm, ngân sách, trace và file đầu ra giống hệt (docs/alns.md mục 9.8).

State giống lúc train (sacd/env.py): phi từ SearchContext (sacd/state.phi_names) (+ z của Frozen GAT nếu có),
mask theo cấu trúc (sacd/state.build_mask). Horizon M của SearchContext = số vòng tối đa của lần
chạy, nên các đặc trưng tiến độ (t / M, T / T0, không cải thiện / M) cùng thang với lúc train.
"""
import numpy as np
import torch

from sacd.state import SearchContext, build_mask, build_phi


class PolicySelector:

    def __init__(self, policy, state_builder, data, bridge, env_cfg, stochastic=False,
                 device="cpu"):
        self.policy = policy.eval()
        self.state_builder = state_builder
        self.data = data
        self.bridge = bridge
        self.registry = bridge.registry
        self.env_cfg = env_cfg
        self.stochastic = stochastic
        self.device = device
        self.ctx = None

    def _reset(self, view):
        cur = view["cur"]
        self.ctx = SearchContext(view["iters"], self.registry, self.env_cfg["history_window"],
                                 self.env_cfg["n_ref"], self.env_cfg["eps"])
        self.ctx.reset(view["F_cur"], view["T0"], self.data["dimension"] - 1,
                       cur.max_routes or len(cur.routes), len(cur.routes))

    def pick(self, rng, view):
        if self.ctx is None:
            self._reset(view)
        cur = view["cur"]
        phi = build_phi(self.ctx)
        # z của Frozen GAT được cache theo incumbent: vòng bị từ chối không embed lại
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
