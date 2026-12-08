"""
State cho DSAC.

    phi_t  : search features (luôn có), số chiều = phi_dim(registry), xem PHI_BASE và mục 5
             docs/dsac.md:
               12 đặc trưng tìm kiếm (PHI_BASE)
             + 5  kết quả vòng trước, one-hot (best / better / accepted / rejected / failed)
             + |D| + |R| + |K| tần suất dùng destroy / repair / degree trong history_window vòng
    z_t    : embedding 128 chiều từ Frozen GAT (chỉ có ở chế độ frozen_gat), đã chuẩn hóa
             (z - mean) / std theo state train của pretrain; cache theo incumbent
    s_t    : phi_t                  (chế độ standalone)
             [z_t || phi_t]         (chế độ frozen_gat)

Mask chỉ chặn action không thực thi được về CẤU TRÚC, không thử repair trước.
"""
from collections import deque

import numpy as np

PHI_BASE = [
    "progress",            # 0  t / M
    "temperature",         # 1  T_t / T0
    "current_cost",        # 2  F(S_t) / F0
    "best_cost",           # 3  F(S_best) / F0
    "gap_current_best",    # 4  (F(S_t) - F(S_best)) / |F(S_best)|
    "recent_gain_rate",    # 5  tỉ lệ vòng best/better trong cửa sổ (thay fleet_use, luôn ~1 ở giai đoạn 2)
    "stagnation",          # 6  min(no_improve, M) / M
    "recent_accept_rate",  # 7
    "recent_fail_rate",    # 8
    "last_improvement",    # 9  (F_prev - F_cur) / F0
    "instance_size",       # 10 n / n_ref
    "has_history",         # 11 0 lúc reset, 1 sau vòng đầu
]
OUTCOMES = ["best", "better", "accepted", "rejected", "failed"]   # giống OpStats / lns()


def phi_names(registry):
    """Tên từng chiều của phi (dùng cho log và báo cáo)."""
    return (PHI_BASE + [f"last_{o}" for o in OUTCOMES]
            + [f"freq_d_{n}" for n in registry.destroy]
            + [f"freq_r_{n}" for n in registry.repair]
            + [f"freq_k_{x}" for x in registry.degrees])


def phi_dim(registry):
    return len(phi_names(registry))


class SearchContext:
    """Giữ thông tin tìm kiếm của episode hiện tại."""

    def __init__(self, horizon, registry, history_window=10, n_ref=20, eps=1e-6):
        self.M = horizon
        self.sizes = (len(registry.destroy), len(registry.repair), len(registry.degrees))
        self.history_window = history_window
        self.n_ref = n_ref
        self.eps = eps

    def reset(self, F0, T0, n_orders, fleet_size, n_vehicles):
        self.t = 0
        self.F0 = F0
        self.T0 = T0
        self.T = T0
        self.F_cur = F0
        self.F_best = F0
        self.F_prev = F0
        self.n = n_orders
        self.m = fleet_size
        self.n_vehicles = n_vehicles
        self.no_improve = 0
        self.last_result = None
        w = self.history_window
        self.accepts = deque(maxlen=w)
        self.fails = deque(maxlen=w)
        self.gains = deque(maxlen=w)
        self.actions = deque(maxlen=w)      # (d, r, k) chỉ số trong registry

    def update(self, accepted, failed, F_prev, F_cur, F_best, improved_best,
               T, n_vehicles, result, action):
        """result: một trong OUTCOMES; action: (d, r, k) vừa dùng."""
        self.t += 1
        self.accepts.append(float(accepted))
        self.fails.append(float(failed))
        self.gains.append(float(result in ("best", "better")))
        self.actions.append(tuple(int(x) for x in action))
        self.last_result = result
        self.F_prev = F_prev
        self.F_cur = F_cur
        self.F_best = F_best
        self.T = T
        self.n_vehicles = n_vehicles
        self.no_improve = 0 if improved_best else self.no_improve + 1


def classify(F_c, F_cur, F_best, accepted, eps=1e-9):
    """Kết quả một vòng theo đúng quy ước của alns.vrp.twostage.lns (F_c = None: repair thất bại)."""
    if F_c is None:
        return "failed"
    if F_c < F_best - eps:
        return "best"
    if F_c < F_cur - eps:
        return "better"
    return "accepted" if accepted else "rejected"


def build_phi(ctx):
    eps = ctx.eps
    nd, nr, nk = ctx.sizes
    phi = np.zeros(len(PHI_BASE) + len(OUTCOMES) + nd + nr + nk, dtype=np.float32)
    phi[0] = ctx.t / ctx.M
    phi[1] = ctx.T / max(ctx.T0, eps)
    phi[2] = ctx.F_cur / max(ctx.F0, eps)
    phi[3] = ctx.F_best / max(ctx.F0, eps)
    phi[4] = (ctx.F_cur - ctx.F_best) / max(abs(ctx.F_best), eps)
    phi[5] = np.mean(ctx.gains) if ctx.gains else 0.0
    phi[6] = min(ctx.no_improve, ctx.M) / ctx.M
    phi[7] = np.mean(ctx.accepts) if ctx.accepts else 0.0
    phi[8] = np.mean(ctx.fails) if ctx.fails else 0.0
    phi[9] = (ctx.F_prev - ctx.F_cur) / max(ctx.F0, eps)
    phi[10] = ctx.n / ctx.n_ref
    phi[11] = 1.0 if ctx.t > 0 else 0.0
    i = len(PHI_BASE)
    if ctx.last_result is not None:
        phi[i + OUTCOMES.index(ctx.last_result)] = 1.0
    i += len(OUTCOMES)
    if ctx.actions:
        w = len(ctx.actions)
        for d, r, k in ctx.actions:
            phi[i + d] += 1.0 / w
            phi[i + nd + r] += 1.0 / w
            phi[i + nd + nr + k] += 1.0 / w
    return phi


def build_mask(bridge, state):
    """
    Action hợp lệ về cấu trúc.
    - destroy theo route cần ít nhất 1 route
    - số order cần xóa không vượt quá số order đang có
    Với portfolio legacy mọi action đều thực thi được -> mask toàn True.
    """
    registry = bridge.registry
    mask = np.ones(registry.num_actions, dtype=bool)
    n_assigned = sum(len(r) for r in state.routes)
    for a in range(registry.num_actions):
        d, r, k = registry.decode(a)
        count = bridge.removal_count(k)
        if count is not None and count > n_assigned:
            mask[a] = False
        if registry.destroy[d] == "random_route_removal" and len(state.routes) == 0:
            mask[a] = False
    return mask


class StateBuilder:
    """Dựng s_t. encoder=None -> chế độ standalone."""

    def __init__(self, registry, encoder=None):
        self.encoder = encoder
        self.phi_dim = phi_dim(registry)

    @property
    def mode(self):
        return "standalone" if self.encoder is None else "frozen_gat"

    @property
    def obs_dim(self):
        if self.encoder is None:
            return self.phi_dim
        return self.encoder.embedding_dim + self.phi_dim

    def build(self, data, state, schedule, phi):
        if self.encoder is None:
            return phi
        z = self.encoder.embed(data, state, schedule)        # no_grad, numpy
        return np.concatenate([z, phi]).astype(np.float32)
