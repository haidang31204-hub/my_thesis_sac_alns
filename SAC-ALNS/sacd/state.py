"""
State cho DSAC.

    phi_t  : search features (always present), dimension = phi_dim(registry), see PHI_BASE and section 5
             docs/dsac.md:
               12 search features (PHI_BASE)
             + 5  outcome of the previous iteration, one-hot (best / better / accepted / rejected / failed)
             + |D| + |R| + |K| usage frequency of destroy / repair / degree over the last history_window iterations
    z_t    : 128-dim embedding from the frozen GAT (frozen_gat mode only), normalised
             (z - mean) / std with the training states of the pretraining; cached per incumbent
    s_t    : phi_t                  (standalone mode)
             [z_t || phi_t]         (frozen_gat mode, z_mode = raw)
             [z_t - z_0 || phi_t]   (frozen_gat mode, z_mode = delta_ln; z_0 = z of the solution at the start of the episode /
                                     run; the network normalises the z block with LayerNorm, sacd/model.py.
                                     Additional experiment, docs/gat.md section 7)

The mask only blocks actions that are STRUCTURALLY impossible; repair is not tried in advance.
"""
import copy
from collections import deque

import numpy as np

PHI_BASE = [
    "progress",            # 0  t / M
    "temperature",         # 1  T_t / T0
    "current_cost",        # 2  F(S_t) / F0
    "best_cost",           # 3  F(S_best) / F0
    "gap_current_best",    # 4  (F(S_t) - F(S_best)) / |F(S_best)|
    "recent_gain_rate",    # 5  share of best/better iterations in the window (replaces fleet_use, always ~1 in stage 2)
    "stagnation",          # 6  min(no_improve, M) / M
    "recent_accept_rate",  # 7
    "recent_fail_rate",    # 8
    "last_improvement",    # 9  (F_prev - F_cur) / F0
    "instance_size",       # 10 n / n_ref
    "has_history",         # 11 0 at reset, 1 after the first iteration
]
OUTCOMES = ["best", "better", "accepted", "rejected", "failed"]   # same as OpStats / lns()


def phi_names(registry):
    """Name of each phi dimension (used in logs and reports)."""
    return (PHI_BASE + [f"last_{o}" for o in OUTCOMES]
            + [f"freq_d_{n}" for n in registry.destroy]
            + [f"freq_r_{n}" for n in registry.repair]
            + [f"freq_k_{x}" for x in registry.degrees])


def phi_dim(registry):
    return len(phi_names(registry))


class SearchContext:
    """Search information of the current episode."""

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
        self.actions = deque(maxlen=w)      # (d, r, k) indices in the registry

    def update(self, accepted, failed, F_prev, F_cur, F_best, improved_best,
               T, n_vehicles, result, action):
        """result: one of OUTCOMES; action: the (d, r, k) just used."""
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
    """Outcome of one iteration following alns.vrp.twostage.lns (F_c = None: repair failed)."""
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
    Structurally valid actions.
    - route-based destroy needs at least 1 route
    - the number of orders to remove may not exceed the number of orders present
    With the legacy portfolio every action is executable -> the mask is all True.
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


Z_MODES = ("raw", "delta_ln")


class StateBuilder:
    """Build s_t. encoder=None -> standalone mode.

    z_mode = "delta_ln": return z_t - z_0 instead of z_t (drops the part of z that only identifies the instance, docs/gat.md section 7).
    z_0 belongs to each env / selector: each uses fork() to get its own copy and calls reset() at the start of an episode.
    """

    def __init__(self, registry, encoder=None, z_mode="raw"):
        if z_mode not in Z_MODES:
            raise ValueError(f"z_mode {z_mode!r} not in {Z_MODES}")
        if encoder is None and z_mode != "raw":
            raise ValueError("z_mode != 'raw' needs a frozen GAT encoder")
        self.encoder = encoder
        self.z_mode = z_mode
        self.phi_dim = phi_dim(registry)
        self._z0 = None

    def fork(self):
        """Copy that shares the encoder (and the z cache) but has its own z_0."""
        twin = copy.copy(self)
        twin._z0 = None
        return twin

    def reset(self):
        """Call at the start of each episode / run."""
        self._z0 = None

    @property
    def z_dim(self):
        """Dimension of the z block that the network normalises separately (0 if none)."""
        return self.encoder.embedding_dim if self.z_mode == "delta_ln" else 0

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
        if self.z_mode == "delta_ln":
            if self._z0 is None:
                self._z0 = np.array(z, dtype=np.float32, copy=True)
            z = z - self._z0
        return np.concatenate([z, phi]).astype(np.float32)
