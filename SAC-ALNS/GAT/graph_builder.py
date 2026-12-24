"""
GraphBuilder: builds the sparse graph from (instance, complete solution), schema routing_graph_v2_sparse.

Output is a dict of numpy arrays (not yet statistically normalised):
    x           [N, NODE_DIM]   node features, depot at index 0
    edge_index  [2, E] int64    row 0 = sender node j, row 1 = receiver node i
    edge_attr   [E, EDGE_DIM]   features of edge j -> i
    n_nodes     N = n + 1
The static part (k-NN, depot, same customer, same site, self-loops) is computed once per instance;
the dynamic part (schedule, route arcs, same route) is recomputed for each solution. Size O(N·k),
instead of O(N²) in schema v1. Graphs are never built from partial (destroyed) solutions.
"""
import numpy as np

from alns.vrp.routing import evaluate_schedule, site_groups, split_groups
from .schema import NODE_DIM, EDGE_DIM


def _group_pairs(group):
    """All pairs (j, i), j != i, in the same group (group >= 0)."""
    pairs = []
    order = np.argsort(group, kind="stable")
    g_sorted = group[order]
    starts = np.flatnonzero(np.r_[True, g_sorted[1:] != g_sorted[:-1]])
    ends = np.r_[starts[1:], len(order)]
    for s, e in zip(starts, ends):
        if e - s < 2 or g_sorted[s] < 0:
            continue
        members = order[s:e]
        a, b = np.meshgrid(members, members, indexing="ij")
        keep = a != b
        pairs.append(np.stack([a[keep], b[keep]]))
    if not pairs:
        return np.zeros((2, 0), dtype=np.int64)
    return np.concatenate(pairs, axis=1).astype(np.int64)


class GraphBuilder:

    def __init__(self, L_ref=1.0, H_ref=None, knn_k=16, overtime_after=480.0):
        self.L_ref = float(L_ref)
        self.H_ref = H_ref
        self.knn_k = int(knn_k)
        self.overtime_after = float(overtime_after)
        self._static_cache = {}

    def _h_ref(self, data):
        if self.H_ref is not None:
            return float(self.H_ref)
        tw = data["time_windows"]
        return max(float(tw[0][1] - tw[0][0]), 1e-6)

    def _static_parts(self, data):
        """The solution-independent part: computed once per instance."""
        key = id(data)
        if key in self._static_cache:
            return self._static_cache[key][1]

        N = data["dimension"]
        H = self._h_ref(data)
        D0 = float(data["time_windows"][0][0])
        tw = np.asarray(data["time_windows"], dtype=np.float64)
        coord = np.asarray(data["node_coord"], dtype=np.float64)
        dist = np.asarray(data["edge_weight"], dtype=np.float64)
        ttime = np.asarray(data["travel_times"], dtype=np.float64)
        group = np.asarray(split_groups(data))
        site = np.asarray(site_groups(data))

        x = np.zeros((N, NODE_DIM), dtype=np.float32)
        x[0, 0] = 1.0                                         # is_depot
        x[1:, 1] = (coord[1:, 0] - coord[0, 0]) / self.L_ref
        x[1:, 2] = (coord[1:, 1] - coord[0, 1]) / self.L_ref
        x[1:, 3] = np.asarray(data["demand"])[1:] / data["capacity"]
        x[1:, 4] = (tw[1:, 0] - D0) / H
        x[1:, 5] = (tw[1:, 1] - tw[1:, 0]) / H
        x[1:, 6] = np.asarray(data["service_times"])[1:] / H
        g_size = np.bincount(group[group >= 0], minlength=1)
        part = np.zeros(N, dtype=bool)
        part[group >= 0] = g_size[group[group >= 0]] > 1
        x[:, 18] = part
        # sites with several customer ids: count distinct customer_key values per site
        shared = np.zeros(N, dtype=bool)
        if (site >= 0).any():
            pairs = {(int(s), int(g)) for s, g in zip(site[1:], group[1:])}
            n_keys = np.bincount([s for s, _ in pairs], minlength=site.max() + 1)
            shared[1:] = n_keys[site[1:]] > 1
        x[:, 19] = shared

        # static edges: self-loops, k-NN (customers, by km), depot <-> customers, same customer, same site
        nodes = np.arange(N)
        k = min(self.knn_k, N - 2)
        src, dst = [nodes], [nodes]
        knn_src = np.zeros((2, 0), dtype=np.int64)
        if k > 0:
            d_in = dist[1:, 1:].T.copy()                      # d_in[i, j] = dist[j -> i]
            np.fill_diagonal(d_in, np.inf)
            nb = np.argpartition(d_in, k - 1, axis=1)[:, :k] + 1
            knn_src = np.stack([nb.ravel(), np.repeat(nodes[1:], k)])
            src.append(knn_src[0]); dst.append(knn_src[1])
        cust = nodes[1:]
        src += [np.zeros(N - 1, dtype=np.int64), cust]
        dst += [cust, np.zeros(N - 1, dtype=np.int64)]
        same_c = _group_pairs(group)
        same_s = _group_pairs(site)
        src += [same_c[0], same_s[0]]
        dst += [same_c[1], same_s[1]]
        keys = np.unique(np.concatenate(src) * N + np.concatenate(dst))

        e = np.zeros((len(keys), EDGE_DIM), dtype=np.float32)
        s_idx, d_idx = keys // N, keys % N
        e[:, 0] = dist[s_idx, d_idx] / self.L_ref
        e[:, 1] = ttime[s_idx, d_idx] / H
        knn_keys = np.r_[knn_src[0] * N + knn_src[1], cust, cust * N]   # depot edges = k-NN
        e[np.isin(keys, knn_keys), 2] = 1.0
        e[s_idx == d_idx, 5] = 1.0
        e[s_idx == d_idx, :2] = 0.0
        e[np.isin(keys, same_c[0] * N + same_c[1]), 6] = 1.0
        e[np.isin(keys, same_s[0] * N + same_s[1]), 7] = 1.0

        static = {"x": x, "keys": keys, "e": e, "H": H, "D0": D0, "group": group,
                  "dist": dist, "ttime": ttime}
        # keep a reference to data so id(data) is not reused
        self._static_cache[key] = (data, static)
        return static

    def build(self, data, routes, schedule=None):
        assert data.get("depot", 0) == 0, "Schema requires depot index 0"
        st = self._static_parts(data)
        N = data["dimension"]
        H, D0 = st["H"], st["D0"]
        x = st["x"].copy()

        if schedule is None:
            schedule = evaluate_schedule(data, routes)

        n = N - 1
        Q = data["capacity"]
        tw = data["time_windows"]
        H_max = data.get("max_duration")
        if H_max is None:
            H_max = float(tw[0][1] - tw[0][0])
        route_of = np.full(N, -1, dtype=np.int64)
        arcs = []
        for r, info in enumerate(schedule):
            route = info["route"]
            L = len(route)
            dur = info["duration"]
            for pos, stop in enumerate(info["stops"], start=1):
                i = stop["node"]
                x[i, 7] = (stop["start"] - D0) / H
                x[i, 8] = stop["waiting"] / H
                x[i, 9] = (tw[i][1] - stop["start"]) / H
                x[i, 10] = pos / (L + 1)
                x[i, 11] = L / n
                x[i, 12] = info["load"] / Q
                x[i, 13] = stop["prefix_load"] / Q
                x[i, 14] = dur / H
                x[i, 16] = max(0.0, dur - self.overtime_after) / H
                x[i, 17] = (H_max - dur) / H
            route_of[list(route)] = r
            tour = [0] + list(route) + [0]
            arcs.append(np.asarray([tour[:-1], tour[1:]], dtype=np.int64))

        # vehicles visiting each customer - 1 (SPLIT of that customer)
        group = st["group"]
        ok = (group >= 0) & (route_of >= 0)
        if ok.any():
            pairs = np.unique(np.stack([group[ok], route_of[ok]], axis=1), axis=0)
            n_routes = np.bincount(pairs[:, 0], minlength=group.max() + 1)
            x[ok, 15] = n_routes[group[ok]] - 1

        # route arcs (a -> b, forward) and their reverse (b -> a), merged with the static edges
        arcs = np.concatenate(arcs, axis=1) if arcs else np.zeros((2, 0), dtype=np.int64)
        fwd = arcs[0] * N + arcs[1]
        rev = arcs[1] * N + arcs[0]
        keys = np.union1d(st["keys"], np.r_[fwd, rev])
        e = np.zeros((len(keys), EDGE_DIM), dtype=np.float32)
        pos = np.searchsorted(keys, st["keys"])
        e[pos] = st["e"]
        new = np.ones(len(keys), dtype=bool)
        new[pos] = False
        if new.any():
            s_new, d_new = keys[new] // N, keys[new] % N
            e[new, 0] = st["dist"][s_new, d_new] / self.L_ref
            e[new, 1] = st["ttime"][s_new, d_new] / H
        e[np.searchsorted(keys, fwd), 3] = 1.0
        e[np.searchsorted(keys, rev), 4] = 1.0
        s_idx, d_idx = keys // N, keys % N
        same_r = (route_of[s_idx] == route_of[d_idx]) & (route_of[s_idx] >= 0) & (s_idx != d_idx)
        e[same_r, 8] = 1.0

        edge_index = np.stack([s_idx, d_idx]).astype(np.int64)
        return {"x": x, "edge_index": edge_index, "edge_attr": e, "n_nodes": N}
