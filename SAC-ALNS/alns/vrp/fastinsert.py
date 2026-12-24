"""
Fast insertion checks for the repair operators (instead of copying the route and calling is_time_feasible, O(L) per position).

For each route we keep:
    fwd_ok[j]   prefix 0..j is feasible
    dep[j]      departure time from node j (= max(arrival, opening) + service), first depot = D0
    lat[j]      latest service start at node j that keeps the rest of the route feasible
                (last depot: depot closing time)
    suf_ok[j]   suffix j.. is time-window feasible (opening <= lat)
Inserting c between p (position j) and s (position j+1) is feasible if and only if
    fwd_ok[j], arr_c = dep[j] + t[p,c] <= close_c,
    arr_s = max(arr_c, open_c) + service_c + t[c,s] <= lat[j+1], suf_ok[j+1], load + d_c <= Q
=> O(1) per position, vectorised over all positions and all customers at once.
Same convention as repairopt.is_time_feasible (departure at time 0 = time_windows[0][0]).
Service time follows routing.service_eff (fixed 15 min at the start of each visit). Inserting c right after
a stop of the same site (routing.site_groups, D28) saves the 15 min for c; if c is placed before a stop of
the same site, that stop would also save 15 min, which is ignored here (pessimistic, safe).
Contiguity constraint D28: no stop of another site may be inserted between two consecutive stops of one site;
if the route already has c's site, c may only be inserted next to that block (just before, inside, or just after).

Insertion cost (docs/alns.md section 3):
    cost = Δkm + c_ot · ΔOT + c_s · ΔSPLIT
    ΔOT : the delay at s is δ = arr_s(new) − arr_s(old); the delay at the depot = max(0, δ − total waiting time
          from s to the end of the route) (waiting absorbs delay). Departure follows D4 (reach the first customer
          at its opening), so inserting at the start of a route can change the departure time. OT = max(0, duration − 480).
    The new duration (ret − dep) is also used for hard constraint D23: <= data["max_duration"].
    ΔSPLIT: inserting a part of customer g into a route without g while g already has a part on another route -> +1.
    cost_cfg = None: Δkm only.
"""
import numpy as np

from .routing import service_eff, site_groups, split_groups

EPS_CAP = 1e-6


class RouteIndex:
    """Per-route data used for insertion checks."""

    __slots__ = ("nodes", "dep", "lat", "ok_prefix", "ok_suffix", "load",
                 "arr", "wait_suf", "ret", "start_dep", "ot")

    def __init__(self, route, data, ot_after=480.0):
        tt = data["travel_times"]
        tw = data["time_windows"]
        dem = data["demand"]
        nodes = np.array([0] + list(route) + [0], dtype=np.int64)
        m = len(nodes)
        group = site_groups(data)
        svc = np.zeros(m)                          # actual service time at each position
        for j in range(1, m - 1):
            svc[j] = service_eff(data, group, nodes[j - 1], nodes[j])
        dep = np.empty(m - 1)
        arr = np.zeros(m)
        wait = np.zeros(m)
        ok_prefix = np.ones(m - 1, dtype=bool)
        t = float(tw[0][0])
        dep[0] = t
        ok = True
        for j in range(1, m - 1):
            c = nodes[j]
            t = t + tt[nodes[j - 1]][c]
            arr[j] = t
            e, l = tw[c]
            if t < e:
                wait[j] = e - t
                t = e
            elif t > l:
                ok = False
            t = t + svc[j]
            dep[j] = t
            ok_prefix[j] = ok
        arr[m - 1] = t + tt[nodes[m - 2]][0]
        lat = np.empty(m)
        ok_suffix = np.ones(m, dtype=bool)
        lat[m - 1] = tw[0][1]
        ok = True
        for j in range(m - 2, 0, -1):
            c = nodes[j]
            lat[j] = min(tw[c][1], lat[j + 1] - svc[j] - tt[c][nodes[j + 1]])
            if tw[c][0] > lat[j]:
                ok = False
            ok_suffix[j] = ok
        lat[0] = np.inf
        self.nodes = nodes
        self.dep = dep
        self.lat = lat
        self.ok_prefix = ok_prefix
        self.ok_suffix = ok_suffix
        self.load = float(sum(dem[c] for c in route))
        self.arr = arr                                     # arrival time at each position (last = return to depot)
        self.wait_suf = np.cumsum(wait[::-1])[::-1]        # total waiting time from position j to the end
        self.ret = arr[m - 1]
        if m > 2:
            f = nodes[1]
            self.start_dep = max(float(tw[0][0]), float(tw[f][0]) - float(tt[0][f]))
        else:
            self.start_dep = float(tw[0][0])
        self.ot = max(0.0, self.ret - self.start_dep - ot_after) if m > 2 else 0.0


class InsertionIndex:
    """Best feasible insertion cost for (customer × route); a route is recomputed when it changes."""

    def __init__(self, state, data, cost_cfg=None):
        self.data = data
        self.state = state
        self.ew = np.asarray(data["edge_weight"], dtype=np.float64)
        self.tt = np.asarray(data["travel_times"], dtype=np.float64)
        tw = np.asarray(data["time_windows"], dtype=np.float64)
        self.tw_e, self.tw_l = tw[:, 0], tw[:, 1]
        self.depot_open = float(tw[0, 0])
        self.svc = np.asarray(data["service_times"], dtype=np.float64)
        self.fixed = float(data.get("service_fixed", 0.0))
        self.max_duration = data.get("max_duration")          # D23 (None = unlimited)
        self.dem = np.asarray(data["demand"], dtype=np.float64)
        self.cap = float(data["capacity"])
        cost_cfg = cost_cfg or {}
        self.c_ot = float(cost_cfg.get("overtime", 0.0))
        self.ot_after = float(cost_cfg.get("overtime_after", 480.0))
        # c_s is also used in stage 1 so that repair prefers keeping the parts of a customer on one vehicle;
        # the stage-1 objective F1 still has no c_s (D16), so repair still splits when that is the only way
        # to empty the bank.
        self.c_s = float(cost_cfg.get("split", 0.0))
        self.group = split_groups(data)              # customers (SPLIT)
        self.site = site_groups(data)                # visits (D28)
        # number of routes holding each customer (for ΔSPLIT)
        self.g_count = np.zeros(int(self.group.max()) + 2, dtype=np.int64)
        self.idx = []
        self.r_groups = []
        self.r_sites = []
        self._cat = None
        for r in state.routes:
            self._append(r)

    def _route_groups(self, route):
        g = self.group[np.asarray(route, dtype=np.int64)] if len(route) else np.zeros(0, np.int64)
        return set(int(x) for x in g if x >= 0)

    def _route_sites(self, route):
        return set(int(x) for x in self.site[np.asarray(route, dtype=np.int64)]) if len(route) else set()

    def _append(self, route):
        self.idx.append(RouteIndex(route, self.data, self.ot_after))
        self.r_sites.append(self._route_sites(route))
        gs = self._route_groups(route)
        self.r_groups.append(gs)
        for g in gs:
            self.g_count[g] += 1

    def _refresh(self, r):
        for g in self.r_groups[r]:
            self.g_count[g] -= 1
        self.idx[r] = RouteIndex(self.state.routes[r], self.data, self.ot_after)
        self.r_sites[r] = self._route_sites(self.state.routes[r])
        self.r_groups[r] = self._route_groups(self.state.routes[r])
        for g in self.r_groups[r]:
            self.g_count[g] += 1

    def _fields(self, r):
        """Arrays per insertion position of route r (position j: between nodes[j] and nodes[j+1])."""
        ri = self.idx[r]
        m = len(ri.nodes) - 1
        return {"P": ri.nodes[:-1], "S": ri.nodes[1:], "dep": ri.dep, "lat_n": ri.lat[1:],
                "ok": ri.ok_prefix & ri.ok_suffix[1:], "arr_n": ri.arr[1:], "wsuf_n": ri.wait_suf[1:],
                "load": np.full(m, ri.load), "ret": np.full(m, ri.ret),
                "sdep": np.full(m, ri.start_dep), "ot": np.full(m, ri.ot),
                "first": np.arange(m) == 0, "rid": np.full(m, r, dtype=np.int64)}

    def _all_fields(self):
        """Concatenate the routes to evaluate one customer on ALL routes at once (greedy / criticality)."""
        if self._cat is None:
            parts = [self._fields(r) for r in range(len(self.idx))]
            self._cat = {k: np.concatenate([f[k] for f in parts]) for k in parts[0]}
            self._cat["start"] = np.cumsum([0] + [len(f["P"]) for f in parts[:-1]])
        return self._cat

    def _costs(self, cust, F, in_route, in_site):
        """cost[k, pos] (inf if infeasible) for customer cust[k] at every position in F.
        in_route[k, pos]: the route of the position already holds another part of customer cust[k].
        in_site[k, pos]: the route of the position already holds a stop of the same site as cust[k] (D28)."""
        P, S = F["P"][None, :], F["S"][None, :]
        c = cust[:, None]
        sc, sP, sS = self.site[c], self.site[P], self.site[S]
        same_p = (P != 0) & (sc >= 0) & (sc == sP)
        # actual service of c: fixed 15 min unless right after a stop of the same site (same visit)
        svc_c = self.svc[c] + np.where(same_p, 0.0, self.fixed)
        arr_c = F["dep"][None, :] + self.tt[P, c]
        st_c = np.maximum(arr_c, self.tw_e[c])
        arr_s = st_c + svc_c + self.tt[c, S]
        # D28: do not split a same-site block; if the route already has c's site, only insert next to that block
        breaks = (P != 0) & (sP >= 0) & (sP == sS) & (sc != sP)
        same_s = (S != 0) & (sc >= 0) & (sc == sS)
        apart = in_site & ~same_p & ~same_s
        feas = (F["ok"][None, :] & (arr_c <= self.tw_l[c]) & (arr_s <= F["lat_n"][None, :])
                & (F["load"][None, :] + self.dem[c] <= self.cap + EPS_CAP) & ~breaks & ~apart)
        cost = self.ew[P, c] + self.ew[c, S] - self.ew[F["P"], F["S"]][None, :]
        if self.c_ot > 0 or self.max_duration is not None:
            # delay at the depot after the waiting time further down the route has absorbed it
            delay = np.maximum(0.0, arr_s - F["arr_n"][None, :])
            ret = F["ret"][None, :] + np.maximum(0.0, delay - F["wsuf_n"][None, :])
            first = np.maximum(self.depot_open, self.tw_e[c] - self.tt[0, c])
            dep = np.where(F["first"][None, :], first, F["sdep"][None, :])   # c becomes first: D4
            if self.max_duration is not None:                                # D23: hard constraint
                feas = feas & (ret - dep <= self.max_duration + 1e-6)
            if self.c_ot > 0:
                ot = np.maximum(0.0, ret - dep - self.ot_after)
                cost = cost + self.c_ot * (ot - F["ot"][None, :])
        if self.c_s > 0:
            g = self.group[cust]
            routed = (g >= 0) & (self.g_count[np.maximum(g, 0)] > 0)
            cost = cost + self.c_s * (routed[:, None] & ~in_route)
        return np.where(feas, cost, np.inf)

    def route_costs(self, r, cust):
        """cust: array of customers. Return (cost[k, n_pos], inf if infeasible)."""
        F = self._fields(r)
        shape = (len(cust), len(F["P"]))
        in_r = np.array([x in self.r_groups[r] for x in self.group[cust]], dtype=bool)[:, None]
        in_s = np.array([x >= 0 and x in self.r_sites[r] for x in self.site[cust]], dtype=bool)[:, None]
        return self._costs(cust, F, np.broadcast_to(in_r, shape), np.broadcast_to(in_s, shape))

    def best_each_route(self, customer):
        """One customer on all routes: (best cost, position) per route."""
        F = self._all_fields()
        g = int(self.group[customer])
        in_r = np.array([g in rg for rg in self.r_groups], dtype=bool) if g >= 0 \
            else np.zeros(len(self.idx), dtype=bool)
        s = int(self.site[customer])
        in_s = np.array([s >= 0 and s in rs for rs in self.r_sites], dtype=bool)
        C = self._costs(np.array([customer]), F, in_r[F["rid"]][None, :], in_s[F["rid"]][None, :])[0]
        start = F["start"]
        best = np.minimum.reduceat(C, start)
        pos_all = np.arange(len(C))
        first_idx = np.minimum.reduceat(
            np.where(C == best[F["rid"]], pos_all, len(C)), start)
        return best, np.minimum(first_idx, len(C) - 1) - start

    def best_in_route(self, r, cust):
        """(best cost, position) for each customer in route r; smallest position on ties."""
        C = self.route_costs(r, cust)
        pos = np.argmin(C, axis=1)
        return C[np.arange(len(cust)), pos], pos

    def insert(self, r, pos, customer):
        self.state.routes[r].insert(int(pos), int(customer))
        self._refresh(r)
        self._cat = None

    def new_route(self, customer):
        self.state.routes.append([int(customer)])
        self._append(self.state.routes[-1])
        self._cat = None


def best_insert_fast(customer, index, rng=None, epsilon=0.0):
    """Same as repairopt.best_insert: scan routes in order, take the cheapest feasible position in each route,
    accept a later route only if it is strictly cheaper; with probability epsilon stop as soon as it improves.
    Return (route_idx, pos) or (None, None)."""
    if not index.idx:
        return None, None
    costs, poss = index.best_each_route(customer)       # all routes at once (vectorised)
    best_cost, best_r, best_p = np.inf, None, None
    for r in range(len(costs)):
        if costs[r] < best_cost:
            best_cost, best_r, best_p = costs[r], r, int(poss[r])
            if epsilon > 0 and rng is not None and rng.random() < epsilon:
                break
    return best_r, best_p
