"""
ALNS routing contract: schedule, full validator, objective F, SA acceptance.
Conventions follow docs/alns.md (D4, D6, D7, D11, D12, D16, D17).

`data` is a dict in the vrptwgenerator / PPO-ALNS format:
    dimension, capacity, num_vehicles, demand, time_windows, service_times,
    travel_times, edge_weight, node_coord, depot (=0)
    (optional) customer_key: list, element 0 is None. Nodes with the same customer_key are parts
    of the same customer (mandatory split above 16 m³, D10a); used to count SPLIT.
A solution is an `alns.vrp.CvrptwState` (routes are lists of nodes without the depot;
unassigned = request bank in stage 1).

Time (D4, D6):
    each vehicle departs at  dep = max(depot opening, e_first - τ(depot, first customer)),
    i.e. it reaches the first customer exactly when it opens. H_r = return time - dep.
    overtime_r = max(0, H_r - overtime_after)   (overtime_after = 480 min)
    Hard constraint D23: H_r <= data["max_duration"] (720 min = 12 h; None = unlimited).
    A later departure does not change feasibility (the vehicle would wait at the first customer),
    so fastinsert / is_time_feasible (departure at depot opening) remain valid.
    Service time (D15) = data["service_fixed"] (15 min, at the start of each visit) + service_times[c]
    (2 min/m³). A VISIT = consecutive stops on one vehicle with the same site (D28): site = point_id
    (same delivery address) when data["site_key"] == "point_id", otherwise site = customer_key (D20).
    The 15 min is charged once per visit. The same rule is used in fastinsert and
    repairopt.is_time_feasible (service_eff).
    Hard constraint D28: stops of the same site on one vehicle must be CONSECUTIVE (one visit), see
    sites_contiguous; SPLIT is still counted by customer_key.

Objective (D11, D12, D16, D17):
    stage 2:  F  = c_s·SPLIT + c_d·km + c_ot·OT          (vehicle count fixed at N*)
    stage 1:  F1 = γ·|bank| + c_d·km + c_ot·OT           (no c_s: splitting is free)
    The vehicle count is not part of F; it is reduced by the two-stage scheme (alns/vrp/twostage.py).

This is the single source of the routing rules; GAT and sacd both import from here.
"""
import numpy as np

EPS = 1e-6


def evaluate_schedule(data, routes):
    """Compute the schedule of each route using the departure rule D4."""
    tt = data["travel_times"]
    dist = data["edge_weight"]
    tw = data["time_windows"]
    service = data["service_times"]
    demand = data["demand"]
    depot_open = float(tw[0][0])
    group = site_groups(data)
    fixed = float(data.get("service_fixed", 0.0))

    result = []
    for route in routes:
        if len(route) > 0:
            first = route[0]
            departure = max(depot_open, float(tw[first][0]) - float(tt[0][first]))
        else:
            departure = depot_open
        t = departure
        prev = 0
        load = 0.0
        km = 0.0
        stops = []
        for c in route:
            arrival = t + tt[prev][c]
            start = max(arrival, tw[c][0])
            load += demand[c]
            km += dist[prev][c]
            stops.append({
                "node": c,
                "arrival": float(arrival),
                "start": float(start),
                "waiting": float(start - arrival),
                "prefix_load": float(load),
            })
            # the fixed 15 min only at the start of a visit (consecutive stops at one site = one visit, D28)
            same = prev != 0 and group[c] >= 0 and group[c] == group[prev]
            t = start + service[c] + (0.0 if same else fixed)
            prev = c
        km += dist[prev][0]
        return_time = t + tt[prev][0]
        result.append({
            "route": list(route),
            "stops": stops,
            "load": float(load),
            "distance": float(km),
            "departure": float(departure),
            "return_time": float(return_time),
            "duration": float(return_time - departure),
        })
    return result


def service_eff(data, group, prev, c):
    """Actual service time of stop c right after prev; group = site_groups(data) (see module docstring)."""
    same = prev != 0 and group[c] >= 0 and group[c] == group[prev]
    return data["service_times"][c] + (0.0 if same else data.get("service_fixed", 0.0))


def split_groups(data):
    """Array group[i] = customer id of node i (-1 for the depot / nodes without a shared customer).
    Cached in data["_split_group"]."""
    group = data.get("_split_group")
    if group is not None:
        return group
    n = data["dimension"]
    group = np.full(n, -1, dtype=np.int64)
    keys = data.get("customer_key")
    if keys is not None:
        ids = {}
        for i in range(1, n):
            k = keys[i]
            if k is None:
                continue
            group[i] = ids.setdefault(k, len(ids))
    data["_split_group"] = group
    return group


def site_groups(data):
    """Array site[i] for node i (-1 for the depot), D28. data["site_key"] == "point_id": nodes with the same
    point_id (same delivery address, even with different customer_key) form one site; otherwise site = customer_key.
    Each site contains all parts of a customer (the same customer_key always has the same point_id).
    Cached in data["_site_group"]."""
    site = data.get("_site_group")
    if site is not None:
        return site
    group = split_groups(data)
    if data.get("site_key") == "point_id" and data.get("point_id") is not None:
        pid = np.asarray(data["point_id"])
        site = np.full(data["dimension"], -1, dtype=np.int64)
        ids = {}
        for i in range(1, data["dimension"]):
            site[i] = ids.setdefault(int(pid[i]), len(ids))
    else:
        site = group.copy()
    data["_site_group"] = site
    return site


def sites_contiguous(route, site):
    """True if every site on the route appears as one consecutive block (D28)."""
    done = set()
    prev = -1
    for c in route:
        s = int(site[c])
        if s != prev:
            if s >= 0 and s in done:
                return False
            if prev >= 0:
                done.add(prev)
            prev = s
    return True


def count_splits(data, routes):
    """SPLIT = Σ_customers (number of vehicles visiting the customer − 1). Single-node customers are always 0."""
    group = split_groups(data)
    seen = {}
    for r, route in enumerate(routes):
        for c in route:
            g = group[c]
            if g >= 0:
                seen.setdefault(g, set()).add(r)
    return sum(len(v) - 1 for v in seen.values())


def validate_complete(data, state, max_vehicles=None, allow_bank=False):
    """Check a solution. Return (ok, reason).
    max_vehicles: vehicle limit (N* in stage 2); None = unlimited (D8).
    allow_bank=True (stage 1): customers may sit in the request bank (state.unassigned),
    but routes + bank must contain each customer exactly once."""
    n = data["dimension"] - 1
    if len(state.unassigned) > 0 and not allow_bank:
        return False, "unassigned_orders"

    seen = [c for route in state.routes for c in route]
    if allow_bank:
        seen = seen + list(state.unassigned)
    if len(seen) != n or set(seen) != set(range(1, n + 1)):
        return False, "missing_or_duplicate_orders"

    if any(len(route) == 0 for route in state.routes):
        return False, "empty_route"

    if max_vehicles is not None and len(state.routes) > max_vehicles:
        return False, "fleet_exceeded"

    site = site_groups(data)
    if any(not sites_contiguous(route, site) for route in state.routes):
        return False, "site_not_contiguous"

    tw = data["time_windows"]
    for info in evaluate_schedule(data, state.routes):
        if info["load"] > data["capacity"] + EPS:
            return False, "capacity"
        for s in info["stops"]:
            if s["start"] > tw[s["node"]][1] + EPS:
                return False, "time_window"
        if info["return_time"] > tw[0][1] + EPS:
            return False, "depot_return"
        if data.get("max_duration") is not None and info["duration"] > data["max_duration"] + EPS:
            return False, "max_duration"
    return True, "ok"


def objective_parts(data, routes, obj_cfg, n_bank=0, stage=2):
    """Components of F (stage=2) or F1 (stage=1).
    obj_cfg: split (c_s), distance (c_d), overtime (c_ot), overtime_after (min), gamma (γ)."""
    schedule = evaluate_schedule(data, routes)
    after = obj_cfg.get("overtime_after", 480.0)
    routes_used = [r for r in routes if len(r) > 0]
    distance = sum(s["distance"] for s, r in zip(schedule, routes) if len(r) > 0)
    overtime = sum(max(0.0, s["duration"] - after) for s, r in zip(schedule, routes) if len(r) > 0)
    splits = count_splits(data, routes)
    base = obj_cfg["distance"] * distance + obj_cfg["overtime"] * overtime
    if stage == 1:
        total = obj_cfg["gamma"] * n_bank + base
    else:
        total = obj_cfg["split"] * splits + base
    return {"n_vehicles": len(routes_used), "splits": splits, "distance": distance,
            "overtime": overtime, "bank": n_bank, "objective": total}


def objective(data, state, obj_cfg, stage=2):
    """F(S) (stage 2) or F1(S) (stage 1, including the request bank)."""
    return objective_parts(data, state.routes, obj_cfg,
                           n_bank=len(state.unassigned), stage=stage)["objective"]


def sa_accept(delta, temperature, rng):
    """Simulated annealing: always accept if delta <= 0."""
    if delta <= 0:
        return True
    return rng.random() < np.exp(-delta / max(temperature, EPS))
