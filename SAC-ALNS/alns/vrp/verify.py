
from collections import defaultdict

from .routing import objective_parts


def _sites(data):
    """Site of each node, recomputed independently of routing (D28): point_id if site_key == point_id,
    otherwise customer_key; -1 if missing."""
    n = data["dimension"]
    if data.get("site_key") == "point_id" and data.get("point_id") is not None:
        lab = [None] + [int(data["point_id"][i]) for i in range(1, n)]
    else:
        lab = data.get("customer_key") or [None] * n
    ids = {}
    return [-1 if (i == 0 or lab[i] is None) else ids.setdefault(lab[i], len(ids)) for i in range(n)]


def check_solution(data, routes, obj, orig=None, tol=1e-6, max_vehicles=None):
    """Return dict {valid, msg, km, overtime, splits}. Never raises.
    max_vehicles: N* from stage 1 (stage 2 may not exceed it)."""
    try:
        res = _check(data, routes, obj, orig, tol, max_vehicles)
        res.update(valid=True, msg="ok")
        return res
    except AssertionError as e:
        return {"valid": False, "msg": str(e)[:200]}


def _check(data, routes, obj, orig, tol, max_vehicles=None):
    tt, D, tw = data["travel_times"], data["edge_weight"], data["time_windows"]
    n = data["dimension"]
    keys = data.get("customer_key") or [None] + [f"node{i}" for i in range(1, n)]
    fixed = float(data.get("service_fixed", 0.0))
    cap = float(data["capacity"])
    routes = [list(r) for r in routes if len(r) > 0]
    site = _sites(data)          # D28: one visit = consecutive stops at the same site
    if max_vehicles is not None:
        assert len(routes) <= max_vehicles, f"{len(routes)} xe > N* = {max_vehicles}"

    seen = sorted(c for r in routes for c in r)
    assert seen == list(range(1, n)), "missing or duplicated node"
    if orig is not None:
        want, got = defaultdict(float), defaultdict(float)
        for i in range(1, orig["dimension"]):
            want[orig["customer_key"][i]] += float(orig["demand"][i])
        for c in seen:
            got[keys[c]] += float(data["demand"][c])
        for k in want:
            assert abs(want[k] - got[k]) < 1e-6, f"customer {k}: delivered {got[k]:.4f} != {want[k]:.4f} m³"

    km = ot = 0.0
    vehicles_of = defaultdict(set)
    for v, r in enumerate(routes):
        assert sum(data["demand"][c] for c in r) <= cap + tol, f"vehicle {v} over capacity"
        first = r[0]
        t = max(float(tw[0][0]), float(tw[first][0]) - float(tt[0][first]))
        dep = t
        prev = 0
        closed = set()
        for c in r:
            t += tt[prev][c]
            km += D[prev][c]
            t = max(t, tw[c][0])
            assert t <= tw[c][1] + tol, f"vehicle {v}: late for time window at node {c}"
            same_visit = prev != 0 and site[c] >= 0 and site[c] == site[prev]
            if not same_visit:
                assert site[c] < 0 or site[c] not in closed, f"vehicle {v}: returns to the site of node {c} non-consecutively"
                if prev != 0:
                    closed.add(site[prev])
            t += data["service_times"][c] + (0.0 if same_visit else fixed)
            vehicles_of[keys[c]].add(v)
            prev = c
        t += tt[prev][0]
        km += D[prev][0]
        assert t <= tw[0][1] + tol, f"vehicle {v}: late return to depot"
        if data.get("max_duration") is not None:
            assert t - dep <= data["max_duration"] + tol, f"vehicle {v}: route {t - dep:.0f} min > limit"
        ot += max(0.0, t - dep - obj.get("overtime_after", 480.0))
    splits = sum(len(s) - 1 for k, s in vehicles_of.items()
                 if data.get("customer_key") is not None)
    p = objective_parts(data, routes, obj)
    assert abs(p["distance"] - km) < 1e-4, f"km mismatch: {p['distance']} != {km}"
    assert abs(p["overtime"] - ot) < 1e-4, f"overtime mismatch: {p['overtime']} != {ot}"
    assert p["splits"] == splits, f"SPLIT mismatch: {p['splits']} != {splits}"
    return {"km": km, "overtime": ot, "splits": splits}
