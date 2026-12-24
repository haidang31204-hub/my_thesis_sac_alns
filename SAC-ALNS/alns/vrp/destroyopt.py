"""
The 6 destroy operators of the contract in docs/alns.md (sections 2.2, 2.3; D3, D19, D29).

Every operator has the form  op(state, rng, count=None)  and removes EXACTLY `count` visits
(or every visit currently on a route if there are fewer), then puts them into state.unassigned.
    count = min(n, max(1, ceil(rho * n)), max_remove)      (OperatorBridge.removal_count)
count = None (called outside the registry): rho is drawn uniformly from [0.1, 0.5].

Only customers currently on a route are removed: in stage 1 the request bank (state.unassigned) may
already hold customers, and those are left as they are.
"""
import math

import numpy as np
from .initial import neighbors
from .routing import evaluate_schedule

WORST_P = 3          # randomness of worst removal, Ropke & Pisinger (2006): p_worst = 3
SHAW_P = 6           # randomness of related (Shaw) removal, Ropke & Pisinger (2006): p = 6
SHAW_W = (9.0, 3.0, 2.0)   # weights for distance, service start, load (phi, chi, psi), as in the original paper


def remove_empty_routes(state):
    """Remove empty routes after applying the destroy operator."""
    state.routes = [route for route in state.routes if len(route) != 0]
    return state


def routed_customers(state):
    return [c for route in state.routes for c in route]


def resolve_count(count, n_routed, n_total, rng, max_remove=None):
    """Number of visits actually removed."""
    if count is None:
        rho = rng.uniform(0.1, 0.5)
        count = max(1, math.ceil(rho * n_total))
        if max_remove is not None:
            count = min(count, int(max_remove))
    return int(min(count, n_routed))


def create_random_customer_removal_operator(data, max_remove=None):
    n_total = data["dimension"] - 1

    def random_removal(state, rng, count=None):
        """Remove `count` visits chosen uniformly at random."""
        destroyed = state.copy()
        routed = routed_customers(destroyed)
        k = resolve_count(count, len(routed), n_total, rng, max_remove)
        if k == 0:
            return destroyed
        chosen = set(int(c) for c in rng.choice(routed, k, replace=False))
        destroyed.routes = [[c for c in route if c not in chosen] for route in destroyed.routes]
        destroyed.unassigned.extend(c for c in routed if c in chosen)
        return remove_empty_routes(destroyed)

    return random_removal


def create_random_route_removal_operator(data=None, max_remove=None):
    n_total = None if data is None else data["dimension"] - 1

    def route_removal(state, rng, count=None):
        """
        Pick a route with probability inversely proportional to its number of visits (short routes are more likely),
        remove the whole route; repeat until `count` is reached. The last route may be removed only partly.
        """
        destroyed = state.copy()
        routed = routed_customers(destroyed)
        k = resolve_count(count, len(routed), n_total or len(routed), rng, max_remove)
        removed = 0
        while removed < k and destroyed.routes:
            lengths = np.array([len(r) for r in destroyed.routes], dtype=float)
            probs = (1.0 / lengths) / (1.0 / lengths).sum()
            idx = int(rng.choice(len(destroyed.routes), p=probs))
            route = destroyed.routes[idx]
            take = min(len(route), k - removed)
            destroyed.unassigned.extend(route[:take])
            del route[:take]
            removed += take
            destroyed.routes = [r for r in destroyed.routes if r]
        return destroyed

    return route_removal


def create_string_removal_operator(data, max_remove=None):
    n_total = data["dimension"] - 1
    D = data["edge_weight"]

    def string_removal(state, rng, count=None):
        """
        Remove contiguous strings (no wrap-around) around the customers closest to a random
        centre, one string per route per pass, until `count` is reached.
        Maximum string length = average number of visits per route (as in SISR).
        """
        destroyed = state.copy()
        routed = routed_customers(destroyed)
        k = resolve_count(count, len(routed), n_total, rng, max_remove)
        if k == 0:
            return destroyed
        max_len = max(1, int(round(len(routed) / max(1, len(destroyed.routes)))))
        center = int(rng.choice(routed))
        order = [center] + [int(c) for c in neighbors(D, center) if c != center]
        removed = 0
        while removed < k:
            where = {c: r for r, route in enumerate(destroyed.routes) for c in route}
            touched = set()
            progress = False
            for c in order:
                if removed >= k:
                    break
                r = where.get(c)
                if r is None or r in touched:
                    continue
                route = destroyed.routes[r]
                size = int(rng.integers(1, min(len(route), max_len, k - removed) + 1))
                pos = route.index(c)
                lo, hi = max(0, pos - size + 1), min(pos, len(route) - size)
                start = int(rng.integers(lo, hi + 1))
                destroyed.unassigned.extend(route[start:start + size])
                del route[start:start + size]
                removed += size
                touched.add(r)
                progress = True
            if not progress:
                break
        return remove_empty_routes(destroyed)

    return string_removal


def create_related_removal_operator(data, max_remove=None):
    n_total = data["dimension"] - 1
    D = np.asarray(data["edge_weight"], dtype=np.float64)
    D_norm = D / max(float(np.max(D)), 1e-9)
    q = np.asarray(data["demand"], dtype=np.float64)
    q_norm = q / max(float(np.max(q[1:])), 1e-9)
    phi, chi, psi = SHAW_W

    def related_removal(state, rng, count=None):
        """Shaw removal following Ropke & Pisinger (2006, section 3.1.1), D29.
        Relatedness R(i, j) = phi·d_ij/d_max + chi·|T_i - T_j|/(T_max - T_min) + psi·|q_i - q_j|/q_max
        (smaller R = more related; T = service start in the current solution).
        Pick a random seed customer; at each step take a removed customer as reference, sort the remaining ones by R
        ascending and remove the one at position floor(y^p · |L|), y ~ U(0,1), p = 6, until `count` is reached.
        Parts of the same customer (same location and time window) have R ~ 0 and are usually removed together."""
        destroyed = state.copy()
        routed = routed_customers(destroyed)
        k = resolve_count(count, len(routed), n_total, rng, max_remove)
        if k == 0:
            return destroyed
        T = np.zeros(data["dimension"])
        for info in evaluate_schedule(data, destroyed.routes):
            for st in info["stops"]:
                T[st["node"]] = st["start"]
        span = max(float(T[routed].max() - T[routed].min()), 1e-9)
        remaining = np.zeros(data["dimension"], dtype=bool)
        remaining[routed] = True

        first = int(rng.choice(routed))
        removed = [first]
        remaining[first] = False
        while len(removed) < k and remaining.any():
            ref = removed[int(rng.integers(len(removed)))]
            cand = np.flatnonzero(remaining)
            R = (phi * D_norm[ref, cand] + chi * np.abs(T[ref] - T[cand]) / span
                 + psi * np.abs(q_norm[ref] - q_norm[cand]))
            order = cand[np.argsort(R, kind="stable")]
            nxt = int(order[int(rng.random() ** SHAW_P * len(order))])
            removed.append(nxt)
            remaining[nxt] = False

        gone = set(removed)
        destroyed.routes = [[c for c in route if c not in gone] for route in destroyed.routes]
        destroyed.unassigned.extend(removed)
        return remove_empty_routes(destroyed)

    return related_removal


def create_worst_removal_operator(data, max_remove=None):
    n_total = data["dimension"] - 1
    D = np.asarray(data["edge_weight"], dtype=np.float64)

    def savings(route):
        """Km saved by removing each visit, INCLUDING the depot at both ends of the route."""
        a = np.array([0] + list(route) + [0], dtype=np.int64)
        return D[a[:-2], a[1:-1]] + D[a[1:-1], a[2:]] - D[a[:-2], a[2:]]

    def worst_removal(state, rng, count=None):
        """
        Repeat `count` times: sort the visits by km saved (descending), pick position
        floor(y^p · L) with y ~ U(0,1), p = 3 (Ropke & Pisinger 2006), and remove it.
        """
        destroyed = state.copy()
        routed = routed_customers(destroyed)
        k = resolve_count(count, len(routed), n_total, rng, max_remove)
        sav = [savings(r) for r in destroyed.routes]
        for _ in range(k):
            flat = np.concatenate(sav) if sav else np.zeros(0)
            if len(flat) == 0:
                break
            order = np.argsort(-flat, kind="stable")
            pick = order[min(int(rng.random() ** WORST_P * len(flat)), len(flat) - 1)]
            for r, sv in enumerate(sav):
                if pick < len(sv):
                    break
                pick -= len(sv)
            route = destroyed.routes[r]
            destroyed.unassigned.append(route.pop(int(pick)))
            sav[r] = savings(route) if route else np.zeros(0)
        return remove_empty_routes(destroyed)

    return worst_removal


def create_sequence_removal_operator(data, max_remove=None):
    n_total = data["dimension"] - 1

    def sequence_removal(state, rng, count=None):
        """Concatenate the routes into one sequence and remove exactly `count` consecutive visits (no wrap-around)."""
        destroyed = state.copy()
        routed = routed_customers(destroyed)
        k = resolve_count(count, len(routed), n_total, rng, max_remove)
        if k == 0:
            return destroyed
        start = int(rng.integers(0, len(routed) - k + 1))
        gone = set(routed[start:start + k])
        destroyed.routes = [[c for c in route if c not in gone] for route in destroyed.routes]
        destroyed.unassigned.extend(routed[start:start + k])
        return remove_empty_routes(destroyed)

    return sequence_removal
