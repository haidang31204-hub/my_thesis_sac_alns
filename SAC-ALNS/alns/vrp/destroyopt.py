"""
6 destroy operator theo contract docs/alns.md (mục 2.2, 2.3; D3, D19, D29).

Mọi operator có dạng  op(state, rng, count=None)  và xóa ĐÚNG `count` lần ghé
(hoặc tất cả lần ghé đang nằm trên route nếu ít hơn), rồi đưa chúng vào state.unassigned.
    count = min(n, max(1, ceil(rho * n)), max_remove)      (OperatorBridge.removal_count)
count = None (không qua registry, vd test cũ): lấy rho ngẫu nhiên trong [0.1, 0.5].

Chỉ xóa khách đang nằm trên route: ở giai đoạn 1 request bank (state.unassigned) có thể
đã có sẵn khách, các khách đó được giữ nguyên.
"""
import math

import numpy as np
from .initial import neighbors
from .routing import evaluate_schedule

WORST_P = 3          # độ ngẫu nhiên của worst removal, Ropke & Pisinger (2006): p_worst = 3
SHAW_P = 6           # độ ngẫu nhiên của related (Shaw) removal, Ropke & Pisinger (2006): p = 6
SHAW_W = (9.0, 3.0, 2.0)   # trọng số khoảng cách, giờ phục vụ, khối lượng (phi, chi, psi), như bài gốc


def remove_empty_routes(state):
    """Remove empty routes after applying the destroy operator."""
    state.routes = [route for route in state.routes if len(route) != 0]
    return state


def routed_customers(state):
    return [c for route in state.routes for c in route]


def resolve_count(count, n_routed, n_total, rng, max_remove=None):
    """Số lần ghé thực sự bị xóa."""
    if count is None:
        rho = rng.uniform(0.1, 0.5)
        count = max(1, math.ceil(rho * n_total))
        if max_remove is not None:
            count = min(count, int(max_remove))
    return int(min(count, n_routed))


def create_random_customer_removal_operator(data, max_remove=None):
    n_total = data["dimension"] - 1

    def random_removal(state, rng, count=None):
        """Xóa `count` lần ghé chọn đều ngẫu nhiên."""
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
        Chọn route theo xác suất tỷ lệ nghịch số lần ghé (route ngắn dễ được chọn hơn),
        xóa cả route; lặp tới khi đủ `count`. Route cuối có thể chỉ bị xóa phần đầu.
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
        Xóa các đoạn liên tiếp (không vòng qua hai đầu route) quanh các khách gần một tâm
        ngẫu nhiên, mỗi route một đoạn mỗi lượt, đến khi đủ `count`.
        Độ dài đoạn tối đa = số lần ghé trung bình mỗi route (giống SISR).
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
        """Shaw removal theo Ropke & Pisinger (2006, mục 3.1.1), D29.
        Độ liên quan R(i, j) = phi·d_ij/d_max + chi·|T_i - T_j|/(T_max - T_min) + psi·|q_i - q_j|/q_max
        (R nhỏ = liên quan nhiều; T = giờ bắt đầu phục vụ trong nghiệm hiện tại).
        Chọn khách gốc ngẫu nhiên; mỗi bước lấy một khách đã xóa làm tham chiếu, xếp khách còn lại theo R
        tăng dần và xóa khách ở vị trí floor(y^p · |L|), y ~ U(0,1), p = 6, đến khi đủ `count`.
        Các phần của cùng một khách (cùng vị trí, time window) có R ~ 0 nên thường bị xóa cùng nhau."""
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
        """Km tiết kiệm khi bỏ từng lần ghé, TÍNH CẢ depot ở hai đầu route."""
        a = np.array([0] + list(route) + [0], dtype=np.int64)
        return D[a[:-2], a[1:-1]] + D[a[1:-1], a[2:]] - D[a[:-2], a[2:]]

    def worst_removal(state, rng, count=None):
        """
        Lặp `count` lần: xếp các lần ghé theo km tiết kiệm giảm dần, chọn vị trí
        floor(y^p · L) với y ~ U(0,1), p = 3 (Ropke & Pisinger 2006), rồi xóa.
        (Bản cũ tính chi phí theo vòng tròn trong route, bỏ qua depot ở hai đầu.)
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
        """Nối các route thành một chuỗi, xóa đúng `count` lần ghé liên tiếp (không vòng)."""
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
