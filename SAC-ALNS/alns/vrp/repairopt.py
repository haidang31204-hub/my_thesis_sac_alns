import numpy as np

from .fastinsert import InsertionIndex, best_insert_fast
from .routing import service_eff, site_groups, split_groups


def is_time_feasible(route, data):
    """Check time window feasibility of route (thời gian phục vụ theo routing.service_eff)"""
    current_time = 0
    prev_node = 0
    travel_times = data["travel_times"]
    time_windows = data["time_windows"]
    group = site_groups(data)

    for node in route:
        # Add travel time
        current_time += travel_times[prev_node][node]
        earliest, latest = time_windows[node]
        # Wait if arrive early
        if current_time < earliest:
            current_time = earliest
        elif current_time > latest:
            return False

        # Add service time
        current_time += service_eff(data, group, prev_node, node)
        prev_node = node

    # Check time constraint for returning to distribution center
    current_time += travel_times[prev_node][0]
    if current_time > time_windows[0][1]:
        return False
    # D23: thời lượng tuyến (xuất phát theo D4 -> về) <= data["max_duration"]
    cap = data.get("max_duration")
    if cap is not None and len(route) > 0:
        first = route[0]
        departure = max(float(time_windows[0][0]),
                        float(time_windows[first][0]) - float(travel_times[0][first]))
        return current_time - departure <= cap + 1e-6
    return True


def create_greedy_repair_operator(data, cost_cfg=None):
    def greedy_repair(state, rng):
        """
        Inserts the unassigned customers in the best route. If there are no
        feasible insertions, then a new route is created.
        (Bản nhanh: kiểm tra chèn O(1) qua fastinsert, kết quả giống best_insert cũ.)
        Không mở được route mới (state.max_routes) thì khách ở lại request bank.
        """
        rng.shuffle(state.unassigned)
        index = InsertionIndex(state, data, cost_cfg)
        bank = []

        while len(state.unassigned) != 0:
            customer = state.unassigned.pop()
            r, pos = best_insert_fast(customer, index)

            if r is not None:
                index.insert(r, pos, customer)
            elif state.can_open_route():
                index.new_route(customer)
            else:
                bank.append(customer)
        state.unassigned = bank
        return state

    return greedy_repair


def normalize(x, min_val, max_val):
    """Normalization function"""
    if max_val == min_val:
        return 1.0
    return (x - min_val) / (max_val - min_val)


def create_criticality_repair_operator(data, cost_cfg=None):
    min_demand = min(data["demand"])
    max_demand = max(data["demand"])
    width_tw = [(latest - earliest) for earliest, latest in data["time_windows"]][1:]
    depot_dist = data["edge_weight"][0][1:]
    # Sửa 07/12/2026: bản cũ lấy min/max của (tw[1] - tw[0]) = hiệu cửa sổ node 1 và depot,
    # không phải độ rộng cửa sổ của các khách.
    min_tw, max_tw = min(width_tw), max(width_tw)
    min_dist = min(depot_dist)
    max_dist = max(depot_dist)

    def calculate_importance(customer):
        """Calculate customer importance (φi)"""
        # Get demand
        demand = data["demand"][customer]
        time_window = width_tw[customer - 1]
        distance_to_depot = depot_dist[customer - 1]

        # Normalize all indicators
        norm_demand = normalize(demand, min_demand, max_demand)
        # cửa sổ hẹp nhất -> normalize = 0; chặn dưới 0.1 để không chia cho 0 (vd thứ 7: NPP 4 giờ)
        norm_time = 1 / max(normalize(time_window, min_tw, max_tw), 0.1)
        norm_dist = normalize(distance_to_depot, min_dist, max_dist)

        # Calculate importance score
        importance = norm_demand * norm_time + norm_dist
        return importance

    # Pre-calculate and cache importance of all customers
    importance_cache = {
        customer: calculate_importance(customer)
        for customer in range(1, data["dimension"])
    }

    def criticality_repair(state, rng):
        """Repair operation based on customer importance"""
        # Sắp TĂNG dần rồi pop() từ cuối -> khách quan trọng nhất được chèn trước.
        # (Bản cũ sắp giảm dần rồi pop() nên chèn khách ÍT quan trọng nhất trước.)
        sorted_customers = sorted(
            state.unassigned, key=lambda x: importance_cache[x]
        )

        index = InsertionIndex(state, data, cost_cfg)
        state.unassigned = []
        bank = []
        while sorted_customers:
            customer = sorted_customers.pop()

            # epsilon dùng rng của operator (trước đây dùng random toàn cục -> không tái lập được)
            r, pos = best_insert_fast(customer, index, rng=rng, epsilon=0.01)

            if r is not None:
                index.insert(r, pos, customer)
            elif state.can_open_route():
                index.new_route(customer)
            else:
                bank.append(customer)

        state.unassigned = bank
        return state

    return criticality_repair


def create_regret_repair_operator(data, cost_cfg=None):
    """cost_cfg: trọng số objective (fastinsert: Δkm + c_ot·ΔOT + c_s·ΔSPLIT); None = chỉ Δkm.

    Regret-k theo Ropke & Pisinger (2006): với mỗi khách lấy chi phí chèn tốt nhất ở TỪNG route,
    regret = tổng (c_h - c_1), h = 2..k trên k route tốt nhất. Khách có ít hơn k route khả thi được
    ưu tiên (route thiếu tính như chi phí rất lớn). Chỉ mở route mới khi không khách nào chèn được.

    Bản cũ tính regret trên các VỊ TRÍ (thường cùng một route) và khi mọi regret = 0 thì mở route mới
    cho một khách bất kỳ dù khách đó chèn được -> tạo thừa route. Đã sửa cả hai.
    Ma trận best[khách, route] chỉ cập nhật cột của route vừa đổi."""
    dim = data["dimension"]
    if dim <= 21:
        k = 2
    elif dim <= 51:
        k = 3
    else:
        k = 4
    BIG = 1e9                     # chi phí giả cho route không khả thi khi tính regret

    def regret_repair(state, rng):
        index = InsertionIndex(state, data, cost_cfg)
        U = np.array(state.unassigned, dtype=np.int64)
        state.unassigned = []
        if len(U) == 0:
            return state
        R = len(index.idx)
        best = np.full((len(U), max(R, 1)), np.inf)
        bpos = np.zeros((len(U), max(R, 1)), dtype=np.int64)
        for r in range(R):
            best[:, r], bpos[:, r] = index.best_in_route(r, U)
        alive = np.ones(len(U), dtype=bool)

        while alive.any():
            ids = np.flatnonzero(alive)
            B = best[ids][:, :len(index.idx)]
            c1 = B.min(axis=1) if B.shape[1] else np.full(len(ids), np.inf)
            ok = np.isfinite(c1)
            if not ok.any():
                if not state.can_open_route():
                    # hết route được phép: mọi khách còn lại vào request bank
                    state.unassigned = [int(c) for c in U[ids]]
                    break
                # không khách nào chèn được: mở route mới cho khách đầu tiên còn lại
                a = ids[0]
                alive[a] = False
                index.new_route(U[a])
                r = len(index.idx) - 1
                best = np.hstack([best, np.full((len(U), 1), np.inf)])
                bpos = np.hstack([bpos, np.zeros((len(U), 1), dtype=np.int64)])
                rest = np.flatnonzero(alive)
                if len(rest):
                    best[rest, r], bpos[rest, r] = index.best_in_route(r, U[rest])
                continue
            Bf = np.where(np.isfinite(B), B, BIG)
            kk = min(k, Bf.shape[1])
            top = np.sort(Bf, axis=1)[:, :kk]
            regret = (top[:, 1:] - top[:, :1]).sum(axis=1) if kk > 1 else np.zeros(len(ids))
            regret = np.where(ok, regret, -np.inf)
            # regret lớn nhất; hòa thì chi phí chèn nhỏ nhất
            order = np.lexsort((c1, -regret))
            a = ids[order[0]]
            r = int(np.argmin(best[a, :len(index.idx)]))
            index.insert(r, bpos[a, r], U[a])
            alive[a] = False
            rest = np.flatnonzero(alive)
            if len(rest):
                best[rest, r], bpos[rest, r] = index.best_in_route(r, U[rest])
                if index.c_s > 0 and index.group[U[a]] >= 0:
                    # phần khác của cùng khách: ΔSPLIT ở các route khác vừa đổi -> tính lại cả hàng
                    sib = rest[index.group[U[rest]] == index.group[U[a]]]
                    for rr in range(len(index.idx)):
                        if len(sib):
                            best[sib, rr], bpos[sib, rr] = index.best_in_route(rr, U[sib])

        return state

    return regret_repair
