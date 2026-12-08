"""
Routing contract của ALNS: schedule, validator hoàn chỉnh, objective F, SA accept.
Quy ước theo docs/alns.md (D4, D6, D7, D11, D12, D16, D17).

Dữ liệu `data` là dict giống vrptwgenerator / PPO-ALNS:
    dimension, capacity, num_vehicles, demand, time_windows, service_times,
    travel_times, edge_weight, node_coord, depot (=0)
    (tùy chọn) customer_key: list, phần tử 0 là None. Các node cùng customer_key là các phần
    của cùng một khách (chia bắt buộc > 16 m³, D10a); dùng để đếm SPLIT.
Nghiệm là `alns.vrp.CvrptwState` (routes là list các list node, không chứa depot;
unassigned = request bank ở giai đoạn 1).

Thời gian (D4, D6):
    mỗi xe xuất phát lúc  dep = max(mở cửa depot, e_đầu - τ(depot, khách đầu)),
    tức tới khách đầu đúng giờ mở nhận hàng. H_r = giờ về - dep.
    overtime_r = max(0, H_r - overtime_after)   (overtime_after = 480 phút)
    Ràng buộc cứng D23: H_r <= data["max_duration"] (720 phút = 12 giờ; None = không giới hạn).
    Giờ xuất phát muộn hơn không đổi tính khả thi (xe vẫn chờ ở khách đầu),
    nên fastinsert / is_time_feasible (xuất phát tại mở cửa depot) vẫn đúng.
    Thời gian phục vụ (D15) = data["service_fixed"] (15 phút, đầu mỗi lần ghé) + service_times[c]
    (2 phút/m³). Một LẦN GHÉ = các stop liền kề trên một xe có cùng site (D28): site = point_id
    (cùng địa chỉ giao) khi data["site_key"] == "point_id", ngược lại site = customer_key (D20).
    Chỉ tính 15 phút một lần cho mỗi lần ghé. Cùng quy tắc trong fastinsert và
    repairopt.is_time_feasible (service_eff).
    Ràng buộc cứng D28: các stop cùng site trên một xe phải LIỀN NHAU (một lần ghé), xem
    sites_contiguous; SPLIT vẫn đếm theo customer_key.

Objective (D11, D12, D16, D17):
    giai đoạn 2:  F  = c_s·SPLIT + c_d·km + c_ot·OT          (số xe khóa ở N*)
    giai đoạn 1:  F1 = γ·|bank| + c_d·km + c_ot·OT           (không có c_s: tách miễn phí)
    Số xe không nằm trong F; được giảm bằng hai giai đoạn (alns/vrp/twostage.py).

Đây là nguồn duy nhất của các quy tắc routing; GAT và sacd đều import từ đây.
"""
import numpy as np

EPS = 1e-6


def evaluate_schedule(data, routes):
    """Tính lịch trình cho từng route theo quy tắc xuất phát D4."""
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
            # 15 phút cố định chỉ ở đầu mỗi lần ghé (stop liền kề cùng site = một lần ghé, D28)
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
    """Thời gian phục vụ thực của stop c ngay sau prev; group = site_groups(data) (docstring đầu file)."""
    same = prev != 0 and group[c] >= 0 and group[c] == group[prev]
    return data["service_times"][c] + (0.0 if same else data.get("service_fixed", 0.0))


def split_groups(data):
    """Mảng group[i] = mã khách của node i (-1 cho depot / node không có khách chung).
    Lưu lại trong data["_split_group"] để không tính lại."""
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
    """Mảng site[i] của node i (-1 cho depot), D28. data["site_key"] == "point_id": các node cùng
    point_id (cùng địa chỉ giao, kể cả khác customer_key) là một site; ngược lại site = customer_key.
    Mỗi site chứa trọn các phần của một khách (cùng customer_key luôn cùng point_id).
    Lưu trong data["_site_group"]."""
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
    """True nếu mọi site trên route xuất hiện thành một khối liền nhau (D28)."""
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
    """SPLIT = Σ_khách (số xe ghé khách đó − 1). Khách chỉ có 1 node thì luôn 0."""
    group = split_groups(data)
    seen = {}
    for r, route in enumerate(routes):
        for c in route:
            g = group[c]
            if g >= 0:
                seen.setdefault(g, set()).add(r)
    return sum(len(v) - 1 for v in seen.values())


def validate_complete(data, state, max_vehicles=None, allow_bank=False):
    """Kiểm tra nghiệm. Trả (ok, lý_do).
    max_vehicles: số xe tối đa (N* ở giai đoạn 2); None = không giới hạn (D8).
    allow_bank=True (giai đoạn 1): cho phép khách nằm trong request bank (state.unassigned),
    nhưng route + bank phải chứa mỗi khách đúng một lần."""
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
    """Các thành phần của F (stage=2) hoặc F1 (stage=1).
    obj_cfg: split (c_s), distance (c_d), overtime (c_ot), overtime_after (phút), gamma (γ)."""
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
    """F(S) (giai đoạn 2) hoặc F1(S) (giai đoạn 1, tính cả request bank)."""
    return objective_parts(data, state.routes, obj_cfg,
                           n_bank=len(state.unassigned), stage=stage)["objective"]


def sa_accept(delta, temperature, rng):
    """Simulated annealing: luôn nhận nếu delta <= 0."""
    if delta <= 0:
        return True
    return rng.random() < np.exp(-delta / max(temperature, EPS))
