"""
Bản thử nghiệm để hiệu chỉnh c_s và gamma (KHÔNG phải code chính của SAC-ALNS).

Mô hình theo docs/alns.md v1.5:
- Xe 16 m3, không giới hạn số xe, mỗi xe một chuyến.
- Giờ xuất phát = giờ mở của khách đầu - thời gian chạy tới đó.
- tau = km / v * 60; v = 50 km/h tới khách bán lẻ, 30 km/h tới NPP; về nhà máy theo khách vừa giao.
- Phục vụ = 15 + 2 phút/m3 cho mỗi lần ghé. Time window là cửa sổ bắt đầu phục vụ.
- Overtime = max(0, H - 480), H = giờ về - giờ xuất phát. Không có hard cap.
- Chia hàng theo thùng (thể tích thùng trung bình của từng điểm).
- Giai đoạn 1 (Ropke & Pisinger 2006, mục 3.7): bỏ route ít m3 nhất -> request bank ->
  LNS với F1 = gamma*|bank| + F; xếp hết thì bỏ tiếp; không xếp được thì lùi lại.
- Giai đoạn 2: khóa số xe N*, cực tiểu F = c_s*SPLIT + km + 0.5*OT.
Chọn operator: ngẫu nhiên đều (mục đích là hiệu chỉnh trọng số, không phải chọn operator).
"""
import json
import math
import os
import random
import time

import numpy as np

CAP = 16.0
EPS = 1e-9


class Instance:
    def __init__(self, inst_path, lib_dir, alloc_path=None):
        d = json.load(open(inst_path, encoding="utf-8"))
        cs = d["customers"]
        self.name = d["name"]
        self.n = len(cs)
        self.q = np.array([0.0] + [c["demand"] for c in cs])
        self.e = np.array([0.0] + [c["tw"][0] for c in cs])
        self.l = np.array([2880.0] + [c["tw"][1] for c in cs])
        self.retail = np.array([False] + [c["loai_khach"] == "Bán lẻ" for c in cs])
        self.cust_key = [None] + [c["customer_key"] for c in cs]
        pids = [0] + [c["point_id"] for c in cs]
        Dosrm = np.load(os.path.join(lib_dir, "dist_osrm_km.npy"))
        Dhav = np.load(os.path.join(lib_dir, "dist_haversine_km.npy"))
        D = Dosrm[np.ix_(pids, pids)]
        nan = np.isnan(D)
        D[nan] = (Dhav[np.ix_(pids, pids)] * 1.35)[nan]
        self.D = D
        v = np.where(self.retail, 50.0, 30.0)
        T = D / v[None, :] * 60.0          # tới j theo loại của j
        T[:, 0] = D[:, 0] / v * 60.0       # về nhà máy theo khách vừa giao (i)
        self.T = T
        # thể tích một thùng
        self.unit = np.full(self.n + 1, 0.04)
        if alloc_path and os.path.exists(alloc_path):
            import csv
            vol, qty = {}, {}
            with open(alloc_path, encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    i = int(r["customer_id_instance"])
                    vol[i] = vol.get(i, 0) + float(r["Volume_m3"])
                    qty[i] = qty.get(i, 0) + float(r["So_luong"])
            for i in range(1, self.n + 1):
                if qty.get(i, 0) > 0:
                    self.unit[i] = max(vol[i] / qty[i], 1e-4)
        self.lb_vehicles = math.ceil(self.q.sum() / CAP - 1e-9)

    def service(self, x):
        return 15.0 + 2.0 * x


# ----------------------------------------------------------------- route eval
def eval_route(inst, route):
    """route: list of [node, qty]. Trả (ok, km, ot, load)."""
    if not route:
        return True, 0.0, 0.0, 0.0
    load = 0.0
    for v in route:
        load += v[1]
    if load > CAP + 1e-6:
        return False, 0.0, 0.0, load
    T, D = inst.T, inst.D
    first = route[0][0]
    dep = inst.e[first] - T[0, first]
    t = dep
    prev = 0
    km = 0.0
    for node, x in route:
        a = t + T[prev, node]
        b = a if a > inst.e[node] else inst.e[node]
        if b > inst.l[node] + 1e-6:
            return False, 0.0, 0.0, load
        km += D[prev, node]
        t = b + 15.0 + 2.0 * x
        prev = node
    km += D[prev, 0]
    t += T[prev, 0]
    H = t - dep
    return True, km, (H - 480.0 if H > 480.0 else 0.0), load


class Solution:
    def __init__(self, inst, routes):
        self.inst = inst
        self.routes = routes
        self.bank = []          # list of [node, qty]
        self.cache = [eval_route(inst, r) for r in routes]

    def copy(self):
        s = Solution.__new__(Solution)
        s.inst = self.inst
        s.routes = [[list(v) for v in r] for r in self.routes]
        s.bank = [list(v) for v in self.bank]
        s.cache = list(self.cache)
        return s

    def refresh(self, k):
        self.cache[k] = eval_route(self.inst, self.routes[k])

    def drop_empty(self):
        keep = [k for k, r in enumerate(self.routes) if r]
        self.routes = [self.routes[k] for k in keep]
        self.cache = [self.cache[k] for k in keep]

    def km(self):
        return sum(c[1] for c in self.cache)

    def ot(self):
        return sum(c[2] for c in self.cache)

    def splits(self):
        cnt = {}
        for r in self.routes:
            for node, _ in r:
                cnt[node] = cnt.get(node, 0) + 1
        for node, _ in self.bank:
            cnt[node] = cnt.get(node, 0) + 1
        return sum(c - 1 for c in cnt.values())

    def F(self, w):
        return w["c_s"] * self.splits() + self.km() + w["c_ot"] * self.ot()

    def F1(self, w):
        return w["gamma"] * len(self.bank) + self.F(w)

    def n_vehicles(self):
        return sum(1 for r in self.routes if r)


def check(inst, sol):
    """Kiểm tra độc lập: giao đủ hàng, sức chứa, time window."""
    got = np.zeros(inst.n + 1)
    for r in sol.routes:
        ok, km, ot, load = eval_route(inst, r)
        assert ok, "route infeasible"
        nodes = [v[0] for v in r]
        assert len(nodes) == len(set(nodes)), "node visited twice in one route"
        for node, x in r:
            assert x > 0
            got[node] += x
    for node, x in sol.bank:
        got[node] += x
    assert np.allclose(got[1:], inst.q[1:], atol=1e-6), "quantity not conserved"
    return True


# ----------------------------------------------------------------- insertion
def cost_parts(c):
    return c[1], c[2]


def best_whole(inst, sol, node, x, w, exclude=None):
    """Chèn nguyên (node, x): vào vị trí mới, hoặc gộp vào lần ghé sẵn có. Trả (delta, k, pos, merge)."""
    best = (math.inf, None, None, False)
    T = inst.T
    for k, r in enumerate(sol.routes):
        if k == exclude:
            continue
        old_ok, old_km, old_ot, load = sol.cache[k]
        if load + x > CAP + 1e-6:
            continue
        old = old_km + w["c_ot"] * old_ot
        idx = next((i for i, v in enumerate(r) if v[0] == node), None)
        if idx is not None:                       # gộp: không tạo thêm lần chia
            r[idx][1] += x
            ok, km, ot, _ = eval_route(inst, r)
            r[idx][1] -= x
            if ok:
                d = km + w["c_ot"] * ot - old - w["c_s"]   # bớt một lần chia
                if d < best[0]:
                    best = (d, k, idx, True)
            continue
        for pos in range(len(r) + 1):
            r.insert(pos, [node, x])
            ok, km, ot, _ = eval_route(inst, r)
            del r[pos]
            if ok:
                d = km + w["c_ot"] * ot - old
                if d < best[0]:
                    best = (d, k, pos, False)
    return best


def node_present_elsewhere(sol, node):
    return any(v[0] == node for r in sol.routes for v in r)


def apply_insert(sol, node, x, k, pos, merge):
    r = sol.routes[k]
    if merge:
        r[pos][1] += x
    else:
        r.insert(pos, [node, x])
    sol.refresh(k)


def best_partial(inst, sol, node, x, w):
    """Chia (node, x): đặt số thùng tối đa vừa chỗ trống vào một route. Trả (delta, k, pos, xpart)."""
    u = inst.unit[node]
    best = (math.inf, None, None, 0.0)
    for k, r in enumerate(sol.routes):
        if any(v[0] == node for v in r):
            continue
        resid = CAP - sol.cache[k][3]
        cartons = math.floor((resid + 1e-9) / u)
        xp = min(x - u, cartons * u)              # phải để lại ít nhất 1 thùng cho phần còn lại
        if xp < u - 1e-12:
            continue
        old = sol.cache[k][1] + w["c_ot"] * sol.cache[k][2]
        for pos in range(len(r) + 1):
            r.insert(pos, [node, xp])
            ok, km, ot, _ = eval_route(inst, r)
            del r[pos]
            if ok:
                d = km + w["c_ot"] * ot - old
                if d < best[0]:
                    best = (d, k, pos, xp)
    return best


def new_route_cost(inst, node, x, w):
    ok, km, ot, _ = eval_route(inst, [[node, x]])
    return (km + w["c_ot"] * ot) if ok else math.inf


def repair(inst, sol, requests, w, rng, mode, allow_split):
    """
    mode: 'open'  = được mở xe mới (dựng nghiệm ban đầu)
          'bank'  = giai đoạn 1: số xe khóa, không chèn được thì vào bank (phạt gamma)
          'strict'= giai đoạn 2: số xe khóa, không chèn được thì thất bại
    """
    queue = [list(r) for r in requests]
    while queue:
        node, x = queue.pop(0)
        dw, kw, pw, mw = best_whole(inst, sol, node, x, w)
        extra_split = 0 if mw else (1 if node_present_elsewhere(sol, node) else 0)
        cost_whole = dw + w["c_s"] * extra_split if kw is not None else math.inf
        cost_part = math.inf
        if allow_split and x > inst.unit[node] * 1.5:
            dp, kp, pp, xp = best_partial(inst, sol, node, x, w)
            if kp is not None:
                # ước lượng phần còn lại: chèn nguyên ở chỗ tốt nhất khác, hoặc bank/xe mới
                rem = x - xp
                sol.routes[kp].insert(pp, [node, xp]); sol.refresh(kp)
                dr, kr, _, mr = best_whole(inst, sol, node, rem, w)
                del sol.routes[kp][pp]; sol.refresh(kp)
                if kr is None:
                    dr = new_route_cost(inst, node, rem, w) if mode == "open" else (
                        w["gamma"] if mode == "bank" else math.inf)
                cost_part = dp + dr + w["c_s"] * (1 + (1 if node_present_elsewhere(sol, node) else 0))
        cost_new = new_route_cost(inst, node, x, w) if mode == "open" else math.inf
        cost_bank = w["gamma"] if mode == "bank" else math.inf
        best = min(cost_whole, cost_part, cost_new, cost_bank)
        if best == math.inf:
            return False
        if best == cost_whole:
            apply_insert(sol, node, x, kw, pw, mw)
        elif best == cost_part:
            apply_insert(sol, node, xp, kp, pp, False)
            queue.insert(0, [node, x - xp])
        elif best == cost_new:
            sol.routes.append([[node, x]]); sol.cache.append(eval_route(inst, [[node, x]]))
        else:
            sol.bank.append([node, x])
    return True


def merge_requests(reqs):
    m = {}
    for node, x in reqs:
        m[node] = m.get(node, 0.0) + x
    return [[k, v] for k, v in m.items()]


# ----------------------------------------------------------------- destroy
def remove_visits(sol, picks):
    """picks: list of (k, idx). Trả danh sách request."""
    out = []
    by_route = {}
    for k, i in picks:
        by_route.setdefault(k, []).append(i)
    for k, idxs in by_route.items():
        for i in sorted(idxs, reverse=True):
            out.append(sol.routes[k].pop(i))
        sol.refresh(k)
    return out


def all_visits(sol):
    return [(k, i) for k, r in enumerate(sol.routes) for i in range(len(r))]


def d_random(inst, sol, m, rng):
    v = all_visits(sol)
    return remove_visits(sol, rng.sample(v, min(m, len(v))))


def d_worst(inst, sol, m, rng):
    sav = []
    for k, r in enumerate(sol.routes):
        for i, (node, _) in enumerate(r):
            p = r[i - 1][0] if i > 0 else 0
            nx = r[i + 1][0] if i + 1 < len(r) else 0
            sav.append((inst.D[p, node] + inst.D[node, nx] - inst.D[p, nx], k, i))
    sav.sort(reverse=True)
    picks = []
    for _ in range(min(m, len(sav))):
        j = int(len(sav) * rng.random() ** 3)       # ngẫu nhiên hóa như Ropke (p = 3)
        picks.append(sav.pop(j)[1:])
    return remove_visits(sol, picks)


def d_related(inst, sol, m, rng):
    v = all_visits(sol)
    if not v:
        return []
    k0, i0 = rng.choice(v)
    seed = sol.routes[k0][i0][0]
    v.sort(key=lambda ki: inst.D[seed, sol.routes[ki[0]][ki[1]][0]])
    return remove_visits(sol, v[:min(m, len(v))])


def d_route(inst, sol, m, rng):
    ks = [k for k, r in enumerate(sol.routes) if r]
    if not ks:
        return []
    k = min(ks, key=lambda k: (sol.cache[k][3], rng.random())) if rng.random() < 0.5 else rng.choice(ks)
    return remove_visits(sol, [(k, i) for i in range(len(sol.routes[k]))])


DESTROY = [d_random, d_worst, d_related, d_route]


# ----------------------------------------------------------------- LNS core
def lns(inst, sol, w, rng, mode, iters, T0, cooling, allow_split,
        stop_when_bank_empty=False, tau=None):
    """Một lần chạy LNS + SA. Trả (best, stats)."""
    obj = (lambda s: s.F1(w)) if mode == "bank" else (lambda s: s.F(w))
    cur, best = sol, sol.copy()
    f_cur = f_best = obj(cur)
    T = T0
    last_improve_bank, best_bank = 0, len(cur.bank)
    it = 0
    for it in range(1, iters + 1):
        cand = cur.copy()
        nv = sum(len(r) for r in cand.routes)
        m = max(2, min(30, int(nv * rng.uniform(0.1, 0.3))))
        reqs = rng.choice(DESTROY)(inst, cand, m, rng)
        reqs = merge_requests(reqs + cand.bank)
        cand.bank = []
        if rng.random() < 0.5:
            rng.shuffle(reqs)
        else:
            reqs.sort(key=lambda r: -r[1])
        ok = repair(inst, cand, reqs, w, rng, mode, allow_split)
        if ok:
            f_c = obj(cand)
            if f_c < f_cur or rng.random() < math.exp(-(f_c - f_cur) / max(T, 1e-9)):
                cur, f_cur = cand, f_c
                if f_c < f_best - 1e-9:
                    best, f_best = cand.copy(), f_c
        T *= cooling
        if mode == "bank":
            if len(best.bank) < best_bank:
                best_bank, last_improve_bank = len(best.bank), it
            if stop_when_bank_empty and not best.bank:
                break
            if tau and it - last_improve_bank >= tau:
                break
    return best, it


def start_temp(sol, w, pct=0.05):
    """Ropke 3.5: nghiệm tệ hơn 5% được nhận với xác suất 0.5; tính với gamma = 0."""
    return pct * sol.F(w) / math.log(2)


def initial_solution(inst, w, rng):
    sol = Solution(inst, [])
    reqs = [[i, inst.q[i]] for i in range(1, inst.n + 1)]
    reqs.sort(key=lambda r: -r[1])
    repair(inst, sol, reqs, w, rng, "open", allow_split=False)
    return sol


def solve(inst, w, seed, phi1=3000, tau1=300, iters2=2000, free_split_stage1=False):
    rng = random.Random(seed)
    w1 = dict(w, c_s=0.0) if free_split_stage1 else w   # giai đoạn 1: chỉ lo số xe
    t0 = time.time()
    sol = initial_solution(inst, w, rng)
    check(inst, sol)
    N0 = sol.n_vehicles()
    T0 = start_temp(sol, w)
    # ---------------- giai đoạn 1: giảm xe
    best_full = sol.copy()
    used = 0
    while used < phi1 and best_full.n_vehicles() > inst.lb_vehicles:
        trial = best_full.copy()
        ks = [k for k, r in enumerate(trial.routes) if r]
        k = min(ks, key=lambda k: trial.cache[k][3])         # route ít m3 nhất
        trial.bank = [list(v) for v in trial.routes[k]]
        trial.routes[k] = []
        trial.drop_empty()
        res, it = lns(inst, trial, w1, rng, "bank", phi1 - used, T0, 0.999, True,
                      stop_when_bank_empty=True, tau=tau1)
        used += it
        if res.bank:
            break
        res.drop_empty()
        best_full = res
    check(inst, best_full)
    N1 = best_full.n_vehicles()
    s1_split = best_full.splits()
    t1 = time.time() - t0
    # ---------------- giai đoạn 2: khóa số xe
    res2, _ = lns(inst, best_full, w, rng, "strict", iters2, T0 * 0.5, 0.998, True)
    res2.drop_empty()
    check(inst, res2)
    assert res2.n_vehicles() <= N1
    return {
        "N0": N0, "N_star": res2.n_vehicles(), "N_stage1": N1, "lb": inst.lb_vehicles,
        "split_stage1": s1_split, "split": res2.splits(), "km": round(res2.km(), 2),
        "ot": round(res2.ot(), 1), "F": round(res2.F(w), 2), "iters_stage1": used,
        "sec_stage1": round(t1, 1), "sec": round(time.time() - t0, 1),
    }
