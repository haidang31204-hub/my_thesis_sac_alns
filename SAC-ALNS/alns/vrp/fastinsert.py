"""
Kiểm tra chèn nhanh cho repair operator (thay cho copy route + is_time_feasible O(L) ở mỗi vị trí).

Với mỗi route giữ sẵn:
    fwd_ok[j]   tiền tố 0..j khả thi
    dep[j]      thời điểm rời node j (= max(đến, mở cửa) + phục vụ), depot đầu = D0
    lat[j]      thời điểm bắt đầu phục vụ muộn nhất ở node j để phần sau vẫn khả thi
                (depot cuối: giờ đóng cửa depot)
    suf_ok[j]   hậu tố j.. khả thi về mặt time window (mở cửa <= lat)
Chèn c vào giữa p (vị trí j) và s (vị trí j+1) khả thi khi và chỉ khi
    fwd_ok[j], đến_c = dep[j] + t[p,c] <= đóng_c,
    đến_s = max(đến_c, mở_c) + phục_vụ_c + t[c,s] <= lat[j+1], suf_ok[j+1], tải + d_c <= Q
=> O(1) mỗi vị trí, tính vector hóa trên mọi vị trí và mọi khách cùng lúc.
Cùng quy ước với repairopt.is_time_feasible (xuất phát tại thời điểm 0 = time_windows[0][0]).
Thời gian phục vụ theo routing.service_eff (15 phút cố định ở đầu mỗi lần ghé). Chèn c ngay sau
một stop cùng site (routing.site_groups, D28) thì c không tốn 15 phút; nếu c lại đứng trước một stop
cùng site thì stop đó bớt 15 phút nhưng ở đây bỏ qua (bi quan, an toàn).
Ràng buộc liền khối D28: không chèn stop khác site vào giữa hai stop liền kề cùng site; nếu route đã
có site của c thì c chỉ được chèn sát khối đó (ngay trước, trong, hoặc ngay sau).

Chi phí chèn (07/12/2026, docs/alns.md mục 3):
    cost = Δkm + c_ot · ΔOT + c_s · ΔSPLIT
    ΔOT : trễ ở s là δ = đến_s(mới) − đến_s(cũ); trễ về depot = max(0, δ − tổng thời gian chờ từ s
          về cuối route) (thời gian chờ hấp thụ trễ). Giờ xuất phát theo D4 (tới khách đầu đúng giờ
          mở), nên chèn vào đầu route có thể đổi giờ xuất phát. OT = max(0, thời lượng − 480).
    Thời lượng mới (ret − dep) cũng dùng cho ràng buộc cứng D23: <= data["max_duration"].
    ΔSPLIT: chèn một phần của khách g vào route chưa có g, trong khi g đã có phần trên route khác -> +1.
    cost_cfg = None: chỉ Δkm (như bản cũ).
"""
import numpy as np

from .routing import service_eff, site_groups, split_groups

EPS_CAP = 1e-6


class RouteIndex:
    """Thông tin của một route phục vụ kiểm tra chèn."""

    __slots__ = ("nodes", "dep", "lat", "ok_prefix", "ok_suffix", "load",
                 "arr", "wait_suf", "ret", "start_dep", "ot")

    def __init__(self, route, data, ot_after=480.0):
        tt = data["travel_times"]
        tw = data["time_windows"]
        dem = data["demand"]
        nodes = np.array([0] + list(route) + [0], dtype=np.int64)
        m = len(nodes)
        group = site_groups(data)
        svc = np.zeros(m)                          # thời gian phục vụ thực ở từng vị trí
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
        self.arr = arr                                     # giờ đến từng vị trí (cuối = về depot)
        self.wait_suf = np.cumsum(wait[::-1])[::-1]        # tổng thời gian chờ từ vị trí j về cuối
        self.ret = arr[m - 1]
        if m > 2:
            f = nodes[1]
            self.start_dep = max(float(tw[0][0]), float(tw[f][0]) - float(tt[0][f]))
        else:
            self.start_dep = float(tw[0][0])
        self.ot = max(0.0, self.ret - self.start_dep - ot_after) if m > 2 else 0.0


class InsertionIndex:
    """Chi phí chèn khả thi tốt nhất cho (khách × route); cập nhật lại từng route khi route đó đổi."""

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
        self.max_duration = data.get("max_duration")          # D23 (None = không giới hạn)
        self.dem = np.asarray(data["demand"], dtype=np.float64)
        self.cap = float(data["capacity"])
        cost_cfg = cost_cfg or {}
        self.c_ot = float(cost_cfg.get("overtime", 0.0))
        self.ot_after = float(cost_cfg.get("overtime_after", 480.0))
        # c_s dùng cả ở giai đoạn 1 để repair ưu tiên giữ các phần của một khách trên cùng xe;
        # objective F1 của giai đoạn 1 vẫn không có c_s (D16), nên khi chỉ còn cách tách mới
        # xếp hết bank thì repair vẫn tách.
        self.c_s = float(cost_cfg.get("split", 0.0))
        self.group = split_groups(data)              # khách (SPLIT)
        self.site = site_groups(data)                # lần ghé (D28)
        # số route đang chứa từng khách (để tính ΔSPLIT)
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
        """Các mảng theo vị trí chèn của route r (vị trí j: giữa nodes[j] và nodes[j+1])."""
        ri = self.idx[r]
        m = len(ri.nodes) - 1
        return {"P": ri.nodes[:-1], "S": ri.nodes[1:], "dep": ri.dep, "lat_n": ri.lat[1:],
                "ok": ri.ok_prefix & ri.ok_suffix[1:], "arr_n": ri.arr[1:], "wsuf_n": ri.wait_suf[1:],
                "load": np.full(m, ri.load), "ret": np.full(m, ri.ret),
                "sdep": np.full(m, ri.start_dep), "ot": np.full(m, ri.ot),
                "first": np.arange(m) == 0, "rid": np.full(m, r, dtype=np.int64)}

    def _all_fields(self):
        """Nối các route lại để tính một khách trên MỌI route trong một lần (greedy / criticality)."""
        if self._cat is None:
            parts = [self._fields(r) for r in range(len(self.idx))]
            self._cat = {k: np.concatenate([f[k] for f in parts]) for k in parts[0]}
            self._cat["start"] = np.cumsum([0] + [len(f["P"]) for f in parts[:-1]])
        return self._cat

    def _costs(self, cust, F, in_route, in_site):
        """cost[k, pos] (inf nếu không khả thi) cho khách cust[k] tại mọi vị trí trong F.
        in_route[k, pos]: route của vị trí đã có phần khác của khách cust[k].
        in_site[k, pos]: route của vị trí đã có stop cùng site với cust[k] (D28)."""
        P, S = F["P"][None, :], F["S"][None, :]
        c = cust[:, None]
        sc, sP, sS = self.site[c], self.site[P], self.site[S]
        same_p = (P != 0) & (sc >= 0) & (sc == sP)
        # phục vụ thực của c: 15 phút cố định trừ khi ngay sau một stop cùng site (cùng lần ghé)
        svc_c = self.svc[c] + np.where(same_p, 0.0, self.fixed)
        arr_c = F["dep"][None, :] + self.tt[P, c]
        st_c = np.maximum(arr_c, self.tw_e[c])
        arr_s = st_c + svc_c + self.tt[c, S]
        # D28: không cắt đôi khối cùng site; route đã có site của c thì chỉ chèn sát khối đó
        breaks = (P != 0) & (sP >= 0) & (sP == sS) & (sc != sP)
        same_s = (S != 0) & (sc >= 0) & (sc == sS)
        apart = in_site & ~same_p & ~same_s
        feas = (F["ok"][None, :] & (arr_c <= self.tw_l[c]) & (arr_s <= F["lat_n"][None, :])
                & (F["load"][None, :] + self.dem[c] <= self.cap + EPS_CAP) & ~breaks & ~apart)
        cost = self.ew[P, c] + self.ew[c, S] - self.ew[F["P"], F["S"]][None, :]
        if self.c_ot > 0 or self.max_duration is not None:
            # trễ về depot, sau khi thời gian chờ phía sau đã hấp thụ
            delay = np.maximum(0.0, arr_s - F["arr_n"][None, :])
            ret = F["ret"][None, :] + np.maximum(0.0, delay - F["wsuf_n"][None, :])
            first = np.maximum(self.depot_open, self.tw_e[c] - self.tt[0, c])
            dep = np.where(F["first"][None, :], first, F["sdep"][None, :])   # c đứng đầu: D4
            if self.max_duration is not None:                                # D23: ràng buộc cứng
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
        """cust: mảng khách. Trả (cost[k, n_pos], inf nếu không khả thi)."""
        F = self._fields(r)
        shape = (len(cust), len(F["P"]))
        in_r = np.array([x in self.r_groups[r] for x in self.group[cust]], dtype=bool)[:, None]
        in_s = np.array([x >= 0 and x in self.r_sites[r] for x in self.site[cust]], dtype=bool)[:, None]
        return self._costs(cust, F, np.broadcast_to(in_r, shape), np.broadcast_to(in_s, shape))

    def best_each_route(self, customer):
        """Một khách trên mọi route: (chi phí tốt nhất, vị trí) theo từng route."""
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
        """(chi phí tốt nhất, vị trí) cho mỗi khách trong route r; vị trí nhỏ nhất nếu bằng nhau."""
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
    """Giống repairopt.best_insert: duyệt route theo thứ tự, lấy vị trí rẻ nhất khả thi trong route,
    chỉ nhận route sau nếu rẻ hơn hẳn; với xác suất epsilon dừng ngay khi vừa cải thiện.
    Trả (route_idx, pos) hoặc (None, None)."""
    if not index.idx:
        return None, None
    costs, poss = index.best_each_route(customer)       # tính mọi route một lần (vector hóa)
    best_cost, best_r, best_p = np.inf, None, None
    for r in range(len(costs)):
        if costs[r] < best_cost:
            best_cost, best_r, best_p = costs[r], r, int(poss[r])
            if epsilon > 0 and rng is not None and rng.random() < epsilon:
                break
    return best_r, best_p
