"""
Nạp instance thật (Data/Transcational Data) và sinh instance mới từ Library
thành `data` dict đúng routing contract (alns/vrp/routing.py), dùng chung cho ALNS, GAT, DSAC.

Đơn vị giữ nguyên thực tế: km, phút (tính từ 00:00 ngày giao), m³. Không chuẩn hóa về [0,1].
    capacity        = 16.0 (m³)
    demand[i]       = m³ của node i (sau khi chia phần > 16 m³)
    time_windows[i] = [start, end] phút; depot = [0, 2880]
    service_times   = 2 * m³ (phần thay đổi); service_fixed = 15 phút cộng ở ĐẦU mỗi lần ghé
                      (routing.service_eff: các phần liền kề của cùng khách trên một xe = một lần ghé).
                      Khách không bị chia: 15 + 2 * m³ như D15.
    edge_weight     = km (OSRM nếu có, nếu không haversine * 1.35)
    travel_times    = km / tốc độ * 60; tốc độ theo khách ĐẾN (đêm 50, ngày 30), về depot theo khách ĐI
    node_coord      = toạ độ km (chiếu phẳng quanh depot), dùng cho GAT
Các khóa thêm (không bắt buộc cho operator): point_id, is_retail, customer_key, meta.

Library được đọc MỘT lần thành mảng numpy; mỗi instance chỉ là một phép cắt ma trận (np.ix_),
nên sinh vài nghìn instance mất vài giây.

Dùng nhanh:
    from alns.vrp.real_instances import Library
    lib = Library("../Data/Transcational Data")
    real = lib.load_real_days()                         # {'real_23.09.2026': data, ...}
    gen  = lib.sample(rng, scenario="song_ban_le")      # một instance sinh
    lib.write_pool("data/pool.json", n_train=300, n_val=40, seed=0)
    inst = lib.load_pool("data/pool.json")              # {instance_id: data}
"""
import datetime
import glob
import json
import math
import os
import pickle

import numpy as np
import pandas as pd

THU = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"]
CAP = 16.0

# Kịch bản sinh. Bảng dưới là bản CŨ, ước lượng tay từ cả 8 ngày thật (kể cả ngày test):
#   T2/T4: 423–457 bán lẻ + 22–36 NPP;  ngày khác: 5–29 bán lẻ + 16–35 NPP.
# Từ D31 (data.pool_fit_days), khoảng số khách của "song_ban_le" và "ngay_thuong" tính lại CHỈ từ các
# ngày fit (Library._fit_scenarios); "vua" là cỡ trung gian cho curriculum, không lấy từ dữ liệu.
SCENARIO_MARGIN = 0.25       # khoảng = [0,75·min, 1,25·max] số khách của các ngày fit cùng nhóm thứ
SCENARIOS = {
    "song_ban_le": {"weekdays": [0, 2], "n_retail": (380, 480), "n_npp": (20, 40)},
    "ngay_thuong": {"weekdays": [1, 3, 4, 5], "n_retail": (5, 35), "n_npp": (15, 40)},
    # cỡ trung gian cho curriculum / pretrain GAT (rẻ hơn nhiều so với 450 node)
    "vua": {"weekdays": [0, 1, 2, 3, 4], "n_retail": (40, 120), "n_npp": (10, 30)},
}


class Library:

    def __init__(self, data_root, matrix="osrm", fit_days=None):
        """fit_days (D31): danh sách ngày "dd.mm.yyyy" dùng để ước lượng bộ sinh (nhu cầu, tần suất
        khách, quy mô kịch bản). None = dùng cả 8 ngày (cách cũ, rò rỉ sang tập test)."""
        self.root = data_root
        self.fit_days = sorted(fit_days) if fit_days else None
        L = os.path.join(data_root, "Library")
        self.inst_dir = os.path.join(data_root, "Instances")
        self.cfg = json.load(open(os.path.join(L, "time_window_config.json"), encoding="utf-8"))

        pts = pd.read_csv(os.path.join(L, "diem_giao_HCM.csv"))
        lat, lng = pts.lat.to_numpy(float), pts.lng.to_numpy(float)
        self.latlng = np.c_[lat, lng]                 # để vẽ bản đồ (alns/vrp/outputs.py)
        R = 6371.0
        lat0 = math.radians(lat[0])
        self.coord_km = np.c_[R * np.radians(lng - lng[0]) * math.cos(lat0),
                              R * np.radians(lat - lat[0])]

        osrm = os.path.join(L, "dist_osrm_km.npy")
        f = self.cfg["thoi_gian_chay"]["he_so_duong_vong_khi_dung_haversine"]
        H = np.load(os.path.join(L, "dist_haversine_km.npy")).astype(np.float64) * f
        if matrix == "osrm" and os.path.exists(osrm):
            D = np.load(osrm).astype(np.float64)
            n = min(len(D), len(H))
            D, H = D[:n, :n], H[:n, :n]
            miss = np.isnan(D)                  # build_osrm_library.py để NaN cho ô chưa tính
            D[miss] = H[miss]
            self.matrix_source = "osrm" + (" (+%d ô haversine*%.2f)" % (miss.sum(), f) if miss.any() else "")
        else:
            D = H
            self.matrix_source = "haversine*%.2f" % f
        D = np.maximum(D, 0.0)          # OSRM có vài giá trị âm cỡ -4e-4 do làm tròn
        np.fill_diagonal(D, 0.0)
        self.D = D

        kh = pd.read_csv(os.path.join(L, "khach_hang_HCM.csv"),
                         dtype={"customer_id": str, "customer_key": str})
        self.keys = kh.customer_key.to_numpy()
        self.key_point = kh.point_id.to_numpy(int)
        self.key_retail = (kh.loai_khach == "Bán lẻ").to_numpy()
        self.key_idx = {k: i for i, k in enumerate(self.keys)}

        tw = pd.read_csv(os.path.join(L, "time_window_tuan.csv"), dtype={"customer_key": str})
        self.tw_week = np.full((len(self.keys), 7, 2), np.nan)
        ii = tw.customer_key.map(self.key_idx).to_numpy()
        ok = ~pd.isna(ii)
        self.tw_week[ii[ok].astype(int), tw.thu_so.to_numpy(int)[ok]] = \
            tw[["tw_start_min", "tw_end_min"]].to_numpy(float)[ok]

        st = self.cfg["service_time"]
        self.svc_fixed, self.svc_per_m3 = st["co_dinh_phut"], st["phut_moi_m3"]
        sp = self.cfg["thoi_gian_chay"]
        self.v_night, self.v_day = sp["km_h_ban_dem"], sp["km_h_ban_ngay"]
        self._fit_demand()
        self.scenarios = self._fit_scenarios()

    # ------------------------------------------------------------ demand
    def _day_files(self):
        """customers_<ngày>.csv của các ngày fit (D31); fit_days = None: cả 8 ngày."""
        out = []
        for f in sorted(glob.glob(os.path.join(self.inst_dir, "customers_*.csv"))):
            day = os.path.basename(f)[len("customers_"):-len(".csv")]
            if self.fit_days is None or day in self.fit_days:
                out.append((day, f))
        if self.fit_days is not None:
            missing = set(self.fit_days) - {d for d, _ in out}
            if missing:
                raise ValueError(f"pool_fit_days có ngày không tồn tại: {sorted(missing)}")
        return out

    def _fit_demand(self):
        """Phân phối nhu cầu thực nghiệm theo customer_key (gộp các phần đã chia) từ các ngày fit.
        Giữ lịch sử từng khách để sinh nhu cầu sát với khách đó; khách chưa xuất hiện -> lấy theo loại."""
        rows = []
        self.day_counts = {}
        for day, f in self._day_files():
            c = pd.read_csv(f, dtype={"customer_key": str})
            g = c.groupby(["customer_key", "loai_khach"]).demand_m3.sum().reset_index()
            rows.append(g)
            wd = datetime.datetime.strptime(day, "%d.%m.%Y").weekday()
            self.day_counts[day] = (wd, int((g.loai_khach == "Bán lẻ").sum()), int((g.loai_khach != "Bán lẻ").sum()))
        d = pd.concat(rows) if rows else pd.DataFrame(columns=["customer_key", "loai_khach", "demand_m3"])
        self.demand_pool = {
            True: d[d.loai_khach == "Bán lẻ"].demand_m3.to_numpy(float),
            False: d[d.loai_khach != "Bán lẻ"].demand_m3.to_numpy(float),
        }
        self.demand_hist = d.groupby("customer_key").demand_m3.apply(lambda s: s.to_numpy(float)).to_dict()
        seen = d.groupby("customer_key").size()
        self.key_freq = np.array([seen.get(k, 0) for k in self.keys], float)

    def _fit_scenarios(self):
        """Khoảng số khách mỗi kịch bản. fit_days = None: bảng SCENARIOS cũ. Có fit_days (D31): với
        "song_ban_le" / "ngay_thuong", lấy min/max số khách của các ngày fit cùng nhóm thứ, nới
        SCENARIO_MARGIN hai phía (tối thiểu 1). Không có ngày fit nào trong nhóm thì giữ bảng cũ."""
        sc = {k: dict(v) for k, v in SCENARIOS.items()}
        if self.fit_days is None:
            return sc
        for name in ("song_ban_le", "ngay_thuong"):
            days = [v for v in self.day_counts.values() if v[0] in sc[name]["weekdays"]]
            if not days:
                continue
            for j, col in ((1, "n_retail"), (2, "n_npp")):
                lo, hi = min(d[j] for d in days), max(d[j] for d in days)
                sc[name][col] = (max(1, int(math.floor((1 - SCENARIO_MARGIN) * lo))),
                                 int(math.ceil((1 + SCENARIO_MARGIN) * hi)))
        return sc

    def _draw_demand(self, key, retail, rng, mode):
        if mode == "khach" and key in self.demand_hist:
            return float(rng.choice(self.demand_hist[key]))
        pool = self.demand_pool[retail]
        return float(rng.choice(pool)) if len(pool) else (0.05 if retail else 8.0)

    # ------------------------------------------------------------ build
    def travel_times(self, D, night):
        """D: ma trận km của instance (depot ở 0). night: bool (n+1,) theo node, night[0] bỏ qua."""
        t_n, t_d = D / self.v_night * 60.0, D / self.v_day * 60.0
        T = np.where(night[None, :], t_n, t_d)                 # theo điểm đến
        T[:, 0] = np.where(night, t_n[:, 0], t_d[:, 0])         # về depot theo điểm đi
        np.fill_diagonal(T, 0.0)
        return T

    def build(self, nodes, meta):
        """nodes: list dict {point_id, demand, tw:[s,e], is_retail, customer_key}. Depot tự thêm ở 0."""
        pid = np.array([0] + [n["point_id"] for n in nodes], int)
        D = self.D[np.ix_(pid, pid)]
        demand = np.array([0.0] + [n["demand"] for n in nodes])
        tw = np.array([[0.0, 2880.0]] + [n["tw"] for n in nodes], float)
        svc = np.r_[0.0, self.svc_per_m3 * demand[1:]]           # phần cố định: service_fixed
        night = np.r_[False, (tw[1:, 0] >= 21 * 60) | (tw[1:, 1] <= 6 * 60)]
        T = self.travel_times(D, night)
        n = len(nodes)
        return {
            "dimension": n + 1,
            "capacity": CAP,
            "num_vehicles": n,                 # không giới hạn = tối đa 1 xe / node
            "max_travel_time": 2880.0,
            "depot": 0,
            "demand": demand,
            "time_windows": tw,
            "service_times": svc,
            "travel_times": T,
            "edge_weight": D,
            "node_coord": self.coord_km[pid],
            "latlng": self.latlng[pid],
            "point_id": pid,
            "is_retail": np.r_[False, [bool(x["is_retail"]) for x in nodes]],
            "customer_key": [None] + [x["customer_key"] for x in nodes],
            "service_fixed": float(self.svc_fixed),     # phút cố định / lần ghé (routing.service_eff)
            "meta": dict(meta, matrix=self.matrix_source, service_mode="variable"),
        }

    # ------------------------------------------------------------ chia theo thùng (D10b)
    def split_cartons(self, data, min_part_m3):
        """D10b: chia trước mỗi khách NPP/Công ty thành các phần theo lũy thừa 2:
            d/2, d/4, ..., d/2^k, d/2^k     (k nhỏ nhất để phần nhỏ nhất <= min_part_m3)
        Tổng các phần = d. Một tập con các phần cho mọi bội số của d/2^k, nên ALNS xếp được
        một phần bất kỳ của khách (sai số <= min_part_m3) lên xe còn chỗ, chỉ với k + 1 node / khách
        (chia đều thành phần min_part_m3 thì cần d / min_part_m3 node).
        Các phần cùng customer_key, vị trí, time window. Giai đoạn 1 tách miễn phí (D16);
        giai đoạn 2 mỗi xe thêm của một khách tốn c_s (SPLIT đếm theo customer_key).
        Thời gian phục vụ: 2 phút/m³ cho mỗi phần, 15 phút cố định chỉ tính ở phần đầu của mỗi lần ghé
        (routing.service_eff), nên khách không bị tách có đúng 15 + 2·d như D15.
        Bán lẻ (trung vị 0,036 m³) không chia. min_part_m3 = None: trả nguyên data."""
        if not min_part_m3:
            return data
        n = data["dimension"] - 1
        nodes, service = [], []
        for i in range(1, n + 1):
            d = float(data["demand"][i])
            node = {"point_id": int(data["point_id"][i]), "tw": [float(x) for x in data["time_windows"][i]],
                    "is_retail": bool(data["is_retail"][i]), "customer_key": data["customer_key"][i]}
            k = 0
            if not node["is_retail"] and d > min_part_m3:
                k = max(1, math.ceil(math.log2(d / min_part_m3) - 1e-9))
            sizes = [d] if k == 0 else [d / 2 ** j for j in range(1, k + 1)] + [d / 2 ** k]
            for q in sizes:
                nodes.append(dict(node, demand=q))
                service.append(float(data["service_times"][i]) * q / d if d > 0 else 0.0)
        out = self.build(nodes, dict(data["meta"], split_min_part_m3=min_part_m3, n_before_split=n))
        out["service_times"][1:] = service
        return out

    # ------------------------------------------------------------ real days
    def load_real(self, path):
        inst = json.load(open(path, encoding="utf-8"))
        nodes = [{"point_id": c["point_id"], "demand": c["demand"], "tw": c["tw"],
                  "is_retail": c["loai_khach"] == "Bán lẻ", "customer_key": c["customer_key"]}
                 for c in inst["customers"]]
        data = self.build(nodes, {"source": "real", "date": inst["date"], "thu": inst["thu"]})
        # giữ service time gốc của pipeline (đã tính theo m³ của phần), bỏ phần cố định
        data["service_times"][1:] = [c["service_min"] - self.svc_fixed for c in inst["customers"]]
        return data

    def load_real_days(self):
        out = {}
        for f in sorted(glob.glob(os.path.join(self.inst_dir, "instance_*.json"))):
            d = os.path.basename(f)[len("instance_"):-len(".json")]
            out["real_" + d] = self.load_real(f)
        return out

    # ------------------------------------------------------------ generator
    def sample(self, rng, scenario="ngay_thuong", n_retail=None, n_npp=None, weekday=None,
               demand_mode="khach", weight="tan_suat", allow_shared=True):
        """Sinh 1 instance từ Library.
        demand_mode: 'khach' = lấy lại nhu cầu lịch sử của chính khách (nếu có), 'loai' = theo loại khách.
        weight: 'tan_suat' = khách xuất hiện nhiều trong 8 ngày được chọn nhiều hơn (+1 làm trơn), 'deu' = đều.
        Khách > 16 m³ được chia thành ceil(d/16) phần bằng nhau (xấp xỉ FFD theo DO của pipeline thật)."""
        sc = self.scenarios[scenario]
        wd = int(rng.choice(sc["weekdays"])) if weekday is None else weekday
        n_retail = int(rng.integers(*sc["n_retail"], endpoint=True)) if n_retail is None else n_retail
        n_npp = int(rng.integers(*sc["n_npp"], endpoint=True)) if n_npp is None else n_npp

        open_ = ~np.isnan(self.tw_week[:, wd, 0])
        picks = []
        for retail, k in ((True, n_retail), (False, n_npp)):
            cand = np.flatnonzero(open_ & (self.key_retail == retail))
            if not allow_shared:
                _, first = np.unique(self.key_point[cand], return_index=True)
                cand = cand[np.sort(first)]
            k = min(k, len(cand))
            w = self.key_freq[cand] + 1.0 if weight == "tan_suat" else np.ones(len(cand))
            picks += list(rng.choice(cand, size=k, replace=False, p=w / w.sum()))

        nodes = []
        for i in picks:
            key, retail = self.keys[i], bool(self.key_retail[i])
            d = self._draw_demand(key, retail, rng, demand_mode)
            parts = max(1, math.ceil(d / CAP - 1e-9))
            for _ in range(parts):
                nodes.append({"point_id": int(self.key_point[i]), "demand": d / parts,
                              "tw": self.tw_week[i, wd].tolist(), "is_retail": retail,
                              "customer_key": key})
        return self.build(nodes, {"source": "sinh", "scenario": scenario, "thu": THU[wd],
                                  "n_retail": n_retail, "n_npp": n_npp})

    # ------------------------------------------------------------ pool
    def spec(self, data):
        """Phần tối thiểu để dựng lại instance (vài KB thay vì ma trận N×N vài MB)."""
        n = data["dimension"]
        return {"nodes": [{"point_id": int(data["point_id"][i]), "demand": float(data["demand"][i]),
                           "tw": [float(x) for x in data["time_windows"][i]],
                           "is_retail": bool(data["is_retail"][i]), "customer_key": data["customer_key"][i]}
                          for i in range(1, n)],
                "service": [float(x) for x in data["service_times"][1:]],
                "meta": data["meta"]}

    def from_spec(self, spec):
        data = self.build(spec["nodes"], spec["meta"])
        svc = np.asarray(spec["service"], dtype=float)
        if spec["meta"].get("service_mode") != "variable":   # pool cũ: service đã gồm 15 phút cố định
            svc = svc - self.svc_fixed
        data["service_times"][1:] = svc
        return data

    def write_pool(self, path, n_train=300, n_val=40, seed=0, mix=None, with_real=True):
        """Ghi pool.json: {instance_id: spec}. Tên mã hóa split: train_*, val_*, test_real_*
        (8 ngày thật chỉ dùng làm test). Nạp lại bằng load_pool (dựng ma trận từ Library)."""
        mix = mix or {"song_ban_le": 0.4, "ngay_thuong": 0.3, "vua": 0.3}
        rng = np.random.default_rng(seed)
        names = list(mix)
        p = np.array([mix[k] for k in names], float); p /= p.sum()
        pool = {}
        for split, n in (("train", n_train), ("val", n_val)):
            for i in range(n):
                sc = names[int(rng.choice(len(names), p=p))]
                pool[f"{split}_{sc}_{i:04d}"] = self.spec(self.sample(rng, scenario=sc))
        if with_real:
            for name, data in self.load_real_days().items():
                pool[f"test_{name}"] = self.spec(data)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"seed": seed, "mix": mix, "matrix": self.matrix_source,
                       "fit_days": self.fit_days, "scenarios": self.scenarios, "instances": pool},
                      f, ensure_ascii=False)
        return path

    def load_pool(self, path):
        """Nạp pool; báo lỗi nếu pool sinh với fit_days khác Library hiện tại (D31)."""
        raw = json.load(open(path, encoding="utf-8"))
        if raw.get("fit_days") != self.fit_days:
            raise ValueError(f"{path} sinh với fit_days={raw.get('fit_days')} nhưng contract là "
                             f"{self.fit_days}: xóa file để sinh lại (python -m alns.vrp.real_instances)")
        return {iid: self.from_spec(sp) for iid, sp in raw["instances"].items()}


def split_by_prefix(instance_ids):
    """Thay make_split ngẫu nhiên: split lấy theo tiền tố tên file (train_/val_/test_)."""
    out = {"train": [], "val": [], "test": []}
    for iid in sorted(instance_ids):
        for s in out:
            if iid.startswith(s + "_"):
                out[s].append(iid)
                break
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Sinh pool instance từ Library")
    ap.add_argument("--data", default=os.path.join("..", "Data", "Transcational Data"))
    ap.add_argument("--out", default=os.path.join("data", "pool.json"))
    ap.add_argument("--train", type=int, default=300)
    ap.add_argument("--val", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=os.path.join("config", "alns_contract.yaml"),
                    help="đọc data.pool_fit_days (D31) từ contract")
    ap.add_argument("--fit_days", nargs="*", default=None, help="ghi đè pool_fit_days của contract")
    a = ap.parse_args()
    fit = a.fit_days
    if fit is None and os.path.exists(a.config):
        import yaml
        fit = (yaml.safe_load(open(a.config, encoding="utf-8")).get("data") or {}).get("pool_fit_days")
    lib = Library(a.data, fit_days=fit)
    lib.write_pool(a.out, a.train, a.val, a.seed)
    print("Đã ghi pool vào", a.out, "| fit_days:", lib.fit_days, "| kịch bản:", lib.scenarios)
