"""
Load the real instances (Data/Transcational Data) and generate new instances from the Library
as `data` dicts that follow the routing contract (alns/vrp/routing.py); shared by ALNS, GAT and DSAC.

Real units are kept: km, minutes (from 00:00 of the delivery day), m³. No [0,1] normalisation.
    capacity        = 16.0 (m³)
    demand[i]       = m³ of node i (after splitting parts above 16 m³)
    time_windows[i] = [start, end] in minutes; depot = [0, 2880]
    service_times   = 2 * m³ (variable part); service_fixed = 15 min added at the START of each visit
                      (routing.service_eff: consecutive parts of one customer on one vehicle = one visit).
                      Unsplit customers: 15 + 2 * m³ as in D15.
    edge_weight     = km (OSRM if available, otherwise haversine * 1.35)
    travel_times    = km / speed * 60; speed set by the DESTINATION customer (night 50, day 30), return to depot by the ORIGIN customer
    node_coord      = coordinates in km (planar projection around the depot), used by GAT
Extra keys (not needed by the operators): point_id, is_retail, customer_key, meta.

The Library is read ONCE into numpy arrays; each instance is a matrix slice (np.ix_),
so generating a few thousand instances takes a few seconds.

Quick use:
    from alns.vrp.real_instances import Library
    lib = Library("../Data/Transcational Data")
    real = lib.load_real_days()                         # {'real_23.09.2026': data, ...}
    gen  = lib.sample(rng, scenario="song_ban_le")      # one generated instance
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

# Generation scenarios. The table below is the OLD one, estimated by hand from all 8 real days (including test days):
#   Mon/Wed: 423–457 retail + 22–36 NPP;  other days: 5–29 retail + 16–35 NPP.
# Since D31 (data.pool_fit_days), the customer-count ranges of "song_ban_le" and "ngay_thuong" are recomputed ONLY from
# the fit days (Library._fit_scenarios); "vua" is an intermediate size for the curriculum, not taken from the data.
SCENARIO_MARGIN = 0.25       # range = [0.75·min, 1.25·max] of the customer counts of fit days in the same weekday group
SCENARIOS = {
    "song_ban_le": {"weekdays": [0, 2], "n_retail": (380, 480), "n_npp": (20, 40)},
    "ngay_thuong": {"weekdays": [1, 3, 4, 5], "n_retail": (5, 35), "n_npp": (15, 40)},
    # intermediate size for the curriculum / GAT pretraining (much cheaper than 450 nodes)
    "vua": {"weekdays": [0, 1, 2, 3, 4], "n_retail": (40, 120), "n_npp": (10, 30)},
}


class Library:

    def __init__(self, data_root, matrix="osrm", fit_days=None):
        """fit_days (D31): list of "dd.mm.yyyy" days used to fit the generator (demand, customer
        frequency, scenario size). None = use all 8 days (leaks into the test set)."""
        self.root = data_root
        self.fit_days = sorted(fit_days) if fit_days else None
        L = os.path.join(data_root, "Library")
        self.inst_dir = os.path.join(data_root, "Instances")
        self.cfg = json.load(open(os.path.join(L, "time_window_config.json"), encoding="utf-8"))

        pts = pd.read_csv(os.path.join(L, "diem_giao_HCM.csv"))
        lat, lng = pts.lat.to_numpy(float), pts.lng.to_numpy(float)
        self.latlng = np.c_[lat, lng]                 # for maps (alns/vrp/outputs.py)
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
            miss = np.isnan(D)                  # build_osrm_library.py leaves NaN for cells not computed
            D[miss] = H[miss]
            self.matrix_source = "osrm" + (" (+%d haversine*%.2f cells)" % (miss.sum(), f) if miss.any() else "")
        else:
            D = H
            self.matrix_source = "haversine*%.2f" % f
        D = np.maximum(D, 0.0)          # OSRM has a few negative values around -4e-4 from rounding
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
        """customers_<day>.csv of the fit days (D31); fit_days = None: all 8 days."""
        out = []
        for f in sorted(glob.glob(os.path.join(self.inst_dir, "customers_*.csv"))):
            day = os.path.basename(f)[len("customers_"):-len(".csv")]
            if self.fit_days is None or day in self.fit_days:
                out.append((day, f))
        if self.fit_days is not None:
            missing = set(self.fit_days) - {d for d, _ in out}
            if missing:
                raise ValueError(f"pool_fit_days contains unknown days: {sorted(missing)}")
        return out

    def _fit_demand(self):
        """Empirical demand distribution per customer_key (split parts merged) from the fit days.
        Each customer's history is kept so generated demand stays close to that customer; unseen customers -> by type."""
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
        """Customer-count range of each scenario. fit_days = None: the old SCENARIOS table. With fit_days (D31): for
        "song_ban_le" / "ngay_thuong", take min/max customer counts of the fit days in the same weekday group, widened by
        SCENARIO_MARGIN on both sides (at least 1). If no fit day falls in the group, keep the old table."""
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
        """D: km matrix of the instance (depot at 0). night: bool (n+1,) per node, night[0] is ignored."""
        t_n, t_d = D / self.v_night * 60.0, D / self.v_day * 60.0
        T = np.where(night[None, :], t_n, t_d)                 # by destination
        T[:, 0] = np.where(night, t_n[:, 0], t_d[:, 0])         # return to depot by origin
        np.fill_diagonal(T, 0.0)
        return T

    def build(self, nodes, meta):
        """nodes: list of dicts {point_id, demand, tw:[s,e], is_retail, customer_key}. The depot is added at 0."""
        pid = np.array([0] + [n["point_id"] for n in nodes], int)
        D = self.D[np.ix_(pid, pid)]
        demand = np.array([0.0] + [n["demand"] for n in nodes])
        tw = np.array([[0.0, 2880.0]] + [n["tw"] for n in nodes], float)
        svc = np.r_[0.0, self.svc_per_m3 * demand[1:]]           # fixed part: service_fixed
        night = np.r_[False, (tw[1:, 0] >= 21 * 60) | (tw[1:, 1] <= 6 * 60)]
        T = self.travel_times(D, night)
        n = len(nodes)
        return {
            "dimension": n + 1,
            "capacity": CAP,
            "num_vehicles": n,                 # unlimited = at most 1 vehicle per node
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
            "service_fixed": float(self.svc_fixed),     # fixed minutes per visit (routing.service_eff)
            "meta": dict(meta, matrix=self.matrix_source, service_mode="variable"),
        }

    # ------------------------------------------------------------ split into parts (D10b)
    def split_cartons(self, data, min_part_m3):
        """D10b: pre-split each NPP/company customer into parts by powers of 2:
            d/2, d/4, ..., d/2^k, d/2^k     (smallest k such that the smallest part <= min_part_m3)
        The parts sum to d. Subsets of the parts give every multiple of d/2^k, so ALNS can load
        any portion of the customer (error <= min_part_m3) onto a vehicle with spare capacity, using only k + 1 nodes per customer
        (equal parts of min_part_m3 would need d / min_part_m3 nodes).
        Parts share customer_key, location and time window. Splitting is free in stage 1 (D16);
        in stage 2 each extra vehicle for a customer costs c_s (SPLIT is counted by customer_key).
        Service time: 2 min/m³ per part, the fixed 15 min only for the first part of each visit
        (routing.service_eff), so an unsplit customer gets exactly 15 + 2·d as in D15.
        Retail customers (median 0.036 m³) are not split. min_part_m3 = None: return data unchanged."""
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
        # keep the pipeline's original service time (already per part m³), drop the fixed part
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
        """Generate one instance from the Library.
        demand_mode: 'khach' = reuse the customer's own historical demand (if any), 'loai' = by customer type.
        weight: 'tan_suat' = customers seen more often in the 8 days are picked more often (+1 smoothing), 'deu' = uniform.
        Customers above 16 m³ are split into ceil(d/16) equal parts (approximates the FFD by delivery order of the real pipeline)."""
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
        """Minimal fields needed to rebuild the instance (a few KB instead of an N×N matrix of a few MB)."""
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
        if spec["meta"].get("service_mode") != "variable":   # old pool: service already includes the fixed 15 min
            svc = svc - self.svc_fixed
        data["service_times"][1:] = svc
        return data

    def write_pool(self, path, n_train=300, n_val=40, seed=0, mix=None, with_real=True):
        """Write pool.json: {instance_id: spec}. Names encode the split: train_*, val_*, test_real_*
        (the 8 real days are only used as test). Reload with load_pool (rebuilds the matrices from the Library)."""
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
        """Load a pool; raise if it was generated with different fit_days than the current Library (D31)."""
        raw = json.load(open(path, encoding="utf-8"))
        if raw.get("fit_days") != self.fit_days:
            raise ValueError(f"{path} was generated with fit_days={raw.get('fit_days')} but the contract has "
                             f"{self.fit_days}: delete the file to regenerate it (python -m alns.vrp.real_instances)")
        return {iid: self.from_spec(sp) for iid, sp in raw["instances"].items()}


def split_by_prefix(instance_ids):
    """Replaces the random make_split: the split comes from the file-name prefix (train_/val_/test_)."""
    out = {"train": [], "val": [], "test": []}
    for iid in sorted(instance_ids):
        for s in out:
            if iid.startswith(s + "_"):
                out[s].append(iid)
                break
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Generate the instance pool from the Library")
    ap.add_argument("--data", default=os.path.join("..", "Data", "Transcational Data"))
    ap.add_argument("--out", default=os.path.join("data", "pool.json"))
    ap.add_argument("--train", type=int, default=300)
    ap.add_argument("--val", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=os.path.join("config", "alns_contract.yaml"),
                    help="read data.pool_fit_days (D31) from the contract")
    ap.add_argument("--fit_days", nargs="*", default=None, help="override pool_fit_days from the contract")
    a = ap.parse_args()
    fit = a.fit_days
    if fit is None and os.path.exists(a.config):
        import yaml
        fit = (yaml.safe_load(open(a.config, encoding="utf-8")).get("data") or {}).get("pool_fit_days")
    lib = Library(a.data, fit_days=fit)
    lib.write_pool(a.out, a.train, a.val, a.seed)
    print("Pool written to", a.out, "| fit_days:", lib.fit_days, "| scenarios:", lib.scenarios)
