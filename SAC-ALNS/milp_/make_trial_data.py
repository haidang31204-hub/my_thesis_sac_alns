"""
Tạo file dữ liệu nhỏ cho MILP từ ngày thật trong Data/ (đã áp contract: chia phần D20, site D28, cap D23).

Chạy từ SAC-ALNS/:
    python -m milp_.make_trial_data
    python -m milp_.make_trial_data --day 19.09.2026 --customers 9 10 11 12 13 --split_min_part 2.0

--customers: số `id` của khách trong Data/Transcational Data/Instances/instance_<ngày>.json (chọn tay vài khách).
--split_min_part: ngưỡng chia phần NPP (contract dùng 0.5; MILP chỉ giải nổi vài phần nên mặc định nới lên 2.0).
File ra tự chứa đủ ma trận km / phút nên run_milp.py không cần Library.
"""
import argparse
import importlib.util
import json
import os

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # SAC-ALNS/


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=os.path.join(ROOT, "..", "Data", "Transcational Data"))
    ap.add_argument("--contract", default=os.path.join(ROOT, "config", "alns_contract.yaml"))
    ap.add_argument("--day", default="19.09.2026")
    ap.add_argument("--customers", type=int, nargs="+", default=[9, 10, 11, 12, 13, 14])
    ap.add_argument("--split_min_part", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    ri = load_module("real_instances", os.path.join(ROOT, "alns", "vrp", "real_instances.py"))
    contract = yaml.safe_load(open(a.contract, encoding="utf-8"))["data"]
    lib = ri.Library(a.data_root, fit_days=contract.get("pool_fit_days"))
    raw = json.load(open(os.path.join(a.data_root, "Instances", f"instance_{a.day}.json"), encoding="utf-8"))
    chosen = [c for c in raw["customers"] if c["id"] in set(a.customers)]
    if len(chosen) != len(set(a.customers)):
        have = sorted(c["id"] for c in raw["customers"])
        raise SystemExit(f"có id không tồn tại trong ngày {a.day}; id hợp lệ: {have}")

    nodes = [{"point_id": c["point_id"], "demand": c["demand"], "tw": c["tw"],
              "is_retail": c["loai_khach"] == "Bán lẻ", "customer_key": c["customer_key"]} for c in chosen]
    data = lib.build(nodes, {"source": "real", "date": raw["date"], "thu": raw["thu"]})
    data["service_times"][1:] = [c["service_min"] - lib.svc_fixed for c in chosen]   # như Library.load_real
    data = lib.split_cartons(data, a.split_min_part)                                   # D20 (ngưỡng nới)

    out = {
        "name": f"trial_{a.day}_n{data['dimension'] - 1}",
        "note": "Tập con của ngày thật; chia phần NPP với ngưỡng split_min_part (contract = 0.5).",
        "source_day": raw["date"], "weekday": raw["thu"],
        "customer_ids": a.customers, "split_min_part_m3": a.split_min_part,
        "matrix": lib.matrix_source,
        "dimension": int(data["dimension"]), "capacity": float(data["capacity"]),
        "service_fixed": float(data["service_fixed"]),
        "max_duration": contract.get("max_route_duration"),
        "site_key": contract.get("site_key"),
        "demand": [float(v) for v in data["demand"]],
        "time_windows": [[float(s), float(e)] for s, e in data["time_windows"]],
        "service_times": [float(v) for v in data["service_times"]],
        "travel_times": np.asarray(data["travel_times"]).round(6).tolist(),
        "edge_weight": np.asarray(data["edge_weight"]).round(6).tolist(),
        "point_id": [int(v) for v in data["point_id"]],
        "is_retail": [bool(v) for v in data["is_retail"]],
        "customer_key": data["customer_key"],
    }
    path = a.out or os.path.join(HERE, f"{out['name']}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    n = out["dimension"] - 1
    print(f"đã ghi {path}: {len(set(out['customer_key'][1:]))} khách -> {n} phần, "
          f"tổng {sum(out['demand']):.2f} m³, ma trận {out['matrix']}")


if __name__ == "__main__":
    main()
