"""
Kiểm tra độc lập nghiệm của ALNS hai giai đoạn trên ngày thật (không dùng routing.py để chấm).

    - mỗi khách (customer_key) nhận đủ m³ như dữ liệu gốc (trước khi chia phần);
    - mỗi xe <= 16 m³; mỗi lần ghé bắt đầu phục vụ trong time window; xe về depot trước giờ đóng;
    - thời lượng tuyến <= max_route_duration (D23, 720 phút);
    - 15 phút cố định ở đầu mỗi lần ghé, 2 phút/m³; xe xuất phát vừa kịp khách đầu (D4);
    - km, SPLIT, overtime tính lại khớp với routing.objective_parts;
    - số xe >= cận dưới ceil(tổng m³ / 16).

Chạy (từ thư mục nào cũng được, hoặc bấm Run trong VS Code):
    python SAC-ALNS/tests/check_twostage.py --days 19.09.2026 25.09.2026
    (từ SAC-ALNS: python -m tests.check_twostage --days 19.09.2026 25.09.2026)
"""
import argparse
import math
import os
import sys
from collections import defaultdict

import numpy as np

# Cho phép bấm Run (▶) trong VS Code hoặc chạy "python tests/check_twostage.py" từ bất kỳ thư mục nào:
# thêm thư mục SAC-ALNS vào sys.path và tính đường dẫn mặc định theo vị trí file.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # .../SAC-ALNS
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from alns.vrp.contract import read_yaml
from alns.vrp.real_instances import Library
from alns.vrp.routing import objective_parts
from alns.vrp import twostage
from alns.vrp.instances import prepare


def independent_check(orig, data, routes, obj):
    tt, D, tw = data["travel_times"], data["edge_weight"], data["time_windows"]
    keys = data["customer_key"]
    fixed = 15.0
    # 1. giao đủ hàng theo khách gốc
    want = defaultdict(float)
    for i in range(1, orig["dimension"]):
        want[orig["customer_key"][i]] += float(orig["demand"][i])
    got = defaultdict(float)
    seen = []
    for r in routes:
        for c in r:
            got[keys[c]] += float(data["demand"][c])
            seen.append(c)
    assert sorted(seen) == list(range(1, data["dimension"])), "thiếu / trùng phần"
    for k in want:
        assert abs(want[k] - got[k]) < 1e-6, f"khách {k}: {got[k]} != {want[k]}"
    km = ot = 0.0
    vehicles_of = defaultdict(set)
    for v, r in enumerate(routes):
        assert sum(data["demand"][c] for c in r) <= 16.0 + 1e-6, "quá tải"
        first = r[0]
        t = max(0.0, tw[first][0] - tt[0][first])
        dep = t
        prev = 0
        for c in r:
            t += tt[prev][c]
            km += D[prev][c]
            t = max(t, tw[c][0])
            assert t <= tw[c][1] + 1e-6, f"trễ time window ở node {c}"
            same_visit = prev != 0 and keys[prev] == keys[c]
            # phần thay đổi lấy từ dữ liệu (pipeline làm tròn 0,1 phút), phần cố định tính ở đây
            t += data["service_times"][c] + (0.0 if same_visit else fixed)
            vehicles_of[keys[c]].add(v)
            prev = c
        t += tt[prev][0]
        km += D[prev][0]
        assert t <= tw[0][1] + 1e-6, "về depot trễ"
        ot += max(0.0, t - dep - obj["overtime_after"])
        if data.get("max_duration") is not None:
            assert t - dep <= data["max_duration"] + 1e-6, f"tuyến dài {t - dep:.0f} phút > giới hạn"
    splits = sum(len(v) - 1 for v in vehicles_of.values())
    p = objective_parts(data, routes, obj)
    assert abs(p["distance"] - km) < 1e-6 and abs(p["overtime"] - ot) < 1e-6 and p["splits"] == splits, \
        (p, km, ot, splits)
    lb = math.ceil(sum(orig["demand"][1:]) / 16.0 - 1e-9)
    assert len(routes) >= lb
    return {"N": len(routes), "lb": lb, "splits": splits, "km": round(km, 1), "ot": round(ot, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "..", "Data", "Transcational Data"))
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "alns_contract.yaml"))
    ap.add_argument("--days", nargs="*", default=["19.09.2026", "17.09.2026"])
    ap.add_argument("--phi", type=int, default=2000)
    ap.add_argument("--iters", type=int, default=500)
    a = ap.parse_args()
    cfg = read_yaml(a.config)
    cfg["search"]["stage1"]["phi"] = a.phi
    cfg["search"]["stage1"]["tau"] = min(cfg["search"]["stage1"]["tau"], a.phi)
    cfg["search"]["stage2"]["iterations"] = a.iters
    lib = Library(a.data)
    real = lib.load_real_days()
    for day in a.days:
        orig = real["real_" + day]
        data = prepare(lib, orig, cfg["data"])
        best, info, _ = twostage.solve(data, cfg, seed=0)
        res = independent_check(orig, data, best.routes, cfg["objective"])
        print(f"{day}: OK {res}  (engine: N0 {info['N0']} -> N* {info['N_star']}, {info['sec']} s)")


if __name__ == "__main__":
    main()
