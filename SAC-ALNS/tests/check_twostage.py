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

# Cho phép bấm Run (▶) trong VS Code hoặc chạy "python tests/check_twostage.py" từ bất kỳ thư mục nào:
# thêm thư mục SAC-ALNS vào sys.path và tính đường dẫn mặc định theo vị trí file.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # .../SAC-ALNS
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from alns.vrp.contract import read_yaml
from alns.vrp.real_instances import Library
from alns.vrp import twostage
from alns.vrp.instances import prepare
from alns.vrp.verify import check_solution


def independent_check(orig, data, routes, obj):
    res = check_solution(data, routes, obj, orig=orig)
    assert res["valid"], res["msg"]
    lb = math.ceil(sum(orig["demand"][1:]) / float(data["capacity"]) - 1e-9)
    assert len(routes) >= lb
    return {"N": len(routes), "lb": lb, "splits": res["splits"], "km": round(res["km"], 1),
            "ot": round(res["overtime"], 1)}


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
