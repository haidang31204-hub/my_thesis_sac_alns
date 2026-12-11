"""
Bảng độ nhạy theo c_ot: gom summary.csv của các đợt chạy (mỗi đợt một c_ot, đọc từ config.yaml của đợt),
tính trung bình theo (ngày, c_ot) từng thành phần: số xe, số lần tách, km, phút OT, số tuyến > 480 phút,
thời lượng tuyến dài nhất, F theo c_ot của chính đợt đó, và F quy về c_ot tham chiếu (mặc định 0,5) để so
trên cùng một thước. Chỉ dùng lần chạy hợp lệ (cột valid). Không cần chạy lại gì: mọi cột đã có trong summary.csv.

Chạy (từ thư mục SAC-ALNS):
    python -m sen_anl.compare --runs results/20261208-1502_baseline_A results/20261208-1505_baseline_B \
        results/20261208-1505_baseline_C results/20261208-2303_bu_21 results/20261208-2304_bu_23 \
        results/20261208-2304_bu_25 sen_anl/results/<...>_cot0.1 sen_anl/results/<...>_cot1
-> sen_anl/sensitivity.csv (từng ngày × c_ot) và bảng in ra màn hình.
"""
import argparse
import csv
import os
from collections import defaultdict

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ["N", "splits", "km", "overtime", "n_routes_over_480", "max_duration", "F"]


def read_run(run_dir):
    with open(os.path.join(run_dir, "config.yaml"), encoding="utf-8") as f:
        obj = yaml.safe_load(f)["objective"]
    with open(os.path.join(run_dir, "summary.csv"), encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["valid"] in ("True", "true", "1")]
    return obj, rows


def collect(run_dirs, ref_c_ot):
    """{(ngày, c_ot): {cột: [giá trị từng seed]}}; trùng (ngày, c_ot, seed) giữa các đợt thì lấy đợt sau."""
    seen = {}
    for d in run_dirs:
        obj, rows = read_run(d)
        for r in rows:
            v = {k: float(r[k]) for k in COLS}
            v["F_ref"] = obj["split"] * v["splits"] + obj["distance"] * v["km"] + ref_c_ot * v["overtime"]
            seen[(r["day"], float(obj["overtime"]), int(r["seed"]))] = v
    out = defaultdict(lambda: defaultdict(list))
    for (day, c, _), v in seen.items():
        for k, x in v.items():
            out[(day, c)][k].append(x)
    return out


def day_key(day):
    d, m, y = day.split(".")
    return (y, m, d)


def main():
    ap = argparse.ArgumentParser(description="Bảng độ nhạy theo c_ot")
    ap.add_argument("--runs", nargs="+", required=True, help="thư mục kết quả (results/... hoặc sen_anl/results/...)")
    ap.add_argument("--ref_c_ot", type=float, default=0.5, help="c_ot dùng làm thước chung cho cột F_ref")
    ap.add_argument("--out", default=os.path.join(HERE, "sensitivity.csv"))
    a = ap.parse_args()

    data = collect(a.runs, a.ref_c_ot)
    keys = sorted(data, key=lambda k: (day_key(k[0]), k[1]))
    rows = []
    for day, c in keys:
        v = data[(day, c)]
        row = {"day": day, "c_ot": c, "n_seeds": len(v["F"])}
        for k in COLS + ["F_ref"]:
            row[k] = round(float(np.mean(v[k])), 2)
        row["F_ref_sd"] = round(float(np.std(v["F_ref"])), 2)
        rows.append(row)
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"| Ngày | c_ot | seed | N | Tách | km | OT (phút) | Tuyến > 480 | Tuyến dài nhất | F (c_ot riêng) "
          f"| F quy về c_ot = {a.ref_c_ot:g} |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['day']} | {r['c_ot']:g} | {r['n_seeds']} | {r['N']:g} | {r['splits']:g} | {r['km']:.1f} | "
              f"{r['overtime']:.0f} | {r['n_routes_over_480']:g} | {r['max_duration']:.0f} | {r['F']:.1f} | "
              f"{r['F_ref']:.1f} ± {r['F_ref_sd']:.1f} |")
    print(f"Đã ghi {a.out}")


if __name__ == "__main__":
    main()
