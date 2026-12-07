"""
Vẽ thử các chart báo cáo từ kết quả ALNS (docs/alns.md mục 9.5), để kiểm tra đầu ra đủ dữ liệu.

    python plot_results.py --summary results/baseline_real.csv --out results/figures

Đọc results/<tên>.csv, <tên>_routes.csv, <tên>_stops.csv và results/runs/*.json, vẽ:
    1_tong_hop.png      số xe / km / overtime / số lần tách theo ngày (trung bình ± độ lệch seed)
    2_hoi_tu_<ngày>.png F_best và F_current theo vòng (giai đoạn 2), mỗi seed một đường
    3_operator.png      tần suất và kết quả từng destroy / repair / degree (giai đoạn 2, cộng mọi lần chạy)
    4_tuyen.png         % tải và thời lượng tuyến theo ngày
    5_ban_do_<ngày>.png bản đồ tuyến (seed 0)
    6_gantt_<ngày>.png  giờ giao theo xe (seed 0)
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=os.path.join("results", "baseline_real.csv"))
    ap.add_argument("--out", default=os.path.join("results", "figures"))
    a = ap.parse_args()
    stem = a.summary[:-4]
    os.makedirs(a.out, exist_ok=True)
    S = pd.read_csv(a.summary)
    R = pd.read_csv(stem + "_routes.csv")
    P = pd.read_csv(stem + "_stops.csv")
    runs_dir = os.path.join(os.path.dirname(os.path.abspath(a.summary)), "runs")
    runs = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(runs_dir, "*.json")))]
    runs = [r for r in runs if r["meta"]["instance"] in set(S.instance)]

    # 1. tổng hợp theo ngày
    g = S.groupby("day")[["N", "km", "overtime", "splits"]].agg(["mean", "std"]).fillna(0)
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.5))
    for ax, col in zip(axs, ["N", "km", "overtime", "splits"]):
        ax.bar(g.index, g[(col, "mean")], yerr=g[(col, "std")], capsize=3)
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "1_tong_hop.png"), dpi=120)
    plt.close(fig)

    # 2. hội tụ
    for day in sorted(S.day.unique()):
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for r in runs:
            if r["meta"]["day"] != day:
                continue
            t = pd.DataFrame(r["stage2"]["trace"])
            ax.plot(t["iter"], t["F_best"], label=f"best seed {r['meta']['seed']}")
            ax.plot(t["iter"], t["F_current"], alpha=0.3)
        ax.set_xlabel("vòng (giai đoạn 2)")
        ax.set_ylabel("F")
        ax.set_title(f"Hội tụ {day}")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"2_hoi_tu_{day}.png"), dpi=120)
        plt.close(fig)

    # 3. operator (giai đoạn 2)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    for ax, kind in zip(axs, ["destroy", "repair", "degree"]):
        tot = {}
        for r in runs:
            for name, c in r["stage2"]["operators"][kind].items():
                tot.setdefault(name, {k: 0 for k in c})
                for k, v in c.items():
                    tot[name][k] += v
        df = pd.DataFrame(tot).T[["best", "better", "accepted", "rejected", "failed"]]
        df.plot.barh(stacked=True, ax=ax, legend=(kind == "degree"))
        ax.set_title(kind)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "3_operator.png"), dpi=120)
    plt.close(fig)

    # 4. tuyến theo ngày
    fig, axs = plt.subplots(1, 2, figsize=(14, 4))
    R.boxplot(column="load_pct", by="day", ax=axs[0], rot=60)
    R.boxplot(column="duration", by="day", ax=axs[1], rot=60)
    axs[1].axhline(480, ls="--", c="r")
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "4_tuyen.png"), dpi=120)
    plt.close(fig)

    # 5, 6. bản đồ và Gantt (seed 0)
    for day in sorted(P.day.unique()):
        p = P[(P.day == day) & (P.seed == P[P.day == day].seed.min())]
        fig, ax = plt.subplots(figsize=(6, 6))
        for rid, q in p.groupby("route_id"):
            ax.plot(q.lng, q.lat, "-o", ms=2, lw=0.8)
        ax.set_title(f"Tuyến {day}")
        fig.savefig(os.path.join(a.out, f"5_ban_do_{day}.png"), dpi=120)
        plt.close(fig)
        r = R[(R.day == day) & (R.seed == R[R.day == day].seed.min())]
        fig, ax = plt.subplots(figsize=(9, 0.3 * len(r) + 1))
        for i, x in enumerate(r.itertuples()):
            ax.barh(i, x.duration, left=x.departure, color="tab:red" if x.type == "retail" else "tab:blue")
        ax.set_xlabel("phút từ 00:00")
        ax.set_ylabel("xe")
        ax.set_title(f"Giờ chạy theo xe {day} (xanh: NPP, đỏ: bán lẻ)")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"6_gantt_{day}.png"), dpi=120)
        plt.close(fig)
    print("Đã vẽ vào", a.out)


if __name__ == "__main__":
    main()
