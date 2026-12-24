"""
Two box plots comparing the methods (English labels, for the thesis).

    # from the SAC-ALNS folder
    python -m Visualize.thesis_boxplots                                  # both figures
    python -m Visualize.thesis_boxplots --days 25.09.2026 24.09.2026 --seed 1

1. box_F_gap (Figure 5.1): F gap to roulette (%), 40 pairs (8 days x 5 seeds), final cost.
   The means are checked against the "Gap" column of Table 5.2; if they differ, nothing is drawn.
2. box_routes_seed<k> (Figure 5.2): every route of one solution, by default 23.09 (many routes) and 19.09 (few), seed 0.

Figure 2: each point is one vehicle (one row of routes.csv), each box is the vehicles of one method for the same (day, seed).
Box: quartiles 1 and 3, middle line: median, whiskers: 1.5 IQR, diamond: mean.
A (day, seed) has only ONE F per method, so figure 2 says nothing about F; F is printed to the screen.
"""
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Visualize.common import ROOT, thesis_dir      # noqa: E402
from Visualize.thesis_figures import RUNS, BLACK, GREY, AQUA, ORANGE, VIOLET      # noqa: E402

METHODS = [("roulette", "Roulette", BLACK), ("ran", "RAN", GREY), ("s0", "DSAC", AQUA),
           ("frozen", "Frozen\nGAT", ORANGE), ("e300", "E2E\n300k", VIOLET)]
GAPS = [("ran", "RAN", GREY, 0.47), ("s0", "DSAC, seed 0", AQUA, 0.57), ("s1", "DSAC, seed 1", AQUA, -0.08),
        ("s2", "DSAC, seed 2", AQUA, 0.55), ("frozen", "Frozen GAT", ORANGE, 8.07), ("e100", "E2E GAT, 100k", VIOLET, 0.46),
        ("e200", "E2E GAT, 200k", VIOLET, 0.44), ("e300", "E2E GAT, 300k", VIOLET, 0.44)]     # mean gap: Table 5.2
HELD_OUT = ("19.09.2026", "23.09.2026", "25.09.2026")
MEASURES = [("km", "Distance per route (km)"), ("duration", "Duration per route (min)"), ("load_m3", "Load per route (m³)")]
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def rows(results, folders, name, day, seed):
    """Rows of (day, seed) in routes.csv or summary.csv; they must be in exactly one folder."""
    found = []
    for folder in folders:
        path = os.path.join(results, folder, name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8-sig") as f:
            r = [x for x in csv.DictReader(f) if x["day"] == day and int(x["seed"]) == seed]
        if r:
            found.append(r)
    if len(found) != 1:
        sys.exit(f"{name}: {day} seed {seed} found in {len(found)} folders of {folders}, expected 1")
    return found[0]


def final_costs(results, folders):
    """{(day, seed): F} of the runs in folders; no duplicates, all must be valid."""
    out = {}
    for folder in folders:
        with open(os.path.join(results, folder, "summary.csv"), encoding="utf-8-sig") as f:
            for x in csv.DictReader(f):
                key = (x["day"], int(x["seed"]))
                if key in out or x["valid"] != "True":
                    sys.exit(f"{folder}: duplicate or invalid run {key}")
                out[key] = float(x["F"])
    return out


def draw_box(ax, vals, colors, **kw):
    box = ax.boxplot(vals, widths=0.6, showfliers=False, showmeans=True, patch_artist=True,
                     meanprops=dict(marker="D", markersize=4, markerfacecolor="white", markeredgecolor="#111111", zorder=5),
                     medianprops=dict(color="#111111", lw=1.4), whiskerprops=dict(color="#555555"),
                     capprops=dict(color="#555555"), boxprops=dict(edgecolor="#555555"), **kw)
    for b, c in zip(box["boxes"], colors):
        b.set_facecolor(matplotlib.colors.to_rgba(c, 0.30))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)


def gap_figure(results, out):
    ref = final_costs(results, RUNS["roulette"])
    keys = sorted(ref)
    held = np.array([k[0] in HELD_OUT for k in keys])
    vals, bad = [], 0
    print("gap in F to roulette (%), 40 pairs")
    for key, name, _, table in GAPS:
        f = final_costs(results, RUNS[key])
        if sorted(f) != keys or len(keys) != 40:
            sys.exit(f"{key}: expected the same 40 runs as roulette")
        g = np.array([100.0 * (f[k] / ref[k] - 1.0) for k in keys])
        ok = abs(g.mean() - table) <= 0.0051
        bad += not ok
        q = np.percentile(g, [0, 25, 50, 75, 100])
        print(f"  {name:14s} mean {g.mean():6.2f}  min {q[0]:6.2f}  Q1 {q[1]:5.2f}  median {q[2]:5.2f}  Q3 {q[3]:5.2f}  max {q[4]:5.2f}"
              f"  lower F in {int((g < 0).sum())}/40", "= Table 5.2" if ok else "DIFFERS from Table 5.2")
        vals.append(g)
    if bad:
        sys.exit("The figure was not drawn. Send this output.")
    rng = np.random.default_rng(0)
    pos = np.arange(len(GAPS), 0, -1)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.3), sharey=True)
    for ax, lim in zip(axes, ((-8, 37), (-7, 9))):
        zoom = lim[1] < 20
        show = [i for i, g in enumerate(GAPS) if not (zoom and g[0] == "frozen")]
        ax.axvline(0, color=BLACK, lw=1, zorder=1)
        draw_box(ax, [vals[i] for i in show], [GAPS[i][2] for i in show], positions=pos[show], vert=False)
        for i in show:
            y = pos[i] + rng.uniform(-0.18, 0.18, len(keys))
            for part, mark in ((~held, "o"), (held, "^")):
                ax.scatter(vals[i][part], y[part], s=9, marker=mark, color=GAPS[i][2], alpha=0.7, lw=0, zorder=3)
        if zoom:
            ax.text(0.98, pos[[g[0] for g in GAPS].index("frozen")], "beyond this scale, see (a)", fontsize=8, color="#555555",
                    va="center", ha="right", transform=ax.get_yaxis_transform())
        ax.set_xlim(*lim)
        ax.set_ylim(0.4, len(GAPS) + 0.6)
        ax.set_yticks(pos)
        ax.set_yticklabels([g[1] for g in GAPS])
        ax.grid(True, axis="x", color="#e6e6e6", lw=0.6)
        ax.set_xlabel("Gap in final cost F to roulette (%)")
    axes[0].set_title("(a) All methods", loc="left", fontsize=10)
    axes[1].set_title("(b) Enlarged, without the frozen GAT", loc="left", fontsize=10)
    dot = dict(ls="", color="#555555", markersize=4)
    fig.legend(handles=[Line2D([], [], marker="o", label="Day used to fit the generator", **dot),
                        Line2D([], [], marker="^", label="Held-out day", **dot),
                        Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor="#111111", markersize=4, label="Mean")],
               loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.2)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"box_F_gap.{ext}"), dpi=300)
    plt.close(fig)
    print("saved", os.path.join(out, "box_F_gap.png"))


def label(day):
    d, m, _ = day.split(".")
    return f"{int(d)} {MONTHS[int(m) - 1]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--days", nargs="+", default=["23.09.2026", "19.09.2026"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default Report/thesis_draft/figures")
    a = ap.parse_args()
    a.out = a.out or thesis_dir()
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 9, "axes.edgecolor": "#555555"})
    gap_figure(a.results, a.out)
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(a.days), 3, figsize=(7.6, 2.75 * len(a.days) + 0.4), squeeze=False)
    for i, day in enumerate(a.days):
        data = []
        print(f"\n{day}, seed {a.seed}")
        for key, name, color in METHODS:
            route = rows(a.results, RUNS[key], "routes.csv", day, a.seed)
            s = rows(a.results, RUNS[key], "summary.csv", day, a.seed)[0]
            if s["valid"] != "True" or len(route) != int(s["N"]) or abs(sum(float(x["km"]) for x in route) - float(s["km"])) > 0.1:
                sys.exit(f"{key}: routes.csv does not match summary.csv")
            med = "  ".join(f"{m} {np.median([float(x[m]) for x in route]):.1f}" for m, _ in MEASURES)
            print(f"  {name.replace(chr(10), ' '):11s} N {s['N']}  splits {s['splits']}  km {float(s['km']):.1f}  "
                  f"OT {float(s['overtime']):.1f}  F {float(s['F']):.1f} | medians: {med}")
            data.append((name, color, route))
        for j, (m, ylab) in enumerate(MEASURES):
            ax = axes[i][j]
            vals = [[float(x[m]) for x in r] for _, _, r in data]
            draw_box(ax, vals, [c for _, c, _ in data])
            for k, (_, color, route) in enumerate(data):
                x = k + 1 + rng.uniform(-0.17, 0.17, len(route))
                for retail, mark in ((False, "o"), (True, "^")):
                    p = [n for n, r in enumerate(route) if (r["type"] == "retail") == retail]
                    ax.scatter(x[p], [vals[k][n] for n in p], s=9, marker=mark, color=color, alpha=0.75, lw=0, zorder=3)
            if m == "duration" and max(map(max, vals)) > 480:
                ax.axhline(480, color="#b2182b", lw=1, ls=(0, (4, 2)), zorder=1)
            ax.set_xticks(range(1, len(data) + 1))
            ax.set_xticklabels([n for n, _, _ in data], fontsize=7.5)
            ax.set_ylabel(ylab)
            ax.grid(True, axis="y", color="#e6e6e6", lw=0.6)
        axes[i][0].set_title(f"({chr(97 + i)}) {label(day)}, {len(data[0][2])} vehicles", loc="left", fontsize=10)
    dot = dict(ls="", color="#555555", markersize=4)
    fig.legend(handles=[Line2D([], [], marker="o", label="Distributor or company route", **dot),
                        Line2D([], [], marker="^", label="Retail route", **dot),
                        Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor="#111111", markersize=4, label="Mean"),
                        Line2D([], [], color="#b2182b", lw=1, ls=(0, (4, 2)), label="480 minutes")],
               loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.6)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(a.out, f"box_routes_seed{a.seed}.{ext}"), dpi=300)
    print("\nsaved", os.path.join(a.out, f"box_routes_seed{a.seed}.png"))


if __name__ == "__main__":
    main()
