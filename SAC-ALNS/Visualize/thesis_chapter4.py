"""
The three figures of Chapter 4 (English labels).

    # from the SAC-ALNS folder
    python -m Visualize.thesis_chapter4

fig41_example   (Figure 4.1): 9-part example, ALNS routes and optimal routes (prototype_test/data, relative km coordinates)
fig42_entropy   (Figure 4.2): target entropy selection, validation score by step (logs/standalone, 4 tuning runs)
fig43_learning  (Figure 4.3): learning curves of the three variants, mean and band over 3 seeds (logs/<mode>)

Written to Visualize/thesis/ with a copy in Report/thesis_draft/figures (where the chapter files point).
"""
import argparse
import csv
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Visualize.common import ROOT, VIS, thesis_dir      # noqa: E402
from Visualize.thesis_figures import BLACK, GREY, AQUA, ORANGE, VIOLET      # noqa: E402

TUNE = {"0.3": "sacd-te0.3-seed0-20261210-003000", "0.5": "sacd-te0.5-seed0-20261210-110451",
        "0.7": "sacd-te0.7-seed0-20261210-215118", "0.98": "sacd-te0.98-seed0-20261210-235404"}
# The 0.3 tuning run was cut off by a shutdown at step 65,000; the final run (same seed) matches it value for value and continues to 100,000
TUNE_FULL = {"0.3": "sacd-te0.3-seed0-20261211-121456"}
LEARN = [("Standalone", AQUA, "standalone", ["sacd-te0.3-seed0-20261211-121456", "sacd-te0.3-seed1-20261212-211953",
                                             "sacd-te0.3-seed2-20261213-092433"]),
         ("End-to-end GAT", VIOLET, "e2e_gat", ["e2e-te0.3-bs128-ui1-seed0-20261216-062115", "e2e-te0.3-bs128-ui1-seed1-20261216-063832",
                                                "e2e-te0.3-bs128-ui1-seed2-20261216-063800"]),
         ("Frozen GAT", ORANGE, "frozen_gat", ["sacd-te0.3-seed0-20261215-184753", "sacd-te0.3-seed1-20261215-184802",
                                               "sacd-te0.3-seed2-20261216-011145"])]


def curve(logs, mode, run, last):
    """(steps, validation % improvement of the argmax policy) up to step `last`."""
    with open(os.path.join(logs, mode, run, "eval.csv"), encoding="utf-8-sig") as f:
        r = [(int(float(x["steps"])), float(x["argmax_improvement_pct"])) for x in csv.DictReader(f)]
    r = [p for p in r if p[0] <= last]
    return np.array([p[0] for p in r]), np.array([p[1] for p in r])


def references(logs):
    """Mean % improvement of roulette and RAN on the 40 validation instances."""
    path = os.path.join(logs, "standalone", LEARN[0][3][0], "val_reference.csv")
    with open(path, encoding="utf-8-sig") as f:
        r = list(csv.DictReader(f))
    return [float(np.mean([100 * (1 - float(x[k]) / float(x["F0"])) for x in r])) for k in ("roulette", "random")]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


def reference_lines(ax, ref, x):
    for v, name, c, up in ((ref[0], "Roulette", BLACK, False), (ref[1], "RAN", GREY, True)):
        ax.axhline(v, color=c, lw=1.1, ls=(0, (4, 2)), zorder=1)
        ax.annotate(f"{name} {v:.1f}", (x, v), xytext=(3, 3 if up else -3), textcoords="offset points",
                    fontsize=8, color=c, va="bottom" if up else "top")


def example(root):
    with open(os.path.join(root, "prototype_test", "data", "trial_19.09.2026_n9_coords.json"), encoding="utf-8") as f:
        d = json.load(f)
    xy, D = np.array(d["node_coord"], float), np.array(d["edge_weight"], float)
    cust = {"A": 1, "B": 4, "C": 7, "R": 9}                   # first part of each customer
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.7), sharex=True, sharey=True)
    for ax, title, order in ((axes[0], "(a) ALNS", "ABC"), (axes[1], "(b) Exact optimum", "CBA")):
        total = 0.0
        for seq, color in ((order, "#2a78b5"), ("R", "#d97706")):
            path = [0] + [cust[c] for c in seq] + [0]
            km = sum(D[i, j] for i, j in zip(path, path[1:]))
            total += km
            two_way = len(seq) == 1
            for i, j in zip(path[:-1], path[1:]):
                ax.annotate("", xy[j], xy[i], arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, shrinkA=6, shrinkB=6,
                            connectionstyle="arc3,rad=0.10" if two_way else "arc3"))
            print(f"  {title[4:]:14s} route {'-'.join(seq):6s} {km:.2f} km")
        for name, i in cust.items():
            m3 = sum(q for q, p in zip(d["demand"], d["point_id"]) if p == d["point_id"][i] and q > 0)
            ax.scatter(*xy[i], s=55, color="#d97706" if name == "R" else "#2a78b5", edgecolor="white", zorder=3)
            ax.annotate(f"{name} ({m3:.1f} m³)", xy[i], xytext=(8, -3) if name in "RC" else (-8, -3), textcoords="offset points",
                        ha="left" if name in "RC" else "right", fontsize=9, zorder=4,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
        ax.scatter(*xy[0], marker="s", s=60, color=BLACK, zorder=3)
        ax.annotate("Depot", xy[0], xytext=(-8, 4), textcoords="offset points", ha="right", fontsize=9)
        ax.set_title(f"{title}: F = {total:.2f}", loc="left", fontsize=10)
        ax.set_xlim(-22, 11)
        ax.set_ylim(-28, 3)
        ax.set_aspect("equal")
        style(ax)
        ax.set_xlabel("km east of the depot")
    axes[0].set_ylabel("km north of the depot")
    fig.tight_layout()
    return fig


def entropy(logs, ref):
    data = {}
    for k, run in TUNE.items():
        x, y = curve(logs, "standalone", run, 100000)
        if k in TUNE_FULL:
            fx, fy = curve(logs, "standalone", TUNE_FULL[k], 100000)
            if not (np.array_equal(x, fx[:len(x)]) and np.array_equal(y, fy[:len(y)])):
                sys.exit(f"target entropy {k}: {TUNE_FULL[k]} is not a continuation of {run}")
            x, y = fx, fy
        data[k] = (x, y)
    last = min(x[-1] for x, _ in data.values())               # plot up to the step shared by all 4 runs
    print("  last step of each run:", ", ".join(f"{k}: {x[-1]:,}" for k, (x, _) in data.items()), f"-> drawn to {last:,}")
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    ax.axvspan(35, 65, color="#f0f0f0", lw=0, zorder=0)
    ax.text(50, 0.96, "mean used for the choice", transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color="#555555")
    for (k, (x, y)), c, ls in zip(data.items(), (AQUA, "#2a78b5", ORANGE, "#b2182b"), ("-", (0, (5, 1.5)), (0, (2, 1)), "-")):
        m = y[(x >= 35000) & (x <= 65000)].mean()
        print(f"  target entropy {k}: mean 35k-65k = {m:.2f}")
        ax.plot(x[x <= last] / 1000, y[x <= last], color=c, lw=1.8, ls=ls, marker="o", ms=3, label=f"{k}  (mean {m:.1f}%)")
    ax.set_ylim(6.5, 23)
    reference_lines(ax, ref, 25)
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("Validation improvement (%)")
    ax.legend(title="Target entropy fraction", frameon=False, fontsize=8.5, title_fontsize=8.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    style(ax)
    fig.tight_layout()
    return fig


def learning(logs, ref):
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for name, c, mode, runs in LEARN:
        r = [curve(logs, mode, run, 100000) for run in runs]
        x = r[0][0]
        assert all(np.array_equal(x, q[0]) for q in r) and len(x) == 20, name
        Y = np.array([q[1] for q in r])
        late = Y[:, x >= 50000].mean(axis=1)
        print(f"  {name:15s} mean 50k-100k per seed:", "  ".join(f"{v:.2f}" for v in late))
        ax.fill_between(x / 1000, Y.min(0), Y.max(0), color=c, alpha=0.16, lw=0)
        ax.plot(x / 1000, Y.mean(0), color=c, lw=2.0, label=name)
    reference_lines(ax, ref, 100.5)
    ax.set_xlim(3, 117)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("Validation improvement (%)")
    ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(0.87, 0.0))
    style(ax)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default=os.path.join(VIS, "thesis"))
    ap.add_argument("--no_copy", action="store_true", help="do not copy to Report/thesis_draft/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 10, "axes.edgecolor": "#555555"})
    logs = os.path.join(a.root, "logs")
    ref = references(logs)
    print(f"validation: roulette {ref[0]:.2f}, RAN {ref[1]:.2f}")
    for name, fig in (("fig41_example", example(a.root)), ("fig42_entropy", entropy(logs, ref)), ("fig43_learning", learning(logs, ref))):
        for ext in ("png", "svg"):
            path = os.path.join(a.out, f"{name}.{ext}")
            fig.savefig(path, dpi=300)
            if not a.no_copy:
                shutil.copy(path, thesis_dir())
        plt.close(fig)
    print("saved in", a.out)


if __name__ == "__main__":
    main()
