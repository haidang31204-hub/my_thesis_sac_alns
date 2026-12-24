"""
Figures 5.3 (fig51) and 5.4 (fig52) of the thesis (English labels), from the traces of the test runs on the 8 real days x 5 seeds.

    # from the SAC-ALNS folder
    python -m Visualize.thesis_figures                    # write to Report/thesis_draft/figures
    python -m Visualize.thesis_figures --out <folder>     # write elsewhere

Per run: best F every 100 stage-2 iterations (runs/*.json, stage2.trace); runs that stop early keep their last value;
% improvement over the stage-1 F. The result folders are fixed in RUNS (results/ is not scanned because it holds duplicates and
aborted starts, see docs/gat.md section 10). The script prints the values of Table 5.4 and draws NOTHING if they differ from the table.
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Visualize.common import ROOT, thesis_dir      # noqa: E402

GRID = np.arange(100, 25001, 100)
MARKS = (100, 1000, 5000, 10000, 25000)

RUNS = {
    "roulette": ["20261208-1502_baseline_A", "20261208-1505_baseline_B", "20261208-1505_baseline_C",
                 "20261208-2303_bu_21", "20261208-2304_bu_23", "20261208-2304_bu_25"],
    "ran": ["20261211-1539_ran"],
    "s0": ["20261213-1514_dsac_s0"],
    "s1": ["20261214-1303_dsac_s1_fix"],
    "s2": ["20261214-1303_dsac_s2_fix"],
    "stoch": ["20261214-1416_dsac_s0_stoch"],
    "frozen": ["20261217-2350_dsac_frozen_s0"],
    "e100": ["20261217-2351_dsac_e2e_s0"],
    "e200": ["20261219-0923_dsac_e2e_s0_200k"],
    "e300": ["20261221-0123_dsac_e2e_s0_300k"],
}
# Table 5.4 of the thesis (improvement in % at MARKS)
TABLE = {
    "roulette": (9.6, 17.5, 23.8, 26.5, 27.4), "mean3": (15.9, 21.0, 25.0, 26.6, 27.1),
    "s0": (14.8, 20.1, 24.6, 26.3, 27.0), "frozen": (12.6, 18.6, 21.0, 21.6, 21.7),
    "e100": (14.0, 21.0, 25.4, 26.6, 27.0), "e200": (14.1, 20.6, 25.2, 26.4, 27.0),
    "e300": (20.3, 24.6, 26.2, 26.9, 27.1),
}
BLACK, GREY, AQUA, VIOLET, ORANGE = "#222222", "#8a8a8a", "#00b894", "#6a4ce2", "#f47230"


def load(results, folders):
    """{(instance, seed): improvement curve on GRID}"""
    out = {}
    for folder in folders:
        for path in sorted(glob.glob(os.path.join(results, folder, "runs", "*.json"))):
            with open(path, encoding="utf-8") as f:
                run = json.load(f)
            f0 = float(run["summary"]["F_stage1"])
            it = np.array([p["iter"] for p in run["stage2"]["trace"]])
            best = np.array([p["F_best"] for p in run["stage2"]["trace"]], float)
            pos = np.searchsorted(it, GRID, side="right") - 1       # last value at or before the grid point
            curve = 100.0 * (f0 - best[pos]) / f0
            curve[-1] = 100.0 * (f0 - best[-1]) / f0
            out[(run["summary"]["instance"], int(run["summary"]["seed"]))] = curve
    return out


def style(ax):
    ax.set_xscale("log")
    ax.set_xlim(90, 27500)
    ax.set_xticks([100, 1000, 10000, 25000])
    ax.set_xticklabels(["100", "1,000", "10,000", "25,000"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Stage 2 iterations (log scale)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=None, help="default Report/thesis_draft/figures")
    ap.add_argument("--no_check", action="store_true", help="draw even when the numbers differ from Table 5.4")
    a = ap.parse_args()
    a.out = a.out or thesis_dir()
    os.makedirs(a.out, exist_ok=True)

    curves = {k: load(a.results, v) for k, v in RUNS.items()}
    keys = sorted(curves["roulette"])
    for k, c in curves.items():
        if len(c) != 40 or sorted(c) != keys:
            sys.exit(f"{k}: expected the same 40 runs as roulette, found {len(c)} in {a.results}")
    M = {k: np.mean([c[x] for x in keys], axis=0) for k, c in curves.items()}
    M["mean3"] = (M["s0"] + M["s1"] + M["s2"]) / 3
    band = np.array([M["s0"], M["s1"], M["s2"]])

    idx = [int(np.where(GRID == m)[0][0]) for m in MARKS]
    print("improvement (%) at " + " / ".join(f"{m:,}" for m in MARKS))
    bad = 0
    for k in ("roulette", "ran", "s0", "s1", "s2", "mean3", "stoch", "frozen", "e100", "e200", "e300"):
        v = M[k][idx]
        ok = k not in TABLE or np.all(np.abs(v - np.array(TABLE[k])) <= 0.0501)
        bad += not ok
        print(f"{k:9s}", "  ".join(f"{x:6.2f}" for x in v), "" if k not in TABLE else ("= Table 5.4" if ok else "DIFFERS from Table 5.4"))
    if bad and not a.no_check:
        sys.exit("The figures were not drawn. Send this output, or use --no_check to draw anyway.")

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9, "axes.edgecolor": "#555555",
                         "xtick.color": "#333333", "ytick.color": "#333333"})
    ylab = "Improvement over the Stage 1 cost (%)"

    # ---------------- Figure 5.3 (fig51)
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    ax.fill_between(GRID, band.min(0), band.max(0), color=AQUA, alpha=0.18, lw=0, label="DSAC argmax, range of 3 models")
    ax.plot(GRID, M["stoch"], color=AQUA, lw=1.6, ls=(0, (4, 2)), label="DSAC stochastic (seed 0)")
    ax.plot(GRID, M["mean3"], color=AQUA, lw=2.2, label="DSAC argmax, mean of 3 models")
    ax.plot(GRID, M["roulette"], color=BLACK, lw=2.0, label="Roulette")
    ax.plot(GRID, M["ran"], color=GREY, lw=1.6, ls=(0, (1, 1.2)), label="Random selection (RAN)")
    for m, i in list(zip(MARKS, idx))[:3]:                       # gap between DSAC argmax and roulette
        lo, hi = M["roulette"][i], M["mean3"][i]
        ax.plot([m, m], [lo, hi], color="#444444", lw=0.8)
        if m < 5000:
            ax.annotate(f"+{hi - lo:.1f}", (m, (lo + hi) / 2), xytext=(5, 0), textcoords="offset points",
                        fontsize=9, color="#222222", va="center")
        else:                                                    # no room beside the bar: label above the band
            ax.annotate(f"+{hi - lo:.1f}", (m, band.max(0)[i]), xytext=(0, 5), textcoords="offset points",
                        fontsize=9, color="#222222", ha="center")
    style(ax)
    ax.set_ylabel(ylab)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig51.png"), dpi=300)
    fig.savefig(os.path.join(a.out, "fig51.svg"))

    # ---------------- Figure 5.4 (fig52)
    lines = [("roulette", "Roulette", BLACK, 2.0, "-"), ("ran", "Random selection (RAN)", GREY, 1.4, (0, (1, 1.2))),
             ("mean3", "Standalone, mean of 3 models", AQUA, 2.0, "-"), ("frozen", "Frozen GAT", ORANGE, 2.0, "-"),
             ("e100", "End-to-end GAT, 100k", VIOLET, 1.4, (0, (1, 1.2))),
             ("e200", "End-to-end GAT, 200k", VIOLET, 1.4, (0, (4, 2))), ("e300", "End-to-end GAT, 300k", VIOLET, 2.4, "-")]
    fig, (l, r) = plt.subplots(1, 2, figsize=(6.3, 3.9))
    for k, name, c, w, s in lines:
        l.plot(GRID, M[k], color=c, lw=w, ls=s, label=name)
        r.plot(GRID, M[k] - M["roulette"], color=c, lw=w, ls=s)
    style(l), style(r)
    l.set_ylabel(ylab)
    r.set_ylabel("Difference to roulette (points)")
    l.set_title("(a)", loc="left", fontsize=10), r.set_title("(b)", loc="left", fontsize=10)
    for ax in (l, r):
        ax.set_xticks([100, 1000, 10000])
        ax.set_xticklabels(["100", "1,000", "10,000"])
    h, n = l.get_legend_handles_labels()
    fig.legend(h, n, loc="lower center", ncol=3, frameon=False, columnspacing=1.4, handlelength=2.4)
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=1.5)
    fig.savefig(os.path.join(a.out, "fig52.png"), dpi=300)
    fig.savefig(os.path.join(a.out, "fig52.svg"))
    print("saved fig51 and fig52 (.png, .svg) in", a.out)


if __name__ == "__main__":
    main()
