"""
How often each selector uses each operator (English labels, for the thesis).

    # from the SAC-ALNS folder
    python -m Visualize.thesis_operators

Writes operators_use.png (Figure 5.5): share of the stage 2 iterations (%) per destroy operator, repair operator and
destruction degree, pooled over the 40 test runs (8 days x 5 seeds) of each method. The counts are read from
stage2.operators in results/<folder>/runs/*.json. RAN is not shown: it uses every option equally by definition.
"""
import argparse
import collections
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Visualize.common import ROOT, thesis_dir      # noqa: E402
from Visualize.thesis_figures import RUNS      # noqa: E402

METHODS = [("roulette", "Roulette"), ("s0", "DSAC\nstandalone"), ("frozen", "DSAC\nfrozen GAT"), ("e300", "DSAC\ne2e GAT, 300k")]
GROUPS = [
    ("destroy", "Destroy", [("random_customer_removal", "Random customer"), ("worst_removal", "Worst"),
                            ("related_removal", "Related"), ("string_removal", "String"),
                            ("random_route_removal", "Random route"), ("sequence_removal", "Sequence")]),
    ("repair", "Repair", [("greedy_repair", "Greedy"), ("criticality_repair", "Criticality"), ("regret_repair", "Regret")]),
    ("degree", "Degree", [("0.1", "0.1"), ("0.2", "0.2"), ("0.3", "0.3"), ("0.4", "0.4")]),
]


def shares(results, folders):
    """{(group, operator): % of the iterations}, pooled over the 40 runs in folders."""
    count = {g: collections.Counter() for g, _, _ in GROUPS}
    n = 0
    for folder in folders:
        for path in glob.glob(os.path.join(results, folder, "runs", "*.json")):
            with open(path, encoding="utf-8") as f:
                ops = json.load(f)["stage2"]["operators"]
            n += 1
            for g in count:
                for name, v in ops[g].items():
                    count[g][str(name)] += v["uses"]
    if n != 40:
        sys.exit(f"{folders}: {n} runs, expected 40")
    out = {}
    for g, _, items in GROUPS:
        if set(count[g]) != {k for k, _ in items}:
            sys.exit(f"{folders}: unexpected names in {g}: {sorted(count[g])}")
        total = sum(count[g].values())
        out.update({(g, k): 100.0 * count[g][k] / total for k, _ in items})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    out = a.out or thesis_dir()
    os.makedirs(out, exist_ok=True)
    data = {k: shares(a.results, RUNS[k]) for k, _ in METHODS}

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 10})
    fig, axes = plt.subplots(3, 1, figsize=(6.0, 5.0), gridspec_kw={"height_ratios": [6, 3, 4], "hspace": 0.12})
    for ax, (g, title, items) in zip(axes, GROUPS):
        v = np.array([[data[m][g, k] for m, _ in METHODS] for k, _ in items])
        im = ax.imshow(v, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                ax.text(j, i, f"{v[i, j]:.0f}", ha="center", va="center", color="white" if v[i, j] > 55 else "#111111")
        print(title)
        for (_, name), row in zip(items, v):
            print(f"  {name:16s}", "  ".join(f"{x:5.1f}" for x in row))
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([name for _, name in items])
        ax.set_ylabel(title)
        ax.set_xticks(range(len(METHODS)))
        ax.set_xticklabels([n for _, n in METHODS] if ax is axes[0] else [])
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(-0.5, len(METHODS)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(items)), minor=True)
        ax.grid(which="minor", color="white", lw=1.5)
        ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.align_ylabels(axes)
    fig.colorbar(im, ax=list(axes), fraction=0.035, pad=0.03, label="Share of the iterations (%)")
    path = os.path.join(out, "operators_use.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print("saved", path)


if __name__ == "__main__":
    main()
