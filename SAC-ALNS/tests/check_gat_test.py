"""Recompute the GAT test numbers (docs/gat.md 8-9, report.md 7.18, dsac.md 12.3) from raw result files.

Read-only: reads results/<run>/summary.csv, runs/*.json, checkpoint.json. Run from SAC-ALNS/:
    python -m tests.check_gat_test
"""
import csv
import glob
import json
import math
import os

import numpy as np

METHODS = {
    "roulette": ["20261208-1502_baseline_A", "20261208-1505_baseline_B", "20261208-1505_baseline_C",
                 "20261208-2303_bu_21", "20261208-2304_bu_23", "20261208-2304_bu_25"],
    "ran": ["20261211-1539_ran"],
    "standalone_s0": ["20261213-1514_dsac_s0"],
    "standalone_s1": ["20261214-1303_dsac_s1_fix"],
    "standalone_s2": ["20261214-1303_dsac_s2_fix"],
    "stochastic_s0": ["20261214-1416_dsac_s0_stoch"],
    "h1000_s0": ["20261217-0948_dsac_h1000_s0"],
    "h1000_s0_stoch": ["20261217-0949_dsac_h1000_s0_stoch"],
    "frozen_s0": ["20261217-2350_dsac_frozen_s0"],
    "e2e_100k": ["20261217-2351_dsac_e2e_s0"],
    "e2e_200k": ["20261219-0923_dsac_e2e_s0_200k"],
    "e2e_300k": ["20261221-0123_dsac_e2e_s0_300k"],
}
BUDGETS = [100, 1000, 5000, 10000, 25000]
MARKS = [75, 90, 95]


def load(folders):
    """{(day, seed): {summary row + trace}} over all folders of one method."""
    rows = {}
    for folder in folders:
        base = os.path.join("results", folder)
        for path in glob.glob(os.path.join(base, "runs", "*.json")):
            with open(path, encoding="utf-8") as f:
                run = json.load(f)
            s = run["summary"]
            key = (s["day"], int(s["seed"]))
            assert key not in rows, f"duplicate run {key} in {folder}"
            rows[key] = {**s, "trace": [(t["iter"], t["F_best"]) for t in run["stage2"]["trace"]],
                         "destroy": {k: v["uses"] for k, v in run["stage2"]["operators"]["destroy"].items()}}
        with open(os.path.join(base, "summary.csv"), encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):       # summary.csv must agree with the run files
                assert abs(float(r["F"]) - rows[(r["day"], int(r["seed"]))]["F"]) < 0.01
    return rows


def best_at(row, budget):
    """Best F after `budget` stage-2 iterations (an early-stopped run keeps its final F)."""
    if budget >= row["iters_stage2"]:
        return row["F"]
    return [f for i, f in row["trace"] if i <= budget][-1]


def improvement(row, budget):
    return 100.0 * (row["F_stage1"] - best_at(row, budget)) / row["F_stage1"]


def first_iter(row, target):
    hit = [i for i, f in row["trace"] if f <= target + 1e-6]
    return hit[0] if hit else (row["iters_stage2"] if row["F"] <= target + 1e-6 else math.inf)


def wilcoxon(diff):
    """Two-sided signed-rank p, normal approximation with tie correction, zeros dropped."""
    d = np.asarray(diff, float)
    d = d[np.abs(d) > 1e-9]
    a, n = np.abs(d), len(d)
    if n == 0:
        return 1.0
    ranks = np.array([(a < x).sum() + ((a == x).sum() + 1) / 2 for x in a])
    ties = np.unique(a, return_counts=True)[1]
    var = n * (n + 1) * (2 * n + 1) / 24 - (ties ** 3 - ties).sum() / 48
    z = (ranks[d > 0].sum() - n * (n + 1) / 4) / math.sqrt(var)
    return math.erfc(abs(z) / math.sqrt(2))


def main():
    runs = {m: load(f) for m, f in METHODS.items()}
    keys = sorted(runs["roulette"])
    for m, r in runs.items():
        assert sorted(r) == keys and len(keys) == 40, f"{m}: {len(r)} runs"
        assert all(r[k]["valid"] and r[k]["N"] == r[k]["N_star"] for k in keys), f"{m}: invalid run or N != N*"
        assert all(abs(r[k]["F_stage1"] - runs["roulette"][k]["F_stage1"]) < 0.01 for k in keys), f"{m}: stage 1 differs"
    print("40/40 runs per method, all valid, N = N*, same stage-1 F, summary.csv = runs/*.json\n")

    print("Final solution (mean of 40); dF% and p vs roulette, p vs standalone_s0")
    for m, r in runs.items():
        mean = {c: np.mean([r[k][c] for k in keys]) for c in ("improvement_pct", "N", "splits", "km", "overtime", "F")}
        rel = {ref: [100 * (r[k]["F"] / runs[ref][k]["F"] - 1) for k in keys] for ref in ("roulette", "standalone_s0")}
        print(f"  {m:<15}" + " ".join(f"{c}={v:.2f}" for c, v in mean.items())
              + f" | dF={np.mean(rel['roulette']):+.2f}% p={wilcoxon(rel['roulette']):.3g}"
              + f" wins={sum(x < -1e-9 for x in rel['roulette'])} | dF_s0={np.mean(rel['standalone_s0']):+.2f}%"
              + f" p={wilcoxon(rel['standalone_s0']):.3g}"
              + f" | early stop={sum(r[k]['stop_reason_stage2'] == 'no_improve' for k in keys)}/40")

    print("\nImprovement % by iterations (difference vs roulette, p | vs standalone_s0, p)")
    for m, r in runs.items():
        cells = []
        for b in BUDGETS:
            x = {n: np.array([improvement(runs[n][k], b) for k in keys]) for n in (m, "roulette", "standalone_s0")}
            dr, ds = x[m] - x["roulette"], x[m] - x["standalone_s0"]
            cells.append(f"{b}: {x[m].mean():.1f} ({dr.mean():+.1f}, {wilcoxon(dr):.2g} | {ds.mean():+.1f}, {wilcoxon(ds):.2g})")
        print(f"  {m:<15}" + "  ".join(cells))

    print("\nMedian iterations to reach X% of the best improvement of any method (runs that reach it)")
    best = {k: min(r[k]["F"] for r in runs.values()) for k in keys}
    for m, r in runs.items():
        cells = []
        for x in MARKS:
            it = [first_iter(r[k], r[k]["F_stage1"] - x / 100 * (r[k]["F_stage1"] - best[k])) for k in keys]
            cells.append(f"{x}%: {np.median(it):.0f} ({np.isfinite(it).sum()})" if np.isfinite(np.median(it))
                         else f"{x}%: >25k ({np.isfinite(it).sum()})")
        print(f"  {m:<15}" + "  ".join(cells))

    print("\ne2e_300k minus each method: points, p, days ahead (of 8; seeds within a day are not independent)")
    for m in (m for m in runs if m != "e2e_300k"):
        cells = []
        for b in BUDGETS:
            d = np.array([improvement(runs["e2e_300k"][k], b) - improvement(runs[m][k], b) for k in keys])
            cells.append(f"{b}: {d.mean():+.1f} p={wilcoxon(d):.2g} {(d.reshape(-1, 5).mean(1) > 0).sum()}/8")
        print(f"  {m:<15}" + "  ".join(cells))

    print("\nImprovement % by day (mean of 5 seeds)")
    days = sorted({d for d, _ in keys})
    print(" " * 17 + " ".join(d[:5] for d in days))
    for m, r in runs.items():
        print(f"  {m:<15}" + " ".join(f"{np.mean([r[(d, s)]['improvement_pct'] for s in range(5)]):5.1f}" for d in days))

    print("\nCheckpoint and destroy shares")
    for m in ("frozen_s0", "e2e_100k", "e2e_200k", "e2e_300k"):
        with open(os.path.join("results", METHODS[m][0], "checkpoint.json"), encoding="utf-8") as f:
            ck = json.load(f)
        share = {op: sum(runs[m][k]["destroy"][op] for k in keys) for op in runs[m][keys[0]]["destroy"]}
        total = sum(share.values())
        top = sorted(share.items(), key=lambda kv: -kv[1])[:3]
        print(f"  {m}: step {ck.get('steps')}, encoder {ck.get('encoder_artifact_id')}, "
              + ", ".join(f"{op} {100 * u / total:.0f}%" for op, u in top))


if __name__ == "__main__":
    main()
