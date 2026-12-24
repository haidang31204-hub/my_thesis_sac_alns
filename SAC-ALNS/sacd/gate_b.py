"""
Gate B (docs/gat.md section 3 step 4; fixed on 15/12/2026, before any frozen_gat training results).

Question: does DSAC with GAT (frozen_gat) select operators better than DSAC without GAT (standalone) on val?
- Metric per seed: mean `argmax_improvement_pct` over the evaluations from step 50,000 to 100,000 (plateau,
  11 evaluations). "Best over all evaluations" (= checkpoint best_argmax) and stochastic are reported for description only.
- Pass when BOTH hold: (1) frozen_gat seed i > standalone seed i for i = 0, 1, 2 (paired by seed);
  (2) the mean of the 3 differences > the range (max - min) of the 3 standalone seeds on the same metric.
- Better on all 3 seeds but by no more than the range: FAIL ("a trend, but within the seed-to-seed spread").
Pass -> test frozen_gat seed 0 (best_argmax) on the 8 days; fail -> no test, report a negative result.

Run (from SAC-ALNS/, reads logs only):
    python -m sacd.gate_b
    python -m sacd.gate_b --frozen logs/frozen_gat/<seed0> logs/frozen_gat/<seed1> logs/frozen_gat/<seed2>
"""
import argparse
import csv
import glob
import os

import numpy as np

# the 3 final standalone models (docs/dsac.md 10.7), in seed order 0 / 1 / 2
STANDALONE = ["logs/standalone/sacd-te0.3-seed0-20261211-121456",
              "logs/standalone/sacd-te0.3-seed1-20261212-211953",
              "logs/standalone/sacd-te0.3-seed2-20261213-092433"]
METRIC = "argmax_improvement_pct"


def read_eval(run_dir):
    with open(os.path.join(run_dir, "eval.csv"), newline="") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def summarize(run_dir, from_step, to_step):
    rows = read_eval(run_dir)
    last = max(r["steps"] for r in rows)
    if last < to_step:
        raise ValueError(f"{run_dir}: eval only up to step {last:.0f} < {to_step} (run not finished?)")
    flat = [r for r in rows if from_step <= r["steps"] <= to_step]
    best = max(rows, key=lambda r: r[METRIC])
    return {"run": run_dir, "flat_mean": float(np.mean([r[METRIC] for r in flat])), "n_flat": len(flat),
            "flat_sd": float(np.std([r[METRIC] for r in flat])),
            "best": best[METRIC], "best_step": int(best["steps"]),
            "stoch_flat_mean": float(np.mean([r["stochastic_improvement_pct"] for r in flat]))}


def find_frozen(seed, to_step):
    """The frozen_gat run for the seed that reached to_step steps; there must be exactly one."""
    found = []
    for d in sorted(glob.glob(f"logs/frozen_gat/sacd-te0.3-seed{seed}-*")):
        try:
            if max(r["steps"] for r in read_eval(d)) >= to_step:
                found.append(d)
        except (OSError, ValueError):
            continue
    if len(found) != 1:
        raise SystemExit(f"seed {seed}: found {len(found)} finished frozen_gat runs {found}; pass --frozen explicitly")
    return found[0]


def gate_b(standalone, frozen, from_step=50000, to_step=100000):
    s = [summarize(d, from_step, to_step) for d in standalone]
    g = [summarize(d, from_step, to_step) for d in frozen]
    diffs = [b["flat_mean"] - a["flat_mean"] for a, b in zip(s, g)]
    spread = max(x["flat_mean"] for x in s) - min(x["flat_mean"] for x in s)
    all_seeds = all(d > 0 for d in diffs)
    margin = float(np.mean(diffs)) > spread
    return {"standalone": s, "frozen_gat": g, "diffs": diffs, "mean_diff": float(np.mean(diffs)),
            "standalone_spread": spread, "better_every_seed": all_seeds, "margin_ok": margin,
            "passed": bool(all_seeds and margin)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--standalone", nargs=3, default=STANDALONE)
    p.add_argument("--frozen", nargs=3, default=None, help="3 frozen_gat runs in seed order 0 / 1 / 2")
    p.add_argument("--from_step", type=int, default=50000)
    p.add_argument("--to_step", type=int, default=100000)
    a = p.parse_args()
    frozen = a.frozen or [find_frozen(i, a.to_step) for i in range(3)]
    res = gate_b(a.standalone, frozen, a.from_step, a.to_step)

    print(f"Gate B: mean {METRIC} over evals {a.from_step}-{a.to_step} (decisive); best / stochastic descriptive")
    print("| seed | standalone flat | frozen_gat flat | diff | standalone best (step) | frozen_gat best (step) "
          "| standalone stoch flat | frozen_gat stoch flat |")
    print("|---|---|---|---|---|---|---|---|")
    for i, (x, y, d) in enumerate(zip(res["standalone"], res["frozen_gat"], res["diffs"])):
        print(f"| {i} | {x['flat_mean']:.2f} (sd {x['flat_sd']:.2f}) | {y['flat_mean']:.2f} (sd {y['flat_sd']:.2f}) "
              f"| {d:+.2f} | {x['best']:.2f} ({x['best_step']}) | {y['best']:.2f} ({y['best_step']}) "
              f"| {x['stoch_flat_mean']:.2f} | {y['stoch_flat_mean']:.2f} |")
    print(f"(1) better on every seed: {res['better_every_seed']}")
    print(f"(2) mean diff {res['mean_diff']:+.2f} > standalone spread {res['standalone_spread']:.2f}: {res['margin_ok']}")
    print("GATE B:", "PASS -> test frozen_gat seed 0 (best_argmax) on 8 days" if res["passed"] else
          "FAIL -> no test run; report negative result")
    for d in frozen:
        print("frozen_gat run:", d)


if __name__ == "__main__":
    main()
