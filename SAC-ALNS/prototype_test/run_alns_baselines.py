"""Roulette ALNS and RAN (uniform random choice) on the small instance, with the same stage-1 solution for every seed.

Run from SAC-ALNS/:
    python -m prototype_test.run_alns_baselines --seeds 10
Ghi prototype_test/results/alns_baselines/summary.csv
"""
import argparse
import csv
import os
import time

import numpy as np

from alns.vrp import twostage
from alns.vrp.actions import ActionRegistry
from prototype_test.common import final_check, load_contract, load_trial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join("prototype_test", "data", "trial_19.09.2026_n9.json"))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--iters", type=int, default=None, help="stage-2 iterations (default from the contract)")
    ap.add_argument("--out", default=os.path.join("prototype_test", "results", "alns_baselines"))
    a = ap.parse_args()
    contract = load_contract()
    if a.iters:
        contract["search"]["stage2"]["iterations"] = a.iters
    data = load_trial(a.data)
    os.makedirs(a.out, exist_ok=True)
    start, sinfo = twostage.stage1_start(data, contract, seed=0)       # same stage 1 for every method
    rows = []
    for name in ("roulette", "random"):
        for seed in range(a.seeds):
            reg = ActionRegistry.from_config(contract["actions"])
            sel = twostage.RandomSelector(reg) if name == "random" else None
            t = time.time()
            best, info, _ = twostage.solve(data, contract, seed=seed, start=start, start_info=sinfo, selector=sel)
            ok, why, parts = final_check(data, contract, best.routes, info["N"])
            rows.append(dict(method=name, seed=seed, vehicles=info["N"], splits=info["splits"], km=info["km"],
                             overtime=info["overtime"], F=info["F"], F_stage1=info["F_stage1"],
                             iters=info.get("iters_stage2"), sec=round(time.time() - t, 2), valid=ok))
            print(rows[-1], flush=True)
    with open(os.path.join(a.out, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for m in ("roulette", "random"):
        fs = [r["F"] for r in rows if r["method"] == m]
        print(f"{m}: mean F {np.mean(fs):.2f}, min {min(fs):.2f}, max {max(fs):.2f}")


if __name__ == "__main__":
    main()
