"""
Validation reference scores for DSAC during training (docs/dsac.md section 10.2).

For each val instance, run EXACTLY the baseline ALNS loop (alns.vrp.twostage.solve) under the same
conditions as a DSAC evaluation episode:
    - start from the same stage-1 solution (cache, seed 0) and the same T0,
    - same number of iterations M = env.horizon, self-tuning cooling over M (D24),
    - early stopping and time limit off (a DSAC episode always runs the full M iterations),
    - seed of the i-th instance = 10_000 + i, the same as the env seed used for DSAC evaluation.
Two selectors: roulette (main baseline) and random (RAN). Computed ONCE at the start of training
(independent of DSAC) and written to <log_dir>/val_reference.csv.
"""
import copy
import csv
import os

from alns.vrp.routing import objective_parts
from alns.vrp.twostage import SELECTORS, solve

EVAL_SEED_BASE = 10_000          # env seed of the i-th val instance = EVAL_SEED_BASE + i


def val_reference(env, path=None, methods=("roulette", "random")):
    """Return {instance_id: {"F0": .., "roulette": F_best, "random": F_best}}; reads the file back if present."""
    if path and os.path.exists(path):
        out = {}
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out[row["instance_id"]] = {k: float(v) for k, v in row.items() if k != "instance_id"}
        if set(out) == set(env.instance_ids) and all(m in next(iter(out.values())) for m in methods):
            return out

    contract = copy.deepcopy(env.contract)
    search = contract["search"]
    search["log_every"] = 0
    search["stage2"]["iterations"] = env.M
    search["stage2"]["no_improve"] = None
    search["stage2"]["time_limit_sec"] = None

    out = {}
    for i, iid in enumerate(env.instance_ids):
        data = env.instances[iid]
        start = env._start(iid)                       # stage-1 solution (cache), same env as evaluation
        sinfo = {"T0": env._T0[iid]}
        row = {"F0": objective_parts(data, start.routes, env.objective_cfg)["objective"]}
        for m in methods:
            selector = SELECTORS[m](env.registry, search["roulette"])
            _, info, _ = solve(data, contract, EVAL_SEED_BASE + i, start=start, start_info=sinfo,
                               selector=selector)
            row[m] = info["F"]
        out[iid] = row

    if path:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["instance_id", "F0", *methods])
            w.writeheader()
            for iid, row in out.items():
                w.writerow({"instance_id": iid, **{k: round(v, 4) for k, v in row.items()}})
    return out
