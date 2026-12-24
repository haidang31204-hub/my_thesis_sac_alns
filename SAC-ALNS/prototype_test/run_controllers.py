"""Run the trained DSAC controllers on the small instance, inside EXACTLY the baseline twostage.solve loop.

FOR ILLUSTRATING FUNCTIONALITY ONLY: the checkpoints were trained on instances with 100-600 visits; this instance has ~4 visits,
so the results say nothing about policy quality (see README.md).

Run from SAC-ALNS/ (conda activate gat-dsac-alns). The GAT modes need a file with node_coord:
    python -m prototype_test.make_data

    # standalone
    python -m prototype_test.run_controllers --mode standalone --checkpoint logs/standalone/<run>/model/best_argmax
    # frozen GAT
    python -m prototype_test.run_controllers --mode frozen_gat --checkpoint logs/frozen_gat/<run>/model/best_argmax --gat_checkpoint GAT/checkpoints/<gat>
    # e2e GAT (the fine-tuned encoder is in <run>/model/best_argmax/encoder)
    python -m prototype_test.run_controllers --mode frozen_gat --checkpoint logs/e2e_gat/<run>/model/best_argmax --gat_checkpoint logs/e2e_gat/<run>/model/best_argmax/encoder --label e2e
Ghi prototype_test/results/controllers/<label>.csv
"""
import argparse
import csv
import os
import time
import json

import numpy as np
import torch

from alns.vrp import outputs, twostage
from alns.vrp.actions import ActionRegistry, OperatorBridge
from alns.vrp.contract import load_config
from prototype_test.common import final_check, load_trial
from sacd.evaluate import load_policy
from sacd.selector import PolicySelector
from sacd.state import StateBuilder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="default: the _coords file for frozen_gat mode, otherwise the original file")
    ap.add_argument("--config", default=os.path.join("config", "sacd.yaml"))
    ap.add_argument("--mode", choices=["standalone", "frozen_gat"], required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--gat_checkpoint", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--out", default=os.path.join("prototype_test", "results", "controllers"))
    a = ap.parse_args()

    base = os.path.join("prototype_test", "data")
    data_path = a.data or os.path.join(base, "trial_19.09.2026_n9_coords.json" if a.mode == "frozen_gat"
                                       else "trial_19.09.2026_n9.json")
    data = load_trial(data_path)
    if a.mode == "frozen_gat" and "node_coord" not in data:
        raise SystemExit("The data file has no node_coord: run `python -m prototype_test.make_data` first.")

    cfg = load_config(a.config)
    if a.iters:
        cfg["search"]["stage2"]["iterations"] = a.iters
    contract = {k: cfg[k] for k in ("data", "actions", "objective", "search")}
    reg = ActionRegistry.from_config(cfg["actions"])

    encoder = None
    if a.mode == "frozen_gat":
        from GAT import load_frozen_encoder
        encoder = load_frozen_encoder(a.gat_checkpoint or cfg["gat"]["checkpoint"], expected_registry=reg,
                                      expected_objective=cfg["objective"], device=cfg["gat"]["device"],
                                      expected_contract_id=outputs.contract_id(cfg))
    with open(os.path.join(a.checkpoint, "agent_config.json"), encoding="utf-8") as f:
        z_mode = json.load(f).get("z_mode", "raw")
    builder = StateBuilder(reg, encoder, z_mode)
    policy, _ = load_policy(a.checkpoint, cfg, builder.obs_dim, None if encoder is None else encoder.artifact_id)
    label = a.label or ("standalone" if encoder is None else "frozen")

    start, sinfo = twostage.stage1_start(data, contract, seed=0)      # same stage 1 as run_alns_baselines
    rows = []
    for seed in range(a.seeds):
        torch.manual_seed(seed)
        bridge = OperatorBridge(data, reg, cfg["actions"]["repair_max_tries"], cfg["actions"]["max_vehicles"],
                                cfg["actions"].get("max_remove"), cfg["objective"])
        sel = PolicySelector(policy, builder, data, bridge, cfg["env"], stochastic=a.stochastic)
        t = time.time()
        best, info, _ = twostage.solve(data, contract, seed, start=start, start_info=sinfo, selector=sel)
        ok, why, parts = final_check(data, contract, best.routes, info["N"])
        rows.append(dict(method=label, seed=seed, vehicles=info["N"], splits=info["splits"], km=info["km"],
                         overtime=info["overtime"], F=info["F"], F_stage1=info["F_stage1"],
                         iters=info.get("iters_stage2"), sec=round(time.time() - t, 2), valid=ok))
        print(rows[-1], flush=True)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{label}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{label}: mean F {np.mean([r['F'] for r in rows]):.2f}; written {path}")


if __name__ == "__main__":
    main()
