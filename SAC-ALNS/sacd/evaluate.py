"""
Evaluate a trained DSAC policy on the 8 real days inside EXACTLY the baseline ALNS loop
(alns.vrp.twostage): same stage-1 solution (data/stage1_cache.pkl, D26), same SA, cooling,
early stopping, stage-2 budget and output format (alns/vrp/outputs.py); only the operator
selector differs (sacd.selector.PolicySelector), with method = dsac_standalone / dsac_gat.

Run from the SAC-ALNS folder:
    python -m sacd.evaluate --mode standalone --checkpoint logs/standalone/<run>/model/best --seeds 5
    python -m sacd.evaluate --mode frozen_gat --checkpoint logs/frozen_gat/<run>/model/best --seeds 5
Output: results/<date-time>_dsac_<mode>/ (summary.csv, routes.csv, stops.csv, runs/, ...).
To compare with the baseline, join the summary.csv files of both folders on (instance, seed).
"""
import argparse
import json
import os

import numpy as np
import torch

from alns.vrp import outputs, twostage
from alns.vrp.actions import ActionRegistry, OperatorBridge
from alns.vrp.contract import load_config
from alns.vrp.instances import prepare
from alns.vrp.real_instances import Library
from sacd.model import CateoricalPolicy
from sacd.selector import PolicySelector
from sacd.state import StateBuilder


def load_policy(ckpt_dir, cfg, obs_dim, encoder_artifact_id):
    """Load policy.pth; reject checkpoints built with a different registry / objective / state."""
    with open(os.path.join(ckpt_dir, "agent_config.json"), encoding="utf-8") as f:
        saved = json.load(f)
    reg = ActionRegistry.from_config(cfg["actions"])
    expect = {"registry_id": reg.registry_id(), "objective_id": cfg["objective"].get("id"),
              "obs_dim": obs_dim, "num_actions": reg.num_actions,
              "encoder_artifact_id": encoder_artifact_id}
    for k, v in expect.items():
        if saved.get(k) != v:
            raise ValueError(f"Checkpoint mismatch on '{k}': {saved.get(k)} != {v}")
    policy = CateoricalPolicy(obs_dim, reg.num_actions, saved.get("hidden_dim", 256),
                              z_dim=saved.get("z_dim", 0), z_scale=saved.get("z_scale") or 1.0)
    policy.load(os.path.join(ckpt_dir, "policy.pth"))
    return policy, saved


def main():
    ap = argparse.ArgumentParser(description="Evaluate DSAC on the real days with the same loop as the baseline")
    ap.add_argument("--config", default=os.path.join("config", "sacd.yaml"))
    ap.add_argument("--mode", choices=["standalone", "frozen_gat"], default="standalone")
    ap.add_argument("--checkpoint", required=True, help="model folder, e.g. logs/standalone/<run>/model/best_stochastic")
    ap.add_argument("--gat_checkpoint", default=None)
    ap.add_argument("--data", default=os.path.join("..", "Data", "Transcational Data"))
    ap.add_argument("--days", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed_start", type=int, default=0,
                    help="first seed; runs seeds seed_start .. seed_start+seeds-1 (to fill in missing seeds)")
    ap.add_argument("--iters", type=int, default=None, help="stage-2 iterations (default from the contract)")
    ap.add_argument("--stochastic", action="store_true", help="sample actions instead of taking the argmax")
    ap.add_argument("--stage1_cache", default=os.path.join("data", "stage1_cache.pkl"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--log_every", type=int, default=1000)
    a = ap.parse_args()

    cfg = load_config(a.config)
    cfg["search"]["log_every"] = a.log_every
    if a.iters is not None:
        cfg["search"]["stage2"]["iterations"] = a.iters
    contract = {k: cfg[k] for k in ("data", "actions", "objective", "search")}

    encoder = None
    if a.mode == "frozen_gat":
        from GAT import load_frozen_encoder
        encoder = load_frozen_encoder(a.gat_checkpoint or cfg["gat"]["checkpoint"],
                                      expected_registry=ActionRegistry.from_config(cfg["actions"]),
                                      expected_objective=cfg["objective"], device=cfg["gat"]["device"],
                                      expected_contract_id=outputs.contract_id(cfg))
    with open(os.path.join(a.checkpoint, "agent_config.json"), encoding="utf-8") as f:
        z_mode = json.load(f).get("z_mode", "raw")          # older checkpoints: raw
    builder = StateBuilder(ActionRegistry.from_config(cfg["actions"]), encoder, z_mode)
    policy, saved = load_policy(a.checkpoint, cfg, builder.obs_dim,
                                None if encoder is None else encoder.artifact_id)
    method = "dsac_standalone" if encoder is None else "dsac_gat"

    lib = Library(a.data)
    orig_days = lib.load_real_days()
    real = {k: prepare(lib, v, cfg["data"]) for k, v in orig_days.items()}
    if a.days:
        real = {k: v for k, v in real.items() if k[len("real_"):] in a.days}
    files = outputs.OutputFiles(a.out_dir or outputs.default_out_dir(a.name or method), method, contract)
    with open(os.path.join(files.out_dir, "checkpoint.json"), "w", encoding="utf-8") as f:
        json.dump(dict(saved, checkpoint=os.path.abspath(a.checkpoint), stochastic=a.stochastic,
                       env=cfg["env"]), f, ensure_ascii=False, indent=1)

    cache = twostage.open_stage1_cache(a.stage1_cache, contract)
    reg = ActionRegistry.from_config(cfg["actions"])
    for iid, data in real.items():
        start, sinfo = twostage.stage1_cached(data, contract, iid, cache, a.stage1_cache)
        for seed in range(a.seed_start, a.seed_start + a.seeds):
            torch.manual_seed(seed)
            bridge = OperatorBridge(data, reg, cfg["actions"]["repair_max_tries"],
                                    cfg["actions"]["max_vehicles"], cfg["actions"].get("max_remove"),
                                    cfg["objective"])
            selector = PolicySelector(policy, builder, data, bridge, cfg["env"],
                                      stochastic=a.stochastic)
            best, info, details = twostage.solve(data, contract, seed, start=start,
                                                 start_info=sinfo, selector=selector)
            files.add_run(iid, data, contract, seed, best.routes, info, details, orig=orig_days[iid])
            print(f"{iid} seed {seed} [{method}]: N {info['N']}, splits {info['splits']}, "
                  f"{info['km']} km, OT {info['overtime']} min, F {info['F']} "
                  f"({info['iters_stage2']} iters, {info['stop_reason_stage2']}), {info['sec']} s",
                  flush=True)
    print(f"Written to {files.out_dir}")


if __name__ == "__main__":
    main()
