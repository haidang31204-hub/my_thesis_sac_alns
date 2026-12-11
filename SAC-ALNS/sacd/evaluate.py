"""
Đánh giá chính sách DSAC đã train trên 8 ngày thật, trong ĐÚNG vòng lặp ALNS của baseline
(alns.vrp.twostage): cùng nghiệm giai đoạn 1 (data/stage1_cache.pkl, D26), cùng SA, làm nguội,
dừng sớm, ngân sách giai đoạn 2, cùng định dạng file kết quả (alns/vrp/outputs.py); chỉ khác
bộ chọn operator (sacd.selector.PolicySelector) và cột method = dsac_standalone / dsac_gat.

Chạy từ thư mục SAC-ALNS:
    python -m sacd.evaluate --mode standalone --checkpoint logs/standalone/<run>/model/best --seeds 5
    python -m sacd.evaluate --mode frozen_gat --checkpoint logs/frozen_gat/<run>/model/best --seeds 5
Kết quả: results/<ngày-giờ>_dsac_<mode>/ (summary.csv, routes.csv, stops.csv, runs/, ...).
So với baseline: đọc summary.csv của hai thư mục, ghép theo (instance, seed).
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
    """Đọc policy.pth; từ chối checkpoint làm với registry / objective / state khác."""
    with open(os.path.join(ckpt_dir, "agent_config.json"), encoding="utf-8") as f:
        saved = json.load(f)
    reg = ActionRegistry.from_config(cfg["actions"])
    expect = {"registry_id": reg.registry_id(), "objective_id": cfg["objective"].get("id"),
              "obs_dim": obs_dim, "num_actions": reg.num_actions,
              "encoder_artifact_id": encoder_artifact_id}
    for k, v in expect.items():
        if saved.get(k) != v:
            raise ValueError(f"Checkpoint mismatch on '{k}': {saved.get(k)} != {v}")
    policy = CateoricalPolicy(obs_dim, reg.num_actions, saved.get("hidden_dim", 256))
    policy.load(os.path.join(ckpt_dir, "policy.pth"))
    return policy, saved


def main():
    ap = argparse.ArgumentParser(description="Đánh giá DSAC trên ngày thật, cùng vòng lặp với baseline")
    ap.add_argument("--config", default=os.path.join("config", "sacd.yaml"))
    ap.add_argument("--mode", choices=["standalone", "frozen_gat"], default="standalone")
    ap.add_argument("--checkpoint", required=True, help="thư mục model, vd logs/standalone/<run>/model/best_stochastic")
    ap.add_argument("--gat_checkpoint", default=None)
    ap.add_argument("--data", default=os.path.join("..", "Data", "Transcational Data"))
    ap.add_argument("--days", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed_start", type=int, default=0,
                    help="seed đầu tiên; chạy seed seed_start .. seed_start+seeds-1 (chạy bù seed thiếu)")
    ap.add_argument("--iters", type=int, default=None, help="số vòng giai đoạn 2 (mặc định theo contract)")
    ap.add_argument("--stochastic", action="store_true", help="lấy mẫu action thay vì chọn argmax")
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
    builder = StateBuilder(ActionRegistry.from_config(cfg["actions"]), encoder)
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
            print(f"{iid} seed {seed} [{method}]: N {info['N']}, tách {info['splits']}, "
                  f"{info['km']} km, OT {info['overtime']} phút, F {info['F']} "
                  f"({info['iters_stage2']} vòng, {info['stop_reason_stage2']}), {info['sec']} s",
                  flush=True)
    print(f"Đã ghi vào {files.out_dir}")


if __name__ == "__main__":
    main()
