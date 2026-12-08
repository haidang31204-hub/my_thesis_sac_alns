"""
Thu dữ liệu pretrain GAT (Giai đoạn A).

Với mỗi instance:
  1. Nghiệm đầu = nghiệm GIAI ĐOẠN 1 (alns.vrp.twostage.stage1_start, số xe khóa ở N*),
     giống điểm bắt đầu của DSAC; phải qua validate_complete.
  2. Chạy trajectory ALNS: action ngẫu nhiên + SA (behavior policy đơn giản). SA giống baseline và
     DSAC (D27): T0 theo Ropke (tính trên nghiệm Clarke–Wright ở giai đoạn 1, dùng lại ở giai đoạn 2),
     hệ số làm nguội tự chỉnh `cooling_rate(search.stage2, steps_per_instance)` (D24), hạ nhiệt 1 lần/vòng.
  3. Cứ `record_every` vòng: lấy incumbent S_t làm state, thử `probes_per_state`
     action trên BẢN SAO -> nhãn feasible và delta = F(S_t) - F(S'_t) (trước SA).

Chạy (từ thư mục SAC-ALNS):
    python -m GAT.collect --config GAT/config.yaml
"""
import argparse
import copy
import json
import os
import pickle
import time
import zlib

import numpy as np

from alns.vrp.actions import ActionRegistry, OperatorBridge
from alns.vrp.initial import clarke_wright_tw
from alns.vrp.twostage import cooling_rate, load_stage1_cache, stage1_start, start_temperature
from alns.vrp.instances import load_or_create_instances
from alns.vrp.routing import objective, validate_complete, sa_accept
from alns.vrp.contract import load_config
from alns.vrp.outputs import contract_id


def sa_start(data, cfg, info):
    """T0 của SA như baseline / DSAC (D27): lấy từ kết quả giai đoạn 1; cache cũ không có T0 thì
    tính lại theo Ropke trên nghiệm Clarke–Wright (giống sacd/env.py)."""
    T0 = (info or {}).get("T0")
    if T0 is None:
        T0 = start_temperature(data, clarke_wright_tw(data), cfg["objective"], cfg["search"])
    return T0


def collect_instance(instance_id, data, split_name, cfg, registry, seed, stage1_cache=None):
    act_cfg, col_cfg, obj_cfg = cfg["actions"], cfg["collect"], cfg["objective"]
    rng = np.random.default_rng(seed)
    bridge = OperatorBridge(data, registry, act_cfg["repair_max_tries"],
                            act_cfg["max_vehicles"], act_cfg.get("max_remove"), obj_cfg)

    state, info = stage1_start(data, cfg, seed=0, cache=stage1_cache, instance_id=instance_id)
    ok, reason = validate_complete(data, state, state.max_routes)
    if not ok:
        print(f"[skip] {instance_id}: initial solution invalid ({reason})")
        return [], []

    F_cur = objective(data, state, obj_cfg)
    T = sa_start(data, cfg, info)
    cooling = cooling_rate(cfg["search"]["stage2"], col_cfg["steps_per_instance"])

    states, records = [], []
    for t in range(col_cfg["steps_per_instance"]):
        if t % col_cfg["record_every"] == 0:
            state_idx = len(states)
            states.append({"instance_id": instance_id,
                           "routes": copy.deepcopy(state.routes),
                           "objective": F_cur, "step": t})
            for _ in range(col_cfg["probes_per_state"]):
                action_id = int(rng.integers(registry.num_actions))
                probe_seed = int(rng.integers(2**31 - 1))
                cand, tries = bridge.try_action(
                    state, action_id, np.random.default_rng(probe_seed))
                feasible = cand is not None
                delta = F_cur - objective(data, cand, obj_cfg) if feasible else float("nan")
                records.append({
                    "state_idx": state_idx,
                    "instance_id": instance_id,
                    "split": split_name,
                    "action_id": action_id,
                    "probe_seed": probe_seed,
                    "repair_tries": tries,
                    "feasible": int(feasible),
                    "delta": float(delta),
                })

        # bước trajectory (behavior policy)
        action_id = int(rng.integers(registry.num_actions))
        cand, _ = bridge.try_action(state, action_id, rng)
        if cand is not None:
            F_cand = objective(data, cand, obj_cfg)
            if sa_accept(F_cand - F_cur, T, rng):
                state, F_cur = cand, F_cand
        T *= cooling

    return states, records


def collect(cfg, limit=None):
    """limit: chỉ thu `limit` instance đầu mỗi split (kiểm tra nhanh)."""
    registry = ActionRegistry.from_config(cfg["actions"])
    instances, split, source = load_or_create_instances(cfg["data"])
    seed = cfg["collect"]["seed"]
    stage1_cache = load_stage1_cache(cfg["collect"].get("stage1_cache"), cfg)

    all_states, all_records = [], []
    start = time.time()
    for split_name in ["train", "val", "test"]:
        for k, instance_id in enumerate(split[split_name][:limit]):
            states, records = collect_instance(
                instance_id, instances[instance_id], split_name, cfg, registry,
                seed=seed * 100003 + zlib.crc32(instance_id.encode()) % 100003,
                stage1_cache=stage1_cache)
            offset = len(all_states)
            for r in records:
                r["state_idx"] += offset
            all_states += states
            all_records += records
            n_feas = sum(r["feasible"] for r in records)
            print(f"[{split_name}] {instance_id}: states={len(states)} "
                  f"records={len(records)} feasible={n_feas}/{len(records)}")

    meta = {
        "registry": registry.to_dict(),
        "registry_id": registry.registry_id(),
        "contract_id": contract_id(cfg),
        "objective": cfg["objective"],
        "actions": cfg["actions"],
        "collect": cfg["collect"],
        "instance_source": source,
        "split": split,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.time() - start, 1),
    }
    return {"meta": meta, "instances": instances,
            "states": all_states, "records": all_records}


def print_class_balance(records):
    for split_name in ["train", "val", "test"]:
        rows = [r for r in records if r["split"] == split_name]
        if not rows:
            continue
        p = np.mean([r["feasible"] for r in rows])
        print(f"  {split_name}: {len(rows)} records, feasible rate = {p:.3f}")
    print("  (Tỷ lệ feasible gần 1.0 nghĩa là nhãn feasibility gần như không có thông tin)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join("GAT", "config.yaml"))
    parser.add_argument("--limit", type=int, default=None, help="số instance mỗi split (kiểm tra nhanh)")
    parser.add_argument("--steps", type=int, default=None, help="ghi đè collect.steps_per_instance")
    parser.add_argument("--output", default=None, help="ghi đè collect.output")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.steps is not None:
        cfg["collect"]["steps_per_instance"] = args.steps
    if args.output is not None:
        cfg["collect"]["output"] = args.output

    dataset = collect(cfg, args.limit)
    out = cfg["collect"]["output"]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(dataset, f)
    with open(os.path.splitext(out)[0] + "_split.json", "w", encoding="utf-8") as f:
        json.dump(dataset["meta"]["split"], f, indent=2)

    print(f"Saved {len(dataset['records'])} records / {len(dataset['states'])} states -> {out}")
    print_class_balance(dataset["records"])


if __name__ == "__main__":
    main()
