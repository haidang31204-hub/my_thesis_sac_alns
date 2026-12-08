"""
Thu dữ liệu pretrain GAT (Giai đoạn A), trên quỹ đạo của baseline roulette (docs/gat_suggest.md mục 9).

Với mỗi instance (mặc định chỉ split train / val; 8 ngày thật ở test không bị chạm):
  1. Nghiệm đầu = nghiệm GIAI ĐOẠN 1 (alns.vrp.twostage.stage1_start, số xe khóa ở N*),
     giống điểm bắt đầu của baseline và DSAC; phải qua validate_complete.
  2. Chạy giai đoạn 2 của baseline: CÙNG vòng lặp `twostage.lns`, Roulette, SA (D27), T0 Ropke từ
     giai đoạn 1, làm nguội `cooling_rate(search.stage2, search.stage2.iterations)` như baseline (D24).
     Khác baseline duy nhất ở chỗ tắt dừng sớm `no_improve`, để quỹ đạo tới đủ độ sâu sâu nhất.
  3. Ở mỗi độ sâu D trong `depths` (vòng giai đoạn 2), lấy `states_per_depth` incumbent cách nhau
     `record_every` vòng (vòng D, D+5, ...). Với mỗi state S_t thử `probes_per_state` action ngẫu nhiên
     trên BẢN SAO -> nhãn feasible và delta = F(S_t) - F(S'_t) (trước SA). Probe dùng RNG riêng nên
     quỹ đạo roulette giống hệt khi không thu.
  Nhờ vậy state pretrain trải từ nghiệm giai đoạn 1 tới nghiệm đã tối ưu sâu, gần với state DSAC gặp
  khi đánh giá (tới 25.000 vòng), thay vì chỉ 200 vòng đầu với action ngẫu nhiên như trước.

Chạy (từ thư mục SAC-ALNS):
    python -m GAT.collect --config GAT/config.yaml --workers 4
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
from alns.vrp.twostage import (Roulette, cooling_rate, lns, load_stage1_cache, stage1_start,
                               start_temperature)
from alns.vrp.instances import load_or_create_instances
from alns.vrp.routing import objective, validate_complete
from alns.vrp.contract import load_config
from alns.vrp.outputs import contract_id


def sa_start(data, cfg, info):
    """T0 của SA như baseline / DSAC (D27): lấy từ kết quả giai đoạn 1; cache cũ không có T0 thì
    tính lại theo Ropke trên nghiệm Clarke–Wright (giống sacd/env.py)."""
    T0 = (info or {}).get("T0")
    if T0 is None:
        T0 = start_temperature(data, clarke_wright_tw(data), cfg["objective"], cfg["search"])
    return T0


def record_iterations(col_cfg):
    """{vòng giai đoạn 2 cần lấy state: độ sâu}. Vòng i = trước lần chọn operator thứ i+1."""
    out = {}
    for depth in sorted(col_cfg["depths"]):
        for j in range(col_cfg["states_per_depth"]):
            out.setdefault(int(depth) + j * col_cfg["record_every"], int(depth))
    return out


class ProbeRecorder:
    """Bộ chọn bọc Roulette: chọn operator y hệt baseline. Trước các vòng trong `record_at`, lấy
    incumbent làm state và thử probe trên bản sao bằng RNG riêng (không đụng RNG quỹ đạo)."""

    def __init__(self, base, record_at, probe):
        self.base = base
        self.record_at = record_at
        self.probe = probe

    def pick(self, rng, view):
        depth = self.record_at.get(view["it"])
        if depth is not None:
            self.probe(view["cur"], view["F_cur"], view["it"], depth)
        return self.base.pick(rng, view)

    def update(self, d, r, outcome, info=None):
        self.base.update(d, r, outcome, info)


def collect_instance(instance_id, data, split_name, cfg, registry, seed, stage1_cache=None):
    act_cfg, col_cfg, obj_cfg = cfg["actions"], cfg["collect"], cfg["objective"]
    s2 = cfg["search"]["stage2"]
    bridge = OperatorBridge(data, registry, act_cfg["repair_max_tries"],
                            act_cfg["max_vehicles"], act_cfg.get("max_remove"), obj_cfg)

    state, info = stage1_start(data, cfg, seed=0, cache=stage1_cache, instance_id=instance_id)
    ok, reason = validate_complete(data, state, state.max_routes)
    if not ok:
        print(f"[skip] {instance_id}: initial solution invalid ({reason})")
        return [], []

    traj_rng = np.random.default_rng(seed)
    probe_rng = np.random.default_rng(seed + 1)
    states, records = [], []

    def probe(cur, F_cur, it, depth):
        state_idx = len(states)
        states.append({"instance_id": instance_id, "routes": copy.deepcopy(cur.routes),
                       "objective": F_cur, "step": it, "depth": depth})
        for _ in range(col_cfg["probes_per_state"]):
            action_id = int(probe_rng.integers(registry.num_actions))
            probe_seed = int(probe_rng.integers(2**31 - 1))
            cand, tries = bridge.try_action(cur, action_id, np.random.default_rng(probe_seed))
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
                "step": it,
                "depth": depth,
            })

    record_at = record_iterations(col_cfg)
    iters = max(record_at) + 1
    selector = ProbeRecorder(Roulette(registry, cfg["search"]["roulette"]), record_at, probe)
    lns(data, bridge, state, obj_cfg, traj_rng, 2, iters, sa_start(data, cfg, info),
        cooling_rate(s2, s2["iterations"]), selector, no_improve=None)
    return states, records


def _job(job):
    """Một instance (hàm cấp module để multiprocessing pickle được)."""
    instance_id, data, split_name, cfg, seed, cache = job
    registry = ActionRegistry.from_config(cfg["actions"])
    t0 = time.time()
    states, records = collect_instance(instance_id, data, split_name, cfg, registry, seed, cache)
    return instance_id, split_name, states, records, time.time() - t0


def instance_seed(base, instance_id):
    return base * 100003 + zlib.crc32(instance_id.encode()) % 100003


def collect(cfg, limit=None, workers=1):
    """limit: chỉ thu `limit` instance đầu mỗi split (kiểm tra nhanh).
    workers > 1: chạy song song nhiều instance; mỗi instance seed cố định nên kết quả giống hệt
    chạy tuần tự (state_idx được đánh lại theo thứ tự split / instance)."""
    col_cfg = cfg["collect"]
    registry = ActionRegistry.from_config(cfg["actions"])
    instances, split, source = load_or_create_instances(cfg["data"])
    stage1_cache = load_stage1_cache(col_cfg.get("stage1_cache"), cfg)

    jobs = []
    for split_name in col_cfg.get("splits", ["train", "val"]):
        for instance_id in split[split_name][:limit]:
            cache = None
            if stage1_cache is not None and instance_id in stage1_cache["routes"]:
                cache = {"routes": {instance_id: stage1_cache["routes"][instance_id]},
                         "info": {instance_id: stage1_cache["info"].get(instance_id, {})}}
            jobs.append((instance_id, instances[instance_id], split_name, cfg,
                         instance_seed(col_cfg["seed"], instance_id), cache))
    n_cached = sum(j[5] is not None for j in jobs)
    print(f"[collect] {len(jobs)} instance, {n_cached} có sẵn giai đoạn 1 trong cache, "
          f"độ sâu {sorted(col_cfg['depths'])} x {col_cfg['states_per_depth']} state, "
          f"{workers} tiến trình", flush=True)

    start = time.time()
    if workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        pool = mp.Pool(workers)
        results = pool.imap_unordered(_job, jobs)
    else:
        pool = None
        results = map(_job, jobs)
    done = {}
    try:
        for n, (iid, split_name, states, records, sec) in enumerate(results, 1):
            done[iid] = (states, records)
            n_feas = sum(r["feasible"] for r in records)
            print(f"[{split_name}] {n}/{len(jobs)} {iid}: states={len(states)} "
                  f"records={len(records)} feasible={n_feas}/{len(records)} {sec:.0f} s "
                  f"(tổng {time.time() - start:.0f} s)", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    all_states, all_records = [], []
    for job in jobs:
        states, records = done[job[0]]
        offset = len(all_states)
        for r in records:
            r["state_idx"] += offset
        all_states += states
        all_records += records

    meta = {
        "registry": registry.to_dict(),
        "registry_id": registry.registry_id(),
        "contract_id": contract_id(cfg),
        "objective": cfg["objective"],
        "actions": cfg["actions"],
        "collect": col_cfg,
        "behavior": "roulette_stage2",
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
    depths = sorted({r["depth"] for r in records})
    for depth in depths:
        rows = [r for r in records if r["depth"] == depth]
        feas = [r for r in rows if r["feasible"]]
        imp = np.mean([r["delta"] > 1e-9 for r in feas]) if feas else float("nan")
        print(f"  độ sâu {depth:>6}: {len(rows)} records, feasible {len(feas) / len(rows):.3f}, "
              f"cải thiện (delta > 0) {imp:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join("GAT", "config.yaml"))
    parser.add_argument("--limit", type=int, default=None, help="số instance mỗi split (kiểm tra nhanh)")
    parser.add_argument("--depths", type=int, nargs="+", default=None, help="ghi đè collect.depths")
    parser.add_argument("--workers", type=int, default=None, help="ghi đè collect.workers")
    parser.add_argument("--output", default=None, help="ghi đè collect.output")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.depths is not None:
        cfg["collect"]["depths"] = args.depths
    if args.output is not None:
        cfg["collect"]["output"] = args.output
    workers = args.workers if args.workers is not None else cfg["collect"].get("workers", 1)

    dataset = collect(cfg, args.limit, workers)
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
