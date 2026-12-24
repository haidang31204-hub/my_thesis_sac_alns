"""
Collect GAT pretraining data (phase A) along the roulette baseline trajectory (docs/gat_suggest.md section 9).

For each instance (by default only the train / val splits; the 8 real test days are not touched):
  1. The start solution = the STAGE-1 solution (alns.vrp.twostage.stage1_start, vehicle count fixed at N*),
     the same starting point as the baseline and DSAC; it must pass validate_complete.
  2. Run stage 2 of the baseline: the SAME `twostage.lns` loop, roulette, SA (D27), Ropke T0 from
     stage 1, cooling `cooling_rate(search.stage2, search.stage2.iterations)` as in the baseline (D24).
     The only difference from the baseline is that `no_improve` early stopping is off, so the trajectory reaches the deepest depth.
  3. At each depth D in `depths` (stage-2 iteration), take `states_per_depth` incumbents spaced
     `record_every` iterations apart (iterations D, D+5, ...). For each state S_t try `probes_per_state` random actions
     on a COPY -> labels feasible and delta = F(S_t) - F(S'_t) (before SA). Probes use a separate RNG, so the
     roulette trajectory is identical to a run without collection.
  The pretraining states therefore range from the stage-1 solution to deeply optimised solutions, close to the states DSAC
  sees during evaluation (up to 25,000 iterations).

Instance selection: by default every instance of `collect.splits`. `collect.per_scenario` (or `--per_scenario`)
draws a stratified sample: at most k instances per scenario (ngay_thuong / vua / song_ban_le), chosen at random with
`collect.seed`; this only applies to the train split, val is always taken in full so the val metric is the same across collections.

Incremental saving: each finished instance is written to `<output>_parts/<instance>.pkl` with a configuration signature
(contract_id + collection parameters). Rerunning the same command skips instances with the same signature, so an interruption
does not lose finished work. The file `<output>` is merged from the parts at the end.

Run (from the SAC-ALNS folder):
    python -m GAT.collect --config GAT/config.yaml --workers 6
    # pilot: 30 train instances per scenario + all 40 val, without depth 15,000
    python -m GAT.collect --per_scenario 30 --depths 0 100 1000 5000 --workers 6 --output GAT/data/gat_pilot.pkl
"""
import argparse
import copy
import json
import os
import pickle
import re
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
    """SA T0 as in the baseline / DSAC (D27): taken from the stage-1 result; if an older cache has no T0,
    recompute it following Ropke on the Clarke–Wright solution (as in sacd/env.py)."""
    T0 = (info or {}).get("T0")
    if T0 is None:
        T0 = start_temperature(data, clarke_wright_tw(data), cfg["objective"], cfg["search"])
    return T0


def record_iterations(col_cfg, depths=None):
    """{stage-2 iteration at which to take a state: depth}. Iteration i = before the (i+1)-th operator selection."""
    out = {}
    for depth in sorted(col_cfg["depths"] if depths is None else depths):
        for j in range(col_cfg["states_per_depth"]):
            out.setdefault(int(depth) + j * col_cfg["record_every"], int(depth))
    return out


class ProbeRecorder:
    """Selector wrapping Roulette: selects operators exactly like the baseline. Before the iterations in `record_at`, take
    the incumbent as a state and try probes on a copy with a separate RNG (the trajectory RNG is untouched).
    At iteration `snap_it`, snapshot the full trajectory state (current / best solution, T, Roulette,
    both RNGs) BEFORE selecting the operator, so a later run can continue to greater depths without restarting from 0.
    offset: absolute iteration of the first lns loop iteration (non-zero when continuing)."""

    def __init__(self, base, record_at, probe, snap_it, probe_rng, offset=0):
        self.base = base
        self.record_at = record_at
        self.probe = probe
        self.snap_it = snap_it
        self.probe_rng = probe_rng
        self.offset = offset
        self.snapshot = None

    def pick(self, rng, view):
        it = view["it"] + self.offset
        depth = self.record_at.get(it)
        if depth is not None:
            self.probe(view["cur"], view["F_cur"], it, depth)
        if it == self.snap_it:
            self.snapshot = {
                "it": it, "T": view["T"],
                "cur": [list(r) for r in view["cur"].routes],
                "best": [list(r) for r in view["best"].routes],
                "max_routes": view["cur"].max_routes,
                "roulette": copy.deepcopy(self.base),
                "traj_rng": copy.deepcopy(rng),
                "probe_rng": copy.deepcopy(self.probe_rng),
            }
        return self.base.pick(rng, view)

    def update(self, d, r, outcome, info=None):
        self.base.update(d, r, outcome, info)


def collect_instance(instance_id, data, split_name, cfg, registry, seed, stage1_cache=None,
                     depths=None, resume=None):
    """Collect states at the depths `depths` (default collect.depths).
    resume: trajectory snapshot of an earlier collection (every new depth must be > resume["it"]): continue from it
    instead of from the stage-1 solution; the result is identical to a single run from iteration 0.
    Return (states, records, snapshot) — the snapshot is taken right after the last depth."""
    from alns.vrp.solution import CvrptwState
    act_cfg, col_cfg, obj_cfg = cfg["actions"], cfg["collect"], cfg["objective"]
    s2 = cfg["search"]["stage2"]
    bridge = OperatorBridge(data, registry, act_cfg["repair_max_tries"],
                            act_cfg["max_vehicles"], act_cfg.get("max_remove"), obj_cfg)
    record_at = record_iterations(col_cfg, depths)
    snap_it = max(record_at) + 1

    if resume is None:
        state, info = stage1_start(data, cfg, seed=0, cache=stage1_cache, instance_id=instance_id)
        ok, reason = validate_complete(data, state, state.max_routes)
        if not ok:
            print(f"[skip] {instance_id}: initial solution invalid ({reason})")
            return [], [], None
        best, offset, T0 = None, 0, sa_start(data, cfg, info)
        traj_rng = np.random.default_rng(seed)
        probe_rng = np.random.default_rng(seed + 1)
        roulette = Roulette(registry, cfg["search"]["roulette"])
    else:
        assert min(record_at) > resume["it"], "new depths must come after the snapshot"
        tt = data["travel_times"]
        state = CvrptwState([list(r) for r in resume["cur"]], tt, max_routes=resume["max_routes"])
        best = CvrptwState([list(r) for r in resume["best"]], tt, max_routes=resume["max_routes"])
        offset, T0 = resume["it"], resume["T"]
        traj_rng = copy.deepcopy(resume["traj_rng"])
        probe_rng = copy.deepcopy(resume["probe_rng"])
        roulette = copy.deepcopy(resume["roulette"])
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

    selector = ProbeRecorder(roulette, record_at, probe, snap_it, probe_rng, offset)
    lns(data, bridge, state, obj_cfg, traj_rng, 2, snap_it + 1 - offset, T0,
        cooling_rate(s2, s2["iterations"]), selector, no_improve=None, best=best)
    return states, records, selector.snapshot


def _job(job):
    """One instance (module-level function so multiprocessing can pickle it)."""
    instance_id, data, split_name, cfg, seed, cache, depths, resume = job
    registry = ActionRegistry.from_config(cfg["actions"])
    t0 = time.time()
    states, records, snapshot = collect_instance(instance_id, data, split_name, cfg, registry, seed,
                                                 cache, depths, resume)
    return instance_id, split_name, states, records, snapshot, time.time() - t0


def keep_depths(states, records, depths):
    """Filter states / records by depth and renumber state_idx."""
    depths = set(depths)
    remap, out_states = {}, []
    for i, st in enumerate(states):
        if st["depth"] in depths:
            remap[i] = len(out_states)
            out_states.append(st)
    out_records = [dict(r, state_idx=remap[r["state_idx"]]) for r in records
                   if r["state_idx"] in remap]
    return out_states, out_records


def merge_part(part, states, records, snapshot, depths, sec):
    """Append new states (depths after the snapshot) to the old part; state_idx of the new part is shifted by the old state count."""
    n = len(part["states"])
    return {"signature": part["signature"], "depths": sorted(set(part["depths"]) | set(depths)),
            "states": part["states"] + states,
            "records": part["records"] + [dict(r, state_idx=r["state_idx"] + n) for r in records],
            "snapshot": snapshot, "sec": part.get("sec", 0) + sec}


def instance_seed(base, instance_id):
    return base * 100003 + zlib.crc32(instance_id.encode()) % 100003


def scenario(instance_id):
    """train_song_ban_le_0012 -> song_ban_le; real day real_25.09.2026 -> real."""
    if instance_id.startswith("real_"):
        return "real"
    return re.sub(r"^(train|val|test)_|_\d+$", "", instance_id)


def stratified(ids, per_scenario, seed):
    """At most per_scenario instances per scenario, chosen at random with seed; original order kept."""
    rng = np.random.default_rng(seed)
    groups = {}
    for i in ids:
        groups.setdefault(scenario(i), []).append(i)
    keep = set()
    for name in sorted(groups):
        g = groups[name]
        pick = rng.choice(len(g), size=min(per_scenario, len(g)), replace=False)
        keep.update(g[j] for j in pick)
    return [i for i in ids if i in keep]


def select_instances(split, col_cfg, limit=None):
    """{split: [instance_id]} to collect. per_scenario only applies to train (val is taken in full)."""
    out = {}
    k = col_cfg.get("per_scenario")
    for split_name in col_cfg.get("splits", ["train", "val"]):
        ids = list(split[split_name])
        if k and split_name == "train":
            ids = stratified(ids, k, col_cfg["seed"])
        out[split_name] = ids[:limit]
    return out


def signature(cfg):
    """Signature for reusing collected parts: contract + every parameter that affects states / labels."""
    c = cfg["collect"]
    keys = ["states_per_depth", "record_every", "probes_per_state", "seed"]
    # depths are not included: a part records the depths it holds; new depths continue from the snapshot
    return json.dumps({"contract_id": contract_id(cfg), "stage2": cfg["search"]["stage2"],
                       "roulette": cfg["search"]["roulette"],
                       **{k: c[k] for k in keys}}, sort_keys=True)


def part_path(parts_dir, instance_id):
    return os.path.join(parts_dir, instance_id + ".pkl")


def load_part(parts_dir, instance_id, sig):
    path = part_path(parts_dir, instance_id)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        part = pickle.load(f)
    return part if part.get("signature") == sig else None


def save_part(parts_dir, instance_id, part):
    os.makedirs(parts_dir, exist_ok=True)
    tmp = part_path(parts_dir, instance_id) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(part, f)
    os.replace(tmp, part_path(parts_dir, instance_id))       # atomic write: an interruption cannot corrupt the file


def collect(cfg, limit=None, workers=1, parts_dir=None):
    """limit: only collect the first `limit` instances of each split after sampling (quick check).
    workers > 1: run several instances in parallel (large instances first for load balancing); each instance has a fixed
    seed, so the result is identical to a sequential run (state_idx is renumbered in split / instance order).
    parts_dir: folder holding each instance (with its trajectory snapshot). For an instance with a part of the same signature:
      - all requested depths present: reuse it (filtered if the part has extra depths);
      - depths missing and all missing depths after the snapshot: continue from the snapshot and append to the old part;
      - a missing depth before the snapshot (e.g. adding 2,000 when 5,000 exists): collect again from iteration 0."""
    col_cfg = cfg["collect"]
    registry = ActionRegistry.from_config(cfg["actions"])
    instances, split, source = load_or_create_instances(cfg["data"])
    stage1_cache = load_stage1_cache(col_cfg.get("stage1_cache"), cfg)
    chosen = select_instances(split, col_cfg, limit)
    sig = signature(cfg)
    want = sorted(int(d) for d in col_cfg["depths"])

    done, order, jobs, parts = {}, [], [], {}
    n_extend = 0
    for split_name, ids in chosen.items():
        for instance_id in ids:
            order.append(instance_id)
            part = load_part(parts_dir, instance_id, sig) if parts_dir else None
            depths, resume = want, None
            if part is not None:
                missing = sorted(set(want) - set(part["depths"]))
                if not missing:
                    done[instance_id] = keep_depths(part["states"], part["records"], want)
                    continue
                if part.get("snapshot") and missing[0] > part["snapshot"]["it"]:
                    parts[instance_id] = part
                    depths, resume = missing, part["snapshot"]
                    n_extend += 1
            cache = None
            if stage1_cache is not None and instance_id in stage1_cache["routes"]:
                cache = {"routes": {instance_id: stage1_cache["routes"][instance_id]},
                         "info": {instance_id: stage1_cache["info"].get(instance_id, {})}}
            jobs.append((instance_id, instances[instance_id], split_name, cfg,
                         instance_seed(col_cfg["seed"], instance_id), cache, depths, resume))
    jobs.sort(key=lambda j: -j[1]["dimension"])               # large instances first: less waiting at the end
    n_cached = sum(j[5] is not None for j in jobs)
    counts = {s: f"{len(ids)} ({', '.join(f'{k} {v}' for k, v in sorted(_count(ids).items()))})"
              for s, ids in chosen.items()}
    print(f"[collect] selected {counts}", flush=True)
    print(f"[collect] {len(jobs)} instances to collect ({n_extend} continued from a snapshot), "
          f"{len(done)} already complete in {parts_dir}, "
          f"{n_cached} with stage 1 in the cache, depths {sorted(col_cfg['depths'])} x "
          f"{col_cfg['states_per_depth']} states, {workers} processes", flush=True)

    start = time.time()
    if workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        pool = mp.Pool(workers)
        results = pool.imap_unordered(_job, jobs)
    else:
        pool = None
        results = map(_job, jobs)
    try:
        for n, (iid, split_name, states, records, snapshot, sec) in enumerate(results, 1):
            if iid in parts:
                part = merge_part(parts[iid], states, records, snapshot,
                                  sorted(set(want) - set(parts[iid]["depths"])), sec)
            else:
                part = {"signature": sig, "depths": want, "states": states, "records": records,
                        "snapshot": snapshot, "sec": sec}
            if parts_dir:
                save_part(parts_dir, iid, part)
            done[iid] = keep_depths(part["states"], part["records"], want)
            n_feas = sum(r["feasible"] for r in records)
            print(f"[{split_name}] {n}/{len(jobs)} {iid}: states={len(states)} "
                  f"records={len(records)} feasible={n_feas}/{len(records)} {sec:.0f} s "
                  f"(total {time.time() - start:.0f} s)", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    all_states, all_records = [], []
    for instance_id in order:
        states, records = done[instance_id]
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
        "collected": chosen,                 # instances actually collected (after sampling)
        "instance_source": source,
        "split": split,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.time() - start, 1),
    }
    return {"meta": meta, "instances": instances,
            "states": all_states, "records": all_records}


def _count(ids):
    out = {}
    for i in ids:
        out[scenario(i)] = out.get(scenario(i), 0) + 1
    return out


def print_class_balance(records):
    for split_name in ["train", "val", "test"]:
        rows = [r for r in records if r["split"] == split_name]
        if not rows:
            continue
        p = np.mean([r["feasible"] for r in rows])
        print(f"  {split_name}: {len(rows)} records, feasible rate = {p:.3f}")
    print("  (A feasible rate close to 1.0 means the feasibility label carries almost no information)")
    depths = sorted({r["depth"] for r in records})
    for depth in depths:
        rows = [r for r in records if r["depth"] == depth]
        feas = [r for r in rows if r["feasible"]]
        imp = np.mean([r["delta"] > 1e-9 for r in feas]) if feas else float("nan")
        print(f"  depth {depth:>6}: {len(rows)} records, feasible {len(feas) / len(rows):.3f}, "
              f"improving (delta > 0) {imp:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join("GAT", "config.yaml"))
    parser.add_argument("--limit", type=int, default=None, help="instances per split (quick check)")
    parser.add_argument("--depths", type=int, nargs="+", default=None, help="override collect.depths")
    parser.add_argument("--workers", type=int, default=None, help="override collect.workers")
    parser.add_argument("--per_scenario", type=int, default=None,
                        help="stratified sample: at most k train instances per scenario (overrides collect.per_scenario)")
    parser.add_argument("--output", default=None, help="override collect.output")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.depths is not None:
        cfg["collect"]["depths"] = args.depths
    if args.output is not None:
        cfg["collect"]["output"] = args.output
    if args.per_scenario is not None:
        cfg["collect"]["per_scenario"] = args.per_scenario
    workers = args.workers if args.workers is not None else cfg["collect"].get("workers", 1)

    out = cfg["collect"]["output"]
    dataset = collect(cfg, args.limit, workers, parts_dir=os.path.splitext(out)[0] + "_parts")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(dataset, f)
    with open(os.path.splitext(out)[0] + "_split.json", "w", encoding="utf-8") as f:
        json.dump(dataset["meta"]["split"], f, indent=2)

    print(f"Saved {len(dataset['records'])} records / {len(dataset['states'])} states -> {out}")
    print_class_balance(dataset["records"])


if __name__ == "__main__":
    main()
