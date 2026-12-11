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

Chọn instance: mặc định mọi instance của `collect.splits`. `collect.per_scenario` (hoặc `--per_scenario`)
lấy mẫu phân tầng: tối đa k instance mỗi kịch bản (ngay_thuong / vua / song_ban_le), chọn ngẫu nhiên theo
`collect.seed`; chỉ áp cho split train, val luôn lấy đủ để thước đo val giống nhau giữa các lần thu.

Lưu dần: mỗi instance thu xong được ghi vào `<output>_parts/<instance>.pkl` kèm chữ ký cấu hình
(contract_id + tham số thu). Chạy lại cùng lệnh thì bỏ qua instance đã có cùng chữ ký, nên dừng giữa chừng
không mất phần đã thu. File `<output>` được gộp từ các phần ở cuối.

Chạy (từ thư mục SAC-ALNS):
    python -m GAT.collect --config GAT/config.yaml --workers 6
    # pilot: 30 instance train mỗi kịch bản + đủ 40 val, bỏ độ sâu 15.000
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
    """T0 của SA như baseline / DSAC (D27): lấy từ kết quả giai đoạn 1; cache cũ không có T0 thì
    tính lại theo Ropke trên nghiệm Clarke–Wright (giống sacd/env.py)."""
    T0 = (info or {}).get("T0")
    if T0 is None:
        T0 = start_temperature(data, clarke_wright_tw(data), cfg["objective"], cfg["search"])
    return T0


def record_iterations(col_cfg, depths=None):
    """{vòng giai đoạn 2 cần lấy state: độ sâu}. Vòng i = trước lần chọn operator thứ i+1."""
    out = {}
    for depth in sorted(col_cfg["depths"] if depths is None else depths):
        for j in range(col_cfg["states_per_depth"]):
            out.setdefault(int(depth) + j * col_cfg["record_every"], int(depth))
    return out


class ProbeRecorder:
    """Bộ chọn bọc Roulette: chọn operator y hệt baseline. Trước các vòng trong `record_at`, lấy
    incumbent làm state và thử probe trên bản sao bằng RNG riêng (không đụng RNG quỹ đạo).
    Ở vòng `snap_it` chụp lại toàn bộ trạng thái quỹ đạo (nghiệm hiện tại / tốt nhất, T, Roulette,
    hai RNG) TRƯỚC khi chọn operator, để sau này chạy tiếp tới độ sâu lớn hơn mà không chạy lại từ 0.
    offset: vòng tuyệt đối của vòng lặp lns đầu tiên (khác 0 khi chạy tiếp)."""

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
    """Thu state ở các độ sâu `depths` (mặc định collect.depths).
    resume: ảnh chụp quỹ đạo của lần thu trước (mọi độ sâu mới phải > resume["it"]): chạy tiếp từ đó
    thay vì từ nghiệm giai đoạn 1; kết quả giống hệt chạy một lần từ vòng 0.
    Trả (states, records, snapshot) — snapshot chụp ngay sau độ sâu cuối cùng."""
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
        assert min(record_at) > resume["it"], "độ sâu mới phải nằm sau ảnh chụp"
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
    """Một instance (hàm cấp module để multiprocessing pickle được)."""
    instance_id, data, split_name, cfg, seed, cache, depths, resume = job
    registry = ActionRegistry.from_config(cfg["actions"])
    t0 = time.time()
    states, records, snapshot = collect_instance(instance_id, data, split_name, cfg, registry, seed,
                                                 cache, depths, resume)
    return instance_id, split_name, states, records, snapshot, time.time() - t0


def keep_depths(states, records, depths):
    """Lọc state / record theo độ sâu và đánh lại state_idx."""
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
    """Nối state mới (độ sâu sau ảnh chụp) vào phần cũ; state_idx của phần mới dời theo số state cũ."""
    n = len(part["states"])
    return {"signature": part["signature"], "depths": sorted(set(part["depths"]) | set(depths)),
            "states": part["states"] + states,
            "records": part["records"] + [dict(r, state_idx=r["state_idx"] + n) for r in records],
            "snapshot": snapshot, "sec": part.get("sec", 0) + sec}


def instance_seed(base, instance_id):
    return base * 100003 + zlib.crc32(instance_id.encode()) % 100003


def scenario(instance_id):
    """train_song_ban_le_0012 -> song_ban_le; ngày thật real_25.09.2026 -> real."""
    if instance_id.startswith("real_"):
        return "real"
    return re.sub(r"^(train|val|test)_|_\d+$", "", instance_id)


def stratified(ids, per_scenario, seed):
    """Tối đa per_scenario instance mỗi kịch bản, chọn ngẫu nhiên theo seed; giữ thứ tự gốc."""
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
    """{split: [instance_id]} sẽ thu. per_scenario chỉ áp cho train (val lấy đủ)."""
    out = {}
    k = col_cfg.get("per_scenario")
    for split_name in col_cfg.get("splits", ["train", "val"]):
        ids = list(split[split_name])
        if k and split_name == "train":
            ids = stratified(ids, k, col_cfg["seed"])
        out[split_name] = ids[:limit]
    return out


def signature(cfg):
    """Chữ ký để dùng lại phần đã thu: contract + mọi tham số ảnh hưởng tới state / nhãn."""
    c = cfg["collect"]
    keys = ["states_per_depth", "record_every", "probes_per_state", "seed"]
    # không gồm depths: phần đã thu ghi riêng các độ sâu đã có, thêm độ sâu thì chạy tiếp từ ảnh chụp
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
    os.replace(tmp, part_path(parts_dir, instance_id))       # ghi nguyên tử: dừng giữa lúc ghi không hỏng file


def collect(cfg, limit=None, workers=1, parts_dir=None):
    """limit: chỉ thu `limit` instance đầu mỗi split sau khi chọn mẫu (kiểm tra nhanh).
    workers > 1: chạy song song nhiều instance (instance lớn chạy trước để cân tải); mỗi instance seed cố
    định nên kết quả giống hệt chạy tuần tự (state_idx được đánh lại theo thứ tự split / instance).
    parts_dir: thư mục lưu từng instance (kèm ảnh chụp quỹ đạo). Với instance đã có phần cùng chữ ký:
      - đủ mọi độ sâu yêu cầu: dùng lại (lọc bớt nếu phần có thêm độ sâu khác);
      - thiếu độ sâu và mọi độ sâu thiếu nằm sau ảnh chụp: chạy tiếp từ ảnh chụp, nối vào phần cũ;
      - thiếu độ sâu nằm trước ảnh chụp (vd thêm 2.000 khi đã có tới 5.000): thu lại từ vòng 0."""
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
    jobs.sort(key=lambda j: -j[1]["dimension"])               # instance lớn trước: đỡ chờ ở cuối
    n_cached = sum(j[5] is not None for j in jobs)
    counts = {s: f"{len(ids)} ({', '.join(f'{k} {v}' for k, v in sorted(_count(ids).items()))})"
              for s, ids in chosen.items()}
    print(f"[collect] chọn {counts}", flush=True)
    print(f"[collect] {len(jobs)} instance cần thu (trong đó {n_extend} chạy tiếp từ ảnh chụp), "
          f"{len(done)} đã đủ trong {parts_dir}, "
          f"{n_cached} có sẵn giai đoạn 1 trong cache, độ sâu {sorted(col_cfg['depths'])} x "
          f"{col_cfg['states_per_depth']} state, {workers} tiến trình", flush=True)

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
                  f"(tổng {time.time() - start:.0f} s)", flush=True)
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
        "collected": chosen,                 # instance thực sự được thu (sau chọn mẫu)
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
    parser.add_argument("--per_scenario", type=int, default=None,
                        help="mẫu phân tầng: tối đa k instance train mỗi kịch bản (ghi đè collect.per_scenario)")
    parser.add_argument("--output", default=None, help="ghi đè collect.output")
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
