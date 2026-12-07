"""
ALNS hai giai đoạn theo Ropke & Pisinger (2006, mục 3.7), docs/alns.md v1.7 (D11, D12, D16, D17).

Giai đoạn 1 (giảm xe):
    Từ nghiệm hợp lệ, bỏ route có ít m³ nhất, đưa các khách của nó vào request bank,
    chạy ALNS với F1 = γ·|bank| + km + c_ot·OT (không có c_s, D16), số route khóa ở số còn lại.
    Bank rỗng -> có số xe mới, bỏ tiếp một route. Không xếp hết -> giữ nghiệm hợp lệ gần nhất.
    Dừng một lần chạy khi tau vòng liền bank không giảm (khi bank >= min_bank; contract đặt min_bank = 0);
    tổng ngân sách phi vòng.
    Dừng hẳn khi số xe = cận dưới ceil(tổng m³ / sức chứa).
Giai đoạn 2 (tối ưu):
    Khóa số xe = N*, chạy ALNS với F = c_s·SPLIT + km + c_ot·OT.

Baseline: chọn destroy / repair bằng roulette thích nghi (Ropke: điểm 33 / 9 / 13, hệ số r,
đoạn 100 vòng), degree chọn đều. DSAC thay roulette ở giai đoạn 2 (sacd/env.py),
còn giai đoạn 1 dùng chung hàm reduce_vehicles này cho mọi phương pháp (so sánh công bằng).

Nhiệt độ đầu (Ropke 3.5): nghiệm tệ hơn worse_pct được nhận với xác suất accept_prob,
tính trên F với γ = 0:  T0 = worse_pct · F(S0) / ln(1 / accept_prob).

Chạy baseline trên 8 ngày thật (từ thư mục SAC-ALNS):
    python -m alns.vrp.twostage --seeds 5 --out results/baseline_real.csv
Ghi (docs/alns.md mục 9.5): results/baseline_real.csv (tổng hợp), results/baseline_real_routes.csv
(mỗi tuyến một dòng), results/baseline_real_stops.csv (mỗi lần ghé một dòng),
results/runs/<ngày>_roulette_seed<k>.json (trace hội tụ, thống kê operator, tuyến),
data/stage1_cache.pkl (nghiệm giai đoạn 1, chạy một lần mỗi ngày với seed 0).

Làm nguội: search.stageX.cooling = auto -> c = end_temp_frac^(1/số vòng) (cooling_rate).
Dừng sớm: giai đoạn 1 theo tau (min_bank = 0: kể cả khi bank < 5); giai đoạn 2 theo no_improve
và time_limit_sec (tùy chọn).
"""
import argparse
import csv
import math
import os
import pickle
import time

import numpy as np

from .actions import ActionRegistry, OperatorBridge
from .initial import clarke_wright_tw
from .routing import objective, objective_parts, validate_complete, sa_accept


def lower_bound_vehicles(data):
    total = float(np.sum(data["demand"][1:]))
    return max(1, math.ceil(total / float(data["capacity"]) - 1e-9))


def route_load(data, route):
    return float(sum(data["demand"][c] for c in route))


def start_temperature(data, state, obj_cfg, search_cfg):
    st = search_cfg["start_temp"]
    f0 = objective_parts(data, state.routes, dict(obj_cfg, gamma=0.0), stage=1)["objective"]
    return st["worse_pct"] * f0 / math.log(1.0 / st["accept_prob"])


class Roulette:
    """Roulette thích nghi cho destroy và repair (Ropke & Pisinger 2006, mục 3.4)."""

    def __init__(self, registry, cfg):
        self.registry = registry
        self.sigma = cfg["scores"]                  # [best mới, tốt hơn current, nhận nghiệm tệ hơn]
        self.reaction = cfg["reaction"]
        self.segment = cfg["segment"]
        self.w = [np.ones(len(registry.destroy)), np.ones(len(registry.repair))]
        self._reset_segment()
        self.it = 0

    def _reset_segment(self):
        self.score = [np.zeros_like(self.w[0]), np.zeros_like(self.w[1])]
        self.uses = [np.zeros_like(self.w[0]), np.zeros_like(self.w[1])]

    def pick(self, rng):
        d = int(rng.choice(len(self.w[0]), p=self.w[0] / self.w[0].sum()))
        r = int(rng.choice(len(self.w[1]), p=self.w[1] / self.w[1].sum()))
        k = int(rng.integers(len(self.registry.degrees)))
        return d, r, k

    def update(self, d, r, outcome):
        """outcome: 0 best mới, 1 tốt hơn current, 2 nhận nghiệm tệ hơn, None không điểm."""
        for j, i in ((0, d), (1, r)):
            self.uses[j][i] += 1
            if outcome is not None:
                self.score[j][i] += self.sigma[outcome]
        self.it += 1
        if self.it % self.segment == 0:
            for j in (0, 1):
                used = self.uses[j] > 0
                self.w[j][used] = (self.w[j][used] * (1 - self.reaction)
                                   + self.reaction * self.score[j][used] / self.uses[j][used])
                self.w[j] = np.maximum(self.w[j], 1e-3)
            self._reset_segment()


OUTCOMES = ["uses", "best", "better", "accepted", "rejected", "failed"]


class OpStats:
    """Số lần dùng mỗi destroy / repair / degree, chia theo kết quả (giống Statistics của thư viện
    ALNS cũ): best = best mới, better = tốt hơn current, accepted = SA nhận nghiệm không tốt hơn,
    rejected = SA từ chối, failed = repair không xếp hết (giai đoạn 2) / nghiệm không hợp lệ."""

    def __init__(self, registry):
        self.registry = registry
        self.c = {"destroy": np.zeros((len(registry.destroy), 6), np.int64),
                  "repair": np.zeros((len(registry.repair), 6), np.int64),
                  "degree": np.zeros((len(registry.degrees), 6), np.int64)}

    def add(self, d, r, k, result):
        col = OUTCOMES.index(result)
        for kind, i in (("destroy", d), ("repair", r), ("degree", k)):
            self.c[kind][i, 0] += 1
            self.c[kind][i, col] += 1

    def to_dict(self):
        names = {"destroy": self.registry.destroy, "repair": self.registry.repair,
                 "degree": [str(x) for x in self.registry.degrees]}
        return {kind: {str(n): dict(zip(OUTCOMES, map(int, self.c[kind][i])))
                       for i, n in enumerate(names[kind])} for kind in self.c}


def cooling_rate(stage_cfg, iters):
    """Hệ số làm nguội. 'auto': nhiệt độ giảm từ T0 xuống end_temp_frac·T0 đúng sau `iters` vòng,
    c = end_temp_frac^(1/iters) (ý tưởng autofit của thư viện ALNS cũ, bỏ lỗi ép c <= 0,99).
    Với 25.000 vòng và end_temp_frac = 0,002 thì c ≈ 0,99975 như Ropke & Pisinger (2006).
    Số thực: dùng cố định như bài gốc."""
    c = stage_cfg.get("cooling", "auto")
    if c == "auto":
        return float(stage_cfg.get("end_temp_frac", 0.002)) ** (1.0 / max(1, iters))
    return float(c)


def lns(data, bridge, state, obj_cfg, rng, stage, iters, T0, cooling, selector,
        stop_when_bank_empty=False, tau=None, min_bank=0, no_improve=None, time_limit=None,
        log_every=0, label="", stats=None, trace=None, trace_every=100, it_offset=0):
    """Một lần chạy ALNS + SA. stage=1: F1 và cho phép request bank; stage=2: F.
    Dừng sớm:
      giai đoạn 1: bank rỗng; hoặc tau vòng liền bank nhỏ nhất không giảm (khi bank >= min_bank);
      giai đoạn 2: no_improve vòng liền best không giảm; hoặc quá time_limit giây.
    stats (OpStats) và trace (list) được ghi thêm nếu truyền vào.
    Trả (best, số vòng đã chạy, lý do dừng)."""
    t0 = time.time()
    cur = state
    F_cur = objective(data, cur, obj_cfg, stage)
    best, F_best = cur, F_cur
    best_bank, last_bank = len(cur.unassigned), 0
    last_best = 0
    T = T0
    it = 0
    fails = 0
    reason = "budget"
    for it in range(1, iters + 1):
        d, r, k = selector.pick(rng)
        cand, _ = bridge.try_action(cur, bridge.registry.encode(d, r, k), rng,
                                    allow_bank=(stage == 1))
        outcome = None
        if cand is None:
            result = "failed"
            fails += 1
        else:
            F_c = objective(data, cand, obj_cfg, stage)
            if F_c < F_best - 1e-9:
                outcome, result = 0, "best"
            elif F_c < F_cur - 1e-9:
                outcome, result = 1, "better"
            else:
                result = "rejected"
            if sa_accept(F_c - F_cur, T, rng):
                if outcome is None:
                    result = "accepted"
                    if F_c > F_cur + 1e-9:
                        outcome = 2
                cur, F_cur = cand, F_c
                if F_c < F_best - 1e-9:
                    best, F_best = cand, F_c
                    last_best = it
        selector.update(d, r, outcome)
        if stats is not None:
            stats.add(d, r, k, result)
        T *= cooling
        if trace is not None and (it % trace_every == 0 or it == 1):
            trace.append({"iter": it_offset + it, "F_current": round(F_cur, 3),
                          "F_best": round(F_best, 3), "T": round(T, 4),
                          "sec": round(time.time() - t0, 3), "n_routes": len(best.routes),
                          "bank": len(best.unassigned), "fails": fails})
            fails = 0
        if log_every and it % log_every == 0:
            # in tiến độ để biết chương trình vẫn đang chạy
            print(f"  {label} giai đoạn {stage}: vòng {it}/{iters}, best {F_best:.1f}, "
                  f"{len(best.routes)} xe, bank {len(best.unassigned)}", flush=True)
        if stage == 1:
            if len(best.unassigned) < best_bank:
                best_bank, last_bank = len(best.unassigned), it
            if stop_when_bank_empty and not best.unassigned:
                reason = "bank_empty"
                break
            if tau and it - last_bank >= tau and best_bank >= min_bank:
                reason = "tau"
                break
        else:
            if no_improve and it - last_best >= no_improve:
                reason = "no_improve"
                break
        if time_limit and time.time() - t0 >= time_limit:
            reason = "time"
            break
    return best, it, reason


def reduce_vehicles(data, bridge, obj_cfg, search_cfg, rng, init=None, selector=None, stats=None):
    """Giai đoạn 1. Trả (nghiệm hợp lệ với số xe nhỏ nhất tìm được, thông tin).
    info["trace"]: mỗi lần thử bỏ một xe (số xe đang thử, số vòng, bank nhỏ nhất, thành công?)."""
    t0 = time.time()
    s1 = search_cfg["stage1"]
    state = init if init is not None else clarke_wright_tw(data)
    state.max_routes = None
    ok, reason = validate_complete(data, state)
    if not ok:
        raise ValueError(f"initial solution invalid: {reason}")
    selector = selector or Roulette(bridge.registry, search_cfg["roulette"])
    T0 = start_temperature(data, state, obj_cfg, search_cfg)
    lb = lower_bound_vehicles(data)
    n0 = len(state.routes)

    best_full = state
    used = 0
    attempts = []
    stop = "lb" if n0 <= lb else "phi"
    while used < s1["phi"] and len(best_full.routes) > lb:
        ta = time.time()
        trial = best_full.copy()
        k = min(range(len(trial.routes)), key=lambda i: route_load(data, trial.routes[i]))
        trial.unassigned = list(trial.routes[k])
        del trial.routes[k]
        trial.max_routes = len(trial.routes)
        budget = s1["phi"] - used
        res, it, why = lns(data, bridge, trial, obj_cfg, rng, 1, budget, T0,
                           cooling_rate(s1, budget), selector, stop_when_bank_empty=True,
                           tau=s1["tau"], min_bank=s1["min_bank"],
                           log_every=search_cfg.get("log_every", 0),
                           label=f"thử {len(trial.routes)} xe:", stats=stats, it_offset=used)
        used += it
        attempts.append({"n_routes_try": len(trial.routes), "iters": it, "iter_end": used,
                         "bank_start": len(trial.unassigned), "bank_end": len(res.unassigned),
                         "success": not res.unassigned, "stop": why,
                         "sec": round(time.time() - ta, 2)})
        if res.unassigned:
            stop = why                      # tau / budget / phi: không xếp hết -> dừng giai đoạn 1
            break
        res = res.copy()
        res.routes = [r for r in res.routes if r]
        best_full = res
        if len(best_full.routes) <= lb:
            stop = "lb"
    best_full.max_routes = len(best_full.routes)
    ok, reason = validate_complete(data, best_full, best_full.max_routes)
    assert ok, reason
    info = {"N0": n0, "N_star": len(best_full.routes), "lb": lb,
            "iters_stage1": used, "sec_stage1": round(time.time() - t0, 2), "T0": T0,
            "stop_reason_stage1": stop, "trace": attempts}
    return best_full, info


def optimize(data, bridge, start, obj_cfg, search_cfg, rng, T0, selector=None, stats=None,
             trace=None):
    """Giai đoạn 2 với roulette (baseline). Số xe khóa ở start.max_routes.
    Trả (best, {iters, sec, stop_reason})."""
    s2 = search_cfg["stage2"]
    t0 = time.time()
    selector = selector or Roulette(bridge.registry, search_cfg["roulette"])
    best, it, why = lns(data, bridge, start, obj_cfg, rng, 2, s2["iterations"], T0,
                        cooling_rate(s2, s2["iterations"]), selector,
                        no_improve=s2.get("no_improve"), time_limit=s2.get("time_limit_sec"),
                        log_every=search_cfg.get("log_every", 0), stats=stats, trace=trace,
                        trace_every=search_cfg.get("trace_every", 100))
    ok, reason = validate_complete(data, best, start.max_routes)
    assert ok, reason
    return best, {"iters_stage2": it, "sec_stage2": round(time.time() - t0, 2),
                  "stop_reason_stage2": why}


def solve(data, cfg, seed=0, start=None, start_info=None):
    """Baseline roulette ALNS hai giai đoạn. cfg = contract (actions, objective, search).
    start/start_info: nghiệm giai đoạn 1 có sẵn (từ cache) -> chỉ chạy giai đoạn 2.
    Trả (best, info: số liệu tổng hợp, details: trace + thống kê operator để ghi JSON)."""
    rng = np.random.default_rng(seed)
    registry = ActionRegistry.from_config(cfg["actions"])
    bridge = OperatorBridge(data, registry, cfg["actions"]["repair_max_tries"],
                            cfg["actions"]["max_vehicles"], cfg["actions"].get("max_remove"),
                            cfg["objective"])
    obj = cfg["objective"]
    t0 = time.time()
    st1 = OpStats(registry)
    if start is None:
        start, start_info = reduce_vehicles(data, bridge, obj, cfg["search"], rng, stats=st1)
    start = start.copy()
    start.max_routes = len(start.routes)
    p1 = objective_parts(data, start.routes, obj)
    st2 = OpStats(registry)
    trace = []
    selector = Roulette(registry, cfg["search"]["roulette"])
    best, info2 = optimize(data, bridge, start, obj, cfg["search"], rng, start_info["T0"],
                           selector=selector, stats=st2, trace=trace)
    p2 = objective_parts(data, best.routes, obj)
    info = {k: v for k, v in start_info.items() if k != "trace"}
    info.update(info2)
    info.update({
        "splits_stage1": p1["splits"], "km_stage1": round(p1["distance"], 2),
        "N": p2["n_vehicles"], "splits": p2["splits"], "km": round(p2["distance"], 2),
        "overtime": round(p2["overtime"], 1), "F": round(p2["objective"], 2),
        "sec": round(info["sec_stage1"] + time.time() - t0, 2),
    })
    details = {
        "stage1": {"info": {k: v for k, v in start_info.items() if k != "trace"},
                   "trace": start_info.get("trace", []), "operators": st1.to_dict()},
        "stage2": {"trace": trace, "operators": st2.to_dict(),
                   "roulette_weights": {"destroy": dict(zip(registry.destroy, selector.w[0].round(4).tolist())),
                                        "repair": dict(zip(registry.repair, selector.w[1].round(4).tolist()))},
                   "final_parts": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in p2.items()}},
    }
    return best, info, details


# ------------------------------------------------------------ cache giai đoạn 1
def stage1_cache_key(cfg):
    """Cache chỉ dùng lại khi registry, objective và tham số giai đoạn 1 giống hệt."""
    reg = ActionRegistry.from_config(cfg["actions"])
    return (reg.registry_id(), repr(sorted(cfg["objective"].items())),
            repr(sorted(cfg["search"]["stage1"].items())), cfg["actions"].get("max_remove"),
            cfg["data"].get("max_route_duration"), cfg["data"].get("split_min_part_m3"))


def build_stage1_cache(instances, cfg, seed=0, path=None, verbose=True):
    """Chạy giai đoạn 1 một lần cho mỗi instance: {instance_id: routes}. DSAC / GAT bắt đầu từ đây.
    Ghi dần vào `path` (chạy lại thì bỏ qua instance đã có)."""
    out = {"key": stage1_cache_key(cfg), "routes": {}, "info": {}}
    old = load_stage1_cache(path, cfg)
    if old is not None:
        out = old
    for iid, data in instances.items():
        if iid in out["routes"]:
            continue
        state, info = stage1_start(data, cfg, seed)
        out["routes"][iid] = [list(map(int, r)) for r in state.routes]
        out["info"][iid] = info
        if verbose:
            print(f"[stage1] {iid}: N0={info['N0']} -> N*={info['N_star']} (lb {info['lb']}), "
                  f"{info['iters_stage1']} vòng, {info['sec_stage1']} s", flush=True)
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump(out, f)
    return out


def load_stage1_cache(path, cfg):
    """Đọc cache giai đoạn 1 nếu khớp cấu hình hiện tại, ngược lại trả None."""
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        cache = pickle.load(f)
    if cache.get("key") != stage1_cache_key(cfg):
        print(f"[stage1] bỏ qua cache {path}: khác registry/objective/tham số giai đoạn 1")
        return None
    return cache


def stage1_start(data, cfg, seed=0, cache=None, instance_id=None):
    """Nghiệm bắt đầu giai đoạn 2 (số xe khóa ở N*): lấy từ cache nếu có, nếu không thì chạy
    reduce_vehicles (roulette, cùng quy trình cho mọi phương pháp). Trả (state, info)."""
    from .solution import CvrptwState
    if cache is not None and instance_id in cache["routes"]:
        routes = [list(r) for r in cache["routes"][instance_id]]
        state = CvrptwState(routes, data["travel_times"], max_routes=len(routes))
        return state, cache["info"].get(instance_id, {})
    registry = ActionRegistry.from_config(cfg["actions"])
    bridge = OperatorBridge(data, registry, cfg["actions"]["repair_max_tries"],
                            cfg["actions"]["max_vehicles"], cfg["actions"].get("max_remove"),
                            cfg["objective"])
    return reduce_vehicles(data, bridge, cfg["objective"], cfg["search"],
                           np.random.default_rng(seed))


def main():
    from .contract import load_config
    from .real_instances import Library
    ap = argparse.ArgumentParser(description="Baseline roulette ALNS hai giai đoạn trên ngày thật")
    ap.add_argument("--config", default=os.path.join("config", "alns_contract.yaml"))
    ap.add_argument("--data", default=os.path.join("..", "Data", "Transcational Data"))
    ap.add_argument("--days", nargs="*", default=None, help="vd 25.09.2026; mặc định cả 8 ngày")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--iters", type=int, default=None,
                    help="số vòng giai đoạn 2 (mặc định theo contract: 25.000)")
    ap.add_argument("--log_every", type=int, default=1000, help="in tiến độ mỗi n vòng (0 = tắt)")
    ap.add_argument("--out", default=os.path.join("results", "baseline_real.csv"))
    ap.add_argument("--save_stage1", default=os.path.join("data", "stage1_cache.pkl"),
                    help="file cache giai đoạn 1 của các ngày thật (đọc lại nếu khớp contract)")
    ap.add_argument("--stage1_cache", default=None,
                    help="chỉ chạy giai đoạn 1 cho mọi instance của contract (pool) và ghi cache, "
                         "vd data/stage1_cache.pkl")
    a = ap.parse_args()
    cfg = load_config(a.config)
    cfg["search"]["log_every"] = a.log_every
    if a.iters is not None:
        cfg["search"]["stage2"]["iterations"] = a.iters
    if a.stage1_cache:
        from .instances import load_or_create_instances
        instances, _, _ = load_or_create_instances(cfg["data"])
        build_stage1_cache(instances, cfg, path=a.stage1_cache)
        return
    from .instances import prepare
    from . import outputs
    lib = Library(a.data)
    real = {k: prepare(lib, v, cfg["data"]) for k, v in lib.load_real_days().items()}
    if a.days:
        real = {k: v for k, v in real.items() if k[len("real_"):] in a.days}
    files = outputs.OutputFiles(a.out, method="roulette")
    cache = load_stage1_cache(a.save_stage1, cfg) or {"key": stage1_cache_key(cfg), "routes": {}, "info": {}}
    for iid, data in real.items():
        # Giai đoạn 1 chạy MỘT lần cho mỗi ngày (seed 0) và lưu cache: mọi seed của baseline và
        # mọi phương pháp DSAC bắt đầu giai đoạn 2 từ cùng nghiệm này (so sánh công bằng).
        start, sinfo = stage1_start(data, cfg, seed=0, cache=cache, instance_id=iid)
        if iid not in cache["routes"]:
            cache["routes"][iid] = [list(map(int, r)) for r in start.routes]
            cache["info"][iid] = sinfo
            if a.save_stage1:
                os.makedirs(os.path.dirname(os.path.abspath(a.save_stage1)), exist_ok=True)
                with open(a.save_stage1, "wb") as f:
                    pickle.dump(cache, f)
        print(f"== {iid}: {data['dimension'] - 1} node, giai đoạn 1: N {sinfo['N0']} -> "
              f"{sinfo['N_star']} (lb {sinfo['lb']}), {sinfo['iters_stage1']} vòng, "
              f"dừng vì {sinfo.get('stop_reason_stage1')}", flush=True)
        for seed in range(a.seeds):
            print(f"== {iid} seed {seed}: giai đoạn 2 tối đa "
                  f"{cfg['search']['stage2']['iterations']} vòng", flush=True)
            best, info, details = solve(data, cfg, seed, start=start, start_info=sinfo)
            files.add_run(iid, data, cfg, seed, best.routes, info, details)
            print(f"{iid} seed {seed}: N {info['N0']} -> {info['N']} (lb {info['lb']}), "
                  f"tách {info['splits']}, {info['km']} km, OT {info['overtime']} phút, "
                  f"giai đoạn 2 {info['iters_stage2']} vòng ({info['stop_reason_stage2']}), "
                  f"{info['sec']} s", flush=True)
    print(f"Đã ghi: {files.summary_path}, {files.routes_path}, {files.stops_path}, {files.runs_dir}/")


if __name__ == "__main__":
    main()
