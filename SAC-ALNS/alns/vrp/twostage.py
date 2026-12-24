"""
Two-stage ALNS following Ropke & Pisinger (2006, section 3.7), docs/alns.md (D11, D12, D16, D17).

Stage 1 (vehicle reduction):
    Starting from a feasible solution, remove the route with the smallest m³, put its customers in the request bank,
    and run ALNS on F1 = γ·|bank| + km + c_ot·OT (no c_s, D16) with the route count fixed at the remaining number.
    Empty bank -> a new vehicle count is reached, remove another route. Bank not emptied -> keep the last feasible solution.
    A run stops after tau consecutive iterations without a smaller bank (when bank >= min_bank; the contract sets min_bank = 0);
    the total budget is phi iterations.
    Stage 1 ends when the vehicle count reaches the lower bound ceil(total m³ / capacity).
Stage 2 (optimisation):
    Fix the vehicle count at N* and run ALNS on F = c_s·SPLIT + km + c_ot·OT.

Baseline: destroy / repair chosen by adaptive roulette (Ropke: scores 33 / 9 / 13, reaction factor r,
segments of 100 iterations), degree chosen uniformly. DSAC replaces the roulette in stage 2 (sacd/env.py),
while stage 1 uses this same reduce_vehicles for every method (fair comparison).

Initial temperature (Ropke 3.5): a solution worse_pct worse is accepted with probability accept_prob,
computed on F with γ = 0:  T0 = worse_pct · F(S0) / ln(1 / accept_prob).

Run the baseline on the 8 real days (from the SAC-ALNS folder):
    python -m alns.vrp.twostage --seeds 5 --name baseline
    python -m alns.vrp.twostage --days 23.09.2026 --seed_start 3 --seeds 2 --name bu   # rerun seeds 3, 4
    python -m alns.vrp.twostage --seeds 5 --selector random --name ran                 # baseline RAN
Output goes to results/<date-time>_baseline/ (alns/vrp/outputs.py, docs/alns.md section 9.5): summary.csv,
routes.csv, stops.csv, runs/*.json, config.yaml, environment.json; plus data/stage1_cache.pkl
(the stage-1 solution, computed once per day with seed 0).

Cooling: search.stageX.cooling = auto -> c = end_temp_frac^(1/iterations) (cooling_rate).
Early stopping: stage 1 by tau (min_bank = 0: also when bank < 5); stage 2 by no_improve
and time_limit_sec (optional).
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
    """Adaptive roulette for destroy and repair (Ropke & Pisinger 2006, section 3.4)."""

    def __init__(self, registry, cfg):
        self.registry = registry
        self.sigma = cfg["scores"]                  # [new best, better than current, accepted worse]
        self.reaction = cfg["reaction"]
        self.segment = cfg["segment"]
        self.w = [np.ones(len(registry.destroy)), np.ones(len(registry.repair))]
        self._reset_segment()
        self.it = 0

    def _reset_segment(self):
        self.score = [np.zeros_like(self.w[0]), np.zeros_like(self.w[1])]
        self.uses = [np.zeros_like(self.w[0]), np.zeros_like(self.w[1])]

    def pick(self, rng, view=None):
        d = int(rng.choice(len(self.w[0]), p=self.w[0] / self.w[0].sum()))
        r = int(rng.choice(len(self.w[1]), p=self.w[1] / self.w[1].sum()))
        k = int(rng.integers(len(self.registry.degrees)))
        return d, r, k

    def update(self, d, r, outcome, info=None):
        """outcome: 0 new best, 1 better than current, 2 accepted worse, None no score.
        info (unused here): see lns(); intended for other selectors such as sacd.selector.PolicySelector."""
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


class RandomSelector:
    """RAN baseline: destroy, repair and degree chosen uniformly at random, no learning (docs/dsac.md section 10.3).
    Used to check that a selector learns more than random choice (roulette and DSAC should both beat RAN)."""

    def __init__(self, registry, cfg=None):
        self.registry = registry

    def pick(self, rng, view=None):
        return (int(rng.integers(len(self.registry.destroy))),
                int(rng.integers(len(self.registry.repair))),
                int(rng.integers(len(self.registry.degrees))))

    def update(self, d, r, outcome, info=None):
        pass


SELECTORS = {"roulette": Roulette, "random": RandomSelector}


OUTCOMES = ["uses", "best", "better", "accepted", "rejected", "failed"]


class OpStats:
    """Usage count of each destroy / repair / degree, split by outcome (like the Statistics class of the
    original ALNS library): best = new best, better = better than current, accepted = SA accepted a non-improving
    solution, rejected = SA rejected, failed = repair could not insert everything (stage 2) / infeasible solution."""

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
    """Cooling factor. 'auto': temperature goes from T0 to end_temp_frac·T0 in exactly `iters` iterations,
    c = end_temp_frac^(1/iters) (the autofit idea of the original ALNS library, without forcing c <= 0.99).
    With 25,000 iterations and end_temp_frac = 0.002, c ≈ 0.99975 as in Ropke & Pisinger (2006).
    A number: used as a fixed factor, as in the original paper."""
    c = stage_cfg.get("cooling", "auto")
    if c == "auto":
        return float(stage_cfg.get("end_temp_frac", 0.002)) ** (1.0 / max(1, iters))
    return float(c)


def lns(data, bridge, state, obj_cfg, rng, stage, iters, T0, cooling, selector,
        stop_when_bank_empty=False, tau=None, min_bank=0, no_improve=None, time_limit=None,
        log_every=0, label="", stats=None, trace=None, trace_every=100, it_offset=0, best=None):
    """One ALNS + SA run. stage=1: F1 with a request bank allowed; stage=2: F.
    selector: operator selector, interface
        pick(rng, view) -> (d, r, k)       view = {it, iters, cur, best, F_cur, F_best, T, T0}
        update(d, r, outcome, info)        info = {accepted, failed, F_prev, F_cur, F_best,
                                                    improved_best, T, n_vehicles, result, k}
                                           result: best / better / accepted / rejected / failed
      Roulette (baseline) ignores view / info; DSAC (sacd.selector.PolicySelector) uses them.
      All methods share this loop: same SA, cooling, early stopping, trace and statistics.
    Early stopping:
      stage 1: empty bank; or tau consecutive iterations without a smaller bank (when bank >= min_bank);
      stage 2: no_improve consecutive iterations without a better best; or time_limit seconds exceeded.
    stats (OpStats) and trace (list) are filled in if given.
    best: best solution at the start (to continue a stopped trajectory, GAT/collect.py); None = state.
    Return (best, number of iterations run, stop reason)."""
    t0 = time.time()
    cur = state
    F_cur = objective(data, cur, obj_cfg, stage)
    if best is None:
        best, F_best = cur, F_cur
    else:
        F_best = objective(data, best, obj_cfg, stage)
    best_bank, last_bank = len(cur.unassigned), 0
    last_best = 0
    T = T0
    it = 0
    fails = 0
    reason = "budget"
    for it in range(1, iters + 1):
        view = {"it": it - 1, "iters": iters, "cur": cur, "best": best, "F_cur": F_cur,
                "F_best": F_best, "T": T, "T0": T0}
        d, r, k = selector.pick(rng, view)
        cand, _ = bridge.try_action(cur, bridge.registry.encode(d, r, k), rng,
                                    allow_bank=(stage == 1))
        F_prev, best_before = F_cur, F_best
        accepted = False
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
                accepted = True
                if outcome is None:
                    result = "accepted"
                    if F_c > F_cur + 1e-9:
                        outcome = 2
                cur, F_cur = cand, F_c
                if F_c < F_best - 1e-9:
                    best, F_best = cand, F_c
                    last_best = it
        T *= cooling
        selector.update(d, r, outcome, {
            "accepted": accepted, "failed": cand is None, "F_prev": F_prev, "F_cur": F_cur,
            "F_best": F_best, "improved_best": F_best < best_before - 1e-9, "T": T,
            "n_vehicles": len(cur.routes), "result": result, "k": k})
        if stats is not None:
            stats.add(d, r, k, result)
        if trace is not None and (it % trace_every == 0 or it == 1):
            trace.append({"iter": it_offset + it, "F_current": round(F_cur, 3),
                          "F_best": round(F_best, 3), "T": round(T, 4),
                          "sec": round(time.time() - t0, 3), "n_routes": len(best.routes),
                          "bank": len(best.unassigned), "fails": fails})
            fails = 0
        if log_every and it % log_every == 0:
            # progress output
            print(f"  {label} stage {stage}: iter {it}/{iters}, best {F_best:.1f}, "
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
    """Stage 1. Return (feasible solution with the smallest vehicle count found, info).
    info["trace"]: one entry per attempt to drop a vehicle (vehicles tried, iterations, smallest bank, success?)."""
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
                           label=f"trying {len(trial.routes)} vehicles:", stats=stats, it_offset=used)
        used += it
        attempts.append({"n_routes_try": len(trial.routes), "iters": it, "iter_end": used,
                         "bank_start": len(trial.unassigned), "bank_end": len(res.unassigned),
                         "success": not res.unassigned, "stop": why,
                         "sec": round(time.time() - ta, 2)})
        if res.unassigned:
            stop = why                      # tau / budget / phi: bank not emptied -> end stage 1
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
    """Stage 2 with roulette (baseline). The vehicle count is fixed at start.max_routes.
    Return (best, {iters, sec, stop_reason})."""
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


def solve(data, cfg, seed=0, start=None, start_info=None, selector=None):
    """Two-stage roulette ALNS baseline. cfg = contract (actions, objective, search).
    start/start_info: an existing stage-1 solution (from the cache) -> run stage 2 only.
    Return (best, info: summary numbers, details: trace + operator statistics for the JSON file)."""
    rng = np.random.default_rng(seed)
    registry = ActionRegistry.from_config(cfg["actions"])
    bridge = OperatorBridge(data, registry, cfg["actions"]["repair_max_tries"],
                            cfg["actions"]["max_vehicles"], cfg["actions"].get("max_remove"),
                            cfg["objective"])
    obj = cfg["objective"]
    t0 = time.time()
    st1 = OpStats(registry)
    cached = start is not None
    if start is None:
        start, start_info = reduce_vehicles(data, bridge, obj, cfg["search"], rng, stats=st1)
    start = start.copy()
    start.max_routes = len(start.routes)
    p1 = objective_parts(data, start.routes, obj)
    st2 = OpStats(registry)
    trace = []
    selector = selector or Roulette(registry, cfg["search"]["roulette"])
    best, info2 = optimize(data, bridge, start, obj, cfg["search"], rng, start_info["T0"],
                           selector=selector, stats=st2, trace=trace)
    p2 = objective_parts(data, best.routes, obj)
    info = {k: v for k, v in start_info.items() if k != "trace"}
    info.update(info2)
    info.update({
        "splits_stage1": p1["splits"], "km_stage1": round(p1["distance"], 2),
        "overtime_stage1": round(p1["overtime"], 1), "F_stage1": round(p1["objective"], 2),
        "N": p2["n_vehicles"], "splits": p2["splits"], "km": round(p2["distance"], 2),
        "overtime": round(p2["overtime"], 1), "F": round(p2["objective"], 2),
        # sec = time of THIS run only; when stage 1 comes from the cache, sec_stage1 is not added
        "stage1_cached": cached,
        "sec": round(time.time() - t0, 2),
    })
    details = {
        "stage1": {"info": {k: v for k, v in start_info.items() if k != "trace"},
                   "trace": start_info.get("trace", []), "operators": st1.to_dict()},
        "stage2": {"trace": trace, "operators": st2.to_dict(),
                   "roulette_weights": ({"destroy": dict(zip(registry.destroy, selector.w[0].round(4).tolist())),
                                         "repair": dict(zip(registry.repair, selector.w[1].round(4).tolist()))}
                                        if isinstance(selector, Roulette) else None),
                   "final_parts": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in p2.items()}},
    }
    return best, info, details


# ------------------------------------------------------------ stage-1 cache
def stage1_cache_key(cfg):
    """The cache is reused only when the registry, objective and stage-1 parameters are identical."""
    reg = ActionRegistry.from_config(cfg["actions"])
    return (reg.registry_id(), repr(sorted(cfg["objective"].items())),
            repr(sorted(cfg["search"]["stage1"].items())), cfg["actions"].get("max_remove"),
            cfg["data"].get("max_route_duration"), cfg["data"].get("split_min_part_m3"),
            cfg["data"].get("site_key"), cfg["data"].get("pool_fit_days"))


def _stage1_job(job):
    """One instance of build_stage1_cache (module-level function so multiprocessing can pickle it)."""
    iid, data, cfg, seed = job
    state, info = stage1_start(data, cfg, seed)
    return iid, [list(map(int, r)) for r in state.routes], info


def build_stage1_cache(instances, cfg, seed=0, path=None, verbose=True, workers=1):
    """Run stage 1 once per instance: {instance_id: routes}. DSAC / GAT start from here.
    Results are written to `path` as they finish (instances already present are skipped on rerun).
    workers > 1: run several instances in parallel (each instance keeps a fixed seed, so the results are identical
    to a sequential run; only the write order differs). On Windows this must be called inside `if __name__ == "__main__"`."""
    out = {"key": stage1_cache_key(cfg), "routes": {}, "info": {}}
    old = load_stage1_cache(path, cfg)
    if old is not None:
        out = old
    jobs = [(iid, data, cfg, seed) for iid, data in instances.items() if iid not in out["routes"]]
    if verbose:
        print(f"[stage1] {len(jobs)} instances to run, {len(out['routes'])} already cached, "
              f"{workers} processes", flush=True)
    t0 = time.time()
    if workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        pool = mp.Pool(workers)
        results = pool.imap_unordered(_stage1_job, jobs)
    else:
        pool = None
        results = map(_stage1_job, jobs)
    try:
        for n, (iid, routes, info) in enumerate(results, 1):
            out["routes"][iid] = routes
            out["info"][iid] = info
            if verbose:
                print(f"[stage1] {n}/{len(jobs)} {iid}: N0={info['N0']} -> N*={info['N_star']} "
                      f"(lb {info['lb']}), {info['iters_stage1']} iters, {info['sec_stage1']} s "
                      f"(total {time.time() - t0:.0f} s)", flush=True)
            if path:
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                with open(path, "wb") as f:
                    pickle.dump(out, f)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return out


def load_stage1_cache(path, cfg):
    """Read the stage-1 cache if it matches the current configuration, otherwise return None."""
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        cache = pickle.load(f)
    if cache.get("key") != stage1_cache_key(cfg):
        print(f"[stage1] ignoring cache {path}: registry/objective/stage-1 parameters differ")
        return None
    return cache


def stage1_start(data, cfg, seed=0, cache=None, instance_id=None):
    """Start solution of stage 2 (vehicle count fixed at N*): from the cache if available, otherwise run
    reduce_vehicles (roulette, same procedure for every method). Return (state, info)."""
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


def open_stage1_cache(path, cfg):
    return load_stage1_cache(path, cfg) or {"key": stage1_cache_key(cfg), "routes": {}, "info": {}}


def stage1_cached(data, cfg, iid, cache, path=None):
    """Stage 1 runs ONCE per day (seed 0) and is cached (D26): every baseline seed
    and every DSAC method (sacd/evaluate.py) starts stage 2 from this same solution."""
    start, sinfo = stage1_start(data, cfg, seed=0, cache=cache, instance_id=iid)
    if iid not in cache["routes"]:
        cache["routes"][iid] = [list(map(int, r)) for r in start.routes]
        cache["info"][iid] = sinfo
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump(cache, f)
    print(f"== {iid}: {data['dimension'] - 1} nodes, stage 1: N {sinfo['N0']} -> "
          f"{sinfo['N_star']} (lb {sinfo['lb']}), {sinfo['iters_stage1']} iters, "
          f"stopped by {sinfo.get('stop_reason_stage1')}", flush=True)
    return start, sinfo


def load_real_days(cfg, data_root, days=None):
    """The 8 real days prepared according to the contract (part split D20, sites D28). Return (real, orig_days):
    real[iid] = data used for solving, orig_days[iid] = data before the part split (to check full delivery)."""
    from .instances import prepare
    from .real_instances import Library
    lib = Library(data_root)
    orig_days = lib.load_real_days()
    real = {k: prepare(lib, v, cfg["data"]) for k, v in orig_days.items()}
    if days:
        real = {k: v for k, v in real.items() if k[len("real_"):] in days}
    return real, orig_days


def run_days(cfg, real, orig_days, files, selector_name="roulette", seeds=1, seed_start=0,
             stage1_path=None):
    """Baseline on the real days: stage 1 once per day (cache `stage1_path`, D26), then
    stage 2 for seed_start … seed_start + seeds − 1; each run is written immediately to `files` (OutputFiles).
    Shared by `main` and the sensitivity analysis (sen_anl/run.py)."""
    cache = open_stage1_cache(stage1_path, cfg)
    for iid, data in real.items():
        start, sinfo = stage1_cached(data, cfg, iid, cache, stage1_path)
        for seed in range(seed_start, seed_start + seeds):
            print(f"== {iid} seed {seed}: stage 2 up to "
                  f"{cfg['search']['stage2']['iterations']} iterations", flush=True)
            selector = SELECTORS[selector_name](ActionRegistry.from_config(cfg["actions"]),
                                                cfg["search"]["roulette"])
            best, info, details = solve(data, cfg, seed, start=start, start_info=sinfo,
                                        selector=selector)
            files.add_run(iid, data, cfg, seed, best.routes, info, details, orig=orig_days[iid])
            print(f"{iid} seed {seed}: N {info['N0']} -> {info['N']} (lb {info['lb']}), "
                  f"splits {info['splits']}, {info['km']} km, OT {info['overtime']} min, "
                  f"stage 2 {info['iters_stage2']} iters ({info['stop_reason_stage2']}), "
                  f"{info['sec']} s", flush=True)


def main():
    from .contract import load_config
    ap = argparse.ArgumentParser(description="Two-stage roulette ALNS baseline on the real days")
    ap.add_argument("--config", default=os.path.join("config", "alns_contract.yaml"))
    ap.add_argument("--data", default=os.path.join("..", "Data", "Transcational Data"))
    ap.add_argument("--days", nargs="*", default=None, help="e.g. 25.09.2026; default: all 8 days")
    ap.add_argument("--seeds", type=int, default=1, help="number of seeds: runs seed_start … seed_start + seeds − 1")
    ap.add_argument("--seed_start", type=int, default=0,
                    help="first seed (e.g. --seed_start 3 --seeds 2 = seeds 3, 4; useful to fill in missing seeds)")
    ap.add_argument("--iters", type=int, default=None,
                    help="stage-2 iterations (default from the contract: 25,000)")
    ap.add_argument("--log_every", type=int, default=1000, help="print progress every n iterations (0 = off)")
    ap.add_argument("--name", default="baseline", help="run name (folder results/<date-time>_<name>)")
    ap.add_argument("--out_dir", default=None, help="output folder; default results/<date-time>_<name>")
    ap.add_argument("--save_stage1", default=os.path.join("data", "stage1_cache.pkl"),
                    help="stage-1 cache file for the real days (reused if it matches the contract)")
    ap.add_argument("--stage1_cache", default=None,
                    help="only run stage 1 for every instance of the contract (pool) and write the cache, "
                         "vd data/stage1_cache.pkl")
    ap.add_argument("--selector", choices=sorted(SELECTORS), default="roulette",
                    help="operator selector: roulette (main baseline) or random (RAN baseline)")
    ap.add_argument("--workers", type=int, default=1,
                    help="number of parallel processes with --stage1_cache (e.g. number of CPU cores - 1)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    cfg["search"]["log_every"] = a.log_every
    if a.iters is not None:
        cfg["search"]["stage2"]["iterations"] = a.iters
    if a.stage1_cache:
        from .instances import load_or_create_instances
        instances, _, _ = load_or_create_instances(cfg["data"])
        build_stage1_cache(instances, cfg, path=a.stage1_cache, workers=a.workers)
        return
    from . import outputs
    real, orig_days = load_real_days(cfg, a.data, a.days)
    files = outputs.OutputFiles(a.out_dir or outputs.default_out_dir(a.name), a.selector, cfg)
    run_days(cfg, real, orig_days, files, a.selector, a.seeds, a.seed_start, a.save_stage1)
    print(f"Written to {files.out_dir}")


if __name__ == "__main__":
    main()
