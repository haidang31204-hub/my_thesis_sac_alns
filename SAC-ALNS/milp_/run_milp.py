"""
Run the MILP on a small data file (make_trial_data.py), check the solution with the repository's routing.py
and write the results to milp_/results/<date-time>_<name>/.

Run from SAC-ALNS/:
    python -m milp_.run_milp --data milp_/trial_19.09.2026_n9.json
    python -m milp_.run_milp --data milp_/trial_19.09.2026_n9.json --time_limit 1800

Procedure (same as docs/alns.md, two stages):
  1. Stage 1: for N = lower bound ⌈Σm³/16⌉, N+1, ... solve min γ·|bank| + km + 0.5·OT (no c_s);
     N* = the smallest N with an empty bank.
  2. Stage 2: vehicles <= N*, solve min c_s·SPLIT + km + c_ot·OT.
  3. Check: routing.validate_complete + objective_parts must give the same F as the MILP.
Weights come from config/alns_contract.yaml (objective block) and are not redefined here.
"""
import argparse
import csv
import datetime
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # SAC-ALNS/
sys.path.insert(0, HERE)
from milp_model import build_model, decode, solve  # noqa: E402


def load_routing():
    """routing.py only needs numpy; load it by path to avoid importing the whole alns.vrp package."""
    spec = importlib.util.spec_from_file_location("routing", os.path.join(ROOT, "alns", "vrp", "routing.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class State:
    def __init__(self, routes, unassigned=()):
        self.routes = [list(r) for r in routes]
        self.unassigned = list(unassigned)


def load_data(path):
    raw = json.load(open(path, encoding="utf-8"))
    data = dict(raw)
    for key in ("demand", "service_times", "travel_times", "edge_weight"):
        data[key] = np.asarray(raw[key], dtype=float)
    data["time_windows"] = np.asarray(raw["time_windows"], dtype=float)
    data["point_id"] = np.asarray(raw["point_id"], dtype=int)
    data["capacity"] = float(raw["capacity"])
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--contract", default=os.path.join(ROOT, "config", "alns_contract.yaml"))
    ap.add_argument("--time_limit", type=int, default=600, help="seconds for EACH solve (CBC)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--n_start", type=int, default=None, help="starting N for stage 1 (default: lower bound ⌈Σm³/16⌉)")
    ap.add_argument("--n_max", type=int, default=None, help="largest N tried in stage 1 (default: number of parts)")
    ap.add_argument("--out_root", default=os.path.join(HERE, "results"))
    ap.add_argument("--solver_log", action="store_true", help="print the CBC log")
    a = ap.parse_args()

    routing = load_routing()
    data = load_data(a.data)
    obj = yaml.safe_load(open(a.contract, encoding="utf-8"))["objective"]
    n = data["dimension"] - 1
    total = float(data["demand"].sum())
    n_lb = max(1, math.ceil(total / data["capacity"] - 1e-9))
    n_start = a.n_start or n_lb
    n_max = a.n_max or n

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = os.path.join(a.out_root, f"{stamp}_{data['name']}")
    os.makedirs(out_dir, exist_ok=True)
    log_f = open(os.path.join(out_dir, "log.txt"), "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"data: {a.data} | {n} parts, {len(set(data['customer_key'][1:]))} customers, {total:.2f} m³, vehicle lower bound = {n_lb}")
    log(f"objective: {obj['id']} (c_s={obj['split']}, c_d={obj['distance']}, c_ot={obj['overtime']}, γ={obj['gamma']})")
    log(f"time limit per solve {a.time_limit}s")

    # ---------------- stage 1
    stage1, n_star, proven = [], None, True
    for N in range(n_start, n_max + 1):
        t0 = time.time()
        m, x, z, _ = build_model(data, N, obj, stage=1, N=N)
        status, has = solve(m, a.time_limit, a.threads, a.solver_log)
        sec = time.time() - t0
        if not has:
            log(f"[S1] N={N}: {status} ({sec:.0f}s)")
            stage1.append({"N": N, "status": status, "bank": None, "F1": None, "seconds": round(sec, 1)})
            proven = proven and status == "infeasible"
            continue
        routes, bank = decode(x, N, z)
        f1 = float(m.objective.value())
        stage1.append({"N": N, "status": status, "bank": len(bank), "F1": round(f1, 3), "seconds": round(sec, 1)})
        log(f"[S1] N={N}: {status}, bank={len(bank)}, F1={f1:.2f} ({sec:.0f}s)")
        if len(bank) == 0:
            n_star = N
            break
        proven = proven and status == "optimal"
    if n_star is None:
        log("Stage 1 found no N* in the tried range; increase --n_max or --time_limit.")
        json.dump({"data": a.data, "stage1": stage1, "n_star": None}, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
        return
    log(f"N* = {n_star}" + ("" if proven else "  (smaller N not proven infeasible: time limit)"))

    # ---------------- stage 2
    t0 = time.time()
    m, x, z, _ = build_model(data, n_star, obj, stage=2, N=n_star)
    status, has = solve(m, a.time_limit, a.threads, a.solver_log)
    sec = time.time() - t0
    log(f"[S2] N<={n_star}: {status} ({sec:.0f}s)")
    if not has:
        log("Stage 2 has no solution; increase --time_limit.")
        return
    routes, _ = decode(x, n_star)
    f_milp = float(m.objective.value())

    # ---------------- check with the repository code
    ok, why = routing.validate_complete(data, State(routes), max_vehicles=n_star)
    parts = routing.objective_parts(data, routes, obj)
    diff = abs(parts["objective"] - f_milp)
    log(f"validate_complete: {ok} ({why}); F(MILP) = {f_milp:.4f}, F(routing.py) = {parts['objective']:.4f}, diff {diff:.2e}")
    log(f"components: {parts['n_vehicles']} vehicles, {parts['splits']} splits, {parts['distance']:.2f} km, "
        f"{parts['overtime']:.1f} min OT")

    sched = routing.evaluate_schedule(data, routes)
    with open(os.path.join(out_dir, "routes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["route", "order", "node", "customer_key", "point_id", "demand_m3", "arrival", "start", "waiting", "route_departure", "route_return"])
        for r, info in enumerate(sched, 1):
            for o, s in enumerate(info["stops"], 1):
                c = s["node"]
                w.writerow([r, o, c, data["customer_key"][c], int(data["point_id"][c]), round(float(data["demand"][c]), 4),
                            round(s["arrival"], 2), round(s["start"], 2), round(s["waiting"], 2),
                            round(info["departure"], 2), round(info["return_time"], 2)])
    with open(os.path.join(out_dir, "stage1.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["N", "status", "bank", "F1", "seconds"])
        w.writeheader()
        w.writerows(stage1)

    summary = {
        "data": os.path.basename(a.data), "n_parts": n, "total_m3": round(total, 3), "n_lower_bound": n_lb,
        "objective_id": obj["id"], "time_limit_per_solve_s": a.time_limit,
        "stage1": stage1, "n_star": n_star, "n_star_lower_N_proven": proven,
        "stage2": {"status": status, "seconds": round(sec, 1), "F_milp": round(f_milp, 4),
                   "F_routing": round(parts["objective"], 4), "valid": bool(ok), "reason": why,
                   "vehicles": parts["n_vehicles"], "splits": parts["splits"],
                   "km": round(parts["distance"], 3), "overtime_min": round(parts["overtime"], 2),
                   "routes": routes},
    }
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log(f"results written to {out_dir}")


if __name__ == "__main__":
    main()
