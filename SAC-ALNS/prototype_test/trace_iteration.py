"""Step-by-step trace on the 9-part instance: data, stage 1, one stage-2 iteration with a forced action,
and a sweep of all 72 actions x several seeds to see whether any candidate beats the stage-1 solution.

Run from SAC-ALNS/:
    python -m prototype_test.trace_iteration
Ghi prototype_test/results/trace/{trace.md, trace.json, instance.csv, sweep.csv}
"""
import argparse
import csv
import json
import math
import os

import numpy as np

from alns.vrp import twostage
from alns.vrp.actions import ActionRegistry, OperatorBridge
from alns.vrp.repairopt import is_time_feasible
from alns.vrp.initial import clarke_wright_tw
from alns.vrp.routing import evaluate_schedule, objective_parts, sa_accept, validate_complete
from alns.vrp.solution import CvrptwState
from prototype_test.common import load_contract, load_trial


def f2(routes, data, obj):
    return objective_parts(data, routes, obj)["objective"]


def insertion_table(data, obj, routes, nodes):
    """Full insertion cost (Delta F) of each node at each feasible position of each route (exhaustive)."""
    base = f2(routes, data, obj)
    rows = []
    for u in nodes:
        for ri, route in enumerate(routes):
            best = None
            for pos in range(len(route) + 1):
                cand = [list(r) for r in routes]
                cand[ri].insert(pos, u)
                if not is_time_feasible(cand[ri], data):
                    continue
                dF = f2(cand, data, obj) - base
                if best is None or dF < best[0] - 1e-12:
                    best = (dF, pos)
            rows.append(dict(node=u, route=ri + 1, best_delta=None if best is None else round(best[0], 3),
                             pos=None if best is None else best[1]))
    return rows


def mini_regret(data, obj, routes, unassigned, k=2, max_routes=None):
    """Exhaustive regret-k with the same rule as repairopt.regret_repair (for cross-checking only):
    best insertion cost on each route (route where insertion is impossible = 1e9), regret = sum of (c_h - c_1) over
    the min(k, number of routes) best routes, pick the largest regret (ties: smallest cost, then list order);
    if no customer can be inserted, open a new route for the first customer in the list (if allowed)."""
    BIG = 1e9
    routes = [list(r) for r in routes]
    todo = list(unassigned)
    steps = []
    while todo:
        info = []
        for u in todo:
            tab = insertion_table(data, obj, routes, [u])
            vec = [BIG if t["best_delta"] is None else t["best_delta"] for t in tab]
            c1 = min(vec) if vec else BIG
            kk = min(k, len(vec))
            top = sorted(vec)[:kk]
            regret = sum(top[h] - top[0] for h in range(1, kk)) if kk > 1 else 0.0
            ok = c1 < BIG
            best = min((t for t in tab if t["best_delta"] is not None), key=lambda t: t["best_delta"]) if ok else None
            info.append((u, regret if ok else None, c1 if ok else None, best))
        feas = [x for x in info if x[1] is not None]
        cand_view = [dict(node=x[0], regret=None if x[1] is None else round(x[1], 3),
                          cost=None if x[2] is None else round(x[2], 3)) for x in info]
        if not feas:
            if max_routes is not None and len(routes) >= max_routes:
                return None, steps
            u = todo[0]
            routes.append([u])
            steps.append(dict(node=u, action="open new route", route=len(routes), candidates=cand_view))
            todo.remove(u)
            continue
        order = sorted(range(len(feas)), key=lambda i: (-feas[i][1], feas[i][2], i))
        u, regret, c1, best = feas[order[0]]
        routes[best["route"] - 1].insert(best["pos"], u)
        steps.append(dict(node=u, action="insert", regret=round(regret, 3), cost=round(c1, 3),
                          route=best["route"], pos=best["pos"], candidates=cand_view))
        todo.remove(u)
    return routes, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join("prototype_test", "data", "trial_19.09.2026_n9.json"))
    ap.add_argument("--out", default=os.path.join("prototype_test", "results", "trace"))
    ap.add_argument("--destroy", default="worst_removal")
    ap.add_argument("--repair", default="regret_repair")
    ap.add_argument("--degree", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep_seeds", type=int, default=200)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    contract = load_contract()
    obj = contract["objective"]
    data = load_trial(a.data)
    n = data["dimension"] - 1
    out = {"objective": obj}

    # 1. Data
    inst = []
    for i in range(1, n + 1):
        inst.append(dict(node=i, customer=data["customer_key"][i], point=data["point_id"][i],
                         demand_m3=round(data["demand"][i], 4), tw_open=data["time_windows"][i][0],
                         tw_close=data["time_windows"][i][1], service_min=round(data["service_times"][i], 2),
                         retail=bool(data["is_retail"][i]), km_from_depot=round(data["edge_weight"][0][i], 3),
                         km_to_depot=round(data["edge_weight"][i][0], 3)))
    with open(os.path.join(a.out, "instance.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(inst[0]))
        w.writeheader()
        w.writerows(inst)
    out["instance"] = inst

    # 2. Stage 1
    start, sinfo = twostage.stage1_start(data, contract, seed=0)
    start = start.copy()
    start.max_routes = len(start.routes)
    sched = evaluate_schedule(data, start.routes)
    p1 = objective_parts(data, start.routes, obj)
    out["stage1"] = {"N_star": len(start.routes), "T0": sinfo["T0"], "routes": start.routes,
                     "F": round(p1["objective"], 4), "km": round(p1["distance"], 3), "splits": p1["splits"],
                     "route_distance": [round(s["distance"], 3) for s in sched],
                     "route_duration": [round(s["duration"], 2) for s in sched],
                     "trace": sinfo.get("trace")}
    cw = clarke_wright_tw(data)
    out["clarke_wright"] = {"routes": cw.routes, "F": round(objective_parts(data, cw.routes, obj)["objective"], 4),
                            "same_as_stage1": [list(x) for x in cw.routes] == [list(x) for x in start.routes],
                            "F1_with_bank": None}
    # F1 when trying N = 1: the route with the smallest m3 (node 9) goes to the bank
    loads = [sum(data["demand"][c] for c in rt) for rt in cw.routes]
    lo = int(np.argmin(loads))
    rest = [rt for i_, rt in enumerate(cw.routes) if i_ != lo]
    out["stage1_try_N1"] = {"loads_m3": [round(float(x), 3) for x in loads], "bank": cw.routes[lo],
                            "F1": round(obj["gamma"] * len(cw.routes[lo]) + objective_parts(data, rest, obj)["objective"], 3)}
    # visit order: compare the km of the two customer orders on the daytime route
    D = np.asarray(data["edge_weight"])
    def km(route):
        a_ = [0] + list(route) + [0]
        return float(sum(D[a_[i], a_[i + 1]] for i in range(len(a_) - 1)))
    day = [r for r in start.routes if not data["is_retail"][r[0]]][0]
    opt_day = [7, 8, 6, 5, 4, 3, 2, 1]
    out["order_check"] = {"alns_day_route": day, "alns_km": round(km(day), 4),
                          "milp_day_route": opt_day, "milp_km": round(km(opt_day), 4),
                          "diff_km": round(km(day) - km(opt_day), 4),
                          "legs_alns": [round(float(D[x, y]), 4) for x, y in zip([0] + day, day + [0])],
                          "legs_milp": [round(float(D[x, y]), 4) for x, y in zip([0] + opt_day, opt_day + [0])]}

    # 3. One stage-2 iteration with a forced action
    reg = ActionRegistry.from_config(contract["actions"])
    bridge = OperatorBridge(data, reg, contract["actions"]["repair_max_tries"], contract["actions"]["max_vehicles"],
                            contract["actions"].get("max_remove"), obj)
    d = reg.destroy.index(a.destroy)
    r = reg.repair.index(a.repair)
    kdeg = reg.degrees.index(a.degree)
    aid = reg.encode(d, r, kdeg)
    count = bridge.removal_count(kdeg)
    rng = np.random.default_rng(a.seed)
    # savings of worst removal (before removal)
    sav = []
    for ri, route in enumerate(start.routes):
        arr = [0] + list(route) + [0]
        for j, node in enumerate(route):
            s = D[arr[j], arr[j + 1]] + D[arr[j + 1], arr[j + 2]] - D[arr[j], arr[j + 2]]
            sav.append(dict(route=ri + 1, node=node, saving_km=round(float(s), 3)))
    ys = [round(float(x), 4) for x in np.random.default_rng(a.seed).random(count)]
    rng_destroy = np.random.default_rng(a.seed)
    destroyed = bridge.destroy_ops[d](start.copy(), rng_destroy, count=count)
    removed = list(destroyed.unassigned)
    table = insertion_table(data, obj, destroyed.routes, removed)
    mine, steps = mini_regret(data, obj, destroyed.routes, removed, k=2, max_routes=len(start.routes))
    # rerun exactly as try_action does (same seed) for comparison
    rng_full = np.random.default_rng(a.seed)
    cand, tries = bridge.try_action(start, aid, rng_full)
    F_cur = p1["objective"]
    T0 = sinfo["T0"]
    if cand is None:
        step3 = {"candidate": None}
    else:
        pc = objective_parts(data, cand.routes, obj)
        delta = pc["objective"] - F_cur
        step3 = {"candidate_routes": cand.routes, "F_cand": round(pc["objective"], 4), "delta": round(delta, 4),
                 "km": round(pc["distance"], 3), "splits": pc["splits"],
                 "accept_prob_at_T0": 1.0 if delta <= 0 else round(float(math.exp(-delta / T0)), 6),
                 "result": "best" if delta < -1e-9 else ("same cost" if abs(delta) <= 1e-9 else "worse"),
                 "valid": validate_complete(data, cand, len(start.routes))[0]}
    out["iteration"] = {"action": dict(destroy=a.destroy, repair=a.repair, degree=a.degree, action_id=aid),
                        "count": count, "seed": a.seed, "y_draws": ys, "savings": sav, "removed": removed,
                        "routes_after_destroy": destroyed.routes, "insertion_table": table,
                        "regret_steps_bruteforce": steps, "bruteforce_routes": mine, **step3,
                        "operator_routes": None if cand is None else cand.routes,
                        "bruteforce_matches_operator": (cand is not None and mine is not None and
                                                        [list(x) for x in mine] == [list(x) for x in cand.routes]),
                        "bruteforce_F": None if mine is None else round(f2(mine, data, obj), 4),
                        "bruteforce_same_cost_as_operator": (cand is not None and mine is not None and
                                                             abs(f2(mine, data, obj) - f2(cand.routes, data, obj)) < 1e-9),
                        "F_start": round(F_cur, 4), "T0": round(T0, 4)}

    # 4. Sweep 72 actions x seeds
    rows = []
    best_found = None

    def cust_order(routes):
        """Customer order of each route (consecutive parts of one customer merged), to see where plans differ."""
        res = []
        for rt in routes:
            seq = []
            for u in rt:
                if not seq or seq[-1] != data["customer_key"][u]:
                    seq.append(data["customer_key"][u])
            res.append(tuple(seq))
        return sorted(res)
    start_order = cust_order(start.routes)
    for aid2 in range(reg.num_actions):
        d2, r2, k2 = reg.decode(aid2)
        n_valid = n_better = n_same = n_order = 0
        Fmin = float("inf")
        for sd in range(a.sweep_seeds):
            c, _ = bridge.try_action(start, aid2, np.random.default_rng(sd))
            if c is None:
                continue
            n_valid += 1
            Fc = f2(c.routes, data, obj)
            Fmin = min(Fmin, Fc)
            n_order += int(cust_order(c.routes) == start_order)
            if Fc < F_cur - 1e-9:
                n_better += 1
            elif abs(Fc - F_cur) <= 1e-9:
                n_same += 1
        rows.append(dict(action_id=aid2, destroy=reg.destroy[d2], repair=reg.repair[r2], degree=reg.degrees[k2],
                         count=bridge.removal_count(k2), valid=n_valid, same_cost=n_same, better=n_better, same_customer_order=n_order,
                         F_min=None if n_valid == 0 else round(Fmin, 4)))
    with open(os.path.join(a.out, "sweep.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tot = a.sweep_seeds * reg.num_actions
    out["sweep"] = {"trials": tot, "valid": sum(x["valid"] for x in rows), "same_cost": sum(x["same_cost"] for x in rows),
                    "better": sum(x["better"] for x in rows),
                    "same_customer_order": sum(x["same_customer_order"] for x in rows),
                    "F_min": min(x["F_min"] for x in rows if x["F_min"] is not None)}
    F0 = F_cur
    opt = out["order_check"]["milp_km"] + out["stage1"]["route_distance"][1]
    gain = F0 - opt
    out["arithmetic_examples"] = {
        "F0": round(F0, 4), "F_if_optimal_order": round(opt, 4), "gain": round(gain, 4),
        "reward_if_new_best": round(100 * (gain / F0 + 0.002), 4),
        "reward_if_same_cost": 0.0,
        "reward_if_failed": -0.2,
        "accept_prob_worse_by_gap_at_T0": round(float(math.exp(-gain / T0)), 4),
        "accept_prob_worse_by_5_at_T0": round(float(math.exp(-5 / T0)), 4),
        "T_end": round(T0 * 0.002, 4)}
    json.dump(out, open(os.path.join(a.out, "trace.json"), "w", encoding="utf-8"), indent=1, default=str)
    write_md(out, os.path.join(a.out, "trace.md"))
    print(json.dumps({k: out[k] for k in ("stage1", "order_check", "sweep")}, indent=1, default=str)[:3000])
    print(json.dumps({k: v for k, v in out["iteration"].items() if k not in ("savings", "insertion_table", "regret_steps_bruteforce")}, indent=1, default=str))


def write_md(out, path):
    o = out
    L = []
    L.append("# Trace of the small numerical example (instance trial_19.09.2026_n9)\n")
    L.append("Generated by `prototype_test/trace_iteration.py`. Objective: " + json.dumps(o["objective"]) + "\n")
    L.append("## 1. Data\n\n| Part | Customer | Site | Volume (m3) | Window | Service (min) | km depot->part | km part->depot |\n|---|---|---|---:|---|---:|---:|---:|")
    for x in o["instance"]:
        L.append(f"| {x['node']} | {x['customer']} | {x['point']} | {x['demand_m3']} | [{x['tw_open']:.0f}, {x['tw_close']:.0f}] | {x['service_min']} | {x['km_from_depot']} | {x['km_to_depot']} |")
    s1 = o["stage1"]; cw = o["clarke_wright"]; n1 = o["stage1_try_N1"]
    L.append("\n## 2. Stage 1\n")
    L.append(f"Clarke and Wright routes: {cw['routes']}, F = {cw['F']}. Same as the stage 1 result: {cw['same_as_stage1']}.")
    L.append(f"Route loads (m3): {n1['loads_m3']}. Try N = 1: bank = {n1['bank']}, F1 = gamma*|bank| + km = {n1['F1']}.")
    L.append(f"Stage 1 trace: {s1['trace']}. N* = {s1['N_star']}, T0 = {s1['T0']:.4f}, F = {s1['F']}, km per route = {s1['route_distance']}, duration per route (min) = {s1['route_duration']}.")
    oc = o["order_check"]
    L.append(f"\nDay route of the ALNS {oc['alns_day_route']}: {oc['alns_km']} km, legs {oc['legs_alns']}. Day route of the MILP {oc['milp_day_route']}: {oc['milp_km']} km, legs {oc['legs_milp']}. Difference {oc['diff_km']} km.")
    it = o["iteration"]
    L.append(f"\n## 3. One stage 2 iteration (forced action)\n\nAction {it['action']}, removal count {it['count']}, seed {it['seed']}, uniform draws y = {it['y_draws']}.")
    L.append("\nSavings of each visit in the start solution (km):\n\n| Route | Part | Saving (km) |\n|---|---|---:|")
    for x in it["savings"]:
        L.append(f"| {x['route']} | {x['node']} | {x['saving_km']} |")
    L.append(f"\nRemoved parts in order: {it['removed']}. Routes after destroy: {it['routes_after_destroy']}.")
    L.append("\nInsertion cost (delta F of the best position) of each removed part in each route after destroy:\n\n| Part | Route | Best delta F | Position |\n|---|---|---:|---:|")
    for x in it["insertion_table"]:
        L.append(f"| {x['node']} | {x['route']} | {x['best_delta']} | {x['pos']} |")
    L.append("\nRegret repair, step by step (brute force):\n")
    for k, s in enumerate(it["regret_steps_bruteforce"], 1):
        L.append(f"- Step {k}: {s['action']} part {s['node']}" + (f" in route {s['route']}, position {s['pos']}, cost {s['cost']}, regret {s['regret']}" if s['action']=='insert' else f" (route {s['route']})") + f"; candidates {s['candidates']}")
    L.append(f"\nBrute force result {it['bruteforce_routes']} (F = {it['bruteforce_F']}); operator result {it['operator_routes']}; identical routes: {it['bruteforce_matches_operator']}.")
    L.append(f"Candidate F = {it.get('F_cand')}, delta = {it.get('delta')}, valid = {it.get('valid')}, acceptance probability at T0 = {it.get('accept_prob_at_T0')}, outcome: {it.get('result')}.")
    L.append(f"\n## 4. Arithmetic examples (not observed events)\n\n{json.dumps(o['arithmetic_examples'])}")
    sw = o["sweep"]
    L.append(f"\n## 5. Sweep of all 72 actions\n\n{sw['trials']} applications from the stage 1 solution (72 actions x seeds): valid {sw['valid']}, same cost {sw['same_cost']}, better {sw['better']}, minimum F {sw['F_min']}; plans with the same order of customers on every route as the start: {sw['same_customer_order']}.")
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
