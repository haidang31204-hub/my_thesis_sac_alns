"""
Writes ALNS results as specified in docs/alns.md section 9.5; shared by the baseline and DSAC (method column).

Each BATCH of runs goes to its own folder (never overwritten), e.g. results/20261207-2240_baseline/:
    summary.csv        (a) one row per run (day × seed × method), with a valid column
    routes.csv         (c) one row per route of the final solution
    stops.csv          (c) one row per visit (node): maps, Gantt charts
    runs/<instance>_<method>_seed<k>.json   (b) convergence trace, operator statistics, routes
    config.yaml        full copy of the contract (data, actions, objective, search) at run time
    environment.json   git commit (+ whether there are uncommitted files), Python / numpy, machine, command
The three CSV files are rewritten after every run, so an interrupted batch keeps the finished part.

Times are minutes from 00:00 of the delivery day (> 1440 means the next day).
"""
import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np
import yaml

from .actions import ActionRegistry
from .routing import evaluate_schedule, service_eff, site_groups
from .verify import check_solution


def git_info():
    """(commit, uncommitted files?) of the repository holding the code; None without git."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True,
                                text=True, timeout=10).stdout.strip() or None
        # Ignore results/ and sen_anl/results/: result folders (of this and earlier runs) are not code.
        dirty = subprocess.run(["git", "status", "--porcelain", "--", ".", ":(exclude)results",
                                ":(exclude)sen_anl/results"],
                               cwd=os.path.join(here, "..", ".."),
                               capture_output=True, text=True, timeout=30).stdout.strip() != ""
        return commit, dirty if commit else None
    except Exception:
        return None, None


def environment_info():
    commit, dirty = git_info()
    return {"git_commit": commit, "git_dirty": dirty, "python": sys.version.split()[0],
            "numpy": np.__version__, "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "command": " ".join(sys.argv)}


def contract_id(cfg):
    """Contract identifier string: registry, objective, duration cap, part split."""
    reg = ActionRegistry.from_config(cfg["actions"]).registry_id()
    return (f"{reg}|{cfg['objective'].get('id')}|cap{cfg['data'].get('max_route_duration')}"
            f"|part{cfg['data'].get('split_min_part_m3')}|site{cfg['data'].get('site_key')}"
            f"|fit{','.join(d[:5] for d in cfg['data'].get('pool_fit_days') or []) or 'all'}")


def min_splits(data):
    """Unavoidable splits: Σ_customers (ceil(total m³ / capacity) − 1)."""
    total = defaultdict(float)
    keys = data.get("customer_key")
    if keys is None:
        return 0
    for i in range(1, data["dimension"]):
        total[keys[i]] += float(data["demand"][i])
    cap = float(data["capacity"])
    return int(sum(max(0, math.ceil(v / cap - 1e-9) - 1) for v in total.values()))


def route_rows(data, routes, base):
    """(c) One row per route + a list of rows, one per visit."""
    sched = evaluate_schedule(data, routes)
    group = site_groups(data)
    keys = data.get("customer_key") or [None] * data["dimension"]
    retail = data.get("is_retail", np.zeros(data["dimension"], bool))
    pid = data.get("point_id", np.arange(data["dimension"]))
    latlng = data.get("latlng")
    tt, tw = data["travel_times"], data["time_windows"]
    cap = float(data["capacity"])
    after = base.pop("_overtime_after", 480.0)

    route_of_key = defaultdict(set)
    for r, route in enumerate(routes):
        for c in route:
            route_of_key[keys[c]].add(r)

    rows, stops = [], []
    for r, (route, s) in enumerate(zip(routes, sched)):
        prev, drive, service, visits = 0, 0.0, 0.0, 0
        for seq, (c, st) in enumerate(zip(route, s["stops"])):
            drive += float(tt[prev][c])
            svc = float(service_eff(data, group, prev, c))
            service += svc
            if not (prev != 0 and group[c] >= 0 and group[c] == group[prev]):
                visits += 1
            stops.append(dict(base, route_id=r, seq=seq, node=int(c), customer_key=keys[c],
                              point_id=int(pid[c]), is_retail=bool(retail[c]),
                              qty_m3=round(float(data["demand"][c]), 4),
                              arrival=round(st["arrival"], 2), start=round(st["start"], 2),
                              waiting=round(st["waiting"], 2), service=round(svc, 2),
                              tw_open=float(tw[c][0]), tw_close=float(tw[c][1]),
                              lat=None if latlng is None else round(float(latlng[c][0]), 6),
                              lng=None if latlng is None else round(float(latlng[c][1]), 6)))
            prev = c
        drive += float(tt[prev][0])
        kinds = {bool(retail[c]) for c in route}
        cust = {keys[c] for c in route}
        rows.append(dict(
            base, route_id=r,
            type="mixed" if len(kinds) > 1 else ("retail" if True in kinds else "npp"),
            n_stops=len(route), n_visits=visits, n_customers=len(cust),
            load_m3=round(s["load"], 3), load_pct=round(100 * s["load"] / cap, 1),
            km=round(s["distance"], 3),
            departure=round(s["departure"], 2), **{"return": round(s["return_time"], 2)},
            first_service=round(s["stops"][0]["start"], 2) if s["stops"] else None,
            last_service=round(s["stops"][-1]["start"], 2) if s["stops"] else None,
            duration=round(s["duration"], 2), overtime=round(max(0.0, s["duration"] - after), 2),
            wait=round(sum(x["waiting"] for x in s["stops"]), 2),
            drive=round(drive, 2), service=round(service, 2),
            split_customers=sum(1 for k in cust if len(route_of_key[k]) > 1),
            depot_lat=None if latlng is None else round(float(latlng[0][0]), 6),
            depot_lng=None if latlng is None else round(float(latlng[0][1]), 6),
        ))
    return rows, stops


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def default_out_dir(name, root="results"):
    return os.path.join(root, time.strftime("%Y%m%d-%H%M") + "_" + name)


class OutputFiles:
    """Collect the runs of one batch and write them to out_dir (see the module docstring)."""

    def __init__(self, out_dir, method, cfg):
        if os.path.exists(os.path.join(out_dir, "summary.csv")):
            raise FileExistsError(f"{out_dir} already has results; choose another --out_dir to avoid overwriting")
        self.method = method
        self.out_dir = out_dir
        self.summary_path = os.path.join(out_dir, "summary.csv")
        self.routes_path = os.path.join(out_dir, "routes.csv")
        self.stops_path = os.path.join(out_dir, "stops.csv")
        self.runs_dir = os.path.join(out_dir, "runs")
        os.makedirs(self.runs_dir, exist_ok=True)
        self.env = environment_info()
        with open(os.path.join(out_dir, "config.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        with open(os.path.join(out_dir, "environment.json"), "w", encoding="utf-8") as f:
            json.dump(self.env, f, ensure_ascii=False, indent=1)
        if self.env["git_dirty"]:
            print("[warning] uncommitted code files: results cannot be tied to a specific commit")
        self.summary, self.routes, self.stops = [], [], []

    def add_run(self, instance, data, cfg, seed, routes, info, details, orig=None):
        """orig: day data before the part split (D20), used to check that each customer gets its full delivery."""
        routes = [list(map(int, r)) for r in routes if len(r) > 0]
        meta = data.get("meta", {})
        base = {"instance": instance, "day": meta.get("date"), "weekday": meta.get("thu"),
                "method": self.method, "seed": seed}
        r_rows, s_rows = route_rows(
            data, routes, dict(base, _overtime_after=cfg["objective"].get("overtime_after", 480)))
        smin = min_splits(data)
        chk = check_solution(data, routes, cfg["objective"], orig=orig, max_vehicles=info.get("N_star"))
        row = dict(base, n=data["dimension"] - 1)
        fit = cfg["data"].get("pool_fit_days")
        # D31: test days are NOT used to fit the pool generator (clean results); None = no day split
        row["held_out"] = None if not fit else (base["day"] not in fit)
        for k in ["N0", "N_star", "lb", "N", "iters_stage1", "sec_stage1", "stage1_cached", "stop_reason_stage1",
                  "iters_stage2", "sec_stage2", "stop_reason_stage2",
                  "splits_stage1", "km_stage1", "overtime_stage1", "F_stage1"]:
            row[k] = info.get(k)
        F0 = info.get("F_stage1")
        row.update({
            "splits_min": smin, "splits": info["splits"], "splits_opt": info["splits"] - smin,
            "km": info["km"], "overtime": info["overtime"], "F": info["F"],
            "improvement_pct": round(100.0 * (F0 - info["F"]) / F0, 3) if F0 else None,
            "n_routes_over_480": sum(1 for x in r_rows if x["overtime"] > 0),
            "max_duration": max((x["duration"] for x in r_rows), default=0.0),
            "valid": chk["valid"], "valid_msg": chk["msg"],
            "sec": info["sec"], "contract_id": contract_id(cfg),
            "git_commit": (self.env["git_commit"] or "")[:12], "git_dirty": self.env["git_dirty"],
        })
        if not chk["valid"]:
            print(f"[ERROR] {instance} seed {seed}: solution is NOT feasible ({chk['msg']})", flush=True)
        self.summary.append(row)
        self.routes += r_rows
        self.stops += s_rows

        run = {"meta": dict(base, n=row["n"], contract_id=row["contract_id"],
                            finished=time.strftime("%Y-%m-%d %H:%M:%S"), environment=self.env),
               "summary": row, **details, "routes": routes}
        name = f"{instance}_{self.method}_seed{seed}.json"
        with open(os.path.join(self.runs_dir, name), "w", encoding="utf-8") as f:
            json.dump(run, f, ensure_ascii=False, indent=1, default=_json_default)
        self._write(self.summary_path, self.summary)
        self._write(self.routes_path, self.routes)
        self._write(self.stops_path, self.stops)

    @staticmethod
    def _write(path, rows):
        if not rows:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
