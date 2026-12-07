"""
Ghi kết quả ALNS theo đặc tả docs/alns.md mục 9.5, dùng chung cho baseline và DSAC (cột method).

Từ một tên file tổng hợp, ví dụ results/baseline_real.csv:
    results/baseline_real.csv          (a) mỗi lần chạy một dòng
    results/baseline_real_routes.csv   (c) mỗi tuyến của nghiệm cuối một dòng
    results/baseline_real_stops.csv    (c) mỗi lần ghé (node) một dòng: bản đồ, Gantt
    results/runs/<instance>_<method>_seed<k>.json   (b) trace hội tụ, thống kê operator, tuyến
Ba file CSV được ghi lại toàn bộ sau mỗi lần chạy, nên dừng giữa chừng vẫn giữ phần đã xong.

Giờ tính bằng phút từ 00:00 ngày giao (> 1440 là hôm sau).
"""
import csv
import json
import math
import os
import time
from collections import defaultdict

import numpy as np

from .actions import ActionRegistry
from .routing import evaluate_schedule, service_eff, split_groups


def contract_id(cfg):
    """Chuỗi nhận diện contract: registry, objective, cap thời lượng, chia phần."""
    reg = ActionRegistry.from_config(cfg["actions"]).registry_id()
    return (f"{reg}|{cfg['objective'].get('id')}|cap{cfg['data'].get('max_route_duration')}"
            f"|part{cfg['data'].get('split_min_part_m3')}")


def min_splits(data):
    """Số lần tách không tránh được: Σ_khách (ceil(tổng m³ / sức chứa) − 1)."""
    total = defaultdict(float)
    keys = data.get("customer_key")
    if keys is None:
        return 0
    for i in range(1, data["dimension"]):
        total[keys[i]] += float(data["demand"][i])
    cap = float(data["capacity"])
    return int(sum(max(0, math.ceil(v / cap - 1e-9) - 1) for v in total.values()))


def route_rows(data, routes, base):
    """(c) Một dòng cho mỗi tuyến + danh sách dòng cho mỗi lần ghé."""
    sched = evaluate_schedule(data, routes)
    group = split_groups(data)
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


class OutputFiles:
    """Gom kết quả các lần chạy và ghi ra 3 CSV + 1 JSON mỗi lần chạy."""

    def __init__(self, summary_path, method):
        self.method = method
        self.summary_path = summary_path
        stem = summary_path[:-4] if summary_path.endswith(".csv") else summary_path
        self.routes_path = stem + "_routes.csv"
        self.stops_path = stem + "_stops.csv"
        self.runs_dir = os.path.join(os.path.dirname(os.path.abspath(summary_path)), "runs")
        os.makedirs(self.runs_dir, exist_ok=True)
        self.summary, self.routes, self.stops = [], [], []

    def add_run(self, instance, data, cfg, seed, routes, info, details):
        routes = [list(map(int, r)) for r in routes if len(r) > 0]
        meta = data.get("meta", {})
        base = {"instance": instance, "day": meta.get("date"), "weekday": meta.get("thu"),
                "method": self.method, "seed": seed}
        r_rows, s_rows = route_rows(
            data, routes, dict(base, _overtime_after=cfg["objective"].get("overtime_after", 480)))
        smin = min_splits(data)
        row = dict(base, n=data["dimension"] - 1)
        for k in ["N0", "N_star", "lb", "N", "iters_stage1", "sec_stage1", "stop_reason_stage1",
                  "iters_stage2", "sec_stage2", "stop_reason_stage2", "splits_stage1", "km_stage1"]:
            row[k] = info.get(k)
        row.update({
            "splits_min": smin, "splits": info["splits"], "splits_opt": info["splits"] - smin,
            "km": info["km"], "overtime": info["overtime"], "F": info["F"],
            "n_routes_over_480": sum(1 for x in r_rows if x["overtime"] > 0),
            "max_duration": max((x["duration"] for x in r_rows), default=0.0),
            "sec": info["sec"], "contract_id": contract_id(cfg),
        })
        self.summary.append(row)
        self.routes += r_rows
        self.stops += s_rows

        run = {"meta": dict(base, n=row["n"], contract_id=row["contract_id"],
                            finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                            search=cfg["search"], objective=cfg["objective"]),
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
