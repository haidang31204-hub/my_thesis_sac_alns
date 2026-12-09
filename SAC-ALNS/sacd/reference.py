"""
Mốc so sánh trên tập validation cho DSAC lúc train (docs/dsac.md mục 10.2).

Với mỗi instance val, chạy ĐÚNG vòng lặp ALNS của baseline (alns.vrp.twostage.solve) với cùng
điều kiện như một episode đánh giá DSAC:
    - xuất phát từ cùng nghiệm giai đoạn 1 (cache, seed 0) và cùng T0,
    - cùng số vòng M = env.horizon, làm nguội tự chỉnh theo M (D24),
    - tắt dừng sớm và giới hạn thời gian (episode DSAC luôn chạy đủ M vòng),
    - seed của instance thứ i = 10_000 + i, giống seed env khi DSAC đánh giá.
Hai bộ chọn: roulette (baseline chính) và random (RAN). Chỉ tính MỘT lần khi bắt đầu train
(không phụ thuộc DSAC) và ghi vào <log_dir>/val_reference.csv.
"""
import copy
import csv
import os

from alns.vrp.routing import objective_parts
from alns.vrp.twostage import SELECTORS, solve

EVAL_SEED_BASE = 10_000          # seed env của instance val thứ i = EVAL_SEED_BASE + i


def val_reference(env, path=None, methods=("roulette", "random")):
    """Trả {instance_id: {"F0": .., "roulette": F_best, "random": F_best}}; đọc lại file nếu có."""
    if path and os.path.exists(path):
        out = {}
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out[row["instance_id"]] = {k: float(v) for k, v in row.items() if k != "instance_id"}
        if set(out) == set(env.instance_ids) and all(m in next(iter(out.values())) for m in methods):
            return out

    contract = copy.deepcopy(env.contract)
    search = contract["search"]
    search["log_every"] = 0
    search["stage2"]["iterations"] = env.M
    search["stage2"]["no_improve"] = None
    search["stage2"]["time_limit_sec"] = None

    out = {}
    for i, iid in enumerate(env.instance_ids):
        data = env.instances[iid]
        start = env._start(iid)                       # nghiệm giai đoạn 1 (cache), cùng env đánh giá
        sinfo = {"T0": env._T0[iid]}
        row = {"F0": objective_parts(data, start.routes, env.objective_cfg)["objective"]}
        for m in methods:
            selector = SELECTORS[m](env.registry, search["roulette"])
            _, info, _ = solve(data, contract, EVAL_SEED_BASE + i, start=start, start_info=sinfo,
                               selector=selector)
            row[m] = info["F"]
        out[iid] = row

    if path:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["instance_id", "F0", *methods])
            w.writeheader()
            for iid, row in out.items():
                w.writerow({"instance_id": iid, **{k: round(v, 4) for k, v in row.items()}})
    return out
