"""
Kiểm tra MILP khớp routing.py: sinh nghiệm ngẫu nhiên, ghim x theo nghiệm đó rồi so
  (1) MILP khả thi  <=>  routing.validate_complete cho ok;
  (2) với nghiệm hợp lệ: F của MILP == routing.objective_parts()["objective"].

Chạy từ SAC-ALNS/ (mặc định 120 nghiệm, mất vài phút):
    python -m milp_.check_milp --data milp_/trial_19.09.2026_n9.json --trials 120
"""
import argparse
import os
import random
import sys

import pulp
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from milp_model import build_model                       # noqa: E402
from run_milp import State, load_data, load_routing      # noqa: E402


def random_routes(data, rng, mode):
    n = data["dimension"] - 1
    perm = list(range(1, n + 1))
    rng.shuffle(perm)
    if mode == 0:                                         # cắt hoán vị ngẫu nhiên
        cuts = sorted(rng.sample(range(1, n), rng.randint(0, min(5, n - 1)))) if n > 1 else []
        return [perm[a:b] for a, b in zip([0] + cuts, cuts + [n])]
    # ngày / đêm tách riêng, khách cùng site đứng cạnh nhau (dễ hợp lệ hơn)
    night = [j for j in perm if data["time_windows"][j][0] >= 1260]
    day = [j for j in perm if j not in night]
    m = rng.randint(1, max(1, min(5, len(day))))
    rts = [[] for _ in range(m)]
    for j in day:
        rts[rng.randrange(m)].append(j)
    shift = rng.randint(0, 10)
    for r in rts:
        r.sort(key=lambda j: (int(data["point_id"][j]) * 7 + shift) % 11)
    rts = [r for r in rts if r]
    if night:
        rts.append(night)
    return rts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--contract", default=os.path.join(ROOT, "config", "alns_contract.yaml"))
    ap.add_argument("--trials", type=int, default=120)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    routing = load_routing()
    data = load_data(a.data)
    obj = yaml.safe_load(open(a.contract, encoding="utf-8"))["objective"]
    rng = random.Random(a.seed)
    agree = valid = bad = with_split = 0
    for t in range(a.trials):
        routes = random_routes(data, rng, t % 2)
        ok, why = routing.validate_complete(data, State(routes))
        m, _, _, _ = build_model(data, len(routes), obj, stage=2, fixed_routes=routes)
        m.solve(pulp.PULP_CBC_CMD(msg=False))
        feasible = pulp.LpStatus[m.status] == "Optimal"
        if ok != feasible:
            bad += 1
            print("LỆCH khả thi:", routes, "code:", ok, why, "| MILP:", pulp.LpStatus[m.status])
            continue
        if ok:
            valid += 1
            parts = routing.objective_parts(data, routes, obj)
            with_split += parts["splits"] > 0
            if abs(parts["objective"] - m.objective.value()) > 1e-4:
                bad += 1
                print("LỆCH F:", routes, parts["objective"], m.objective.value())
                continue
        agree += 1
    print(f"khớp {agree}/{a.trials}; nghiệm hợp lệ {valid} (có tách khách: {with_split}); lệch {bad}")


if __name__ == "__main__":
    main()
