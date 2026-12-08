"""
Kiểm chứng fastinsert (kiểm tra chèn O(1)) khớp repairopt.is_time_feasible + liền khối site (D28)
(+ kiểm tra sức chứa) trên mọi (khách bị gỡ × route × vị trí).

Chạy từ thư mục SAC-ALNS:
    python -m tests.check_fastinsert --data "../Data/Transcational Data"
"""
import argparse

import numpy as np

from alns.vrp.real_instances import Library
from alns.vrp.initial import clarke_wright_tw
from alns.vrp.repairopt import is_time_feasible
from alns.vrp.routing import site_groups, sites_contiguous
from alns.vrp.fastinsert import InsertionIndex
from alns.vrp.destroyopt import (create_random_customer_removal_operator,
                                 create_string_removal_operator)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../Data/Transcational Data")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    lib = Library(a.data)
    rng = np.random.default_rng(a.seed)
    datas = list(lib.load_real_days().values()) + \
        [lib.sample(rng, s) for s in ["vua", "ngay_thuong", "song_ban_le", "vua"]]
    total = mismatch = pessimistic = skipped = 0
    for d in datas:
        d["site_key"] = "point_id"          # D28: lần ghé theo địa chỉ giao (như contract)
        d.pop("_site_group", None)
        site = site_groups(d)
        s = clarke_wright_tw(d)
        for op in (create_random_customer_removal_operator(d), create_string_removal_operator(d)):
            x = op(s.copy(), rng)
            if rng.random() < 0.5 and x.routes:      # cố ý làm hỏng 1 route để thử cả route vi phạm
                rng.shuffle(x.routes[0])
            idx = InsertionIndex(x, d)
            U = np.array(x.unassigned[:40])
            if len(U) == 0:
                continue
            for r, route in enumerate(x.routes):
                if not sites_contiguous(route, site):    # route bị xáo hỏng khối site: không có chuẩn so
                    skipped += 1
                    continue
                C = idx.route_costs(r, U)
                load = sum(d["demand"][n] for n in route)
                for a_, c in enumerate(U):
                    for p in range(len(route) + 1):
                        ref = (load + d["demand"][c] <= d["capacity"] + 1e-6
                               and sites_contiguous(route[:p] + [c] + route[p:], site)
                               and is_time_feasible(route[:p] + [c] + route[p:], d))
                        total += 1
                        fast = bool(np.isfinite(C[a_, p]))
                        mismatch += fast and not ref             # fastinsert nhận chỗ không khả thi: SAI
                        pessimistic += ref and not fast          # bỏ qua 15 phút tiết kiệm phía sau: an toàn
    print(f"Đã kiểm tra {total} phép chèn, sai (nhận chỗ không khả thi) = {mismatch}, "
          f"bi quan (từ chối chỗ khả thi) = {pessimistic}, route bỏ qua = {skipped}")
    assert mismatch == 0


if __name__ == "__main__":
    main()
