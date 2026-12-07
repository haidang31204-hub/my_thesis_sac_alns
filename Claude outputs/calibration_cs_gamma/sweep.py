import csv
import itertools
import sys
from multiprocessing import Pool

import proto

D = "/mnt/user-data/uploads/Thesis code/Data/Transcational Data"
DAYS = {d: (f"{D}/Instances/instance_{d}.json", f"{D}/Instances/phan_bo_hang_{d}.csv")
        for d in ["25.09.2026", "17.09.2026", "24.09.2026"]}
_inst = {}


def get(day):
    if day not in _inst:
        p, a = DAYS[day]
        _inst[day] = proto.Instance(p, f"{D}/Library", a)
    return _inst[day]


def run(args):
    sweep, day, c_s, gamma, seed = args
    w = {"c_s": c_s, "gamma": gamma, "c_ot": 0.5}
    r = proto.solve(get(day), w, seed, phi1=3000, tau1=300, iters2=2000,
                    free_split_stage1=(sweep == "free"))
    r.update(sweep=sweep, day=day, c_s=c_s, gamma=gamma, seed=seed)
    return r


if __name__ == "__main__":
    which = sys.argv[1]
    out = sys.argv[2]
    seeds = range(5)
    jobs = []
    if which == "free":
        for day in ["25.09.2026", "17.09.2026", "24.09.2026"]:
            for c_s in [0, 10, 20, 50, 100, 200, 500]:
                for s in seeds:
                    jobs.append(("free", day, c_s, 2000, s))
    elif which == "cs":
        for day in ["25.09.2026", "17.09.2026", "24.09.2026"]:
            for c_s in [0, 1, 2, 5, 10, 20, 50, 100, 200, 500]:
                for s in seeds:
                    jobs.append(("cs", day, c_s, 2000, s))
    else:
        c_s = float(sys.argv[3])
        for day in ["25.09.2026", "17.09.2026", "24.09.2026"]:
            for g in [15, 60, 200, 500, 2000, 5000, 10000, 50000]:
                for s in seeds:
                    jobs.append(("gamma", day, c_s, g, s))
    with Pool(2) as pool, open(out, "w", newline="") as f:
        wr = None
        for i, r in enumerate(pool.imap_unordered(run, jobs)):
            if wr is None:
                wr = csv.DictWriter(f, fieldnames=list(r.keys())); wr.writeheader()
            wr.writerow(r); f.flush()
            if i % 10 == 0:
                print(i, "/", len(jobs), flush=True)
