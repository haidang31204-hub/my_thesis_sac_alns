import csv, sys
from multiprocessing import Pool
import sweep, proto
def run(a):
    day, g, s = a
    r = proto.solve(sweep.get(day), {"c_s": 20, "gamma": g, "c_ot": 0.5}, s, free_split_stage1=True)
    r.update(day=day, gamma=g, seed=s); return r
if __name__ == "__main__":
    jobs = [(d, g, s) for d in sweep.DAYS for g in [60, 200, 500, 2000, 10000] for s in range(5)]
    with Pool(2) as p, open("gfree.csv", "w", newline="") as f:
        w = None
        for r in p.imap_unordered(run, jobs):
            if w is None: w = csv.DictWriter(f, fieldnames=list(r)); w.writeheader()
            w.writerow(r)
