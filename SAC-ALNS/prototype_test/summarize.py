"""Collect MILP, roulette, RAN and the controllers into one table against the optimal solution.
Run from SAC-ALNS/:  python -m prototype_test.summarize
"""
import csv
import glob
import json
import os

import numpy as np

R = os.path.join("prototype_test", "results")
opt = json.load(open(glob.glob(os.path.join(R, "milp", "*", "summary.json"))[0], encoding="utf-8"))["stage2"]["F_milp"]
rows = []
for path in [os.path.join(R, "alns_baselines", "summary.csv")] + sorted(glob.glob(os.path.join(R, "controllers", "*.csv"))):
    if os.path.exists(path):
        rows += list(csv.DictReader(open(path, encoding="utf-8")))
print(f"MILP optimum: F = {opt}")
print(f"{'method':12s} {'runs':>4s} {'vehicles':>8s} {'splits':>6s} {'F mean':>8s} {'F min':>8s} {'F max':>8s} {'gap %':>6s} valid")
for m in dict.fromkeys(r["method"] for r in rows):
    rs = [r for r in rows if r["method"] == m]
    F = [float(r["F"]) for r in rs]
    print(f"{m:12s} {len(rs):4d} {np.mean([float(r['vehicles']) for r in rs]):8.1f} {np.mean([float(r['splits']) for r in rs]):6.1f} "
          f"{np.mean(F):8.2f} {min(F):8.2f} {max(F):8.2f} {100*(np.mean(F)/opt-1):6.2f} {all(r['valid']=='True' for r in rs)}")
