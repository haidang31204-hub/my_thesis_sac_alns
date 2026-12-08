import json, sys, collections, numpy as np
rows = [json.loads(l) for l in open(sys.argv[1])]
K5 = [r for r in rows if r["config"].startswith("K5")]
K4 = [r for r in rows if r["config"].startswith("K4")]
print("runs", len(K5), len(K4))
# --- per degree (K5)
agg = collections.defaultdict(lambda: collections.Counter())
dF = collections.Counter(); ms = collections.defaultdict(list)
for r in K5:
    for k, v in r["deg_ops"].items(): agg[k].update(v)
    for k, v in r["deg_dF"].items(): dF[k] += v
    for k, v in r["deg_ms"].items(): ms[k].append(v)
tot_best = sum(a["best"] for a in agg.values()); tot_dF = sum(dF.values())
print("\nDEGREE (K5, tổng mọi ngày/seed)")
print("k uses fail% best% better% acc_worse% rej% share_newbest% share_dFbest% ms/vòng(tb các run)")
for k in sorted(agg):
    a = agg[k]; u = a["uses"]
    print(k, u, *[round(100*a[o]/u, 2) for o in ["failed","best","better","accepted","rejected"]],
          round(100*a["best"]/tot_best, 1), round(100*dF[k]/tot_dF, 1), round(np.mean(ms[k]), 1))
# per day fail by degree
print("\nFAIL% theo ngày x degree (K5)")
byday = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
for r in K5:
    for k, v in r["deg_ops"].items(): byday[r["day"]][k].update(v)
for d in sorted(byday):
    print(d, [round(100*byday[d][k]["failed"]/max(byday[d][k]["uses"],1),1) for k in sorted(byday[d])],
          "best%", [round(100*byday[d][k]["best"]/max(byday[d][k]["uses"],1),2) for k in sorted(byday[d])])
# --- paired A/B
print("\nA/B (cùng nghiệm giai đoạn 1, cùng seed)")
idx = {(r["day"], r["seed"]): r for r in K5}
diffs = []; per = collections.defaultdict(list)
for r in K4:
    b = idx.get((r["day"], r["seed"]))
    if b is None: continue
    d = 100 * (r["F"] - b["F"]) / b["F"]
    diffs.append(d); per[r["day"]].append((b["F"], r["F"], b["sec_stage2"], r["sec_stage2"], b["F_stage1"]))
print("ngày | F K5 tb | F K4 tb | ΔF% tb (K4-K5) | thắng K4/K5 | giây K5 | giây K4")
for d in sorted(per):
    p = np.array(per[d])
    w = sum(p[:,1] < p[:,0] - 1e-6); l = sum(p[:,1] > p[:,0] + 1e-6)
    print(d, round(p[:,0].mean(),1), round(p[:,1].mean(),1), round(float(np.mean(100*(p[:,1]-p[:,0])/p[:,0])),2),
          f"{w}/{l}", round(p[:,2].mean(),1), round(p[:,3].mean(),1), "F1", round(p[0,4],1))
diffs = np.array(diffs)
print("tổng: n", len(diffs), "ΔF% tb", round(diffs.mean(),3), "trung vị", round(float(np.median(diffs)),3),
      "K4 tốt hơn", int((diffs < -1e-6).sum()), "K5 tốt hơn", int((diffs > 1e-6).sum()), "hòa", int((abs(diffs) <= 1e-6).sum()))
# sign test p-value
from math import comb
w = int((diffs < -1e-6).sum()); l = int((diffs > 1e-6).sum()); n = w + l
p = sum(comb(n, i) for i in range(0, min(w, l) + 1)) / 2**n * 2 if n else 1
print("sign test 2 phía p =", round(min(p,1),4))
# wilcoxon
try:
    from scipy.stats import wilcoxon; print("wilcoxon p =", round(wilcoxon(diffs).pvalue, 4))
except Exception as e: print("no scipy", e)
sec5 = sum(r["sec_stage2"] for r in K5); sec4 = sum(r["sec_stage2"] for r in K4 if (r["day"], r["seed"]) in idx)
print("tổng giây giai đoạn 2: K5", round(sec5), "K4", round(sec4))
