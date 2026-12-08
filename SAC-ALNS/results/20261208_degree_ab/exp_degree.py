"""Thực nghiệm degree (docs/improve.md): roulette baseline, giai đoạn 2 từ CÙNG nghiệm giai đoạn 1.
Ghi mỗi run: F, km, splits, OT, thời gian, và theo từng degree: số lần dùng, kết quả, tổng giảm F_best,
thời gian trung bình một vòng."""
import copy, json, os, sys, time
import multiprocessing as mp
import numpy as np

ROOT = sys.argv[1]
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from alns.vrp.contract import load_config
from alns.vrp.real_instances import Library
from alns.vrp.instances import prepare
from alns.vrp import twostage
from alns.vrp.actions import ActionRegistry


class Probe:
    """Bọc Roulette, đo thêm theo degree (không đổi hành vi: cùng rng, cùng lựa chọn)."""
    def __init__(self, inner, nk):
        self.inner = inner
        self.dF = np.zeros(nk); self.sec = np.zeros(nk); self.n = np.zeros(nk)
        self.first_best = None

    def pick(self, rng, view):
        self.t = time.perf_counter(); self.Fb = view["F_best"]; self.it = view["it"]
        d, r, k = self.inner.pick(rng, view); self.k = k
        return d, r, k

    def update(self, d, r, outcome, info):
        k = self.k
        self.sec[k] += time.perf_counter() - self.t; self.n[k] += 1
        if info["improved_best"]:
            self.dF[k] += self.Fb - info["F_best"]
        self.inner.update(d, r, outcome, info)


def job(args):
    iid, label, degrees, seed, iters = args
    cfg = load_config("config/alns_contract.yaml")
    cache = twostage.load_stage1_cache(CACHE, cfg)          # cache của registry gốc (0.1–0.5)
    data = DAYS[iid]
    start, sinfo = twostage.stage1_start(data, cfg, 0, cache=cache, instance_id=iid)
    cfg = copy.deepcopy(cfg)
    cfg["actions"]["degrees"] = degrees
    cfg["search"]["stage2"]["iterations"] = iters
    reg = ActionRegistry.from_config(cfg["actions"])
    probe = Probe(twostage.Roulette(reg, cfg["search"]["roulette"]), len(degrees))
    t0 = time.time()
    best, info, details = twostage.solve(data, cfg, seed, start=start, start_info=sinfo, selector=probe)
    return {"day": iid, "config": label, "degrees": degrees, "seed": seed, "iters": iters,
            "F": info["F"], "F_stage1": info["F_stage1"], "km": info["km"], "splits": info["splits"],
            "overtime": info["overtime"], "N": info["N"], "iters_stage2": info["iters_stage2"],
            "stop": info["stop_reason_stage2"], "sec_stage2": round(time.time() - t0, 2),
            "deg_ops": details["stage2"]["operators"]["degree"],
            "deg_dF": dict(zip(map(str, degrees), probe.dF.round(3).tolist())),
            "deg_ms": dict(zip(map(str, degrees), (1000 * probe.sec / np.maximum(probe.n, 1)).round(2).tolist()))}


def init(cache, days):
    global CACHE, DAYS
    CACHE, DAYS = cache, days


if __name__ == "__main__":
    cache, out, iters, seeds, workers = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    days_sel = sys.argv[7].split(",") if len(sys.argv) > 7 else None
    cfg = load_config("config/alns_contract.yaml")
    lib = Library("../Data/Transcational Data")
    days = {k: prepare(lib, v, cfg["data"]) for k, v in lib.load_real_days().items()
            if days_sel is None or k[5:] in days_sel}
    done = set()
    if os.path.exists(out):
        for line in open(out):
            j = json.loads(line); done.add((j["day"], j["config"], j["seed"]))
    configs = [("K5_0.1-0.5", [0.1, 0.2, 0.3, 0.4, 0.5]), ("K4_0.1-0.4", [0.1, 0.2, 0.3, 0.4])]
    # ngày lớn trước để cân tải giữa các tiến trình
    order = sorted(days, key=lambda k: -days[k]["dimension"])
    jobs = [(iid, lab, deg, s, iters) for iid in order for s in range(seeds) for lab, deg in configs
            if (iid, lab, s) not in done]
    print(len(jobs), "jobs", flush=True)
    with mp.Pool(workers, initializer=init, initargs=(cache, days)) as pool:
        for res in pool.imap_unordered(job, jobs):
            with open(out, "a") as f:
                f.write(json.dumps(res) + "\n")
            print(res["day"], res["config"], res["seed"], res["F"], res["sec_stage2"], flush=True)
