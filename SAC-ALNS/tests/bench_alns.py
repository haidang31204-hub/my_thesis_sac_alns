"""
Time one ALNS iteration (destroy + repair + validate) and one AlnsEnv step on the real days.

Run from the SAC-ALNS folder:
    python -m tests.bench_alns --data "../Data/Transcational Data"
"""
import argparse
import time

import numpy as np

from alns.vrp.real_instances import Library
from alns.vrp.instances import prepare
from alns.vrp.initial import clarke_wright_tw
from alns.vrp.actions import ActionRegistry, OperatorBridge
from alns.vrp.contract import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../Data/Transcational Data")
    ap.add_argument("--config", default="config/sacd.yaml")
    ap.add_argument("--rounds", type=int, default=90)
    a = ap.parse_args()
    cfg = load_config(a.config)
    reg = ActionRegistry.from_config(cfg["actions"])
    cap = cfg["actions"].get("max_remove")
    lib = Library(a.data)
    real = {k: prepare(lib, v, cfg["data"]) for k, v in lib.load_real_days().items()}
    rng = np.random.default_rng(0)
    cases = [("real_17.09.2026", real["real_17.09.2026"]),
             ("sinh 'vua'", prepare(lib, lib.sample(rng, "vua"), cfg["data"])),
             ("real_21.09.2026", real["real_21.09.2026"]),
             ("real_23.09.2026", real["real_23.09.2026"])]
    print(f"max_remove = {cap}")
    for name, d in cases:
        s = clarke_wright_tw(d)
        b = OperatorBridge(d, reg, 1, None, cap, cfg["objective"])
        rr = np.random.default_rng(1)
        per = np.zeros(reg.num_actions)
        cnt = np.zeros(reg.num_actions)
        t0 = time.time()
        for i in range(a.rounds):
            act = i % reg.num_actions
            t = time.time()
            b.try_action(s, act, rr)
            per[act] += time.time() - t
            cnt[act] += 1
        avg = (time.time() - t0) / a.rounds
        print(f"{name:18s} n={d['dimension'] - 1:4d}  mean {avg * 1000:7.1f} ms/iter  "
              f"slowest {np.max(per / np.maximum(cnt, 1)) * 1000:7.1f} ms")

    from sacd.env import AlnsEnv
    for iid in ("real_17.09.2026", "real_23.09.2026"):
        env = AlnsEnv(real, [iid], dict(cfg["env"], stage1_cache=None), cfg["actions"],
                      cfg["objective"], seed=0, search_cfg=cfg["search"],
                      data_cfg=cfg["data"])
        t = time.time()
        obs, mask = env.reset()
        tr = time.time() - t
        t = time.time()
        for _ in range(100):
            act = np.random.choice(np.flatnonzero(mask))
            obs, r, te, tu, info = env.step(act)
            mask = info["mask"]
        print(f"AlnsEnv {iid}: reset {tr:.2f} s, step {(time.time() - t) * 10:.1f} ms")


if __name__ == "__main__":
    main()
