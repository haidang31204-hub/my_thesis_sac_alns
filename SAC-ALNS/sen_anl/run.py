"""
Run the roulette baseline (same two-stage procedure, same code `alns.vrp.twostage.run_days`) on the 8 real days
with a c_ot different from the contract. Everything else is unchanged (c_s, c_d, γ, data, operators, SA, budget).

c_ot appears in F1 (stage 1), F (stage 2) and the repair insertion cost (D21), so stage 1 is recomputed
for each c_ot, with its own cache `sen_anl/stage1_cot<c>.pkl` (the contract's `data/stage1_cache.pkl` is NOT touched).
Output: `sen_anl/results/<date-time>_cot<c>/` in the same format as `results/` (summary.csv with N, splits, km, overtime…).
c_ot = 0.5 (the current contract) does not need a run: use the official baseline (`docs/alns.md` section 3.9).

Run (from the SAC-ALNS folder):
    python -m sen_anl.run --c_ot 0.1 --seeds 5
    python -m sen_anl.run --c_ot 1.0 --seeds 5
    # only some days / fill in missing seeds:  --days 21.09.2026 23.09.2026   --seed_start 3 --seeds 2
"""
import argparse
import copy
import os
import re

from alns.vrp.contract import load_config
from alns.vrp import outputs
from alns.vrp.twostage import load_real_days, run_days

HERE = os.path.dirname(os.path.abspath(__file__))


def with_overtime_weight(cfg, c_ot):
    """Copy of cfg with objective.overtime = c_ot and the `_ot<value>_` part of objective.id changed accordingly,
    so contract_id, the stage-1 cache key and every result file record the c_ot actually used."""
    cfg = copy.deepcopy(cfg)
    obj = cfg["objective"]
    obj["overtime"] = float(c_ot)
    new_id, n = re.subn(r"_ot[0-9.]+_", f"_ot{float(c_ot):g}_", obj["id"])
    if n != 1:
        raise ValueError(f"no _ot..._ part found in objective.id = {obj['id']}")
    obj["id"] = new_id
    return cfg


def main():
    ap = argparse.ArgumentParser(description="Roulette baseline with a c_ot different from the contract (sensitivity)")
    ap.add_argument("--c_ot", type=float, nargs="+", required=True, help="vd 0.1 1.0")
    ap.add_argument("--config", default=os.path.join("config", "alns_contract.yaml"))
    ap.add_argument("--data", default=os.path.join("..", "Data", "Transcational Data"))
    ap.add_argument("--days", nargs="*", default=None, help="e.g. 21.09.2026; default: all 8 days")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--iters", type=int, default=None, help="stage-2 iterations (contract default: 25,000)")
    ap.add_argument("--log_every", type=int, default=1000)
    ap.add_argument("--out_root", default=os.path.join(HERE, "results"))
    a = ap.parse_args()

    base = load_config(a.config)
    for c_ot in a.c_ot:
        if float(c_ot) == float(base["objective"]["overtime"]):
            print(f"[skip] c_ot = {c_ot:g} is the contract value: use the official baseline (docs/alns.md 3.9)")
            continue
        cfg = with_overtime_weight(base, c_ot)
        cfg["search"]["log_every"] = a.log_every
        if a.iters is not None:
            cfg["search"]["stage2"]["iterations"] = a.iters
        real, orig_days = load_real_days(cfg, a.data, a.days)
        out_dir = outputs.default_out_dir(f"cot{c_ot:g}", root=a.out_root)
        files = outputs.OutputFiles(out_dir, "roulette", cfg)
        stage1 = os.path.join(HERE, f"stage1_cot{c_ot:g}.pkl")
        print(f"### c_ot = {c_ot:g}: objective.id = {cfg['objective']['id']} -> {out_dir}", flush=True)
        run_days(cfg, real, orig_days, files, "roulette", a.seeds, a.seed_start, stage1)
        print(f"Written to {out_dir}")


if __name__ == "__main__":
    main()
