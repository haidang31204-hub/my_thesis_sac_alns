"""
Load the train / val pool for e2e without the real transaction files of each day (Data/.../Instances).

alns.vrp.real_instances.Library always fits the generator (demand, scenarios) from customers_<day>.csv when it is
created; that is only needed to GENERATE a pool, not to LOAD one (from_spec only uses the matrices in Library/).
PoolOnlyLibrary skips the fitting, so the training machine (Colab) only needs Library/ + pool.json + stage1_cache.pkl.
The result is identical to load_or_create_instances on train / val (checked, e2e/COLAB.md).

    python -m e2e.data --out_dir <bundle folder>/SAC-ALNS/data
        # writes pool.json + stage1_cache.pkl with only train_* / val_* (the 8 real days test_* are left out)
"""
import argparse
import json
import os
import pickle

from alns.vrp.instances import prepare
from alns.vrp.real_instances import Library, split_by_prefix


class PoolOnlyLibrary(Library):
    def _fit_demand(self):
        self.day_counts, self.demand_hist = {}, {}

    def _fit_scenarios(self):
        return None

    def sample(self, *a, **k):
        raise RuntimeError("PoolOnlyLibrary cannot generate instances (no demand fit); use Library")


def load_trainval(data_cfg):
    """(instances, split, source) with only the train_* / val_* entries of pool.json."""
    lib = PoolOnlyLibrary(data_cfg["library_root"], fit_days=data_cfg.get("pool_fit_days"))
    raw = json.load(open(data_cfg["pool"], encoding="utf-8"))
    if raw.get("fit_days") != lib.fit_days:
        raise ValueError(f"{data_cfg['pool']}: fit_days {raw.get('fit_days')} != contract {lib.fit_days}")
    specs = {k: v for k, v in raw["instances"].items() if k.startswith(("train_", "val_"))}
    instances = {k: prepare(lib, lib.from_spec(sp), data_cfg) for k, sp in specs.items()}
    split = split_by_prefix(list(instances))
    return instances, split, os.path.abspath(data_cfg["pool"])


TRAINVAL = ("train_", "val_")


def write_trainval(pool_src, stage1_src, out_dir):
    """A copy of pool.json + stage1_cache.pkl with only train_* / val_*, to take to the training machine."""
    os.makedirs(out_dir, exist_ok=True)
    raw = json.load(open(pool_src, encoding="utf-8"))
    raw["instances"] = {k: v for k, v in raw["instances"].items() if k.startswith(TRAINVAL)}
    with open(os.path.join(out_dir, "pool.json"), "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False)
    with open(stage1_src, "rb") as f:
        cache = pickle.load(f)
    for part in ("routes", "info"):
        cache[part] = {k: v for k, v in cache[part].items() if k.startswith(TRAINVAL)}
    with open(os.path.join(out_dir, "stage1_cache.pkl"), "wb") as f:
        pickle.dump(cache, f)
    return len(raw["instances"]), len(cache["routes"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pool", default=os.path.join("data", "pool.json"))
    p.add_argument("--stage1", default=os.path.join("data", "stage1_cache.pkl"))
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    n, m = write_trainval(a.pool, a.stage1, a.out_dir)
    print(f"Written {a.out_dir}: pool {n} instances, stage-1 cache {m} instances (train_* + val_*, 8 real days left out)")
