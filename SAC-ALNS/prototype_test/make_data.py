"""Rebuild the small instance WITH COORDINATES (node_coord), needed for the frozen_gat / e2e modes.
Same as milp_/make_trial_data.py (same day, same customers 9 10 11 12, same 2.0 m³ threshold), only adds the node_coord key.

Run from SAC-ALNS/:
    python -m prototype_test.make_data
Ghi prototype_test/data/trial_19.09.2026_n9_coords.json
"""
import argparse
import json
import os

import numpy as np
import yaml

from milp_.make_trial_data import load_module

ROOT = os.getcwd()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=os.path.join(ROOT, "..", "Data", "Transcational Data"))
    ap.add_argument("--contract", default=os.path.join(ROOT, "config", "alns_contract.yaml"))
    ap.add_argument("--day", default="19.09.2026")
    ap.add_argument("--customers", type=int, nargs="+", default=[9, 10, 11, 12])
    ap.add_argument("--split_min_part", type=float, default=2.0)
    ap.add_argument("--out", default=os.path.join("prototype_test", "data", "trial_19.09.2026_n9_coords.json"))
    a = ap.parse_args()

    ri = load_module("real_instances", os.path.join(ROOT, "alns", "vrp", "real_instances.py"))
    contract = yaml.safe_load(open(a.contract, encoding="utf-8"))["data"]
    lib = ri.Library(a.data_root, fit_days=contract.get("pool_fit_days"))
    raw = json.load(open(os.path.join(a.data_root, "Instances", f"instance_{a.day}.json"), encoding="utf-8"))
    chosen = [c for c in raw["customers"] if c["id"] in set(a.customers)]
    nodes = [{"point_id": c["point_id"], "demand": c["demand"], "tw": c["tw"],
              "is_retail": c["loai_khach"] == "Bán lẻ", "customer_key": c["customer_key"]} for c in chosen]
    data = lib.build(nodes, {"source": "real", "date": raw["date"], "thu": raw["thu"]})
    data["service_times"][1:] = [c["service_min"] - lib.svc_fixed for c in chosen]
    data = lib.split_cartons(data, a.split_min_part)

    out = json.load(open(os.path.join("prototype_test", "data", "trial_19.09.2026_n9.json"), encoding="utf-8"))
    # check: the rebuilt data must match the old file
    same = np.allclose(np.asarray(out["edge_weight"]), np.asarray(data["edge_weight"]), atol=1e-5) \
        and np.allclose(np.asarray(out["demand"]), np.asarray(data["demand"]), atol=1e-6)
    out["node_coord"] = np.asarray(data["node_coord"]).round(6).tolist()
    out["name"] = out["name"]                      # keep the old name so MILP / ALNS use the same instance
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"written {a.out}; same instance as before: {same}")
    if not same:
        print("WARNING: matrix / demand differ from the old file; rerun the MILP on the new file before comparing.")


if __name__ == "__main__":
    main()
