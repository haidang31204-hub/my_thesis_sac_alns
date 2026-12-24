"""Shared helpers for prototype_test (run from the SAC-ALNS/ folder)."""
import os
import sys

import numpy as np
import yaml

ROOT = os.getcwd()
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from milp_.run_milp import State, load_data, load_routing  # noqa: E402


def load_trial(path):
    """Read a small JSON instance; add node_coord (if present) for GAT."""
    import json
    data = load_data(path)
    raw = json.load(open(path, encoding="utf-8"))
    if "node_coord" in raw:
        data["node_coord"] = np.asarray(raw["node_coord"], dtype=float)
    data["customer_key"] = list(raw["customer_key"])
    return data


def load_contract(path=os.path.join("config", "alns_contract.yaml")):
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    return {k: cfg[k] for k in ("data", "actions", "objective", "search")}


def final_check(data, contract, routes, n_star):
    """validate_complete and objective_parts of routing.py on the final solution."""
    routing = load_routing()
    ok, why = routing.validate_complete(data, State(routes), max_vehicles=n_star)
    parts = routing.objective_parts(data, routes, contract["objective"])
    return ok, why, parts
