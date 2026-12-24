"""
Gate A (docs/gat.md section 3 step 1, SAC-ALNS/report.md 7.11; fixed on 15/12/2026).

Question: does z carry information about the solution beyond what is known without looking at the solution?
Reference = lookup table of the mean relative delta of feasible TRAIN records by (scenario, action, depth);
missing groups fall back to (action, depth) -> (action) -> a constant. The GAT prediction head also gets the action id, so
beating the constant says nothing about z; only beating this lookup table can be attributed to z.

Rule: bootstrap over states on val (resample states with replacement, keeping all records of a state);
the 95% confidence interval of (lookup MAE - GAT MAE) must lie entirely above 0. Blocking gate: if it fails, do not
train frozen_gat.
"""
from collections import defaultdict

import numpy as np

BACKOFF = (("scenario", "action_id", "depth"), ("action_id", "depth"), ("action_id",), ())


def lookup_table(train_rows, keys=BACKOFF):
    """Lookup table of the mean delta_rel of feasible train records for each fallback level."""
    tables = []
    for key in keys:
        groups = defaultdict(list)
        for r in train_rows:
            if r["feasible"] == 1:
                groups[tuple(r[k] for k in key)].append(r["delta_rel"])
        tables.append((key, {g: float(np.mean(v)) for g, v in groups.items()}))
    return tables


def lookup_predict(tables, rows):
    """Prediction for each record from the most detailed group present in train; returns (pred, number of records that fell back)."""
    pred, backed_off = [], 0
    for r in rows:
        for level, (key, table) in enumerate(tables):
            g = tuple(r[k] for k in key)
            if g in table:
                pred.append(table[g])
                backed_off += level > 0
                break
    return np.array(pred, dtype=np.float64), backed_off


def bootstrap_gap(err_ref, err_gat, state_ids, n_boot=2000, seed=0, level=0.95):
    """Bootstrap over states: confidence interval of MAE(ref) - MAE(gat)."""
    states, inv = np.unique(np.asarray(state_ids), return_inverse=True)
    S = len(states)
    sum_ref = np.bincount(inv, weights=err_ref, minlength=S)
    sum_gat = np.bincount(inv, weights=err_gat, minlength=S)
    cnt = np.bincount(inv, minlength=S).astype(np.float64)
    rng = np.random.default_rng(seed)
    gaps = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, S, S), minlength=S)
        n = (w * cnt).sum()
        gaps[b] = ((w * sum_ref).sum() - (w * sum_gat).sum()) / n
    alpha = (1 - level) / 2
    return float(np.quantile(gaps, alpha)), float(np.quantile(gaps, 1 - alpha))


def gate_a(train_rows, val_rows, gat_pred, n_boot=2000, seed=0):
    """train_rows / val_rows: records with delta_rel, scenario, depth, state_idx. gat_pred: GAT-predicted delta_rel
    for each FEASIBLE record of val_rows, in order."""
    val_ok = [r for r in val_rows if r["feasible"] == 1]
    if len(val_ok) != len(gat_pred):
        raise ValueError(f"gat_pred has {len(gat_pred)} rows, expected {len(val_ok)} feasible val records")
    y = np.array([r["delta_rel"] for r in val_ok], dtype=np.float64)
    tables = lookup_table(train_rows)
    ref_pred, backed_off = lookup_predict(tables, val_ok)
    err_ref, err_gat = np.abs(y - ref_pred), np.abs(y - np.asarray(gat_pred, dtype=np.float64))
    lo, hi = bootstrap_gap(err_ref, err_gat, [r["state_idx"] for r in val_ok], n_boot, seed)

    mean_d = np.mean([r["delta_rel"] for r in train_rows if r["feasible"] == 1])
    by_depth = {}
    for d in sorted({r["depth"] for r in val_ok}):
        m = np.array([r["depth"] == d for r in val_ok])
        by_depth[str(d)] = {"n": int(m.sum()), "gat_mae": float(err_gat[m].mean()),
                            "table_mae": float(err_ref[m].mean())}
    gap = float(err_ref.mean() - err_gat.mean())
    return {
        "rule": "bootstrap by val state, 95% CI of (table MAE - GAT MAE) > 0; blocking gate",
        "reference": "mean delta_rel of feasible train records by scenario x action x depth "
                     "(back-off: action x depth -> action -> constant)",
        "n_val_feasible": int(len(y)),
        "n_val_states": int(len({r["state_idx"] for r in val_ok})),
        "n_backed_off": int(backed_off),
        "gat_mae": float(err_gat.mean()),
        "table_mae": float(err_ref.mean()),
        "constant_mae": float(np.abs(y - mean_d).mean()),
        "gap": gap,
        "gap_pct_of_table": gap / float(err_ref.mean()) * 100,
        "ci95": [lo, hi],
        "n_boot": n_boot,
        "passed": bool(lo > 0),
        "by_depth": by_depth,
    }
