# milp_: exact MILP for small instances

A mixed-integer formulation of the same problem as the ALNS (decisions D1–D31 in `../docs/alns.md`, implemented in
`alns/vrp/routing.py`). It serves two purposes: a precise definition of the model, and a check that the ALNS code
computes feasibility and the objective correctly. Real instances (83–637 nodes) are far too large for a MILP, so the
ALNS remains the solver used for all results.

The formulation is solved with PuLP and its bundled CBC solver (PuLP 2.9; the 4.x versions changed the API and have
not been tried). PuLP is included in `environment.yml` and `requirements.txt`.

## How it works

The MILP follows the two stages of the ALNS. Stage 1 finds the smallest fleet N\* for which every customer can be
served; stage 2 fixes the fleet at N\* and minimises F with the weights of `config/alns_contract.yaml`. The solution
is decoded into routes and checked with the code's own validator and objective.

`check_milp` goes the other way: it generates random assignments, evaluates them both with the MILP constraints and
with `routing.py`, and reports whether feasibility and F agree.

## Files

| File | Role |
|---|---|
| `milp_model.py` | Model construction for stage 1 or 2, decoding, solving |
| `make_trial_data.py` | Selects a few customers of a real day, applies the contract (split parts, sites, 720-min routes) and writes a self-contained JSON instance |
| `trial_19.09.2026_n9.json` | Test instance: 4 customers of 19/09 split into 9 parts, 15.2 m³ |
| `run_milp.py` | Solves both stages, verifies the result and writes an output folder |
| `check_milp.py` | Two-way agreement check between the MILP and the code |

Each run writes `summary.json` (vehicles, splits, km, overtime, N\*, solver status), `stage1.csv` (bank size by
fleet size), `routes.csv` (every stop with arrival, start and waiting time) and a log.

## Notes

- The status `feasible (time limit)` means CBC stopped at the time limit without proving optimality. The time limit
  applies to each CBC call separately.
- Solving time grows very quickly with the number of parts. The trial instance raises the minimum split size from
  0.5 to 2.0 m³ to keep it small, so its results verify the model but are not thesis results.
