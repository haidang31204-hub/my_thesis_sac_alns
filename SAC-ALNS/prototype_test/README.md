# prototype_test: verification on a small instance

This folder supports the small numerical example of chapter 4. It has two goals: (1) verify the routing model
against the optimal solution of the MILP in `milp_/`, and (2) show that the ALNS baselines and the trained
controllers run through the same loop and return valid solutions on a small instance. The MILP code itself stays in
`milp_/` and is called from here.

The instance has 4 customers of 19/09/2026 split into 9 parts (15.2 m³). The minimum split size for distributor
customers is raised to 2.0 m³ (the contract uses 0.5 m³) so that the MILP can be solved. It is a model check, not a
performance benchmark.

## Contents

| Path | Content |
|---|---|
| `data/trial_19.09.2026_n9.json` | The instance (matrices, time windows, demand), without coordinates |
| `data/trial_shared_site_n9.json` | Variant that tests D28: two customers share one `point_id`; not real data |
| `make_data.py` | Rebuilds the same instance with node coordinates, which the GAT modes need, and checks that it matches the original file |
| `run_alns_baselines.py` | Roulette and RAN from the same stage-1 solution |
| `run_controllers.py` | A trained DSAC policy (standalone, frozen GAT or end-to-end) inside `twostage.solve` |
| `trace_iteration.py` | Step-by-step trace of the worked example: data, stage 1, one stage-2 iteration with a fixed action, and a sweep over all 72 actions and many seeds; repairs are checked against brute force |
| `summarize.py` | Summary table against the optimal solution |
| `results/` | MILP results, baseline runs, controller runs and the trace |

## Findings

- **MILP.** N\* = 2 (one vehicle leaves a part unserved). The optimal stage-2 solution uses 2 vehicles, no splits,
  132.48 km and no overtime: F = 132.4806. `routing.py` gives the same F for the same routes, and in 60 of 60 random
  assignments the MILP and the code agree on feasibility and objective. The shared-site variant also agrees in 60 of
  60 assignments.
- **Baselines.** Roulette and RAN, 10 seeds each, all return 2 vehicles, no splits and F = 132.76 (0.21% or 0.28 km
  above the optimum); all 20 solutions are valid.
- **Controllers.** The trained standalone, frozen-GAT and end-to-end policies (5 seeds each) also return valid solutions with
  F = 132.76.

The stage-1 solution already has F = 132.76 and stage 2 never improves it before early stopping. This instance
therefore cannot distinguish operator selectors; it only verifies the model and the integration. The policies were
trained on instances with 100–600 visits, while here each iteration removes only one or two visits and many actions
are equivalent, so the controller results say nothing about policy quality.

## Reproducing

Run every module from the `SAC-ALNS` folder. The usual order is: rebuild the instance with coordinates, run the
baselines and the MILP (`milp_.run_milp` with `--out_root` pointing into `results/milp`), run the controllers with
the checkpoints of the main experiments, and summarise. `milp_.check_milp` with `--trials 60` reproduces the
agreement check for both instance files. On Windows, set Python to UTF-8 mode when redirecting output to a log file.
