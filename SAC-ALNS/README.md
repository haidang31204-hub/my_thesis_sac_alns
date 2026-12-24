# SAC-ALNS: learned operator selection for a two-stage ALNS

This repository contains the code of a thesis on urban delivery routing (a VRP with time windows, split deliveries
and a fleet of 16 m³ trucks) on real data from Ho Chi Minh City. The solver is an Adaptive Large Neighbourhood
Search (ALNS). The research question is whether a reinforcement-learning agent can choose the ALNS operators better
than the classical adaptive roulette wheel.

The design decisions referred to as D1–D31 throughout the code are documented in `../docs/alns.md`; the learning
part is documented in `../docs/dsac.md` and `../docs/gat.md`.

## Method in brief

**Two-stage ALNS** (Ropke & Pisinger, 2006). Stage 1 minimises the number of vehicles with a request bank and is
identical for every method; its solution is computed once and cached. Stage 2 fixes the fleet at that size N\* and
minimises

    F = c_s · splits + c_d · km + c_ot · overtime minutes

Every method under comparison starts stage 2 from the same stage-1 solution and runs through the same loop
(acceptance by simulated annealing, cooling schedule, iteration budget, early stopping). The only thing that changes
between methods is the rule that picks the next operator.

**Action space.** One action is a joint choice of a destroy operator, a repair operator and a destroy degree:
6 × 3 × 4 = 72 actions. A structural mask removes actions that cannot be applied to the current solution.

**Operator selectors.**

| Selector | Description |
|---|---|
| Roulette | Adaptive roulette wheel of Ropke & Pisinger (main baseline) |
| RAN | Destroy, repair and degree drawn uniformly at random, no learning |
| DSAC, standalone | SAC-Discrete agent; the state is a 30-dimensional vector of search features (progress, temperature, cost ratios, recent outcomes, recent operator use) |
| DSAC, frozen GAT | Same agent; the state is the search features concatenated with a 128-dimensional embedding of the current solution produced by a pretrained graph attention network whose weights are frozen |
| DSAC, end-to-end GAT | Same as above, but the encoder keeps training on the critic loss (see `e2e/`) |

The standalone agent doubles as the "DSAC without GAT" ablation.

## Repository layout

Folders and files marked as data, results, logs or `docs/` are not part of the public repository, because they are
derived from company records.

| Folder / file | Content |
|---|---|
| `alns/vrp/` | Problem model and solver: data loading, schedule and validation, objective, destroy and repair operators, action registry, two-stage ALNS with the baselines |
| `sacd/` | SAC-Discrete agent, the ALNS environment (one step = one ALNS iteration), state features and masks, evaluation of a trained policy inside the baseline loop |
| `GAT/` | Data collection, graph construction and pretraining of the graph encoder (see `GAT/README.md`) |
| `e2e/` | End-to-end training of DSAC and the GAT encoder on a GPU (see `e2e/COLAB.md`) |
| `config/` | `alns_contract.yaml` (shared routing contract), `sacd.yaml` (agent), `e2e.yaml` (end-to-end overrides) |
| `train.py` | Entry point for DSAC training |
| `plot_results.py` | Standard figures for one or more result folders |
| `tests/` | Independent checks of solutions and of the fast insertion code, timing benchmarks |
| `sen_anl/` | Sensitivity of the baseline to the overtime weight |
| `milp_/`, `prototype_test/` | Exact MILP for a small instance and model verification against it |
| `Visualize/` | Interactive route maps and the figures of the thesis |
| `results/` | One folder per evaluation run on the eight real days |
| `logs/` | One folder per training run |

## Installation

The project uses one conda environment for all parts (Python 3.11, PyTorch, NumPy, pandas, PyYAML, Matplotlib,
TensorBoard; folium for maps). Create it from `environment.yml`; `requirements.txt` is the pip equivalent. The CPU
build of PyTorch is enough for everything except end-to-end training. Graph layers are implemented in plain PyTorch,
so PyTorch Geometric is not needed.

All modules are run from this folder as `python -m <package>.<module>`. Every entry point documents its options
with `--help`.

## Configuration and the routing contract

`config/alns_contract.yaml` holds everything that defines the problem and the search: the data source and the
train / validation / test split, the action registry, the objective weights and the parameters of both ALNS stages.
The agent configuration (`config/sacd.yaml`) and the GAT configuration (`GAT/config.yaml`) both point to this file,
so the baselines, the encoder and the agent always use the same instances, actions and objective. A hash of the
contract is stored with every checkpoint and every result; loaders refuse a checkpoint whose contract, registry or
objective differs from the current one. Changing the contract therefore means collecting GAT data, pretraining and
training the agent again.

## Data

The default data source is the customer library of the real deliveries (`../Data/Transcational Data`). On the first
run a pool of synthetic instances is generated from it and stored in `data/pool.json`: 300 training and 40
validation instances, while the eight real days are used only as the test set. The generator is fitted only on
five of the eight days (D31). Stage-1 solutions for the pool and the real days are cached in
`data/stage1_cache.pkl`; computing the cache before training saves time, otherwise it is filled on demand.

## Typical workflow

1. **Baselines on the real days.** `alns.vrp.twostage` runs the roulette (or random) baseline for a chosen set of
   days and seeds. `tests.check_twostage` verifies the solutions with an independent checker.
2. **Train the agent.** `train.py --mode standalone` or `--mode frozen_gat` (the latter needs a pretrained GAT
   checkpoint, see `GAT/README.md`). Validation runs every few thousand steps and keeps three checkpoints:
   `best_argmax`, `best_stochastic` and `final`. An interrupted run can be resumed from its log folder.
3. **Evaluate a trained policy.** `sacd.evaluate` loads a checkpoint and uses it as the operator selector inside the
   exact baseline loop, so its output folder has the same format as a baseline run.
4. **Compare and plot.** `plot_results.py` and `Visualize/` read any number of result folders.

## Outputs

**Evaluation runs** (`results/<date-time>_<name>/`): `summary.csv` with one row per day and seed (objective and its
parts, improvement over stage 1, validity, git commit); `routes.csv` and `stops.csv` with every route and visit;
`runs/*.json` with the convergence trace, per-operator statistics and the final routes; the full configuration and
environment used.

**Training runs** (`logs/<mode>/<run>/`): per-episode and per-evaluation CSV files (improvement over the start
solution, gap and win rate against roulette and RAN on the validation set), the reference values of the baselines
on the validation set, model checkpoints, TensorBoard logs and the configuration used.

## One environment step

```text
state s_t and mask -> the actor picks a_t = (destroy, repair, degree)
  -> destroy + repair on a copy -> validation
  -> valid: simulated-annealing acceptance | failed: keep the incumbent
  -> reward R_t = scale · [ (F(S_t) − F(S_t+1)) / F0 + β · 1(new best) − λ · 1(failed repair) ]
  -> update the best solution, cool once, build s_t+1 from the incumbent
```

One ALNS iteration is exactly one transition in the replay buffer; an episode ends after `horizon` iterations.

## Known limitations

The main limitations of the study (data, objective weights, statistical power, timing) are collected in
`../docs/limitation.md`. Two points matter when running the code: checkpoints and GAT data created with an older
contract cannot be loaded, and run times depend strongly on instance size (from about 10 ms to about 95 ms per ALNS
iteration).

## References

1. Christodoulou, P. (2019). Soft Actor-Critic for discrete action settings. arXiv:1910.07207.
2. Ropke, S., & Pisinger, D. (2006). An adaptive large neighborhood search heuristic for the pickup and delivery
   problem with time windows. *Transportation Science*, 40(4), 455–472.
3. Brody, S., Alon, U., & Yahav, E. (2022). How attentive are graph attention networks? ICLR.
4. Schaul, T., et al. (2015). Prioritized experience replay. arXiv:1511.05952. (Implemented in `sacd/memory/per.py`
   but not used in the thesis: `use_per: false`.)
