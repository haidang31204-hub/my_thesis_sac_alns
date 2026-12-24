# sen_anl: sensitivity to the overtime weight c_ot

**Question.** The weight c_ot = 0.5 (one minute of overtime costs as much as 0.5 km) is a modelling assumption
without a source in the literature; Ropke & Pisinger treat route duration as a hard constraint. Does the baseline
solution change when c_ot takes the values 0.1, 0.5 and 1.0? (`../docs/alns.md` section 3.3.)

**Method.** The script runs exactly the two-stage roulette baseline used for the main results and changes only
`objective.overtime` and the objective identifier, so the `contract_id` in every output file records the weight
that was used. Because c_ot enters the stage-1 objective, the stage-2 objective and the insertion cost of the repair
operators, stage 1 is recomputed for each weight and cached in this folder; the main stage-1 cache is not touched.
The c_ot = 0.5 case reuses the official baseline runs.

**Outputs.** Each run writes the usual result folder. `summary.csv` already contains the fleet size, splits, km,
overtime, the number of routes longer than 480 minutes and the longest route, and `runs/*.json` stores the
routes, so any further indicator can be computed afterwards without rerunning.

## Usage

`sen_anl.run --c_ot <value> --seeds <n>` runs the baseline for one weight; runs for different weights are
independent and can run in parallel. A full run of all eight days takes roughly two hours per seed plus the
recomputed stage 1. An interrupted run can be completed with `--days`, `--seed_start` and `--seeds`, which creates a
new folder that the comparison step merges.

`sen_anl.compare --runs <folders>` takes the baseline folders and the sensitivity folders and writes
`sensitivity.csv`: for every day and weight, the fleet size, splits, km, overtime, routes over 480 minutes, the
longest route, F under its own weight, and F re-evaluated at c_ot = 0.5 so that all weights are on the same scale
(mean ± sd over seeds).

## Reading the results

With c_ot = 0.5 overtime is zero on six of the eight days; only 21/09 and 23/09 have overtime, for structural
reasons (long retail routes with many 15-minute stops and the fleet fixed at N\*). The points to check are whether
N\* changes, whether a low weight creates overtime on other days by trading overtime for km, and the size of the
km–overtime trade-off on the two long days. If the changes are small, the comparison of methods does not depend on
the choice of c_ot.
