# GAT: graph encoder of the ALNS solution

This package learns a fixed-size embedding `z` (128 dimensions) of a complete routing solution. The embedding is
added to the state of the DSAC agent in the `frozen_gat` mode. The package covers three steps: collecting training
data from ALNS trajectories, pretraining the encoder on auxiliary tasks, and serving the frozen encoder to `sacd/`.
Design and results: `../docs/gat.md`.

It uses the project's conda environment (see the main README). The GATv2 layers run on sparse graphs (edge lists
with a softmax over incoming edges) and are written in plain PyTorch.

## Pipeline

**1. Data collection (`GAT.collect`).** The behaviour policy is the stage-2 roulette baseline, run with the same
loop, acceptance and cooling as the real baseline (only early stopping is off). At several depths of the trajectory
(by default 0, 100, 1,000, 5,000 and 15,000 iterations) a few incumbents are recorded, and on each of them a small
number of actions is tried on a copy with a separate random generator. Each record stores the solution, the action,
whether the repair succeeded and the relative change of the objective. Only the training and validation pools are
used; the eight real days are never seen.

Collection is incremental: every finished instance is written to its own part file together with a signature of
the settings and a snapshot of the trajectory after the last depth. Rerunning the same command only processes
missing instances, and adding a deeper depth continues from the snapshot instead of starting from iteration 0.
`--per_scenario k` draws a stratified sample of training instances per scenario for a smaller pilot; `--limit`
is meant for quick smoke tests only. Computing the stage-1 cache beforehand saves about 40 s per instance.

**2. Pretraining (`GAT.pretrain`).** The encoder is trained together with two auxiliary heads that receive `z` and
an action: a feasibility logit and the relative objective change. The checkpoint with the lowest validation loss is
kept. After training, the mean and standard deviation of `z` over the training states are stored so that the
agent receives a standardised embedding.

**3. Gate A (`GAT.gate`).** Before the encoder is used by the agent, its prediction error is compared with a lookup
table (scenario × action × depth). The encoder passes when the bootstrap 95% confidence interval of the improvement
lies above zero. The result is written to `pretraining_metrics.json`.

## Graph and model

Each visit is a node with 20 features; edges carry 9 features. Edges connect every node to its 16 nearest
neighbours (by distance), to the depot, to other parts of the same customer, to other customers of the same site,
and along the routes in both directions. Continuous channels are standardised with statistics fitted on the
training set only.

The encoder has two sparse GATv2 layers with four heads, residual connections and LayerNorm, followed by a readout
that combines mean and max pooling with the depot node. Memory grows with the number of edges, not with the square
of the number of nodes.

## Files

| File | Role |
|---|---|
| `config.yaml` | Settings of collection, graph, normaliser, encoder, heads and pretraining; problem settings come from the shared contract |
| `schema.py` | Order of node and edge features, graph schema identifier |
| `graph_builder.py` | Builds the sparse graph of a complete solution |
| `normalization.py` | Feature standardisation fitted on training graphs |
| `model.py` | The encoder |
| `heads.py` | Auxiliary heads and the pretraining loss |
| `collect.py`, `dataset.py`, `pretrain.py`, `gate.py` | Data collection, dataset and batching, pretraining, gate A |
| `checkpoint.py` | Saving and loading checkpoints with consistency checks; `FrozenGraphEncoder` for the agent |
| `routing.py`, `operators.py`, `instances.py` | Thin re-exports of `alns/vrp/` kept for older imports |

## Using the frozen encoder

`load_frozen_encoder` returns an encoder that checks the schema, normaliser, action registry, objective and
contract identifier of the checkpoint against the caller's configuration and refuses a mismatch. `embed(data,
solution)` returns the standardised `z` as a NumPy vector without gradients. The encoder caches the embedding of
the last solution: a rejected or failed iteration leaves the incumbent unchanged and does not call the network
again. `assert_encoder_excluded` verifies that no optimiser of the agent holds encoder parameters, and the
encoder's `artifact_id` is stored with the agent's checkpoints so that a replay buffer is never mixed across
encoders.

## Limitations

- Feasibility labels carry little information because most probed actions succeed; the delta label is the main
  learning signal.
- The states come from roulette trajectories, not from the agent's own trajectories, so the embedding is learned on
  a different state distribution from the one it is used on.
- A low auxiliary loss shows only that the auxiliary tasks are learned; it says nothing about whether the agent
  will choose better operators. That question is answered by the DSAC experiments in `../docs/gat.md`.
