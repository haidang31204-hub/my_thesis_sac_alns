"""
Dataset for pretraining: each sample = ONE state S_t with every action tried on it
(graph of S_t, [action_id], [feasible], [delta_rel]). The encoder runs once per state
instead of once per record (collect tries probes_per_state actions on the same state).

Relative delta label (docs/gat_suggest.md section 2): delta_rel = (F(S_t) - F(S')) / F(S_t),
the same meaning as the DSAC reward (divided by F), so large days (F ~3,000) and normal days (F ~600)
share a scale.

Graphs are not cached: they are rebuilt when sampled (a few ms), so memory does not grow with the number of states.
collate_graphs concatenates graphs into one sparse batch (shared by sacd and FrozenGraphEncoder).
NodeBudgetSampler groups batches by total node count instead of graph count.
"""
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

EPS = 1e-9


class GraphRecordDataset(Dataset):

    def __init__(self, collected, split_name, builder, normalizer=None):
        self.instances = collected["instances"]
        self.states = collected["states"]
        by_state = defaultdict(list)
        for r in collected["records"]:
            if r["split"] == split_name:
                by_state[r["state_idx"]].append(r)
        self.state_ids = sorted(by_state)
        self.records = [by_state[s] for s in self.state_ids]
        self.builder = builder
        self.normalizer = normalizer

    def __len__(self):
        return len(self.state_ids)

    @property
    def n_records(self):
        return sum(len(r) for r in self.records)

    def flat_records(self):
        """Records with delta_rel (used for c_delta and the baseline)."""
        return [dict(r, delta_rel=self.relative(r)) for rows in self.records for r in rows]

    def relative(self, r):
        F = self.states[r["state_idx"]]["objective"]
        return r["delta"] / max(abs(F), EPS) if r["feasible"] else float("nan")

    def n_nodes(self, i):
        s = self.states[self.state_ids[i]]
        return self.instances[s["instance_id"]]["dimension"]

    def raw_graph(self, i):
        s = self.states[self.state_ids[i]]
        return self.builder.build(self.instances[s["instance_id"]], s["routes"])

    def raw_graphs(self):
        """Iterate the (unnormalised) graphs of this split one by one (to fit the normaliser)."""
        for i in range(len(self)):
            yield self.raw_graph(i)

    def __getitem__(self, i):
        g = self.raw_graph(i)
        if self.normalizer is not None:
            g = self.normalizer.transform(g)
        rows = self.records[i]
        return dict(g,
                    action_id=[r["action_id"] for r in rows],
                    feasible=[r["feasible"] for r in rows],
                    delta=[self.relative(r) for r in rows])


def collate_graphs(samples):
    """Concatenate graphs: x [ΣN, F], edge_index [2, ΣE] (offset applied), edge_attr [ΣE, D],
    batch [ΣN], depot [G]. If the samples have labels: action_id / feasible / delta [R] and
    rec_graph [R] = graph of each record."""
    xs, eis, eas, bs, depots = [], [], [], [], []
    offset = 0
    for g_id, s in enumerate(samples):
        n = s["n_nodes"]
        xs.append(s["x"])
        eis.append(s["edge_index"] + offset)
        eas.append(s["edge_attr"])
        bs.append(np.full(n, g_id, dtype=np.int64))
        depots.append(offset)
        offset += n

    batch = {
        "x": torch.from_numpy(np.concatenate(xs).astype(np.float32)),
        "edge_index": torch.from_numpy(np.concatenate(eis, axis=1).astype(np.int64)),
        "edge_attr": torch.from_numpy(np.concatenate(eas).astype(np.float32)),
        "batch": torch.from_numpy(np.concatenate(bs)),
        "depot": torch.LongTensor(depots),
    }
    if "action_id" in samples[0]:
        rec_graph = [g for g, s in enumerate(samples) for _ in s["action_id"]]
        batch["rec_graph"] = torch.LongTensor(rec_graph)
        batch["action_id"] = torch.LongTensor([a for s in samples for a in s["action_id"]])
        batch["feasible"] = torch.FloatTensor([y for s in samples for y in s["feasible"]])
        batch["delta"] = torch.FloatTensor([d for s in samples for d in s["delta"]])
    return batch


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


class NodeBudgetSampler(Sampler):
    """Batch sampler: each batch has a total node count <= max_nodes (at least 1 graph)."""

    def __init__(self, sizes, max_nodes, shuffle=True, seed=0):
        self.sizes = list(sizes)
        self.max_nodes = int(max_nodes)
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self._fixed = self._make(range(len(self.sizes)))

    def _make(self, order):
        batches, cur, total = [], [], 0
        for i in order:
            n = self.sizes[i]
            if cur and total + n > self.max_nodes:
                batches.append(cur)
                cur, total = [], 0
            cur.append(int(i))
            total += n
        if cur:
            batches.append(cur)
        return batches

    def __iter__(self):
        if not self.shuffle:
            return iter(self._fixed)
        return iter(self._make(self.rng.permutation(len(self.sizes))))

    def __len__(self):
        return len(self._fixed)          # approximate when shuffling (different order, similar number of batches)
