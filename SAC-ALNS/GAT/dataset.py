"""
Dataset cho pretrain: mỗi mẫu = MỘT state S_t kèm mọi action đã thử trên nó
(graph của S_t, [action_id], [feasible], [delta_rel]). Encoder chạy một lần cho mỗi state
thay vì một lần cho mỗi record (collect thử probes_per_state action trên cùng một state).

Nhãn delta tương đối (docs/gat_suggest.md mục 2): delta_rel = (F(S_t) - F(S')) / F(S_t),
cùng nghĩa với reward DSAC (chia theo F), nên ngày lớn (F ~3.000) và ngày thường (F ~600)
cùng thang.

Graph không được cache: dựng lại khi lấy mẫu (vài ms), nên bộ nhớ không tăng theo số state.
collate_graphs nối các graph thành một batch thưa (sacd và FrozenGraphEncoder dùng chung).
NodeBudgetSampler gom batch theo tổng số node thay vì số graph.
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
        """Record kèm delta_rel (dùng cho c_delta và baseline)."""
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
        """Duyệt graph (chưa chuẩn hóa) của split này, từng cái một (fit normalizer)."""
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
    """Nối graph: x [ΣN, F], edge_index [2, ΣE] (đã cộng offset), edge_attr [ΣE, D],
    batch [ΣN], depot [G]. Nếu mẫu có nhãn: action_id / feasible / delta [R] và
    rec_graph [R] = graph của từng record."""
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
    """Batch sampler: mỗi batch có tổng số node <= max_nodes (ít nhất 1 graph)."""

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
        return len(self._fixed)          # xấp xỉ khi shuffle (thứ tự khác, số batch gần bằng)
