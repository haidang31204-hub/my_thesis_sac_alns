"""
Dataset cho pretrain: mỗi mẫu = (graph của S_t, action_id, feasible, delta).

Graph được dựng khi lấy mẫu (từ instance + routes đã lưu), rồi chuẩn hóa bằng
normalizer đã fit trên train. collate_graphs pad các graph khác kích thước.
"""
import numpy as np
import torch
from torch.utils.data import Dataset


class GraphRecordDataset(Dataset):

    def __init__(self, collected, split_name, builder, normalizer=None):
        self.instances = collected["instances"]
        self.states = collected["states"]
        self.records = [r for r in collected["records"] if r["split"] == split_name]
        self.builder = builder
        self.normalizer = normalizer
        self._graph_cache = {}

    def __len__(self):
        return len(self.records)

    def raw_graph(self, state_idx):
        if state_idx not in self._graph_cache:
            s = self.states[state_idx]
            data = self.instances[s["instance_id"]]
            self._graph_cache[state_idx] = self.builder.build(data, s["routes"])
        return self._graph_cache[state_idx]

    def raw_graphs(self):
        """Mọi graph (chưa chuẩn hóa) của split này, dùng để fit normalizer."""
        idx = sorted({r["state_idx"] for r in self.records})
        return [self.raw_graph(i) for i in idx]

    def __getitem__(self, i):
        r = self.records[i]
        g = self.raw_graph(r["state_idx"])
        if self.normalizer is not None:
            g = self.normalizer.transform(g)
        return {
            "x": g["x"],
            "edge_attr": g["edge_attr"],
            "n_nodes": g["n_nodes"],
            "action_id": r["action_id"],
            "feasible": r["feasible"],
            "delta": r["delta"],
        }


def collate_graphs(samples):
    """Pad về N_max: x [B,N,15], edge_attr [B,N,N,6], node_mask [B,N]."""
    B = len(samples)
    N = max(s["n_nodes"] for s in samples)
    node_dim = samples[0]["x"].shape[1]
    edge_dim = samples[0]["edge_attr"].shape[2]

    x = np.zeros((B, N, node_dim), dtype=np.float32)
    e = np.zeros((B, N, N, edge_dim), dtype=np.float32)
    mask = np.zeros((B, N), dtype=bool)
    for b, s in enumerate(samples):
        n = s["n_nodes"]
        x[b, :n] = s["x"]
        e[b, :n, :n] = s["edge_attr"]
        mask[b, :n] = True

    batch = {
        "x": torch.from_numpy(x),
        "edge_attr": torch.from_numpy(e),
        "node_mask": torch.from_numpy(mask),
    }
    if "action_id" in samples[0]:
        batch["action_id"] = torch.LongTensor([s["action_id"] for s in samples])
        batch["feasible"] = torch.FloatTensor([s["feasible"] for s in samples])
        batch["delta"] = torch.FloatTensor([s["delta"] for s in samples])
    return batch
