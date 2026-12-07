"""
FeatureNormalizer: standardize các kênh liên tục, fit CHỈ trên graph của train split.

Sau khi transform:
  - depot: 14 kênh liên tục đưa lại về 0 (giữ is_depot = 1)
  - self-loop: 2 kênh liên tục đưa lại về 0
  - kênh boolean không bị đổi
"""
import hashlib
import json

import numpy as np

from .schema import NODE_DIM, EDGE_DIM, NODE_CONTINUOUS, EDGE_CONTINUOUS

EPS = 1e-6


class FeatureNormalizer:

    def __init__(self, standardize=True):
        self.standardize = standardize
        self.node_mean = np.zeros(NODE_DIM, dtype=np.float32)
        self.node_std = np.ones(NODE_DIM, dtype=np.float32)
        self.edge_mean = np.zeros(EDGE_DIM, dtype=np.float32)
        self.edge_std = np.ones(EDGE_DIM, dtype=np.float32)
        self.fitted = not standardize

    def fit(self, train_graphs):
        if not self.standardize:
            self.fitted = True
            return self
        node_rows, edge_rows = [], []
        for g in train_graphs:
            node_rows.append(g["x"][1:])                     # bỏ depot
            N = g["n_nodes"]
            not_self = ~np.eye(N, dtype=bool)
            edge_rows.append(g["edge_attr"][not_self])       # bỏ self-loop
        nodes = np.concatenate(node_rows, axis=0)
        edges = np.concatenate(edge_rows, axis=0)
        for c in NODE_CONTINUOUS:
            self.node_mean[c] = nodes[:, c].mean()
            self.node_std[c] = max(nodes[:, c].std(), EPS)
        for c in EDGE_CONTINUOUS:
            self.edge_mean[c] = edges[:, c].mean()
            self.edge_std[c] = max(edges[:, c].std(), EPS)
        self.fitted = True
        return self

    def transform(self, g):
        """Trả graph mới; không cập nhật thống kê."""
        assert self.fitted, "Normalizer must be fitted (or loaded) before transform"
        if not self.standardize:
            return g
        x = g["x"].copy()
        e = g["edge_attr"].copy()
        x[:, NODE_CONTINUOUS] = (x[:, NODE_CONTINUOUS] - self.node_mean[NODE_CONTINUOUS]) \
            / self.node_std[NODE_CONTINUOUS]
        x[0, NODE_CONTINUOUS] = 0.0
        e[:, :, EDGE_CONTINUOUS] = (e[:, :, EDGE_CONTINUOUS] - self.edge_mean[EDGE_CONTINUOUS]) \
            / self.edge_std[EDGE_CONTINUOUS]
        eye = np.eye(g["n_nodes"], dtype=bool)
        for c in EDGE_CONTINUOUS:
            e[eye, c] = 0.0
        return {"x": x, "edge_attr": e, "n_nodes": g["n_nodes"]}

    def to_dict(self):
        return {
            "standardize": self.standardize,
            "node_mean": self.node_mean.tolist(),
            "node_std": self.node_std.tolist(),
            "edge_mean": self.edge_mean.tolist(),
            "edge_std": self.edge_std.tolist(),
        }

    @classmethod
    def from_dict(cls, d):
        norm = cls(d["standardize"])
        norm.node_mean = np.asarray(d["node_mean"], dtype=np.float32)
        norm.node_std = np.asarray(d["node_std"], dtype=np.float32)
        norm.edge_mean = np.asarray(d["edge_mean"], dtype=np.float32)
        norm.edge_std = np.asarray(d["edge_std"], dtype=np.float32)
        norm.fitted = True
        return norm

    def normalizer_id(self):
        text = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:16]
