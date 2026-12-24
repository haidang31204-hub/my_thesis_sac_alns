"""
FeatureNormalizer: standardises the continuous channels, fitted ONLY on the train-split graphs.

fit takes an iterable of graphs and accumulates sums / sums of squares (float64), so not every
graph has to be in memory at once.
Sau khi transform:
  - depot: continuous channels reset to 0 (keeps is_depot = 1)
  - self-loop: 2 continuous channels reset to 0
  - boolean channels are unchanged
"""
import hashlib
import json

import numpy as np

from .schema import NODE_DIM, EDGE_DIM, NODE_CONTINUOUS, EDGE_CONTINUOUS

EPS = 1e-6
SELF_LOOP = 5        # EDGE_FEATURES "is_self_loop"


class _Moments:
    def __init__(self, dim):
        self.n = 0
        self.s = np.zeros(dim, dtype=np.float64)
        self.ss = np.zeros(dim, dtype=np.float64)

    def add(self, rows):
        rows = rows.astype(np.float64)
        self.n += len(rows)
        self.s += rows.sum(0)
        self.ss += (rows ** 2).sum(0)

    def mean_std(self):
        mean = self.s / max(self.n, 1)
        var = np.maximum(self.ss / max(self.n, 1) - mean ** 2, 0.0)
        return mean, np.sqrt(var)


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
        nodes, edges = _Moments(NODE_DIM), _Moments(EDGE_DIM)
        for g in train_graphs:
            nodes.add(g["x"][1:])                                     # skip the depot
            edges.add(g["edge_attr"][g["edge_attr"][:, SELF_LOOP] == 0])  # skip self-loops
        if nodes.n == 0 or edges.n == 0:
            raise ValueError("Normalizer needs at least one training graph")
        n_mean, n_std = nodes.mean_std()
        e_mean, e_std = edges.mean_std()
        for c in NODE_CONTINUOUS:
            self.node_mean[c] = n_mean[c]
            self.node_std[c] = max(n_std[c], EPS)
        for c in EDGE_CONTINUOUS:
            self.edge_mean[c] = e_mean[c]
            self.edge_std[c] = max(e_std[c], EPS)
        self.fitted = True
        return self

    def transform(self, g):
        """Return a new graph; statistics are not updated."""
        assert self.fitted, "Normalizer must be fitted (or loaded) before transform"
        if not self.standardize:
            return g
        x = g["x"].copy()
        e = g["edge_attr"].copy()
        x[:, NODE_CONTINUOUS] = (x[:, NODE_CONTINUOUS] - self.node_mean[NODE_CONTINUOUS]) \
            / self.node_std[NODE_CONTINUOUS]
        x[0, NODE_CONTINUOUS] = 0.0
        e[:, EDGE_CONTINUOUS] = (e[:, EDGE_CONTINUOUS] - self.edge_mean[EDGE_CONTINUOUS]) \
            / self.edge_std[EDGE_CONTINUOUS]
        loop = e[:, SELF_LOOP] > 0
        e[np.ix_(loop, EDGE_CONTINUOUS)] = 0.0
        return dict(g, x=x, edge_attr=e)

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
