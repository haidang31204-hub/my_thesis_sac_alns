"""
Solution store (GraphStore) and StateBuilder for e2e.

A replay-buffer state = [phi (30) || ref] with ref = index of the solution in the GraphStore (an integer stored
as float32, exact up to 2^24). Graphs are not stored in the buffer (~250 KB each): during learning the graph is rebuilt
from (instance, routes) with the GraphBuilder + normaliser of the GAT checkpoint, with an LRU cache limited in MB.
"""
import copy
import pickle
from collections import OrderedDict

import numpy as np

from sacd.state import StateBuilder

MAX_REF = 2 ** 24


def _pack(routes):
    lens = np.fromiter((len(r) for r in routes), dtype=np.int32, count=len(routes))
    flat = np.fromiter((c for r in routes for c in r), dtype=np.int32, count=int(lens.sum()))
    return flat, lens


def _unpack(flat, lens):
    out, i = [], 0
    for n in lens:
        out.append([int(c) for c in flat[i:i + n]])
        i += n
    return out


class GraphStore:
    """ref -> (instance_id, routes). Graphs are rebuilt on demand and cached by size."""

    def __init__(self, instances, builder, normalizer, cache_mb=1024):
        self.instances = instances
        self._iid_of = {id(d): iid for iid, d in instances.items()}
        self.builder = builder
        self.normalizer = normalizer
        self.iids, self.flat, self.lens = [], [], []
        self._last_key = None
        self._last_ref = None
        self.cache_bytes = int(cache_mb) * 2 ** 20
        self._cache = OrderedDict()
        self._cached = 0
        self.hits = self.misses = 0

    def __len__(self):
        return len(self.iids)

    def add(self, data, routes):
        iid = self._iid_of[id(data)]
        key = (iid, tuple(tuple(r) for r in routes))
        if key == self._last_key:              # rejected / failed iteration: the incumbent is unchanged
            return self._last_ref
        ref = len(self.iids)
        if ref >= MAX_REF:
            raise OverflowError("GraphStore full (ref must stay exact in float32)")
        flat, lens = _pack(routes)
        self.iids.append(iid)
        self.flat.append(flat)
        self.lens.append(lens)
        self._last_key, self._last_ref = key, ref
        return ref

    def routes(self, ref):
        return _unpack(self.flat[ref], self.lens[ref])

    def graph(self, ref):
        g = self._cache.get(ref)
        if g is not None:
            self._cache.move_to_end(ref)
            self.hits += 1
            return g
        self.misses += 1
        data = self.instances[self.iids[ref]]
        g = self.normalizer.transform(self.builder.build(data, self.routes(ref)))
        g = dict(g, edge_index=np.ascontiguousarray(g["edge_index"], dtype=np.int64),
                 x=np.asarray(g["x"], dtype=np.float32), edge_attr=np.asarray(g["edge_attr"], dtype=np.float32))
        size = g["x"].nbytes + g["edge_index"].nbytes + g["edge_attr"].nbytes
        if self.cache_bytes > 0:
            self._cache[ref] = g
            self._cached += size
            while self._cached > self.cache_bytes and self._cache:
                _, old = self._cache.popitem(last=False)
                self._cached -= old["x"].nbytes + old["edge_index"].nbytes + old["edge_attr"].nbytes
        return g

    # ---------------------------------------------------------- save / load (resume)
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"iids": self.iids, "flat": self.flat, "lens": self.lens}, f,
                        protocol=pickle.HIGHEST_PROTOCOL)

    def load(self, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        unknown = set(d["iids"]) - set(self.instances)
        if unknown:
            raise ValueError(f"GraphStore refers to instances not in the pool: {sorted(unknown)[:3]}")
        self.iids, self.flat, self.lens = d["iids"], d["flat"], d["lens"]
        self._last_key = self._last_ref = None
        self._cache.clear()
        self._cached = 0


class GraphRefBuilder(StateBuilder):
    """obs = [phi || ref]; all envs share one GraphStore (global ref)."""

    def __init__(self, registry, store):
        super().__init__(registry)
        self.store = store

    @property
    def mode(self):
        return "e2e_gat"

    @property
    def obs_dim(self):
        return self.phi_dim + 1

    def fork(self):
        return copy.copy(self)

    def build(self, data, state, schedule, phi):
        ref = self.store.add(data, state.routes)
        return np.concatenate([phi, np.array([ref], dtype=np.float32)]).astype(np.float32)
