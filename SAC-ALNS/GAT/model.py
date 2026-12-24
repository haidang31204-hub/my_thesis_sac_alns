"""
GATv2 encoder on a sparse graph (plain PyTorch, no PyTorch Geometric needed).

A batch = graphs concatenated one after another (PyG style):
    x           [ΣN, NODE_DIM]
    edge_index  [2, ΣE]   (src j, dst i), indices already offset per graph
    edge_attr   [ΣE, EDGE_DIM]
    batch       [ΣN]      graph that holds each node
    depot       [G]       depot index (first node) of each graph
Memory O(ΣE · heads · C) instead of O(B · N² · heads · C) for the dense version.

One GATv2 layer with edge features:
    u_{j->i} = a^T LeakyReLU(W_dst h_i + W_src h_j + W_e e_{j->i})
    alpha_{j->i} = softmax_j(u_{j->i})        (over the edges into i)
    h'_i = sum_j alpha_{j->i} W_src h_j
"""
import torch
import torch.nn as nn
from torch.nn import functional as F


class BaseNetwork(nn.Module):
    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path, map_location="cpu"))


def segment_softmax(score, index, num_segments):
    """Softmax of score [E, H] within each index group [E] (group = receiver node)."""
    H = score.shape[1]
    idx = index[:, None].expand(-1, H)
    smax = torch.full((num_segments, H), float("-inf"), device=score.device, dtype=score.dtype)
    smax = smax.scatter_reduce(0, idx, score, reduce="amax", include_self=True)
    ex = torch.exp(score - smax[index])
    denom = torch.zeros((num_segments, H), device=score.device, dtype=score.dtype)
    denom.index_add_(0, index, ex)
    return ex / denom[index].clamp_min(1e-16)


class SparseGATv2Layer(nn.Module):

    def __init__(self, in_dim, out_per_head, heads, edge_dim, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.out_per_head = out_per_head
        self.W_src = nn.Linear(in_dim, heads * out_per_head)
        self.W_dst = nn.Linear(in_dim, heads * out_per_head)
        self.W_edge = nn.Linear(edge_dim, heads * out_per_head, bias=False)
        self.att = nn.Parameter(torch.empty(heads, out_per_head))
        self.bias = nn.Parameter(torch.zeros(heads * out_per_head))
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.att)

    def forward(self, h, edge_index, edge_attr):
        N = h.shape[0]
        H, C = self.heads, self.out_per_head
        src, dst = edge_index[0], edge_index[1]

        xs = self.W_src(h).view(N, H, C)
        xd = self.W_dst(h).view(N, H, C)
        xe = self.W_edge(edge_attr).view(-1, H, C)

        m = xs[src] + xd[dst] + xe                            # [E, H, C]
        score = (F.leaky_relu(m, 0.2) * self.att).sum(-1)     # [E, H]
        alpha = self.dropout(segment_softmax(score, dst, N))

        out = torch.zeros((N, H, C), device=h.device, dtype=h.dtype)
        out.index_add_(0, dst, alpha[..., None] * xs[src])
        return out.reshape(N, H * C) + self.bias


class RoutingGATEncoder(BaseNetwork):

    def __init__(self, node_dim=20, edge_dim=9, hidden_dim=64, num_layers=2,
                 heads=4, attention_dropout=0.1, embedding_dim=128):
        super().__init__()
        assert hidden_dim % heads == 0, "hidden_dim must be divisible by heads"
        self.embedding_dim = embedding_dim

        self.input_proj = nn.Linear(node_dim, hidden_dim)
        self.layers = nn.ModuleList([
            SparseGATv2Layer(hidden_dim, hidden_dim // heads, heads,
                             edge_dim, attention_dropout)
            for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim)
                                    for _ in range(num_layers)])
        self.readout = nn.Sequential(
            nn.Linear(3 * hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, embedding_dim))

    def forward(self, x, edge_index, edge_attr, batch, depot):
        G = depot.shape[0]
        is_order = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
        is_order[depot] = False
        n_orders = torch.zeros(G, device=x.device).index_add_(0, batch, is_order.float())
        if not torch.all(n_orders >= 1):
            raise ValueError("Each graph must contain at least one order")

        h = F.relu(self.input_proj(x))
        for conv, norm in zip(self.layers, self.norms):
            h = norm(h + F.elu(conv(h, edge_index, edge_attr)))   # residual + LayerNorm

        # readout: mean + max over customers (depot excluded) + depot embedding
        D = h.shape[1]
        ho, bo = h[is_order], batch[is_order]
        mean_h = torch.zeros((G, D), device=h.device, dtype=h.dtype).index_add_(0, bo, ho)
        mean_h = mean_h / n_orders[:, None]
        max_h = torch.full((G, D), float("-inf"), device=h.device, dtype=h.dtype)
        max_h = max_h.scatter_reduce(0, bo[:, None].expand(-1, D), ho, reduce="amax",
                                     include_self=True)
        return self.readout(torch.cat([mean_h, max_h, h[depot]], dim=-1))
