"""
Encoder GATv2 dạng dense (PyTorch thuần, không cần PyTorch Geometric).

Graph được pad thành tensor:
    x          [B, N, 15]
    edge_attr  [B, N, N, 6]   edge_attr[b, i, j] = cạnh j -> i
    node_mask  [B, N] bool    True = node thật (False = padding)
Depot luôn ở index 0 của mỗi graph.

Một lớp GATv2 với edge features:
    u_{j->i} = a^T LeakyReLU(W_dst h_i + W_src h_j + W_e e_{j->i})
    alpha_{j->i} = softmax_j(u_{j->i})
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


class DenseGATv2Layer(nn.Module):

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

    def forward(self, h, edge_attr, adj):
        B, N, _ = h.shape
        H, C = self.heads, self.out_per_head

        xs = self.W_src(h).view(B, N, H, C)                  # node gửi j
        xd = self.W_dst(h).view(B, N, H, C)                  # node nhận i
        xe = self.W_edge(edge_attr).view(B, N, N, H, C)      # [b, i, j]

        m = xd[:, :, None] + xs[:, None, :] + xe              # [B, i, j, H, C]
        score = (F.leaky_relu(m, 0.2) * self.att).sum(-1)     # [B, i, j, H]
        score = score.masked_fill(~adj[..., None], float("-inf"))

        alpha = torch.softmax(score, dim=2)                   # chuẩn hóa theo j
        alpha = self.dropout(alpha)

        out = torch.einsum("bijh,bjhc->bihc", alpha, xs)
        return out.reshape(B, N, H * C) + self.bias


class RoutingGATEncoder(BaseNetwork):

    def __init__(self, node_dim=15, edge_dim=6, hidden_dim=64, num_layers=2,
                 heads=4, attention_dropout=0.1, embedding_dim=128):
        super().__init__()
        assert hidden_dim % heads == 0, "hidden_dim must be divisible by heads"
        self.embedding_dim = embedding_dim

        self.input_proj = nn.Linear(node_dim, hidden_dim)
        self.layers = nn.ModuleList([
            DenseGATv2Layer(hidden_dim, hidden_dim // heads, heads,
                            edge_dim, attention_dropout)
            for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim)
                                    for _ in range(num_layers)])
        self.readout = nn.Sequential(
            nn.Linear(3 * hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, embedding_dim))

    def forward(self, x, edge_attr, node_mask):
        # cạnh hợp lệ j -> i. Node padding chỉ tự nối với chính nó để softmax
        # không gặp hàng toàn -inf; output của chúng bị loại khi pooling.
        eye = torch.eye(x.shape[1], dtype=torch.bool, device=x.device)[None]
        adj = (node_mask[:, :, None] & node_mask[:, None, :]) | eye
        order_mask = node_mask.clone()
        order_mask[:, 0] = False                              # bỏ depot
        if not torch.all(order_mask.sum(1) >= 1):
            raise ValueError("Each graph must contain at least one order")

        h = F.relu(self.input_proj(x))
        for conv, norm in zip(self.layers, self.norms):
            h = norm(h + F.elu(conv(h, edge_attr, adj)))      # residual + LayerNorm
        h = h * node_mask[..., None]

        m = order_mask[..., None].float()
        mean_h = (h * m).sum(1) / m.sum(1)
        max_h = h.masked_fill(~order_mask[..., None], float("-inf")).max(1).values
        depot_h = h[:, 0]
        return self.readout(torch.cat([mean_h, max_h, depot_h], dim=-1))
