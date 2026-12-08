import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add, scatter_mean
from torch_geometric.utils import to_dense_batch
import numpy as np


class ChebyKANLayer(nn.Module):
    def __init__(self, in_dim, out_dim, degree=4):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.degree = degree
        self.cheby_coeffs = nn.Parameter(torch.empty(out_dim, in_dim, degree + 1))
        nn.init.normal_(self.cheby_coeffs, mean=0.0, std=1 / (in_dim * (degree + 1)))
        self.base_weight = nn.Parameter(torch.empty(out_dim, in_dim))
        nn.init.kaiming_uniform_(self.base_weight, a=np.sqrt(5))
        
    def forward(self, x):
        base_out = F.linear(F.silu(x), self.base_weight)
        x_norm = torch.tanh(x)
        T = [torch.ones_like(x_norm), x_norm]
        for i in range(2, self.degree + 1):
            T.append(2 * x_norm * T[i-1] - T[i-2])
        T = torch.stack(T, dim=-1)
        kan_out = torch.einsum('bid,oid->bo', T, self.cheby_coeffs)
        return base_out + kan_out

class GraphSelfAttention(nn.Module):
    """
    Self-attention layer for processing graph batches.
    Uses to_dense_batch to group nodes belonging to the same batch and computes self-attention among the nodes.
    """
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim)
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x, batch):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            
        dense_x, mask = to_dense_batch(x, batch)
        key_padding_mask = ~mask
        
        attn_out, _ = self.attn(dense_x, dense_x, dense_x, key_padding_mask=key_padding_mask)
        x_attn = self.norm1(dense_x + attn_out)
        x_ffn = self.norm2(x_attn + self.mlp(x_attn))
        
        return x_ffn[mask]

# ====================== PhysicsEGNN ======================
class PhysicsEGNNLayer(nn.Module):
    def __init__(self, dim, edge_dim=48, dropout=0.12):
        super().__init__()
        self.edge_mlp = nn.Sequential(nn.Linear(dim*2 + 1 + edge_dim, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Linear(dim, dim))
        self.node_mlp = nn.Sequential(nn.Linear(dim*2, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, dim))
        self.coord_mlp = nn.Sequential(nn.Linear(dim, dim//2), nn.SiLU(), nn.Linear(dim//2, 1, bias=False))
        self.res_scale = nn.Parameter(torch.tensor(0.05))
        
    def forward(self, h, pos, edge_index, edge_attr):
        if self.training and edge_index.size(1) > 0:
            mask = torch.rand(edge_index.size(1), device=edge_index.device) > 0.12
            edge_index = edge_index[:, mask]
            if edge_attr is not None:
                edge_attr = edge_attr[mask]
        if edge_index.size(1) == 0:
            return h, pos
        row, col = edge_index
        dist_sq = torch.sum((pos[row] - pos[col]) ** 2, dim=-1, keepdim=True)
        edge_in = torch.cat([h[row], h[col], dist_sq, edge_attr if edge_attr is not None else torch.zeros((edge_index.size(1), 0), device=h.device)], dim=-1)
        edge_feat = self.edge_mlp(edge_in)
        radial_weight = torch.tanh(self.coord_mlp(edge_feat)) * 0.022
        pos = pos + scatter_add((pos[row] - pos[col]) * radial_weight, row, dim=0, dim_size=pos.size(0))
        msg = scatter_add(edge_feat, row, dim=0, dim_size=h.size(0))
        h = h + self.res_scale * self.node_mlp(torch.cat([h, msg], dim=-1))
        return h, pos

class PhysicsEGNN(nn.Module):
    def __init__(self, in_dim=1152, hidden_dim=820, num_layers=3, edge_dim=48, dropout=0.12):
        super().__init__()
        self.node_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.layers = nn.ModuleList([PhysicsEGNNLayer(hidden_dim, edge_dim, dropout) for _ in range(num_layers)])
        self.final_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.channel_attn = GraphSelfAttention(hidden_dim)

    def forward(self, x_graph, edge_index, pos=None, edge_attr=None, batch=None):
        h = self.node_proj(x_graph)
        if pos is None:
            pos = torch.zeros((h.size(0), 3), device=h.device)
        for layer in self.layers:
            h, pos = layer(h, pos, edge_index, edge_attr)
        h = self.final_proj(h)
        h = self.channel_attn(h, batch)
        return h

# ====================== SequenceMotifExtractor ======================
class SequenceMotifExtractor(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.compress = nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU())
        ch = out_dim // 5
        self.motif_3 = nn.Conv1d(out_dim, ch, kernel_size=3, padding=1)
        self.motif_5 = nn.Conv1d(out_dim, ch, kernel_size=5, padding=2)
        self.motif_7 = nn.Conv1d(out_dim, ch, kernel_size=7, padding=3)
        self.motif_9 = nn.Conv1d(out_dim, ch, kernel_size=9, padding=4)
        self.motif_11 = nn.Conv1d(out_dim, out_dim - 4*ch, kernel_size=11, padding=5)
        self.proj = nn.Sequential(nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU())
        self.dropout = nn.Dropout(0.14)
        self.channel_attn = GraphSelfAttention(out_dim)

    def forward(self, x, batch):
        x_comp = self.compress(x)
        dense_x, mask = to_dense_batch(x_comp, batch)
        dense_x = dense_x.permute(0, 2, 1)
        m3 = F.gelu(self.motif_3(dense_x))
        m5 = F.gelu(self.motif_5(dense_x))
        m7 = F.gelu(self.motif_7(dense_x))
        m9 = F.gelu(self.motif_9(dense_x))
        m11 = F.gelu(self.motif_11(dense_x))
        motifs = torch.cat([m3, m5, m7, m9, m11], dim=1)
        mask_expanded = mask.unsqueeze(1).expand_as(motifs)
        motifs = motifs.masked_fill(~mask_expanded, 0.0)
        strongest_motif = motifs.max(dim=-1)[0]
        motifs = motifs.permute(0, 2, 1)
        motifs = self.proj(motifs)
        N = x.size(0)
        node_features = torch.zeros((N, self.proj[0].out_features), device=x.device, dtype=x.dtype)
        ptr = 0
        for i in range(mask.size(0)):
            l = mask[i].sum().item()
            if l > 0:
                node_features[ptr:ptr + l] = motifs[i, :l]
                ptr += l
        global_feat = torch.zeros_like(node_features)
        ptr = 0
        for i in range(mask.size(0)):
            l = mask[i].sum().item()
            if l > 0:
                global_feat[ptr:ptr + l] = strongest_motif[i]
                ptr += l
        node_features = node_features + 0.70 * global_feat
        node_features = self.dropout(node_features)
        node_features = self.channel_attn(node_features, batch)
        return node_features

# ====================== PharmacophoreHyperGNN ======================
class PharmacophoreHyperGNN(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.25):
        super().__init__()
        self.node_proj = nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU())
        self.edge_trans = nn.Sequential(nn.Linear(out_dim, out_dim), nn.GELU())
        self.node_update = nn.Sequential(nn.Linear(out_dim * 2, out_dim), nn.LayerNorm(out_dim), nn.GELU(), nn.Dropout(dropout))
        self.channel_attn = GraphSelfAttention(out_dim)

    def forward(self, x_hyper, hyperedge_index, batch):
        if x_hyper is None or hyperedge_index is None or hyperedge_index.size(1) == 0:
            return torch.zeros((batch.size(0), self.node_proj[0].out_features), device=batch.device)
        h = self.node_proj(x_hyper)
        n_idx, e_idx = hyperedge_index
        num_edges = int(e_idx.max().item()) + 1
        edge_feat = scatter_mean(h[n_idx], e_idx, dim=0, dim_size=num_edges)
        edge_feat = self.edge_trans(edge_feat)
        node_msg = scatter_mean(edge_feat[e_idx], n_idx, dim=0, dim_size=h.size(0))
        h = self.node_update(torch.cat([h, node_msg], dim=-1))
        h = self.channel_attn(h, batch)
        return h

# ====================== ModalityAttentionGate ======================
class ModalityAttentionGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim * 3, dim), nn.SiLU(), nn.Linear(dim, 3), nn.Softmax(dim=-1))
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.residual = nn.Parameter(torch.tensor(0.62))
        
    def forward(self, s, g, h):
        concat = torch.cat([s, g, h], dim=-1)
        weights = self.gate(concat)
        fused = s * weights[:, 0:1] + g * weights[:, 1:2] + h * weights[:, 2:3]
        fused = self.proj(fused)
        mean_mod = (s + g + h) / 3.0
        fused = fused + self.residual * mean_mod
        return fused

class ModalityAttentionGate2(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.SiLU(), nn.Linear(dim, 2), nn.Softmax(dim=-1))
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.residual = nn.Parameter(torch.tensor(0.62))
        
    def forward(self, s, g):
        concat = torch.cat([s, g], dim=-1)
        weights = self.gate(concat)
        fused = s * weights[:, 0:1] + g * weights[:, 1:2]
        fused = self.proj(fused)
        mean_mod = (s + g) / 2.0
        fused = fused + self.residual * mean_mod
        return fused

# ======================  Node Importance Scores ======================
class NodeImportanceScorer(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.LayerNorm(dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, 1)
        )
        nn.init.constant_(self.scorer[-1].bias, 0.0)
        nn.init.xavier_normal_(self.scorer[-1].weight, gain=0.1)

    def forward(self, x):
        return self.scorer(x).squeeze(-1)

# ====================== module ======================
class MBFGNK(nn.Module):
    def __init__(self, esm_dim=2560, prott5_dim=1024, hyper_dim=553, graph_dim=1152, hidden_dim=820):
        super().__init__()
        self.motif_scanner = SequenceMotifExtractor(esm_dim + prott5_dim, hidden_dim)
        self.pharmacophore = PharmacophoreHyperGNN(hyper_dim, hidden_dim)
        self.spatial_graph = PhysicsEGNN(in_dim=graph_dim, hidden_dim=hidden_dim, num_layers=3)
        self.modality_gate = ModalityAttentionGate(hidden_dim)
        self.node_importance = NodeImportanceScorer(hidden_dim)
        self.classifier = nn.Sequential(
            ChebyKANLayer(hidden_dim, 128, degree=4),
            nn.LayerNorm(128),
            nn.Dropout(0.30),
            ChebyKANLayer(128, 1, degree=3)
        )
        self.residual = nn.Linear(hidden_dim, 1)

    def forward(self, data, return_importance=False):
        seq_features = torch.cat([data.x_esm, data.x_prott5], dim=-1)
        motif_node = self.motif_scanner(seq_features, data.batch)
        
        x_hyper = getattr(data, 'x_hyper', None)
        hyperedge_index = getattr(data, 'hyperedge_index', None)
        physico_node = self.pharmacophore(x_hyper, hyperedge_index, data.batch)
        
        edge_index = getattr(data, 'edge_index', None)
        pos = getattr(data, 'pos', None)
        edge_attr = getattr(data, 'edge_attr', None)
        struct_node = self.spatial_graph(data.x_graph, edge_index, pos, edge_attr, data.batch)
        
        fused_node = self.modality_gate(motif_node, struct_node, physico_node)
        
        node_importance_raw = self.node_importance(fused_node)
        gate = torch.sigmoid(node_importance_raw)
        fused_node_gated = fused_node * gate.unsqueeze(-1)
        
        fused = scatter_mean(fused_node_gated, data.batch, dim=0)
        logits = self.classifier(fused).squeeze(-1) + self.residual(fused).squeeze(-1) * 0.08

        if return_importance:
            return logits, node_importance_raw
        return logits

