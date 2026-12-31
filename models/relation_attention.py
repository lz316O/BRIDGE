import torch
from torch import nn
import torch.nn.functional as F

class EdgeTypeSequentialRGAT(nn.Module):

    def __init__(self, in_channels, out_channels, num_relations=5, heads=4, edge_dim=None, concat=True, dropout=0.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_relations = num_relations
        self.heads = heads
        self.concat = concat
        self.dropout_rate = dropout
        self.edge_dim = edge_dim
        self.lin_l = nn.Linear(in_channels, out_channels * heads, bias=True)
        self.lin_r = nn.Linear(in_channels, out_channels * heads, bias=True)
        if edge_dim is not None:
            self.lin_edge = nn.Linear(edge_dim, out_channels * heads, bias=False)
        else:
            self.lin_edge = None
        self.att_per_type = nn.ParameterList([nn.Parameter(torch.empty(1, heads, out_channels)) for _ in range(num_relations)])
        for att in self.att_per_type:
            nn.init.xavier_uniform_(att.view(1, -1))
        if concat:
            self.bias = nn.Parameter(torch.zeros(heads * out_channels))
        else:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        self.negative_slope = 0.2

    def forward(self, x, edge_index, edge_attr=None, edge_type=None):
        N = x.size(0)
        H = self.heads
        C = self.out_channels
        E = edge_index.size(1)
        src_all, dst_all = (edge_index[0], edge_index[1])
        x_l = self.lin_l(x).view(N, H, C)
        x_r = self.lin_r(x).view(N, H, C)
        attn_input = x_l[src_all] + x_r[dst_all]
        if self.lin_edge is not None and edge_attr is not None:
            ea_proj = self.lin_edge(edge_attr).view(E, H, C)
            attn_input = attn_input + ea_proj
        attn_input = F.leaky_relu(attn_input, negative_slope=self.negative_slope)
        raw_scores = torch.zeros(E, H, device=x.device, dtype=torch.float32)
        for rel in range(self.num_relations):
            mask = edge_type == rel if edge_type is not None else torch.ones(E, dtype=torch.bool, device=x.device)
            if not mask.any():
                continue
            raw_scores[mask] = (attn_input[mask].float() * self.att_per_type[rel]).sum(dim=-1)
            if edge_type is None:
                break
        score_max = torch.full((N, H), float('-inf'), device=x.device, dtype=torch.float32)
        score_max.scatter_reduce_(0, dst_all.unsqueeze(-1).expand_as(raw_scores), raw_scores, reduce='amax', include_self=True)
        alpha = (raw_scores - score_max[dst_all]).exp()
        attn_sum = torch.zeros(N, H, device=x.device, dtype=torch.float32)
        attn_sum.scatter_add_(0, dst_all.unsqueeze(-1).expand_as(alpha), alpha)
        alpha_norm = alpha / (attn_sum[dst_all] + 1e-08)
        if self.training and self.dropout_rate > 0:
            alpha_norm = F.dropout(alpha_norm, p=self.dropout_rate, training=True)
        val_src = x_l[src_all]
        accumulation_dtype = torch.float32 if val_src.dtype in (torch.float16, torch.bfloat16) else val_src.dtype
        out = torch.zeros(N, H, C, device=x.device, dtype=accumulation_dtype)
        msg = val_src * alpha_norm.unsqueeze(-1).to(val_src.dtype)
        out.scatter_add_(0, dst_all.unsqueeze(-1).unsqueeze(-1).expand_as(msg), msg.to(accumulation_dtype))
        if self.concat:
            out = out.view(N, H * C)
        else:
            out = out.mean(dim=1)
        out = out + self.bias
        return out
