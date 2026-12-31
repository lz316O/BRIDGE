from typing import Dict, Optional
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import GATv2Conv

from .layers import InputProjector


class AuxiliaryEgoEncoder(nn.Module):
    def __init__(self, config: Dict):
        super().__init__()
        model_config = config["model"]["graph"]
        self.hidden_dim = model_config["hidden_dim"]
        self.dropout = model_config["dropout"]
        dual_view_config = config.get("model", {}).get("dual_view", {})
        self.use_checkpoint = dual_view_config.get("aeg_gradient_checkpointing", False)
        aeg_edge_dim = model_config.get("aeg_edge_dim", 38)
        proj_dropout = config["model"]["projection"].get("dropout", 0.1)
        node_feat_dim = model_config.get("node_input_dim", 54)
        self.node_projector = InputProjector(node_feat_dim, self.hidden_dim, proj_dropout).as_sequential()
        self.edge_projector = InputProjector(aeg_edge_dim, self.hidden_dim, proj_dropout).as_sequential()
        self.num_layers = 2
        num_heads = 4
        self.convs = nn.ModuleList()
        for i in range(self.num_layers):
            is_last = i == self.num_layers - 1
            in_ch = self.hidden_dim if i == 0 else self.hidden_dim * num_heads
            if is_last:
                self.convs.append(
                    GATv2Conv(
                        in_ch,
                        self.hidden_dim,
                        heads=1,
                        edge_dim=self.hidden_dim,
                        concat=False,
                        dropout=self.dropout,
                    )
                )
            else:
                self.convs.append(
                    GATv2Conv(
                        in_ch,
                        self.hidden_dim,
                        heads=num_heads,
                        edge_dim=self.hidden_dim,
                        concat=True,
                        dropout=self.dropout,
                    )
                )
        self.residual_proj = nn.Sequential(
            nn.Linear(node_feat_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
        )
        self.gate_nn = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_proj = self.node_projector(x)
        edge_attr_proj = self.edge_projector(edge_attr)
        x_residual = self.residual_proj(x)
        h = x_proj
        for i, conv in enumerate(self.convs):
            is_last = i == len(self.convs) - 1
            if self.use_checkpoint and self.training and torch.is_grad_enabled():

                def _conv_fn(conv_module, values, indices, edge_values):
                    return conv_module(values, indices, edge_attr=edge_values)

                h = checkpoint(
                    _conv_fn,
                    conv,
                    h,
                    edge_index,
                    edge_attr_proj,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
            else:
                h = conv(h, edge_index, edge_attr=edge_attr_proj)
            if not is_last:
                h = F.elu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
        out = h + x_residual
        return self._attention_pool(out, batch)

    def _attention_pool(self, x: torch.Tensor, batch: Optional[torch.Tensor]) -> torch.Tensor:
        gate_scores = self.gate_nn(x).squeeze(-1).to(x.dtype)
        if batch is None:
            attn = F.softmax(gate_scores, dim=0)
            return (attn.unsqueeze(-1) * x).sum(dim=0, keepdim=True)
        batch_size = batch.max().item() + 1
        max_scores = torch.full((batch_size,), float("-inf"), dtype=x.dtype, device=x.device)
        max_scores = max_scores.scatter_reduce(0, batch, gate_scores, reduce="amax", include_self=False)
        max_scores = torch.where(max_scores == float("-inf"), torch.zeros_like(max_scores), max_scores)
        exp_scores = torch.exp(gate_scores - max_scores[batch])
        sum_exp = torch.zeros(batch_size, dtype=x.dtype, device=x.device)
        sum_exp.scatter_add_(0, batch, exp_scores)
        attn = exp_scores / (sum_exp[batch] + 1e-9)
        weighted = attn.unsqueeze(-1) * x
        result = torch.zeros(batch_size, self.hidden_dim, dtype=x.dtype, device=x.device)
        result.scatter_add_(0, batch.unsqueeze(-1).expand_as(weighted), weighted)
        return result
