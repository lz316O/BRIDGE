from typing import Optional
import torch
import torch.nn.functional as F
from torch import nn


def graph_pool_fp32(pool, features: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    if features.dtype in (torch.float16, torch.bfloat16):
        return pool(features.float(), batch).to(features.dtype)
    return pool(features, batch)


class InputProjector(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(F.gelu(self.norm(self.linear(x))))

    def as_sequential(self) -> nn.Sequential:
        return nn.Sequential(self.linear, self.norm, nn.GELU(), self.dropout)


class ProjectionHead(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int, dropout: float = 0.1, mode: str = "mlp"):
        super().__init__()
        self.mode = mode
        if mode == "linear":
            self.mlp = nn.Sequential(nn.Linear(hidden_dim, output_dim))
        elif mode == "shallow":
            self.mlp = nn.Sequential(nn.Linear(hidden_dim, output_dim), nn.LayerNorm(output_dim))
        else:
            self.mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class GlobalAttentionPooling(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gate_nn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, batch: Optional[torch.Tensor] = None) -> torch.Tensor:
        gate_scores = self.gate_nn(x)
        if batch is None:
            attention_weights = F.softmax(gate_scores, dim=0)
            return (attention_weights * x).sum(dim=0, keepdim=True)
        batch_size = batch.max().item() + 1
        gate_scores_squeezed = gate_scores.squeeze(-1)
        max_scores = torch.full((batch_size,), float("-inf"), dtype=x.dtype, device=x.device)
        max_scores = max_scores.scatter_reduce(
            0, batch, gate_scores_squeezed.to(x.dtype), reduce="amax", include_self=False
        )
        max_scores = torch.where(
            max_scores == float("-inf"),
            torch.zeros_like(max_scores),
            max_scores,
        )
        exp_scores = torch.exp(gate_scores_squeezed - max_scores[batch])
        sum_exp = torch.zeros(batch_size, dtype=x.dtype, device=x.device)
        sum_exp.scatter_add_(0, batch, exp_scores.to(x.dtype))
        attention_weights = exp_scores / (sum_exp[batch] + 1e-9)
        weighted_x = attention_weights.unsqueeze(-1) * x
        pooled = torch.zeros(batch_size, self.hidden_dim, dtype=x.dtype, device=x.device)
        pooled.scatter_add_(0, batch.unsqueeze(-1).expand_as(weighted_x), weighted_x)
        return pooled
