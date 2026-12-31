from typing import Optional
import torch
import torch.nn.functional as F
from torch import nn


class CrossViewAttentionLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.cross_attn_prg = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_prg = nn.LayerNorm(hidden_dim)
        self.cross_attn_aeg = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_aeg = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm_ffn = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        bottleneck: torch.Tensor,
        prg_seq: torch.Tensor,
        aeg_seq: torch.Tensor,
    ) -> torch.Tensor:
        h = self.norm_prg(bottleneck)
        h_prg, _ = self.cross_attn_prg(query=h, key=prg_seq, value=prg_seq)
        bottleneck = bottleneck + h_prg
        h = self.norm_aeg(bottleneck)
        h_aeg, _ = self.cross_attn_aeg(query=h, key=aeg_seq, value=aeg_seq)
        bottleneck = bottleneck + h_aeg
        h = self.norm_ffn(bottleneck)
        bottleneck = bottleneck + self.ffn(h)
        return bottleneck


class CrossViewAttentionFusion(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_bottleneck: int = 4,
        num_view_tokens: int = 4,
        num_heads: int = 4,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_bottleneck = num_bottleneck
        self.num_view_tokens = num_view_tokens
        self.prg_tokens = nn.Parameter(torch.randn(num_view_tokens, hidden_dim) * 0.02)
        self.aeg_tokens = nn.Parameter(torch.randn(num_view_tokens, hidden_dim) * 0.02)
        self.bottleneck_tokens = nn.Parameter(torch.randn(num_bottleneck, hidden_dim) * 0.02)
        self.missing_aeg_tokens = nn.Parameter(torch.randn(1 + num_view_tokens, hidden_dim) * 0.02)
        self.film_scale = nn.Linear(1, hidden_dim)
        self.film_bias = nn.Linear(1, hidden_dim)
        self.layers = nn.ModuleList(
            [CrossViewAttentionLayer(hidden_dim, num_heads, dropout) for _ in range(num_layers)]
        )
        self.bottleneck_pool_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        with torch.no_grad():
            self.output_proj[0].weight.mul_(0.1)
            self.output_proj[0].bias.zero_()
        self._residual_alpha_logit = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        z_prg: torch.Tensor,
        z_aeg: Optional[torch.Tensor],
        has_aeg: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = z_prg.size(0)
        device = z_prg.device
        prg_seq = torch.cat(
            [z_prg.unsqueeze(1), self.prg_tokens.unsqueeze(0).expand(batch_size, -1, -1)],
            dim=1,
        )
        if z_aeg is None:
            z_aeg = torch.zeros(batch_size, self.hidden_dim, device=device)
        missing_mask = (has_aeg < 0.5).unsqueeze(-1).unsqueeze(-1)
        real_aeg_seq = torch.cat(
            [z_aeg.unsqueeze(1), self.aeg_tokens.unsqueeze(0).expand(batch_size, -1, -1)],
            dim=1,
        )
        missing_aeg_seq = self.missing_aeg_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        aeg_seq = torch.where(missing_mask.expand_as(real_aeg_seq), missing_aeg_seq, real_aeg_seq)
        film_input = has_aeg.unsqueeze(-1)
        gamma = 1.0 + self.film_scale(film_input)
        beta = self.film_bias(film_input)
        bottleneck = self.bottleneck_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        bottleneck = bottleneck * gamma.unsqueeze(1) + beta.unsqueeze(1)
        for layer in self.layers:
            bottleneck = layer(bottleneck, prg_seq, aeg_seq)
        pool_scores = self.bottleneck_pool_gate(bottleneck).squeeze(-1)
        pool_attn = F.softmax(pool_scores, dim=-1)
        z_bottleneck = (pool_attn.unsqueeze(-1) * bottleneck).sum(dim=1)
        residual_alpha = torch.sigmoid(self._residual_alpha_logit)
        return self.output_proj(z_bottleneck) + residual_alpha * z_prg
