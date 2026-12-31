from collections.abc import Mapping
from typing import Dict, Optional
import torch
import torch.nn.functional as F
from torch import nn

from .auxiliary_ego_encoder import AuxiliaryEgoEncoder
from .cross_view_fusion import CrossViewAttentionFusion
from .graph_encoder import GraphEncoder
from .layers import GlobalAttentionPooling, ProjectionHead
from .text_encoder import TextEncoder


def _graph_field(graph, name):
    return graph.get(name) if isinstance(graph, Mapping) else getattr(graph, name, None)


class DualTowerModel(nn.Module):
    def __init__(self, config: Dict):
        super().__init__()
        graph_config = config["model"]["graph"]
        hidden_dim = graph_config["hidden_dim"]
        projection_config = config["model"]["projection"]
        self.drop_edge_rate = float(config.get("training", {}).get("drop_edge_rate", 0.0))
        self.prg_encoder = GraphEncoder(config)
        self.readout = GlobalAttentionPooling(hidden_dim)
        dual_view_config = config.get("model", {}).get("dual_view", {})
        self.use_dual_view = dual_view_config.get("enabled", True)
        if self.use_dual_view:
            self.aeg_encoder = AuxiliaryEgoEncoder(config)
            self.fusion = CrossViewAttentionFusion(
                hidden_dim,
                num_bottleneck=dual_view_config.get("num_bottleneck_tokens", 4),
                num_view_tokens=dual_view_config.get("num_view_tokens", 4),
                num_heads=dual_view_config.get("num_cross_attn_heads", 4),
                num_layers=dual_view_config.get("num_cross_attn_layers", 1),
                dropout=dual_view_config.get("fusion_dropout", 0.1),
            )
        else:
            self.aeg_encoder = None
            self.fusion = None
        self.text_encoder = TextEncoder(config)
        self.comm_value_dim = self.prg_encoder.comm_value_dim
        self.use_comm_bypass = self.comm_value_dim > 0
        self.side_features_dim = graph_config.get("side_features_dim", 44)
        graph_input_dim = (
            hidden_dim + self.comm_value_dim * int(self.use_comm_bypass) + self.side_features_dim
        )
        projection_mode = projection_config.get("mode", "mlp")
        self.graph_proj = ProjectionHead(
            graph_input_dim,
            projection_config["output_dim"],
            projection_config["dropout"],
            mode=projection_mode,
        )
        self.text_proj = ProjectionHead(
            config["model"]["text"].get("embedding_dim", 768),
            projection_config["output_dim"],
            projection_config["dropout"],
            mode=projection_mode,
        )

    def _encode_aeg(self, aeg_data, available: torch.Tensor, z_prg: torch.Tensor) -> Optional[torch.Tensor]:
        if aeg_data is None or not available.any():
            return None
        nodes = _graph_field(aeg_data, "x")
        if nodes is None or nodes.size(0) == 0:
            return None
        edges = _graph_field(aeg_data, "edge_index")
        features = _graph_field(aeg_data, "edge_attr")
        batch = _graph_field(aeg_data, "batch")
        if batch is None:
            batch = torch.zeros(nodes.size(0), device=nodes.device, dtype=torch.long)
        keep = available[batch]
        if not keep.any():
            return None
        selected = torch.nonzero(keep, as_tuple=True)[0]
        positions, membership = torch.unique(batch[selected], return_inverse=True)
        remap = torch.full_like(batch, -1)
        remap[selected] = torch.arange(selected.size(0), device=nodes.device)
        edge_ids = torch.nonzero(keep[edges[0]] & keep[edges[1]], as_tuple=True)[0]
        encoded_aeg = self.aeg_encoder(
            nodes[selected],
            remap[edges[:, edge_ids]],
            features[edge_ids] if features is not None else None,
            membership,
        )
        z_aeg = torch.zeros_like(z_prg)
        z_aeg[positions] = encoded_aeg.to(z_aeg.dtype)
        return z_aeg

    def forward(
        self,
        prg_data,
        texts: Optional[list],
        aeg_data=None,
        has_aeg: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        x = _graph_field(prg_data, "x")
        edge_index = _graph_field(prg_data, "edge_index")
        edge_attr = _graph_field(prg_data, "edge_attr")
        batch = _graph_field(prg_data, "batch")
        count = 1 if batch is None else int(batch.max().item()) + 1
        comm_value = None
        if self.use_comm_bypass:
            graph_values = _graph_field(prg_data, "community_value")
            if graph_values.ndim == 1:
                graph_values = graph_values.unsqueeze(0)
            if batch is not None:
                comm_value = graph_values[batch]
            elif self.prg_encoder.use_film:
                comm_value = _graph_field(prg_data, "node_condition")
        if self.side_features_dim:
            side_features = _graph_field(prg_data, "side_features")
            if side_features.ndim == 1:
                side_features = side_features.unsqueeze(0)
        if self.training and self.drop_edge_rate > 0 and edge_index.size(1) > 0:
            keep = torch.rand(edge_index.size(1), device=edge_index.device) > self.drop_edge_rate
            edge_index = edge_index[:, keep]
            edge_attr = {name: values[keep] for name, values in edge_attr.items()}
        node_features = self.prg_encoder(x, edge_index, edge_attr, batch, comm_value=comm_value)
        if self.prg_encoder.use_multi_scale_readout and batch is not None:
            z_prg = self.prg_encoder._multi_scale_graph_emb
        else:
            z_prg = self.readout(node_features, batch)
        if self.use_dual_view:
            if has_aeg is None:
                has_aeg = torch.ones(count, device=z_prg.device)
            else:
                has_aeg = has_aeg.float()
            z_aeg = self._encode_aeg(aeg_data, has_aeg > 0.5, z_prg)
            graph_raw = self.fusion(z_prg, z_aeg, has_aeg)
        else:
            graph_raw = z_prg
        if self.use_comm_bypass:
            graph_raw = torch.cat((graph_raw, graph_values.to(graph_raw)), dim=-1)
        if self.side_features_dim:
            graph_raw = torch.cat((graph_raw, side_features.to(graph_raw)), dim=-1)
        if texts is not None:
            text_raw = self.text_encoder(texts).to(graph_raw.device)
        graph_projection = self.graph_proj(graph_raw)
        if texts is not None:
            text_projection = self.text_proj(text_raw)
        if not torch.isfinite(graph_projection).all():
            raise FloatingPointError("Graph projection contains nonfinite values")
        graph_embedding = F.normalize(graph_projection.float(), p=2, dim=-1, eps=1e-6).to(
            graph_projection.dtype
        )
        if not torch.isfinite(graph_embedding).all():
            raise FloatingPointError("Graph embedding contains nonfinite values")
        result = {
            "z_g": graph_embedding,
            "z_g_proj": graph_projection,
            "z_g_raw": graph_raw,
            "z_prg": z_prg,
        }
        if texts is not None:
            text_embedding = F.normalize(text_projection.float(), p=2, dim=-1, eps=1e-6).to(
                text_projection.dtype
            )
            if not torch.isfinite(text_embedding).all():
                raise FloatingPointError("Text embedding contains nonfinite values")
            result.update(
                {
                    "z_t": text_embedding,
                    "z_t_proj": text_projection,
                    "z_t_raw": text_raw,
                }
            )
        return result
