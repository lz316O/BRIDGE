from typing import Dict, NotRequired, Optional, Tuple, TypedDict
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import BatchNorm1d
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import GATv2Conv, global_max_pool, global_mean_pool

from .layers import InputProjector, graph_pool_fp32
from .relation_attention import EdgeTypeSequentialRGAT


class PRGEdges(TypedDict):
    relation: torch.Tensor
    dynamics: torch.Tensor
    frequency: torch.Tensor
    infrastructure: torch.Tensor
    relation_ids: torch.Tensor
    dynamics_missing: torch.Tensor
    combined: NotRequired[torch.Tensor]


class GraphEncoder(nn.Module):
    def __init__(self, config: Dict):
        super().__init__()
        model_config = config["model"]["graph"]
        self.num_layers = model_config["num_layers"]
        self.num_heads = model_config["num_heads"]
        self.final_num_heads = model_config.get("final_num_heads", self.num_heads)
        self.hidden_dim = model_config["hidden_dim"]
        self.edge_dim = model_config["edge_dim"]
        self.dropout = model_config["dropout"]
        self.use_checkpoint = model_config.get("use_gradient_checkpointing", False)
        self.use_edge_attention = model_config.get("use_edge_attention", True)
        node_feat_dim = model_config.get("node_input_dim", 54)
        if self.edge_dim != self.hidden_dim:
            raise ValueError(
                f"Edge attention injection requires edge_dim == hidden_dim. Got {self.edge_dim} != {self.hidden_dim}"
            )
        proj_dropout = config["model"]["projection"].get("dropout", 0.1)
        self.node_projector = InputProjector(node_feat_dim, self.hidden_dim, proj_dropout).as_sequential()
        dyn_enhance_config = config.get("dynamics_enhancement", {})
        self.use_dynamics_enhancement = dyn_enhance_config.get("enabled", True)
        self.relation_dim = model_config.get("relation_dim", 5)
        self.dynamics_dim = model_config.get("dynamics_dim", 5)
        self.freq_dim = model_config.get("frequency_dim", 3)
        self.infrastructure_dim = model_config.get("infrastructure_dim", 28)
        edge_feat_dim = (
            self.relation_dim + self.dynamics_dim + self.freq_dim + self.infrastructure_dim
        )
        if self.use_dynamics_enhancement:
            self.relation_proj = InputProjector(self.relation_dim, self.hidden_dim, proj_dropout).as_sequential()
            self.dynamics_proj = InputProjector(self.dynamics_dim, self.hidden_dim, proj_dropout).as_sequential()
            self.infrastructure_proj = InputProjector(
                self.infrastructure_dim, self.hidden_dim, proj_dropout
            ).as_sequential()
            self.freq_proj = InputProjector(self.freq_dim, self.hidden_dim, proj_dropout).as_sequential()
            self.group_fusion = InputProjector(self.hidden_dim * 4, self.hidden_dim, proj_dropout).as_sequential()
            self.dynamics_missing_token = nn.Parameter(torch.randn(self.dynamics_dim) * 0.02)
            self.infrastructure_dropout_rate = float(
                dyn_enhance_config.get("infrastructure_dropout_rate", 0.0)
            )
            self.edge_projector = None
            self.dynamics_scale = nn.Parameter(torch.tensor(2.0))
        else:
            self.edge_projector = InputProjector(edge_feat_dim, self.hidden_dim, proj_dropout).as_sequential()
            self.infrastructure_dropout_rate = 0.0
        self.edge_dim = self.hidden_dim
        self.use_rgat = model_config.get("use_rgat", True)
        self.num_relations = model_config.get("num_relations", 5)
        self.convs = nn.ModuleList()
        for i in range(self.num_layers):
            is_last = i == self.num_layers - 1
            in_channels = self.hidden_dim if i == 0 else self.hidden_dim * self.num_heads
            if is_last:
                out_channels = self.hidden_dim
                heads = self.final_num_heads
                concat = False
            else:
                out_channels = self.hidden_dim
                heads = self.num_heads
                concat = True
            if self.use_rgat:
                self.convs.append(
                    EdgeTypeSequentialRGAT(
                        in_channels,
                        out_channels,
                        num_relations=self.num_relations + 1,
                        heads=heads,
                        edge_dim=self.hidden_dim if self.use_edge_attention else None,
                        concat=concat,
                        dropout=self.dropout,
                    )
                )
            else:
                self.convs.append(
                    GATv2Conv(
                        in_channels,
                        out_channels,
                        edge_dim=self.hidden_dim if self.use_edge_attention else None,
                        heads=heads,
                        concat=concat,
                        dropout=self.dropout,
                    )
                )
        self.comm_value_dim = model_config.get("community_value_dim", 4)
        explicit_film: Optional[bool] = model_config.get("use_film", None)
        if explicit_film is None:
            self.use_film = self.comm_value_dim > 0
        else:
            self.use_film = bool(explicit_film) and self.comm_value_dim > 0
        if self.use_film:
            self.film_layers = nn.ModuleList()
            for i in range(self.num_layers):
                is_last = i == self.num_layers - 1
                layer_dim = self.hidden_dim if is_last else self.hidden_dim * self.num_heads
                self.film_layers.append(
                    nn.Sequential(
                        nn.Linear(self.comm_value_dim, self.hidden_dim),
                        nn.GELU(),
                        nn.Linear(self.hidden_dim, layer_dim * 2),
                    )
                )
        self.use_virtual_node = config.get("architecture", {}).get("virtual_node", True)
        if self.use_virtual_node:
            self.virtual_node_embedding = nn.Embedding(1, self.hidden_dim)
            nn.init.zeros_(self.virtual_node_embedding.weight)
            self.vn_aggregate_mlps = nn.ModuleList()
            self.vn_broadcast_projs = nn.ModuleList()
            for i in range(self.num_layers):
                broadcast_dim = self.hidden_dim if i == 0 else self.hidden_dim * self.num_heads
                self.vn_broadcast_projs.append(nn.Linear(self.hidden_dim, broadcast_dim, bias=False))
                if i < self.num_layers - 1:
                    layer_out_dim = self.hidden_dim * self.num_heads
                    self.vn_aggregate_mlps.append(
                        nn.Sequential(
                            nn.Linear(layer_out_dim, self.hidden_dim),
                            nn.LayerNorm(self.hidden_dim),
                            nn.GELU(),
                            nn.Dropout(self.dropout),
                        )
                    )
        self.skip_projs = nn.ModuleList()
        for i in range(self.num_layers):
            is_last = i == self.num_layers - 1
            in_dim = self.hidden_dim if i == 0 else self.hidden_dim * self.num_heads
            out_dim = self.hidden_dim if is_last else self.hidden_dim * self.num_heads
            if in_dim != out_dim:
                self.skip_projs.append(nn.Linear(in_dim, out_dim, bias=False))
            else:
                self.skip_projs.append(nn.Identity())
        self.use_multi_scale_readout = config.get("architecture", {}).get("multi_scale_readout", True)
        if self.use_multi_scale_readout:
            readout_input_dim = 2 * self.hidden_dim * self.num_layers
            self.readout_proj = nn.Linear(readout_input_dim, self.hidden_dim)
            self.readout_dropout = nn.Dropout(float(model_config.get("readout_dropout", 0.0)))
            self.layer_readout_projs = nn.ModuleList()
            for i in range(self.num_layers):
                is_last = i == self.num_layers - 1
                layer_dim = self.hidden_dim if is_last else self.hidden_dim * self.num_heads
                if layer_dim != self.hidden_dim:
                    self.layer_readout_projs.append(nn.Linear(layer_dim, self.hidden_dim))
                else:
                    self.layer_readout_projs.append(nn.Identity())
        self.input_bn = BatchNorm1d(node_feat_dim)
        self.residual_proj = nn.Sequential(
            nn.Linear(node_feat_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
        )

    def _project_edge_features(self, edge_attr: PRGEdges) -> torch.Tensor:
        e_relation = edge_attr["relation"].float()
        e_dynamics = edge_attr["dynamics"].float()
        e_freq = edge_attr["frequency"].float()
        e_infrastructure = edge_attr["infrastructure"].float()
        dynamics_missing = edge_attr["dynamics_missing"]
        if dynamics_missing.any():
            missing_token = self.dynamics_missing_token.unsqueeze(0).expand(dynamics_missing.sum(), -1)
            e_dynamics = e_dynamics.clone()
            e_dynamics[dynamics_missing] = missing_token
        if self.training and self.infrastructure_dropout_rate > 0:
            keep_prob = 1.0 - self.infrastructure_dropout_rate
            infra_mask = torch.bernoulli(
                torch.full((e_infrastructure.size(0), 1), keep_prob, device=e_infrastructure.device)
            )
            e_infrastructure = e_infrastructure * infra_mask
        z_relation = self.relation_proj(e_relation)
        z_dynamics = self.dynamics_proj(e_dynamics * self.dynamics_scale)
        z_freq = self.freq_proj(e_freq)
        z_infrastructure = self.infrastructure_proj(e_infrastructure)
        z_concat = torch.cat([z_relation, z_dynamics, z_freq, z_infrastructure], dim=-1)
        return self.group_fusion(z_concat)

    def _add_self_loops_for_rgat(
        self,
        edge_index: torch.Tensor,
        edge_attr_proj: Optional[torch.Tensor],
        edge_type: torch.Tensor,
        num_nodes: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        device = edge_index.device
        non_sl = edge_index[0] != edge_index[1]
        ei_clean = edge_index[:, non_sl]
        ea_clean = edge_attr_proj[non_sl] if edge_attr_proj is not None else None
        et_clean = edge_type[non_sl]
        if ea_clean is not None and ea_clean.size(0) > 0:
            dst = ei_clean[1]
            width = ea_clean.size(1)
            mean_dtype = (
                torch.float32 if ea_clean.dtype in (torch.float16, torch.bfloat16) else ea_clean.dtype
            )
            attr_sum = torch.zeros(num_nodes, width, device=device, dtype=mean_dtype)
            attr_sum.scatter_add_(0, dst.unsqueeze(-1).expand(-1, width), ea_clean.to(mean_dtype))
            attr_count = torch.zeros(num_nodes, 1, device=device, dtype=torch.float32)
            attr_count.scatter_add_(
                0,
                dst.unsqueeze(-1),
                torch.ones(dst.size(0), 1, device=device, dtype=torch.float32),
            )
            attr_count = attr_count.clamp(min=1)
            sl_attr = (attr_sum / attr_count.to(mean_dtype)).to(ea_clean.dtype)
        else:
            width = edge_attr_proj.size(1) if edge_attr_proj is not None else self.hidden_dim
            sl_dtype = edge_attr_proj.dtype if edge_attr_proj is not None else torch.float32
            sl_attr = torch.zeros(num_nodes, width, device=device, dtype=sl_dtype)
        sl_idx = torch.arange(num_nodes, device=device)
        sl_edge_index = torch.stack([sl_idx, sl_idx])
        sl_edge_type = torch.full((num_nodes,), self.num_relations, device=device, dtype=et_clean.dtype)
        edge_index_aug = torch.cat([ei_clean, sl_edge_index], dim=1)
        edge_attr_aug = torch.cat([ea_clean, sl_attr], dim=0) if ea_clean is not None else None
        edge_type_aug = torch.cat([et_clean, sl_edge_type], dim=0)
        return edge_index_aug, edge_attr_aug, edge_type_aug

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: PRGEdges,
        batch: Optional[torch.Tensor] = None,
        comm_value: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not torch.isfinite(x).all():
            raise FloatingPointError("GraphEncoder input x contains nonfinite values")
        x = self.input_bn(x)
        x_proj = self.node_projector(x)
        if self.use_dynamics_enhancement:
            edge_attr_proj = self._project_edge_features(edge_attr)
        else:
            edge_attr_proj = self.edge_projector(edge_attr["combined"])
        if not self.use_edge_attention:
            edge_attr_proj = None
        x_residual = self.residual_proj(x)
        edge_type = edge_attr["relation_ids"] if self.use_rgat else None
        if self.use_rgat and edge_type is not None:
            gnn_ei, gnn_ea, gnn_et = self._add_self_loops_for_rgat(
                edge_index, edge_attr_proj, edge_type, x.size(0)
            )
        else:
            gnn_ei, gnn_ea, gnn_et = edge_index, edge_attr_proj, edge_type
        if self.use_virtual_node and batch is not None:
            batch_size = batch.max().item() + 1
            virtual_node_emb = self.virtual_node_embedding.weight.expand(batch_size, -1)
        else:
            virtual_node_emb = None
        h = x_proj
        layer_readouts = []
        for i, conv in enumerate(self.convs):
            is_last = i == len(self.convs) - 1
            h_prev = h
            if virtual_node_emb is not None:
                vn_broadcast = self.vn_broadcast_projs[i](virtual_node_emb)
                h = h + vn_broadcast[batch]
            if self.use_rgat:
                if self.use_checkpoint and self.training:

                    def _conv_fn_rgat(conv_module, values, indices, edge_values, edge_types):
                        return conv_module(values, indices, edge_attr=edge_values, edge_type=edge_types)

                    h = checkpoint(_conv_fn_rgat, conv, h, gnn_ei, gnn_ea, gnn_et, use_reentrant=False)
                else:
                    h = conv(h, gnn_ei, edge_attr=gnn_ea, edge_type=gnn_et)
            elif self.use_checkpoint and self.training:

                def _conv_fn(conv_module, values, indices, edge_values):
                    return conv_module(values, indices, edge_attr=edge_values)

                h = checkpoint(_conv_fn, conv, h, edge_index, edge_attr_proj, use_reentrant=False)
            else:
                h = conv(h, edge_index, edge_attr=edge_attr_proj)
            if self.use_film and comm_value is not None:
                film_params = self.film_layers[i](comm_value)
                layer_dim = h.size(-1)
                gamma = film_params[:, :layer_dim]
                beta = film_params[:, layer_dim:]
                h = (1.0 + gamma) * h + beta
            h = h + self.skip_projs[i](h_prev)
            if self.use_multi_scale_readout and batch is not None:
                h_proj = self.layer_readout_projs[i](h)
                h_mean = graph_pool_fp32(global_mean_pool, h_proj, batch)
                h_max = graph_pool_fp32(global_max_pool, h_proj, batch)
                layer_readouts.append(torch.cat([h_mean, h_max], dim=1))
            if not is_last:
                h = F.elu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
                if virtual_node_emb is not None:
                    h_for_vn = self.vn_aggregate_mlps[i](h)
                    vn_update = graph_pool_fp32(global_mean_pool, h_for_vn, batch)
                    virtual_node_emb = virtual_node_emb + vn_update
        out = h + x_residual
        if self.use_multi_scale_readout and batch is not None and layer_readouts:
            graph_emb = torch.cat(layer_readouts, dim=1)
            graph_emb = self.readout_dropout(graph_emb)
            graph_emb = self.readout_proj(graph_emb)
            self._multi_scale_graph_emb = graph_emb
        return out
