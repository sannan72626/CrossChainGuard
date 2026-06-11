"""
Relational Graph Convolutional Network (RGCN).
2-layer, handles multiple edge types (ast_child, control_flow, data_flow).
Node input: learned AST node-type embedding (64-dim) + 3 structural attrs = 67-dim.
Output: 128-dim graph embedding (mean pool over node representations).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import RGCNConv, global_mean_pool


class RGCNEncoder(nn.Module):
    """
    Takes HeteroData (node type indices + attrs + multi-relational edges)
    and returns a 128-dim graph-level embedding.

    Architecture:
      node_type_embed  [N] int  → Embedding(num_types, 64) → [N, 64]
      node_attr        [N, 3]   → concat → [N, 67]
      RGCN layer 1     [N, 67]  → [N, hidden_dim]
      ReLU + Dropout
      RGCN layer 2     [N, hidden_dim] → [N, out_dim]
      global_mean_pool → [B, out_dim]
    """

    def __init__(
        self,
        num_node_types: int,
        num_edge_types: int,
        node_embed_dim: int = 64,
        hidden_dim: int = 128,
        out_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.node_embed = nn.Embedding(num_node_types, node_embed_dim)
        in_dim = node_embed_dim + 3  # +3 structural attrs

        self.convs = nn.ModuleList()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        for i in range(num_layers):
            self.convs.append(
                RGCNConv(dims[i], dims[i + 1], num_relations=num_edge_types)
            )

        self.norms = nn.ModuleList(
            [nn.LayerNorm(dims[i + 1]) for i in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        self.out_dim = out_dim
        self._num_edge_types = num_edge_types

    def forward(self, data: HeteroData, batch: torch.Tensor | None = None) -> torch.Tensor:
        """
        data: HeteroData from graph.builder
        batch: LongTensor [N] mapping each node to its graph index.
               If None, all nodes assumed to belong to graph 0.
        Returns: FloatTensor [B, out_dim]
        """
        device = next(self.node_embed.parameters()).device
        x = data["node"].x.to(device)      # [N] long — type indices
        attr = data["node"].attr.to(device) # [N, 3] float — structural

        x = self.node_embed(x)        # [N, 64]
        x = torch.cat([x, attr], dim=-1)  # [N, 67]

        # Build flat edge_index and edge_type for RGCN
        edge_index, edge_type = self._collect_edges(data, x.device)

        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_type)
            x = self.norms[i](x)
            x = torch.relu(x)
            x = self.dropout(x)

        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=device)
        else:
            batch = batch.to(device)

        return global_mean_pool(x, batch)  # [B, out_dim]

    def _collect_edges(
        self, data: HeteroData, device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Flatten all relational edge_indexes into a single edge_index + edge_type.
        """
        from src.graph.schema import EDGE_TYPE_TO_IDX

        all_ei: list[torch.Tensor] = []
        all_et: list[torch.Tensor] = []

        for rel, rel_idx in EDGE_TYPE_TO_IDX.items():
            key = ("node", rel, "node")
            if key in data.edge_types:
                ei = data[key].edge_index.to(device)  # [2, E]
                if ei.size(1) > 0:
                    all_ei.append(ei)
                    all_et.append(
                        torch.full((ei.size(1),), rel_idx, dtype=torch.long, device=device)
                    )

        if not all_ei:
            return (
                torch.zeros((2, 0), dtype=torch.long, device=device),
                torch.zeros((0,), dtype=torch.long, device=device),
            )

        edge_index = torch.cat(all_ei, dim=1)
        edge_type = torch.cat(all_et, dim=0)
        return edge_index, edge_type
