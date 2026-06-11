"""
Feature fusion: concatenates SLM encoder output (256-dim) + RGCN output (128-dim)
→ 384-dim fused embedding.
For T3-Solana, a small tabular branch projects on-chain state features (16-dim)
→ 32-dim, concatenated before the T3 head → 416-dim T3 input.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FeatureFusion(nn.Module):
    """
    Inputs:
      enc_embed:      [B, encoder_proj_dim]   (256)
      graph_embed:    [B, rgcn_out_dim]       (128)
      tabular:        [B, tabular_input_dim]  (16, optional — Solana only)

    Outputs:
      fused:          [B, fused_dim]          (384)
      fused_t3:       [B, fused_dim + tabular_proj_dim]  (416) — for T3 head
                      equals fused when tabular is None/zeros
    """

    def __init__(
        self,
        encoder_proj_dim: int = 256,
        rgcn_out_dim: int = 128,
        tabular_input_dim: int = 16,
        tabular_proj_dim: int = 32,
    ):
        super().__init__()
        self.fused_dim = encoder_proj_dim + rgcn_out_dim  # 384
        self.tabular_proj_dim = tabular_proj_dim

        # Tabular branch for T3-Solana
        self.tabular_proj = nn.Sequential(
            nn.Linear(tabular_input_dim, tabular_proj_dim),
            nn.ReLU(),
        )

        # Optional lightweight fusion MLP (keeps dims, just mixes features)
        self.fusion_norm = nn.LayerNorm(self.fused_dim)

    def forward(
        self,
        enc_embed: torch.Tensor,
        graph_embed: torch.Tensor,
        tabular: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (fused, fused_t3).
        fused_t3 == fused when tabular is None.
        """
        fused = torch.cat([enc_embed, graph_embed], dim=-1)  # [B, 384]
        fused = self.fusion_norm(fused)

        if tabular is not None:
            tab_proj = self.tabular_proj(tabular)              # [B, 32]
            fused_t3 = torch.cat([fused, tab_proj], dim=-1)   # [B, 416]
        else:
            # Pad with zeros so T3 head always gets 416-dim input
            zeros = torch.zeros(
                fused.size(0), self.tabular_proj_dim,
                device=fused.device, dtype=fused.dtype
            )
            fused_t3 = torch.cat([fused, zeros], dim=-1)

        return fused, fused_t3
