"""
Three MLP task heads.
T1 (vulnerability): Linear(384→128) → ReLU → Dropout → Linear(128→10)
T2 (bridge exploit): Linear(384→128) → ReLU → Dropout → Linear(128→2)
T3 (honeypot):       Linear(416→128) → ReLU → Dropout → Linear(128→8)
  — T3 input is 416-dim because it includes the 32-dim tabular projection.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_dim),
    )


class TaskHeads(nn.Module):
    """
    All three task heads in one module.
    Call forward() to get logits for all tasks simultaneously.
    """

    def __init__(
        self,
        fused_dim: int = 384,
        t3_input_dim: int = 416,     # fused_dim + tabular_proj_dim
        head_hidden: int = 128,
        dropout: float = 0.3,
        t1_classes: int = 10,
        t2_classes: int = 2,
        t3_classes: int = 8,
    ):
        super().__init__()
        self.t1_head = _mlp(fused_dim, head_hidden, t1_classes, dropout)
        self.t2_head = _mlp(fused_dim, head_hidden, t2_classes, dropout)
        self.t3_head = _mlp(t3_input_dim, head_hidden, t3_classes, dropout)

    def forward(
        self,
        fused: torch.Tensor,      # [B, 384]
        fused_t3: torch.Tensor,   # [B, 416]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns (t1_logits, t2_logits, t3_logits).
        All are raw logits (before softmax).
        """
        t1 = self.t1_head(fused)      # [B, 10]
        t2 = self.t2_head(fused)      # [B, 2]
        t3 = self.t3_head(fused_t3)   # [B, 8]
        return t1, t2, t3
