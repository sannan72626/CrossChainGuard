"""
Masked multi-task cross-entropy loss.

Datasets are disjoint per task: each contract carries a label for exactly
ONE task. Without the mask, backprop would flow through heads that have no
valid label, causing catastrophic interference.

  L = Σ_t  mask_t · CE_t

mask_t[i] = 1 iff sample i has a label for task t (label != -1).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedMultiTaskLoss(nn.Module):
    """
    Args:
      t1_weight, t2_weight, t3_weight: relative task weights.
        T2 (bridge) dataset is much smaller — upweight to compensate.
    """

    def __init__(
        self,
        t1_weight: float = 1.0,
        t2_weight: float = 2.0,   # bridge dataset smaller → upweight
        t3_weight: float = 1.0,
        label_smoothing: float = 0.05,
        t1_pos_weight: torch.Tensor | None = None,  # [8] per-class BCE pos_weight
    ):
        super().__init__()
        self.weights = torch.tensor([t1_weight, t2_weight, t3_weight])
        self.label_smoothing = label_smoothing
        # Register pos_weight as a buffer so it moves with .to(device)
        if t1_pos_weight is not None:
            self.register_buffer("t1_pos_weight", t1_pos_weight)
        else:
            self.t1_pos_weight = None

    def forward(
        self,
        t1_logits: torch.Tensor,   # [B, 8]  multi-label
        t2_logits: torch.Tensor,   # [B, 2]  single-label
        t3_logits: torch.Tensor,   # [B, 9]  single-label
        t1_targets: torch.Tensor,  # [B, 8] float multi-hot; row all -1 = absent
        t2_labels: torch.Tensor,   # [B] long; -1 = absent
        t3_labels: torch.Tensor,   # [B] long; -1 = absent
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        T1 = multi-label BCE, T2/T3 = single-label CE. Masked per task.
        Returns (total_loss, per_task_loss_dict).
        """
        device = t1_logits.device
        weights = self.weights.to(device)
        losses: list[torch.Tensor] = []
        per_task: dict[str, float] = {}

        # ── T1: multi-label BCE ───────────────────────────────────────────────
        # A sample belongs to T1 if its target row is not the all -1 sentinel.
        t1_mask = (t1_targets[:, 0] != -1)
        if t1_mask.any():
            vl = t1_logits[t1_mask]                    # [M, 8]
            vt = t1_targets[t1_mask].float()           # [M, 8]
            pw = self.t1_pos_weight.to(device) if self.t1_pos_weight is not None else None
            t1_loss = F.binary_cross_entropy_with_logits(vl, vt, pos_weight=pw)
            per_task["t1"] = t1_loss.item()
            losses.append(weights[0] * t1_loss)
        else:
            per_task["t1"] = 0.0
            losses.append(torch.tensor(0.0, device=device, requires_grad=True))

        # ── T2 / T3: single-label CE ──────────────────────────────────────────
        for idx, (logits, labels, name) in enumerate(
            [(t2_logits, t2_labels, "t2"), (t3_logits, t3_labels, "t3")],
            start=1,
        ):
            mask = labels != -1
            if mask.any():
                loss = F.cross_entropy(
                    logits[mask], labels[mask],
                    label_smoothing=self.label_smoothing,
                )
                per_task[name] = loss.item()
                losses.append(weights[idx] * loss)
            else:
                per_task[name] = 0.0
                losses.append(torch.tensor(0.0, device=device, requires_grad=True))

        total = sum(losses)
        return total, per_task


class FocalLoss(nn.Module):
    """
    Optional focal loss for imbalanced honeypot detection.
    Drop-in replacement for CE in the T3 head.
    """

    def __init__(self, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        log_p_t = log_p.gather(1, labels.unsqueeze(1)).squeeze(1)
        p_t = p.gather(1, labels.unsqueeze(1)).squeeze(1)
        focal = -((1 - p_t) ** self.gamma) * log_p_t
        return focal.mean() if self.reduction == "mean" else focal
