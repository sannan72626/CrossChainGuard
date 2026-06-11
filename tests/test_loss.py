"""Unit tests for the masked multi-task loss.
T1 = multi-label BCE (8-dim float targets, all -1 row = absent).
T2/T3 = single-label CE (-1 = absent)."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
import torch

from src.model.loss import MaskedMultiTaskLoss, FocalLoss


B = 4               # batch size
C1, C2, C3 = 8, 2, 9


def make_logits(B, C, grad=False):
    return torch.randn(B, C, requires_grad=grad)


def t1_absent(B):
    return torch.full((B, C1), -1.0)


def t1_multihot(rows):
    return torch.tensor(rows, dtype=torch.float)


class TestMaskedMultiTaskLoss:

    def setup_method(self):
        self.loss_fn = MaskedMultiTaskLoss(t1_weight=1.0, t2_weight=2.0, t3_weight=1.0)

    def test_only_t1_labeled(self):
        """Only T1 multi-label samples → only T1 gets loss."""
        t1_targets = t1_multihot([
            [1, 0, 1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],   # clean (all-zero) is still a valid T1 sample
        ])
        loss, per = self.loss_fn(
            make_logits(B, C1), make_logits(B, C2), make_logits(B, C3),
            t1_targets, torch.full((B,), -1), torch.full((B,), -1),
        )
        assert loss.item() > 0
        assert per["t1"] > 0.0
        assert per["t2"] == 0.0
        assert per["t3"] == 0.0

    def test_only_t3_labeled(self):
        loss, per = self.loss_fn(
            make_logits(B, C1), make_logits(B, C2), make_logits(B, C3),
            t1_absent(B), torch.full((B,), -1), torch.tensor([0, 1, 2, 0]),
        )
        assert loss.item() > 0
        assert per["t1"] == 0.0
        assert per["t2"] == 0.0
        assert per["t3"] > 0.0

    def test_mixed_task_batch(self):
        """2 T1 (multi-hot), 1 T2, 1 T3."""
        t1_targets = t1_multihot([
            [1, 0, 1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [-1] * 8,
            [-1] * 8,
        ])
        loss, per = self.loss_fn(
            make_logits(B, C1), make_logits(B, C2), make_logits(B, C3),
            t1_targets, torch.tensor([-1, -1, 1, -1]), torch.tensor([-1, -1, -1, 5]),
        )
        assert loss.item() > 0
        assert per["t1"] > 0
        assert per["t2"] > 0
        assert per["t3"] > 0

    def test_all_absent_returns_zero(self):
        loss, per = self.loss_fn(
            make_logits(B, C1), make_logits(B, C2), make_logits(B, C3),
            t1_absent(B), torch.full((B,), -1), torch.full((B,), -1),
        )
        assert abs(loss.item()) < 1e-6

    def test_t1_gradients_flow_multilabel(self):
        """T1 logits get gradient; T2/T3 logits don't when only T1 present."""
        t1_logits = make_logits(B, C1, grad=True)
        t2_logits = make_logits(B, C2, grad=True)
        t3_logits = make_logits(B, C3, grad=True)
        t1_targets = t1_multihot([
            [1, 0, 1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ])
        loss, _ = self.loss_fn(
            t1_logits, t2_logits, t3_logits,
            t1_targets, torch.full((B,), -1), torch.full((B,), -1),
        )
        loss.backward()
        assert t1_logits.grad is not None and t1_logits.grad.abs().sum() > 0
        assert t2_logits.grad is None or t2_logits.grad.abs().sum() == 0
        assert t3_logits.grad is None or t3_logits.grad.abs().sum() == 0

    def test_t2_upweighted(self):
        """T2 contributes 2× its raw loss to the total."""
        loss_fn = MaskedMultiTaskLoss(t1_weight=1.0, t2_weight=2.0, t3_weight=1.0)
        loss, per = loss_fn(
            make_logits(1, C1), make_logits(1, C2), make_logits(1, C3),
            t1_multihot([[1, 0, 0, 0, 0, 0, 0, 0]]),
            torch.tensor([0]), torch.tensor([-1]),
        )
        expected = per["t1"] * 1.0 + per["t2"] * 2.0
        assert abs(loss.item() - expected) < 1e-5


class TestFocalLoss:
    def test_shape(self):
        focal = FocalLoss(gamma=2.0)
        logits = torch.randn(8, 4)
        labels = torch.randint(0, 4, (8,))
        loss = focal(logits, labels)
        assert loss.shape == ()
        assert loss.item() >= 0
