"""
Evaluation: F1, Precision, Recall per task per chain.
Also computes KDS (Knowledge Divergence Score) — embedding divergence
before vs. after fine-tuning to detect benchmark memorisation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score


@dataclass
class TaskMetrics:
    task: str
    chain: str
    f1_macro: float
    f1_per_class: list[float]
    precision_macro: float
    recall_macro: float
    support: int
    report: str = ""


@dataclass
class EvalResult:
    t1: list[TaskMetrics] = field(default_factory=list)
    t2: list[TaskMetrics] = field(default_factory=list)
    t3: list[TaskMetrics] = field(default_factory=list)
    overall_macro_f1: float = 0.0
    kds: Optional[float] = None

    def summary(self) -> str:
        lines = [f"Overall macro-F1: {self.overall_macro_f1:.4f}"]
        for m in self.t1 + self.t2 + self.t3:
            lines.append(
                f"  {m.task}/{m.chain}: F1={m.f1_macro:.4f} "
                f"P={m.precision_macro:.4f} R={m.recall_macro:.4f} n={m.support}"
            )
        if self.kds is not None:
            lines.append(f"  KDS (memorisation score): {self.kds:.4f}")
        return "\n".join(lines)


class Evaluator:
    """
    Collect predictions and ground-truth labels during a dataset pass,
    then compute metrics per task × chain.
    """

    def __init__(self, label_names: dict[str, list[str]], tune_thresholds: bool = True):
        """
        label_names: {"t1": [...], "t2": [...], "t3": [...]}
        tune_thresholds: optimise per-class T1 sigmoid thresholds to max F1.
        """
        self.label_names = label_names
        self.tune_thresholds = tune_thresholds
        self.last_t1_thresholds: list[float] | None = None
        self._reset()

    def _reset(self) -> None:
        # T2/T3 single-label: (task, chain) → list of int
        self._preds: dict[tuple, list[int]] = defaultdict(list)
        self._trues: dict[tuple, list[int]] = defaultdict(list)
        # T1 multi-label: (task, chain) → list of 8-dim 0/1 vectors
        self._ml_preds: dict[tuple, list[list[int]]] = defaultdict(list)
        self._ml_trues: dict[tuple, list[list[int]]] = defaultdict(list)

    @torch.no_grad()
    def update(
        self,
        t1_logits: torch.Tensor,    # [B, 8] multi-label
        t2_logits: torch.Tensor,    # [B, 2]
        t3_logits: torch.Tensor,    # [B, 9]
        t1_targets: torch.Tensor,   # [B, 8] float; row[0]==-1 = absent
        t2_labels: torch.Tensor,    # [B]
        t3_labels: torch.Tensor,    # [B]
        chains: list[str],
    ) -> None:
        # ── T1: multi-label — store raw sigmoid PROBABILITIES ─────────────────
        # (thresholds are optimised per-class in compute())
        t1_prob = torch.sigmoid(t1_logits).cpu().tolist()
        t1_tgt = t1_targets.cpu().tolist()
        for i, (p, t) in enumerate(zip(t1_prob, t1_tgt)):
            if t and t[0] == -1:          # absent sentinel
                continue
            tv = [int(x) for x in t]
            chain = chains[i]
            self._ml_preds[("t1", chain)].append(p)      # probabilities now
            self._ml_trues[("t1", chain)].append(tv)
            self._ml_preds[("t1", "all")].append(p)
            self._ml_trues[("t1", "all")].append(tv)

        # ── T2 / T3: single-label ─────────────────────────────────────────────
        for task_name, logits, labels in [
            ("t2", t2_logits, t2_labels),
            ("t3", t3_logits, t3_labels),
        ]:
            preds = logits.argmax(dim=-1).cpu().tolist()
            labels_cpu = labels.cpu().tolist()
            for i, (p, l) in enumerate(zip(preds, labels_cpu)):
                if l == -1:
                    continue
                chain = chains[i]
                self._preds[(task_name, chain)].append(p)
                self._trues[(task_name, chain)].append(l)
                self._preds[(task_name, "all")].append(p)
                self._trues[(task_name, "all")].append(l)

    def compute(self) -> EvalResult:
        result = EvalResult()
        all_f1s: list[float] = []

        # ── T1 multi-label metrics (per-class threshold optimisation) ─────────
        for (task_name, chain), probs_ml in self._ml_preds.items():
            trues_ml = self._ml_trues[(task_name, chain)]
            if not trues_ml:
                continue
            names = self.label_names.get("t1", None)
            y_prob = np.array(probs_ml)        # [N, 8] probabilities
            y_true = np.array(trues_ml)        # [N, 8] 0/1

            # Optimise per-class threshold to maximise F1 (sweep on this set)
            n_classes = y_prob.shape[1]
            thresholds = np.full(n_classes, 0.5)
            if self.tune_thresholds:
                grid = np.arange(0.05, 0.95, 0.02)
                for c in range(n_classes):
                    best_t, best_f1 = 0.5, -1.0
                    yc = y_true[:, c]
                    for t in grid:
                        f1 = f1_score(yc, (y_prob[:, c] >= t).astype(int), zero_division=0)
                        if f1 > best_f1:
                            best_f1, best_t = f1, t
                    thresholds[c] = best_t
                if chain == "all":
                    self.last_t1_thresholds = thresholds.tolist()

            y_pred = (y_prob >= thresholds[None, :]).astype(int)
            f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
            f1_micro = f1_score(y_true, y_pred, average="micro", zero_division=0)
            prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
            rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
            f1_per = f1_score(y_true, y_pred, average=None, zero_division=0).tolist()
            report = (
                f"multi-label  macro-F1={f1_macro:.4f}  micro-F1={f1_micro:.4f}\n"
                + "\n".join(
                    f"  {n}: thr={th:.2f} F1={v:.4f}"
                    for n, th, v in zip(names or [], thresholds, f1_per)
                )
            )
            m = TaskMetrics(
                task="t1", chain=chain, f1_macro=f1_macro,
                f1_per_class=f1_per, precision_macro=prec, recall_macro=rec,
                support=len(trues_ml), report=report,
            )
            result.t1.append(m)
            if chain == "all":
                all_f1s.append(f1_macro)

        # ── T2 / T3 single-label metrics ──────────────────────────────────────
        for (task_name, chain), preds in self._preds.items():
            trues = self._trues[(task_name, chain)]
            if not trues:
                continue
            names = self.label_names.get(task_name, None)
            all_labels = list(range(len(names))) if names else None
            f1_macro = f1_score(trues, preds, labels=all_labels, average="macro", zero_division=0)
            prec = precision_score(trues, preds, labels=all_labels, average="macro", zero_division=0)
            rec = recall_score(trues, preds, labels=all_labels, average="macro", zero_division=0)
            f1_per = f1_score(trues, preds, labels=all_labels, average=None, zero_division=0).tolist()
            report = classification_report(
                trues, preds,
                labels=list(range(len(names))) if names else None,
                target_names=names,
                zero_division=0,
            )
            m = TaskMetrics(
                task=task_name,
                chain=chain,
                f1_macro=f1_macro,
                f1_per_class=f1_per,
                precision_macro=prec,
                recall_macro=rec,
                support=len(trues),
                report=report,
            )
            getattr(result, task_name).append(m)
            if chain == "all":
                all_f1s.append(f1_macro)

        result.overall_macro_f1 = float(np.mean(all_f1s)) if all_f1s else 0.0
        self._reset()
        return result

    def reset(self) -> None:
        self._reset()


# ── KDS — Knowledge Divergence Score ──────────────────────────────────────────

def compute_kds(
    model_before: torch.nn.Module,
    model_after: torch.nn.Module,
    probe_texts: list[str],
    device: str = "cuda",
) -> float:
    """
    Measures embedding divergence before vs. after fine-tuning.
    Higher KDS = model representations changed significantly = less memorisation
    of pre-training data. Low KDS on benchmark samples = possible contamination.

    Returns mean cosine distance over probe texts.
    """
    model_before.eval()
    model_after.eval()

    dists: list[float] = []
    with torch.no_grad():
        for text in probe_texts:
            e_before = model_before.encoder([text]).cpu()  # [1, 256]
            e_after = model_after.encoder([text]).cpu()
            cos_sim = torch.nn.functional.cosine_similarity(e_before, e_after)
            dists.append(1.0 - cos_sim.item())  # cosine distance

    return float(np.mean(dists))
