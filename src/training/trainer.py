"""
Training loop for the multi-task SC detector.
Handles:
  - Gradient accumulation (effective batch = 8 × 4 = 32)
  - Mixed precision (fp16)
  - Cosine LR schedule with warmup
  - Early stopping on val macro-F1
  - Checkpoint saving
  - Per-step and per-epoch logging
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..model.detector import SCDetector
from ..model.loss import MaskedMultiTaskLoss
from ..rag.retriever import HybridRetriever
from .evaluator import Evaluator, EvalResult
from ..data.schema import VULN_LABEL_NAMES, BRIDGE_LABEL_NAMES, HONEYPOT_LABEL_NAMES


class Trainer:
    """
    Args:
      model:         SCDetector
      train_loader:  DataLoader (batches from ContractDataset)
      val_loader:    DataLoader
      cfg:           training config dict (matches config.yaml "training" section)
      checkpoint_dir: where to save checkpoints
      retriever:     optional HybridRetriever for RAG context
      device:        "cuda" | "cpu"
    """

    def __init__(
        self,
        model: SCDetector,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict,
        checkpoint_dir: str = "checkpoints",
        retriever: Optional[HybridRetriever] = None,
        device: str = "cuda",
        t1_pos_weight: Optional[torch.Tensor] = None,
        start_epoch: int = 1,
        best_f1: float = 0.0,
    ):
        # 4-bit quantized models are already on GPU via BitsAndBytes —
        # calling .to(device) on them raises a CUDA error. Move only the
        # non-quantized submodules (RGCN, fusion, heads) explicitly.
        if hasattr(model, 'cfg') and getattr(model.cfg, 'quantization', '') == '4bit':
            # 4-bit base model is already on CUDA via BitsAndBytes.
            # Explicitly move every non-quantized submodule to the same device.
            model.encoder.projection.to(device)
            model.rgcn.to(device)
            model.fusion.to(device)
            model.heads.to(device)
            self.model = model
        else:
            self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.retriever = retriever
        self.device = device

        # Loss — T1 pos_weight upweights rare vuln classes (recall boost)
        self.loss_fn = MaskedMultiTaskLoss(
            t1_weight=1.0,
            t2_weight=cfg.get("t2_weight", 2.0),
            t3_weight=cfg.get("t3_weight", 1.0),
            label_smoothing=0.05,
            t1_pos_weight=t1_pos_weight,
        )

        # Optimizer — paged AdamW via bitsandbytes if available
        self.optimizer = self._build_optimizer()

        # Scheduler
        total_steps = len(train_loader) * cfg["epochs"] // cfg["grad_accum_steps"]
        warmup_steps = int(total_steps * cfg.get("warmup_ratio", 0.05))
        self.scheduler = self._build_scheduler(total_steps, warmup_steps)

        # AMP scaler
        self.scaler = GradScaler("cuda", enabled=cfg.get("fp16", True))

        # Evaluator
        self.evaluator = Evaluator(
            label_names={
                "t1": VULN_LABEL_NAMES,
                "t2": BRIDGE_LABEL_NAMES,
                "t3": HONEYPOT_LABEL_NAMES,
            }
        )

        self.grad_accum = cfg["grad_accum_steps"]
        self.best_f1 = best_f1
        self.patience_counter = 0
        self.early_stop_patience = cfg.get("early_stop_patience", 3)
        self.start_epoch = start_epoch

        # Load existing log when resuming so history is preserved
        log_path = self.checkpoint_dir / "train_log.json"
        if start_epoch > 1 and log_path.exists():
            with open(log_path) as f:
                self.log: list[dict] = json.load(f)
        else:
            self.log: list[dict] = []

    # ── Main training entry point ─────────────────────────────────────────────

    def train(self) -> EvalResult:
        total_epochs = self.cfg["epochs"]
        print(f"[Trainer] Training epochs {self.start_epoch}–{total_epochs}")
        print(f"[Trainer] Trainable params: {self.model.trainable_params:,}")

        # Fast-forward scheduler to start_epoch so LR is correct on resume
        for _ in range(self.start_epoch - 1):
            self.scheduler.step()

        for epoch in range(self.start_epoch, total_epochs + 1):
            t0 = time.time()
            train_loss = self._train_epoch(epoch)
            val_result = self._validate()

            elapsed = time.time() - t0
            print(
                f"[Epoch {epoch}] loss={train_loss:.4f}  "
                f"val_macro_F1={val_result.overall_macro_f1:.4f}  "
                f"time={elapsed:.1f}s"
            )
            print(val_result.summary())

            self.log.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_macro_f1": val_result.overall_macro_f1,
            })
            self._save_log()

            # Checkpoint best
            if val_result.overall_macro_f1 > self.best_f1:
                self.best_f1 = val_result.overall_macro_f1
                self.patience_counter = 0
                self._save_checkpoint(epoch, val_result.overall_macro_f1, is_best=True)
                print(f"  ✓ New best val F1: {self.best_f1:.4f} — checkpoint saved")
            else:
                self.patience_counter += 1
                self._save_checkpoint(epoch, val_result.overall_macro_f1)
                if self.patience_counter >= self.early_stop_patience:
                    print(f"[Trainer] Early stopping at epoch {epoch}")
                    break

        print(f"[Trainer] Training complete. Best val F1: {self.best_f1:.4f}")
        return val_result

    # ── Epoch ─────────────────────────────────────────────────────────────────

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        self.optimizer.zero_grad()
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}", leave=False)

        for step, batch in enumerate(pbar):
            source_texts = batch["source_texts"]
            graph = batch["graph"].to(self.device)
            graph_batch = batch["graph_batch"]
            if graph_batch is not None:
                graph_batch = graph_batch.to(self.device)
            tabular = batch["tabular"].to(self.device)
            t1_targets = batch["t1_targets"].to(self.device)
            t2_labels = batch["t2_labels"].to(self.device)
            t3_labels = batch["t3_labels"].to(self.device)

            # RAG context
            rag_ctx = None
            if self.retriever is not None:
                rag_ctx = self.retriever.retrieve_batch(source_texts)

            with autocast("cuda", enabled=self.cfg.get("fp16", True)):
                out = self.model(
                    source_texts=source_texts,
                    graph_data=graph,
                    graph_batch=graph_batch,
                    tabular=tabular,
                    rag_context=rag_ctx,
                )
                loss, per_task = self.loss_fn(
                    out.t1_logits, out.t2_logits, out.t3_logits,
                    t1_targets, t2_labels, t3_labels,
                )
                loss = loss / self.grad_accum

            self.scaler.scale(loss).backward()

            if (step + 1) % self.grad_accum == 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad()

            total_loss += loss.item() * self.grad_accum
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item() * self.grad_accum:.4f}")

        return total_loss / max(n_batches, 1)

    # ── Validation ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _validate(self) -> EvalResult:
        self.model.eval()
        self.evaluator.reset()

        for batch in tqdm(self.val_loader, desc="  Val", leave=False):
            source_texts = batch["source_texts"]
            graph = batch["graph"].to(self.device)
            graph_batch = batch["graph_batch"]
            if graph_batch is not None:
                graph_batch = graph_batch.to(self.device)
            tabular = batch["tabular"].to(self.device)

            out = self.model(
                source_texts=source_texts,
                graph_data=graph,
                graph_batch=graph_batch,
                tabular=tabular,
            )
            self.evaluator.update(
                out.t1_logits, out.t2_logits, out.t3_logits,
                batch["t1_targets"], batch["t2_labels"], batch["t3_labels"],
                batch["chains"],
            )

        return self.evaluator.compute()

    # ── Optimizer / Scheduler ─────────────────────────────────────────────────

    def _build_optimizer(self) -> torch.optim.Optimizer:
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(
                self.model.parameters(),
                lr=self.cfg["lr"],
                weight_decay=0.01,
            )
        except ImportError:
            return AdamW(
                self.model.parameters(),
                lr=self.cfg["lr"],
                weight_decay=0.01,
            )

    def _build_scheduler(self, total_steps: int, warmup_steps: int):
        from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR

        warmup = LinearLR(
            self.optimizer,
            start_factor=1e-8,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        cosine = CosineAnnealingLR(
            self.optimizer,
            T_max=max(total_steps - warmup_steps, 1),
            eta_min=1e-6,
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_steps],
        )

    # ── Checkpointing ─────────────────────────────────────────────────────────

    def _save_checkpoint(self, epoch: int, val_f1: float, is_best: bool = False) -> None:
        tag = "best" if is_best else f"epoch{epoch:03d}"
        path = self.checkpoint_dir / f"ckpt_{tag}.pt"
        self.model.save_checkpoint(
            str(path),
            extra={"epoch": epoch, "val_f1": val_f1},
        )

    def _save_log(self) -> None:
        log_path = self.checkpoint_dir / "train_log.json"
        log_path.write_text(json.dumps(self.log, indent=2))
