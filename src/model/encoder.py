"""
Encoder branch: frozen SLM (Qwen2.5-Coder-1.5B or CodeBERT) + QLoRA adapters.
Forward pass: tokenize → mean-pool last hidden layer → Linear(hidden→256).
Architecture is encoder-only (no generative head) — the only design that
supports GNN fusion + multi-head classification.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig


class SLMEncoder(nn.Module):
    """
    Wraps a pre-trained code language model as a frozen encoder with LoRA adapters.

    Steps:
      1. Load base model in 4-bit NF4 (or fp16 if quantization='none')
      2. Attach LoRA adapters via PEFT
      3. Project mean-pooled last hidden state: Linear(hidden_dim → proj_dim)
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-Coder-1.5B",
        hidden_dim: int = 1536,
        proj_dim: int = 256,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        lora_target_modules: list[str] | None = None,
        quantization: str = "4bit",
        max_seq_len: int = 512,
        gradient_checkpointing: bool = True,
        prioritize_source: bool = True,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.proj_dim = proj_dim
        self.prioritize_source = prioritize_source

        # ── Tokenizer ─────────────────────────────────────────────────────────
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # ── Base model (quantized) ────────────────────────────────────────────
        bnb_config: Optional[BitsAndBytesConfig] = None
        if quantization == "4bit":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

        self.base_model = AutoModel.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            trust_remote_code=True,
            output_hidden_states=True,
        )

        # prepare_model_for_kbit_training must be called before LoRA and before
        # gradient checkpointing — it casts layer norms to fp32, enables input
        # gradients on frozen layers, and handles the RNG state correctly for
        # 4-bit models. Skipping this causes the CUDA launch failure on backward.
        if quantization == "4bit":
            try:
                from peft import prepare_model_for_kbit_training
                self.base_model = prepare_model_for_kbit_training(
                    self.base_model,
                    use_gradient_checkpointing=gradient_checkpointing,
                    gradient_checkpointing_kwargs={"use_reentrant": True},
                )
            except Exception as e:
                print(f"[SLMEncoder] prepare_model_for_kbit_training failed: {e}")
        elif gradient_checkpointing and hasattr(self.base_model, "gradient_checkpointing_enable"):
            self.base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": True}
            )

        # Freeze base weights — only LoRA adapters + projection are trained
        for param in self.base_model.parameters():
            param.requires_grad = False

        # ── LoRA adapters ─────────────────────────────────────────────────────
        self._attach_lora(
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules or ["q_proj", "v_proj"],
        )

        # ── Projection head ───────────────────────────────────────────────────
        self.projection = nn.Linear(hidden_dim, proj_dim)

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, source_texts: list[str]) -> torch.Tensor:
        """
        source_texts: list of raw source code strings (batch).
        Returns: FloatTensor [B, proj_dim]
        """
        # Vulnerability-guided context selection: strip comments + reorder
        # suspicious functions first so the truncation window keeps the
        # security-relevant code instead of imports/boilerplate.
        if self.prioritize_source:
            from ..data.source_prioritizer import prioritize_source
            source_texts = [prioritize_source(s) for s in source_texts]

        enc = self.tokenizer(
            source_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_seq_len,
        )
        # Derive device from the base model (4-bit quantized → already on CUDA)
        # Do NOT use projection.device — projection may still be on CPU at init
        try:
            device = next(self.base_model.parameters()).device
        except StopIteration:
            device = next(self.projection.parameters()).device

        enc = {k: v.to(device) for k, v in enc.items()}

        outputs = self.base_model(**enc)

        # Mean-pool over sequence length (non-padding tokens only)
        last_hidden = outputs.last_hidden_state          # [B, L, H]
        attn_mask = enc["attention_mask"].unsqueeze(-1)  # [B, L, 1]
        summed = (last_hidden * attn_mask).sum(dim=1)    # [B, H]
        count = attn_mask.sum(dim=1).clamp(min=1)        # [B, 1]
        pooled = summed / count                          # [B, H]

        # Move projection to same device as base model if needed
        proj_device = next(self.projection.parameters()).device
        if proj_device != device:
            self.projection = self.projection.to(device)

        return self.projection(pooled.to(self.projection.weight.dtype))  # [B, proj_dim]

    # ── LoRA attachment ───────────────────────────────────────────────────────

    def _attach_lora(
        self,
        lora_r: int,
        lora_alpha: int,
        lora_dropout: float,
        target_modules: list[str],
    ) -> None:
        try:
            from peft import LoraConfig, get_peft_model, TaskType

            lora_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                bias="none",
            )
            self.base_model = get_peft_model(self.base_model, lora_config)
            self.base_model.print_trainable_parameters()
        except ImportError:
            print("[SLMEncoder] PEFT not installed — running without LoRA adapters.")

    # ── Adapter save/load ─────────────────────────────────────────────────────

    def save_adapters(self, path: str) -> None:
        """Save only LoRA adapter weights (small, shareable)."""
        try:
            self.base_model.save_pretrained(path)
        except AttributeError:
            torch.save(
                {k: v for k, v in self.base_model.state_dict().items() if "lora" in k},
                f"{path}/lora_weights.pt",
            )

    def load_adapters(self, path: str) -> None:
        try:
            from peft import PeftModel
            self.base_model = PeftModel.from_pretrained(self.base_model, path)
        except Exception as e:
            print(f"[SLMEncoder] Could not load adapters: {e}")

    @property
    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
