"""
Full assembled detector model.
Wires together: SLMEncoder → RGCNEncoder → FeatureFusion → TaskHeads.
Single forward pass returns logits for all three tasks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData

from .encoder import SLMEncoder
from .fusion import FeatureFusion
from .heads import TaskHeads
from .rgcn import RGCNEncoder


@dataclass
class DetectorConfig:
    # Encoder
    encoder_name: str = "Qwen/Qwen2.5-Coder-1.5B"
    encoder_hidden_dim: int = 1536
    encoder_proj_dim: int = 256
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: list[str] | None = None
    quantization: str = "4bit"
    max_seq_len: int = 512
    gradient_checkpointing: bool = True
    prioritize_source: bool = True
    # Ablation switches (default = full hybrid)
    use_encoder: bool = True
    use_graph: bool = True
    # RGCN
    num_node_types: int = 40
    num_edge_types: int = 3
    node_embed_dim: int = 64
    rgcn_hidden_dim: int = 128
    rgcn_out_dim: int = 128
    rgcn_num_layers: int = 2
    rgcn_dropout: float = 0.1
    # Fusion / heads
    tabular_input_dim: int = 16
    tabular_proj_dim: int = 32
    head_hidden: int = 128
    head_dropout: float = 0.3
    t1_classes: int = 10
    t2_classes: int = 2
    t3_classes: int = 8


@dataclass
class DetectorOutput:
    t1_logits: torch.Tensor   # [B, 10]
    t2_logits: torch.Tensor   # [B, 2]
    t3_logits: torch.Tensor   # [B, 8]
    enc_embed: torch.Tensor   # [B, 256]  — useful for ablations
    graph_embed: torch.Tensor # [B, 128]


class SCDetector(nn.Module):
    """
    Smart Contract Detector — the full pipeline model.

    forward() accepts:
      source_texts:  list[str]                — raw source code per sample
      graph_data:    HeteroData               — batched graph from builder
      graph_batch:   LongTensor [N_total]     — node-to-sample mapping
      tabular:       FloatTensor [B, 16] | None — Solana on-chain features
      rag_context:   list[str] | None         — prepended to source_texts
    """

    def __init__(self, cfg: DetectorConfig):
        super().__init__()
        self.cfg = cfg

        self.encoder = SLMEncoder(
            model_name=cfg.encoder_name,
            hidden_dim=cfg.encoder_hidden_dim,
            proj_dim=cfg.encoder_proj_dim,
            lora_r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            lora_target_modules=cfg.lora_target_modules,
            quantization=cfg.quantization,
            max_seq_len=cfg.max_seq_len,
            gradient_checkpointing=cfg.gradient_checkpointing,
            prioritize_source=cfg.prioritize_source,
        )

        self.rgcn = RGCNEncoder(
            num_node_types=cfg.num_node_types,
            num_edge_types=cfg.num_edge_types,
            node_embed_dim=cfg.node_embed_dim,
            hidden_dim=cfg.rgcn_hidden_dim,
            out_dim=cfg.rgcn_out_dim,
            num_layers=cfg.rgcn_num_layers,
            dropout=cfg.rgcn_dropout,
        )

        self.fusion = FeatureFusion(
            encoder_proj_dim=cfg.encoder_proj_dim,
            rgcn_out_dim=cfg.rgcn_out_dim,
            tabular_input_dim=cfg.tabular_input_dim,
            tabular_proj_dim=cfg.tabular_proj_dim,
        )

        self.heads = TaskHeads(
            fused_dim=cfg.encoder_proj_dim + cfg.rgcn_out_dim,
            t3_input_dim=cfg.encoder_proj_dim + cfg.rgcn_out_dim + cfg.tabular_proj_dim,
            head_hidden=cfg.head_hidden,
            dropout=cfg.head_dropout,
            t1_classes=cfg.t1_classes,
            t2_classes=cfg.t2_classes,
            t3_classes=cfg.t3_classes,
        )

    def forward(
        self,
        source_texts: list[str],
        graph_data: HeteroData,
        graph_batch: Optional[torch.Tensor] = None,
        tabular: Optional[torch.Tensor] = None,
        rag_context: Optional[list[str]] = None,
    ) -> DetectorOutput:
        # Prepend RAG context if provided
        if rag_context is not None:
            source_texts = [
                f"[AUDIT CONTEXT]\n{ctx}\n[CONTRACT]\n{src}"
                for ctx, src in zip(rag_context, source_texts)
            ]

        enc_embed = self.encoder(source_texts)          # [B, 256]
        graph_embed = self.rgcn(graph_data, graph_batch) # [B, 128]

        # Ablation: zero a branch to isolate its contribution.
        # use_encoder=False -> GNN-only; use_graph=False -> SLM-only.
        if not getattr(self.cfg, "use_encoder", True):
            enc_embed = torch.zeros_like(enc_embed)
        if not getattr(self.cfg, "use_graph", True):
            graph_embed = torch.zeros_like(graph_embed)

        fused, fused_t3 = self.fusion(enc_embed, graph_embed, tabular)
        t1, t2, t3 = self.heads(fused, fused_t3)

        return DetectorOutput(
            t1_logits=t1,
            t2_logits=t2,
            t3_logits=t3,
            enc_embed=enc_embed,
            graph_embed=graph_embed,
        )

    # ── Convenience constructors ──────────────────────────────────────────────

    @classmethod
    def from_config_file(cls, path: str) -> "SCDetector":
        import yaml
        with open(path) as f:
            raw = yaml.safe_load(f)

        cfg = DetectorConfig(
            encoder_name=raw["model"]["encoder_name"],
            encoder_hidden_dim=raw["model"]["encoder_hidden_dim"],
            encoder_proj_dim=raw["model"]["encoder_proj_dim"],
            lora_r=raw["model"]["lora_r"],
            lora_alpha=raw["model"]["lora_alpha"],
            lora_dropout=raw["model"]["lora_dropout"],
            lora_target_modules=raw["model"].get("lora_target_modules"),
            quantization=raw["model"]["quantization"],
            max_seq_len=raw["model"]["max_seq_len"],
            num_node_types=raw.get("graph", {}).get("num_node_types", 40),
            num_edge_types=len(raw["graph"]["edge_types"]),
            node_embed_dim=raw["graph"]["node_embed_dim"],
            rgcn_hidden_dim=raw["graph"]["rgcn_hidden_dim"],
            rgcn_out_dim=raw["graph"]["rgcn_hidden_dim"],
            rgcn_num_layers=raw["graph"]["rgcn_num_layers"],
            tabular_input_dim=raw["fusion"]["tabular_input_dim"],
            tabular_proj_dim=raw["fusion"]["tabular_proj_dim"],
            head_hidden=raw["heads"]["head_hidden_dim"],
            head_dropout=raw["heads"]["dropout"],
            t1_classes=raw["heads"]["t1_num_classes"],
            t2_classes=raw["heads"]["t2_num_classes"],
            t3_classes=raw["heads"]["t3_num_classes"],
        )
        return cls(cfg)

    def save_checkpoint(self, path: str, extra: dict | None = None) -> None:
        state = {
            "model_state": self.state_dict(),
            "config": self.cfg.__dict__,
        }
        if extra:
            state.update(extra)
        torch.save(state, path)

    @classmethod
    def load_checkpoint(cls, path: str, map_location: str = "cpu") -> "SCDetector":
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        cfg = DetectorConfig(**ckpt["config"])
        model = cls(cfg)
        # strict=False: the frozen 4-bit base weights are re-initialised from the
        # same source model; bitsandbytes quant buffers don't round-trip exactly.
        # Only the trained parts (LoRA, projection, RGCN, fusion, heads) need to
        # load — they match exactly.
        missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
        trained_missing = [
            k for k in missing
            if any(t in k for t in ("lora", "projection", "rgcn", "fusion", "heads"))
        ]
        if trained_missing:
            raise RuntimeError(f"Missing TRAINED keys on load: {trained_missing[:5]}")
        return model

    @property
    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
