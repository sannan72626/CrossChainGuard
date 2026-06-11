#!/usr/bin/env python3.11
"""
Export the lightweight non-LLM components (RGCN + fusion + heads) to ONNX.

The 4-bit quantised LLM encoder is not ONNX-exportable.
This script instead exports the 'lightweight head' — the RGCN, fusion, and
task-head MLP stack — which can be served at the edge once encoder embeddings
are pre-computed.

Usage:
    python scripts/export_onnx.py \
        --checkpoint checkpoints/ckpt_best.pt \
        --out models/lightweight_head.onnx
"""
import argparse, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn


class LightweightHead(nn.Module):
    """RGCN-free fusion + heads wrapper for ONNX export.
    Accepts pre-computed encoder embedding and a graph embedding (zeros if no
    graph available), and outputs the three task head logits.
    """

    def __init__(self, fusion, heads):
        super().__init__()
        self.fusion = fusion
        self.heads  = heads

    def forward(
        self,
        enc_embed:   torch.Tensor,   # [B, 256]
        graph_embed: torch.Tensor,   # [B, 128]
        tabular:     torch.Tensor,   # [B, 16]
    ):
        fused, fused_t3 = self.fusion(enc_embed, graph_embed, tabular)
        t1, t2, t3      = self.heads(fused, fused_t3)
        return t1, t2, t3


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/ckpt_best.pt")
    p.add_argument("--out",        default="models/lightweight_head.onnx")
    p.add_argument("--opset",      type=int, default=17)
    return p.parse_args()


def main():
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading checkpoint {args.checkpoint}...")
    from src.model.detector import SCDetector
    model = SCDetector.load_checkpoint(args.checkpoint)
    model.eval()

    head = LightweightHead(model.fusion, model.heads).cpu().eval()

    # Dummy inputs — shape [1, dim]
    enc   = torch.zeros(1, 256)
    graph = torch.zeros(1, 128)
    tab   = torch.zeros(1, 16)

    print("Verifying forward pass...")
    with torch.no_grad():
        t1, t2, t3 = head(enc, graph, tab)
    print(f"  T1 logits shape: {t1.shape}  (8 vuln classes)")
    print(f"  T2 logits shape: {t2.shape}  (clean / exploit)")
    print(f"  T3 logits shape: {t3.shape}  (honeypot classes)")

    print(f"Exporting to ONNX (opset {args.opset})...")
    torch.onnx.export(
        head,
        (enc, graph, tab),
        str(out_path),
        input_names=["enc_embed", "graph_embed", "tabular"],
        output_names=["t1_logits", "t2_logits", "t3_logits"],
        dynamic_axes={
            "enc_embed":   {0: "batch"},
            "graph_embed": {0: "batch"},
            "tabular":     {0: "batch"},
            "t1_logits":   {0: "batch"},
            "t2_logits":   {0: "batch"},
            "t3_logits":   {0: "batch"},
        },
        opset_version=args.opset,
    )

    size_mb = out_path.stat().st_size / 1e6
    print(f"Saved → {out_path}  ({size_mb:.2f} MB)")

    # Quick sanity check with onnxruntime
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(out_path))
        outs = sess.run(None, {
            "enc_embed":   enc.numpy(),
            "graph_embed": graph.numpy(),
            "tabular":     tab.numpy(),
        })
        print(f"ONNX runtime check passed. T1 output: {outs[0].shape}")
    except ImportError:
        print("onnxruntime not installed — skipping runtime check. "
              "Install with: pip install onnxruntime")


if __name__ == "__main__":
    main()
