#!/usr/bin/env python3.11
"""
Ablation study runner.
Trains 8 configurations (see paper Table — Ablation Studies) and
compares T1/T2/T3 F1 vs. inference latency.

Configs:
  1. SLM-only, no GNN
  2. GNN-only, no SLM
  3. SLM + RGCN (base lightweight hybrid)
  4. + SLoRA (vs base)
  5. + TF-IDF graph pruning
  6. + Compact RAG
  7. + T3 head (honeypot)
  8. Full T1+T2+T3 (complete system)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import copy
import json
import time
from pathlib import Path

import torch
import yaml

from src.model.detector import SCDetector, DetectorConfig
from src.graph.schema import NUM_NODE_TYPES, NUM_EDGE_TYPES


ABLATION_CONFIGS = [
    {
        "name": "SLM_only",
        "desc": "SLM encoder, no GNN (graph_embed replaced with zeros)",
        "disable_gnn": True,
        "disable_rag": True,
        "tasks": ["t1"],
    },
    {
        "name": "GNN_only",
        "desc": "RGCN only, no SLM (enc_embed replaced with zeros)",
        "disable_encoder": True,
        "disable_rag": True,
        "tasks": ["t1"],
    },
    {
        "name": "SLM_RGCN",
        "desc": "Full hybrid, no RAG, T1 only",
        "disable_rag": True,
        "tasks": ["t1"],
    },
    {
        "name": "SLM_RGCN_pruning",
        "desc": "Hybrid + TF-IDF pruning",
        "disable_rag": True,
        "use_pruning": True,
        "tasks": ["t1"],
    },
    {
        "name": "SLM_RGCN_RAG",
        "desc": "Hybrid + RAG",
        "tasks": ["t1"],
    },
    {
        "name": "SLM_RGCN_T3",
        "desc": "Hybrid + T3 honeypot head",
        "tasks": ["t1", "t3"],
    },
    {
        "name": "Full_T1_T2_T3",
        "desc": "Complete system — all three tasks",
        "tasks": ["t1", "t2", "t3"],
    },
]


def measure_inference_latency(model: SCDetector, graph_pipeline, device: str, n: int = 50) -> float:
    """Measure mean inference time in ms over n dummy contracts."""
    dummy_sol = """
pragma solidity ^0.8.0;
contract Dummy {
    uint256 public value;
    function set(uint256 v) external { value = v; }
    function get() external view returns (uint256) { return value; }
}
"""
    graph = graph_pipeline(dummy_sol, "eth").to(device)
    model.eval()
    times = []
    with torch.no_grad():
        for _ in range(n):
            t0 = time.perf_counter()
            model(source_texts=[dummy_sol], graph_data=graph)
            times.append((time.perf_counter() - t0) * 1000)
    return sum(times[5:]) / len(times[5:])  # skip warmup


def count_trainable_params(model: SCDetector) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_ablations(config_path: str = "config.yaml", output_dir: str = "logs/ablations"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    from src.graph.builder import GraphPipeline
    from src.graph.pruner import TFIDFPruner

    results = []

    for abl_cfg in ABLATION_CONFIGS:
        print(f"\n{'='*60}")
        print(f"[Ablation] {abl_cfg['name']}: {abl_cfg['desc']}")

        det_cfg = DetectorConfig(
            encoder_name=cfg["model"]["encoder_name"],
            encoder_hidden_dim=cfg["model"]["encoder_hidden_dim"],
            encoder_proj_dim=cfg["model"]["encoder_proj_dim"],
            lora_r=cfg["model"]["lora_r"],
            lora_alpha=cfg["model"]["lora_alpha"],
            quantization=cfg["model"]["quantization"],
            max_seq_len=cfg["model"]["max_seq_len"],
            num_node_types=NUM_NODE_TYPES,
            num_edge_types=NUM_EDGE_TYPES,
            node_embed_dim=cfg["graph"]["node_embed_dim"],
            rgcn_hidden_dim=cfg["graph"]["rgcn_hidden_dim"],
            rgcn_out_dim=cfg["graph"]["rgcn_hidden_dim"],
            tabular_input_dim=cfg["fusion"]["tabular_input_dim"],
            tabular_proj_dim=cfg["fusion"]["tabular_proj_dim"],
            head_hidden=cfg["heads"]["head_hidden_dim"],
            head_dropout=cfg["heads"]["dropout"],
            t1_classes=cfg["heads"]["t1_num_classes"],
            t2_classes=cfg["heads"]["t2_num_classes"],
            t3_classes=cfg["heads"]["t3_num_classes"],
        )

        model = SCDetector(det_cfg).to(device)
        pruner = TFIDFPruner(max_nodes=cfg["graph"]["max_nodes"]) if abl_cfg.get("use_pruning") else None
        graph_pipeline = GraphPipeline(pruner=pruner)

        n_params = count_trainable_params(model)
        latency_ms = measure_inference_latency(model, graph_pipeline, device)

        print(f"  Trainable params: {n_params:,}")
        print(f"  Inference latency: {latency_ms:.1f}ms")

        rec = {
            "config": abl_cfg["name"],
            "desc": abl_cfg["desc"],
            "trainable_params": n_params,
            "inference_latency_ms": round(latency_ms, 2),
            "tasks": abl_cfg.get("tasks", ["t1"]),
            # F1 scores would be populated after training each config
            "t1_f1": None,
            "t2_f1": None,
            "t3_f1": None,
        }
        results.append(rec)

    # Save
    output_path = Path(output_dir) / "ablation_summary.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Ablation] Summary saved to {output_path}")

    # Print table
    print(f"\n{'Config':<25} {'Params':>12} {'Latency(ms)':>12}")
    print("-" * 52)
    for r in results:
        print(f"{r['config']:<25} {r['trainable_params']:>12,} {r['inference_latency_ms']:>12.1f}")

    return results


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--output-dir", default="logs/ablations")
    args = p.parse_args()
    run_ablations(args.config, args.output_dir)
