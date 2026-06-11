#!/usr/bin/env python3.11
"""
Evaluation script — runs the model on the test split and reports metrics.
Usage:
  python scripts/evaluate.py \\
      --checkpoint checkpoints/ckpt_best.pt \\
      --config config.yaml \\
      --data-dir data/processed \\
      --split-indices checkpoints/split_indices.json \\
      [--rag-index data/rag_index]
"""

import argparse
import json
import sys
import os
import pickle

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
import yaml


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--dive-dir", default=None)
    p.add_argument("--extra-data", nargs="*", default=[])
    p.add_argument("--split-indices", required=True)
    p.add_argument("--rag-index", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cache-graphs", default="data/processed/graph_cache")
    p.add_argument("--output", default="logs/eval_results.json")
    return p.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    with open(args.split_indices) as f:
        split_idx = json.load(f)

    # Load data
    from src.data.collector import load_all_data
    extra_jsonl = []
    for spec in args.extra_data:
        parts = spec.split(":")
        if len(parts) == 3:
            extra_jsonl.append(tuple(parts))

    all_samples = load_all_data(dive_dir=args.dive_dir, extra_jsonl=extra_jsonl)
    test_samples = [all_samples[i] for i in split_idx["test"]]
    print(f"[Eval] Test samples: {len(test_samples)}")

    # Graph pipeline + pruner
    from src.graph.builder import GraphPipeline
    from src.graph.pruner import TFIDFPruner

    pruner_path = os.path.join(os.path.dirname(args.split_indices), "pruner.pkl")
    pruner = TFIDFPruner(max_nodes=cfg["graph"]["max_nodes"])
    if os.path.exists(pruner_path):
        with open(pruner_path, "rb") as f:
            pruner.load_state_dict(pickle.load(f))

    graph_pipeline = GraphPipeline(pruner=pruner)

    # DataLoader
    from src.data.dataset import build_dataloaders
    _, _, test_loader = build_dataloaders(
        train_samples=[],
        val_samples=[],
        test_samples=test_samples,
        graph_pipeline=graph_pipeline,
        batch_size=cfg["training"]["batch_size"],
        cache_dir=args.cache_graphs,
    )

    # Model
    from src.model.detector import SCDetector
    model = SCDetector.load_checkpoint(args.checkpoint, map_location=args.device)
    model = model.to(args.device).eval()

    # RAG
    retriever = None
    if args.rag_index and os.path.exists(args.rag_index):
        from src.rag.retriever import build_retriever_from_index
        retriever = build_retriever_from_index(
            args.rag_index,
            top_k=cfg["rag"]["top_k"],
            max_context_tokens=cfg["rag"]["max_context_tokens"],
        )

    # Evaluate
    from src.training.evaluator import Evaluator
    from src.data.schema import VULN_LABEL_NAMES, BRIDGE_LABEL_NAMES, HONEYPOT_LABEL_NAMES
    from tqdm import tqdm

    evaluator = Evaluator({
        "t1": VULN_LABEL_NAMES,
        "t2": BRIDGE_LABEL_NAMES,
        "t3": HONEYPOT_LABEL_NAMES,
    })

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            source_texts = batch["source_texts"]
            graph = batch["graph"].to(args.device)
            graph_batch = batch["graph_batch"]
            if graph_batch is not None:
                graph_batch = graph_batch.to(args.device)
            tabular = batch["tabular"].to(args.device)

            rag_ctx = None
            if retriever:
                rag_ctx = retriever.retrieve_batch(source_texts)

            out = model(
                source_texts=source_texts,
                graph_data=graph,
                graph_batch=graph_batch,
                tabular=tabular,
                rag_context=rag_ctx,
            )
            evaluator.update(
                out.t1_logits, out.t2_logits, out.t3_logits,
                batch["t1_targets"], batch["t2_labels"], batch["t3_labels"],
                batch["chains"],
            )

    result = evaluator.compute()
    print("\n" + result.summary())

    # Save
    import os as _os
    _os.makedirs(_os.path.dirname(args.output), exist_ok=True)
    output = {
        "overall_macro_f1": result.overall_macro_f1,
        "t1": [vars(m) for m in result.t1],
        "t2": [vars(m) for m in result.t2],
        "t3": [vars(m) for m in result.t3],
    }
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"[Eval] Results saved to {args.output}")


if __name__ == "__main__":
    main()
