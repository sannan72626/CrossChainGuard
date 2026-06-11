#!/usr/bin/env python3.11
"""
Training entry point.

Fast path (recommended) — use pre-prepared splits from prepare_data.py:
  python scripts/train.py \\
      --config config.yaml \\
      --train-file data/processed/train.jsonl \\
      --val-file   data/processed/val.jsonl   \\
      --test-file  data/processed/test.jsonl  \\
      --checkpoint-dir checkpoints

Full pipeline path (collects + splits on-the-fly):
  python scripts/train.py --config config.yaml --dive-dir data/raw/dive
"""

import argparse
import os
import pickle
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch
import yaml


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")

    # ── Pre-prepared splits (fast path) ──────────────────────────────────────
    p.add_argument("--train-file", default="data/processed/train.jsonl")
    p.add_argument("--val-file",   default="data/processed/val.jsonl")
    p.add_argument("--test-file",  default="data/processed/test.jsonl")

    # ── Full pipeline (alternative) ───────────────────────────────────────────
    p.add_argument("--dive-dir", default=None)
    p.add_argument("--extra-data", nargs="*", default=[],
                   help="path:task:chain triples for on-the-fly loading")

    p.add_argument("--rag-index",      default=None)
    p.add_argument("--no-rag",         action="store_true")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cache-graphs",   default="data/processed/graph_cache")
    # Ablation overrides
    p.add_argument("--ablate", choices=["none", "slm_only", "gnn_only"], default="none")
    p.add_argument("--no-prioritize", action="store_true", help="disable source prioritization")
    p.add_argument("--t1-only", action="store_true", help="train on T1 samples only (single-task)")
    p.add_argument("--epochs", type=int, default=0, help="override config epochs (0=use config)")
    p.add_argument("--resume", default=None, help="path to checkpoint to resume from (e.g. checkpoints/run6_cleanT2/ckpt_epoch009.pt)")
    return p.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = cfg["training"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    print(f"[Train] Device: {args.device}")
    if args.device == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"[Train] GPU: {props.name}, VRAM: {props.total_memory/1e9:.1f}GB")

    # ── Load data ──────────────────────────────────────────────────────────────
    from src.data.collector import load_prepared_splits, load_all_data
    from src.data.splitter import ZeroOverlapSplitter

    train_path = args.train_file
    val_path   = args.val_file
    test_path  = args.test_file

    if all(os.path.exists(p) for p in [train_path, val_path, test_path]):
        print(f"[Train] Loading pre-prepared splits...")
        train_samples, val_samples, test_samples = load_prepared_splits(
            train_path, val_path, test_path
        )
    else:
        print("[Train] Pre-prepared splits not found — running full pipeline...")
        extra_jsonl = []
        for spec in args.extra_data:
            parts = spec.split(":")
            if len(parts) == 3:
                extra_jsonl.append(tuple(parts))

        all_samples = load_all_data(dive_dir=args.dive_dir, extra_jsonl=extra_jsonl)
        if not all_samples:
            print("[Train] No data. Provide --train-file or --dive-dir.")
            sys.exit(1)

        splitter = ZeroOverlapSplitter(
            train=cfg["data"]["train_ratio"],
            val=cfg["data"]["val_ratio"],
            test=cfg["data"]["test_ratio"],
            seed=seed,
        )
        train_samples, val_samples, test_samples = splitter.split(all_samples)
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        splitter.save_split_indices(
            all_samples, train_samples, val_samples, test_samples,
            f"{args.checkpoint_dir}/split_indices.json",
        )

    # Ablation: single-task (T1 only) — drop T2/T3 training samples
    if args.t1_only:
        train_samples = [s for s in train_samples if s.t1_vector is not None]
        val_samples   = [s for s in val_samples if s.t1_vector is not None]
        print("[Train] --t1-only: filtered to T1 samples (single-task ablation)")

    # Ablation: override epochs
    if args.epochs > 0:
        cfg["training"]["epochs"] = args.epochs

    print(f"[Train] train={len(train_samples)} val={len(val_samples)} test={len(test_samples)}")
    print(f"[Train] ablate={args.ablate} prioritize={not args.no_prioritize} "
          f"t1_only={args.t1_only} epochs={cfg['training']['epochs']}")

    # Task distribution summary
    from collections import Counter
    for name, split in [("train", train_samples), ("val", val_samples)]:
        tasks = Counter(s.task for s in split)
        chains = Counter(s.chain for s in split)
        print(f"  {name}: tasks={dict(tasks)}  chains={dict(chains)}")

    # ── Graph pipeline + pruner ────────────────────────────────────────────────
    from src.graph.builder import GraphPipeline
    from src.graph.pruner import TFIDFPruner
    from src.data.dataset import ContractDataset

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    pruner_path = os.path.join(args.checkpoint_dir, "pruner.pkl")

    if os.path.exists(pruner_path):
        print("[Train] Loading existing pruner...")
        pruner = TFIDFPruner(max_nodes=cfg["graph"]["max_nodes"])
        with open(pruner_path, "rb") as f:
            pruner.load_state_dict(pickle.load(f))
    else:
        print("[Train] Fitting TF-IDF pruner on training graphs...")
        pipeline_tmp = GraphPipeline()
        train_ds_tmp = ContractDataset(train_samples, pipeline_tmp,
                                       cache_dir=args.cache_graphs)
        pruner = train_ds_tmp.fit_pruner(max_nodes=cfg["graph"]["max_nodes"])
        with open(pruner_path, "wb") as f:
            pickle.dump(pruner.state_dict(), f)
        print(f"[Train] Pruner saved to {pruner_path}")

    graph_pipeline = GraphPipeline(pruner=pruner)

    # ── DataLoaders ────────────────────────────────────────────────────────────
    from src.data.dataset import build_dataloaders

    train_loader, val_loader, _ = build_dataloaders(
        train_samples, val_samples, test_samples,
        graph_pipeline=graph_pipeline,
        batch_size=cfg["training"]["batch_size"],
        num_workers=2,
        cache_dir=args.cache_graphs,
    )

    # ── RAG retriever ──────────────────────────────────────────────────────────
    retriever = None
    if not args.no_rag and args.rag_index and os.path.exists(args.rag_index):
        from src.rag.retriever import build_retriever_from_index
        retriever = build_retriever_from_index(
            args.rag_index,
            top_k=cfg["rag"]["top_k"],
            max_context_tokens=cfg["rag"]["max_context_tokens"],
        )
        print(f"[Train] RAG index loaded from {args.rag_index}")

    # ── Model ──────────────────────────────────────────────────────────────────
    from src.model.detector import SCDetector, DetectorConfig
    from src.graph.schema import NUM_NODE_TYPES, NUM_EDGE_TYPES

    det_cfg = DetectorConfig(
        encoder_name=cfg["model"]["encoder_name"],
        encoder_hidden_dim=cfg["model"]["encoder_hidden_dim"],
        encoder_proj_dim=cfg["model"]["encoder_proj_dim"],
        lora_r=cfg["model"]["lora_r"],
        lora_alpha=cfg["model"]["lora_alpha"],
        lora_dropout=cfg["model"]["lora_dropout"],
        lora_target_modules=cfg["model"].get("lora_target_modules"),
        quantization=cfg["model"]["quantization"],
        max_seq_len=cfg["model"]["max_seq_len"],
        gradient_checkpointing=cfg["model"].get("gradient_checkpointing", True),
        prioritize_source=(not args.no_prioritize) and cfg["model"].get("prioritize_source", True),
        use_encoder=(args.ablate != "gnn_only"),
        use_graph=(args.ablate != "slm_only"),
        num_node_types=NUM_NODE_TYPES,
        num_edge_types=NUM_EDGE_TYPES,
        node_embed_dim=cfg["graph"]["node_embed_dim"],
        rgcn_hidden_dim=cfg["graph"]["rgcn_hidden_dim"],
        rgcn_out_dim=cfg["graph"]["rgcn_hidden_dim"],
        rgcn_num_layers=cfg["graph"]["rgcn_num_layers"],
        tabular_input_dim=cfg["fusion"]["tabular_input_dim"],
        tabular_proj_dim=cfg["fusion"]["tabular_proj_dim"],
        head_hidden=cfg["heads"]["head_hidden_dim"],
        head_dropout=cfg["heads"]["dropout"],
        t1_classes=cfg["heads"]["t1_num_classes"],
        t2_classes=cfg["heads"]["t2_num_classes"],
        t3_classes=cfg["heads"]["t3_num_classes"],
    )

    resume_epoch = 0
    resume_best_f1 = 0.0
    if args.resume:
        import torch as _torch
        print(f"[Train] Resuming from {args.resume}")
        ckpt_meta = _torch.load(args.resume, map_location="cpu", weights_only=False)
        resume_epoch = int(ckpt_meta.get("epoch", 0))
        resume_best_f1 = float(ckpt_meta.get("val_f1", 0.0))
        print(f"[Train] Resuming after epoch {resume_epoch}, best val F1 so far: {resume_best_f1:.4f}")
        model = SCDetector.load_checkpoint(args.resume)
    else:
        model = SCDetector(det_cfg)
    print(f"[Train] Trainable parameters: {model.trainable_params:,}")

    # ── Compute T1 pos_weight (inverse class frequency) for rare-class recall ──
    import numpy as _np
    n_classes = cfg["heads"]["t1_num_classes"]
    pos_counts = _np.zeros(n_classes)
    neg_counts = _np.zeros(n_classes)
    for s in train_samples:
        if s.t1_vector is not None:
            v = _np.array(s.t1_vector)
            pos_counts += v
            neg_counts += (1 - v)
    # pos_weight[c] = neg/pos, clamped to [1, 20] to avoid extreme gradients
    pos_weight = _np.clip(neg_counts / _np.clip(pos_counts, 1, None), 1.0, 20.0)
    t1_pos_weight = torch.tensor(pos_weight, dtype=torch.float)
    from src.data.schema import VULN_LABEL_NAMES as _VN
    print("[Train] T1 pos_weight:", {n: round(float(w), 1) for n, w in zip(_VN, pos_weight)})

    # ── Train ──────────────────────────────────────────────────────────────────
    from src.training.trainer import Trainer

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg["training"],
        checkpoint_dir=args.checkpoint_dir,
        retriever=retriever,
        device=args.device,
        t1_pos_weight=t1_pos_weight,
        start_epoch=resume_epoch + 1,
        best_f1=resume_best_f1,
    )

    final_result = trainer.train()
    print("\n[Train] Final eval result:")
    print(final_result.summary())


if __name__ == "__main__":
    main()
