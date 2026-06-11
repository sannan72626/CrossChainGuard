#!/usr/bin/env python3.11
"""
Post-hoc per-class threshold tuning for the multi-label T1 head.
Loads a checkpoint, runs the val set, and finds the per-class sigmoid
threshold that maximises F1 (vs. the default 0.5). Reports the gain.

Tuned thresholds are saved to checkpoints/t1_thresholds.json for use at
test time (legitimate: tuned on val, applied to test).
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch
import yaml
from tqdm import tqdm
from sklearn.metrics import f1_score


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/ckpt_best.pt")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--val-file", default="data/processed/val.jsonl")
    p.add_argument("--cache-graphs", default="data/processed/graph_cache")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="checkpoints/t1_thresholds.json")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    from src.data.collector import load_prepared_jsonl
    from src.data.schema import VULN_LABEL_NAMES
    from src.graph.builder import GraphPipeline
    from src.graph.pruner import TFIDFPruner
    from src.data.dataset import ContractDataset, collate_fn
    from src.model.detector import SCDetector
    from torch.utils.data import DataLoader
    import pickle

    val = load_prepared_jsonl(args.val_file)

    pruner = TFIDFPruner(max_nodes=cfg["graph"]["max_nodes"])
    pp = "checkpoints/pruner.pkl"
    if os.path.exists(pp):
        with open(pp, "rb") as f:
            pruner.load_state_dict(pickle.load(f))
    pipeline = GraphPipeline(pruner=pruner)

    ds = ContractDataset(val, pipeline, cache_dir=args.cache_graphs)
    loader = DataLoader(ds, batch_size=cfg["training"]["batch_size"],
                        shuffle=False, collate_fn=collate_fn, num_workers=2)

    model = SCDetector.load_checkpoint(args.checkpoint, map_location=args.device)
    model.encoder.projection.to(args.device)
    model.rgcn.to(args.device); model.fusion.to(args.device); model.heads.to(args.device)
    model.eval()

    # Collect T1 sigmoid probs + targets over val
    all_probs, all_tgts = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="val"):
            graph = batch["graph"].to(args.device)
            gb = batch["graph_batch"]
            if gb is not None: gb = gb.to(args.device)
            out = model(source_texts=batch["source_texts"], graph_data=graph,
                        graph_batch=gb, tabular=batch["tabular"].to(args.device))
            probs = torch.sigmoid(out.t1_logits).cpu().numpy()
            tgts = batch["t1_targets"].numpy()
            for p, t in zip(probs, tgts):
                if t[0] == -1:   # not a T1 sample
                    continue
                all_probs.append(p); all_tgts.append(t)

    P = np.array(all_probs); T = np.array(all_tgts).astype(int)
    print(f"\nT1 val samples: {len(P)}")

    # Baseline @ 0.5
    pred_05 = (P >= 0.5).astype(int)
    f1_05 = f1_score(T, pred_05, average="macro", zero_division=0)
    print(f"Macro-F1 @ fixed 0.5: {f1_05:.4f}")

    # Per-class optimal thresholds
    thresholds, per_class = [], []
    grid = np.arange(0.05, 0.95, 0.02)
    for c in range(P.shape[1]):
        best_t, best_f1 = 0.5, 0.0
        for t in grid:
            f1 = f1_score(T[:, c], (P[:, c] >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thresholds.append(round(float(best_t), 3))
        per_class.append(best_f1)

    pred_tuned = np.zeros_like(pred_05)
    for c, t in enumerate(thresholds):
        pred_tuned[:, c] = (P[:, c] >= t).astype(int)
    f1_tuned = f1_score(T, pred_tuned, average="macro", zero_division=0)

    print(f"Macro-F1 @ tuned thresholds: {f1_tuned:.4f}  (+{f1_tuned-f1_05:.4f})\n")
    print("Per-class (name: thr -> F1):")
    for name, t, f1 in zip(VULN_LABEL_NAMES, thresholds, per_class):
        print(f"  {name:18s}: {t:.2f} -> {f1:.4f}")

    with open(args.out, "w") as f:
        json.dump({"thresholds": thresholds, "class_names": VULN_LABEL_NAMES,
                   "f1_fixed_0.5": f1_05, "f1_tuned": f1_tuned}, f, indent=2)
    print(f"\nSaved thresholds → {args.out}")


if __name__ == "__main__":
    main()
