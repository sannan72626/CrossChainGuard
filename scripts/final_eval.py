#!/usr/bin/env python3.11
"""
Final held-out test evaluation (correct publication protocol):
  1. Tune per-class T1 thresholds on VAL
  2. Apply those frozen thresholds to TEST
  3. Report per-task test F1/P/R (T1 multi-label, T2/T3 single-label)
"""
import argparse, json, os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch, yaml
from tqdm import tqdm
from sklearn.metrics import f1_score, precision_score, recall_score


def collect(model, loader, device):
    """Return T1 probs/targets, and T2/T3 preds/labels."""
    t1_p, t1_t = [], []
    t2_p, t2_l, t3_p, t3_l = [], [], [], []
    with torch.no_grad():
        for b in tqdm(loader, desc="eval", leave=False):
            g = b["graph"].to(device)
            gb = b["graph_batch"]
            if gb is not None: gb = gb.to(device)
            out = model(source_texts=b["source_texts"], graph_data=g,
                        graph_batch=gb, tabular=b["tabular"].to(device))
            sp = torch.sigmoid(out.t1_logits).cpu().numpy()
            tt = b["t1_targets"].numpy()
            for p, t in zip(sp, tt):
                if t[0] != -1:
                    t1_p.append(p); t1_t.append(t.astype(int))
            for logits, store_p, lab, store_l in [
                (out.t2_logits, t2_p, b["t2_labels"], t2_l),
                (out.t3_logits, t3_p, b["t3_labels"], t3_l)]:
                pr = logits.argmax(-1).cpu().tolist()
                lb = lab.tolist()
                for p, l in zip(pr, lb):
                    if l != -1:
                        store_p.append(p); store_l.append(l)
    return (np.array(t1_p), np.array(t1_t),
            np.array(t2_p), np.array(t2_l), np.array(t3_p), np.array(t3_l))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/ckpt_best.pt")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--val-file", default="data/processed/val.jsonl")
    ap.add_argument("--test-file", default="data/processed/test.jsonl")
    ap.add_argument("--cache-graphs", default="data/processed/graph_cache")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="logs/final_test_results.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    from src.data.collector import load_prepared_jsonl
    from src.data.schema import VULN_LABEL_NAMES, HONEYPOT_LABEL_NAMES, BRIDGE_LABEL_NAMES
    from src.graph.builder import GraphPipeline
    from src.graph.pruner import TFIDFPruner
    from src.data.dataset import ContractDataset, collate_fn
    from src.model.detector import SCDetector
    from torch.utils.data import DataLoader

    pruner = TFIDFPruner(max_nodes=cfg["graph"]["max_nodes"])
    if os.path.exists("checkpoints/pruner.pkl"):
        pruner.load_state_dict(pickle.load(open("checkpoints/pruner.pkl", "rb")))
    pipe = GraphPipeline(pruner=pruner)

    def mk_loader(path):
        ds = ContractDataset(load_prepared_jsonl(path), pipe, cache_dir=args.cache_graphs)
        return DataLoader(ds, batch_size=cfg["training"]["batch_size"],
                          shuffle=False, collate_fn=collate_fn, num_workers=2)

    model = SCDetector.load_checkpoint(args.checkpoint, map_location=args.device)
    model.encoder.projection.to(args.device); model.rgcn.to(args.device)
    model.fusion.to(args.device); model.heads.to(args.device); model.eval()

    # 1. VAL — tune T1 thresholds
    print("\n[1/2] Tuning T1 thresholds on VAL...")
    vp, vt, *_ = collect(model, mk_loader(args.val_file), args.device)
    grid = np.arange(0.05, 0.95, 0.02)
    thr = np.full(vp.shape[1], 0.5)
    for c in range(vp.shape[1]):
        best_t, best_f1 = 0.5, -1
        for t in grid:
            f1 = f1_score(vt[:, c], (vp[:, c] >= t).astype(int), zero_division=0)
            if f1 > best_f1: best_f1, best_t = f1, t
        thr[c] = best_t
    print("  Tuned thresholds:", {n: round(float(t),2) for n,t in zip(VULN_LABEL_NAMES, thr)})

    # 2. TEST — apply frozen thresholds
    print("\n[2/2] Evaluating on held-out TEST...")
    tp, tt, t2p, t2l, t3p, t3l = collect(model, mk_loader(args.test_file), args.device)

    # T1 multi-label @ frozen thresholds
    t1_pred = (tp >= thr[None, :]).astype(int)
    t1_f1 = f1_score(tt, t1_pred, average="macro", zero_division=0)
    t1_micro = f1_score(tt, t1_pred, average="micro", zero_division=0)
    t1_p = precision_score(tt, t1_pred, average="macro", zero_division=0)
    t1_r = recall_score(tt, t1_pred, average="macro", zero_division=0)
    t1_per = f1_score(tt, t1_pred, average=None, zero_division=0)

    def sl(p, l, names):
        if len(l) == 0: return None
        labs = list(range(len(names)))
        return (f1_score(l, p, labels=labs, average="macro", zero_division=0),
                precision_score(l, p, labels=labs, average="macro", zero_division=0),
                recall_score(l, p, labels=labs, average="macro", zero_division=0), len(l))

    t2 = sl(t2p, t2l, BRIDGE_LABEL_NAMES)
    t3 = sl(t3p, t3l, HONEYPOT_LABEL_NAMES)

    overall = np.mean([x for x in [t1_f1, t2[0] if t2 else None, t3[0] if t3 else None] if x is not None])

    print("\n" + "="*56)
    print("           HELD-OUT TEST SET RESULTS")
    print("="*56)
    print(f"  T1 Vulnerability (multi-label, n={len(tt)}):")
    print(f"     macro-F1={t1_f1:.4f}  micro-F1={t1_micro:.4f}  P={t1_p:.4f}  R={t1_r:.4f}")
    for n, v in zip(VULN_LABEL_NAMES, t1_per):
        print(f"       {n:18s}: F1={v:.4f}")
    if t2: print(f"  T2 Bridge (n={t2[3]}):    macro-F1={t2[0]:.4f}  P={t2[1]:.4f}  R={t2[2]:.4f}")
    if t3: print(f"  T3 Honeypot (n={t3[3]}):  macro-F1={t3[0]:.4f}  P={t3[1]:.4f}  R={t3[2]:.4f}")
    print(f"\n  OVERALL macro-F1: {overall:.4f}")
    print("="*56)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({
        "overall_macro_f1": float(overall),
        "t1": {"macro_f1": float(t1_f1), "micro_f1": float(t1_micro),
               "precision": float(t1_p), "recall": float(t1_r),
               "per_class": {n: float(v) for n, v in zip(VULN_LABEL_NAMES, t1_per)},
               "n": len(tt)},
        "t2": {"macro_f1": float(t2[0]), "precision": float(t2[1]), "recall": float(t2[2]), "n": t2[3]} if t2 else None,
        "t3": {"macro_f1": float(t3[0]), "precision": float(t3[1]), "recall": float(t3[2]), "n": t3[3]} if t3 else None,
        "t1_thresholds": {n: float(t) for n, t in zip(VULN_LABEL_NAMES, thr)},
    }, open(args.out, "w"), indent=2)
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
