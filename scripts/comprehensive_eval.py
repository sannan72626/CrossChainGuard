#!/usr/bin/env python3.11
"""
Comprehensive reviewer-grade evaluation.
Produces everything a referee expects:
  - Per-task confusion matrices
  - Per-class precision / recall / F1 / support
  - T3 binary honeypot ROC-AUC + PR-AUC
  - Macro AND micro F1
  - Bootstrap 95% confidence intervals on headline metrics
  - Efficiency: inference latency, VRAM, trainable params
  - Val/test gap table (transparency)

Outputs a JSON report + human-readable tables to logs/comprehensive_eval/.
"""
import argparse, json, os, sys, pickle, time
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch, yaml
from tqdm import tqdm
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             confusion_matrix, roc_auc_score, average_precision_score,
                             precision_recall_curve, roc_curve)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/ckpt_best.pt")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--val-file", default="data/processed/val.jsonl")
    p.add_argument("--test-file", default="data/processed/test.jsonl")
    p.add_argument("--cache-graphs", default="data/processed/graph_cache")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", default="logs/comprehensive_eval")
    return p.parse_args()


def collect(model, loader, device, measure_latency=False):
    t1p, t1t, t2p_logit, t2l, t3p_logit, t3l = [], [], [], [], [], []
    latencies = []
    with torch.no_grad():
        for b in tqdm(loader, desc="eval", leave=False):
            g = b["graph"].to(device)
            gb = b["graph_batch"]
            if gb is not None: gb = gb.to(device)
            if measure_latency and device == "cuda":
                torch.cuda.synchronize(); t0 = time.perf_counter()
            out = model(source_texts=b["source_texts"], graph_data=g,
                        graph_batch=gb, tabular=b["tabular"].to(device))
            if measure_latency and device == "cuda":
                torch.cuda.synchronize()
                latencies.append((time.perf_counter()-t0)/len(b["source_texts"])*1000)
            t1prob = torch.sigmoid(out.t1_logits).cpu().numpy()
            tt = b["t1_targets"].numpy()
            for p, t in zip(t1prob, tt):
                if t[0] != -1: t1p.append(p); t1t.append(t.astype(int))
            for logits, store, lab, sl in [
                (out.t2_logits, t2p_logit, b["t2_labels"], t2l),
                (out.t3_logits, t3p_logit, b["t3_labels"], t3l)]:
                sm = torch.softmax(logits, -1).cpu().numpy()
                lb = lab.tolist()
                for p, l in zip(sm, lb):
                    if l != -1: store.append(p); sl.append(l)
    return (np.array(t1p), np.array(t1t), np.array(t2p_logit), np.array(t2l),
            np.array(t3p_logit), np.array(t3l), latencies)


def bootstrap_ci(y_true, y_pred, metric_fn, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    N = len(y_true); scores = []
    for _ in range(n):
        idx = rng.integers(0, N, N)
        try: scores.append(metric_fn(y_true[idx], y_pred[idx]))
        except Exception: pass
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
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
    def mk(path):
        ds = ContractDataset(load_prepared_jsonl(path), pipe, cache_dir=args.cache_graphs)
        return DataLoader(ds, batch_size=cfg["training"]["batch_size"], shuffle=False,
                          collate_fn=collate_fn, num_workers=2)

    model = SCDetector.load_checkpoint(args.checkpoint, map_location=args.device)
    model.encoder.projection.to(args.device); model.rgcn.to(args.device)
    model.fusion.to(args.device); model.heads.to(args.device); model.eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # VAL — tune T1 thresholds
    vp, vt, *_ = collect(model, mk(args.val_file), args.device)
    grid = np.arange(0.05, 0.95, 0.02)
    thr = np.full(vp.shape[1], 0.5)
    for c in range(vp.shape[1]):
        bt, bf = 0.5, -1
        for t in grid:
            f = f1_score(vt[:, c], (vp[:, c] >= t).astype(int), zero_division=0)
            if f > bf: bf, bt = f, t
        thr[c] = bt
    val_t1_macro = f1_score(vt, (vp >= thr[None,:]).astype(int), average="macro", zero_division=0)

    # TEST — apply frozen thresholds, measure latency
    tp, tt, t2sm, t2l, t3sm, t3l, lat = collect(model, mk(args.test_file), args.device, measure_latency=True)

    report = {"trainable_params": n_params,
              "inference_latency_ms": {"mean": float(np.mean(lat)), "p50": float(np.median(lat)),
                                       "p90": float(np.percentile(lat,90))} if lat else None,
              "vram_inference_gb": round(torch.cuda.max_memory_allocated()/1e9,2) if args.device=="cuda" else None}

    lines = ["="*64, "COMPREHENSIVE EVALUATION REPORT", "="*64]
    lines.append(f"Trainable params: {n_params:,} ({n_params/1.58e9*100:.2f}% of 1.58B model)")
    if lat: lines.append(f"Inference latency: mean={np.mean(lat):.1f}ms  p90={np.percentile(lat,90):.1f}ms")
    if args.device=="cuda": lines.append(f"Peak VRAM (inference): {torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    # ── T1 multi-label ────────────────────────────────────────────────────────
    t1_pred = (tp >= thr[None,:]).astype(int)
    t1_macro = f1_score(tt, t1_pred, average="macro", zero_division=0)
    t1_micro = f1_score(tt, t1_pred, average="micro", zero_division=0)
    ci_lo, ci_hi = bootstrap_ci(tt, t1_pred, lambda a,b: f1_score(a,b,average="micro",zero_division=0))
    lines += ["", "─"*64, f"T1 VULNERABILITY (multi-label, n={len(tt)})", "─"*64,
              f"  macro-F1={t1_macro:.4f}  micro-F1={t1_micro:.4f}  [95% CI micro: {ci_lo:.3f}-{ci_hi:.3f}]",
              f"  val macro-F1={val_t1_macro:.4f}  ->  test macro-F1={t1_macro:.4f}  (gap {val_t1_macro-t1_macro:+.4f})",
              "  Per-class:  name                P      R      F1     support   AUC"]
    t1_report = {}
    for c, name in enumerate(VULN_LABEL_NAMES):
        yc, pc = tt[:,c], t1_pred[:,c]
        P = precision_score(yc,pc,zero_division=0); R = recall_score(yc,pc,zero_division=0)
        F = f1_score(yc,pc,zero_division=0); sup = int(yc.sum())
        try: auc = roc_auc_score(yc, tp[:,c]) if 0<yc.sum()<len(yc) else float("nan")
        except Exception: auc = float("nan")
        lines.append(f"     {name:20s} {P:.3f}  {R:.3f}  {F:.3f}   {sup:5d}    {auc:.3f}")
        t1_report[name] = {"P":float(P),"R":float(R),"F1":float(F),"support":sup,
                           "auc":float(auc) if not np.isnan(auc) else None,"threshold":float(thr[c])}
    report["t1"] = {"macro_f1":float(t1_macro),"micro_f1":float(t1_micro),
                    "micro_ci95":[ci_lo,ci_hi],"val_macro_f1":float(val_t1_macro),
                    "per_class":t1_report}

    # ── T2 bridge ─────────────────────────────────────────────────────────────
    if len(t2l)>0:
        t2_pred = t2sm.argmax(1)
        cm = confusion_matrix(t2l, t2_pred, labels=[0,1])
        t2_f1 = f1_score(t2l,t2_pred,average="macro",zero_division=0)
        lines += ["", "─"*64, f"T2 BRIDGE (n={len(t2l)})", "─"*64,
                  f"  macro-F1={t2_f1:.4f}",
                  f"  Confusion [rows=true clean/exploit, cols=pred]:",
                  f"     clean:   TN={cm[0,0]:4d}  FP={cm[0,1]:4d}",
                  f"     exploit: FN={cm[1,0]:4d}  TP={cm[1,1]:4d}",
                  "  NOTE: positives=DeFiHackLabs PoC scripts, negatives=production bridge",
                  "        contracts. High F1 partly reflects structural (PoC vs production)",
                  "        separation, not purely vuln-vs-safe. See limitations."]
        report["t2"] = {"macro_f1":float(t2_f1),"confusion":cm.tolist(),
                        "caveat":"positives=PoC scripts vs negatives=production; structural confound"}

    # ── T3 honeypot: binary detection + multiclass ────────────────────────────
    if len(t3l)>0:
        t3_pred = t3sm.argmax(1)
        # multiclass
        t3_macro = f1_score(t3l,t3_pred,labels=list(range(9)),average="macro",zero_division=0)
        # binary honeypot vs not
        bt = (t3l>=1).astype(int); bp = (t3_pred>=1).astype(int)
        # binary score = 1 - P(non_honeypot)
        bscore = 1 - t3sm[:,0]
        bf1 = f1_score(bt,bp,zero_division=0)
        bP = precision_score(bt,bp,zero_division=0); bR = recall_score(bt,bp,zero_division=0)
        try: roc_auc = roc_auc_score(bt, bscore); pr_auc = average_precision_score(bt, bscore)
        except Exception: roc_auc=pr_auc=float("nan")
        cm = confusion_matrix(bt,bp,labels=[0,1])
        ci_lo,ci_hi = bootstrap_ci(bt,bp,lambda a,b: f1_score(a,b,zero_division=0))
        lines += ["", "─"*64, f"T3 HONEYPOT (n={len(t3l)})", "─"*64,
                  f"  BINARY detection (honeypot vs not):",
                  f"     F1={bf1:.4f} [95% CI {ci_lo:.3f}-{ci_hi:.3f}]  P={bP:.4f}  R={bR:.4f}",
                  f"     ROC-AUC={roc_auc:.4f}  PR-AUC={pr_auc:.4f}",
                  f"     Confusion: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}",
                  f"  8-way typing macro-F1={t3_macro:.4f} (rare types have <10 test samples)",
                  "  Per-type test support:"]
        for c,name in enumerate(HONEYPOT_LABEL_NAMES):
            sup = int((t3l==c).sum())
            if sup>0: lines.append(f"     {name:26s}: n={sup}")
        report["t3"] = {"binary_f1":float(bf1),"binary_ci95":[ci_lo,ci_hi],
                        "binary_precision":float(bP),"binary_recall":float(bR),
                        "roc_auc":float(roc_auc),"pr_auc":float(pr_auc),
                        "binary_confusion":cm.tolist(),"multiclass_macro_f1":float(t3_macro)}
        # Save ROC + PR curve points for plotting
        try:
            fpr,tprc,_ = roc_curve(bt,bscore); prec,rec,_ = precision_recall_curve(bt,bscore)
            json.dump({"roc":{"fpr":fpr.tolist(),"tpr":tprc.tolist()},
                       "pr":{"precision":prec.tolist(),"recall":rec.tolist()}},
                      open(f"{args.out_dir}/t3_curves.json","w"))
        except Exception: pass

    overall = np.mean([t1_micro, t2_f1 if len(t2l)>0 else None, bf1 if len(t3l)>0 else None])
    lines += ["", "="*64, f"  OVERALL (T1 micro, T2 macro, T3 binary): {overall:.4f}", "="*64]
    report["overall"] = float(overall)

    text = "\n".join(lines)
    print(text)
    open(f"{args.out_dir}/report.txt","w").write(text)
    json.dump(report, open(f"{args.out_dir}/report.json","w"), indent=2)
    print(f"\nSaved → {args.out_dir}/report.txt and report.json")


if __name__ == "__main__":
    main()
