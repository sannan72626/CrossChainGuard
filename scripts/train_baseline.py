#!/usr/bin/env python3.11
"""
Baseline: a standard code language model fine-tuned for T1 multi-label
vulnerability detection on the SAME zero-overlap split, SAME metrics, SAME
val-tuned thresholds. This is the fair "what does a published encoder do"
reference (GraphCodeBERT = Peculiar-style, CodeBERT).

Baseline = encoder (full fine-tune) + mean-pool + Linear(hidden->8) + BCE.
NO RGCN, NO multi-task, NO source prioritization — those are OUR contributions,
so the delta vs. this baseline attributes them.

Usage:
  python scripts/train_baseline.py --encoder models/graphcodebert-base --tag graphcodebert
  python scripts/train_baseline.py --encoder models/codebert-base       --tag codebert
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


class T1TextDataset(Dataset):
    """T1-only contracts: (source_code, 8-dim multilabel vector)."""
    def __init__(self, path):
        self.items = []
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                if d.get("t1_vector") is not None and d["t1_vector"][0] != -1:
                    self.items.append((d["source_code"], d["t1_vector"]))
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]


class BaselineClassifier(nn.Module):
    def __init__(self, encoder_name, n_classes=8, max_len=512):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(encoder_name)
        self.enc = AutoModel.from_pretrained(encoder_name)
        h = self.enc.config.hidden_size
        self.head = nn.Linear(h, n_classes)
        self.max_len = max_len

    def forward(self, texts, device):
        e = self.tok(texts, return_tensors="pt", padding=True, truncation=True,
                     max_length=self.max_len).to(device)
        out = self.enc(**e).last_hidden_state            # [B,L,H]
        mask = e["attention_mask"].unsqueeze(-1)
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.head(pooled)


def collate(batch):
    texts = [b[0] for b in batch]
    y = torch.tensor([b[1] for b in batch], dtype=torch.float)
    return texts, y


@torch.no_grad()
def predict(model, loader, device):
    model.eval(); P, Y = [], []
    for texts, y in tqdm(loader, desc="eval", leave=False):
        logits = model(texts, device)
        P.append(torch.sigmoid(logits).cpu().numpy()); Y.append(y.numpy())
    return np.vstack(P), np.vstack(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--train-file", default="data/processed/train.jsonl")
    ap.add_argument("--val-file", default="data/processed/val.jsonl")
    ap.add_argument("--test-file", default="data/processed/test.jsonl")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="logs/baselines")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from src.data.schema import VULN_LABEL_NAMES
    tr = DataLoader(T1TextDataset(args.train_file), batch_size=args.batch_size,
                    shuffle=True, collate_fn=collate, num_workers=2)
    va = DataLoader(T1TextDataset(args.val_file), batch_size=args.batch_size,
                    shuffle=False, collate_fn=collate, num_workers=2)
    te = DataLoader(T1TextDataset(args.test_file), batch_size=args.batch_size,
                    shuffle=False, collate_fn=collate, num_workers=2)
    print(f"[{args.tag}] train={len(tr.dataset)} val={len(va.dataset)} test={len(te.dataset)}")

    model = BaselineClassifier(args.encoder, max_len=args.max_len).to(args.device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.tag}] trainable params: {n_params:,} (full fine-tune)")

    # pos_weight from train (same recipe as our system, for fairness)
    pos = np.zeros(8); neg = np.zeros(8)
    for _, y in tr.dataset.items:
        a = np.array(y); pos += a; neg += (1 - a)
    pw = torch.tensor(np.clip(neg / np.clip(pos, 1, None), 1, 20), dtype=torch.float, device=args.device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=args.device == "cuda")

    best_val, best_state = -1, None
    for ep in range(1, args.epochs + 1):
        model.train(); tot = 0
        for texts, y in tqdm(tr, desc=f"[{args.tag}] ep{ep}", leave=False):
            y = y.to(args.device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=args.device == "cuda"):
                loss = lossf(model(texts, args.device), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item()
        # val macro-F1 @ 0.5 for model selection
        vp, vy = predict(model, va, args.device)
        vf1 = f1_score(vy, (vp >= 0.5).astype(int), average="macro", zero_division=0)
        print(f"[{args.tag}] ep{ep} loss={tot/len(tr):.4f} val_macroF1={vf1:.4f}")
        if vf1 > best_val:
            best_val = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)

    # Tune per-class thresholds on VAL, apply to TEST (same protocol as ours)
    vp, vy = predict(model, va, args.device)
    grid = np.arange(0.05, 0.95, 0.02); thr = np.full(8, 0.5)
    for c in range(8):
        bt, bf = 0.5, -1
        for t in grid:
            f = f1_score(vy[:, c], (vp[:, c] >= t).astype(int), zero_division=0)
            if f > bf: bf, bt = f, t
        thr[c] = bt

    tp, ty = predict(model, te, args.device)
    pred = (tp >= thr[None, :]).astype(int)
    macro = f1_score(ty, pred, average="macro", zero_division=0)
    micro = f1_score(ty, pred, average="micro", zero_division=0)
    per = {}
    for c, n in enumerate(VULN_LABEL_NAMES):
        try: auc = roc_auc_score(ty[:, c], tp[:, c]) if 0 < ty[:, c].sum() < len(ty) else None
        except Exception: auc = None
        per[n] = {"f1": float(f1_score(ty[:, c], pred[:, c], zero_division=0)),
                  "support": int(ty[:, c].sum()), "auc": float(auc) if auc else None}

    print(f"\n[{args.tag}] TEST  macro-F1={macro:.4f}  micro-F1={micro:.4f}")
    for n, v in per.items():
        print(f"    {n:18s} F1={v['f1']:.3f} (n={v['support']})")

    res = {"tag": args.tag, "encoder": args.encoder, "trainable_params": n_params,
           "test_macro_f1": float(macro), "test_micro_f1": float(micro), "per_class": per}
    json.dump(res, open(f"{args.out}/{args.tag}_t1.json", "w"), indent=2)
    print(f"[{args.tag}] saved -> {args.out}/{args.tag}_t1.json")


if __name__ == "__main__":
    main()
