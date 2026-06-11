#!/usr/bin/env bash
# Complete the ablation table on the RICH tree-sitter graphs.
# Already valid: slm_only (graph-independent, T1 0.7526), full=run-4.
# This adds: gnn_only (structure-only), t1_only (single-task).
set -e
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
CACHE=data/processed/graph_cache_ts
COMMON="--config config.yaml --train-file data/processed/train.jsonl \
  --val-file data/processed/val.jsonl --test-file data/processed/test.jsonl \
  --device cuda --cache-graphs $CACHE --no-rag --epochs 10"

run_variant () {
  local name="$1"; shift
  local ckpt="checkpoints/ablr_${name}"
  echo "================= ABLATION(rich): ${name}  ($@) ================="
  mkdir -p "$ckpt"; cp checkpoints/pruner.pkl "$ckpt/" 2>/dev/null || true
  $PY scripts/train.py $COMMON --checkpoint-dir "$ckpt" "$@" \
    2>&1 | grep -vE "UserWarning|import torch_geo|Stacktrace|undefined symbol|Loading weights|Token indices|Epoch [0-9]+:|DeprecationWarning" | tail -25
  $PY scripts/final_eval.py --checkpoint "$ckpt/ckpt_best.pt" --config config.yaml \
    --cache-graphs $CACHE --out "logs/ablations/${name}_rich.json" \
    2>&1 | grep -E "macro-F1|T2 Bridge|T3 Honeypot|OVERALL" | tail -6
}

mkdir -p logs/ablations
run_variant "gnn_only" --ablate gnn_only
run_variant "t1_only"  --t1-only
echo "=== RICH-GRAPH ABLATIONS COMPLETE ==="
