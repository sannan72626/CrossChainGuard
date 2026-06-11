#!/usr/bin/env bash
# Ablation study orchestrator. Trains the variants we still need, sequentially
# (GPU-bound), then evaluates each on the held-out test set for T1.
#
# Already available (no retrain):
#   FULL system          = run-3 (archive/run3_prioritized_*) test T1 macro 0.752
#   no prioritization    = run-2 (archive/run2_*)            test T1 macro 0.662
# This script adds:
#   slm_only   (no RGCN graph branch)
#   gnn_only   (no SLM encoder branch)
#   t1_only    (single-task; isolates multi-task benefit)
set -e
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
EPOCHS=8
COMMON="--config config.yaml --train-file data/processed/train.jsonl \
  --val-file data/processed/val.jsonl --test-file data/processed/test.jsonl \
  --device cuda --cache-graphs data/processed/graph_cache --no-rag --epochs $EPOCHS"

run_variant () {
  local name="$1"; shift
  local extra="$@"
  local ckpt="checkpoints/abl_${name}"
  echo "=================================================================="
  echo "ABLATION: ${name}   (flags: ${extra})"
  echo "=================================================================="
  mkdir -p "$ckpt"
  cp checkpoints/pruner.pkl "$ckpt/" 2>/dev/null || true
  $PY scripts/train.py $COMMON --checkpoint-dir "$ckpt" $extra \
    2>&1 | grep -vE "UserWarning|import torch_geo|Stacktrace|undefined symbol|Loading weights|Token indices|Epoch [0-9]+:" | tail -40
  echo "--- eval ${name} on TEST ---"
  $PY scripts/final_eval.py --checkpoint "$ckpt/ckpt_best.pt" --config config.yaml \
    --out "logs/ablations/${name}.json" \
    2>&1 | grep -vE "UserWarning|import torch_geo|Stacktrace|undefined symbol|Loading weights|Token indices|eval:" | grep -E "macro-F1|T1|T2|T3|OVERALL" | tail -8
}

mkdir -p logs/ablations
echo "Waiting for CodeBERT baseline to finish (GPU free)..."
until [ -f logs/baselines/codebert_t1.json ]; do sleep 30; done
echo "CodeBERT done. Starting ablations."

run_variant "slm_only"  --ablate slm_only
run_variant "gnn_only"  --ablate gnn_only
run_variant "t1_only"   --t1-only

echo "=== ALL ABLATIONS COMPLETE ==="
