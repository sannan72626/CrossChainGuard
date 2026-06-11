# CrossChainGuard

**Lightweight Multi-Task Smart Contract Vulnerability & Honeypot Detection for IoT**

> IEEE Internet of Things Journal — Submission Package

CrossChainGuard is a unified deep-learning system that jointly screens smart contracts for three threat categories in a single forward pass: **vulnerability detection** (8 classes), **bridge exploit detection**, and **honeypot detection** — within the resource budget of commodity IoT gateway servers (3.84 GB VRAM, 65 ms latency).

---

## Results

| Task | Metric | Value |
|------|--------|-------|
| T1 — Vulnerability | Macro-F1 (3 seeds) | **0.747 ± 0.003** |
| T1 — Vulnerability | Micro-F1 | 0.822 |
| T2 — Bridge Exploit | Macro-F1 (honest split) | **0.688** |
| T3 — Honeypot | ROC-AUC | **0.9997** |
| T3 — Honeypot | Binary F1 | 0.926 (Precision = 1.000) |
| Inference latency | — | 65 ms @ 3.84 GB VRAM |
| Trainable parameters | — | 37.6 M (2.34% of 1.58 B) |

All numbers are from the held-out test set. Multi-seed variance (seeds 42, 123, 456) confirms T1 std = 0.003.

---

## Architecture

```
Solidity Source
      │
      ▼
① Source Prioritisation  (−38.5% tokens, +0.090 macro-F1)
      │              │
      ▼              ▼
② QLoRA SLM       ③ Tree-sitter + RGCN
  Qwen2.5-Coder      2-layer, 35 node types
  1.5B, 4-bit NF4    3 edge types → 128-d
  → 256-d enc_embed  graph_embed
      │              │
      └──────┬────────┘
             ▼
      ④ Feature Fusion
        LayerNorm(cat) → 384-d
             │
    ┌────────┼────────┐
    ▼        ▼        ▼
  T1 Head  T2 Head  T3 Head
  8-class  binary   9-class
  multi-   bridge   honeypot
  label    exploit
```

- **Encoder:** Qwen2.5-Coder-1.5B, QLoRA rank-32, α=64, 4-bit NF4, 7 target modules
- **RGCN:** 2 layers, node embed 64-d, hidden 128-d, global mean pool
- **Fusion:** `LayerNorm(cat(enc_embed[256], graph_embed[128]))` → 384-d
- **T3 branch:** +tabular 16-d → 32-d projection → 416-d fused
- **Loss:** Masked multi-task — each sample contributes only to its task head

---

## Repository Structure

```
CrossChainGuard/
├── src/
│   ├── model/          # detector.py, encoder.py, rgcn.py, fusion.py, heads.py, loss.py
│   ├── data/           # dataset.py, source_prioritizer.py, splitter.py, loaders
│   ├── graph/          # tree-sitter AST builder, schema
│   ├── training/       # trainer.py, evaluator.py
│   ├── inference/      # pipeline.py
│   ├── registry/       # PureChain on-chain audit registry client
│   ├── rag/            # BM25 + dense retrieval
│   └── fuzzing/        # Foundry / Medusa / Trident runners
├── scripts/
│   ├── train.py        # training entry point
│   ├── final_eval.py   # held-out test evaluation
│   ├── tune_thresholds.py
│   ├── bsc_zeroshot.py # cross-chain zero-shot transfer
│   ├── export_onnx.py  # edge deployment ONNX export
│   ├── generate_figures.py
│   └── audit.py        # single-contract inference + registry
├── logs/               # all result JSON files (T1/T2/T3, ablations, baselines, BSC)
├── figures/            # 9 paper figures (PDF + PNG)
├── paper/              # main.tex + references.bib + figure PDFs
├── notebooks/          # reproduce_inference.ipynb (Colab-compatible)
├── models/
│   └── lightweight_head.onnx  # 0.63 MB edge-deployable head
├── contracts/          # PureChain AuditRegistry.sol
├── tests/
├── config.yaml
├── requirements.txt
└── setup.sh
```

---

## Quick Start

### 1. Environment setup

```bash
bash setup.sh          # creates .venv, installs PyTorch + dependencies
source .venv/bin/activate
```

Or install manually:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. Download base model

```bash
python scripts/download_model.py   # downloads Qwen2.5-Coder-1.5B to models/
```

### 3. Prepare data

```bash
# Set your Etherscan V2 API key
export ETHERSCAN_API_KEY=your_key_here

python scripts/prepare_data.py     # downloads and preprocesses all three datasets
```

### 4. Train

```bash
python scripts/train.py --config config.yaml --seed 42
```

Resume from checkpoint:

```bash
python scripts/train.py --config config.yaml --resume checkpoints/ckpt_best.pt
```

### 5. Evaluate

```bash
# Tune per-class T1 thresholds on validation set
python scripts/tune_thresholds.py --checkpoint checkpoints/ckpt_best.pt

# Run held-out test evaluation
python scripts/final_eval.py --checkpoint checkpoints/ckpt_best.pt
```

### 6. Audit a single contract

```bash
python scripts/audit.py \
  --checkpoint checkpoints/ckpt_best.pt \
  --source path/to/contract.sol \
  --register          # optional: write verdict to PureChain registry
```

---

## Reproducing Key Results

All pre-computed result logs are in `logs/`. To reproduce figures from logs:

```bash
python scripts/generate_figures.py    # → figures/fig1–fig8
python scripts/generate_arch_figure.py
```

To reproduce the BSC zero-shot experiment:

```bash
export ETHERSCAN_API_KEY=your_key_here
python scripts/bsc_zeroshot.py --checkpoint checkpoints/ckpt_best.pt
```

The Colab notebook [`notebooks/reproduce_inference.ipynb`](notebooks/reproduce_inference.ipynb) walks through end-to-end inference without requiring local GPU.

---

## ONNX Edge Deployment

The fusion + task-head stack (not the 4-bit LLM encoder) is exported as a 0.63 MB ONNX model:

```bash
python scripts/export_onnx.py --checkpoint checkpoints/ckpt_best.pt
# → models/lightweight_head.onnx
```

```python
import onnxruntime as ort
sess = ort.InferenceSession("models/lightweight_head.onnx")
t1, t2, t3 = sess.run(None, {
    "enc_embed":   enc_embed,    # [B, 256] float32
    "graph_embed": graph_embed,  # [B, 128] float32
    "tabular":     tabular,      # [B,  16] float32
})
```

---

## Datasets

| Task | Source | Total | Train / Val / Test |
|------|--------|-------|--------------------|
| T1 Vulnerability | DIVE (Ethereum mainnet) | 23,012 | 16,108 / 3,452 / 3,452 |
| T2 Bridge Exploit | DeFiHackLabs (confound-free split) | 204 | 143 / 31 / 30 |
| T3 Honeypot | HoneyBadger | 1,292 | 836 / 148 / 308 |

Split strategy: zero-overlap address-based 70/15/15. Raw data is not included in this repository (4.6 GB); `scripts/prepare_data.py` downloads and processes it.

---

## On-Chain Audit Registry (PureChain)

Every verdict can be committed to a tamper-proof on-chain registry at zero gas cost:

| | |
|---|---|
| Contract | `0x99cDa2152BC7186ae416e956a3DEAe8D231a11d3` |
| Chain | PureChain (chain ID `900520900520`) |
| RPC | `https://purechainnode.com:8547` |
| Cost / audit | **$0.00** vs ~$13.65 on Ethereum @ 20 gwei |
| CO₂ / 24,690 audits | **~0.012 kg** vs ~148 kg on Ethereum |

See [`PURECHAIN.md`](PURECHAIN.md) for full details and limitations.

---

## Ablation Summary

| Configuration | T1 Macro-F1 |
|---|---|
| GNN-only (no SLM) | 0.578 |
| No source prioritisation | 0.662 |
| SLM-only (no RGCN) | 0.753 |
| Single-task T1 only | 0.750 |
| **CrossChainGuard (full)** | **0.751** |

Source prioritisation is the single largest lever (+0.090 macro-F1). RGCN is critical for T3 honeypot detection (+0.054 binary F1) but approximately neutral for T1.

---

## Baseline Comparison

| Method | T1 Macro-F1 | Trainable Params | VRAM |
|---|---|---|---|
| CodeBERT (full FT) | 0.589 | 124.7 M | ~8 GB |
| GraphCodeBERT (full FT) | 0.596 | 124.7 M | ~8 GB |
| **CrossChainGuard** | **0.751** | **37.6 M** | **3.84 GB** |

---

## Citation

```bibtex
@article{crosschainGuard2025,
  title   = {CrossChainGuard: Lightweight Multi-Task Smart Contract
             Vulnerability and Honeypot Detection for IoT},
  author  = {Anonymous},
  journal = {IEEE Internet of Things Journal},
  year    = {2025},
  note    = {Under review}
}
```

---

## License

This repository is released for research purposes. The PureChain registry contract is MIT licensed. Model weights are subject to the Qwen2.5 license.
