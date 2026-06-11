#!/usr/bin/env python3.11
"""
Download encoder model to a local directory.
After running this, set encoder_name in config.yaml to the local path.

Usage:
  python scripts/download_model.py                          # Qwen2.5-Coder-1.5B (default)
  python scripts/download_model.py --model codebert        # CodeBERT (baseline)
  python scripts/download_model.py --model graphcodebert   # GraphCodeBERT (baseline)
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

MODELS = {
    "qwen": {
        "hf_id": "Qwen/Qwen2.5-Coder-1.5B",
        "local_dir": "models/qwen2.5-coder-1.5b",
        "hidden_dim": 1536,
        "description": "Primary model (paper spec)",
    },
    "phi3": {
        "hf_id": "microsoft/Phi-3-mini-4k-instruct",
        "local_dir": "models/phi-3-mini-3.8b",
        "hidden_dim": 3072,
        "description": "Alternative (larger)",
    },
    "codebert": {
        "hf_id": "microsoft/codebert-base",
        "local_dir": "models/codebert-base",
        "hidden_dim": 768,
        "description": "Baseline for comparison",
    },
    "graphcodebert": {
        "hf_id": "microsoft/graphcodebert-base",
        "local_dir": "models/graphcodebert-base",
        "hidden_dim": 768,
        "description": "Baseline for comparison",
    },
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        default="qwen",
        choices=list(MODELS.keys()),
        help="Which model to download (default: qwen)",
    )
    p.add_argument(
        "--hf-token", default="",
        help="HuggingFace token (needed for gated models)",
    )
    return p.parse_args()


def download(model_key: str, hf_token: str = "") -> str:
    info = MODELS[model_key]
    local_dir = info["local_dir"]
    hf_id = info["hf_id"]

    os.makedirs(local_dir, exist_ok=True)

    # Check if already downloaded
    if os.path.exists(os.path.join(local_dir, "config.json")):
        print(f"[Download] Already exists at {local_dir} — skipping download")
        return local_dir

    print(f"[Download] {hf_id} → {local_dir}")
    print(f"[Download] Description: {info['description']}")

    from transformers import AutoTokenizer, AutoModel

    kwargs = {"trust_remote_code": True}
    if hf_token:
        kwargs["token"] = hf_token

    print("[Download] Downloading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(hf_id, **kwargs)
    tokenizer.save_pretrained(local_dir)
    print(f"[Download] Tokenizer saved to {local_dir}")

    print("[Download] Downloading model weights (this may take a few minutes)...")
    model = AutoModel.from_pretrained(hf_id, **kwargs)
    model.save_pretrained(local_dir)
    print(f"[Download] Model saved to {local_dir}")

    # Write a quick info file
    import json
    with open(os.path.join(local_dir, "sc_detector_info.json"), "w") as f:
        json.dump({
            "hf_id": hf_id,
            "hidden_dim": info["hidden_dim"],
            "local_dir": local_dir,
        }, f, indent=2)

    print(f"\n[Download] Done. Update config.yaml:")
    print(f"  encoder_name: {local_dir}")
    print(f"  encoder_hidden_dim: {info['hidden_dim']}")
    return local_dir


def update_config(local_dir: str, hidden_dim: int, config_path: str = "config.yaml") -> None:
    import yaml

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    cfg["model"]["encoder_name"] = local_dir
    cfg["model"]["encoder_hidden_dim"] = hidden_dim

    with open(config_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

    print(f"[Download] config.yaml updated: encoder_name = {local_dir}")


def main():
    args = parse_args()
    info = MODELS[args.model]
    local_dir = download(args.model, hf_token=args.hf_token)
    update_config(local_dir, info["hidden_dim"])
    print("\n[Download] Ready to train:")
    print(f"  python scripts/train.py --config config.yaml ...")


if __name__ == "__main__":
    main()
