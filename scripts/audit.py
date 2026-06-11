#!/usr/bin/env python3.11
"""
CLI audit tool — single-contract entry point.
Usage:
  python scripts/audit.py --contract path/to/Contract.sol \\
      --chain eth \\
      --checkpoint checkpoints/ckpt_best.pt \\
      --config config.yaml \\
      [--fuzz] [--register] [--rag-index data/rag_index]

Output: JSON verdict to stdout + optional Purechain registration.
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch


def parse_args():
    p = argparse.ArgumentParser(description="Audit a smart contract for vulnerabilities and honeypots")
    p.add_argument("--contract", required=True, help="Path to .sol or .rs source file")
    p.add_argument("--chain", required=True, choices=["eth", "bsc", "solana"])
    p.add_argument("--checkpoint", required=True, help="Path to model checkpoint .pt")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--rag-index", default=None)
    p.add_argument("--fuzz", action="store_true", help="Enable dynamic fuzzing confirmation")
    p.add_argument("--register", action="store_true", help="Write result to Purechain registry")
    p.add_argument("--address", default="", help="On-chain contract address (optional)")
    p.add_argument("--rpc-url", default=None, help="RPC URL for fork-based fuzzing")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", default=None, help="Path to write JSON output (default: stdout)")
    return p.parse_args()


def main():
    args = parse_args()

    source_path = os.path.abspath(args.contract)
    if not os.path.exists(source_path):
        print(f"Error: file not found: {source_path}", file=sys.stderr)
        sys.exit(1)

    with open(source_path) as f:
        source_code = f.read()

    from src.inference.pipeline import InferencePipeline

    print(f"[Audit] Loading model from {args.checkpoint}...", file=sys.stderr)
    pipeline = InferencePipeline.from_checkpoint(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        rag_index_path=args.rag_index,
        device=args.device,
        fuzz=args.fuzz,
        rpc_url=args.rpc_url,
        register=args.register,
    )

    print(f"[Audit] Auditing {source_path} (chain={args.chain})...", file=sys.stderr)
    verdict = pipeline.audit(
        source_code=source_code,
        chain=args.chain,
        address=args.address,
        contract_id=os.path.basename(source_path),
        fuzz=args.fuzz,
        register=args.register,
    )

    result = {
        "contract": source_path,
        "chain": verdict.chain,
        "task": verdict.task,
        "static_label": verdict.static_label,
        "confidence": round(verdict.static_confidence, 4),
        "final_label": verdict.final_label or verdict.static_label,
        "fuzz_confirmed": verdict.confirmed if verdict.was_fuzzed else None,
        "fuzz_tool": verdict.fuzz_result.tool if verdict.was_fuzzed else None,
        "explanation": verdict.explanation,
    }

    output_str = json.dumps(result, indent=2)
    if args.output:
        with open(args.output, "w") as f:
            f.write(output_str)
        print(f"[Audit] Result written to {args.output}", file=sys.stderr)
    else:
        print(output_str)


if __name__ == "__main__":
    main()
