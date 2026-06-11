#!/usr/bin/env python3.11
"""
Build the RAG knowledge base index from a directory of audit reports.
Usage:
  python scripts/build_rag_index.py \\
      --kb-dir data/rag_kb \\
      --index-dir data/rag_index \\
      --dense-model intfloat/e5-small-v2

Reports can be .json, .jsonl, or .txt files in kb-dir.
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--kb-dir", required=True, help="Directory with audit reports")
    p.add_argument("--index-dir", required=True, help="Output index directory")
    p.add_argument("--dense-model", default="intfloat/e5-small-v2")
    p.add_argument("--batch-size", type=int, default=32)
    return p.parse_args()


def main():
    args = parse_args()
    from src.rag.indexer import HybridIndexer, load_kb_from_dir

    docs = load_kb_from_dir(args.kb_dir)
    if not docs:
        print(f"No documents found in {args.kb_dir}")
        sys.exit(1)

    indexer = HybridIndexer(
        index_path=args.index_dir,
        dense_model_name=args.dense_model,
    )
    indexer.build(docs, batch_size=args.batch_size)
    print(f"Index built: {len(docs)} documents → {args.index_dir}")


if __name__ == "__main__":
    main()
