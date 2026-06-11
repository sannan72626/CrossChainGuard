#!/usr/bin/env python3.11
"""
Pre-extract rich tree-sitter graphs for all samples into a new cache dir,
in parallel on CPU (runs alongside GPU jobs). The retrain then reads this cache.
"""
import argparse, json, os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def build_one(args):
    cid, chain, src, cache_dir = args
    out = Path(cache_dir) / f"{cid}.pkl"
    if out.exists():
        return 0
    from src.graph.builder import GraphPipeline, build_hetero_graph
    from src.graph.extractor_treesitter import TreeSitterEVMExtractor
    from src.graph.extractor_solana import SolanaExtractor
    try:
        if chain in ("eth", "bsc", "ethereum", "binance"):
            raw = TreeSitterEVMExtractor().extract(src, chain=chain)
        else:
            raw = SolanaExtractor().extract(src)
        g = build_hetero_graph(raw, pruner=None)   # prune later at train time
        with open(out, "wb") as f:
            pickle.dump(g, f)
        return 1
    except Exception:
        return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="data/processed/graph_cache_ts")
    ap.add_argument("--files", nargs="+",
                    default=["data/processed/train.jsonl", "data/processed/val.jsonl",
                             "data/processed/test.jsonl"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)

    seen = set(); jobs = []
    for fp in args.files:
        for line in open(fp):
            d = json.loads(line)
            cid = d["contract_id"]
            if cid in seen:
                continue
            seen.add(cid)
            jobs.append((cid, d["chain"], d["source_code"], args.cache_dir))
    print(f"[extract] {len(jobs)} unique contracts -> {args.cache_dir} ({args.workers} workers)")

    done = ok = fail = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in as_completed([ex.submit(build_one, j) for j in jobs]):
            v = r.result(); done += 1
            if v == 1: ok += 1
            elif v == -1: fail += 1
            if done % 1000 == 0:
                print(f"  {done}/{len(jobs)}  built={ok} cached={done-ok-fail} fail={fail}")
    print(f"[extract] DONE built={ok} fail={fail} total={done}")


if __name__ == "__main__":
    main()
