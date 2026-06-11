#!/usr/bin/env python3
"""
BSC zero-shot cross-chain transfer experiment.

Steps:
  1. Parse DeFiHackLabs BSC PoC files → extract vulnerable contract addresses + exploit type
  2. Fetch source code from BscScan API (Etherscan V2, chainid=56)
  3. Build a labeled test set (T1 multi-label, based on exploit pattern)
  4. Run inference with run4 best checkpoint (ETH-trained, never saw BSC)
  5. Report zero-shot T1 macro/micro F1 → cross-chain generalization number
"""
import argparse, json, os, re, sys, time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DFLABS = ROOT / "data/raw/defihacklabs/DeFiHackLabs-main/src/test"
OUT_DIR = ROOT / "data/raw/bsc_zeroshot"
OUT_DIR.mkdir(exist_ok=True)

BSCSCAN_KEY = os.environ.get("ETHERSCAN_API_KEY", "")
BSCSCAN_URL = "https://api.etherscan.io/v2/api"

# Map exploit keywords in filename/comments → T1 vulnerability vector indices
# T1 order: reentrancy, access_control, arithmetic, unchecked_return,
#            denial_of_service, bad_randomness, front_running, time_manipulation
VULN_MAP = {
    "reentr":          [1,0,0,0,0,0,0,0],
    # flashloan exploits manipulate price oracles → integer/price arithmetic
    "flashloan":       [0,0,1,0,0,0,0,0],
    "flash.loan":      [0,0,1,0,0,0,0,0],
    "flash_loan":      [0,0,1,0,0,0,0,0],
    "price.*manip":    [0,0,1,0,0,0,0,0],
    "manipulat":       [0,0,1,0,0,0,0,0],
    "oracle":          [0,0,1,0,0,0,0,0],
    "overflow":        [0,0,1,0,0,0,0,0],
    "underflow":       [0,0,1,0,0,0,0,0],
    "integer":         [0,0,1,0,0,0,0,0],
    "swap.*attack":    [0,0,1,0,0,0,0,0],
    "mev":             [0,0,0,0,0,0,1,0],  # front_running
    "sandwich":        [0,0,0,0,0,0,1,0],
    "frontrun":        [0,0,0,0,0,0,1,0],
    "front.run":       [0,0,0,0,0,0,1,0],
    "access":          [0,1,0,0,0,0,0,0],
    "privilege":       [0,1,0,0,0,0,0,0],
    "permission":      [0,1,0,0,0,0,0,0],
    "ownership":       [0,1,0,0,0,0,0,0],
    "onlyowner":       [0,1,0,0,0,0,0,0],
    "unauthorized":    [0,1,0,0,0,0,0,0],
    "unchecked":       [0,0,0,1,0,0,0,0],
    "return.value":    [0,0,0,1,0,0,0,0],
    "dos":             [0,0,0,0,1,0,0,0],
    "denial":          [0,0,0,0,1,0,0,0],
}

ADDR_RE = re.compile(r'0x[0-9a-fA-F]{40}')
VULN_COMMENT_RE = re.compile(
    r'//\s*(?:Vulnerable Contract|@Contract address|Contract).*?(0x[0-9a-fA-F]{40})',
    re.IGNORECASE
)
BSC_FORK_RE = re.compile(r'createSelectFork\(["\']bsc["\']')


def guess_vuln_vector(filepath: str, source: str) -> list[int] | None:
    text = (filepath + " " + source[:2000]).lower()
    for pattern, vec in VULN_MAP.items():
        if re.search(pattern, text) and any(vec):
            return vec
    return None


def extract_bsc_pocs() -> list[dict]:
    """Walk DeFiHackLabs, find BSC PoCs, extract vulnerable contract addresses."""
    results = []
    sol_files = list(DFLABS.rglob("*.sol"))
    print(f"[BSC] Scanning {len(sol_files)} PoC files...")

    for path in sol_files:
        try:
            src = path.read_text(errors="replace")
        except Exception:
            continue

        # Must reference bsc (chain fork, bscscan, or BNB ecosystem tokens)
        if not re.search(r'bsc|bscscan|WBNB|BNB48|PancakeSwap|pancake', src, re.IGNORECASE):
            continue

        # Extract vulnerable contract address (prefer explicit "Vulnerable Contract" comment)
        vuln_addr = None
        m = VULN_COMMENT_RE.search(src)
        if m:
            vuln_addr = m.group(1)
        else:
            # Fall back to bscscan.com/address/ links (skip tx links)
            addr_links = re.findall(r'bscscan\.com/address/(0x[0-9a-fA-F]{40})', src)
            if addr_links:
                vuln_addr = addr_links[0]

        if not vuln_addr:
            continue

        vec = guess_vuln_vector(str(path), src)

        results.append({
            "file": str(path.relative_to(ROOT)),
            "address": vuln_addr,
            "t1_vector": vec,
            "name": path.stem,
        })

    print(f"[BSC] Found {len(results)} BSC PoCs with extractable addresses")
    return results


def fetch_source(address: str, retries: int = 3) -> str | None:
    """Fetch contract source from BscScan via Etherscan V2 API (chainid=56)."""
    for attempt in range(retries):
        try:
            r = requests.get(BSCSCAN_URL, params={
                "chainid": 56,
                "module": "contract",
                "action": "getsourcecode",
                "address": address,
                "apikey": BSCSCAN_KEY,
            }, timeout=15)
            data = r.json()
            if data.get("status") == "1" and data["result"]:
                src = data["result"][0].get("SourceCode", "")
                if src and src != "":
                    return src[:50000]  # cap at 50k chars
            return None
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                return None
    return None


def build_dataset(pocs: list[dict], max_fetch: int = 200) -> list[dict]:
    """Fetch sources and build samples."""
    cache_path = OUT_DIR / "source_cache.json"
    cache = {}
    if cache_path.exists():
        with open(cache_path) as f:
            cache = json.load(f)
        print(f"[BSC] Loaded {len(cache)} cached sources")

    samples = []
    fetched = 0
    skipped_no_src = 0
    skipped_no_label = 0

    for poc in pocs:
        addr = poc["address"]

        # Fetch source (cached)
        if addr not in cache:
            if fetched >= max_fetch:
                continue
            src = fetch_source(addr)
            cache[addr] = src
            fetched += 1
            time.sleep(0.22)  # 5 req/s BscScan free tier
            if fetched % 20 == 0:
                with open(cache_path, "w") as f:
                    json.dump(cache, f)
                print(f"  fetched {fetched} sources...")
        else:
            src = cache[addr]

        if not src:
            skipped_no_src += 1
            continue

        # Use provided vector or skip (don't guess blindly for T1 eval)
        vec = poc["t1_vector"]
        if vec is None:
            skipped_no_label += 1
            continue

        samples.append({
            "address": addr,
            "chain": "bsc",
            "task": "vuln",
            "source": src,
            "t1_vector": vec,
            "name": poc["name"],
        })

    # Save cache
    with open(cache_path, "w") as f:
        json.dump(cache, f)

    print(f"[BSC] Dataset: {len(samples)} labeled samples "
          f"(skipped: {skipped_no_src} no-source, {skipped_no_label} no-label)")
    return samples


def run_inference(samples: list[dict], checkpoint: str, device: str) -> dict:
    """Run run4 model on BSC samples and compute T1 F1."""
    import torch
    import numpy as np
    from sklearn.metrics import f1_score
    from src.model.detector import SCDetector
    import yaml

    with open(ROOT / "config.yaml") as f:
        cfg = yaml.safe_load(f)

    print(f"[BSC] Loading checkpoint {checkpoint}...")
    model = SCDetector.load_checkpoint(checkpoint)
    model.eval()

    # 4-bit bnb encoder is always on GPU; detect its actual device and align everything
    actual_device = next(model.encoder.base_model.parameters()).device
    model.encoder.projection.to(actual_device)
    model.rgcn.to(actual_device)
    model.fusion.to(actual_device)
    model.heads.to(actual_device)
    device = str(actual_device)
    print(f"[BSC] Inference device: {device}")

    from src.data.source_prioritizer import prioritize_source

    # run4 val-tuned per-class thresholds (from comprehensive eval)
    thresholds = [0.53, 0.33, 0.31, 0.57, 0.77, 0.83, 0.15, 0.53]

    all_preds = []
    all_targets = []

    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["encoder_name"])
    max_len = cfg["model"]["max_seq_len"]

    print(f"[BSC] Running inference on {len(samples)} BSC contracts...")
    with torch.no_grad():
        for s in samples:
            src = prioritize_source(s["source"])
            enc = tokenizer(src, max_length=max_len, truncation=True,
                            padding="max_length", return_tensors="pt")
            input_ids      = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            # Build minimal HeteroData (no graph for zero-shot — graph pipeline is ETH-tuned)
            # RGCN expects data["node"].x (long type-idx) and data["node"].attr (float [N,3])
            from torch_geometric.data import HeteroData

            empty_graph = HeteroData()
            empty_graph["node"].x    = torch.zeros(1, dtype=torch.long, device=device)
            empty_graph["node"].attr = torch.zeros(1, 3, device=device)

            tabular = torch.zeros(1, cfg["fusion"]["tabular_input_dim"]).to(device)

            out = model(
                source_texts=[s["source"]],
                graph_data=empty_graph,
                graph_batch=torch.zeros(1, dtype=torch.long).to(device),
                tabular=tabular,
            )

            probs = torch.sigmoid(out.t1_logits).squeeze(0).cpu().numpy()
            pred  = (probs >= np.array(thresholds)).astype(int)
            all_preds.append(pred)
            all_targets.append(np.array(s["t1_vector"]))

    all_preds   = np.array(all_preds)
    all_targets = np.array(all_targets)

    vuln_names = ["reentrancy","access_control","arithmetic","unchecked_return",
                  "denial_of_service","bad_randomness","front_running","time_manipulation"]

    # Only evaluate classes that have positives in this test set
    active = [i for i in range(8) if all_targets[:, i].sum() > 0]
    macro = f1_score(all_targets[:, active], all_preds[:, active], average="macro", zero_division=0)
    micro = f1_score(all_targets[:, active], all_preds[:, active], average="micro", zero_division=0)

    per_class = {}
    for i, name in enumerate(vuln_names):
        if i in active:
            f1 = f1_score(all_targets[:, i], all_preds[:, i], zero_division=0)
            per_class[name] = {"f1": round(f1, 4), "n_pos": int(all_targets[:, i].sum())}

    result = {
        "n_contracts": len(samples),
        "chain": "bsc",
        "model_trained_on": "eth_only",
        "t1_macro_f1": round(macro, 4),
        "t1_micro_f1": round(micro, 4),
        "active_classes": [vuln_names[i] for i in active],
        "per_class": per_class,
        "note": "Zero-shot cross-chain: model trained exclusively on ETH, evaluated on BSC exploit victims",
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/ckpt_best.pt")
    ap.add_argument("--out", default="logs/bsc_zeroshot_results.json")
    ap.add_argument("--max-fetch", type=int, default=150)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-inference", action="store_true",
                    help="Only build dataset, skip model inference")
    args = ap.parse_args()

    os.chdir(ROOT)

    # Step 1: extract PoC addresses
    pocs_path = OUT_DIR / "bsc_pocs.json"
    if pocs_path.exists():
        with open(pocs_path) as f:
            pocs = json.load(f)
        print(f"[BSC] Loaded {len(pocs)} cached PoC entries")
    else:
        pocs = extract_bsc_pocs()
        with open(pocs_path, "w") as f:
            json.dump(pocs, f, indent=2)

    # Step 2: build dataset (fetch sources)
    dataset_path = OUT_DIR / "bsc_dataset.jsonl"
    if dataset_path.exists():
        with open(dataset_path) as f:
            samples = [json.loads(l) for l in f]
        print(f"[BSC] Loaded {len(samples)} cached dataset samples")
    else:
        samples = build_dataset(pocs, max_fetch=args.max_fetch)
        with open(dataset_path, "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

    if not samples:
        print("[BSC] No samples — check BscScan API key or network")
        sys.exit(1)

    if args.skip_inference:
        print(f"[BSC] Dataset ready: {len(samples)} samples. Skipping inference.")
        return

    # Step 3: inference
    result = run_inference(samples, args.checkpoint, args.device)

    out_path = ROOT / args.out
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print("\n[BSC] Zero-shot result:")
    print(json.dumps(result, indent=2))
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
