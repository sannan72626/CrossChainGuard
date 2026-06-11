# Purechain Audit Registry — Systems Contribution & ESG Result

A verifiable, tamper-proof, **zero-gas** on-chain registry for detector verdicts,
layered on top of the ML detector. Framed strictly as append-only **storage**
(not a competing auditor): the detector produces the verdict; Purechain provides
trustless provenance.

## What is deployed (live, real)

| | |
|---|---|
| Chain | Purechain — zero-gas EVM L1, chainId **900520900520**, RPC `https://purechainnode.com:8547` |
| Registry contract | **`0x99cDa2152BC7186ae416e956a3DEAe8D231a11d3`** (`contracts/AuditRegistry.sol`) |
| Sepolia mirror (for comparison) | `0xed7e83e1e1b8201c208bbb051bf113bf915ecdd0` |
| On-chain fields | code hash (keccak/sha3), task, verdict, confidence×1000, model version, IPFS CID, timestamp |
| Off-chain | full report (IPFS), source, graphs, embeddings |

Verified end-to-end: deploy → store verdict → **read back & match** (trustless
verification works — anyone re-hashes a contract and reads its verdict without
trusting the auditor).

## Purechain vs Ethereum (real head-to-head)

Both registries were really deployed and written to. Gas is identical (same
bytecode/EVM); the differences are price, latency, and funding.

| Metric | Purechain | Ethereum (PoS) |
|---|---:|---:|
| Deploy gas (measured) | 1,269,830 | 1,270,186 |
| Store gas / write (measured) | 227,476 | 227,476 |
| Gas price | 0 (zero-gas) | market |
| Account balance required | 0 | funded |
| Write confirmation latency | **< 1 s** | ~minutes |
| USD cost / write @ 20 gwei (ETH $3000) | **$0.00** | $13.65 |
| USD cost / write @ 100 gwei | **$0.00** | $68.24 |
| **Full corpus (24,690 audits) @ 20 gwei** | **$0.00** | **~$336,983** |
| Full corpus @ 100 gwei | $0.00 | ~$1,684,915 |
| CO₂ — full corpus | **~0.012 kg** | ~148 kg |

The per-write storage cost is dominated by SSTORE (~227k gas), so committing a
full 24,690-contract audit registry to Ethereum mainnet would cost **hundreds of
thousands of dollars** at typical gas — versus **$0** on Purechain. This is the
core motivation for the zero-gas registry.

## ESG result (CarbonFootprintTracker)

purechainlib's `CarbonFootprintTracker` reports **~0.0005 gCO₂ per write** on
Purechain. The full 24,690-audit registry is logged at **~0.012 kg CO₂ total**.
Headline: *"A complete, independently-verifiable audit registry of 24,690
contracts, committed at $0 cost and ~0.012 kg CO₂."*

### CO₂ / cost assumptions (stated for the paper)
- Ethereum PoS ≈ 6 gCO₂/write (post-merge, ~15 Wh/tx, ~0.4 kgCO₂/kWh grid;
  cited range 3–10 gCO₂). Purechain measured via CarbonFootprintTracker.
- USD at ETH = $3000 and the stated gas price; Sepolia testnet ETH is valueless
  so cost is extrapolated to mainnet gas price. Cost/CO₂ are modeled; **gas,
  latency, and the $0 zero-gas write are measured facts.**

## How it is wired in

- `src/registry/client.py` — web3.py client (chain-agnostic; same code drives the
  Sepolia comparison). Uses `purechainlib.CarbonFootprintTracker` for gCO₂.
- `scripts/deploy_registry.py` — deploy + end-to-end test.
- `scripts/compare_chains.py` — real Purechain vs Sepolia benchmark.
- `src/inference/pipeline.py` — `InferencePipeline.from_checkpoint(..., register=True)`
  commits each verdict; `scripts/audit.py --register`.
- Key handling: read from `.secrets/purechain_key` (chmod 600, gitignored) or
  `$PURECHAIN_PRIVATE_KEY`. Never hardcoded or logged.

## Stated limitations (paper)
- Single RPC node (`purechainnode.com`), one maintainer, explorer currently down
  → availability/centralization risk.
- mainnet and testnet share chainId **and** RPC on Purechain — validate target
  before production writes.
- purechainlib quirks: bundled solc uses the dead `solc-bin.ethereum.org` host
  (we compile with a local solc 0.8.19 instead); `account()` returns a phantom
  address (we use `getSigner()`); tx API is async — so we transact via web3.py
  and use purechainlib only for carbon accounting.
- Purechain's own `audit()` bundles Slither/Mythril; we deliberately do **not**
  use it — Purechain is storage only, to keep the ML detector as the contribution.
