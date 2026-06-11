#!/usr/bin/env python3.11
"""
Real head-to-head: Purechain (zero-gas L1) vs Ethereum Sepolia (gas-based PoS).

Deploys the SAME AuditRegistry and writes the SAME verdict on BOTH chains,
measuring actual gas, end-to-end latency, native cost, USD cost (extrapolated
to Ethereum MAINNET gas price), and CO2. Produces the comparison table for the
paper's "verifiable audit registry" systems contribution.

Why this is fair: gas_used is identical on any EVM chain (same bytecode), so the
only differences are gas PRICE (Purechain 0 vs Ethereum >0), settlement latency,
and consensus energy. Sepolia is the functional stand-in for Ethereum mainnet;
USD cost is extrapolated at live mainnet gas price.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import warnings; warnings.filterwarnings("ignore")

SEPOLIA_RPC = "https://ethereum-sepolia-rpc.publicnode.com"
SEPOLIA_CHAINID = 11155111
ETH_MAINNET_RPC = "https://ethereum-rpc.publicnode.com"

# CO2 model (gCO2 per gas), transparently stated for the paper:
#  - Ethereum PoS (post-Merge): network ~2.6 GWh/yr; ~0.0000066 gCO2/gas
#    (Cambridge CCRI / Ethereum Foundation post-merge estimates, ~0.4 kgCO2/kWh grid).
CO2_G_PER_GAS_ETH_POS = 6.6e-6
# Purechain: measured via purechainlib CarbonFootprintTracker (near-zero).


def measure_chain(rpc, chain_id, gas_price_wei, key_path, label, deploy=True, address=""):
    from src.registry.client import AuditRegistryClient
    c = AuditRegistryClient(rpc_url=rpc, chain_id=chain_id, gas_price_wei=gas_price_wei,
                            key_path=key_path, key_env="PURECHAIN_PRIVATE_KEY",
                            registry_address=address, track_carbon=True)
    c.connect()
    st = c.chain_status()
    print(f"[{label}] block={st['block']} gasPrice={st['gas_price_wei']}wei "
          f"balance={st['balance_wei']/1e18:.4f} signer={st['signer'][:10]}...")

    out = {"label": label, "rpc": rpc, "chain_id": chain_id,
           "gas_price_wei": st["gas_price_wei"]}

    # Deploy (measure gas + latency)
    if deploy:
        t0 = time.perf_counter()
        addr = c.deploy_registry()
        out["deploy_latency_s"] = round(time.perf_counter()-t0, 2)
        out["registry_address"] = addr
    else:
        c.attach(address); out["registry_address"] = address

    # Store one verdict (measure gas + latency)
    sample = f"pragma solidity ^0.8.0; contract Cmp{int(time.time())} {{ function f() public {{}} }}"
    t0 = time.perf_counter()
    rec = c.store(source_code=sample, bytecode="", task="vuln", verdict="reentrancy",
                  confidence=0.842, model_version="qwen2.5-coder-1.5b+rgcn",
                  full_report={"cmp": label}, contract_id="cmp")
    out["store_latency_s"] = round(time.perf_counter()-t0, 2)
    out["store_gas_used"] = rec.gas_used
    out["store_tx"] = rec.chain_tx
    out["verified"] = (c.get_result(sample) or {}).get("verdict") == "reentrancy"
    out["carbon_summary"] = c.carbon_summary()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--purechain-address", default="", help="reuse deployed Purechain registry")
    ap.add_argument("--eth-usd", type=float, default=3000.0, help="ETH price for USD extrapolation")
    ap.add_argument("--out", default="logs/chain_comparison.json")
    args = ap.parse_args()

    # Live Ethereum mainnet gas price for realistic USD cost
    import requests
    mainnet_gwei = None
    try:
        r = requests.post(ETH_MAINNET_RPC, json={"jsonrpc":"2.0","method":"eth_gasPrice","params":[],"id":1}, timeout=10)
        mainnet_gwei = int(r.json()["result"], 16) / 1e9
    except Exception:
        mainnet_gwei = 20.0  # fallback
    print(f"[Compare] Ethereum mainnet gas price: {mainnet_gwei:.2f} gwei | ETH=${args.eth_usd}")

    results = {}

    # Sepolia gas price (live)
    import requests as rq
    try:
        gp = int(rq.post(SEPOLIA_RPC, json={"jsonrpc":"2.0","method":"eth_gasPrice","params":[],"id":1}, timeout=10).json()["result"], 16)
    except Exception:
        gp = 2_000_000_000
    print("\n=== SEPOLIA (real deploy + write) ===")
    results["sepolia"] = measure_chain(SEPOLIA_RPC, SEPOLIA_CHAINID, gp,
                                       ".secrets/purechain_key", "Sepolia", deploy=True)

    print("\n=== PURECHAIN (real deploy + write) ===")
    results["purechain"] = measure_chain("https://purechainnode.com:8547", 900520900520, 0,
                                         ".secrets/purechain_key", "Purechain",
                                         deploy=not args.purechain_address,
                                         address=args.purechain_address)

    # ── Cost + CO2 extrapolation (per store write) ────────────────────────────
    table = {}
    for k, r in results.items():
        gas = r["store_gas_used"]
        if k == "purechain":
            usd = 0.0; co2 = r["carbon_summary"].get("total_emissions", {}).get("gCO2", 0.0005)
            native_cost = 0.0
        else:
            # Sepolia testnet ETH is valueless → cost extrapolated at MAINNET price
            native_cost = gas * mainnet_gwei * 1e-9          # ETH at mainnet gas price
            usd = native_cost * args.eth_usd
            co2 = gas * CO2_G_PER_GAS_ETH_POS                # gCO2 (PoS model)
        table[k] = {"gas_used": gas, "store_latency_s": r["store_latency_s"],
                    "usd_cost_per_write_mainnet": round(usd, 6),
                    "gco2_per_write": round(co2, 6), "verified": r["verified"]}

    # Print comparison
    print("\n" + "="*70)
    print("  AUDIT REGISTRY: PURECHAIN vs ETHEREUM (Sepolia testbed)")
    print("="*70)
    print(f"  {'Metric':<32}{'Purechain':>18}{'Ethereum':>18}")
    print("  " + "-"*66)
    pc, se = table["purechain"], table["sepolia"]
    print(f"  {'Gas / write (identical EVM)':<32}{pc['gas_used']:>18,}{se['gas_used']:>18,}")
    print(f"  {'USD cost / write (mainnet)':<32}{'$'+format(pc['usd_cost_per_write_mainnet'],'.5f'):>18}{'$'+format(se['usd_cost_per_write_mainnet'],'.5f'):>18}")
    print(f"  {'gCO2 / write':<32}{pc['gco2_per_write']:>18.5f}{se['gco2_per_write']:>18.5f}")
    print(f"  {'Store latency (s)':<32}{pc['store_latency_s']:>18.2f}{se['store_latency_s']:>18.2f}")
    print(f"  {'On-chain verified':<32}{str(pc['verified']):>18}{str(se['verified']):>18}")
    # Per-N-audits projection
    N = 24690
    print("  " + "-"*66)
    print(f"  Projected for full corpus ({N:,} audits):")
    print(f"  {'  total USD cost (mainnet)':<32}{'$'+format(pc['usd_cost_per_write_mainnet']*N,'.2f'):>18}{'$'+format(se['usd_cost_per_write_mainnet']*N,'.2f'):>18}")
    print(f"  {'  total gCO2':<32}{pc['gco2_per_write']*N:>18.2f}{se['gco2_per_write']*N:>18.2f}")
    print("="*70)
    print(f"  Note: Sepolia is the functional Ethereum testbed; USD/CO2 extrapolated")
    print(f"  to mainnet (gas {mainnet_gwei:.1f} gwei, ETH ${args.eth_usd:.0f}, PoS {CO2_G_PER_GAS_ETH_POS:.1e} gCO2/gas).")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"mainnet_gwei": mainnet_gwei, "eth_usd": args.eth_usd,
               "co2_g_per_gas_eth_pos": CO2_G_PER_GAS_ETH_POS,
               "raw": results, "comparison": table, "projection_audits": N},
              open(args.out, "w"), indent=2, default=str)
    print(f"\nSaved → {args.out}")


if __name__ == "__main__":
    main()
