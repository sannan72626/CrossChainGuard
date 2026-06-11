#!/usr/bin/env python3.11
"""
Deploy AuditRegistry to Purechain and run a real end-to-end test:
  connect → deploy → store one verdict → read back & verify → carbon summary.
Saves the deployed address to config.yaml.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import warnings; warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--address", default="", help="Skip deploy; attach to existing")
    args = ap.parse_args()

    from src.registry.client import AuditRegistryClient

    c = AuditRegistryClient()           # defaults: Purechain mainnet, zero-gas
    c.connect()
    print(f"[Deploy] Connected: {c.is_connected()}")
    print(f"[Deploy] Status: {json.dumps(c.chain_status(), default=str)}")

    if args.address:
        c.attach(args.address); print(f"[Deploy] Attached {args.address}")
    else:
        args.address = c.deploy_registry()

    sample = "pragma solidity ^0.8.0; contract Demo { function f() public {} }"
    print("\n[Deploy] Writing sample verdict...")
    rec = c.store(source_code=sample, bytecode="", task="vuln", verdict="reentrancy",
                  confidence=0.842, model_version="qwen2.5-coder-1.5b+rgcn",
                  full_report={"demo": True}, contract_id="demo")
    print(f"  code_hash={rec.code_hash[:16]}...  tx={rec.chain_tx}")
    print(f"  gas_used={rec.gas_used}  gCO2={rec.gco2}  CID={rec.report_cid}")

    print("\n[Deploy] Reading back (trustless verification)...")
    res = c.get_result(sample)
    print(f"  on-chain: {res}")
    if res:
        print(f"  VERIFIED: {res['verdict']=='reentrancy' and abs(res['confidence']-0.842)<0.002}")

    print(f"\n[Deploy] total_audited={c.total_audited()}  carbon={c.carbon_summary()}")

    import yaml
    cfg = yaml.safe_load(open(args.config))
    cfg.setdefault("registry", {}).update(
        {"registry_address": args.address, "rpc_url": c.rpc_url, "chain_id": c.chain_id})
    yaml.dump(cfg, open(args.config, "w"), default_flow_style=False, sort_keys=False)
    print(f"[Deploy] Saved registry address to {args.config}")


if __name__ == "__main__":
    main()
