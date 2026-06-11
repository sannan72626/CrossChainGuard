"""
Purechain AuditRegistry client (web3.py + purechainlib CarbonFootprintTracker).

Commits detector verdicts to the Purechain zero-gas EVM L1
(chainId 900520900520, RPC https://purechainnode.com:8547) as a tamper-proof,
publicly-verifiable audit registry. Full reports → IPFS; only
hash + verdict + score + model version + CID live on-chain.

Why web3.py and not purechainlib for transactions: purechainlib's bundled
Solidity compiler hardcodes the deprecated solc-bin.ethereum.org host (DNS-dead)
and its tx API is async/quirky. web3.py against the standard EVM JSON-RPC is
robust. We still use purechainlib's CarbonFootprintTracker for the gCO2 metric.

The same client works for any EVM chain (e.g. Sepolia) by swapping rpc_url /
chain_id / gas settings — used by scripts/compare_chains.py.

Key is read from .secrets/<name>_key or an env var — never hardcoded or logged.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

PURECHAIN_RPC = "https://purechainnode.com:8547"
PURECHAIN_CHAINID = 900520900520
COMPILED_ARTIFACT = "contracts/AuditRegistry.compiled.json"


@dataclass
class AuditRecord:
    contract_id: str
    code_hash: str
    task: str
    verdict: str
    confidence: float
    model_version: str
    report_cid: str = ""
    timestamp: int = 0
    chain_tx: str = ""
    gas_used: int = 0
    gco2: float = 0.0


def load_private_key(key_path: str, env_var: str) -> Optional[str]:
    if os.environ.get(env_var):
        return os.environ[env_var].strip()
    p = Path(key_path)
    return p.read_text().strip() if p.exists() else None


class AuditRegistryClient:
    """
    web3.py-based client for the AuditRegistry contract. Chain-agnostic so the
    same logic benchmarks Purechain vs. Sepolia.
    """

    def __init__(
        self,
        rpc_url: str = PURECHAIN_RPC,
        chain_id: int = PURECHAIN_CHAINID,
        gas_price_wei: int = 0,           # 0 = zero-gas chain (Purechain)
        registry_address: str = "",
        artifact_path: str = COMPILED_ARTIFACT,
        key_path: str = ".secrets/purechain_key",
        key_env: str = "PURECHAIN_PRIVATE_KEY",
        ipfs_api: str = "/ip4/127.0.0.1/tcp/5001",
        fallback_log: str = "logs/audit_registry_local.jsonl",
        track_carbon: bool = True,
        receipt_timeout: int = 300,
    ):
        self.rpc_url = rpc_url
        self.chain_id = chain_id
        self.gas_price_wei = gas_price_wei
        self.registry_address = registry_address
        self.artifact_path = artifact_path
        self.key_path = key_path
        self.key_env = key_env
        self.ipfs_api = ipfs_api
        self.fallback_log = Path(fallback_log)
        self.fallback_log.parent.mkdir(parents=True, exist_ok=True)
        self.track_carbon = track_carbon
        self.receipt_timeout = receipt_timeout

        self._w3 = None
        self._acct = None
        self._registry = None
        self._abi = None
        self._bytecode = None
        self._ipfs = None
        self._carbon = None
        self.signer_address = ""

    # ── Connection ────────────────────────────────────────────────────────────

    def connect(self, private_key: Optional[str] = None) -> "AuditRegistryClient":
        from web3 import Web3

        key = private_key or load_private_key(self.key_path, self.key_env)
        if not key:
            raise RuntimeError(
                f"No key. Put it in {self.key_path} or set ${self.key_env}."
            )
        if not key.startswith("0x"):
            key = "0x" + key

        self._w3 = Web3(Web3.HTTPProvider(self.rpc_url, request_kwargs={"timeout": 30}))
        # POA middleware for extraData — name differs across web3 versions
        for modpath, attr in [
            ("web3.middleware", "ExtraDataToPOAMiddleware"),
            ("web3.middleware", "geth_poa_middleware"),
        ]:
            try:
                mod = __import__(modpath, fromlist=[attr])
                mw = getattr(mod, attr)
                self._w3.middleware_onion.inject(mw, layer=0)
                break
            except Exception:
                continue

        self._acct = self._w3.eth.account.from_key(key)
        self.signer_address = self._acct.address

        art = json.loads(Path(self.artifact_path).read_text())
        self._abi = art["abi"]
        self._bytecode = art["bytecode"]
        if self.registry_address:
            self.attach(self.registry_address)

        if self.track_carbon:
            try:
                from purechainlib import CarbonFootprintTracker
                self._carbon = CarbonFootprintTracker()
            except Exception:
                self._carbon = None
        return self

    def is_connected(self) -> bool:
        try:
            return self._w3.is_connected()
        except Exception:
            return False

    def chain_status(self) -> dict:
        return {
            "rpc": self.rpc_url,
            "chain_id": self._w3.eth.chain_id,
            "block": self._w3.eth.block_number,
            "signer": self.signer_address,
            "balance_wei": int(self._w3.eth.get_balance(self.signer_address)),
            "gas_price_wei": int(self._w3.eth.gas_price),
        }

    # ── Deploy / attach ───────────────────────────────────────────────────────

    def deploy_registry(self) -> str:
        Reg = self._w3.eth.contract(abi=self._abi, bytecode=self._bytecode)
        tx = Reg.constructor().build_transaction(self._tx_params(gas=3_000_000))
        receipt = self._sign_send_wait(tx)
        self.registry_address = receipt.contractAddress
        self._registry = self._w3.eth.contract(address=self.registry_address, abi=self._abi)
        print(f"[Registry] Deployed at {self.registry_address} "
              f"(gas {receipt.gasUsed}, tx {receipt.transactionHash.hex()})")
        return self.registry_address

    def attach(self, address: str) -> None:
        from web3 import Web3
        self.registry_address = Web3.to_checksum_address(address)
        self._registry = self._w3.eth.contract(address=self.registry_address, abi=self._abi)

    # ── Write ─────────────────────────────────────────────────────────────────

    def store(
        self, source_code: str, bytecode: str, task: str, verdict: str,
        confidence: float, model_version: str, full_report: dict,
        contract_id: str = "",
    ) -> AuditRecord:
        code_hash = self._hash(source_code or bytecode)
        score = int(max(0.0, min(confidence, 1.0)) * 1000)
        report_cid = self._upload_ipfs(full_report)

        tx_hash, gas_used, gco2 = "", 0, 0.0
        try:
            fn = self._registry.functions.store(
                bytes.fromhex(code_hash), task, verdict, score, model_version, report_cid
            )
            tx = fn.build_transaction(self._tx_params(gas=300_000))
            receipt = self._sign_send_wait(tx)
            tx_hash = receipt.transactionHash.hex()
            gas_used = receipt.gasUsed
            gco2 = self._co2_for_tx(gas_used, len(report_cid) + 200)
        except Exception as e:
            print(f"[Registry] on-chain write failed: {e} — local log only")

        rec = AuditRecord(
            contract_id=contract_id, code_hash=code_hash, task=task, verdict=verdict,
            confidence=confidence, model_version=model_version, report_cid=report_cid,
            timestamp=int(time.time()), chain_tx=tx_hash, gas_used=gas_used, gco2=gco2,
        )
        self._write_local(rec)
        return rec

    # ── Read (public verification) ────────────────────────────────────────────

    def get_result(self, source_code: str) -> Optional[dict]:
        code_hash = self._hash(source_code)
        try:
            r = self._registry.functions.getResult(bytes.fromhex(code_hash)).call()
            if not r or not r[0]:
                return None
            return {"task": r[0], "verdict": r[1], "confidence": r[2] / 1000.0,
                    "model_version": r[3], "report_cid": r[4], "timestamp": r[5]}
        except Exception as e:
            print(f"[Registry] read failed: {e}")
            return None

    def total_audited(self) -> int:
        try:
            return int(self._registry.functions.totalAudited().call())
        except Exception:
            return 0

    # ── Carbon / ESG ──────────────────────────────────────────────────────────

    def _co2_for_tx(self, gas_used: int, data_size: int) -> float:
        """gCO2 for one write, via purechainlib CarbonFootprintTracker."""
        if self._carbon is None:
            return 0.0
        try:
            res = self._carbon.calculate_contract_execution(gas_used=gas_used)
            for k in ("gco2", "co2_grams", "grams_co2", "total_co2", "co2"):
                if isinstance(res, dict) and k in res:
                    return float(res[k])
        except Exception:
            pass
        return 0.0

    def carbon_summary(self) -> dict:
        if self._carbon is None:
            return {}
        try:
            return self._carbon.get_summary()
        except Exception:
            return {}

    # ── tx helpers ────────────────────────────────────────────────────────────

    def _tx_params(self, gas: int) -> dict:
        nonce = self._w3.eth.get_transaction_count(self.signer_address)
        p = {"chainId": self.chain_id, "from": self.signer_address,
             "nonce": nonce, "gas": gas, "gasPrice": self.gas_price_wei}
        if self.gas_price_wei == 0:
            # some nodes still require a gasPrice field; 0 is accepted on zero-gas chains
            p["gasPrice"] = 0
        return p

    def _sign_send_wait(self, tx: dict):
        signed = self._acct.sign_transaction(tx)
        raw = getattr(signed, "raw_transaction", None) or signed.rawTransaction
        h = self._w3.eth.send_raw_transaction(raw)
        return self._w3.eth.wait_for_transaction_receipt(h, timeout=self.receipt_timeout)

    # ── misc ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _hash(content: str) -> str:
        return hashlib.sha3_256(content.encode()).hexdigest()

    def _upload_ipfs(self, report: dict) -> str:
        try:
            import ipfshttpclient
            if self._ipfs is None:
                self._ipfs = ipfshttpclient.connect(self.ipfs_api)
            res = self._ipfs.add_json(report)
            return res if isinstance(res, str) else res.get("Hash", "")
        except Exception:
            return "local:" + hashlib.sha256(
                json.dumps(report, sort_keys=True).encode()
            ).hexdigest()[:46]

    def _write_local(self, rec: AuditRecord) -> None:
        with open(self.fallback_log, "a") as f:
            f.write(json.dumps(asdict(rec)) + "\n")
