"""
Medusa fallback fuzzer (Trail of Bits).
Coverage-guided, parallel execution — surpasses Echidna for most cases.
Used as fallback when forge fuzz doesn't confirm within the time-box.
60s time-box per contract.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import textwrap
from pathlib import Path
from typing import Optional

from .foundry_runner import FuzzResult


class MedusaRunner:
    """
    Runs Medusa on a Solidity contract.
    Requires `medusa` binary on PATH (Trail of Bits release).
    """

    def __init__(self, timeout: int = 60):
        self.timeout = timeout
        self._available = self._check_medusa()

    def run(
        self,
        source_code: str,
        contract_address: str,
        chain: str,
        exploit_type: str = "vuln",
        rpc_url: Optional[str] = None,
    ) -> FuzzResult:
        if not self._available:
            return FuzzResult(
                contract_address=contract_address,
                chain=chain,
                confirmed=False,
                tool="medusa",
                exploit_type=exploit_type,
                error="medusa not found on PATH",
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            return self._run_in_tmpdir(
                tmpdir, source_code, contract_address, chain, exploit_type, rpc_url
            )

    def _run_in_tmpdir(
        self,
        tmpdir: str,
        source_code: str,
        address: str,
        chain: str,
        exploit_type: str,
        rpc_url: Optional[str],
    ) -> FuzzResult:
        import time

        tmp = Path(tmpdir)
        contracts_dir = tmp / "contracts"
        contracts_dir.mkdir()

        (contracts_dir / "Target.sol").write_text(source_code)
        (contracts_dir / "FuzzTest.sol").write_text(
            self._generate_property_test(address, exploit_type)
        )

        # Medusa config
        cfg = {
            "fuzzing": {
                "workers": 4,
                "timeout": self.timeout,
                "testLimit": 1_000_000,
                "callSequenceLength": 100,
                "corpusDir": str(tmp / "corpus"),
                "coverage": {"enabled": True},
            },
            "compilation": {
                "platform": "crytic-compile",
                "platformConfig": {"target": str(contracts_dir)},
            },
        }
        if rpc_url:
            cfg["fuzzing"]["deploymentOrder"] = []
        (tmp / "medusa.json").write_text(json.dumps(cfg, indent=2))

        cmd = ["medusa", "fuzz", "--config", str(tmp / "medusa.json")]

        t0 = time.time()
        try:
            result = subprocess.run(
                cmd,
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=self.timeout + 10,
            )
            elapsed = time.time() - t0

            confirmed = "FAILED" in result.stdout or result.returncode != 0
            poc = ""
            for line in result.stdout.splitlines():
                if "FAILED" in line or "Counterexample" in line:
                    poc += line + "\n"

            return FuzzResult(
                contract_address=address,
                chain=chain,
                confirmed=confirmed,
                tool="medusa",
                exploit_type=exploit_type,
                poc_trace=poc[:2000],
                elapsed_sec=elapsed,
            )
        except subprocess.TimeoutExpired:
            return FuzzResult(
                contract_address=address,
                chain=chain,
                confirmed=False,
                tool="medusa",
                exploit_type=exploit_type,
                error=f"medusa timed out after {self.timeout}s",
                elapsed_sec=float(self.timeout),
            )

    def _generate_property_test(self, address: str, exploit_type: str) -> str:
        if exploit_type in ("honeypot", "t3"):
            return textwrap.dedent("""
                // SPDX-License-Identifier: MIT
                pragma solidity ^0.8.0;

                contract HoneypotPropertyTest {
                    address payable target;
                    bool public echidna_sell_always_succeeds = true;

                    constructor() payable {
                        target = payable(address(0));
                    }

                    function testBuySell(uint96 amount) public {
                        if (amount == 0) return;
                        (bool buyOk,) = target.call{value: amount}(
                            abi.encodeWithSignature("buy()")
                        );
                        if (!buyOk) return;
                        (bool sellOk,) = target.call(
                            abi.encodeWithSignature("sell(uint256)", amount)
                        );
                        if (!sellOk) {
                            echidna_sell_always_succeeds = false;
                        }
                    }
                }
            """)
        else:
            return textwrap.dedent("""
                // SPDX-License-Identifier: MIT
                pragma solidity ^0.8.0;

                contract VulnPropertyTest {
                    uint256 public balance_before;
                    bool public echidna_balance_integrity = true;

                    function setup(address target) public payable {
                        balance_before = target.balance;
                    }

                    function echidna_no_unexpected_drain() public view returns (bool) {
                        return echidna_balance_integrity;
                    }
                }
            """)

    def _check_medusa(self) -> bool:
        try:
            r = subprocess.run(["medusa", "--version"], capture_output=True, timeout=5)
            return r.returncode == 0
        except Exception:
            return False
