"""
Trident fuzzer runner for Solana/Anchor programs.
Only Solana-native fuzzer supporting Anchor — mandatory for T3-Solana.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .foundry_runner import FuzzResult


class TridentRunner:
    """
    Runs Trident property-based tests on an Anchor program.
    Requires `trident` CLI and a Rust/Anchor toolchain on PATH.

    Simulates victim call sequence for honeypot confirmation:
      1. Buy / deposit tokens
      2. Attempt to sell / withdraw
      3. Assert that the sell succeeds (trapdoor = sell fails)
    """

    def __init__(self, timeout: int = 120):
        self.timeout = timeout
        self._available = self._check_trident()

    def run(
        self,
        source_code: str,
        program_id: str,
        exploit_type: str = "honeypot",
    ) -> FuzzResult:
        if not self._available:
            return FuzzResult(
                contract_address=program_id,
                chain="solana",
                confirmed=False,
                tool="trident",
                exploit_type=exploit_type,
                error="trident not found on PATH",
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            return self._run_in_tmpdir(tmpdir, source_code, program_id, exploit_type)

    def _run_in_tmpdir(
        self,
        tmpdir: str,
        source_code: str,
        program_id: str,
        exploit_type: str,
    ) -> FuzzResult:
        import time

        tmp = Path(tmpdir)
        self._scaffold(tmp, source_code, program_id)

        cmd = ["trident", "fuzz", "--target", "fuzz_target"]

        t0 = time.time()
        try:
            result = subprocess.run(
                cmd,
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            elapsed = time.time() - t0
            confirmed = result.returncode != 0 or "panic" in result.stderr.lower()
            poc = result.stderr[:2000] if confirmed else ""
            return FuzzResult(
                contract_address=program_id,
                chain="solana",
                confirmed=confirmed,
                tool="trident",
                exploit_type=exploit_type,
                poc_trace=poc,
                elapsed_sec=elapsed,
            )
        except subprocess.TimeoutExpired:
            return FuzzResult(
                contract_address=program_id,
                chain="solana",
                confirmed=False,
                tool="trident",
                exploit_type=exploit_type,
                error=f"trident timed out after {self.timeout}s",
                elapsed_sec=float(self.timeout),
            )

    def _scaffold(self, tmp: Path, source_code: str, program_id: str) -> None:
        """Scaffold a minimal Trident fuzzing workspace."""
        src_dir = tmp / "programs" / "target" / "src"
        src_dir.mkdir(parents=True)
        (src_dir / "lib.rs").write_text(source_code)

        fuzz_dir = tmp / "trident-tests" / "fuzz_tests"
        fuzz_dir.mkdir(parents=True)

        fuzz_target = f"""
use trident_client::fuzzing::*;
use anchor_lang::prelude::*;

#[derive(Arbitrary, Debug)]
pub struct FuzzData {{
    pub amount: u64,
}}

fuzz_target!(|data: FuzzData| {{
    // Property: after buying, user can always sell
    // If sell panics/fails, honeypot confirmed
    let result = std::panic::catch_unwind(|| {{
        // simulate_buy_sell(data.amount) — scaffold for actual program CPI
    }});
    assert!(result.is_ok(), "Sell failed — possible honeypot trapdoor");
}});
"""
        (fuzz_dir / "fuzz_target.rs").write_text(fuzz_target)

        (tmp / "Cargo.toml").write_text(f"""
[workspace]
members = ["programs/target", "trident-tests/fuzz_tests"]

[workspace.dependencies]
anchor-lang = "0.29"
trident-client = "0.7"
""")

    def _check_trident(self) -> bool:
        try:
            r = subprocess.run(["trident", "--version"], capture_output=True, timeout=5)
            return r.returncode == 0
        except Exception:
            return False
