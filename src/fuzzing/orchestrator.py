"""
Tiered fuzzing orchestrator.
Only high-confidence model positives (~5% of contracts) are fuzzed.
This keeps the total fuzzing cost bounded while still confirming positives.

Dispatch:
  ETH/BSC  → forge fuzz (Foundry)  →  if no confirm → Medusa fallback
  Solana   → Trident
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .foundry_runner import FuzzResult, FoundryRunner
from .medusa_runner import MedusaRunner
from .trident_runner import TridentRunner


@dataclass
class AuditVerdict:
    """Combined static + dynamic verdict for a single contract."""
    contract_id: str
    chain: str
    source_code: str
    address: str

    # Static (model) outputs
    task: str
    static_label: str
    static_label_idx: int
    static_confidence: float

    # Dynamic (fuzzer) output — None if not fuzzed (below confidence threshold)
    fuzz_result: Optional[FuzzResult] = None

    # Final verdict after combining static + dynamic
    confirmed: bool = False
    final_label: str = ""
    explanation: str = ""

    @property
    def was_fuzzed(self) -> bool:
        return self.fuzz_result is not None


class FuzzingOrchestrator:
    """
    Given a list of model outputs (logits + metadata), dispatches
    high-confidence positives to the appropriate fuzzer and returns
    confirmed AuditVerdicts.

    confidence_threshold: only contracts with model confidence >= threshold
                          are fuzzed. Typically ~5% pass this.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.90,
        forge_runs: int = 10_000,
        forge_timeout: int = 30,
        medusa_timeout: int = 60,
        trident_timeout: int = 120,
        rpc_url: Optional[str] = None,
    ):
        self.threshold = confidence_threshold
        self.forge = FoundryRunner(
            forge_runs=forge_runs,
            timeout=forge_timeout,
            rpc_url=rpc_url,
        )
        self.medusa = MedusaRunner(timeout=medusa_timeout)
        self.trident = TridentRunner(timeout=trident_timeout)

    def process(self, verdicts: list[AuditVerdict]) -> list[AuditVerdict]:
        """
        Iterates verdicts, fuzzes high-confidence positives, updates in-place.
        Returns the updated list.
        """
        n_fuzzed = 0
        n_confirmed = 0

        for v in verdicts:
            if v.static_confidence < self.threshold:
                v.final_label = v.static_label
                v.explanation = "Below confidence threshold — static only"
                continue

            if v.static_label in ("clean", "non_honeypot"):
                v.final_label = v.static_label
                v.explanation = "Model predicts clean — no fuzzing needed"
                continue

            # High-confidence positive → fuzz
            fuzz_result = self._fuzz(v)
            v.fuzz_result = fuzz_result
            n_fuzzed += 1

            if fuzz_result.confirmed:
                v.confirmed = True
                v.final_label = v.static_label
                v.explanation = (
                    f"Confirmed by {fuzz_result.tool} "
                    f"in {fuzz_result.elapsed_sec:.1f}s"
                )
                n_confirmed += 1
            else:
                v.final_label = "uncertain"
                v.explanation = (
                    f"Static positive (conf={v.static_confidence:.2f}) "
                    f"not confirmed by {fuzz_result.tool}. "
                    f"Error: {fuzz_result.error or 'none'}"
                )

        print(
            f"[Orchestrator] Fuzzed {n_fuzzed} contracts, "
            f"confirmed {n_confirmed} exploits"
        )
        return verdicts

    def _fuzz(self, v: AuditVerdict) -> FuzzResult:
        chain = v.chain.lower()

        if chain in ("solana", "sol"):
            return self.trident.run(
                source_code=v.source_code,
                program_id=v.address,
                exploit_type=v.task,
            )

        # ETH / BSC — try Foundry first, Medusa as fallback
        forge_result = self.forge.run(
            source_code=v.source_code,
            contract_address=v.address,
            chain=chain,
            exploit_type=v.task,
        )

        if forge_result.confirmed or not forge_result.error:
            return forge_result

        # Foundry unavailable or inconclusive → Medusa
        print(
            f"  [Orchestrator] Foundry failed ({forge_result.error}), "
            f"falling back to Medusa for {v.address}"
        )
        return self.medusa.run(
            source_code=v.source_code,
            contract_address=v.address,
            chain=chain,
            exploit_type=v.task,
        )
