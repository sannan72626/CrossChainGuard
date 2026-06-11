"""
End-to-end inference pipeline.
Input:  contract source code + chain
Output: AuditVerdict with static detection + optional fuzzer confirmation
        + optional Purechain registration.

Target latency: <200ms/contract (static only, no fuzzing).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import yaml

from ..data.schema import (
    BRIDGE_LABEL_NAMES,
    HONEYPOT_LABEL_NAMES,
    VULN_LABEL_NAMES,
)
from ..fuzzing.orchestrator import AuditVerdict, FuzzingOrchestrator
from ..graph.builder import GraphPipeline
from ..graph.pruner import TFIDFPruner
from ..model.detector import SCDetector
from ..rag.retriever import HybridRetriever


LABEL_NAMES = {
    "t1": VULN_LABEL_NAMES,
    "t2": BRIDGE_LABEL_NAMES,
    "t3": HONEYPOT_LABEL_NAMES,
}
TASK_THRESHOLDS = {
    "t1": 0.5,
    "t2": 0.5,
    "t3": 0.5,
}


class InferencePipeline:
    """
    Loads model, graph pipeline, optional RAG retriever.
    Call audit() for a single contract or audit_batch() for many.
    """

    def __init__(
        self,
        model: SCDetector,
        graph_pipeline: GraphPipeline,
        retriever: Optional[HybridRetriever] = None,
        fuzzer: Optional[FuzzingOrchestrator] = None,
        registry_client=None,
        model_version: str = "v3.0",
        device: str = "cuda",
        confidence_threshold: float = 0.90,
    ):
        if getattr(getattr(model, 'cfg', None), 'quantization', '') == '4bit':
            model.rgcn.to(device)
            model.fusion.to(device)
            model.heads.to(device)
            self.model = model.eval()
        else:
            self.model = model.to(device).eval()
        self.graph_pipeline = graph_pipeline
        self.retriever = retriever
        self.fuzzer = fuzzer
        self.registry = registry_client
        self.model_version = model_version
        self.device = device
        self.confidence_threshold = confidence_threshold

    # ── Single contract ───────────────────────────────────────────────────────

    @torch.no_grad()
    def audit(
        self,
        source_code: str,
        chain: str,
        address: str = "",
        contract_id: str = "",
        tabular_features: Optional[list[float]] = None,
        bytecode: str = "",
        fuzz: bool = True,
        register: bool = False,
    ) -> AuditVerdict:
        t0 = time.time()

        # Graph extraction
        graph = self.graph_pipeline(source_code, chain)
        # Move to device
        graph = graph.to(self.device)

        # RAG context
        rag_ctx = None
        if self.retriever:
            ctx = self.retriever.retrieve_as_context(source_code[:1024])
            rag_ctx = [ctx] if ctx else None

        # Tabular (Solana)
        tabular = None
        if tabular_features is not None:
            t = torch.zeros(16, dtype=torch.float, device=self.device)
            tab = tabular_features[:16]
            t[: len(tab)] = torch.tensor(tab, dtype=torch.float, device=self.device)
            tabular = t.unsqueeze(0)  # [1, 16]

        # Forward pass
        out = self.model(
            source_texts=[source_code],
            graph_data=graph,
            graph_batch=None,
            tabular=tabular,
            rag_context=rag_ctx,
        )

        # Determine best task prediction
        verdict = self._decode_output(out, chain, source_code)
        verdict.contract_id = contract_id or address or "unknown"
        verdict.address = address
        verdict.chain = chain
        verdict.source_code = source_code

        elapsed_ms = (time.time() - t0) * 1000
        print(
            f"[Pipeline] {verdict.contract_id} | {verdict.task} | "
            f"{verdict.static_label} ({verdict.static_confidence:.1%}) | "
            f"static {elapsed_ms:.0f}ms"
        )

        # Fuzzing
        if fuzz and self.fuzzer:
            self.fuzzer.process([verdict])

        # Registry
        if register and self.registry:
            full_report = self._build_report(verdict)
            self.registry.store(
                source_code=source_code,
                bytecode=bytecode,
                task=verdict.task,
                verdict=verdict.final_label or verdict.static_label,
                confidence=verdict.static_confidence,
                model_version=self.model_version,
                full_report=full_report,
                contract_id=verdict.contract_id,
            )

        return verdict

    # ── Batch ─────────────────────────────────────────────────────────────────

    def audit_batch(
        self,
        contracts: list[dict],
        fuzz: bool = True,
        register: bool = False,
    ) -> list[AuditVerdict]:
        """
        contracts: list of dicts with keys:
          source_code, chain, address (opt), contract_id (opt),
          tabular_features (opt), bytecode (opt)
        """
        verdicts = []
        for c in contracts:
            v = self.audit(
                source_code=c["source_code"],
                chain=c["chain"],
                address=c.get("address", ""),
                contract_id=c.get("contract_id", ""),
                tabular_features=c.get("tabular_features"),
                bytecode=c.get("bytecode", ""),
                fuzz=fuzz,
                register=register,
            )
            verdicts.append(v)
        return verdicts

    # ── Decoding ──────────────────────────────────────────────────────────────

    def _decode_output(self, out, chain: str, source_code: str) -> AuditVerdict:
        import torch.nn.functional as F

        # T1 is multi-label → sigmoid per class, threshold 0.5
        t1_sig = torch.sigmoid(out.t1_logits[0])            # [8]
        t2_prob = F.softmax(out.t2_logits[0], dim=-1)       # [2]
        t3_prob = F.softmax(out.t3_logits[0], dim=-1)       # [9]

        t2_conf, t2_idx = t2_prob.max(0)
        t3_conf, t3_idx = t3_prob.max(0)
        t2_idx, t3_idx = t2_idx.item(), t3_idx.item()
        t2_conf, t3_conf = t2_conf.item(), t3_conf.item()

        # T1 positives: all vuln classes above threshold
        t1_positives = [
            (VULN_LABEL_NAMES[i], t1_sig[i].item())
            for i in range(len(VULN_LABEL_NAMES))
            if t1_sig[i].item() >= 0.5
        ]

        candidates = []
        if t1_positives:
            # Use the highest-confidence vuln as the T1 representative,
            # but keep the full list in the label string.
            top_vuln, top_conf = max(t1_positives, key=lambda x: x[1])
            label_str = "+".join(n for n, _ in sorted(t1_positives, key=lambda x: -x[1]))
            candidates.append(("t1", label_str, top_conf))
        if t2_idx != 0:
            candidates.append(("t2", BRIDGE_LABEL_NAMES[t2_idx], t2_conf))
        if t3_idx != 0:
            candidates.append(("t3", HONEYPOT_LABEL_NAMES[t3_idx], t3_conf))

        if candidates:
            task, label, conf = max(candidates, key=lambda x: x[2])
        else:
            all_clean = [
                ("t1", "clean", 1.0 - t1_sig.max().item()),
                ("t2", "clean", t2_conf),
                ("t3", "non_honeypot", t3_conf),
            ]
            task, label, conf = max(all_clean, key=lambda x: x[2])

        idx_map = {"t1": -1, "t2": t2_idx, "t3": t3_idx}
        return AuditVerdict(
            contract_id="",
            chain=chain,
            source_code=source_code,
            address="",
            task=task,
            static_label=label,
            static_label_idx=idx_map[task],
            static_confidence=conf,
        )

    def _build_report(self, verdict: AuditVerdict) -> dict:
        return {
            "contract_id": verdict.contract_id,
            "chain": verdict.chain,
            "task": verdict.task,
            "static_label": verdict.static_label,
            "confidence": verdict.static_confidence,
            "model_version": self.model_version,
            "fuzz_confirmed": verdict.confirmed if verdict.was_fuzzed else None,
            "fuzz_tool": verdict.fuzz_result.tool if verdict.was_fuzzed else None,
            "poc_trace": verdict.fuzz_result.poc_trace if verdict.was_fuzzed else None,
            "final_label": verdict.final_label,
            "explanation": verdict.explanation,
        }

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        config_path: str = "config.yaml",
        rag_index_path: Optional[str] = None,
        device: str = "cuda",
        fuzz: bool = True,
        rpc_url: Optional[str] = None,
        register: bool = False,
    ) -> "InferencePipeline":
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        model = SCDetector.load_checkpoint(checkpoint_path, map_location=device)

        # Purechain audit registry (verifiable, zero-gas) — only if requested
        registry_client = None
        if register:
            from ..registry.client import AuditRegistryClient
            rcfg = cfg.get("registry", {})
            registry_client = AuditRegistryClient(
                rpc_url=rcfg.get("rpc_url", "https://purechainnode.com:8547"),
                chain_id=rcfg.get("chain_id", 900520900520),
                gas_price_wei=0,
                registry_address=rcfg.get("registry_address", ""),
            ).connect()
            print(f"[Pipeline] Purechain registry: {registry_client.registry_address} "
                  f"(signer {registry_client.signer_address[:10]}...)")

        pruner = TFIDFPruner(max_nodes=cfg["graph"]["max_nodes"])
        graph_pipeline = GraphPipeline(pruner=pruner)

        retriever = None
        if rag_index_path and Path(rag_index_path).exists():
            from ..rag.retriever import build_retriever_from_index
            retriever = build_retriever_from_index(
                rag_index_path,
                top_k=cfg["rag"]["top_k"],
                max_context_tokens=cfg["rag"]["max_context_tokens"],
            )

        fuzzer = None
        if fuzz:
            fuzzer = FuzzingOrchestrator(
                confidence_threshold=cfg["fuzzing"]["confidence_threshold"],
                forge_runs=cfg["fuzzing"]["forge_runs"],
                forge_timeout=cfg["fuzzing"]["forge_timeout"],
                medusa_timeout=cfg["fuzzing"]["medusa_timeout"],
                trident_timeout=cfg["fuzzing"]["trident_timeout"],
                rpc_url=rpc_url or cfg.get("registry", {}).get("rpc_url"),
            )

        return cls(
            model=model,
            graph_pipeline=graph_pipeline,
            retriever=retriever,
            fuzzer=fuzzer,
            registry_client=registry_client,
            model_version=cfg["model"]["encoder_name"],
            device=device,
            confidence_threshold=cfg["fuzzing"]["confidence_threshold"],
        )
