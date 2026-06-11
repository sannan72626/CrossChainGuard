"""
Solana (Rust/Anchor) graph extractor.
Calls an external Rust CLI tool (syn-extractor) if available, otherwise
falls back to regex-based extraction. The output is mapped to the same
unified schema as the EVM extractor — the GNN sees identical feature space.

Solana-specific on-chain state features (for T3-Honeypot head) are also
collected here: mint/freeze authority flags, LP lock status, buy/sell ratio.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .extractor_evm import RawGraph
from .schema import EDGE_TYPE_TO_IDX, node_type_to_idx, rust_node_to_idx


@dataclass
class SolanaOnChainFeatures:
    """
    Tabular on-chain state vector for T3-Solana honeypot detection.
    These cannot be derived from source code alone (B5 fix).
    All fields are normalised to [0, 1] for the neural network.
    """
    mint_authority_revoked: float = 0.0   # 1.0 = revoked (safer)
    freeze_authority_revoked: float = 0.0
    lp_locked: float = 0.0               # 1.0 = locked
    lp_lock_duration_norm: float = 0.0   # lock duration / 365 days, capped at 1
    buy_sell_ratio: float = 1.0           # sell_volume / buy_volume, >1 suspicious
    top_holder_pct: float = 0.0           # % held by top wallet (0–1)
    holder_count_norm: float = 0.0        # holder_count / 10000, capped at 1
    creator_sold: float = 0.0             # 1.0 = creator has sold
    failed_sell_count_norm: float = 0.0   # failed sells / 100, capped at 1
    age_days_norm: float = 0.0            # token age / 365, capped at 1
    # padding to reach tabular_input_dim=16
    _pad0: float = 0.0
    _pad1: float = 0.0
    _pad2: float = 0.0
    _pad3: float = 0.0
    _pad4: float = 0.0
    _pad5: float = 0.0

    def to_list(self) -> list[float]:
        import dataclasses
        return [getattr(self, f.name) for f in dataclasses.fields(self)]


class SolanaExtractor:
    """
    Extracts AST + CFG + DFG from Solana Rust/Anchor programs.
    Uses `syn-extractor` CLI (a small Rust binary wrapping the `syn` crate)
    if available, else regex fallback.
    """

    _ANCHOR_ACCOUNT_PAT = re.compile(r"#\[account[^\]]*\]")
    _FN_PAT = re.compile(r"\bpub\s+(?:async\s+)?fn\s+(\w+)\s*\(")
    _TRANSFER_PAT = re.compile(r"\btransfer\s*\(|\btoken::transfer\b|\bspl_token")
    _MINT_PAT = re.compile(r"\bmint_to\s*\(|\btoken::mint_to\b")
    _REQUIRE_PAT = re.compile(r"\brequire[_!]|require!\s*\(")
    _EXTERNAL_CPI_PAT = re.compile(r"\binvoke\b|\binvoke_signed\b|\bcpi::")
    _STATE_WRITE_PAT = re.compile(r"\bctx\.accounts\.\w+\.\w+\s*=")
    _EMIT_PAT = re.compile(r"\bemit!\s*\(")

    def __init__(self, syn_extractor_path: Optional[str] = None, timeout: int = 30):
        self.syn_extractor_path = syn_extractor_path or "syn-extractor"
        self.timeout = timeout
        self._tool_available = self._check_tool()

    # ── Public API ────────────────────────────────────────────────────────────

    def extract(self, source_code: str) -> RawGraph:
        if self._tool_available:
            graph = self._extract_with_syn(source_code)
        else:
            graph = self._extract_fallback(source_code)
        return graph

    def extract_onchain_features(self, token_metadata: dict) -> SolanaOnChainFeatures:
        """
        Convert raw on-chain metadata dict (from RPC or API) to normalised features.
        token_metadata keys (all optional, default to safe/unknown values):
          mint_authority, freeze_authority, lp_info, holders, trades, created_at
        """
        f = SolanaOnChainFeatures()

        f.mint_authority_revoked = float(
            token_metadata.get("mint_authority") is None
        )
        f.freeze_authority_revoked = float(
            token_metadata.get("freeze_authority") is None
        )

        lp = token_metadata.get("lp_info", {})
        f.lp_locked = float(lp.get("locked", False))
        lock_days = lp.get("lock_duration_days", 0)
        f.lp_lock_duration_norm = min(lock_days / 365.0, 1.0)

        trades = token_metadata.get("trades", {})
        buy_vol = trades.get("buy_volume", 1.0) or 1.0
        sell_vol = trades.get("sell_volume", 0.0)
        f.buy_sell_ratio = min(sell_vol / buy_vol, 5.0) / 5.0  # normalise to [0,1]

        holders = token_metadata.get("holders", {})
        f.top_holder_pct = min(holders.get("top_pct", 0.0), 1.0)
        f.holder_count_norm = min(holders.get("count", 0) / 10_000.0, 1.0)

        creator = token_metadata.get("creator", {})
        f.creator_sold = float(creator.get("sold", False))

        f.failed_sell_count_norm = min(
            token_metadata.get("failed_sells", 0) / 100.0, 1.0
        )

        import datetime
        created = token_metadata.get("created_at")
        if created:
            try:
                age = (datetime.datetime.utcnow() - datetime.datetime.fromisoformat(created)).days
                f.age_days_norm = min(age / 365.0, 1.0)
            except Exception:
                pass

        return f

    # ── syn-extractor CLI ─────────────────────────────────────────────────────

    def _extract_with_syn(self, source: str) -> RawGraph:
        with tempfile.NamedTemporaryFile(suffix=".rs", mode="w", delete=False) as f:
            f.write(source)
            tmp = Path(f.name)
        try:
            result = subprocess.run(
                [self.syn_extractor_path, str(tmp), "--json"],
                capture_output=True, text=True, timeout=self.timeout,
            )
            data = json.loads(result.stdout) if result.stdout.strip() else {}
            return self._parse_syn_json(data, source)
        except Exception:
            return self._extract_fallback(source)
        finally:
            tmp.unlink(missing_ok=True)

    def _parse_syn_json(self, data: dict, source: str) -> RawGraph:
        graph = RawGraph(source_code=source, chain="solana")
        if not data or "nodes" not in data:
            return self._extract_fallback(source)

        node_id_map: dict[str, int] = {}

        def get_or_add(key: str, rust_type: str, depth: int = 0) -> int:
            if key not in node_id_map:
                idx = len(graph.node_type_indices)
                node_id_map[key] = idx
                graph.node_type_indices.append(rust_node_to_idx(rust_type))
                graph.node_attrs.append({"depth": depth, "in_degree": 0, "out_degree": 0})
            return node_id_map[key]

        def add_edge(s: int, d: int, etype: str) -> None:
            graph.edges.append((s, d, EDGE_TYPE_TO_IDX.get(etype, 0)))
            graph.node_attrs[s]["out_degree"] += 1
            graph.node_attrs[d]["in_degree"] += 1

        for node in data["nodes"]:
            idx = get_or_add(str(node["id"]), node.get("type", "UNK"), node.get("depth", 0))

        for edge in data.get("edges", []):
            src = node_id_map.get(str(edge["src"]))
            dst = node_id_map.get(str(edge["dst"]))
            if src is not None and dst is not None:
                add_edge(src, dst, edge.get("type", "ast_child"))

        graph.num_nodes = len(graph.node_type_indices)
        return graph

    # ── Regex fallback ────────────────────────────────────────────────────────

    def _extract_fallback(self, source: str) -> RawGraph:
        graph = RawGraph(source_code=source, chain="solana")

        # Root module node
        graph.node_type_indices.append(node_type_to_idx("Import"))
        graph.node_attrs.append({"depth": 0, "in_degree": 0, "out_degree": 0})
        root_idx = 0
        next_idx = 1

        for m in self._FN_PAT.finditer(source):
            fn_start = m.end()
            body = self._extract_body(source, fn_start)

            graph.node_type_indices.append(node_type_to_idx("FunctionDef"))
            graph.node_attrs.append({"depth": 1, "in_degree": 0, "out_degree": 0})
            fn_idx = next_idx
            next_idx += 1
            graph.edges.append((root_idx, fn_idx, EDGE_TYPE_TO_IDX["ast_child"]))
            graph.node_attrs[root_idx]["out_degree"] += 1
            graph.node_attrs[fn_idx]["in_degree"] += 1

            def add_child(node_type: str, etype: str) -> None:
                nonlocal next_idx
                graph.node_type_indices.append(node_type_to_idx(node_type))
                graph.node_attrs.append({"depth": 2, "in_degree": 0, "out_degree": 0})
                cidx = next_idx
                next_idx += 1
                graph.edges.append((fn_idx, cidx, EDGE_TYPE_TO_IDX[etype]))
                graph.node_attrs[fn_idx]["out_degree"] += 1
                graph.node_attrs[cidx]["in_degree"] += 1

            if self._TRANSFER_PAT.search(body):
                add_child("Transfer", "ast_child")
            if self._MINT_PAT.search(body):
                add_child("Emit", "ast_child")
            if self._REQUIRE_PAT.search(body):
                add_child("Revert", "control_flow")
            if self._EXTERNAL_CPI_PAT.search(body):
                add_child("ExternalCall", "ast_child")
            if self._STATE_WRITE_PAT.search(body):
                add_child("StateWrite", "data_flow")
            if self._EMIT_PAT.search(body):
                add_child("Emit", "ast_child")

        graph.num_nodes = len(graph.node_type_indices)

        if graph.num_nodes == 0:
            graph.node_type_indices.append(0)
            graph.node_attrs.append({"depth": 0, "in_degree": 0, "out_degree": 0})
            graph.num_nodes = 1

        return graph

    def _extract_body(self, source: str, start: int) -> str:
        depth = 0
        body_start = None
        for i, ch in enumerate(source[start:], start):
            if ch == "{":
                depth += 1
                if body_start is None:
                    body_start = i
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return source[body_start:i] if body_start else ""
        return ""

    def _check_tool(self) -> bool:
        try:
            r = subprocess.run(
                [self.syn_extractor_path, "--version"],
                capture_output=True, timeout=5,
            )
            return r.returncode == 0
        except Exception:
            return False
