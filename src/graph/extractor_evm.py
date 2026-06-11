"""
EVM (Solidity) graph extractor using Slither.
Produces AST + CFG + DFG edges, maps all node types to the unified schema.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .schema import (
    EDGE_TYPE_TO_IDX,
    solidity_node_to_idx,
    node_type_to_idx,
)


@dataclass
class RawGraph:
    """Chain-agnostic graph before torch conversion."""
    node_type_indices: list[int] = field(default_factory=list)   # per-node unified type
    node_attrs: list[dict] = field(default_factory=list)          # extra attrs (depth, degree)
    # edges as (src, dst, edge_type_idx)
    edges: list[tuple[int, int, int]] = field(default_factory=list)
    num_nodes: int = 0
    source_code: str = ""
    chain: str = "eth"


class EVMExtractor:
    """
    Runs Slither on a Solidity source file and builds a RawGraph.
    Slither's --print call-graph + cfg output is parsed into AST, CFG, DFG edges.
    Falls back to a text-only graph (function-level nodes) if Slither fails.
    """

    def __init__(self, solc_version: Optional[str] = None, timeout: int = 60):
        self.solc_version = solc_version
        self.timeout = timeout
        self._slither_available = self._check_slither()

    # ── Public API ────────────────────────────────────────────────────────────

    def extract(self, source_code: str, chain: str = "eth") -> RawGraph:
        with tempfile.NamedTemporaryFile(suffix=".sol", mode="w", delete=False) as f:
            f.write(source_code)
            tmp_path = Path(f.name)

        try:
            if self._slither_available:
                graph = self._extract_with_slither(tmp_path, source_code, chain)
            else:
                graph = self._extract_fallback(source_code, chain)
        finally:
            tmp_path.unlink(missing_ok=True)

        return graph

    # ── Slither-based extraction ──────────────────────────────────────────────

    def _extract_with_slither(self, path: Path, source: str, chain: str) -> RawGraph:
        cmd = ["slither", str(path), "--json", "-"]
        if self.solc_version:
            cmd += ["--solc-remaps", f"@=node_modules/@"]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            data = json.loads(result.stdout) if result.stdout.strip() else {}
        except (subprocess.TimeoutExpired, json.JSONDecodeError, Exception):
            return self._extract_fallback(source, chain)

        return self._parse_slither_json(data, source, chain)

    def _parse_slither_json(self, data: dict, source: str, chain: str) -> RawGraph:
        graph = RawGraph(source_code=source, chain=chain)

        if not data or "results" not in data:
            return self._extract_fallback(source, chain)

        node_id_map: dict[str, int] = {}

        def get_or_add_node(node_key: str, node_type_str: str, depth: int = 0) -> int:
            if node_key not in node_id_map:
                idx = len(graph.node_type_indices)
                node_id_map[node_key] = idx
                graph.node_type_indices.append(solidity_node_to_idx(node_type_str))
                graph.node_attrs.append({"depth": depth, "in_degree": 0, "out_degree": 0})
            return node_id_map[node_key]

        def add_edge(src: int, dst: int, etype: str) -> None:
            eidx = EDGE_TYPE_TO_IDX.get(etype, 0)
            graph.edges.append((src, dst, eidx))
            graph.node_attrs[src]["out_degree"] += 1
            graph.node_attrs[dst]["in_degree"] += 1

        # Parse contracts → functions → nodes
        for contract in data.get("results", {}).get("contracts", []):
            c_name = contract.get("name", "Contract")
            c_idx = get_or_add_node(c_name, "ContractDefinition")

            for func in contract.get("functions", []):
                f_name = f"{c_name}.{func.get('name', 'fn')}"
                f_idx = get_or_add_node(f_name, "FunctionDefinition", depth=1)
                add_edge(c_idx, f_idx, "ast_child")

                prev_node: Optional[int] = None
                for i, node in enumerate(func.get("nodes", [])):
                    n_type = node.get("type", "UNK")
                    n_key = f"{f_name}.n{i}"
                    n_idx = get_or_add_node(n_key, n_type, depth=2)
                    add_edge(f_idx, n_idx, "ast_child")

                    # CFG edge: sequential control flow
                    if prev_node is not None:
                        add_edge(prev_node, n_idx, "control_flow")
                    prev_node = n_idx

                    # DFG: state reads/writes create data-flow edges
                    for read_var in node.get("reads", []):
                        rkey = f"var:{read_var}"
                        r_idx = get_or_add_node(rkey, "StateRead")
                        add_edge(r_idx, n_idx, "data_flow")

                    for write_var in node.get("writes", []):
                        wkey = f"var:{write_var}"
                        w_idx = get_or_add_node(wkey, "StateWrite")
                        add_edge(n_idx, w_idx, "data_flow")

        graph.num_nodes = len(graph.node_type_indices)

        if graph.num_nodes == 0:
            return self._extract_fallback(source, chain)

        return graph

    # ── Text-based fallback ───────────────────────────────────────────────────

    def _extract_fallback(self, source: str, chain: str) -> RawGraph:
        """
        Regex-based lightweight fallback when Slither is unavailable or fails.
        Identifies function boundaries and key statement types.
        """
        import re

        graph = RawGraph(source_code=source, chain=chain)

        # Contract node
        contract_match = re.search(r"\bcontract\s+(\w+)", source)
        contract_name = contract_match.group(1) if contract_match else "Contract"
        graph.node_type_indices.append(node_type_to_idx("Interface"))
        graph.node_attrs.append({"depth": 0, "in_degree": 0, "out_degree": 0})
        contract_idx = 0

        # Function nodes
        func_pattern = re.compile(
            r"\bfunction\s+(\w+)\s*\([^)]*\)\s*(?:external|public|internal|private|view|pure|payable|\s)*"
        )
        external_call_pat = re.compile(r"\.\s*call\s*\{|\btransfer\s*\(|\bsend\s*\(")
        state_write_pat = re.compile(r"\b\w+\s*=\s*[^=]")
        revert_pat = re.compile(r"\brevert\b|\brequire\b|\bassert\b")

        func_idx = 1
        for m in func_pattern.finditer(source):
            # Find function body
            start = m.end()
            depth = 0
            body_start = None
            for ci, ch in enumerate(source[start:], start):
                if ch == "{":
                    depth += 1
                    if body_start is None:
                        body_start = ci
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        body = source[body_start:ci] if body_start else ""
                        break
            else:
                body = ""

            fn_name = m.group(1)
            graph.node_type_indices.append(node_type_to_idx("FunctionDef"))
            graph.node_attrs.append({"depth": 1, "in_degree": 0, "out_degree": 0})
            graph.edges.append((contract_idx, func_idx, EDGE_TYPE_TO_IDX["ast_child"]))
            graph.node_attrs[contract_idx]["out_degree"] += 1
            graph.node_attrs[func_idx]["in_degree"] += 1

            child_idx = func_idx + 1

            if external_call_pat.search(body):
                graph.node_type_indices.append(node_type_to_idx("ExternalCall"))
                graph.node_attrs.append({"depth": 2, "in_degree": 0, "out_degree": 0})
                graph.edges.append((func_idx, child_idx, EDGE_TYPE_TO_IDX["ast_child"]))
                graph.node_attrs[func_idx]["out_degree"] += 1
                graph.node_attrs[child_idx]["in_degree"] += 1
                child_idx += 1

            if state_write_pat.search(body):
                graph.node_type_indices.append(node_type_to_idx("StateWrite"))
                graph.node_attrs.append({"depth": 2, "in_degree": 0, "out_degree": 0})
                graph.edges.append((func_idx, child_idx, EDGE_TYPE_TO_IDX["data_flow"]))
                graph.node_attrs[func_idx]["out_degree"] += 1
                graph.node_attrs[child_idx]["in_degree"] += 1
                child_idx += 1

            if revert_pat.search(body):
                graph.node_type_indices.append(node_type_to_idx("Revert"))
                graph.node_attrs.append({"depth": 2, "in_degree": 0, "out_degree": 0})
                graph.edges.append((func_idx, child_idx, EDGE_TYPE_TO_IDX["control_flow"]))
                graph.node_attrs[func_idx]["out_degree"] += 1
                graph.node_attrs[child_idx]["in_degree"] += 1
                child_idx += 1

            func_idx = child_idx

        graph.num_nodes = len(graph.node_type_indices)

        # Ensure at least one node
        if graph.num_nodes == 0:
            graph.node_type_indices.append(0)
            graph.node_attrs.append({"depth": 0, "in_degree": 0, "out_degree": 0})
            graph.num_nodes = 1

        return graph

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _check_slither(self) -> bool:
        try:
            r = subprocess.run(
                ["slither", "--version"], capture_output=True, timeout=5
            )
            return r.returncode == 0
        except Exception:
            return False
