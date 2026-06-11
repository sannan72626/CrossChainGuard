"""
tree-sitter based Solidity graph extractor (no solc required).

Replaces the crude 5-type regex fallback with a real concrete-syntax-tree walk
that produces a rich, vulnerability-informative graph:
  - Nodes mapped to the unified 40-type schema (FunctionDef, ExternalCall,
    DelegateCall, ArithOp, Loop, Conditional, Transfer, MsgSender, BlockInfo,
    StateWrite, Revert, ...).
  - AST-child edges (CST parent→child).
  - Control-flow edges (sequential statements; branch into if/for/while bodies).
  - Data-flow edges (identifier write → subsequent reads within a function).

Works across all Solidity versions (tree-sitter is error-recovering and
grammar-version-agnostic), which is exactly why we use it instead of Slither
(no per-contract solc download needed).
"""

from __future__ import annotations

import re
from typing import Optional

from .extractor_evm import RawGraph
from .schema import EDGE_TYPE_TO_IDX, node_type_to_idx

_PARSER = None


def _get_parser():
    global _PARSER
    if _PARSER is None:
        import tree_sitter_solidity as tss
        from tree_sitter import Language, Parser
        _PARSER = Parser(Language(tss.language()))
    return _PARSER


# tree-sitter CST node type → unified schema type
_TS_MAP = {
    "function_definition": "FunctionDef",
    "modifier_definition": "Modifier",
    "constructor_definition": "Constructor",
    "fallback_receive_definition": "Fallback",
    "contract_declaration": "Interface",
    "interface_declaration": "Interface",
    "library_declaration": "Library",
    "struct_declaration": "Struct",
    "enum_declaration": "Enum",
    "event_definition": "Emit",
    "state_variable_declaration": "StorageVar",
    "variable_declaration_statement": "LocalVar",
    "variable_declaration": "LocalVar",
    "parameter": "Param",
    "if_statement": "Conditional",
    "for_statement": "Loop",
    "while_statement": "Loop",
    "do_while_statement": "Loop",
    "return_statement": "Return",
    "emit_statement": "Emit",
    "revert_statement": "Revert",
    "try_statement": "Conditional",
    "binary_expression": "ArithOp",
    "unary_expression": "BitwiseOp",
    "assignment_expression": "Assignment",
    "augmented_assignment_expression": "StateWrite",
    "call_expression": "InternalCall",
    "member_expression": "StateRead",
    "array_access": "Array",
    "mapping": "Mapping",
    "array_type": "Array",
    "struct_expression": "Struct",
    "type_cast_expression": "Cast",
    "number_literal": "Literal",
    "string_literal": "Literal",
    "boolean_literal": "Literal",
    "hex_string_literal": "Literal",
    "identifier": "LocalVar",
    "import_directive": "Import",
    "inheritance_specifier": "Inheritance",
    "modifier_invocation": "Modifier",
    "inline_assembly_statement": "ExternalCall",   # assembly = high risk
    "assembly_statement": "ExternalCall",
}

# Text patterns that refine a node into a more specific (vuln-relevant) type
_TRANSFER_RE = re.compile(r"\.(transfer|send)\b")
_EXTCALL_RE = re.compile(r"\.call\b|\.call\{")
_DELEGATE_RE = re.compile(r"\.delegatecall\b")
_STATICCALL_RE = re.compile(r"\.staticcall\b")
_SELFDESTRUCT_RE = re.compile(r"\b(selfdestruct|suicide)\b")
_REQUIRE_RE = re.compile(r"\b(require|assert)\b")
_TXORIGIN_RE = re.compile(r"\btx\.origin\b")
_MSGSENDER_RE = re.compile(r"\bmsg\.(sender|value)\b")
_BLOCKINFO_RE = re.compile(r"\bblock\.(timestamp|number|difficulty)\b|\bnow\b|\bblockhash\b")
_APPROVE_RE = re.compile(r"\b(approve|transferFrom)\b")


def _refine_type(ts_type: str, text: str) -> str:
    """Use the node's source text to pick a more specific vuln-relevant type."""
    if ts_type == "call_expression" or ts_type == "member_expression":
        if _DELEGATE_RE.search(text):
            return "DelegateCall"
        if _EXTCALL_RE.search(text) or _STATICCALL_RE.search(text):
            return "ExternalCall"
        if _TRANSFER_RE.search(text):
            return "Transfer"
        if _SELFDESTRUCT_RE.search(text):
            return "SelfDestruct"
        if _REQUIRE_RE.search(text):
            return "Revert"
        if _APPROVE_RE.search(text):
            return "Approve"
        if _TXORIGIN_RE.search(text):
            return "MsgSender"
        if _MSGSENDER_RE.search(text):
            return "MsgSender"
        if _BLOCKINFO_RE.search(text):
            return "BlockInfo"
    return _TS_MAP.get(ts_type, "UNK")


# CST node types that we keep as graph nodes (skip pure punctuation/keywords)
_KEEP = set(_TS_MAP.keys()) | {
    "call_expression", "member_expression", "expression_statement",
    "block_statement", "function_body",
}
# statement-level types for control-flow edges
_STMT_TYPES = {
    "expression_statement", "variable_declaration_statement", "if_statement",
    "for_statement", "while_statement", "do_while_statement", "return_statement",
    "emit_statement", "revert_statement", "inline_assembly_statement",
}


class TreeSitterEVMExtractor:
    """Rich AST+CFG+DFG extractor for Solidity via tree-sitter (no solc)."""

    def __init__(self, max_nodes_cap: int = 1200):
        self.max_nodes_cap = max_nodes_cap

    def extract(self, source_code: str, chain: str = "eth") -> RawGraph:
        try:
            return self._extract(source_code, chain)
        except Exception:
            # Fall back to the regex extractor on any parse failure
            from .extractor_evm import EVMExtractor
            return EVMExtractor()._extract_fallback(source_code, chain)

    def _extract(self, source: str, chain: str) -> RawGraph:
        parser = _get_parser()
        src_bytes = source.encode("utf-8", errors="ignore")
        tree = parser.parse(src_bytes)

        g = RawGraph(source_code=source, chain=chain)
        node_id: dict[int, int] = {}     # cst node id -> graph index
        # data-flow tracking: identifier name -> last writer graph index
        last_write: dict[str, int] = {}

        def text_of(n) -> str:
            return src_bytes[n.start_byte:n.end_byte].decode("utf-8", errors="ignore")

        def add_node(cst_node, depth: int) -> int:
            idx = len(g.node_type_indices)
            t = text_of(cst_node)[:120]
            unified = _refine_type(cst_node.type, t)
            g.node_type_indices.append(node_type_to_idx(unified))
            g.node_attrs.append({"depth": depth, "in_degree": 0, "out_degree": 0})
            node_id[cst_node.id] = idx
            return idx

        def add_edge(s: int, d: int, etype: str):
            g.edges.append((s, d, EDGE_TYPE_TO_IDX[etype]))
            g.node_attrs[s]["out_degree"] += 1
            g.node_attrs[d]["in_degree"] += 1

        # DFS walk: build nodes for kept types, AST-child edges, CF + DF edges
        def walk(cst, parent_idx: Optional[int], depth: int, prev_stmt: list):
            cur_idx = parent_idx
            if cst.type in _KEEP:
                cur_idx = add_node(cst, depth)
                if parent_idx is not None:
                    add_edge(parent_idx, cur_idx, "ast_child")

                # Control-flow: link consecutive statements in a block
                if cst.type in _STMT_TYPES:
                    if prev_stmt and prev_stmt[0] is not None:
                        add_edge(prev_stmt[0], cur_idx, "control_flow")
                    prev_stmt[0] = cur_idx

                # Data-flow: identifier reads link from last writer
                if cst.type == "identifier":
                    name = text_of(cst)
                    if name in last_write:
                        add_edge(last_write[name], cur_idx, "data_flow")
                # Assignments register a write on their LHS identifier
                if cst.type in ("assignment_expression", "augmented_assignment_expression",
                                "variable_declaration_statement"):
                    lhs = cst.child_by_field_name("left") or (cst.children[0] if cst.children else None)
                    if lhs is not None:
                        nm = text_of(lhs)
                        nm = re.split(r"[^\w]", nm.strip())[0] if nm else ""
                        if nm:
                            last_write[nm] = cur_idx

            if len(g.node_type_indices) >= self.max_nodes_cap:
                return

            # New statement scope for blocks
            child_prev = [None] if cst.type in ("function_body", "block_statement") else prev_stmt
            for ch in cst.children:
                walk(ch, cur_idx if cur_idx is not None else parent_idx, depth + 1, child_prev)

        walk(tree.root_node, None, 0, [None])
        g.num_nodes = len(g.node_type_indices)

        if g.num_nodes == 0:
            g.node_type_indices.append(0)
            g.node_attrs.append({"depth": 0, "in_degree": 0, "out_degree": 0})
            g.num_nodes = 1
        return g
