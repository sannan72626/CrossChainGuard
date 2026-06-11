"""
Unified AST node-type schema shared across EVM (Solidity) and Solana (Rust).
Maps chain-specific AST node names to language-agnostic integer indices.
This is what makes the structural branch cross-chain: the GNN sees the same
feature space regardless of source language.
"""

from __future__ import annotations

# ── Language-agnostic node types ──────────────────────────────────────────────
# Keep UNK at 0 so zero-init embeddings serve as a safe default.
NODE_TYPES: list[str] = [
    "UNK",              # 0 — unknown / unclassified
    "FunctionDef",      # 1
    "ExternalCall",     # 2 — call to another contract / cross-program invocation
    "InternalCall",     # 3
    "StateRead",        # 4
    "StateWrite",       # 5
    "Conditional",      # 6 — if / match arm
    "Loop",             # 7 — for / while / loop
    "ArithOp",          # 8 — +, -, *, /
    "BitwiseOp",        # 9
    "Assignment",       # 10
    "Return",           # 11
    "Emit",             # 12 — event emit / log
    "Revert",           # 13 — revert / panic
    "Transfer",         # 14 — ETH/SPL token transfer
    "Approve",          # 15 — ERC-20 approve / SPL delegate
    "MsgSender",        # 16 — msg.sender / signer
    "BlockInfo",        # 17 — block.timestamp, block.number
    "Balance",          # 18 — .balance / lamports
    "SelfDestruct",     # 19
    "DelegateCall",     # 20
    "StorageVar",       # 21 — state variable / account field
    "Param",            # 22 — function parameter
    "LocalVar",         # 23
    "Cast",             # 24 — type cast / as
    "Modifier",         # 25 — Solidity modifier / Rust attribute
    "Inheritance",      # 26 — is / impl Trait
    "Import",           # 27
    "Constructor",      # 28
    "Fallback",         # 29 — fallback / receive
    "Library",          # 30
    "Interface",        # 31
    "Struct",           # 32
    "Enum",             # 33
    "Mapping",          # 34
    "Array",            # 35
    "Literal",          # 36
    "BoolOp",           # 37 — &&, ||, !
    "CompareOp",        # 38 — ==, <, >
    "Unchecked",        # 39 — unchecked {} block
]

NUM_NODE_TYPES: int = len(NODE_TYPES)

_TYPE_TO_IDX: dict[str, int] = {t: i for i, t in enumerate(NODE_TYPES)}

# ── Edge type indices ─────────────────────────────────────────────────────────
EDGE_TYPES: list[str] = ["ast_child", "control_flow", "data_flow"]
NUM_EDGE_TYPES: int = len(EDGE_TYPES)
EDGE_TYPE_TO_IDX: dict[str, int] = {e: i for i, e in enumerate(EDGE_TYPES)}

# ── Solidity → unified mapping ────────────────────────────────────────────────
_SOLIDITY_MAP: dict[str, str] = {
    "FunctionDefinition": "FunctionDef",
    "ModifierDefinition": "Modifier",
    "ContractDefinition": "Interface",
    "StructDefinition": "Struct",
    "EnumDefinition": "Enum",
    "StateVariableDeclaration": "StorageVar",
    "VariableDeclaration": "LocalVar",
    "ParameterList": "Param",
    "ReturnParameters": "Return",
    "ExpressionStatement": "Assignment",
    "IfStatement": "Conditional",
    "ForStatement": "Loop",
    "WhileStatement": "Loop",
    "DoWhileStatement": "Loop",
    "EmitStatement": "Emit",
    "RevertStatement": "Revert",
    "Throw": "Revert",
    "UncheckedStatement": "Unchecked",
    "BinaryOperation": "ArithOp",
    "UnaryOperation": "BitwiseOp",
    "MemberAccess": "StateRead",
    "IndexAccess": "StateRead",
    "FunctionCall": "InternalCall",
    "TypeName": "Cast",
    "Mapping": "Mapping",
    "ArrayTypeName": "Array",
    "Literal": "Literal",
    "Identifier": "LocalVar",
    "EventDefinition": "Emit",
    "InheritanceSpecifier": "Inheritance",
    "ImportDirective": "Import",
    "FallbackFunction": "Fallback",
    "ReceiveEtherFunction": "Fallback",
    "AssemblyCall": "ExternalCall",
    "UsingForDeclaration": "Library",
    "NumberLiteral": "Literal",
    "BooleanLiteral": "Literal",
    "StringLiteral": "Literal",
}

# ── Rust/Anchor → unified mapping ─────────────────────────────────────────────
_RUST_MAP: dict[str, str] = {
    "ItemFn": "FunctionDef",
    "ImplItem": "FunctionDef",
    "TraitItem": "Interface",
    "ItemStruct": "Struct",
    "ItemEnum": "Enum",
    "ItemMod": "Import",
    "ItemUse": "Import",
    "ItemImpl": "Inheritance",
    "Local": "LocalVar",
    "StmtSemi": "Assignment",
    "ExprAssign": "Assignment",
    "ExprCall": "InternalCall",
    "ExprMethodCall": "InternalCall",
    "ExprField": "StateRead",
    "ExprIf": "Conditional",
    "ExprMatch": "Conditional",
    "ExprForLoop": "Loop",
    "ExprLoop": "Loop",
    "ExprWhile": "Loop",
    "ExprReturn": "Return",
    "ExprMacro": "Emit",
    "MacroCall": "Emit",
    "ExprBinary": "ArithOp",
    "ExprUnary": "BitwiseOp",
    "ExprCast": "Cast",
    "ExprLit": "Literal",
    "ExprBlock": "Unchecked",
    "FnArg": "Param",
    "Attribute": "Modifier",
    "ItemConst": "StorageVar",
    "ItemStatic": "StorageVar",
}


def solidity_node_to_idx(slither_node_type: str) -> int:
    unified = _SOLIDITY_MAP.get(slither_node_type, "UNK")
    return _TYPE_TO_IDX.get(unified, 0)


def rust_node_to_idx(syn_node_type: str) -> int:
    unified = _RUST_MAP.get(syn_node_type, "UNK")
    return _TYPE_TO_IDX.get(unified, 0)


def node_type_to_idx(node_type: str) -> int:
    """Accept either a unified type name or a chain-specific name."""
    if node_type in _TYPE_TO_IDX:
        return _TYPE_TO_IDX[node_type]
    if node_type in _SOLIDITY_MAP:
        return _TYPE_TO_IDX[_SOLIDITY_MAP[node_type]]
    if node_type in _RUST_MAP:
        return _TYPE_TO_IDX[_RUST_MAP[node_type]]
    return 0  # UNK
