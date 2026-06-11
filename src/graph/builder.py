"""
Converts RawGraph → torch_geometric HeteroData.
Node features: learned embedding index (int) + structural attrs (3 floats).
Structural attrs are normalised per-graph.
"""

from __future__ import annotations

import torch
from torch_geometric.data import HeteroData

from .extractor_evm import RawGraph
from .pruner import TFIDFPruner
from .schema import NUM_EDGE_TYPES, EDGE_TYPE_TO_IDX


def build_hetero_graph(
    raw: RawGraph,
    pruner: TFIDFPruner | None = None,
) -> HeteroData:
    """
    Returns a HeteroData with:
      data['node'].x         — LongTensor [N] of unified node-type indices
      data['node'].attr      — FloatTensor [N, 3]: (depth, in_degree, out_degree)
                               normalised by per-graph max
      data['node', rel, 'node'].edge_index — LongTensor [2, E_r] per edge type
    """
    N = raw.num_nodes
    if N == 0:
        return _empty_graph()

    # ── Node features ─────────────────────────────────────────────────────────
    node_types = torch.tensor(raw.node_type_indices, dtype=torch.long)  # [N]

    depths = torch.tensor([a["depth"] for a in raw.node_attrs], dtype=torch.float)
    in_deg = torch.tensor([a["in_degree"] for a in raw.node_attrs], dtype=torch.float)
    out_deg = torch.tensor([a["out_degree"] for a in raw.node_attrs], dtype=torch.float)

    # Normalise by per-graph max to [0, 1]
    depths = depths / (depths.max().clamp(min=1))
    in_deg = in_deg / (in_deg.max().clamp(min=1))
    out_deg = out_deg / (out_deg.max().clamp(min=1))

    attr = torch.stack([depths, in_deg, out_deg], dim=1)  # [N, 3]

    # ── Pruning ───────────────────────────────────────────────────────────────
    data = HeteroData()
    data["node"].x = node_types
    data["node"].attr = attr

    # Build per-edge-type index lists
    edge_buckets: dict[int, tuple[list[int], list[int]]] = {
        i: ([], []) for i in range(NUM_EDGE_TYPES)
    }
    for src, dst, etype_idx in raw.edges:
        if src < N and dst < N:
            edge_buckets[etype_idx][0].append(src)
            edge_buckets[etype_idx][1].append(dst)

    edge_type_names = {v: k for k, v in EDGE_TYPE_TO_IDX.items()}
    for etype_idx, (srcs, dsts) in edge_buckets.items():
        rel = edge_type_names[etype_idx]
        if srcs:
            data["node", rel, "node"].edge_index = torch.tensor(
                [srcs, dsts], dtype=torch.long
            )
        else:
            data["node", rel, "node"].edge_index = torch.zeros((2, 0), dtype=torch.long)

    # Apply TF-IDF pruning AFTER building full graph
    if pruner is not None and N > pruner.max_nodes:
        data = pruner.prune(data, raw.node_type_indices)

    return data


def _empty_graph() -> HeteroData:
    from .schema import EDGE_TYPES
    data = HeteroData()
    data["node"].x = torch.zeros(1, dtype=torch.long)
    data["node"].attr = torch.zeros(1, 3)
    for rel in EDGE_TYPES:
        data["node", rel, "node"].edge_index = torch.zeros((2, 0), dtype=torch.long)
    return data


class GraphPipeline:
    """
    End-to-end pipeline: source code → HeteroData.
    Handles chain dispatch and pruner application.
    """

    def __init__(
        self,
        pruner: TFIDFPruner | None = None,
        slither_timeout: int = 60,
        syn_extractor_path: str | None = None,
        evm_backend: str = "treesitter",   # "treesitter" (rich, no solc) | "regex"
    ):
        from .extractor_solana import SolanaExtractor

        if evm_backend == "treesitter":
            from .extractor_treesitter import TreeSitterEVMExtractor
            self.evm_extractor = TreeSitterEVMExtractor()
        else:
            from .extractor_evm import EVMExtractor
            self.evm_extractor = EVMExtractor(timeout=slither_timeout)
        self.sol_extractor = SolanaExtractor(syn_extractor_path=syn_extractor_path)
        self.pruner = pruner

    def __call__(self, source_code: str, chain: str) -> HeteroData:
        chain = chain.lower()
        if chain in ("eth", "bsc", "ethereum", "binance"):
            raw = self.evm_extractor.extract(source_code, chain=chain)
        elif chain in ("solana", "sol"):
            raw = self.sol_extractor.extract(source_code)
        else:
            raise ValueError(f"Unsupported chain: {chain}")
        return build_hetero_graph(raw, pruner=self.pruner)
