"""
TF-IDF node pruning (per CSSDetector 2025).
Scores each graph node by its "importance" using TF-IDF over node-type
sequences across the corpus, then keeps the top-K nodes and all edges
incident to them. Reduces graph size 60-70% while retaining semantically
critical nodes.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import torch
from torch_geometric.data import HeteroData


class TFIDFPruner:
    """
    Corpus-level IDF table is fitted once on the training graphs.
    At inference, TF is computed per graph; TF-IDF scores rank nodes.
    """

    def __init__(self, max_nodes: int = 500):
        self.max_nodes = max_nodes
        self._idf: dict[int, float] = {}
        self._fitted = False

    # ── Fitting ───────────────────────────────────────────────────────────────

    def fit(self, node_type_sequences: list[list[int]]) -> "TFIDFPruner":
        """
        node_type_sequences: list of per-graph node-type-index lists.
        """
        N = len(node_type_sequences)
        df: Counter[int] = Counter()
        for seq in node_type_sequences:
            for t in set(seq):
                df[t] += 1
        self._idf = {t: math.log((N + 1) / (cnt + 1)) + 1.0 for t, cnt in df.items()}
        self._fitted = True
        return self

    # ── Pruning ───────────────────────────────────────────────────────────────

    def prune(self, graph: HeteroData, node_types: list[int]) -> HeteroData:
        """
        Returns a new HeteroData with at most max_nodes nodes.
        graph must have a single node type 'node' and edge types corresponding
        to EDGE_TYPES from schema.py stored as ('node', rel, 'node').
        node_types: integer type index for each node, shape [N].
        """
        N = len(node_types)
        if N <= self.max_nodes:
            return graph

        scores = self._score(node_types)
        keep_mask = torch.zeros(N, dtype=torch.bool)
        topk_idx = torch.topk(scores, k=self.max_nodes).indices
        keep_mask[topk_idx] = True

        # Build index remapping
        old_to_new = torch.full((N,), -1, dtype=torch.long)
        old_to_new[topk_idx] = torch.arange(self.max_nodes)

        pruned = HeteroData()

        # Remap node features
        for key, val in graph["node"].items():
            pruned["node"][key] = val[keep_mask]

        # Remap edges — drop edges touching pruned nodes
        for edge_type, store in graph.edge_items():
            src = store.edge_index[0]
            dst = store.edge_index[1]
            valid = keep_mask[src] & keep_mask[dst]
            new_src = old_to_new[src[valid]]
            new_dst = old_to_new[dst[valid]]
            pruned[edge_type].edge_index = torch.stack([new_src, new_dst])

        return pruned

    # ── Internal ──────────────────────────────────────────────────────────────

    def _score(self, node_types: list[int]) -> torch.Tensor:
        N = len(node_types)
        tf: Counter[int] = Counter(node_types)
        scores = torch.zeros(N)
        for i, t in enumerate(node_types):
            idf = self._idf.get(t, 1.0)
            scores[i] = (tf[t] / N) * idf
        return scores

    # ── Serialization ─────────────────────────────────────────────────────────

    def state_dict(self) -> dict[str, Any]:
        return {"max_nodes": self.max_nodes, "idf": self._idf}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.max_nodes = d["max_nodes"]
        self._idf = {int(k): v for k, v in d["idf"].items()}
        self._fitted = True
