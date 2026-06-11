"""
Hybrid BM25 + dense retriever.
Returns top-K past audit report excerpts as context strings for the SLM.
BM25: ~0ms. Dense: <10ms. Total overhead: negligible at inference.
"""

from __future__ import annotations

import numpy as np

from .indexer import AuditDocument, HybridIndexer


class HybridRetriever:
    """
    Retrieves top-K audit documents for a given query (contract source code).
    Scores are: alpha * BM25_score + (1-alpha) * cosine_similarity.
    """

    def __init__(
        self,
        indexer: HybridIndexer,
        top_k: int = 5,
        max_context_tokens: int = 512,
        bm25_weight: float = 0.5,
    ):
        self.indexer = indexer
        self.top_k = top_k
        self.max_context_tokens = max_context_tokens
        self.alpha = bm25_weight

    def retrieve(self, query: str) -> list[AuditDocument]:
        """
        Returns top-K documents by hybrid score.
        query: contract source code or description.
        """
        if self.indexer.num_documents == 0:
            return []

        bm25_scores = self._bm25_score(query)
        dense_scores = self._dense_score(query)

        # Normalise each to [0, 1]
        bm25_norm = self._normalise(bm25_scores)
        dense_norm = self._normalise(dense_scores)

        hybrid = self.alpha * bm25_norm + (1 - self.alpha) * dense_norm

        top_indices = np.argsort(hybrid)[::-1][: self.top_k]
        return [self.indexer.documents[i] for i in top_indices]

    def retrieve_as_context(self, query: str) -> str:
        """
        Returns a single context string (truncated) to prepend to the SLM input.
        """
        docs = self.retrieve(query)
        if not docs:
            return ""
        parts: list[str] = []
        for doc in docs:
            snippet = doc.content[: self.max_context_tokens // self.top_k * 4]  # rough char limit
            parts.append(f"[{doc.title}]\n{snippet}")
        return "\n\n---\n\n".join(parts)

    def retrieve_batch(self, queries: list[str]) -> list[str]:
        """Batch retrieval — returns context string per query."""
        return [self.retrieve_as_context(q) for q in queries]

    # ── Scoring ───────────────────────────────────────────────────────────────

    def _bm25_score(self, query: str) -> np.ndarray:
        from .indexer import HybridIndexer
        tokens = HybridIndexer._tokenise(query)
        return np.array(self.indexer._bm25.get_scores(tokens), dtype=np.float32)

    def _dense_score(self, query: str) -> np.ndarray:
        encoder = self.indexer._get_dense_encoder()
        q_emb = encoder.encode(
            [f"query: {query[:512]}"], normalize_embeddings=True
        )  # [1, D]
        doc_embs = self.indexer._dense_embeddings  # [N, D]
        return (doc_embs @ q_emb.T).squeeze(1).astype(np.float32)

    @staticmethod
    def _normalise(scores: np.ndarray) -> np.ndarray:
        mn, mx = scores.min(), scores.max()
        if mx - mn < 1e-8:
            return np.zeros_like(scores)
        return (scores - mn) / (mx - mn)


def build_retriever_from_index(
    index_path: str,
    top_k: int = 5,
    max_context_tokens: int = 512,
    bm25_weight: float = 0.5,
) -> HybridRetriever:
    """Convenience: load index and return a ready retriever."""
    indexer = HybridIndexer(index_path=index_path)
    indexer.load()
    return HybridRetriever(
        indexer=indexer,
        top_k=top_k,
        max_context_tokens=max_context_tokens,
        bm25_weight=bm25_weight,
    )
