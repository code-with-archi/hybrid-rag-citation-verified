"""Hybrid retrieval: dense (semantic) + BM25 (lexical), fused.

Why fusion instead of picking one: dense embeddings generalize across
paraphrase and synonyms but blur exact terms (SKUs, error codes, names);
BM25 nails exact terms but misses paraphrase. Fusing both retrieves the
union of what either would find alone.

Reciprocal Rank Fusion (RRF) is used instead of a weighted score sum
because BM25 and cosine-similarity scores live on incomparable scales
(BM25 is unbounded, cosine is [-1, 1]) — RRF fuses RANKS, not raw scores,
so it needs no score normalization or tuning to work reasonably well.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bm25_index import BM25Index
from .chunking import Chunk
from .embeddings import DenseEmbedder, cosine_scores


@dataclass
class RetrievedChunk:
    chunk: Chunk
    dense_rank: int | None
    bm25_rank: int | None
    fused_score: float


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder: DenseEmbedder, rrf_k: int = 60):
        if not chunks:
            raise ValueError("HybridRetriever needs at least one chunk.")
        self.chunks = chunks
        self.embedder = embedder
        self.rrf_k = rrf_k

        texts = [c.text for c in chunks]
        self.embedder.fit(texts)
        self._dense_matrix = self.embedder.embed(texts)
        self._bm25 = BM25Index(texts)

    def retrieve(self, query: str, top_k: int = 20) -> list[RetrievedChunk]:
        n = len(self.chunks)

        query_vec = self.embedder.embed([query])[0]
        dense_scores = cosine_scores(query_vec, self._dense_matrix)
        dense_order = np.argsort(-dense_scores)  # best first
        dense_rank_of = {idx: rank for rank, idx in enumerate(dense_order)}

        bm25_scores = self._bm25.scores(query)
        bm25_order = np.argsort(-bm25_scores)
        bm25_rank_of = {idx: rank for rank, idx in enumerate(bm25_order)}

        fused: list[RetrievedChunk] = []
        for idx in range(n):
            d_rank = dense_rank_of.get(idx)
            b_rank = bm25_rank_of.get(idx)
            rrf = 0.0
            if d_rank is not None:
                rrf += 1.0 / (self.rrf_k + d_rank + 1)
            if b_rank is not None:
                rrf += 1.0 / (self.rrf_k + b_rank + 1)
            fused.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    dense_rank=d_rank,
                    bm25_rank=b_rank,
                    fused_score=rrf,
                )
            )

        fused.sort(key=lambda r: r.fused_score, reverse=True)
        return fused[:top_k]
