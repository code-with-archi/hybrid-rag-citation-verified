"""Reranking stage.

RRF fusion is good at recall (getting the right chunks INTO the top-20)
but its ranking within that set is a rank-fusion heuristic, not a
learned relevance judgment. A cross-encoder reads the (query, chunk)
pair jointly — much more accurate than comparing two independent
embeddings — but is too slow to run over a whole corpus, so it's only
applied to the small candidate set the hybrid retriever already
narrowed down.
"""
from __future__ import annotations

from dataclasses import dataclass

from .bm25_index import tokenize
from .hybrid_retriever import RetrievedChunk


@dataclass
class RankedChunk:
    chunk: "Chunk"  # noqa: F821 - forward ref, avoids circular import at type-check time
    rerank_score: float


class CrossEncoderReranker:
    """Production reranker using a sentence-transformers CrossEncoder.

    Requires `pip install sentence-transformers` and network access on
    first use to download weights. 'cross-encoder/ms-marco-MiniLM-L-6-v2'
    is a good speed/quality default for English text.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_n: int = 6) -> list[RankedChunk]:
        pairs = [(query, c.chunk.text) for c in candidates]
        scores = self._model.predict(pairs)
        ranked = [RankedChunk(chunk=c.chunk, rerank_score=float(s)) for c, s in zip(candidates, scores)]
        ranked.sort(key=lambda r: r.rerank_score, reverse=True)
        return ranked[:top_n]


class LexicalOverlapReranker:
    """Offline fallback reranker (no model download required).

    Scores each candidate by token-overlap (Jaccard-ish) with the query,
    plus a small length-normalization term. This is a much weaker signal
    than a real cross-encoder — use CrossEncoderReranker whenever network
    access to Hugging Face is available. This exists so the pipeline is
    runnable end-to-end offline and for fast unit tests.
    """

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_n: int = 6) -> list[RankedChunk]:
        q_tokens = set(tokenize(query))
        ranked = []
        for c in candidates:
            d_tokens = set(tokenize(c.chunk.text))
            if not q_tokens or not d_tokens:
                overlap = 0.0
            else:
                overlap = len(q_tokens & d_tokens) / len(q_tokens | d_tokens)
            ranked.append(RankedChunk(chunk=c.chunk, rerank_score=overlap))
        ranked.sort(key=lambda r: r.rerank_score, reverse=True)
        return ranked[:top_n]
