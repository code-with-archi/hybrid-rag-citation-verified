"""Dense embedding backends.

All backends implement the same tiny interface: `fit(texts)` (optional,
only used by corpus-fit backends like TF-IDF) and `embed(texts) ->
np.ndarray[n, d]`. This keeps the retriever backend-agnostic so you can
swap TF-IDF for a real sentence embedding model without touching any
other module.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class DenseEmbedder(Protocol):
    def fit(self, texts: list[str]) -> None: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    """Offline, dependency-light default.

    This is NOT a semantic embedding — it's a sparse bag-of-words vector,
    so it will not catch paraphrase/synonym matches the way a real
    sentence-transformer or Voyage embedding will. It exists so the
    pipeline is runnable end-to-end without downloading model weights,
    and so unit tests don't need network access. Swap in
    SentenceTransformerEmbedder or VoyageEmbedder for production use.
    """

    def __init__(self, max_features: int = 20000):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
        self._fitted = False

    def fit(self, texts: list[str]) -> None:
        self._vectorizer.fit(texts)
        self._fitted = True

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder.fit(corpus_texts) must be called before embed().")
        matrix = self._vectorizer.transform(texts)
        return matrix.toarray()


class SentenceTransformerEmbedder:
    """Production dense embedder using sentence-transformers.

    Requires `pip install sentence-transformers` and a first-run download
    of the model weights from Hugging Face, so it needs network access
    the first time it's used. Good default model:
    'sentence-transformers/all-MiniLM-L6-v2' (fast, 384-dim) or
    'BAAI/bge-base-en-v1.5' (stronger, 768-dim).
    """

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> None:
        return  # nothing to fit, model is pretrained

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False))


class VoyageEmbedder:
    """Voyage AI embeddings — Anthropic's recommended embedding provider
    for RAG (https://docs.claude.com/en/docs/build-with-claude/embeddings).

    Requires `pip install voyageai` and a VOYAGE_API_KEY.
    """

    def __init__(self, model_name: str = "voyage-3", api_key: str | None = None):
        import voyageai

        self._client = voyageai.Client(api_key=api_key)
        self._model_name = model_name

    def fit(self, texts: list[str]) -> None:
        return

    def embed(self, texts: list[str]) -> np.ndarray:
        result = self._client.embed(texts, model=self._model_name, input_type="document")
        return np.asarray(result.embeddings)


def cosine_scores(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between one query vector and a matrix of doc vectors."""
    q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
    d_norms = np.linalg.norm(doc_matrix, axis=1, keepdims=True) + 1e-12
    d = doc_matrix / d_norms
    return d @ q
