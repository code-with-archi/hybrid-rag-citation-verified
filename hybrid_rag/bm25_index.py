"""BM25 lexical index — catches exact keyword/entity/acronym matches that
dense embeddings often blur over (product codes, error strings, names).
"""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    def __init__(self, corpus_texts: list[str]):
        self._tokenized = [tokenize(t) for t in corpus_texts]
        self._bm25 = BM25Okapi(self._tokenized)

    def scores(self, query: str) -> np.ndarray:
        return np.asarray(self._bm25.get_scores(tokenize(query)))
