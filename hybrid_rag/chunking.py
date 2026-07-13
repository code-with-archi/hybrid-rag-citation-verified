"""Document chunking.

Chunks are the atomic retrievable + citable unit. Keep them small enough
that a citation to a chunk is a precise, checkable claim ("this sentence
range says X"), not a vague pointer to a 10-page document.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Iterator


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    metadata: dict = field(default_factory=dict)

    def citation_label(self) -> str:
        return self.metadata.get("title") or self.source


def _split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return _SENT_SPLIT.split(text)


def chunk_text(
    text: str,
    source: str,
    *,
    chunk_id_prefix: str | None = None,
    target_sentences: int = 4,
    overlap_sentences: int = 1,
    metadata: dict | None = None,
) -> list[Chunk]:
    """Split `text` into overlapping sentence-window chunks.

    Sentence-based windows (rather than fixed character windows) avoid
    cutting a claim in half mid-sentence, which is exactly the kind of
    thing that later makes citation verification unreliable.
    """
    sentences = _split_sentences(text)
    if not sentences:
        return []

    prefix = chunk_id_prefix or source
    step = max(target_sentences - overlap_sentences, 1)
    chunks: list[Chunk] = []
    counter = itertools.count()

    for start in range(0, len(sentences), step):
        window = sentences[start : start + target_sentences]
        if not window:
            continue
        chunk_text_value = " ".join(window)
        idx = next(counter)
        chunks.append(
            Chunk(
                id=f"{prefix}::{idx}",
                text=chunk_text_value,
                source=source,
                metadata=dict(metadata or {}),
            )
        )
        if start + target_sentences >= len(sentences):
            break

    return chunks
