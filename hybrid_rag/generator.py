"""Generation stage: turn (query, reranked chunks) into a cited answer.

The model is only ever shown the reranked top-N chunks, each labeled with
a small integer, and is instructed to cite that label after every claim.
The label -> chunk_id mapping returned alongside the answer is what lets
the verification pass check each citation against the exact chunk text
the model was looking at (not against a re-fetched or re-ranked version).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from .reranker import RankedChunk

SYSTEM_PROMPT = """You are a careful research assistant. Answer the user's question using ONLY \
the numbered SOURCE passages provided below. Rules:

1. Every factual sentence must end with the label(s) of the source(s) it is based on, \
in square brackets, e.g. "Revenue grew 12% in Q3 [2]." or "...as shown in two reports [1, 3]."
2. If the sources do not contain the answer, say so plainly instead of guessing.
3. Do not cite a source for a claim it does not actually support — an incorrect citation \
is worse than no citation.
4. Do not introduce facts that are not present in the sources.
5. Write in your own words; do not copy long passages verbatim.
"""


@dataclass
class GeneratedAnswer:
    text: str
    label_to_chunk_id: dict[int, str]
    label_to_text: dict[int, str]


def _build_context_block(ranked: list[RankedChunk]) -> tuple[str, dict[int, str], dict[int, str]]:
    lines = []
    label_to_chunk_id: dict[int, str] = {}
    label_to_text: dict[int, str] = {}
    for i, r in enumerate(ranked, start=1):
        label_to_chunk_id[i] = r.chunk.id
        label_to_text[i] = r.chunk.text
        lines.append(f"[{i}] (source: {r.chunk.citation_label()})\n{r.chunk.text}")
    return "\n\n".join(lines), label_to_chunk_id, label_to_text


class ClaudeGenerator:
    def __init__(self, model: str = "claude-sonnet-5", api_key: str | None = None, max_tokens: int = 1024):
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self._model = model
        self._max_tokens = max_tokens

    def generate(self, query: str, ranked: list[RankedChunk]) -> GeneratedAnswer:
        context_block, label_to_chunk_id, label_to_text = _build_context_block(ranked)
        user_msg = f"SOURCES:\n\n{context_block}\n\nQUESTION: {query}"

        resp = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )
        text = "".join(block.text for block in resp.content if getattr(block, "type", None) == "text")
        return GeneratedAnswer(text=text, label_to_chunk_id=label_to_chunk_id, label_to_text=label_to_text)
