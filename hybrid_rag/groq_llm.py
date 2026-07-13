"""Generation + verification via Groq — free hosted API tier, no local
hardware needed, much faster than local Ollama models, but still a
hosted third party (your document text is sent to Groq's servers).

Setup (one-time):
    1. pip install groq
    2. Get a free API key: https://console.groq.com/keys (no card required)
    3. export GROQ_API_KEY=gsk_...   (or pass api_key= directly)

Drop-in replacements for ClaudeGenerator / LLMJudgeVerifier:

    from hybrid_rag.groq_llm import GroqGenerator, GroqJudgeVerifier

    pipeline = HybridRAGPipeline(
        chunks=chunks,
        embedder=SentenceTransformerEmbedder(),
        generator=GroqGenerator(),
        verifier_judge=GroqJudgeVerifier(),
        reranker=CrossEncoderReranker(),
    )
"""
from __future__ import annotations

import json
import os
import re

from .citation_verifier import ClaimCitation, VerificationResult
from .generator import SYSTEM_PROMPT, GeneratedAnswer, _build_context_block
from .reranker import RankedChunk

DEFAULT_MODEL = "llama-3.3-70b-versatile"


class GroqError(RuntimeError):
    pass


def _call_groq(client, model: str, system: str | None, prompt: str, max_tokens: int = 1024) -> str:
    from groq import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError

    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    try:
        resp = client.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens)
    except AuthenticationError as e:
        raise GroqError(
            "Groq rejected the API key. Get a free key at https://console.groq.com/keys "
            "and pass it as api_key= or set GROQ_API_KEY."
        ) from e
    except RateLimitError as e:
        raise GroqError(
            "Hit Groq's free-tier rate limit. Wait a bit and retry, or check your usage at "
            "https://console.groq.com/settings/limits."
        ) from e
    except APIConnectionError as e:
        raise GroqError("Could not reach Groq's API — check your internet connection.") from e
    except APIStatusError as e:
        raise GroqError(f"Groq API returned an error ({e.status_code}): {e.message}") from e

    return resp.choices[0].message.content


class GroqGenerator:
    """Drop-in replacement for ClaudeGenerator, using Groq's free API."""

    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None, max_tokens: int = 1024):
        from groq import Groq

        self._client = Groq(api_key=api_key or os.environ.get("GROQ_API_KEY"))
        self._model = model
        self._max_tokens = max_tokens

    def generate(self, query: str, ranked: list[RankedChunk]) -> GeneratedAnswer:
        context_block, label_to_chunk_id, label_to_text = _build_context_block(ranked)
        user_msg = f"SOURCES:\n\n{context_block}\n\nQUESTION: {query}"
        text = _call_groq(self._client, self._model, SYSTEM_PROMPT, user_msg, self._max_tokens)
        return GeneratedAnswer(text=text, label_to_chunk_id=label_to_chunk_id, label_to_text=label_to_text)


class GroqJudgeVerifier:
    """Drop-in replacement for LLMJudgeVerifier, using Groq's free API.

    Batches all (claim, source) pairs for a query into a single call —
    Groq-hosted models are reliable enough at structured JSON output
    (unlike small local Ollama models) that one-at-a-time isn't needed.
    """

    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None, max_tokens: int = 1500):
        from groq import Groq

        self._client = Groq(api_key=api_key or os.environ.get("GROQ_API_KEY"))
        self._model = model
        self._max_tokens = max_tokens

    def verify(self, pairs: list[ClaimCitation]) -> list[VerificationResult]:
        if not pairs:
            return []

        items = [{"index": i, "claim": p.claim, "source": p.source_text} for i, p in enumerate(pairs)]
        prompt = (
            "For each item, decide whether SOURCE actually supports CLAIM. "
            "'Supports' means the source directly states or clearly implies the claim — "
            "topical relevance is not enough, and pay close attention to numbers, dates, "
            "negations, and comparisons matching exactly.\n\n"
            "Respond with ONLY a JSON array, one object per item, no other text:\n"
            '[{"index": 0, "supported": true|false, "confidence": 0.0-1.0, "reason": "one short sentence"}]\n\n'
            f"ITEMS:\n{json.dumps(items, indent=2)}"
        )
        raw = _call_groq(self._client, self._model, None, prompt, self._max_tokens)
        raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()

        try:
            judgments = json.loads(raw)
        except json.JSONDecodeError:
            # fail safe: mark everything unverified rather than crash the pipeline
            return [
                VerificationResult(
                    claim=p.claim, label=p.label, chunk_id=p.chunk_id,
                    supported=False, confidence=None,
                    reason=f"Judge response was not valid JSON, flagged as unverified: {raw[:120]!r}",
                    method="groq_judge",
                )
                for p in pairs
            ]

        results = []
        for j in judgments:
            p = pairs[j["index"]]
            results.append(
                VerificationResult(
                    claim=p.claim,
                    label=p.label,
                    chunk_id=p.chunk_id,
                    supported=bool(j["supported"]),
                    confidence=float(j.get("confidence", 0.5)),
                    reason=j.get("reason", ""),
                    method="groq_judge",
                )
            )
        return results
