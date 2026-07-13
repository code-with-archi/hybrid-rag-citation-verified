"""Fully local generation + verification using Ollama — no API key, no
per-query cost, no internet after the model is pulled once.

Setup (one-time):
    1. Install Ollama: https://ollama.com/download
    2. Pull a model:   ollama pull llama3.1        (or mistral, phi3, qwen2.5, ...)
    3. Ollama runs a local server automatically on http://localhost:11434

These classes implement the exact same interface as ClaudeGenerator and
LLMJudgeVerifier, so they're drop-in replacements — nothing else in the
pipeline needs to change:

    from hybrid_rag.local_llm import OllamaGenerator, OllamaJudgeVerifier

    pipeline = HybridRAGPipeline(
        chunks=chunks,
        embedder=SentenceTransformerEmbedder(),
        generator=OllamaGenerator(model="llama3.1"),
        verifier_judge=OllamaJudgeVerifier(model="llama3.1"),
        reranker=CrossEncoderReranker(),
    )
"""
from __future__ import annotations

import json
import re

import requests

from .citation_verifier import ClaimCitation, VerificationResult
from .generator import SYSTEM_PROMPT, GeneratedAnswer, _build_context_block
from .reranker import RankedChunk


class OllamaError(RuntimeError):
    pass


def _call_ollama(host: str, model: str, system: str | None, prompt: str, timeout: int = 120) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    try:
        resp = requests.post(
            f"{host.rstrip('/')}/api/chat",
            json={"model": model, "messages": messages, "stream": False},
            timeout=timeout,
        )
    except requests.exceptions.ConnectionError as e:
        raise OllamaError(
            f"Could not reach Ollama at {host}. Is it installed and running? "
            "Install: https://ollama.com/download — then run `ollama serve` "
            f"(or just open the app) and `ollama pull {model}`."
        ) from e

    if resp.status_code == 404:
        raise OllamaError(
            f"Ollama is running but model '{model}' isn't pulled yet. Run: ollama pull {model}"
        )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


class OllamaGenerator:
    """Drop-in local replacement for ClaudeGenerator. No API key required."""

    def __init__(self, model: str = "llama3.1", host: str = "http://localhost:11434"):
        self._model = model
        self._host = host

    def generate(self, query: str, ranked: list[RankedChunk]) -> GeneratedAnswer:
        context_block, label_to_chunk_id, label_to_text = _build_context_block(ranked)
        user_msg = f"SOURCES:\n\n{context_block}\n\nQUESTION: {query}"
        text = _call_ollama(self._host, self._model, SYSTEM_PROMPT, user_msg)
        return GeneratedAnswer(text=text, label_to_chunk_id=label_to_chunk_id, label_to_text=label_to_text)


class OllamaJudgeVerifier:
    """Drop-in local replacement for LLMJudgeVerifier. No API key required.

    Verifies each (claim, cited source) pair one at a time rather than
    batched — local open models are noticeably less reliable than Claude
    at returning a large, strictly-valid JSON array in one shot, and a
    single bad item would otherwise fail the whole batch. One-at-a-time
    is slower but much more robust for this model class.
    """

    def __init__(self, model: str = "llama3.1", host: str = "http://localhost:11434"):
        self._model = model
        self._host = host

    def verify(self, pairs: list[ClaimCitation]) -> list[VerificationResult]:
        results = []
        for p in pairs:
            prompt = (
                "Does SOURCE support CLAIM? 'Support' means the source directly states or "
                "clearly implies the claim — being on the same topic is not enough. Pay close "
                "attention to numbers, dates, negations, and comparisons matching exactly.\n\n"
                f"SOURCE: {p.source_text}\n\nCLAIM: {p.claim}\n\n"
                'Respond with ONLY this JSON, no other text: '
                '{"supported": true|false, "confidence": 0.0-1.0, "reason": "one short sentence"}'
            )
            raw = _call_ollama(self._host, self._model, None, prompt)
            raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
            try:
                j = json.loads(raw)
                supported = bool(j["supported"])
                confidence = float(j.get("confidence", 0.5))
                reason = j.get("reason", "")
            except (json.JSONDecodeError, KeyError, ValueError):
                # local models occasionally wrap/garble JSON — fail safe as unverified
                # rather than crash the whole verification pass
                supported = False
                confidence = None
                reason = f"Could not parse judge response, flagged as unverified: {raw[:120]!r}"

            results.append(
                VerificationResult(
                    claim=p.claim,
                    label=p.label,
                    chunk_id=p.chunk_id,
                    supported=supported,
                    confidence=confidence,
                    reason=reason,
                    method="ollama_judge",
                )
            )
        return results
