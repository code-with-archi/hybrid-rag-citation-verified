"""Citation verification pass.

This is the step most RAG systems skip: after generation, re-check each
individual (claim, cited source) pair and confirm the source actually
entails the claim — not just that it's topically related. A chunk can
be the single most relevant retrieval result for a query and still not
support the specific sentence the model attached it to (this happens
constantly with numbers, dates, negations, and comparisons).

Three interchangeable verifier backends are provided:

- LLMJudgeVerifier   — asks Claude directly "does this source support this
                        claim?" per pair, batched into one JSON call. Best
                        accuracy, needs an API key + network.
- NLIVerifier         — a local cross-encoder NLI model (entailment /
                        neutral / contradiction). No API cost per query,
                        needs network on first run to download weights.
- LexicalOverlapVerifier — offline heuristic fallback (word overlap +
                        number matching). Weak signal — use only for
                        offline testing/demos, not production judgments.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from .bm25_index import tokenize
from .generator import GeneratedAnswer

_BRACKET = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
_NUMS_IN_BRACKET = re.compile(r"\d+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_NUMBER_TOKEN = re.compile(r"\b\d+(?:\.\d+)?%?\b")


@dataclass
class ClaimCitation:
    claim: str
    label: int
    chunk_id: str
    source_text: str


@dataclass
class VerificationResult:
    claim: str
    label: int
    chunk_id: str
    supported: bool
    confidence: float | None
    reason: str
    method: str


@dataclass
class VerificationReport:
    results: list[VerificationResult] = field(default_factory=list)
    uncited_sentences: list[str] = field(default_factory=list)

    @property
    def all_supported(self) -> bool:
        return all(r.supported for r in self.results)

    @property
    def unsupported(self) -> list[VerificationResult]:
        return [r for r in self.results if not r.supported]

    def annotated_text(self, original_text: str) -> str:
        """Return the answer with a ⚠ marker injected right after any
        citation bracket that failed verification, so a human reader can
        spot-check fast. Flagging is per label (not per bracket occurrence):
        if a label was ever found unsupported for any claim, every bracket
        containing that label is marked — over-flagging slightly rather
        than risking hiding a real failure."""
        bad_labels = {r.label for r in self.unsupported}
        if not bad_labels:
            return original_text

        def _mark(match: re.Match) -> str:
            nums = [int(n) for n in _NUMS_IN_BRACKET.findall(match.group(0))]
            flagged = any(n in bad_labels for n in nums)
            marker = " \u26a0\ufe0f[UNVERIFIED]" if flagged else ""
            return f"{match.group(0)}{marker}"

        return _BRACKET.sub(_mark, original_text)

    def summary(self) -> str:
        total = len(self.results)
        bad = len(self.unsupported)
        lines = [f"{total - bad}/{total} citations verified as supported."]
        if self.uncited_sentences:
            lines.append(f"{len(self.uncited_sentences)} factual-looking sentence(s) had no citation at all.")
        for r in self.unsupported:
            lines.append(f"  ✗ [{r.label}] \"{r.claim.strip()}\" — {r.reason}")
        return "\n".join(lines)


def extract_claim_citations(generated: GeneratedAnswer) -> tuple[list[ClaimCitation], list[str]]:
    """Pull out every (clause, cited chunk) pair from the generated answer.

    Walks bracket-by-bracket rather than sentence-by-sentence: the text
    between the end of the previous bracket (or start of text) and the
    start of the current bracket is that bracket's claim. This correctly
    handles compound sentences with more than one citation before the
    final period, e.g. "X happened [1], and Y happened [2]." — each
    clause gets checked against its own citation, not the whole sentence
    against whichever citation happens to sit at the end.
    """
    text = generated.text
    pairs: list[ClaimCitation] = []
    uncited: list[str] = []
    cursor = 0

    for m in _BRACKET.finditer(text):
        raw_slice = text[cursor:m.start()]
        cleaned = raw_slice.lstrip(" .!?,;")
        parts = [p.strip() for p in _SENTENCE_SPLIT.split(cleaned) if p.strip()] if cleaned else []

        claim = parts[-1] if parts else ""
        for extra in parts[:-1]:  # earlier complete sentence(s) in this slice had no citation of their own
            if len(extra.split()) >= 6:
                uncited.append(extra)

        if claim:
            labels = [int(n) for n in _NUMS_IN_BRACKET.findall(m.group(0))]
            for label in labels:
                chunk_id = generated.label_to_chunk_id.get(label)
                source_text = generated.label_to_text.get(label)
                if chunk_id is None or source_text is None:
                    continue  # model hallucinated a label that was never in context
                pairs.append(ClaimCitation(claim=claim, label=label, chunk_id=chunk_id, source_text=source_text))

        cursor = m.end()

    tail = text[cursor:].strip(" .!?,;")
    if tail:
        for part in _SENTENCE_SPLIT.split(tail):
            part = part.strip()
            if len(part.split()) >= 6:
                uncited.append(part)

    return pairs, uncited


class LLMJudgeVerifier:
    """Uses Claude itself as the judge: does `source_text` actually support
    `claim`? Batches all pairs for one query into a single call.
    """

    def __init__(self, model: str = "claude-haiku-4-5-20251001", api_key: str | None = None, max_tokens: int = 1500):
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self._model = model
        self._max_tokens = max_tokens

    def verify(self, pairs: list[ClaimCitation]) -> list[VerificationResult]:
        if not pairs:
            return []

        items = [
            {"index": i, "claim": p.claim, "source": p.source_text}
            for i, p in enumerate(pairs)
        ]
        prompt = (
            "For each item, decide whether SOURCE actually supports CLAIM. "
            "'Supports' means the source directly states or clearly implies the claim — "
            "topical relevance is not enough, and pay close attention to numbers, dates, "
            "negations, and comparisons matching exactly.\n\n"
            "Respond with ONLY a JSON array, one object per item, no other text:\n"
            '[{"index": 0, "supported": true|false, "confidence": 0.0-1.0, "reason": "one short sentence"}]\n\n'
            f"ITEMS:\n{json.dumps(items, indent=2)}"
        )
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
        judgments = json.loads(raw)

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
                    method="llm_judge",
                )
            )
        return results


class NLIVerifier:
    """Local NLI cross-encoder: treats the source chunk as premise and the
    claim as hypothesis, flags anything that isn't clear entailment.
    """

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-base", entailment_threshold: float = 0.6):
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name)
        self._threshold = entailment_threshold
        # standard label order for this model family
        self._labels = ["contradiction", "entailment", "neutral"]

    def verify(self, pairs: list[ClaimCitation]) -> list[VerificationResult]:
        if not pairs:
            return []
        import numpy as np

        scores = self._model.predict([(p.source_text, p.claim) for p in pairs])
        probs = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)

        results = []
        for p, prob_row in zip(pairs, probs):
            entail_p = float(prob_row[self._labels.index("entailment")])
            contra_p = float(prob_row[self._labels.index("contradiction")])
            supported = entail_p >= self._threshold and entail_p > contra_p
            reason = f"entailment={entail_p:.2f}, contradiction={contra_p:.2f}"
            results.append(
                VerificationResult(
                    claim=p.claim, label=p.label, chunk_id=p.chunk_id,
                    supported=supported, confidence=entail_p, reason=reason, method="nli",
                )
            )
        return results


class LexicalOverlapVerifier:
    """Offline heuristic fallback — NOT a reliable entailment check.

    Flags a claim as unsupported if it contains a number/percentage that
    doesn't appear in the source, or if word overlap with the source is
    very low. Use only when no API key / no model download is available
    (e.g. offline demos, unit tests). Swap to LLMJudgeVerifier or
    NLIVerifier for real use — this will both miss real errors and flag
    some correct citations.
    """

    def __init__(self, min_overlap: float = 0.15):
        self._min_overlap = min_overlap

    def verify(self, pairs: list[ClaimCitation]) -> list[VerificationResult]:
        results = []
        for p in pairs:
            claim_tokens = set(tokenize(p.claim))
            source_tokens = set(tokenize(p.source_text))
            overlap = len(claim_tokens & source_tokens) / max(len(claim_tokens), 1)

            claim_numbers = set(_NUMBER_TOKEN.findall(p.claim))
            source_numbers = set(_NUMBER_TOKEN.findall(p.source_text))
            numbers_ok = claim_numbers.issubset(source_numbers)

            supported = overlap >= self._min_overlap and numbers_ok
            reason = f"word_overlap={overlap:.2f}"
            if not numbers_ok:
                reason += f", claim has numbers not found in source: {claim_numbers - source_numbers}"

            results.append(
                VerificationResult(
                    claim=p.claim, label=p.label, chunk_id=p.chunk_id,
                    supported=supported, confidence=overlap, reason=reason, method="lexical_overlap",
                )
            )
        return results


class CitationVerifier:
    """Orchestrates extraction + verification into one call."""

    def __init__(self, judge):
        self._judge = judge

    def verify(self, generated: GeneratedAnswer) -> VerificationReport:
        pairs, uncited = extract_claim_citations(generated)
        results = self._judge.verify(pairs)
        return VerificationReport(results=results, uncited_sentences=uncited)
