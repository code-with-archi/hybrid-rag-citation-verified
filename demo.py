"""Two demos:

1. `demo_retrieval()` — runs hybrid retrieval + reranking end-to-end,
   fully offline (TF-IDF embedder, lexical-overlap reranker). Proves
   BM25+dense fusion and reranking work without any API key or model
   download.

2. `demo_citation_verification()` — feeds the verifier a hand-built
   answer containing one TRUE citation and one deliberately WRONG
   citation (a number that isn't in the source), using the offline
   LexicalOverlapVerifier, and shows it gets flagged and annotated.

Run with real Claude generation + LLM-judge verification (needs
ANTHROPIC_API_KEY set) via `demo_full_pipeline_with_claude()`.
"""
from __future__ import annotations

from hybrid_rag import Chunk, HybridRAGPipeline, TfidfEmbedder, chunk_text
from hybrid_rag.citation_verifier import (
    ClaimCitation,
    CitationVerifier,
    LexicalOverlapVerifier,
)
from hybrid_rag.generator import GeneratedAnswer
from hybrid_rag.hybrid_retriever import HybridRetriever
from hybrid_rag.reranker import LexicalOverlapReranker

DOCS = {
    "quarterly_report.txt": (
        "Acme Corp reported total revenue of $42 million in Q3 2025, up 12% year over year. "
        "Operating margin improved to 18%, driven mainly by lower cloud infrastructure costs. "
        "The company added 340 new enterprise customers during the quarter. "
        "Headcount grew by 45 employees, ending the quarter at 1,210 total staff. "
        "The board approved a $10 million share buyback program for Q4."
    ),
    "product_faq.txt": (
        "Acme's flagship product, Orbit, supports single sign-on via SAML and OIDC. "
        "Orbit's free tier allows up to 3 team members and 500 monthly API calls. "
        "Paid plans start at $29 per user per month and include unlimited API calls. "
        "Data exports are available in CSV and JSON formats on all paid plans. "
        "Orbit does not currently support on-premise deployment; it is cloud-only."
    ),
}


def build_chunks() -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, text in DOCS.items():
        chunks.extend(chunk_text(text, source=source, target_sentences=2, overlap_sentences=1))
    return chunks


def demo_retrieval():
    print("=" * 70)
    print("DEMO 1: hybrid retrieval (BM25 + TF-IDF dense proxy) + reranking")
    print("=" * 70)
    chunks = build_chunks()
    embedder = TfidfEmbedder()
    retriever = HybridRetriever(chunks, embedder)
    reranker = LexicalOverlapReranker()

    query = "How much does the paid plan cost and what is the free tier limit?"
    candidates = retriever.retrieve(query, top_k=10)
    print(f"\nQuery: {query}")
    print(f"\nTop {len(candidates)} fused candidates (dense_rank, bm25_rank, fused_score):")
    for c in candidates:
        print(f"  [{c.chunk.id}] d_rank={c.dense_rank} bm25_rank={c.bm25_rank} score={c.fused_score:.4f}")
        print(f"      {c.chunk.text}")

    ranked = reranker.rerank(query, candidates, top_n=4)
    print(f"\nTop {len(ranked)} after reranking:")
    for r in ranked:
        print(f"  [{r.chunk.id}] score={r.rerank_score:.3f}  {r.chunk.text}")


def demo_citation_verification():
    print("\n" + "=" * 70)
    print("DEMO 2: citation verification pass (catches an unsupported claim)")
    print("=" * 70)

    # Hand-build a GeneratedAnswer as if the model had produced it, with:
    #  - claim [1]: TRUE, matches the source revenue figure exactly
    #  - claim [2]: FALSE, cites a headcount source but states the wrong number
    label_to_chunk_id = {1: "quarterly_report.txt::0", 2: "quarterly_report.txt::1"}
    label_to_text = {
        1: "Acme Corp reported total revenue of $42 million in Q3 2025, up 12% year over year.",
        2: "Headcount grew by 45 employees, ending the quarter at 1,210 total staff.",
    }
    fabricated_answer_text = (
        "Acme's Q3 2025 revenue was $42 million, up 12% year over year [1]. "
        "The company ended the quarter with 2,000 total employees [2]."
    )
    generated = GeneratedAnswer(
        text=fabricated_answer_text,
        label_to_chunk_id=label_to_chunk_id,
        label_to_text=label_to_text,
    )

    verifier = CitationVerifier(judge=LexicalOverlapVerifier())
    report = verifier.verify(generated)

    print("\nGenerated answer:")
    print(" ", generated.text)
    print("\nVerification summary:")
    print(report.summary())
    print("\nAnnotated answer (unsupported citations flagged inline):")
    print(" ", report.annotated_text(generated.text))


def demo_full_pipeline_with_claude():
    """Requires ANTHROPIC_API_KEY. Uses real Claude generation + a real
    Claude LLM-judge verification pass (claude-haiku-4-5-20251001) — set
    reranker=CrossEncoderReranker() too if sentence-transformers + network
    access to Hugging Face are available for a real cross-encoder rerank.
    """
    from hybrid_rag.citation_verifier import LLMJudgeVerifier
    from hybrid_rag.generator import ClaudeGenerator

    chunks = build_chunks()
    pipeline = HybridRAGPipeline(
        chunks=chunks,
        embedder=TfidfEmbedder(),  # swap for SentenceTransformerEmbedder/VoyageEmbedder in production
        generator=ClaudeGenerator(),
        verifier_judge=LLMJudgeVerifier(),
        reranker=LexicalOverlapReranker(),  # swap for CrossEncoderReranker() in production
    )
    result = pipeline.query("How much does the paid plan cost and what is the free tier limit?")
    print("\nAnswer:\n", result.answer)
    print("\nVerification:\n", result.verification.summary())
    print("\nAnnotated:\n", result.annotated_answer)


if __name__ == "__main__":
    demo_retrieval()
    demo_citation_verification()
    print("\n(Skipping demo_full_pipeline_with_claude() — set ANTHROPIC_API_KEY and call it directly to try real generation + LLM-judge verification.)")
