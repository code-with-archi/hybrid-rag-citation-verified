from __future__ import annotations

from dataclasses import dataclass

from .chunking import Chunk
from .citation_verifier import CitationVerifier, VerificationReport
from .embeddings import DenseEmbedder
from .generator import ClaudeGenerator, GeneratedAnswer
from .hybrid_retriever import HybridRetriever
from .reranker import CrossEncoderReranker, LexicalOverlapReranker


@dataclass
class RAGResult:
    query: str
    answer: str
    annotated_answer: str
    verification: VerificationReport
    sources: dict[int, str]  # label -> chunk_id, for traceability


class HybridRAGPipeline:
    """query() runs: hybrid retrieve -> rerank -> generate with citations
    -> verify every citation -> return the answer plus a verification
    report that flags anything unsupported.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: DenseEmbedder,
        generator: ClaudeGenerator,
        verifier_judge,
        reranker=None,
        rrf_k: int = 60,
    ):
        self.retriever = HybridRetriever(chunks, embedder, rrf_k=rrf_k)
        self.reranker = reranker or LexicalOverlapReranker()
        self.generator = generator
        self.verifier = CitationVerifier(verifier_judge)

    def query(self, question: str, retrieve_k: int = 20, rerank_k: int = 6) -> RAGResult:
        candidates = self.retriever.retrieve(question, top_k=retrieve_k)
        ranked = self.reranker.rerank(question, candidates, top_n=rerank_k)
        generated: GeneratedAnswer = self.generator.generate(question, ranked)
        report = self.verifier.verify(generated)

        return RAGResult(
            query=question,
            answer=generated.text,
            annotated_answer=report.annotated_text(generated.text),
            verification=report,
            sources=generated.label_to_chunk_id,
        )
