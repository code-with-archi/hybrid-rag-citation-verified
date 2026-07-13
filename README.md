# hybrid-rag-citation-verified

A RAG pipeline that does hybrid retrieval, cross-encoder reranking, and something most RAG projects skip: it actually checks whether every citation in the answer is true.

**Live demo:** https://hybrid-rag-citation-verified-9xebwd3zhnmh6nzlecubqp.streamlit.app/
**Repo:** https://github.com/code-with-archi/hybrid-rag-citation-verified

Most RAG demos stop at "retrieve some chunks, ask the model to answer using them." The problem is that a chunk being the most relevant search result doesn't mean the model's sentence about it is accurate. Numbers get swapped, comparisons get flipped, citations get attached to the wrong nearby sentence. This project adds a separate verification pass that goes back and checks each individual claim against the exact source it was cited to.

## How it works

1. **Hybrid retrieval.** The query is searched two ways at once: BM25 (keyword matching) and dense embeddings (semantic similarity). BM25 catches exact terms, names, and numbers that embeddings tend to blur past. Embeddings catch paraphrases that keyword search misses. The two ranked lists are merged using Reciprocal Rank Fusion, which combines them by rank instead of raw score, so there's no need to normalize BM25's unbounded scores against cosine similarity's bounded ones.

2. **Cross-encoder reranking.** The top candidates from step 1 get re-scored by a cross-encoder, which reads the query and each chunk together instead of comparing separate embeddings. This is much more accurate but too slow to run on an entire corpus, so it only touches the narrow shortlist retrieval already produced.

3. **Generation.** Claude (or Groq, or a local Ollama model) writes the answer using only the reranked chunks, and is required to cite a source label after every factual sentence.

4. **Citation verification.** This is the part that's usually missing. Every claim and its attached citation get pulled out of the answer and checked independently: does this specific source actually say this specific thing? A second pass, separate from generation, catches errors that the model's own confidence would have missed.

## Why it's built this way

Retrieval and reranking are split into two stages because they optimize for different things. Retrieval needs to cast a wide net cheaply (recall). Reranking needs to be precise on a small set (precision). Trying to do both in one step means compromising on one or the other.

Verification is a separate pass from generation for a similar reason. Asking a model to "only cite sources you're confident about" while it's writing is just a self-report, not an actual check. A second pass that only sees the claim and the one source it's paired with, with no other context to lean on, catches mistakes that slip past the generator.

## Screenshots

Retrieval stage, showing both dense and BM25 ranks for each candidate chunk before fusion:

![Retrieval stage](screenshots/01_retrieval.png)

Reranking stage, cross-encoder scores narrowing the candidates down to the real shortlist:

![Reranking stage](screenshots/02_reranking.png)

The generated answer next to its verification report, each citation checked individually with a reason:

![Answer and verification report](screenshots/03_answer_verification.png)

The exact source chunks shown to the model, so you can see for yourself whether the citations actually hold up:

![Sources shown to the model](screenshots/04_sources.png)

## Backends

Every stage has a real backend and a lightweight offline fallback, so the whole thing runs and can be tested without needing an API key or a model download.

| Stage | Real backend | Offline fallback |
|---|---|---|
| Dense embeddings | SentenceTransformerEmbedder, VoyageEmbedder | TfidfEmbedder |
| Reranking | CrossEncoderReranker (ms-marco-MiniLM) | LexicalOverlapReranker |
| Generation | ClaudeGenerator, GroqGenerator, OllamaGenerator | none, generation needs an actual LLM |
| Verification | LLMJudgeVerifier, GroqJudgeVerifier, OllamaJudgeVerifier, NLIVerifier | LexicalOverlapVerifier |

The fallbacks are clearly weaker and are documented as such in each class. Use the real backend for anything beyond quick local testing.

## Running it with the frontend

```bash
pip install -r requirements.txt
streamlit run app.py
```

This opens a browser UI where you can upload your own text files (or use the built in sample docs), ask a question, and watch it go through retrieval, reranking, the generated answer, and a full citation-by-citation verification report. There's also a sidebar button to run a stress test that feeds the verifier a deliberately wrong claim, so you can watch it catch a real error instead of just seeing green checkmarks.

You can pick your generation backend in the sidebar: Claude, Groq, or a fully local Ollama model.

## Three ways to run generation

**Claude.** Needs an Anthropic API key, has a small cost per call, generally the strongest results.

**Groq.** Free hosted API, no card required, runs open models like Llama 3.3 on fast dedicated hardware. Your document text still goes to Groq's servers, so it's free but not private.

```bash
pip install groq
export GROQ_API_KEY=gsk_...
```

**Ollama.** Fully local and fully free, nothing leaves your machine, but it needs a reasonably capable computer and the answers are noticeably weaker than Claude or Groq since it's running a smaller open model.

```bash
# install from https://ollama.com/download, then:
ollama pull llama3.1
```

All three plug into the same pipeline interface, so switching backends is just swapping which generator and verifier object you pass in.

## Quickstart without the UI

```bash
pip install -r requirements.txt
python demo.py
```

This runs two demos fully offline: a retrieval and reranking walkthrough, and a citation verification example that deliberately includes one true claim and one fabricated one, so you can see it get caught.

## Minimal code example

```python
from hybrid_rag import HybridRAGPipeline, SentenceTransformerEmbedder, chunk_text
from hybrid_rag.generator import ClaudeGenerator
from hybrid_rag.citation_verifier import LLMJudgeVerifier
from hybrid_rag.reranker import CrossEncoderReranker

chunks = []
for doc_id, text in your_documents.items():
    chunks += chunk_text(text, source=doc_id)

pipeline = HybridRAGPipeline(
    chunks=chunks,
    embedder=SentenceTransformerEmbedder(),
    generator=ClaudeGenerator(),
    verifier_judge=LLMJudgeVerifier(),
    reranker=CrossEncoderReranker(),
)

result = pipeline.query("What's the free tier limit?")
print(result.answer)
print(result.annotated_answer)      # same text, failed citations marked with a warning
print(result.verification.summary())
```

## What this doesn't do

There's no vector database. Everything is held in memory, which is fine up to tens of thousands of chunks. For a larger corpus you'd swap in FAISS or pgvector behind the same interface.

It only checks citations, not every uncited sentence for general accuracy. Uncited sentences are surfaced separately so you can decide whether to require citations everywhere.

The lexical fallback verifier and reranker are for offline testing only. They're word overlap heuristics, not real relevance or entailment models, and shouldn't be used for anything you actually care about being correct.
