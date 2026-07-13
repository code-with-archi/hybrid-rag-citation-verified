"""Streamlit UI for the hybrid RAG + citation-verification pipeline.

Run with:
    streamlit run app.py

Works in two modes, auto-detected:
  - Offline demo mode  (no ANTHROPIC_API_KEY set, or sentence-transformers
    not installed): uses TfidfEmbedder / LexicalOverlapReranker /
    LexicalOverlapVerifier so you can try the UI with zero setup.
  - Production mode (ANTHROPIC_API_KEY set): uses real Claude generation
    + LLM-judge verification. Cross-encoder reranking is used
    automatically if sentence-transformers is installed, else falls back
    to the lexical reranker.
"""
from __future__ import annotations

import os

import streamlit as st

from hybrid_rag import Chunk, TfidfEmbedder, chunk_text
from hybrid_rag.hybrid_retriever import HybridRetriever
from hybrid_rag.reranker import LexicalOverlapReranker

st.set_page_config(page_title="Hybrid RAG + Citation Verification", layout="wide")

SAMPLE_DOCS = {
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


def _has_sentence_transformers() -> bool:
    try:
        import sentence_transformers  # noqa: F401

        return True
    except ImportError:
        return False


# ---------------------------------------------------------------- sidebar --
st.sidebar.title("Settings")

api_key_input = st.sidebar.text_input(
    "Anthropic API key (optional)",
    value=os.environ.get("ANTHROPIC_API_KEY", ""),
    type="password",
    help="Leave blank to use offline demo backends (no LLM calls, no cost).",
)
has_key = bool(api_key_input.strip())
has_st = _has_sentence_transformers()

backend_choice = st.sidebar.radio(
    "Generation + verification backend",
    ["Claude (Anthropic)", "Groq (free API)", "Ollama (local, no key)"],
    index=0 if has_key else 1,
)

groq_key_input = None
ollama_model = None

if backend_choice == "Groq (free API)":
    groq_key_input = st.sidebar.text_input(
        "Groq API key",
        value=os.environ.get("GROQ_API_KEY", ""),
        type="password",
        help="Free, no card required: https://console.groq.com/keys",
    )
    st.sidebar.info("Using Groq's free hosted API for generation + verification")
elif backend_choice == "Ollama (local, no key)":
    ollama_model = st.sidebar.text_input("Ollama model", value="llama3.1")
    st.sidebar.info(f"Fully local mode via Ollama ({ollama_model}) — requires Ollama running")
else:
    if has_key:
        st.sidebar.success("Using Claude for generation + verification")
    else:
        st.sidebar.warning("No Anthropic API key entered yet")

st.sidebar.caption(
    f"Cross-encoder reranker: {'available' if has_st else 'not installed → using lexical fallback'}"
)

retrieve_k = st.sidebar.slider("Candidates from hybrid retrieval", 4, 30, 10)
rerank_k = st.sidebar.slider("Chunks passed to the generator after rerank", 1, 10, 4)

st.sidebar.markdown("---")
st.sidebar.caption("Documents")
uploaded = st.sidebar.file_uploader("Upload .txt files", type=["txt"], accept_multiple_files=True)
use_sample = st.sidebar.checkbox("Include built-in sample docs (Acme Corp)", value=not uploaded)


def _build_judge():
    """Returns (judge, error_type) for whichever backend is selected in the sidebar."""
    if backend_choice == "Groq (free API)":
        from hybrid_rag.groq_llm import GroqError, GroqJudgeVerifier

        return GroqJudgeVerifier(api_key=groq_key_input), GroqError
    elif backend_choice == "Ollama (local, no key)":
        from hybrid_rag.local_llm import OllamaError, OllamaJudgeVerifier

        return OllamaJudgeVerifier(model=ollama_model), OllamaError
    else:
        from hybrid_rag.citation_verifier import LLMJudgeVerifier

        return LLMJudgeVerifier(api_key=api_key_input), Exception


# ------------------------------------------------------- verifier stress test --
st.sidebar.markdown("---")
run_stress_test = st.sidebar.button("🧪 Run verifier stress test")

if run_stress_test:
    from hybrid_rag.citation_verifier import CitationVerifier
    from hybrid_rag.generator import GeneratedAnswer

    st.subheader("🧪 Verifier stress test")
    st.caption(
        "A hand-built answer with one TRUE claim and one deliberately FALSE claim, "
        f"checked by your configured backend ({backend_choice}). This proves the "
        "verifier can say ❌, not just ✅."
    )

    fake_generated = GeneratedAnswer(
        text=(
            "Acme's Q3 2025 revenue was $42 million, up 12% year over year [1]. "
            "The company ended the quarter with 5,000 total employees [2]."
        ),
        label_to_chunk_id={1: "quarterly_report.txt::0", 2: "quarterly_report.txt::3"},
        label_to_text={
            1: "Acme Corp reported total revenue of $42 million in Q3 2025, up 12% year over year.",
            2: "Headcount grew by 45 employees, ending the quarter at 1,210 total staff.",
        },
    )
    st.markdown("**Fabricated test answer:**")
    st.write(fake_generated.text)
    st.caption("(Sentence 2 is deliberately wrong — the source says 1,210 employees, not 5,000.)")

    try:
        judge, error_type = _build_judge()
        with st.spinner(f"Verifying via {backend_choice}..."):
            report = CitationVerifier(judge=judge).verify(fake_generated)
    except Exception as e:
        st.error(f"Stress test failed to run: {e}")
        st.stop()

    for r in report.results:
        icon = "✅" if r.supported else "❌"
        with st.container(border=True):
            st.markdown(f"{icon} **[{r.label}]** → `{r.chunk_id}`")
            st.caption(f"Claim: {r.claim}")
            st.caption(f"Reason: {r.reason}")

    if any(not r.supported for r in report.results):
        st.success("✅ Stress test passed: the verifier correctly caught the fabricated claim.")
    else:
        st.error(
            "⚠️ The verifier marked the fabricated 5,000-employee claim as supported — "
            "it should have said ❌. This would indicate a problem with the judge backend."
        )
    st.markdown("---")


# ------------------------------------------------------------- build index --
@st.cache_resource(show_spinner="Building index...")
def build_index(doc_items: tuple[tuple[str, str], ...]):
    chunks: list[Chunk] = []
    for source, text in doc_items:
        chunks.extend(chunk_text(text, source=source, target_sentences=2, overlap_sentences=1))
    embedder = TfidfEmbedder()
    retriever = HybridRetriever(chunks, embedder)
    return retriever


doc_items: list[tuple[str, str]] = []
if use_sample:
    doc_items.extend(SAMPLE_DOCS.items())
if uploaded:
    for f in uploaded:
        doc_items.append((f.name, f.read().decode("utf-8", errors="ignore")))

st.title("Hybrid RAG — with Citation Verification")
st.caption("Dense + BM25 retrieval → cross-encoder rerank → cited answer → every citation independently fact-checked")

if not doc_items:
    st.info("Upload at least one .txt file, or leave the sample docs checked, to get started.")
    st.stop()

retriever = build_index(tuple(doc_items))

query = st.text_input("Ask a question about the documents:", placeholder="e.g. How much does the paid plan cost?")
run = st.button("Run", type="primary", disabled=not query.strip())

if not run:
    st.stop()

# --------------------------------------------------------------- retrieval --
with st.expander("Stage 1 — Hybrid retrieval (BM25 + dense, RRF-fused)", expanded=False):
    candidates = retriever.retrieve(query, top_k=retrieve_k)
    for c in candidates:
        st.markdown(
            f"**`{c.chunk.id}`** &nbsp;·&nbsp; dense_rank={c.dense_rank} &nbsp;·&nbsp; "
            f"bm25_rank={c.bm25_rank} &nbsp;·&nbsp; fused_score={c.fused_score:.4f}"
        )
        st.caption(c.chunk.text)

# ---------------------------------------------------------------- rerank ----
if has_st:
    from hybrid_rag.reranker import CrossEncoderReranker

    reranker = CrossEncoderReranker()
else:
    reranker = LexicalOverlapReranker()

with st.expander("Stage 2 — Reranking", expanded=False):
    ranked = reranker.rerank(query, candidates, top_n=rerank_k)
    for r in ranked:
        st.markdown(f"**`{r.chunk.id}`** &nbsp;·&nbsp; score={r.rerank_score:.3f}")
        st.caption(r.chunk.text)

# -------------------------------------------------------------- generation --
st.subheader("Answer")

backend_ready = (
    (backend_choice == "Claude (Anthropic)" and has_key)
    or (backend_choice == "Groq (free API)" and bool((groq_key_input or "").strip()))
    or (backend_choice == "Ollama (local, no key)")
)

if not backend_ready:
    st.warning(
        "No key entered for the selected backend — showing the top reranked passages instead "
        "of a generated answer. Enter a key (or switch to Ollama) in the sidebar."
    )
    for r in ranked:
        st.markdown(f"- {r.chunk.text}  `[{r.chunk.id}]`")
    st.stop()

from hybrid_rag.citation_verifier import CitationVerifier

if backend_choice == "Groq (free API)":
    from hybrid_rag.groq_llm import GroqGenerator

    generator = GroqGenerator(api_key=groq_key_input)
elif backend_choice == "Ollama (local, no key)":
    from hybrid_rag.local_llm import OllamaGenerator

    generator = OllamaGenerator(model=ollama_model)
else:
    from hybrid_rag.generator import ClaudeGenerator

    generator = ClaudeGenerator(api_key=api_key_input)

judge, backend_error_type = _build_judge()
verifier = CitationVerifier(judge=judge)

try:
    with st.spinner(f"Generating cited answer via {backend_choice}..."):
        generated = generator.generate(query, ranked)

    with st.spinner("Verifying every citation against its source..."):
        report = verifier.verify(generated)
except backend_error_type as e:
    st.error(str(e))
    st.stop()
except Exception as e:
    st.error(f"Generation/verification failed: {e}")
    st.stop()

col1, col2 = st.columns([3, 2])

with col1:
    st.markdown("**Cited answer**")
    st.write(generated.text)

    st.markdown("**Annotated answer** (⚠️ = citation failed verification)")
    st.write(report.annotated_text(generated.text))

with col2:
    st.markdown("**Verification report**")
    total = len(report.results)
    bad = len(report.unsupported)
    if total == 0:
        st.info("No citations were found to verify.")
    elif bad == 0:
        st.success(f"{total}/{total} citations verified as supported.")
    else:
        st.error(f"{total - bad}/{total} citations verified — {bad} FAILED")

    for r in report.results:
        icon = "✅" if r.supported else "❌"
        with st.container(border=True):
            st.markdown(f"{icon} **[{r.label}]** → `{r.chunk_id}`")
            st.caption(f"Claim: {r.claim}")
            st.caption(f"Reason: {r.reason}")

    if report.uncited_sentences:
        st.markdown("**Uncited sentences** (no citation attached at all)")
        for s in report.uncited_sentences:
            st.caption(f"• {s}")

    with st.expander("Sources shown to the model"):
        for label, text in generated.label_to_text.items():
            st.markdown(f"**[{label}]** `{generated.label_to_chunk_id[label]}`")
            st.caption(text)
