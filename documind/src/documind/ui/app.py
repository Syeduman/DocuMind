"""Streamlit UI for DocuMind — chat with your own documents in the browser.

Run with:
    streamlit run src/documind/ui/app.py

This is an optional interface on top of the same library the CLI uses
(``documind.chunking``, ``documind.embeddings``, ``documind.store``,
``documind.generator``) — nothing here duplicates the retrieval logic.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from documind.chunking import chunk_documents
from documind.config import DEFAULT_CHUNK_OVERLAP_WORDS, DEFAULT_CHUNK_SIZE_WORDS
from documind.embeddings import get_embedder
from documind.generator import extractive_answer, groq_answer
from documind.loaders import load_documents
from documind.store import VectorStore

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SAMPLE_DOCS_DIR = REPO_ROOT / "sample_docs"

st.set_page_config(page_title="DocuMind", page_icon="🔦", layout="wide")


def _build_index(folder: Path, embedder_kind: str) -> VectorStore:
    documents = load_documents(folder)
    chunks = chunk_documents(
        documents,
        chunk_size=DEFAULT_CHUNK_SIZE_WORDS,
        overlap=DEFAULT_CHUNK_OVERLAP_WORDS,
    )
    embedder = get_embedder(embedder_kind)
    return VectorStore.build(chunks, embedder)


def _save_uploads_to_temp(uploaded_files) -> Path:
    tmp_dir = Path(tempfile.mkdtemp(prefix="documind_upload_"))
    for uploaded in uploaded_files:
        (tmp_dir / uploaded.name).write_bytes(uploaded.getvalue())
    return tmp_dir


# --- Sidebar: build the index ---------------------------------------------

with st.sidebar:
    st.header("Your documents")

    source_choice = st.radio(
        "What should DocuMind read?",
        ["Sample documents (Nimbus Robotics demo)", "Upload your own files"],
    )

    uploaded_files = None
    if source_choice == "Upload your own files":
        uploaded_files = st.file_uploader(
            "Drop .txt, .md, or .pdf files",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True,
        )

    embedder_label = st.radio(
        "Matching engine",
        ["Keyword matching — instant, no download", "Semantic matching — needs sentence-transformers"],
        help=(
            "Keyword matching (TF-IDF) works immediately with no setup. "
            "Semantic matching understands meaning beyond shared words, "
            "but requires `pip install documind[neural]` and a one-time model download."
        ),
    )
    embedder_kind = "tfidf" if embedder_label.startswith("Keyword") else "neural"

    answer_mode = st.radio(
        "How should answers be shown?",
        ["Cited source passages — always free", "Ask a free LLM to summarize (Groq)"],
        help=(
            "Groq's free tier needs an API key (no credit card) from "
            "console.groq.com, set as the GROQ_API_KEY environment variable. "
            "Without one, this automatically falls back to source passages."
        ),
    )
    llm = "groq" if "Groq" in answer_mode else "none"

    build_clicked = st.button("Build index", type="primary", use_container_width=True)

if build_clicked:
    if source_choice.startswith("Sample"):
        folder = SAMPLE_DOCS_DIR
    elif uploaded_files:
        folder = _save_uploads_to_temp(uploaded_files)
    else:
        st.sidebar.error("Add at least one file before building the index.")
        folder = None

    if folder is not None:
        with st.spinner("Reading documents and building the index…"):
            try:
                st.session_state.store = _build_index(folder, embedder_kind)
                st.session_state.doc_count = len(load_documents(folder))
            except (ImportError, FileNotFoundError) as exc:
                st.sidebar.error(str(exc))


# --- Main area: ask questions -----------------------------------------------

st.title("🔦 DocuMind")
st.caption("Chat with your own documents — local-first, no API key required.")

store: VectorStore | None = st.session_state.get("store")

if store is None:
    st.info(
        "Add documents in the sidebar and click **Build index** to get started. "
        "The sample documents let you try it immediately."
    )
else:
    st.success(
        f"Indexed {st.session_state.get('doc_count', '?')} document(s) into "
        f"{len(store)} chunks. Ask anything below."
    )

    question = st.text_input("Your question", placeholder="e.g. How many vacation days do I get?")

    if question:
        results = store.search(question, k=4)

        if llm == "groq":
            answer = groq_answer(question, results)
        else:
            answer = extractive_answer(question, results)

        if answer.mode == "groq":
            st.markdown("### Answer")
            st.write(answer.text)
            with st.expander(f"Sources ({len(answer.sources)})"):
                for source in answer.sources:
                    st.markdown(f"- `{source}`")
        else:
            st.markdown("### Most relevant passages")
            if not results:
                st.write("Nothing relevant was found in the indexed documents.")
            for result in results:
                with st.expander(f"`{result.chunk.source}` — relevance {result.score:.2f}"):
                    st.write(result.chunk.text)
