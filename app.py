"""
app.py
──────
Streamlit RAG app — evolved from your original.

Your version:
  load_rag_components() → text_input → retriever.invoke() → rag_chain.invoke()

This version keeps your exact LCEL chain pattern and adds:
  • Streaming responses (tokens appear as they generate)
  • Chat history with st.session_state (multi-turn conversation)
  • Source citations panel — shows which chunks were retrieved + scores
  • In-app file uploader (no need to run ingest.py separately)
  • Graceful "no vectorstore yet" state

Run:
  streamlit run app.py
"""

import os
import tempfile
from pathlib import Path

import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

from config import (
    EMBEDDING_MODEL,
    LLM_MODEL,
    LLM_TEMPERATURE,
    MMR_FETCH_K,
    MMR_LAMBDA,
    RETRIEVER_K,
    VECTORSTORE_DIR,
)
from ingest import ingest

# ──────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Knowledge Base Q&A",
    page_icon="📚",
    layout="wide",
)

# ──────────────────────────────────────────────────────────────
# Helpers — identical to your original format_docs ✓
# ──────────────────────────────────────────────────────────────

def format_docs(docs: list) -> str:
    """Turn retrieved Document objects into a single context string.
    Your original function — unchanged."""
    return "\n\n".join(doc.page_content for doc in docs)


def vectorstore_exists() -> bool:
    return (Path(VECTORSTORE_DIR) / "index.faiss").exists()


# ──────────────────────────────────────────────────────────────
# RAG component loader
# ──────────────────────────────────────────────────────────────

@st.cache_resource
def load_rag_components():
    """
    Your original load_rag_components() — same structure, two upgrades:

    1. Retriever now uses MMR (Maximal Marginal Relevance) instead of a
       hard score threshold. MMR re-ranks candidates to maximise both
       relevance AND diversity — avoids returning 3 near-identical chunks.

    2. LLM uses streaming=True so tokens stream to the UI in real time.
    """
    # ── Embeddings ── your original model, unchanged ✓
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # ── Vectorstore ── your original FAISS.load_local ✓
    vectorstore = FAISS.load_local(
        VECTORSTORE_DIR,
        embeddings,
        allow_dangerous_deserialization=True,   # your original flag ✓
    )

    # ── Retriever ──
    # Your original: as_retriever(score_threshold=0.7, k=3)
    # Upgraded to MMR: fetches fetch_k candidates, re-ranks for diversity
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": RETRIEVER_K,
            "fetch_k": MMR_FETCH_K,
            "lambda_mult": MMR_LAMBDA,
        },
    )

    # ── LLM ── your original ChatOpenAI, streaming added ✓
    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        streaming=True,
    )

    # ── Prompt ──
    # Upgraded from your original: adds chat history + explicit citation instruction
    prompt = PromptTemplate(
        input_variables=["context", "question", "history"],
        template="""You are a helpful assistant answering questions from a personal knowledge base.

Use ONLY the context below to answer. Cite sources naturally in your answer (e.g. "According to notes.txt...").
If the answer isn't in the context, say so clearly — do not make up information.

Conversation so far:
{history}

Context:
{context}

Question: {question}

Answer:""",
    )

    # ── LCEL RAG chain ──
    # Your original pattern ✓ — history injected as an extra passthrough
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
            "history": lambda _: st.session_state.get("history_text", "None"),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain, retriever, vectorstore


# ──────────────────────────────────────────────────────────────
# Session state init
# ──────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []   # [{role, content}]

if "history_text" not in st.session_state:
    st.session_state.history_text = ""


# ──────────────────────────────────────────────────────────────
# Sidebar — file uploader + index status
# ──────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Knowledge Base")

    # ── Upload files ──
    uploaded = st.file_uploader(
        "Upload documents",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
        help="Supported: .txt, .md, .pdf",
    )

    if uploaded and st.button("Index documents", type="primary"):
        data_dir = Path("data")
        data_dir.mkdir(exist_ok=True)

        with st.spinner("Ingesting…"):
            for f in uploaded:
                (data_dir / f.name).write_bytes(f.read())
            summary = ingest(data_dir=str(data_dir))
            # Clear cache so the new docs are picked up
            load_rag_components.clear()

        st.success(
            f"Indexed {summary.get('new_files', 0)} file(s) → "
            f"{summary.get('new_chunks', 0)} new chunks"
)
        st.rerun()

    st.divider()

    # ── Index status ──
    if vectorstore_exists():
        manifest_path = Path("vectorstore/manifest.json")
        if manifest_path.exists():
            import json
            manifest = json.loads(manifest_path.read_text())
            st.caption(f"**{len(manifest['files'])} file(s) indexed**")
            for name, meta in manifest["files"].items():
                st.caption(f"• {name} — {meta['chunk_count']} chunks")
        else:
            st.caption("Vectorstore ready")
    else:
        st.caption("No documents indexed yet. Upload files above.")

    st.divider()

    # ── Clear chat ──
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.session_state.history_text = ""
        st.rerun()


# ──────────────────────────────────────────────────────────────
# Main chat UI
# ──────────────────────────────────────────────────────────────

st.title("📚 Knowledge Base Q&A")

# Guard: no vectorstore yet
if not vectorstore_exists():
    st.info("Upload and index some documents in the sidebar to get started.")
    st.stop()

# Load components
rag_chain, retriever, vectorstore = load_rag_components()

# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # Re-render sources if stored
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander("Sources retrieved", expanded=False):
                for s in msg["sources"]:
                    st.caption(f"**{s['source']}** — score `{s['score']:.3f}`")
                    st.caption(f"> {s['excerpt']}")

# ── Chat input ────────────────────────────────────────────────
question = st.chat_input("Ask a question about your documents…")

if question:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Retrieve sources (separate call so we can display them)
    # This mirrors your original: docs = retriever.invoke(question) ✓
    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        with st.chat_message("assistant"):
            st.warning("No relevant content found in the knowledge base.")
        st.stop()

    # Format sources for display
    # FAISS MMR doesn't return scores directly — we do a second similarity
    # search just to get scores for display (retrieval is already done above)
    scored = vectorstore.similarity_search_with_relevance_scores(question, k=RETRIEVER_K)
    sources = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "score": score,
            "excerpt": doc.page_content[:200] + ("…" if len(doc.page_content) > 200 else ""),
        }
        for doc, score in scored
    ]

    # Stream the answer — upgraded from your rag_chain.invoke() ✓
    with st.chat_message("assistant"):
        # st.write_stream consumes the generator and streams tokens live
        answer = st.write_stream(rag_chain.stream(question))

        # Show sources inline after the answer
        with st.expander("Sources retrieved", expanded=True):
            for s in sources:
                st.caption(f"**{s['source']}** — score `{s['score']:.3f}`")
                st.caption(f"> {s['excerpt']}")

    # Persist to session state
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })

    # Update conversation history for next turn's context
    st.session_state.history_text += f"\nUser: {question}\nAssistant: {answer}\n"
