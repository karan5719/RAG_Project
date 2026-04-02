import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "phase2"))
sys.path.append(os.path.join(os.path.dirname(__file__), "phase1"))

import streamlit as st
import time
from hybrid_retriever import hybrid_retrieve
import chromadb

from reranker import rerank
from citation_check import check_citation_support

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("📄 RAG Document Assistant")
st.caption("Powered by Llama 3.2 + ChromaDB + Hybrid Retrieval")

# Sidebar
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top-k chunks", min_value=1, max_value=10, value=5)
    show_chunks = st.toggle("Show retrieved chunks", value=True)
    show_latency = st.toggle("Show latency breakdown", value=True)
    st.divider()

    st.caption("Documents loaded:")
    docs_dir = os.path.join(os.path.dirname(__file__), "docs")
    if os.path.exists(docs_dir):
        for f in os.listdir(docs_dir):
            if f.endswith((".pdf", ".docx", ".txt")):
                st.caption(f"  - {f}")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            # Show chunks
            if show_chunks and msg.get("chunks"):
                with st.expander(f"Retrieved {len(msg['chunks'])} chunks"):
                    for i, chunk in enumerate(msg["chunks"], 1):
                        st.markdown(f"**Chunk {i}** — `{chunk['source']}`")
                        st.text(chunk["text"][:400] + "...")
                        st.divider()

            # Show latency
            if show_latency and msg.get("latency"):
                lat = msg["latency"]
                cols = st.columns(3)
                cols[0].metric("Retrieval", f"{lat['retrieval_ms']} ms")
                cols[1].metric("Reranking", f"{lat['rerank_ms']} ms")
                cols[2].metric("Total", f"{lat['total_ms']} ms")

# Chat input
if query := st.chat_input("Ask a question about your documents..."):

    # Store user message
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.markdown(query)

    # Assistant response
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching documents..."):
            total_start = time.time()

            # Retrieval
            t0 = time.time()
            candidates = hybrid_retrieve(query, top_k=top_k * 2)
            retrieval_ms = int((time.time() - t0) * 1000)

            # Reranking
            t0 = time.time()
            reranked = rerank(query, candidates, top_k=top_k)
            rerank_ms = int((time.time() - t0) * 1000)

            # Citation check
            supported, message = check_citation_support(query, reranked)
            total_ms = int((time.time() - total_start) * 1000)

        if not supported:
            response = (
                "I could not find sufficient information in the documents.\n\n"
                f"_{message}_"
            )
            st.markdown(response)

            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "chunks": [],
                "latency": {
                    "retrieval_ms": retrieval_ms,
                    "rerank_ms": rerank_ms,
                    "total_ms": total_ms
                }
            })

        else:
            # Build answer
            context = "\n\n".join([
                f"[{i+1}] {c.get_content()[:500]}"
                for i, c in enumerate(reranked)
            ])

            answer = f"### 📌 Answer\n\n{context[:1200]}..."

            st.markdown(answer)

            chunks_data = [{
                "source": c.metadata.get("file_name", "unknown"),
                "text": c.get_content()
            } for c in reranked]

            # Show chunks
            if show_chunks:
                with st.expander(f"Retrieved {len(reranked)} chunks"):
                    for i, chunk in enumerate(chunks_data, 1):
                        st.markdown(f"**Chunk {i}** — `{chunk['source']}`")
                        st.text(chunk["text"][:400] + "...")
                        st.divider()

            # Show latency
            if show_latency:
                cols = st.columns(3)
                cols[0].metric("Retrieval", f"{retrieval_ms} ms")
                cols[1].metric("Reranking", f"{rerank_ms} ms")
                cols[2].metric("Total", f"{total_ms} ms")

            # Save response
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "chunks": chunks_data,
                "latency": {
                    "retrieval_ms": retrieval_ms,
                    "rerank_ms": rerank_ms,
                    "total_ms": total_ms
                }
            })