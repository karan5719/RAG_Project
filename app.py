import os
import sys
import time
from html import escape

import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "phase2"))
sys.path.append(os.path.join(os.path.dirname(__file__), "phase1"))

from llama_index.core.vector_stores import MetadataFilter, MetadataFilters

from citation_check import check_citation_support
from generation import generate_cited_answer
from hybrid_retriever import hybrid_retrieve
from reranker import rerank
from phase1.config import CHROMA_COLLECTION
from phase1.ingest import ensure_starter_index
from phase1.user_library import (
    DocumentUploadError,
    add_user_document,
    create_conversation,
    list_conversations,
    list_user_documents,
    load_conversation,
    remove_user_document,
    save_conversation_message,
    user_collection_name,
    user_storage_key,
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(ROOT_DIR, "docs")
DOCUMENTS = sorted(
    filename
    for filename in os.listdir(DOCS_DIR)
    if filename.lower().endswith((".pdf", ".md", ".markdown", ".docx", ".txt"))
) if os.path.isdir(DOCS_DIR) else []

st.set_page_config(
    page_title="RAGX",
    page_icon="R",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --paper: #f7f6f2;
        --surface: #ffffff;
        --ink: #252821;
        --muted: #74776e;
        --line: #e5e4dc;
        --accent: #426556;
        --accent-soft: #e8eee8;
    }

    [data-testid="stAppViewContainer"] {
        background: var(--paper);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1080px;
        padding-top: 3rem;
        padding-bottom: 7rem;
    }

    [data-testid="stSidebar"] {
        background: #efeee8;
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] *,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] label *,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: var(--ink) !important;
    }

    [data-testid="stSidebar"] .source-name {
        color: var(--accent) !important;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 2rem;
    }

    [data-testid="stSidebarCollapseButton"],
    [data-testid="stSidebarCollapseButton"] svg {
        color: var(--ink) !important;
        fill: var(--ink) !important;
    }

    h1, h2, h3 {
        color: var(--ink);
        font-family: Georgia, "Times New Roman", serif;
        letter-spacing: -0.035em;
    }

    .brand-mark {
        color: var(--accent);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.16em;
        text-transform: uppercase;
    }

    .hero-eyebrow {
        color: var(--accent);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.15em;
        margin-bottom: 1rem;
        text-transform: uppercase;
    }

    .hero-title {
        color: var(--ink);
        font-family: Georgia, "Times New Roman", serif;
        font-size: clamp(2.6rem, 5vw, 4.1rem);
        font-weight: 400;
        letter-spacing: -0.055em;
        line-height: 1.02;
        margin: 0;
        max-width: 760px;
    }

    .hero-copy {
        color: var(--muted);
        font-size: 1.05rem;
        line-height: 1.7;
        margin: 1.15rem 0 1.6rem;
        max-width: 620px;
    }

    .library-note {
        align-items: center;
        color: var(--muted);
        display: flex;
        font-size: 0.86rem;
        gap: 0.55rem;
        margin-bottom: 2.5rem;
    }

    .library-dot {
        background: var(--accent);
        border-radius: 50%;
        display: inline-block;
        height: 7px;
        width: 7px;
    }

    .section-label {
        color: var(--muted);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        margin: 0.5rem 0 0.8rem;
        text-transform: uppercase;
    }

    .active-header {
        border-bottom: 1px solid var(--line);
        margin-bottom: 1.4rem;
        padding-bottom: 0.8rem;
    }

    .active-header-label {
        color: var(--accent);
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }

    .active-header-copy {
        color: var(--muted);
        font-size: 0.9rem;
        margin: 0.35rem 0 0;
    }

    [data-testid="stChatMessage"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 16px;
        color: var(--ink) !important;
        margin: 0.8rem 0;
        padding: 1rem 1.2rem;
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] * {
        color: var(--ink) !important;
    }

    [data-testid="stChatInput"] {
        border-color: #d8d9d1;
        border-radius: 14px;
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: var(--accent);
        box-shadow: 0 0 0 1px var(--accent);
    }

    .stButton > button {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
        color: var(--ink);
        min-height: 3rem;
        text-align: left;
        transition: border-color 120ms ease, background 120ms ease;
    }

    .stButton > button:hover {
        background: var(--accent-soft);
        border-color: #9eafa2;
        color: var(--ink);
    }

    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }

    [data-testid="stMetric"] [data-testid="stMetricValue"],
    [data-testid="stMetric"] [data-testid="stMetricValue"] * {
        color: var(--ink) !important;
        font-size: 1.4rem !important;
        white-space: nowrap;
    }

    [data-testid="stExpander"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
    }

    .source-name {
        color: var(--accent);
        font-size: 0.82rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

user_key = user_storage_key("local-workspace")
user_documents = list_user_documents(user_key)
history_selector_key = f"conversation_selector_{user_key[:16]}"

if st.session_state.get("local_workspace_key") != user_key:
    conversations = list_conversations(user_key)
    if not conversations:
        conversation_id = create_conversation(user_key)
    else:
        conversation_id = conversations[0]["id"]
    st.session_state["local_workspace_key"] = user_key
    st.session_state["active_conversation_id"] = conversation_id
    st.session_state["messages"] = load_conversation(user_key, conversation_id)
    st.session_state[history_selector_key] = conversation_id
    st.session_state["upload_widget_version"] = 0
    st.session_state.pop("upload_report", None)

conversations = list_conversations(user_key)
if not conversations:
    conversation_id = create_conversation(user_key)
    st.session_state["active_conversation_id"] = conversation_id
    st.session_state["messages"] = []
    st.session_state[history_selector_key] = conversation_id
    conversations = list_conversations(user_key)

conversation_titles = {item["id"]: item["title"] for item in conversations}

with st.sidebar:
    st.markdown('<div class="brand-mark">RAGX</div>', unsafe_allow_html=True)
    st.caption("Local workspace · stored on this machine")

    if st.button("New conversation", use_container_width=True):
        conversation_id = create_conversation(user_key)
        st.session_state["active_conversation_id"] = conversation_id
        st.session_state["messages"] = []
        st.session_state[history_selector_key] = conversation_id
        st.rerun()

    selected_conversation = st.selectbox(
        "Chat history",
        options=[item["id"] for item in conversations],
        key=history_selector_key,
        format_func=lambda value: conversation_titles.get(value, "Conversation"),
    )
    if selected_conversation != st.session_state["active_conversation_id"]:
        st.session_state["active_conversation_id"] = selected_conversation
        st.session_state["messages"] = load_conversation(user_key, selected_conversation)
        st.rerun()

    st.divider()
    st.subheader("Retrieval settings")
    top_k = st.slider("Sources per answer", min_value=1, max_value=10, value=5)
    show_chunks = st.toggle("Show source excerpts", value=True)
    show_latency = st.toggle("Show response timing", value=True)

    st.divider()
    st.subheader(f"Your documents · {len(user_documents)}")
    upload_version = st.session_state.get("upload_widget_version", 0)
    uploaded_files = st.file_uploader(
        "Add PDF, Markdown, TXT, or DOCX files",
        type=["pdf", "md", "markdown", "txt", "docx"],
        accept_multiple_files=True,
        key=f"uploads_{user_key[:12]}_{upload_version}",
    )
    if st.button(
        "Add to library",
        disabled=not uploaded_files,
        use_container_width=True,
    ):
        added_names = []
        upload_errors = []
        with st.status("Adding documents to your library…", expanded=True) as progress:
            for uploaded_file in uploaded_files:
                progress.update(label=f"Indexing {uploaded_file.name}…")
                try:
                    record = add_user_document(
                        user_key,
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                    )
                except DocumentUploadError as error:
                    upload_errors.append(f"{uploaded_file.name}: {error}")
                else:
                    added_names.append(str(record["file_name"]))
            progress.update(
                label=f"Added {len(added_names)} document(s)",
                state="complete",
            )
        st.session_state["upload_report"] = {
            "added": added_names,
            "errors": upload_errors,
        }
        st.session_state["upload_widget_version"] = upload_version + 1
        st.rerun()

    for document in user_documents:
        document_id = str(document["document_id"])
        columns = st.columns([4, 1])
        with columns[0]:
            st.markdown(
                f'<div class="source-name">{escape(str(document["file_name"]))}</div>',
                unsafe_allow_html=True,
            )
            status = "Ready" if document.get("status") == "ready" else "Needs attention"
            st.caption(status)
        with columns[1]:
            if st.button(
                "×",
                key=f"remove_{document_id}",
                help=f"Remove {document['file_name']} from your library",
            ):
                remove_user_document(user_key, document_id)
                st.rerun()

    if DOCUMENTS:
        with st.expander(f"Starter library · {len(DOCUMENTS)} documents"):
            for document in DOCUMENTS:
                st.markdown(
                    f'<div class="source-name">{document}</div>',
                    unsafe_allow_html=True,
                )

upload_report = st.session_state.pop("upload_report", None)
if upload_report:
    for filename in upload_report["added"]:
        st.success(f"Added {filename} to your library.")
    for error in upload_report["errors"]:
        st.error(error)
    user_documents = list_user_documents(user_key)

ready_documents = [
    document for document in user_documents if document.get("status") == "ready"
]

if st.session_state["messages"]:
    st.markdown(
        """
        <div class="active-header">
            <div class="active-header-label">RAGX · YOUR DOCUMENTS</div>
            <p class="active-header-copy">Ask a follow-up or explore another idea.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <div class="hero-eyebrow">YOUR KNOWLEDGE BASE, IN CONVERSATION</div>
        <h1 class="hero-title">Find the thread<br>that matters.</h1>
        <p class="hero-copy">
            Upload documents to your personal library, then ask questions across
            them. Every answer points back to its source.
        </p>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="library-note"><span class="library-dot"></span>'
        f'{len(ready_documents)} personal documents · {len(DOCUMENTS)} starter documents</div>',
        unsafe_allow_html=True,
    )

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            if show_chunks and message.get("chunks"):
                with st.expander(f"View {len(message['chunks'])} source excerpts"):
                    for index, chunk in enumerate(message["chunks"], 1):
                        location = []
                        if chunk.get("page_number"):
                            location.append(f"page {chunk['page_number']}")
                        if (
                            chunk.get("section_heading")
                            and chunk["section_heading"] != chunk["source"]
                        ):
                            location.append(f"section {chunk['section_heading']}")
                        suffix = f" · {', '.join(location)}" if location else ""
                        st.markdown(
                            f"**[{index}] {chunk['source']}{suffix}**\n\n"
                            f"{chunk['text'][:600]}"
                            f"{'…' if len(chunk['text']) > 600 else ''}"
                        )
                        if index < len(message["chunks"]):
                            st.divider()

            if show_latency and message.get("latency"):
                timing = message["latency"]
                columns = st.columns(3)
                columns[0].metric("Retrieval", f"{timing['retrieval_ms']} ms")
                columns[1].metric("Reranking", f"{timing['rerank_ms']} ms")
                columns[2].metric("Total", f"{timing['total_ms']} ms")

suggested_query = None
if not st.session_state["messages"]:
    st.markdown('<div class="section-label">A few ways to begin</div>', unsafe_allow_html=True)
    suggestions = [
        ("Find a definition", "How do the documents define an important concept?"),
        ("Find a key detail", "What key dates or requirements do the documents mention?"),
        ("Explain a concept", "Explain one important concept from these documents."),
        ("Find supporting evidence", "What evidence do the documents give for their main claims?"),
    ]
    for row in range(2):
        columns = st.columns(2, gap="medium")
        for column, (label, prompt) in zip(columns, suggestions[row * 2:row * 2 + 2]):
            with column:
                if st.button(label, key=f"suggestion_{row}_{label}", use_container_width=True):
                    suggested_query = prompt

query = st.chat_input("Ask about your documents…")
if query is None:
    query = suggested_query

if query:
    conversation_id = st.session_state["active_conversation_id"]
    user_message = {"role": "user", "content": query}
    st.session_state["messages"].append(user_message)
    save_conversation_message(user_key, conversation_id, "user", query)

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.status("Searching your library…", expanded=False) as progress:
            total_start = time.time()

            progress.update(label="Preparing the starter document index…")
            ensure_starter_index(DOCS_DIR)

            collection_names = [CHROMA_COLLECTION]
            collection_filters = {}
            if ready_documents:
                personal_collection = user_collection_name(user_key)
                collection_names.append(personal_collection)
                collection_filters[personal_collection] = MetadataFilters(
                    filters=[
                        MetadataFilter(key="document_status", value="ready")
                    ]
                )

            progress.update(label="Finding relevant passages…")
            retrieval_start = time.time()
            candidates = hybrid_retrieve(
                query,
                top_k=top_k * 2,
                collection_names=collection_names,
                collection_filters=collection_filters,
            )
            retrieval_ms = int((time.time() - retrieval_start) * 1000)

            progress.update(label="Reranking the strongest sources…")
            rerank_start = time.time()
            reranked = rerank(query, candidates, top_k=top_k)
            rerank_ms = int((time.time() - rerank_start) * 1000)

            progress.update(label="Checking source support…")
            supported, support_message = check_citation_support(query, reranked)
            answer = None
            message = support_message
            if supported:
                progress.update(label="Writing a cited answer…")
                answer, supported, message = generate_cited_answer(query, reranked)
            total_ms = int((time.time() - total_start) * 1000)
            progress.update(
                label="Answer ready" if supported else "No supported answer found",
                state="complete",
            )

        latency = {
            "retrieval_ms": retrieval_ms,
            "rerank_ms": rerank_ms,
            "total_ms": total_ms,
        }

        if not supported:
            response = (
                "I couldn’t find enough support in the documents to answer that.\n\n"
                f"_{message}_"
            )
            st.markdown(response)
            st.session_state["messages"].append({
                "role": "assistant",
                "content": response,
                "chunks": [],
                "latency": latency,
            })
            save_conversation_message(
                user_key,
                conversation_id,
                "assistant",
                response,
                metadata={"chunks": [], "latency": latency},
            )
        else:
            st.markdown(answer)
            chunks_data = [{
                "source": node.metadata.get("file_name", "unknown"),
                "page_number": node.metadata.get("page_number"),
                "section_heading": node.metadata.get("section_heading"),
                "text": node.get_content(),
            } for node in reranked]

            if show_chunks:
                with st.expander(f"View {len(chunks_data)} source excerpts"):
                    for index, chunk in enumerate(chunks_data, 1):
                        location = []
                        if chunk["page_number"]:
                            location.append(f"page {chunk['page_number']}")
                        if (
                            chunk["section_heading"]
                            and chunk["section_heading"] != chunk["source"]
                        ):
                            location.append(f"section {chunk['section_heading']}")
                        suffix = f" · {', '.join(location)}" if location else ""
                        st.markdown(
                            f"**[{index}] {chunk['source']}{suffix}**\n\n"
                            f"{chunk['text'][:600]}"
                            f"{'…' if len(chunk['text']) > 600 else ''}"
                        )
                        if index < len(chunks_data):
                            st.divider()

            if show_latency:
                columns = st.columns(3)
                columns[0].metric("Retrieval", f"{retrieval_ms} ms")
                columns[1].metric("Reranking", f"{rerank_ms} ms")
                columns[2].metric("Total", f"{total_ms} ms")

            st.session_state["messages"].append({
                "role": "assistant",
                "content": answer,
                "chunks": chunks_data,
                "latency": latency,
            })
            save_conversation_message(
                user_key,
                conversation_id,
                "assistant",
                answer,
                metadata={"chunks": chunks_data, "latency": latency},
            )
