from io import BytesIO

import fitz
import chromadb
from docx import Document as WordDocument
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters

from phase1 import user_library
from phase1.user_library import (
    add_user_document,
    create_conversation,
    list_conversations,
    list_user_documents,
    load_conversation,
    parse_uploaded_file,
    remove_user_document,
    save_conversation_message,
    user_collection_name,
    user_storage_key,
)
from phase2 import hybrid_retriever


def test_user_storage_is_stable_and_scoped():
    first_user = user_storage_key("google-subject-1")
    second_user = user_storage_key("google-subject-2")

    assert first_user == user_storage_key("google-subject-1")
    assert first_user != second_user
    assert user_collection_name(first_user) != user_collection_name(second_user)


def test_markdown_upload_retains_section_metadata():
    documents = parse_uploaded_file(
        "guide.md",
        b"# Overview\n\nFirst section.\n\n## Details\n\nSecond section.",
        "a" * 32,
    )

    assert [document.metadata["section_heading"] for document in documents] == [
        "Overview",
        "Details",
    ]
    assert "Second section." in documents[1].text


def test_pdf_upload_retains_page_metadata():
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Page one evidence")
    content = pdf.tobytes()
    pdf.close()

    documents = parse_uploaded_file("policy.pdf", content, "b" * 32)

    assert len(documents) == 1
    assert documents[0].metadata["page_number"] == 1
    assert "Page one evidence" in documents[0].text


def test_docx_upload_includes_headings_and_table_text():
    word_document = WordDocument()
    word_document.add_heading("Leave policy", level=1)
    word_document.add_paragraph("Annual leave is available.")
    table = word_document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Leave type"
    table.cell(0, 1).text = "Days"
    buffer = BytesIO()
    word_document.save(buffer)

    documents = parse_uploaded_file("policy.docx", buffer.getvalue(), "c" * 32)

    assert len(documents) == 1
    assert documents[0].metadata["section_heading"] == "Leave policy"
    assert "Leave type | Days" in documents[0].text


def test_conversation_history_isolated_per_user(tmp_path):
    first_user = user_storage_key("google-subject-1")
    second_user = user_storage_key("google-subject-2")
    conversation_id = create_conversation(first_user, tmp_path)
    save_conversation_message(
        first_user,
        conversation_id,
        "user",
        "What is the leave policy?",
        data_dir=tmp_path,
    )
    save_conversation_message(
        first_user,
        conversation_id,
        "assistant",
        "See the policy [1].",
        metadata={"chunks": [{"source": "policy.pdf", "text": "Leave policy"}]},
        data_dir=tmp_path,
    )

    assert list_conversations(first_user, tmp_path)[0]["title"] == (
        "What is the leave policy?"
    )
    assert len(load_conversation(first_user, conversation_id, tmp_path)) == 2
    assert list_conversations(second_user, tmp_path) == []


def test_document_indexing_and_removal_are_scoped_per_user(tmp_path, monkeypatch):
    first_user = user_storage_key("google-subject-1")
    second_user = user_storage_key("google-subject-2")
    data_dir = tmp_path / "users"
    chroma_dir = tmp_path / "chroma"
    monkeypatch.setattr(
        user_library, "get_embed_model", lambda: MockEmbedding(embed_dim=8)
    )

    record = add_user_document(
        first_user,
        "policy.txt",
        b"Employees receive twenty days of annual leave.",
        data_dir=data_dir,
        chroma_dir=str(chroma_dir),
    )
    other_record = add_user_document(
        second_user,
        "benefits.txt",
        b"Employees receive a yearly wellness allowance.",
        data_dir=data_dir,
        chroma_dir=str(chroma_dir),
    )
    pending_record = add_user_document(
        first_user,
        "pending.txt",
        b"Pending documents must never appear in search results.",
        data_dir=data_dir,
        chroma_dir=str(chroma_dir),
    )

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection(user_collection_name(first_user))
    other_collection = client.get_collection(user_collection_name(second_user))
    pending_chunks = collection.get(
        where={"ragx_document_id": pending_record["document_id"]},
        include=["metadatas"],
    )
    collection.update(
        ids=pending_chunks["ids"],
        metadatas=[
            {**metadata, "document_status": "indexing"}
            for metadata in pending_chunks["metadatas"]
        ],
    )

    monkeypatch.setattr(hybrid_retriever, "CHROMA_DIR", str(chroma_dir))
    monkeypatch.setattr(
        hybrid_retriever, "get_embed_model", lambda: MockEmbedding(embed_dim=8)
    )
    results = hybrid_retriever.hybrid_retrieve(
        "annual leave days",
        top_k=5,
        collection_names=[user_collection_name(first_user)],
        collection_filters={
            user_collection_name(first_user): MetadataFilters(
                filters=[MetadataFilter(key="document_status", value="ready")]
            )
        },
    )

    indexed_chunks = collection.get(
        where={"ragx_document_id": record["document_id"]},
        include=["documents", "metadatas"],
    )
    assert record["status"] == "ready"
    assert len(indexed_chunks["ids"]) == 1
    assert indexed_chunks["metadatas"][0]["document_status"] == "ready"
    assert indexed_chunks["metadatas"][0]["ragx_document_id"] == record["document_id"]
    assert other_collection.count() == 1
    assert {node.metadata["file_name"] for node in results} == {"policy.txt"}

    remove_user_document(
        first_user,
        str(record["document_id"]),
        data_dir=data_dir,
        chroma_dir=str(chroma_dir),
    )

    assert collection.get(where={"ragx_document_id": record["document_id"]})["ids"] == []
    assert [
        document["document_id"] for document in list_user_documents(first_user, data_dir)
    ] == [pending_record["document_id"]]
    other_chunks = other_collection.get(
        where={"ragx_document_id": other_record["document_id"]}
    )
    assert len(other_chunks["ids"]) == 1
