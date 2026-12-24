import chromadb
import fitz
import nltk.data
import pytest
from llama_index.core.embeddings import MockEmbedding

from phase1 import ingest
from phase1.config import get_sentence_splitter, split_sentences


def test_sentence_splitter_does_not_require_nltk_corpora(monkeypatch):
    def missing_nltk_data(*args, **kwargs):
        raise LookupError("NLTK data is unavailable")

    monkeypatch.setattr(nltk.data, "find", missing_nltk_data)
    splitter = get_sentence_splitter(chunk_size=100, chunk_overlap=10)

    assert split_sentences("First sentence. Second sentence!") == [
        "First sentence.",
        "Second sentence!",
    ]
    assert splitter.split_text("First sentence. Second sentence!")


def test_ensure_starter_index_builds_missing_index_once(tmp_path, monkeypatch):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Machine learning finds patterns in data.")
    pdf.save(docs_dir / "starter.pdf")
    pdf.close()
    chroma_dir = str(tmp_path / "chroma")
    monkeypatch.setattr(
        ingest, "get_embed_model", lambda: MockEmbedding(embed_dim=8)
    )

    first_count = ingest.ensure_starter_index(str(docs_dir), chroma_dir)

    assert first_count > 0
    collection = chromadb.PersistentClient(path=chroma_dir).get_collection(
        ingest.CHROMA_COLLECTION
    )
    assert collection.count() == first_count

    monkeypatch.setattr(
        ingest,
        "build_index",
        lambda *args, **kwargs: pytest.fail("A populated index should be reused."),
    )
    assert ingest.ensure_starter_index(str(docs_dir), chroma_dir) == first_count


def test_ensure_starter_index_reports_missing_pdf_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="No starter PDF files"):
        ingest.ensure_starter_index(
            str(tmp_path / "missing-docs"),
            str(tmp_path / "chroma"),
        )
