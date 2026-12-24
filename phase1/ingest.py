import sys
import os
from threading import Lock

sys.path.append(os.path.dirname(__file__))

from llama_index.core import VectorStoreIndex, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext
from llama_index.core import Settings
import chromadb
import fitz
from config import CHUNK_SIZE, CHUNK_OVERLAP, CHROMA_DIR, CHROMA_COLLECTION, get_embed_model

_STARTER_INDEX_LOCK = Lock()


def load_pdf_with_pymupdf(docs_dir: str):
    documents = []
    for filename in os.listdir(docs_dir):
        if filename.endswith(".pdf"):
            filepath = os.path.join(docs_dir, filename)
            doc = fitz.open(filepath)
            text = ""
            for page in doc:
                text += page.get_text()
            documents.append(Document(
                text=text,
                metadata={"file_name": filename}
            ))
            print(f"  Loaded: {filename} ({len(doc)} pages)")
    return documents

def build_index(docs_dir: str, chroma_dir: str = CHROMA_DIR):
    print("Loading documents...")
    documents = load_pdf_with_pymupdf(docs_dir)
    print(f"Loaded {len(documents)} document(s)")

    Settings.embed_model = get_embed_model()

    splitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    # clear old bad data first
    chroma_client = chromadb.PersistentClient(path=chroma_dir)
    try:
        chroma_client.delete_collection(CHROMA_COLLECTION)
        print("Cleared old collection")
    except chromadb.errors.NotFoundError:
        pass

    chroma_collection = chroma_client.get_or_create_collection(CHROMA_COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        transformations=[splitter],
        show_progress=True
    )
    print(f"✓ Index built and stored in {chroma_dir}")
    return index


def ensure_starter_index(
    docs_dir: str, chroma_dir: str = CHROMA_DIR
) -> int:
    with _STARTER_INDEX_LOCK:
        chroma_client = chromadb.PersistentClient(path=chroma_dir)
        collection = chroma_client.get_or_create_collection(CHROMA_COLLECTION)
        chunk_count = collection.count()
        if chunk_count:
            return chunk_count

        if not os.path.isdir(docs_dir) or not any(
            filename.lower().endswith(".pdf")
            for filename in os.listdir(docs_dir)
        ):
            raise FileNotFoundError(
                f"No starter PDF files were found in {docs_dir}."
            )

        build_index(docs_dir, chroma_dir=chroma_dir)
        chunk_count = chroma_client.get_collection(CHROMA_COLLECTION).count()
        if not chunk_count:
            raise RuntimeError(
                "Starter PDFs were indexed, but no searchable text chunks were created."
            )
        return chunk_count


if __name__ == "__main__":
    build_index("../docs")
