import sys
import os
sys.path.append(os.path.dirname(__file__))

from llama_index.core import VectorStoreIndex, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.core import Settings
import chromadb
import fitz
from config import (EMBED_MODEL, LLM_MODEL, OLLAMA_URL,
                    CHUNK_SIZE, CHUNK_OVERLAP, CHROMA_DIR, CHROMA_COLLECTION)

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

def build_index(docs_dir: str):
    print("Loading documents...")
    documents = load_pdf_with_pymupdf(docs_dir)
    print(f"Loaded {len(documents)} document(s)")

    Settings.llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_URL)
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)

    splitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    # clear old bad data first
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        chroma_client.delete_collection(CHROMA_COLLECTION)
        print("Cleared old collection")
    except:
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
    print(f"✓ Index built and stored in {CHROMA_DIR}")
    return index

if __name__ == "__main__":
    build_index("../docs")
