import sys, os
sys.path.append(os.path.dirname(__file__))

from llama_index.core import VectorStoreIndex, Document
from llama_index.core.node_parser import SemanticSplitterNodeParser, SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.core import Settings
from llama_index.core.schema import TextNode
import chromadb
import fitz
from config import (EMBED_MODEL, LLM_MODEL, OLLAMA_URL, CHROMA_DIR)

SEMANTIC_COLLECTION = "rag_docs_semantic"
MIN_CHUNK_WORDS = 30
MAX_CHUNK_WORDS = 400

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

def filter_chunks(nodes):
    filtered = []
    merged_text = ""
    merged_meta = {}

    for node in nodes:
        word_count = len(node.get_content().split())

        # Merge tiny chunks into next chunk
        if word_count < MIN_CHUNK_WORDS:
            merged_text += " " + node.get_content()
            merged_meta = node.metadata
            continue

        # If we have pending merged text, prepend it
        if merged_text:
            node.set_content(merged_text.strip() + " " + node.get_content())
            merged_text = ""

        # Split oversized chunks further
        if word_count > MAX_CHUNK_WORDS:
            splitter = SentenceSplitter(chunk_size=300, chunk_overlap=50)
            sub_nodes = splitter.get_nodes_from_documents(
                [Document(text=node.get_content(), metadata=node.metadata)]
            )
            filtered.extend(sub_nodes)
        else:
            filtered.append(node)

    return filtered

def build_semantic_index(docs_dir: str):
    print("Loading documents...")
    documents = load_pdf_with_pymupdf(docs_dir)
    print(f"Loaded {len(documents)} document(s)")

    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
    Settings.llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_URL)
    Settings.embed_model = embed_model

    # Tuned semantic splitter
    splitter = SemanticSplitterNodeParser(
        buffer_size=2,
        breakpoint_percentile_threshold=90,
        embed_model=embed_model
    )

    print("Splitting into semantic chunks...")
    raw_nodes = splitter.get_nodes_from_documents(documents, show_progress=True)
    print(f"Raw semantic chunks: {len(raw_nodes)}")

    # Filter and normalize chunk sizes
    nodes = filter_chunks(raw_nodes)
    print(f"After size filtering: {len(nodes)} chunks")

    # Clear old collection
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        chroma_client.delete_collection(SEMANTIC_COLLECTION)
        print("Cleared old semantic collection")
    except:
        pass

    chroma_collection = chroma_client.get_or_create_collection(SEMANTIC_COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    print("Generating embeddings and storing...")
    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        show_progress=True
    )

    # Stats
    all_chunks = chroma_collection.get(include=["documents"])
    chunk_lengths = [len(d.split()) for d in all_chunks["documents"]]
    print(f"\n✓ Semantic index built — {len(chunk_lengths)} chunks")
    print(f"  Avg chunk size : {sum(chunk_lengths)//len(chunk_lengths)} words")
    print(f"  Min chunk size : {min(chunk_lengths)} words")
    print(f"  Max chunk size : {max(chunk_lengths)} words")
    return index

if __name__ == "__main__":
    build_semantic_index("../docs")
