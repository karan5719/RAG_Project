import sys
import os
sys.path.append(os.path.dirname(__file__))

from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext
from llama_index.core import Settings
import chromadb
from config import TOP_K, CHROMA_DIR, CHROMA_COLLECTION, get_embed_model

def load_index():
    Settings.embed_model = get_embed_model()

    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    chroma_collection = chroma_client.get_or_create_collection(CHROMA_COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    return VectorStoreIndex.from_vector_store(
        vector_store,
        storage_context=storage_context
    )

def retrieve(query: str, k: int = TOP_K):
    index = load_index()
    retriever = index.as_retriever(similarity_top_k=k)
    results = retriever.retrieve(query)

    print(f"\nTop {k} chunks for: '{query}'\n" + "─"*50)
    for i, node in enumerate(results, 1):
        print(f"\n[{i}] Score: {node.score:.4f}")
        print(f"Source: {node.metadata.get('file_name', 'unknown')}")
        print(f"Text: {node.text[:300]}...")
    return results

if __name__ == "__main__":
    query = input("Enter your query: ")
    retrieve(query)