import sys, os
import re
from typing import Dict, List, Optional

sys.path.append(os.path.join(os.path.dirname(__file__), '../phase1'))

from rank_bm25 import BM25Okapi
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.core import Settings
from llama_index.core.schema import TextNode
import chromadb
from config import CHROMA_DIR, CHROMA_COLLECTION, get_embed_model

TOKEN_PATTERN = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def load_index(collection_name: str = CHROMA_COLLECTION):
    Settings.embed_model = get_embed_model()
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    chroma_collection = chroma_client.get_or_create_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)
    return index, chroma_collection

def get_all_chunks(chroma_collection, where: Optional[dict] = None):
    results = chroma_collection.get(
        include=["documents", "metadatas"],
        where=where,
    )
    nodes = []
    for i, doc in enumerate(results["documents"]):
        meta = results["metadatas"][i] if results["metadatas"] else {}
        node_id = results["ids"][i]
        node = TextNode(text=doc, metadata=meta, id_=node_id)
        nodes.append(node)
    return nodes

def reciprocal_rank_fusion(bm25_results, vector_results, k=60):
    scores = {}
    for rank, node in enumerate(bm25_results):
        doc_id = node.node_id
        if doc_id not in scores:
            scores[doc_id] = {"node": node, "score": 0}
        scores[doc_id]["score"] += 1 / (k + rank + 1)
    for rank, nws in enumerate(vector_results):
        doc_id = nws.node.node_id
        if doc_id not in scores:
            scores[doc_id] = {"node": nws.node, "score": 0}
        scores[doc_id]["score"] += 1 / (k + rank + 1)
    sorted_results = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
    return [item["node"] for item in sorted_results]

def hybrid_retrieve(
    query: str,
    top_k: int = 10,
    collection_names: Optional[List[str]] = None,
    collection_filters: Optional[Dict[str, MetadataFilters]] = None,
):
    collection_names = collection_names or [CHROMA_COLLECTION]
    collection_filters = collection_filters or {}
    vector_results = []
    all_nodes = []
    for collection_name in collection_names:
        index, chroma_collection = load_index(collection_name)
        filters = collection_filters.get(collection_name)
        vector_retriever = index.as_retriever(
            similarity_top_k=top_k,
            filters=filters,
        )
        vector_results.extend(vector_retriever.retrieve(query))
        where = None
        if filters:
            where = {
                item.key: item.value
                for item in filters.filters
                if isinstance(item, MetadataFilter)
            }
        all_nodes.extend(get_all_chunks(chroma_collection, where=where))
    if not all_nodes:
        print("No chunks found in ChromaDB")
        return vector_results
    tokenized_corpus = [_tokenize(node.get_content()) for node in all_nodes]
    bm25 = BM25Okapi(tokenized_corpus)
    query_tokens = _tokenize(query)
    if not query_tokens:
        return vector_results[:top_k]
    bm25_scores = bm25.get_scores(query_tokens)
    top_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:top_k]
    bm25_results = [all_nodes[i] for i in top_indices]
    fused = reciprocal_rank_fusion(bm25_results, vector_results)
    print(f"BM25: {len(bm25_results)} | Vector: {len(vector_results)} | Fused: {len(fused)}")
    return fused[:top_k]
