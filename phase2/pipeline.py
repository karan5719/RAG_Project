import sys, os
sys.path.append(os.path.dirname(__file__))

from hybrid_retriever import hybrid_retrieve
from reranker import rerank
from citation_check import check_citation_support

def run_pipeline(query: str, top_k: int = 5):
    print(f"\nQuery: {query}")
    print("="*60)

    # Step 1: Hybrid retrieval
    print("\n[1] Hybrid retrieval (BM25 + Vector)...")
    candidates = hybrid_retrieve(query, top_k=top_k * 2)

    # Step 2: Re-rank
    print("\n[2] Re-ranking with cross-encoder...")
    reranked = rerank(query, candidates, top_k=top_k)

    # Step 3: Citation check
    print("\n[3] Citation enforcement check...")
    supported, message = check_citation_support(query, reranked)
    print(f"    {message}")

    if not supported:
        print("\nDECLINED: Insufficient support in retrieved chunks.")
        return None

    # Step 4: Show results
    print(f"\n[4] Top {top_k} supported chunks:\n" + "-"*60)
    for i, node in enumerate(reranked, 1):
        print(f"\n[{i}] Source: {node.metadata.get('file_name', 'unknown')}")
        print(f"     {node.get_content()[:300]}...")

    return reranked

if __name__ == "__main__":
    query = input("Enter your query: ")
    run_pipeline(query)
