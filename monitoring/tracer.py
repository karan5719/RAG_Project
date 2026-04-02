import sys, os, time
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "../.env"))

sys.path.append(os.path.join(os.path.dirname(__file__), "../phase2"))
sys.path.append(os.path.join(os.path.dirname(__file__), "../phase1"))

from hybrid_retriever import hybrid_retrieve
from reranker import rerank
from citation_check import check_citation_support
from langfuse import Langfuse

client = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL", "http://localhost:3000")
)

def traced_pipeline(query: str, top_k: int = 5):
    total_start = time.time()

    # Step 1: Hybrid retrieval
    t0 = time.time()
    candidates = hybrid_retrieve(query, top_k=top_k * 2)
    r_ms = int((time.time() - t0) * 1000)

    # Step 2: Reranking
    t0 = time.time()
    reranked = rerank(query, candidates, top_k=top_k)
    rr_ms = int((time.time() - t0) * 1000)

    # Step 3: Citation check
    t0 = time.time()
    supported, message = check_citation_support(query, reranked)
    c_ms = int((time.time() - t0) * 1000)

    total_ms = int((time.time() - total_start) * 1000)

    # Create trace with spans
    trace = client.trace(
        name="rag-pipeline",
        input={"query": query},
        metadata={
            "total_latency_ms": total_ms,
            "retrieval_ms": r_ms,
            "rerank_ms": rr_ms,
            "citation_ms": c_ms,
            "declined": not supported
        }
    )

    # Span 1: retrieval
    trace.span(
        name="hybrid-retrieval",
        input={"query": query},
        output={
            "num_candidates": len(candidates),
            "chunks": [{
                "rank": i+1,
                "source": c.metadata.get("file_name", "unknown"),
                "preview": c.get_content()[:200]
            } for i, c in enumerate(candidates[:5])]
        },
        metadata={"latency_ms": r_ms}
    )

    # Span 2: reranking
    trace.span(
        name="cross-encoder-rerank",
        input={"num_candidates": len(candidates)},
        output={
            "num_reranked": len(reranked),
            "top_chunks": [{
                "rank": i+1,
                "source": c.metadata.get("file_name", "unknown"),
                "preview": c.get_content()[:200]
            } for i, c in enumerate(reranked)]
        },
        metadata={"latency_ms": rr_ms}
    )

    # Span 3: citation
    trace.span(
        name="citation-check",
        input={"num_chunks": len(reranked)},
        output={"supported": supported, "message": message},
        metadata={"latency_ms": c_ms}
    )

    trace.update(
        output={
            "supported": supported,
            "num_chunks": len(reranked) if supported else 0,
            "message": message
        }
    )

    client.flush()

    print(f"Trace complete — {total_ms}ms total")
    print(f"  Retrieval : {r_ms}ms")
    print(f"  Reranking : {rr_ms}ms")
    print(f"  Citation  : {c_ms}ms")
    print(f"  Supported : {supported}")
    print(f"  View at   : http://localhost:3000")

    return reranked if supported else []

if __name__ == "__main__":
    query = input("Enter your query: ")
    traced_pipeline(query)
