import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '../phase2'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../phase1'))

from hybrid_retriever import hybrid_retrieve
from reranker import rerank
from citation_check import check_citation_support
from qa_dataset import QA_PAIRS

def compute_faithfulness(answer: str, contexts: list[str]) -> float:
    if not contexts or not answer:
        return 0.0
    answer_words = set(answer.lower().split())
    matched = 0
    for ctx in contexts:
        ctx_words = set(ctx.lower().split())
        matched += len(answer_words & ctx_words)
    total = len(answer_words) * len(contexts)
    return round(min(matched / total, 1.0), 4) if total > 0 else 0.0

def run_evaluation():
    results = []
    passed = 0
    declined = 0
    total = len(QA_PAIRS)

    print("="*60)
    print(f"Phase 3 Evaluation — {total} questions")
    print("="*60)

    for i, qa in enumerate(QA_PAIRS, 1):
        question = qa["question"]
        ground_truth = qa["ground_truth"]

        print(f"\n[{i}/{total}] {question[:70]}...")

        # Step 1: Hybrid retrieval
        candidates = hybrid_retrieve(question, top_k=10)

        # Step 2: Re-rank
        reranked = rerank(question, candidates, top_k=5)

        # Step 3: Citation check
        supported, citation_msg = check_citation_support(question, reranked)

        if not supported:
            print(f"  DECLINED — {citation_msg}")
            declined += 1
            results.append({
                "question": question,
                "status": "declined",
                "faithfulness": 0.0,
                "citation_msg": citation_msg
            })
            continue

        # Step 4: Use ground truth as answer proxy, measure faithfulness
        contexts = [node.get_content() for node in reranked]
        faith_score = compute_faithfulness(ground_truth, contexts)

        passed += 1
        print(f"  PASSED | Faithfulness: {faith_score:.4f}")

        results.append({
            "question": question,
            "status": "passed",
            "faithfulness": faith_score,
            "citation_msg": citation_msg
        })

    # Summary
    avg_faith = sum(r["faithfulness"] for r in results) / total
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Total questions : {total}")
    print(f"Passed          : {passed}")
    print(f"Declined        : {declined}")
    print(f"Pass rate       : {passed/total*100:.1f}%")
    print(f"Avg faithfulness: {avg_faith:.4f}")
    print("="*60)

    # Detailed results
    print("\nPer-question faithfulness scores:")
    for i, r in enumerate(results, 1):
        status = "PASS" if r["status"] == "passed" else "DECLINED"
        print(f"  [{i:2}] {status:8} | {r['faithfulness']:.4f} | {r['question'][:55]}...")

    return results

if __name__ == "__main__":
    run_evaluation()
