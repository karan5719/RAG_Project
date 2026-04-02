import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "../phase2"))
sys.path.append(os.path.join(os.path.dirname(__file__), "../phase1"))

from hybrid_retriever import hybrid_retrieve
from reranker import rerank
from citation_check import check_citation_support
from qa_dataset import QA_PAIRS
from sentence_transformers import SentenceTransformer, util

MODEL = SentenceTransformer("BAAI/bge-base-en-v1.5")

def semantic_faithfulness(answer: str, contexts: list) -> float:
    answer_emb = MODEL.encode(answer, convert_to_tensor=True)
    scores = []
    for ctx in contexts:
        ctx_emb = MODEL.encode(ctx, convert_to_tensor=True)
        score = util.cos_sim(answer_emb, ctx_emb).item()
        scores.append(score)
    return round(max(scores), 4) if scores else 0.0

def semantic_context_recall(ground_truth: str, contexts: list) -> float:
    gt_emb = MODEL.encode(ground_truth, convert_to_tensor=True)
    scores = []
    for ctx in contexts:
        ctx_emb = MODEL.encode(ctx, convert_to_tensor=True)
        score = util.cos_sim(gt_emb, ctx_emb).item()
        scores.append(score)
    return round(max(scores), 4) if scores else 0.0

def run_evaluation():
    results = []
    passed = declined = 0
    total = len(QA_PAIRS)

    print("=" * 60)
    print(f"Semantic RAGAS-style evaluation — {total} questions")
    print("Metric: cosine similarity via BAAI/bge-base-en-v1.5")
    print("=" * 60)

    for i, qa in enumerate(QA_PAIRS, 1):
        question    = qa["question"]
        ground_truth = qa["ground_truth"]
        print(f"[{i:2}/{total}] {question[:60]}...")

        candidates = hybrid_retrieve(question, top_k=10)
        reranked   = rerank(question, candidates, top_k=5)
        supported, msg = check_citation_support(question, reranked)

        if not supported:
            print(f"       DECLINED")
            declined += 1
            results.append({"question": question, "status": "declined",
                             "faithfulness": 0.0, "context_recall": 0.0})
            continue

        contexts = [node.get_content() for node in reranked]
        faith    = semantic_faithfulness(ground_truth, contexts)
        recall   = semantic_context_recall(ground_truth, contexts)
        passed  += 1
        print(f"       faith={faith:.4f}  recall={recall:.4f}")
        results.append({"question": question, "status": "passed",
                        "faithfulness": faith, "context_recall": recall})

    avg_faith  = sum(r["faithfulness"]  for r in results) / total
    avg_recall = sum(r["context_recall"] for r in results) / total

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Total questions  : {total}")
    print(f"Passed           : {passed}")
    print(f"Declined         : {declined}")
    print(f"Avg faithfulness : {avg_faith:.4f}  (cosine sim, answer vs context)")
    print(f"Avg ctx recall   : {avg_recall:.4f}  (cosine sim, ground truth vs context)")
    print("=" * 60)
    print(f"\n{'#':>3} {'Faith':>7} {'Recall':>7}  Question")
    print("-" * 65)
    for i, r in enumerate(results, 1):
        st = "PASS" if r["status"] == "passed" else "DECL"
        print(f"{i:>3} {r['faithfulness']:>7.4f} {r['context_recall']:>7.4f}  [{st}] {r['question'][:45]}...")
    return results

if __name__ == "__main__":
    run_evaluation()
