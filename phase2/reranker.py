from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_model = None

def get_model():
    global _model
    if _model is None:
        print("Loading cross-encoder model...")
        _model = CrossEncoder(MODEL_NAME)
    return _model

def rerank(query: str, nodes: list, top_k: int = 5):
    if not nodes:
        return []

    model = get_model()
    pairs = []
    for node in nodes:
        section = node.metadata.get("section_heading")
        passage = node.get_content()
        if section and section != node.metadata.get("file_name"):
            passage = f"{section}\n{passage}"
        pairs.append([query, passage])
    scores = model.predict(pairs)
    ranked = sorted(zip(scores, nodes), key=lambda x: x[0], reverse=True)
    print(f"Re-ranked {len(nodes)} chunks → keeping top {top_k}")
    return [node for _, node in ranked[:top_k]]
