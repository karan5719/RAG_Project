SUPPORT_THRESHOLD = 0.3

def check_citation_support(query: str, nodes: list) -> tuple[bool, str]:
    if not nodes:
        return False, "No relevant chunks retrieved for this query."

    query_words = set(query.lower().split())
    best_overlap = 0.0

    for node in nodes:
        content_words = set(node.get_content().lower().split())
        overlap = len(query_words & content_words) / max(len(query_words), 1)
        best_overlap = max(best_overlap, overlap)

    if best_overlap < SUPPORT_THRESHOLD:
        return False, (
            f"The retrieved chunks do not sufficiently support this query "
            f"(overlap score: {best_overlap:.2f}). "
            f"Please try rephrasing or ask about topics covered in the document."
        )
    return True, f"Citation check passed (overlap score: {best_overlap:.2f})"
