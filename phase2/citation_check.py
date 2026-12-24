import re

SUPPORT_THRESHOLD = 0.3
CITATION_PATTERN = re.compile(r"\[(\d+)\]")
WORD_PATTERN = re.compile(r"\b[\w'-]+\b")
QUERY_STOPWORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "do",
    "does", "for", "from", "how", "i", "in", "is", "it", "me", "of",
    "on", "or", "the", "this", "to", "was", "what", "when", "where",
    "which", "who", "why", "with", "you", "your", "tell",
}


def _support_terms(text: str) -> set[str]:
    return {
        word
        for word in WORD_PATTERN.findall(text.lower())
        if word not in QUERY_STOPWORDS
    }


def check_citation_support(query: str, nodes: list) -> tuple[bool, str]:
    if not nodes:
        return False, "No relevant chunks retrieved for this query."

    query_words = _support_terms(query)
    if not query_words:
        return False, "Please ask a question about a specific document topic."
    best_overlap = 0.0

    for node in nodes:
        metadata = getattr(node, "metadata", {})
        section_heading = metadata.get("section_heading", "")
        content_words = _support_terms(
            f"{node.get_content()} {section_heading}"
        )
        overlap = len(query_words & content_words) / max(len(query_words), 1)
        best_overlap = max(best_overlap, overlap)

    if best_overlap < SUPPORT_THRESHOLD:
        return False, (
            f"The retrieved chunks do not sufficiently support this query "
            f"(overlap score: {best_overlap:.2f}). "
            f"Please try rephrasing or ask about topics covered in the document."
        )
    return True, f"Citation check passed (overlap score: {best_overlap:.2f})"


def check_answer_citations(answer: str, nodes: list) -> tuple[bool, str]:
    citations = [int(match) for match in CITATION_PATTERN.findall(answer)]
    if not citations:
        return False, "The generated answer did not cite any retrieved chunks."

    invalid_citations = sorted({
        citation for citation in citations
        if citation < 1 or citation > len(nodes)
    })
    if invalid_citations:
        invalid_labels = ", ".join(f"[{citation}]" for citation in invalid_citations)
        return False, f"The generated answer cited unavailable chunks: {invalid_labels}."

    return True, "All citations refer to retrieved chunks."
