import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "../phase1"))

if __package__:
    from phase1.config import get_llm
    from .citation_check import check_answer_citations
else:
    from config import get_llm
    from citation_check import check_answer_citations


def generate_answer(
    query: str,
    nodes: list,
    citation_feedback: str = "",
) -> str:
    excerpts = []
    for index, node in enumerate(nodes, 1):
        metadata = node.metadata
        source = metadata.get("file_name", "unknown")
        location = []
        if metadata.get("page_number"):
            location.append(f"page {metadata['page_number']}")
        section = metadata.get("section_heading")
        if section and section != source:
            location.append(f"section {section}")
        location_text = f" — {', '.join(location)}" if location else ""
        excerpts.append(
            f"[{index}] Source: {source}{location_text}\n{node.get_content()}"
        )
    context = "\n\n".join(excerpts)
    prompt = (
        "Answer the user's question using only the provided document excerpts. "
        "Cite every factual claim with one or more excerpt numbers in square "
        "brackets, such as [1]. If the excerpts do not contain the answer, say "
        "that the documents do not provide enough information. Never give an "
        "uncited factual answer. Use citation numbers only from the excerpts.\n\n"
        f"Question: {query}\n\n"
        f"Document excerpts:\n{context}\n\n"
        "Answer:"
    )
    if citation_feedback:
        prompt = (
            f"{prompt}\n\nYour previous response failed citation validation: "
            f"{citation_feedback} Rewrite the response with valid excerpt "
            f"citations numbered from [1] to [{len(nodes)}]."
        )
    return get_llm().complete(prompt).text.strip()


def generate_cited_answer(query: str, nodes: list) -> tuple[str, bool, str]:
    answer = generate_answer(query, nodes)
    supported, message = check_answer_citations(answer, nodes)
    if not supported:
        answer = generate_answer(query, nodes, citation_feedback=message)
        supported, message = check_answer_citations(answer, nodes)
    return answer, supported, message
