from types import SimpleNamespace

from phase2 import generation, hybrid_retriever, reranker
from phase2.citation_check import check_citation_support


class Evidence:
    def __init__(self, text, metadata=None):
        self.text = text
        self.metadata = metadata or {}

    def get_content(self):
        return self.text


def test_support_check_uses_section_heading_and_ignores_question_fillers():
    evidence = Evidence(
        "The plan covers routine cleanings and annual exams.",
        {"section_heading": "Dental Insurance"},
    )

    supported, _ = check_citation_support("tell me about Dental Insurance??", [evidence])

    assert supported


def test_hybrid_search_tokenization_handles_question_punctuation():
    assert hybrid_retriever._tokenize("tell me about Dental Insurance??") == [
        "tell",
        "me",
        "about",
        "dental",
        "insurance",
    ]


def test_reranker_includes_section_heading_in_passage(monkeypatch):
    captured_pairs = []

    class Model:
        def predict(self, pairs):
            captured_pairs.extend(pairs)
            return [1.0]

    monkeypatch.setattr(reranker, "get_model", lambda: Model())

    reranker.rerank(
        "tell me about Dental Insurance??",
        [Evidence("The plan covers routine cleanings.", {
            "file_name": "benefits-and-perks.md",
            "section_heading": "Dental Insurance",
        })],
    )

    assert captured_pairs == [[
        "tell me about Dental Insurance??",
        "Dental Insurance\nThe plan covers routine cleanings.",
    ]]


def test_uncited_generation_gets_one_citation_repair_attempt(monkeypatch):
    prompts = []
    responses = iter(["Dental coverage is available.", "Dental coverage is available [1]."])

    class LLM:
        def complete(self, prompt):
            prompts.append(prompt)
            return SimpleNamespace(text=next(responses))

    monkeypatch.setattr(generation, "get_llm", lambda: LLM())

    answer, supported, message = generation.generate_cited_answer(
        "tell me about Dental Insurance??",
        [Evidence("Routine cleanings are covered.")],
    )

    assert supported
    assert message == "All citations refer to retrieved chunks."
    assert answer.endswith("[1].")
    assert len(prompts) == 2
    assert "failed citation validation" in prompts[1]
