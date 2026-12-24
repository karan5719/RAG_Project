import pytest

from phase2 import reranker
from phase2.citation_check import check_answer_citations


class Node:
    pass


def test_check_answer_citations_accepts_references_to_available_chunks():
    valid, message = check_answer_citations("Fact from source [1] and [2].", [Node(), Node()])

    assert valid
    assert message == "All citations refer to retrieved chunks."


def test_check_answer_citations_rejects_missing_references():
    valid, message = check_answer_citations("An uncited claim.", [Node()])

    assert not valid
    assert "did not cite" in message


def test_check_answer_citations_rejects_references_outside_available_chunks():
    valid, message = check_answer_citations("Claim from [2].", [Node()])

    assert not valid
    assert "[2]" in message


def test_rerank_empty_results_without_loading_cross_encoder(monkeypatch):
    monkeypatch.setattr(
        reranker,
        "get_model",
        lambda: pytest.fail("The cross-encoder should not load for empty results."),
    )

    assert reranker.rerank("unanswerable question", []) == []
