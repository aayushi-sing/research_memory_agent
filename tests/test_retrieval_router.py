from unittest.mock import Mock

import pytest

from utils import retrieval_router


def test_answer_returns_global_results_unchanged(monkeypatch):
    chunks = [{"filename": "a.pdf", "distance": 0.2}]
    global_search = Mock(return_value=chunks)
    selected_search = Mock()
    monkeypatch.setattr(retrieval_router, "query_chunks", global_search)
    monkeypatch.setattr(retrieval_router, "query_chunks_for_documents", selected_search)

    retrieved, warning = retrieval_router.retrieve_for_mode("answer", "question", ["a.pdf", "b.pdf"])

    assert retrieved is chunks
    assert warning is None
    global_search.assert_called_once_with("question", top_k=10)
    selected_search.assert_not_called()


@pytest.mark.parametrize("mode", ["connect", "contradict"])
@pytest.mark.parametrize("filenames", [[], ["a.pdf"], ["a.pdf", "a.pdf"]])
def test_comparison_falls_back_if_fewer_than_two_distinct_documents(monkeypatch, mode, filenames):
    global_search = Mock(return_value=[])
    selected_search = Mock()
    monkeypatch.setattr(retrieval_router, "query_chunks", global_search)
    monkeypatch.setattr(retrieval_router, "query_chunks_for_documents", selected_search)

    chunks, warning = retrieval_router.retrieve_for_mode(mode, "question", filenames)

    assert chunks == []
    assert warning and "at least two documents" in warning
    global_search.assert_called_once_with("question", top_k=10)
    selected_search.assert_not_called()


@pytest.mark.parametrize("mode", ["connect", "contradict"])
@pytest.mark.parametrize(("num_docs", "budget", "per_doc"), [(2, 12, 6), (3, 12, 4), (6, 12, 2), (3, 3, 2)])
def test_comparison_allocates_budget_and_preserves_filtered_order(
    monkeypatch, mode, num_docs, budget, per_doc,
):
    filenames = [f"{i}.pdf" for i in range(num_docs)]
    chunks = [{"filename": filename, "distance": i * 0.1} for i, filename in enumerate(filenames)]
    selected_search = Mock(return_value=chunks)
    global_search = Mock()
    monkeypatch.setattr(retrieval_router, "query_chunks", global_search)
    monkeypatch.setattr(retrieval_router, "query_chunks_for_documents", selected_search)

    retrieved, warning = retrieval_router.retrieve_for_mode(mode, "question", filenames, budget)

    assert retrieved is chunks
    assert warning is None
    selected_search.assert_called_once_with("question", filenames, per_doc=per_doc)
    global_search.assert_not_called()


def test_citation_eval_selects_for_multi_and_traps_only(capsys):
    from eval.citation_eval import _print_comparison_citations, evaluate_citations
    from utils.query_engine import CitationValidation, QueryResult

    filenames = ["a.pdf", "b.pdf"]
    questions = [
        {"id": "S", "question": "single", "type": "single", "expected_sources": ["a.pdf"]},
        {"id": "M", "question": "multi", "type": "multi", "expected_sources": filenames},
        {"id": "T", "question": "trap", "type": "multi", "note": "trap",
         "expected_sources": filenames},
    ]
    sources = [{"number": i, "filename": filename, "page": None, "chunk_index": 0}
               for i, filename in enumerate(filenames, start=1)]
    global_search = Mock(return_value=[])
    selected_search = Mock(return_value=([], None))
    generate = Mock(return_value=QueryResult("Evidence [1, 2].", sources,
                                            CitationValidation({1, 2}, set(), False)))
    rows, metrics = evaluate_citations(
        questions, global_search, generate, 10, pause=0, retrieve_selected=selected_search,
    )
    global_search.assert_called_once_with("single", top_k=10)
    assert [call.args for call in selected_search.call_args_list] == [
        ("multi", filenames), ("trap", filenames),
    ]
    assert metrics["answered"] == 3
    assert rows[1]["answer"] == "Evidence [1, 2]."
    assert rows[1]["valid_citations"] == [1, 2]
    _print_comparison_citations(rows)
    assert capsys.readouterr().out.splitlines() == [
        "M | expected: a.pdf, b.pdf | cited: a.pdf, b.pdf | all cited: yes",
        "T | expected: a.pdf, b.pdf | cited: a.pdf, b.pdf | all cited: yes",
    ]
