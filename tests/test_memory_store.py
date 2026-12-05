from unittest.mock import Mock, call

import pytest

from utils import memory_store


@pytest.fixture
def ranked_chunks(monkeypatch):
    # A and B share a filename but are distinct indexed documents.
    chunks = [
        {
            "text": f"chunk {index}",
            "filename": "other.pdf" if doc_id == "C" else "shared.pdf",
            "doc_id": doc_id,
            "chunk_index": index,
            "score": round(1 - index / 10, 4),
            "distance": index / 10,
        }
        for index, doc_id in enumerate("AABCCBA")
    ]
    retrieve = Mock(return_value=chunks)
    monkeypatch.setattr(memory_store, "query_chunks", retrieve)
    return chunks, retrieve


@pytest.mark.parametrize(
    ("max_docs", "per_doc", "expected_indices"),
    [
        (2, 2, [0, 1, 2, 5]),
        (1, 3, [0, 1, 6]),
        (3, 1, [0, 2, 3]),
        (4, 3, [0, 1, 2, 3, 4, 5, 6]),
    ],
)
def test_grouped_selection(ranked_chunks, max_docs, per_doc, expected_indices):
    chunks, retrieve = ranked_chunks
    result = memory_store.query_chunks_grouped("question", 25, max_docs, per_doc)
    retrieve.assert_called_once_with("question", top_k=25)
    assert result == [
        {**chunks[index], "global_rank": index + 1} for index in expected_indices
    ]
    assert all("global_rank" not in chunk for chunk in chunks)
    assert len(result) <= max_docs * per_doc


def test_grouped_empty(monkeypatch):
    retrieve = Mock(return_value=[])
    monkeypatch.setattr(memory_store, "query_chunks", retrieve)
    assert memory_store.query_chunks_grouped("question") == []
    retrieve.assert_called_once_with("question", top_k=100)


@pytest.mark.parametrize(("top_k", "expected_count"), [(1, 1), (10, 2)])
def test_global_query_preserves_order_fields_and_scores(monkeypatch, top_k, expected_count):
    collection = Mock()
    collection.count.return_value = 2
    metadata = [
        {"filename": "a.pdf", "doc_id": "A", "chunk_index": 3},
        {"filename": "b.pdf", "doc_id": "B", "chunk_index": 4},
    ]
    distances = [0.123456, 1.234567]
    collection.query.side_effect = lambda *, query_texts, n_results: {
        "documents": [["first", "second"][:n_results]],
        "metadatas": [metadata[:n_results]],
        "distances": [distances[:n_results]],
    }
    monkeypatch.setattr(memory_store, "_get_collection", lambda: collection)

    assert memory_store.query_chunks("question", top_k=top_k) == [
        {"text": "first", **metadata[0], "score": 0.8765, "distance": distances[0], "page": None},
        {"text": "second", **metadata[1], "score": -0.2346, "distance": distances[1], "page": None},
    ][:expected_count]
    collection.query.assert_called_once_with(query_texts=["question"], n_results=expected_count)


def test_global_empty_collection_skips_query(monkeypatch):
    collection = Mock()
    collection.count.return_value = 0
    monkeypatch.setattr(memory_store, "_get_collection", lambda: collection)
    assert memory_store.query_chunks("question") == []
    collection.query.assert_not_called()


@pytest.fixture
def filename_collection(monkeypatch):
    distances = {"a.pdf": [0.40002, 0.6, 0.9], "b.pdf": [0.40001]}

    def query(*, query_texts, n_results, where):
        filename = where["filename"]
        matches = distances.get(filename, [])[:n_results]
        return {
            "documents": [[f"{filename} chunk {i}" for i in range(len(matches))]],
            "metadatas": [[
                {"filename": filename, "doc_id": filename[0], "chunk_index": i}
                for i in range(len(matches))
            ]],
            "distances": [matches],
        }

    collection = Mock()
    collection.get.side_effect = lambda *, where, limit, include: {
        "ids": list(range(len(distances.get(where["filename"], [])[:limit])))
    }
    collection.query.side_effect = query
    monkeypatch.setattr(memory_store, "_get_collection", lambda: collection)
    return collection


def test_selected_documents_limits_short_documents_and_sorts_by_raw_distance(filename_collection):
    result = memory_store.query_chunks_for_documents("question", ["a.pdf", "b.pdf"], per_doc=2)
    assert filename_collection.query.call_args_list == [
        call(query_texts=["question"], n_results=2, where={"filename": "a.pdf"}),
        call(query_texts=["question"], n_results=1, where={"filename": "b.pdf"}),
    ]
    assert result == [
        {"filename": "b.pdf", "doc_id": "b", "chunk_index": 0, "text": "b.pdf chunk 0",
         "distance": 0.40001, "score": 0.6, "page": None},
        {"filename": "a.pdf", "doc_id": "a", "chunk_index": 0, "text": "a.pdf chunk 0",
         "distance": 0.40002, "score": 0.6, "page": None},
        {"filename": "a.pdf", "doc_id": "a", "chunk_index": 1, "text": "a.pdf chunk 1",
         "distance": 0.6, "score": 0.4, "page": None},
    ]


def test_selected_documents_skips_and_reports_unknown(filename_collection):
    with pytest.warns(UserWarning, match="missing.pdf"):
        result = memory_store.query_chunks_for_documents("question", ["missing.pdf", "b.pdf"])
    assert [chunk["filename"] for chunk in result] == ["b.pdf"]
    filename_collection.query.assert_called_once_with(
        query_texts=["question"], n_results=1, where={"filename": "b.pdf"}
    )


def test_selected_documents_empty_list_skips_collection(monkeypatch):
    get_collection = Mock()
    monkeypatch.setattr(memory_store, "_get_collection", get_collection)
    assert memory_store.query_chunks_for_documents("question", []) == []
    get_collection.assert_not_called()
