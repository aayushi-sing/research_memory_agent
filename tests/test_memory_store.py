from unittest.mock import Mock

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
    assert result == [chunks[index] for index in expected_indices]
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
        {"text": "first", **metadata[0], "score": 0.8765, "distance": distances[0]},
        {"text": "second", **metadata[1], "score": -0.2346, "distance": distances[1]},
    ][:expected_count]
    collection.query.assert_called_once_with(query_texts=["question"], n_results=expected_count)


def test_global_empty_collection_skips_query(monkeypatch):
    collection = Mock()
    collection.count.return_value = 0
    monkeypatch.setattr(memory_store, "_get_collection", lambda: collection)
    assert memory_store.query_chunks("question") == []
    collection.query.assert_not_called()
