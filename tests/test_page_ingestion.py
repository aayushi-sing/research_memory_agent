from unittest.mock import Mock

import fitz

from eval.run_eval import evaluate, load_questions
from utils import memory_store
from utils.chunker import CHUNK_SIZE, chunk_file_with_metadata, chunk_pages_with_metadata, chunk_text
from utils.pdf_loader import extract_pages, extract_text


def test_extract_pages_retains_pdf_order_and_legacy_text(tmp_path):
    path = tmp_path / "example.pdf"
    with fitz.open() as pdf:
        for text in ("First page with its own line of extractable text.",
                     "Second page with a separate line of extractable text."):
            pdf.new_page().insert_text((72, 72), text)
        pdf.save(path)

    pages = extract_pages(path)
    assert pages == [
        (1, "First page with its own line of extractable text.\n"),
        (2, "Second page with a separate line of extractable text.\n"),
    ]
    assert extract_text(path) == "\n".join(text for _, text in pages).strip()
    text, chunks = chunk_file_with_metadata(path, path.name, "pdf")
    assert text == extract_text(path)
    assert [(c["page"], c["chunk_index"]) for c in chunks] == [(1, 0), (2, 1)]


def test_chunks_split_each_page_independently():
    pages = [(1, "alpha " * 180), (2, ""), (3, "beta " * 180)]
    chunks = chunk_pages_with_metadata(pages, "a.pdf", "pdf")
    assert [(c["page"], c["text"]) for c in chunks] == [
        (page, chunk) for page, text in pages for chunk in chunk_text(text)
    ]
    assert {c["page"] for c in chunks} == {1, 3}
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert all(len(c["text"]) <= CHUNK_SIZE for c in chunks)


def test_page_metadata_round_trip_across_retrievers(tmp_path, monkeypatch):
    path = tmp_path / "b.txt"
    path.write_text("Text files keep their normal chunks without page attribution.", encoding="utf-8")
    _, text_chunks = chunk_file_with_metadata(path, path.name, "txt")
    assert text_chunks[0]["page"] is None
    pdf_chunks = chunk_pages_with_metadata([(2, text_chunks[0]["text"])], "a.pdf", "pdf")
    col = Mock()
    monkeypatch.setattr(memory_store, "_get_collection", lambda: col)
    memory_store.add_document("pdf", pdf_chunks)
    memory_store.add_document("txt", text_chunks)
    records = [call.kwargs for call in col.add.call_args_list]
    metadata = [record["metadatas"][0] for record in records]
    assert [record["ids"][0] for record in records] == ["pdf_c0", "txt_c0"]
    assert [item["page"] for item in metadata] == [2, -1]
    col.count.return_value = len(records)
    col.get.return_value = {"ids": ["id"]}

    def query(*, query_texts, n_results, where=None):
        indices = [i for i, item in enumerate(metadata)
                   if where is None or item["filename"] == where["filename"]][:n_results]
        return {
            "documents": [[records[i]["documents"][0] for i in indices]],
            "metadatas": [[metadata[i] for i in indices]],
            "distances": [[i * 0.1 for i in indices]],
        }

    col.query.side_effect = query
    for results in (
        memory_store.query_chunks("q"),
        memory_store.query_chunks_grouped("q"),
        memory_store.query_chunks_for_documents("q", ["b.txt", "a.pdf"]),
    ):
        assert [(row["filename"], row["page"]) for row in results] == [
            ("a.pdf", 2), ("b.txt", None),
        ]


def test_page_metrics_require_matching_source_and_page(tmp_path):
    path = tmp_path / "questions.json"
    path.write_text(
        '[{"question":"q","expected_source":"a.pdf","expected_pages":[2]}]',
        encoding="utf-8",
    )
    questions = load_questions(path)
    ranked = [
        {"filename": "a.pdf", "page": 1},
        {"filename": "b.pdf", "page": 2},
        {"filename": "a.pdf", "page": 2},
    ]
    chunks = [{"doc_id": item["filename"], "chunk_index": i, "text": "text", **item}
              for i, item in enumerate(ranked)]
    rows, metrics = evaluate(questions, lambda question, top_k: chunks)
    assert rows[0]["first_match_rank"] == 1
    assert rows[0]["page_metrics"]["first_match_rank"] == 3
    assert metrics["single_page"]["mrr"] == 1 / 3
    assert metrics["single_page"]["hit_rate_at_k"] == {"1": 0, "3": 1, "5": 1, "10": 1}

    legacy = [{key: value for key, value in chunk.items() if key != "page"} for chunk in chunks]
    rows, metrics = evaluate(questions, lambda question, top_k: legacy)
    assert "page_metrics" not in rows[0]
    assert "single_page" not in metrics
