"""Measure citation validity on generated answers using an existing store."""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent


def evaluate_citations(questions, retrieve, generate, top_k):
    rows = []
    for question in questions:
        chunks = retrieve(question["question"], top_k=top_k)
        result = generate(question["question"], chunks)
        row = {**question, "answer": result.answer, "error": result.error}
        if result.error:
            rows.append(row)
            continue

        validation = result.citations
        cited_sources = [
            {key: source[key] for key in ("number", "filename", "page", "chunk_index")}
            for source in result.sources if source["number"] in validation.valid
        ]
        expected = [source for source in cited_sources
                    if source["filename"] in question["expected_sources"]]
        pages = question.get("expected_pages") if question["type"] == "single" else None
        row.update({
            "valid_citations": sorted(validation.valid),
            "invalid_citations": sorted(validation.invalid),
            "all_citations_valid": bool(validation.valid) and not validation.invalid,
            "no_citations": validation.no_citations,
            "cited_sources": cited_sources,
            "cites_expected_source": bool(expected),
            "cites_expected_page": (
                any(source["page"] in pages for source in expected) if pages else None
            ),
        })
        rows.append(row)

    answers = [row for row in rows if not row["error"]]
    page_answers = [row for row in answers if row["cites_expected_page"] is not None]
    metrics = {
        "questions": len(rows),
        "answers": len(answers),
        "failures": len(rows) - len(answers),
        "page_eligible_answers": len(page_answers),
        "all_citations_valid_share": (
            sum(row["all_citations_valid"] for row in answers) / len(answers) if answers else None
        ),
        "no_citations_share": (
            sum(row["no_citations"] for row in answers) / len(answers) if answers else None
        ),
        "cites_expected_source_share": (
            sum(row["cites_expected_source"] for row in answers) / len(answers) if answers else None
        ),
        "cites_expected_page_share": (
            sum(row["cites_expected_page"] for row in page_answers) / len(page_answers)
            if page_answers else None
        ),
    }
    return rows, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Directory containing the existing chroma_db")
    parser.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.json")
    args = parser.parse_args()
    if not os.getenv("GROQ_API_KEY", "").strip():
        print("Citation validity evaluation skipped. Set GROQ_API_KEY to run it.")
        return

    data_dir = args.data_dir.resolve()
    if not (data_dir / "chroma_db").is_dir():
        parser.error(f"No existing chroma_db directory in {data_dir}")
    sys.path.insert(0, str(EVAL_DIR.parent))
    os.environ["DATA_DIR"] = str(data_dir)

    from eval.run_eval import TOP_K, load_questions
    from utils.memory_store import query_chunks
    from utils.query_engine import MODEL, run_query

    try:
        questions = load_questions(args.questions)
    except (OSError, ValueError) as exc:
        parser.error(f"{args.questions}: {exc}")

    rows, metrics = evaluate_citations(questions, query_chunks, run_query, TOP_K)
    now = datetime.now(timezone.utc)
    report = {
        "evaluation": "citation validity",
        "timestamp": now.isoformat(),
        "config": {
            "model": MODEL,
            "mode": "answer",
            "top_k": TOP_K,
            "data_dir": str(data_dir),
            "questions_file": str(args.questions.resolve()),
        },
        "metrics": metrics,
        "questions": rows,
    }
    results_dir = EVAL_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    output = results_dir / f"{now:%Y%m%dT%H%M%S.%fZ}_citation-validity.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Citation validity ({metrics['answers']} answers, {metrics['failures']} failures, "
          f"{metrics['page_eligible_answers']} page-eligible answers)")
    for label, key in (
        ("All citations valid", "all_citations_valid_share"),
        ("No citations", "no_citations_share"),
        ("Cites an expected source", "cites_expected_source_share"),
        ("Cites an expected source and page", "cites_expected_page_share"),
    ):
        value = metrics[key]
        print(f"{label}: {value:.1%}" if value is not None else f"{label}: unavailable")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
