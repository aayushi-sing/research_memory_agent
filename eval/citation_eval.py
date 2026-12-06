"""Measure citation validity on generated answers using an existing store."""

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import partial
from math import isfinite
from pathlib import Path

from groq import APIConnectionError, APIStatusError

EVAL_DIR = Path(__file__).resolve().parent


def _retry_after(exc):
    response = getattr(exc, "response", None)
    value = response.headers.get("retry-after") if response is not None else None
    if not value:
        return 0.0
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            seconds = (when - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return 0.0
    return max(0.0, seconds) if isfinite(seconds) else 0.0


def _generate_with_retries(generate, question, chunks, sleep):
    for attempt in range(4):
        try:
            return generate(question, chunks)
        except (APIConnectionError, APIStatusError) as exc:
            status = getattr(exc, "status_code", None)
            transient = (
                isinstance(exc, APIConnectionError)
                or status in (408, 409, 429)
                or (status is not None and 500 <= status < 600)
            )
            if not transient or attempt == 3:
                raise
            sleep(max(2 ** attempt, _retry_after(exc)))


def _score_answer(question, result):
    validation = result.citations
    cited_sources = [
        {key: source[key] for key in ("number", "filename", "page", "chunk_index")}
        for source in result.sources if source["number"] in validation.valid
    ]
    expected = set(question["expected_sources"])
    cited_filenames = {source["filename"] for source in cited_sources}
    pages = question.get("expected_pages") if question["type"] == "single" else None
    return {
        "status": "ok",
        "error_type": None,
        "error": None,
        "answer": result.answer,
        "citations_normalized": result.citations_normalized,
        "valid_citations": sorted(validation.valid),
        "invalid_citations": sorted(validation.invalid),
        "all_citations_valid": bool(validation.valid) and not validation.invalid,
        "no_citations": validation.no_citations,
        "cited_sources": cited_sources,
        "cites_expected_source": bool(expected & cited_filenames),
        "cites_each_expected_source": (
            expected <= cited_filenames if question["type"] == "multi" else None
        ),
        "cites_expected_page": (
            any(source["filename"] in expected and source["page"] in pages
                for source in cited_sources) if pages else None
        ),
    }


def _failed_row(error_type, message):
    key = os.getenv("GROQ_API_KEY")
    if key:
        message = message.replace(key, "[redacted]")
    return {"status": "failed", "error_type": error_type,
            "error": " ".join(message.split())[:240], "answer": "",
            "citations_normalized": False}


def _summarize(rows):
    answers = [row for row in rows if row["status"] == "ok"]
    page_answers = [row for row in answers if row["cites_expected_page"] is not None]
    multi_answers = [row for row in answers if row["cites_each_expected_source"] is not None]

    def share(group, field):
        return sum(row[field] for row in group) / len(group) if group else None

    return {
        "attempted": len(rows),
        "answered": len(answers),
        "failed": len(rows) - len(answers),
        "failed_by_reason": dict(Counter(
            row["error_type"] for row in rows if row["status"] == "failed"
        )),
        "page_eligible_answers": len(page_answers),
        "multi_source_answers": len(multi_answers),
        "all_citations_valid_share": share(answers, "all_citations_valid"),
        "no_citations_share": share(answers, "no_citations"),
        "cites_expected_source_share": share(answers, "cites_expected_source"),
        "cites_expected_page_share": share(page_answers, "cites_expected_page"),
        "cites_each_expected_source_share": share(multi_answers, "cites_each_expected_source"),
    }


def evaluate_citations(
    questions, retrieve, generate, top_k, *, pause=2.0, sleep=time.sleep, retrieve_selected=None,
):
    rows = []
    for index, question in enumerate(questions):
        if index and pause:
            sleep(pause)
        try:
            if retrieve_selected is not None and question["type"] == "multi":
                chunks, _ = retrieve_selected(question["question"], question["expected_sources"])
            else:
                chunks = retrieve(question["question"], top_k=top_k)
            result = _generate_with_retries(generate, question["question"], chunks, sleep)
            outcome = (_failed_row("GenerationError", result.error) if result.error
                       else _score_answer(question, result))
        except Exception as exc:
            outcome = _failed_row(type(exc).__name__, str(exc))
        rows.append({**question, **outcome})

    groups = {"single": [], "multi": [], "trap": []}
    for row in rows:
        group = "trap" if row.get("note") == "trap" else row["type"]
        groups[group].append(row)
    metrics = _summarize(rows)
    metrics["by_type"] = {name: _summarize(group) for name, group in groups.items()}
    return rows, metrics


def _print_metrics(label, metrics):
    print(f"{label} ({metrics['answered']} answered / {metrics['attempted']} attempted, "
          f"{metrics['failed']} failed)")
    if metrics["answered"] < 0.8 * metrics["attempted"]:
        print("Warning: rates not reliable (fewer than 80% of attempted questions were answered).")
    for reason, count in sorted(metrics["failed_by_reason"].items()):
        print(f"  {reason}: {count}")
    for name, key in (
        ("All citations valid", "all_citations_valid_share"),
        ("No citations", "no_citations_share"),
        ("Cites an expected source", "cites_expected_source_share"),
        ("Cites an expected source and page", "cites_expected_page_share"),
        ("Cites each expected source", "cites_each_expected_source_share"),
    ):
        value = metrics[key]
        print(f"  {name}: {value:.1%}" if value is not None else f"  {name}: unavailable")


def _print_comparison_citations(rows):
    for index, row in enumerate(rows, start=1):
        if row["type"] != "multi" and row.get("note") != "trap":
            continue
        expected = ", ".join(row["expected_sources"])
        if row["status"] == "ok":
            cited_filenames = {source["filename"] for source in row["cited_sources"]}
            cited = ", ".join(sorted(cited_filenames)) or "none"
            all_cited = "yes" if set(row["expected_sources"]) <= cited_filenames else "no"
        else:
            cited = all_cited = "unavailable (failed)"
        print(f"{row.get('id', index)} | expected: {expected} | cited: {cited} | all cited: {all_cited}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Directory containing the existing chroma_db")
    parser.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.json")
    parser.add_argument("--strategy", choices=("global", "selected"), default="global")
    parser.add_argument("--sleep", type=float, default=2.0, help="Seconds between questions")
    parser.add_argument("--limit", type=int, help="Maximum questions after filtering by ID")
    parser.add_argument("--ids", help="Comma-separated question IDs, for example M1,R2")
    args = parser.parse_args()
    if not isfinite(args.sleep) or args.sleep < 0:
        parser.error("--sleep must be a finite, nonnegative number")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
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
    from utils.retrieval_router import retrieve_for_mode

    try:
        questions = load_questions(args.questions)
    except (OSError, ValueError) as exc:
        parser.error(f"{args.questions}: {exc}")

    ids = None
    if args.ids is not None:
        ids = {item.strip() for item in args.ids.split(",")}
        unknown = ids - {question.get("id") for question in questions}
        if unknown:
            parser.error(f"Unknown or empty question IDs: {', '.join(sorted(map(repr, unknown)))}")
        questions = [question for question in questions if question.get("id") in ids]
    questions = questions[:args.limit]
    generate = partial(run_query, raise_api_errors=True)
    retrieve_selected = partial(retrieve_for_mode, "connect") if args.strategy == "selected" else None
    rows, metrics = evaluate_citations(
        questions, query_chunks, generate, TOP_K, pause=args.sleep, retrieve_selected=retrieve_selected,
    )
    now = datetime.now(timezone.utc)
    report = {
        "evaluation": "citation validity",
        "timestamp": now.isoformat(),
        "config": {
            "model": MODEL,
            "mode": "answer",
            "strategy": args.strategy,
            "sleep_seconds": args.sleep,
            "limit": args.limit,
            "ids": sorted(ids) if ids is not None else None,
            "citations_normalized": any(row["citations_normalized"] for row in rows),
            "top_k": TOP_K,
            "data_dir": str(data_dir),
            "questions_file": str(args.questions.resolve()),
        },
        "metrics": metrics,
        "questions": rows,
    }
    if args.strategy == "selected":
        report["config"]["strategy_description"] = (
            "oracle-selected documents (simulates a user choosing the right documents)"
        )
    results_dir = EVAL_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    output = results_dir / f"{now:%Y%m%dT%H%M%S.%fZ}_citation-validity.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _print_metrics("Citation validity overall", metrics)
    for group, group_metrics in metrics["by_type"].items():
        _print_metrics(f"Citation validity ({group})", group_metrics)
    _print_comparison_citations(rows)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
