"""Evaluate source retrieval using the application's Chroma search."""

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from functools import partial
from math import ceil
from pathlib import Path
from statistics import mean, median
from time import perf_counter

EVAL_DIR = Path(__file__).resolve().parent
TOP_K = 10
CUTOFFS = (1, 3, 5, TOP_K)


def load_questions(path):
    questions = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(questions, list) or not questions:
        raise ValueError("Expected a nonempty JSON array of questions.")
    normalized = []
    for index, entry in enumerate(questions, start=1):
        question = entry.get("question") if isinstance(entry, dict) else None
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Entry {index} needs a nonempty question string.")

        if "expected_sources" in entry:
            sources = entry["expected_sources"]
            question_type = entry.get("type")
        else:
            sources = [entry.get("expected_source")]
            question_type = entry.get("type", "single")

        if question_type not in ("single", "multi"):
            raise ValueError(f"Entry {index} needs type 'single' or 'multi'.")
        if not isinstance(sources, list) or not sources or any(
            not isinstance(source, str) or not source.strip() for source in sources
        ):
            raise ValueError(f"Entry {index} needs at least one nonempty source filename.")
        sources = list(dict.fromkeys(sources))
        if question_type == "single" and len(sources) != 1:
            raise ValueError(f"Entry {index} needs exactly one source for type 'single'.")
        normalized_entry = {
            "question": question,
            "type": question_type,
            "expected_sources": sources,
        }
        for field in ("id", "note"):
            if field in entry:
                normalized_entry[field] = entry[field]
        if question_type == "single" and "expected_pages" in entry:
            pages = entry["expected_pages"]
            if not isinstance(pages, list) or not pages or any(
                type(page) is not int or page < 1 for page in pages
            ):
                raise ValueError(f"Entry {index} needs a nonempty list of positive page numbers.")
            normalized_entry["expected_pages"] = pages
        normalized.append(normalized_entry)
    return normalized


def evaluate(questions, query_chunks, *, top_k=TOP_K, selected_documents=False):
    def retrieval_args(entry):
        if selected_documents:
            return {"doc_filenames": entry["expected_sources"]}
        return {"top_k": top_k}

    # Repeat the first question after warming up Chroma and the embedding model.
    query_chunks(questions[0]["question"], **retrieval_args(questions[0]))
    rows = []
    for entry in questions:
        question = entry["question"]
        kwargs = retrieval_args(entry)
        started = perf_counter()
        chunks = query_chunks(question, **kwargs)
        latency_ms = (perf_counter() - started) * 1000
        retrieved = [
            {
                "rank": rank,
                **({"global_rank": chunk["global_rank"]} if "global_rank" in chunk else {}),
                "filename": chunk["filename"],
                # Match the record ID assigned by memory_store.add_document().
                "chunk_id": f"{chunk['doc_id']}_c{chunk['chunk_index']}",
                "chunk_index": chunk["chunk_index"],
                "score": chunk.get("score"),
                "distance": chunk.get("distance"),
                "page": chunk.get("page"),
                "text_preview": " ".join(chunk["text"].split())[:300],
            }
            for rank, chunk in enumerate(chunks, start=1)
        ]
        row = {**entry, "latency_ms": latency_ms, "retrieved": retrieved,
               "chunks_returned": len(retrieved)}
        expected_sources = entry["expected_sources"]
        if entry["type"] == "single":
            expected_source = expected_sources[0]
            rank = next(
                (item["rank"] for item in retrieved if item["filename"] == expected_source),
                None,
            )
            row.update(
                expected_source=expected_source,
                first_match_rank=rank,
                hits={str(k): rank is not None and rank <= k for k in CUTOFFS},
                reciprocal_rank=0.0 if rank is None else 1 / rank,
            )
            if entry.get("expected_pages") and any(item["page"] is not None for item in retrieved):
                page_rank = next(
                    (item["rank"] for item in retrieved
                     if item["filename"] == expected_source
                     and item["page"] in entry["expected_pages"]),
                    None,
                )
                row["page_metrics"] = {
                    "first_match_rank": page_rank,
                    "hits": {str(k): page_rank is not None and page_rank <= k for k in CUTOFFS},
                    "reciprocal_rank": 0.0 if page_rank is None else 1 / page_rank,
                }
        else:
            filenames = {item["filename"] for item in retrieved}
            matched = [source for source in expected_sources if source in filenames]
            row.update(
                matched_sources=matched,
                source_coverage=len(matched) / len(expected_sources),
                full_coverage=len(matched) == len(expected_sources),
                unexpected_source_share=(
                    sum(item["filename"] not in expected_sources for item in retrieved)
                    / len(retrieved) if retrieved else 0.0
                ),
            )
        rows.append(row)

    single = [row for row in rows if row["type"] == "single"]
    multi = [row for row in rows if row["type"] == "multi"]
    latencies = sorted(row["latency_ms"] for row in rows)
    metrics = {
        "single": {
            "count": len(single),
            "hit_rate_at_k": {
                str(k): mean(row["hits"][str(k)] for row in single) if single else None
                for k in CUTOFFS
            },
            "mrr": mean(row["reciprocal_rank"] for row in single) if single else None,
            "mean_chunks_returned": mean(row["chunks_returned"] for row in single) if single else None,
        },
        "multi": {
            "count": len(multi),
            "mean_source_coverage": mean(row["source_coverage"] for row in multi) if multi else None,
            "full_coverage_rate": mean(row["full_coverage"] for row in multi) if multi else None,
            "mean_unexpected_source_share": (
                mean(row["unexpected_source_share"] for row in multi) if multi else None
            ),
            "mean_chunks_returned": mean(row["chunks_returned"] for row in multi) if multi else None,
        },
        "latency_ms": {
            "mean": mean(latencies),
            "median": median(latencies),
            "p95": latencies[ceil(0.95 * len(latencies)) - 1],
        },
    }
    page_rows = [row["page_metrics"] for row in single if "page_metrics" in row]
    if page_rows:
        metrics["single_page"] = {
            "count": len(page_rows),
            "hit_rate_at_k": {
                str(k): mean(row["hits"][str(k)] for row in page_rows) for k in CUTOFFS
            },
            "mrr": mean(row["reciprocal_rank"] for row in page_rows),
        }
    return rows, metrics


def probe_global_depth(questions, query_chunks, depth):
    rows = []
    for index, entry in enumerate(questions, start=1):
        chunks = query_chunks(entry["question"], top_k=depth)
        counts = Counter()
        first_ranks = {}
        for rank, chunk in enumerate(chunks, start=1):
            filename = chunk["filename"]
            counts[filename] += 1
            first_ranks.setdefault(filename, rank)
        for source in entry["expected_sources"]:
            rank = first_ranks.get(source)
            rows.append({
                "question_id": entry.get("id", index),
                "expected_source": source,
                "first_rank": rank,
                "chunk_count": counts[source],
                "found": rank is not None,
                "status": "found" if rank is not None else f"none within {depth}",
            })
    return {"top_k": depth, "results": rows}


def print_depth_probe(probe):
    print(f"\nGlobal depth probe (top {probe['top_k']})")
    print(f"{'Question ID':<12} {'Expected source':<24} {'First rank':>16} {'Chunks':>6}")
    for row in probe["results"]:
        rank = row["first_rank"] if row["found"] else row["status"]
        print(f"{row['question_id']!s:<12} {row['expected_source']:<24} "
              f"{rank:>16} {row['chunk_count']:>6}")


def print_results(rows, metrics):
    headings = "  ".join(f"{'Hit@' + str(k):>6}" for k in CUTOFFS)
    indexed = list(enumerate(rows, start=1))
    single = metrics["single"]
    print(f"Single-source questions ({single['count']})")
    if single["count"]:
        print(f"{'#':>3}  {'Rank':>4}  {headings}  {'Chunks':>6}  {'ms':>9}  Expected source | Question")
        for index, row in indexed:
            if row["type"] != "single":
                continue
            rank = row["first_match_rank"] or "-"
            hits = "  ".join(
                f"{'hit' if row['hits'][str(k)] else 'miss':>6}" for k in CUTOFFS
            )
            question = " ".join(row["question"].split())
            print(f"{index:>3}  {rank:>4}  {hits}  {row['chunks_returned']:>6}  "
                  f"{row['latency_ms']:>9.2f}  "
                  f"{row['expected_source']} | {question}")
        for k, rate in single["hit_rate_at_k"].items():
            print(f"Hit rate@{k}: {rate:.1%}")
        print(f"MRR: {single['mrr']:.4f}")
        print(f"Mean chunks returned: {single['mean_chunks_returned']:.2f}")

    if "single_page" in metrics:
        single_page = metrics["single_page"]
        print(f"\nSingle-source page metrics ({single_page['count']} questions)")
        for k, rate in single_page["hit_rate_at_k"].items():
            print(f"Page hit rate@{k}: {rate:.1%}")
        print(f"Page MRR: {single_page['mrr']:.4f}")

    multi = metrics["multi"]
    print(f"\nMulti-source questions ({multi['count']})")
    if multi["count"]:
        print(f"{'#':>3}  {'Coverage':>8}  {'Full':>4}  {'Unexpected':>10}  "
              f"{'Chunks':>6}  {'ms':>9}  Expected sources | Question")
        for index, row in indexed:
            if row["type"] != "multi":
                continue
            full = "yes" if row["full_coverage"] else "no"
            question = " ".join(row["question"].split())
            sources = ", ".join(row["expected_sources"])
            print(f"{index:>3}  {row['source_coverage']:>8.1%}  {full:>4}  "
                  f"{row['unexpected_source_share']:>10.1%}  {row['chunks_returned']:>6}  "
                  f"{row['latency_ms']:>9.2f}  {sources} | {question}")
        print(f"Mean source coverage: {multi['mean_source_coverage']:.1%}")
        print(f"Full coverage rate: {multi['full_coverage_rate']:.1%}")
        print(f"Mean unexpected source share: {multi['mean_unexpected_source_share']:.1%}")
        print(f"Mean chunks returned: {multi['mean_chunks_returned']:.2f}")

    latency = metrics["latency_ms"]
    print(f"\nRetrieval latency ({len(rows)} questions after one untimed warmup): "
          f"mean {latency['mean']:.2f} ms, median {latency['median']:.2f} ms, "
          f"p95 {latency['p95']:.2f} ms")


def print_diagnostics(rows):
    print("\nQuestions with missing expected sources")
    found_miss = False
    for index, row in enumerate(rows, start=1):
        by_source = {}
        for chunk in row["retrieved"]:
            by_source.setdefault(chunk["filename"], []).append(chunk)
        expected = row["expected_sources"]
        missing = [source for source in expected if source not in by_source]
        if not missing:
            continue

        found_miss = True
        question = " ".join(row["question"].split())
        print(f"\n{row.get('id', index)}. {question}")
        print(f"  Expected: {', '.join(expected)}")
        print(f"  Missing: {', '.join(missing)}")
        counts = ", ".join(f"{source} ({len(chunks)})" for source, chunks in by_source.items())
        print(f"  Retrieved: {counts or 'none'}")
        for source, chunks in by_source.items():
            print(f"  {source}")
            for chunk in chunks[:3]:
                print(f"    Rank {chunk['rank']}: {chunk['text_preview']}")
    if not found_miss:
        print("  All expected sources were found.")


def store_details(collection):
    chunk_count = collection.count()
    doc_ids = set()
    batch_size = 1000
    for offset in range(0, chunk_count, batch_size):
        batch = collection.get(include=["metadatas"], limit=batch_size, offset=offset)
        doc_ids.update(metadata["doc_id"] for metadata in batch["metadatas"])
    return len(doc_ids), chunk_count


def git_commit(root):
    try:
        return subprocess.check_output(
            ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=os.getenv("DATA_DIR", "."),
                        help="Directory containing chroma_db (default: DATA_DIR or cwd)")
    parser.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.json",
                        help="Question JSON file (default: eval/questions.json)")
    parser.add_argument("--label", help="Optional filename label, e.g. baseline")
    parser.add_argument("--diagnose", action="store_true",
                        help="Print source counts and chunk previews for retrieval misses")
    parser.add_argument("--strategy", choices=("global", "grouped", "selected"), default="global")
    parser.add_argument("--pool-k", type=int, default=100)
    parser.add_argument("--max-docs", type=int, default=4)
    parser.add_argument("--per-doc", type=int,
                        help="Chunks per document (default: 3 grouped, 4 selected)")
    parser.add_argument("--depth-probe", type=int, metavar="N",
                        help="Probe expected sources in a separate global top-N search")
    args = parser.parse_args()
    if args.per_doc is None:
        args.per_doc = 4 if args.strategy == "selected" else 3
    for name in ("pool_k", "max_docs", "per_doc", "depth_probe"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.label is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        parser.error("--label must contain only ASCII letters, digits, hyphens, or underscores")
    try:
        questions = load_questions(args.questions)
    except (OSError, ValueError) as exc:
        parser.error(f"{args.questions}: {exc}")

    # A direct script invocation starts with eval/ on the import path.
    sys.path.insert(0, str(EVAL_DIR.parent))
    data_dir = Path(args.data_dir).resolve()
    os.environ["DATA_DIR"] = str(data_dir)

    # memory_store reads DATA_DIR at import time.
    from utils.chunker import CHUNK_OVERLAP, CHUNK_SIZE
    from utils.memory_store import (
        _get_collection, query_chunks, query_chunks_for_documents, query_chunks_grouped,
    )

    retrieve = query_chunks
    if args.strategy == "grouped":
        grouped = partial(query_chunks_grouped, max_docs=args.max_docs, per_doc=args.per_doc)

        def retrieve(question, top_k):
            return grouped(question, pool_k=top_k)

    selected_documents = args.strategy == "selected"
    if selected_documents:
        retrieve = partial(query_chunks_for_documents, per_doc=args.per_doc)

    search_depth = args.pool_k if args.strategy == "grouped" else TOP_K
    rows, metrics = evaluate(questions, retrieve, top_k=search_depth,
                             selected_documents=selected_documents)
    probe = None
    if args.depth_probe is not None:
        probe = probe_global_depth(questions, query_chunks, args.depth_probe)
    document_count, chunk_count = store_details(_get_collection())
    now = datetime.now(timezone.utc)
    result = {
        "timestamp": now.isoformat(),
        "label": args.label,
        "config": {
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "top_k": TOP_K,
            "strategy": args.strategy,
            "pool_k": args.pool_k,
            "max_docs": args.max_docs,
            "per_doc": args.per_doc,
            "depth_probe": args.depth_probe,
            "warmup_queries": 1,
            "document_count": document_count,
            "total_chunks": chunk_count,
            "git_commit": git_commit(EVAL_DIR.parent),
            "data_dir": str(data_dir),
            "questions_file": str(args.questions.resolve()),
        },
        "questions": rows,
        "metrics": metrics,
        "metadata_notes": {
            "page": "Null when no page is stored in Chroma chunk metadata.",
            "distance": "Null when query_chunks does not return the raw distance.",
        },
    }
    if selected_documents:
        result["config"]["strategy_description"] = "oracle-selected documents (simulates user selection)"
    if probe is not None:
        result["depth_probe"] = probe
    results_dir = EVAL_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    label = f"_{args.label}" if args.label else ""
    output = results_dir / f"{now:%Y%m%dT%H%M%S.%fZ}{label}.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    print_results(rows, metrics)
    print("Chunk pages are reported as null when absent from stored metadata.")
    if args.diagnose:
        print_diagnostics(rows)
    if probe is not None:
        print_depth_probe(probe)
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
