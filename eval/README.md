# Retrieval evaluation

From the repository root, with the project dependencies installed, run:

```sh
python eval/run_eval.py
python eval/run_eval.py --data-dir ./test-store --questions ./eval/questions.json --label baseline
```

Use a data directory containing an already-ingested `chroma_db`. The script
uses `--data-dir`, then the `DATA_DIR` environment variable, then the current
working directory. It runs Chroma retrieval only and needs no Groq API key.

`eval/questions.json` contains starter questions for `memgpt.pdf` and
`rag.pdf`. Use a JSON array like this for your corpus:

```json
[
  {"question": "How does MemGPT manage context?", "expected_source": "memgpt.pdf"},
  {"question": "How does RAG use external knowledge?", "expected_sources": ["rag.pdf"], "type": "single"},
  {"question": "How do the two systems use external memory?", "expected_sources": ["memgpt.pdf", "rag.pdf"], "type": "multi"}
]
```

Match uploaded filenames exactly, including case and extension. A legacy
`expected_source` becomes a single-source question with a one-item list.

- **Single-source** questions report hit@1/3/5/10 and first matching rank. MRR
  averages inverse first-match ranks, with zero for a miss.
- **Multi-source** questions report the fraction of distinct expected filenames
  found in the top 10, counting each filename once. The summary averages
  question coverage and reports the share of questions with full coverage.
- **Latency** measures only the `query_chunks()` call, including any first-call
  initialization. The summary reports mean and nearest-rank p95 in milliseconds
  across both question types.

Each run writes `eval/results/<UTC timestamp>[_<label>].json`. Labels accept
ASCII letters, digits, hyphens, and underscores. The report includes every
retrieved filename and its one-based chunk rank, along with per-question and
aggregate metrics. Metrics for an absent question type are `null`. Run metadata
records the current chunk size and overlap, top-k, distinct document IDs and
total chunks in Chroma, and the Git commit hash (`null` if unavailable).
Current chunking defaults may differ from those used to build an older store.
