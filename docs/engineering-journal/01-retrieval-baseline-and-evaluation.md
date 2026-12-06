# Retrieval baseline and evaluation

## Change log

- The `improve-retrieval` reflog records branch creation at `7351121` (`main`). The only commit in `main..HEAD` at review time was `4fd75b3`, “Add retrieval diagnostics and warmup timing to eval.”
- `4fd75b3` added `eval/run_eval.py`, `eval/README.md`, `eval/questions.json`, `eval/questions1.json`, and the three reports dated `20261205T154438`, `20261205T154527`, and `20261205T155208` linked below and in entry 02. It also added `test-store*/` and a duplicate `graphs/` rule to `.gitignore`. The commands in this entry select `eval/questions.json`.
- The working tree adds a newer global baseline report and modifies the evaluator and retrieval module as described in entry 02. It also contains an uncommitted `app.py` change around `st.secrets` that lets startup continue if secrets access raises. The branch history contains no commit for that fix.
- This documentation edit adds `docs/private/` to `.gitignore`.

## 1. Problem

A retrieval system can produce a plausible answer even when the right paper never reached the model. To evaluate retrieval independently, freeze the questions and expected source filenames, then measure the ranked chunks before any answer generation.

## 2. Before

At branch creation, [`app.py`](../../app.py) called `query_chunks(query, top_k=10)` before handing the chunks and the selected mode to [`run_query()`](../../utils/query_engine.py). Answer, Connect, and Contradict shared the same global search. There was no `eval/run_eval.py` at that commit, so the returned chunks were visible in the app but there was no repeatable benchmark on the branch.

## 3. After

- **Ingest.** [`app.py`](../../app.py) saves the upload, calls [`extract_text()`](../../utils/pdf_loader.py), and assigns a document UUID. `_extract_pdf()` extracts each page's text and joins it into a single string. TXT and MD are read as UTF-8. [`chunk_text()` and `chunk_with_metadata()`](../../utils/chunker.py) use recursive character splitting with size 600 and overlap 120, drop chunks with at most 40 trimmed characters, and assign zero-based indexes to retained chunks.
- **Index.** [`add_document()`](../../utils/memory_store.py) calls Chroma's `add()` with chunk text, IDs of the form `<doc_id>_c<chunk_index>`, and metadata containing `doc_id`, `filename`, `chunk_index`, and `uploaded_at`. `_get_collection()` opens the persistent `research_memory` collection under `DATA_DIR/chroma_db` and attaches [`get_embedding_function()`](../../utils/embeddings.py), the cached ONNX MiniLM-L6-v2 embedding function. Chroma embeds the documents and query text using that function. `register_document()` writes the separate document registry.
- **Search.** `query_chunks()` requests at most the collection count and passes no metadata filter. It returns chunks in Chroma's result order with text, filename, document ID, chunk index, and rounded score. The current working tree also returns the raw distance.

```python
n = min(top_k, col.count())
# The function returns [] before calling Chroma when n == 0.
results = col.query(query_texts=[query_text], n_results=n)
score = round(1 - dist, 4)
```

[`load_questions()` and `evaluate()`](../../eval/run_eval.py) load the dataset and run the same search by default without invoking Groq. The loader accepts legacy `expected_source` and normalizes it to a one-item list. The typed format uses `expected_sources` with `type: "single"` or `type: "multi"`. The loader retains optional `id` and `note` fields. Filenames match exactly. The current dataset contains 15 single-source and 10 multi-source questions.

## 4. Key concepts

An **embedding** maps text into a vector. A vector search compares the query vector to chunk vectors and uses distance to rank them. Here the unit of retrieval is a chunk, so several neighboring results can belong to the same paper. The displayed score is a distance transformation, which can be negative and has no probability interpretation.

| Metric | What it measures | What it leaves open |
|---|---|---|
| Hit@k | For one single-source question, whether the first chunk from the expected filename appears by rank k. Hit rate averages that indicator across questions. | Whether the matching chunk contains the answer or how many matching chunks were returned. |
| MRR | The mean of `1 / first matching rank`, with zero for a miss. A first match at rank 4 contributes 0.25. | The quality of later results or whether multiple papers are represented. |
| Source coverage | Per multi-source question, distinct expected filenames retrieved divided by distinct expected filenames. Two of three gives 2/3 coverage regardless of repeated chunks. | Whether the chunks substantiate the comparison or how many extra chunks were retrieved. |
| Full coverage rate | The share of multi-source questions for which every expected filename appears. Two of three contributes zero to the rate. | How close an incomplete question came to full coverage. |
| Retrieval latency | Wall time around the retrieval call, including query embedding and Chroma search. The current evaluator discards one untimed warmup and reports mean, median, and nearest-rank p95. | Ingestion, answer generation, and report-writing time. |

## 5. Data flow

Question `R3` asks how DPR represents a query and document and selects top-k documents. `load_questions()` identifies `rag.pdf` as its sole expected filename. The global evaluator sends the question text to `query_chunks(..., top_k=10)`. Chroma returns `memgpt.pdf` at rank 1 and `rag.pdf` at rank 2. `evaluate()` records first match 2, reciprocal rank 0.5, a miss at 1, and hits at 3, 5, and 10. It scores filename agreement without judging whether the rank-2 excerpt explains DPR. [Measured row in the global report](../../eval/results/20261205T163547.629058Z_baseline.json)

## 6. Results

All three baseline reports record the same corpus of 3 documents and 392 chunks, with 15 single-source and 10 multi-source questions. Each records Hit Rate@1/3/5/10 of **86.67% / 93.33% / 100% / 100%**, MRR **0.916667**, mean source coverage **76.67%**, and full coverage **50%**. The report fields give these latency measurements in milliseconds.

| JSON report | Warmup recorded | Mean | Median | p95 |
|---|---:|---:|---:|---:|
| [20261205T154438.340622Z_baseline.json](../../eval/results/20261205T154438.340622Z_baseline.json) | — | 80.531188 | — | 76.055500 |
| [20261205T154527.124964Z_baseline.json](../../eval/results/20261205T154527.124964Z_baseline.json) | — | 72.204944 | — | 86.664200 |
| [20261205T163547.629058Z_baseline.json](../../eval/results/20261205T163547.629058Z_baseline.json) | 1 | 75.366568 | 67.734900 | 105.776100 |

The first and latest commands below are the recorded PowerShell invocations, in report order. The middle report records the same store, questions file, baseline label, and top-k as the first. Its exact invocation is unavailable in the repository.

```powershell
& .\venv\Scripts\python.exe eval/run_eval.py --data-dir .\test-store --questions .\eval\questions.json --label baseline
& .\venv\Scripts\python.exe -X utf8 .\eval\run_eval.py --data-dir .\test-store --questions .\eval\questions.json --strategy global --label baseline
```

## 7. Trade-offs and limitations

Global top-k lets the nearest chunks compete across the whole collection. A document can therefore occupy every slot in a comparison query. Source-level labels make annotation cheap but give a hit even when the matching excerpt has no answer. The test set spans only three papers, so its metrics describe this store and dataset. The historical reports without a warmup field come from the evaluator before the warmup change and should be kept separate when comparing latency. The reports record current chunker constants, which cannot prove how an older index was built. The Git hash records HEAD and can include runs made with uncommitted code.
