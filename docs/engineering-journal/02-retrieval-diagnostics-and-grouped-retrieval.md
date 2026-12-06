# Retrieval diagnostics and grouped retrieval

## Change log

- `4fd75b3` added `eval/run_eval.py` with warmup timing, chunk previews, and `--diagnose`. It also added the diagnostics report dated `20261205T155208`. [Committed report](../../eval/results/20261205T155208.900225Z_baseline-diagnostic.json)
- The working-tree diff in `utils/memory_store.py` adds grouped selection and exposes raw Chroma distance. The diff in `eval/run_eval.py` adds strategy selection, chunk counts, unexpected-source share, and the global depth probe. New working-tree files `tests/test_memory_store.py` and `requirements-dev.txt` provide tests and pytest.
- Working-tree artifacts in `eval/results/` include the diagnostics report dated `20261205T160030` and its console transcript `diag_output.txt`, plus the global, grouped, and standalone depth reports linked in Results. [Console transcript](../../eval/results/diag_output.txt)

## 1. Problem

The global top-10 baseline reached full coverage on only half the comparison questions. A top-10 miss cannot tell us whether a source appears just below the cutoff, much deeper in the ranking, or nowhere within a useful search depth. The evaluator needed a way to inspect those cases and compare a retrieval strategy that limits how many chunks each document contributes.

## 2. Before

The baseline called `query_chunks()` once per timed question and scored the top 10 by filename. Chroma ranked chunks across the whole collection. There was no per-document limit and the first reports recorded filenames and ranks without chunk IDs or previews. That was enough to count source misses, but it was harder to see which passages kept recurring.

## 3. After

[`print_diagnostics()`](../../eval/run_eval.py) groups the normal retrieval results by filename for any question with missing expected sources. It prints the expected and missing filenames, chunk counts, and the first three previews per retrieved source. `evaluate()` saves chunk IDs, indexes, scores, distances, and previews of up to 300 characters. `store_details()` reads any stored `page` field afterward. The indexed PDFs in these reports have no page metadata, so the field is `null`.

`probe_global_depth()` runs a separate `query_chunks(question, top_k=depth)` for every question. For each expected filename it records the first rank, the chunk count, and whether the source appeared. A missing source gets a null first rank and status `none within N`. `main()` runs the probe after the timed strategy, even when grouped retrieval is selected.

[`query_chunks_grouped()`](../../utils/memory_store.py) takes `pool_k=100`, `max_docs=4`, and `per_doc=3` by default. It scans the global pool once. A document's first appearance determines whether it gets a slot, and each subsequent chunk from that `doc_id` is eligible until its quota is filled. Appending during the scan preserves global order among selected chunks and leaves the best global chunk first. The maximum output is `max_docs * per_doc`, bounded by eligible chunks in the pool.

```python
for chunk in query_chunks(question, top_k=pool_k):
    doc_id = chunk["doc_id"]
    if doc_id not in counts:
        if len(counts) == max_docs:
            continue
        counts[doc_id] = 0
    if counts[doc_id] < per_doc:
        selected.append(chunk)
        counts[doc_id] += 1
```

[`tests/test_memory_store.py`](../../tests/test_memory_store.py) uses mocked retrieval or a stubbed collection to verify document admission order, chunk and document caps, fewer documents than the cap, empty input, global order, and preserved result fields and scores. It includes two documents that share a filename but have distinct document IDs. The global tests cover result count, order, exact result keys including the additive `distance`, rounded positive and negative scores, and the empty-collection early return.

## 4. Key concepts

A **candidate pool** is the set considered before output selection. If the global order is `A1, A2, B1, A3, C1`, then choosing two documents and two chunks per document returns `A1, A2, B1`. Document B wins the second slot because its best chunk precedes C's best chunk. The cap increases room for another document without changing any retained score.

A **hub chunk** here means a chunk that recurs in several result lists. Repeated passages can consume slots across queries. Counting recurrence is a diagnostic observation. It cannot establish that the passages are irrelevant, or that the embedding space exhibits hubness beyond this set of queries.

**Unexpected-source share** counts chunks from filenames outside the expected set divided by all returned chunks. For example, six expected chunks and three unexpected chunks give a share of 1/3 even when coverage is full. The evaluator uses zero for empty results and averages the per-question values across multi-source questions.

## 5. Data flow

Question `X1` asks how MemGPT and Lost in the Middle characterize long-context challenges and what response each offers. `load_questions()` supplies `memgpt.pdf` and `lost in memory.pdf` as expected sources. The global top 10 contains ten MemGPT chunks, giving coverage 1/2. The separate global top-100 probe finds MemGPT first at rank 1 with 66 chunks, and Lost in the Middle first at rank 38 with 31 chunks. The grouped evaluator keeps three chunks from each of those documents and three from `rag.pdf`. Lost in the Middle first appears at output rank 4, yielding full coverage and unexpected-source share 3/9. The probe's ranks refer to the global pool, while the grouped report enumerates the selected output. [Global diagnostics](../../eval/results/20261205T155208.900225Z_baseline-diagnostic.json) · [Grouped report and probe](../../eval/results/20261205T163621.639364Z_grouped.json)

## 6. Results

The diagnostic report shows five comparison misses. `X1`, `X2`, `X6`, and `T1` each returned 10 MemGPT chunks. `X7` returned 8 MemGPT and 2 RAG chunks and missed Lost in the Middle. MemGPT chunk indexes 26 and 75 each occurred in the top 10 of all five misses. All 250 retrieved rows had `page: null`. [Diagnostic JSON](../../eval/results/20261205T155208.900225Z_baseline-diagnostic.json)

The grouped and standalone depth reports contain identical global top-100 probe results. The probe found all **36/36** expected question–source pairs. The table shows the first global rank and chunk count for the missing source in each top-10 failure. [Standalone depth JSON](../../eval/results/20261205T164312.903076Z_depth.json)

| Question | Source missing at top 10 | First rank at depth 100 | Chunks at depth 100 |
|---|---|---:|---:|
| X1 | lost in memory.pdf | 38 | 31 |
| X2 | rag.pdf | 43 | 19 |
| X6 | lost in memory.pdf | 27 | 33 |
| X7 | lost in memory.pdf | 60 | 8 |
| T1 | lost in memory.pdf | 13 | 34 |

| Metric | [Global baseline](../../eval/results/20261205T163547.629058Z_baseline.json) | [Grouped](../../eval/results/20261205T163621.639364Z_grouped.json) |
|---|---:|---:|
| Single Hit Rate@1 / @3 / @5 / @10 | 86.67% / 93.33% / 100% / 100% | 86.67% / 93.33% / 100% / 100% |
| Single MRR | 0.916667 | 0.916667 |
| Multi mean coverage | 76.67% | 100% |
| Multi full coverage | 50% | 100% |
| Multi mean unexpected-source share | 11% | 26.67% |
| Mean chunks, single / multi | 10 / 10 | 8.666667 / 8.7 |
| Retrieval mean / median / p95, ms | 75.366568 / 67.734900 / 105.776100 | 98.734944 / 97.236000 / 125.561700 |

The standalone depth report measured global retrieval at **128.978804 / 132.632000 / 152.429600 ms** mean, median, and p95. The probe itself ran outside that timer. The later diagnostics report dated `20261205T160030` measured **55.170240 / 51.645600 / 79.786800 ms** for the same three latency statistics. [Standalone depth JSON](../../eval/results/20261205T164312.903076Z_depth.json) · [Later diagnostic JSON](../../eval/results/20261205T160030.309748Z_baseline-diagnostic.json)

The recorded commands below produced the diagnostics report dated `20261205T155208` and the grouped report dated `20261205T163621`. The preceding entry records the global baseline command.

```powershell
& .\venv\Scripts\python.exe -X utf8 eval/run_eval.py --data-dir .\test-store --questions .\eval\questions.json --label baseline-diagnostic --diagnose
& .\venv\Scripts\python.exe -X utf8 .\eval\run_eval.py --data-dir .\test-store --questions .\eval\questions.json --strategy grouped --pool-k 100 --max-docs 4 --per-doc 3 --depth-probe 100 --label grouped
```

The exact standalone depth invocation and later diagnostics invocation are unavailable. This PowerShell command reproduces the standalone report's recorded strategy, label, inputs, and probe depth.

```powershell
& .\venv\Scripts\python.exe -X utf8 .\eval\run_eval.py --data-dir .\test-store --questions .\eval\questions.json --strategy global --depth-probe 100 --label depth
```

### Two-document grouped run

The [grouped_2docs report](../../eval/results/20261205T170634.345757Z_grouped_2docs.json) records a pool of 100 chunks, a cap of two documents, and up to four chunks per document.
New grouped reports include each chunk's original candidate position as `global_rank`, alongside its position in the grouped output as `rank`.

| Metric | Measured value |
|---|---:|
| Single Hit Rate@1 / @3 / @5 / @10 | 86.67% / 93.33% / 100% / 100% |
| Single MRR | 0.916667 |
| Multi mean coverage | 91.67% |
| Multi full coverage | 80% |
| Multi mean unexpected-source share | 5% |
| Mean chunks, single / multi | 8 / 8 |
| Retrieval mean / median / p95, ms | 74.257516 / 68.836900 / 106.844600 |

- **Q18 (X3).** The two-document run returned four chunks each from RAG and MemGPT. It missed Lost in the Middle, so coverage was 1/2. In the [global baseline](../../eval/results/20261205T163547.629058Z_baseline.json), RAG first appeared at rank 1, MemGPT at rank 4, and Lost in the Middle at rank 10. The [top-100 depth probe](../../eval/results/20261205T164312.903076Z_depth.json) also found Lost in the Middle first at rank 10, with 38 chunks in the pool. Together these reports show why a first-appearance selection rule favors MemGPT for the second slot. The historical two-document report records output ranks only.
- **Q22 (X7).** The question expected all three papers. The run returned four MemGPT chunks and four RAG chunks, giving 2/3 source coverage. With `max_docs=2`, this run could cover at most two of the three expected sources. [Two-document report](../../eval/results/20261205T170634.345757Z_grouped_2docs.json)

## 7. Trade-offs and limitations

Grouped retrieval can only represent documents present in its candidate pool. Widening the pool and limiting chunks per document changes two variables, so this comparison cannot isolate the effect of either one. Coverage and unexpected-source share use all returned chunks, and a grouped run can return more than 10 on a larger store with these defaults. Use the recorded parameters and result counts when comparing runs.

On this three-paper store, 100% source coverage with `max_docs=4` is nearly guaranteed by construction once the expected papers appear somewhere in the pool. The top-100 probe found all 36 expected question–source pairs, and the cap could admit every indexed paper. This leaves passage relevance as a separate question. [Grouped report and depth probe](../../eval/results/20261205T163621.639364Z_grouped.json)

The labels identify papers. They cannot distinguish an irrelevant passage from a useful citation within the same paper, or establish the quality of a generated answer. Page attribution is unavailable in the current store because extraction joins page text and ingestion omits that metadata. The evaluation uses a persistent client whose backing files can change during normal use, so the reports do not establish byte-for-byte store immutability. These results describe the three indexed papers only.
