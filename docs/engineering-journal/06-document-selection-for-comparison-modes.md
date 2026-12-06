# Document selection for comparison modes

## 1. Problem

A comparison can name two papers while global search fills every result slot with passages from one of them. The model can report the evidence gap, but it needs passages from both papers to make the comparison.

## 2. Before

[`app.py`](../../app.py) called `query_chunks(question, top_k=10)` for Answer, Connect, and Contradict. The reasoning mode changed the prompt after retrieval. There was no app control to specify which indexed papers should supply the comparison evidence.

## 3. After

[`retrieve_for_mode()`](../../utils/retrieval_router.py) passes Answer straight through to the existing global top-10 search. Connect and Contradict use the existing [`query_chunks_for_documents()`](../../utils/memory_store.py) when at least two distinct filenames are selected. With fewer than two, the router uses global top-10 search and returns a warning for the app to display.

```python
per_doc = max(2, chunk_budget // len(filenames))
return query_chunks_for_documents(question, filenames, per_doc=per_doc), None
```

The app offers a **Documents to compare** selector in the comparison modes. It defaults to all registry filenames when there are at most four, starts empty for larger lists, and caps selection at six.

## 4. Key concepts

**Selected-document retrieval** applies a filename filter before searching for chunks. With a budget of 12, selecting two, three, or six documents requests up to six, four, or two chunks per document, respectively. The selected-document search merges the results in raw-distance order. Short documents can contribute fewer chunks.

**Oracle selection** supplies the expected filenames from the question labels. It measures how well answers cite the expected sources when those sources are supplied. A real user may choose a different set of documents.

## 5. Data flow

Question `X3` asks what RAG and Lost in the Middle investigate about retrieval and context. With `rag.pdf` and `lost in memory.pdf` selected in Connect, the router requests up to six chunks from each file and passes the merged results to the reasoning step. With `--strategy selected`, [`citation_eval.py`](../../eval/citation_eval.py) supplies those filenames from the labels for multi-source questions, including multi-source traps. Single-source evaluation still uses global top 10. Both evaluation strategies use the Answer generation prompt so the strategy comparison varies retrieval alone.

## 6. Results

Both saved runs used `openai/gpt-oss-120b` in Answer mode on the same 25 questions and store. The selected run supplied the expected filenames for multi-source questions, including traps. Single-source questions used global top-10 retrieval in both runs.

| Metric | [Global](../../eval/results/20261206T082253.252227Z_citation-validity.json) | [Oracle-selected](../../eval/results/20261206T083058.869684Z_citation-validity.json) |
|---|---:|---:|
| Answered / attempted | 25/25 | 25/25 |
| Failures | 0 | 0 |
| All citation numbers valid | 100% | 100% |
| Answers without citations | 0% | 0% |
| Cited at least one expected source | 100% | 100% |
| Cited an expected page from the expected source | 14/15 (93.3%) | 14/15 (93.3%) |
| Cited every expected source, all multi-source questions | 5/10 (50%) | 10/10 (100%) |
| Cited every expected source, multi-source questions excluding traps | 3/7 (42.9%) | 7/7 (100%) |
| Cited every expected source, traps | 2/3 (66.7%) | 3/3 (100%) |

In these runs, supplying the expected filenames increased the share of answers that cited every expected source. The oracle uses the benchmark labels to choose documents, so this comparison measures citation coverage when the relevant files are supplied.

## Manual app observations (qualitative, single runs)

The author made these observations by comparing individual app answers with the retrieved chunk text.

- **Connect with `memgpt.pdf` and `rag.pdf` selected.** For “How does the external memory used by the original RAG architecture differ from the external context and storage hierarchy used by MemGPT?”, the app retrieved 12 chunks, six per document. The answer compared and cited both papers. Several RAG chunks had low relevance, including figure-axis numbers and an acknowledgments/references page. The table cells carried no citations. The answer put “analogous to RAM” in quotation marks, shortening the source wording “main memory/physical memory/RAM.” The Markdown table broke at the pipe in `p(z|x)`.
- **Contradict with `lost in memory.pdf` and `rag.pdf` selected, question T3.** The answer reported agreement and a different approach and did not invent a contradiction. The author found that the claim “adding more distractor documents yields diminishing returns” exceeded what citation `[9]` supported. That chunk says reader performance saturates before retriever recall.
- **Connect with one document selected.** The app showed a warning and fell back to global retrieval. The author found that the cited chunk `[7]` described heartbeat requests for chaining function calls, while the answer said a heartbeat was requested “when the queue fills.”
- **Key Concepts Detected.** Both two-document comparison runs reported no cross-document concepts. The panel looks for exact matches after normalization, so related concepts phrased differently can be missed.

## 7. Trade-offs and limitations

Selected-document retrieval can give each chosen paper room in the context, but the user must know which papers are relevant. Per-document quotas can admit low-relevance chunks, as the author observed in the Connect run. The six-document UI cap keeps the default requests within 12 chunks. The router's two-chunk minimum can exceed a smaller custom budget.

Citation validity checks only that `[n]` points to a retrieved chunk. The manual cases show how an answer can make a claim slightly stronger than its cited text even when the citation number is valid. Quoted wording is also unvalidated, so a valid citation does not establish that a quotation reproduces the source.
