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

**Not yet measured.** The live citation evaluation with `--strategy selected` has yet to run. The report records each answer and its valid and invalid citation numbers. The console also lists the expected and cited filenames and whether all expected sources were cited for each comparison or trap question.

## 7. Trade-offs and limitations

Selected-document retrieval can give each chosen paper room in the context, but the user must know which papers are relevant. A chosen file can still yield passages that do not support the answer. The six-document UI cap keeps the default requests within 12 chunks. The router's two-chunk minimum can exceed a smaller custom budget. Citation validity and source coverage do not establish claim-level support.
