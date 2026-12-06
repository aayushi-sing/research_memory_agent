# Page-aware ingestion

## 1. Problem

Filename-level retrieval identifies an uploaded PDF, but it cannot tell a reader which page contains an excerpt. It also gives the same credit to a chunk on the wrong page as it gives to one on a labeled evidence page.

## 2. Before

At `8e63dbb`, [`extract_text()`](../../utils/pdf_loader.py) joined the extracted page strings with newlines. The upload handler passed that single string to [`chunk_with_metadata()`](../../utils/chunker.py), which called `chunk_text()` once for the entire document. A page join was ordinary whitespace to the recursive splitter, which can merge neighboring text segments that fit within the chunk size. The old code therefore allowed a chunk to cross a page boundary. It did not enforce one-page chunks, and the code alone does not show whether any indexed chunk in these particular PDFs crossed a boundary. Chroma stored the filename, document ID, chunk index, and upload time.

## 3. After

[`extract_pages()`](../../utils/pdf_loader.py) returns pairs of one-based PDF page numbers and extracted text. `extract_text()` still returns the same joined string. [`chunk_file_with_metadata()`](../../utils/chunker.py) supplies the full text to the registry and uses `chunk_pages_with_metadata()` for PDF indexing. Each page uses the existing 600-character size and 120-character overlap settings. The chunk index continues across pages, and TXT and MD use the existing text splitter with `page=None`.

The Git diff `git diff 8e63dbb HEAD -- utils/pdf_loader.py utils/chunker.py` shows two changes to PDF ingestion: recording the physical page number and moving the splitter call inside the page loop. The separator list and size settings stayed the same. Because the splitter now starts over on every page, the change can move chunk boundaries even when the number of chunks stays the same.

```python
for page, text in pages:
    for chunk in chunk_with_metadata(text, filename, doc_id):
        chunks.append({**chunk, "page": page, "chunk_index": len(chunks)})
```

[`add_document()`](../../utils/memory_store.py) stores the page in Chroma metadata. Chroma does not accept a null metadata value, so unpaginated text is stored as `-1`. Retrieval converts that sentinel and missing legacy keys to `None`. Chunk IDs still use `<doc_id>_c<chunk_index>`. The order and scores still come from the existing retrieval strategies.

[`app.py`](../../app.py) uses the file-level helper during upload and shows a page beside the source in the retrieved excerpt when available. [`scripts/reindex.py`](../../scripts/reindex.py) uses the same helper to build a new store from a folder and refuses an existing `chroma_db`.

## 4. Key concepts

**Page provenance** records where a chunk came from in the PDF. Here page 3 means the third physical page, which can differ from the number printed on the page. A blank page emits no chunks, so later page numbers still point to the original PDF positions.

**Page-level evaluation** requires the expected filename and an expected page in the same result. If a question allows pages 3 or 4 of a PDF, and the first matching result is at rank 2, it misses Hit@1, hits Hit@3, and contributes 0.5 to page MRR. A chunk from another paper on page 3 does not qualify. Filename-level metrics are computed separately.

## 5. Data flow

For a new upload of `rag.pdf`, `extract_pages()` supplies the page and text to the chunker. The chunker splits each page, assigns a document-wide chunk index, and passes the page number into the stored metadata. A query such as dataset question `R3` retrieves chunks through the same Chroma search. The existing benchmark scores `R3` against the filename. A single-source question can additionally supply a list of one-based `expected_pages`. [`evaluate()`](../../eval/run_eval.py) then scores the first filename-and-page match if any retrieved chunk has a page. No page-ranking metric is emitted when those inputs are absent.

## 6. Results

The reported per-file counts were the same before and after reindexing.

| File | Before | After |
|---|---:|---:|
| `lost in memory.pdf` | 140 | 140 |
| `memgpt.pdf` | 119 | 119 |
| `rag.pdf` | 133 | 133 |

The saved reports independently confirm 392 total chunks in each store. They do not record per-file counts, so the table uses the counts supplied by the author. Page-level benchmark results are recorded in [entry 04](04-page-level-evaluation.md). [Before report](../../eval/results/20261205T163547.629058Z_baseline.json) · [After report](../../eval/results/20261206T054304.862514Z_baseline-v2-pages.json)

## 7. Trade-offs and limitations

Page boundaries prevent cross-page provenance ambiguity and can separate a sentence at a page break. Short page fragments still follow the existing minimum chunk-length rule. This change adds no OCR. Existing records return a null page where metadata is absent.

Equal counts do not establish equal chunk boundaries. To settle whether the indexed text changed for these three PDFs, compare the full ordered chunk texts from `test-store` and `test-store-v2` by filename and chunk index. To identify any old chunks that crossed pages, align their text against the original extracted page strings. Neither comparison was performed for this journal update.
