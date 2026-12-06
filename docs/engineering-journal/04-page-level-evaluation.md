# Page-level evaluation

## 1. Problem

A filename hit can count a chunk from the right paper even when it ranks a page that does not answer the question. The page-level benchmark tests whether retrieval surfaced an annotated evidence page from that paper.

## 2. Before

The filename metrics scored the first chunk with the expected source. The original page annotations added a second criterion and are preserved in [`eval/questions_v1.json`](../../eval/questions_v1.json). The original-label report is the reference for the labels before review.

## 3. After

> **Evaluation disclosure.** The author reviewed the page labels after inspecting retrieval results and expanded labels only for misses. A higher reviewed-label score can therefore come from changing which pages count as correct. In these two reports, the saved retrieved rows are identical for every question. The increase measures the effect of relabeling.

The [reviewed question file](../../eval/questions.json) contains three expansions. The labeling rule is that a page counts only if it contains a passage that answers the main ask of the question. Pages that merely illustrate or discuss the topic do not count. The rationales below come from the author's manual review of the original PDFs.

| Question | Original → reviewed pages | Rationale |
|---|---|---|
| R1 | `[1]` → `[1, 2]` | The author's review found that page 2 contains an answer-bearing passage. |
| L1 | `[1, 2]` → `[1, 2, 7]` | The author's review found relevant evidence about the positional effect on page 7. |
| L5 | `[10]` → `[3, 10]` | The author's review found the result about increasing retrieved documents from 20 to 50 on page 3. |
| R4 | `[4]` unchanged | The author's review found that page 4 answers the training-components question and that pages 6–8 do not. |
| L2 | `[3]` unchanged | The author's review found that page 5 illustrates positional effects but does not answer the complete experimental-method question. |

Git history confirms that `a5bf0d4` added `eval/results/20261206T063111.012581Z_baseline-v2-pages-relabeled.json`. Despite the commit subject and report name, the report still contains the original page lists and records page Hit@1 of **40.0%** and page MRR of **0.5944**. Git records the old path being replaced by the corrected `20261206T063644.550477Z_pages-reviewed-labels.json` in `bcf77f6` as a rename with content changes. That commit also updates `eval/questions.json`. The corrected report embeds the reviewed page lists.

## 4. Key concepts

Page Hit@k checks whether any result through rank k matches both the expected filename and an accepted physical PDF page. Page MRR averages the reciprocal of the first such rank, using zero when no result qualifies. For example, a chunk from the correct file on the wrong page can give a filename hit at rank 1 while the first page hit at rank 3 contributes one third to page MRR. These metrics use page labels as a proxy for evidence. They do not judge whether the exact chunk answers the question.

## 5. Data flow

R1 asks which components provide parametric and non-parametric memory in RAG. [`load_questions()`](../../eval/run_eval.py) reads its expected filename and page list. `evaluate()` reads the ranked filename and page metadata from retrieval. In both reports, the rank-1 chunk is from `rag.pdf` page 2. Under the original label `[1]`, no returned chunk qualifies as a page hit. Under `[1, 2]`, the same rank-1 chunk qualifies. The filename hit stays at rank 1. [Original report](../../eval/results/20261206T054304.862514Z_baseline-v2-pages.json) · [Reviewed report](../../eval/results/20261206T063644.550477Z_pages-reviewed-labels.json)

## 6. Results

Values below are rounded from the named JSON reports. Timings are in milliseconds and describe the two individual runs.

| Metric | [Original labels](../../eval/results/20261206T054304.862514Z_baseline-v2-pages.json) | [Reviewed labels](../../eval/results/20261206T063644.550477Z_pages-reviewed-labels.json) |
|---|---:|---:|
| Single-source questions | 15 | 15 |
| Page-scored questions | 15 | 15 |
| Multi-source questions | 10 | 10 |
| Filename Hit@1 | 86.7% | 86.7% |
| Filename Hit@3 | 93.3% | 93.3% |
| Filename Hit@5 | 100% | 100% |
| Filename Hit@10 | 100% | 100% |
| Filename MRR | 0.9167 | 0.9167 |
| Page Hit@1 | 40.0% | 60.0% |
| Page Hit@3 | 80.0% | 86.7% |
| Page Hit@5 | 86.7% | 93.3% |
| Page Hit@10 | 86.7% | 93.3% |
| Page MRR | 0.5944 | 0.7389 |
| Multi-source mean coverage | 76.7% | 76.7% |
| Multi-source full coverage rate | 50.0% | 50.0% |
| Multi-source mean unexpected-source share | 11.0% | 11.0% |
| Mean chunks returned, single-source | 10 | 10 |
| Mean chunks returned, multi-source | 10 | 10 |
| Retrieval mean latency | 123.500776 | 61.626352 |
| Retrieval median latency | 115.847700 | 57.355600 |
| Retrieval p95 latency | 170.833400 | 94.703000 |

Filename and multi-source metrics are identical because the retrieved rows are identical and only page labels changed. The timing difference is a run-to-run observation.

- **R4** is a retrieval-ranking failure under both label sets. The author's review identified page 4 as the answer page. The first five hits came from pages 8, 7, 8, 6, and 8 of `rag.pdf`, and page 4 was absent from the top 10.
- **L3** ranks three chunks from `memgpt.pdf` page 7 before the first relevant labeled chunk from `lost in memory.pdf` page 6 at rank 4 in both reports.
- **R3** ranks a chunk from `memgpt.pdf` page 6 ahead of the first relevant labeled chunk from `rag.pdf` page 3 at rank 2 in both reports.

## 7. Trade-offs and limitations

- Only 15 single-source questions have page annotations, and the corpus contains three research papers.
- One person created and reviewed the annotations. The review followed inspection of misses, so the reviewed scores should remain separate from the original-label scores.
- A retrieved page can contain the answer elsewhere on that page. Page-level metrics cannot establish passage relevance or answer correctness and should not be presented as general RAG accuracy.
