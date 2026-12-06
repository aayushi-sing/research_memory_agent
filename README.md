# Research Memory Agent

Researchers can struggle to check which paper supports a claim in a synthesized answer.

Upload papers, ask questions, and get cited answers across documents.

The prompts ask for a citation after each evidence-based claim. Match the citation number to an expandable source to see its text, filename, and PDF page when available.

This repository contains the Streamlit app, retrieval and citation evaluators, and tests for ingestion, retrieval routing, and citation handling.

On a 25-question, three-paper evaluation, oracle-selected document retrieval achieved 100% multi-source citation coverage (10/10), compared with 50% (5/10) for global retrieval. This is an oracle-assisted result, not autonomous retrieval performance.

## How it works

```text
PDF upload → page-aware text extraction → chunks within each page
           → ONNX embeddings → local ChromaDB
Question   → global or filename-filtered retrieval → numbered passages
           → Groq answer → citation validation → expandable sources
```

Answer searches the whole collection. Connect and Contradict search the chosen filenames with per-document quotas when enough files are selected. Otherwise they warn and fall back to global search. TXT and Markdown use the text splitter without page attribution. The citation validator checks whether a reference such as `[n]` points to a retrieved chunk. [Retrieval router](utils/retrieval_router.py) · [Query engine](utils/query_engine.py)

## Evaluation

One person wrote and labeled **25 questions over three papers**: **15 single-source, seven multi-source, and three trap questions**. The traps also require multiple sources. The tables report results on this benchmark. General RAG accuracy is **not recorded**. [Question counts](eval/results/20261206T082253.252227Z_citation-validity.json) · [Corpus count](eval/results/20261206T054304.862514Z_baseline-v2-pages.json)

### Filename and page retrieval

Both scoring runs on the page-aware store saved identical retrieved rows. Filename Hit@k checks for the expected file within the cutoff. Page Hit@k also requires an expected page on that file. MRR averages the inverse rank of the first match, with misses contributing zero.

| Metric | [Original labels](eval/results/20261206T054304.862514Z_baseline-v2-pages.json) | [Reviewed labels](eval/results/20261206T063644.550477Z_pages-reviewed-labels.json) |
|---|---:|---:|
| Filename Hit@1 / @3 / @5 / @10 | 86.7% / 93.3% / 100% / 100% | 86.7% / 93.3% / 100% / 100% |
| Filename MRR | 0.9167 | 0.9167 |
| Page Hit@1 / @3 / @5 / @10 | 40.0% / 80.0% / 86.7% / 86.7% | 60.0% / 86.7% / 93.3% / 93.3% |
| Page MRR | 0.5944 | 0.7389 |

The author inspected retrieval results and expanded labels only for misses. The higher page scores reflect those label changes. Retrieval rankings stayed the same. [Annotation review](docs/engineering-journal/04-page-level-evaluation.md)

### Multi-source retrieval coverage

Mean coverage averages the fraction of expected filenames retrieved per question. Full coverage requires every expected filename. **Oracle-selected** means the evaluator supplies the correct documents, simulating a user choosing them.

| Strategy | Mean coverage | Full coverage | Report |
|---|---:|---:|---|
| Global top 10 | 76.7% | 50.0% | [Baseline](eval/results/20261205T163547.629058Z_baseline.json) |
| Grouped, pool 100, up to 4 documents and 3 chunks per document | 100% | 100% | [Grouped](eval/results/20261205T163621.639364Z_grouped.json) |
| Grouped, pool 100, up to 2 documents and 4 chunks per document | 91.7% | 80.0% | [Grouped with tighter cap](eval/results/20261205T170634.345757Z_grouped_2docs.json) |
| Oracle-selected documents, up to 4 chunks per file | 100% | 100% | [Selected retrieval](eval/results/20261205T172048.157837Z_selected-verified.json) |

The global top-100 probe found **all 36 expected question–source pairs**. For the five questions with a top-10 source miss, the missing sources first appeared at ranks **38 (X1), 43 (X2), 27 (X6), 60 (X7), and 13 (T1)**. With all expected sources in the pool and room for every indexed paper, full grouped coverage on this corpus follows from the selection rule. [Depth probe](eval/results/20261205T164312.903076Z_depth.json) · [Grouped analysis](docs/engineering-journal/02-retrieval-diagnostics-and-grouped-retrieval.md)

### Citation validity

Both runs used the Answer prompt. Oracle selection filtered retrieval for multi-source questions and traps. Single-source questions used global retrieval in both runs.

| Metric | [Global](eval/results/20261206T082253.252227Z_citation-validity.json) | [Oracle-selected](eval/results/20261206T083058.869684Z_citation-validity.json) |
|---|---:|---:|
| Answered / attempted | 25/25 | 25/25 |
| All citation numbers valid | 100% | 100% |
| Answers without citations | 0% | 0% |
| Cited at least one expected source | 100% | 100% |
| Cited an expected source and page | 14/15 (93.3%) | 14/15 (93.3%) |
| Cited every expected source on multi-source questions, including traps | 5/10 (50%) | 10/10 (100%) |

## Findings

- **One paper dominated comparison results.** MemGPT occupied all 10 slots on X1, X2, X6, and T1. MemGPT chunk indexes 26 and 75 each recurred in all five comparison misses. These are examples of recurring or *hub* chunks in this dataset. [Baseline diagnostic](eval/results/20261205T155208.900225Z_baseline-diagnostic.json)
- **Page and cross-paper ranking misses.** R4 expected RAG page 4, which was absent from the top 10. The first four results came from pages 8, 7, 8, and 6. For L3, MemGPT occupied ranks 1–3 before the first expected Lost in the Middle chunk at rank 4. For R3, a MemGPT chunk ranked first and the first expected RAG chunk ranked second. [Reviewed page report](eval/results/20261206T063644.550477Z_pages-reviewed-labels.json)
- **Grouped selection can exclude a relevant paper.** On Q18 (X3), the two-document cap admitted RAG and MemGPT. In the global baseline, MemGPT first appeared at rank 4 and Lost in the Middle at rank 10. The depth probe found 38 chunks from Lost in the Middle, but the grouped rule admits documents by first appearance. [Two-document run](eval/results/20261205T170634.345757Z_grouped_2docs.json) · [Global baseline](eval/results/20261205T163547.629058Z_baseline.json) · [Depth probe](eval/results/20261205T164312.903076Z_depth.json)

## Limitations

- The benchmark has 25 questions, three papers, and one annotator. Page labels were revised after the author inspected misses. Oracle selection measures citation coverage with the correct documents supplied.
- Valid citation numbers can accompany claims stronger than the cited text. In the author's manual checks, a citation about reader performance saturating before retriever recall was used to claim diminishing returns from adding distractors. Another answer shortened a phrase to “analogous to RAM” inside quotation marks. The validator does not check claim support or validate quoted wording. [Manual observations](docs/engineering-journal/06-document-selection-for-comparison-modes.md)
- Per-document quotas can admit low-relevance passages, including figure labels and references. The concept panel uses exact matching after normalization and can miss related concepts phrased differently. [Concept matching](utils/reasoning.py) · [Manual observations](docs/engineering-journal/06-document-selection-for-comparison-modes.md)
- Latency comes from noisy local runs. Production latency is **not recorded**. Streamlit Community Cloud does not guarantee persistence of local files, including uploads and Chroma data. [Streamlit storage documentation](https://docs.streamlit.io/develop/concepts/connections/connecting-to-data)

## Run it

From PowerShell, clone the repository and install the application and test dependencies.

```powershell
git clone https://github.com/aayushi-sing/research_memory_agent.git
cd research_memory_agent
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
```

On macOS or Linux, activate with `source venv/bin/activate`. [`requirements.txt`](requirements.txt) installs the spaCy `en_core_web_sm` wheel used by the concept panel. If the model is missing, run `python -m spacy download en_core_web_sm`.

For the app, set `GROQ_API_KEY` in the environment or in a local `.env` file. Streamlit secrets override it when present. `DATA_DIR` defaults to the current directory. Set it to a writable directory to place uploads, Chroma data, the registry, and timeline there.

```powershell
streamlit run app.py
python -m pytest
```

### Reindex and evaluate

Place the benchmark PDFs under `test-store-baseline/uploads` using the filenames listed in [the questions file](eval/questions.json). Supply a different source folder if the PDFs are stored elsewhere. Reindexing refuses an output directory that already contains `chroma_db`. Both retrieval commands below use the newly indexed store and require no Groq key.

```powershell
& .\venv\Scripts\python.exe .\scripts\reindex.py .\test-store-baseline\uploads --data-dir ./test-store-v2
& .\venv\Scripts\python.exe -X utf8 .\eval\run_eval.py --data-dir ./test-store-v2 --questions .\eval\questions_v1.json --strategy global --label baseline-v2-pages
& .\venv\Scripts\python.exe -X utf8 .\eval\run_eval.py --data-dir ./test-store-v2 --questions .\eval\questions.json --strategy global --label pages-reviewed-labels
```

Export `GROQ_API_KEY` into the shell for the citation evaluator. The CLI does not load `.env`. These commands use the settings recorded in the saved citation reports and send retrieved passages to Groq.

```powershell
& .\venv\Scripts\python.exe -X utf8 .\eval\citation_eval.py --data-dir ./test-store-v2 --questions .\eval\questions.json --strategy global --sleep 3
& .\venv\Scripts\python.exe -X utf8 .\eval\citation_eval.py --data-dir ./test-store-v2 --questions .\eval\questions.json --strategy selected --sleep 3
```

Both evaluators write JSON under `eval/results/`. The [retrieval diagnostics journal](docs/engineering-journal/02-retrieval-diagnostics-and-grouped-retrieval.md) records the grouped and depth-probe commands.

## Project layout

| Path | Role |
|---|---|
| [`app.py`](app.py) | Streamlit upload, query, and source display |
| [`utils/`](utils/) | Extraction, chunking, embeddings, storage, retrieval routing, and generation |
| [`scripts/reindex.py`](scripts/reindex.py) | Build a fresh page-aware store |
| [`eval/`](eval/) | Question sets, evaluators, and saved reports |
| [`tests/`](tests/) | Unit tests |
| [`docs/engineering-journal/`](docs/engineering-journal/) | Design history, measurements, and manual observations |

## Source reports

| Report in `eval/results/` | Figures sourced from it |
|---|---|
| [`20261206T054304.862514Z_baseline-v2-pages.json`](eval/results/20261206T054304.862514Z_baseline-v2-pages.json) | Corpus count and original-label filename and page scores |
| [`20261206T063644.550477Z_pages-reviewed-labels.json`](eval/results/20261206T063644.550477Z_pages-reviewed-labels.json) | Reviewed-label scores and the R4, L3, and R3 ranks and pages |
| [`20261205T163547.629058Z_baseline.json`](eval/results/20261205T163547.629058Z_baseline.json) | Global retrieval depth and coverage, and X3's first MemGPT and Lost in the Middle ranks |
| [`20261205T163621.639364Z_grouped.json`](eval/results/20261205T163621.639364Z_grouped.json) | Grouped pool, caps, and coverage |
| [`20261205T170634.345757Z_grouped_2docs.json`](eval/results/20261205T170634.345757Z_grouped_2docs.json) | Tighter grouped caps, coverage, and X3 selection |
| [`20261205T164312.903076Z_depth.json`](eval/results/20261205T164312.903076Z_depth.json) | Probe depth, expected pairs found, missing-source ranks, and X3's Lost in the Middle chunk count |
| [`20261205T172048.157837Z_selected-verified.json`](eval/results/20261205T172048.157837Z_selected-verified.json) | Oracle-selected retrieval quota and coverage |
| [`20261205T155208.900225Z_baseline-diagnostic.json`](eval/results/20261205T155208.900225Z_baseline-diagnostic.json) | MemGPT result counts, recurring chunk indexes, and number of misses |
| [`20261206T082253.252227Z_citation-validity.json`](eval/results/20261206T082253.252227Z_citation-validity.json) | Dataset split, global citation metrics, and pacing |
| [`20261206T083058.869684Z_citation-validity.json`](eval/results/20261206T083058.869684Z_citation-validity.json) | Oracle-selected citation metrics and pacing |

[MIT License](LICENSE)
