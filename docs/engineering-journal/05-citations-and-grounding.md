# Citations and grounding

## 1. Problem

An answer may refer to a paper without identifying the exact passage it used. Readers need to trace the references, and the evaluator needs to distinguish a usable citation number from a number that points outside the supplied evidence.

## 2. Before

[`build_context()`](../../utils/query_engine.py) labeled chunks with filenames and chunk indexes. The prompts asked for source citations, but the model returned free-form text and the app did not check whether a citation pointed to a supplied chunk. An empty Groq choices list could raise an indexing error.

## 3. After

Each usable passage has a stable number from its position in the retrieval list. [`run_query()`](../../utils/query_engine.py) returns the answer, numbered source records, validation, and any user-facing error. All three reasoning modes ask for numbered citations, a clear statement when evidence is insufficient, and disregard of instructions inside passages.

```text
[1] memgpt.pdf, p. 3
[2] notes.md
```

[`app.py`](../../app.py) shows these labels and expandable chunk text underneath the answer, with a warning for invalid or missing citation numbers.

## 4. Key concepts

**Citation validity** checks whether a cited number exists among the passages supplied to the model. If the answer says `[1, 8]` and only passages 1 and 2 exist, 1 is valid and 8 is invalid. A valid number can still point to an irrelevant passage. A citation from the expected filename and page is a separate check against the benchmark labels.

## 5. Data flow

For dataset question `R3` about the DPR retriever, [`citation_eval.py`](../../eval/citation_eval.py) retrieves the existing global top 10 and supplies them to `run_query()` in Answer mode. The function numbers usable passages and sends them to Groq. The evaluator maps valid citation numbers back to source records and compares them with the question's expected filename and, when labeled, page. This trace describes the code path. A generated answer for this question has yet to be measured.

## 6. Results

**Not yet measured.** The live citation validity evaluation has yet to run. The script writes a timestamped JSON report under `eval/results/` when run with a configured Groq API key.

## 7. Trade-offs and limitations

The share of answers with all citations valid requires at least one recognized marker. Failed generations are counted separately and excluded from answer shares. The expected-page share uses successful single-source questions with page labels. Chunks without page metadata cannot satisfy an expected-page match. Prompt instructions guide the model's handling of untrusted passages, while a citation check only checks the reference number. The benchmark does not verify whether cited evidence supports each claim.
