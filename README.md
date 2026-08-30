# 🧠 Persistent Research Memory Agent

**An agentic research tool that builds long-term semantic memory across papers, articles, and notes — remembering what it's read and connecting ideas across sources over time.**

Built to explore persistent memory architecture, cross-document reasoning, and retrieval design for AI research tools that go beyond a single chat session.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red)
![ChromaDB](https://img.shields.io/badge/ChromaDB-persistent-orange)
![Status](https://img.shields.io/badge/status-active-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)


---

## Table of Contents

- [What it does](#what-it-does)
- [Key features](#-key-features)
- [Demo](#demo)
- [Architecture](#architecture)
- [Why this project](#why-this-project)
- [Tech stack](#tech-stack)
- [Getting started](#getting-started)
- [Example queries](#-example-queries)
- [Recommended demo papers](#-recommended-demo-papers)
- [Engineering decisions & known limitations](#engineering-decisions--known-limitations)
- [Project structure](#project-structure)
- [Roadmap](#roadmap)
- [License](#license)

---

## What it does

Upload research papers, articles, or notes, and the agent doesn't just answer questions about the current batch — it **remembers everything across sessions** and reasons across all of it:

1. **Ingest** — parse and chunk uploaded PDFs, embed them, and store them persistently
2. **Retrieve** — pull the most relevant chunks across *every* document ever uploaded, not just the current session
3. **Reason** — synthesize an answer grounded in that retrieved context via Groq/LLaMA
4. **Connect** — surface recurring concepts and relationships across papers via a knowledge graph
5. **Contradict** — flag where two sources actually disagree, not just where they differ in topic
6. **Track** — log every ingestion and query on a timeline, so the memory's growth is inspectable, not a black box

Unlike a single-session PDF chatbot, this is meant to behave like a research assistant that gets more useful the longer you use it.

---

## ✨ Key Features

- 🧠 **Persistent semantic memory** — a vector store (ChromaDB) that survives across sessions, not scoped to one conversation
- 🔗 **Cross-document reasoning** — retrieval spans everything ingested, so answers can draw on papers uploaded days apart
- ⚠️ **Graded contradiction detection** — a dedicated reasoning mode that classifies relationships between sources as Agreement, Different Approach, Tension, or Contradiction, rather than a binary yes/no flag
- 🕸️ **Interactive knowledge graph** — NetworkX + PyVis visualization of concepts and how they connect across documents
- 🕒 **Timeline-based memory tracking** — every upload and query is logged, so what the agent "knows" and when it learned it is transparent
- ⚡ **Lightweight embedding pipeline** — ONNX Runtime instead of PyTorch, deliberately chosen to keep the memory footprint small enough for free-tier hosting
- 🎯 **Three research modes** — Answer Questions, Connect Ideas, Contradiction Analysis

---

## Demo

🔗 **[Try it live](https://research-memory-agent.streamlit.app/)**


### 🧠 Application Overview

<p align="center">
  <img src="assets/screenshots/1.png" width="100%" alt="Research Memory Agent application overview">
</p>

Upload research papers, articles, or notes and ingest them into persistent semantic memory for cross-document retrieval and reasoning.

---

### 🔍 Query Memory & Memory Synthesis

<table>
<tr>
<td align="center" width="50%">

**Query Across Research Memory**

<img src="assets/screenshots/3.png" width="100%" alt="Query research memory">

</td>
<td align="center" width="50%">

**Cross-Document Memory Synthesis**

<img src="assets/screenshots/4.png" width="100%" alt="Cross-document memory synthesis">

</td>
</tr>
</table>

Ask questions across all stored research and generate synthesized answers grounded in retrieved chunks from multiple documents.

---

### 🕸️ Knowledge Graph

<p align="center">
  <img src="assets/screenshots/5.png" width="90%" alt="Research knowledge graph">
</p>

Extracted concepts are connected across documents to reveal relationships and recurring ideas in the research memory.

---

### 🕒 Memory Timeline

<p align="center">
  <img src="assets/screenshots/7.png" width="90%" alt="Research memory timeline">
</p>

Uploads, queries, connections, and contradiction analyses are recorded chronologically, making the growth of the agent's memory inspectable.

---

## Architecture

```
Upload (PDF)
      │
      ▼
Text extraction (PyMuPDF)
      │
      ▼
Chunking (LangChain text splitters)
      │
      ▼
Embedding (ONNX MiniLM-L6-v2, via ChromaDB)
      │
      ▼
Persistent vector store (ChromaDB)  ──────►  Registry + Timeline (JSON)
      │
      ▼
Query → retrieval across ALL stored documents → Groq/(gpt-oss-120b) reasoning
      │
      ▼
Answer + Knowledge Graph (spaCy concept extraction → NetworkX/PyVis) + Contradiction flags
```

Every uploaded document is parsed, split into overlapping chunks, embedded, and stored persistently — retrieval at query time isn't scoped to "this session," it pulls from everything the agent has ever ingested. A lightweight spaCy NLP pass extracts key entities and noun phrases per chunk to power the knowledge graph and cross-document concept-overlap detection.

---

## Why this project

This isn't a PDF-chat wrapper around a single prompt — it's an exercise in the parts of "memory" that are easy to fake and hard to actually build:

- **Persistence as an architectural constraint, not a buzzword.** The vector store, registry, and timeline are all designed around a configurable `DATA_DIR`, so the same code runs against local disk in development and a mounted persistent volume in production — the persistence claim is backed by a real config path, not just marketing copy.
- **Memory footprint as a design decision.** The embedding pipeline deliberately uses ChromaDB's built-in ONNX Runtime embedding function instead of `sentence-transformers`/PyTorch — cutting hundreds of MB of RAM usage so the app can actually run on memory-constrained free-tier hosting, not just in a well-resourced dev environment.
- **Reasoning beyond retrieval.** Contradiction detection and concept-connection are explicit modes, not just "chat with your PDF" — the goal is synthesis across sources, not lookup within one.
- **Honest tradeoffs.** Free-tier hosting means storage is ephemeral unless a persistent disk or hosted vector store is attached — this is documented below rather than glossed over.

---

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| UI | [Streamlit](https://streamlit.io/) | Fast iteration on a research-tool interface |
| Vector store | [ChromaDB](https://www.trychroma.com/) (persistent client) | Simple, file-backed persistent vector storage |
| Embeddings | ONNX MiniLM-L6-v2 (via ChromaDB) | Same model quality as `sentence-transformers`, without the PyTorch memory overhead |
| LLM inference | [Groq](https://groq.com/) (openai/gpt-oss-120b) | Fast, free-tier inference for reasoning over retrieved context |
| PDF parsing | [PyMuPDF](https://pymupdf.readthedocs.io/) | Reliable text extraction |
| Chunking | LangChain text splitters | Recursive character-based chunking with overlap |
| NLP / concept extraction | [spaCy](https://spacy.io/) (`en_core_web_sm`) | Entity and noun-phrase extraction for the knowledge graph |
| Knowledge graph | NetworkX + PyVis | Interactive graph rendering |

---

## Getting started

```bash
git clone https://github.com/aayushi-sing/research_memory_agent.git
cd research_memory_agent
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Create a `.env` file in the project root:
```
GROQ_API_KEY=your_groq_api_key_here
```

Run the app:
```bash
streamlit run app.py
```

---

## 💡 Example Queries

**Answer**
- What is the main contribution of these papers?
- What are the key limitations discussed across the papers?

**Connect Ideas**
- What recurring themes appear across all uploaded papers?
- How are retrieval systems connected to long-term memory architectures?

**Contradict**
- Which papers disagree about handling long-term memory?
- What contradictions exist between retrieval-based memory and long-context approaches?

---

## 🚀 Recommended Demo Papers

Upload a few of these together to see cross-document reasoning in action:

- *MemGPT*
- *Retrieval-Augmented Generation (RAG)*
- *Lost in the Middle*

---

## Engineering decisions & known limitations

Documented deliberately rather than hidden:

- **Storage persistence depends on the hosting environment.** The app reads a configurable `DATA_DIR` (in `utils/memory_store.py` and `utils/timeline.py`), defaulting to local disk for development. On most free-tier hosts (Streamlit Community Cloud, Render free tier), storage resets on restart/inactivity unless a persistent volume or hosted vector store is attached — this is an intentional tradeoff for a zero-cost demo deployment, with the config already in place to point at real persistent storage if deployed on infrastructure that supports it.
- **Memory-constrained embedding choice.** Early iterations used `sentence-transformers`, which pulls in PyTorch and pushed memory usage well past free-tier limits (512MB on Render), causing OOM crashes under real use. Switching to ChromaDB's ONNX-based embedding function removed that dependency entirely with no change to embedding quality, since it's the same underlying model.
- **Single-process, not distributed.** ChromaDB runs embedded in-process via `PersistentClient`, which is simple and dependency-free but not designed for concurrent multi-instance deployments — fine for a single-user research tool, a real constraint if this needed to scale to many simultaneous users.
- **spaCy's `en_core_web_sm` is small by design.** It trades some entity-recognition accuracy for a much smaller footprint than larger spaCy models — a deliberate choice given the memory constraints above.
- **Person-name filtering is heuristic, not perfect.** Concept extraction explicitly excludes `PERSON` entities so author names don't appear in the knowledge graph. Because `en_core_web_sm` occasionally mislabels surnames as `ORG` (especially near citations like "Vaswani et al."), a small number of names can still slip through despite the filter. This is a known accuracy tradeoff of using a small spaCy model rather than a bug in the filtering logic itself.
- **"Key Concepts Detected" reflects only the current query's retrieved chunks, not the full memory.** Shared-concept matching runs on the ~10 chunks retrieved for a given query, so it can report no cross-document concepts even when the LLM's synthesized answer draws a real connection across sources elsewhere in memory. The two signals are complementary, not contradictory — the panel is a narrower, more literal check than the LLM's reasoning.
- **Contradiction/Connect retrieval is relevance-ranked, not per-document guaranteed.** Retrieval selects the top-k most relevant chunks across all memory, which means a query touching three uploaded documents can end up analyzing only two of them if the third's chunks don't rank highly enough. This is most noticeable in Contradict/Connect mode, where the intent is usually to compare *all* uploaded sources.

---

## Project structure

```
research_memory_agent/
├── app.py                   # Streamlit UI and orchestration
├── requirements.txt
├── Dockerfile                # Container build (for Docker-based hosts)
├── utils/
│   ├── pdf_loader.py         # PDF text extraction (PyMuPDF)
│   ├── chunker.py            # Text chunking with metadata
│   ├── embeddings.py         # ONNX embedding function
│   ├── memory_store.py       # ChromaDB persistent client + registry
│   ├── query_engine.py       # Retrieval + Groq/LLaMA reasoning
│   ├── reasoning.py          # spaCy-based concept/entity extraction
│   ├── graph_builder.py      # NetworkX/PyVis knowledge graph rendering
│   └── timeline.py           # Ingestion/query event log
└── assets/                   # Screenshots / demo GIF for this README
```

---

## Roadmap

- [ ] Swap local ChromaDB for a hosted vector store (e.g. Chroma Cloud) for true cross-deploy persistence on any host
- [ ] Move registry/timeline metadata to a hosted database instead of local JSON
- [ ] Category- or source-aware contradiction scoring (confidence levels, not just flags)
- [ ] Batch upload optimizations for larger document sets
- [ ] Add automated eval harness for retrieval quality and contradiction-detection accuracy
- [ ] Guarantee minimum per-document representation in retrieval for Connect/Contradict modes, so multi-document queries can't silently drop a source
- [ ] Improve cross-document concept matching beyond exact normalized-string matching (fuzzy/semantic similarity), so "Key Concepts Detected" better reflects the connections the LLM already finds

---

## License

This project is licensed under the [MIT License](LICENSE).

---

