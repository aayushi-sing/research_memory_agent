# 🧠 Persistent Research Memory Agent

An agentic AI system that builds long-term semantic memory across research papers, articles, and notes — remembering what it's read and connecting ideas across sources over time.

Unlike traditional PDF-chat or single-session RAG apps, this project focuses on:

- **Persistent memory** — knowledge accumulates across sessions, not just within one conversation
- **Cross-document reasoning** — connects ideas and themes across everything you've uploaded
- **Contradiction detection** — flags where papers disagree with each other
- **Concept relationship mapping** — visualizes how ideas across documents relate
- **Evolving research intelligence** — the more you feed it, the more it can synthesize

> 🔗 **Live demo:** https://research-memory-agent.streamlit.app/

---

## ✨ Features

- Persistent semantic memory using a vector database (ChromaDB)
- Cross-document reasoning and synthesis powered by Groq/LLaMA
- Contradiction detection between research papers
- Interactive knowledge graph visualization (NetworkX + PyVis)
- Timeline-based memory tracking of what was ingested and when
- Multiple research modes:
  - **Answer Questions** — direct Q&A grounded in your uploaded documents
  - **Connect Ideas** — surface recurring themes and relationships across papers
  - **Contradiction Analysis** — find where sources disagree

---

## 🏗️ How it works

```
Upload (PDF/TXT/MD)
      │
      ▼
Text extraction (PyMuPDF)
      │
      ▼
Chunking (LangChain text splitter)
      │
      ▼
Embedding (ONNX MiniLM-L6-v2, via ChromaDB)
      │
      ▼
Persistent vector store (ChromaDB)  ──────►  Registry + Timeline (JSON)
      │
      ▼
Query → retrieval → Groq/LLaMA reasoning
      │
      ▼
Answer + Knowledge Graph + Contradiction flags
```

Each uploaded document is parsed, split into overlapping chunks, embedded, and stored persistently. Queries retrieve the most relevant chunks across *all* stored documents — not just the current session — so the agent can reason across papers uploaded days or weeks apart. A lightweight spaCy NLP pass extracts key concepts and entities to power the knowledge graph and cross-document connection features.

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

Try uploading a few of these together to see cross-document reasoning in action:

- *MemGPT*
- *Retrieval-Augmented Generation (RAG)*
- *Lost in the Middle*

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| Vector store | ChromaDB (persistent, ONNX embeddings) |
| LLM inference | Groq (LLaMA) |
| Text processing | PyMuPDF, LangChain text splitters |
| NLP / concept extraction | spaCy |
| Knowledge graph | NetworkX + PyVis |

---

## ⚙️ Running Locally

**1. Clone the repo**
```bash
git clone https://github.com/aayushi-sing/research_memory_agent.git
cd research_memory_agent
```

**2. Create a virtual environment and install dependencies**
```bash
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # macOS/Linux

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

**3. Add your API key**

Create a `.env` file in the project root:
```
GROQ_API_KEY=your_groq_api_key_here
```

**4. Run the app**
```bash
streamlit run app.py
```

---

## 📌 Notes on Deployment

This project is designed around persistent memory as a core feature. On free-tier hosting, storage may be ephemeral (resets on restart/inactivity) unless a persistent volume or hosted vector store is attached — see `DATA_DIR` in `utils/memory_store.py` and `utils/timeline.py`, which is configurable to point at a mounted disk for true cross-restart persistence in production.

---

## 📄 License

MIT
