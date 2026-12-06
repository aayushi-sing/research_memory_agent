"""
memory_store.py
All ChromaDB read/write operations.
Handles adding documents, querying, and deletion.
"""

import os
import chromadb
import json
import warnings
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict, Optional

from utils.embeddings import get_embedding_function

# DATA_DIR defaults to "." for local dev (unchanged behavior).
# On Render, set DATA_DIR=/app/data (the mounted persistent disk path).
DATA_DIR      = os.getenv("DATA_DIR", ".")
CHROMA_PATH   = f"{DATA_DIR}/chroma_db"
REGISTRY_FILE = f"{DATA_DIR}/registry.json"
COLLECTION    = "research_memory"
# Chroma metadata values cannot be None. Older records may omit page entirely.
NO_PAGE = -1


def _utc_timestamp() -> str:
    # Keep the existing naive UTC ISO format used by registry and timeline readers.
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

# ── Singletons ──────────────────────────────────────────────────────

_client     = None
_collection = None


def _get_collection():
    global _client, _collection
    if _collection is None:
        #_client = chromadb.PersistentClient(path=CHROMA_PATH)
        _client = chromadb.PersistentClient(
    path=CHROMA_PATH,
    settings=chromadb.Settings(anonymized_telemetry=False),
)
        _collection = _client.get_or_create_collection(
            name=COLLECTION,
            embedding_function=get_embedding_function(),
        )
    return _collection


# ── Registry (document-level metadata) ──────────────────────────────

def load_registry() -> List[Dict]:
    if Path(REGISTRY_FILE).exists():
        with open(REGISTRY_FILE) as f:
            return json.load(f)
    return []


def _save_registry(reg: List[Dict]):
    with open(REGISTRY_FILE, "w") as f:
        json.dump(reg, f, indent=2)


# ── Write operations ─────────────────────────────────────────────────

def add_document(doc_id: str, chunks: List[Dict]) -> int:
    """
    Insert all chunks for a document into ChromaDB.
    chunks: list of {text, filename, doc_id, chunk_index}
    Returns number of chunks stored.
    """
    col = _get_collection()
    ids   = [f"{doc_id}_c{c['chunk_index']}" for c in chunks]
    texts = [c["text"] for c in chunks]
    metas = [
        {
            "doc_id":      c["doc_id"],
            "filename":    c["filename"],
            "chunk_index": c["chunk_index"],
            "page":        c.get("page") if c.get("page") is not None else NO_PAGE,
            "uploaded_at": _utc_timestamp(),
        }
        for c in chunks
    ]
    col.add(ids=ids, documents=texts, metadatas=metas)
    return len(chunks)


def register_document(doc_id: str, filename: str, chunks: int, preview: str):
    """Add a document entry to the JSON registry."""
    reg = load_registry()
    # Avoid duplicates
    if any(d["doc_id"] == doc_id for d in reg):
        return
    reg.append({
        "doc_id":      doc_id,
        "filename":    filename,
        "chunks":      chunks,
        "uploaded_at": _utc_timestamp(),
        "preview":     preview[:400],
    })
    _save_registry(reg)


def delete_document(doc_id: str):
    """Remove a document and all its chunks from memory."""
    col = _get_collection()
    try:
        result = col.get(where={"doc_id": doc_id})
        if result["ids"]:
            col.delete(ids=result["ids"])
    except Exception:
        pass
    reg = [d for d in load_registry() if d["doc_id"] != doc_id]
    _save_registry(reg)


# ── Read / query operations ──────────────────────────────────────────

def _read_page(metadata: Dict) -> Optional[int]:
    page = metadata.get("page", NO_PAGE)
    return None if page == NO_PAGE else page


def query_chunks(query_text: str, top_k: int = 10) -> List[Dict]:
    """
    Semantic search. Returns list of:
      {text, filename, doc_id, chunk_index, score, distance, page}
    Score is 1 minus distance, rounded to four decimal places.
    """
    col = _get_collection()
    n = min(top_k, col.count())
    if n == 0:
        return []

    results = col.query(query_texts=[query_text], n_results=n)
    docs      = results["documents"][0]
    metas     = results["metadatas"][0]
    distances = results["distances"][0]

    return [
        {
            "text":        doc,
            "filename":    m["filename"],
            "doc_id":      m["doc_id"],
            "chunk_index": m["chunk_index"],
            "score":       round(1 - dist, 4),
            "distance":    dist,
            "page":        _read_page(m),
        }
        for doc, m, dist in zip(docs, metas, distances)
    ]


def query_chunks_grouped(
    question: str, pool_k: int = 100, max_docs: int = 4, per_doc: int = 3
) -> List[Dict]:
    """Limit documents and chunks per document within a globally ranked pool."""
    if min(pool_k, max_docs, per_doc) <= 0:
        return []

    selected = []
    counts = {}
    for rank, chunk in enumerate(query_chunks(question, top_k=pool_k), start=1):
        doc_id = chunk["doc_id"]
        if doc_id not in counts:
            if len(counts) == max_docs:
                continue
            # First appearance is this document's best global rank.
            counts[doc_id] = 0
        if counts[doc_id] < per_doc:
            selected.append({**chunk, "global_rank": rank})
            counts[doc_id] += 1
    return selected


def query_chunks_for_documents(question, doc_filenames, per_doc=4) -> List[Dict]:
    """Search each selected filename independently and merge by raw distance."""
    filenames = list(dict.fromkeys(doc_filenames))
    if not filenames or per_doc <= 0:
        return []

    col = _get_collection()
    chunks = []
    for filename in filenames:
        where = {"filename": filename}
        # Fetch at most per_doc IDs to cap the search for short documents.
        matches = col.get(where=where, limit=per_doc, include=[])
        if not matches["ids"]:
            warnings.warn(f"No indexed chunks found for selected filename {filename!r}.",
                          stacklevel=2)
            continue
        result = col.query(query_texts=[question], n_results=len(matches["ids"]), where=where)
        for text, metadata, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            chunks.append({
                "text": text,
                "filename": metadata["filename"],
                "doc_id": metadata["doc_id"],
                "chunk_index": metadata["chunk_index"],
                "score": round(1 - distance, 4),
                "distance": distance,
                "page": _read_page(metadata),
            })
    return sorted(chunks, key=lambda chunk: chunk["distance"])


def total_chunks() -> int:
    return _get_collection().count()
