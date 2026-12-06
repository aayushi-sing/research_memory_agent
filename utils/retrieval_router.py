"""Route retrieval by reasoning mode without UI dependencies."""

from utils.memory_store import query_chunks, query_chunks_for_documents


def retrieve_for_mode(mode, question, selected_filenames, chunk_budget=12):
    """Return retrieved chunks and an optional comparison fallback warning."""
    if mode not in ("connect", "contradict"):
        return query_chunks(question, top_k=10), None

    filenames = list(dict.fromkeys(selected_filenames))
    if len(filenames) < 2:
        return (
            query_chunks(question, top_k=10),
            "Select at least two documents to compare. This search used all documents.",
        )

    per_doc = max(2, chunk_budget // len(filenames))
    return query_chunks_for_documents(question, filenames, per_doc=per_doc), None
