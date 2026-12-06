"""
chunker.py
Split extracted text into overlapping chunks using LangChain.
"""

from pathlib import Path
from typing import Iterable, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.pdf_loader import extract_pages, extract_text

# Default settings — tuned for research papers
CHUNK_SIZE    = 600   # characters (not words)
CHUNK_OVERLAP = 120


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Split text into overlapping chunks.
    Returns a list of chunk strings.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_text(text)
    # Remove empty or very short chunks (likely whitespace artefacts)
    return [c.strip() for c in chunks if len(c.strip()) > 40]


def chunk_with_metadata(text: str, filename: str, doc_id: str) -> List[dict]:
    """
    Chunk text and attach source metadata to each chunk.
    The text-only path has no page attribution.
    """
    chunks = chunk_text(text)
    return [
        {
            "text": chunk,
            "filename": filename,
            "doc_id": doc_id,
            "chunk_index": i,
            "page": None,
        }
        for i, chunk in enumerate(chunks)
    ]


def chunk_pages_with_metadata(
    pages: Iterable[tuple[int, str]], filename: str, doc_id: str
) -> List[dict]:
    """Split each page separately and number retained chunks across the document."""
    chunks = []
    for page, text in pages:
        for chunk in chunk_with_metadata(text, filename, doc_id):
            chunks.append({**chunk, "page": page, "chunk_index": len(chunks)})
    return chunks


def chunk_file_with_metadata(
    path: str | Path, filename: str, doc_id: str
) -> tuple[str, List[dict]]:
    """Return the full text for the registry and chunks for indexing."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        pages = extract_pages(path)
        text = "\n".join(page_text for _, page_text in pages).strip()
        if not text:
            raise ValueError(f"No text could be extracted from {path.name}. It may be a scanned image PDF.")
        return text, chunk_pages_with_metadata(pages, filename, doc_id)
    text = extract_text(path)
    return text, chunk_with_metadata(text, filename, doc_id)
