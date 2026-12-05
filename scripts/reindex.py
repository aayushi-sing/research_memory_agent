"""Build a fresh page-aware Chroma store from a folder of documents."""

import argparse
import os
import sys
from pathlib import Path
from uuid import uuid4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path, help="Folder containing PDF, TXT, and MD files")
    parser.add_argument("--data-dir", type=Path, required=True, help="New store location")
    args = parser.parse_args()
    if not args.source_dir.is_dir():
        parser.error(f"Source folder does not exist: {args.source_dir}")
    files = sorted(
        path for path in args.source_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt", ".md"}
    )
    if not files:
        parser.error("Source folder has no PDF, TXT, or MD files.")

    data_dir = args.data_dir.resolve()
    try:
        (data_dir / "chroma_db").mkdir(parents=True)
    except FileExistsError:
        parser.error(f"Refusing to overwrite existing path: {data_dir / 'chroma_db'}")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.environ["DATA_DIR"] = str(data_dir)
    from utils.chunker import chunk_file_with_metadata
    from utils.memory_store import add_document, register_document

    for path in files:
        doc_id = str(uuid4())
        text, chunks = chunk_file_with_metadata(path, path.name, doc_id)
        if chunks:
            add_document(doc_id, chunks)
            register_document(doc_id, path.name, len(chunks), text)
        print(f"{path.name}: {len(chunks)} chunks")


if __name__ == "__main__":
    main()
