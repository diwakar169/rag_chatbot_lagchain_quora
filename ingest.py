"""
ingest.py  -  Standalone CLI script to ingest a JSON corpus and build the ChromaDB index.

Corpus path and index path are read directly from .env (CORPUS_FILE_PATH, CHROMA_INDEX_PATH).

Usage:
    python ingest.py
"""

import sys
import utils


def main():
    corpus_path = utils.CORPUS_FILE_PATH
    index_path  = utils.CHROMA_INDEX_PATH

    print(f"[->] Corpus path : {corpus_path}")
    print(f"[->] Index path  : {index_path}")

    try:
        _, n = utils.ingest_corpus(corpus_path, index_path)
        print(f"\n[OK] Done. {n} records indexed at: {index_path}")
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        print("Check that CORPUS_FILE_PATH in your .env points to a valid file.")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        raise


if __name__ == "__main__":
    main()