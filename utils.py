"""
utils.py - Utility functions for the RAG Engine
Handles: data loading, embedding, ChromaDB indexing, retrieval, and generation
"""

import os
import json
from pathlib import Path
from dotenv import load_dotenv
from typing import List, Dict, Any, Tuple

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema import Document

# Load environment variables
load_dotenv()

# -- Config -------------------------------------------------------------------
EMBEDDING_MODEL   = os.getenv("EMBEDDING_MODEL",   "sentence-transformers/all-MiniLM-L6-v2")
CORPUS_FILE_PATH  = os.getenv("CORPUS_FILE_PATH",  "./data/corpus.json")
CHROMA_INDEX_PATH = os.getenv("CHROMA_INDEX_PATH", "./data/chroma_index")
METADATA_PATH     = os.getenv("METADATA_PATH",     "./data/metadata.json")
TOP_K             = int(os.getenv("TOP_K", 10))

# Collection name used inside ChromaDB
CHROMA_COLLECTION = "rag_corpus"


# -- 1. Data Loader -----------------------------------------------------------

def load_corpus(file_path: str) -> List[Dict[str, Any]]:
    """
    Load JSON corpus from a local file.
    Supports both a JSON array  [ {...}, {...} ]
    and newline-delimited JSON  {...}\\n{...}

    Returns a list of dicts with keys: _id, title, text, metadata
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read().strip()

    # Try standard JSON array first
    try:
        data = json.loads(content)
        if isinstance(data, list):
            return data
        return [data]
    except json.JSONDecodeError:
        pass

    # Fall back to newline-delimited JSON (JSONL)
    records = []
    for line in content.splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def validate_corpus(records: List[Dict]) -> List[Dict]:
    """
    Ensure every record has the required fields.
    Drops records missing 'text' and fills missing '_id' / 'title' with defaults.
    """
    valid = []
    for i, rec in enumerate(records):
        if not rec.get("text", "").strip():
            continue
        rec.setdefault("_id",      str(i))
        rec.setdefault("title",    "")
        rec.setdefault("metadata", {})
        valid.append(rec)
    return valid


# -- 2. Embedding Engine ------------------------------------------------------

def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Load the HuggingFace sentence-transformer embedding model.
    Model is cached locally after first download.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# -- 3. ChromaDB Indexer ------------------------------------------------------

CHROMA_BATCH_SIZE = 500  # safely below ChromaDB's max of 5461

def build_chroma_index(
    records: List[Dict],
    embedding_model: HuggingFaceEmbeddings,
    index_path: str = CHROMA_INDEX_PATH,
) -> Chroma:
    """
    Convert corpus records into LangChain Documents and build a ChromaDB index.
    Documents are added in batches to respect ChromaDB's max batch size limit.

    ChromaDB persists data as a directory (SQLite + binary files).
    If an existing collection is present at index_path it is deleted first
    so the index is always rebuilt cleanly on ingestion.
    """
    import shutil
    if Path(index_path).exists():
        shutil.rmtree(index_path)

    Path(index_path).mkdir(parents=True, exist_ok=True)

    # Build full document list
    documents = []
    for rec in records:
        doc = Document(
            page_content=rec["text"],
            metadata={
                "id":    rec["_id"],
                "title": rec["title"],
                "text":  rec["text"],
            },
        )
        documents.append(doc)

    # First batch: initialise the vector store
    total      = len(documents)
    first_batch = documents[:CHROMA_BATCH_SIZE]
    print(f"[->] Indexing batch 1 / {-(-total // CHROMA_BATCH_SIZE)} ({len(first_batch)} docs) ...")

    vector_store = Chroma.from_documents(
        documents=first_batch,
        embedding=embedding_model,
        collection_name=CHROMA_COLLECTION,
        persist_directory=index_path,
    )

    # Remaining batches: add incrementally
    for batch_start in range(CHROMA_BATCH_SIZE, total, CHROMA_BATCH_SIZE):
        batch = documents[batch_start: batch_start + CHROMA_BATCH_SIZE]
        batch_num = (batch_start // CHROMA_BATCH_SIZE) + 1
        total_batches = -(-total // CHROMA_BATCH_SIZE)
        print(f"[->] Indexing batch {batch_num} / {total_batches} ({len(batch)} docs) ...")
        vector_store.add_documents(batch)

    print(f"[OK] ChromaDB index saved to: {index_path} ({total} documents total)")
    return vector_store


def load_index(
    embedding_model: HuggingFaceEmbeddings,
    index_path: str = CHROMA_INDEX_PATH,
) -> Chroma:
    """Load a previously saved ChromaDB index from disk."""
    if not Path(index_path).exists():
        raise FileNotFoundError(
            f"No ChromaDB index found at '{index_path}'. "
            "Please ingest a corpus first."
        )
    vector_store = Chroma(
        collection_name=CHROMA_COLLECTION,
        embedding_function=embedding_model,
        persist_directory=index_path,
    )
    print(f"[OK] ChromaDB index loaded from: {index_path}")
    return vector_store


def index_exists(index_path: str = CHROMA_INDEX_PATH) -> bool:
    """Check whether a persisted ChromaDB index already exists."""
    return Path(index_path).exists()


# -- 4. Retriever -------------------------------------------------------------

def retrieve(
    query: str,
    vector_store: Chroma,
    top_k: int = TOP_K,
) -> List[Dict[str, Any]]:
    """
    Embed the user query and retrieve the top-k most similar documents.

    ChromaDB returns L2 distance (lower = more similar).
    We convert to a similarity score in [0, 1] via:  score = 1 / (1 + distance)

    Returns a list of dicts:
        [{ "rank": 1, "id": ..., "title": ..., "text": ..., "score": ... }, ...]
    """
    results_with_scores = vector_store.similarity_search_with_score(query, k=top_k)

    output = []
    for rank, (doc, distance) in enumerate(results_with_scores, start=1):
        # Convert L2 distance to a 0-1 similarity score
        similarity = round(1 / (1 + float(distance)), 4)
        output.append(
            {
                "rank":  rank,
                "id":    doc.metadata.get("id",    "N/A"),
                "title": doc.metadata.get("title", ""),
                "text":  doc.metadata.get("text",  doc.page_content),
                "score": similarity,
            }
        )
    return output


# -- 5. Ingestion Pipeline (orchestrator) -------------------------------------

def ingest_corpus(
    file_path: str,
    index_path: str = CHROMA_INDEX_PATH,
) -> Tuple[Chroma, int]:
    """
    End-to-end ingestion pipeline:
        load -> validate -> embed -> index (ChromaDB) -> persist

    Returns (vector_store, number_of_records_indexed)
    """
    print(f"[->] Loading corpus from: {file_path}")
    records = load_corpus(file_path)
    records = validate_corpus(records)
    print(f"[->] {len(records)} valid records found.")

    print("[->] Loading embedding model ...")
    embedding_model = get_embedding_model()

    print("[->] Building ChromaDB index ...")
    vector_store = build_chroma_index(records, embedding_model, index_path)

    return vector_store, len(records)


# -- 6. Generator -------------------------------------------------------------

def generate_answer(
    query: str,
    retrieved_docs: List[Dict[str, Any]],
) -> str:
    """
    Generate a final answer using Claude (claude-sonnet-4-0) based on the
    user query and the top retrieved documents as context.

    Requires ANTHROPIC_API_KEY to be set in .env
    """
    from langchain_anthropic import ChatAnthropic
    from langchain.schema import HumanMessage, SystemMessage

    context_blocks = []
    for doc in retrieved_docs:
        title = doc["title"] if doc["title"].strip() else "(no title)"
        context_blocks.append(
            f"[ID: {doc['id']} | Title: {title}]\n{doc['text']}"
        )
    context = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a helpful assistant. Answer the user's question using ONLY "
        "the context documents provided below. If the answer cannot be found "
        "in the context, say so clearly. Be concise and accurate.\n\n"
        f"CONTEXT:\n{context}"
    )

    llm = ChatAnthropic(
        model="claude-sonnet-4-0",
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        max_tokens=1024,
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=query),
    ]

    response = llm.invoke(messages)
    return response.content