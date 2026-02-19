# RAG Retrieval Engine

A modular semantic search engine (Retriever-only RAG) built with **LangChain**, **FAISS**, and **HuggingFace Embeddings**, with a **Streamlit** frontend.

---

## Project Structure

```
rag-engine/
├── app.py          # Streamlit UI — main application
├── utils.py        # Core utilities: load, embed, index, retrieve
├── ingest.py       # CLI script for standalone corpus ingestion
├── .env            # Environment variables (API keys, paths, config)
├── requirements.txt
├── data/           # Auto-created: stores FAISS index + uploaded corpus
└── README.md
```

---

## Corpus Format

Your JSON corpus must be either a **JSON array** or **JSONL** (one record per line). Each record should contain:

```json
{"_id": "1", "title": "Optional title", "text": "The text to index.", "metadata": {}}
```

Only `text` is mandatory. `_id` and `title` default to auto-values if missing.

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure environment
Edit `.env` to set your Anthropic API key (if using Claude later) and tweak paths/settings:

```env
ANTHROPIC_API_KEY=sk-ant-...
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
FAISS_INDEX_PATH=./data/faiss_index
METADATA_PATH=./data/metadata.json
TOP_K=10
```

---

## Usage

### Option A — Streamlit App (recommended)
```bash
streamlit run app.py
```
- Use the sidebar to **upload your JSON corpus** and click **Build Index**
- Or **load an existing index** if already built
- Enter a query in the main area and hit **Search**

### Option B — CLI Ingestion (pre-build the index)
```bash
python ingest.py --file path/to/corpus.json
```
Then launch the app and load the saved index from the sidebar.

---

## Architecture

```
Ingestion Pipeline (runs once):
  JSON File → Data Loader → Validator → HuggingFace Embedder → FAISS Index → Disk

Retrieval Pipeline (runs per query):
  User Query → HuggingFace Embedder → FAISS Similarity Search → Top-K Records → UI
```

**Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, ~80MB, runs on CPU)  
**Vector DB:** FAISS with cosine similarity (normalised inner product)  
**No LLM is called during retrieval** — results are purely similarity-based.

---

## Extending with Claude (Generator)

The `.env` already includes `ANTHROPIC_API_KEY`. To add a Generator layer later:

```python
from langchain_anthropic import ChatAnthropic

llm = ChatAnthropic(model="claude-sonnet-4-0")
# Pass retrieved docs as context → generate final answer
```

This is intentionally left out since the current scope is Retriever-only.
