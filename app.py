"""
app.py  -  Streamlit frontend for the RAG Retrieval Engine
Run with:  streamlit run app.py
"""

import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

import utils

load_dotenv()

# -- Page Config --------------------------------------------------------------
st.set_page_config(
    page_title="RAG Retrieval Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -- Custom CSS ---------------------------------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

      html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
      .stApp { background-color: #0e0e0e; color: #e8e8e8; }

      section[data-testid="stSidebar"] {
          background: #141414;
          border-right: 1px solid #2a2a2a;
      }

      .result-card {
          background: #161616;
          border: 1px solid #2a2a2a;
          border-left: 3px solid #f0c040;
          border-radius: 6px;
          padding: 1.1rem 1.4rem;
          margin-bottom: 0.9rem;
      }
      .rank-badge {
          font-family: 'Space Mono', monospace;
          font-size: 0.7rem;
          background: #f0c040;
          color: #0e0e0e;
          padding: 2px 8px;
          border-radius: 3px;
          font-weight: 700;
          margin-right: 8px;
      }
      .score-badge {
          font-family: 'Space Mono', monospace;
          font-size: 0.7rem;
          background: #1e2a1e;
          color: #6fcf6f;
          border: 1px solid #3a5a3a;
          padding: 2px 8px;
          border-radius: 3px;
      }
      .doc-id    { font-family: 'Space Mono', monospace; font-size: 0.72rem; color: #888; margin-top: 6px; }
      .doc-title { font-size: 1rem; font-weight: 700; color: #f0e8c8; margin: 6px 0 4px 0; }
      .doc-text  { font-size: 0.88rem; color: #b0b0b0; line-height: 1.6; }

      .main-header {
          font-family: 'Syne', sans-serif;
          font-size: 2.4rem;
          font-weight: 800;
          letter-spacing: -0.5px;
          color: #f0c040;
          margin-bottom: 0;
      }
      .sub-header {
          font-size: 0.9rem;
          color: #666;
          margin-top: 2px;
          margin-bottom: 1.5rem;
          font-family: 'Space Mono', monospace;
      }
      hr { border-color: #2a2a2a; }
      div[data-testid="metric-container"] {
          background: #161616;
          border: 1px solid #2a2a2a;
          border-radius: 6px;
          padding: 12px 16px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# -- Session State ------------------------------------------------------------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "corpus_size" not in st.session_state:
    st.session_state.corpus_size = 0
if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = None


def get_embedding_model():
    """Cache embedding model in session state to avoid re-loading."""
    if st.session_state.embedding_model is None:
        with st.spinner("Loading embedding model ..."):
            st.session_state.embedding_model = utils.get_embedding_model()
    return st.session_state.embedding_model


# -- Sidebar ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Corpus Management")
    st.markdown("---")

    # -- Section 1: Ingest from .env path --
    st.markdown("**Step 1 - Ingest Corpus**")
    st.caption("Corpus path (set via `CORPUS_FILE_PATH` in `.env`):")
    st.code(utils.CORPUS_FILE_PATH, language=None)

    corpus_exists = Path(utils.CORPUS_FILE_PATH).exists()
    if not corpus_exists:
        st.error("File not found. Update `CORPUS_FILE_PATH` in `.env` and restart.")

    if st.button("Build Index", use_container_width=True, disabled=not corpus_exists):
        with st.spinner("Ingesting corpus and building FAISS index ..."):
            try:
                vs, n = utils.ingest_corpus(utils.CORPUS_FILE_PATH)
                st.session_state.vector_store = vs
                st.session_state.corpus_size  = n
                st.success(f"Indexed {n} records successfully!")
            except Exception as e:
                st.error(f"Ingestion failed: {e}")

    st.markdown("---")

    # -- Section 2: Load Existing Index --
    st.markdown("**Step 2 - Load Existing Index**")
    st.caption("Skip re-ingestion by loading a previously built index.")
    index_path = st.text_input(
        "ChromaDB index path",
        value=utils.CHROMA_INDEX_PATH,
        help="Path to a previously built FAISS index folder",
    )

    if st.button("Load Index", use_container_width=True):
        try:
            em = get_embedding_model()
            with st.spinner("Loading index from disk ..."):
                vs = utils.load_index(em, index_path)
                st.session_state.vector_store = vs
            st.success("Index loaded successfully!")
        except FileNotFoundError as e:
            st.error(str(e))

    st.markdown("---")

    # -- Settings --
    st.markdown("**Settings**")
    top_k = st.slider("Top-K results", min_value=1, max_value=20, value=utils.TOP_K)

    st.markdown("---")
    if st.session_state.vector_store:
        st.success("Index ready")
        if st.session_state.corpus_size:
            st.caption(f"{st.session_state.corpus_size} records indexed")
    else:
        st.warning("No index loaded")


# -- Main Area ----------------------------------------------------------------
st.markdown('<div class="main-header">RAG Retrieval Engine</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Semantic search + answer generation over your JSON corpus</div>',
    unsafe_allow_html=True,
)
st.markdown("---")

col1, col2 = st.columns([5, 1])
with col1:
    query = st.text_input(
        "Enter your query",
        placeholder="e.g. How to invest in the stock market in India?",
        label_visibility="collapsed",
    )
with col2:
    search_clicked = st.button("Search", use_container_width=True, type="primary")

if search_clicked or query:
    if not query.strip():
        st.warning("Please enter a query.")
    elif st.session_state.vector_store is None:
        st.error("No index loaded. Use the sidebar to build or load an index first.")
    else:
        # -- Step 1: Retrieve --
        with st.spinner(f"Retrieving top {top_k} results ..."):
            try:
                results = utils.retrieve(query, st.session_state.vector_store, top_k=top_k)
            except Exception as e:
                st.error(f"Retrieval error: {e}")
                results = []

        if results:
            # -- Summary metrics --
            m1, m2, m3 = st.columns(3)
            m1.metric("Query", f'"{query[:40]}..."' if len(query) > 40 else f'"{query}"')
            m2.metric("Results returned", len(results))
            m3.metric("Top score", results[0]["score"] if results else "-")

            st.markdown("---")

            # ----------------------------------------------------------------
            # GENERATOR OUTPUT
            # ----------------------------------------------------------------
            st.markdown("### Generator Output")
            st.caption("Answer generated by Claude (claude-sonnet-4-0) based on the retrieved documents.")
            with st.spinner("Generating answer ..."):
                try:
                    answer = utils.generate_answer(query, results)
                    st.markdown(
                        f"""
                        <div style="
                            background:#0f1f0f;
                            border:1px solid #2a4a2a;
                            border-left:4px solid #6fcf6f;
                            border-radius:6px;
                            padding:1.2rem 1.5rem;
                            color:#d0ead0;
                            font-size:0.95rem;
                            line-height:1.7;
                            margin-bottom:1.5rem;
                        ">
                            {answer}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                except Exception as e:
                    st.error(f"Generation failed: {e}. Check that ANTHROPIC_API_KEY is set in .env")

            # ----------------------------------------------------------------
            # RETRIEVER OUTPUT
            # ----------------------------------------------------------------
            st.markdown("### Retriever Output")
            st.caption(f"Top {len(results)} most relevant documents from the corpus.")

            for r in results:
                title_display = r["title"] if r["title"].strip() else "(no title)"
                card_html = f"""
                <div class="result-card">
                    <span class="rank-badge">#{r['rank']}</span>
                    <span class="score-badge">score: {r['score']}</span>
                    <div class="doc-id">ID: {r['id']}</div>
                    <div class="doc-title">{title_display}</div>
                    <div class="doc-text">{r['text']}</div>
                </div>
                """
                st.markdown(card_html, unsafe_allow_html=True)
        else:
            st.info("No results found.")

st.markdown("---")
st.caption("RAG Engine · LangChain + ChromaDB + HuggingFace Embeddings + Claude claude-sonnet-4-0")