"""
streamlit_app.py — Healthcare RAG Chatbot UI
=============================================
Run with:
    streamlit run app/streamlit_app.py

Features:
    • Chat interface with conversation history
    • Source citations with expandable previews
    • Sidebar: PDF uploader to add new documents dynamically
    • Sidebar: Vector store stats (document count, sources loaded)
    • Sidebar: Settings (number of chunks to retrieve, MMR toggle)
    • Auto-ingestion of uploaded documents
"""

import os
import sys
import logging
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Add project root to path so imports work when run from any directory
sys.path.insert(0, str(Path(__file__).parent.parent))

load_dotenv()

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Healthcare RAG Chatbot",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── CSS Styling ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #1a73e8;
        margin-bottom: 0.25rem;
    }
    .sub-header {
        font-size: 0.95rem;
        color: #5f6368;
        margin-bottom: 1.5rem;
    }
    .source-card {
        background: #f8f9fa;
        border-left: 3px solid #1a73e8;
        border-radius: 4px;
        padding: 0.6rem 0.8rem;
        margin: 0.3rem 0;
        font-size: 0.85rem;
    }
    .disclaimer {
        background: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        font-size: 0.82rem;
        color: #664d03;
        margin-bottom: 1rem;
    }
    .stats-box {
        background: #e8f0fe;
        border-radius: 6px;
        padding: 0.6rem 0.8rem;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Session State Initialisation ──────────────────────────────────────────────
def init_session_state():
    defaults = {
        "messages": [],           # Chat history: [{"role": ..., "content": ...}]
        "rag_chain": None,        # Compiled RAG chain
        "vectorstore": None,      # Loaded Chroma instance
        "retrieval_k": 5,         # Number of chunks to retrieve
        "use_mmr": True,          # Use MMR retrieval
        "ingestion_done": False,  # Has ingestion run?
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session_state()


# ── Helpers ───────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading knowledge base…")
def load_rag_pipeline(retrieval_k: int, use_mmr: bool):
    """Load (or rebuild) the RAG pipeline. Cached by Streamlit."""
    from src.vectorstore import load_vectorstore, is_vectorstore_ready
    from src.chain import build_rag_chain

    if not is_vectorstore_ready():
        return None, None, "no_db"

    try:
        vs = load_vectorstore()
        chain = build_rag_chain(vs, k=retrieval_k, use_mmr=use_mmr)
        return vs, chain, "ok"
    except Exception as e:
        logger.error(f"Failed to load RAG pipeline: {e}")
        return None, None, str(e)


def ingest_uploaded_file(uploaded_file) -> bool:
    """Save uploaded file to temp dir and add to ChromaDB."""
    from src.ingestion import load_single_file, add_to_vectorstore

    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        docs = load_single_file(tmp_path)
        # Tag docs with the original filename
        for doc in docs:
            doc.metadata["source"] = uploaded_file.name
        add_to_vectorstore(docs)
        return True
    except Exception as e:
        st.error(f"Failed to ingest {uploaded_file.name}: {e}")
        return False
    finally:
        os.unlink(tmp_path)


def run_initial_ingestion():
    """Trigger ingestion of data/documents/ if not already done."""
    from src.ingestion import run_ingestion
    from src.vectorstore import is_vectorstore_ready

    if not is_vectorstore_ready():
        with st.spinner("Ingesting documents into ChromaDB (first run only)…"):
            run_ingestion()
        st.success("Knowledge base ready!")
        st.rerun()


def render_sources(sources: list):
    """Render source citations as expandable cards."""
    if not sources:
        return
    with st.expander(f"📄 {len(sources)} source(s) used", expanded=False):
        for src in sources:
            page_info = f", page {src['page'] + 1}" if src.get("page") is not None else ""
            st.markdown(
                f'<div class="source-card">'
                f'<strong>{src["source"]}{page_info}</strong><br>'
                f'<span style="color:#555">{src["snippet"]}…</span>'
                f"</div>",
                unsafe_allow_html=True,
            )


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/hospital.png", width=60)
    st.title("Healthcare RAG")

    st.markdown("---")

    # ── Upload Documents ──
    st.subheader("📂 Add Documents")
    uploaded_files = st.file_uploader(
        "Upload PDFs to expand the knowledge base",
        type=["pdf"],
        accept_multiple_files=True,
        help="Uploaded PDFs are chunked and added to ChromaDB immediately.",
    )

    if uploaded_files:
        if st.button("➕ Ingest Uploaded Files", type="primary"):
            success_count = 0
            for uf in uploaded_files:
                with st.spinner(f"Processing {uf.name}…"):
                    if ingest_uploaded_file(uf):
                        success_count += 1
            if success_count > 0:
                st.success(f"Added {success_count} file(s) to the knowledge base.")
                # Clear cache so pipeline reloads with new docs
                load_rag_pipeline.clear()
                st.rerun()

    st.markdown("---")

    # ── Retrieval Settings ──
    st.subheader("⚙️ Settings")
    retrieval_k = st.slider(
        "Chunks to retrieve (k)",
        min_value=1, max_value=10, value=5,
        help="Number of document chunks retrieved per query.",
    )
    use_mmr = st.toggle(
        "Use MMR (diverse results)",
        value=True,
        help="Maximal Marginal Relevance selects diverse chunks to reduce redundancy.",
    )

    if (retrieval_k != st.session_state.retrieval_k or
            use_mmr != st.session_state.use_mmr):
        st.session_state.retrieval_k = retrieval_k
        st.session_state.use_mmr = use_mmr
        load_rag_pipeline.clear()

    st.markdown("---")

    # ── DB Stats ──
    st.subheader("🗄️ Knowledge Base")
    try:
        from src.vectorstore import load_vectorstore, get_collection_stats, is_vectorstore_ready
        if is_vectorstore_ready():
            vs = load_vectorstore()
            stats = get_collection_stats(vs)
            st.markdown(
                f'<div class="stats-box">'
                f'<b>{stats["total_chunks"]}</b> chunks indexed<br>'
                f'<b>{len(stats["sources"])}</b> source document(s)'
                f"</div>",
                unsafe_allow_html=True,
            )
            if stats["sources"]:
                with st.expander("View sources"):
                    for s in stats["sources"]:
                        st.markdown(f"- {s}")
        else:
            st.info("No knowledge base yet. Add PDFs above or run ingestion.")
    except Exception:
        st.info("Knowledge base not loaded yet.")

    st.markdown("---")

    # ── Clear chat ──
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    # ── Run evaluation ──
    st.subheader("📊 Evaluation")
    if st.button("Run RAGAS Eval"):
        st.info("Run `python -m src.evaluation` in your terminal to see RAGAS scores.")


# ── Main Area ─────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🏥 Healthcare RAG Chatbot</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Answers grounded in WHO Guidelines, FDA Drug Labels & Clinical Protocols</div>',
    unsafe_allow_html=True,
)

# Medical disclaimer
st.markdown(
    '<div class="disclaimer">⚠️ <strong>Disclaimer:</strong> This chatbot is for informational purposes only '
    "and does not constitute medical advice. Always consult a licensed healthcare professional for diagnosis "
    "and treatment.</div>",
    unsafe_allow_html=True,
)

# ── Ensure ingestion has been run ─────────────────────────────────────────────
from src.vectorstore import is_vectorstore_ready

if not is_vectorstore_ready():
    run_initial_ingestion()

# ── Load RAG pipeline ──────────────────────────────────────────────────────────
vs, chain, status = load_rag_pipeline(
    st.session_state.retrieval_k,
    st.session_state.use_mmr,
)

if status != "ok":
    if status == "no_db":
        st.warning(
            "No knowledge base found. Place PDF files in `data/documents/` "
            "and restart, or upload files using the sidebar."
        )
    else:
        st.error(f"Failed to load RAG pipeline: {status}")
    st.stop()

# ── Display existing chat history ─────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"])

# ── Chat input ────────────────────────────────────────────────────────────────
placeholder = "Ask about medical guidelines, drug interactions, clinical protocols…"
if prompt := st.chat_input(placeholder):
    # Append and display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and display assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base…"):
            from src.chain import ask

            result = ask(
                chain,
                question=prompt,
                chat_history=st.session_state.messages[:-1],  # exclude current message
            )

        answer = result["answer"]
        sources = result["sources"]

        st.markdown(answer)
        render_sources(sources)

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })
