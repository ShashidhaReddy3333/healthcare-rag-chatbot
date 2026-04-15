"""
vectorstore.py — Vector Store Interface (Pinecone + ChromaDB)
=============================================================
Supports two vector databases, switchable via VECTOR_DB env var:

  VECTOR_DB=pinecone  (default) — Cloud, free tier at pinecone.io
  VECTOR_DB=chroma               — Local, no account needed

Pinecone Setup:
  1. Sign up free at https://www.pinecone.io
  2. Get API key from Dashboard → API Keys
  3. Set in .env:
       PINECONE_API_KEY=your-key
       PINECONE_INDEX_NAME=healthcare-rag   (any name you choose)
       VECTOR_DB=pinecone

ChromaDB Setup (local fallback):
  No setup needed. Set VECTOR_DB=chroma in .env.
"""

import os
import logging
import time
from typing import List, Optional, Tuple

from dotenv import load_dotenv
from langchain_core.documents import Document

from src.embeddings import get_embeddings

load_dotenv()

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
VECTOR_DB       = os.getenv("VECTOR_DB", "pinecone").lower()
COLLECTION_NAME = os.getenv("PINECONE_INDEX_NAME", "healthcare-rag")
CHROMA_DIR      = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

DEFAULT_K        = 5
DEFAULT_FETCH_K  = 20
DEFAULT_LAMBDA   = 0.5

# Dimension map — must match embedding provider
EMBEDDING_DIMS = {
    "onnx":        384,
    "spacy":       300,
    "bert":        768,
    "biobert":     768,
    "pubmedbert":  768,
    "clinicalbert":768,
}


def _get_embedding_dim() -> int:
    provider = os.getenv("EMBEDDING_PROVIDER", "onnx").lower()
    return EMBEDDING_DIMS.get(provider, 384)


def _get_pinecone_vectorstore_class():
    """Support both old and new langchain-pinecone exports."""
    try:
        from langchain_pinecone import PineconeVectorStore
        return PineconeVectorStore
    except ImportError:
        from langchain_pinecone import Pinecone as PineconeVectorStore
        return PineconeVectorStore


# ══════════════════════════════════════════════════════════════════════════════
# PINECONE BACKEND
# ══════════════════════════════════════════════════════════════════════════════

def _get_pinecone_client():
    """Initialise Pinecone client from API key."""
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "PINECONE_API_KEY not set. "
            "Get your free key at https://www.pinecone.io → Dashboard → API Keys"
        )
    from pinecone import Pinecone
    return Pinecone(api_key=api_key)


def _ensure_pinecone_index(pc, index_name: str, dimension: int):
    """
    Create Pinecone serverless index if it doesn't exist.
    Free tier: 1 index, 100k vectors, 2GB storage.
    """
    from pinecone import ServerlessSpec

    existing = [idx.name for idx in pc.list_indexes()]
    if index_name not in existing:
        logger.info(f"Creating Pinecone index '{index_name}' (dim={dimension})…")
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),  # free tier region
        )
        # Wait for index to be ready
        for _ in range(30):
            status = pc.describe_index(index_name).status
            if status.get("ready"):
                break
            logger.info("Waiting for index to be ready…")
            time.sleep(2)
        logger.info(f"Pinecone index '{index_name}' is ready.")
    else:
        logger.info(f"Using existing Pinecone index '{index_name}'.")


def load_pinecone_vectorstore():
    """Load or create the Pinecone vector store."""
    from langchain_pinecone import PineconeVectorStore

    embeddings = get_embeddings()
    dim = _get_embedding_dim()

    pc = _get_pinecone_client()
    _ensure_pinecone_index(pc, COLLECTION_NAME, dim)

    vs = PineconeVectorStore(
        index=pc.Index(COLLECTION_NAME),
        embedding=embeddings,
        text_key="text",
    )
    logger.info(f"Pinecone vector store loaded (index='{COLLECTION_NAME}')")
    return vs


def is_pinecone_ready() -> bool:
    """Check if Pinecone index exists and has vectors."""
    try:
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            return False
        from pinecone import Pinecone
        pc = Pinecone(api_key=api_key)
        indexes = [idx.name for idx in pc.list_indexes()]
        if COLLECTION_NAME not in indexes:
            return False
        stats = pc.Index(COLLECTION_NAME).describe_index_stats()
        return stats.get("total_vector_count", 0) > 0
    except Exception:
        return False


# ══════════════════════════════════════════════════════════════════════════════
# CHROMADB BACKEND (local fallback)
# ══════════════════════════════════════════════════════════════════════════════

def load_chroma_vectorstore():
    """Load existing ChromaDB from disk."""
    from langchain_community.vectorstores import Chroma

    if not os.path.exists(CHROMA_DIR):
        raise FileNotFoundError(
            f"ChromaDB not found at '{CHROMA_DIR}'. Run ingestion first."
        )
    embeddings = get_embeddings()
    vs = Chroma(
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
    )
    count = vs._collection.count()
    logger.info(f"ChromaDB loaded ({count} chunks from '{CHROMA_DIR}')")
    return vs


def is_chroma_ready() -> bool:
    """Check if ChromaDB exists and has vectors."""
    if not os.path.exists(CHROMA_DIR):
        return False
    try:
        from langchain_community.vectorstores import Chroma
        embeddings = get_embeddings()
        vs = Chroma(
            embedding_function=embeddings,
            persist_directory=CHROMA_DIR,
            collection_name=COLLECTION_NAME,
        )
        return vs._collection.count() > 0
    except Exception:
        return False


# ══════════════════════════════════════════════════════════════════════════════
# UNIFIED PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def load_vectorstore():
    """
    Load the active vector store (Pinecone or ChromaDB).
    Reads VECTOR_DB from environment.
    """
    if VECTOR_DB == "pinecone":
        return load_pinecone_vectorstore()
    else:
        return load_chroma_vectorstore()


def is_vectorstore_ready() -> bool:
    """Check if the active vector store is populated."""
    if VECTOR_DB == "pinecone":
        return is_pinecone_ready()
    else:
        return is_chroma_ready()


def get_retriever(
    vectorstore,
    k: int = DEFAULT_K,
    fetch_k: int = DEFAULT_FETCH_K,
    lambda_mult: float = DEFAULT_LAMBDA,
    use_mmr: bool = True,
):
    """Build a LangChain retriever from the vector store."""
    search_type = "mmr" if use_mmr else "similarity"
    search_kwargs = {"k": k}
    if use_mmr:
        search_kwargs.update({"fetch_k": fetch_k, "lambda_mult": lambda_mult})

    retriever = vectorstore.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs,
    )
    logger.info(f"Retriever ready (db={VECTOR_DB}, type={search_type}, k={k})")
    return retriever


def get_collection_stats(vectorstore) -> dict:
    """Return chunk count and source document names."""
    try:
        if VECTOR_DB == "pinecone":
            # Pinecone stats via index describe
            api_key = os.getenv("PINECONE_API_KEY")
            from pinecone import Pinecone
            pc = Pinecone(api_key=api_key)
            stats = pc.Index(COLLECTION_NAME).describe_index_stats()
            total = stats.get("total_vector_count", 0)
            # Source list not directly available from Pinecone stats
            # Do a dummy fetch to sample metadata
            try:
                results = vectorstore.similarity_search("medical", k=50)
                sources = sorted({
                    doc.metadata.get("source", "unknown")
                    for doc in results
                    if doc.metadata.get("source")
                })
            except Exception:
                sources = []
            return {"total_chunks": total, "sources": sources}
        else:
            # ChromaDB
            count = vectorstore._collection.count()
            all_meta = vectorstore._collection.get(include=["metadatas"])["metadatas"]
            sources = sorted({m.get("source", "unknown") for m in all_meta if m})
            return {"total_chunks": count, "sources": sources}
    except Exception as e:
        logger.warning(f"Could not get stats: {e}")
        return {"total_chunks": 0, "sources": []}
