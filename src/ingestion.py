"""
ingestion.py — Document Ingestion Pipeline (Pinecone + ChromaDB)
================================================================
Loads PDFs/TXT files, chunks them, embeds them, and stores in the
active vector database (Pinecone cloud or ChromaDB local).

Usage:
    python -m src.ingestion                     # ingest all docs in data/documents/
    python -m src.ingestion --reset             # clear DB then re-ingest
    python -m src.ingestion --file path/to.pdf  # ingest single file
    python -m src.ingestion --db pinecone       # override VECTOR_DB env var
    python -m src.ingestion --db chroma         # use local ChromaDB
"""

import os
import argparse
import logging
import time
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.embeddings import get_embeddings

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
DOCUMENTS_DIR   = Path("data/documents")
CHROMA_DIR      = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("PINECONE_INDEX_NAME", "healthcare-rag")
VECTOR_DB       = os.getenv("VECTOR_DB", "pinecone").lower()

CHUNK_SIZE    = 1000
CHUNK_OVERLAP = 200


def _get_pinecone_vectorstore_class():
    """Support both old and new langchain-pinecone exports."""
    try:
        from langchain_pinecone import PineconeVectorStore
        return PineconeVectorStore
    except ImportError:
        from langchain_pinecone import Pinecone as PineconeVectorStore
        return PineconeVectorStore


# ── Document Loading ──────────────────────────────────────────────────────────

def load_documents(documents_dir: Path = DOCUMENTS_DIR) -> List[Document]:
    """Load all PDFs and TXT files from the documents directory."""
    if not documents_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {documents_dir}")

    all_docs: List[Document] = []

    pdf_files = list(documents_dir.glob("**/*.pdf"))
    txt_files = list(documents_dir.glob("**/*.txt"))

    if pdf_files:
        logger.info(f"Found {len(pdf_files)} PDF file(s)")
        loader = PyPDFDirectoryLoader(str(documents_dir))
        all_docs.extend(loader.load())
    else:
        logger.info("No PDF files found.")

    if txt_files:
        logger.info(f"Found {len(txt_files)} TXT file(s)")
        for txt_path in txt_files:
            text = txt_path.read_text(encoding="utf-8")
            all_docs.append(Document(
                page_content=text,
                metadata={"source": txt_path.name, "page": 0},
            ))

    logger.info(f"Total documents loaded: {len(all_docs)}")
    return all_docs


def load_single_file(file_path: str) -> List[Document]:
    """Load a single PDF or TXT file."""
    path = Path(file_path)
    if path.suffix.lower() == ".pdf":
        return PyPDFLoader(file_path).load()
    elif path.suffix.lower() == ".txt":
        text = path.read_text(encoding="utf-8")
        return [Document(page_content=text, metadata={"source": path.name, "page": 0})]
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")


def chunk_documents(docs: List[Document]) -> List[Document]:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info(f"Split into {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


# ── Pinecone Ingestion ────────────────────────────────────────────────────────

def _get_dim() -> int:
    from src.vectorstore import _get_embedding_dim
    return _get_embedding_dim()


def build_pinecone_vectorstore(chunks: List[Document], reset: bool = False):
    """Embed and upsert chunks into Pinecone."""
    from pinecone import Pinecone, ServerlessSpec
    PineconeVectorStore = _get_pinecone_vectorstore_class()

    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "PINECONE_API_KEY not set.\n"
            "Get your free key at https://www.pinecone.io → Dashboard → API Keys\n"
            "Then add to .env: PINECONE_API_KEY=your-key"
        )

    pc     = Pinecone(api_key=api_key)
    dim    = _get_dim()
    embeds = get_embeddings()

    # Delete and recreate index if resetting
    existing = [idx.name for idx in pc.list_indexes()]
    if reset and COLLECTION_NAME in existing:
        logger.info(f"Deleting existing Pinecone index '{COLLECTION_NAME}'…")
        pc.delete_index(COLLECTION_NAME)
        existing = []

    # Create index if it doesn't exist
    if COLLECTION_NAME not in existing:
        logger.info(f"Creating Pinecone serverless index '{COLLECTION_NAME}' (dim={dim})…")
        pc.create_index(
            name=COLLECTION_NAME,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        # Wait for index to be ready
        for attempt in range(30):
            status = pc.describe_index(COLLECTION_NAME).status
            if status.get("ready"):
                logger.info("Pinecone index is ready.")
                break
            logger.info(f"Waiting for index… (attempt {attempt+1}/30)")
            time.sleep(3)

    logger.info(f"Upserting {len(chunks)} chunks to Pinecone index '{COLLECTION_NAME}'…")
    vs = PineconeVectorStore.from_texts(
        texts=[doc.page_content for doc in chunks],
        embedding=embeds,
        metadatas=[doc.metadata for doc in chunks],
        index_name=COLLECTION_NAME,
    )
    logger.info("Pinecone ingestion complete.")
    return vs


def add_to_pinecone(new_docs: List[Document]):
    """Add new documents to an existing Pinecone index."""
    from pinecone import Pinecone
    PineconeVectorStore = _get_pinecone_vectorstore_class()

    api_key = os.getenv("PINECONE_API_KEY")
    pc = Pinecone(api_key=api_key)
    embeds = get_embeddings()
    chunks = chunk_documents(new_docs)

    vs = PineconeVectorStore(
        index=pc.Index(COLLECTION_NAME),
        embedding=embeds,
        text_key="text",
    )
    vs.add_documents(chunks)
    logger.info(f"Added {len(chunks)} chunks to Pinecone.")
    return vs


# ── ChromaDB Ingestion ────────────────────────────────────────────────────────

def build_chroma_vectorstore(chunks: List[Document], reset: bool = False):
    """Embed and persist chunks to local ChromaDB."""
    import shutil
    from langchain_community.vectorstores import Chroma

    embeds = get_embeddings()

    if reset and os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)
        logger.info(f"Cleared ChromaDB at {CHROMA_DIR}")

    logger.info(f"Embedding {len(chunks)} chunks into ChromaDB…")
    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embeds,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
    )
    logger.info(f"ChromaDB saved to: {CHROMA_DIR}")
    return vs


def add_to_chroma(new_docs: List[Document]):
    """Add new documents to an existing ChromaDB."""
    from langchain_community.vectorstores import Chroma

    embeds = get_embeddings()
    chunks = chunk_documents(new_docs)

    vs = Chroma(
        embedding_function=embeds,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
    )
    vs.add_documents(chunks)
    logger.info(f"Added {len(chunks)} chunks to ChromaDB.")
    return vs


# ── Unified Public API ────────────────────────────────────────────────────────

def build_vectorstore(chunks: List[Document], reset: bool = False, db: str = None):
    """Route to the correct vector DB based on VECTOR_DB env var."""
    target = (db or VECTOR_DB).lower()
    if target == "pinecone":
        return build_pinecone_vectorstore(chunks, reset=reset)
    else:
        return build_chroma_vectorstore(chunks, reset=reset)


def add_to_vectorstore(new_docs: List[Document], db: str = None):
    """Add new documents to the active vector store."""
    target = (db or VECTOR_DB).lower()
    if target == "pinecone":
        return add_to_pinecone(new_docs)
    else:
        return add_to_chroma(new_docs)


def run_ingestion(
    documents_dir: Optional[Path] = None,
    single_file: Optional[str] = None,
    reset: bool = False,
    db: str = None,
):
    """Main ingestion entry point."""
    target = (db or VECTOR_DB).lower()
    logger.info(f"Starting ingestion → vector DB: {target.upper()}")

    if single_file:
        docs = load_single_file(single_file)
    else:
        docs = load_documents(documents_dir or DOCUMENTS_DIR)

    if not docs:
        logger.warning("No documents found. Place PDF or TXT files in data/documents/")
        return None

    chunks = chunk_documents(docs)
    vs = build_vectorstore(chunks, reset=reset, db=target)
    logger.info("Ingestion complete ✓")
    return vs


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest medical documents into vector DB")
    parser.add_argument("--dir",   type=str, default=None, help="Documents directory path")
    parser.add_argument("--file",  type=str, default=None, help="Single PDF/TXT file path")
    parser.add_argument("--reset", action="store_true",    help="Clear DB before ingestion")
    parser.add_argument("--db",    type=str, default=None, choices=["pinecone", "chroma"],
                        help="Override VECTOR_DB env var")
    args = parser.parse_args()

    run_ingestion(
        documents_dir=Path(args.dir) if args.dir else None,
        single_file=args.file,
        reset=args.reset,
        db=args.db,
    )
