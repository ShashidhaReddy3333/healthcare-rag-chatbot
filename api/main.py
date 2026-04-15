"""
api/main.py — FastAPI Backend for Healthcare RAG Chatbot
=========================================================
Endpoints:
    GET  /                  → Serves the React frontend (index.html)
    GET  /api/health        → Health check
    GET  /api/ready         → Check if vector store is populated
    GET  /api/stats         → Vector store statistics
    POST /api/chat          → Ask a question, get answer + sources
    POST /api/ingest        → Upload and ingest a PDF file

Run with:
    uvicorn api.main:app --reload --port 8000
"""

import os
import sys
import logging
import tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Healthcare RAG Chatbot API",
    description="RAG-powered Q&A over medical guidelines and clinical protocols",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global state ──────────────────────────────────────────────────────────────
_vectorstore = None
_rag_chain = None


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        from src.vectorstore import load_vectorstore, is_vectorstore_ready
        if is_vectorstore_ready():
            _vectorstore = load_vectorstore()
    return _vectorstore


def get_chain(k: int = 5, use_mmr: bool = True):
    """Return (or rebuild) the RAG chain."""
    global _rag_chain
    vs = get_vectorstore()
    if vs is None:
        return None
    if _rag_chain is None:
        from src.chain import build_rag_chain
        _rag_chain = build_rag_chain(vs, k=k, use_mmr=use_mmr)
    return _rag_chain


# ── Pydantic Schemas ──────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str           # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    question: str
    chat_history: Optional[List[ChatMessage]] = []
    k: Optional[int] = 5
    use_mmr: Optional[bool] = True


class SourceItem(BaseModel):
    source: str
    page: int
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceItem]


class StatsResponse(BaseModel):
    total_chunks: int
    sources: List[str]
    ready: bool


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "Healthcare RAG Chatbot"}


@app.get("/api/ready")
async def ready():
    from src.vectorstore import is_vectorstore_ready
    ready = is_vectorstore_ready()
    if not ready:
        # Auto-ingest sample documents on first run
        try:
            logger.info("Vector store empty — running initial ingestion...")
            from src.ingestion import run_ingestion
            run_ingestion()
            ready = is_vectorstore_ready()
            # Reset cached vectorstore so it reloads
            global _vectorstore, _rag_chain
            _vectorstore = None
            _rag_chain = None
        except Exception as e:
            logger.error(f"Auto-ingestion failed: {e}")
    return {"ready": ready}


@app.get("/api/stats", response_model=StatsResponse)
async def stats():
    vs = get_vectorstore()
    if vs is None:
        return StatsResponse(total_chunks=0, sources=[], ready=False)
    from src.vectorstore import get_collection_stats
    s = get_collection_stats(vs)
    return StatsResponse(
        total_chunks=s["total_chunks"],
        sources=s["sources"],
        ready=True,
    )


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    chain = get_chain(k=req.k, use_mmr=req.use_mmr)

    if chain is None:
        raise HTTPException(
            status_code=503,
            detail="Knowledge base not ready. Call GET /api/ready first to trigger ingestion.",
        )

    from src.chain import ask

    history = [{"role": m.role, "content": m.content} for m in (req.chat_history or [])]

    try:
        result = ask(chain, question=req.question, chat_history=history)
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    sources = [
        SourceItem(
            source=s.get("source", "Unknown"),
            page=s.get("page", 0),
            snippet=s.get("snippet", ""),
        )
        for s in result.get("sources", [])
    ]

    return ChatResponse(answer=result["answer"], sources=sources)


@app.post("/api/ingest")
async def ingest_file(file: UploadFile = File(...)):
    """Upload a PDF and add it to the knowledge base."""
    if not file.filename.lower().endswith((".pdf", ".txt")):
        raise HTTPException(status_code=400, detail="Only PDF and TXT files are supported.")

    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        from src.ingestion import load_single_file, add_to_vectorstore
        docs = load_single_file(tmp_path)
        for doc in docs:
            doc.metadata["source"] = file.filename
        add_to_vectorstore(docs)

        # Reset cached chain so it uses updated vectorstore
        global _vectorstore, _rag_chain
        _vectorstore = None
        _rag_chain = None

        logger.info(f"Ingested {file.filename} — {len(docs)} document(s) added.")
        return {"message": f"Successfully ingested '{file.filename}'", "chunks_added": len(docs)}

    except Exception as e:
        logger.error(f"Ingestion error for {file.filename}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)


# ── Serve React frontend ───────────────────────────────────────────────────────
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

if FRONTEND_DIR.exists():
    @app.get("/", include_in_schema=False)
    async def serve_frontend():
        return FileResponse(FRONTEND_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
