# ── Healthcare RAG Chatbot — Dockerfile ───────────────────────────────────────
# Multi-stage build: keeps the final image lean

FROM python:3.11-slim AS base

# Prevent .pyc files and enable unbuffered logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# ── System dependencies ────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ────────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# ── Application code ───────────────────────────────────────────────────────────
COPY src/ ./src/
COPY api/ ./api/
COPY frontend/ ./frontend/
COPY data/ ./data/

# Create directory for ChromaDB persistence
RUN mkdir -p /app/chroma_db

# ── Run ingestion on container start (if ChromaDB is empty) ───────────────────
# Then start the Streamlit app
# Note: OPENAI_API_KEY must be provided at runtime via docker-compose or --env-file

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl --fail http://localhost:8000/api/health || exit 1

# Start FastAPI server (auto-ingests on first request to /api/ready)
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
