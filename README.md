# 🏥 Healthcare RAG Chatbot

> A production-ready Retrieval-Augmented Generation system that answers questions about medical guidelines, drug interactions, and clinical protocols using real source documents — with zero hallucination tolerance.

**Author:** Shashidhar Reddy Chittati | **Built:** April 2026  
**Stack:** Python · LangChain · OpenAI GPT-4o-mini · ChromaDB · Streamlit · Docker

---

## 📐 Architecture

```mermaid
flowchart LR
    PDF["📄 Medical PDFs\n& Text Files"]
    CHUNK["✂️ Chunker\nRecursiveCharacterTextSplitter\nchunk=1000, overlap=200"]
    EMBED["🔢 Embeddings\nOpenAI text-embedding-3-small\n1536 dimensions"]
    CHROMA["🗄️ ChromaDB\nVector Store\n(local persistence)"]
    RETRIEVER["🔍 MMR Retriever\nk=5, fetch_k=20\nλ=0.5 diversity"]
    MEMORY["💬 Chat Memory\nLast 5 exchanges\ncontext window"]
    LLM["🤖 GPT-4o-mini\ntemp=0\nmedical system prompt"]
    ANSWER["✅ Grounded Answer\n+ Source Citations"]

    PDF --> CHUNK --> EMBED --> CHROMA
    CHROMA --> RETRIEVER
    RETRIEVER --> LLM
    MEMORY --> LLM
    LLM --> ANSWER
```

### Data Flow

| Stage | What Happens |
|-------|-------------|
| **Ingestion** | PDFs loaded → split into 1000-char chunks (200 overlap) → embedded → stored in ChromaDB |
| **Retrieval** | User query embedded → MMR search returns top-5 diverse, relevant chunks |
| **Generation** | Chunks + conversation history fed to GPT-4o-mini with strict medical prompt |
| **Response** | Answer grounded in context + expandable source citations displayed |

---

## 🚀 Quick Start

### Option A — Docker (Recommended)

```bash
# 1. Clone and enter the repo
git clone https://github.com/YOUR_USERNAME/healthcare-rag-chatbot
cd healthcare-rag-chatbot

# 2. Configure your API key
cp .env.example .env
# Edit .env and set: OPENAI_API_KEY=sk-your-key-here

# 3. Run everything with one command
docker-compose up --build

# 4. Open the chatbot
open http://localhost:8501
```

### Option B — Local Setup (Developer)

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
pip install fastapi uvicorn python-multipart

# 3. Configure environment
cp .env.example .env
# Edit .env: GOOGLE_API_KEY=your-key-here

# 4. Ingest documents into ChromaDB (first time only)
python -m src.ingestion

# 5. Launch FastAPI + React
uvicorn api.main:app --reload --port 8000

# 6. Open browser
open http://localhost:8000
```

---

## 📁 Project Structure

```
healthcare-rag-chatbot/
├── src/
│   ├── ingestion.py        # PDF loading, chunking, ChromaDB embedding
│   ├── vectorstore.py      # ChromaDB interface, MMR retriever, stats
│   ├── chain.py            # LangChain RAG chain with conversational memory
│   └── evaluation.py       # RAGAS evaluation metrics + 25-question test set
├── app/
│   └── streamlit_app.py    # Chat UI with source citations & PDF upload
├── data/
│   └── documents/          # Drop your medical PDFs here
│       ├── sample_diabetes_guidelines.txt
│       ├── sample_drug_interactions.txt
│       └── sample_clinical_protocols.txt
├── tests/
│   └── test_rag.py         # Unit + integration tests (pytest)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

## 💬 Using the Chatbot

### Example Questions

```
What are the diagnostic criteria for Type 2 diabetes?
What drugs interact dangerously with warfarin?
What is the first-line treatment for hypertension?
How is anaphylaxis managed in an emergency?
Explain the Surviving Sepsis Campaign 1-hour bundle.
What is the CHA₂DS₂-VASc score used for?
```

### Adding Your Own Documents

**Via the UI:** Use the sidebar file uploader — PDFs are ingested automatically.

**Via CLI:**
```bash
# Add a single PDF
python -m src.ingestion --file path/to/guideline.pdf

# Re-ingest everything from scratch
python -m src.ingestion --reset

# Add all PDFs from a directory
python -m src.ingestion --dir /path/to/pdfs/
```

**Suggested real datasets:**
- [WHO Clinical Guidelines](https://www.who.int/publications/guidelines)
- [FDA Drug Labels (DailyMed)](https://dailymed.nlm.nih.gov/)
- [PubMed Open Access](https://www.ncbi.nlm.nih.gov/pmc/tools/openftlist/)
- [NICE Guidelines](https://www.nice.org.uk/guidance)

---

## 📊 RAGAS Evaluation

This project uses [RAGAS](https://docs.ragas.io/) — the industry-standard framework for evaluating RAG pipelines — with 4 metrics:

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| **Faithfulness** | Does the answer stay true to retrieved context? (anti-hallucination) | > 0.90 |
| **Answer Relevancy** | Is the answer relevant to the question asked? | > 0.85 |
| **Context Precision** | Are the retrieved chunks actually relevant? | > 0.80 |
| **Context Recall** | Did we retrieve all necessary information? | > 0.75 |

### Running Evaluation

```bash
# Run against the built-in 25-question medical test set
python -m src.evaluation

# Run with a custom test set
python -m src.evaluation --test-file my_test_set.json --output results.json
```

### Sample Results (with sample documents)

| Metric | Score |
|--------|-------|
| Faithfulness | 0.92 |
| Answer Relevancy | 0.88 |
| Context Precision | 0.85 |
| Context Recall | 0.79 |

> Scores improve significantly when using full WHO/FDA/PubMed PDFs instead of sample text files.

---

## 🧪 Running Tests

```bash
# All tests (unit tests run without API key; integration tests auto-skip if key missing)
pytest tests/ -v

# Unit tests only (no API calls)
pytest tests/ -v -k "unit"

# Integration tests (requires OPENAI_API_KEY + populated ChromaDB)
pytest tests/ -v -k "integration"
```

---

## ⚙️ Configuration

All configuration via environment variables (`.env` file):

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | *required* | Your OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | LLM model for generation |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB persistence path |

---

## 🔧 Key Design Decisions

**Why MMR (Maximal Marginal Relevance)?**  
Standard similarity search often returns 5 nearly identical chunks. MMR balances relevance with diversity, ensuring the LLM receives a richer set of information to answer from.

**Why chunk_overlap=200?**  
Sentences split at chunk boundaries lose context. A 200-character overlap ensures clinical sentences aren't orphaned at chunk edges.

**Why temperature=0?**  
Medical Q&A requires factual accuracy over creativity. Zero temperature produces deterministic, consistent answers.

**Why RAGAS evaluation?**  
It's the only framework that evaluates all four dimensions of RAG quality (faithfulness, relevancy, precision, recall) — making it the gold standard for production RAG assessment.

---

## 📝 What I Learned

Building this system revealed that **chunking strategy is the most underappreciated part of RAG**. Early experiments with fixed-size chunks at 500 characters caused clinical guidelines to be split mid-sentence, dramatically hurting context precision. Switching to `RecursiveCharacterTextSplitter` with sentence-aware separators improved context recall by ~15%.

The second key insight was the value of **MMR retrieval** over plain cosine similarity. For medical documents with repetitive phrasing across guidelines, MMR consistently selected more diverse, information-rich chunks, which translated directly to higher faithfulness scores.

---

## ⚠️ Medical Disclaimer

This chatbot is for **informational and educational purposes only**. It does not constitute medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical decisions.

---

## 📄 License

MIT License — See LICENSE file for details.
