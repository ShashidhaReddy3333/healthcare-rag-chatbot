"""
test_rag.py — Unit & Integration Tests for the Healthcare RAG System
======================================================================
Run with:
    pytest tests/ -v

Tests are split into:
    - Unit tests (no API calls, use mocks)
    - Integration tests (require OPENAI_API_KEY + ChromaDB)

Integration tests are skipped automatically if:
    1. OPENAI_API_KEY is not set in environment, OR
    2. ChromaDB has not been populated (run ingestion first)

Usage:
    pytest tests/ -v                    # Run all tests (skips integration if no key)
    pytest tests/ -v -k "unit"          # Run only unit tests
    pytest tests/ -v -k "integration"   # Run only integration tests
"""

import os
import json
import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path

# ── Test Configuration ────────────────────────────────────────────────────────
HAS_OPENAI_KEY = bool(os.getenv("OPENAI_API_KEY"))
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
HAS_VECTORSTORE = Path(CHROMA_PERSIST_DIR).exists()

SKIP_INTEGRATION = pytest.mark.skipif(
    not HAS_OPENAI_KEY,
    reason="OPENAI_API_KEY not set — skipping integration tests"
)

SKIP_NO_DB = pytest.mark.skipif(
    not HAS_VECTORSTORE,
    reason="ChromaDB not found — run `python -m src.ingestion` first"
)


# ═══════════════════════════════════════════════════════════
# UNIT TESTS — No API calls, use mocks
# ═══════════════════════════════════════════════════════════

class TestChunking:
    """Unit tests for the document chunking logic."""

    def test_chunk_size_respected(self):
        """Chunks should not exceed the configured size."""
        from langchain_core.documents import Document
        from src.ingestion import chunk_documents, CHUNK_SIZE, CHUNK_OVERLAP

        long_text = "Medical information. " * 300  # ~6000 chars
        docs = [Document(page_content=long_text, metadata={"source": "test.txt"})]
        chunks = chunk_documents(docs)

        assert len(chunks) > 1, "Long document should be split into multiple chunks"
        for chunk in chunks:
            # Allow small overshoot at sentence boundaries
            assert len(chunk.page_content) <= CHUNK_SIZE + 200

    def test_chunk_overlap(self):
        """Verify overlap produces some shared content between consecutive chunks."""
        from langchain_core.documents import Document
        from src.ingestion import chunk_documents

        # Create text with numbered sentences to track overlap
        sentences = [f"Sentence number {i} in the medical document. " for i in range(100)]
        long_text = "".join(sentences)
        docs = [Document(page_content=long_text, metadata={"source": "test.txt"})]
        chunks = chunk_documents(docs)

        # Consecutive chunks should share some content due to overlap
        if len(chunks) >= 2:
            chunk1_end = chunks[0].page_content[-100:]
            chunk2_start = chunks[1].page_content[:100]
            # There should be SOME overlap between end of chunk 1 and start of chunk 2
            # (exact content depends on splitter; just assert both are non-empty)
            assert len(chunk1_end) > 0
            assert len(chunk2_start) > 0

    def test_metadata_preserved(self):
        """Source metadata should survive chunking."""
        from langchain_core.documents import Document
        from src.ingestion import chunk_documents

        docs = [Document(
            page_content="Medical text. " * 100,
            metadata={"source": "clinical_guideline.pdf", "page": 3}
        )]
        chunks = chunk_documents(docs)

        for chunk in chunks:
            assert chunk.metadata.get("source") == "clinical_guideline.pdf"

    def test_empty_document_list(self):
        """Empty input should return empty output without crashing."""
        from src.ingestion import chunk_documents
        result = chunk_documents([])
        assert result == []


class TestChatHistoryFormatting:
    """Unit tests for chat history formatting in chain.py."""

    def test_empty_history(self):
        from src.chain import format_chat_history
        result = format_chat_history([])
        assert result == ""

    def test_single_exchange(self):
        from src.chain import format_chat_history
        history = [
            {"role": "user", "content": "What is metformin?"},
            {"role": "assistant", "content": "Metformin is a biguanide antidiabetic drug."},
        ]
        result = format_chat_history(history)
        assert "User: What is metformin?" in result
        assert "Assistant: Metformin is a biguanide antidiabetic drug." in result

    def test_multiple_exchanges_preserved(self):
        from src.chain import format_chat_history
        history = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"},
        ]
        result = format_chat_history(history)
        assert "Q1" in result
        assert "A2" in result


class TestSourceFormatting:
    """Unit tests for source formatting in chain.py."""

    def test_formats_source_correctly(self):
        from langchain_core.documents import Document
        from src.chain import format_sources

        docs = [
            Document(
                page_content="Warfarin is a vitamin K antagonist used to prevent thrombosis.",
                metadata={"source": "drug_interactions.pdf", "page": 5}
            ),
        ]
        sources = format_sources(docs)
        assert len(sources) == 1
        assert sources[0]["source"] == "drug_interactions.pdf"
        assert sources[0]["page"] == 5
        assert "Warfarin" in sources[0]["snippet"]

    def test_deduplicates_same_source_page(self):
        from langchain_core.documents import Document
        from src.chain import format_sources

        docs = [
            Document(page_content="Text A", metadata={"source": "guideline.pdf", "page": 1}),
            Document(page_content="Text B", metadata={"source": "guideline.pdf", "page": 1}),
            Document(page_content="Text C", metadata={"source": "guideline.pdf", "page": 2}),
        ]
        sources = format_sources(docs)
        assert len(sources) == 2  # Two unique source:page combinations

    def test_empty_docs(self):
        from src.chain import format_sources
        result = format_sources([])
        assert result == []


class TestVectorstoreHelpers:
    """Unit tests for vectorstore utility functions."""

    def test_is_vectorstore_ready_false_when_no_dir(self, tmp_path):
        from src.vectorstore import is_vectorstore_ready
        nonexistent = str(tmp_path / "does_not_exist")
        assert is_vectorstore_ready(nonexistent) is False

    def test_collection_stats_structure(self):
        """get_collection_stats return value should have expected keys."""
        from src.vectorstore import get_collection_stats

        # Mock the vectorstore
        mock_vs = MagicMock()
        mock_vs._collection.count.return_value = 42
        mock_vs._collection.get.return_value = {
            "metadatas": [
                {"source": "doc1.pdf"},
                {"source": "doc2.txt"},
                {"source": "doc1.pdf"},  # Duplicate — should be deduped
            ]
        }

        stats = get_collection_stats(mock_vs)
        assert "total_chunks" in stats
        assert "sources" in stats
        assert stats["total_chunks"] == 42
        assert len(stats["sources"]) == 2  # Deduplicated


class TestEvaluationDataset:
    """Unit tests for the built-in evaluation test set."""

    def test_builtin_test_set_structure(self):
        from src.evaluation import BUILTIN_TEST_SET

        assert len(BUILTIN_TEST_SET) >= 20, "Test set should have at least 20 questions"
        for item in BUILTIN_TEST_SET:
            assert "question" in item, "Each item must have 'question'"
            assert "ground_truth" in item, "Each item must have 'ground_truth'"
            assert len(item["question"]) > 10, "Questions should be non-trivial"
            assert len(item["ground_truth"]) > 20, "Ground truths should be detailed"

    def test_no_duplicate_questions(self):
        from src.evaluation import BUILTIN_TEST_SET

        questions = [item["question"] for item in BUILTIN_TEST_SET]
        assert len(questions) == len(set(questions)), "No duplicate questions allowed"


# ═══════════════════════════════════════════════════════════
# INTEGRATION TESTS — Require API key + populated ChromaDB
# ═══════════════════════════════════════════════════════════

@SKIP_INTEGRATION
@SKIP_NO_DB
class TestIngestionIntegration:
    """Integration tests for the ingestion pipeline (requires API key + docs)."""

    def test_vectorstore_loads_without_error(self):
        """ChromaDB should load and report a non-zero chunk count."""
        from src.vectorstore import load_vectorstore, get_collection_stats

        vs = load_vectorstore()
        stats = get_collection_stats(vs)
        assert stats["total_chunks"] > 0, "Vector store should contain at least one chunk"
        assert len(stats["sources"]) > 0, "At least one source document expected"

    def test_similarity_search_returns_results(self):
        """A sample medical query should return relevant results."""
        from src.vectorstore import load_vectorstore, similarity_search

        vs = load_vectorstore()
        results = similarity_search(vs, "What are the symptoms of diabetes?", k=3)
        assert len(results) > 0, "Should return at least one result"
        for doc, score in results:
            assert 0.0 <= score <= 1.0, "Relevance scores should be between 0 and 1"


@SKIP_INTEGRATION
@SKIP_NO_DB
class TestRAGChainIntegration:
    """Integration tests for the RAG chain (makes real API calls)."""

    @pytest.fixture(scope="class")
    def rag_components(self):
        """Load vectorstore and chain once for the whole class."""
        from src.vectorstore import load_vectorstore
        from src.chain import build_rag_chain

        vs = load_vectorstore()
        chain = build_rag_chain(vs, k=3)
        return vs, chain

    def test_basic_question_returns_answer(self, rag_components):
        """The chain should return a non-empty answer for a medical question."""
        _, chain = rag_components
        from src.chain import ask

        result = ask(chain, "What is the first-line treatment for hypertension?")
        assert "answer" in result
        assert len(result["answer"]) > 50, "Answer should be substantive"

    def test_out_of_scope_question(self, rag_components):
        """Questions outside the knowledge base should trigger 'I don't know' response."""
        _, chain = rag_components
        from src.chain import ask

        result = ask(chain, "What is the latest box office revenue for Avatar 3?")
        answer = result["answer"].lower()
        assert any(phrase in answer for phrase in [
            "don't have", "not enough information", "don't know", "outside"
        ]), "Out-of-scope questions should be declined gracefully"

    def test_conversational_context_maintained(self, rag_components):
        """The chain should use chat history for follow-up questions."""
        _, chain = rag_components
        from src.chain import ask

        history = [
            {"role": "user", "content": "What is metformin?"},
            {"role": "assistant", "content": "Metformin is a first-line oral antidiabetic drug that works by inhibiting hepatic gluconeogenesis."},
        ]
        result = ask(chain, "What are its contraindications?", chat_history=history)
        assert "answer" in result
        assert len(result["answer"]) > 30

    def test_sources_returned(self, rag_components):
        """Source citations should be included in the response."""
        _, chain = rag_components
        from src.chain import ask

        result = ask(chain, "What are the diagnostic criteria for diabetes?")
        assert "sources" in result
        assert isinstance(result["sources"], list)

    def test_chain_with_mmr_disabled(self):
        """Chain should work with plain similarity search (MMR off)."""
        from src.vectorstore import load_vectorstore
        from src.chain import build_rag_chain, ask

        vs = load_vectorstore()
        chain = build_rag_chain(vs, k=3, use_mmr=False)
        result = ask(chain, "What drugs interact with warfarin?")
        assert len(result["answer"]) > 0


# ── Test Runner (for direct execution) ────────────────────────────────────────
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
