"""
embeddings.py — Multi-Provider Embedding Module
================================================
Supports three embedding backends, switchable via EMBEDDING_PROVIDER env var:

  PROVIDER         MODEL                        DIM    SPEED   QUALITY
  ──────────────────────────────────────────────────────────────────────
  onnx  (default)  all-MiniLM-L6-v2 (ONNX)     384    ★★★★★   ★★★
  spacy            en_core_web_lg (GloVe)        300    ★★★★    ★★
  bert             bert-base-uncased (HF)        768    ★★★     ★★★★
  biobert          dmis-lab/biobert-base-cased   768    ★★★     ★★★★★

Usage in .env:
    EMBEDDING_PROVIDER=onnx          # default — no extra install
    EMBEDDING_PROVIDER=spacy         # pip install spacy + python -m spacy download en_core_web_lg
    EMBEDDING_PROVIDER=bert          # pip install transformers torch
    EMBEDDING_PROVIDER=biobert       # pip install transformers torch (downloads BioBERT ~440MB)

⚠️  IMPORTANT: Changing providers changes vector dimensions.
    Delete chroma_db/ and re-ingest when switching providers.
    Different dimensions are incompatible in the same collection.
"""

import os
import logging
from typing import List

import numpy as np
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


# ── Provider 1: ONNX MiniLM (default, no extra install) ──────────────────────

class ONNXEmbeddings(Embeddings):
    """
    Local ONNX embeddings using ChromaDB's bundled all-MiniLM-L6-v2.

    Dimensions  : 384
    Dependencies: chromadb, onnxruntime (bundled)
    Offline     : Yes — no internet after first load
    Cost        : Free

    Best for: Quick start, no GPU, low memory, offline use.
    """

    def __init__(self):
        try:
            from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2
        except ImportError:
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
        self._fn = ONNXMiniLM_L6_V2()
        logger.info("Embedding provider: ONNX all-MiniLM-L6-v2 (384-dim)")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[float(x) for x in v] for v in self._fn(texts)]

    def embed_query(self, text: str) -> List[float]:
        return [float(x) for x in self._fn([text])[0]]


# ── Provider 2: spaCy (GloVe word vectors, averaged) ─────────────────────────

class SpaCyEmbeddings(Embeddings):
    """
    spaCy document vectors using averaged GloVe word embeddings (en_core_web_lg).

    Dimensions  : 300
    Dependencies: pip install spacy && python -m spacy download en_core_web_lg
    Offline     : Yes — after model download
    Cost        : Free

    How it works:
        Each document is tokenized by spaCy. The embedding is the
        average of the GloVe vectors for all tokens (excluding stopwords
        and punctuation). This is fast and lightweight but less accurate
        than transformer-based methods for semantic similarity.

    Medical variant: Install scispaCy + en_core_sci_lg for biomedical text:
        pip install scispacy
        pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.3/en_core_sci_lg-0.5.3.tar.gz
        Then set SPACY_MODEL=en_core_sci_lg

    Best for: Fast CPU inference, when you want linguistic features alongside
              embeddings (NER, dependency parsing), or on very low-memory systems.
    """

    SPACY_MODEL = os.getenv("SPACY_MODEL", "en_core_web_lg")

    def __init__(self):
        try:
            import spacy
        except ImportError:
            raise ImportError(
                "spaCy is not installed. Run:\n"
                "  pip install spacy\n"
                "  python -m spacy download en_core_web_lg"
            )

        try:
            self._nlp = spacy.load(self.SPACY_MODEL)
        except OSError:
            raise OSError(
                f"spaCy model '{self.SPACY_MODEL}' not found. Run:\n"
                f"  python -m spacy download {self.SPACY_MODEL}"
            )

        # Verify the model has vectors
        if not self._nlp.vocab.vectors.shape[0]:
            raise ValueError(
                f"Model '{self.SPACY_MODEL}' has no word vectors. "
                "Use en_core_web_md or en_core_web_lg (not en_core_web_sm)."
            )

        dim = self._nlp.vocab.vectors.shape[1]
        logger.info(f"Embedding provider: spaCy {self.SPACY_MODEL} ({dim}-dim GloVe vectors)")

    def _embed(self, text: str) -> List[float]:
        """Average token vectors, ignoring stopwords and punctuation."""
        doc = self._nlp(text[:10000])  # Limit to 10k chars
        # Use all tokens with vectors (filter OOV, whitespace, punct)
        tokens = [t for t in doc if t.has_vector and not t.is_punct and not t.is_space]
        if tokens:
            vec = np.mean([t.vector for t in tokens], axis=0)
        else:
            # Fallback to full doc vector if filtering left nothing
            vec = doc.vector
        # L2-normalize for cosine similarity
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return [float(x) for x in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


# ── Provider 3: BERT / BioBERT (HuggingFace Transformers) ────────────────────

class TransformerEmbeddings(Embeddings):
    """
    Transformer-based dense embeddings via HuggingFace (BERT or BioBERT).

    Dimensions  : 768
    Dependencies: pip install transformers torch
    Offline     : Yes — after model download (~440MB for BioBERT)
    Cost        : Free (local inference)

    Model options (set BERT_MODEL_NAME in .env):
      bert-base-uncased                              — General English, 768-dim
      dmis-lab/biobert-base-cased-v1.2               — PubMed + PMC pre-trained (recommended for medical)
      microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract  — PubMed abstracts
      emilyalsentzer/Bio_ClinicalBERT                — Clinical notes (MIMIC-III)

    How it works (Mean Pooling):
        1. Tokenize input with the BERT tokenizer (max 512 tokens)
        2. Run through transformer → get [batch, seq_len, 768] hidden states
        3. Apply attention mask to ignore padding tokens
        4. Mean-pool the last hidden state → [batch, 768] sentence vector
        5. L2-normalize for cosine similarity

    Why mean pooling over [CLS] token?
        The [CLS] token is trained for classification tasks.
        Mean pooling of all token embeddings captures richer semantic content,
        especially for longer clinical sentences.

    Best for: Highest quality semantic search, biomedical domain,
              capturing complex clinical terminology relationships.
    """

    DEFAULT_MODEL = "bert-base-uncased"
    BIOBERT_MODEL = "dmis-lab/biobert-base-cased-v1.2"

    def __init__(self, model_name: str = None):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModel
        except ImportError:
            raise ImportError(
                "Transformers/PyTorch not installed. Run:\n"
                "  pip install transformers torch"
            )

        self._torch = torch
        self._model_name = (
            model_name
            or os.getenv("BERT_MODEL_NAME", self.DEFAULT_MODEL)
        )

        logger.info(f"Loading transformer model: {self._model_name} (may download ~440MB on first run)…")
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        self._model = AutoModel.from_pretrained(self._model_name)
        self._model.eval()

        # Use GPU if available
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model.to(self._device)
        logger.info(f"Embedding provider: {self._model_name} (768-dim, device={self._device})")

    def _mean_pool(self, model_output, attention_mask) -> "np.ndarray":
        """
        Mean-pool token embeddings, respecting attention mask (ignoring padding).
        """
        token_embeddings = model_output.last_hidden_state  # [batch, seq, 768]
        # Expand mask to same shape as embeddings
        input_mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        # Sum embeddings where mask=1, then divide by number of real tokens
        sum_embeddings = (token_embeddings * input_mask).sum(dim=1)
        sum_mask = input_mask.sum(dim=1).clamp(min=1e-9)
        pooled = sum_embeddings / sum_mask  # [batch, 768]
        return pooled.cpu().numpy()

    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts, handling long inputs by truncation."""
        import torch

        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {k: v.to(self._device) for k, v in encoded.items()}

        with torch.no_grad():
            output = self._model(**encoded)

        pooled = self._mean_pool(output, encoded["attention_mask"])  # [batch, 768]

        # L2-normalize
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        pooled = pooled / norms

        return [[float(x) for x in vec] for vec in pooled]

    def embed_documents(self, texts: List[str], batch_size: int = 8) -> List[List[float]]:
        """Embed documents in batches to avoid OOM on CPU."""
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            results.extend(self._embed_batch(batch))
        return results

    def embed_query(self, text: str) -> List[float]:
        return self._embed_batch([text])[0]


# ── Factory Function ──────────────────────────────────────────────────────────

def get_embeddings(provider: str = None) -> Embeddings:
    """
    Factory — returns the correct embedding class based on EMBEDDING_PROVIDER.

    Args:
        provider: Override; if None, reads EMBEDDING_PROVIDER from environment.

    Returns:
        An Embeddings instance ready to embed documents and queries.

    Raises:
        ValueError: If provider name is unrecognized.

    ⚠️ WARNING: Switching providers after ingestion is incompatible.
       Vector dimensions differ (ONNX=384, spaCy=300, BERT=768).
       Always delete chroma_db/ and re-ingest when changing providers.
    """
    p = (provider or os.getenv("EMBEDDING_PROVIDER", "onnx")).lower().strip()

    if p == "onnx":
        return ONNXEmbeddings()

    elif p == "spacy":
        return SpaCyEmbeddings()

    elif p in ("bert", "transformer"):
        return TransformerEmbeddings()

    elif p in ("biobert", "bio_bert"):
        return TransformerEmbeddings(model_name="dmis-lab/biobert-base-cased-v1.2")

    elif p == "pubmedbert":
        return TransformerEmbeddings(
            model_name="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"
        )

    elif p == "clinicalbert":
        return TransformerEmbeddings(model_name="emilyalsentzer/Bio_ClinicalBERT")

    else:
        raise ValueError(
            f"Unknown EMBEDDING_PROVIDER: '{p}'. "
            "Choose from: onnx, spacy, bert, biobert, pubmedbert, clinicalbert"
        )


# ── Embedding Comparison Utility ──────────────────────────────────────────────

def compare_providers(text: str = "The patient presents with acute myocardial infarction.") -> dict:
    """
    Quick benchmark: compare embeddings from all installed providers.
    Useful for choosing the right provider for your use case.

    Usage:
        python -c "from src.embeddings import compare_providers; compare_providers()"
    """
    results = {}
    providers = ["onnx", "spacy", "bert"]

    for p in providers:
        try:
            emb = get_embeddings(p)
            vec = emb.embed_query(text)
            results[p] = {
                "dimensions": len(vec),
                "norm": round(float(np.linalg.norm(vec)), 4),
                "sample_values": [round(v, 4) for v in vec[:3]],
                "status": "OK",
            }
            print(f"  ✓ {p:12s} {len(vec):4d}-dim  norm={results[p]['norm']:.4f}")
        except Exception as e:
            results[p] = {"status": f"Error: {e}"}
            print(f"  ✗ {p:12s} Not available: {e}")

    return results


if __name__ == "__main__":
    print(f"\nTesting EMBEDDING_PROVIDER='{os.getenv('EMBEDDING_PROVIDER', 'onnx')}'")
    print("-" * 50)
    emb = get_embeddings()
    sample = "What are the diagnostic criteria for Type 2 diabetes?"
    vec = emb.embed_query(sample)
    print(f"Query: '{sample}'")
    print(f"Vector: {len(vec)}-dim, norm={np.linalg.norm(vec):.4f}, first 5 values: {[round(v,4) for v in vec[:5]]}")
