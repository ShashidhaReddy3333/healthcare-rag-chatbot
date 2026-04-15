"""
chain.py — RAG Chain with Conversational Memory (LCEL, LangChain 1.x)
======================================================================
Builds the end-to-end RAG pipeline using LangChain Expression Language (LCEL):
    1. Retriever pulls relevant chunks from ChromaDB
    2. Prompt instructs the LLM to answer strictly from context
    3. Chat history passed in manually (last N exchanges)
    4. Returns the answer + source documents used

Usage:
    from src.chain import build_rag_chain, ask
    chain = build_rag_chain(vectorstore)
    result = ask(chain, "What are the symptoms of type 2 diabetes?")
    print(result["answer"])
    print(result["sources"])
"""

import os
import logging
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

load_dotenv()

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
LLM_TEMPERATURE = 0.0          # Deterministic for medical accuracy
MEMORY_WINDOW_K = 5            # Number of past exchanges to remember

# ── System Prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
You are a knowledgeable medical assistant that helps healthcare professionals \
and patients understand medical guidelines, drug interactions, and clinical protocols.

INSTRUCTIONS:
1. Answer ONLY based on the provided context from medical documents.
2. If the context does not contain enough information to answer the question, \
   say "I don't have enough information in my knowledge base to answer this. \
   Please consult a licensed healthcare professional."
3. Always cite the source document(s) at the end of your answer using this format:
   📄 Source: [filename, page X]
4. Be precise and factual. Do not speculate or invent information.
5. If the question involves a potential medical emergency, always advise the \
   user to seek immediate professional medical help.
6. Use clear, accessible language while maintaining medical accuracy.

CONTEXT FROM MEDICAL DOCUMENTS:
{context}

CONVERSATION HISTORY:
{chat_history}
"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_llm() -> ChatGoogleGenerativeAI:
    """Return the Gemini LLM."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("GOOGLE_API_KEY is not set. Check your .env file.")
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        google_api_key=api_key,
    )


def build_prompt() -> ChatPromptTemplate:
    """Build the RAG chat prompt template."""
    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
    ])


def format_docs(docs: List[Document]) -> str:
    """Format retrieved documents into a string with source labels for the prompt."""
    formatted = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", 0)
        formatted.append(
            f"[Document {i} — {source}, page {page + 1}]\n{doc.page_content}"
        )
    return "\n\n".join(formatted)


# ── Chain Builder (LCEL) ──────────────────────────────────────────────────────

class RAGChain:
    """
    Simple LCEL-based RAG chain. Behaves like a callable:
        result = chain.invoke({"input": "...", "chat_history": "..."})
        # result has keys: "answer" and "context"
    """

    def __init__(self, retriever, llm, prompt):
        self.retriever = retriever
        self.llm = llm
        self.prompt = prompt
        self.parser = StrOutputParser()

    def invoke(self, inputs: Dict[str, str]) -> Dict[str, Any]:
        question = inputs["input"]
        chat_history = inputs.get("chat_history", "")

        # 1. Retrieve relevant documents
        retrieved_docs = self.retriever.invoke(question)

        # 2. Format them into the prompt
        context_str = format_docs(retrieved_docs)

        # 3. Generate answer
        prompt_value = self.prompt.invoke({
            "input": question,
            "context": context_str,
            "chat_history": chat_history,
        })
        answer = self.parser.invoke(self.llm.invoke(prompt_value))

        return {
            "answer": answer,
            "context": retrieved_docs,
        }


def build_rag_chain(vectorstore, k: int = 5, use_mmr: bool = True) -> RAGChain:
    """
    Assemble the full RAG chain.

    Args:
        vectorstore: Loaded Chroma vector store.
        k: Number of chunks to retrieve per query.
        use_mmr: Use Maximal Marginal Relevance for diverse retrieval.
    Returns:
        RAGChain instance.
    """
    llm = get_llm()
    prompt = build_prompt()

    # Build retriever with MMR for result diversity
    search_type = "mmr" if use_mmr else "similarity"
    search_kwargs = {"k": k}
    if use_mmr:
        search_kwargs.update({"fetch_k": 20, "lambda_mult": 0.5})

    retriever = vectorstore.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs,
    )

    logger.info(f"RAG chain built (model={LLM_MODEL}, k={k}, mmr={use_mmr})")
    return RAGChain(retriever=retriever, llm=llm, prompt=prompt)


# ── Chat History & Source Formatting ──────────────────────────────────────────

def format_chat_history(history: List[Dict[str, str]]) -> str:
    """
    Format the chat history list into a readable string for the prompt.
    """
    if not history:
        return ""
    lines = []
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def format_sources(source_docs: List[Document]) -> List[Dict[str, Any]]:
    """
    Extract source metadata from retrieved documents.
    """
    sources = []
    seen = set()
    for doc in source_docs:
        meta = doc.metadata
        source = meta.get("source", "Unknown")
        page = meta.get("page", 0)
        key = f"{source}::{page}"
        if key not in seen:
            seen.add(key)
            sources.append({
                "source": source,
                "page": page,
                "snippet": doc.page_content[:300].strip(),
            })
    return sources


def ask(
    chain: RAGChain,
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Ask a question using the RAG chain.

    Returns dict with keys: "answer", "sources", "context".
    """
    chat_history = chat_history or []
    formatted_history = format_chat_history(
        chat_history[-MEMORY_WINDOW_K * 2:]  # Keep last N exchanges
    )

    result = chain.invoke({
        "input": question,
        "chat_history": formatted_history,
    })

    answer = result.get("answer", "No answer generated.")
    source_docs = result.get("context", [])

    return {
        "answer": answer,
        "sources": format_sources(source_docs),
        "context": source_docs,
    }
