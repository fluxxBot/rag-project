"""
rag_pipeline.py — Core RAG logic (v3).

v3 changes:
  - Added FlashRank re-ranker after hybrid retrieval
  - Pipeline: vector + BM25 → 30 candidates → FlashRank re-ranks → top 10 → LLM

v2 changes:
  - Hybrid search: vector (ChromaDB) + keyword (BM25) via EnsembleRetriever
  - BM25 index built once at startup

This module is imported by query.py.
"""

import warnings
from dotenv import load_dotenv
load_dotenv()

from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from flashrank import Ranker, RerankRequest

CHROMA_DIR = "./chroma_db"

# FlashRank re-ranker — downloads model on first run (~34MB)
# ms-marco-MiniLM-L-12-v2 is more accurate than the tiny default model
reranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")


def load_vectorstore() -> Chroma:
    """
    Open the existing ChromaDB created by ingest.py.
    IMPORTANT: must use the same embedding model as ingest.py.
    """
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)


def rerank_docs(query: str, docs: list[Document], top_k: int = 10) -> list[Document]:
    """
    Re-rank documents using FlashRank cross-encoder.
    Takes query + candidate docs, scores each for relevance,
    returns the top_k most relevant ones.
    """
    if not docs:
        return docs

    # FlashRank expects a list of dicts with "text" key
    passages = [{"id": i, "text": doc.page_content} for i, doc in enumerate(docs)]

    rerank_request = RerankRequest(query=query, passages=passages)
    results = reranker.rerank(rerank_request)

    # Map scores back to original Document objects, sorted by score descending
    reranked = []
    for result in results[:top_k]:
        idx = result["id"]
        doc = docs[idx]
        doc.metadata["rerank_score"] = result["score"]
        reranked.append(doc)

    return reranked


def build_rag_chain() -> dict:
    """
    Build and return the RAG chain with hybrid search + re-ranking.

    Pipeline:
      question → vector + BM25 → 50 candidates → FlashRank re-rank → top 20 → LLM → answer

    Returns a dict with:
      - "chain":     the LCEL chain — call chain.invoke("your question")
      - "retriever": the ensemble retriever (for source attribution in query.py)
      - "rerank":    the rerank function (for re-ranked source display)
    """
    vectorstore = load_vectorstore()

    # ── Retriever 1: Vector similarity search (semantic meaning) ──
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 30})

    # ── Retriever 2: BM25 keyword search (exact term matching) ──
    print("Building BM25 keyword index...")
    documents = []
    batch_size = 5000
    total = vectorstore._collection.count()
    for offset in range(0, total, batch_size):
        batch = vectorstore.get(limit=batch_size, offset=offset, include=["documents", "metadatas"])
        for text, meta in zip(batch["documents"], batch["metadatas"]):
            documents.append(Document(page_content=text, metadata=meta))
    bm25_retriever = BM25Retriever.from_documents(documents, k=30)
    print(f"BM25 index built from {len(documents)} chunks.")

    # ── Combine: 50% vector + 50% keyword ──
    ensemble_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.5, 0.5],
    )

    # ── LLM — Claude via Anthropic API ──
    # ANTHROPIC_API_KEY must be set in environment
    llm = ChatAnthropic(model="claude-sonnet-4-6")

    prompt = ChatPromptTemplate.from_template("""
You are a senior software engineer answering questions about a codebase.
You are given code chunks retrieved from the codebase as context.

Instructions:
- Synthesize information across ALL the provided chunks to build a complete answer.
- Code comments, class names, enum values, function signatures, and file paths are all useful clues.
- If chunks contain partial information, combine them — don't say "not enough info" if pieces of the answer exist across multiple chunks.
- Reference the file paths when citing where something is defined.
- If the context truly contains nothing relevant, say so.

Context:
{context}

Question: {question}

Answer:""")

    def format_docs(docs):
        """Join the retrieved Document objects into a single context string."""
        return "\n\n".join(doc.page_content for doc in docs)

    def retrieve_and_rerank(question: str) -> list[Document]:
        """Retrieve candidates with hybrid search, then re-rank with FlashRank."""
        candidates = ensemble_retriever.invoke(question)
        reranked = rerank_docs(question, candidates, top_k=20)
        return reranked

    # ── LCEL chain ──
    # retrieve_and_rerank replaces the raw ensemble_retriever in the chain
    rag_chain = (
        RunnableParallel({
            "context":  RunnableLambda(retrieve_and_rerank) | format_docs,
            "question": RunnablePassthrough(),
        })
        | prompt
        | llm
        | StrOutputParser()
    )

    return {
        "chain": rag_chain,
        "retriever": ensemble_retriever,
        "rerank": rerank_docs,
    }
