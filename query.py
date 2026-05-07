"""
query.py — CLI interface for the RAG pipeline (v3).

Usage:
    python query.py "single question"    # one-shot mode
    python query.py                      # interactive mode (loads once, many queries)

v3 changes:
  - Shows re-ranked chunks with relevance scores from FlashRank
"""

import sys
import warnings

# Suppress noisy deprecation warnings from langchain/pydantic
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

from rag_pipeline import build_rag_chain, rerank_docs


def ask(question: str, chain, retriever, rerank):
    """Run a single question through the pipeline and print results."""
    print(f"\nQuestion: {question}")
    print("-" * 70)

    # Step 1: Retrieve candidates (vector + BM25)
    print("Retrieving candidates (vector + keyword)...")
    candidates = retriever.invoke(question)
    print(f"  {len(candidates)} candidates from hybrid search")

    # Step 2: Re-rank with FlashRank
    print("Re-ranking with FlashRank cross-encoder...")
    source_docs = rerank(question, candidates, top_k=10)
    print(f"  top {len(source_docs)} after re-ranking")

    # Step 3: Generate answer
    print("Generating answer with Claude...\n")
    answer = chain.invoke(question)

    # ── Answer ──
    print("\n" + "=" * 70)
    print("  ANSWER")
    print("=" * 70)
    print()
    print(answer)
    print()

    # ── Source chunks (re-ranked) ──
    print("=" * 70)
    print(f"  SOURCES ({len(source_docs)} chunks, re-ranked by relevance)")
    print("=" * 70)
    for i, doc in enumerate(source_docs, 1):
        source   = doc.metadata.get("source", "unknown")
        src_type = doc.metadata.get("source_type", "unknown")
        score    = doc.metadata.get("rerank_score", 0.0)
        print()
        print(f"  ┌─ [{i}] {src_type}  (relevance: {score:.4f})")
        print(f"  │  {source}")
        print(f"  └{'─' * 60}")
        print()
        print(doc.page_content)
        print()
        if i < len(source_docs):
            print("- " * 35)


def main():
    # Load pipeline once
    print("Loading RAG pipeline...")
    pipeline  = build_rag_chain()
    chain     = pipeline["chain"]
    retriever = pipeline["retriever"]
    rerank    = pipeline["rerank"]
    print("Ready.\n")

    # One-shot mode: question from command line args
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        ask(question, chain, retriever, rerank)
        return

    # Interactive mode: loop until quit
    print("Interactive mode — type your questions below.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            question = input("Ask: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("Bye.")
            break

        ask(question, chain, retriever, rerank)
        print()


if __name__ == "__main__":
    main()
