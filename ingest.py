"""
ingest.py — Phase 1 of the RAG pipeline (v2).

Loads documents from three sources, chunks them with language-aware
splitters, embeds with nomic-embed-text (via Ollama), and stores
everything in ChromaDB.

v2 changes:
  - Language-aware splitting for JS/TS files (function/class boundaries)
  - Markdown-aware splitting for .md files (heading boundaries)
  - Larger chunk sizes (1500 for code, 1000 for everything else)
  - Skips frontend/ folder and .go files

Run this once before querying, and re-run whenever your documents change:
    rm -rf chroma_db/
    python ingest.py
"""

import os
import json
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import (
    PyPDFDirectoryLoader,
    DirectoryLoader,
    TextLoader,
)
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CODEBASE_PATH = os.environ.get("CODEBASE_PATH", "/path/to/your/cloned/repo")  # set via env var or edit here

DOCS_DIR = "data/docs"
CHATS_DIR = "data/chats"
CHROMA_DIR = "./chroma_db"

# Directories to skip entirely during codebase ingestion
EXCLUDED_DIRS = {
    # Version control & environment
    ".git", "node_modules", "__pycache__", ".venv", "rag-env",
    ".mypy_cache", ".pytest_cache",
    # Frontend (Vue, not relevant for backend API questions)
    "frontend",
    # Tests
    "bdd", "__tests__", "test", "tests", "mocks", "__mocks__", "fixtures",
    # Automation & tooling
    "automation", "tools", "infra", "helm-charts",
    # Build output
    "build", "dist", "coverage", ".nyc_output",
}

# File extensions to skip
EXCLUDED_EXTENSIONS = {".go", ".svg"}

# Exact file names to skip
EXCLUDED_FILES = {
    # Lock files
    "pnpm-lock.yaml", "package-lock.json", "yarn.lock",
    # Changelogs
    "CHANGELOG.md", "changelog.md",
    # Config files (linters, formatters, compilers)
    "tsconfig.json", "sonar-project.properties",
    ".gitignore", ".dockerignore", ".foreverignore",
    ".eslintignore", ".jshintignore", ".prettierignore",
}

# File suffixes to skip
EXCLUDED_SUFFIXES = (
    ".test.ts", ".test.js", ".spec.ts", ".spec.js",
    ".feature", ".example", ".sample", ".swcrc",
)

# File name prefixes to skip (linter/formatter configs)
EXCLUDED_PREFIXES = (".eslintrc", ".prettierrc", "jest.config")

# ---------------------------------------------------------------------------
# Splitters — each tuned for its file type
# ---------------------------------------------------------------------------

# JS/TS: splits at function/class/const boundaries before falling back to lines
js_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.JS,
    chunk_size=1500,
    chunk_overlap=200,
)

# Markdown: splits at heading boundaries (# ## ###) before falling back to paragraphs
md_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.MARKDOWN,
    chunk_size=1000,
    chunk_overlap=100,
)

# Generic: for YAML, shell scripts, SQL, and everything else
default_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
)


def get_splitter_for_file(filepath: str) -> RecursiveCharacterTextSplitter:
    """Pick the right splitter based on file extension."""
    ext = Path(filepath).suffix.lower()
    if ext in {".js", ".ts", ".tsx", ".jsx"}:
        return js_splitter
    elif ext == ".md":
        return md_splitter
    else:
        return default_splitter


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_pdf_docs() -> list[Document]:
    """Load all PDFs from data/docs/. Tags each chunk as 'documentation'."""
    if not os.path.exists(DOCS_DIR):
        print(f"  [skip] {DOCS_DIR} not found")
        return []

    loader = PyPDFDirectoryLoader(DOCS_DIR, silent_errors=True)
    docs = loader.load()

    for doc in docs:
        doc.metadata["source_type"] = "documentation"

    print(f"  [docs]  loaded {len(docs)} pages from {DOCS_DIR}/")
    return docs


def load_code_docs() -> list[Document]:
    """
    Load text files from the cloned GitHub repo at CODEBASE_PATH.
    Skips: frontend/ folder, .go files, binary files, and other noisy dirs.
    """
    if CODEBASE_PATH == "/path/to/your/cloned/repo":
        print("  [skip] CODEBASE_PATH is not set — edit ingest.py to point at your repo")
        return []

    if not os.path.exists(CODEBASE_PATH):
        print(f"  [skip] CODEBASE_PATH '{CODEBASE_PATH}' does not exist")
        return []

    loader = DirectoryLoader(
        CODEBASE_PATH,
        glob="**/*",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        silent_errors=True,
        recursive=True,
        show_progress=True,
    )
    all_docs = loader.load()

    # Filter out excluded directories, files, and extensions
    docs = []
    skipped = 0
    for doc in all_docs:
        source = doc.metadata.get("source", "")
        filepath = Path(source)
        parts = filepath.parts
        filename = filepath.name
        ext = filepath.suffix.lower()

        # Skip if any parent directory is in the exclusion list
        if any(excluded in parts for excluded in EXCLUDED_DIRS):
            skipped += 1
            continue
        # Skip excluded file extensions
        if ext in EXCLUDED_EXTENSIONS:
            skipped += 1
            continue
        # Skip excluded file names (lock files, changelogs)
        if filename in EXCLUDED_FILES:
            skipped += 1
            continue
        # Skip test/spec files, feature files, example/sample files
        if filename.endswith(EXCLUDED_SUFFIXES):
            skipped += 1
            continue
        # Skip linter/formatter/test config files
        if any(filename.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
            skipped += 1
            continue

        doc.metadata["source_type"] = "codebase"
        docs.append(doc)

    print(f"  [code]  loaded {len(docs)} files, skipped {skipped} (noise: tests, automation, tools, config, etc.)")
    return docs


def load_chat_docs() -> list[Document]:
    """
    Load JSON chat history files from data/chats/.
    Handles two shapes:
      - {"messages": [...]}  — dict with a messages key
      - [...]                — root-level list
    Each message/item becomes one Document. Tags each as 'chat_history'.
    """
    if not os.path.exists(CHATS_DIR):
        print(f"  [skip] {CHATS_DIR} not found")
        return []

    docs = []
    chat_files = list(Path(CHATS_DIR).glob("*.json"))

    if not chat_files:
        print(f"  [skip] no .json files found in {CHATS_DIR}/")
        return []

    for filepath in chat_files:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            items = data.get("messages", [data])
        elif isinstance(data, list):
            items = data
        else:
            items = [data]

        for item in items:
            content = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
            docs.append(Document(
                page_content=content,
                metadata={
                    "source": str(filepath),
                    "source_type": "chat_history",
                }
            ))

    print(f"  [chats] loaded {len(docs)} messages from {CHATS_DIR}/")
    return docs


# ---------------------------------------------------------------------------
# Chunking — route each document to the right splitter
# ---------------------------------------------------------------------------

def split_documents(docs: list[Document]) -> list[Document]:
    """
    Split documents using the appropriate splitter for each file type.
    JS/TS files get the language-aware splitter (function boundaries).
    Markdown files get the heading-aware splitter.
    Everything else gets the generic splitter.
    """
    # Group documents by which splitter they need
    js_docs = []
    md_docs = []
    other_docs = []

    for doc in docs:
        source = doc.metadata.get("source", "")
        ext = Path(source).suffix.lower()

        if ext in {".js", ".ts", ".tsx", ".jsx"}:
            js_docs.append(doc)
        elif ext == ".md":
            md_docs.append(doc)
        else:
            other_docs.append(doc)

    # Split each group with its splitter
    chunks = []

    if js_docs:
        js_chunks = js_splitter.split_documents(js_docs)
        print(f"  JS/TS files: {len(js_docs)} docs → {len(js_chunks)} chunks (language-aware)")
        chunks.extend(js_chunks)

    if md_docs:
        md_chunks = md_splitter.split_documents(md_docs)
        print(f"  Markdown files: {len(md_docs)} docs → {len(md_chunks)} chunks (heading-aware)")
        chunks.extend(md_chunks)

    if other_docs:
        other_chunks = default_splitter.split_documents(other_docs)
        print(f"  Other files: {len(other_docs)} docs → {len(other_chunks)} chunks (generic)")
        chunks.extend(other_chunks)

    # ── Enrich each chunk with its file path as searchable text ──
    # Without this, a file named CloudProvider.ts is invisible to BM25
    # when someone searches for "CloudProvider" — the file path only lives
    # in metadata (not searchable). Prepending it to the content makes
    # both the path and the code searchable.
    for chunk in chunks:
        source = chunk.metadata.get("source", "")
        if source and CODEBASE_PATH in source:
            # Turn absolute path into a relative one for readability
            relative = source.replace(CODEBASE_PATH + "/", "")
            chunk.page_content = f"// File: {relative}\n\n{chunk.page_content}"

    return chunks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading documents...")
    pdf_docs  = load_pdf_docs()
    code_docs = load_code_docs()
    chat_docs = load_chat_docs()

    all_docs = pdf_docs + code_docs + chat_docs

    if not all_docs:
        print("\nNo documents found. Add files to data/ or set CODEBASE_PATH, then re-run.")
        return

    print(f"\nTotal documents loaded: {len(all_docs)}")

    # ------------------------------------------------------------------
    # Chunking — route each doc to the right splitter
    # ------------------------------------------------------------------
    print("\nChunking documents (language-aware)...")
    chunks = split_documents(all_docs)
    print(f"\nTotal chunks after splitting: {len(chunks)}")

    # Print per-source breakdown
    from collections import Counter
    counts = Counter(c.metadata.get("source_type", "unknown") for c in chunks)
    for source_type, count in counts.items():
        print(f"  {source_type}: {count} chunks")

    # ------------------------------------------------------------------
    # Embedding + storing in ChromaDB
    # ------------------------------------------------------------------
    print(f"\nEmbedding and storing in ChromaDB at {CHROMA_DIR}/ ...")
    print("(This may take a while for large codebases — Ollama is running locally)")

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    Chroma.from_documents(chunks, embeddings, persist_directory=CHROMA_DIR)

    print(f"\nDone. {len(chunks)} chunks stored in {CHROMA_DIR}/")
    print("You can now run: python query.py")


if __name__ == "__main__":
    main()
