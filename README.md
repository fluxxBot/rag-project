# RAG Pipeline — Codebase Q&A

A local RAG (Retrieval-Augmented Generation) pipeline that lets you ask natural language questions about a codebase and get grounded answers with source attribution.

## Architecture

```
                         ┌─────────────────────────────────────┐
                         │          INGESTION (run once)        │
                         └─────────────────────────────────────┘

  Your codebase          PDFs            Chat JSON
  (cloned repo)       (data/docs/)     (data/chats/)
       │                  │                  │
       └──────────────────┼──────────────────┘
                          │
                          ▼
                 Language-aware chunking
                 (JS/TS function boundaries)
                          │
                          ▼
                 nomic-embed-text → vectors
                          │
                          ▼
                    ChromaDB (local)


                         ┌─────────────────────────────────────┐
                         │         QUERY (every question)       │
                         └─────────────────────────────────────┘

  "How does node provisioning work?"
       │
       ├── Vector search (ChromaDB)  ──┐
       │                               ├── RRF merge → 30 candidates
       └── BM25 keyword search      ──┘
                                            │
                                            ▼
                                    FlashRank re-ranker
                                    (cross-encoder scoring)
                                            │
                                            ▼
                                      Top 10 chunks
                                            │
                                            ▼
                                  Qwen 3 30B-A3B (Ollama)
                                            │
                                            ▼
                                   Answer + source files
```

## Tech Stack

| Component | Tool |
|---|---|
| LLM | Qwen 3 30B-A3B via Ollama |
| Embeddings | nomic-embed-text via Ollama |
| Vector store | ChromaDB (local) |
| Keyword search | BM25 (rank-bm25, in-memory) |
| Hybrid retrieval | EnsembleRetriever (RRF) |
| Re-ranker | FlashRank (ms-marco-MiniLM-L-12-v2) |
| Chunking | Language-aware (LangChain) |
| Framework | LangChain (LCEL) |

## Setup

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running

### 1. Clone and create virtual environment

```bash
git clone <your-repo-url>
cd rag-project
python -m venv rag-env
source rag-env/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Pull Ollama models

```bash
ollama pull qwen3:30b-a3b
ollama pull nomic-embed-text
```

### 4. Set your codebase path

Either set the environment variable:

```bash
export CODEBASE_PATH="/path/to/your/cloned/repo"
```

Or edit `ingest.py` directly:

```python
CODEBASE_PATH = "/path/to/your/cloned/repo"
```

### 5. Ingest your codebase

```bash
python ingest.py
```

### 6. Ask questions

```bash
# Single question
python query.py "What endpoints does this service expose?"

# Interactive mode
python query.py
```

## File Structure

```
rag-project/
├── ingest.py          # Load, chunk, embed, store documents
├── rag_pipeline.py    # Hybrid search + re-ranking + LLM chain
├── query.py           # CLI interface (one-shot and interactive)
├── requirements.txt   # Python dependencies
├── data/
│   ├── docs/          # Drop PDF files here
│   └── chats/         # Drop JSON chat files here
└── chroma_db/         # Created by ingest.py (gitignored)
```

## How It Works

### Ingestion

1. Loads files from your codebase, PDFs, and chat history
2. Splits code files using **language-aware chunking** (JS/TS splitter respects function/class boundaries)
3. Prepends file paths to chunks (makes file names searchable by BM25)
4. Embeds with nomic-embed-text and stores in ChromaDB

### Retrieval

1. **Vector search** — finds semantically similar chunks
2. **BM25 keyword search** — finds exact term matches (route paths, function names)
3. **RRF merge** — combines both result sets
4. **FlashRank re-ranker** — cross-encoder scores each chunk for relevance

### Generation

Qwen 3 30B-A3B reads the top chunks and generates an answer with source attribution.

## Re-ingestion

When your codebase changes:

```bash
rm -rf chroma_db/
python ingest.py
```

## Excluded from Ingestion

To reduce noise, these are automatically skipped:

- `frontend/`, `automation/`, `tools/`, `infra/`, `helm-charts/`
- Test files (`*.test.ts`, `*.spec.js`, `*.feature`)
- Build output (`build/`, `dist/`)
- Config files (`tsconfig.json`, `.eslintrc`, `jest.config.*`)
- Lock files (`pnpm-lock.yaml`, `package-lock.json`)
- Binary/image files (`*.svg`, `*.go`)

Edit `EXCLUDED_DIRS`, `EXCLUDED_FILES`, and `EXCLUDED_SUFFIXES` in `ingest.py` to customize.
