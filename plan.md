# RAG Pipeline — Implementation Plan

---

## What Is RAG? (Big Picture)

```
                        ┌─────────────────────────────────────┐
                        │          RAG = Retrieve + Generate   │
                        └─────────────────────────────────────┘

Without RAG:                          With RAG:

 User: "What does our            User: "What does our
        codebase do?"                   codebase do?"
        │                                      │
        ▼                                      ▼
 ┌─────────────┐                    ┌──────────────────────┐
 │   Llama 3   │                    │   Search ChromaDB    │  ← your docs
 │ (no context)│                    │   for relevant chunks│
 └─────────────┘                    └──────────────────────┘
        │                                      │
        ▼                                      ▼
 "I don't know about             ┌──────────────────────┐
  your specific project"         │ Top 5 matching chunks │
                                 └──────────────────────┘
                                              │
                                              ▼
                                 ┌──────────────────────┐
                                 │  Llama 3 + context   │
                                 └──────────────────────┘
                                              │
                                              ▼
                                 "Based on your code, it
                                  does X, Y, and Z..."
```

---

## System Architecture

```
  ┌──────────────────────────────────────────────────────────────────┐
  │                        YOUR MACHINE                              │
  │                                                                  │
  │  ┌──────────┐  ┌──────────┐  ┌──────────┐                       │
  │  │ data/    │  │ data/    │  │ data/    │  ← your raw files     │
  │  │ docs/    │  │codebase/ │  │ chats/   │                       │
  │  │ (PDFs)   │  │(.py etc) │  │ (.json)  │                       │
  │  └────┬─────┘  └────┬─────┘  └────┬─────┘                       │
  │       │             │             │                               │
  │       └─────────────┼─────────────┘                               │
  │                     │ ingest.py                                   │
  │                     ▼                                             │
  │  ┌──────────────────────────────────────┐                        │
  │  │           CHUNKING + TAGGING         │                        │
  │  │  RecursiveCharacterTextSplitter      │                        │
  │  │  chunk_size=500, chunk_overlap=50    │                        │
  │  │  + adds source_type metadata tag     │                        │
  │  └──────────────────────┬───────────────┘                        │
  │                         │                                        │
  │                         ▼                                        │
  │  ┌──────────────────────────────────────┐                        │
  │  │          OLLAMA (local server)        │                        │
  │  │  nomic-embed-text → float vectors     │                        │
  │  │  "Hello world" → [0.12, -0.34, ...]  │                        │
  │  └──────────────────────┬───────────────┘                        │
  │                         │                                        │
  │                         ▼                                        │
  │  ┌──────────────────────────────────────┐                        │
  │  │            ChromaDB (./chroma_db/)    │ ← persisted to disk   │
  │  │  stores: text chunk + vector + meta  │                        │
  │  └──────────────────────────────────────┘                        │
  │                                                                  │
  └──────────────────────────────────────────────────────────────────┘

  At query time (query.py):

  User question
       │
       ▼
  Embed question with nomic-embed-text
       │
       ▼
  ChromaDB similarity search → top 5 chunks
       │
       ▼
  Llama 3 (via Ollama) + chunks as context
       │
       ▼
  Answer + source attribution printed to terminal
```

---

## Two-Phase Workflow

```
  PHASE 1: INGEST (run once, or when docs change)
  ─────────────────────────────────────────────────
  python ingest.py
       │
       ├─ Reads data/docs/*.pdf           → PyPDFDirectoryLoader
       ├─ Reads CODEBASE_PATH (your repo) → DirectoryLoader + TextLoader
       └─ Reads data/chats/*.json         → custom json.load() helper
              │
              ▼
       Tags each doc with source_type metadata
              │
              ▼
       Splits into 500-char chunks (50-char overlap)
              │
              ▼
       Calls Ollama nomic-embed-text → vectors
              │
              ▼
       Saves everything to ./chroma_db/  ✓ done


  PHASE 2: QUERY (run every time you have a question)
  ─────────────────────────────────────────────────
  python query.py "What does ingest.py do?"
       │
       ▼
  rag_pipeline.py opens chroma_db (no re-embedding!)
       │
       ▼
  Embeds your question → vector
       │
       ▼
  Finds 5 nearest chunks in ChromaDB
       │
       ▼
  Builds a prompt: [context chunks] + [your question]
       │
       ▼
  Sends to Llama 3 → gets answer
       │
       ▼
  Prints: answer + source files used
```

---

## Chunking — Why and How

```
  Original PDF page (1500 chars):
  ┌─────────────────────────────────────────────────┐
  │ Introduction to machine learning...             │
  │ ...gradient descent is used to minimize...      │
  │ ...backpropagation computes gradients...        │
  │ ...the learning rate controls step size...      │
  │ ...regularization prevents overfitting...       │
  │ ...dropout randomly zeros activations...        │
  └─────────────────────────────────────────────────┘

  After RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50):

  Chunk 1 (chars 0-500):                  Chunk 2 (chars 450-950):
  ┌─────────────────────────┐            ┌─────────────────────────┐
  │ Introduction to ML...   │            │ ...learning rate...     │  ← 50-char
  │ ...gradient descent...  │            │ controls step size...   │  overlap
  │ ...backpropagation...   │            │ ...regularization...    │  prevents
  │ ...the learning rate... │            │ prevents overfitting...  │  cuts
  └─────────────────────────┘            └─────────────────────────┘

  Why overlap? Avoids splitting a sentence mid-thought across boundaries.
```

---

## Metadata Tagging

```
  Every chunk carries metadata so you know WHERE the answer came from:

  ┌─────────────────────────────────────────────────────────┐
  │  Document chunk (stored in ChromaDB)                     │
  │                                                         │
  │  page_content: "gradient descent minimizes the loss..." │
  │                                                         │
  │  metadata: {                                            │
  │    "source": "data/docs/ml_guide.pdf",   ← file path   │
  │    "page": 3,                            ← PDF page     │
  │    "source_type": "documentation"        ← our tag      │
  │  }                                                      │
  └─────────────────────────────────────────────────────────┘

  source_type values:
    "documentation"  ← came from data/docs/
    "codebase"       ← came from data/codebase/
    "chat_history"   ← came from data/chats/
```

---

## The RAG Chain (LCEL)

```
  LangChain Expression Language (LCEL) uses the pipe | operator,
  just like Unix pipes. Data flows left → right through each step.

  chain = (
      RunnableParallel({                   ← runs both branches at once
          "context": retriever | fmt,      ─┐ Branch A: fetch + format chunks
          "question": RunnablePassthrough() ─┘ Branch B: pass question through
      })
      | prompt                             ← fills template with context + question
      | llm                               ← calls Llama 3
      | StrOutputParser()                  ← extracts plain string from LLM response
  )

  Visual data flow:

  "What is RAG?"
       │
       ├──────────────────────────────────────┐
       │                                      │
       ▼ (Branch A)                           ▼ (Branch B)
  ChromaDB search                       "What is RAG?"
       │                                      │
       ▼                                      │
  [chunk1, chunk2,                            │
   chunk3, chunk4, chunk5]                    │
       │                                      │
       ▼                                      │
  "chunk1 text\n\nchunk2 text\n\n..."         │
       │                                      │
       └──────────────┬───────────────────────┘
                      │
                      ▼
  Prompt: "Use this context: {context}
           Answer: {question}"
                      │
                      ▼
                  Llama 3
                      │
                      ▼
           "RAG stands for Retrieval-
            Augmented Generation..."
```

---

## Files to Create

```
rag-project/                    what it does
├── data/
│   ├── docs/                   ← drop your PDF files here
│   └── chats/                  ← drop your .json chat files here
│
├── ingest.py                   PHASE 1: load → chunk → embed → store
├── rag_pipeline.py             core logic: retriever + LLM + chain (imported by query.py)
├── query.py                    PHASE 2: CLI interface to ask questions
└── requirements.txt            pinned dependencies

No data/codebase/ directory — point directly at your cloned GitHub repo instead.
```

## Codebase Source: GitHub Repo (Option A)

```
  Your GitHub repo is cloned somewhere on disk:
  e.g.  ~/projects/my-repo/

  ingest.py has a single constant at the top:

    CODEBASE_PATH = "/Users/you/projects/my-repo"

  Change this one line to point at any repo you like.


  Directory layout on disk:

  ~/projects/my-repo/           ← CODEBASE_PATH points here
  ├── src/
  │   ├── main.py
  │   └── utils.py
  ├── tests/
  │   └── test_main.py
  ├── .git/                     ← automatically skipped
  ├── node_modules/             ← automatically skipped
  ├── __pycache__/              ← automatically skipped
  └── README.md


  DirectoryLoader will walk the entire tree and load text files.
  Binary files (images, .pyc, etc.) are skipped via silent_errors=True.
```

### What Gets Skipped Automatically

```
  Folders excluded via glob pattern in DirectoryLoader:

  ✗  .git/          version control internals — not useful for RAG
  ✗  node_modules/  dependency code you didn't write
  ✗  __pycache__/   compiled Python bytecode (binary, unreadable)
  ✗  .venv/ rag-env/ virtual environment packages
  ✗  *.pyc  *.png  *.jpg  *.ico  any binary file → silent_errors skips

  ✓  *.py  *.js  *.ts  *.go  *.md  *.yaml  *.json  ← loaded as text
```

### To Sync After `git pull`

```
  1. git pull  (in your repo directory)
  2. rm -rf chroma_db/  (wipe old index)
  3. python ingest.py   (re-ingest updated files)
```

---

## Compatibility Notes (how guide.md examples differ from installed versions)

The guide was written with LangChain 0.1.x patterns. The installed versions are 1.x, which changed some APIs.

| guide.md says | What to use instead | Why |
|---|---|---|
| `from langchain.text_splitter import ...` | `from langchain_text_splitters import ...` | Module moved in LangChain 1.x |
| `from langchain.chains import RetrievalQA` | LCEL pipe chain | `RetrievalQA` removed in 1.x |
| `JSONLoader` with `jq_schema` | Custom `json.load()` helper | `jq` library not installed |
| `vectorstore.persist()` | Don't call it | ChromaDB 1.x auto-persists |

Everything else from the guide (loaders, splitter params, embedding model, LLM model) stays the same.

---

## Build Order & Test Checkpoints

```
  1. mkdir -p data/docs data/chats
     └─ verify: ls data/
     (no data/codebase/ — set CODEBASE_PATH in ingest.py instead)

  2. Write requirements.txt
     └─ verify: cat requirements.txt

  3. Write ingest.py
     └─ test A: python ingest.py  (empty dirs)
                → should print "No documents found" and exit cleanly

     └─ test B: copy a PDF to data/docs/, run python ingest.py
                → should print chunk count, create chroma_db/ folder

  4. Write rag_pipeline.py
     └─ test: python -c "from rag_pipeline import build_rag_chain; p = build_rag_chain(); print('OK')"
              → should print OK without error

  5. Write query.py
     └─ test: python query.py "What is in my documents?"
              → should print answer + source attribution
```

---

## Prerequisites Before Running

```bash
# 1. Activate virtual environment
source rag-env/bin/activate

# 2. Make sure Ollama is installed and running
ollama serve          # start the local server (keep this running)

# 3. Pull required models (first time only)
ollama pull llama3
ollama pull nomic-embed-text

# 4. Verify models are available
ollama list
```

---

## Re-ingestion Note

```
  ⚠️  Running ingest.py twice APPENDS to ChromaDB — it does not replace.

  To do a clean re-ingest (e.g. after fixing a bug):
    rm -rf chroma_db/
    python ingest.py
```

---

## Future Improvements (out of scope for v1)

| Problem | Solution |
|---|---|
| Re-ingestion processes all files every time | Incremental ingestion: track file hash/mtime, only re-process changed files |
| App unavailable during re-ingest | Blue-green swap: ingest to `chroma_db_new/`, then `mv` swap atomically |
| Migrate off ChromaDB | Swap `Chroma` for `PGVector` (one-line change, needs `pgvector` Docker image) |
| Add metadata filtering | Filter retrieval by `source_type` (e.g. only search codebase) |
| Web UI | Gradio or Streamlit wrapper around `query.py` |
