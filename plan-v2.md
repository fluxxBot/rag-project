# RAG Pipeline v2 — Language-Aware Splitting + Hybrid Search

---

## Why v2? (What's wrong with v1)

```
  v1 Problem 1: Blind chunking
  ─────────────────────────────
  function getNodePools(projectId) {     ← chunk boundary cuts here
      const pools = db.query(            ← this half is in chunk 47
  ─────────────────────────────────────
      projectId);                        ← this half is in chunk 48
      return pools;
  }

  Neither chunk is useful on its own.


  v1 Problem 2: Vector-only search
  ─────────────────────────────────
  Query: "GET /pipe/nodes"

  Vector search: "hmm, what's semantically similar to /pipe/nodes?"
                 → returns NodePool.ts, NodePoolAggregate.ts
                 → misses constants.js which has the literal string '/pipe/nodes'

  Keyword search would find it instantly.


  v1 Problem 3: One-shot CLI
  ──────────────────────────
  Every query: load ChromaDB → build index → answer → exit
  Next query:  load ChromaDB → build index → answer → exit  (wasted work)
```

---

## What changes

```
  v1                                    v2
  ──                                    ──
  ingest.py:
    500-char blind splitter         →   1500-char language-aware splitter
    same splitter for all files     →   JS/TS splitter for .ts/.js files
                                        Markdown splitter for .md files
                                        generic splitter for everything else
    ingests frontend/ folder        →   skips frontend/ and .go files

  rag_pipeline.py:
    vector search only              →   hybrid: vector + BM25 keyword search
    (ChromaDB similarity)               (EnsembleRetriever merges both)
    llama3                              llama3 (no change)

  query.py:
    one-shot (exit after 1 query)   →   interactive loop (many queries, load once)
```

---

## New dependency

```bash
pip install rank-bm25
```

That's it — everything else is already installed.

---

## Change 1: `ingest.py` — Language-aware splitting

### Before (v1):
```python
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(all_docs)
```

### After (v2):
```python
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

# Two language-aware splitters + one generic fallback
js_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.JS, chunk_size=1500, chunk_overlap=200
)
md_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.MARKDOWN, chunk_size=1000, chunk_overlap=100
)
default_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=100
)
```

### Routing logic:
```
  doc.metadata["source"] ends with    →  splitter used
  ──────────────────────────────────      ─────────────
  .js  .ts  .tsx  .jsx                →  JS splitter (knows function/class boundaries)
  .md                                 →  Markdown splitter (knows heading boundaries)
  everything else (.yaml .sh .sql)    →  default splitter (generic)
```

### Excluded from ingestion:
```
  frontend/       ← Vue/frontend code (not relevant for backend API questions)
  .go files       ← small number, not the focus
  .git/           ← git internals
  node_modules/   ← dependency code
  __pycache__/    ← compiled bytecode
```

Note: LangChain does NOT have a YAML-specific splitter. YAML files use the
generic splitter, which splits on "\n\n" then "\n" — fine for YAML since
its structure is line-based anyway.

### What the JS splitter does differently:

```
  Generic splitter separators:          JS splitter separators (in order):
  ─────────────────────────────         ────────────────────────────────
  1. "\n\n"                             1. "\nfunction "
  2. "\n"                               2. "\nconst "  /  "\nlet "
  3. " "                                3. "\nclass "
  4. ""                                 4. "\nif "  /  "\nfor "  /  "\nwhile "
                                        5. "\n\n"
                                        6. "\n"
                                        7. " "

  It tries to split at function boundaries FIRST,
  then falls back to smaller boundaries if the chunk
  is still too big.
```

---

## Change 2: `rag_pipeline.py` — Hybrid search

### Before (v1):
```python
retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
# vector-only search
```

### After (v2):
```python
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

# Retriever 1: vector similarity (existing)
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

# Retriever 2: BM25 keyword search (new)
# Load all chunks from ChromaDB, build in-memory keyword index
collection = vectorstore.get()
documents = [Document(page_content=t, metadata=m)
             for t, m in zip(collection["documents"], collection["metadatas"])]
bm25_retriever = BM25Retriever.from_documents(documents, k=10)

# Combine with 50/50 weighting using Reciprocal Rank Fusion
ensemble_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    weights=[0.5, 0.5],
)
```

### How the merge works:

```
  Query: "GET /pipe/nodes endpoint"

  Vector search results:               BM25 keyword results:
  ─────────────────────                ─────────────────────
  rank 1: NodePool.ts                  rank 1: constants.js  ← has "/pipe/nodes"
  rank 2: NodePoolAggregate.ts         rank 2: nodePoolsND.js
  rank 3: StaticNode.ts               rank 3: NodePool.ts

  RRF formula (no model, pure math):
  score(doc) = 0.5 × 1/(vector_rank + 60) + 0.5 × 1/(bm25_rank + 60)

  Merged top results:
  1. NodePool.ts           ← in both lists
  2. constants.js          ← BM25 rank 1 pushed it up
  3. NodePoolAggregate.ts
  4. nodePoolsND.js
  5. StaticNode.ts
```

### LLM: stays as llama3 (no change)

---

## Change 3: `query.py` — Interactive loop

### Before (v1):
```
python query.py "question"   → answer → exit
python query.py "question2"  → reload everything → answer → exit
```

### After (v2):
```
python query.py "question"   → answer → exit  (one-shot still works)

python query.py              → loads pipeline once
  Ask: question 1            → answer (instant)
  Ask: question 2            → answer (instant)
  Ask: quit                  → exit
```

---

## Files modified

| File | What changes |
|---|---|
| `ingest.py` | Language-aware splitting for JS/TS + Markdown, skip frontend/ and .go, chunk_size 1500 |
| `rag_pipeline.py` | Hybrid search (vector + BM25), llama3 stays |
| `query.py` | Interactive loop, suppress deprecation warnings |
| `requirements.txt` | Add `rank-bm25` |

---

## After implementing — how to test

```bash
# 1. Install new dependency
source rag-env/bin/activate
pip install rank-bm25

# 2. MUST re-ingest (chunks are different now)
rm -rf chroma_db/
python ingest.py
# Should see fewer total chunks (bigger chunk_size)

# 3. Test the query that failed in v1
python query.py "what is the HTTP GET endpoint route for listing all nodepools"
# Expected: constants.js with '/pipe/nodes' in top results

# 4. Test interactive mode
python query.py
# Type questions, verify fast responses, type "quit" to exit
```
