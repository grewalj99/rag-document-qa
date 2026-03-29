# RAG-Powered Document Intelligence System                 

An AI-powered document intelligence system that enables natural language question answering over personal documents using Retrieval-Augmented Generation (RAG).

Supports semantic search over PDFs, notes, and markdown files to deliver context-aware, source-grounded answers in real time.

## Features
- Semantic search over documents using FAISS vector embeddings
- End-to-end RAG pipeline (retrieval + LLM-based generation)  
- Supports .txt, .md, .pdf files
- Incremental indexing with SHA-256 hashing to skip unchanged files
- MMR-based retrieval to reduce redundant context
- Source citations included in responses 
- Maintains conversation context across queries

## Quickstart

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...

# Option A: ingest from CLI first
python ingest.py --data-dir data/

# Option B: upload files in the UI
streamlit run app.py
```

## RAG pipeline

```
Documents
    │
    ▼
Chunking  (chunk_size=500, overlap=100)
    │
    ▼
Embeddings  (all-MiniLM-L6-v2)
    │
    ▼
FAISS Vector Store              
    │
    ▼  
Query → MMR Retriever  (fetch_k=20 → top_k=4)                  
    │
    ▼
LML Generation  (OpenAI GPT)
    │
    ▼
Answer with source citations
```


