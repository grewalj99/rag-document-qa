# RAG-Powered Document Intelligence System                 

An AI-powered knowledge assistant that enables natural language question answering over your personal documents using Retrieval-Augmented Generation (RAG).

Upload PDFs, notes, or markdown files and get context-aware, source-grounded answers in real time.

## Features
- Semantic search over documents using vector embeddings (FAISS)
- RAG pipeline combining retrieval + LLM generation
- Supports .txt, .md, .pdf files
- Real-time streaming responses via Streamlit UI
- Incremental indexing with SHA-256 deduplication
- MMR retrieval to reduce redundant context and improve answer quality
- Source attribution for transparency and trust
- Conversation memory across multiple queries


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
Document
    │
    ▼
Chunking   (chunk_size=500, overlap=100)
    │
    ▼
Embeddings            (all-MiniLM-L6-v2)
    │
    ▼
FAISS Vector Store                (persisted to disk)
    │
    ▼  query time
Query → MMR Retriever (diverse + relevant)                  
    │
    ▼
LML Generation (OpenAI GPT)
    │
    ▼
Answer + source citations
```


