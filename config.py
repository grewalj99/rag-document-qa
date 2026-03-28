"""
config.py
─────────
Single source of truth for all tunable parameters.
Change values here — nothing else needs to be touched.
"""

# ── Embedding model ────────────────────────────────────────────
# Your original: "sentence-transformers/all-MiniLM-L6-v2" ✓ (kept)
# To swap: "text-embedding-3-small" (OpenAI) or "BAAI/bge-small-en-v1.5"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ── LLM ───────────────────────────────────────────────────────
LLM_MODEL = "gpt-4o-mini"          # cheap + fast; swap for "gpt-4o" for quality
LLM_TEMPERATURE = 0.2               # low = more factual, less creative

# ── Chunking ──────────────────────────────────────────────────
# Your original: chunk_size=500, chunk_overlap=100 ✓ (kept as defaults)
CHUNK_SIZE    = 500
CHUNK_OVERLAP = 100

# ── Retrieval ─────────────────────────────────────────────────
RETRIEVER_K      = 4        # number of chunks to retrieve per query
MMR_FETCH_K      = 20       # candidate pool for MMR re-ranking
MMR_LAMBDA       = 0.6      # 1.0 = pure similarity, 0.0 = pure diversity

# Your original used score_threshold=0.7. We switch to MMR which avoids
# returning near-duplicate chunks — a more robust strategy.

# ── Paths ─────────────────────────────────────────────────────
VECTORSTORE_DIR  = "vectorstore"
MANIFEST_PATH    = "vectorstore/manifest.json"
DATA_DIR         = "data"

# ── Supported file types ──────────────────────────────────────
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}
