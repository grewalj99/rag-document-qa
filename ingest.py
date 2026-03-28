"""
ingest.py
─────────
Document ingestion pipeline — evolved from your original.

Your version:
  TextLoader("data/sample.txt") → split → embed → FAISS.save_local()

This version adds:
  • Scans an entire folder (not just one hardcoded file)
  • Skips already-indexed files using SHA-256 content hashing
  • Stores a manifest.json so the app knows what's indexed
  • Supports .txt, .md, and .pdf out of the box
  • Attaches source metadata to every chunk (filename, page number)

The core pattern — load → split → embed → FAISS — is identical to yours.
"""

import hashlib
import json
import os
from pathlib import Path
import sys
sys.stdout.reconfigure(encoding='utf-8')

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    EMBEDDING_MODEL,
    MANIFEST_PATH,
    SUPPORTED_EXTENSIONS,
    VECTORSTORE_DIR,
)


# ──────────────────────────────────────────────────────────────
# Manifest helpers
# (tracks which files are already indexed so we don't re-ingest)
# ──────────────────────────────────────────────────────────────

def load_manifest() -> dict:
    """Load the manifest that records indexed file hashes."""
    if Path(MANIFEST_PATH).exists():
        return json.loads(Path(MANIFEST_PATH).read_text())
    return {"files": {}}   # {filename: {hash, chunk_count, indexed_at}}


def save_manifest(manifest: dict):
    Path(VECTORSTORE_DIR).mkdir(exist_ok=True)
    Path(MANIFEST_PATH).write_text(json.dumps(manifest, indent=2))


def file_hash(path: Path) -> str:
    """SHA-256 of file contents — used to detect unchanged files."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ──────────────────────────────────────────────────────────────
# Loaders
# ──────────────────────────────────────────────────────────────

def load_file(path: Path) -> list:
    """
    Load a file into LangChain Documents.
    Identical concept to your TextLoader — extended for multiple types.
    """
    ext = path.suffix.lower()
    if ext == ".pdf":
        # PyPDFLoader adds page numbers to metadata automatically
        return PyPDFLoader(str(path)).load()
    else:
        # Your original: TextLoader ✓
        return TextLoader(str(path), encoding="utf-8").load()


# ──────────────────────────────────────────────────────────────
# Main ingestion function
# ──────────────────────────────────────────────────────────────

def ingest(data_dir: str = DATA_DIR, force: bool = False) -> dict:
    """
    Scan data_dir, ingest new/changed files into the FAISS vectorstore.

    Args:
        data_dir: folder to scan for documents
        force:    re-ingest all files even if already indexed

    Returns:
        summary dict with counts of new, skipped, and total chunks
    """
    manifest = load_manifest()
    data_path = Path(data_dir)

    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    # ── 1. Discover files ──────────────────────────────────────
    all_files = [
        f for f in data_path.rglob("*")
        if f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not all_files:
        print(f"No supported files found in {data_dir}")
        return {"new": 0, "skipped": 0, "total_chunks": 0}

    # ── 2. Filter to new/changed files ────────────────────────
    to_ingest = []
    skipped = []

    for f in all_files:
        h = file_hash(f)
        already_indexed = (
            f.name in manifest["files"]
            and manifest["files"][f.name]["hash"] == h
        )
        if already_indexed and not force:
            skipped.append(f.name)
        else:
            to_ingest.append((f, h))

    if not to_ingest:
        print(f"All {len(skipped)} file(s) already indexed. Use force=True to re-ingest.")
        return {"new": 0, "skipped": len(skipped), "total_chunks": 0}

    print(f"Ingesting {len(to_ingest)} file(s), skipping {len(skipped)}...")

    # ── 3. Load documents ─────────────────────────────────────
    all_docs = []
    for path, _ in to_ingest:
        docs = load_file(path)
        # Tag every chunk with its source filename
        for doc in docs:
            doc.metadata["source"] = path.name
        all_docs.extend(docs)
        print(f"  Loaded: {path.name} ({len(docs)} page(s))")

    # ── 4. Split into chunks ───────────────────────────────────
    # Your original: RecursiveCharacterTextSplitter(chunk_size=500, overlap=100) ✓
    # Same splitter, now pulls values from config so they're easy to tune.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],  # tries paragraph breaks first
    )
    chunks = splitter.split_documents(all_docs)
    print(f"  Split into {len(chunks)} chunks")

    # ── 5. Embed + store ───────────────────────────────────────
    # Your original: HuggingFaceEmbeddings + FAISS ✓ (identical)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectorstore_path = Path(VECTORSTORE_DIR)

    if vectorstore_path.exists() and (vectorstore_path / "index.faiss").exists():
        # Append to existing index — preserves previously indexed docs
        print("  Adding to existing vectorstore...")
        existing = FAISS.load_local(
            VECTORSTORE_DIR, embeddings, allow_dangerous_deserialization=True
        )
        existing.add_documents(chunks)
        existing.save_local(VECTORSTORE_DIR)
    else:
        # First run — create from scratch (same as your original)
        print("  Creating new vectorstore...")
        vectorstore_path.mkdir(exist_ok=True)
        vs = FAISS.from_documents(chunks, embeddings)
        vs.save_local(VECTORSTORE_DIR)

    # ── 6. Update manifest ────────────────────────────────────
    from datetime import datetime
    for path, h in to_ingest:
        chunk_count = sum(1 for c in chunks if c.metadata.get("source") == path.name)
        manifest["files"][path.name] = {
            "hash": h,
            "chunk_count": chunk_count,
            "indexed_at": datetime.now().isoformat(),
        }
    save_manifest(manifest)

    summary = {
        "new_files": len(to_ingest),
        "skipped_files": len(skipped),
        "new_chunks": len(chunks),
        "total_files_indexed": len(manifest["files"]),
    }
    print(f"\nDone. {summary}")
    return summary


# ──────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest documents into FAISS vectorstore")
    parser.add_argument("--data-dir", default=DATA_DIR, help="Folder to scan")
    parser.add_argument("--force", action="store_true", help="Re-ingest all files")
    args = parser.parse_args()

    ingest(data_dir=args.data_dir, force=args.force)
