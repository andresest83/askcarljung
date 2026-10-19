"""Step 3: embed chunks with an Ollama model and store them in Chroma (one collection per model).

Usage: .venv/bin/python src/index.py --model nomic-embed-text
       .venv/bin/python src/index.py --model bge-m3
"""
import argparse
import json
import os
import time
from pathlib import Path

import chromadb
import requests

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "corpus" / "jung" / "chunks.jsonl"
DB_PATH = ROOT / "vectordb"
OLLAMA = os.environ.get("OLLAMA_URL", "http://192.168.160.1:11434")   # default: Windows Ollama seen from WSL (NAT mode)

# Some models are trained with task prefixes: the same text is embedded differently
# depending on whether it is a stored document or a search query.
PREFIX = {
    "nomic-embed-text": {"doc": "search_document: ", "query": "search_query: "},
}


def embed(model, texts, kind):
    p = PREFIX.get(model, {}).get(kind, "")
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": model, "input": [p + t for t in texts]}, timeout=600)
    r.raise_for_status()
    return r.json()["embeddings"]


def collection(model):
    client = chromadb.PersistentClient(path=str(DB_PATH))
    # cosine distance: compares direction (meaning), not vector length
    return client.get_or_create_collection(f"jung_{model.replace(':', '_').replace('.', '_')}",
                                           metadata={"hnsw:space": "cosine", "embed_model": model})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    rows = [json.loads(line) for line in CHUNKS.open(encoding="utf-8")]
    col = collection(a.model)
    t0 = time.time()
    for i in range(0, len(rows), a.batch):
        batch = rows[i:i + a.batch]
        col.upsert(
            ids=[r["chunk_id"] for r in batch],
            embeddings=embed(a.model, [r["embed_text"] for r in batch], "doc"),
            documents=[r["text"] for r in batch],          # what we show and quote (no header)
            metadatas=[{k: r[k] for k in ("book", "section", "author", "source", "file",
                                          "section_index", "chunk_index", "words")} for r in batch],
        )
        print(f"\r{a.model}: {min(i + a.batch, len(rows))}/{len(rows)}", end="", flush=True)
    print(f"\n{a.model}: {col.count()} vectors in '{col.name}' in {time.time() - t0:.0f}s")
