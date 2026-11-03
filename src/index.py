"""Step 3: store chunks in Postgres and embed them via Ollama into pgvector (decision B, 2026-10-20).

Schema: one `chunks` table (text + metadata, stored once) and one embeddings table per model (vector sizes differ),
joined by chunk_id. ON DELETE CASCADE: deleting a chunk deletes its vectors in every model's table.

A run (1) syncs `chunks` with chunks.jsonl: new ids are inserted, ids whose embed_text changed are deleted and
re-inserted (so their stale vectors go), ids no longer in the file are deleted; (2) embeds only the chunks that have
no vector yet in this model's table. So an interrupted run resumes where it stopped.

Usage: .venv/bin/python src/index.py --model qwen3-embedding:4b
       .venv/bin/python src/index.py --model qwen3-embedding:4b --book "Man and His Symbols"   # reindex one book
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import psycopg
import requests
from dotenv import load_dotenv
from pgvector import HalfVector, Vector
from pgvector.psycopg import register_vector

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "corpus" / "jung" / "chunks.jsonl"
OLLAMA = os.environ.get("OLLAMA_URL", "http://192.168.160.1:11434")   # default: Windows Ollama seen from WSL (NAT mode)
load_dotenv(ROOT / ".env")
DB_URL = os.environ.get("DATABASE_URL") or \
    f"postgresql://jung:{os.environ.get('POSTGRES_PASSWORD', '')}@localhost:5432/askcarljung"

# Per model: its table, vector type and size, and the text prepended to documents / queries.
# pgvector's HNSW index takes up to 2,000 dims for `vector` and 4,000 for `halfvec` (16-bit floats).
# Qwen3: documents go in plain; a query carries a one-sentence task instruction (model card format).
MODELS = {
    "qwen3-embedding:4b": dict(table="emb_qwen3_4b", type="halfvec", dim=2560, doc="",
                               query="Instruct: Given a question about the writings of C. G. Jung, retrieve "
                                     "passages that answer the question\nQuery:"),
    "nomic-embed-text": dict(table="emb_nomic", type="vector", dim=768,
                             doc="search_document: ", query="search_query: "),
    "bge-m3": dict(table="emb_bge_m3", type="vector", dim=1024, doc="", query=""),
}

COLUMNS = ["chunk_id", "text", "embed_text", "book", "cw", "section", "heading_path", "author", "speakers",
           "attribution", "par_start", "par_end", "source", "type", "file", "section_index", "chunk_index",
           "words", "strategy"]
SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id text PRIMARY KEY,
    text text NOT NULL, embed_text text NOT NULL,
    book text NOT NULL, cw text, section text, heading_path text,
    author text NOT NULL, speakers text[], attribution text,
    par_start int, par_end int,
    source text, type text, file text,
    section_index int, chunk_index int, words int, strategy text
);
CREATE INDEX IF NOT EXISTS chunks_book ON chunks (book);
CREATE INDEX IF NOT EXISTS chunks_author ON chunks (author);
-- keyword search: Postgres keeps the stemmed words of `text` up to date itself (generated column) + GIN index
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin (tsv);
"""


def connect():
    conn = psycopg.connect(DB_URL)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)                      # lets psycopg send/receive vector and halfvec values
    return conn


def ensure_schema(conn, model):
    m = MODELS[model]
    conn.execute(SCHEMA)
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {m['table']} (
            chunk_id text PRIMARY KEY REFERENCES chunks ON DELETE CASCADE,
            embedding {m['type']}({m['dim']}) NOT NULL
        )""")
    # HNSW: a graph index for approximate nearest-neighbour search; *_cosine_ops makes `<=>` use it
    conn.execute(f"CREATE INDEX IF NOT EXISTS {m['table']}_hnsw ON {m['table']} "
                 f"USING hnsw (embedding {m['type']}_cosine_ops)")
    conn.commit()


def embed(model, texts, kind):
    p = MODELS[model][kind]
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": model, "input": [p + t for t in texts]}, timeout=600)
    r.raise_for_status()
    wrap = HalfVector if MODELS[model]["type"] == "halfvec" else Vector
    return [wrap(e) for e in r.json()["embeddings"]]


def digest(text):
    return hashlib.md5(text.encode()).hexdigest()


def sync_chunks(conn, rows, book=None):
    """Make `chunks` match the file (or one book of it). Returns (inserted, changed, deleted)."""
    where, args = ("WHERE book = %s", [book]) if book else ("", [])
    db = dict(conn.execute(f"SELECT chunk_id, md5(embed_text) FROM chunks {where}", args).fetchall())
    file = {r["chunk_id"]: r for r in rows}
    changed = [i for i in file if i in db and db[i] != digest(file[i]["embed_text"])]
    gone = [i for i in db if i not in file]
    conn.execute("DELETE FROM chunks WHERE chunk_id = ANY(%s)", [changed + gone])   # cascades to every emb table
    new = [file[i] for i in file if i not in db or i in changed]
    with conn.cursor() as cur:
        cur.executemany(f"INSERT INTO chunks ({', '.join(COLUMNS)}) VALUES ({', '.join(['%s'] * len(COLUMNS))})",
                        [[r["speakers"].split("; ") if c == "speakers" else r[c] for c in COLUMNS] for r in new])
    conn.commit()
    return len(new) - len(changed), len(changed), len(gone)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--book", help="reindex one book only (title as in chunks.jsonl)")
    a = ap.parse_args()

    rows = [json.loads(line) for line in CHUNKS.open(encoding="utf-8")]
    if a.book:
        rows = [r for r in rows if r["book"] == a.book]
        if not rows:
            raise SystemExit(f"no chunks for book '{a.book}' in {CHUNKS.name}: check the title")
    table = MODELS[a.model]["table"]
    with connect() as conn:
        ensure_schema(conn, a.model)
        ins, chg, gone = sync_chunks(conn, rows, a.book)
        print(f"chunks: {ins} new, {chg} changed, {gone} deleted")
        where, args = ("AND c.book = %s", [a.book]) if a.book else ("", [])
        todo = conn.execute(f"SELECT c.chunk_id, c.embed_text FROM chunks c LEFT JOIN {table} e USING (chunk_id) "
                            f"WHERE e.chunk_id IS NULL {where} ORDER BY c.file, c.section_index, c.chunk_index",
                            args).fetchall()
        print(f"{a.model}: {len(todo)} chunks to embed into {table}")
        t0 = time.time()
        for i in range(0, len(todo), a.batch):
            batch = todo[i:i + a.batch]
            vecs = embed(a.model, [t for _, t in batch], "doc")
            with conn.cursor() as cur:
                cur.executemany(f"INSERT INTO {table} (chunk_id, embedding) VALUES (%s, %s)",
                                [(cid, v) for (cid, _), v in zip(batch, vecs)])
            conn.commit()                       # commit per batch: an interrupted run keeps its progress
            done, dt = i + len(batch), time.time() - t0
            print(f"\r{a.model}: {done}/{len(todo)}  {dt / 60:.1f} min, ~{dt / done * (len(todo) - done) / 60:.0f} "
                  f"min left", end="", flush=True)
        n = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        print(f"\n{a.model}: {n} vectors in {table} ({time.time() - t0:.0f}s)")
