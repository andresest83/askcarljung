"""Semantic search over one model's embeddings table in Postgres (no LLM yet).

Usage: .venv/bin/python src/search.py "What is the function of dreams?"
       add --where author="C. G. Jung" (or book=, cw=, type=, attribution=) to filter by metadata
"""
import argparse
import textwrap

from psycopg.rows import dict_row

from index import MODELS, connect, embed

DEFAULT_MODEL = "qwen3-embedding:4b"
FILTERS = {"author", "book", "cw", "type", "source", "attribution", "strategy"}   # columns allowed in --where


def search(model, query, k=5, where=None):
    where = where or {}
    if set(where) - FILTERS:                    # column names go into the SQL text, so only known ones
        raise ValueError(f"filter columns must be in {sorted(FILTERS)}")
    cond = " AND ".join(f"c.{col} = %s" for col in where)
    q = embed(model, [query], "query")[0]
    with connect() as conn:
        conn.row_factory = dict_row
        # With a filter, HNSW finds its nearest neighbours first and the WHERE drops some, so fewer than k
        # rows could come back. An iterative scan keeps walking the graph until k rows pass (pgvector >= 0.8).
        if where:
            conn.execute("SET hnsw.iterative_scan = relaxed_order")
        return conn.execute(
            f"""SELECT c.chunk_id AS id, c.text, c.book, c.cw, c.section, c.heading_path, c.author, c.speakers,
                       c.attribution, c.par_start, c.par_end, c.type, c.section_index, c.chunk_index,
                       e.embedding <=> %s AS distance           -- cosine distance: 0 = same direction
                FROM {MODELS[model]['table']} e JOIN chunks c USING (chunk_id)
                {'WHERE ' + cond if cond else ''}
                ORDER BY distance LIMIT %s""",
            [q, *where.values(), k]).fetchall()


def fulltext(query, k=5):
    """Keyword search with Postgres full-text: stemmed words, stop words dropped, no embeddings.
    plainto_tsquery ANDs the words ('shadow & persona'), which a whole question rarely matches, so the ANDs become
    ORs and ts_rank_cd puts chunks with more (and closer) matching words first."""
    with connect() as conn:
        conn.row_factory = dict_row
        return conn.execute(
            """SELECT c.chunk_id AS id, c.text, c.book, c.cw, c.section, c.heading_path, c.author, c.speakers,
                      c.attribution, c.par_start, c.par_end, c.type, c.section_index, c.chunk_index,
                      ts_rank_cd(c.tsv, q, 32) AS score             -- 32: rank / (rank + 1), so 0..1
               FROM chunks c, CAST(replace(plainto_tsquery('english', %s)::text, '&', '|') AS tsquery) q
               WHERE c.tsv @@ q
               ORDER BY score DESC LIMIT %s""",
            [query, k]).fetchall()


def cite(h):
    """'Aion (CW 9ii) > The Shadow §14–15' style label."""
    book = f"{h['book']} ({h['cw']})" if h["cw"] else h["book"]
    par = ""
    if h["par_start"]:
        par = f" §{h['par_start']}" + (f"–{h['par_end']}" if h["par_end"] != h["par_start"] else "")
    return f"{book} > {h['section']}{par}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=MODELS)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--where", action="append", help='metadata filter, e.g. author="C. G. Jung" (repeatable)')
    ap.add_argument("--full", action="store_true", help="print whole chunks instead of a 600-char preview")
    a = ap.parse_args()
    where = dict((kv.split("=", 1)[0], kv.split("=", 1)[1].strip('"')) for kv in a.where or [])
    for n, h in enumerate(search(a.model, a.query, a.k, where), 1):
        who = h["author"] + (" (inferred)" if h["attribution"] == "inferred" else "")
        print(f"[{n}] dist={h['distance']:.3f}  {cite(h)} ({who}) #{h['chunk_index']}")
        body = h["text"] if a.full else textwrap.shorten(h["text"], 600)
        print(textwrap.indent(textwrap.fill(body, 110), "    "))
