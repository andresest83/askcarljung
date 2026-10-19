"""Semantic search over one model's collection (no LLM yet).

Usage: .venv/bin/python src/search.py --model nomic-embed-text "What is the function of dreams?"
       add --where author="C. G. Jung" to filter by metadata
"""
import argparse
import textwrap

from index import collection, embed


def search(model, query, k=5, where=None):
    col = collection(model)
    res = col.query(query_embeddings=embed(model, [query], "query"), n_results=k, where=where)
    return [dict(id=i, text=d, distance=dist, **m)
            for i, d, dist, m in zip(res["ids"][0], res["documents"][0], res["distances"][0], res["metadatas"][0])]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--model", default="nomic-embed-text")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--where", help='metadata filter, e.g. author="C. G. Jung"')
    ap.add_argument("--full", action="store_true", help="print whole chunks instead of a 600-char preview")
    a = ap.parse_args()
    where = None
    if a.where:
        key, val = a.where.split("=", 1)
        where = {key: val.strip('"')}
    for n, h in enumerate(search(a.model, a.query, a.k, where), 1):
        print(f"[{n}] dist={h['distance']:.3f}  {h['book']} > {h['section']} ({h['author']}) #{h['chunk_index']}")
        body = h["text"] if a.full else textwrap.shorten(h["text"], 600)
        print(textwrap.indent(textwrap.fill(body, 110), "    "))
