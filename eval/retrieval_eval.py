"""Retrieval metrics on the golden set: does the search put the evidence in its top k? (no LLM)

A retrieved chunk is relevant when it contains one of the entry's evidence quotes, matched as in check_golden.py.
So the labels are quotes, not chunk ids, and survive re-chunking. Must-refuse entries are skipped (no evidence).
Per entry, from the top 20:
  rank      position of the first relevant chunk (None = not in the top 20)
  hit@k     1 if rank <= k
  recall@k  evidence quotes found in the top k / the most that could fit: min(k, all the entry's quotes), capped at 1.
            Without the cap, an entry with 12 quotes could never pass 5/12 at k=5 even with a perfect search.
            Quotes, not chunks: the 50-word overlap can put one quote in two chunks, and that would count it twice.
  MRR       mean of 1/rank over the entries (0 when not found)

Usage: .venv/bin/python eval/retrieval_eval.py --method qwen3-embedding:4b    (or nomic-embed-text, fulltext)
Each run is appended to runs/retrieval_eval.jsonl with what produced it (git commit, file hashes) and per-entry ranks.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from check_golden import CHUNKS, norm      # noqa: E402  (eval/ is on sys.path: it holds this script)
from index import MODELS                   # noqa: E402
from search import fulltext, search        # noqa: E402

GOLDEN = ROOT / "eval" / "golden_draft.jsonl"
LOG = ROOT / "runs" / "retrieval_eval.jsonl"
METHODS = [*MODELS, "fulltext"]
KS = (1, 5, 10, 20)


def retrieve(method, question, k):
    return fulltext(question, k) if method == "fulltext" else search(method, question, k)


def covered(hit, evidence):
    """Indexes of the evidence quotes this chunk contains (quote must be in a chunk of the named book)."""
    t = norm(hit["text"])
    return {i for i, ev in enumerate(evidence) if ev["book"] == hit["book"] and norm(ev["quote"]) in t}


def score(hits, evidence):
    per = [covered(h, evidence) for h in hits]
    rank = next((n for n, c in enumerate(per, 1) if c), None)
    s = {"rank": rank, "rr": 1 / rank if rank else 0.0}
    for k in KS:
        found = set().union(*per[:k])
        s[f"hit@{k}"] = int(bool(found))
        s[f"recall@{k}"] = min(1.0, len(found) / min(k, len(evidence)))   # one chunk can hold 2 quotes, hence min(1, …)
    return s


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows)


def summary(rows):
    return {"n": len(rows), "MRR": mean(rows, "rr"),
            **{m: mean(rows, m) for k in KS for m in (f"hit@{k}", f"recall@{k}")}}


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="qwen3-embedding:4b", choices=METHODS)
    ap.add_argument("--golden", default=GOLDEN)
    ap.add_argument("--note", default="", help="what changed in this run, for the log")
    a = ap.parse_args()

    entries = [json.loads(line) for line in Path(a.golden).open(encoding="utf-8") if line.strip()]
    entries = [e for e in entries if not e["should_refuse"]]
    t0 = time.time()
    rows = []
    for e in entries:
        hits = retrieve(a.method, e["question"], max(KS))
        rows.append({"id": e["id"], "category": e["category"], **score(hits, e["evidence"]),
                     "top": [h["id"] for h in hits]})
        print(f"{e['id']:4} {e['category']:12} rank={rows[-1]['rank'] or '-':>2}  "
              f"recall@5={rows[-1]['recall@5']:.2f}  {e['question'][:70]}")

    overall = summary(rows)
    cats = {c: summary([r for r in rows if r["category"] == c]) for c in sorted({r["category"] for r in rows})}
    cols = ["n", "hit@1", "hit@5", "hit@10", "hit@20", "recall@5", "recall@20", "MRR"]
    print(f"\n{a.method}  ({time.time() - t0:.0f}s)\n{'':14}" + "".join(f"{c:>10}" for c in cols))
    for name, s in [*cats.items(), ("ALL", overall)]:
        print(f"{name:14}" + "".join(f"{s[c]:>10}" if c == "n" else f"{s[c]:>10.2f}" for c in cols))

    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "method": a.method, "note": a.note,
            # lineage: which code, golden set and chunks produced these numbers
            "commit": git("rev-parse", "--short", "HEAD"), "dirty": bool(git("status", "--porcelain", "src", "eval")),
            "golden_md5": md5(a.golden), "chunks_md5": md5(CHUNKS),
            "overall": overall, "by_category": cats, "entries": rows}) + "\n")
    print(f"\nlogged to {LOG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
