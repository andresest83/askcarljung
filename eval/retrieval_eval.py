"""How good is the search? Tests it on the golden set, like checking Google results against an answer key. No LLM.

For each question, the search returns its 20 best passages, in order. A passage counts as good when it contains,
word for word, one of the quotes the golden set lists for that question. Quotes are the answer key, not chunk ids,
so the key still works if we cut the books into chunks differently. Questions the system must refuse are skipped (they have no quotes).

Example. A question has 3 good quotes (A, B, C), and the search returns:
    1st result: no good quote
    2nd result: contains quote A
    3rd result: no good quote
    4th result: contains quote B
    5th result: no good quote
    ... quote C is nowhere in the 20 results

The scores for that question:
    rank = 2         the first good result is in position 2 (None if there's no good result in the 20)
    hit@1 = 0        no good result in the top 1
    hit@5 = 1        at least one good result in the top 5 (1 = yes, 0 = no)
    recall@5 = 0.67  2 quotes found in the top 5, out of the 3 there are (2 / 3)
    rr = 0.5         1 / rank: a good first result scores 1, a good second result 0.5, none at all 0

recall@k divides by the quotes that could fit in the top k. With 12 good quotes and 5 places, finding 5 scores
5 / 5 = 1, not 5 / 12: a perfect search must be able to reach 1. A chunk can hold 2 quotes, so the score stops at 1.
It counts quotes, not chunks, because chunks overlap by 50 words: one quote found in two chunks would count twice.

The final numbers are averages over all the questions. MRR is the average of rr.

Usage: .venv/bin/python eval/retrieval_eval.py --method qwen3-embedding:4b    (or nomic-embed-text, fulltext)
Each run is added to runs/retrieval_eval.jsonl, with the scores per question and what produced them (git commit,
fingerprints of the golden set and the chunks), so two runs can be compared later.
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


def run_eval(method, golden=GOLDEN, note=""):
    entries = [json.loads(line) for line in Path(golden).open(encoding="utf-8") if line.strip()]
    entries = [e for e in entries if not e["should_refuse"]]
    t0 = time.time()
    rows = []
    for e in entries:
        hits = retrieve(method, e["question"], max(KS))
        rows.append({"id": e["id"], "category": e["category"], **score(hits, e["evidence"]),
                     "top": [h["id"] for h in hits]})
        print(f"{e['id']:4} {e['category']:12} rank={rows[-1]['rank'] or '-':>2}  "
              f"recall@5={rows[-1]['recall@5']:.2f}  {e['question'][:70]}")

    overall = summary(rows)
    cats = {c: summary([r for r in rows if r["category"] == c]) for c in sorted({r["category"] for r in rows})}
    cols = ["n", "hit@1", "hit@5", "hit@10", "hit@20", "recall@5", "recall@20", "MRR"]
    print(f"\n{method}  ({time.time() - t0:.0f}s)\n{'':14}" + "".join(f"{c:>10}" for c in cols))
    for name, s in [*cats.items(), ("ALL", overall)]:
        print(f"{name:14}" + "".join(f"{s[c]:>10}" if c == "n" else f"{s[c]:>10.2f}" for c in cols))

    LOG.parent.mkdir(exist_ok=True)
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "method": method, "note": note,
        # lineage: which code, golden set and chunks produced these numbers
        "commit": git("rev-parse", "--short", "HEAD"), "dirty": bool(git("status", "--porcelain", "src", "eval")),
        "golden_md5": md5(golden), "chunks_md5": md5(CHUNKS),
        "overall": overall, "by_category": cats, "entries": rows,
    }
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"\nlogged to {LOG.relative_to(ROOT)}")
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="qwen3-embedding:4b", choices=METHODS)
    ap.add_argument("--golden", default=GOLDEN)
    ap.add_argument("--note", default="", help="what changed in this run, for the log")
    a = ap.parse_args()
    run_eval(a.method, a.golden, a.note)


if __name__ == "__main__":
    main()
