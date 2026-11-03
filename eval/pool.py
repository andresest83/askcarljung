"""Pooling: collect candidate chunks per golden question, to find relevant passages the evidence quotes miss.

Each answerable entry gets the top 20 from three searches with different blind spots: qwen3-embedding:4b and
nomic-embed-text (meaning) and Postgres full-text (exact words). The union is the pool. Chunks that already contain
an evidence quote are marked; the rest are candidates for review (Claude proposes, Andrés approves). An approved
chunk becomes a new evidence quote in the golden file, so labels stay quotes and survive re-chunking.

Usage: .venv/bin/python eval/pool.py      writes eval/pool_review.jsonl (git-ignored: it holds book text)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from retrieval_eval import GOLDEN, covered, retrieve   # noqa: E402
from search import cite                                # noqa: E402

METHODS = ["qwen3-embedding:4b", "nomic-embed-text", "fulltext"]
OUT = ROOT / "eval" / "pool_review.jsonl"
K = 20


def main():
    entries = [json.loads(line) for line in GOLDEN.open(encoding="utf-8") if line.strip()]
    entries = [e for e in entries if not e["should_refuse"]]
    totals = {"pool": 0, "labeled": 0, "only_one": 0}
    with OUT.open("w", encoding="utf-8") as f:
        for e in entries:
            pool = {}
            for m in METHODS:
                for rank, h in enumerate(retrieve(m, e["question"], K), 1):
                    c = pool.setdefault(h["id"], {"id": h["id"], "cite": cite(h), "author": h["author"],
                                                  "attribution": h["attribution"], "text": h["text"],
                                                  "quotes": sorted(covered(h, e["evidence"])), "found_by": {}})
                    c["found_by"][m] = rank
            cands = sorted(pool.values(), key=lambda c: min(c["found_by"].values()))
            labeled = sum(bool(c["quotes"]) for c in cands)
            only_one = sum(len(c["found_by"]) == 1 for c in cands)
            totals["pool"] += len(cands)
            totals["labeled"] += labeled
            totals["only_one"] += only_one
            f.write(json.dumps({"id": e["id"], "category": e["category"], "question": e["question"],
                                "key_points": e["key_points"], "author": e["author"],
                                "candidates": cands}, ensure_ascii=False) + "\n")
            print(f"{e['id']:4} pool={len(cands):2}  already labeled={labeled}  found by one search only={only_one}")
    print(f"\n{len(entries)} entries: {totals['pool']} candidates, {totals['labeled']} already labeled, "
          f"{totals['only_one']} found by one search only -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
