"""Experiment (path 2): does rewriting a personal question into Jung's vocabulary help the search?

A person writes "my colleague's arrogance drives me crazy"; Jung wrote "everything that irritates us about others...".
The words don't match, so the search misses. Here a local LLM first rewrites the question into the concepts Jung
would use, then we search with the rewrite. Measured on the 15 personal questions of eval/golden_path2.jsonl:
in how many does at least one answer-key passage reach the top 5 (hit@5) / top 20?

Usage: .venv/bin/python eval/rewrite_test.py [--hyde]     (Ollama + DB needed; free, local)
Result 2026-11-23: neither helped (original hit@5 4/15, rewritten 3/15, hyde 2/15).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rag import LLM, chat                     # noqa: E402
from retrieval_eval import covered            # noqa: E402
from search import DEFAULT_MODEL, search      # noqa: E402

REWRITE = """A person wrote the message below to a guide who answers only from C. G. Jung's writings.
Rewrite it as ONE short search query in the vocabulary Jung himself uses in his books (his concepts and
typical phrases: e.g. projection, shadow, persona, anima, complex, compensation, individuation, the second
half of life, neurosis, meaning, the unconscious). Name the human situation too, in plain words.
No explanation: reply with the query only.

MESSAGE: {q}"""


def rank(hits, evidence):
    for i, h in enumerate(hits, 1):
        if covered(h, evidence):
            return i
    return None


def main():
    entries = [json.loads(l) for l in (ROOT / "eval" / "golden_path2.jsonl").open(encoding="utf-8")]
    entries = [e for e in entries if e["evidence"]]
    res = []
    for e in entries:
        rw = chat(LLM, [{"role": "user", "content": REWRITE.format(q=e["question"])}], think=False)[0].strip().strip('"')
        r0 = rank(search(DEFAULT_MODEL, e["question"], 20), e["evidence"])
        r1 = rank(search(DEFAULT_MODEL, rw, 20), e["evidence"])
        res.append((e["id"], r0, r1, rw))
        print(f"{e['id']}  original rank {r0 or '-':>2}   rewritten rank {r1 or '-':>2}   {rw[:110]}")
    for name, col in (("original", 1), ("rewritten", 2)):
        print(f"{name:9}: hit@5 {sum(1 for r in res if r[col] and r[col] <= 5)}/{len(res)}   "
              f"hit@20 {sum(1 for r in res if r[col])}/{len(res)}")



# Variant 2 ("HyDE"): instead of a query, let the LLM write a short passage as Jung might have written it,
# and search with that. Passages are compared with passages, so the wording is closer to the books.
HYDE = """Write a short paragraph (60-90 words) in the style of C. G. Jung's own books that would answer the
message below: impersonal, general, in his concepts and vocabulary, as if it were a passage from one of his
essays. No greeting, no "you". Reply with the paragraph only.

MESSAGE: {q}"""


def main_hyde():
    entries = [json.loads(l) for l in (ROOT / "eval" / "golden_path2.jsonl").open(encoding="utf-8")]
    res = []
    for e in [e for e in entries if e["evidence"]]:
        p = chat(LLM, [{"role": "user", "content": HYDE.format(q=e["question"])}], think=False)[0].strip()
        r = rank(search(DEFAULT_MODEL, p, 20), e["evidence"])
        res.append(r)
        print(f"{e['id']}  hyde rank {r or '-':>2}   {p[:100]}")
    print(f"hyde     : hit@5 {sum(1 for r in res if r and r <= 5)}/{len(res)}   hit@20 {sum(1 for r in res if r)}/{len(res)}")


if __name__ == "__main__":
    main_hyde() if "--hyde" in sys.argv else main()
