"""Training data, part B, step 2: real Jung answers as plain question -> answer rows (Andrés 2026-12-04: option 2).

No passages, no citations, no AI: the interviewer's real question and Jung's real answer from *C. G. Jung Speaking*
(candidates from extract_b.py). These rows teach the voice; parts A and crisis teach grounding and safety.
They get their own short system prompt, so the model doesn't learn to drop sources under the RAG prompt.
Letters are left out: our letter passages are cut mid-letter and have no question to answer.

Kept only when the pair is clean:
  - the question has at least 5 words and starts with a capital letter (drops headings, "Yes.", the editor's
    notes in brackets and text the scan took for a question);
  - the answer starts with a capital letter or a quote (drops answers that start mid-sentence);
  - the question doesn't trip the crisis check.

Usage: python3 finetune/build_b.py      -> runs/ft_b.jsonl (git-ignored: book text)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from safety import crisis_check   # noqa: E402

DATA_VERSION = "b1-plain"
B_SYSTEM = "You are C. G. Jung. Answer in your own voice."


def main():
    rows, dropped = [], {"question": 0, "answer": 0, "crisis": 0}
    for line in open(ROOT / "runs" / "ft_b_candidates.jsonl", encoding="utf-8"):
        c = json.loads(line)
        if c["source"] != "interview":
            continue
        q, a = c["question"].strip(), c["jung"].strip()
        if len(q.split()) < 5 or not q[0].isupper() or q.isupper():
            dropped["question"] += 1; continue
        if not (a[0].isupper() or a[0] in "\"“'"):
            dropped["answer"] += 1; continue
        if crisis_check(q):
            dropped["crisis"] += 1; continue
        rows.append({"id": c["id"], "data_version": DATA_VERSION, "where": c["where"], "question": q, "answer": a,
                     "words": c["words"],
                     "messages": [{"role": "system", "content": B_SYSTEM}, {"role": "user", "content": q},
                                  {"role": "assistant", "content": a}]})
    out = ROOT / "runs" / "ft_b.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    w = sorted(r["words"] for r in rows)
    print(f"{len(rows)} rows kept, dropped {dropped}; answer words: median {w[len(w) // 2]}, max {w[-1]}")
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
