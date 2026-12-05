"""Training data, part B, step 1: collect the REAL Jung texts that could become training answers (no AI, no cost).

Part A: an AI (the teacher) wrote the answers. Part B: the answer is Jung's own words. Two sources:
  - letters: every chunk of a letter Jung wrote himself (Neumann, Kirsch, Schmid-Guisan correspondences);
  - interviews: question-and-answer pairs from *C. G. Jung Speaking* (McGuire 1977/1993), where the interviewer's
    question is in italics (src/pdf2md.py) and Jung's answer follows.
Filters, all plain code:
  - answer at least MIN_WORDS words (short replies like "Oh, nineteen." teach nothing);
  - no more than 2% damaged characters (the scan has a few garbled lines);
  - nothing that holds a golden-set quote (the test must stay unseen);
  - letter chunks already used as part-A seeds are marked (`in_part_a`), not dropped.
Step 2 (after Andrés decides the format) turns each candidate into a training row.

Usage: python3 finetune/extract_b.py
Writes runs/ft_b_candidates.jsonl and inbox/ft_b_candidates_sample.md (both git-ignored: book text).
"""
import glob
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "finetune"))
from build_a import golden_quotes, touches_golden   # noqa: E402

SPEAKING = (ROOT / "corpus/jung/raw/Jung-Carl-Gustav/Jung, Carl Gustav/C. G. Jung Speaking [ed. McGuire]"
            / "McGuire, William (ed.) - C. G. Jung Speaking (Princeton, 1993).md")
MIN_WORDS = 60
CLEAN_CHARS = re.compile(r"[A-Za-z0-9\s.,;:!?'\"()\-–—’‘“”…/&%]")


def damaged(text):
    return 1 - len(CLEAN_CHARS.findall(text)) / max(len(text), 1)


def interview_pairs():
    """(section heading, question, answer) for every italic question followed by Jung's answer."""
    section, out = None, []
    paras = [p.strip() for p in SPEAKING.read_text(encoding="utf-8").split("\n\n") if p.strip()]
    is_q = lambda p: p.startswith("*") and p.endswith("*") and len(p) > 3   # noqa: E731
    i = 0
    while i < len(paras):
        p = paras[i]
        if p.startswith("#"):
            section = p.lstrip("# ").strip()
        if is_q(p):
            j, ans = i + 1, []
            while j < len(paras) and not is_q(paras[j]) and not paras[j].startswith("#"):
                ans.append(paras[j]); j += 1
            out.append((section, p.strip("* "), "\n\n".join(ans)))
            i = j
        else:
            i += 1
    return out


def part_a_seeds():
    seeds = set()
    for f in glob.glob(str(ROOT / "runs" / "ft_a_batch*_*.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            seeds.add(r.get("seed_chunk"))
    return seeds - {None}


def main():
    quotes, seeds = golden_quotes(), part_a_seeds()
    rows, dropped = [], Counter()
    for line in open(ROOT / "corpus" / "jung" / "chunks.jsonl", encoding="utf-8"):
        c = json.loads(line)
        if c.get("type") != "letters" or c["author"] != "C. G. Jung":
            continue
        why = ("short" if len(c["text"].split()) < MIN_WORDS else "damaged" if damaged(c["text"]) > .02
               else "golden" if touches_golden(c["text"], quotes) else None)
        if why:
            dropped["letter:" + why] += 1; continue
        rows.append({"id": f"BL-{c['chunk_id']}", "source": "letter", "chunk_id": c["chunk_id"], "book": c["book"],
                     "where": (c.get("heading_path") if isinstance(c.get("heading_path"), str)
                              else " > ".join(c.get("heading_path") or [])), "question": None, "jung": c["text"],
                     "words": len(c["text"].split()), "in_part_a": c["chunk_id"] in seeds})
    for k, (section, q, a) in enumerate(interview_pairs(), 1):
        why = ("short" if len(a.split()) < MIN_WORDS else "damaged" if damaged(q + a) > .02
               else "golden" if touches_golden(a, quotes) else None)
        if why:
            dropped["interview:" + why] += 1; continue
        rows.append({"id": f"BI-{k:03d}", "source": "interview", "chunk_id": None, "book": "C. G. Jung Speaking",
                     "where": section, "question": q, "jung": a, "words": len(a.split()), "in_part_a": False})

    out = ROOT / "runs" / "ft_b_candidates.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = Counter(r["source"] for r in rows)
    print(f"candidates: {len(rows)} ({dict(by)}); letter chunks also used as part-A seeds: "
          f"{sum(r['in_part_a'] for r in rows)}")
    print("dropped:", dict(dropped))
    print("words per answer, median:", sorted(r["words"] for r in rows)[len(rows) // 2])

    rng = random.Random(7)
    lines = ["# Part B candidates: a random sample (real Jung texts, before any AI step)\n",
             f"{len(rows)} candidates: {by['letter']} letter passages, {by['interview']} interview answers. "
             "This is only to show what the raw material looks like.\n"]
    for src in ("interview", "letter"):
        for r in rng.sample([r for r in rows if r["source"] == src], 4):
            lines += [f"\n---\n\n## {r['id']} ({r['book']}; {r['where']})\n"]
            if r["question"]:
                lines += [f"**Interviewer:** {r['question']}\n"]
            lines += ["**Jung:**\n\n> " + r["jung"].replace("\n", "\n> ") + "\n"]
    sample = ROOT / "inbox" / "ft_b_candidates_sample.md"
    sample.write_text("\n".join(lines), encoding="utf-8")
    print(f"-> {out.relative_to(ROOT)}\n-> {sample.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
