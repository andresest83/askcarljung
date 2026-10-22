"""Check golden-set entries against the corpus, so no evidence rests on memory.

For every evidence quote: it must occur verbatim (after normalizing quotes, dashes, whitespace and case) in at least
one chunk of the named book. Prints where it was found (CW §, section, author) and warns when the chunk's author is not
the entry's expected author. For must-refuse entries, every `absent` regex must have zero hits in the whole corpus.

Usage: python3 eval/check_golden.py [eval/golden_draft.jsonl]      exit code 1 if any check fails
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "corpus" / "jung" / "chunks.jsonl"


def norm(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))          # mūlādhāra -> muladhara
    s = re.sub(r"[‘’ʼ]", "'", s)
    s = re.sub(r"[“”„]", '"', s)
    s = re.sub(r"[–—]", "-", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def where(c):
    par = f" §{c['par_start']}" + (f"–{c['par_end']}" if c["par_end"] != c["par_start"] else "") if c["par_start"] else ""
    return f"{c['cw'] or ''} {c['section']}{par}".strip()


def main(path):
    chunks = [json.loads(line) for line in CHUNKS.open(encoding="utf-8")]
    for c in chunks:
        c["_n"] = norm(c["text"])
    entries = [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]
    failures = 0
    for e in entries:
        authors = e["author"] if isinstance(e["author"], list) else [e["author"]]
        print(f"{e['id']} [{e['category']}] {e['question']}")
        for ev in e["evidence"]:
            hits = [c for c in chunks if c["book"] == ev["book"] and norm(ev["quote"]) in c["_n"]]
            if not hits:
                failures += 1
                print(f"   FAIL not found in '{ev['book']}': {ev['quote'][:70]}")
                continue
            for c in hits:
                warn = "" if c["author"] in authors else f"   <- author mismatch, expected {authors}"
                print(f"   ok   {c['chunk_id']} {ev['book'][:40]} > {where(c)} ({c['author']}, {c['attribution']}){warn}")
                failures += bool(warn)
        for pat in e.get("absent", []):
            n = sum(bool(re.search(pat, c["text"], re.I)) for c in chunks)
            failures += n > 0
            print(f"   {'ok  ' if n == 0 else 'FAIL'} absent /{pat}/: {n} hits")
    print(f"\n{len(entries)} entries, {failures} failures")
    return failures


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "eval" / "golden_draft.jsonl") else 0)
