"""Step 2: split the cleaned books into chunks with metadata -> JSONL.

Strategy: structure-aware packing.
  1. Never cross a section (chapter) boundary: one chunk = one citable place.
  2. Split sections into sentences, pack sentences until CHUNK_WORDS is reached.
  3. Start the next chunk with the last ~OVERLAP_WORDS of the previous one (whole sentences).
  4. Optionally prepend a context header ("Book > Section") to the text that gets embedded.

Usage: python3 src/chunk.py [--size 250] [--overlap 50] [--no-header] [--out chunks.jsonl]
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "corpus" / "jung"
CLEAN = ROOT / "clean"

# Book-level metadata. Decided 2026-10-05: citation + provenance + position; no filter fields (year/period/language).
BOOKS = {
    "collected_papers": dict(book="Collected Papers on Analytical Psychology", source="gutenberg"),
    "psychology_of_the_unconscious": dict(book="Psychology of the Unconscious", source="gutenberg"),
    "theory_of_psychoanalysis": dict(book="The Theory of Psychoanalysis", source="gutenberg"),
    "memories_dreams_reflections": dict(book="Memories, Dreams, Reflections", source="epub"),
    "man_and_his_symbols": dict(book="Man and His Symbols", source="ocr"),
}

# Who actually wrote a section. Default author is Jung.
SECTION_AUTHOR = {
    ("collected_papers", "Editor's Preface to Second Edition"): "Constance E. Long",
    ("psychology_of_the_unconscious", "Translator’s Note"): "Beatrice M. Hinkle",
    ("memories_dreams_reflections", "Introduction"): "Aniela Jaffé",
    ("man_and_his_symbols", "Introduction (John Freeman)"): "John Freeman",
    ("man_and_his_symbols", "Part 2: Ancient Myths and Modern Man"): "Joseph L. Henderson",
    ("man_and_his_symbols", "Part 3: The Process of Individuation"): "Marie-Louise von Franz",
    ("man_and_his_symbols", "Part 4: Symbolism in the Visual Arts"): "Aniela Jaffé",
    ("man_and_his_symbols", "Part 5: Symbols in an Individual Analysis"): "Jolande Jacobi",
    ("man_and_his_symbols", "Conclusion: Science and the Unconscious"): "Marie-Louise von Franz",
}

# Sentence end: . ! ? (optionally followed by a quote/bracket) + space + capital/quote.
# Avoid splitting after initials and common abbreviations ("C. G. Jung", "Dr. Freud", "p. 12").
SENT_END = re.compile(r"(?<!\b[A-Z])(?<!\bDr)(?<!\bMr)(?<!\bMrs)(?<!\bSt)(?<!\bcf)(?<!\bp)(?<!\bvol)(?<!\bi\.e)(?<!\be\.g)"
                      r"([.!?][”’\"')\]]?)\s+(?=[“‘\"'(A-Z])")


def sentences(paragraph):
    parts = SENT_END.split(paragraph)
    # re.split keeps the captured punctuation as separate items: glue it back on
    out = [parts[i] + (parts[i + 1] if i + 1 < len(parts) else "") for i in range(0, len(parts), 2)]
    return [s.strip() for s in out if s.strip()]


def read_sections(slug):
    section, paras = None, []
    for line in (CLEAN / f"{slug}.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            if section:
                yield section, paras
            section, paras = line[3:].strip(), []
        elif line.startswith("# ") or not line.strip():
            continue
        elif line.startswith("### "):           # MDR subsection: keep as a short sentence of its own
            paras.append(line[4:].strip() + ".")
        else:
            paras.append(line.strip())
    if section:
        yield section, paras


def pack(sents, size, overlap):
    """Greedy packing of sentences into chunks of ~size words, with sentence-level overlap."""
    # Sentences longer than a whole chunk (OCR pages without punctuation) are cut by words.
    units = []
    for s in sents:
        w = s.split()
        units += [" ".join(w[i:i + size]) for i in range(0, len(w), size)] if len(w) > size else [s]

    chunks, cur, n = [], [], 0
    for u in units:
        k = len(u.split())
        if cur and n + k > size:
            chunks.append(cur)
            tail, t = [], 0                       # carry the last sentences (<= overlap words) forward
            for prev in reversed(cur):
                pk = len(prev.split())
                if t + pk > overlap:
                    break
                tail.insert(0, prev)
                t += pk
            cur, n = tail, t
        cur.append(u)
        n += k
    if cur and (not chunks or cur != chunks[-1][-len(cur):]):
        chunks.append(cur)
    return [" ".join(c) for c in chunks]


def build(size, overlap, header):
    for slug, meta in BOOKS.items():
        for s_idx, (section, paras) in enumerate(read_sections(slug)):
            sents = [s for p in paras for s in sentences(p)]
            author = SECTION_AUTHOR.get((slug, section), "C. G. Jung")
            for c_idx, text in enumerate(pack(sents, size, overlap)):
                ctx = f"{meta['book']} > {section} ({author})"
                yield {
                    "chunk_id": hashlib.sha1(f"{slug}|{section}|{c_idx}".encode()).hexdigest()[:12],
                    "text": text,                                    # what the LLM sees and quotes
                    "embed_text": f"{ctx}\n\n{text}" if header else text,   # what gets embedded
                    # citation
                    "book": meta["book"], "section": section, "author": author,
                    # provenance / quality
                    "source": meta["source"], "file": f"{slug}.md",
                    # position (neighbour lookup, ordering)
                    "section_index": s_idx, "chunk_index": c_idx, "words": len(text.split()),
                }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=250, help="target words per chunk")
    ap.add_argument("--overlap", type=int, default=50, help="max words carried over")
    ap.add_argument("--no-header", dest="header", action="store_false",
                    help="don't prepend 'Book > Section (Author)' before embedding (for the A/B test)")
    ap.add_argument("--out", default=str(ROOT / "chunks.jsonl"))
    a = ap.parse_args()
    rows = list(build(a.size, a.overlap, a.header))
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    w = sorted(r["words"] for r in rows)
    print(f"size={a.size} overlap={a.overlap} header={a.header}: {len(rows)} chunks, "
          f"words median={w[len(w)//2]} min={w[0]} max={w[-1]}, tiny(<50w)={sum(x < 50 for x in w)} -> {a.out}")
