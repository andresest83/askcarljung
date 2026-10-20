"""Step 2: split the cleaned books into chunks with metadata -> JSONL.

Books come from the manifest (books.json). Each cleaned file is parsed into sections: the text between two headings,
with its heading path and, per paragraph, its speaker and CW § number. Chunks never cross a heading (decision C).

Two strategies (decided 2026-10-05 / 2026-10-20):
  prose  (one speaker): split into sentences, pack them to ~SIZE words, carry the last ~OVERLAP words forward.
  turns  (2+ speakers: seminars, CW 18 discussions): a turn = consecutive paragraphs of one speaker. A short turn
         (< SHORT words, usually a question) sticks to the turn after it, because an answer means little without its
         question. A chunk closes when the main speaker changes. Speaker labels stay inline in the text.

The embedding header (decision 2026-10-20): book (+ CW volume) > the 2 deepest headings (author[, source type]).
No § numbers in the header: they carry no meaning for the vector; they stay in the metadata for citations.

Usage: python3 src/chunk.py [--size 250] [--overlap 50] [--no-header] [--out chunks.jsonl]
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "corpus" / "jung"
CLEAN = ROOT / "clean"
MANIFEST = ROOT.parent.parent / "books.json"
SHORT = 50                                   # words: a turn shorter than this sticks to the next turn

# Speaker labels -> real person. Jung is an exact list, never a substring: "Mrs. Jung" (Emma Jung) and
# "Marianne Jung" are other people.
JUNG = {"C. G. Jung", "Dr. Jung", "Professor Jung", "Professor C. G. Jung"}
ALIASES = {"Mrs. Jung": "Emma Jung"}
ROLES = {"Question", "Answer", "Reply", "Remark", "Members", "Participant", "Participants"}   # never Jung (checked)
KIND = {"seminar": "seminar notes", "letters": "letter"}

# Sentence end: . ! ? (optionally followed by a quote/bracket) + space + capital/quote.
# Avoid splitting after initials and common abbreviations ("C. G. Jung", "Dr. Freud", "p. 12").
SENT_END = re.compile(r"(?<!\b[A-Z])(?<!\bDr)(?<!\bMr)(?<!\bMrs)(?<!\bSt)(?<!\bcf)(?<!\bp)(?<!\bvol)(?<!\bi\.e)(?<!\be\.g)"
                      r"([.!?][”’\"')\]]?)\s+(?=[“‘\"'(A-Z])")
PARA = re.compile(r"^\[(\d{1,4})\] (.*)")
SPEAKER = re.compile(r"^SPEAKER( \(inferred\))?: (.+)$")


def person(label):
    if label in JUNG:
        return "C. G. Jung"
    if label in ROLES:
        return "an unidentified participant"
    return ALIASES.get(label, label)


def sentences(paragraph):
    parts = SENT_END.split(paragraph)
    # re.split keeps the captured punctuation as separate items: glue it back on
    out = [parts[i] + (parts[i + 1] if i + 1 < len(parts) else "") for i in range(0, len(parts), 2)]
    return [s.strip() for s in out if s.strip()]


def read_sections(slug):
    """Yield (heading_path, paragraphs); a paragraph = dict(text, speaker, label, inferred, par).
    speaker = the real person; label = how the text names them inline ("Emma Jung", but "Question" for roles)."""
    path, paras, who, label, inferred, par = [], [], "C. G. Jung", "C. G. Jung", False, None
    for line in (CLEAN / f"{slug}.md").read_text(encoding="utf-8").split("\n\n")[1:]:   # [0] is "# Book"
        line = line.strip()
        m = re.match(r"^(#{2,6}) (.+)$", line)
        if m:
            if paras:
                yield path, paras
            level = len(m.group(1)) - 2                     # "##" = depth 0
            path = path[:level] + [m.group(2)]
            paras, who, label, inferred, par = [], "C. G. Jung", "C. G. Jung", False, None   # reset at every heading
            continue
        m = SPEAKER.match(line)
        if m:
            who, inferred = person(m.group(2)), bool(m.group(1))
            label = m.group(2) if m.group(2) in ROLES else who
            continue
        m = PARA.match(line)
        if m:
            par, line = int(m.group(1)), m.group(2)
        paras.append(dict(text=line, speaker=who, label=label, inferred=inferred, par=par))
    if paras:
        yield path, paras


def pack(units, size, overlap):
    """Greedy packing of (sentence, …) units into chunks of ~size words, with sentence-level overlap.
    A unit is a tuple whose first item is the sentence; the other items (§, label, …) travel with it."""
    # Sentences longer than a whole chunk are cut by words; the pieces after the first lose a "first-of-turn" flag.
    split = []
    for u in units:
        w = u[0].split()
        if len(w) <= size:
            split.append(u)
            continue
        for i in range(0, len(w), size):
            split.append((" ".join(w[i:i + size]),) + u[1:-1] + ((u[-1] and i == 0,) if len(u) > 2 else u[-1:]))
    chunks, cur, n = [], [], 0
    for u in split:
        k = len(u[0].split())
        if cur and n + k > size:
            chunks.append(cur)
            tail, t = [], 0                       # carry the last sentences (<= overlap words) forward
            for prev in reversed(cur):
                pk = len(prev[0].split())
                if t + pk > overlap:
                    break
                tail.insert(0, prev)
                t += pk
            cur, n = tail, t
        cur.append(u)
        n += k
    if cur and (not chunks or cur != chunks[-1][-len(cur):]):
        chunks.append(cur)
    return chunks


def prose_chunks(paras, size, overlap):
    units = [(s, p["par"]) for p in paras for s in sentences(p["text"])]
    for c in pack(units, size, overlap):
        yield " ".join(s for s, _ in c), [p for _, p in c if p is not None], {paras[0]["speaker"]}, \
            paras[0]["speaker"], any(p["inferred"] for p in paras)


def turn_chunks(paras, size, overlap):
    """Decision C (2026-10-20): turns -> groups (short turns glued to the turn after them) -> chunks of one main
    speaker. Units are (sentence, §, label, first-of-turn): a chunk that starts mid-turn gets the label repeated."""
    turns = []                                           # [speaker, label, inferred, [paras]]
    for p in paras:
        if turns and (turns[-1][0], turns[-1][1]) == (p["speaker"], p["label"]):
            turns[-1][3].append(p)
            turns[-1][2] = turns[-1][2] or p["inferred"]
        else:
            turns.append([p["speaker"], p["label"], p["inferred"], [p]])
    words = lambda t: sum(len(p["text"].split()) for p in t[3])
    groups, pending = [], []                             # group = (main speaker, [turns])
    for t in turns:
        pending.append(t)
        if words(t) >= SHORT:
            groups.append((t[0], pending))
            pending = []
    if pending:                                          # short turns at the end stick to the previous group
        if groups:
            groups[-1][1].extend(pending)
        else:
            groups.append((pending[-1][0], pending))

    def emit(units, speakers, main, inferred):
        for c in pack(units, size, overlap):
            text = " ".join(f"{label}: {s}" if first or i == 0 else s for i, (s, _, label, first) in enumerate(c))
            yield text, [p for _, p, _, _ in c if p is not None], speakers, main, inferred

    cur, cur_main, cur_inf, cur_speakers = [], None, False, set()
    for main, ts in groups:
        units = [(s, p["par"], t[1], i == 0 and j == 0)
                 for t in ts for j, p in enumerate(t[3]) for i, s in enumerate(sentences(p["text"]))]
        n_cur, n_new = sum(len(u[0].split()) for u in cur), sum(len(u[0].split()) for u in units)
        if cur and (main != cur_main or n_cur + n_new > size):
            yield from emit(cur, cur_speakers, cur_main, cur_inf)
            cur, cur_speakers, cur_inf = [], set(), False
        cur += units
        cur_main = main
        cur_inf = cur_inf or any(t[2] for t in ts if t[0] == main)
        cur_speakers |= {t[0] for t in ts}
    if cur:
        yield from emit(cur, cur_speakers, cur_main, cur_inf)


def build(size, overlap, header):
    for entry in json.loads(MANIFEST.read_text(encoding="utf-8")):
        slug, book = entry["slug"], entry["book"]
        title = f"{book} ({entry['cw']})" if entry.get("cw") else book
        kind = KIND.get(entry["type"])
        for s_idx, (path, paras) in enumerate(read_sections(slug)):
            multi = len({(p["speaker"], p["label"]) for p in paras}) > 1
            chunker = turn_chunks if multi else prose_chunks
            for c_idx, (text, pars, speakers, author, inferred) in enumerate(chunker(paras, size, overlap)):
                ctx = " > ".join([title] + path[-2:]) + f" ({author}{', ' + kind if kind else ''})"
                row = {
                    "chunk_id": hashlib.sha1(f"{slug}|{s_idx}|{c_idx}".encode()).hexdigest()[:12],
                    "text": text,                                          # what the LLM sees and quotes
                    "embed_text": f"{ctx}\n\n{text}" if header else text,  # what gets embedded
                    # citation
                    "book": book, "cw": entry.get("cw", ""), "section": path[-1] if path else "",
                    "heading_path": " > ".join(path), "author": author,
                    "speakers": "; ".join(sorted(speakers)), "attribution": "inferred" if inferred else "labeled",
                    "par_start": min(pars) if pars else None, "par_end": max(pars) if pars else None,
                    # provenance
                    "source": entry["source"], "type": entry["type"], "file": f"{slug}.md",
                    # position (neighbour lookup, ordering)
                    "section_index": s_idx, "chunk_index": c_idx, "words": len(text.split()),
                    "strategy": "turns" if multi else "prose",
                }
                yield row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=250, help="target words per chunk")
    ap.add_argument("--overlap", type=int, default=50, help="max words carried over")
    ap.add_argument("--no-header", dest="header", action="store_false",
                    help="don't prepend the 'Book > headings (Author)' header before embedding (for the A/B test)")
    ap.add_argument("--out", default=str(ROOT / "chunks.jsonl"))
    a = ap.parse_args()
    rows = list(build(a.size, a.overlap, a.header))
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    w = sorted(r["words"] for r in rows)
    print(f"size={a.size} overlap={a.overlap} header={a.header}: {len(rows)} chunks, "
          f"words median={w[len(w)//2]} min={w[0]} max={w[-1]}, tiny(<50w)={sum(x < 50 for x in w)} -> {a.out}")
