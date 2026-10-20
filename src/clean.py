"""Step 1: clean the raw Jung corpus into one Markdown file per book.

Which books, and how to read each one, comes from the manifest `books.json`:
one cleaning function per book *type* (cw, legacy, ...), not per book.

Output format (input for the chunker in step 2):
    # <Book title>
    ## ... ###### <Heading>    <- the source's own heading hierarchy; the chunker builds the heading path
    SPEAKER: <Name>            <- who is talking from here to the next heading or SPEAKER line
    [329] <paragraph>          <- paragraph with its CW § number
    <paragraph>                <- one paragraph per line, blank line between paragraphs

What gets removed: publisher/scan boilerplate, tables of contents, indexes, bibliographies,
footnotes/endnotes, tables, image references, link markup, footnote markers.

Usage: python3 src/clean.py [--only cw08]
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "corpus" / "jung"
RAW, CLEAN = ROOT / "raw", ROOT / "clean"
MANIFEST = ROOT.parent.parent / "books.json"

SMALL = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "the", "to", "with",
         "von", "van", "de", "der"}


def titlecase(s):
    out = []
    for i, w in enumerate(s.split()):
        if re.fullmatch(r"[IVXL]+\.?", w):                  # roman numerals stay upper
            out.append(w)
            continue
        w = w.lower()
        if i and w in SMALL and not out[-1].endswith(".") and not re.fullmatch(r"[IVXL]+", out[-1]):
            out.append(w)
        else:                                                 # capitalise first letter, even after a quote
            out.append("-".join(re.sub(r"[a-zà-ÿ]", lambda m: m.group().upper(), p, count=1)
                                for p in w.split("-")))       # and each part: "Marie-Louise", "Ostrowski-Sachs"
    return " ".join(out)


def mdr_title(text):
    """'II SCHOOL YEARS' -> 'Chapter II: School Years'; 'APPENDIX II LETTERS…' -> 'Appendix II: Letters…'."""
    m = re.match(r"^(APPENDIX )?([IVXL]+) (.+)$", text)
    if not m:
        return titlecase(text) if text.isupper() else text
    return f"{'Appendix' if m.group(1) else 'Chapter'} {m.group(2)}: {titlecase(m.group(3))}"


def reflow(lines):
    """Hard-wrapped lines -> one paragraph per string."""
    paras, cur = [], []
    for ln in lines:
        if ln.strip():
            cur.append(ln.strip())
        elif cur:
            paras.append(" ".join(cur))
            cur = []
    if cur:
        paras.append(" ".join(cur))
    return paras


def tidy(p):
    p = re.sub(r"\[\d+\]", "", p)                      # footnote markers [12]
    p = re.sub(r"(?<!\w)_([^_]+)_(?!\w)", r"\1", p)    # _italics_
    p = p.replace("\\*", "")                            # escaped OCR asterisks
    p = re.sub(r"\*?!\[[^\]]*\]\([^)]*\)\*?", " ", p)       # inline images (MAHS)
    p = re.sub(r"\[Illustration:[^\]]*\]", "", p)         # Gutenberg figure placeholders
    return re.sub(r"\s{2,}", " ", p).strip()


def is_footnote(p):
    return p.startswith("[Footnote") or re.match(r"^\[\d+\]\s", p) or p == "FOOTNOTES:"


# ---------------------------------------------------------------- Gutenberg
def gutenberg_body(name):
    text = (RAW / name).read_text(encoding="utf-8")
    start = re.search(r"\*\*\* START OF.*\*\*\*", text).end()
    end = re.search(r"\*\*\* END OF.*\*\*\*", text).start()
    body = re.sub(r"\[Illustration(:.*?)?\]", "", text[start:end], flags=re.S)   # figure captions, may span paragraphs
    return body.splitlines()


def split_gutenberg(lines, is_heading, drop, stop):
    """Walk the lines; `is_heading(i)` returns (title, lines_consumed) or None."""
    sections, title, buf, i = [], None, [], 0
    while i < len(lines):
        s = lines[i].strip()
        if stop(s):
            break
        h = is_heading(lines, i)
        if h:
            if title and not drop(title):
                sections.append((title, buf))
            title, buf = h[0], []
            i += h[1]
            continue
        buf.append(lines[i])
        i += 1
    if title and not drop(title):
        sections.append((title, buf))
    return [(t, [tidy(p) for p in reflow(b) if not is_footnote(p)]) for t, b in sections]


def chapter_with_title(lines, i, prefix=""):
    """'CHAPTER IV' followed by a (possibly wrapped) title line."""
    m = re.fullmatch(r"CHAPTER ([IVXL]+)", lines[i].strip())
    if not m:
        return None
    j = i + 1
    while not lines[j].strip():
        j += 1
    t = []
    while lines[j].strip():
        t.append(lines[j].strip())
        j += 1
    name = re.sub(r"\[\d+\]", "", " ".join(t))
    return f"{prefix}Chapter {m.group(1)}: {titlecase(name)}", j - i


def psychology_of_the_unconscious():
    lines = gutenberg_body("pg65903.txt")
    # The table of contents also lists PART I / PART II; the body starts at the 2nd "PART I".
    body_start = [i for i, ln in enumerate(lines) if ln.strip() == "PART I"][1]
    state = {"part": ""}

    def heading(ls, i):
        s = ls[i].strip()
        if s in ("TRANSLATOR’S NOTE", "AUTHOR’S NOTE"):
            return titlecase(s), 1
        if s == "CONTENTS":
            return "Contents", body_start - i       # skip the whole TOC
        if s in ("PART I", "PART II"):
            state["part"] = "Part " + s.split()[1] + " – "
            return None
        if s == "INTRODUCTION":
            return state["part"] + "Introduction", 1
        return chapter_with_title(ls, i, state["part"])

    return split_gutenberg(lines, heading, drop=lambda t: t in ("Contents", "Translator’s Note"),   # editorial (rule G)
                           stop=lambda s: s == "NOTES")      # endnotes + index


# ---------------------------------------------------------------- EPUB -> MD
MDR_DROP = {"Copyright", "CONTENTS", "THE COLLECTED WORKS OF C. G. JUNG", "INDEX",
            "About the Publisher", "Notes",
            "INTRODUCTION", "GLOSSARY"}        # Jaffé's introduction (editorial) + glossary: dropped 2026-10-20


def memories_dreams_reflections():
    sections, title, sub, buf, drop = [], None, None, [], True

    def flush():
        if title and not drop:
            paras = [tidy(p) for p in reflow(buf)]
            sections.append((title, [p for p in paras if p]))

    for ln in (RAW / "memories_dreams_reflections.md").read_text(encoding="utf-8").splitlines():
        ln = re.sub(r"\[(\d+|\*)\]\([^)]*\)", "", ln)          # footnote refs [1](…nts…)
        ln = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", ln)           # images
        ln = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", ln)       # links -> text
        m = re.match(r"^(#{1,3})\s*(.+?)\s*$", ln)
        if m:
            level, text = len(m.group(1)), m.group(2).strip("* ")
            if level == 1:
                flush()
                title, buf, drop = mdr_title(text), [], text in MDR_DROP
            else:                                               # keep subsections inline as ### lines
                buf += ["", f"### {titlecase(text) if text.isupper() else text}", ""]
            continue
        buf.append(ln)
    flush()
    return sections


# ---------------------------------------------------------------- Collected Works (EPUB -> MD)
CW_PARA = re.compile(r"^\[(\d{1,4})\]\s+(.*)")             # "[329]     text": paragraph with its § number
CW_END = re.compile(r"^#+ \**(BIBLIOGRAPHY|INDEX)")       # CW 17 has no bibliography, so INDEX too


def strip_links(s):
    s = re.sub(r"\[(\d+|[*†‡§])\]\([^)]*\)", "", s)        # footnote markers [12](vol_08_ch1fn.html#…)
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)               # images
    return re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)        # other links -> their text


SPEAKER_ROLES = {"Question", "Answer", "Reply", "Remark", "Members", "Participant", "Participants"}
SPEAKER_TITLE = re.compile(r"^(Dr|Mr|Mrs|Ms|Miss|Professor|Prof|Canon|Colonel|Lt\.-Colonel|Wing-Commander)\b")


def is_speaker(text):
    """A speaker label 'Name:'. Yes: 'The Bishop of Southwark:', 'The Chairman (Dr. J. R. Rees):', 'Mrs. Sachs:',
    'Ilse Berg:', 'Question:'. No: '3. Answers to Questions …:', 'Professor Jung was asked two questions:',
    and glossed terms ('Summary:', 'Anāhata:'). A name has a title, or 2+ capitalised words, or is a role."""
    if not text.endswith(":") or len(text) > 70:
        return False
    name = text[:-1].strip()
    words = re.sub(r"\(.*?\)", "", name).split()
    if not words or words[0][0].isdigit() or not all(w[0].isupper() or w in ("of", "the", "von", "de") for w in words):
        return False
    return name in SPEAKER_ROLES or bool(SPEAKER_TITLE.match(name)) or len(words) >= 2


def fix_numbers(out, slug):
    """A § number that goes down is repaired when one of three patterns explains it:
      cross-ref  "[202] 443 In Freud's view…": CW 7's appendix prints the parallel § of the main text in
                 brackets; the real number starts the text
      digits     [122] where §222 belongs, [54] for §654 (EPUB typo: same last two digits)
      typo       anything, as long as the next number continues the sequence ([1300] between §1342 and §1344)
      quote      a short line ("[257] This earthly circle I know well enough."): a cross-referenced quote
                 inside the current §, so it loses its bracket
    Anything else is left as is, reported, and doesn't reset the sequence (CW 6 prints §247 before §246)."""
    idx = [i for i, ln in enumerate(out) if CW_PARA.match(ln)]
    prev = 0
    for k, i in enumerate(idx):
        n, text = CW_PARA.match(out[i]).groups()
        n, want = int(n), prev + 1
        nxt = int(CW_PARA.match(out[idx[k + 1]]).group(1)) if k + 1 < len(idx) else None
        if n <= prev:
            if re.match(rf"{want}\s", text):
                why, text = "cross-ref", text[len(str(want)):].lstrip()
            elif want % 100 == n % 100:
                why = "digits"
            elif nxt == prev + 2:
                why = "typo"
            elif len(text.split()) < 30:
                print(f"  {slug}: [{n}] after §{prev}: quote, bracket dropped")
                out[i] = text
                continue
            else:
                print(f"  {slug}: §{n} after §{prev}: left as is")
                continue
            print(f"  {slug}: §{n} -> §{want} ({why})")
            out[i], n = f"[{want}] {text}", want
        prev = n
    return out


FOREWORD = re.compile(r"FOREWORD|PREFACE|AUTHOR’S NOTE|PREFATORY")
SIGNATURE = re.compile(r"^C\. G\. J(UNG|\.)$")


def forewords(front):
    """Jung's forewords/prefaces sit before §1 without § numbers (decision E, 2026-10-19: keep them).
    Kept: signed 'C. G. JUNG' / 'C. G. J.' or unsigned. Dropped: editorial notes and other signers
    (CW 18's prefatory note is signed MARGARET GAME)."""
    sections, cur = [], None
    for ln in front:
        if ln.startswith("#"):
            title = strip_links(ln).replace("*", "").strip("# ")
            cur = [title, []] if FOREWORD.search(title.upper()) and "EDITORIAL" not in title.upper() else None
            if cur:
                sections.append(cur)
        elif cur is not None and ln.strip():
            cur[1].append(strip_links(ln).replace("*", "").strip())
    out = []
    for title, body in sections:
        # A foreword ends at its signature or date line ("Küsnacht, January, 1943"); what follows is a title
        # page or an epigraph (Aion: "AION / RESEARCHES INTO THE PHENOMENOLOGY / OF THE SELF", Hippolytus).
        ends = [i for i, x in enumerate(body)
                if SIGNATURE.match(x) or (re.search(r"\b1[89]\d\d\b", x) and len(x.split()) <= 6)]
        if ends:
            body = body[:ends[-1] + 1]
        else:
            while body and body[-1].isupper():
                body = body[:-1]
        signers = [x for x in body[-4:] if x.isupper() and len(x.split()) >= 2 and not SIGNATURE.match(x)]
        if signers:
            print(f"  foreword '{title}' dropped: signed {signers[0]}")
            continue
        out += [f"## {titlecase(title) if title.isupper() else title}"] + \
               [tidy(x) for x in body if not SIGNATURE.match(x) and not x.startswith("|")]
    return out


def cw(entry):
    """One CW volume. Body = from the first essay heading above §1 to the first BIBLIOGRAPHY/INDEX heading.
    Decided 2026-10-19: drop footnotes (A) and tables (D), keep § numbers (B), every heading (C)
    and Jung's forewords (E)."""
    lines = (RAW / entry["path"]).read_text(encoding="utf-8").splitlines()
    if "slice" in entry:                                     # a volume cut out of the one-volume edition (Aion)
        a = next(i for i, ln in enumerate(lines) if re.match(entry["slice"][0], ln))
        b = next(i for i, ln in enumerate(lines) if i > a and re.match(entry["slice"][1], ln))
        lines = lines[a:b]
    start = next(i for i, ln in enumerate(lines) if CW_PARA.match(ln))
    while start and (not lines[start - 1].strip() or lines[start - 1].startswith("#")):
        start -= 1                                           # the first essay's headings sit above §1
    end = next((i for i, ln in enumerate(lines) if i > start and CW_END.match(ln)), len(lines))

    out = forewords(lines[:start])
    for ln in lines[start:end]:
        s = strip_links(ln).strip()
        if not s or s.startswith("|"):                       # blank lines, tables
            continue
        m = re.match(r"^(#{1,6})\s*(.+)$", s)
        if m:
            text = m.group(2).replace("*", "").strip(" []")
            if is_speaker(text):                             # speaker turn: "#### The Bishop of Southwark:"
                out.append(f"SPEAKER: {text[:-1].replace('Processor Jung', 'Professor Jung')}")   # source typo
            elif text:
                if re.fullmatch(r"[IVXL]+", text):          # bare part numbers "# II"
                    text = "Part " + text
                level = min(len(m.group(1)) + 1, 6)          # "# " is reserved for the book title
                out.append(f"{'#' * level} {titlecase(text) if text.isupper() else text}")
            continue
        m = CW_PARA.match(s)
        if not m and re.match(r"^\d{1,3}\. .{5,300}—\s?[A-Z]", s.replace("*", "")) and len(s.split()) <= 60:
            continue                                         # figure caption "5. Seven virgins….—Béroalde (1600)"
        body = tidy((m.group(2) if m else s).replace("*", ""))
        if body:
            out.append(f"[{m.group(1)}] {body}" if m else body)
    return fix_numbers(out, entry["slug"])


# ---------------------------------------------------------------- seminars (EPUB -> MD)
# "*Professor Jung*: text" / "*Dr. Jung:* text" / "*Dr. Jung: Citta* is …" (italics run on). The colon is required:
# "*Bread* means …" is a glossed term, not a speaker.
SEM_LABEL = re.compile(r"^\*([^*:]{2,60})(?:\*:|:\*|:)\s*(.*)")
SEM_PRESENTER = re.compile(r"^(?:PRESENTED BY|Paper by) (.+)$")
SEM_RESUME = re.compile(r"^\(From the paper:?\)$")
FN_LINE = re.compile(r"^\[\d+\.?\]\(#?[^)]*(fn|note)")    # footnote text: "[24](#fn24) …", "[208.](…#fn-208) …"


def seminar(entry):
    """Seminar notes: who speaks matters more than in the CW. Decision F-1 (2026-10-19):
      a labeled paragraph belongs to its speaker; the paragraphs after it continue that speaker ("inferred");
      'PRESENTED BY X' / 'Paper by X' / '(From the paper:)' switch to the presenter (the book says so: labeled);
      a chapter/case/lecture heading (level <= 3) resets to the default speaker (Jung lectures unlabeled),
      a lower heading inside a paper keeps the presenter.
    Decision G: only the sessions are kept (no editors' introductions, member lists, footnotes)."""
    lines = (RAW / entry["path"]).read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(lines) if re.match(entry["start"], ln))
    end = next(i for i, ln in enumerate(lines) if i > start and re.match(entry["end"], ln))
    extra = [(re.compile(h[0]), h[1], "join_next" in h) for h in entry["heading_lines"]]
    default = entry["default_speaker"]
    out, who, how, presenter, said, join = [], default, "inferred", None, None, None

    def heading(level, text):
        nonlocal who, how, presenter, said
        out.append(f"{'#' * min(level, 6)} {titlecase(text) if text.isupper() else text}")
        if level <= 3:
            presenter = None
        who, how, said = presenter or default, "inferred", None   # the chunker resets the speaker at headings

    for ln in lines[start:end]:
        if FN_LINE.match(ln) or ln.lstrip().startswith("|"):
            continue
        s = strip_links(ln).strip()
        plain = s.replace("*", "").strip()
        if not plain:
            continue
        if join is not None:                                 # "CHAPTER 1" + next line "Macrobius: Commentarius …"
            heading(join[0], f"{join[1]}: {plain}")
            join = None
            continue
        m = re.match(r"^(#{1,6})\s*(.+)$", s)
        if m:
            heading(len(m.group(1)) + 1, m.group(2).replace("*", "").strip(" []"))
            continue
        hit = next(((lvl, j) for rx, lvl, j in extra if rx.match(plain)), None)
        if hit:
            if hit[1]:
                join = (hit[0], titlecase(plain))
            else:
                heading(hit[0], plain)
            continue
        m = SEM_PRESENTER.match(plain)
        if m:
            name = m.group(1).strip()
            presenter = who = titlecase(name) if name.isupper() else name
            how = "labeled"
            continue
        if SEM_RESUME.match(plain):
            who, how = presenter or who, "labeled"
            continue
        m = SEM_LABEL.match(s)
        if m and is_speaker(m.group(1).strip() + ":"):
            who, how, s = m.group(1).strip(), "labeled", m.group(2)
        text = tidy(s.replace("*", ""))
        if not text:
            continue
        if (who, how) != said:
            out.append(f"SPEAKER{'' if how == 'labeled' else ' (inferred)'}: {who}")
            said = (who, how)
        out.append(text)
        how = "inferred"                                     # the next unlabeled paragraph continues this speaker
    return out


# ---------------------------------------------------------------- letters (EPUB -> MD)
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DATE = re.compile(rf"\b\d{{1,2}}\s+(?:{MONTHS})\.?,?\s+\d{{4}}\b|\b(?:{MONTHS})\.?\s+(?:\d{{1,2}},\s+)?\d{{4}}\b"
                  r"|\b\d{1,2}\s+[A-Z][a-z]{2}\.\s+\d{4}\b")
SALUTATION = re.compile(r"^(Dear|My dear|Very dear|Dearest|Lieber|Liebe|To whom it may concern)\b")
LETTER_CODE = re.compile(r"^(\d{1,3}) ?([A-Z]{1,3})$")      # "12 J" = letter 12 by Jung; "25 MJS" = his secretary
FROM_HEADER = re.compile(r"^(Probably )?[Ff]rom ([A-Z][^:]+?):?$")   # "From Aniela Jaffé", "From Marianne Jung:"
DATE_LINE = lambda s: len(s.split()) <= 6 and bool(DATE.search(s) or re.match(r"^(Christmas|Easter|New Year)\b.*\d{4}$", s))


def letters(entry):
    """One letter = one section ('## Letter 12 (J): 11 September 1933'), so chunks never mix two letters.
    Decision H-1 (2026-10-19): both sides are indexed, each letter attributed to its writer.
    Where a letter starts: at its code line (Neumann, Schmid-Guisan books); otherwise at the header above a
    salutation, and also after a signature that is followed by a new date line within 6 lines (certificates and
    attests have no salutation, and a missed salutation once merged Jung's letter of 26 May 1934 into Kirsch's reply).
    Writer, strongest first: 'From X' header > the book's letter code > signature > letterhead > salutation
    ('Dear Kirsch' -> Jung). The last two are 'inferred'. Header lines (letterhead, address, date) are dropped; the
    date goes in the heading. After the last signature only a P.S. is kept (the rest is notes or editorial text)."""
    lines = (RAW / entry["path"]).read_text(encoding="utf-8").splitlines()
    plain = [strip_links(ln).replace("*", "").strip() for ln in lines]
    codes = entry.get("codes")
    # a signature ends its line ("Yours, JAMES KIRSCH"), or, in capitals, is followed by a short Latin closing
    # ("Yours C. G. JUNG et semper idem."); the capitals rule keeps "Jim went home." from counting as a signature
    signers = [(re.compile(rf"(?:{rx})\.?\s*$"), re.compile(rf"(?P<name>{rx})(?:\s+[a-z]+){{1,3}}\.?\s*$"), who)
               for rx, who in entry.get("signers", [])]

    def signer(s):
        for end, trail, who in signers:
            m = trail.search(s)
            if end.search(s) or (m and m.group("name").isupper()):
                return who
        return None
    out, stats = [], {}

    def split_signed(header, body):
        docs, start = [], 0
        for i, x in enumerate(body):
            if i >= start and signer(x):
                nxt = next((d for d in range(i + 1, min(i + 7, len(body))) if DATE_LINE(body[d])), None)
                if nxt is not None:
                    docs.append((header, body[start:i + 1]))
                    header, start = body[i + 1:nxt + 1], nxt + 1
        return docs + [(header, body[start:])]

    def write(header, body, code=None, number=None):
        writer, how = None, "inferred"
        frm = next((FROM_HEADER.match(h) for h in header if FROM_HEADER.match(h)), None)
        sig = next((x for x in range(len(body) - 1, -1, -1) if signer(body[x])), None)
        if frm:
            writer, how = frm.group(2).strip(), "inferred" if frm.group(1) else "labeled"
        elif code:
            writer, how = codes[code], "labeled"
        elif sig is not None:
            writer, how = signer(body[sig]), "labeled"
        if sig is not None:                                  # after the signature: keep a P.S. only
            tail = body[sig + 1:]
            ps = next((x for x, t in enumerate(tail) if re.match(r"^P\.?\s?S\b", t)), None)
            body = body[:sig + 1] + (tail[ps:] if ps is not None else [])
        if writer is None:
            hit = next((who for rx, who in entry.get("letterhead", []) if header and re.match(rx, header[0])), None) \
                or next((who for rx, who in entry.get("salutation_to", []) if body and re.search(rx, body[0])), None)
            writer = hit or "Unknown writer"
            if writer == "C. G. Jung" and re.search(r"\b(Dr|Prof|Professor)\.? Jung\b", " ".join(body[1:])):
                writer = "an unidentified secretary"         # "I gave Dr. Jung your message": not Jung himself
        text = [t for t in (tidy(x) for x in body) if t]
        if not text:
            return
        date = next((m.group(0) for h in header + body[:1] for m in [DATE.search(h)] if m), None) \
            or next((h for h in header if DATE_LINE(h)), "undated")
        label = f"{number} ({code})" if code else sum(stats.values()) + 1
        out.extend([f"## Letter {label}: {date}", f"SPEAKER{'' if how == 'labeled' else ' (inferred)'}: {writer}"] + text)
        stats[(writer, how)] = stats.get((writer, how), 0) + 1

    for a_rx, b_rx in entry["ranges"]:
        a = next(i for i, s in enumerate(plain) if re.match(a_rx, s))
        b = next(i for i, s in enumerate(plain) if i > a and re.match(b_rx, s))
        keep = [plain[i] for i in range(a, b) if plain[i] and not FN_LINE.match(lines[i])
                and not lines[i].lstrip().startswith(("|", "[*Figure"))]
        if codes:                                            # a letter starts at its code line
            starts = [k for k, s in enumerate(keep) if LETTER_CODE.match(s) and LETTER_CODE.match(s).group(2) in codes]
            for n, k in enumerate(starts):
                doc = keep[k:starts[n + 1] if n + 1 < len(starts) else len(keep)]
                sal = next((x for x in range(1, min(9, len(doc))) if SALUTATION.match(doc[x])), None)
                write(doc[:sal or 1], doc[sal or 1:], *reversed(LETTER_CODE.match(doc[0]).groups()))
            continue
        starts = []                                          # a letter starts at the header above its salutation
        for k in (k for k, s in enumerate(keep) if SALUTATION.match(s)):
            j = k
            while (j > (starts[-1][1] + 1 if starts else 0) and k - j < 6 and len(keep[j - 1].split()) <= 8
                   and not (re.search(r"[.!?]”?$", keep[j - 1]) and len(keep[j - 1].split()) > 5)   # "Calif."
                   and not signer(keep[j - 1])):
                j -= 1
            starts.append((j, k))
        for n, (j, k) in enumerate(starts):
            end = starts[n + 1][0] if n + 1 < len(starts) else len(keep)
            for header, body in split_signed(keep[j:k], keep[k:end]):
                write(header, body)
    for (w, h), v in sorted(stats.items()):
        print(f"  {entry['slug']}: {v:3d} letters by {w} ({h})")
    return out


# ---------------------------------------------------------------- authored books (EPUB -> MD)
def book(entry):
    """Authored prose with headings (Red Book, Man and His Symbols). From the manifest:
      ranges        [start, end] pairs matched on the plain text of a line (several = skip what lies between)
      heading_lines [raw regex, level]: headings without '#' (the Red Book's links back to the contents page)
      drop_lines    plain lines to drop (folio markers, page markers); strip: inline noise to remove
      authors       [heading regex, author, clean title]: who wrote from that heading on (MAHS parts)
    An italic line right after an image is the editors' caption: dropped."""
    lines = (RAW / entry["path"]).read_text(encoding="utf-8").splitlines()
    plain = [re.sub(r"\s+", " ", strip_links(ln).replace("*", "")).strip() for ln in lines]
    heads = [(re.compile(rx), lvl) for rx, lvl in entry.get("heading_lines", [])]
    drops = [re.compile(rx) for rx in entry.get("drop_lines", [])]
    strips = [re.compile(rx) for rx in entry.get("strip", [])]
    authors = [(re.compile(a[0]), a[1], a[2]) for a in entry.get("authors", [])]
    default = author = entry.get("author", "C. G. Jung")
    out = []
    for a_rx, b_rx in entry["ranges"]:
        a = next(i for i, s in enumerate(plain) if re.match(a_rx, s))
        b = next(i for i, s in enumerate(plain) if i > a and re.match(b_rx, s))
        after_image, in_notes = False, False
        for raw, s in zip(lines[a:b], plain[a:b]):
            if FN_LINE.match(raw):                           # a notes block: its later paragraphs carry no marker
                in_notes = True                              # ("Phanes is Jung's God …" is Shamdasani), so skip
                continue                                     # everything up to the next heading
            if raw.lstrip().startswith("!["):
                after_image = True
                continue
            if not raw.strip():
                continue
            caption, after_image = after_image and raw.lstrip().startswith("*"), False
            m = re.match(r"^(#{1,6})(\s|$)", raw)
            level = len(m.group(1)) + 1 if m else next((lvl for rx, lvl in heads if rx.match(raw)), None)
            if not level and (in_notes or caption or not s or raw.lstrip().startswith("|") or any(d.match(s) for d in drops)):
                continue
            if level:
                in_notes = False
                title = s.lstrip("# ").strip()
                if not title:
                    continue
                hit = next(((who, t) for rx, who, t in authors if rx.match(title)), None)
                if hit:
                    author, title = hit
                out.append(f"{'#' * min(level, 6)} {titlecase(title) if title.isupper() else title}")
                if author != default:                        # the chunker resets to the default at every heading
                    out.append(f"SPEAKER: {author}")
                continue
            for rx in strips:
                s = rx.sub("", s)
            text = tidy(s)
            if text:
                out.append(text)
    return out


# ---------------------------------------------------------------- main
LEGACY = {"psychology_of_the_unconscious": psychology_of_the_unconscious,
          "memories_dreams_reflections": memories_dreams_reflections}


def legacy(entry):
    """Books cleaned by their own hand-written function (sections of paragraphs)."""
    return [x for title, paras in LEGACY[entry["slug"]]() for x in [f"## {title}"] + paras]


TYPES = {"legacy": legacy, "cw": cw, "seminar": seminar, "letters": letters, "book": book}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="clean just this slug")
    a = ap.parse_args()
    CLEAN.mkdir(exist_ok=True)
    report = []
    for entry in json.loads(MANIFEST.read_text(encoding="utf-8")):
        if a.only and entry["slug"] != a.only:
            continue
        lines = [ln for ln in TYPES[entry["type"]](entry)
                 if re.search(r"[A-Za-zÀ-ÿ0-9]", ln)]           # escaped separators "\\\\\\_" are not text
        (CLEAN / f"{entry['slug']}.md").write_text("\n\n".join([f"# {entry['book']}"] + lines) + "\n", encoding="utf-8")
        text = [ln for ln in lines if not ln.startswith(("#", "SPEAKER"))]
        r = {"slug": entry["slug"], "book": entry["book"], "words": sum(len(ln.split()) for ln in text),
             "headings": sum(ln.startswith("#") for ln in lines), "paragraphs": len(text),
             "numbered": sum(bool(CW_PARA.match(ln)) for ln in text),
             "speakers": sorted({ln.split(": ", 1)[1] for ln in lines if ln.startswith("SPEAKER")})}
        report.append(r)
        print(f"{r['slug']:30s} words={r['words']:7d} headings={r['headings']:4d} "
              f"paragraphs={r['paragraphs']:5d} numbered(§)={r['numbered']:5d} speakers={len(r['speakers'])}")
    if not a.only:
        (CLEAN / "clean_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
