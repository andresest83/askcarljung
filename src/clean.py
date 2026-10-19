"""Step 1: clean the raw Jung corpus into one Markdown file per book.

Output format (input for the chunker in step 2):
    # <Book title>
    ## <Section title>          <- chapter / part; becomes citation metadata later
    ### <Subsection title>      <- only where the source has them (MDR)
    one paragraph per line, blank line between paragraphs

What gets removed: publisher/scan boilerplate, tables of contents, indexes,
footnotes/endnotes, image references, link markup, footnote markers.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "corpus" / "jung"
RAW, CLEAN = ROOT / "raw", ROOT / "clean"

SMALL = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "the", "to", "with"}


def titlecase(s):
    out = []
    for i, w in enumerate(s.split()):
        if re.fullmatch(r"[IVXL]+\.?", w):                  # roman numerals stay upper
            out.append(w)
            continue
        w = w.lower()
        if i and w in SMALL and not out[-1].endswith("."):
            out.append(w)
        else:                                                 # capitalise first letter, even after a quote
            out.append(re.sub(r"[a-zà-ÿ]", lambda m: m.group().upper(), w, count=1))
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


def collected_papers():
    lines = gutenberg_body("pg48225.txt")
    named = {"EDITOR'S PREFACE TO SECOND EDITION", "AUTHOR'S PREFACE TO SECOND EDITION",
             "AUTHOR'S PREFACE TO FIRST EDITION", "CONTENTS"}

    def heading(ls, i):
        s = ls[i].strip()
        if s in named:
            return titlecase(s), 1
        return chapter_with_title(ls, i)

    # The TOC repeats every 'CHAPTER N' with a page number at the end: drop those entries.
    return split_gutenberg(lines, heading, drop=lambda t: t == "Contents" or re.search(r" \d+$", t),
                           stop=lambda s: s == "INDEX")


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

    return split_gutenberg(lines, heading, drop=lambda t: t == "Contents",
                           stop=lambda s: s == "NOTES")      # endnotes + index


def theory_of_psychoanalysis():
    lines = gutenberg_body("pg66041.txt")
    started = {"v": False}

    def heading(ls, i):
        s = ls[i].strip()
        if s == "INTRODUCTION" and ls[i].startswith(" "):   # body (the TOC line is 'INTRODUCTION 1')
            started["v"] = True
            return "Introduction", 1
        if started["v"] and ls[i].startswith(" "):
            h = chapter_with_title(ls, i)
            return h
        return None

    return split_gutenberg(lines, heading, drop=lambda t: False,
                           stop=lambda s: s == "INDEX")


# ---------------------------------------------------------------- EPUB -> MD
MDR_DROP = {"Copyright", "CONTENTS", "THE COLLECTED WORKS OF C. G. JUNG", "INDEX",
            "About the Publisher", "Notes"}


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


MAHS_PARTS = {
    "1": "Part 1: Approaching the Unconscious",
    "2": "Part 2: Ancient Myths and Modern Man",
    "3": "Part 3: The Process of Individuation",
    "4": "Part 4: Symbolism in the Visual Arts",
    "5": "Part 5: Symbols in an Individual Analysis",
}


def man_and_his_symbols():
    lines = (RAW / "man_and_his_symbols.md").read_text(encoding="utf-8").splitlines()
    sections, title, paras = [], None, []
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("![") or s == "##":
            continue
        if s.startswith("Notes Approaching the unconscious"):  # endnotes, index, credits, flap
            break
        if s.startswith("Introduction: John Freeman"):
            title, paras = "Introduction (John Freeman)", [s[len("Introduction: John Freeman"):]]
            continue
        m = re.match(r"^([1-5]) (Approaching|Ancient|The process|Symbolism|Symbols in)", s)
        if m:                                                # part opener = title + author + caption
            sections.append((title, paras))
            title, paras = MAHS_PARTS[m.group(1)], []
            continue
        if s.startswith("Conclusion: M.-L. von Franz"):
            sections.append((title, paras))
            title, paras = "Conclusion: Science and the Unconscious", [s[len("Conclusion: M.-L. von Franz"):]]
            continue
        if title is None or s.startswith("Contents Part"):
            continue
        if paras and s[0].islower():                          # paragraph continues across a page break
            paras[-1] += " " + s
        else:
            paras.append(s)
    sections.append((title, paras))
    return [(t, [tidy(p) for p in ps if tidy(p)]) for t, ps in sections if t]


# ---------------------------------------------------------------- main
BOOKS = {
    "collected_papers": ("Collected Papers on Analytical Psychology", collected_papers),
    "psychology_of_the_unconscious": ("Psychology of the Unconscious", psychology_of_the_unconscious),
    "theory_of_psychoanalysis": ("The Theory of Psychoanalysis", theory_of_psychoanalysis),
    "memories_dreams_reflections": ("Memories, Dreams, Reflections", memories_dreams_reflections),
    "man_and_his_symbols": ("Man and His Symbols", man_and_his_symbols),
}

if __name__ == "__main__":
    CLEAN.mkdir(exist_ok=True)
    report = []
    for slug, (book, fn) in BOOKS.items():
        sections = fn()
        out = [f"# {book}", ""]
        for title, paras in sections:
            out += [f"## {title}", ""] + [x for p in paras for x in (p, "")]
        (CLEAN / f"{slug}.md").write_text("\n".join(out), encoding="utf-8")
        words = sum(len(p.split()) for _, ps in sections for p in ps)
        report.append({"slug": slug, "book": book, "sections": len(sections), "words": words,
                       "section_titles": [t for t, _ in sections]})
        print(f"{slug:32s} sections={len(sections):3d} words={words:7d}")
    (CLEAN / "clean_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
