"""Scanned-book PDF (with an OCR text layer) -> Markdown, for books that only exist as PDF.

Written for "C. G. Jung Speaking" (Princeton), whose PDF has an Acrobat ClearScan OCR layer. markitdown
turned its justified lines into tables, so this reads the text layer line by line with PyMuPDF instead:
  - drops the running header at the top of each page (section title or year) and the footnotes (small font);
  - glues words split by a soft hyphen at the end of a line ("acquaint-" + "ances");
  - starts a new paragraph at an indented line or where the font changes; the interviewers' questions
    (set in a 10.1 pt italic, answers in 10.3 pt roman; the PDF doesn't flag italics) become *italics*;
  - turns centred all-caps lines (section titles) into "## " headings;
  - counts lines the OCR garbled (scan marks, underlining) so we know how much text is damaged.

Needs PyMuPDF, which is not in requirements.txt (one-off tool): pip install pymupdf
Usage: python src/pdf2md.py "inbox/book.pdf" "corpus/jung/raw/Jung-Carl-Gustav/Book.md"
"""
import re
import sys

import pymupdf

OK_CHARS = re.compile(r"[A-Za-z0-9 .,;:!?'\"()\[\]\-–—’‘“”&%/*§éèêàâçöüäßñ]")


def garbled(text):
    """True if too many characters are not ordinary letters/punctuation (broken OCR)."""
    t = text.strip()
    if len(t) < 8:
        return False
    bad = sum(1 for c in t if not OK_CHARS.match(c)) + t.count("_") + t.count("!!")
    return bad / len(t) > 0.08


def is_heading(text, x0, page_width):
    letters = [c for c in text if c.isalpha()]
    return (len(letters) >= 5 and sum(c.isupper() for c in letters) / len(letters) > 0.75
            and x0 > page_width * 0.15)


def convert(pdf_path):
    doc = pymupdf.open(pdf_path)
    out, para, para_italic, last_was_heading = [], [], False, False
    stats = {"lines": 0, "garbled": 0, "garbled_pages": set()}

    def flush():
        nonlocal para
        if para:
            text = re.sub(r"\s+", " ", " ".join(para)).strip()
            out.append(f"*{text}*" if para_italic else text)
        para = []

    for pn, page in enumerate(doc):
        width = page.rect.width
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = line["spans"]
                text = "".join(s["text"] for s in spans).rstrip()
                x0, y0 = line["bbox"][0], line["bbox"][1]
                main = max(spans, key=lambda s: len(s["text"].strip()))  # the span with most characters decides
                size = main["size"]
                if (not text.strip() or y0 < 25 or size < 9.0      # running header, footnotes, footnote marks
                        or re.fullmatch(r"[\dIVXLivxl ]+", text.strip())):   # page numbers
                    continue
                stats["lines"] += 1
                if garbled(text):
                    stats["garbled"] += 1
                    stats["garbled_pages"].add(pn + 1)
                italic = 10.0 <= size <= 10.2      # this book sets questions in a 10.1 pt italic, answers in 10.3 pt roman
                if is_heading(text, x0, width):
                    flush()
                    if out and out[-1].startswith("## ") and last_was_heading:   # title spread over 2-3 lines
                        out[-1] += " " + text.strip()
                    else:
                        out.append(f"## {text.strip()}")
                    last_was_heading = True
                    continue
                last_was_heading = False
                if x0 > 21 or italic != para_italic:                 # indented line or switch question/answer
                    flush()
                    para_italic = italic
                if para and para[-1].endswith("­"):             # soft hyphen: glue the word back
                    para[-1] = para[-1][:-1] + text.strip()
                else:
                    para.append(text.strip())
        # a paragraph may continue on the next page: don't flush at page end
    flush()
    md = "\n\n".join(out) + "\n"
    md = re.sub(r"\bfung\b", "Jung", md)          # frequent OCR error in this scan: J read as f
    return md, stats


if __name__ == "__main__":
    md, st = convert(sys.argv[1])
    open(sys.argv[2], "w", encoding="utf-8").write(md)
    print(f"{st['lines']} lines, {st['garbled']} garbled ({st['garbled'] / st['lines']:.1%}) "
          f"on {len(st['garbled_pages'])} pages: {sorted(st['garbled_pages'])}")
    print(f"{len(md.split())} words -> {sys.argv[2]}")
