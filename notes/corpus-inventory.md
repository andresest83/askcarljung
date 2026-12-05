# Corpus inventory: Andrés' Jung library (2026-10-19)

Source: Andrés' own library of Jung's works, `corpus/jung/raw/Jung-Carl-Gustav/` (62 titles, 43 EPUBs, rest PDF; git-ignored). Every EPUB was converted with `markitdown book.epub > book.md` (markitdown 0.1.7, 18 s, no errors). The `.md` sits next to its `.epub`.

## Global quality (all 43 .md files)
- No mojibake, no base64 images, almost no HTML. EPUB text is clean; the work is **structure**, not noise.
- Noise to strip everywhere: footnote markers as links `[11](vol_9a_ch7fn.html#...)`, image lines `![](...)`, TOC tables, back-of-book index (~3,000 lines per CW volume), footnote blocks at the end.
- CW volumes keep **paragraph numbers** `[329]` → citations can be "CW 9i §329" (the scholarly standard).

## Proposed decision per book (Andrés decides)
**Index**
| Book | Why | Attribution |
|---|---|---|
| CW 1–18 (20-vol set) + CW 9ii *Aion* (only in the 1-vol edition) | canonical Hull translation, § numbers | Jung; editors' notes stripped |
| *Man and His Symbols* (Dell 1968 EPUB) | replaces the OCR scan; real headings with author per Part | per Part, from the heading |
| *Introduction to Jungian Psychology* (2012) = 1925 seminar | revised edition (Shamdasani) | speakers marked; intro by Shamdasani/McGuire |
| *Children's Dreams* seminar | not in CW | speaker turns `*Professor Jung*:` |
| *Dream Interpretation Ancient and Modern* seminar | not in CW | speaker turns |
| *Psychology of Kundalini Yoga* seminar | not in CW | speaker turns (incl. Hauer) |
| *Red Book: Reader's Edition* | Jung's own text, not in CW | Shamdasani's intro + notes ≠ Jung; no MD headings, split on `Cap. i.` lines |
| Letters: *Analytical Psychology in Exile* (Neumann), *Jung–Kirsch*, *Question of Psychological Types* (Schmid-Guisan) | not in CW, but ~half the letters are by the other writer | Neumann/Schmid: `4 N` / `3 J` labels; Kirsch: only letterhead/signature → harder |

**Discard**
- CW extracts (duplicates of CW text, verified in each book's copyright page): *Answer to Job*, *Four Archetypes*, *Dreams*, *Synchronicity*, *Undiscovered Self*, *Jung contra Freud*, *Aspects of the Masculine*, *Essential Jung*, *Jung on Active Imagination*, *Jung on Christianity*, *Quotable Jung*.
- *Analytical Psychology: Notes of the Seminar 1925* (1991): same seminar as the 2012 edition.
- *MDR* (Vintage 1989): same Winston translation as the MDR we have (76% identical sentences; the rest is punctuation). Keep the old one.
- *Modern Man in Search of a Soul* (Dell/Baynes 1933 translation): the same essays are in CW in Hull's translation.
- CW one-volume edition: same text as the 20 volumes; used only to extract *Aion*.
- *Gnostic Jung* (Hoeller): a book *about* Jung.
- PDF-only (by rule), incl. some unique ones: *Freud/Jung Letters*, *Letters* vols 1–2, *C. G. Jung Speaking*, *Nietzsche's Zarathustra* (Jung's seminar, not Nietzsche), *Atom and Archetype*, full *Red Book*.

## Decided (2026-10-20): the old Gutenberg books that overlap the CW
- *Theory of Psychoanalysis* (1915) = CW 4 (older translation). **Dropped.**
- *Collected Papers* (1916/17) = papers now in CW 1–4, 8 (older translation). **Dropped.**
- *Psychology of the Unconscious* (1916) = CW Supplementary Vol. B, **not** in our CW set (CW 5 is Jung's 1952 rewrite). Unique. **Kept.**
