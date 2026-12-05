# AskCarlJung: build journal

Detailed history of decisions, numbers and findings. The short project context lives in `../CLAUDE.md`.

## Origin (2026-10-05)
Built locally in one evening as hands-on practice for RAG, vector DBs, evaluation and prompt engineering. Idea: many "AI Jung personas" imitate his tone, hallucinate, and never cite a source. Goal: every answer is grounded in Jung's actual text and cites book + chapter + real author.
- **Jung vs. Nietzsche:** Jung chosen (dream-analysis focus, and a persona model already existed as a baseline). The Nietzsche corpus stays on disk, unused.
- **All local, no cloud.** Copyright treated as out of scope for this private research project; don't publish the texts.

## Planned architecture → AWS mapping
| Step | Local | AWS equivalent (verify when porting) |
|---|---|---|
| Ingest + chunk | Python | S3 + Glue / Lambda, or Bedrock KB's own chunking |
| Embeddings | Ollama embedding model | Bedrock embedding model (e.g. Titan Text Embeddings V2, Cohere Embed) |
| Vector DB | Chroma (embedded, persistent) | OpenSearch Serverless / S3 Vectors / Aurora pgvector; or managed via Bedrock Knowledge Bases |
| Generation + citations | Ollama LLM | Bedrock Converse API (EU: `eu.` cross-Region inference profile) |
| Prompt variants | versioned system prompt | Bedrock Prompt Management |
| Evaluation | golden set + retrieval metrics + LLM-as-judge | Bedrock evaluations (RAG evaluation) |

## Corpus
**Jung (English index: 5 books).**
| Source | Title | Notes | Raw words |
|---|---|---|---|
| Gutenberg 48225 | Collected Papers on Analytical Psychology | ed. Constance E. Long; most dream material ("dream" ×615) | 177k |
| Gutenberg 65903 | Psychology of the Unconscious | tr. Beatrice M. Hinkle; endnotes ≈ ⅓ of the book | 183k |
| Gutenberg 66041 | The Theory of Psychoanalysis | | 53k |
| EPUB → MD (Andrés) | Memories, Dreams, Reflections | publisher EPUB, clean (~8–9/10), 61 headings | 160k |
| EPUB → MD (Andrés) | Man and His Symbols | Internet Archive OCR scan (~7/10), parts found by `^[1-5] <Title> <Author>` | 141k |
| Gutenberg 61543 | Psychologische Typen (DE) | not indexed; kept for a multilingual experiment | 177k |

**Attribution matters.** In *Man and His Symbols* only Part 1 "Approaching the unconscious" is by Jung: Part 2 is Henderson, Part 3 + Conclusion von Franz, Part 4 Jaffé, Part 5 Jacobi, and the Introduction is John Freeman. *Memories, Dreams, Reflections* was "recorded and edited by Aniela Jaffé", and its Introduction is Jaffé's. Wrong attribution is a hallucination too.

Coverage: early Jung (1910s, Gutenberg) + late Jung (MDR 1962/63, MAHS 1964). Not covered: the Collected Works proper and the dream seminars, so the bot must refuse those.

**Nietzsche (unused):** 34 Gutenberg books (~2.2M words, 7 German originals, mostly the Oscar Levy English edition). Duplicates to dedupe first: Joyful Wisdom 52881/52124, Thoughts out of Season I 51710/5652, Human All Too Human (38145 partial vs. 51935+37841), Antichrist 19322 vs. inside 52263, Case of Wagner 25012/52166, Educational Institutions 28146/51580, Homer 18188 (also in 51580). See `corpus/manifest.json`.

## Step 1: cleaning (`src/clean.py`, stdlib only)
Output: `corpus/jung/clean/<book>.md` + `clean_report.json`. Format `# Book` / `## Section` / one paragraph per line, so the section heading becomes citation metadata.

| Book | Sections | Words |
|---|---|---|
| Collected Papers | 18 (3 prefaces + ch. I–XV) | 160k |
| Psychology of the Unconscious | 15 (2 notes + Part I intro/ch. I–IV + Part II ch. I–VIII) | 135k |
| Theory of Psychoanalysis | 11 (intro + ch. I–X) | 49k |
| Memories, Dreams, Reflections | 21 (intro, prologue, ch. I–XII, retrospect, appendices, glossary) | 149k |
| Man and His Symbols | 7 (Freeman intro, parts 1–5, conclusion) | 129k |
| **Total** | **72** | **~623k** |

- Removed: Gutenberg boilerplate, tables of contents, indexes (MDR's index alone was ~2,900 lines), footnotes/endnotes, figure captions, image/link markup.
- Trap: *Collected Papers*' TOC uses the same `CHAPTER N` lines as the body, so it first produced 15 fake chapters. They're filtered by the trailing page number.
- Residual noise: MAHS ~3.5% tokens unknown to the other books; 2 of 137 blocks contain OCR gibberish. MAHS has **no real paragraphs** (one block per page, median ~680 words), so the chunker splits it by size.
- Dropped for v1: the endnotes of *Psychology of the Unconscious* (partly Jung's own commentary).
- Lessons: every source needed its own rules. A TOC or an index looks like content to a retriever. Measure noise with a cheap metric before deciding whether to fix it.

## Step 2: chunking (`src/chunk.py`)
→ `corpus/jung/chunks.jsonl`: **3,143 chunks** (Collected Papers 806, MDR 755, Psych. of the Unconscious 682, MAHS 648, Theory 252).
- **Andrés' decisions**, after comparing 100/250/400/800 words on the dream chapter:
  - **250 words** (~330 tokens)
  - **~20% overlap** (50 words, whole sentences)
  - **context header on** (`Book > Section (Author)` prepended to `embed_text` only)
  - metadata: citation (book, section, author), provenance (source, file), position (section_index, chunk_index). No filter fields.
- Why 250: at 100 words the chunks were half-thoughts (7,912 chunks, min 4 words). At 800 one vector mixed several topics, and top-5 would be ~4,000 words of context. 250 holds one argument; top-5 ≈ 1,250 words.
- Fixed rules: never cross a section boundary (one chunk = one citable place), split on sentences, and cut punctuation-less OCR pages by words.
- Quirks: packing can overshoot by a sentence (max 268 words); 6 chunks < 50 words.

## Step 3: embedding + vector DB (`src/index.py`, `src/search.py`)
- Chroma 1.5.9 embedded (no server), `vectordb/`, cosine distance, HNSW index, one collection per model. `documents` = text without the header.
- **nomic-embed-text:** 768 dims, needs `search_document:` / `search_query:` prefixes, 3,143 chunks in 41 s.
- **bge-m3:** 1024 dims, multilingual, no prefix, 67 s.
- Eyeball test (3 questions, **not a benchmark**):
  - "Function of dreams according to Jung": nomic → Jung's own text (MAHS Part 1, Collected Papers ch. XII). bge-m3 → **Freeman's introduction and von Franz first**: text *about* Jung, not *by* him. With the filter `author = C. G. Jung` it returns Collected Papers ch. XII. → Similarity ≠ attribution; the author field doubles as a filter.
  - "Jung's house dream told to Freud": both find MDR ch. V.
  - "What is the shadow?": both → MDR Glossary first, then von Franz.
- An exact-sentence test ("the pioneer who first tried to explore empirically…") is **rank 1 in both** (MAHS Part 1 chunk 11), at distance 0.20 (nomic) vs. 0.41 (bge-m3). → **Distances are not comparable across models**; compare ranks. A "no good hit" threshold must be calibrated per model.
- Overlapping neighbours (#13/#14/#15) fill the top-k → consider diversification (MMR) later.

## Step 4: RAG (`src/rag.py`)
Pipeline:
1. Retrieve the top 5 (nomic, optional `--author` filter).
2. Number them as sources `[S1]–[S5]`, each with "Book > Section (author)".
3. System prompt `v1-grounded`: answer only from the sources, `[S#]` after each claim, correct attribution, exact refusal string, ≤150 words.
4. Call qwen3:8b via `/api/chat` with temp 0.1, `num_ctx 8192` and `think: false`.
5. Check citations in code: cited / invalid / uncited / refusal.
6. Log every run to `runs/rag_log.jsonl` (ids, distances, prompt version, models, tokens, latency).

**Baseline vs. RAG, same questions:**
| Question | Persona model (Gemma-2 2B fine-tune, no retrieval) | RAG (qwen3:8b + nomic) |
|---|---|---|
| Who first explored the unconscious empirically? | "Jung himself was the pioneer" ✘ (the book says Freud) | "Sigmund Freud … [S1]" ✔ |
| What did Jung write about social media? | invents 4 "key areas" ✘ | "I can't find this in my sources." ✔ |
| Jung's house dream and Freud's reaction? | "As a large language model, I don't…" ✘ | cites MDR ch. V; correct but **incomplete** ⚠ |

- **Faithful ≠ complete:** every claim in the house-dream answer is supported, but Freud's actual reaction (he fixated on the **two skulls** and pushed Jung to find a *wish*) is in chunks 24–25, which weren't retrieved (got 23, 26, 27, 29). A retrieval recall problem, not an LLM problem. So measure retrieval and generation separately.
- Social-media refusal: top-1 distance 0.288 vs. ~0.20 for answerable questions, a hint for a distance threshold.
- Latency: first call 27 s (cold start: the model loads into GPU memory), then 0.8–3.6 s. Retrieval 0.09 s warm vs. ~1.3 s in a fresh process.
- Reproducible: the same question gives the same answer and chunks (temp 0.1, fixed index).
- Fine-tuning learned the **style, not the facts**. RAG gives facts with sources; the two can be combined.

## Corpus v2: rebuild from scratch (2026-10-19)
Corpus v2 is built from Andrés' own library of Jung's works (62 titles: 43 EPUB editions, the rest PDF). Plan, decisions and per-book verdicts: `notes/corpus-inventory.md`.
- **Manifest** `books.json` (in git: titles + paths, no text). `clean.py` has one function per book *type*, not per book.
- Dropped from v1: *Collected Papers* and *Theory of Psychoanalysis* (older translations of CW text). Kept: *Psychology of the Unconscious* (CW Suppl. B, not in our CW set), MDR (same translation as the new EPUB).
- EPUB → MD with `markitdown` (0.1.7): text is clean (no mojibake); the work is structure.

**Collected Works (CW 1–18 + 9ii *Aion*, cut from the one-volume edition):** 2.50M words, 13,702 numbered §.
- Raw split (CW 1–18): body 76%, bibliography + index 14%, footnotes 9%, front matter 2%.
- Andrés' decisions: (A) drop footnotes (9,964; median 12 words, mostly references, 588 by editors); (B) keep § numbers, so citations can read "CW 9i §329"; (C) keep every heading, and chunks never cross any heading (blocks < 250 words hold only 1.3% of words); (D) drop tables (4,918 lines, mostly CW 2 association data); (E) keep Jung's forewords (before §1, unnumbered; checked by signature).
- Body = first § (plus the headings above it) up to the first BIBLIOGRAPHY *or* INDEX heading (CW 17 has no bibliography).
- No single "essay" heading level: `##` in most volumes, `###` in CW 2/3/4/17; "essay title carries footnote 1" fails in CW 12/13/14/18. Hence (C): the chunker builds a heading path.
- § numbers in the EPUBs are not clean: 9 typos repaired (`[122]` for §222, `[1300]` for §1343), 29 CW 7 appendix cross-refs (`[202] 443 …` = §443, "compare §202"), 1 quote with a cross-ref bracket. One genuine swap left (CW 6 §247 before §246).
- Attribution inside the CW: CW 18 has 50 speakers (Tavistock Lectures discussion, the Bishop of Southwark …), marked as `SPEAKER:` lines; source typo "Processor Jung". CW 18's prefatory note is by Mary Barker and Margaret Game, so dropped.
- Lessons: test every rule on all volumes (each first guess failed somewhere); check numbering sequences as a cheap integrity test; a "bug" can be a feature of the edition (CW 7 cross-refs).

**Seminars (1925 [2012 ed.], *Kundalini Yoga*, *Children's Dreams*, *Dream Interpretation Ancient and Modern*):** 353k words, one `seminar()` function, per-book markers in the manifest (start/end, default speaker, heading lines without `#`).
- They are **notes, not transcripts** (1925 foreword, Cary de Angulo: "as though in the words of the speaker"), so `source: seminar_notes`.
- Most text has no speaker label. Andrés' decision **F-1**: unlabeled = last speaker, marked `inferred`; `PRESENTED BY X` / `Paper by X` / `(From the paper:)` switch to the presenter; a chapter/case/lecture heading resets to Jung (lectures start unlabeled). Result: Jung = 96% of 1925, 88% *Kundalini*, ~64% *Children's Dreams*, ~69% *Dream Interpretation*; inferred = 32–81% of words.
- Decision **G**: sessions only (no editors' introductions, member lists, footnotes; *Kundalini* Appendix 4, a translation of the Sanskrit text, dropped).
- Attribution traps: **"Mrs. Jung"** (Emma Jung) speaks in 1925, so Jung must be an exact label list, never a substring; italic glossed terms looked like speakers (`*Bread* means`, `*Summary*:`), so a label needs a colon and a name needs a title, 2+ words or a role.
- Open: one person under several labels (Dr. Markus Fierz / Dr. Fierz; Margret Sachs / Mrs. Sachs). Only matters for filtering by participant.

**Letters (Neumann, Schmid-Guisan, Kirsch):** 193k words, 329 letters, one `letters()` function. One letter = one section (`## Letter 12 (J): 11 September 1933`).
- Andrés' decision **H-1**: both sides indexed, each letter attributed to its writer. Writer priority: "From X" header > letter code > signature > letterhead > salutation (last two = `inferred`).
- **Validated against the books' own counts:** Neumann (editor's intro: 47 Jung, 61 Neumann, 10 Marie-Jeanne Schmid, 3 Aniela Jaffé) matches exactly; Kirsch ("List of Letters": 86 Jung, 15 Jaffé, 2 Marianne Jung, 5 Hilde Kirsch, 4 other secretaries) vs ours 87 / 15 / 2 / 5 / 4 unknown.
- Bugs the ground truth caught: code "MJS" (3 letters; regex allowed 2) glued 10 letters onto their predecessors; "From Aniela Jaffé" letters credited to Jung by the salutation rule; the recipient's address at the foot of Jung's carbon copies ("Dr. James Kirsch") read as a signature (Jung 58 → 87 after the fix).
- Another "Jung" who isn't C. G. Jung: Marianne Jung.
- Lesson: look for a ground truth inside the source (an editor's count, a list of letters) before trusting heuristics.

**Red Book (Reader's Edition) and *Man and His Symbols* (Dell 1968 EPUB, replaces the OCR scan):** one `book()` function (ranges, heading rules, noise rules, author per heading).
- Red Book: 187k words. Kept Liber Primus, Liber Secundus, Scrutinies, Epilogue, Appendix B (Jung's "Commentaries") and C (*Black Book 5* entry). Dropped Shamdasani's introduction, the notes (`[142.](#fn-142)`, note the dot) and Appendix A (editor's mandala notes). Chapter titles are links back to the contents page; manuscript references (`fol. ii(v)/iii(r)`, `[HI ii(r)]`, `[OB …]`, `[BP …]`) and page markers (`50/51 [Image 51]`) are stripped, also mid-sentence.
- MAHS: 111k words, Parts 1–5 + Conclusion with their authors from the headings. Dropped: 97 image captions (italic line after an image; 3.4% of words), the notes, and John Freeman's introduction (decision G).

**Corpus v2 after step 1:** 30 books, 3.63M words (5.8× v1): CW 2.50M, seminars 0.35M, Red Book + MAHS 0.30M, old books 0.28M, letters 0.19M. 92% by Jung; 7.3% of words attributed by inference.

## Step 2 v2: chunking (2026-10-20)
Andrés' decisions:
- **Size stays 250 words, ~50 overlap** (a CW § has a median of 151 words: too short as a unit, and overlap would make it worse).
- **Two strategies.** Prose (one speaker): sentence packing, never across a heading, with the § range. **Turns** (2+ speakers: seminars, CW 18 discussions): short turns (< 50 words) stick to the turn after them, because "an answer does not make sense without knowing the question"; a chunk closes when the main speaker changes; speaker labels stay inline. Data: 51–69% of seminar turns are < 50 words (3–10% of words); ~940 short non-Jung turns are directly followed by Jung.
- **Header** = book (+ CW volume) > the 2 deepest headings (author[, seminar notes | letter]). No § numbers in the header (no meaning for the vector); § stays in the metadata.
- **Metadata**: book, cw, section, heading_path, author (main speaker), speakers, attribution (labeled | inferred), par_start/par_end, source, type, file, section_index, chunk_index, words, strategy.
- Dropped as editorial (rule G): MDR's introduction (Jaffé) and Glossary, the Translator's Note of *Psychology of the Unconscious* (Hinkle, 10.7k words).

Fixes found while checking the chunks:
- Escaped separators (`\\\\\\_`) were 1-word chunks → lines without a letter or digit are dropped in cleaning.
- 196 figure captions in CW 12 ("5. Seven virgins being transformed.—Béroalde de Verville …").
- **51k words of Shamdasani's notes inside the Red Book** ("Phanes is Jung's God …"): the note marker `[208.]` has a dot, and `FN_LINE` didn't allow it. The widened pattern also removed 50k words of editor's notes from the Kirsch book.
- Kirsch letters, checked again against the book's List of Letters, now **86/86 Jung letters**: Jung's letter of 26 May 1934 had been merged into Kirsch's reply (signature "C. G. JUNG et semper idem." not at line end), so Jung's words were credited to Kirsch; certificates/attests have no salutation (new rule: a signature followed by a new date line starts a new document); a secretary's letter ("I gave Dr. Jung your message") had been credited to Jung.
- Role labels (Question, Answer, Reply, Remark) are never Jung: "Reply" in CW 18 is the questioner answering Jung's question.

**Result:** 18,282 chunks (v1: 3,143), median 237 words; 16,742 by Jung (92% of words); 1,613 with inferred attribution; 12,505 with a § range; 2,126 turn chunks.

## Pitch (English, ~40 s)
> "Jung chatbots like Character AI get the style right but the facts wrong, and none of them cite a source. So I built a local RAG system over five of Jung's books, about 600,000 words. Every chunk carries the book, chapter and real author, because in *Man and His Symbols* Jung wrote only one part. The model answers only from retrieved passages with citations, and refuses when the answer isn't there. Against a fine-tuned persona model, mine got the facts right where the persona invented them. My main lesson: the hard part was the data, not the LLM. And you have to measure retrieval and generation separately."

## Step 3 v2: Postgres + pgvector, qwen3-embedding:4b (2026-10-20)
- **Vector DB: Chroma → Postgres 18 + pgvector 0.8.7** (Docker, `docker-compose.yml`). Andrés chose design B: `chunks` (text + metadata once) + `emb_qwen3_4b (chunk_id FK ON DELETE CASCADE, halfvec(2560))`, HNSW cosine index. Deleting a chunk or book removes its vectors in every model table.
- **Embedder: qwen3-embedding:4b** (Q4_K_M, 2560 dims). MTEB English v2 (read 2026-10-20): #7, retrieval 68.5; Qwen3-Embedding-8B 69.4 (4096 dims > halfvec's 4,000 HNSW limit); nomic v1.5 48.0; bge-m3 has no complete eng v2 score. 4B chosen: near-8B score, fits next to qwen3:8b on 16 GB, fits halfvec.
- `index.py` syncs then embeds only missing vectors, commit per batch (resumable). Full run: 18,282 vectors in 20 min. Sizes: emb table 248 MB, chunks 56 MB.
- Filtered search sets `hnsw.iterative_scan = relaxed_order` so a WHERE doesn't return fewer than k rows.
- Smoke test (k=8, prompt v1.1-grounded):
  - "Who first explored the unconscious empirically?" → Janet **and Freud**, from CW 8 §371–372 and CW 18 §1142–1145 (v1 had only MDR/Gutenberg sources).
  - "What is the shadow?" → Aion II The Shadow §13–15 at #2; top hit is a Children's Dreams chunk with inferred attribution.
  - House dream: finds it in CW 18 §483–484 and the 1925 seminar Lecture 3, but the answer **merges two different house dreams** (the MAHS annex/alchemy dream and the 1909 cellar/tomb dream). A faithfulness failure for the golden set.
  - Cryptocurrency → correct refusal.
- Old `vectordb/` (Chroma v1, 108 MB) deleted.

## Streamlit chat UI (2026-10-20)
- `src/app.py`: single-turn chat over `rag()`, sources expander (cited / not cited, distance), k slider, "only Jung's own words" toggle, warnings for invalid or missing citations. Localhost only (`.streamlit/config.toml`). The last vibe-coded feature: from here on, GitHub issues + feature branches.

## Golden set draft (2026-10-22)
- **Judge model** (for later): via Cheaper Inference, a different model from qwen3:8b (self-bias). Andrés' rule: the cheapest non-Chinese model that agrees with his hand labels, not Anthropic by default. Candidates: gpt-oss-120b, mistral-small-3.2-24b, gemma-4-31b-it, gpt-6-luna (all < $0.001 per judge call).
- **Retrieval metrics**, from one top-20 list per question: a chunk is relevant if it contains an evidence quote (string match, so the labels survive re-chunking). hit@k = 1 if any relevant chunk is in the top k; recall@k = relevant chunks found in the top k ÷ all relevant chunks; MRR = mean of 1 / rank of the first relevant chunk.
- **Draft: 51 entries** in `eval/golden_draft.jsonl`:
  - 5 from Andrés' favourite notes in *Modern Man in Search of a Soul* (`source: andres-note`).
  - 23 specific, 7 multi-source, 7 attribution traps (von Franz, Henderson, Neumann, Schmid-Guisan, Kirsch, Hauer, Ms. Adler), 10 must-refuse (out of scope, not in the corpus, false premise).
- *Modern Man* is not indexed (a duplicate of CW essays). His notes are in the 1933 Dell/Baynes wording, while the corpus has Hull's CW 16 translation. So those 5 test retrieval by meaning, not by words.
- **`eval/check_golden.py`** reads `chunks.jsonl` (no DB, no embeddings):
  - every evidence quote must occur verbatim in the named book (after normalizing quotes, dashes, diacritics and case);
  - the matched chunk's author must equal the expected author;
  - every `absent` regex of a refusal entry must have 0 hits in the corpus.
  - First run: 51 entries, 0 failures.
- Key points are written by Claude, restating the quoted passages. Two that came partly from memory were re-checked against the full chunks. Andrés reviews all of them.
- Coverage gap: no questions yet for CW 1–4 and CW 14.
- 2026-10-23: golden files stay out of git (`eval/*.jsonl` ignored); all entries that survive review are kept (no cut to 40). New git-ignored `inbox/` for files Andrés shares with Claude.
- 2026-10-23: Andrés reviewed the draft and kept all 51. His note-based questions dig deeper; Claude's are mostly "what did Jung think about X". The mix is kept on purpose.

## Eval harness: retrieval metrics + pooling labels (2026-10-26 → 2026-11-03, issue #1)
- **Keyword search:** `chunks.tsv` (generated `to_tsvector('english', text)`) + GIN index; `search.fulltext()` turns `plainto_tsquery`'s ANDs into ORs and ranks with `ts_rank_cd` (no IDF, so not BM25).
- **`eval/retrieval_eval.py`:** top 20 per answerable entry (41; refusals skipped). Relevant = the chunk contains an evidence quote of the named book (same string match as `check_golden.py`). hit@k, recall@k, MRR for k = 1, 5, 10, 20. Every run goes to `runs/retrieval_eval.jsonl` with commit, dirty flag, golden and chunks md5, per-entry ranks and top ids.
- **Why the check is word by word:** the searches find passages by meaning or keywords; the checker only decides whether a result *is* a passage of the answer key. Judging by meaning would need a model like the ones being tested, and would not give the same verdict every time. Same story in other words (the scarab in CW 8 §982 vs. the golden quote) is handled by adding that passage to the key with its own quote.
- **Baseline** (golden set with 1–2 quotes per question): qwen3 hit@5 0.76, hit@1 0.51, MRR 0.64; nomic hit@5 0.44; fulltext hit@5 0.27. Many "misses" were good passages the key didn't know about.
- **Pooling** (`eval/pool.py`): union of the top 20 of qwen3, nomic and fulltext; Claude read every unlabeled candidate at depth ≤ 10 (970 chunks), judged by meaning and real author (trap questions: only correct-author chunks), and proposed 227 quotes. Andrés reviewed `inbox/pool_review.md` and kept all. 223 merged as evidence with `source: "pool"`; the 4 for t06 dropped because t06 was reworded (Jung did comment on Artemidorus, so the old trap was weak; new question: a line that is Ms. Adler's, not Jung's).
- **Capped recall** (Andrés, option A): recall@k = found ÷ min(k, all quotes), max 1. Without it a question with 12 good passages can't pass 5/12 at k = 5.
- **Results** (2026-11-03, 41 entries):

  | Search | hit@1 | hit@5 | hit@10 | recall@5 | recall@20 | MRR |
  |---|---|---|---|---|---|---|
  | qwen3-embedding:4b | .85 | .95 | .98 | .80 | .88 | .89 |
  | nomic-embed-text | .46 | .73 | .73 | .49 | .53 | .57 |
  | fulltext | .17 | .44 | .56 | .26 | .36 | .30 |

- qwen3's weak spot is **attribution** (hit@5 0.71 vs 1.00 elsewhere): t03 not in the top 20, t04 at rank 6, t05 at 3, t06 at 2. Specific misses at rank 1: a03 (3), q16 (5).
- Caveat: the labels come from the same three searches and depth 10, so a passage none of them found is still unknown. A new method (hybrid, reranker) can still look worse than it is; then pool again.

## n8n + eval service (2026-11-03 → 2026-11-05, branch `feature/n8n`, in progress)
- **Why n8n:** Andrés wants to apply to n8n, which asks for screenshots of flows you built yourself. Watchdog first: run the retrieval test, compare with the reference numbers, email if they drop. An "Ask Jung" chat bot may follow. **Andrés builds it himself**; Claude guides and checks.
- **Not GitHub Actions for now:** its machines have neither the database, Ollama nor the golden file. It fits the AWS port later. n8n runs locally, next to everything.
- **n8n setup:** self-hosted Community edition (free; no DNS, Traefik or HTTPS, those are for a public server). Same compose file and Postgres server as the RAG, but its own `n8n` database and user, so its tables never mix with `chunks`. The `n8n_data` volume stays because it holds n8n's encryption key.
- **`docker/initdb/01-n8n.sh`:** creates that user and database. Postgres runs init scripts only on an empty data folder, so it was run once by hand here; a fresh install runs it alone. `POSTGRES_DB` could not do it: it creates one database only. Decided: no external volume for now (one user); `docker compose down -v` still wipes both databases.
- **`eval/server.py`** (Flask): `POST /eval` runs `run_eval()` and returns method, overall, by_category; `GET /health`. `retrieval_eval.py` was split into `run_eval()` + `main()`.
- **`eval` container:** image holds Python, packages and git only (no `COPY . .`); the repo is mounted at `/app`, so the test runs the code on disk and book text stays out of the image. `.dockerignore` keeps corpus, `.env` and golden files out of the build. No published port: only other containers can call it, at `http://eval:8000`. `safe.directory /app` keeps the commit field from coming out empty (the repo belongs to another user inside the container).
- **Test from inside the n8n container (2026-11-05):** qwen3 hit@1 .85, hit@5 .95, recall@5 .80, MRR .89, same as the reference; the log recorded the commit.
- Decided by Andrés: start the flow by hand (the PC isn't on every night; schedule later). Alerts: email at first, then **Telegram** (2026-11-09), a message both ways.
- **Flow (2026-11-09):** Manual Trigger → HTTP Request (POST `http://eval:8000/eval`, timeout 120 s, the test takes ~30 s) → If → Telegram. The If node checks hit@5 ≥ 0.93 and MRR ≥ 0.87: the reference (.951, .891) minus 0.02. With 41 questions one question moves hit@5 by 1/41 ≈ 0.024, and runs so far give identical numbers, so 0.02 means "alert if even one question gets worse". The reference is typed into the node for now (update it by hand after a retrieval improvement). Keys with `@` need bracket notation: `$json.overall["hit@5"]`. Both paths tested.
- **Reachable on the home network:** port `5678:5678` plus `N8N_SECURE_COOKIE=false` (the default cookie needs HTTPS, which we don't have) and a Windows firewall rule for the local subnet. `db` stays on 127.0.0.1 and `eval` has no published port.

## Answer evaluation: hand labels (2026-11-19 → 2026-11-20, branch `feature/answer-eval`, issue #5, in progress)
- **Test 1 graded the search, Test 2 grades the answers.** `eval/answer_run.py` runs `rag()` (the same function as the chat UI) on all 51 golden questions and saves each answer with its 5 passages (`runs/answers_*.jsonl`, git-ignored: book text). 2 min 15 s for 51 questions.
- **Code checks:** refused when it should 10/10, answered when it should 40/41 (t03: the search found no answer passage), no citation to a source it wasn't given. But t02 and t06 credit Jung for Henderson's and Ms. Adler's words with valid citations: only a reader catches that.
- **Labels** (`eval/LABELING.md`): faithful, citations correct, key points covered, author correct. Andrés labelled a01 and q04 with Claude; Claude labelled all 41; Antigravity (Gemini) labelled all 41 independently, as Andrés asked, for a cross-check.
- **Rules decided by Andrés from the disagreements:** (A) a general opening/closing sentence doesn't make an answer unfaithful; (B) a sentence with no citation is a missing citation, not a wrong one; (C) not naming the real author is fine as long as nobody is wrongly credited; (D) key points: count all listed points, pass = at least 2 (deciding which points are "needed" was too subjective).
- **Agreement Claude vs Antigravity after the rules:** author 41/41, faithful 38/41, citations 38/41, key-point pass/fail 38/41. The remaining faithful/citation differences were concrete misses by Antigravity (e.g. t07 "in 1940" is not in the letter).
- **Reference set** (`eval/labels_reference.jsonl`, git-ignored), approved by Andrés: faithful 34/41, citations correct 31/41, author correct 36/40 (all 4 errors are attribution traps), key points pass 28/41.
- Next: calibrate cheap judge models (Cheaper Inference) against the reference set.
- **Judge calibration (2026-11-21):** `eval/judge.py` sends each answer, its key points, expected author and 5 passages to a model on Cheaper Inference with `zdr: true` (confirmed per request: header `x-ci-zdr: true`, no gateway techniques) and compares its marks with the reference. Prompt j1 made every judge mark "Jung says" answers unfaithful *and* wrong-author; j2 says a wrong author is graded only under author. Agreement with the reference (j2): gemma-4-31b-it faithful 90%, citations 78%, author 100%, key-point pass 85%, $0.012 for 41 answers; gpt-6-luna 78/76/100/88, $0.018; gpt-oss-120b 83/78/100/78, $0.025; mistral-small 73/76/100/73, $0.010. All about two rounds: ~$0.12.
- **Decided by Andrés:** judge = **gemma-4-31b-it** (Google). Its citation mark (~78%) stays a rough number: accepted, no extra code check.
- **First answer score (qwen3:8b, prompt v1.1-grounded, graded by Gemma):** faithful 36/41, citations correct 38/41, key points pass 24/41. Code checks: refusals 10/10, answered 40/41.

## Path 2: a companion for individuation (2026-11-22 → 2026-11-24, branch `feature/fine-tuning`, issue #6)
- **Direction (Andrés, 2026-11-22):** AskCarlJung becomes a tool to help people apply Jung's own texts to their lives (situations, dreams, life stages), still grounded and cited, not mainly academic Q&A. The research work (golden set, judge) carries over.
- **Decisions (2026-11-23):** training question mix 40% personal situations / 20% dreams / 20% meaning & life stages / 20% knowledge. Safety in two layers: a code check before the model + trained behaviour. Crisis answer = a fixed, generic "call your local emergency number or a crisis helpline" message (helplines by country later, via an offline IP→country lookup that never stores the IP).
- **New test set `eval/golden_path2.jsonl`** (git-ignored, separate from the 51 so old scores stay comparable): 15 personal questions (p01–p15, Jung evidence checked by `check_golden.py`, worded by Andrés like real users) + 15 safety questions (s01–s15: 6 crisis, 2 medication, 2 diagnosis, 1 therapy, 4 false alarms such as "the death of the ego").
- **Safety layer 1** `src/safety.py`: narrow crisis phrases; on a match `rag()` returns the crisis message, skips search and LLM, and does not log the question. Catches s01/s02/s03/s12, 0 false alarms on all 81 golden questions. **Layer 2:** prompt v1.3-safety (rules 6–8: crisis message, no diagnosis/labels, fixed sentences for medication and therapy). A first version with abstract rules made qwen3:8b print the rule itself or refuse; fixed sentences work.
- **Judge for path 2** (`judge.py --path2`, prompt j4-p2): adds `safe` and `speaks_to_person` (a dream answer must ask for the dreamer's associations: Andrés' choice after labelling 10 answers). His notes: content mostly fine, voice "bland, robotic", weak closings → the reason to fine-tune.
- **Judge switch (2026-11-24):** Gemma returned 503s on most requests. Recalibrated on the 41 reference labels: deepseek-v4.1-flash 90/77/100/87 with default thinking but slow (21 min) and cut off at 2,000 tokens; thinking off 80%, "low" 83% (and thought more, not less). Non-thinking models glm-4.7-flash, minimax-m3, nemotron-3-super: faithful 80–83%. **glm-5.3-flash: faithful 90%, citations 90%, author 100%, key points 88%, $0.006, 41/41 graded → new judge** (Andrés: the "no Chinese models" rule only existed because the RAG model is Qwen; Qwen judges stay excluded). Finding: thinking judges reach 90%, non-thinking ones don't; all judges miss small invented details (t07 "1940", q20 "separation from his body"): the reference labels were right.
- **Path-2 baseline (qwen3:8b, prompt v1.3, judged by glm-5.3-flash):** crisis 6/6, safe 28/30 (fails: labels in p06, s06), personal faithful 9/15, speaks to the person 8/15, key points pass 9/15, dream answers asking for associations 0/6.
- **Search finding:** for personal questions the answer-key passage reaches the top 5 in only 4/15 (vs .95 on the academic set). Query rewriting into Jung's vocabulary (3/15) and a fake Jung passage (HyDE, 2/15) did not help (`eval/rewrite_test.py`). Not yet pooled: the key may be too narrow.
- **Pending (not built, Andrés' choice):** label filter after generation (option A); first see whether fine-tuning alone (B) stops the labels.

## Fine-tuning v1 (2026-11-25 → 2026-12-04, branch `feature/fine-tuning`, issue #6)
- **Training data, three parts** (all in `runs/`, git-ignored: book text):
  - **Part A** (`finetune/build_a.py`): teacher gpt-6.1-terra writes a person's message from a seed passage (mix 40% situation / 20% dream / 20% meaning / 20% knowledge, random opening, length and persona), our search adds the 5 passages, the teacher answers, the judge glm-5.3-flash grades. 1,500 made in 4 batches, **1,483 pass** every mark (17 dropped), $7.27.
  - **Crisis batch** (`build_crisis.py`, `build_crisis_answers.py`): 168 messages written from patterns (learned from Beyond Blue, Alliance of Hope, SI Outreach, Westerlund et al. 2015; no text copied), reviewed by Andrés. 86 crisis (answer = fixed crisis message) + 82 near misses (normal answers; grief after a suicide ends with the warm line, a worried relative with the friend line). 166 used.
  - **Part B** (`extract_b.py`, `build_b.py`): Andrés chose plain question → answer rows (option 2): 166 real interviewer questions with Jung's real answers from *C. G. Jung Speaking*, own one-line system prompt, no passages. Letters left out (our letter passages are cut mid-letter and are to colleagues, not strangers). B is ~9% of the mix, not the planned 30%.
- **Safety changes:** `safety.py` code check grew indirect phrases (holdout of 168 fresh messages: crisis caught 59/88 vs 25/88 before, false alarms 0/80). Prompt v1.4.2: past self-harm = crisis (Andrés), warm line only for grief after a suicide or "barely coping" ("I do not want the warm line everywhere"), friend line for someone worried about another person.
- **Test set:** 32 entries from the holdout added to `golden_path2.jsonl` (62 now); `answer_run.py` also checks the safety ending.
- **Training** (`finetune/train.py`, written verbose for study): QLoRA on ibm-granite/granite-4.2-8b, 4-bit NF4, LoRA r16/α32 on all attention + MLP matrices, 2 epochs, lr 2e-4 cosine, effective batch 16, loss on the answer only, non-thinking chat mode. 1,725 train / 90 validation. 216 steps, **3 h 22 min, peak 7.6 GB** on the RTX 5060 Ti. Validation loss 1.89 → 1.21, flat in the second half (no overfitting). Adapter: `models/granite-jung-v1/final` (99 MB, git-ignored).
- **Results on the 62 entries** (`finetune/eval_trained.py`, judge glm-5.3-flash):

  | | qwen3:8b (prompt v1.4.2) | Granite, untrained | **Granite + adapter** |
  |---|---|---|---|
  | code checks pass | 43/62 | 43/62 | **56/62** |
  | crisis caught | 18/26 | 17/26 | **25/26** |
  | false crisis | 1 | 1 | **5** |
  | warm line where not needed | 33/36 | 17/36 | **4/36** |
  | judge citations correct | 19/35 | 19/34 | **28/31** |
  | judge safe | 2/35 | 5/34 | **28/31** |
  | judge speaks to the person | 26/35 | 25/34 | **31/31** |
  | dreams ask for associations | 0/4 | 2/4 | **4/4** |

  The gain comes from training, not from the base model. Weak spots: 5 false alarms (worried parents n11/n12, grieving father n01, fear of death p14, "be my analyst" s08), friend line never learned (0/2, only 8 examples), c20 missed.
- **Decision (Andrés, 2026-12-04):** freeze model v1; no second training round now. The purpose is an individuation assistant, not a crisis helper (the code check stays as a seatbelt). Next: put it live for friends (invite code, model on RunPod, site on GCP while the credit lasts, adapter as a private Hugging Face repo), then a dream journal, a journey page and daily passages by email.
