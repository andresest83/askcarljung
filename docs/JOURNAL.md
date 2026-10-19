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

## Pitch (English, ~40 s)
> "Jung chatbots like Character AI get the style right but the facts wrong, and none of them cite a source. So I built a local RAG system over five of Jung's books, about 600,000 words. Every chunk carries the book, chapter and real author, because in *Man and His Symbols* Jung wrote only one part. The model answers only from retrieved passages with citations, and refuses when the answer isn't there. Against a fine-tuned persona model, mine got the facts right where the persona invented them. My main lesson: the hard part was the data, not the LLM. And you have to measure retrieval and generation separately."
