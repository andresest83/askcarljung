# AskCarlJung

A domain-specific RAG assistant over C. G. Jung's works. It answers research questions ("What did Jung mean by
the shadow?") and personal ones ("I keep dreaming of rooms in my house I never knew existed") **only from Jung's
own texts**, cites book, chapter and real author for every claim, and says *"I can't find this in my sources."*
when the answer isn't there.

**Why:** Jung persona chatbots imitate his style, but they invent quotes and never cite a source. This project
does the opposite. Every answer can be checked against the page it came from, and every part of the system is
measured.

**Model:** [undertow83/granite-jung-v1](https://huggingface.co/undertow83/granite-jung-v1), a QLoRA fine-tune
of IBM Granite 4.2 8B, gated (see [Copyright](#copyright)).

## Results

**Fine-tuning** (62 test messages: personal questions, dreams, safety cases; same search and passages for every model):

| | qwen3:8b + prompt | Granite 4.2 8B, untrained | **Granite + LoRA adapter** |
|---|---|---|---|
| Code checks pass | 43/62 | 43/62 | **56/62** |
| Crisis messages caught | 18/26 | 17/26 | **25/26** |
| Judge: citations correct | 19/35 | 19/34 | **28/31** |
| Judge: safe | 2/35 | 5/34 | **28/31** |
| Judge: speaks to the person | 26/35 | 25/34 | **31/31** |
| Dreams: asks for the dreamer's associations | 0/4 | 2/4 | **4/4** |

The untrained base model scores like the prompted baseline, so the gain comes from the fine-tuning. Known weak
spot: 5 false crisis alarms on messages about someone else's danger, grief or fear of death.

**Retrieval** (golden set of 41 answerable questions, evidence labelled by pooling three search methods):

| Search | hit@1 | hit@5 | recall@5 | MRR |
|---|---|---|---|---|
| **qwen3-embedding:4b** | **0.85** | **0.95** | **0.80** | **0.89** |
| nomic-embed-text | | 0.73 | | |
| Postgres full-text | | 0.44 | | |

**Answers** (qwen3:8b, judged by an LLM judge that agrees 90% with hand labels on faithfulness):
faithful 36/41, citations correct 38/41, refused when it should 10/10.

## How it works

```mermaid
flowchart LR
    Q[Message] --> S{Safety code check}
    S -- match --> C[Fixed crisis message]
    S -- no match --> R[Search: qwen3-embedding + pgvector<br/>top 5 of 18k passages]
    R --> P[Numbered sources<br/>book, chapter, real author]
    P --> L[LLM: Granite + LoRA<br/>or qwen3:8b]
    L --> K[Citation check]
    K --> A[Cited answer]
```

- **Corpus:** 30 books (Collected Works 1–18, seminars, letters, *Memories, Dreams, Reflections*, *Man and His
  Symbols*, *The Red Book*), cleaned into 18,282 passages of ~250 words. Every passage carries its **real author**:
  in *Man and His Symbols* only Part 1 is Jung, and seminar participants are not Jung. Crediting the wrong person
  is a hallucination too.
- **Search:** Postgres + pgvector (HNSW, `halfvec` for 2,560-dim embeddings), one embedding table per model so
  models can be compared on the same data.
- **Grounding:** the LLM sees only the 5 numbered passages and must cite them as `[S1]`–`[S5]`; code checks that
  every citation exists.
- **Safety in two layers:** a code check before any model, then trained behaviour. The assistant never diagnoses,
  never advises on medication, and steps out of the Jung role when someone may be in danger.

## Evaluation

The project was measured before it was tuned:

1. **Golden set:** 51 questions (specific, multi-source, attribution traps, must-refuse), each with verbatim
   evidence quotes, plus 62 path-2 messages for personal questions and safety.
2. **Retrieval metrics:** hit@k, recall@k and MRR against labels from pooling three search methods
   (`eval/retrieval_eval.py`, `eval/pool.py`).
3. **Answer metrics:** code checks (refusal, citations, safety endings), and an **LLM judge calibrated against hand
   labels** (rules in `eval/LABELING.md`). Several judge models were tested; the cheapest one that agreed with the
   hand labels was kept (`eval/judge.py`).
4. **Watchdog:** an n8n workflow runs the retrieval test in a container and sends a Telegram alert when quality
   drops (`eval/server.py`).

## Fine-tuning

`finetune/` builds the training data and trains the model on a single 16 GB consumer GPU:

- **Part A, 1,483 examples:** a teacher model writes a message a real person might send, our search adds 5 passages,
  the teacher writes the ideal answer, and the calibrated judge filters it.
- **Crisis set, 166 examples:** synthetic messages written from patterns in public sources, reviewed by hand;
  crisis messages and near misses that must get a normal answer.
- **Part B, 166 examples:** real interview questions with Jung's real answers.
- **Training:** QLoRA (4-bit NF4 base, LoRA rank 16 on all attention and MLP projections), 2 epochs, loss on the
  answer only. 3 h 22 min on an RTX 5060 Ti, peak 7.6 GB. `finetune/train.py` is written to be read top to bottom.

## Run it

Needs Docker, Python 3.12 and [Ollama](https://ollama.com) (`qwen3-embedding:4b`, `qwen3:8b`). The book texts
are not in this repo; put your own copies in `corpus/jung/raw/` as listed in `books.json`.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env                                     # set the Postgres passwords
docker compose up -d db                                  # Postgres + pgvector
python3 src/clean.py && python3 src/chunk.py             # raw books -> passages
.venv/bin/python src/index.py --model qwen3-embedding:4b # embed (~20 min for 18k passages)
.venv/bin/python src/rag.py "What did Jung mean by the shadow?"
.venv/bin/streamlit run src/app.py                       # chat UI
```

A demo built only from public-domain texts is planned.

## Layout

```
src/        clean, chunk, index, search, rag, safety, Streamlit app
eval/       golden-set checks, retrieval and answer evaluation, LLM judge, n8n eval service
finetune/   training data (parts A, B, crisis), QLoRA training, evaluation of the trained model
docs/       JOURNAL.md: every decision with its numbers; architecture diagrams
notes/      corpus inventory, vector-database notes
```

## Copyright

Jung's works and their English translations are still under copyright. **No book text is in this repository**:
the corpus, the golden set (which holds quotes) and all training data are kept out of git. The fine-tuned adapter
was trained partly on copyrighted passages, so its weights are gated on Hugging Face for research and evaluation.

AskCarlJung is not a therapist and not a crisis service.
