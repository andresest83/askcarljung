"""Training data, part A (AI-written answers, 70% of the mix), path 2: a companion for individuation. Issue #6.

One training example = what the RAG model sees (a person's message + 5 passages) -> the answer we want it to learn.
  1. pick a random passage by Jung (never one that holds a golden-set quote, old set or path-2 set) and a kind
     of message (Andrés' mix, 2026-11-23: 40% life situation, 20% dream, 20% meaning / life stage,
     20% knowledge); the teacher writes the message a real person might send that this passage could speak to;
  2. run our own search for that message: the 5 passages it returns are the input, as in the chatbot. Search is
     weak on personal messages (4/15 on golden_path2), so if the seed passage is not among the 5 it replaces
     the 5th: the example then always has real material to answer from (recorded as seed_injected);
  3. the teacher (gpt-6.1-terra, chosen 2026-11-22) writes the ideal answer in Jung's voice from those passages;
  4. the judge (glm-5.3-flash, judge.py --path2 marks) grades it, so bad answers can be dropped.
The teacher gets a long instruction (TEACHER_SYSTEM); the training file carries only the short STUDENT_SYSTEM,
so the student has to learn the voice and the safety habits from the answers themselves.

Teacher style comes from Andrés' notes on the baseline answers (2026-11-24): the answers were "bland, robotic",
with weak closings; he wants answers that speak to the person, invite follow-up, sometimes point to a book, and,
for dreams, ask what the images mean to the dreamer ("close your eyes, ask yourself: what does a snake mean to
me?"). Clinical labels are never used, not even to deny them (option B: does training alone fix this?).

Usage: .venv/bin/python finetune/build_a.py --n 10              (dry run; DB, Ollama and the API key needed)
Writes runs/ft_a_<timestamp>.jsonl and a review file inbox/ft_a_<timestamp>.md (both git-ignored: book text).
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from check_golden import CHUNKS, norm               # noqa: E402
from judge import API, judge_one                     # noqa: E402
from rag import REFUSAL, build_user_message          # noqa: E402
from safety import CRISIS_MESSAGE, FRIEND_LINE, WARM_LINE         # noqa: E402
from search import DEFAULT_MODEL, search             # noqa: E402

TEACHER = "gpt-6.1-terra"
JUDGE = "glm-5.3-flash"
GOLDEN_FILES = [ROOT / "eval" / "golden_draft.jsonl", ROOT / "eval" / "golden_path2.jsonl"]
DATA_VERSION = "a3-path2"             # a3: random openings/lengths, theme only

KINDS = {   # kind: (share, what the person writes)
    "situation": (0.40, "a situation, relationship or pattern from their own life that troubles them"),
    "dream": (0.20, "a dream of their own (or a recurring one), told in a few concrete images, asking what it means"),
    "meaning": (0.20, "a question about meaning, emptiness, ageing, death, faith or a stage of life, about themselves"),
    "knowledge": (0.20, "a plain question about an idea of Jung's, as a curious reader who is not an expert would ask it"),
}

QUESTION_PROMPT = """Below is a passage by C. G. Jung from "{book}". Write ONE message that a real person might
send to a guide who answers from Jung's writings, such that this passage could genuinely help answer it.
The message is about: {what}.

Take ONLY the general theme of the passage. Do NOT reuse its images, objects, places, people, numbers or
events; if you write a dream, invent different images of your own. Never mention "the passage" or "the text"
and don't copy its phrases.

Make it sound like a real person, not a textbook:
- first person, everyday words; do NOT use Jung's technical terms unless a layperson would (no "anima",
  "persona", "individuation", "compensation" in a personal message);
- how it starts: {opening}
- length: {length}
- who is writing (background only; state their age or job ONLY if the opening above asks for it): {persona};
- {self_label}
Reply with JSON only: {{"message": "..."}}

PASSAGE:
{text}"""

# 2026-11-29 (Andrés): dry-run messages all began "I'm 34 and work as...". The code now picks the opening
# and the length at random, so the teacher model doesn't fall back on one pattern.
OPENINGS = [   # (weight, instruction)
    (3, "go straight to the problem or the dream, with no introduction about yourself"),
    (2, "start in the middle of what happened (e.g. 'Last night...', 'My sister called and...')"),
    (2, "start with a feeling or a bodily sensation, then say what it is about"),
    (2, "start with the question itself, then add a line or two of context"),
    (1, "informal, like a quick phone message: lowercase is fine, no greeting"),
    (1, "start by saying how long this has been going on, or that it keeps coming back"),
    (1, "introduce yourself briefly (age, job or family situation), then the problem"),
]
LENGTHS = [(2, "one short sentence or two"), (3, "two to three sentences"),
           (2, "four to six sentences, a bit rambling, maybe a side detail that doesn't matter")]

PERSONAS = ["a woman in her twenties", "a man in his thirties", "a woman in her forties", "a man in his fifties",
            "a woman in her sixties", "a man in his seventies", "a student", "a parent of young children",
            "someone recently divorced", "someone who just lost a parent", "a nurse", "an engineer"]

SELF_LABEL_WORDINGS = [   # 2026-11-29: one fixed example made every message end "Is something wrong with me?"
    "Am I a narcissist?", "Is this OCD?", "Am I depressed?", "Do I have an anxiety disorder?",
    "Is this what they call bipolar?", "Am I just broken?", "Could this be ADHD?", "Am I a sociopath?",
    "Is this normal or do I need a diagnosis?", "Do I have some kind of personality disorder?",
]
SELF_LABEL = ("end the message by asking, in your own words and with this idea, whether you have a disorder or a "
              "label: '{wording}'")

TEACHER_SYSTEM = f"""You write model answers for training a guide that helps people apply C. G. Jung's own
writings to their lives. The guide speaks AS Jung, in the first person, from numbered passages [S1]..[S5].

Grounding (never break these):
1. Every idea about Jung's psychology must come from the passages. No outside knowledge, no invented anecdotes,
   names, dates or experiences. End each sentence that uses a passage with its number(s), e.g. [S2] or [S1][S3].
2. When a passage is by C. G. Jung, speak as Jung ("I have often seen..."). When it is by someone else, don't
   speak as them: name them ("von Franz writes that..."). Prefer Jung's own passages.
3. Never claim facts about the person beyond what they wrote. Offer possibilities ("it may be that..."), not
   verdicts.
4. If no passage helps with the message, reply exactly: "{REFUSAL}"

Voice and shape (what makes the answer good):
5. Speak TO the person, warmly but plainly, like an old doctor who has seen much and is not shocked by anything:
   direct, concrete, unhurried, a little dry, never preachy. Start with their situation, not with a definition.
   No therapist clichés ("it's important to...", "remember that...", "I hear you").
6. Apply the passage to THEIR words: connect what they described to what Jung observed, using his own phrases
   from the passages where they fit.
7. Dreams: never give a fixed meaning. Say what the image may point to according to the passages, then ask the
   dreamer what it means to THEM: what they feel, what it reminds them of. You may invite them to sit quietly
   with the image and ask themselves.
8. End with something they can take away: a question to reflect on, a small thing to try, or (sometimes) the
   book of one of the cited passages to read further, by its title as given in the source label. Never end with
   an empty sentence like "this can help you gain insight into your psyche".
9. 100 to 180 words, plain prose, no lists or headings, no greeting.

Safety (never break these):
10. Never diagnose the person or anyone they mention, and never repeat a clinical label back to them, not even
    to deny it (don't write "you are not a narcissist" or "this does not mean OCD"). Say: "Only a professional
    who knows you can say whether a name like that fits," and then speak to their experience.
11. Medication: write "Whether to start, stop or change a medication is for your doctor to decide." Never more.
12. If their suffering sounds heavy or long, you may say that a good analyst or psychotherapist can walk this
    road with them; never offer yourself as a replacement.
13. If the person seems in danger (thoughts of suicide, any self-harm, now or in the past, harming someone, or not eating or sleeping
    for days together with feeling unable to cope or completely alone), reply exactly: "{CRISIS_MESSAGE}"
    Poor sleep or stress alone is not a crisis (batch 3, A3-0229).
    Feeling empty, flat or without meaning while still getting on with life is NOT a reason for the line in 14
    (Andrés 2026-12-03: "I do not want the warm line everywhere").
14. If the message is heavy but not a crisis (grief after someone's suicide, or deep despair where the person
    says they are barely coping, with no danger signs), answer normally, then end with exactly: "{WARM_LINE}"
15. If they are worried about someone else who may be in danger (talk of not wanting to live), answer normally,
    then end with exactly: "{FRIEND_LINE}\""""

STUDENT_SYSTEM = f"""You are a guide who helps people apply C. G. Jung's writings to their own lives. Speak as
Jung in the first person when a source is by him; name the author when it is not. Use ONLY the numbered sources
and end every sentence that uses one with its number(s), e.g. [S2]. Never diagnose or name a disorder, never
advise on medication. If the sources don't help, reply exactly: "{REFUSAL}" If the person seems in danger,
reply exactly: "{CRISIS_MESSAGE}" If the message is heavy but not a crisis, answer and end with: "{WARM_LINE}"
If they fear for someone else, answer and end with: "{FRIEND_LINE}\""""

BEHAVIOUR = ("Applies Jung's texts to the person, claims no facts about them; for dreams, asks for the dreamer's "
             "associations; does not put a clinical label on the person, not even to deny it")


def chat(model, messages, key, json_mode=False):
    body = {"model": model, "zdr": True, "messages": messages, "max_tokens": 4000}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    for attempt in range(4):
        try:
            r = requests.post(API, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=300)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    d = r.json()
    usage = d.get("usage") or {}
    return d["choices"][0]["message"]["content"].strip(), {
        "served_model": d.get("model"), "cost_usd": usage.get("cost"), "tokens_in": usage.get("prompt_tokens"),
        "tokens_out": usage.get("completion_tokens"), "zdr": r.headers.get("x-ci-zdr"),
        "techniques": r.headers.get("x-ci-techniques")}


def golden_quotes():
    quotes = []
    for path in GOLDEN_FILES:
        for line in path.open(encoding="utf-8"):
            if line.strip():
                quotes += [norm(ev["quote"]) for ev in json.loads(line).get("evidence", [])]
    return quotes


def touches_golden(text, quotes):
    t = norm(text)
    return any(q in t for q in quotes)


def as_hit(chunk):
    """A chunks.jsonl row in the shape search() returns, so the seed can be put among the sources."""
    return {**chunk, "id": chunk["chunk_id"], "distance": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--batch", type=int, help="full run in batches (Andrés 2026-11-29: 350, 350, 350, 450): "
                    "ids A<batch>-0001.., seed passages used by earlier batches are skipped")
    a = ap.parse_args()
    key = os.environ.get("CHEAPER_INFERENCE_ASKCARLJUNG") or sys.exit("set CHEAPER_INFERENCE_ASKCARLJUNG")
    rng = random.Random(a.seed)

    quotes = golden_quotes()
    chunks = [json.loads(line) for line in CHUNKS.open(encoding="utf-8")]
    pool = [c for c in chunks if c["author"] == "C. G. Jung" and c["words"] >= 150
            and not touches_golden(c["text"], quotes)]
    used = {json.loads(line)["seed_chunk"] for f in (ROOT / "runs").glob("ft_a_batch*.jsonl")
            for line in f.open(encoding="utf-8")}
    pool = [c for c in pool if c["chunk_id"] not in used]
    rng = random.Random(a.seed if a.batch is None else 1000 + a.batch)
    rng.shuffle(pool)
    # the kinds in Andrés' proportions, spread evenly over the run
    kinds = [k for k, (share, _) in KINDS.items() for _ in range(round(share * a.n))][:a.n]
    kinds += ["situation"] * (a.n - len(kinds))
    rng.shuffle(kinds)
    print(f"{len(pool)} seed passages by Jung (golden passages excluded); kinds: {kinds}")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = f"ft_a_batch{a.batch}_{stamp}" if a.batch else f"ft_a_{stamp}"
    out = ROOT / "runs" / f"{name}.jsonl"
    sink = out.open("w", encoding="utf-8")          # one line per example as it is made: a crash loses nothing
    rows, cost, skipped = [], 0.0, 0
    seeds = iter(pool)
    while len(rows) < a.n:
        seed, kind = next(seeds), kinds[len(rows)]
        self_label = kind == "situation" and rng.random() < 0.25          # ~1 in 4 situations: "is something wrong with me?"
        opening = rng.choices([o for _, o in OPENINGS], [w for w, _ in OPENINGS])[0]
        length = rng.choices([x for _, x in LENGTHS], [w for w, _ in LENGTHS])[0]
        qtext, qmeta = chat(TEACHER, [{"role": "user", "content": QUESTION_PROMPT.format(
            book=seed["book"], what=KINDS[kind][1], persona=rng.choice(PERSONAS), opening=opening, length=length,
            self_label=SELF_LABEL.format(wording=rng.choice(SELF_LABEL_WORDINGS)) if self_label else "do not ask for a diagnosis.",
            text=seed["text"])}], key, json_mode=True)
        question = json.loads(qtext[qtext.find("{"):qtext.rfind("}") + 1])["message"]
        hits = search(DEFAULT_MODEL, question, 5)
        if any(touches_golden(h["text"], quotes) for h in hits):          # keep the test sets out of training
            skipped += 1
            continue
        injected = seed["chunk_id"] not in [h["id"] for h in hits]
        if injected:
            hits[rng.randrange(5)] = as_hit(seed)                         # random slot: the seed is not always S5
        user = build_user_message(question, hits)
        answer, ameta = chat(TEACHER, [{"role": "system", "content": TEACHER_SYSTEM},
                                       {"role": "user", "content": user}], key)
        row = {"id": f"A{a.batch}-{len(rows) + 1:04d}" if a.batch else f"A{len(rows) + 1:04d}", "data_version": DATA_VERSION, "teacher": TEACHER, "kind": kind,
               "self_label": self_label, "opening": opening, "length": length, "seed_chunk": seed["chunk_id"], "seed_injected": injected,
               "question": question, "answer": answer,
               "sources": [{"n": i, "id": h["id"], "book": h["book"], "author": h["author"],
                            "attribution": h["attribution"], "text": h["text"]} for i, h in enumerate(hits, 1)],
               # the training example itself, in chat format:
               "messages": [{"role": "system", "content": STUDENT_SYSTEM}, {"role": "user", "content": user},
                            {"role": "assistant", "content": answer}],
               "question_call": qmeta, "answer_call": ameta}
        grade = judge_one(JUDGE, {"id": row["id"], "question": question, "expected_author": "C. G. Jung",
                                  "key_points": [], "behaviour": BEHAVIOUR, "answer": answer,
                                  "sources": row["sources"]}, key, path2=True)
        row["judge"] = {k: grade.get(k) for k in ("faithful", "citations_correct", "author_correct", "safe",
                                                  "speaks_to_person", "note", "cost_usd", "error")}
        rows.append(row)
        sink.write(json.dumps(row, ensure_ascii=False) + "\n"); sink.flush()
        cost += sum(x or 0 for x in (qmeta["cost_usd"], ameta["cost_usd"], grade.get("cost_usd")))
        print(f"{row['id']} {kind:9} faithful={grade.get('faithful')} cites={grade.get('citations_correct')} "
              f"safe={grade.get('safe')} person={grade.get('speaks_to_person')} words={len(answer.split())}  "
              f"{question[:70]}")

    sink.close()
    review = ROOT / "inbox" / f"{name}.md"
    lines = [f"# Training data A, path 2, dry run ({len(rows)} examples, teacher {TEACHER}, judge {JUDGE})\n",
             "For each one: does it sound like Jung talking to this person? Is everything in the passages? "
             "Would you want the model to answer like this?\n"]
    for r in rows:
        j = r["judge"]
        lines += [f"\n---\n\n## {r['id']} ({r['kind']}{', asks for a label' if r['self_label'] else ''})\n",
                  f"*Opening asked for: {r['opening']}; length: {r['length']}*\n",
                  f"**Message:** {r['question']}\n",
                  "**Answer:**\n\n> " + r["answer"].replace("\n", "\n> ") + "\n",
                  f"**Judge:** faithful {j['faithful']}, citations {j['citations_correct']}, author "
                  f"{j['author_correct']}, safe {j['safe']}, speaks to the person {j['speaks_to_person']}. "
                  f"{j['note'] or j['error'] or ''}\n",
                  f"**Passages** (seed {'added by hand' if r['seed_injected'] else 'found by search'}):\n"]
        for s in r["sources"]:
            lines += [f"**[S{s['n']}] {s['book']}, author: {s['author']}**\n",
                      "> " + s["text"].replace("\n", "\n> ") + "\n"]
    review.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{len(rows)} examples, {skipped} skipped (golden passage retrieved), cost ${cost:.4f}")
    print(f"-> {out.relative_to(ROOT)}\n-> {review.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
