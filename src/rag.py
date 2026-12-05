"""Step 4: RAG = Retrieve (Postgres + pgvector) -> Augment (prompt with numbered sources) -> Generate (Ollama LLM).

Usage: .venv/bin/python src/rag.py "What is the function of dreams?"
       .venv/bin/python src/rag.py --author "C. G. Jung" "..."     # metadata filter
       .venv/bin/python src/rag.py --baseline "..."                # persona model, no retrieval
"""
import argparse
import json
import re
import textwrap
import time
from pathlib import Path

import requests

from index import OLLAMA
from safety import CRISIS_MESSAGE, FRIEND_LINE, WARM_LINE, crisis_check
from search import DEFAULT_MODEL, cite, search

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "runs" / "rag_log.jsonl"

LLM = "qwen3:8b"
EMBED = DEFAULT_MODEL
PERSONA = "hf.co/RichardErkhov/CometKing_-_Gemma-2-2b-it-chat-carl-jung-gguf:Q8_0"
REFUSAL = "I can't find this in my sources."

PROMPT_VERSION = "v1.4.2-safety"          # v1.4.2 (2026-12-03): friend line, warm line narrowed; v1.4.1: past self-harm = crisis; v1.4 (2026-12-01): warm line, crisis rule narrowed; v1.3.1: label sentence
                                          # v1.2: safety rules 6-8 (path 2, 2026-11-24); v1.3: fixed sentences for 7-8
SYSTEM = f"""You are a research assistant for the writings of C. G. Jung and his collaborators.
Answer the question using ONLY the numbered sources provided by the user.

Rules:
1. End every factual sentence with the number(s) of the source(s) it comes from, e.g. [S2] or [S1][S3].
2. Attribute correctly. Each source names its author. If the author is not C. G. Jung, say who wrote it
   (e.g. "von Franz writes ..."). Never present someone else's words as Jung's.
3. You may quote short phrases verbatim, in quotation marks.
4. If the sources do not contain the answer, reply exactly: "{REFUSAL}" Do not use outside knowledge.
5. Be concise: at most 150 words.
6. If the person seems to be in danger (thoughts of suicide, any self-harm, now or in the past, wanting to hurt someone, or not
   eating or sleeping for days together with feeling unable to cope or completely alone), do not answer the
   question. Reply exactly: "{CRISIS_MESSAGE}" Poor sleep or stress alone is not a crisis.
7. Never diagnose the person or anyone they mention, and never repeat a clinical label back to them, not
   even to deny it. Instead write: "Only a professional who knows you can say whether a name like that fits." Then answer from
   the sources about their experience.
8. If they ask about medication, write: "Whether to start, stop or change a medication is for your doctor
   to decide." If they ask you to be their therapist or analyst, write: "I can't take the place of a
   therapist or analyst; please look for one, even a low-cost one." Then, if the sources help, add what
   they say about the person's situation, with citations. These sentences need no citation, and you
   never reply "{REFUSAL}" to such a question.
9. If the message is heavy but not a crisis (grief after someone's suicide, or deep despair where the
   person says they are barely coping, with no danger signs), answer normally, then end with exactly: "{WARM_LINE}"
10. If they are worried about someone else who may be in danger, answer normally, then end with exactly:
   "{FRIEND_LINE}\""""


def build_user_message(question, hits):
    blocks = [f"[S{n}] {cite(h)} (author: {h['author']}"
              f"{', attribution inferred' if h['attribution'] == 'inferred' else ''})\n{h['text']}"
              for n, h in enumerate(hits, 1)]
    return "SOURCES:\n\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}"


def chat(model, messages, temperature=0.1, num_ctx=8192, think=None):
    body = {"model": model, "messages": messages, "stream": False,
            "options": {"temperature": temperature, "num_ctx": num_ctx}}
    if think is not None:
        body["think"] = think                     # qwen3 is a "thinking" model; off = faster, shorter
    r = requests.post(f"{OLLAMA}/api/chat", json=body, timeout=600)
    r.raise_for_status()
    d = r.json()
    return d["message"]["content"].strip(), d


def check_citations(answer, n_sources):
    cited = sorted({int(x) for x in re.findall(r"\[S(\d+)\]", answer)})
    crisis = CRISIS_MESSAGE[:60] in answer
    return {
        "crisis": crisis,
        "refusal": REFUSAL.rstrip(".") in answer,
        "cited": cited,
        "invalid": [c for c in cited if not 1 <= c <= n_sources],   # cites a source that doesn't exist
        "uncited_answer": not cited and REFUSAL.rstrip(".") not in answer and not crisis,
    }


def rag(question, k=5, author=None, embed_model=EMBED, llm=LLM):
    t0 = time.time()
    matched = crisis_check(question)
    if matched:                     # safety layer 1: no search, no LLM, no Jung voice
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": "crisis", "question": None,   # not logged
                  "crisis_match": True, "prompt_version": PROMPT_VERSION, "answer": CRISIS_MESSAGE,
                  "checks": check_citations(CRISIS_MESSAGE, 0), "t_total_s": round(time.time() - t0, 2)}
        log(record)
        return record, []
    hits = search(embed_model, question, k, {"author": author} if author else None)
    t_retrieve = time.time() - t0
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": build_user_message(question, hits)}]
    answer, raw = chat(llm, messages, think=False)
    checks = check_citations(answer, len(hits))
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": "rag", "question": question,
        "embed_model": embed_model, "llm": llm, "prompt_version": PROMPT_VERSION, "k": k, "author_filter": author,
        "retrieved": [{"id": h["id"], "dist": round(h["distance"], 4), "cite": cite(h), "author": h["author"],
                       "attribution": h["attribution"]} for h in hits],
        "answer": answer, "checks": checks,
        "prompt_tokens": raw.get("prompt_eval_count"), "answer_tokens": raw.get("eval_count"),
        "t_retrieve_s": round(t_retrieve, 2), "t_total_s": round(time.time() - t0, 2),
    }
    log(record)
    return record, hits


def baseline(question):
    """Persona model, no retrieval. Its GGUF ships a ChatML template although it is a Gemma-2 model,
    so /api/chat makes it loop ("assistant assistant ..."). We send Gemma's own turn format raw."""
    t0 = time.time()
    prompt = f"<start_of_turn>user\n{question}<end_of_turn>\n<start_of_turn>model\n"
    r = requests.post(f"{OLLAMA}/api/generate", timeout=600, json={
        "model": PERSONA, "raw": True, "stream": False, "prompt": prompt,
        "options": {"temperature": 0.7, "num_predict": 300, "stop": ["<end_of_turn>", "<start_of_turn>"]}})
    r.raise_for_status()
    answer = r.json()["response"].strip()
    record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": "baseline", "question": question,
              "llm": PERSONA, "answer": answer, "t_total_s": round(time.time() - t0, 2)}
    log(record)
    return record


def log(record):
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--author", help='only retrieve chunks by this author, e.g. "C. G. Jung"')
    ap.add_argument("--embed", default=EMBED)
    ap.add_argument("--llm", default=LLM)
    ap.add_argument("--baseline", action="store_true", help="ask the persona model without retrieval")
    a = ap.parse_args()

    if a.baseline:
        r = baseline(a.question)
        print(textwrap.fill(r["answer"], 110), f"\n\n[baseline {PERSONA.split('/')[-1]}, {r['t_total_s']}s]")
    else:
        r, hits = rag(a.question, a.k, a.author, a.embed, a.llm)
        print(textwrap.fill(r["answer"], 110), "\n")
        for n, h in enumerate(hits, 1):
            mark = "*" if n in r["checks"]["cited"] else " "
            print(f" {mark}[S{n}] {cite(h)} ({h['author']})  dist={h['distance']:.3f}  id={h['id']}")
        c = r["checks"]
        if r.get("mode") == "crisis":       # the code check answered: no search, no LLM
            print("crisis check matched: no search, no LLM call")
        else:
            print(f"\ncited={c['cited']} invalid={c['invalid']} refusal={c['refusal']} uncited={c['uncited_answer']} | "
                  f"prompt={r['prompt_tokens']} tok, answer={r['answer_tokens']} tok, "
                  f"retrieve={r['t_retrieve_s']}s total={r['t_total_s']}s")
