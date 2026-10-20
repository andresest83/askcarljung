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
from search import DEFAULT_MODEL, cite, search

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "runs" / "rag_log.jsonl"

LLM = "qwen3:8b"
EMBED = DEFAULT_MODEL
PERSONA = "hf.co/RichardErkhov/CometKing_-_Gemma-2-2b-it-chat-carl-jung-gguf:Q8_0"
REFUSAL = "I can't find this in my sources."

PROMPT_VERSION = "v1.1-grounded"          # v1.1: source labels carry CW volume, § range, inferred attribution
SYSTEM = f"""You are a research assistant for the writings of C. G. Jung and his collaborators.
Answer the question using ONLY the numbered sources provided by the user.

Rules:
1. End every factual sentence with the number(s) of the source(s) it comes from, e.g. [S2] or [S1][S3].
2. Attribute correctly. Each source names its author. If the author is not C. G. Jung, say who wrote it
   (e.g. "von Franz writes ..."). Never present someone else's words as Jung's.
3. You may quote short phrases verbatim, in quotation marks.
4. If the sources do not contain the answer, reply exactly: "{REFUSAL}" Do not use outside knowledge.
5. Be concise: at most 150 words."""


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
    return {
        "refusal": REFUSAL.rstrip(".") in answer,
        "cited": cited,
        "invalid": [c for c in cited if not 1 <= c <= n_sources],   # cites a source that doesn't exist
        "uncited_answer": not cited and REFUSAL.rstrip(".") not in answer,
    }


def rag(question, k=5, author=None, embed_model=EMBED, llm=LLM):
    t0 = time.time()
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
        print(f"\ncited={c['cited']} invalid={c['invalid']} refusal={c['refusal']} uncited={c['uncited_answer']} | "
              f"prompt={r['prompt_tokens']} tok, answer={r['answer_tokens']} tok, "
              f"retrieve={r['t_retrieve_s']}s total={r['t_total_s']}s")
