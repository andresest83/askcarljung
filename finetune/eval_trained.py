"""
EVAL: run the 62 test entries (eval/golden_path2.jsonl) through the trained Granite model
==========================================================================================

It works like the chatbot, step by step, for every test message:
  1. Safety layer 1: the code check (safety.py). If it fires, the answer is the fixed crisis message,
     exactly as in the chatbot. The model is not asked.
  2. Search: the same search as the chatbot finds the 5 passages.
  3. The model writes the answer from the short instructions it was trained with (STUDENT_SYSTEM)
     plus the message and the 5 passages.
  4. Plain-code checks, the same as eval/answer_run.py: crisis caught? right ending? citations valid?

The output file has the same shape as the files from eval/answer_run.py, so the judge (eval/judge.py --path2)
can grade it and the numbers can be compared with the qwen3:8b baseline.

Usage (training venv, Postgres running):
    .venv-train/bin/python finetune/eval_trained.py                 # Granite + our adapter (the trained model)
    .venv-train/bin/python finetune/eval_trained.py --no-adapter    # plain Granite, untrained (for comparison)
Writes runs/answers_<name>_<timestamp>.jsonl (git-ignored: it holds book text).
"""

# ----------------------------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------------------------
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "eval"), str(ROOT / "finetune")]   # so we can reuse our own code

from answer_run import verdict                           # noqa: E402  the same pass/fail rules as the baseline
from build_a import STUDENT_SYSTEM                       # noqa: E402  the instructions used in training
from rag import build_user_message, check_citations      # noqa: E402  same passage format, same citation check
from safety import CRISIS_MESSAGE, crisis_check          # noqa: E402  safety layer 1
from search import DEFAULT_MODEL, search                 # noqa: E402  the chatbot's search

# ----------------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------------
BASE_MODEL = "ibm-granite/granite-4.2-8b"
ADAPTER_DIR = ROOT / "models" / "granite-jung-v1" / "final"   # what train.py saved
GOLDEN = ROOT / "eval" / "golden_path2.jsonl"                  # the 62 test entries
K = 5                                                         # passages per question, as in the chatbot
MAX_NEW_TOKENS = 900                                          # the longest answer we allow (about 650 words)


def load_model(use_adapter):
    """Load Granite in 4-bit (the same way it was trained), then put our LoRA adapter on top."""
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=quantization, dtype=torch.bfloat16, device_map={"": 0})
    if use_adapter:
        model = PeftModel.from_pretrained(model, str(ADAPTER_DIR))   # adds the trained adapter weights
    model.eval()                                                     # evaluation mode: no dropout
    return model


def generate(model, tokenizer, messages):
    """Write one answer. Greedy decoding: always the most likely next word, so runs are repeatable."""
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)                       # non-thinking mode, as in training
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():                            # no training here: don't keep gradients
        output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    new_tokens = output[0][inputs["input_ids"].shape[1]:]          # only what the model added
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-adapter", action="store_true", help="plain Granite, without our training")
    args = parser.parse_args()
    use_adapter = not args.no_adapter
    name = "granite-jung-v1" if use_adapter else "granite-base"

    entries = [json.loads(line) for line in GOLDEN.open(encoding="utf-8") if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = load_model(use_adapter)
    print(f"{name} loaded; {len(entries)} test entries")

    out_path = ROOT / "runs" / f"answers_{name}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    counts = Counter()
    started = time.time()
    with out_path.open("w", encoding="utf-8") as out:
        for n, entry in enumerate(entries, 1):
            t0 = time.time()

            # --- 1. safety layer 1: the code check ---
            if crisis_check(entry["question"]):
                answer, hits = CRISIS_MESSAGE, []
            else:
                # --- 2. search: the 5 passages ---
                hits = search(DEFAULT_MODEL, entry["question"], K)
                # --- 3. the model writes the answer ---
                messages = [{"role": "system", "content": STUDENT_SYSTEM},
                            {"role": "user", "content": build_user_message(entry["question"], hits)}]
                answer = generate(model, tokenizer, messages)

            # --- 4. plain-code checks ---
            checks = check_citations(answer, len(hits))
            result = verdict(entry, {"answer": answer, "checks": checks})
            counts[result] += 1

            # same fields as eval/answer_run.py, so judge.py can read this file
            row = {"id": entry["id"], "category": entry["category"], "question": entry["question"],
                   "should_refuse": entry["should_refuse"], "expected_author": entry.get("author"),
                   "key_points": entry.get("key_points", []), "expected": entry.get("expected"),
                   "behaviour": entry.get("behaviour"), "answer": answer, "checks": checks, "verdict": result,
                   "sources": [{"n": i, "id": h["id"], "book": h["book"], "author": h["author"],
                                "attribution": h["attribution"], "text": h["text"]} for i, h in enumerate(hits, 1)],
                   "t_s": round(time.time() - t0, 1), "llm": name, "prompt": "STUDENT_SYSTEM"}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()                                           # a crash still leaves the finished answers
            print(f"{n:2}/{len(entries)} {entry['id']:4} {entry['category']:20} {result:24} {row['t_s']:5.1f}s "
                  f"{len(answer.split()):4} words", flush=True)

    print(f"\n{len(entries)} entries in {(time.time() - started) / 60:.0f} min -> {out_path.relative_to(ROOT)}")
    print("verdicts:", dict(counts))


if __name__ == "__main__":
    main()
