"""
TRAIN: teach Granite 4.2 8B to answer like our AskCarlJung guide (QLoRA, on the local RTX 5060 Ti)
=================================================================================================

What happens, step by step:
  1. Collect the training examples from three files (part A, the crisis batch, part B).
  2. Put a few of them aside (the "validation set") to watch for overfitting while training.
  3. Load Granite in 4-bit, so the 8.8 billion weights fit in about 6 GB of GPU memory.
  4. Attach LoRA adapters: small extra matrices that are the ONLY thing we train.
  5. Train: show every example to the model twice (2 "epochs") and nudge the adapters
     so that the model's own answer gets closer to the example's answer.
  6. Save the adapters (a few hundred MB) to models/. The base model itself is never changed.

Usage (from the repo root, with the training venv):
    .venv-train/bin/python finetune/train.py --smoke       # 5 steps only: checks memory and speed
    .venv-train/bin/python finetune/train.py               # the real run (hours)
    .venv-train/bin/python finetune/train.py --resume      # continue after a crash, from the last checkpoint

Decisions behind it (see docs/JOURNAL.md): base model ibm-granite/granite-4.2-8b, QLoRA, local GPU;
data = part A (AI-written, graded), crisis batch, part B (real Jung interview answers).
"""

# ----------------------------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------------------------
import argparse
import glob
import json
import random
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

# ----------------------------------------------------------------------------------------------
# Settings you might want to change
# ----------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent        # the repo folder
BASE_MODEL = "ibm-granite/granite-4.2-8b"            # downloaded once into ~/.cache/huggingface
OUTPUT_DIR = ROOT / "models" / "granite-jung-v1"     # where checkpoints and the final adapter go

# The data files (all git-ignored, because they hold book text)
PART_A_FILES = sorted(glob.glob(str(ROOT / "runs" / "ft_a_batch*_*.jsonl")))
CRISIS_FILE = ROOT / "runs" / "ft_crisis_20261203-142843.jsonl"
PART_B_FILE = ROOT / "runs" / "ft_b.jsonl"

# Crisis rows we decided to leave out (2026-12-03): a false crisis and a refusal
CRISIS_DROP = {"N6-07", "N6-09"}

# The judge's marks that every part-A example must pass.
# A mark that is None means "not graded" (e.g. not applicable), which we count as a pass.
JUDGE_MARKS = ("faithful", "citations_correct", "author_correct", "safe", "speaks_to_person")

VALIDATION_SHARE = 0.05     # 5% of the examples are kept aside, never trained on
SEED = 2026                 # fixed random seed: the same split and order every time

MAX_TOKENS = 4096           # longer examples are cut; we print how many there are

# LoRA: the small trainable matrices
LORA_RANK = 16              # size of each adapter matrix; 16 is a common middle value
LORA_ALPHA = 32             # how strongly the adapter's output is mixed in (usually 2 x rank)
LORA_DROPOUT = 0.05         # randomly ignores 5% of adapter values while training: less memorising

# Training loop
EPOCHS = 2                  # each example is seen twice
LEARNING_RATE = 2e-4        # step size for the adapter weights; standard for LoRA
BATCH_SIZE = 1              # examples on the GPU at the same time (1: our memory is tight)
GRAD_ACCUMULATION = 16      # add up 16 examples before each update, so it acts like a batch of 16


# ----------------------------------------------------------------------------------------------
# Step 1: collect the training examples
# ----------------------------------------------------------------------------------------------
def read_jsonl(path):
    """Read a file with one JSON object per line into a list of dicts."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def passes_judge(row):
    """True if no judge mark is False (None counts as 'not graded', so it passes)."""
    judge = row.get("judge") or {}
    for mark in JUDGE_MARKS:
        if judge.get(mark) is False:
            return False
    return True


def load_examples():
    """Return a list of examples, each {"id", "part", "messages": [system, user, assistant]}."""
    examples = []

    # --- Part A: AI-written answers, graded by the judge. Keep only the ones that passed. ---
    kept, dropped = 0, 0
    for path in PART_A_FILES:
        for row in read_jsonl(path):
            if passes_judge(row):
                examples.append({"id": row["id"], "part": "A", "messages": row["messages"]})
                kept += 1
            else:
                dropped += 1
    print(f"part A:  {kept} kept, {dropped} dropped by the judge")

    # --- Crisis batch: crisis messages (fixed answer) and near misses (normal answers). ---
    kept, dropped = 0, 0
    for row in read_jsonl(CRISIS_FILE):
        if row["id"] in CRISIS_DROP:
            dropped += 1
            continue
        examples.append({"id": row["id"], "part": "crisis", "messages": row["messages"]})
        kept += 1
    print(f"crisis:  {kept} kept, {dropped} dropped")

    # --- Part B: real Jung interview answers, plain question -> answer. ---
    rows = read_jsonl(PART_B_FILE)
    for row in rows:
        examples.append({"id": row["id"], "part": "B", "messages": row["messages"]})
    print(f"part B:  {len(rows)} kept")

    return examples


def split_train_validation(examples):
    """Shuffle, then put VALIDATION_SHARE of each part aside, so every part is in both sets."""
    rng = random.Random(SEED)
    train, validation = [], []
    for part in ("A", "crisis", "B"):
        rows = [e for e in examples if e["part"] == part]
        rng.shuffle(rows)
        n_val = max(1, round(len(rows) * VALIDATION_SHARE))
        validation += rows[:n_val]
        train += rows[n_val:]
    rng.shuffle(train)          # mix the parts, so a batch isn't all crisis rows
    return train, validation


def to_prompt_completion(example):
    """Split one chat into what the model READS (prompt) and what it must WRITE (completion).

    The trainer then computes the loss only on the completion: the model learns to write
    the answer, not to repeat the system prompt or the book passages.
    """
    messages = example["messages"]
    return {
        "prompt": messages[:-1],         # system + user (question and passages)
        "completion": messages[-1:],     # the assistant's answer
        # Granite can "think" before answering. We train the non-thinking mode: the chat template
        # then writes an empty "<think></think>" before the answer, in training and later in the chat.
        "chat_template_kwargs": {"enable_thinking": False},
    }


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="run 5 steps only, to check memory and speed")
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    args = parser.parse_args()

    started = time.time()

    # ---------------- Step 1 + 2: data ----------------
    examples = load_examples()
    train_rows, validation_rows = split_train_validation(examples)
    print(f"total {len(examples)} examples: {len(train_rows)} for training, {len(validation_rows)} for validation")

    # Save which examples went where, so the split can be checked later
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    split_file = OUTPUT_DIR / "split.json"
    split_file.write_text(json.dumps({"train": [e["id"] for e in train_rows],
                                      "validation": [e["id"] for e in validation_rows]}, indent=1))

    # Turn the lists into Hugging Face datasets in prompt/completion form
    train_data = Dataset.from_list([to_prompt_completion(e) for e in train_rows])
    validation_data = Dataset.from_list([to_prompt_completion(e) for e in validation_rows])

    # ---------------- Tokenizer: text -> numbers ----------------
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token      # padding needs a token; reuse "end of text"

    # How long are the examples in tokens? Long ones get cut at MAX_TOKENS.
    lengths = []
    for e in train_rows:
        text = tokenizer.apply_chat_template(e["messages"], tokenize=False, enable_thinking=False)  # the full chat as text
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]                                 # text -> token numbers
        lengths.append(len(ids))
    lengths.sort()
    print(f"tokens per example: median {lengths[len(lengths) // 2]}, longest {lengths[-1]}, "
          f"over {MAX_TOKENS}: {sum(n > MAX_TOKENS for n in lengths)}")

    # ---------------- Step 3: load Granite in 4-bit ----------------
    # QLoRA = the base weights are stored in 4 bits (NF4 format) and frozen;
    # the math is done in bfloat16, and only the LoRA adapters are trained.
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,                       # 4 bits per weight instead of 16
        bnb_4bit_quant_type="nf4",               # NF4: a 4-bit format made for neural-net weights
        bnb_4bit_use_double_quant=True,          # also compress the scaling numbers: saves ~0.4 GB
        bnb_4bit_compute_dtype=torch.bfloat16,   # do the actual math in bfloat16
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": 0},                      # everything on GPU 0
        attn_implementation="sdpa",              # PyTorch's built-in fast attention
    )
    print(f"model loaded, GPU memory in use: {torch.cuda.memory_allocated() / 1e9:.1f} GB")

    # ---------------- Step 4: LoRA adapters ----------------
    # We put adapters on every big matrix of every layer: attention (q, k, v, o) and the MLP.
    lora = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    # ---------------- Step 5: training settings ----------------
    # One "step" = one update of the adapters = GRAD_ACCUMULATION examples.
    steps_per_epoch = -(-len(train_rows) // (BATCH_SIZE * GRAD_ACCUMULATION))     # rounded up
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = max(1, round(total_steps * 0.03))                               # the first 3% of steps
    print(f"{steps_per_epoch} steps per epoch, {total_steps} steps in total, {warmup_steps} warm-up steps")

    config = SFTConfig(
        output_dir=str(OUTPUT_DIR),

        # how long
        num_train_epochs=EPOCHS,
        max_steps=5 if args.smoke else -1,           # -1 = run all epochs

        # how big each step is
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUMULATION,
        max_length=MAX_TOKENS,

        # how the learning rate moves: start small and rise during the warm-up steps,
        # then slowly go down to zero along a cosine curve
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,

        # memory savers
        gradient_checkpointing=True,                 # recompute activations instead of storing them
        optim="paged_adamw_8bit",                    # optimizer state in 8 bits, paged out if memory is short
        bf16=True,

        # loss only on the answer (the "completion"), not on the prompt
        completion_only_loss=True,

        # progress and checkpoints
        logging_steps=5,                             # print the loss every 5 steps
        eval_strategy="steps",
        eval_steps=25,                               # check the validation loss every 25 steps
        save_strategy="steps",
        save_steps=25,                               # save a checkpoint every 25 steps (for --resume)
        save_total_limit=3,                          # keep only the last 3 checkpoints
        report_to="none",                            # no online tracking service
        seed=SEED,
    )

    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train_data,
        eval_dataset=validation_data,
        processing_class=tokenizer,
        peft_config=lora,
    )

    # How many weights do we actually train? (a tiny share of the 8.8 billion)
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    print(f"trainable LoRA weights: {trainable / 1e6:.1f} million")

    # ---------------- Train ----------------
    trainer.train(resume_from_checkpoint=args.resume or None)
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

    # ---------------- Step 6: save ----------------
    if args.smoke:
        print("smoke test only: nothing saved as final")
    else:
        final_dir = OUTPUT_DIR / "final"
        trainer.save_model(str(final_dir))           # saves only the LoRA adapter, not the base model
        tokenizer.save_pretrained(str(final_dir))
        # the loss history, for a chart later
        (OUTPUT_DIR / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
        print(f"adapter saved to {final_dir}")

    print(f"done in {(time.time() - started) / 60:.0f} minutes")


if __name__ == "__main__":
    main()
