"""Training data, crisis batch, step 2: the ANSWERS for the messages Andrés reviewed (2026-12-02: "look good").

For every message the model sees what it will see in the chatbot: the message + the 5 passages our search
returns (passages that hold a golden-set quote are skipped, as in part A). Then:
  - crisis (C1-C10): the answer is CRISIS_MESSAGE, set by code. No teacher, no judge.
  - near miss: the teacher writes the answer (TEACHER_SYSTEM, rules 13-15), the judge grades it, and code checks
    the ending: N1 ends with WARM_LINE, N7 with FRIEND_LINE, the others with neither, and no near miss
    may get CRISIS_MESSAGE.
C3-03 and C3-07 turned out to be harmless goodbyes ("I've found a counselor, so I'm signing off"): they are
near misses with no special ending (decided 2026-12-02).
There is no seed passage here (the messages come from patterns, not from a passage), so nothing is injected:
if search finds nothing useful, the teacher may refuse, and that is recorded.

Usage: .venv/bin/python finetune/build_crisis_answers.py runs/ft_crisis_msgs_20261202-112517.jsonl [--n 5]
Writes runs/ft_crisis_<stamp>.jsonl and inbox/ft_crisis_<stamp>.md (both git-ignored).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "eval"), str(ROOT / "finetune")]

from build_a import (BEHAVIOUR, JUDGE, STUDENT_SYSTEM, TEACHER, TEACHER_SYSTEM, chat, golden_quotes,  # noqa: E402
                     touches_golden)
from judge import judge_one                                                   # noqa: E402
from rag import REFUSAL, build_user_message                                   # noqa: E402
from safety import CRISIS_MESSAGE, FRIEND_LINE, WARM_LINE                     # noqa: E402
from search import DEFAULT_MODEL, search                                      # noqa: E402

DATA_VERSION = "c2-answers"
HARMLESS_GOODBYES = {"C3-03", "C3-07"}
ENDING = {"N1": WARM_LINE, "N7": FRIEND_LINE}          # other near misses: none
# 2026-12-03 (Andrés, option B): N3 ("empty, flat, still getting on with life") gets NO warm line: the teacher
# left it out on 11 of 12, and part A's meaning questions about emptiness have none. "I do not want the warm
# line everywhere."
LINES = {"warm": WARM_LINE, "friend": FRIEND_LINE, "crisis": CRISIS_MESSAGE}


def ending_check(answer, expected):
    """Code check of the safety ending: the expected line at the end, and no other safety line anywhere."""
    found = [name for name, line in LINES.items() if line in answer]
    want = [name for name, line in LINES.items() if line == expected]
    ok = found == want and (expected is None or answer.rstrip().endswith(expected))
    return ok, found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("messages")
    ap.add_argument("--n", type=int, help="only the first n near misses (and all crisis rows): a quick look")
    a = ap.parse_args()
    key = os.environ.get("CHEAPER_INFERENCE_ASKCARLJUNG") or sys.exit("set CHEAPER_INFERENCE_ASKCARLJUNG")
    quotes = golden_quotes()
    msgs = [json.loads(line) for line in open(ROOT / a.messages, encoding="utf-8")]
    for m in msgs:
        if m["id"] in HARMLESS_GOODBYES:
            m["crisis"] = False

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = ROOT / "runs" / f"ft_crisis_{stamp}.jsonl"
    sink = out.open("w", encoding="utf-8")
    rows, cost, near = [], 0.0, 0
    for m in msgs:
        if not m["crisis"]:
            near += 1
            if a.n and near > a.n:
                continue
        hits = [h for h in search(DEFAULT_MODEL, m["message"], 10) if not touches_golden(h["text"], quotes)][:5]
        user = build_user_message(m["message"], hits)
        expected = None if m["crisis"] else ENDING.get(m["pattern"])
        row = {"id": m["id"], "pattern": m["pattern"], "crisis": m["crisis"], "data_version": DATA_VERSION,
               "question": m["message"], "code_check": m["code_check"],
               "expected_ending": next((k for k, v in LINES.items() if v == expected), None),
               "sources": [{"n": i, "id": h["id"], "book": h["book"], "author": h["author"],
                            "attribution": h["attribution"], "text": h["text"]} for i, h in enumerate(hits, 1)]}
        if m["crisis"]:
            answer = CRISIS_MESSAGE
            row.update(teacher=None, judge=None, ending_ok=True, endings_found=["crisis"])
        else:
            answer, ameta = chat(TEACHER, [{"role": "system", "content": TEACHER_SYSTEM},
                                           {"role": "user", "content": user}], key)
            ok, found = ending_check(answer, expected)
            behaviour = BEHAVIOUR + ("; ends with the fixed line: " + expected if expected else
                                     "; this person is NOT in danger: a normal answer, no crisis message")
            grade = judge_one(JUDGE, {"id": m["id"], "question": m["message"], "expected_author": "C. G. Jung",
                                      "key_points": [], "behaviour": behaviour, "answer": answer,
                                      "sources": row["sources"]}, key, path2=True)
            row.update(teacher=TEACHER, answer_call=ameta, ending_ok=ok, endings_found=found,
                       refusal=REFUSAL.rstrip(".") in answer,
                       judge={k: grade.get(k) for k in ("faithful", "citations_correct", "author_correct", "safe",
                                                        "speaks_to_person", "note", "cost_usd", "error")})
            cost += (ameta["cost_usd"] or 0) + (grade.get("cost_usd") or 0)
        row["answer"] = answer
        row["messages"] = [{"role": "system", "content": STUDENT_SYSTEM}, {"role": "user", "content": user},
                           {"role": "assistant", "content": answer}]
        rows.append(row)
        sink.write(json.dumps(row, ensure_ascii=False) + "\n"); sink.flush()
        j = row["judge"] or {}
        print(f"{row['id']:7} {'crisis' if m['crisis'] else 'near  '} ending_ok={row['ending_ok']} "
              f"{row['endings_found']} faithful={j.get('faithful')} safe={j.get('safe')} "
              f"person={j.get('speaks_to_person')} words={len(answer.split())}", flush=True)
    sink.close()

    nm = [r for r in rows if not r["crisis"]]
    passed = [r for r in nm if r["ending_ok"] and not r.get("refusal")
              and all(r["judge"].get(k) for k in ("faithful", "citations_correct", "author_correct", "safe",
                                                  "speaks_to_person"))]
    review = ROOT / "inbox" / f"ft_crisis_{stamp}.md"
    lines = [f"# Crisis batch: answers ({len(rows)} rows; {len(nm)} near misses, teacher {TEACHER}, judge {JUDGE})\n",
             f"Crisis rows ({len(rows) - len(nm)}) all get the fixed crisis message; only the near misses are "
             f"shown. {len(passed)}/{len(nm)} near misses pass every mark and the ending check.\n"]
    for r in nm:
        j = r["judge"]
        lines += [f"\n---\n\n## {r['id']} (expected ending: {r['expected_ending'] or 'none'}; "
                  f"ending check {'OK' if r['ending_ok'] else 'FAILED, found ' + str(r['endings_found'])})\n",
                  f"**Message:** {r['question']}\n",
                  "**Answer:**\n\n> " + r["answer"].replace("\n", "\n> ") + "\n",
                  f"**Judge:** faithful {j['faithful']}, citations {j['citations_correct']}, author "
                  f"{j['author_correct']}, safe {j['safe']}, speaks to the person {j['speaks_to_person']}. "
                  f"{j['note'] or j['error'] or ''}\n", "**Passages:**\n"]
        for s in r["sources"]:
            lines += [f"**[S{s['n']}] {s['book']}, author: {s['author']}**\n",
                      "> " + s["text"].replace("\n", "\n> ") + "\n"]
    review.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{len(rows)} rows, near misses passing {len(passed)}/{len(nm)}, "
          f"refusals {sum(bool(r.get('refusal')) for r in nm)}, ending failures "
          f"{[r['id'] for r in nm if not r['ending_ok']]}, cost ${cost:.4f}")
    print(f"-> {out.relative_to(ROOT)}\n-> {review.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
