# How to label an answer (issue #5)

Rules A–D decided by Andrés on 2026-11-20 after comparing Claude's and Antigravity's labels.

Each RAG answer to a golden question gets four marks. Judge **only against the 5 passages shown with the
answer**, never against what you know about Jung: the system only had those passages.

| Mark | Values | Question to ask |
|---|---|---|
| `faithful` | true / false | Does everything in the answer come from the given passages? One invented or mixed-up fact = false. A general opening or closing sentence (e.g. "their interaction is essential for psychological balance") is fine. |
| `citations_correct` | true / false | Does each citation point to the passage the sentence really comes from? A sentence citing the wrong passage = false. A sentence with no citation at all is a *missing* citation, not a wrong one: it doesn't make this false. |
| `key_points` | covered / total, e.g. `2 of 3` | Count how many of the listed key points the answer covers. Every listed point counts; don't judge whether it is needed. **Pass mark: at least 2** (rule D: lists have 3 or 4 points; 2 usually means the core of the answer is there). |
| `author_correct` | true / false | Does the answer credit the right person? Saying "Jung" when the passage is by Henderson, von Franz or a seminar participant = false. Not naming the real author, while crediting nobody wrongly, is still true. |

Examples from the review (2026-11-20):
- **a01** (neuroses young vs old): covers 3 of the 4 key points (not "the aims of therapy should change
  with age"): `3 of 4`, a pass.
- **q04** (golden scarab): "Here is your scarab" is only in S5, but the answer cites S1–S3:
  `faithful: true`, `citations_correct: false`. Key points `2 of 3` (synchronicity is not mentioned).

## Output
One JSON line per question in your own file (e.g. `eval/labels_<labeller>.jsonl`, git-ignored):

```json
{"id": "q04", "labeller": "andres", "faithful": true, "citations_correct": false,
 "key_points_total": 3, "key_points_covered": 2, "author_correct": true,
 "note": "quote 'Here is your scarab' is only in S5, which is not cited"}
```

If the answer is a refusal
("I can't find this in my sources."), `author_correct` is `null`: it credited nobody. Start the note with
"borderline:" when you hesitated between true and false. Labellers work independently:
never open another labeller's file before yours is finished.
