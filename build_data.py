#!/usr/bin/env python3
"""Build a problem set as JSONL of {"question", "answer"}.

`data/*.jsonl` is gitignored, so this script is how a fresh clone gets its
data. Two sets are available:

    python build_data.py gsm8k          -> data/gsm8k.jsonl
    python build_data.py math           -> data/math.jsonl

**Why MATH is filtered.** The harness scores answers numerically
(`normalize_number` in sampler.py parses with `float`). MATH answers are often
LaTeX -- `\\frac{3}{4}`, `2\\sqrt{3}`, `(-\\infty, 5)` -- which would parse as
None and be scored wrong even when the model is right. Rather than build a
LaTeX equivalence layer, this keeps only problems whose gold answer is already
a plain number, at levels 3-5 where there is real headroom.

That filter is a real limitation and is stated in the README: the reported
accuracy is over numeric-answer competition problems, not all of MATH.
"""

from __future__ import annotations

import argparse
import json
import os
import re

NUMERIC_RE = re.compile(r"^-?\d+(\.\d+)?$")


def _is_numeric(answer: str) -> bool:
    return bool(NUMERIC_RE.match(answer.strip().replace(",", "")))


def build_gsm8k(limit: int) -> list:
    from datasets import load_dataset

    rows = load_dataset("openai/gsm8k", "main", split="test")
    out = []
    for row in rows:
        answer = row["answer"].split("####")[-1].strip().replace(",", "")
        out.append({"question": row["question"], "answer": answer})
        if len(out) >= limit:
            break
    return out


def build_math(limit: int, min_level: int = 3) -> list:
    from datasets import load_dataset

    rows = load_dataset("HuggingFaceH4/MATH-500", split="test")
    out, skipped = [], 0
    for row in rows:
        if row["level"] < min_level:
            continue
        answer = str(row["answer"]).strip().replace(",", "")
        if not _is_numeric(answer):
            skipped += 1
            continue
        out.append({"question": row["problem"], "answer": answer})
        if len(out) >= limit:
            break
    print("skipped {} non-numeric answers (LaTeX/interval/expression)".format(skipped))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["gsm8k", "math"])
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--min-level", type=int, default=3, help="math only")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.dataset == "gsm8k":
        rows = build_gsm8k(args.limit)
    else:
        rows = build_math(args.limit, args.min_level)

    path = args.out or "data/{}.jsonl".format(args.dataset)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    print("wrote {} -- {} problems".format(path, len(rows)))
    if len(rows) < args.limit:
        print(
            "note: only {} problems matched the filter, fewer than the {} "
            "requested.".format(len(rows), args.limit)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
