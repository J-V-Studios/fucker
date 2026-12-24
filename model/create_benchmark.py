#!/usr/bin/env python3
"""Freeze a validation subset excluding answers seen in candidate training sets."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluate import select_records


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--train", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=45)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite benchmark: {args.output}")
    train_records = [row for path in args.train for row in read_jsonl(path)]
    train_code = {row["messages"][2]["content"] for row in train_records}
    train_prompts = {row["messages"][1]["content"] for row in train_records}
    validation = read_jsonl(args.validation)
    eligible = [row for row in validation if row["messages"][2]["content"] not in train_code
                and row["messages"][1]["content"] not in train_prompts]
    selected = select_records(eligible, args.limit, 2026)
    if len(selected) != args.limit:
        raise ValueError(f"Only {len(selected)} non-overlapping records available")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        for row in selected:
            output.write(json.dumps(row, ensure_ascii=True) + "\n")
    print(json.dumps({
        "validation_records": len(validation),
        "excluded_exact_answer_or_prompt": len(validation) - len(eligible),
        "selected": len(selected),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "note": "Exact-match filtering only; semantic/template overlap can remain.",
    }, indent=2))


if __name__ == "__main__":
    main()
