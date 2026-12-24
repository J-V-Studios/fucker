#!/usr/bin/env python3
"""Convert Fucker chat JSONL into TRL text records."""

import argparse
import json
from pathlib import Path


def load_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def apply_chat_template(record: dict) -> str:
    messages = record["messages"]
    system = messages[0]["content"]
    user = messages[1]["content"]
    assistant = messages[2]["content"]
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant}<|im_end|>"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = load_records(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for record in records:
            prepared = {
                "text": apply_chat_template(record),
            }
            output.write(json.dumps(prepared, ensure_ascii=False) + "\n")
    print(f"Prepared {len(records)} records from {args.input} -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
