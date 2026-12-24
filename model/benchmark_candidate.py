#!/usr/bin/env python3
"""Benchmark a candidate against the selected v2/v5/v6 adapters with the same prompts."""

import argparse
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    command = [
        "model/.venv/bin/python", "model/evaluate.py",
        "--dataset", str(args.benchmark), "--adapter", str(args.candidate),
        "--interpreter", "/tmp/opencode/fucker-tritium-source/tritium/bfi.out",
        "--output", str(args.output), "--candidates", "8", "--greedy",
        "--max-new-tokens", "512", "--seed", "3031",
    ]
    if args.limit:
        command.extend(["--limit", str(args.limit)])
    subprocess.run(command, cwd=Path(__file__).resolve().parents[1], check=True)


if __name__ == "__main__":
    main()
