#!/usr/bin/env python3
"""Independently validate generated JSONL records with the local Tritium VM."""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_dataset import (
    CHALLENGE_FAMILIES,
    CHALLENGE_SPLIT,
    DEFAULT_INTERPRETER,
    OUTPUT_SPLITS,
    SPLITS,
    TRAIN_ONLY_FAMILIES,
    run_bf,
)  # noqa: E402


def validate(dataset_dir: Path, interpreter: Path) -> tuple[int, int]:
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    seen_prompts = set()
    split_counts = Counter()
    category_split_counts = Counter()
    family_split_counts = Counter()
    families_by_split = {split: set() for split in OUTPUT_SPLITS}
    total_records = 0
    total_cases = 0
    observed_sources = set()

    for split in OUTPUT_SPLITS:
        path = dataset_dir / f"{split}.jsonl"
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not rows:
            raise ValueError(f"Dataset split is empty: {path}")

        for line_number, record in enumerate(rows, 1):
            total_records += 1
            category = record["category"]
            family = record["family"]
            if (family in CHALLENGE_FAMILIES) != (split == CHALLENGE_SPLIT):
                raise ValueError(
                    f"Held-out family {family!r} is in the wrong split at {path}:{line_number}"
                )
            if family in TRAIN_ONLY_FAMILIES and split != "train":
                raise ValueError(
                    f"Train-only family {family!r} is outside train at {path}:{line_number}"
                )
            families_by_split[split].add(family)
            messages = record["messages"]
            if [message["role"] for message in messages] != ["system", "user", "assistant"]:
                raise ValueError(f"Bad message roles at {path}:{line_number}")

            prompt = messages[1]["content"]
            code = messages[2]["content"]
            if not code or set(code) - set("><+-.,[]"):
                raise ValueError(f"Non-Brainfuck response at {path}:{line_number}")
            key = (category, prompt)
            if key in seen_prompts:
                raise ValueError(f"Duplicate prompt in corpus: {prompt!r}")
            seen_prompts.add(key)

            if "provenance" in record:
                provenance = record["provenance"]
                if not isinstance(provenance, dict) or "url" not in provenance:
                    raise ValueError(f"Malformed provenance at {path}:{line_number}")
                observed_sources.add(provenance["url"])
            cases = record.get("test_cases", [])
            if not cases:
                raise ValueError(f"Record has no test cases at {path}:{line_number}")
            for case in cases:
                total_cases += 1
                expected = case["expected_stdout"]
                if case.get("verified_stdout") != expected:
                    raise ValueError(f"Stored expected/verified outputs differ at {path}:{line_number}")
                actual = run_bf(interpreter, code, case["stdin"])
                if actual != expected:
                    raise ValueError(
                        f"Tritium mismatch at {path}:{line_number}: "
                        f"expected {expected!r}, got {actual!r}"
                    )

            split_counts[split] += 1
            category_split_counts[(category, split)] += 1
            family_split_counts[(family, split)] += 1

    expected_splits = manifest["records_by_split"]
    expected_categories = manifest["records_by_category"]
    expected_category_splits = manifest["records_by_category_and_split"]
    if total_records != manifest["records_total"]:
        raise ValueError("Manifest record total does not match the JSONL files")
    if total_cases != manifest["verified_test_cases"]:
        raise ValueError("Manifest execution-case total does not match the JSONL files")
    if dict(split_counts) != expected_splits:
        raise ValueError("Manifest split counts do not match the JSONL files")

    observed_categories = {category for category, _ in category_split_counts}
    if observed_categories != set(expected_categories):
        raise ValueError("Manifest categories do not match the JSONL files")
    for category, expected_total in expected_categories.items():
        actual_total = sum(category_split_counts[(category, split)] for split in OUTPUT_SPLITS)
        if actual_total != expected_total:
            raise ValueError(f"Manifest category count mismatch: {category}")
        if {
            split: category_split_counts[(category, split)] for split in OUTPUT_SPLITS
        } != expected_category_splits[category]:
            raise ValueError(f"Manifest category/split count mismatch: {category}")
    expected_families = manifest["records_by_family"]
    expected_family_splits = manifest["records_by_family_and_split"]
    observed_families = {family for family, _ in family_split_counts}
    if observed_families != set(expected_families):
        raise ValueError("Manifest families do not match the JSONL files")
    for family, expected_total in expected_families.items():
        actual_total = sum(family_split_counts[(family, split)] for split in OUTPUT_SPLITS)
        if actual_total != expected_total:
            raise ValueError(f"Manifest family count mismatch: {family}")
        if {
            split: family_split_counts[(family, split)] for split in OUTPUT_SPLITS
        } != expected_family_splits[family]:
            raise ValueError(f"Manifest family/split count mismatch: {family}")

    if set(manifest.get("challenge_families", [])) != set(CHALLENGE_FAMILIES):
        raise ValueError("Manifest challenge-family declaration is incorrect")
    if set(manifest.get("train_only_families", [])) != set(TRAIN_ONLY_FAMILIES):
        raise ValueError("Manifest train-only-family declaration is incorrect")
    if not TRAIN_ONLY_FAMILIES <= families_by_split["train"]:
        raise ValueError("Some train-only families are absent from train")
    if families_by_split[CHALLENGE_SPLIT] != set(CHALLENGE_FAMILIES):
        raise ValueError("Challenge split does not contain exactly the declared families")
    regular_families = set().union(*(families_by_split[split] for split in SPLITS))
    if regular_families & families_by_split[CHALLENGE_SPLIT]:
        raise ValueError("A held-out challenge family leaked into a regular split")
    if observed_sources:
        if observed_sources != set(manifest.get("external_sources", [])):
            raise ValueError("Manifest external-source list does not match record provenance")
    elif manifest.get("external_sources", []) != []:
        raise ValueError("Manifest external-source list does not match record provenance")

    return total_records, total_cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "dataset")
    parser.add_argument(
        "--interpreter", type=Path,
        default=Path(os.environ.get("BRAINFUCK_INTERPRETER", DEFAULT_INTERPRETER)),
    )
    args = parser.parse_args()
    dataset_dir = args.dataset_dir.expanduser()
    interpreter = args.interpreter.expanduser().resolve()
    if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        parser.error(f"Tritium interpreter is missing or not executable: {interpreter}")

    records, cases = validate(dataset_dir, interpreter)
    print(f"Validated {records} records and {cases} Tritium executions in {dataset_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
