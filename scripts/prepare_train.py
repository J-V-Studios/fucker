#!/usr/bin/env python3
"""Create a deterministic family-capped SFT view from train.jsonl."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_dataset import CHALLENGE_FAMILIES, write_file  # noqa: E402


def key(record: dict) -> bytes:
    user_prompt = record["messages"][1]["content"]
    return hashlib.sha256(
        f"{record['family']}\0{record['category']}\0{user_prompt}".encode("utf-8")
    ).digest()


def prepare(records: list[dict], max_per_family: int) -> tuple[list[dict], dict]:
    if max_per_family < 1:
        raise ValueError("max_per_family must be positive")

    grouped = defaultdict(list)
    for record in records:
        if "family" not in record:
            raise ValueError("Training record is missing its family label")
        if record["family"] in CHALLENGE_FAMILIES:
            raise ValueError(f"Evaluation-only family leaked into training input: {record['family']}")
        grouped[record["family"]].append(record)

    selected = []
    source_counts = Counter()
    selected_counts = Counter()
    for family, family_records in grouped.items():
        source_counts[family] = len(family_records)
        chosen = sorted(family_records, key=key)[:max_per_family]
        selected.extend(chosen)
        selected_counts[family] = len(chosen)

    selected.sort(key=lambda record: (record["family"], key(record)))
    metadata = {
        "schema_version": 1,
        "source": "train.jsonl only; validation, test, challenge are excluded",
        "max_per_family": max_per_family,
        "records_total": len(selected),
        "source_records_by_family": dict(sorted(source_counts.items())),
        "selected_records_by_family": dict(sorted(selected_counts.items())),
        "sampling": "stable SHA-256 order within each family; no oversampling",
    }
    return selected, metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "dataset" / "train_balanced.jsonl")
    parser.add_argument("--max-per-family", type=int, default=500)
    parser.add_argument("--force", action="store_true", help="replace derived output files")
    args = parser.parse_args()

    source = args.dataset_dir.expanduser() / "train.jsonl"
    output = args.output.expanduser()
    manifest_path = output.with_name(output.stem + ".manifest.json")
    existing = [path for path in (output, manifest_path) if path.exists()]
    if existing and not args.force:
        parser.error(
            "Balanced output already exists: "
            + ", ".join(str(path) for path in existing)
            + ". Use --force to replace it."
        )

    records = [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected, manifest = prepare(records, args.max_per_family)
    manifest["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    output_text = "".join(json.dumps(record, ensure_ascii=True) + "\n" for record in selected)
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    write_file(output, output_text, force=args.force)
    write_file(manifest_path, manifest_text, force=args.force)
    print(f"Wrote {len(selected)} family-capped training records to {output}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
