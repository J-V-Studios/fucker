#!/usr/bin/env python3
"""Start training from a hardware profile without changing the verified corpus."""

import argparse
import subprocess
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / "model/.venv/bin/python"
TRAINER = ROOT / "model/train_v2.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("cpu", "4070", "24gb", "48gb", "80gb", "cluster"), default="4070")
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset/v6/train_balanced.jsonl")
    parser.add_argument("--validation", type=Path, default=ROOT / "dataset/v6/validation.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3029)
    args = parser.parse_args()

    if not PYTHON.is_file():
        parser.error("ML environment missing. Run ./install.sh 4070 first.")
    profile = yaml.safe_load((ROOT / "model/profiles.yaml").read_text())["profiles"][args.profile]

    if args.profile == "cpu":
        try:
            import torch
        except ImportError:
            parser.error("PyTorch is not installed")
    else:
        import shutil
        if shutil.which("nvidia-smi") is None:
            parser.error("NVIDIA GPU profile requested but nvidia-smi is unavailable")

    command = [
        str(PYTHON), str(TRAINER),
        "--train", str(args.dataset), "--validation", str(args.validation),
        "--output", str(args.output), "--epochs", str(profile["epochs"]),
        "--learning-rate", str(profile["learning_rate"]), "--seed", str(args.seed),
        "--max-length", str(profile["max_seq_length"]), "--lora-r", str(profile["rank"]),
        "--eval-steps", "500",
    ]
    print("Profile:", args.profile)
    print("Command:", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
