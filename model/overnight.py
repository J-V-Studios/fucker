#!/usr/bin/env python3
"""Run a bounded series of independent QLoRA experiments and compare them."""

import argparse
import datetime as dt
import json
import os
import select
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / "model/.venv/bin/python"
BENCHMARK = ROOT / "dataset/v3/overnight-validation.jsonl"
TRITIUM = Path("/tmp/opencode/fucker-tritium-source/tritium/bfi.out")
PREVIOUS = ROOT / "model/output/fucker-v2-completion"


def wait_for_previous(pid):
    if not pid:
        return
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
        except FileNotFoundError:
            return
        if b"train_v2.py" not in command or b"fucker-v2-completion" not in command:
            raise RuntimeError(f"PID {pid} is not the expected existing training process")
        print(f"Waiting for existing training PID {pid} to finish", flush=True)
        select.select([fd], [], [])
    finally:
        os.close(fd)


def run(command, log):
    print("Running:", " ".join(str(c) for c in command), flush=True)
    with log.open("x", encoding="utf-8") as output:
        subprocess.run([str(c) for c in command], cwd=ROOT, stdout=output,
                       stderr=subprocess.STDOUT, check=True)


def evaluate(name, adapter, directory):
    if not os.access(TRITIUM, os.X_OK):
        raise RuntimeError(f"Tritium missing: {TRITIUM}; refusing to silently switch interpreters")
    result = directory / f"{name}-evaluation.json"
    command = [PYTHON, ROOT / "model/evaluate.py", "--dataset", BENCHMARK,
               "--interpreter", TRITIUM, "--output", result, "--candidates", "1",
               "--greedy", "--max-new-tokens", "512", "--seed", "2026"]
    if adapter is not None:
        command.extend(["--adapter", adapter])
    run(command, directory / f"{name}-evaluation.log")
    data = json.loads(result.read_text(encoding="utf-8"))
    return {"name": name, "adapter": str(adapter) if adapter else None,
            "passed": data["passed"], "records": data["records"],
            "pass_rate": data["pass_rate"], "evaluation": str(result)}


def write_report(directory, results, errors, status):
    # Prefer the base in a tie; training is not automatically considered better.
    best = max(results, key=lambda x: x["passed"]) if results else None
    report = {"status": status, "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "benchmark": str(BENCHMARK),
              "benchmark_limitations": "45 validation prompts; exact-answer overlap excluded; semantic overlap remains; not a final test",
              "selection": "highest number of solved prompts; one greedy candidate; 512-token generation cap; base wins ties",
              "candidates": results, "errors": errors, "best": best}
    target = directory / "report.json"
    temp = directory / "report.json.tmp"
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    results = []
    errors = []
    write_report(directory, results, errors, "waiting")
    try:
        wait_for_previous(args.wait_pid)
        if shutil.disk_usage(ROOT).free < 15 * 1024**3:
            raise RuntimeError("Less than 15 GiB free; refusing further training")
        write_report(directory, results, errors, "evaluating baseline")
        results.append(evaluate("base", None, directory))
        if (PREVIOUS / "run.json").is_file() and (PREVIOUS / "adapter/adapter_model.safetensors").is_file():
            results.append(evaluate("v2-balanced", PREVIOUS / "adapter", directory))
        else:
            errors.append("Existing v2 run did not finish with a complete adapter and metadata")
        write_report(directory, results, errors, "training candidates")
        experiments = [
            ("v3-balanced-3ep", "dataset/v3/train_balanced.jsonl", "3", "0.0001", "2026"),
            ("v3-full-1ep", "dataset/v3/train.jsonl", "1", "0.0001", "2027"),
            ("v3-balanced-5ep", "dataset/v3/train_balanced.jsonl", "5", "0.00008", "2028"),
        ]
        for name, train_data, epochs, rate, seed in experiments:
            if shutil.disk_usage(ROOT).free < 15 * 1024**3:
                raise RuntimeError("Less than 15 GiB free; stopping safely")
            output = directory / name
            run([PYTHON, ROOT / "model/train_v2.py", "--train", ROOT / train_data,
                 "--validation", ROOT / "dataset/v3/validation.jsonl", "--output", output,
                 "--epochs", epochs, "--learning-rate", rate, "--seed", seed,
                 "--eval-steps", "500"], directory / f"{name}-training.log")
            results.append(evaluate(name, output / "adapter", directory))
            write_report(directory, results, errors, "training candidates")
        write_report(directory, results, errors, "complete")
    except Exception as error:
        errors.append(f"{type(error).__name__}: {error}")
        write_report(directory, results, errors, "failed")
        traceback.print_exc()
        raise
    print(f"Overnight report: {directory / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
