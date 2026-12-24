#!/usr/bin/env python3
"""Generate Brainfuck candidates and verify them with Tritium or a local fallback."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

SYSTEM_PROMPT = (
    "You are Fucker, an expert Brainfuck programmer. Respond only with valid "
    "Brainfuck code unless the user explicitly requests explanation."
)


def fallback_bf(code: str, input_data: str, tape_size: int = 30000,
                max_steps: int = 1_000_000, max_output: int = 65536) -> str:
    """Run bounded 8-bit Brainfuck; EOF leaves the current cell unchanged."""
    if not code or set(code) - set("><+-.,[]"):
        raise ValueError("empty or invalid Brainfuck code")
    stack = []
    jumps = {}
    for pos, command in enumerate(code):
        if command == "[":
            stack.append(pos)
        elif command == "]":
            if not stack:
                raise ValueError("unmatched closing bracket")
            other = stack.pop()
            jumps[other] = pos
            jumps[pos] = other
    if stack:
        raise ValueError("unmatched opening bracket")
    tape = bytearray(tape_size)
    pointer = instruction = input_index = steps = 0
    output = bytearray()
    input_bytes = input_data.encode("latin-1")
    while instruction < len(code):
        steps += 1
        if steps > max_steps:
            raise TimeoutError("Brainfuck step limit exceeded")
        command = code[instruction]
        if command == ">":
            pointer += 1
            if pointer >= tape_size:
                raise ValueError("tape pointer exceeded right boundary")
        elif command == "<":
            pointer -= 1
            if pointer < 0:
                raise ValueError("tape pointer exceeded left boundary")
        elif command == "+":
            tape[pointer] = (tape[pointer] + 1) % 256
        elif command == "-":
            tape[pointer] = (tape[pointer] - 1) % 256
        elif command == ".":
            if len(output) >= max_output:
                raise ValueError("output limit exceeded")
            output.append(tape[pointer])
        elif command == ",":
            if input_index < len(input_bytes):
                tape[pointer] = input_bytes[input_index]
                input_index += 1
        elif command == "[" and not tape[pointer]:
            instruction = jumps[instruction]
        elif command == "]" and tape[pointer]:
            instruction = jumps[instruction]
        instruction += 1
    return output.decode("latin-1")


def run_bf(code: str, stdin: str, interpreter: Path, timeout: int = 5) -> tuple[int, str, str]:
    # First enforce syntax, tape, execution and output limits; do not let an
    # untrusted candidate flood a subprocess pipe or run without bounds.
    try:
        fallback_output = fallback_bf(code, stdin)
    except Exception as error:
        return 1, "", str(error)
    if interpreter.is_file():
        with tempfile.NamedTemporaryFile("w", suffix=".bf", encoding="ascii") as source:
            source.write(code)
            source.flush()
            try:
                result = subprocess.run(
                    [str(interpreter), "-b", source.name],
                    input=stdin.encode("latin-1"),
                    capture_output=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                return 124, "", "timeout"
        return (
            result.returncode,
            result.stdout.decode("latin-1"),
            result.stderr.decode("utf-8", errors="replace"),
        )
    return 0, fallback_output, ""


def extract_brainfuck(text: str) -> str:
    text = text.strip()
    match = re.fullmatch(r"```(?:brainfuck|bf)?\s*\n([><+\-.,\[\]\s]+)\n?```", text, re.IGNORECASE)
    if match:
        text = match.group(1).strip()
    code = "".join(text.split())
    return code if code and not (set(code) - set("><+-.,[]")) else ""


def select_records(records: list[dict], limit: int | None, seed: int) -> list[dict]:
    """Deterministically sample across categories, not file order."""
    groups = defaultdict(list)
    for record in records:
        groups[record["category"]].append(record)
    for category, group in groups.items():
        group.sort(key=lambda r: hashlib.sha256(
            f"{seed}\0{category}\0{r['messages'][1]['content']}".encode("utf-8")
        ).digest())
    selected = []
    categories = sorted(groups)
    while categories and (limit is None or len(selected) < limit):
        next_categories = []
        for category in categories:
            if limit is not None and len(selected) >= limit:
                break
            selected.append(groups[category].pop())
            if groups[category]:
                next_categories.append(category)
        categories = next_categories
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--base", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--revision", default="2e1fd397ee46e1388853d2af2c993145b0f1098a")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--interpreter", type=Path, default=Path("/tmp/brainfuck-tools/tritium/bfi.out"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--candidates", type=int, default=1)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise SystemExit("Missing ML dependencies. Install model/requirements-cuda.txt.") from error

    if args.candidates < 1 or (args.greedy and args.candidates != 1):
        parser.error("--candidates must be positive; greedy decoding requires one candidate")
    if args.output.exists():
        parser.error(f"Refusing to overwrite existing results: {args.output}")
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base, revision=args.revision, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        revision=args.revision,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    records = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = select_records(records, args.limit, args.seed)

    results = []
    passed = 0
    for index, record in enumerate(records, 1):
        prompt = record["messages"][1]["content"]
        chat = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        rendered = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            do_sample=not args.greedy,
            temperature=0.2 if not args.greedy else None,
            top_p=0.9 if not args.greedy else None,
            repetition_penalty=1.0,
            max_new_tokens=args.max_new_tokens,
            num_return_sequences=args.candidates,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

        candidate_results = []
        solved = False
        for sequence in outputs:
            text = tokenizer.decode(sequence[inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
            code = extract_brainfuck(text)
            case_passes = 0
            for case in record["test_cases"]:
                if not code:
                    break
                rc, stdout, stderr = run_bf(code, case["stdin"], args.interpreter)
                if rc == 0 and stdout == case["expected_stdout"]:
                    case_passes += 1
                else:
                    break
            candidate_results.append({
                "code": code,
                "passing_cases": case_passes,
                "total_cases": len(record["test_cases"]),
            })
            if case_passes == len(record["test_cases"]):
                solved = True
        if solved:
            passed += 1
        results.append({
            "index": index,
            "category": record.get("category", "general"),
            "family": record.get("family", "general"),
            "prompt": prompt,
            "passed": solved,
            "candidates": candidate_results,
        })
        if index % 10 == 0:
            print(f"Evaluated {index}/{len(records)}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "records": len(results),
        "passed": passed,
        "pass_rate": passed / len(results) if results else 0.0,
        "candidates_per_prompt": args.candidates,
        "seed": args.seed,
        "selection": "deterministic category-stratified round robin",
        "interpreter": str(args.interpreter) if args.interpreter.is_file() else "bounded Python fallback",
        "adapter": str(args.adapter) if args.adapter else None,
        "results": results,
    }
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("records", "passed", "pass_rate")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
