#!/usr/bin/env python3
"""Ask Fucker for a repair after Tritium or syntax failure; verify output."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

BASE = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"


def run_bf(code, stdin, interpreter):
    with tempfile.NamedTemporaryFile("w", suffix=".bf", encoding="ascii") as source:
        source.write(code)
        source.flush()
        try:
            result = subprocess.run([str(interpreter), "-b", source.name], input=stdin.encode("latin-1"),
                                    capture_output=True, timeout=5)
        except subprocess.TimeoutExpired:
            return 124, "", "timeout"
    return result.returncode, result.stdout.decode("latin-1"), result.stderr.decode("utf-8", errors="replace")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--bad-code", required=True)
    parser.add_argument("--stdin", default="")
    parser.add_argument("--expected", required=True)
    parser.add_argument("--interpreter", type=Path, default=Path("/tmp/opencode/fucker-tritium-source/tritium/bfi.out"))
    parser.add_argument("--candidates", type=int, default=8)
    args = parser.parse_args()

    rc, stdout, stderr = run_bf(args.bad_code, args.stdin, args.interpreter)
    feedback = (
        f"Repair this Brainfuck program. User request: {args.prompt}\n"
        f"Bad code: {args.bad_code}\n"
        f"Stated stdin: {args.stdin!r}\n"
        f"Returned status: {rc}, stdout: {stdout!r}, stderr: {stderr.strip()}\n"
        f"Required stdout: {args.expected!r}\n"
        "Return only valid Brainfuck commands, no prose or code fence."
    )

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=REVISION, dtype=torch.bfloat16,
                                                device_map={"": 0}, trust_remote_code=True)
    model = PeftModel.from_pretrained(model, args.adapter)
    messages = [{"role": "system", "content": "You repair Brainfuck programs. Return only Brainfuck commands."},
                {"role": "user", "content": feedback}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, do_sample=True, temperature=0.2, top_p=0.9,
                             max_new_tokens=1024, num_return_sequences=args.candidates,
                             pad_token_id=tokenizer.pad_token_id,
                             eos_token_id=tokenizer.eos_token_id)
    candidates=[]
    solved=False
    for sequence in outputs:
        response=tokenizer.decode(sequence[inputs["input_ids"].shape[-1]:],skip_special_tokens=True)
        code="".join(ch for ch in response if ch in set("><+-.,[]"))
        rc2,out2,err2=run_bf(code,args.stdin,args.interpreter)
        passed=(rc2==0 and out2==args.expected)
        candidates.append({"code":code,"passed":passed,"stdout":out2,"stderr":err2})
        solved |= passed
    print(json.dumps({"solved":solved,"candidates":candidates},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
