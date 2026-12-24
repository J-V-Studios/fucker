#!/usr/bin/env python3
"""Ask a selected Fucker candidate for Brainfuck; output is not verified."""

import argparse
import json
import sys
from pathlib import Path

from evaluate import extract_brainfuck
from train_v2 import BASE, REVISION

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = (
    "You are Fucker, an expert Brainfuck programmer. Respond only with valid "
    "Brainfuck code unless the user explicitly requests an explanation."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", help="request; omit for an interactive session")
    parser.add_argument("--report", type=Path, help="overnight report.json; defaults to newest completed run")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()
    reports = sorted((ROOT / "model/output").glob("overnight-*/report.json"), reverse=True)
    report_path = args.report or (reports[0] if reports else None)
    if report_path is None:
        parser.error("No overnight report found; supply --report")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["status"] != "complete" or not report["best"]:
        parser.error(f"Run is not complete or has no result: {report_path}")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        parser.error("CUDA GPU is required for 4-bit inference")
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, revision=REVISION, device_map={"": 0}, torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16,
                                               bnb_4bit_use_double_quant=True),
    )
    best = report["best"]
    if best["adapter"]:
        model = PeftModel.from_pretrained(model, best["adapter"])
    model.eval()
    print(f"Loaded {best['name']} (validation {best['passed']}/{best['records']}). Outputs are unverified.", file=sys.stderr)

    def generate(prompt):
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                return_tensors="pt").to(model.device)
        with torch.inference_mode():
            outputs = model.generate(inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     eos_token_id=[tokenizer.eos_token_id,
                                                   tokenizer.convert_tokens_to_ids("<|im_end|>")],
                                     pad_token_id=tokenizer.pad_token_id)
        text = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
        code = extract_brainfuck(text)
        if code:
            print(code, flush=True)
        else:
            print("No code-only Brainfuck answer produced.", file=sys.stderr)
            print(text, file=sys.stderr)

    if args.prompt:
        generate(args.prompt)
    else:
        print("Type a request; Ctrl-D exits.", file=sys.stderr)
        while True:
            try:
                prompt = input("Fucker> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if prompt:
                generate(prompt)


if __name__ == "__main__":
    main()
