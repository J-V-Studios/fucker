#!/usr/bin/env python3
"""Merge a Fucker LoRA adapter into the base model."""

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--revision", default="2e1fd397ee46e1388853d2af2c993145b0f1098a")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise SystemExit("Missing ML dependencies. Install model/requirements-cuda.txt.") from error

    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"Refusing to overwrite merged model: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.base, revision=args.revision, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        revision=args.revision,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(args.output, safe_serialization=True)
    tokenizer.save_pretrained(args.output)
    metadata = {
        "base_model": args.base,
        "base_revision": args.revision,
        "adapter": str(args.adapter),
        "dtype": "float16",
        "standalone": True,
    }
    (args.output / "fucker_merge.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Merged model saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
