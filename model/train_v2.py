#!/usr/bin/env python3
"""Train a fresh QLoRA adapter on assistant completions only."""

import argparse
import hashlib
import json
from pathlib import Path

BASE = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"


def load_examples(path):
    examples = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            record = json.loads(line)
            messages = record["messages"]
            if [m["role"] for m in messages] != ["system", "user", "assistant"]:
                raise ValueError(f"Invalid message roles in {path}:{number}")
            examples.append({"prompt": messages[:2], "completion": messages[2:]})
    if not examples:
        raise ValueError(f"No examples in {path}")
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int)
    parser.add_argument("--eval-steps", type=int, default=100)
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"Output directory is not empty: {args.output}")
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    train, validation = load_examples(args.train), load_examples(args.validation)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    for name, examples in (("train", train), ("validation", validation)):
        lengths = []
        for example in examples:
            prompt = tokenizer.apply_chat_template(example["prompt"], tokenize=True, add_generation_prompt=True)
            whole = tokenizer.apply_chat_template(example["prompt"] + example["completion"], tokenize=True)
            if whole[:len(prompt)] != prompt:
                raise ValueError(f"{name} prompt is not a token prefix of its completion")
            lengths.append(len(whole))
        print(f"{name}: {len(lengths)} examples, max={max(lengths)}, over {args.max_length}={sum(n > args.max_length for n in lengths)}", flush=True)
        if max(lengths) > args.max_length:
            raise ValueError(f"Refusing to truncate {name} examples")

    from transformers import set_seed
    set_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, revision=REVISION, device_map={"": 0}, torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_alpha = args.lora_alpha or args.lora_r * 2
    lora = LoraConfig(r=args.lora_r, lora_alpha=lora_alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    config = SFTConfig(
        output_dir=str(args.output), num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.learning_rate, per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=8, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        warmup_ratio=0.03, lr_scheduler_type="cosine", bf16=True,
        optim="paged_adamw_8bit", logging_steps=10, save_steps=100,
        eval_steps=args.eval_steps, eval_strategy="steps", save_total_limit=None,
        max_length=args.max_length, packing=False, eval_packing=False, padding_free=False,
        completion_only_loss=True, seed=args.seed, report_to="none",
    )
    trainer = SFTTrainer(model=model, processing_class=tokenizer, peft_config=lora,
                         train_dataset=Dataset.from_list(train),
                         eval_dataset=Dataset.from_list(validation), args=config)
    # Confirm the actual collator masks prompt tokens before consuming GPU time.
    batch = next(iter(trainer.get_train_dataloader()))
    assert (batch["labels"] == -100).any() and (batch["labels"] != -100).any()
    print(f"Completion-only loss confirmed; planned optimizer steps: {trainer.state.max_steps or 'computed at train start'}", flush=True)
    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    metadata = {
        "base_model": BASE, "revision": REVISION,
        "train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
        "validation_sha256": hashlib.sha256(args.validation.read_bytes()).hexdigest(),
        "steps": trainer.state.global_step, "eval_loss": metrics["eval_loss"],
        "epochs": args.epochs, "learning_rate": args.learning_rate, "seed": args.seed,
        "lora_r": args.lora_r, "lora_alpha": lora_alpha,
        "packing": False, "padding_free": False, "completion_only_loss": True,
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
