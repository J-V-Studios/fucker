#!/usr/bin/env python3
"""Download and briefly generate with the pinned base model."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"

print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0))
tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    BASE,
    revision=REVISION,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
messages = [
    {"role": "system", "content": "You are Fucker, an expert Brainfuck programmer. Respond only with valid Brainfuck code."},
    {"role": "user", "content": 'Print the character "A" (ASCII 65).' },
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=128, do_sample=False, repetition_penalty=1.05)
response = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
print("Response:", response)
print("VRAM allocated MB:", round(torch.cuda.memory_allocated() / 1024 / 1024, 1))
