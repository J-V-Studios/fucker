# Fucker model generation 1

Fucker is a Brainfuck-only specialized model built from `Qwen2.5-Coder-1.5B-Instruct` with 4-bit rank-32 LoRA. Training uses completion-only loss, no packing/padding-free, and an independent Tritium benchmark.

## Current measured status

The base model scored 0/45 on the overnight validation benchmark. The v2 adapter scored 20/45. The v5 adapter scored 22/45 on validation but tied v2 at 25/60 on test and 0/45 on challenge. It also regressed fixed-string output, so the promotion gate rejected it.

Training loss and eval loss are not promotion criteria. Promotion requires an independent benchmark improvement with no severe family regressions.

## Run a candidate

```bash
model/.venv/bin/python model/train_v2.py \
  --train dataset/v5/train_balanced.jsonl \
  --validation dataset/v5/validation.jsonl \
  --output model/output/fucker-v5-fresh \
  --epochs 3 --learning-rate 0.0001 --seed 3029 --eval-steps 500
```

## Evaluate a candidate

```bash
model/.venv/bin/python model/evaluate.py \
  --dataset dataset/v5/overnight-test-60.jsonl \
  --adapter model/output/fucker-v5-fresh/adapter \
  --interpreter /tmp/opencode/fucker-tritium-source/tritium/bfi.out \
  --output model/output/fucker-v5-fresh/test-evaluation.json \
  --candidates 1 --greedy --max-new-tokens 512 --seed 2026
```

## Compare promotion candidates

```bash
model/.venv/bin/python model/promotion.py \
  --candidate model/output/fucker-v5-fresh/test-evaluation.json \
  --baseline model/output/fucker-v2-completion/v5-test-evaluation.json \
  --candidate-name v5 --baseline-name v2
```

## Repair mode

```bash
model/.venv/bin/python model/repair.py \
  --adapter model/output/fucker-v5-fresh/adapter \
  --prompt 'Print the character ASCII 65.' \
  --bad-code '++++++.' \
  --expected 'A' \
  --interpreter /tmp/opencode/fucker-tritium-source/tritium/bfi.out
```

Repair mode sends the failing code/stdout/error to the model and re-executes generated repairs with Tritium.

## Model constraints

- Output is currently not reliable enough for deployment as a production Brainfuck compiler.
- The 4070 12 GB environment is for 1.5B/3B LoRA trials.
- 7B–70B teacher/student experiments require a larger GPU or remote cluster.
- Packing/padding-free must remain off unless flash attention is separately proven.
- Every promoted model requires a fresh Tritium benchmark with exact stdout, termination, and tape/boundary checks.
