# Fucker model generation 1

Fucker is a Brainfuck-only specialized model built from `Qwen2.5-Coder-1.5B-Instruct` with 4-bit rank-32 LoRA. Training uses completion-only loss, no packing/padding-free, and an independent Tritium benchmark.

## Current measured status

The base model scored 0/45 on the overnight validation benchmark. The v2 adapter scored 20/45. The v5 adapter scored 22/45 on validation but tied v2 at 25/60 on test and 0/45 on challenge. It also regressed fixed-string output, so the promotion gate rejected it.

Training loss and eval loss are not promotion criteria. Promotion requires an independent benchmark improvement with no severe family regressions.

## Install on any supported machine

```bash
./install.sh             # detects hardware automatically
./install.sh 4070        # 12 GB NVIDIA profile
./install.sh 24gb        # 3B/24 GB profile
./install.sh 48gb        # 7B/48 GB profile
./install.sh 80gb        # 14B/80 GB profile
./install.sh cluster     # 32B/cluster profile
./install.sh cpu         # CPU-only environment
```

## Hardware profile training

```bash
make train-profile PROFILE=4070 DATASET=dataset/v6/train_balanced.jsonl
```

Profile settings are in `model/profiles.yaml`. The default 4070 profile uses 1.5B NF4 rank-32 LoRA. Larger profiles require compatible GPU/cluster memory and can be slower.

## Hugging Face publishing

Create a token in environment, never in Git:

```bash
export HF_TOKEN='hf_...'
make publish-huggingface \
  REPO='J-V-Studios/fucker-v1' \
  MODEL_DIR='model/output/fucker-g1-clean-smoke-merged' \
  PROMOTION='model/output/overnight-20261224-054724/report.json' \
  PRIVATE_FLAG='--private'
```

Publishing refuses non-complete promotion reports. GitHub/Hugging Face credentials are never stored in the repository.

## GGUF export

```bash
make export-gguf \
  MERGED='model/output/fucker-g1-clean-smoke-merged' \
  OUT='model/output/fucker.gguf' \
  QUANT='q4_k_m'
```

llama.cpp is cloned only when `LLAMA_CPP_DIR` is not already configured.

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
