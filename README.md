# Fucker

Fucker is a local Brainfuck code-generation project built on a pinned instruction/coding base with parameter-efficient LoRA training and Tritium-verified evaluation.

## Repository status

This repository is in an experimental generation stage. Model quality is not implied by training or validation loss. Adapters are promoted only after independent Tritium benchmark results improve on a frozen suite.

## Quick start

```bash
./install.sh 4070
make test
make validate-v6
make train-v6
make eval-v6
```

Supported installers:

```bash
./install.sh 4070
./install.sh 24gb
./install.sh 48gb
./install.sh 80gb
./install.sh cluster
./install.sh cpu
```

## Canonical data

Use only the v6 corpus and benchmark assets in normal workflows:

- `dataset/v6/train.jsonl`
- `dataset/v6/train_balanced.jsonl`
- `dataset/v6/validation.jsonl`
- `dataset/v6/test.jsonl`
- `dataset/v6/challenge.jsonl`
- `dataset/v6/manifest.json`

Each record has a system/user/assistant chat shape, a prompt-family label, and executable test cases. Model training should use `train.jsonl` or `train_balanced.jsonl`. Challenge data is evaluation-only.

## Generator

The canonical source entry point is:

```bash
make corpus-v6
make validate-v6
make balanced-v6
```

Legacy dataset directories and old scripts are being retired. Do not train from or publish benchmark/challenge records unless they are explicitly marked for evaluation.

## Training

The 4070 profile uses a 1.5B coding base, 4-bit QLoRA, rank 32, completion-only loss, and no packing/padding-free mode.

```bash
make train-v6
```

Larger hardware profiles are available through:

```bash
make train-profile PROFILE=24gb DATASET=dataset/v6/train_balanced.jsonl
make train-profile PROFILE=48gb DATASET=dataset/v6/train_balanced.jsonl
make train-profile PROFILE=80gb DATASET=dataset/v6/train_balanced.jsonl
make train-profile PROFILE=cluster DATASET=dataset/v6/train.jsonl
```

## Evaluation

```bash
make eval-v6
make promotion-check
```

A model is not promoted because it has lower loss. Promotion requires an independent benchmark improvement and no severe family regressions.

## Publishing

Set credentials outside Git:

```bash
export HF_TOKEN='hf_...'
make publish-huggingface \
  REPO='J-V-Studios/fucker-v1' \
  MODEL_DIR='model/output/fucker-v6-fresh/adapter' \
  PROMOTION='model/output/fucker-v6-fresh/promotion.json' \
  PRIVATE_FLAG='--private'
```

## GGUF

```bash
make export-gguf \
  MERGED='model/output/fucker-g1-clean-smoke-merged' \
  OUT='model/output/fucker.gguf' \
  QUANT='q4_k_m'
```

## Repository layout

- `scripts/`: corpus generation and validation
- `tests/`: corpus/model harness tests
- `dataset/v6/`: canonical corpus
- `model/`: training, evaluation, repair, merge, export, and publishing
- `examples/`: small checked Brainfuck examples
- `install.sh`: hardware-aware installation
- `.github/workflows/`: repository automation

Generated model outputs, `.venv`, checkpoints, and caches are intentionally ignored by Git.
