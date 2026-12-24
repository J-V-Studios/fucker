# Fucker

## Automatic installation

```bash
./install.sh              # detect hardware
./install.sh 4070         # 12 GB NVIDIA profile
./install.sh 24gb         # 24 GB profile
./install.sh 48gb         # 48 GB profile
./install.sh 80gb         # 80 GB profile
./install.sh cluster      # larger remote/cluster profile
./install.sh cpu          # CPU-only profile
```

## Hardware profile training

```bash
make train-profile PROFILE=4070 DATASET=dataset/v6/train_balanced.jsonl
```

## Hugging Face publishing

Set the token outside Git:

```bash
export HF_TOKEN='hf_...'
make publish-huggingface \
  REPO='J-V-Studios/fucker-v1' \
  MODEL_DIR='model/output/fucker-v5-fresh/adapter' \
  PROMOTION='model/output/overnight-20261224-054724/report.json' \
  PRIVATE_FLAG='--private'
```

Publishing is gated by a complete promotion report and dry-runnable before network access.


Fucker is a Brainfuck-only programming model project. This repository currently builds and validates its training corpus; model training and inference are not wired up yet.

## Corpus format

`dataset/manifest.json` is the source of truth for record counts, categories, and split sizes. Each JSONL record contains:

- `messages`: system, user, and assistant turns. Assistant content is Brainfuck only.
- `category` and `family`: broad task category and precise program family.
- `test_cases`: Latin-1 strings mapping one character to one byte, with expected and interpreter-verified output.
- optional `provenance`: source/license metadata for externally sourced programs.

Training code should consume `messages` from `train.jsonl` only. Do not feed `test_cases` or provenance into the model context. `validation.jsonl` and `test.jsonl` are parameter-level holdouts. `challenge.jsonl` holds out complete program families (including palindrome, raw-product fold, line reversal, raw array sums/prefix sums, copy, and move patterns) and must remain evaluation-only. The one-shot factorial, Fibonacci, and FizzBuzz exemplars are kept in train and listed under the manifest's `train_only_families`. Use `make train-balanced` to derive `train_balanced.jsonl` (up to 500 examples per family by default) when the large generated families would otherwise dominate updates. The derived manifest records its source hash; regenerate this view after changing the main corpus.

The corpus uses Tritium with `-b` (8-bit wrapping cells) and binary I/O. Latin-1 serialization preserves all byte values. Each program is checked for valid commands, balanced brackets, termination under a timeout, and exact output.

## Development setup

Requirements: Python 3.10+ and Tritium's `bfi.out`. No third-party Python packages are required. Tritium is not vendored; the default path is `/tmp/brainfuck-tools/tritium/bfi.out`. Set `BRAINFUCK_INTERPRETER` if it is elsewhere.

```sh
make test
make corpus                 # refuses to overwrite existing data
make corpus-force           # intentionally regenerates dataset/
make validate               # executes every stored test case again
make train-balanced         # derives a 500-record-per-family train view
make train-balanced-force   # intentionally replaces that derived view
```

Direct equivalents:

```sh
python3 -m unittest discover -s tests -v
python3 scripts/make_dataset.py
python3 scripts/make_dataset.py --force
python3 scripts/validate_dataset.py
```

For a different output location, pass `--output-dir` to the generator and `--dataset-dir` to the validator.

## Repository map

- `scripts/make_dataset.py`: canonical deterministic corpus generator; verifies records with Tritium before writing.
- `scripts/validate_dataset.py`: checks artifacts, manifest consistency, schema, family holdouts, and reruns all test cases.
- `scripts/prepare_train.py`: creates an optional deterministic family-capped view using only `train.jsonl`.
- `tests/test_dataset.py`: fast regression tests for BF syntax and key algorithm examples.
- `examples/fizzbuzz_1_100.bf`: code-only FizzBuzz sample; source/license are recorded in the dataset.
- `gen.py` and `generate_data.py`: deprecated compatibility wrappers forwarding to the canonical generator.
- `bf_verify.py`: retained `verify()` compatibility helper backed by Tritium.

The corpus currently includes parameter sweeps for constants, strings, loops, byte I/O and transformations; raw-byte arithmetic and prefix sums over inputs up to 128 bytes; modulo/equality/zero conditionals; variable-length line echo/reversal; fixed-length palindrome checks up to 64 bytes; raw-byte cumulative products; factorial; Fibonacci; and FizzBuzz 1–100.

`dataset/v2/` is a separately preserved, Tritium-verified corpus revision. It fixes a read-one-character label and sum overflow descriptions, and adds general byte equality, two-digit parsing, and line-length tasks. See `model/README.md` for the experimental training and evaluation path.

This is a substantial foundation, not a completeness claim. It still contains many synthetic parameter-sweep examples and needs more independently useful algorithm families—especially multi-step arithmetic, comparison, and string-processing tasks—before it should be treated as sufficient for a high-performing model. Add each new family with explicit input assumptions and multiple boundary/edge test cases.
