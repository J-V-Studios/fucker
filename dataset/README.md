# Fucker datasets

Use `v6/` as the canonical dataset until a newer promoted revision is published.

## Files

- `v6/train.jsonl`: canonical training records
- `v6/train_balanced.jsonl`: family-capped training view
- `v6/validation.jsonl`: unseen parameters for trained families
- `v6/test.jsonl`: independent test parameters
- `v6/challenge.jsonl`: held-out challenge families; never train on this file
- `v6/manifest.json`: counts, splits, provenance, and verification metadata
- `v6/overnight-test-60.jsonl`: frozen benchmark subset used for candidate comparison

## Rules

- Every assistant response must contain only Brainfuck commands for code-only records.
- Every record must have explicit stdin/stdout test cases.
- A record is admitted only after Tritium verification.
- Challenge records must not enter train/validation/test data.
- Old dataset revisions are retained outside Git for evidence; they are not canonical.

Regenerate with:

```bash
make corpus-v6
make validate-v6
make balanced-v6
```
