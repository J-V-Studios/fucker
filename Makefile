PYTHON ?= python3

.PHONY: test corpus corpus-force validate train-balanced train-balanced-force

test:
	$(PYTHON) -m unittest discover -s tests -v

corpus:
	$(PYTHON) scripts/make_dataset.py

corpus-force:
	$(PYTHON) scripts/make_dataset.py --force

validate:
	$(PYTHON) scripts/validate_dataset.py

model-setup:
	bash model/setup.sh

model-prepare:
	model/.venv/bin/python model/prepare_data.py --input dataset/train_balanced.jsonl --output model/output/train_balanced.jsonl
	model/.venv/bin/python model/prepare_data.py --input dataset/validation.jsonl --output model/output/validation.jsonl
	model/.venv/bin/python model/prepare_data.py --input dataset/test.jsonl --output model/output/test.jsonl

model-train:
	model/.venv/bin/python model/train.py --train model/output/train_balanced.jsonl --validation model/output/validation.jsonl --output model/output/fucker-g1 --max-seq-length 512 --lora-r 32 --epochs 3

model-eval:
	model/.venv/bin/python model/evaluate.py --dataset dataset/test.jsonl --model model/output/fucker-g1-merged --output model/output/eval-test.json --candidates 8 --limit 100

model-merge:
	model/.venv/bin/python model/merge.py --adapter model/output/fucker-g1/adapter --output model/output/fucker-g1-merged

train-balanced:
	$(PYTHON) scripts/prepare_train.py

train-balanced-force:
	$(PYTHON) scripts/prepare_train.py --force
