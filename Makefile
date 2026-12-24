PYTHON ?= python3
PROFILE ?= 4070
DATASET ?= dataset/v6/train_balanced.jsonl
MERGED ?= model/output/fucker-g1-clean-smoke-merged
OUT ?= model/output/fucker.gguf
QUANT ?= q4_k_m
REPO ?= J-V-Studios/fucker
MODEL_DIR ?= model/output/fucker-v5-fresh/adapter
PROMOTION ?= model/output/overnight-20261224-054724/report.json
PRIVATE_FLAG ?= --private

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

install-4070:
	bash install.sh 4070

install-24gb:
	bash install.sh 24gb

install-48gb:
	bash install.sh 48gb

train-profile:
	model/.venv/bin/python model/run_profile.py --profile $(PROFILE) --dataset $(DATASET) --output model/output/fucker-$(PROFILE)

export-gguf:
	bash model/export_gguf.sh "$(MERGED)" "$(OUT)" "$(QUANT)"

publish-huggingface:
	model/.venv/bin/python model/publish_huggingface.py --repo "$(REPO)" --model-dir "$(MODEL_DIR)" --promotion "$(PROMOTION)" $(PRIVATE_FLAG)
