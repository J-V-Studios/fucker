PYTHON ?= python3
PROFILE ?= 4070
DATASET ?= dataset/v6/train_balanced.jsonl
MERGED ?= model/output/fucker-g1-clean-smoke-merged
OUT ?= model/output/fucker.gguf
QUANT ?= q4_k_m
REPO ?= J-V-Studios/fucker
MODEL_DIR ?= model/output/fucker-v6-fresh/adapter
PROMOTION ?= model/output/fucker-v6-fresh/promotion.json
PRIVATE_FLAG ?= --private

.PHONY: test validate-v6 balanced-v6 corpus-v6 train-v6 eval-v6 promotion-check install train-profile export-gguf publish-huggingface clean

install:
	bash install.sh 4070

test:
	$(PYTHON) -m unittest discover -s tests -v

corpus-v6:
	BRAINFUCK_INTERPRETER=/tmp/opencode/fucker-tritium-source/tritium/bfi.out $(PYTHON) scripts/make_dataset.py --output-dir dataset/v6 --force

validate-v6:
	BRAINFUCK_INTERPRETER=/tmp/opencode/fucker-tritium-source/tritium/bfi.out $(PYTHON) scripts/validate_dataset.py --dataset-dir dataset/v6

balanced-v6:
	$(PYTHON) scripts/prepare_train.py --dataset-dir dataset/v6 --output dataset/v6/train_balanced.jsonl --force

train-v6:
	model/.venv/bin/python model/train_v2.py --train dataset/v6/train_balanced.jsonl --validation dataset/v6/validation.jsonl --output model/output/fucker-v6-fresh --epochs 3 --learning-rate 0.0001 --seed 3030 --eval-steps 500

train-profile:
	model/.venv/bin/python model/run_profile.py --profile $(PROFILE) --dataset $(DATASET) --output model/output/fucker-$(PROFILE)

eval-v6:
	model/.venv/bin/python model/evaluate.py --dataset dataset/v6/overnight-test-60.jsonl --adapter model/output/fucker-v6-fresh/adapter --interpreter /tmp/opencode/fucker-tritium-source/tritium/bfi.out --output model/output/fucker-v6-fresh/test-evaluation.json --candidates 1 --greedy --max-new-tokens 512 --seed 2026

promotion-check:
	model/.venv/bin/python model/promotion.py --candidate model/output/fucker-v6-fresh/test-evaluation.json --baseline model/output/fucker-v2-completion/v5-test-evaluation.json --candidate-name v6 --baseline-name v2

export-gguf:
	bash model/export_gguf.sh "$(MERGED)" "$(OUT)" "$(QUANT)"

publish-huggingface:
	model/.venv/bin/python model/publish_huggingface.py --repo "$(REPO)" --model-dir "$(MODEL_DIR)" --promotion "$(PROMOTION)" $(PRIVATE_FLAG)

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f -name '*.pyc' -delete
