#!/usr/bin/env bash
set -euo pipefail

MERGED="${1:-model/output/fucker-g1-clean-smoke-merged}"
OUT="${2:-model/output/fucker-q4_k_m.gguf}"
QUANT="${3:-q4_k_m}"
LLAMACPP="${LLAMA_CPP_DIR:-model/tools/llama.cpp}"

if [[ ! -d "$LLAMACPP" ]]; then
  mkdir -p "$(dirname "$LLAMACPP")"
  git clone --depth 1 https://github.com/ggerganov/llama.cpp.git "$LLAMACPP"
fi

if [[ ! -d "$MERGED" ]]; then
  echo "Merged model directory missing: $MERGED" >&2
  exit 1
fi

python3 "$LLAMACPP/convert_hf_to_gguf.py" "$MERGED" --outfile "$OUT"

if [[ -x "$LLAMACPP/build/bin/llama-quantize" ]]; then
  if [[ "$QUANT" != "f16" ]]; then
    "$LLAMACPP/build/bin/llama-quantize" "$OUT" "${OUT%.gguf}-${QUANT}.gguf" "$QUANT"
  fi
else
  echo "llama-quantize missing; converted F16 GGUF is at $OUT" >&2
fi
