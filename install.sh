#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PROFILE="${1:-auto}"

if command -v git >/dev/null 2>&1 && ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "Run this installer inside the Fucker repository." >&2
  exit 1
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
  GPU_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1)"
else
  GPU_NAME="none"
  GPU_MB=0
fi

if [[ "$PROFILE" == "auto" ]]; then
  if [[ "$GPU_MB" -ge 40000 ]]; then PROFILE="48gb"
  elif [[ "$GPU_MB" -ge 24000 ]]; then PROFILE="24gb"
  elif [[ "$GPU_MB" -ge 10000 ]]; then PROFILE="4070"
  else PROFILE="cpu"
  fi
fi

echo "Fucker installer profile: $PROFILE"
echo "GPU: $GPU_NAME"

if [[ "$PROFILE" == "4080" || "$PROFILE" == "4070" ]]; then
  export Fucker_CUDA_PROFILE="cu128"
elif [[ "$PROFILE" == "24gb" || "$PROFILE" == "48gb" || "$PROFILE" == "cluster" ]]; then
  export Fucker_CUDA_PROFILE="cu128"
else
  export Fucker_CUDA_PROFILE="cpu"
fi

bash model/setup.sh

cat > model/profile.env <<EOF
FUCKER_PROFILE=$PROFILE
FUCKER_GPU_NAME=$GPU_NAME
FUCKER_GPU_MEMORY_MB=$GPU_MB
FUCKER_BASE_MODEL=Qwen/Qwen2.5-Coder-1.5B-Instruct
EOF

mkdir -p model/output
make test
make validate

cat <<EOF

Fucker installation complete.
Profile: $PROFILE
Activate: source model/.venv/bin/activate
Test: make test
Validate: make validate
Train: make model-train-v5
EOF
