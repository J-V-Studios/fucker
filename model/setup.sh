#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/model/.venv"

if [[ -x "$VENV/bin/python" ]]; then
  PYTHON="$VENV/bin/python"
elif command -v uv >/dev/null 2>&1; then
  uv venv --python 3.12 "$VENV"
  PYTHON="$VENV/bin/python"
elif command -v python3.12 >/dev/null 2>&1; then
  PYTHON=python3.12
  "$PYTHON" -m venv "$VENV"
else
  echo "Python 3.12 or uv is required." >&2
  exit 1
fi

uv pip install --python "$VENV/bin/python" --upgrade pip setuptools wheel
uv pip install --python "$VENV/bin/python" --index-strategy unsafe-best-match -r "$ROOT/model/requirements-cuda.txt"
uv pip install --python "$VENV/bin/python" huggingface_hub
"$VENV/bin/python" - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA runtime:", torch.version.cuda)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
