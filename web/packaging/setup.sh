#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
  echo 'This package requires Linux x86-64 (Ubuntu 24.04 or newer recommended).' >&2
  exit 1
fi
missing=()
for program in ffmpeg ffprobe g++; do
  command -v "$program" >/dev/null || missing+=("$program")
done
if ((${#missing[@]})); then
  printf 'Missing system tools: %s\n' "${missing[*]}" >&2
  echo 'Install system dependencies, then run setup again:' >&2
  echo '  sudo apt update && sudo apt install ffmpeg g++ libgl1 libglib2.0-0t64 libssl3t64' >&2
  exit 1
fi
export UV_CACHE_DIR="$PWD/.runtime/uv-cache"
export UV_PYTHON_DOWNLOADS=never
python="$PWD/.runtime/python/bin/python3.13"
if [[ ! -x research/.venv/bin/python ]]; then
  .runtime/uv venv --relocatable --python "$python" research/.venv
fi
.runtime/uv pip install --python research/.venv/bin/python --no-index \
  --find-links wheelhouse --link-mode copy -r requirements.txt
research/.venv/bin/python - <<'PY'
import ctypes
import cv2, numpy, onnxruntime, rtmlib, scipy
for library in ('libGL.so.1', 'libglib-2.0.so.0', 'libssl.so.3', 'libgomp.so.1'):
    ctypes.CDLL(library)
print('Python, vision dependencies and system libraries: OK')
PY
if ldd web/.local-llm/llama-b12359/llama-b12359/llama-server | grep 'not found'; then
  echo 'Install the system dependencies listed in README.md, then retry.' >&2
  exit 1
fi
echo 'Setup complete. Run ./start.sh for the website, or ./pitch.sh for the deck.'
