#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo 'Starting VSL Studio on CUDA. Wait for the Ready URL; Ctrl+C stops the server.'
exec .venv-gpu/bin/python server.py \
  --device cuda --checkpoints "$PWD/data/checkpoints" "$@"
