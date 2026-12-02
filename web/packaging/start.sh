#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -x research/.venv/bin/python ]]; then
  ./setup.sh
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo 'Starting VSL Studio. Wait for the Ready URL; Ctrl+C stops the server.'
exec research/.venv/bin/python web/server.py \
  --device cpu --checkpoints "$PWD/web/data/checkpoints" "$@"
