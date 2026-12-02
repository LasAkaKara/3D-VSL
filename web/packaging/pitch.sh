#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
echo 'Deck: http://127.0.0.1:8766/ — arrow keys navigate; F toggles fullscreen.'
echo 'Ctrl+C stops the deck server. No setup or internet required.'
exec .runtime/python/bin/python3.13 -m http.server "${1:-8766}" \
  --bind 127.0.0.1 --directory presentation/pitch
