#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
umask 077
export XDG_DATA_HOME="$PWD/.runtime/https/data"
export XDG_CONFIG_HOME="$PWD/.runtime/https/config"
# Select the hotspot route rather than a VPN interface.
VSL_HTTPS_IP=$(ip -j -4 route get 172.20.10.1 | ../research/.venv/bin/python -c 'import json, sys; print(json.load(sys.stdin)[0]["prefsrc"])')
export VSL_HTTPS_IP
mkdir -p .runtime/https/public
caddy="$PWD/.runtime/https/caddy/usr/bin/caddy"
"$caddy" validate --config "$PWD/Caddyfile" --adapter caddyfile
# Caddy creates the destination laptop's CA on its first run.
ln -sfn ../data/caddy/pki/authorities/local/root.crt .runtime/https/public/vsl-studio-ca.crt
echo "Install the phone CA once: http://$VSL_HTTPS_IP:8081/vsl-studio-ca.crt"
echo "Phone HTTPS address: https://$VSL_HTTPS_IP:8443"
exec "$caddy" run --config "$PWD/Caddyfile" --adapter caddyfile
