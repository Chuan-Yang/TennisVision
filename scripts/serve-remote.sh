#!/usr/bin/env bash
# Run the TennisVision API on this Mac and expose it through a Cloudflare quick tunnel.
# The public address changes every run: paste it into the web app's Connect page.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -s data/api_token ]]; then
  python3 -c "import secrets; print(secrets.token_urlsafe(32), end='')" > data/api_token
  chmod 600 data/api_token
  echo "Created an access token in data/api_token"
fi
command -v cloudflared >/dev/null || { echo "Install cloudflared first: brew install cloudflared"; exit 1; }

mise exec -- uv run --project services/api tv-api &
API_PID=$!
trap 'kill $API_PID 2>/dev/null' EXIT

for _ in $(seq 1 60); do
  curl -sf http://127.0.0.1:8000/api/health >/dev/null && break
  sleep 1
done
curl -sf http://127.0.0.1:8000/api/health >/dev/null || { echo "API did not start"; exit 1; }

echo
echo "API is up. Starting the tunnel; look for the https://...trycloudflare.com address below."
echo "Connect page: paste that address, and the token from: cat data/api_token"
echo
# Keep the Mac awake while serving (macOS caffeinate holds until this script exits).
caffeinate -i -w $$ &
cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000
