#!/usr/bin/env bash
# Store Cloudflare R2 settings for TennisVision in Vercel (production) and services/worker/.env.
# Prompts for the values; secrets are not echoed or printed.
set -euo pipefail
cd "$(dirname "$0")/.."

ask() {  # var prompt pattern hidden
  local value
  while true; do
    if [[ "$4" == hidden ]]; then read -rsp "$2: " value; echo; else read -rp "$2: " value; fi
    value="${value//[[:space:]]/}"
    [[ "$value" =~ $3 ]] && break
    echo "  That doesn't look right (expected $5); try again."
  done
  printf -v "$1" %s "$value"
}
ask ACCOUNT_ID "Cloudflare account ID" '^[0-9a-f]{32}$' shown "32 hex characters"
ask KEY_ID "R2 access key ID" '^[0-9a-f]{32}$' shown "32 hex characters"
ask SECRET "R2 secret access key (hidden, paste then Enter)" '^[0-9a-f]{64}$' hidden "64 hex characters"
ENDPOINT="https://${ACCOUNT_ID}.r2.cloudflarestorage.com"

add() {  # name value sensitive-flag
  printf %s "$2" | (cd apps/web && npx --yes vercel@68.0.0 env add "$1" production --force "$3" >/dev/null 2>&1) \
    && echo "Vercel $1: saved" || { echo "Vercel $1: FAILED"; exit 1; }
}
add S3_ENDPOINT "$ENDPOINT" --no-sensitive
add S3_ACCESS_KEY_ID "$KEY_ID" --sensitive
add S3_SECRET_ACCESS_KEY "$SECRET" --sensitive

ENV=services/worker/.env
python3 - "$ENV" "$ENDPOINT" "$KEY_ID" "$SECRET" <<'EOF'
import sys, re
path, endpoint, key_id, secret = sys.argv[1:]
text = open(path).read()
for name, value in (("S3_ENDPOINT", endpoint), ("S3_ACCESS_KEY_ID", key_id), ("S3_SECRET_ACCESS_KEY", secret)):
    text, n = re.subn(rf"^{name}=.*$", f"{name}={value}", text, flags=re.M)
    if not n:
        text += f"{name}={value}\n"
open(path, "w").write(text)
EOF
chmod 600 "$ENV"
echo "$ENV: saved"
