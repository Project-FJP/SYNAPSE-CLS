#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

export NODE_ENV=production
export PORT="${PORT:-3000}"
export HOST="${HOST:-127.0.0.1}"

if [ ! -f "$ROOT_DIR/dist/index.html" ]; then
  npm run build
fi

node "$ROOT_DIR/server.ts" &
SERVER_PID=$!

cleanup() {
  kill "$SERVER_PID" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${PORT}/api/os/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

APP_URL="http://127.0.0.1:${PORT}"
if command -v open >/dev/null 2>&1; then
  open "$APP_URL" || true
elif command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$APP_URL" || true
fi

wait "$SERVER_PID"
