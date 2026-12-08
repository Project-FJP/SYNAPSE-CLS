#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

if ! command -v node >/dev/null 2>&1; then
  echo "Fehler: Node.js (>= 20 LTS) wird benoetigt." >&2
  exit 1
fi

echo "=== SYNAPSE-CLS Observatory Installer (macOS / Linux) ==="
npm install
npm run build
chmod +x "$ROOT_DIR/installers/unix/start.sh"

echo "Fertig! Starten mit:"
echo "  $ROOT_DIR/installers/unix/start.sh"
