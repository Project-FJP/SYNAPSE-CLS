#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME/.config}"
XDG_DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"

APP_DIR="${SYNAPSE_APP_DIR:-${XDG_DATA_HOME}/synapse-cls-app}"
CONFIG_DIR="${SYNAPSE_CONFIG_DIR:-${XDG_CONFIG_HOME}/synapse-cls}"
DATA_DIR="${SYNAPSE_DATA_DIR:-${XDG_DATA_HOME}/synapse-cls}"
VENV_DIR="${APP_DIR}/.venv"

if [ ! -x "${VENV_DIR}/bin/synapse-ctl" ]; then
  echo "Fehler: ${VENV_DIR}/bin/synapse-ctl nicht gefunden. Bitte zuerst scripts/install.sh ausführen." >&2
  exit 1
fi

if [ -f "${CONFIG_DIR}/.env" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${CONFIG_DIR}/.env"
  set +a
fi

DB_PATH="${SYNAPSE_DB_PATH:-${DATA_DIR}/synapse.db}"
BACKUP_DIR="${SYNAPSE_BACKUP_DIR:-${DATA_DIR}/backups}"
VAULT_DIR="${SYNAPSE_VAULT_DIR:-${DATA_DIR}/vault}"

echo "==> Schritt 1/3: Pre-Update-Check (WAL-Checkpoint + Online-Backup)..."
"${VENV_DIR}/bin/synapse-ctl" pre-update-check \
  --db-path "${DB_PATH}" \
  --backup-dir "${BACKUP_DIR}"

if [ -d "${REPO_ROOT}/.git" ] && [ "${SYNAPSE_SKIP_GIT_PULL:-0}" != "1" ]; then
  echo "==> Schritt 2/3: Aktualisiere Repository (fast-forward only)..."
  git -C "${REPO_ROOT}" pull --ff-only
else
  echo "==> Schritt 2/3: Überspringe git pull."
fi

if [ -f "${REPO_ROOT}/synapse_cls/pyproject.toml" ]; then
  PKG_SPEC="${REPO_ROOT}/synapse_cls[api,mcp]"
else
  PKG_SPEC="${REPO_ROOT}[api,mcp]"
fi

echo "==> Schritt 3/3: Aktualisiere Paket & prüfe Systemzustand..."
"${VENV_DIR}/bin/python" -m pip install --upgrade -e "${PKG_SPEC}"
"${VENV_DIR}/bin/synapse-ctl" doctor \
  --db-path "${DB_PATH}" \
  --config-dir "${CONFIG_DIR}" \
  --backup-dir "${BACKUP_DIR}" \
  --vault-dir "${VAULT_DIR}"

echo "Update erfolgreich abgeschlossen. Nutzdaten unter ${DATA_DIR} blieben vollständig erhalten."
