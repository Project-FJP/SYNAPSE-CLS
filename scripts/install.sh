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

if [ -f "${REPO_ROOT}/synapse_cls/pyproject.toml" ]; then
  PKG_SPEC="${REPO_ROOT}/synapse_cls[api,mcp]"
elif [ -f "${REPO_ROOT}/pyproject.toml" ]; then
  PKG_SPEC="${REPO_ROOT}[api,mcp]"
else
  echo "Fehler: Konnte synapse_cls/pyproject.toml unter ${REPO_ROOT} nicht finden." >&2
  exit 1
fi

echo "==> Erstelle App-Laufzeitumgebung in ${APP_DIR}..."
mkdir -p "${APP_DIR}"
python3 -m venv "${VENV_DIR}"
"${VENV_DIR}/bin/python" -m pip install --upgrade pip
"${VENV_DIR}/bin/python" -m pip install -e "${PKG_SPEC}"

echo "==> Initialisiere getrennte Config-, Daten-, Backup- und Vault-Verzeichnisse..."
"${VENV_DIR}/bin/synapse-ctl" init \
  --config-dir "${CONFIG_DIR}" \
  --db-path "${SYNAPSE_DB_PATH:-${DATA_DIR}/synapse.db}" \
  --backup-dir "${SYNAPSE_BACKUP_DIR:-${DATA_DIR}/backups}" \
  --vault-dir "${SYNAPSE_VAULT_DIR:-${DATA_DIR}/vault}"

echo ""
echo "Installation abgeschlossen."
echo "  App-Code / Venv : ${APP_DIR}"
echo "  Config / Secrets: ${CONFIG_DIR}/.env (chmod 600)"
echo "  Persistente DB  : ${SYNAPSE_DB_PATH:-${DATA_DIR}/synapse.db}"
echo "Starten mit:"
echo "  set -a && source \"${CONFIG_DIR}/.env\" && set +a && \"${VENV_DIR}/bin/synapse-ctl\" serve"
