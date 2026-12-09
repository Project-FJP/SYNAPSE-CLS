#!/usr/bin/env bash
set -euo pipefail

XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME/.config}"
XDG_DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"

APP_DIR="${SYNAPSE_APP_DIR:-${XDG_DATA_HOME}/synapse-cls-app}"
CONFIG_DIR="${SYNAPSE_CONFIG_DIR:-${XDG_CONFIG_HOME}/synapse-cls}"
DATA_DIR="${SYNAPSE_DATA_DIR:-${XDG_DATA_HOME}/synapse-cls}"

PURGE_DATA=0
for arg in "$@"; do
  case "${arg}" in
    --purge-data)
      PURGE_DATA=1
      ;;
    *)
      echo "Unbekannte Option: ${arg}" >&2
      echo "Verwendung: $0 [--purge-data]" >&2
      exit 2
      ;;
  esac
done

echo "==> Entferne ausschließlich App-Code und .venv unter ${APP_DIR}..."
if [ -d "${APP_DIR}" ]; then
  rm -rf "${APP_DIR}"
  echo "App-Verzeichnis entfernt."
else
  echo "Kein App-Verzeichnis unter ${APP_DIR} vorhanden."
fi

if [ "${PURGE_DATA}" -eq 1 ]; then
  echo ""
  echo "WARNUNG: --purge-data löscht unwiderruflich:"
  echo "  - Config/Secrets: ${CONFIG_DIR}"
  echo "  - Datenbank, Backups & Vault: ${DATA_DIR}"
  read -r -p "Zum Bestätigen exakt DELETE_ALL_DATA eingeben: " confirm
  if [ "${confirm}" = "DELETE_ALL_DATA" ]; then
    rm -rf "${CONFIG_DIR}" "${DATA_DIR}"
    echo "Config- und Nutzdatenverzeichnisse wurden entfernt."
  else
    echo "Bestätigung abgebrochen. Nutzdaten und Konfiguration bleiben vollständig erhalten."
    exit 1
  fi
else
  echo "Config (${CONFIG_DIR}) und persistente Nutzdaten (${DATA_DIR}) blieben unangetastet."
fi
