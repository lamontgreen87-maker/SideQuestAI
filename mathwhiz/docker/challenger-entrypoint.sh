#!/usr/bin/env bash
set -euo pipefail

export CHALLENGER_BRAIN_DIR="${CHALLENGER_BRAIN_DIR:-/app/brain}"
export PYTHONPATH="/app:${PYTHONPATH:-}"
mkdir -p "${CHALLENGER_BRAIN_DIR}"

BRAIN_FILE="${CHALLENGER_BRAIN_DIR}/starter_brain.pt"
LOCK_VAL="$(echo "${CHALLENGER_BRAIN_LOCK:-0}" | tr '[:upper:]' '[:lower:]')"
IS_LOCKED=0
case "${LOCK_VAL}" in
  1|true|yes|on|locked) IS_LOCKED=1 ;;
esac

if [ -f "${BRAIN_FILE}" ]; then
  SHA="$(sha256sum "${BRAIN_FILE}" | cut -c1-12)"
  echo "[challenger] Preserving existing brain ${BRAIN_FILE} (sha256=${SHA}, lock=${IS_LOCKED})"
elif [ "${IS_LOCKED}" = "1" ]; then
  echo "[challenger] CHALLENGER_BRAIN_LOCK=1 and no brain weights present yet; starting without training."
else
  echo "[challenger] First boot: initializing neural brain into ${BRAIN_FILE}..."
  python -m bot.train_from_scratch --epochs 30
fi

RELOAD_VAL="$(echo "${CHALLENGER_DEV_RELOAD:-0}" | tr '[:upper:]' '[:lower:]')"
if [ "${RELOAD_VAL}" = "1" ] || [ "${RELOAD_VAL}" = "true" ] || [ "${RELOAD_VAL}" = "yes" ]; then
  echo "[challenger] Starting Challenger Dashboard on :8790 (live reload on /app/bot & /app/ui)"
  export WATCHFILES_FORCE_POLLING="${WATCHFILES_FORCE_POLLING:-true}"
  exec python -m uvicorn ui.local_arena:create_starter_ui_app \
    --factory --host 0.0.0.0 --port 8790 \
    --reload --reload-dir /app/bot --reload-dir /app/ui
else
  echo "[challenger] Starting Challenger Dashboard on :8790 (locked/immutable code mode)"
  exec python -m uvicorn ui.local_arena:create_starter_ui_app \
    --factory --host 0.0.0.0 --port 8790
fi
