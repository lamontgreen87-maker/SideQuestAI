#!/usr/bin/env bash
set -euo pipefail

mkdir -p /app/data/finetune /app/data/bounty_repos /app/checkpoints /app/lean_workspace

rewrite_host_url() {
  local val="${1:-}"
  val="${val//http:\/\/127.0.0.1/http:\/\/host.docker.internal}"
  val="${val//http:\/\/localhost/http:\/\/host.docker.internal}"
  printf '%s' "$val"
}

if [ -n "${MATH_WHIZ_LLM_URL:-}" ]; then
  export MATH_WHIZ_LLM_URL="$(rewrite_host_url "$MATH_WHIZ_LLM_URL")"
fi
if [ -n "${MATH_WHIZ_PROVER_URL:-}" ]; then
  export MATH_WHIZ_PROVER_URL="$(rewrite_host_url "$MATH_WHIZ_PROVER_URL")"
fi
if [ -n "${MATH_WHIZ_RESEARCHER_URL:-}" ]; then
  export MATH_WHIZ_RESEARCHER_URL="$(rewrite_host_url "$MATH_WHIZ_RESEARCHER_URL")"
fi

for f in lean-toolchain lakefile.toml lake-manifest.json MathWhizStd.lean; do
  if [ -f "/app/lean_workspace_seed/$f" ] && [ ! -f "/app/lean_workspace/$f" ]; then
    cp "/app/lean_workspace_seed/$f" "/app/lean_workspace/$f"
  fi
done

if [ ! -d /app/lean_workspace/.lake/packages/mathlib ]; then
  echo "[host] First Linux boot: fetching Mathlib cache & building MathWhizStd in /app/lean_workspace..."
  (
    cd /app/lean_workspace
    lake exe cache get || echo "[host] Warning: lake exe cache get exited non-zero; continuing"
    lake build MathWhizStd || echo "[host] Warning: lake build MathWhizStd exited non-zero; continuing"
  )
fi

WORKERS="${MATH_WHIZ_WORKERS:-2}"
EXTRA_FLAGS=()
PAUSE_LOWER="$(echo "${MATH_WHIZ_PAUSED:-0}" | tr '[:upper:]' '[:lower:]')"
if [ "${PAUSE_LOWER}" = "1" ] || [ "${PAUSE_LOWER}" = "true" ] || [ "${PAUSE_LOWER}" = "yes" ]; then
  EXTRA_FLAGS+=(--paused)
fi

echo "[host] Starting Math Whiz SER5 on :8765 (LLM=${MATH_WHIZ_LLM_URL:-unset}, workers=${WORKERS})"
exec python -u -m math_whiz.cli \
  --db /app/data/math_whiz.db \
  --checkpoints /app/checkpoints \
  web --host 0.0.0.0 --port 8765 --workers "${WORKERS}" "${EXTRA_FLAGS[@]}"
