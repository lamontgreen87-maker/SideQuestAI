#!/usr/bin/env bash
set -euo pipefail

# Turnkey Stage 1 (train + export + register codebot-8b) and Stage 2 (serve Ollama on :11434
# for Windows run_mk5_pod_worker.py) launcher for a Runpod GPU Pod.
#
# Usage:
#   bash pod_train_and_serve_codebot2.sh
#
# Optional env overrides:
#   SKIP_TRAIN=1          Skip Stage 0-3 training and start/verify Pod Ollama models only
#   EVAL_AFTER=1          Run train_codebot_2.py --eval-only after Ollama registration
#   QLORA_16GB=1          Force 4-bit QLoRA (auto-enabled when GPU VRAM < 30000 MB)
#   FALLBACK_SCI_MODEL=qwen3:8b   Fallback Ollama model if sciencebot-mk5-8b GGUF is absent

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/memory/training}"
export MEM_DIR="${MEM_DIR:-$SCRIPT_DIR/memory}"
export MODEL_NAME="${MODEL_NAME:-codebot-8b}"
export OUT_MERGED="${OUT_MERGED:-/workspace/cb2_work/${MODEL_NAME}-merged}"
export OUT_GGUF="${OUT_GGUF:-/workspace/cb2_work/${MODEL_NAME}-gguf}"
export LLAMA_CPP_WORK_DIR="${LLAMA_CPP_WORK_DIR:-/workspace}"
export GGUF_DELETE_MERGED_AFTER_CONVERT="${GGUF_DELETE_MERGED_AFTER_CONVERT:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export PIP_BREAK_SYSTEM_PACKAGES=1

export OLLAMA_MODELS="${OLLAMA_MODELS:-/workspace/ollama_models}"
export OLLAMA_HOST="0.0.0.0:11434"
export OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-3}"
export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-4}"
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-24h}"
mkdir -p "$OLLAMA_MODELS" /workspace/cb2_work

echo "=== [1/5] Inspecting GPU & Precision Profile ==="
VRAM_MB=0
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
  VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -dc '0-9')"
fi
VRAM_MB="${VRAM_MB:-0}"

TRAIN_FLAGS=()
if [[ "${QLORA_16GB:-0}" == "1" ]] || [[ "$VRAM_MB" -gt 0 && "$VRAM_MB" -lt 30000 ]]; then
  export QLORA_16GB=1
  TRAIN_FLAGS+=("--qlora-16gb")
  echo "[Profile] GPU VRAM=${VRAM_MB} MB (<30 GB) -> enabling --qlora-16gb"
else
  export QLORA_16GB=0
  echo "[Profile] GPU VRAM=${VRAM_MB} MB -> full bf16 LoRA (lora_r=64, lora_alpha=128)"
fi

if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
  echo "=== [2/5] Ensuring Python & Build Dependencies ==="
  if ! command -v cmake >/dev/null 2>&1 || ! command -v git >/dev/null 2>&1 || ! command -v zstd >/dev/null 2>&1; then
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake build-essential git curl zstd pciutils >/dev/null
  fi

  PKGS=(
    "transformers>=4.49,<5"
    "peft>=0.14"
    "trl>=0.15"
    "datasets>=3.0"
    "accelerate>=1.2"
    "gguf"
    "sentencepiece"
    "protobuf"
    "huggingface_hub"
    "hf_transfer"
    "scipy"
  )
  if [[ "$QLORA_16GB" == "1" ]]; then
    PKGS+=("bitsandbytes>=0.45")
  fi
  python3 -m pip install --no-cache-dir -q --upgrade "${PKGS[@]}"

  echo "=== [3/5] Running CodeBot 2.0 Dry-Run & 4-Stage Training ==="
  python3 -u train_codebot_2.py --dry-run
  python3 -u train_codebot_2.py "${TRAIN_FLAGS[@]}" "$@"
else
  echo "=== [2-3/5] SKIP_TRAIN=1 set; skipping Stage 0-3 training ==="
fi

echo "=== [4/5] Starting Ollama on 0.0.0.0:11434 ==="
if ! command -v ollama >/dev/null 2>&1; then
  curl -fsSL https://ollama.com/install.sh | sh
fi

if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  nohup ollama serve >/workspace/ollama_serve.log 2>&1 &
  for _ in $(seq 1 30); do
    if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
fi
curl -fsS http://127.0.0.1:11434/api/tags >/dev/null

echo "=== [5/5] Registering codebot-8b & sciencebot-mk5-8b in Pod Ollama ==="
MODELFILE_CB="${OUT_GGUF}/Modelfile.${MODEL_NAME}"
if [[ -f "$MODELFILE_CB" ]]; then
  (
    cd "$OUT_GGUF"
    ollama create "$MODEL_NAME" -f "Modelfile.${MODEL_NAME}"
  )
  echo "[Ollama] Registered $MODEL_NAME from $MODELFILE_CB"
else
  echo "[WARN] $MODELFILE_CB not found; skipping codebot-8b creation."
fi

if ollama list | grep -qE '^sciencebot-mk5-8b(:latest)?[[:space:]]'; then
  echo "[Ollama] sciencebot-mk5-8b already loaded in $OLLAMA_MODELS"
elif [[ -f "$SCRIPT_DIR/sciencebot-mk5-8b.Q4_K_M.gguf" ]]; then
  (
    cd "$SCRIPT_DIR"
    ollama create sciencebot-mk5-8b -f "$SCRIPT_DIR/Modelfile.sciencebot-mk5-8b"
  )
  echo "[Ollama] Registered sciencebot-mk5-8b from uploaded GGUF blob."
else
  FALLBACK_SCI="${FALLBACK_SCI_MODEL:-qwen3:8b}"
  echo "[Ollama] sciencebot-mk5-8b.Q4_K_M.gguf not uploaded; pulling fallback $FALLBACK_SCI ..."
  ollama pull "$FALLBACK_SCI"
fi

if [[ "${EVAL_AFTER:-0}" == "1" ]]; then
  BASELINE_M="${BASELINE_MODEL:-qwen2.5-coder:14b}"
  echo "=== Running Held-Out CodeBot 2.0 Eval (--eval-only vs $BASELINE_M) ==="
  ollama pull "$BASELINE_M" || true
  python3 -u train_codebot_2.py --eval-only --candidate "$MODEL_NAME" --baseline "$BASELINE_M"
fi

echo ""
echo "Pod Ollama Models Ready:"
ollama list
echo ""
echo "Next on Windows -> start the Stage 2 GPU burst writing directly to local DBs:"
echo "  python -u run_mk5_pod_worker.py --pod-id \${RUNPOD_POD_ID:-YOUR_POD_ID} --lanes 3"
