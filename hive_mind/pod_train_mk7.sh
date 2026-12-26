#!/usr/bin/env bash
set -euo pipefail

LOG="/workspace/mk7_train.log"
mkdir -p /workspace/mk7 /workspace/sci_work
exec > >(tee -a "$LOG") 2>&1

export HF_HUB_ENABLE_HF_TRANSFER=1
export PIP_BREAK_SYSTEM_PACKAGES=1
export PYTHONUNBUFFERED=1
export MODEL_NAME="sciencebot-mk7-8b"
export BASE_MODEL="Qwen/Qwen3-8B"
export HF_REPO_ID="lamonster87/sciencebot-8b-gguf"
export HF_REPO="$HF_REPO_ID"
export DATA_DIR="/workspace/mk7/memory/training"
export STAGE_WORK_DIR="/workspace/sci_work"
export SFT_FILE="$DATA_DIR/mk6_combined_sft.jsonl"
export DPO_FILE="$DATA_DIR/mk6_combined_dpo.jsonl"
export RLVR_FILE="$DATA_DIR/mk6_combined_rlvr.jsonl"
export OUT_MERGED="/workspace/sci_work/sciencebot-mk7-8b-merged"
export OUT_GGUF="/workspace/sci_work/sciencebot-mk7-8b-gguf"
export LLAMA_CPP_WORK_DIR="/workspace"
export GGUF_DELETE_MERGED_AFTER_CONVERT=1
export UPLOAD_MERGED_BF16=0
export MAX_GRPO_MINUTES=35
export QLORA_16GB=0

HEARTBEAT_PID=""

upload_log() {
  python3 - "$LOG" "$HF_REPO_ID" <<'PY' || true
import os, sys
from pathlib import Path
from huggingface_hub import HfApi
log_p, repo = Path(sys.argv[1]), sys.argv[2]
tok = os.getenv("HF_TOKEN", "").strip()
if tok and log_p.exists():
    txt = log_p.read_text(encoding="utf-8", errors="ignore")
    tail = "\n".join(txt.splitlines()[-120:])
    tmp = Path("/tmp/mk7_live_status.txt")
    tmp.write_text(tail, encoding="utf-8")
    HfApi(token=tok).upload_file(path_or_fileobj=str(tmp), path_in_repo="mk7_live_status.txt", repo_id=repo, repo_type="model")
PY
}

cleanup_and_terminate() {
  rc=$?
  echo "=== [Cleanup] Training script exited with rc=$rc at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  if [[ -n "$HEARTBEAT_PID" ]]; then kill "$HEARTBEAT_PID" 2>/dev/null || true; fi
  upload_log
  if [[ -n "${RUNPOD_API_KEY:-}" && -n "${RUNPOD_POD_ID:-}" ]]; then
    echo "=== [Auto-Terminate] Terminating RunPod pod $RUNPOD_POD_ID to stop billing ==="
    curl -sS -X POST "https://api.runpod.io/graphql?api_key=${RUNPOD_API_KEY}" \
      -H "Content-Type: application/json" \
      -d "{\"query\":\"mutation { podTerminate(input: {podId: \\\"${RUNPOD_POD_ID}\\\"}) }\"}" || true
  fi
}
trap cleanup_and_terminate EXIT

echo "=== [1/5] H100 Pod Boot & Hardware Check ($(date -u +%Y-%m-%dT%H:%M:%SZ)) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
df -h /workspace / || true

echo "=== [2/5] Installing Build Tools & Python Training Stack ==="
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake build-essential git curl zstd >/dev/null
python3 -m pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
python3 -m pip install --no-cache-dir -q --upgrade \
  "transformers>=4.49,<5" \
  "peft>=0.14" \
  "trl>=0.15" \
  "datasets>=3.0" \
  "accelerate>=1.2" \
  "gguf" \
  "sentencepiece" \
  "protobuf" \
  "huggingface_hub" \
  "hf_transfer" \
  "scipy"
python3 -c "import torch, transformers, peft, trl; print('STACK_OK', torch.__version__, transformers.__version__, peft.__version__, trl.__version__, 'cuda=', torch.cuda.is_available())"

echo "=== [3/5] Downloading & Extracting mk7_pod_bundle.tar.gz ==="
cd /workspace/mk7
curl -fsSL -H "Authorization: Bearer ${HF_TOKEN}" \
  "https://huggingface.co/${HF_REPO_ID}/resolve/main/mk7_pod_bundle.tar.gz" \
  -o /workspace/mk7_pod_bundle.tar.gz
tar -xzf /workspace/mk7_pod_bundle.tar.gz -C /workspace/mk7
ls -lh /workspace/mk7/memory/training/

# Start 3-minute log heartbeat uploader
(
  while true; do
    sleep 180
    upload_log
  done
) &
HEARTBEAT_PID=$!
upload_log

echo "=== [4/5] Dry-Run Verification ==="
python3 -u /workspace/mk7/train_mk4_grpo_rlvr.py --dry-run
upload_log

echo "=== [5/5] Launching Full bf16 4-Stage ScienceBot Mk7-8B Training (165m hard safety cap) ==="
timeout 165m python3 -u /workspace/mk7/train_mk4_grpo_rlvr.py
echo "=== [SUCCESS] ScienceBot Mk7-8B Training + GGUF Export + HF Upload Finished! ==="
