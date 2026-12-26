#!/usr/bin/env bash
set -euo pipefail

cd /workspace/hive_mind

echo "=== [1/5] Rebuilding CodeBot 2.0 datasets ==="
python3 build_codebot_dataset.py

echo "=== [2/5] Checking CodeBot 2.0 training readiness ==="
python3 train_codebot_2.py --dry-run

READINESS_JSON=$(python3 - <<'PY'
import json
from train_codebot_2 import get_codebot_training_readiness
print(json.dumps(get_codebot_training_readiness()))
PY
)
IS_READY=$(python3 - <<PY
import json, os
r = json.loads('''${READINESS_JSON}''')
force = os.getenv('FORCE_TRAIN', '0') == '1'
print('1' if (r.get('ready') or force) else '0')
PY
)

if [ "${IS_READY}" != "1" ]; then
  echo "Dataset gate not yet reached (need >=1000 SFT and >=300 DPO pairs; set FORCE_TRAIN=1 to override)."
  exit 1
fi

echo "=== [3/5] Ensuring training packages are installed ==="
python3 - <<'PY'
import importlib, subprocess, sys
needed = ["transformers", "peft", "trl", "datasets", "accelerate", "bitsandbytes", "huggingface_hub"]
missing = [m for m in needed if importlib.util.find_spec(m) is None]
if missing:
    print("Installing:", missing, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", *missing])
PY

echo "=== [4/5] Training CodeBot 2.0 (SFT -> DPO -> RLVR -> GGUF) ==="
export MODEL_NAME="${MODEL_NAME:-codebot-8b}"
export BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}"
export MAX_SEQ_LEN="${MAX_SEQ_LEN:-3072}"
export CODEBOT_NUM_CTX="${CODEBOT_NUM_CTX:-3072}"
python3 -u train_codebot_2.py

echo "=== [5/5] Registering Ollama model and running held-out benchmark vs 14B ==="
ollama create "${MODEL_NAME}" -f "/workspace/${MODEL_NAME}-gguf/Modelfile.${MODEL_NAME}"
python3 -u train_codebot_2.py --eval-only --candidate "${MODEL_NAME}" --baseline "qwen2.5-coder:14b"
