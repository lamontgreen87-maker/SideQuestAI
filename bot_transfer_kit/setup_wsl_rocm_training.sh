#!/usr/bin/env bash
set -euo pipefail

# Setup Ubuntu 22.04/24.04 WSL2 environment for local 16 GB QLoRA 8B training on AMD RX 9060 XT (gfx1200).
# Usage:
#   bash setup_wsl_rocm_training.sh                 # setup Python venv + PyTorch ROCm + TRL/PEFT + bitsandbytes
#   bash setup_wsl_rocm_training.sh --install-rocm  # also install AMD ROCm WSL user-space packages first

INSTALL_ROCM=0
for arg in "$@"; do
  case "$arg" in
    --install-rocm) INSTALL_ROCM=1 ;;
  esac
done

ROCM_WHL_INDEX="${ROCM_WHL_INDEX:-https://download.pytorch.org/whl/rocm6.3}"
BNB_ROCM_ARCH="${BNB_ROCM_ARCH:-gfx1200}"
VENV_DIR="${HOME}/rocm_train_venv"
BNB_DIR="${HOME}/.cache/rocm_bitsandbytes"

CODENAME="noble"
if [[ -r /etc/os-release ]]; then
  # shellcheck disable=SC1091
  source /etc/os-release
  CODENAME="${VERSION_CODENAME:-noble}"
fi

echo "=== WSL2 ROCm Training Setup (Ubuntu ${CODENAME} | arch=${BNB_ROCM_ARCH}) ==="

if [[ ! -d /opt/rocm ]] && ! command -v rocminfo >/dev/null 2>&1; then
  if [[ "${INSTALL_ROCM}" -eq 1 ]]; then
    echo "[1/5] Installing AMD ROCm WSL user-space packages (without kernel dkms)..."
    sudo apt-get update
    sudo apt-get install -y wget gnupg2
    TMP_DEB="/tmp/amdgpu-install_latest_all.deb"
    wget -qO "${TMP_DEB}" "https://repo.radeon.com/amdgpu-install/latest/ubuntu/${CODENAME}/amdgpu-install_latest_all.deb"
    sudo apt-get install -y "${TMP_DEB}"
    rm -f "${TMP_DEB}"
    sudo amdgpu-install -y --usecase=wsl,rocm --no-dkms
    echo "ROCm installed. You may need 'wsl --shutdown' in Windows PowerShell before GPU access initializes."
  else
    echo "[!] /opt/rocm not detected yet."
    echo "    First install AMD Adrenalin WSL2 driver on Windows, then re-run with --install-rocm:"
    echo "      bash setup_wsl_rocm_training.sh --install-rocm"
    echo "    Continuing with Python venv & toolchain prep..."
  fi
else
  echo "[1/5] ROCm runtime detected at /opt/rocm."
fi

echo "[2/5] Installing system build & Python tools..."
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev git build-essential cmake curl wget

echo "[3/5] Preparing training venv at ${VENV_DIR}..."
python3 -m venv "${VENV_DIR}"
# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip wheel setuptools
python -m pip install "numpy==1.26.4"

echo "[4/5] Installing PyTorch (${ROCM_WHL_INDEX}) & HuggingFace trainer stack..."
python -m pip install torch torchvision torchaudio --index-url "${ROCM_WHL_INDEX}"
SITE_DIR="$(python -c 'import site; print(site.getsitepackages()[0])')"
if [[ -d /opt/rocm/lib ]] && ls /opt/rocm/lib/libhsa-runtime64.so* >/dev/null 2>&1; then
  cp -f /opt/rocm/lib/libhsa-runtime64.so* "${SITE_DIR}/torch/lib/" || true
fi

python -m pip install -U \
  "transformers>=4.49,<5" \
  "peft>=0.14" \
  "trl>=0.15" \
  "datasets>=3.0" \
  "accelerate>=1.2" \
  sentencepiece protobuf huggingface_hub scipy gguf

echo "[5/5] Checking ROCm bitsandbytes (${BNB_ROCM_ARCH})..."
if python -c "import bitsandbytes as bnb" >/dev/null 2>&1; then
  echo "      bitsandbytes already importable."
else
  if [[ ! -d "${BNB_DIR}/.git" ]]; then
    mkdir -p "$(dirname "${BNB_DIR}")"
    git clone --depth 1 --recurse-submodules https://github.com/ROCm/bitsandbytes.git "${BNB_DIR}"
  fi
  pushd "${BNB_DIR}" >/dev/null
  python -m pip install -r requirements-dev.txt || true
  cmake -B build -S . -DCOMPUTE_BACKEND=hip -DBNB_ROCM_ARCH="${BNB_ROCM_ARCH}" -DCMAKE_BUILD_TYPE=Release
  cmake --build build -j"$(nproc)"
  python -m pip install --no-build-isolation -e .
  popd >/dev/null
fi

echo "=== Verification ==="
python - <<'PY'
import torch
print("torch:", torch.__version__, "gpu_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("device:", torch.cuda.get_device_name(0), f"vram_gb={props.total_memory / (1024**3):.2f}")
for mod in ("transformers", "peft", "trl", "datasets", "accelerate", "bitsandbytes"):
    m = __import__(mod)
    print(f"ok: {mod} ({getattr(m, '__version__', '?')})")
PY
echo "=== Setup complete. Activate anytime with: source ${VENV_DIR}/bin/activate ==="
