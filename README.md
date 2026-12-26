# SideQuestAI — Lawrence 4-Brain Autonomous Research Cluster & LocalGravity

**SideQuestAI** is a fully local, self-improving 4-brain scientific research, formal mathematics, software engineering, and mobile PC-control stack designed to run co-resident on a **single 16 GB VRAM GPU** (AMD RX 9060 XT ROCm 7.2.1 / NVIDIA 16 GB) + CPU.

- **Live Research Dispatches:** [https://sidequestai.org](https://sidequestai.org)
- **Hugging Face Model Collection:** [Lawrence 4-Brain Autonomous Research Cluster](https://huggingface.co/collections/lamonster87/lawrence-4-brain-autonomous-research-cluster-6b2ea6015871452246473a8f)

---

## Repository Architecture

| Directory | Component | What It Does |
| :--- | :--- | :--- |
| **[`hive_mind/`](./hive_mind/)** | **Lawrence Meta-Brain + ScienceBot Mk8 + CodeBot 2.0/3.0 + Classroom** | Autonomous real-catalog astrophysics & physics discovery (`18` open scientific catalogs + `9` LIGO GWOSC `.hdf5` events + GWTC + `kerr_gpu_lab`), `open_catalog_loader.py`, sharded experiment execution, CodeBot AST-gated repair & Tool Forge (`codebot_tools/`), Adversarial Moltbook Critic (`moltbook_bridge.py`), Lawrence Meta-Brain RL coordinator, interactive Classroom & Textbook, live dashboard (`dashboard/science.html`), and 4-stage QLoRA SFT → Margin-Capped DPO → RLVR trainers (`train_mk4_grpo_rlvr.py`, `train_codebot_2.py`). |
| **[`mathwhiz/`](./mathwhiz/)** | **MathWhiz / MathBot (`FourMindBrain`)** | Autonomous neuro-symbolic theorem prover (`917,281`-param 4-Mind PyTorch AST Transformer + SymPy + 50-digit `mpmath` + Z3 SMT + Lean 4 / Mathlib 4 kernel verification + Arena-gated Sleep trainer + 2-Brain HTTP Peer Sync + Web Arena UI). |
| **[`local_gravity/`](./local_gravity/)** | **LocalGravity Mobile & Desktop Agent (`:8420`)** | Phone- and Tailscale-friendly autonomous PC-control portal with **4-way Lawrence model routing** (`gemma4:12b` for agentic PC tools, `codebot` for coding, `mathwhiz-distill:1.5b` for math/Lean 4, `sciencebot-mk8-8b` for science), proxied **🧬 Science**, **🎓 Class**, and **📖 Textbook** tabs, GPU queue indicator, and PC desktop URL opening. |
| **[`bot_transfer_kit/`](./bot_transfer_kit/)** | **Local Windows ROCm Training & Cluster Ops** | Native Windows 11 16 GB QLoRA training script (`Train_8B_Local_Win_ROCm.ps1`), 1-click cluster start/pause/gaming-mode scripts (`Start_Bots.ps1`, `Stop_Bots_For_Gaming.ps1`, `_run_lawrence_fg.ps1`, `_run_mathwhiz_fg.ps1`), and LAN Wi-Fi project sync kit. |

---

## Pretrained Models on Hugging Face (Fits Co-Resident in 16 GB VRAM)

| Brain | Model / Weights | Hugging Face Repo | VRAM (`Q4_K_M`) |
| :--- | :--- | :--- | :---: |
| **1. Lawrence Meta-Brain** | Cross-domain RL coordinator (`5,825` params) | [`lamonster87/lawrence-metabrain`](https://huggingface.co/lamonster87/lawrence-metabrain) | CPU |
| **2. ScienceBot Mk8 (8B)** | `Qwen/Qwen3-8B` (`83.3%` real-catalog gate, `100%` AST) | [`lamonster87/sciencebot-8b-gguf`](https://huggingface.co/lamonster87/sciencebot-8b-gguf) | `5.74 GB` |
| **3. CodeBot (8B)** | Scientific Python debugger, Tool-Forge & Critic (`2.0` / `3.0` Qwen3-8B) | [`lamonster87/codebot-8b-gguf`](https://huggingface.co/lamonster87/codebot-8b-gguf) | `~5.4 GB` |
| **4. MathWhiz / MathBot** | `FourMindBrain` (`active_brain.pt` Ckpt `#338`) + `mathwhiz-distill:1.5b` | [`lamonster87/mathwhiz-prover`](https://huggingface.co/lamonster87/mathwhiz-prover) | `1.28 GB` + CPU |

Total co-resident cluster VRAM: **`~12.4 GB / 16 GB`** with Ollama Flash Attention + `q8_0` KV cache (`OLLAMA_MAX_LOADED_MODELS=3`).

---

## Quick Start

### 1. Run Lawrence + ScienceBot + CodeBot (`:8000`)
```powershell
cd hive_mind
cp .env.example .env   # add your local settings
pip install -r requirements.txt
uvicorn api_server:app --host 0.0.0.0 --port 8000
# Dashboard: http://127.0.0.1:8000/science | Classroom: http://127.0.0.1:8000/classroom
```

### 2. Run MathWhiz / MathBot Standalone (`:8765`)
```powershell
cd mathwhiz
pip install -e .
python -m math_whiz.cli web --host 0.0.0.0 --port 8765 --workers 2
```

### 3. Run LocalGravity Mobile & Desktop Agent (`:8420`)
```powershell
cd local_gravity
pip install -r requirements.txt
python run.py --host 0.0.0.0 --port 8420
```

### 4. Train ScienceBot or CodeBot Locally on 16 GB ROCm (Windows 11)
```powershell
# Example: 4-Stage QLoRA SFT -> Margin-Capped DPO -> Execution-Verified RLVR -> Q4_K_M GGUF
.\bot_transfer_kit\Train_8B_Local_Win_ROCm.ps1 -Target codebot -ModelName codebot-3.0-8b -BaseModel Qwen/Qwen3-8B -SftEpochs 1 -MaxGrpoMinutes 90 -SkipAutoPromote
```

---

## License
Apache 2.0 (see individual subproject headers).
