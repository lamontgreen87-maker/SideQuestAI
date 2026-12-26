# Gaming PC Transfer Kit & Gaming Mode Controls

Everything here is in `C:\dt\bot_transfer_kit\`:

## 1. Transfer `hive_mind` + `mathwhiz` + scripts over Wi-Fi to your new Gaming PC
1. On **this PC**, double-click **`1_Send_Projects_Over_Wifi.bat`** (choose **`1` Fast Core** — skips the ~15.6 GB regenerable `finetune`, `bounty_repos`, and `lean_workspace` caches so it finishes in seconds, or **`2` Full** to copy everything).
2. A temporary token-protected local HTTP server opens on port `8787` and prints a single PowerShell command (`irm "http://192.168.1.208:8787/bootstrap.ps1?t=..." | iex`).
3. On your **new RX 9060 XT 16 GB PC** (on the same home Wi-Fi), open **PowerShell**, paste that one command, and press **Enter**:
   - It verifies SHA-256, extracts everything to `C:\dt\`, and offers to run `Setup_New_Gaming_PC.ps1` (installs Python deps + editable `math-whiz` + creates Desktop shortcuts).
4. Once extracted cleanly, close the transfer window here (`Ctrl+C`) and delete `C:\dt\bot_transfer_kit\dist\BotTransferPackage.zip` whenever you want that disk space back.

## 2. Pause Bots for Gaming / Resume After Gaming
- **`Toggle_Gaming_Mode.bat`** (or Desktop shortcut **`Toggle Gaming Mode (Bots)`**):
  - **If bots/Ollama are active ->** stops ScienceBot / Lawrence Classroom (`:8000`), MathWhiz (`:8765`), unloads all models from Ollama (`keep_alive=0`), and stops Ollama so **100% of your 16 GB GPU VRAM, CPU, and RAM are free for gaming**.
  - **If paused ->** brings Ollama, Classroom + ScienceBot (`:8000`), and MathWhiz (`:8765`) right back up.
- Individual one-click controls:
  - **`Pause_Bots_For_Gaming.bat`** (`Stop_Bots_For_Gaming.ps1`)
  - **`Resume_Bots.bat`** (`Start_Bots.ps1`)

## 3. Train `8B` Bots Locally on Your New PC (`RX 9060 XT 16 GB` + `32 GB` DDR5)
Because `8B` full-`bfloat16` weights (~`16 GB`) exceed a `16 GB` card during LoRA/DPO/GRPO, both [train_codebot_2.py](../hive_mind/train_codebot_2.py) and [train_mk4_grpo_rlvr.py](../hive_mind/train_mk4_grpo_rlvr.py) now support **`--qlora-16gb`** (`4-bit NF4` + `paged_adamw_8bit` + CPU `bfloat16` final merge inside `32 GB` RAM).

1. On your new PC, install the **AMD Adrenalin WSL2 driver** for Windows 11 and install Ubuntu 24.04 in WSL2 (`wsl --install -d Ubuntu-24.04` in Admin PowerShell, then reboot/finish creating your Ubuntu username).
2. Double-click **`2_Train_8B_On_New_PC.bat`** and pick **`3`** (**Configure WSL2 + ROCm Training Environment**) — or run:
   ```powershell
   .\Configure_WSL_Training.ps1 -RunSetup -InstallRocm
   ```
   This sets `%USERPROFILE%\.wslconfig` (`memory=24GB`, `swap=16GB` so the final CPU `8B` merge fits comfortably) and sets up `~/rocm_train_venv` + PyTorch ROCm + `ROCm/bitsandbytes` (`gfx1200`).
3. To launch an overnight (`~hours`) local training run, double-click **`2_Train_8B_On_New_PC.bat`** (`1` = `codebot-8b`, `2` = `sciencebot-mk6-8b`). It automatically pauses live bots/Ollama first so the GPU is 100% dedicated to training, builds datasets, exports the finished `Q4_K_M.gguf` into `C:\dt\models\`, and imports it into Ollama.
