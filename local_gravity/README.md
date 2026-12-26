# LocalGravity — Self-Hosted Antigravity Clone & Full PC Remote (RX 9060 XT + Tailscale)

A self-hosted, phone-friendly agentic IDE and **full Windows PC remote control portal**, tuned for an **AMD Radeon RX 9060 XT (16GB VRAM)** via **Ollama** or **LM Studio**, designed to be controlled securely from your phone over **Tailscale**.

## Features

- **Phone-First Tailscale Portal (PWA)**: Mobile bottom navigation (`Chat` | `PC Remote` | `Artifacts` | `Files`), automatic Tailscale `100.x.x.x` & MagicDNS discovery, and Passcode + 30-day HttpOnly session cookie lock.
- **Full Windows PC Control via AI & Direct Remote UI**:
  - **AI Tools**: Full filesystem access across drives, Windows PowerShell execution (`run_command`), live telemetry (`system_status`), process manager (`list_processes`, `kill_process`), live desktop screenshots (`capture_screen`), window switcher (`list_windows`, `focus_window`), mouse/keyboard/media/app launcher (`desktop_action`), and approval-gated power control (`power_control`: lock/sleep/restart/shutdown).
  - **Direct PC Remote Tab**: View CPU/RAM/Disks/VRAM, tap **📸 Capture** to see your Windows desktop live and **tap anywhere on the image to click your PC**, type text, control volume/media, switch windows, run quick PowerShell commands, kill processes, or lock/restart your PC.
- **Antigravity Workflow Features**: Streaming `<think>` blocks, live **Task Progress** checklist (`update_steps`), pulsing focus status, inline colored diffs, and rich Markdown **Artifacts** (`implementation_plan.md` with **Proceed / Request Changes** approval bar).

## Quick Start (Windows + Tailscale on Phone)

### 1. Pull a coding model in Ollama (or start LM Studio)
```powershell
ollama pull qwen3:14b
# or
ollama pull qwen2.5-coder:14b
```

### 2. Start LocalGravity with Tailscale Support
```powershell
# Basic launch (prints your Tailscale URL & Access Passcode):
.\start_9060xt.ps1 -StartOllama

# Recommended for iPhone/Android HTTPS + "Add to Home Screen" PWA:
.\start_9060xt.ps1 -StartOllama -TailscaleServe

# If accessing http://<tailscale-ip>:8420 directly and Windows Firewall blocks port 8420 (run as Admin once):
.\start_9060xt.ps1 -OpenFirewall -StartOllama
```

### 3. Open on Your Phone
1. Ensure **Tailscale** is connected on both this Windows PC and your phone.
2. Open the **Tailscale URL** (or HTTPS MagicDNS URL if using `-TailscaleServe`) printed in the terminal.
3. Enter the **Access Code** (e.g. `LG-xxxxxx`, also changeable in **⚙ Settings** or via `-Passcode`).
4. *(Optional)* Tap **Share → Add to Home Screen** on iOS or **Install App** on Android for a full-screen remote app experience.

## Running Tests
```powershell
python -m pytest -v
```
