# Math Whiz Challenger Starter Kit

Welcome to the **PvP Math Bot Arena**. This self-contained starter kit lets you—or your own AI coding suite (Antigravity, Cursor, Claude Code, Codex)—take a **brand-new PyTorch neural network from zero**, train it, harden it with strict self-checking, connect optional formal translation / Lean 4 search, and pit it live against the host SER5 Math Whiz champion and other challengers.

## Quick Start (3 Commands)

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the starter PyTorch Policy/Value Neural Net from scratch (~1 second on CPU)
python -m bot.train_from_scratch --epochs 30

# 3. Launch your Challenger Local Dashboard & PvP Control Center (port 8790)
python -m ui.local_arena
```

Then open **http://127.0.0.1:8790**, register your bot handle against **http://mathwhiz-host:8765**, click **Battle Host PvP Arena**, or hand this whole folder to your AI suite with **`AI_BUILDER_GUIDE.md`** to upgrade your bot all the way from Stage 1 to Stage 8!
