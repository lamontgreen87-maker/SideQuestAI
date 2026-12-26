# Math Whiz — Autonomous Math-Native Investigator

A self-searching, self-checking mathematical AI built to **think in symbolic math**, avoid blind guessing, verify every answer against untouched original constraints, and periodically fine-tune a small custom PyTorch brain on verified breakthroughs.

## Core Architecture

1. **The Chalkboard (`ChalkboardState`):** Holds equations, canonical variables (`v0, v1, ...`), substitution ledger (`u -> expr`), domain restrictions (`denom != 0`, `radicand >= 0`), and dead-end branches deterministically in RAM.
2. **Outer Investigation Loop:** `OBSERVE -> COMPARE -> HYPOTHESIS -> EXPERIMENT -> ANALYZE -> CONCLUDE` (iterative spiral).
3. **Gate 1 — Nested Hypothesis Loop (`Observe -> Compare Multiple -> Conclude`):**
   - Scans AST structure & runs fast numerical probes (`Observe`).
   - Pulls multiple past solved wins + multiple mathematical lenses with 1-step dry-run previews (`Compare Multiple`).
   - Picks an evidence-backed strategy with explicit predictions & falsifiers—or refuses to guess (`Conclude`).
4. **Gate 2 — Multi-Angle Self-Check (`Final Conclude`):**
   - Substitutes candidates back into the **untouched original equation(s)** (symbolic + 50-digit high-precision `mpmath`).
   - Audits domain traps (divide-by-zero, extraneous roots from squaring, negative logs).
   - Sweeps for missed roots before tagging `VERIFIED`, `PARTIAL`, or `REJECTED`.
5. **Custom Small PyTorch Math Brain + Sleep Trainer:**
   - Transformer encoder over canonical prefix AST math tokens + candidate dry-run features (~2M–15M params, CPU-friendly on 32GB SER5).
   - Weekly/periodic Sleep fine-tuning updates from `VERIFIED` traces + caught traps + replay buffer, promoted only if it beats the previous checkpoint in the Arena Gatekeeper.

## Quick Start

```powershell
# Run tests
pytest

# Check system status & arena stats
python -m math_whiz.cli status

# Solve a custom equation with full scientific notebook trace
python -m math_whiz.cli solve "sqrt(x + 3) + x = 9"

# Run one autonomous hunt + investigate cycle (finds SymPy-stumping equations & investigates them)
python -m math_whiz.cli hunt --count 10

# Run a Sleep self-tuning cycle on verified traces (only promotes if new brain beats old brain)
python -m math_whiz.cli sleep

# Run Brainstorm Mode (invents hard SymPy-stumping equations, tries to solve them, & learns)
python -m math_whiz.cli brainstorm --count 5 --auto-finetune

# Run Physics Mode (kinematics, relativity, RC circuits, oscillators, orbital problems)
python -m math_whiz.cli physics --count 4

# Run continuously (hunt -> brainstorm -> league -> sleep cycles on your SER5)
python -m math_whiz.cli daemon --hunt-batch 12 --sleep-every 5 --with-league --with-brainstorm

# Run one daily multi-bot competition & debate round (plus Sleep learning)
python -m math_whiz.cli league --challenges 4 --learn

# Start the mobile-friendly Web Arena UI (view on PC or phone over Tailscale / Cloudflare Tunnel)
python -m math_whiz.cli web --host 127.0.0.1 --port 8765
# For remote phone access over Tailscale/Tunnel, bind 0.0.0.0 with a token:
# python -m math_whiz.cli web --host 0.0.0.0 --port 8765 --token YOUR_SECRET_TOKEN
```
