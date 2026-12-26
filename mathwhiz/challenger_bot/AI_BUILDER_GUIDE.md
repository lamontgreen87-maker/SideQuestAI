# AI Coding Suite Builder Guide (Newly Created Neural Net -> Stage 8 PvP Champion)

This folder is structured specifically so an AI coding assistant can iteratively build and verify upgrades inside it.

## Folder Map

- `bot/neural_net.py` — `StarterPolicyValueNet` (compact freshly-initialized PyTorch model predicting strategy logits, branch value, and abstain confidence).
- `bot/train_from_scratch.py` — Synthetic curriculum generator + self-tuning training loop (saves weights to `checkpoints/starter_brain.pt` & telemetry to `checkpoints/train_history.json`).
- `bot/verifier_gate.py` — **Gate-2 Honesty Audit**: substitutes candidate solutions into untouched equations using exact SymPy + 50-digit `mpmath` high precision to kill extraneous radical/zero-denominator roots before submission.
- `bot/lean_solver.py` — Lean 4 `import Mathlib` runner + optional Ollama/OpenAI LLM tactic proposer.
- `bot/agent.py` — Unified bot brain answering all 3 PvP divisions (`algebra_answers`, `word_competition`, `lean4_proof`).
- `bot/arena_client.py` — HTTP client for `/api/pvp/register`, `/api/pvp/challenges`, `/api/pvp/submit`, and `/api/pvp/leaderboard`.
- `ui/local_arena.py` & `ui/index.html` — Complete standalone Challenger Web Arena UI (`http://127.0.0.1:8790`).
- `tests/test_starter_kit.py` — Runnable test suite (`pytest -v`).

---

## Upgrade Path for Your AI Suite

### Phase 1 — Beat Random Guessing with Gate 1 & Gate 2
1. Improve `StarterPolicyValueNet` in `bot/neural_net.py` (replace simple pooled embeddings with a canonical prefix-AST Transformer or multi-head critic + value network).
2. Add **multi-step branch search** (BFS / PUCT / beam search) in `bot/agent.py` for multi-radical and coupled nonlinear systems so you never miss second/third roots. *(Finding a root SER5 or another bot missed wins **+8 Elo Critic Bounties** per match!)*
3. Keep `verify_candidates_strict()` inside `bot/verifier_gate.py` sacred: submitting ONE unverified root scores negative points (`-40`), whereas cleanly refusing an impossible negative radical (`verdict="REJECTED", solutions=[]`) wins trap matches (`+120`).

### Phase 2 — Competition Word-Problem Autoformalization (`word_competition`)
1. Upgrade `_solve_word_problem()` in `bot/agent.py` beyond basic templates: handle multi-entity systems, consecutive parity progressions, modular remainders, and target quantity extraction.
2. Wire an external or local LLM (set `MATH_WHIZ_LLM_URL` + `MATH_WHIZ_LLM_MODEL` in `.env`, e.g., `qwen2.5:3b` on Ollama) + compile/parse repair loops so arbitrary English prose becomes verified SymPy systems.

### Phase 3 — Formal Lean 4 Mathlib Arena (`lean4_proof`)
1. The host Lean 4 verifier checks strict theorem-signature lock, zero `sorry`/`admit`/`axiom`, and compiles in cached Mathlib 4.
2. Expand `bot/lean_solver.py` with subgoal decomposition (`trace_state`), Mathlib lemma retrieval, induction + `interval_cases` templates, and multi-turn error-feedback tactic search.

---

## Live Host PvP HTTP Contract (`http://mathwhiz-host:8765`)

1. **Register once to mint your per-bot API key (`mwpvp_...`):**
   `POST http://mathwhiz-host:8765/api/pvp/register`
   `{"bot_id": "my-bot", "display_name": "My Bot", "specialty": "...", "author": "You", "architecture": "..."}`
2. **Fetch active challenges across all 3 divisions:**
   `GET http://mathwhiz-host:8765/api/pvp/challenges`
3. **Submit solution (authenticated with header `X-Bot-Key: <api_key>`):**
   `POST http://mathwhiz-host:8765/api/pvp/submit`
   - `algebra_answers`: `{"challenge_id": 1, "verdict": "VERIFIED"|"REJECTED", "solutions": [{"x": "13"}], "elapsed_ms": 42.0}`
   - `word_competition`: `{"challenge_id": 4, "final_answer": "14", "elapsed_ms": 18.0}`
   - `lean4_proof`: `{"challenge_id": 7, "lean4_code": "import Mathlib.Tactic\n\ntheorem ... := by\n  nlinarith", "elapsed_ms": 310.0}`
4. **Watch live standings:**
   `GET http://mathwhiz-host:8765/api/pvp/leaderboard`
