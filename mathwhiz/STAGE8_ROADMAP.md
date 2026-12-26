# Stage 8 Readiness Curriculum Roadmap (Road to Open Discovery)

Math Whiz reaches **Stage 7/8** by mastering algebraic solving, Olympiad SOS inequalities, Rung 3 modular/inductive proofs, Mathlib 4 analysis bounds, and 5 Millennium-adjacent reduction families. Crossing cleanly into **Layer 8 (Open Frontier Discovery)** requires moving beyond built-in generators into unscripted Lean 4 theorem proving and external `.lean` conjectures.

---

## The 5-Track Layer 8 Training Curriculum

| Track | Focus | Target Theorems / Examples | Autonomous Practice |
| :--- | :--- | :--- | :--- |
| **Track A (`putnam_algebra`)** | Multi-variable cyclic & symmetric Olympiad bounds without templates | `3(ab+bc+ca) ≤ (a+b+c)²`, `(a+b)² ≤ 2(a²+b²)` | Seeded in `stage8_queue` (`Difficulty 1–4`), drilled by Auto-Pilot |
| **Track B (`analytic_calculus`)** | Exponential, trig & Hilbert `InnerProductSpace` norms | `x + 1 ≤ exp x`, `0 ≤ 3 + 4cos θ + cos(2θ)`, `‖u+v‖²+‖u-v‖² = 2‖u‖²+2‖v‖²` | Verified zero-`sorry` in `Mathlib 4.36.0` |
| **Track C (`number_theory`)** | Modular arithmetic (`mod 2..8`), induction & Boolean SAT cuts | `(n*(n²-1)) % 6 = 0`, `n + 1 ≤ 2^n`, SAT resolution | Explicit subgoal `rw` + `interval_cases` + induction |
| **Track D (`autoformalize_audit`)** | Competition prose -> SymPy / Lean 4 + Gate-2 filtering | Ratios, consecutive integers, Vieta sums, Fermat remainders, impossible-root traps | Measured by `benchmark --word-only` (`12/12`) & Readiness Exam |
| **Track E (`open_conjecture_queue`)** | External MiniF2F / PutnamBench / FormalConjectures `.lean` files + LLM Search | Custom `.lean` goals imported into `stage8_queue` (`is_external_open=1`) | Auto-Pilot `stage8_drill` chips away at `QUEUED` items continuously |

---

## Checking Layer 8 Readiness (CLI & Web UI)

1. **Run the Formal Stage 8 Readiness Exam:**
   ```powershell
   python -m math_whiz.cli stage8-exam --record
   ```
   Grades:
   - **Part 1 (10 Lean 4 tests):** 8 unseen multi-track Mathlib goals (`:= by sorry`) + **2 false claims that MUST fail safely without `sorry`**.
   - **Part 2 (4 Competition Translation tests):** Pure English problems verified end-to-end.
   - **Part 3 (Infrastructure Audit):** Checks Stage 7 status, `>=25` proved theorems / `>=20` DPO pairs, external competition baseline, and whether a generative LLM (`MATH_WHIZ_LLM_URL` + `MATH_WHIZ_LLM_MODEL`) is attached.

2. **Drill & Add External Open Problems:**
   ```powershell
   # View live Stage 8 curriculum queue & readiness
   python -m math_whiz.cli stage8-roadmap

   # Enqueue an external .lean file (e.g., from MiniF2F, PutnamBench, or FormalConjectures)
   python -m math_whiz.cli stage8-add path/to/conjecture.lean --domain number_theory --open
   ```

3. **Activate Generative Open-Conjecture Reasoning (Final Step for True Open Research):**
   - Pull a math/code model in Ollama (e.g. `ollama pull qwen2.5-math:7b`) and add to `.env`:
     ```env
     MATH_WHIZ_LLM_URL=http://127.0.0.1:11434/v1
     MATH_WHIZ_LLM_MODEL=qwen2.5-math:7b
     ```
   - Optionally fine-tune your own LoRA adapter on your growing SFT/DPO trace archive (`data/finetune/math_whiz_sft_all.jsonl`) via `data/finetune/train_lora_mathwhiz.py`.
