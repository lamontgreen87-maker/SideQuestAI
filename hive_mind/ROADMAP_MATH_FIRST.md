# ScienceBot 4B — Math-First & Universal Modeling Roadmap (`v8` → `v9`)

**North Star:** Build a `4B` model that explains almost anything through **math first, code second, explanation last** — defining variables with units, deriving governing equations and analytical bounds, verifying numerically in Python, and enforcing honest scientific controls.

---

## Phase 1: `v8-4B` Training & Proof *(In Progress on H100 NVL `8vr6534506qmvh`)*
- **Training Corpus:**
  - `19,947` SFT examples (`~18.9M` tokens): `science.db` (`~4,489` verified articles) + `5,473` Python-verified Math-First, Scientific-Method & Field-Data SFT (`22` families).
  - `9,041` DPO pairs: `5,470` targeted Math-Bug / No-Control / Field-Bug DPO + `120` novelty-upgrade DPO + on-policy/domain pairs.
- **Runtime & Prompt Enforcement:**
  - `"math_derivation"` Key #1 in `export_training_data.py`, `v8_synthetic_lab.py`, and `Modelfile.sciencebot-4b`.
  - `science_bot.py`: `+300` selection priority for valid `math_derivation`, physical `assert` guards before `PASS`, and **Blind Critic Math Audit** (equations + code + measured output only).
- **Success Gate:** `>= 5/6` strict 1-shot (`0` repairs) on `run_v8_phd_exam()` (`gwosc_signal`, `gwosc_null`, `exoplanets_density`, `pantheon_lcdm`, `math_error_prop`, `math_power_law_mle`), plus `sidequestai.org` deploy (`data.json` trimmed/split under `25 MiB` Cloudflare Pages limit).

---

## Phase 2: `v8` Live Rollout & Self-Play Mining
- Run `v8-4B` on real Open Catalogs (`exoplanets`, `pantheon_sne`, `earthquakes`, `gwosc`) and raw field datasets.
- Auto-capture any Critic `VERDICT: FATAL_ERROR` (unit mismatch, dof error, autocorrelation neglect, confounder miss) into `live_math_dpo.jsonl` as `(prompt, repaired_pass, broken_math_bug)`.
- **Success Gate:** `pass_pct >= 85%`, `unique_leads > 0`, `high_nov85 > 0`.

---

## Phase 3: `v9` Ordered Scientific Method Workup & Retry Loop (*"Full Workup on Any Physics Question"*)
Give `4B` a strict, step-by-step **order of operations** so when you ask any physics question, it produces a complete, verified scientific workup from first principles (with automatic retries if a check fails):

### Strict 5-Step Scientific Method Order (Enforced in JSON Keys & Training)
1. **Step 1 — Problem Deconstruction (`variables_and_assumptions`):**
   - Extract given quantities, convert mixed units to SI/natural units, list target unknowns, and state the physical regime & simplifying assumptions.
2. **Step 2 — Hypothesis & First-Principles Math (`math_derivation`):**
   - State the falsifiable hypothesis / expected scaling, derive governing equations from conservation laws or first principles, verify dimensions (`LHS == RHS`), and compute a limiting-case / order-of-magnitude bound before coding.
3. **Step 3 — Computational Test + Controls (`experiment_code`):**
   - Translate the equations into Python, run the calculation, include **limiting-case / negative controls** and `assert` physical bounds (`np.isfinite`, positivity, conservation), retrying automatically (`max_retries = 3–5`) on any error.
4. **Step 4 — Error Analysis & Falsification Verdict (`error_and_verdict`):**
   - Propagate uncertainties / sensitivity to assumptions, state the verdict (`CONFIRMED` / `FALSIFIED` / `INCONCLUSIVE`), and note where the regime breaks down.
5. **Step 5 — Complete Workup & Next Frontier (`workup_and_next_step`):**
   - Present the final quantitative answer with units, physical takeaway, and the sharpest next experiment / open question.

### `v9` Training Additions
- **Ordered Workup SFT + DPO:** Scenario-based physics & engineering questions trained strictly in Steps `1 -> 2 -> 3 -> 4 -> 5` (DPO rejects out-of-order guessing, missing units, or skipped controls).
- **Multi-Turn Self-Correction (`self_repair_sft` + DPO):** *Attempt 1 failure → read traceback/assertion → Attempt 2 fix* so retries reliably converge.
- **Post-SFT GRPO / RLVR:** `150–300` GRPO steps rewarding exact numerical agreement + clean Python execution + full 5-step structure within retry budget.
- **Success Gate:** `>= 90%` accuracy on held-out physics workups within `<= 3` retries.

---

## Phase 4: `ScienceBot Mk2` Multi-GPU Cluster Run *(Completed — `20/33 = 60.6%` Benchmark Score, vs `Mk1` `21.2%`)*
- **Multi-GPU DDP (`train_qwen3_4b_ddp.py`):** Trained on `2× NVIDIA L40S` in `bf16` (`9,161` zero-dilution Math-First SFT + `7,848` DPO pairs) and quantized to `sciencebot-mk2.Q4_K_M.gguf` (`lamonster87/sciencebot-4b-gguf`).
- **Controlled `<think>` Scratchpad (`mk2_think_sft.jsonl` + `mk2_think_dpo.jsonl`):** Short, disciplined **`WHAT ↔ HOW ↔ WHY` Bidirectional Debate** inside `<think>` (`[WHAT - Empirical & Units]` → `[HOW - Equations & Code]` → `[WHY - First Principles & Pitfall Check]`).
- **Graded Benchmark Jump (`Mk1` → `Mk2`):**
  - **PhD Exam:** `2/6` → **`3/6` (`50%`)**
  - **Scientific Workup:** `3/8` → **`6/8` (`75%`, `0` retries)**
  - **Equation Maze:** `0/5` → **`4/5` (`80%`, Attempt 1)**
  - **PhD Pitfalls & Chemistry Diagnostics:** `2/14` → **`7/14` (`50%`, Pitfalls `5/6 = 83.3%`)**
  - **Double-Blind Physics & Honest Null:** **`2/2` (`100%`)**
- **Live Field Trial (In Progress):** Goal of **`1,000` Verified `Mk2` Findings** across RTX 4090 (`6×` parallel burst) + overnight local Radeon iGPU, graded across 5 quality tiers (**Frontier `≥85`/Unique**, **Strong `70–84`**, **Solid `55–69`**, **Baseline `<55`**, **Instrument Data-First**).

---

## Phase 5: `ScienceBot Mk3` — The 6-Step Scientific Engine *(Trained on NVIDIA H100 80GB HBM3 & Deployed Live)*
While `Mk2` mastered **how to verify equations** (`WHAT ↔ HOW ↔ WHY`), `Mk3` bakes the complete **6-Step Experimental Scientist Loop**, **Historical Lab Archive Retrieval** ("if available"), **Field-Data Hygiene**, and **100% Non-Empty `<think>` Contrastive DPO** into `Qwen3-4B`:

### H100 Training & Export Summary (`train_qwen3_4b_ddp.py`)
- **Stage 1 (Sequence-Packed bf16 LoRA SFT, `r=64`, 2 Epochs):** `11,637` examples (`27.37M` tokens, 100% grounded `<think>` coverage across single-turn + 2-round active experiments, plus 9 field-data/chemistry/catalog-schema families) → final `loss = 0.1071`, **`96.1%` token accuracy**.
- **Stage 2 (`<think>`-Contrastive DPO):** `4,028` preference pairs (`2,528` `Mk3` 6-step + overnight `Mk2` `<think>` failure contrast + `1,500` `Mk2` anchors) → `loss = 0.0051`, **`99.4%` reward accuracy** (`margin = 17.82`).
- **Artifacts:** Merged, quantized to `sciencebot-mk3.Q4_K_M.gguf` (`2.50 GB`, `4.95 BPW`), uploaded to `lamonster87/sciencebot-4b-gguf`, and registered in local Ollama (`Modelfile.sciencebot-mk3`) with native `Qwen3` ChatML + `<think>` support.

### The 6-Step `Mk3` Cognitive & Experimental Loop
1. **OBSERVE:** Extract raw empirical measurements, units, sample sizes, and noise floors directly from data, catalogs (`GWOSC .hdf5`, `Pantheon+`, `NASA Exoplanets`, `USGS`), or papers *first*—no pre-assumed conclusions.
2. **COMPARE:** Quantitatively contrast what was observed against a baseline scaling law, competing mechanism, confounder-controlled stratum, or null distribution to isolate a real tension, residual, or regime break.
3. **HYPOTHESIS:** Synthesize a crisp, falsifiable mathematical prediction ($H_1$ vs $H_0$) directly from the tension between **Observe** and **Compare**.
4. **EXPERIMENT:** Design and execute a controlled Python experiment (parameter sweep, crucial high-regime test, multivariable ablation, or Monte Carlo permutation null) in the sandbox.
5. **ANALYZE:** Quantitatively decompose the **actual measured sandbox output**—residual RMS ratios, bootstrap uncertainties ($\pm \sigma$), $t$/$p$-values, and any discrepancy against the Step-3 Hypothesis.
6. **CONCLUDE:** State a concrete, quantitative final verdict (`CONFIRMED`, `REFINED_BY_EXPERIMENT`, or `FALSIFIED_HONEST_NULL`) anchored strictly in the analyzed measurements.

### `Mk3` Training Flywheel (Powered by the `1,000` `Mk2` Verified Findings)
- **Tier-Contrastive Hypothesis DPO (`mk3_hypothesis_dpo.jsonl`):**
  - Harvest the `1,000` verified `ScienceBot Mk2` runs by quality score tier:
    - **`chosen`:** **Frontier (`≥85` / Unique)** and **Strong (`70–84`)** runs rewritten/verified in explicit `[OBSERVE] → [COMPARE] → [CONCLUDE: Hypothesis]` trace format.
    - **`rejected`:** Shallow **Baseline (`<55`)** textbook re-checks, circular hypotheses that assume the conclusion without comparison, or disconnected formulas.
- **`Sci-Scout` Upgrade (`science_bot.py`):**
  - Require `Sci-Scout` to emit explicit `OBSERVE:`, `COMPARE:`, and `CONCLUDE (HYPOTHESIS):` blocks on every arXiv and Data-First run before workers write code.
- **`Mk3` Graduation Gate:**
  - Shift the live discovery distribution from mostly Baseline (`<55`) to **`≥50%` Strong/Frontier (`≥70`)** verified discoveries, while pushing the 5-suite PhD/Workup/Maze/Diagnostics benchmark from `60.6%` (`Mk2`) → **`≥85%` (`Mk3`)**.
