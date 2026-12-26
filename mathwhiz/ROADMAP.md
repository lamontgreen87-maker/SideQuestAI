# Math Whiz — Multi-Month Roadmap (Distilled LLM, DeFi Bounties & Frontier Math)

> **Companion documents:** [STAGE8_ROADMAP.md](file:///c:/math%20whiz/STAGE8_ROADMAP.md) (Layer 8 curriculum tracks & CLI commands) • [README.md](file:///c:/math%20whiz/README.md)  
> **Scope & Honesty Note:** Open **Millennium Prize Problems** are humanity's hardest unsolved mathematical challenges. No honest roadmap promises an automated bot solving an open Millennium problem in six months. Instead, this roadmap measures real, falsifiable progress along **three coupled tracks**:
> 1. **Distilled LLM Intelligence (`mathwhiz-distill`):** turning a 1.5B–32B compiler-verified model from passive `SFT + static DPO` into an **RLVR / GRPO + Mathlib-RAG + stateful-search** prover.
> 2. **DeFi Bug Bounty Cruncher:** turning static/single-PoC alerts into **stateful Foundry invariant fuzzing + mainnet-fork economic-profit exploits** capable of triaged **Sherlock / Code4rena / Cantina** payouts.
> 3. **Frontier Mathematical Research:** climbing from blind Olympiad/MiniF2F mastery through `Stage 9 Grad v4`, `Compfiles`, and `PutnamBench`, onto `FormalConjectures` / Erdős sub-lemmas, upstream **Mathlib v4** contributions, and formal reductions on Millennium-adjacent problems.

---

## 0. Verified Baseline (Day 0 — December 2026)

| Signal / Metric | Observed Today | Source |
| :--- | :--- | :--- |
| **Overall Evolution Level** | **Level 8.2** (`47.6%`, *"Blind Olympiad & MiniF2F"*) | `/api/progress` -> `evolution.millennium_struggle` |
| **Sub-level `8.1` (Geom v6+v7 & DeFi v1)** | **100.0%** (`48/48`, gate met) | `/api/progress` |
| **Sub-level `8.2` (Blind Comp + MiniF2F)** | **38.6%** (`194/502`, gate not met) | `/api/progress` |
| **Sub-level `8.3` (Stage 9 Grad v4)** | **43.8%** (`7/16`, gate not met) | `/api/progress` |
| **Sub-level `8.4` (LLM Bench & Stumper Duels)** | **55.0%** (`25` duels: `19` SER5 wins, `12` rivals stumped, `10` LLM stumped; `llm_benchmark.latest = null`) | `/api/progress` & [benchmark.py](file:///c:/math%20whiz/src/math_whiz/benchmark.py) |
| **Sub-level `9.0` (Putnam/Compfiles + Open v5)** | **0.5%** (`3/586`; `comp9:compfiles 0/233`, `comp9:putnambench 0/277`) | `/api/progress` |
| **External Corpus & Lean 4 Depth** | `297` proved / `219` queued / `681` deferred (`1,197` total; `24.8%` bridge); **`5,962`** Lean 4 verified proofs | Host DB / telemetry |
| **LLM Training Corpus** | **`10,249`** SFT / **`4,325`** DPO in DB (`11,574` SFT / `2,221` DPO full export); `distill_v2` staged (`train=2,642 \| eval=230 \| dpo=1,789`) | [distill.py](file:///c:/math%20whiz/src/math_whiz/distill.py), [llm_export.py](file:///c:/math%20whiz/src/math_whiz/llm_export.py) |
| **Confirmed Submittable DeFi Exploits** | **0** verified profitable exploits (recent `arbitrary_delegatecall` false positives fixed & regression-tested) | [defi_auditor.py](file:///c:/math%20whiz/src/math_whiz/defi_auditor.py), [defi_verifier.py](file:///c:/math%20whiz/src/math_whiz/defi_verifier.py) |
| **Millennium Prize Solved** | **0 / 6** (`millennium_solved = 0`) | `/api/progress` |

### Active Compute Topology & Operating Rule
- **Always-on Local Harvester (`$0/hr`):** SER5 (`27.9 GB` RAM, `4 GB` AMD Radeon iGPU) runs `mathwhiz-host` (`:8765`) + `mathwhiz-challenger` (`:8790`) continuously. Local inference is pinned to **`mathwhiz-distill:1.5b`** (`~1.4 GB` VRAM, `100% GPU`, zero swap thrashing), keeping `bounty_focus=false` on weekdays so compute builds SFT/DPO + Lean/Grad/Comp traces cleanly.
- **Targeted GPU Pod Bursts (Fridays / Weekends):** Short rental bursts (`1–4 hrs`) strictly for `7B`/`14B`/`32B` LoRA SFT, DPO, **RLVR / GRPO**, `Q4_K_M` GGUF quantization, and batch teacher distillation — never idle overnight, terminated (`DELETE` not left stopped with expensive volumes unless holding active checkpoints; verify old `EXITED` pod `mdiph85ep6b8du` `sciencebot-mk3-live` is cleaned up if unused).

---

## 1. Root-Cause Diagnosis: Why Both LLMs and Bounties Hit a Wall Today

| Subsystem | Observed Bottleneck in Current Code | Consequence |
| :--- | :--- | :--- |
| **Distilled LLM Training** ([distill.py](file:///c:/math%20whiz/src/math_whiz/distill.py)) | Trains `1.5B`/`7B` purely with `SFT` + static offline `DPOTrainer`; no held-out `run_llm_benchmark` score tracked yet (`latest = null`). | Good formatting and simple tactics, weak multi-step planning; cannot self-correct when a tactic changes the Lean goal state. |
| **Mathlib Lemma Retrieval** ([grad_mathlib.py](file:///c:/math%20whiz/src/math_whiz/grad_mathlib.py), [lean_prover.py](file:///c:/math%20whiz/src/math_whiz/lean_prover.py)) | `MathlibLemmaIndex` only scans 17 `_CURATED_MATHLIB_SCAN_DIRS`, caps at `45` `.lean` files per folder, matches only naive keywords, and `_retrieve_goal_lemmas(header)` never re-queries using intermediate goal states (`cur_state`). | On `comp9:compfiles` & `putnambench`, LLMs hallucinate nonexistent lemmas (`starConvex_slitPlane`, `euclideanHausdorffMeasure_smul`, `tendsto_iterate_efixedPoint`). |
| **Proof Search Depth** ([lean_prover.py](file:///c:/math%20whiz/src/math_whiz/lean_prover.py)) | `_best_first_proof_search` exists and branches on live `trace_state`, but is capped at `max_expansions=4`, `max_depth=3`, `raw_steps[:4]`, sorted only by `(_gcount, len(state), depth)` via cold subprocess probes. | Cannot sustain deep 8–20 step Olympiad or graduate proofs that require lemma subgoals (`have`), backward reasoning, or neural value scoring. |
| **DeFi Bounty Pipeline** ([defi_auditor.py](file:///c:/math%20whiz/src/math_whiz/defi_auditor.py), [defi_verifier.py](file:///c:/math%20whiz/src/math_whiz/defi_verifier.py), [bounty_feed.py](file:///c:/math%20whiz/src/math_whiz/bounty_feed.py)) | `bounty_feed.py` fetches Cantina/Sherlock repos and `verify_repo_exploits_with_forge` tries single `test*()` PoCs (`max_repairs=2`), checking only `[PASS]` instead of economic profit invariants or stateful multi-tx fuzzing. | Zero false positives now (good), but static per-function checks miss real contest bugs: cross-contract accounting drift, oracle manipulation, rounding/ERC4626 inflation, and re-entrancy across state transitions. |

---

## 2. Six-Month Execution Plan

### Month 1 (Weeks 1–4): `Lesson v2 -> v3`, Held-Out Evals & Compiler-Feedback RL (`RLVR / GRPO`)
**Theme:** Establish an honest baseline scorecard (`llm_benchmark`), ground the LLM in real local Mathlib declarations, and graduate from static SFT/DPO to **Reinforcement Learning with Verifiable Rewards (RLVR)** where `lean` and `forge` are the reward function.

- **Week 1 (Starting This Friday Morning Pod Burst):**
  - Freeze pre-Friday harvest cleanly (`llm_export.py` + `distill.py`), train **`Lesson v2`** on both `1.5B` (fast SER5 daily driver) and **`7B`** (Runpod-trained stronger reasoner) using the full `4,325+` DPO pairs and harvested `stumper_solve` traces.
  - Deploy `mathwhiz-distill-v2:1.5b` onto SER5 Ollama and immediately run the full held-out `run_llm_benchmark` (`word_suite_size=12`, `lean_suite_size=8`, `trap_suite_size=4`, `max_items_per_track=None`) via `POST /api/benchmarks/llm` so `llm_benchmark.latest` stops being `null`.
- **Weeks 2–3 (Full Mathlib Declaration Index + Subgoal RAG):**
  - Upgrade `MathlibLemmaIndex` in [grad_mathlib.py](file:///c:/math%20whiz/src/math_whiz/grad_mathlib.py): drop the `[:45]` per-dir file cap, expand beyond `_CURATED_MATHLIB_SCAN_DIRS`, preserve full namespace-qualified theorem names + type signatures (including `@[simp]` / `theorem` / `lemma` / `def` headers), and persist the index to disk (`SQLite FTS5` / BM25 + optional lightweight embedding index).
  - Wire `_retrieve_goal_lemmas` in [lean_prover.py](file:///c:/math%20whiz/src/math_whiz/lean_prover.py) to retrieve real Mathlib declarations **per live tactic state (`cur_state`)** inside `_best_first_proof_search`, passing verified names + signatures in the prompt with strict *"only cite provided identifiers"* constraints.
- **Week 4 (RLVR / GRPO Loop v1 in `distill.py`):**
  - Implement Group Relative Policy Optimization (**GRPO**) / compiler-feedback RL over hard `8.2`, `8.3`, and `Stage 4` prompts:
    - Sample `G = 8` completions per theorem from the `7B` LoRA policy.
    - Compile each candidate with `verify_lean_proof` / `_probe_lean_step_state` and SymPy trap falsifier.
    - Reward schedule: `+1.0` sorry-free proof (with length/efficiency bonus), `+0.3` valid goal-count reduction (`_gcount(new_state) < _gcount(init_state)`), `-0.5` hallucinated Mathlib identifier (`Unknown identifier`), `-1.0` `sorry`/`admit` cheat or wrong trap verdict.
  - Export **Lesson v3 (`1.5B` & `7B`)**.

**Month 1 Exit Gates:**
- `llm_benchmark.latest` populated & tracked per version (`v1` vs `v2` vs `v3`).
- `Stage 9 Grad v4 (8.3)`: `7/16 -> 12+/16` (`>=75%`).
- `Blind Olympiad & MiniF2F (8.2)`: `38.6% -> 65%+`.
- Hallucinated `Unknown identifier` errors on Lean traces cut by `>=50%`.

---

### Month 2 (Weeks 5–8): Deep Stateful Tree Search (`MCTS`/Value Head) & `32B -> 7B/14B` Distillation
**Theme:** Make search + small/medium models punch far above their parameter weight — the exact recipe behind modern competition provers (`AlphaProof` / `DeepSeek-Prover` pattern: persistent Lean REPL + neural value estimation + `have` decomposition).

- **Weeks 5–6 (Persistent Lean Worker & Deep Best-First / PUCT Search):**
  - Replace repeated cold subprocess `lake env lean` calls inside `_best_first_proof_search` ([lean_prover.py](file:///c:/math%20whiz/src/math_whiz/lean_prover.py)) with a warm persistent Lean 4 worker / server protocol so tactic expansions take milliseconds rather than seconds.
  - Lift search limits for frontier mode (`max_expansions: 4 -> 64+`, `max_depth: 3 -> 16`, `raw_steps[:4] -> [:8]`) and replace pure `(_gcount, len(state), depth)` sorting with a **PUCT / value-guided score** combining log-prob prior + `FourMindBrain` / learned tactic value head.
  - Add recursive **`have`-lemma decomposition**: when a step stalls, allow the LLM to propose a clean intermediate `have h_mid : ... := by sorry` subgoal, check numerical falsifier on `h_mid`, prove `h_mid` independently with its own budget, and plug it back in.
- **Weeks 7–8 (`32B` Teacher Burst -> `7B`/`14B` Student Distillation):**
  - Rent a `2x A100 80GB` or `H100` Runpod burst for a focused weekend batch: run a strong `32B` teacher (`Qwen2.5-Math-32B` / `Qwen3-32B` + search) over queued `Compfiles`, `PutnamBench`, and `MiniF2F` failures.
  - Collect **every compiler-verified trajectory + near-miss pruned branch** (`chosen` minimal proof vs `rejected` failing tactic sequence at identical `cur_state`) into **`Lesson v4` (`7B` + `14B` GGUF)**.
  - Upgrade SER5 if RAM/CPU allows running `7B Q4_K_M` selectively on frontier probes while keeping `1.5B` for rapid background triage (or offload heavy LLM probes to scheduled weekend Pod sessions).

**Month 2 Exit Gates:**
- `Blind Olympiad & MiniF2F (8.2)`: **`>= 85–90%` (Gate 8.2 cleared or nearly cleared)**.
- `Stage 9 Grad v4 (8.3)`: **`16/16` (`100%`, Gate 8.3 cleared)**.
- `comp9:compfiles` + `comp9:putnambench` (`Level 9.0`): **`0% -> 10–20%+` real Lean 4 verified solves** (up from `0/233` and `0/277`).

---

### Month 3 (Weeks 9–12): DeFi Bounty Cruncher v2 (Stateful Fuzzing + Mainnet Fork PoCs)
**Theme:** Build the exact verification machinery needed so reported findings are **real, high-signal, economically profitable bugs** worthy of **Sherlock / Code4rena / Cantina** submissions.

- **Weeks 9–10 (Real Protocol Harnesses & Mainnet Fork Execution):**
  - Upgrade `discover_repo_scope` and `ensure_bounty_repo_dependencies` in [defi_verifier.py](file:///c:/math%20whiz/src/math_whiz/defi_verifier.py):
    - Parse real protocol deployment graphs (proxy -> implementation bindings, vault -> strategy adapters, router -> pool callbacks) instead of auditing isolated single files.
    - Add pinned-block **`vm.createSelectFork(rpcUrl, blockNumber)`** support for live Immunefi/Cantina targets so PoCs test against actual on-chain reserves, oracles, and token decimals (`6`, `8`, `18`, fee-on-transfer, rebasing).
- **Weeks 11–12 (Stateful `invariant_*` Fuzzing & Economic Profit Gate):**
  - Extend `verify_repo_exploits_with_forge` in [defi_verifier.py](file:///c:/math%20whiz/src/math_whiz/defi_verifier.py) beyond single `test*()` calls:
    - Auto-generate **Foundry stateful invariant harnesses** (`targetContract`, `excludeArtifacts`, actor handler sequences with bounded deposit/withdraw/borrow/liquidate/swap actions, `runs >= 256`, `depth >= 32`) testing conservation invariants (`sum(shares) <= totalAssets`, `collateral >= debt`, zero free mint).
    - Harden `validate_poc_no_cheats` so a confirmed exploit requires **strict net economic gain** (`attackerBalanceAfter > attackerBalanceBefore` after repaying any flash loan, or concrete protocol insolvency/DoS proven from unprivileged caller role — never owner/admin `vm.prank(owner)` bugs).
  - Add a **Human Triage Packet** generator per confirmed hit (`severity`, `root cause diff`, `fork block`, `forge test -vvvv` trace, exact token profit, manual pre-submission checklist) — **never auto-submit to platforms without human sign-off** (avoiding reputation bans).

**Month 3 Exit Gates:**
- Automated Foundry stateful invariant suite + fork harness operational across `100%` of compilable Foundry repos in `data/bounty_repos/`.
- Zero false positives reaching the triage queue (`arbitrary_delegatecall`, `owner-only`, mock harnesses rejected deterministically).
- **First reproducible bug-bounty candidates** validated on live/recent Sherlock or Code4rena contest scopes (measured against post-contest disclosed audit reports first, then live active scopes).

---

### Month 4 (Weeks 13–16): Specialized `defi-prover` LLM & Challenger Co-Evolution
**Theme:** Specialize an adversarial Solidity/Foundry agent and turn the challenger container (`mathwhiz-challenger` on `:8790`) + internal league bots into an automated red-team / stumper factory.

- **Weeks 13–14 (Public Audit Dataset Ingestion & `defi-prover` GRPO):**
  - Harvest historical public audit reports + Foundry PoCs (e.g., DeFiHackLabs, Code4rena / Sherlock / Solodit public high/medium disclosures with reproducible commit hashes).
  - Train a specialized **`defi-prover` (`7B` / `14B`)** adapter where **RLVR rewards compilation + Foundry `forge test` exploit reproduction** on historical vulnerable commits (`+1.0` reproduces historical profit invariant with no cheats, `0.0` fails or cheats).
- **Weeks 15–16 (Adversarial Co-Evolution Loop with `mathwhiz-challenger`):**
  - Point `mathwhiz-host` (`:8765`) and `mathwhiz-challenger` (`:8790`) + [stage8_researcher.py](file:///c:/math%20whiz/src/math_whiz/stage8_researcher.py) at a shared curriculum exchange:
    - **Red-team challenger** synthesizes harder parametric math stumpers & subtle Solidity accounting traps designed to break the host's heuristics.
    - **Blue-team host** falsifies traps via SymPy/Lean/`forge`, proves valid conjectures, and logs the hardest failures directly into `Lesson v5` DPO/GRPO pairs.
  - Shift active weekend contest workflow onto **live Sherlock / Code4rena judging-pool contests** (higher hit rate for Medium/High bugs than heavily picked-over multi-year Immunefi bug bounties).

**Month 4 Exit Gates:**
- `defi-prover` reproduces `>= 40%` of a held-out benchmark of historical DeFi exploit/audit-contest PoCs from vulnerable repo snapshots cleanly in `forge`.
- `Level 8.4 LLM Benchmark & Stumper Duels`: **`>= 85–100%` (Gate 8.4 cleared)**.
- **Active contest crunching:** automated weekly contest ingestion + verified triaged findings reviewed by you on live Sherlock / Code4rena / Cantina competitions.

---

### Months 5–6+ (Weeks 17–24+): Open Frontier Research, Mathlib PRs & Millennium Reductions
**Theme:** Push into genuine mathematical research assistance — bounded open problems, reusable verified infrastructure in Mathlib, and strict falsifiable reductions on Millennium-adjacent domains.

- **Open Conjecture Pipeline (`FormalConjectures` / Erdős Sub-Cases):**
  - Target formalizable open problem suites (e.g., bounded `Erdős` problems, `FormalConjectures` finite/parametric sub-cases, combinatorial & analytic inequalities) where the SymPy/NumPy numerical falsifier (`passes_numerical_falsifier`) can immediately rule out false strengthenings while `MCTS + RLVR + Mathlib RAG` proves sharp bounds for finite `n` or restricted regimes.
- **Upstream Mathlib v4 Contributions:**
  - Package clean, general, sorry-free lemmas discovered during `Stage 9 Grad` and `PutnamBench` into standard Mathlib style (concise docstrings, `InnerProductSpace`, `SimpleGraph` spectral bounds, `NumberTheory/LSeries`, `MeasureTheory`) for real human review and PR submission.
- **Honest Millennium Reductions (0 -> True Research Value):**
  - Treat `Millennium Prize` targets strictly as **structured domain sub-programs** rather than one-shot theorem prompts:
    - **Navier-Stokes / PDE regularity:** formal Lean 4 energy/a-priori inequalities on discretized or Galerkin approximations & toy blow-up models (`InnerProductSpace` / Sobolev bounds).
    - **Riemann Hypothesis / L-Series:** formal analytic estimates over `NumberTheory/LSeries`, explicit zero-free region constants verified via interval arithmetic in Lean/SymPy.
    - **P vs NP / Circuit Complexity:** formal Boolean-function/monotone/bounded-depth lower-bound lemmas & automated counterexample searches against candidate proof barriers.
- **DeFi Bounty Crunching at Steady State:**
  - Every new live Sherlock / Cantina / Code4rena protocol auto-cloned -> scoped -> Slither-sliced -> stateful `invariant_*` fuzzed + `defi-prover` targeted -> triaged profitable PoCs surfaced to your dashboard before work so you spend human time **verifying real exploits**, not grepping boilerplate.

**Month 6 Exit Gates:**
- **All of Level 8 (`8.1`–`8.4`) cleared at `>= 90–100%`**.
- **Level `9.0` (`PutnamBench` / `Compfiles` / Open v5):** climbed from `0.5%` -> **`20–30%+`**.
- **Community / External Proof:** `1+` genuine **Mathlib v4** lemma PR or formalized open-subproblem lemma verified externally; `defi_verifier` regularly producing clean, fork-verified, human-auditable exploit/invariant PoCs during active audit contests (aiming for first validated contest Medium/High or bounty payout by Month 4–6).

---

## 3. Concrete Upgrade Backlog by File

| File | Key Upgrades Across Months 1–4 |
| :--- | :--- |
| [distill.py](file:///c:/math%20whiz/src/math_whiz/distill.py) & [llm_export.py](file:///c:/math%20whiz/src/math_whiz/llm_export.py) | Held-out split enforcement; **GRPO / RLVR trainer** against real `lean` + `forge` compiler rewards; `32B` teacher rollout distillation to `7B`/`14B`/`1.5B`. |
| [grad_mathlib.py](file:///c:/math%20whiz/src/math_whiz/grad_mathlib.py) | Full-Mathlib indexer (remove `[:45]` cap & 17-dir limit), namespace-preserving signatures, `@[simp]` tags, disk FTS5/BM25 retrieval. |
| [lean_prover.py](file:///c:/math%20whiz/src/math_whiz/lean_prover.py) | Persistent Lean 4 REPL worker; dynamic per-subgoal `cur_state` Mathlib RAG; PUCT value-guided `_best_first_proof_search` (`depth=16`, `expansions=64+`); recursive `have` decomposition. |
| [benchmark.py](file:///c:/math%20whiz/src/math_whiz/benchmark.py) | Track `run_llm_benchmark` deltas across `v1 -> v2 -> v3 -> v4 -> v5`; add historical **DeFi Exploit Reproduction Suite** alongside `Word` / `Lean` / `Trap`. |
| [defi_auditor.py](file:///c:/math%20whiz/src/math_whiz/defi_auditor.py) & [defi_verifier.py](file:///c:/math%20whiz/src/math_whiz/defi_verifier.py) | Cross-contract deployment slicing; `vm.createSelectFork` support; auto-generated **`invariant_*` stateful fuzz suites**; strict `attacker_profit > 0` / non-privileged role checks; triage packet output. |
| [stage8_researcher.py](file:///c:/math%20whiz/src/math_whiz/stage8_researcher.py) & [engine.py](file:///c:/math%20whiz/src/math_whiz/engine.py) | Curriculum balancing between weekday math harvesting (`1.5B` SER5) and contest-window bounty deep scans; co-evolution exchange with `mathwhiz-challenger`. |

---

## 4. Disciplined Pod & Budget Cadence

1. **Mon–Thu (Local `$0/hr` SER5):** Leave `mathwhiz-host` + `mathwhiz-challenger` running with `mathwhiz-distill:1.5b` (`bounty_focus=false` unless testing a specific contest harness) to harvest Lean traces, `stage8` conjectures, `compfiles` subgoal telemetry, and `stumper_duel` failures.
2. **Friday Morning (`1–3 hr` GPU Pod Burst):** Snapshot `math_whiz_sft_all.jsonl` / `dpo` -> run `Lesson vN` SFT + DPO (and starting Month 1 Week 4, **GRPO / RLVR**) -> export `Q4_K_M` GGUF -> pull onto SER5 Ollama -> **immediately `DELETE` Pod** -> run `run_llm_benchmark` to confirm measurable gain over `Lesson v(N-1)`.
3. **Optional Weekend Contest Window (Month 3+):** Run `bounty_watch` + stateful Foundry invariant fuzzing cleanly against active Sherlock / Code4rena / Cantina scopes and inspect only triaged profitable PoCs.
