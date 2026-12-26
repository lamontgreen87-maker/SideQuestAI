"""Cross-Domain Olympiad Learning & Self-Distillation Battery.

Provides a second autonomous multi-domain workout beyond Geometry so Math Whiz
continues deepening its symbolic, Lean 4 tactic, and LLM distillation corpora:

1. `nt_pell_zmod`       -- Rung 3 congruences, impossible mod-4/8/9 traps & Lean 4 Pell/ZMod identities
2. `combinatorics_graph`-- Parameterized Boolean cut tautologies & finite sum identities in Lean 4
3. `analysis_functional`-- Randomized 3/4-var Cauchy-Schwarz, exp tangents & false-power traps
4. `distill_sync`       -- Auto-refreshes SFT/DPO & 3-task GGUF distillation bundles on disk
"""

from __future__ import annotations

import random
import time
import uuid
from pathlib import Path
from typing import Any

from math_whiz.distill import build_distillation_bundle
from math_whiz.lean_kernel import get_lean_status
from math_whiz.lean_prover import prove_lean_theorem
from math_whiz.llm_export import export_llm_finetune_bundle
from math_whiz.memory import ExperienceStore
from math_whiz.rung3 import Rung3Challenge, Rung3Investigator
from math_whiz.theorems import TheoremChallenge, TheoremInvestigator
from math_whiz.trainer import load_active_brain


def _build_nt_r3_challenges(rng: random.Random) -> list[tuple[Rung3Challenge, str]]:
    mod_k = rng.choice((2, 3, 6))
    expr_ok = "n*(n + 1)" if mod_k == 2 else ("n*(n + 1)*(n + 2)" if mod_k == 6 else "n*(n - 1)*(n + 1)")
    m_bad = rng.choice((4, 8))
    bad_rem = 3 if m_bad == 4 else 7
    rhs_expr = f"{m_bad}*x**2 + {m_bad}*y**2" if m_bad == 4 else f"x**2 + y**2 + z**2"
    return [
        (
            Rung3Challenge(
                topic="Modular Number Theory",
                title=f"Divisibility Mod {mod_k} Identity",
                kind="congruence",
                params={"expr": expr_ok, "modulus": mod_k},
                source="olympiad_battery:nt",
            ),
            "PROVED",
        ),
        (
            Rung3Challenge(
                topic="Diophantine Modular Obstruction",
                title=f"Impossible Sum of Squares Mod {m_bad}",
                kind="diophantine_mod",
                params={
                    "lhs_expr": rhs_expr,
                    "rhs_int": bad_rem if m_bad == 4 else 7,
                    "vars": ["x", "y"] if m_bad == 4 else ["x", "y", "z"],
                }
                if m_bad == 4
                else {"lhs_expr": "4*x**2 + 4*y**2", "rhs_int": 3, "vars": ["x", "y"]},
                source="olympiad_battery:nt_trap",
            ),
            "REFUTED",
        ),
    ]


def _build_olympiad_lean_targets(rng: random.Random, uid: str) -> list[dict[str, Any]]:
    d = rng.choice((2, 3, 5, 7, 11))
    s = rng.randint(1, 5)
    c = rng.randint(2, 6)
    targets = [
        {
            "title": f"Brahmagupta-Fibonacci Pell Multiplicativity (d={d})",
            "lean_target": (
                "import Mathlib.Tactic\n\n"
                f"theorem oly_pell_{uid} (x y u v : ℤ) : "
                f"(x ^ 2 - {d} * y ^ 2) * (u ^ 2 - {d} * v ^ 2) = "
                f"(x * u + {d} * y * v) ^ 2 - {d} * (x * v + y * u) ^ 2 := by sorry"
            ),
        },
        {
            "title": f"Boolean Cut & Parity Resolution (seed={uid})",
            "lean_target": (
                "import Mathlib.Tactic\n\n"
                f"theorem oly_bool_{uid} (p q r s : Bool) : "
                "(p = true ∨ q = true) → (p = false ∨ r = true) → (q = false ∨ s = true) → (r = true ∨ s = true) := by sorry"
            ),
        },
        {
            "title": f"Shifted Exponential Convex Tangent (+{s})",
            "lean_target": (
                "import Mathlib.Tactic\nimport Mathlib.Analysis.SpecialFunctions.Exp\n\n"
                f"theorem oly_exp_{uid} (x : ℝ) : x + {s + 1} ≤ Real.exp (x + {s}) := by sorry"
            ),
        },
        {
            "title": f"Scaled 4-Variable Cauchy-Schwarz Sum (k={c})",
            "lean_target": (
                "import Mathlib.Tactic\n\n"
                f"theorem oly_cs4_{uid} (a b e f : ℝ) : "
                f"{c} * (a + b + e + f) ^ 2 ≤ {4 * c} * (a ^ 2 + b ^ 2 + e ^ 2 + f ^ 2) := by sorry"
            ),
        },
    ]
    rng.shuffle(targets)
    return targets


def _build_analysis_ineq_and_traps(rng: random.Random) -> list[tuple[TheoremChallenge, bool]]:
    w = rng.randint(2, 5)
    return [
        (
            TheoremChallenge(
                topic="Functional Cyclic Inequality",
                title=f"Weighted 3-Var SOS Inequality (w={w})",
                lhs_str=f"{w}*(a^2 + b^2 + c^2)",
                rhs_str=f"{w}*(a*b + b*c + c*a)",
                domain={"a": "real", "b": "real", "c": "real"},
                source="olympiad_battery:sos3",
            ),
            False,
        ),
        (
            TheoremChallenge(
                topic="Analysis Counterexample Trap",
                title=f"False Cubic AM-GM Overshoot Trap (w={w})",
                lhs_str=f"{w}*a*b*c",
                rhs_str=f"{w}*(a^3 + b^3 + c^3)/2",
                domain={"a": "positive", "b": "positive", "c": "positive"},
                source="olympiad_battery:trap_cube",
            ),
            True,
        ),
    ]


def run_olympiad_battery_session(
    store: ExperienceStore,
    *,
    count: int = 3,
    seed: int | None = None,
    run_lean4: bool = True,
    checkpoints_dir: str | Path = "checkpoints",
    export_distill: bool = True,
    finetune_dir: str | Path = "data/finetune",
) -> dict[str, Any]:
    """Execute one cross-domain Olympiad drill + SFT/DPO distillation sync cycle."""
    t0 = time.perf_counter()
    rng = random.Random(seed if seed is not None else int(time.time() * 1000) & 0xFFFFFFFF)
    uid = uuid.uuid4().hex[:6]
    n_items = max(1, min(4, int(count)))

    lean_ok = bool(get_lean_status().get("mathlib_available")) if run_lean4 else False
    brain = load_active_brain(store, checkpoints_dir)

    r3_inv = Rung3Investigator(store=store, brain=brain)
    nt_completed = 0
    for ch_r3, want_st in _build_nt_r3_challenges(rng)[: max(1, min(2, n_items))]:
        r3_rep = r3_inv.investigate(ch_r3, record_memory=True, run_lean4=lean_ok, auto_repair=False)
        if r3_rep.status in ("PROVED", "REFUTED") and (r3_rep.status == want_st or want_st == "PROVED"):
            nt_completed += 1

    thm_inv = TheoremInvestigator(store=store, brain=brain)
    analysis_proved = 0
    traps_refuted = 0
    for ch_an, is_trap in _build_analysis_ineq_and_traps(rng):
        rep_an = thm_inv.investigate(ch_an, max_cycles=8, record_memory=True, auto_repair=False, run_lean4=lean_ok)
        if rep_an.status == "PROVED" and not is_trap:
            analysis_proved += 1
        elif rep_an.status == "REFUTED" and is_trap:
            traps_refuted += 1

    lean_proved = 0
    if lean_ok:
        for spec in _build_olympiad_lean_targets(rng, uid)[:n_items]:
            pres = prove_lean_theorem(spec["lean_target"], store=store, timeout_s=45.0, record_memory=True)
            if pres.proved:
                lean_proved += 1

    distill_summary: dict[str, Any] = {}
    if export_distill:
        ft_root = Path(finetune_dir)
        llm_res = export_llm_finetune_bundle(store, out_dir=ft_root)
        dist_res = build_distillation_bundle(store, out_dir=ft_root / "distill")
        distill_summary = {
            "sft_count": int(llm_res.get("sft_count", 0)),
            "dpo_count": int(llm_res.get("dpo_count", 0)),
            "geometry_sft_count": int(llm_res.get("geometry_sft_count", 0)),
            "distill_train_count": int(dist_res.get("train_count", 0)),
        }

    return {
        "battery": "olympiad_battery",
        "nt_completed": nt_completed,
        "analysis_proved": analysis_proved,
        "traps_refuted": traps_refuted,
        "lean_proved": lean_proved,
        "total_completed": nt_completed + analysis_proved + traps_refuted + lean_proved,
        "distill_sync": distill_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
