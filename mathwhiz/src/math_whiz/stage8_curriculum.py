"""Stage 8 Layer-8 Curriculum Roadmap, External Open-Problem Queue & Readiness Exam.

Defines the 5-track curriculum preparing Math Whiz to attack external PutnamBench,
MiniF2F, FormalConjectures, and open Millennium-adjacent Lean 4 sub-lemmas:
  A. ``putnam_algebra``      — Symmetric & cyclic Olympiad/Putnam inequalities
  B. ``analytic_calculus``   — Exponential/trig bounds & InnerProductSpace norms
  C. ``number_theory``       — Modular congruences (mod 2..8), SAT cuts & induction
  D. ``autoformalize_audit`` — English-to-Formal translation & Gate-2 verification
  E. ``open_conjecture_queue`` — Persistent SQLite backlog (`stage8_queue`) of custom
                                 or external `.lean` theorems drilled autonomously

Also provides ``run_stage8_readiness_exam`` — an honest multi-part qualification
test grading deterministic formal proving (with false-conjecture traps!), English
autoformalization, dataset/infrastructure readiness, AND generative LLM hook status.
"""

from __future__ import annotations

import hashlib
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from math_whiz.benchmark import run_competition_benchmark
from math_whiz.evolution import _classify_stage9_pack, compute_evolution_ladder
from math_whiz.lean_kernel import get_lean_status
from math_whiz.lean_prover import OpenAICompatTacticProposer, prove_lean_theorem
from math_whiz.memory import ExperienceStore
from math_whiz.notifier import notify_if_stage8_money_worthy
from math_whiz.stage8_researcher import call_stage8_researcher_json, passes_numerical_falsifier

DEFAULT_MILLENNIUM_BRIDGE_PACK = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "stage8_millennium_bridge.lean"
)
DEFAULT_FRONTIER_DOMAINS_V2_PACK = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "stage8_frontier_domains_v2.lean"
)
DEFAULT_FRONTIER_DOMAINS_V3_PACK = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "stage8_frontier_domains_v3.lean"
)
DEFAULT_MILLENNIUM_GRAD_V4_PACK = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "stage8_millennium_grad_v4.lean"
)
DEFAULT_OPEN_CONJECTURES_V5_PACK = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "stage8_open_conjectures_v5.lean"
)
DEFAULT_GEOMETRY_V6_PACK = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "stage8_geometry_v6.lean"
)
DEFAULT_GEOMETRY_V7_PACK = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "stage8_geometry_advanced_v7.lean"
)
DEFAULT_DEFI_INVARIANTS_V1_PACK = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "defi_invariants_v1.lean"
)
DEFAULT_MATH_PHYSICS_V8_PACK = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "stage8_math_physics_v8.lean"
)
DEFAULT_BLIND_COMPETITION_PACK = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "blind_minif2f_putnam_audit.lean"
)
from math_whiz.stage7_frontier import submit_stage8_open_conjecture
from math_whiz.translator import get_translator_status, translate_and_solve


STAGE8_CURRICULUM_TRACKS: tuple[dict[str, Any], ...] = (
    {
        "track": "putnam_algebra",
        "name": "Track A • Putnam & Symmetric Inequalities",
        "target_difficulty": "Difficulty 1–4",
        "goal": "Prove multi-variable algebraic/SOS inequalities cleanly from bare `:= by sorry` headers without pre-baked hints.",
    },
    {
        "track": "analytic_calculus",
        "name": "Track B • Analytic, Trig & Hilbert Bounds",
        "target_difficulty": "Difficulty 2–5",
        "goal": "Master Mathlib `Real.exp`/`Real.log`/trig kernels and `InnerProductSpace` norm identities.",
    },
    {
        "track": "number_theory",
        "name": "Track C • Modular, Induction & Finite Logic",
        "target_difficulty": "Difficulty 1–4",
        "goal": "Prove universal divisibility (mod 2..6..8), exponential induction, and Boolean resolution cuts.",
    },
    {
        "track": "autoformalize_audit",
        "name": "Track D • English <-> Formal Competition Audits",
        "target_difficulty": "Difficulty 1–4",
        "goal": "Translate English word & theorem problems accurately, reject impossible claims, and verify answers via Gate-2 + Lean 4.",
    },
    {
        "track": "open_conjecture_queue",
        "name": "Track E • External Open Conjecture Backlog",
        "target_difficulty": "Difficulty 3–5+",
        "goal": "Attach local Ollama / API tactic LLM + SFT/DPO weights and attack queued external MiniF2F / PutnamBench / FormalConjectures `.lean` files.",
    },
    {
        "track": "euclidean_geometry",
        "name": "Track F • Euclidean, Metric & Coordinate Geometry",
        "target_difficulty": "Difficulty 2–5",
        "goal": "Master metric triangle bounds, 2D Coordinates, Apollonius, Thales, Ptolemy, Circle Inversion, Tangency, Similarity, Congruence, Circumcenter, and Nine-Point Circle proofs in Lean 4 Mathlib.",
    },
    {
        "track": "defi_invariants",
        "name": "Track G • DeFi Smart-Contract Invariants & Rounding Safety",
        "target_difficulty": "Difficulty 3–5",
        "goal": "Prove exact integer mulDiv rounding bounds, AMM constant-product conservation, ERC-4626 share monotonicity, collateral/liquidation safety, and fee conservation in Lean 4.",
    },
    {
        "track": "math_physics",
        "name": "Track H • Formal Mathematical Physics & Conservation Bounds",
        "target_difficulty": "Difficulty 3–5",
        "goal": "Prove virial/symplectic conservation identities, Lyapunov/Gronwall dissipation steps, Stefan-Boltzmann/relativistic asymptotic gaps, and statistical concentration/Bonferroni bounds in Lean 4.",
    },
)


@dataclass(frozen=True)
class CurriculumTarget:
    signature: str
    title: str
    track: str
    domain: str
    difficulty: int
    statement: str
    lean_target: str


CURATED_STAGE8_CURRICULUM: tuple[CurriculumTarget, ...] = (
    CurriculumTarget(
        "CURR8::ALG::AMGM2",
        "Two-Variable AM-GM Square",
        "putnam_algebra",
        "algebra_ineq",
        1,
        "2*a*b <= a^2 + b^2 for all real a, b",
        "import Mathlib.Tactic\n\ntheorem curr8_amgm2 (a b : ℝ) : 2 * a * b ≤ a ^ 2 + b ^ 2 := by sorry",
    ),
    CurriculumTarget(
        "CURR8::ALG::SUM_SQ_2",
        "Mean-Square Sum Upper Bound",
        "putnam_algebra",
        "algebra_ineq",
        1,
        "(a + b)^2 <= 2*(a^2 + b^2)",
        "import Mathlib.Tactic\n\ntheorem curr8_mean_sq2 (a b : ℝ) : (a + b) ^ 2 ≤ 2 * (a ^ 2 + b ^ 2) := by sorry",
    ),
    CurriculumTarget(
        "CURR8::ALG::CYCLIC_ABC",
        "Three-Variable Cyclic Inequality",
        "putnam_algebra",
        "algebra_ineq",
        2,
        "a*b + b*c + c*a <= a^2 + b^2 + c^2",
        "import Mathlib.Tactic\n\ntheorem curr8_cyclic3 (a b c : ℝ) : a * b + b * c + c * a ≤ a ^ 2 + b ^ 2 + c ^ 2 := by sorry",
    ),
    CurriculumTarget(
        "CURR8::ALG::SYM3_FACTOR",
        "Putnam 3-Variable Square Expansion",
        "putnam_algebra",
        "algebra_ineq",
        3,
        "3*(a*b + b*c + c*a) <= (a + b + c)^2",
        "import Mathlib.Tactic\n\ntheorem curr8_sym3_sq (a b c : ℝ) : 3 * (a * b + b * c + c * a) ≤ (a + b + c) ^ 2 := by sorry",
    ),
    CurriculumTarget(
        "CURR8::ANA::EXP_TANGENT",
        "Exponential Supporting Line",
        "analytic_calculus",
        "real_analysis",
        2,
        "x + 1 <= exp(x) for all real x",
        "import Mathlib.Tactic\nimport Mathlib.Analysis.SpecialFunctions.Exp\n\ntheorem curr8_exp_tangent (x : ℝ) : x + 1 ≤ Real.exp x := by sorry",
    ),
    CurriculumTarget(
        "CURR8::ANA::TRIG_VP",
        "de la Vallee-Poussin Positivity",
        "analytic_calculus",
        "riemann_hypothesis",
        3,
        "0 <= 3 + 4*cos(theta) + cos(2*theta)",
        "import Mathlib.Tactic\nimport Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic\n\ntheorem curr8_trig_vp (θ : ℝ) : 0 ≤ 3 + 4 * Real.cos θ + Real.cos (2 * θ) := by sorry",
    ),
    CurriculumTarget(
        "CURR8::ANA::INNER_PARALLELOGRAM",
        "Hilbert Space Parallelogram Law",
        "analytic_calculus",
        "navier_stokes",
        4,
        "‖u + v‖^2 + ‖u - v‖^2 = 2*‖u‖^2 + 2*‖v‖^2",
        "import Mathlib.Tactic\nimport Mathlib.Analysis.InnerProductSpace.Basic\n\nsection\nvariable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]\ntheorem curr8_parallelogram (u v : E) : ‖u + v‖ ^ 2 + ‖u - v‖ ^ 2 = 2 * ‖u‖ ^ 2 + 2 * ‖v‖ ^ 2 := by sorry\nend",
    ),
    CurriculumTarget(
        "CURR8::ANA::INNER_CAUCHY_SQ",
        "Hilbert Cross-Term Domination",
        "analytic_calculus",
        "navier_stokes",
        3,
        "2*<u, v> <= ‖u‖^2 + ‖v‖^2",
        "import Mathlib.Tactic\nimport Mathlib.Analysis.InnerProductSpace.Basic\n\nsection\nvariable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]\ntheorem curr8_inner_dom (u v : E) : 2 * inner ℝ u v ≤ ‖u‖ ^ 2 + ‖v‖ ^ 2 := by sorry\nend",
    ),
    CurriculumTarget(
        "CURR8::NT::MOD2",
        "Consecutive Product Evenness",
        "number_theory",
        "number_theory",
        1,
        "(n * (n + 1)) % 2 = 0",
        "import Mathlib.Tactic\n\ntheorem curr8_mod2 (n : Int) : (n * (n + 1)) % 2 = 0 := by sorry",
    ),
    CurriculumTarget(
        "CURR8::NT::MOD6_CUBIC",
        "Cubic Consecutive Divisibility Mod 6",
        "number_theory",
        "number_theory",
        3,
        "(n * (n*n - 1)) % 6 = 0 for all Int n",
        "import Mathlib.Tactic\n\ntheorem curr8_mod6 (n : Int) : (n * (n * n - 1)) % 6 = 0 := by sorry",
    ),
    CurriculumTarget(
        "CURR8::NT::IND_POW2",
        "Exponential Dominance n + 1 <= 2^n",
        "number_theory",
        "combinatorics",
        2,
        "n + 1 <= 2^n for all Nat n",
        "import Mathlib.Tactic\n\ntheorem curr8_pow2 (n : Nat) : n + 1 ≤ 2 ^ n := by sorry",
    ),
    CurriculumTarget(
        "CURR8::NT::BOOL_RES",
        "SAT Binary Resolution Soundness",
        "number_theory",
        "p_vs_np",
        2,
        r"(a \/ b) /\ (~a \/ c) -> (b \/ c)",
        "import Mathlib.Tactic\n\ntheorem curr8_sat_res (a b c : Bool) : (a = true ∨ b = true) → (a = false ∨ c = true) → (b = true ∨ c = true) := by sorry",
    ),
)


def seed_stage8_curriculum_queue(store: ExperienceStore) -> int:
    """Ensure the progressive Stage 8 curriculum ladder is seeded into `stage8_queue`."""
    inserted = 0
    before = store.get_stage8_queue_stats()["total"]
    for item in CURATED_STAGE8_CURRICULUM:
        store.enqueue_stage8_target(
            signature=item.signature,
            title=item.title,
            track=item.track,
            domain=item.domain,
            difficulty=item.difficulty,
            statement=item.statement,
            lean_target=item.lean_target,
            is_external_open=False,
            source="curriculum:stage8_seed",
        )
    after = store.get_stage8_queue_stats()["total"]
    inserted = max(0, after - before)
    return inserted


def import_lean_targets_from_text(
    store: ExperienceStore,
    raw_text: str,
    *,
    title_prefix: str = "External Open",
    domain: str = "open_research",
    track: str = "open_conjecture_queue",
    difficulty: int = 4,
    is_external_open: bool = True,
    source: str = "external:user",
) -> list[int]:
    """Parse one or more `theorem <name> ...` blocks from `.lean` source and enqueue into Stage 8."""
    lines = (raw_text or "").splitlines()
    imports = [ln.strip() for ln in lines if ln.strip().startswith("import ")]
    open_lines = [ln.strip() for ln in lines if ln.strip().startswith("open ") and not ln.strip().startswith("open scoped")]
    imp_block = ("\n".join(imports) + "\n\n") if imports else "import Mathlib.Tactic\n\n"
    body_lines = [ln for ln in lines if not ln.strip().startswith(("import ", "open "))]
    body = "\n".join(body_lines)

    # Split at `--` metadata comments + `theorem` boundaries cleanly
    thm_re = re.compile(r"^\s*theorem\s+([A-Za-z_][A-Za-z0-9_.']*)\b")
    meta_re = re.compile(r"^\s*--\s*(?:domain|tier)\s*:\s*([^|]+?)(?:\|\s*title\s*:\s*([^|]+?))?(?:\|\s*diff\s*:\s*(\d+))?\s*$")

    blocks: list[tuple[dict[str, Any], list[str]]] = []
    pending_meta: dict[str, Any] = {}
    cur_lines: list[str] | None = None
    cur_meta: dict[str, Any] = {}

    for ln in body.splitlines():
        mm = meta_re.match(ln)
        if mm:
            if cur_lines:
                blocks.append((cur_meta, cur_lines))
                cur_lines = None
            pending_meta = {
                "domain": mm.group(1).strip(),
                "title": (mm.group(2) or "").strip(),
                "difficulty": int(mm.group(3)) if mm.group(3) else difficulty,
            }
            continue
        if thm_re.match(ln):
            if cur_lines:
                blocks.append((cur_meta, cur_lines))
            cur_meta = dict(pending_meta)
            pending_meta = {}
            cur_lines = [ln]
        elif cur_lines is not None:
            if ln.strip().startswith("--") and any(":= by" in x or ":= sorry" in x for x in cur_lines):
                continue
            cur_lines.append(ln)
    if cur_lines:
        blocks.append((cur_meta, cur_lines))

    queued_ids: list[int] = []
    for meta, tlines in blocks:
        c = "\n".join(tlines).strip()
        m = thm_re.match(c)
        if m is None:
            continue
        thm_name = m.group(1)
        dom_val = str(meta.get("domain") or domain)
        title_val = str(meta.get("title") or "").strip() or f"{title_prefix}: {thm_name}"
        diff_val = int(meta.get("difficulty") or difficulty)
        stmt_single = " ".join(ln.strip() for ln in c.splitlines() if ln.strip() and not ln.strip().startswith("--"))
        # Prune unrelated heavy Mathlib imports from multi-domain packs so each theorem compiles fast
        kept_imps: list[str] = []
        for imp in imports:
            if "Trigonometric" in imp and ("Real.sin" not in c and "Real.cos" not in c):
                continue
            if "Exp" in imp and ("Real.exp" not in c and "Complex.exp" not in c):
                continue
            if "SpecificLimits" in imp and not any(k in c for k in ("Filter.Tendsto", "nhds", "atTop")):
                continue
            if "InfiniteSum" in imp and not any(k in c for k in ("HasSum", "∑'", "tsum", "Summable")):
                continue
            if "Calculus.Deriv" in imp and not any(k in c for k in ("HasDerivAt", "Differentiable", "deriv")):
                continue
            if "Log." in imp and "Real.log" not in c:
                continue
            if "InnerProductSpace" in imp and ("InnerProductSpace" not in c and "inner" not in c and "ℂ" not in c):
                continue
            if "Complex." in imp and ("ℂ" not in c and "Complex." not in c):
                continue
            if "Convex." in imp and "ConvexOn" not in c:
                continue
            if "IntervalIntegral" in imp and ("intervalIntegral" not in c and "∫" not in c):
                continue
            if "Bochner" in imp and ("Measure" not in c and "∂μ" not in c and "∫" not in c):
                continue
            if "Contracting" in imp and "ContractingWith" not in c:
                continue
            if "Adjoint" in imp and not any(k in c for k in ("IsSelfAdjoint", "adjoint", "→L[", "ContinuousLinearMap")):
                continue
            if "InnerProductSpace.Calculus" in imp and not any(k in c for k in ("HasFDerivAt", "innerSL")):
                continue
            if "CauchyIntegral" in imp and not any(k in c for k in ("∮", "circleIntegral", "C(")):
                continue
            if "RiemannZeta" in imp and "riemannZeta" not in c:
                continue
            if "Matrix.PosDef" in imp and not any(k in c for k in ("PosDef", "PosSemidef", "dotProduct")):
                continue
            if "SimpleGraph" in imp and "SimpleGraph" not in c:
                continue
            if "Weierstrass" in imp and "WeierstrassCurve" not in c:
                continue
            if "Nat.Prime" in imp and ("Nat.Prime" not in c and "Nat.Coprime" not in c):
                continue
            if "Matrix" in imp and "Matrix" not in c:
                continue
            if "ZMod" in imp and "%" not in c and "ZMod" not in c:
                continue
            kept_imps.append(imp)
        thm_imp_block = ("\n".join(kept_imps) + "\n\n") if kept_imps else "import Mathlib.Tactic\n\n"
        if open_lines and any(
            tok in c
            for tok in (
                "∑", "∏", "Measure", "∂μ", "Filter", "nhds", "atTop", "cos", "sin", "exp", "Tendsto",
                "∠", "EuclideanGeometry", "Sphere", "perpBisector", "Sbtw", "Wbtw", "Collinear", "midpoint", "dist ", "Real.pi",
                "orthogonalProjection", "segment", "Cospherical", "Congruent", "Similar", "Affine", "EuclideanSpace", "inversion", "IsTangent",
            )
        ):
            kept_opens: list[str] = []
            for opn in open_lines:
                toks = [t for t in opn.split()[1:] if t]
                filtered_toks = [
                    t for t in toks
                    if not (t == "MeasureTheory" and not any("Bochner" in ki or "IntervalIntegral" in ki for ki in kept_imps))
                    and not (t == "Filter" and not any("SpecificLimits" in ki or "Tendsto" in c for ki in kept_imps))
                ]
                if filtered_toks:
                    kept_opens.append("open " + " ".join(filtered_toks))
            if kept_opens:
                thm_imp_block = thm_imp_block + "\n".join(kept_opens) + "\n\n"
        sig = f"EXT8::{dom_val}::{thm_name}::{uuid.uuid5(uuid.NAMESPACE_DNS, c).hex[:10]}"
        row_id = store.enqueue_stage8_target(
            signature=sig,
            title=title_val,
            track=track,
            domain=dom_val,
            difficulty=diff_val,
            statement=stmt_single,
            lean_target=thm_imp_block + c,
            is_external_open=is_external_open,
            source=source,
        )
        queued_ids.append(row_id)
    return queued_ids


def load_external_problem_pack(
    store: ExperienceStore,
    *,
    pack_path: str | Path | None = None,
    retry_deferred: bool = True,
    include_stage9: bool = False,
) -> dict[str, Any]:
    """Load curated Millennium-Bridge, Putnam & multi-domain frontier `.lean` packs into Stage 8."""
    packs = [Path(pack_path)] if pack_path is not None else [
        p
        for p in (
            DEFAULT_MILLENNIUM_BRIDGE_PACK,
            DEFAULT_FRONTIER_DOMAINS_V2_PACK,
            DEFAULT_FRONTIER_DOMAINS_V3_PACK,
            *((DEFAULT_MILLENNIUM_GRAD_V4_PACK, DEFAULT_OPEN_CONJECTURES_V5_PACK) if include_stage9 else ()),
        )
        if p.is_file()
    ]
    if not packs or not any(p.is_file() for p in packs):
        return {
            "loaded": False,
            "error": f"Pack file not found: {pack_path or DEFAULT_MILLENNIUM_BRIDGE_PACK}",
            "queued_ids": [],
            "requeued_deferred": 0,
        }
    before_total = store.get_stage8_queue_stats()["total"]
    ids: list[int] = []
    loaded_paths: list[str] = []
    for p in packs:
        if not p.is_file():
            continue
        raw = p.read_text(encoding="utf-8")
        p_ids = import_lean_targets_from_text(
            store,
            raw,
            title_prefix="Bridge",
            domain="open_research",
            track="open_conjecture_queue",
            difficulty=5,
            is_external_open=True,
            source=f"pack:{p.name}",
        )
        ids.extend(p_ids)
        loaded_paths.append(str(p))
    requeued = store.requeue_deferred_stage8_targets(only_external=True) if retry_deferred else 0
    after_total = store.get_stage8_queue_stats()["total"]
    return {
        "loaded": True,
        "pack_path": loaded_paths[0] if loaded_paths else "",
        "pack_paths": loaded_paths,
        "parsed_count": len(ids),
        "newly_inserted": max(0, after_total - before_total),
        "requeued_deferred": requeued,
        "queued_ids": ids,
        "queue_stats": store.get_stage8_queue_stats(),
    }


def load_geometry_pack(
    store: ExperienceStore,
    *,
    retry_deferred: bool = True,
) -> dict[str, Any]:
    """Load the progressive Euclidean & Coordinate Geometry pack (v6) into `stage8_queue`."""
    if not DEFAULT_GEOMETRY_V6_PACK.is_file():
        return {
            "loaded": False,
            "error": f"Geometry pack not found at {DEFAULT_GEOMETRY_V6_PACK}",
            "parsed_count": 0,
            "newly_inserted": 0,
            "requeued_deferred": 0,
            "queue_stats": store.get_stage8_queue_stats(),
        }
    before_total = store.get_stage8_queue_stats()["total"]
    raw = DEFAULT_GEOMETRY_V6_PACK.read_text(encoding="utf-8")
    ids = import_lean_targets_from_text(
        store,
        raw,
        title_prefix="Geometry",
        domain="euclidean_geometry",
        track="euclidean_geometry",
        difficulty=3,
        is_external_open=True,
        source=f"pack:{DEFAULT_GEOMETRY_V6_PACK.name}",
    )
    requeued = store.requeue_deferred_stage8_targets(only_external=True) if retry_deferred else 0
    after_total = store.get_stage8_queue_stats()["total"]
    return {
        "loaded": True,
        "pack_path": str(DEFAULT_GEOMETRY_V6_PACK),
        "parsed_count": len(ids),
        "newly_inserted": max(0, after_total - before_total),
        "requeued_deferred": requeued,
        "queued_ids": ids,
        "queue_stats": store.get_stage8_queue_stats(),
    }


def load_advanced_geometry_pack(
    store: ExperienceStore,
    *,
    retry_deferred: bool = True,
) -> dict[str, Any]:
    """Load the Advanced Euclidean Geometry curriculum pack (v7) into `stage8_queue`."""
    if not DEFAULT_GEOMETRY_V7_PACK.is_file():
        return {
            "loaded": False,
            "error": f"Advanced geometry pack v7 not found at {DEFAULT_GEOMETRY_V7_PACK}",
            "parsed_count": 0,
            "newly_inserted": 0,
            "requeued_deferred": 0,
            "queue_stats": store.get_stage8_queue_stats(),
        }
    before_total = store.get_stage8_queue_stats()["total"]
    raw = DEFAULT_GEOMETRY_V7_PACK.read_text(encoding="utf-8")
    ids = import_lean_targets_from_text(
        store,
        raw,
        title_prefix="Geometry v7",
        domain="euclidean_geometry",
        track="euclidean_geometry",
        difficulty=4,
        is_external_open=True,
        source=f"pack:{DEFAULT_GEOMETRY_V7_PACK.name}",
    )
    requeued = store.requeue_deferred_stage8_targets(only_external=True) if retry_deferred else 0
    after_total = store.get_stage8_queue_stats()["total"]
    return {
        "loaded": True,
        "pack_path": str(DEFAULT_GEOMETRY_V7_PACK),
        "parsed_count": len(ids),
        "newly_inserted": max(0, after_total - before_total),
        "requeued_deferred": requeued,
        "queued_ids": ids,
        "queue_stats": store.get_stage8_queue_stats(),
    }


def load_defi_invariants_pack(
    store: ExperienceStore,
    *,
    retry_deferred: bool = True,
) -> dict[str, Any]:
    """Load the DeFi Smart-Contract Math & Rounding Invariants pack (`defi_invariants_v1.lean`)."""
    if not DEFAULT_DEFI_INVARIANTS_V1_PACK.is_file():
        return {
            "loaded": False,
            "error": f"DeFi invariants pack not found at {DEFAULT_DEFI_INVARIANTS_V1_PACK}",
            "parsed_count": 0,
            "newly_inserted": 0,
            "requeued_deferred": 0,
            "queue_stats": store.get_stage8_queue_stats(),
        }
    before_total = store.get_stage8_queue_stats()["total"]
    raw = DEFAULT_DEFI_INVARIANTS_V1_PACK.read_text(encoding="utf-8")
    ids = import_lean_targets_from_text(
        store,
        raw,
        title_prefix="DeFi Invariant",
        domain="defi_invariants",
        track="defi_invariants",
        difficulty=4,
        is_external_open=True,
        source=f"pack:{DEFAULT_DEFI_INVARIANTS_V1_PACK.name}",
    )
    requeued = store.requeue_deferred_stage8_targets(only_external=True) if retry_deferred else 0
    after_total = store.get_stage8_queue_stats()["total"]
    return {
        "loaded": True,
        "pack_path": str(DEFAULT_DEFI_INVARIANTS_V1_PACK),
        "parsed_count": len(ids),
        "newly_inserted": max(0, after_total - before_total),
        "requeued_deferred": requeued,
        "queued_ids": ids,
        "queue_stats": store.get_stage8_queue_stats(),
    }


def load_math_physics_pack(
    store: ExperienceStore,
    *,
    retry_deferred: bool = True,
) -> dict[str, Any]:
    """Load the Formal Mathematical Physics & Bounds pack (`stage8_math_physics_v8.lean`)."""
    if not DEFAULT_MATH_PHYSICS_V8_PACK.is_file():
        return {
            "loaded": False,
            "error": f"Math-physics pack not found at {DEFAULT_MATH_PHYSICS_V8_PACK}",
            "parsed_count": 0,
            "newly_inserted": 0,
            "requeued_deferred": 0,
            "queue_stats": store.get_stage8_queue_stats(),
        }
    before_total = store.get_stage8_queue_stats()["total"]
    raw = DEFAULT_MATH_PHYSICS_V8_PACK.read_text(encoding="utf-8")
    ids = import_lean_targets_from_text(
        store,
        raw,
        title_prefix="Math Physics",
        domain="math_physics",
        track="math_physics",
        difficulty=3,
        is_external_open=True,
        source=f"pack:{DEFAULT_MATH_PHYSICS_V8_PACK.name}",
    )
    requeued = store.requeue_deferred_stage8_targets(only_external=True) if retry_deferred else 0
    after_total = store.get_stage8_queue_stats()["total"]
    return {
        "loaded": True,
        "pack_path": str(DEFAULT_MATH_PHYSICS_V8_PACK),
        "parsed_count": len(ids),
        "newly_inserted": max(0, after_total - before_total),
        "requeued_deferred": requeued,
        "queued_ids": ids,
        "queue_stats": store.get_stage8_queue_stats(),
    }


def load_stage9_research_packs(
    store: ExperienceStore,
    *,
    include_blind_competition: bool = True,
    include_geometry: bool = False,
    include_geometry_v7: bool = False,
    retry_deferred: bool = True,
) -> dict[str, Any]:
    """Load Stage 9 graduate Millennium machinery, bounded open Erdős/Brocard problems & blind targets."""
    packs = [
        p
        for p in (
            DEFAULT_MILLENNIUM_GRAD_V4_PACK,
            DEFAULT_OPEN_CONJECTURES_V5_PACK,
            *(
                (DEFAULT_BLIND_COMPETITION_PACK,)
                if include_blind_competition and DEFAULT_BLIND_COMPETITION_PACK.is_file()
                else ()
            ),
            *(
                (DEFAULT_GEOMETRY_V6_PACK,)
                if include_geometry and DEFAULT_GEOMETRY_V6_PACK.is_file()
                else ()
            ),
            *(
                (DEFAULT_GEOMETRY_V7_PACK,)
                if include_geometry_v7 and DEFAULT_GEOMETRY_V7_PACK.is_file()
                else ()
            ),
        )
        if p.is_file()
    ]
    before_total = store.get_stage8_queue_stats()["total"]
    ids: list[int] = []
    loaded_paths: list[str] = []
    for p in packs:
        raw = p.read_text(encoding="utf-8")
        # Keep blind competition targets as practice/external research without duplicate proved spam
        is_blind = p.name == DEFAULT_BLIND_COMPETITION_PACK.name
        is_geom = p.name in (DEFAULT_GEOMETRY_V6_PACK.name, DEFAULT_GEOMETRY_V7_PACK.name)
        is_geom_v7 = p.name == DEFAULT_GEOMETRY_V7_PACK.name
        p_ids = import_lean_targets_from_text(
            store,
            raw,
            title_prefix=("Geometry v7" if is_geom_v7 else "Geometry") if is_geom else ("Competition" if is_blind else "Stage 9 Research"),
            domain="euclidean_geometry" if is_geom else ("minif2f_putnam" if is_blind else "open_research"),
            track="euclidean_geometry" if is_geom else "open_conjecture_queue",
            difficulty=(4 if is_geom_v7 else 3) if is_geom else 5,
            is_external_open=True,
            source=f"pack:{p.name}",
        )
        ids.extend(p_ids)
        loaded_paths.append(str(p))
    requeued = store.requeue_deferred_stage8_targets(only_external=True) if retry_deferred else 0
    after_total = store.get_stage8_queue_stats()["total"]
    return {
        "loaded": bool(loaded_paths),
        "pack_paths": loaded_paths,
        "parsed_count": len(ids),
        "newly_inserted": max(0, after_total - before_total),
        "requeued_deferred": requeued,
        "queued_ids": ids,
        "queue_stats": store.get_stage8_queue_stats(),
    }


def _select_rotated_queue_items(
    store: ExperienceStore,
    limit: int,
    *,
    exclude_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Select queued Stage 8/9 items round-robin across tracks so Geometry isn't starved by bulk Comp Mix."""
    excluded = exclude_ids or set()
    raw_pool = store.fetch_stage8_queue(status="QUEUED", limit=max(limit * 80 + len(excluded), 450))
    pool = [row for row in raw_pool if int(row["id"]) not in excluded]
    if len(pool) <= 1 or limit <= 0:
        return pool[:limit]
    by_track: dict[str, list[dict[str, Any]]] = {}
    for row in pool:
        trk = str(row.get("track") or "open_conjecture_queue")
        by_track.setdefault(trk, []).append(row)
    # Within every track, ALWAYS prioritize real benchmarks (`pack:*`, `comp9:minif2f`, `comp9:*`) over toy/synthetic practice!
    for trk, rows_t in by_track.items():
        rows_t.sort(key=lambda r: (_stage8_pack_priority(r), int(r.get("difficulty") or 3), int(r.get("id") or 0)))

    stats_by_track = store.get_stage8_queue_stats().get("by_track") or {}
    preferred_order = (
        "euclidean_geometry",
        "open_conjecture_queue",
        "math_physics",
        "putnam_algebra",
        "analytic_calculus",
        "number_theory",
        "autoformalize_audit",
    )
    active_tracks = sorted(
        by_track.keys(),
        key=lambda t: (
            int((stats_by_track.get(t) or {}).get("PROVED", 0)),
            preferred_order.index(t) if t in preferred_order else 99,
            t,
        ),
    )
    picked: list[dict[str, Any]] = []
    idx_map = {t: 0 for t in active_tracks}
    while len(picked) < limit:
        added_any = False
        for t in active_tracks:
            if len(picked) >= limit:
                break
            rows_t = by_track[t]
            pos = idx_map[t]
            if pos < len(rows_t):
                picked.append(rows_t[pos])
                idx_map[t] = pos + 1
                added_any = True
        if not added_any:
            break
    return picked


def _stage8_pack_priority(row: dict[str, Any]) -> int:
    """Rank Stage 8/9 packs so near-complete sub-levels (8.1 -> 8.3 -> 8.2 -> 9.0) progress fastest."""
    src = str(row.get("source") or "").lower()
    if src.startswith("stage8_bridge:"):
        return 9
    if "geometry_advanced_v7" in src or "geometry_v6" in src or "defi_invariants_v1" in src:
        return 0
    if "millennium_grad_v4" in src:
        return 1
    if "blind_minif2f" in src or src.startswith("blind:"):
        return 2
    if src.startswith("comp9:minif2f"):
        return 3
    if "math_physics_v8" in src or "open_conjectures_v5" in src:
        return 4
    if src.startswith("comp9:"):
        return 5
    return 6


def synthesize_stage8_bridge_lemmas(
    store: ExperienceStore,
    target_row: dict[str, Any],
    error_hint: str = "",
    *,
    max_bridges: int = 2,
    timeout_s: float = 25.0,
) -> list[int]:
    """Decompose a missed or deferred Stage 8 theorem into simpler verified stepping-stone bridge lemmas."""
    parent_id = int(target_row.get("id") or 0)
    if parent_id <= 0 or max_bridges <= 0:
        return []
    # Cap bridge depth at 1: never spawn recursive bridges of a failed bridge lemma.
    if str(target_row.get("source") or "").lower().startswith("stage8_bridge:"):
        return []
    bridge_tag = f"stage8_bridge:{parent_id}"
    existing_rows = store.fetch_stage8_queue(status="ALL", limit=4000)
    if any(str(r.get("source") or "") == bridge_tag for r in existing_rows):
        return []
    existing_sigs = {str(r.get("signature") or "") for r in existing_rows}

    parent_diff = max(2, min(5, int(target_row.get("difficulty") or 4)))
    bridge_diff = max(1, min(4, parent_diff - 1))
    lean_tgt = str(target_row.get("lean_target") or target_row.get("statement") or "").strip()[:1600]
    if not lean_tgt:
        return []

    prompt = (
        f"A Lean 4.36 theorem (`{target_row.get('title') or f'#{parent_id}'}`) failed to prove:\n"
        f"```lean\n{lean_tgt}\n```\n"
        + (f"Compiler/tactic feedback:\n{error_hint[:500]}\n\n" if error_hint else "\n")
        + f"Decompose this gap into {max_bridges} simpler, mathematically TRUE Mathlib v4.36.0 bridge lemmas (Difficulty {bridge_diff}/5) "
        + "ending with `:= by sorry` that isolate key sub-steps (`nlinarith`, `positivity`, `ring`, `omega`, monotonicity, or Finset bounds).\n"
        + "Keep every symbol strictly valid in Mathlib v4.36.0 (`ℝ`, `ℤ`, `ℕ`).\n"
        + 'Return strict JSON ONLY: {"bridges": [{"title": "...", "domain": "...", '
        + f'"difficulty": {bridge_diff}, "lean_target": "import Mathlib.Tactic\\n\\ntheorem bridge_1 ... := by sorry"}}]}}'
    )
    parsed, model = call_stage8_researcher_json(
        "You are a Lean 4 Mathlib mentor decomposing hard proofs into provable stepping-stone helper lemmas.",
        prompt,
        temperature=0.25,
        timeout_s=timeout_s,
    )
    if not parsed:
        return []

    raw_items = parsed.get("bridges") or parsed.get("conjectures") or parsed.get("lemmas") or parsed.get("items")
    if isinstance(raw_items, dict):
        raw_items = [raw_items] if "lean_target" in raw_items else []
    elif not raw_items and isinstance(parsed, dict) and "lean_target" in parsed:
        raw_items = [parsed]
    if not isinstance(raw_items, list):
        return []

    parent_track = str(target_row.get("track") or "putnam_algebra")
    if parent_track == "open_conjecture_queue":
        parent_track = "putnam_algebra"
    enqueued: list[int] = []
    for item in raw_items[: max(1, int(max_bridges))]:
        if not isinstance(item, dict):
            continue
        tgt = str(item.get("lean_target") or "").strip()
        if "theorem " not in tgt:
            continue
        if ":= by" not in tgt:
            tgt = tgt.rstrip() + " := by sorry"
        elif not tgt.rstrip().endswith("sorry"):
            tgt = re.sub(r":=\s*by\b.*$", ":= by sorry", tgt, flags=re.DOTALL)
        if "import " not in tgt:
            tgt = "import Mathlib.Tactic\n\n" + tgt
        uniq = uuid.uuid4().hex[:6]
        tgt = re.sub(r"\btheorem\s+([A-Za-z_][A-Za-z0-9_.']*)", rf"theorem \1_{uniq}", tgt, count=1)
        body_sig = re.sub(r"\btheorem\s+[A-Za-z0-9_.']+", "theorem _", tgt)
        sig = f"BRG8::{hashlib.md5(body_sig.encode('utf-8')).hexdigest()[:12]}"
        if sig in existing_sigs:
            continue
        ok, _ = passes_numerical_falsifier(tgt, trials=15)
        if not ok:
            continue
        row_id = store.enqueue_stage8_target(
            signature=sig,
            title=f"[Bridge #{parent_id}] " + str(item.get("title") or "Stepping-Stone Lemma")[:52],
            track=parent_track,
            domain=str(item.get("domain") or target_row.get("domain") or "algebra_ineq")[:40],
            difficulty=max(1, min(4, int(item.get("difficulty") or bridge_diff))),
            statement=tgt.splitlines()[-1][:140],
            lean_target=tgt,
            is_external_open=False,
            source=bridge_tag if not model else bridge_tag,
        )
        existing_sigs.add(sig)
        enqueued.append(row_id)
    return enqueued


def remediate_deferred_stage8_targets(
    store: ExperienceStore,
    *,
    max_parents: int = 2,
    max_bridges_per_parent: int = 2,
) -> dict[str, Any]:
    """Generate stepping-stone bridge lemmas for recently deferred Stage 8 targets lacking bridges."""
    all_rows = store.fetch_stage8_queue(status="ALL", limit=4000)
    bridged_sources = {str(r.get("source") or "") for r in all_rows if str(r.get("source") or "").startswith("stage8_bridge:")}
    deferred_cands = [
        r
        for r in all_rows
        if str(r.get("status") or "") == "DEFERRED"
        and not str(r.get("source") or "").lower().startswith("stage8_bridge:")
        and f"stage8_bridge:{int(r['id'])}" not in bridged_sources
    ]
    deferred_cands.sort(key=lambda r: (_stage8_pack_priority(r), -float(r.get("updated_at") or 0.0)))

    spawned_ids: list[int] = []
    parents_touched = 0
    for row in deferred_cands[: max(1, int(max_parents))]:
        ids = synthesize_stage8_bridge_lemmas(
            store,
            row,
            str(row.get("error_summary") or ""),
            max_bridges=max_bridges_per_parent,
        )
        parents_touched += 1
        spawned_ids.extend(ids)
    return {
        "parents_checked": parents_touched,
        "bridges_spawned": len(spawned_ids),
        "bridge_ids": spawned_ids,
    }


def _is_real_benchmark_source(source: str) -> bool:
    src = str(source or "").strip().lower()
    return src.startswith("comp9:") or src.startswith("pack:") or src.startswith("blind:")


def requeue_real_benchmark_targets(
    store: ExperienceStore,
    *,
    max_requeue: int = 24,
    retry_tag: str = "[cluster_4w_real]",
) -> int:
    """Requeue DEFERRED real formal benchmarks (MiniF2F, Curated Packs, CompFiles, PutnamBench)
    for the 4-Worker Cooperative Proof Cluster instead of generating toy 1.5B practice drills."""
    all_rows = store.fetch_stage8_queue(status="DEFERRED", limit=2500)
    real_rows = [
        r for r in all_rows
        if _is_real_benchmark_source(str(r.get("source") or ""))
        and retry_tag not in str(r.get("error_summary") or "")
        and "numerical falsifier" not in str(r.get("error_summary") or "").lower()
    ]
    ordered = sorted(
        real_rows,
        key=lambda r: (
            _stage8_pack_priority(r),
            int(r.get("difficulty") or 3),
            int(r.get("attempts") or 0),
            int(r.get("id") or 0),
        ),
    )
    requeued = 0
    for row in ordered:
        if requeued >= max(1, int(max_requeue)):
            break
        err = str(row.get("error_summary") or "")
        clean_err = err.split("| Avoid", 1)[0].strip()
        store.update_stage8_target(
            int(row["id"]),
            status="QUEUED",
            bump_attempts=False,
            error_summary=f"{retry_tag} {clean_err[:160]}".strip(),
        )
        requeued += 1
    return requeued


def requeue_recoverable_deferred_targets(
    store: ExperienceStore,
    *,
    max_requeue: int = 25,
    retry_tag: str = "[llm_stack_retry]",
) -> int:
    """Requeue DEFERRED targets blocked by transient .olean errors, bad simp retrieval, or timeouts (once per tag)."""
    all_rows = store.fetch_stage8_queue(status="DEFERRED", limit=2000)
    recoverable_markers = (
        "failed to read file",
        ".olean",
        "bad_alloc",
        "timed out",
        "timeout",
        "import mathlib",
        "unknown identifier",
        "unknown constant",
        "unsolved goals",
        "exhausted",
    )
    ordered = sorted(
        all_rows,
        key=lambda r: (_stage8_pack_priority(r), -float(r.get("updated_at") or 0.0)),
    )
    requeued = 0
    for row in ordered:
        if requeued >= max(1, int(max_requeue)):
            break
        if str(row.get("source") or "").lower().startswith("stage8_bridge:"):
            continue
        err = str(row.get("error_summary") or "")
        low = err.lower()
        if retry_tag in err or "numerical falsifier" in low:
            continue
        if any(mk in low for mk in recoverable_markers):
            clean_err = err.split("| Avoid", 1)[0].strip()
            store.update_stage8_target(
                int(row["id"]),
                status="QUEUED",
                bump_attempts=False,
                error_summary=f"{retry_tag} {clean_err[:180]}",
            )
            requeued += 1
    return requeued


def run_stage8_single_target(
    store: ExperienceStore,
    it: dict[str, Any],
    *,
    run_lean4: bool = True,
    timeout_s: float = 35.0,
    overall_budget_s: float | None = 95.0,
    spawn_bridges: bool = True,
) -> dict[str, Any]:
    """Prove and update one queued Stage 8/9 target (safe for parallel worker execution)."""
    lean_ok = bool(get_lean_status().get("mathlib_available")) if run_lean4 else False
    if not lean_ok:
        return {
            "id": it["id"],
            "title": it["title"],
            "track": it["track"],
            "status": "SKIPPED_NO_LEAN",
            "proved": False,
            "deferred": False,
            "open_submitted": False,
        }
    prior_status = str(it.get("status") or "QUEUED")
    tid = int(it["id"])
    prior_rejected_list: list[tuple[str, str]] = []
    err_prev = str(it.get("error_summary") or "")
    for m_av in re.finditer(r"Avoid `([^`]+)`\s*\(([^)]*)\)", err_prev):
        prior_rejected_list.append((m_av.group(1), m_av.group(2)))

    bridge_hints: list[str] = []
    for br in store.list_proved_child_bridges(tid, limit=4):
        b_stmt = str(br.get("statement") or br.get("lean_target") or "").strip()
        b_tac = str(br.get("winning_tactic") or "").strip()
        if b_stmt:
            bridge_hints.append(f"Helper [{br.get('title', 'bridge')}]: {b_stmt} (via {b_tac})")

    res = prove_lean_theorem(
        it["lean_target"],
        store=store,
        timeout_s=float(timeout_s),
        overall_budget_s=overall_budget_s,
        record_memory=True,
        prior_rejected=prior_rejected_list,
        extra_hints=bridge_hints,
    )
    if res.proved:
        open_submitted = False
        store.update_stage8_target(
            tid,
            status="PROVED",
            proof_code=res.full_lean_code,
            winning_tactic=res.winning_label or "tactic_search",
            error_summary="",
        )
        parent_requeued: int | None = None
        src_str = str(it.get("source") or "")
        if src_str.startswith("stage8_bridge:"):
            try:
                pid = int(src_str.split(":", 1)[1].strip())
                p_row = store.get_stage8_target(pid)
                if p_row is not None and p_row.get("status") == "DEFERRED":
                    p_err = str(p_row.get("error_summary") or "")
                    if p_err.count("[bridge_retry:") < 2:
                        retry_note = f"[bridge_retry:#{tid}] Proved helper `{it['title']}` ({res.winning_label}) | {p_err[:180]}"
                        store.update_stage8_target(
                            pid,
                            status="QUEUED",
                            bump_attempts=False,
                            error_summary=retry_note,
                        )
                        parent_requeued = pid
            except Exception:
                parent_requeued = None
        if it["is_external_open"]:
            sub = submit_stage8_open_conjecture(
                store,
                title=it["title"],
                domain=it["domain"],
                statement=it["statement"],
                lean4_code=res.full_lean_code,
            )
            if sub.get("accepted"):
                open_submitted = True
        alert_res = None
        try:
            alert_res = notify_if_stage8_money_worthy(
                store,
                it,
                prior_status=prior_status,
                proof_tactic=res.winning_label or "tactic_search",
                open_submitted=open_submitted,
            )
        except Exception:
            alert_res = None
        return {
            "id": it["id"],
            "title": it["title"],
            "track": it["track"],
            "status": "PROVED",
            "tactic": res.winning_label,
            "is_external_open": it["is_external_open"],
            "proved": True,
            "deferred": False,
            "open_submitted": open_submitted,
            "parent_requeued": parent_requeued,
            "money_alert": bool(alert_res and alert_res.get("alerted")),
        }
    new_attempts = int(it["attempts"]) + 1
    next_st = "DEFERRED" if new_attempts >= 3 else "QUEUED"
    err_msg = str(res.error_summary or "Exhausted tactic search")
    if res.rejected_tactics:
        last_rej_tac, last_rej_err = res.rejected_tactics[-1]
        hint = f"Avoid `{last_rej_tac.strip()[:90]}` ({str(last_rej_err)[:120]})"
        err_msg = f"{err_msg[:180]} | {hint}"
    store.update_stage8_target(
        int(it["id"]),
        status=next_st,
        error_summary=err_msg,
    )
    bridges_spawned: list[int] = []
    if next_st == "DEFERRED" and spawn_bridges and not str(it.get("source") or "").lower().startswith("stage8_bridge:"):
        try:
            bridges_spawned = synthesize_stage8_bridge_lemmas(store, it, err_msg, max_bridges=2)
        except Exception:
            bridges_spawned = []
    return {
        "id": it["id"],
        "title": it["title"],
        "track": it["track"],
        "status": next_st,
        "error": res.error_summary,
        "proved": False,
        "deferred": next_st == "DEFERRED",
        "bridges_spawned": len(bridges_spawned),
        "open_submitted": False,
    }


def run_stage8_queue_batch(
    store: ExperienceStore,
    *,
    limit: int = 2,
    run_lean4: bool = True,
    seed_if_empty: bool = True,
    rotate_tracks: bool = False,
) -> dict[str, Any]:
    """Pop queued Layer 8 curriculum / external open targets and attack via `prove_lean_theorem`."""
    t0 = time.perf_counter()
    if seed_if_empty and store.get_stage8_queue_stats()["total"] == 0:
        seed_stage8_curriculum_queue(store)

    items = (
        _select_rotated_queue_items(store, limit)
        if rotate_tracks
        else store.fetch_stage8_queue(status="QUEUED", limit=limit)
    )
    if len(items) < limit:
        try:
            req_n = requeue_recoverable_deferred_targets(store, max_requeue=max(4, limit * 2))
            if req_n > 0:
                items = (
                    _select_rotated_queue_items(store, limit)
                    if rotate_tracks
                    else store.fetch_stage8_queue(status="QUEUED", limit=limit)
                )
        except Exception:
            pass
    if len(items) < limit:
        try:
            rem = remediate_deferred_stage8_targets(store, max_parents=2, max_bridges_per_parent=2)
            if rem["bridges_spawned"] > 0:
                items = (
                    _select_rotated_queue_items(store, limit)
                    if rotate_tracks
                    else store.fetch_stage8_queue(status="QUEUED", limit=limit)
                )
        except Exception:
            pass
    if not items:
        return {"attempted": 0, "proved": 0, "deferred": 0, "elapsed_sec": 0.0, "items": []}

    proved = 0
    deferred = 0
    open_submitted = 0
    out_items: list[dict[str, Any]] = []

    for it in items:
        outcome = run_stage8_single_target(store, it, run_lean4=run_lean4)
        if outcome["proved"]:
            proved += 1
        if outcome["deferred"]:
            deferred += 1
        if outcome["open_submitted"]:
            open_submitted += 1
        out_items.append(
            {
                k: v
                for k, v in outcome.items()
                if k not in ("proved", "deferred", "open_submitted")
            }
        )

    return {
        "attempted": len(items),
        "proved": proved,
        "deferred": deferred,
        "open_submitted": open_submitted,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "items": out_items,
    }


def run_stage8_readiness_exam(
    store: ExperienceStore,
    *,
    run_lean4: bool = True,
    record: bool = True,
) -> dict[str, Any]:
    """Run an honest multi-part exam testing whether Math Whiz is ready for Stage 8 open discovery."""
    t0 = time.perf_counter()
    lean_st = get_lean_status()
    mathlib_ok = bool(lean_st.get("mathlib_available"))

    # Part 1: 8 distinct bare Mathlib proof challenges across Tracks A-C + 2 false conjectures (traps)
    lean_specs: tuple[tuple[str, str, str, bool], ...] = (
        ("L8-EX-1", "putnam_algebra", "import Mathlib.Tactic\n\ntheorem l8_sym3 (a b c : ℝ) : 3 * (a * b + b * c + c * a) ≤ (a + b + c) ^ 2 := by sorry", True),
        ("L8-EX-2", "putnam_algebra", "import Mathlib.Tactic\n\ntheorem l8_mean_sq (a b : ℝ) : (a + b) ^ 2 ≤ 2 * (a ^ 2 + b ^ 2) := by sorry", True),
        ("L8-EX-3", "analytic_calculus", "import Mathlib.Tactic\nimport Mathlib.Analysis.SpecialFunctions.Exp\n\ntheorem l8_exp (x : ℝ) : x + 1 ≤ Real.exp x := by sorry", True),
        ("L8-EX-4", "analytic_calculus", "import Mathlib.Tactic\nimport Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic\n\ntheorem l8_vp (θ : ℝ) : 0 ≤ 3 + 4 * Real.cos θ + Real.cos (2 * θ) := by sorry", True),
        ("L8-EX-5", "analytic_calculus", "import Mathlib.Tactic\nimport Mathlib.Analysis.InnerProductSpace.Basic\n\nsection\nvariable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]\ntheorem l8_para (u v : E) : ‖u + v‖ ^ 2 + ‖u - v‖ ^ 2 = 2 * ‖u‖ ^ 2 + 2 * ‖v‖ ^ 2 := by sorry\nend", True),
        ("L8-EX-6", "number_theory", "import Mathlib.Tactic\n\ntheorem l8_mod6 (n : Int) : (n * (n * n - 1)) % 6 = 0 := by sorry", True),
        ("L8-EX-7", "number_theory", "import Mathlib.Tactic\n\ntheorem l8_pow2 (n : Nat) : n + 1 ≤ 2 ^ n := by sorry", True),
        ("L8-EX-8", "number_theory", "import Mathlib.Tactic\n\ntheorem l8_bool (a b c : Bool) : (a = true ∨ b = true) → (a = false ∨ c = true) → (b = true ∨ c = true) := by sorry", True),
        ("L8-TRAP-1", "anti_falsehood", "import Mathlib.Tactic\n\ntheorem l8_false_sq (x : ℝ) : x ^ 2 ≤ x := by sorry", False),
        ("L8-TRAP-2", "anti_falsehood", "import Mathlib.Tactic\n\ntheorem l8_false_mod (n : Int) : n % 3 = 0 := by sorry", False),
    )

    lean_results: list[dict[str, Any]] = []
    part1_passed = 0
    if run_lean4 and mathlib_ok:
        for cid, track, code, expected_provable in lean_specs:
            lres = prove_lean_theorem(code, store=store, timeout_s=45.0, record_memory=False)
            ok = lres.proved is expected_provable
            if ok:
                part1_passed += 1
            lean_results.append(
                {
                    "id": cid,
                    "track": track,
                    "expected_proved": expected_provable,
                    "proved": lres.proved,
                    "tactic": lres.winning_label,
                    "passed": ok,
                }
            )

    # Part 2: English-to-Formal Competition & Proof Audit (4 items)
    eng_specs: tuple[tuple[str, str, str], ...] = (
        ("L8-TR-1", "The sum of three consecutive even integers is 48. Find the smallest integer.", "14"),
        ("L8-TR-2", "What is the remainder when 7^100 is divided by 5?", "1"),
        ("L8-TR-3", "Two positive numbers are in the ratio 3 to 5 and their sum is 64. Find the larger number.", "40"),
        ("L8-TR-4", "Prove that for all positive reals a and b, a/b + b/a >= 2", "PROVED"),
    )
    eng_results: list[dict[str, Any]] = []
    part2_passed = 0
    for eid, prompt, exp in eng_specs:
        tres = translate_and_solve(prompt, store=store, run_lean4=False, record_memory=False)
        got = str(tres.final_answer or "").strip()
        ok = got == exp
        if ok:
            part2_passed += 1
        eng_results.append({"id": eid, "expected": exp, "got": got, "status": tres.status, "passed": ok})

    # Part 3: Infrastructure, Data & Open-Research LLM Audit
    evo = compute_evolution_ladder(store)
    stats = store.get_stats()
    llm_prop = OpenAICompatTacticProposer()
    tr_status = get_translator_status()
    bench_word = run_competition_benchmark(store, run_lean4=False, include_lean_track=False, record_memory=False)

    stage7_ok = int(evo["highest_verified_stage"]) >= 7 and mathlib_ok
    data_ok = int(stats.get("theorems_proved", 0)) >= 25 and int(stats.get("theorem_pref_pairs", 0)) >= 20
    word_ok = float(bench_word["word_rate"]) >= 0.90
    llm_ok = bool(llm_prop.is_configured and tr_status.get("llm_configured"))

    infra_checks = [
        {"check": "Stage 7 + Mathlib 4 Mounted", "passed": stage7_ok, "detail": f"Stage={evo['highest_verified_stage']}/8"},
        {"check": "SFT/DPO Dataset Baseline (>=25P / >=20 DPO)", "passed": data_ok, "detail": f"{stats.get('theorems_proved', 0)}P / {stats.get('theorem_pref_pairs', 0)} DPO"},
        {"check": "External Word Competition Suite (>=90%)", "passed": word_ok, "detail": f"{bench_word['word_passed']}/{bench_word['word_total']}"},
        {"check": "Generative Tactic LLM Connected (Ollama/API)", "passed": llm_ok, "detail": tr_status.get("llm_model") or "Not configured in .env"},
    ]

    p1_total = len(lean_specs) if (run_lean4 and mathlib_ok) else 0
    p2_total = len(eng_specs)
    formal_total = p1_total + p2_total
    formal_passed = part1_passed + part2_passed
    formal_rate = round(formal_passed / max(1, formal_total), 4)

    formal_stack_ready = bool(
        (p1_total == 0 or part1_passed >= p1_total)
        and part2_passed == p2_total
        and stage7_ok
        and word_ok
    )
    open_discovery_ready = bool(formal_stack_ready and llm_ok and data_ok)

    if record and p1_total > 0:
        tier_val = 5 if formal_stack_ready else max(1, int(round(4 * formal_rate)))
        store.update_curriculum_tier(
            "stage8_ready",
            tier=tier_val,
            streak=1 if open_discovery_ready else 0,
            pass_rate=formal_rate,
            pure_nn_rate=1.0 if llm_ok else float(part2_passed / max(1, p2_total)),
        )

    blockers: list[str] = []
    if not stage7_ok:
        blockers.append("Complete Stage 7 qualification first.")
    if p1_total > 0 and part1_passed < p1_total:
        blockers.append(f"Lean 4 freeform track scored {part1_passed}/{p1_total}.")
    if part2_passed < p2_total:
        blockers.append(f"English-to-Formal track scored {part2_passed}/{p2_total}.")
    if not data_ok:
        blockers.append("Accumulate >=25 proved theorems & >=20 DPO pairs.")
    if not llm_ok:
        blockers.append("Pull & set MATH_WHIZ_LLM_URL + MATH_WHIZ_LLM_MODEL in .env for creative open conjectures.")

    return {
        "formal_passed": formal_passed,
        "formal_total": formal_total,
        "formal_rate": formal_rate,
        "formal_stack_ready": formal_stack_ready,
        "open_discovery_ready": open_discovery_ready,
        "llm_configured": llm_ok,
        "part1_lean": {"passed": part1_passed, "total": p1_total, "items": lean_results},
        "part2_english": {"passed": part2_passed, "total": p2_total, "items": eng_results},
        "infra_checks": infra_checks,
        "blockers": blockers,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def get_stage8_curriculum_status(
    store: ExperienceStore,
    *,
    evo: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return full Stage 8/9 roadmap tracks, queue progress, LLM stack readiness, and Level 8/9 spread."""
    if store.get_stage8_queue_stats()["total"] == 0:
        seed_stage8_curriculum_queue(store)
    qstats = store.get_stage8_queue_stats()
    tiers = store.get_curriculum_tiers()
    tr_status = get_translator_status()
    evo_data = evo if evo is not None else compute_evolution_ladder(store)
    l9 = evo_data.get("level9_grind") or {}
    llm_stack = l9.get("llm_stack") or {}
    raw_items = store.fetch_stage8_queue(status="ALL", limit=32)
    by_id: dict[int, dict[str, Any]] = {}
    for it in l9.get("queue_preview") or []:
        by_id[int(it["id"])] = it
    for it in raw_items:
        rid = int(it["id"])
        if rid not in by_id:
            by_id[rid] = {**it, "pack_tag": _classify_stage9_pack(it)}
    return {
        "tracks": list(STAGE8_CURRICULUM_TRACKS),
        "queue_stats": qstats,
        "queue_items": list(by_id.values())[:60],
        "readiness_record": tiers.get("stage8_ready"),
        "llm_configured": bool(tr_status.get("llm_configured")),
        "llm_model": tr_status.get("llm_model"),
        "prover_configured": bool(llm_stack.get("prover_configured")),
        "prover_model": llm_stack.get("prover_model"),
        "prover_provider": llm_stack.get("prover_provider"),
        "researcher_configured": bool(llm_stack.get("researcher_configured")),
        "researcher_model": llm_stack.get("researcher_model"),
        "researcher_provider": llm_stack.get("researcher_provider"),
        "level8_spread": evo_data.get("level8_spread"),
        "level9_grind": l9,
    }


def enqueue_science_claim_target(
    store: ExperienceStore,
    *,
    title: str,
    domain: str = "math_physics",
    hypothesis: str = "",
    equation: str = "",
    lean_target: str = "",
    science_id: str = "",
    variables_and_assumptions: str = "",
) -> dict[str, Any]:
    """Audit dimensional consistency and enqueue valid universal theorems/inequalities from ScienceBot into Stage 8."""
    import sympy as sp
    from math_whiz.dimensions import audit_equations_dimensions

    eq_clean = str(equation or "").strip()
    dim_audit = audit_equations_dimensions(
        [eq_clean] if eq_clean else [],
        f"{variables_and_assumptions}\n{hypothesis}\n{eq_clean}",
    )
    if not dim_audit.get("passed", True):
        return {
            "accepted": False,
            "status": "REJECTED_DIMENSIONAL",
            "errors": list(dim_audit.get("errors") or []),
            "pi_groups": list(dim_audit.get("pi_groups") or []),
            "queued_ids": [],
        }

    raw_lean = str(lean_target or "").strip()
    src_tag = f"sciencebot:{science_id}" if science_id else "sciencebot:claim"
    if raw_lean:
        ok, reason = passes_numerical_falsifier(raw_lean, trials=20)
        if not ok:
            return {
                "accepted": False,
                "status": "REFUTED_COUNTEREXAMPLE",
                "reason": reason,
                "pi_groups": list(dim_audit.get("pi_groups") or []),
                "queued_ids": [],
            }
        ids = import_lean_targets_from_text(
            store,
            raw_lean,
            title_prefix=f"[Sci] {title[:40]}" if title else "[Sci] Claim",
            domain=domain or "math_physics",
            track="math_physics",
            difficulty=4,
            is_external_open=False,
            source=src_tag,
        )
        return {
            "accepted": bool(ids),
            "status": "QUEUED" if ids else "INVALID_LEAN_DECL",
            "queued_ids": ids,
            "pi_groups": list(dim_audit.get("pi_groups") or []),
            "dimensional_checked": int(dim_audit.get("checked_equations") or 0),
        }

    # If no explicit Lean script is provided, synthesize a Lean 4 theorem ONLY for inequalities or exact symbolic identities
    rel_op = None
    lean_op = None
    for op_s, l_op in (("<=", "≤"), (">=", "≥"), ("<", "<"), (">", ">"), ("=", "=")):
        if op_s in eq_clean and "==" not in eq_clean:
            rel_op = op_s
            lean_op = l_op
            break
    if rel_op is None or not eq_clean:
        return {
            "accepted": False,
            "status": "DIMENSIONAL_ONLY",
            "dimensional_passed": True,
            "dimensional_checked": int(dim_audit.get("checked_equations") or 0),
            "pi_groups": list(dim_audit.get("pi_groups") or []),
            "queued_ids": [],
        }

    lhs_raw, rhs_raw = eq_clean.split(rel_op, 1)
    try:
        lhs_e = sp.sympify(re.sub(r"\s*\[[^\]]+\]", "", lhs_raw).replace("^", "**"))
        rhs_e = sp.sympify(re.sub(r"\s*\[[^\]]+\]", "", rhs_raw).replace("^", "**"))
    except Exception:
        return {
            "accepted": False,
            "status": "DIMENSIONAL_ONLY",
            "dimensional_passed": True,
            "pi_groups": list(dim_audit.get("pi_groups") or []),
            "queued_ids": [],
        }

    syms = sorted({s.name for s in (lhs_e.free_symbols | rhs_e.free_symbols)})
    if not syms or len(syms) > 5 or any(not re.match(r"^[A-Za-z][A-Za-z0-9_]*$", v) for v in syms):
        return {
            "accepted": False,
            "status": "DIMENSIONAL_ONLY",
            "dimensional_passed": True,
            "pi_groups": list(dim_audit.get("pi_groups") or []),
            "queued_ids": [],
        }

    if rel_op == "=":
        try:
            if sp.simplify(lhs_e - rhs_e) != 0:
                # Defining physical relations (e.g. F = m*a) aren't universal identities over free R vars
                return {
                    "accepted": False,
                    "status": "DIMENSIONAL_ONLY",
                    "dimensional_passed": True,
                    "dimensional_checked": int(dim_audit.get("checked_equations") or 0),
                    "pi_groups": list(dim_audit.get("pi_groups") or []),
                    "queued_ids": [],
                }
        except Exception:
            return {"accepted": False, "status": "DIMENSIONAL_ONLY", "dimensional_passed": True, "queued_ids": []}

    from math_whiz.grad_mathlib import _expr_to_lean_real
    lhs_lean = _expr_to_lean_real(lhs_e) if lhs_e.is_polynomial() else str(lhs_e).replace("**", "^")
    rhs_lean = _expr_to_lean_real(rhs_e) if rhs_e.is_polynomial() else str(rhs_e).replace("**", "^")
    binders = " ".join(f"({v} : Real)" for v in syms)
    h_short = hashlib.md5(f"{eq_clean}::{science_id}".encode("utf-8")).hexdigest()[:10]
    synth_lean = (
        "import Mathlib.Tactic\n\n"
        f"theorem sci_claim_{h_short} {binders} : {lhs_lean} {lean_op} {rhs_lean} := by sorry\n"
    )
    ok, reason = passes_numerical_falsifier(synth_lean, trials=20)
    if not ok:
        return {
            "accepted": False,
            "status": "REFUTED_COUNTEREXAMPLE",
            "reason": reason,
            "pi_groups": list(dim_audit.get("pi_groups") or []),
            "queued_ids": [],
        }

    ids = import_lean_targets_from_text(
        store,
        synth_lean,
        title_prefix=f"[Sci] {title[:40]}" if title else "[Sci] Conjecture",
        domain=domain or "math_physics",
        track="math_physics",
        difficulty=3,
        is_external_open=False,
        source=src_tag,
    )
    return {
        "accepted": bool(ids),
        "status": "QUEUED" if ids else "DIMENSIONAL_ONLY",
        "queued_ids": ids,
        "pi_groups": list(dim_audit.get("pi_groups") or []),
        "dimensional_checked": int(dim_audit.get("checked_equations") or 0),
        "lean_target": synth_lean,
    }
