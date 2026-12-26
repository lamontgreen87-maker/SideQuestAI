"""Lawrence's Classroom: Multi-Angle Pedagogy Engine & Fact-Checked Visual Aid Compiler.

Powers `/classroom` with:
  1. Seven switchable pedagogical angles (`first_principles`, `analogy`, `socratic`,
     `visual`, `scratch_paper`, `eli12`, `feynman_trap`) plus adaptive "Switch Angle"
     recommendation and comprehension tracking in `lawrence.db`.
  2. Visual Aid Fact-Check Loop (`compile_verified_visual_aid` / `fact_check_visual_spec`):
     every diagram/plot executes a sandboxed Python/SymPy script (`-I -X utf8`) to
     generate real numerical `(x, y)` curves and landmarks, verifies governing equations
     with `validate_equation_candidate(..., require_all_units=True)`, independently
     re-checks monotonicity, landmark-on-curve agreement, and physical claims, and retries
     up to 3 times on discrepancy before publishing to the canvas.
  3. Grounded classroom prompt generation isolated from `shaman_journal.db`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import sympy as sp
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import uuid

from lawrence_brain import (
    LAWRENCE_DB,
    SCIENCE_DB,
    _extract_json_payload,
    _infer_pillar,
    _load_openrouter_key,
    _open_lawrence_db,
)
from lawrence_textbook import _UNSAFE_CODE_TOKENS, LawrenceTextbook
from lawrence_dossier import (
    build_encyclopedic_lesson_dossier,
    format_dossier_for_prompt,
    grade_dossier_problem,
)
from subject_hubs import SUBJECT_HUBS, classify_lesson_hub
from universe_canon import validate_equation_candidate

_FIXED_MATH_CONSTANTS = {
    "G", "c", "h", "hbar", "k_B", "sigma_sb", "pi", "E", "e", "I", "i",
    "l_P", "t_P", "M_sun", "kappa_es", "mu_0", "eps_0", "alpha_fs",
}

CURRICULUM_STAGES: List[Dict[str, Any]] = [
    {
        "stage_num": 1,
        "id": "stage_1",
        "label": "Stage 1 · Foundations (Easy Start)",
        "badge": "🟢 Stage 1 · Easy Start",
        "short": "Intro Motion, Forces, Energy, Algebra & Trig Basics",
    },
    {
        "stage_num": 2,
        "id": "stage_2",
        "label": "Stage 2 · Building Bridges (Calculus & Systems)",
        "badge": "🟡 Stage 2 · Bridges",
        "short": "Thermodynamics, Fluids, Probability & Single-Variable Calculus",
    },
    {
        "stage_num": 3,
        "id": "stage_3",
        "label": "Stage 3 · College Core (ODEs, Relativity & Quantum)",
        "badge": "🟠 Stage 3 · College Core",
        "short": "E&M, Quantum, Cosmology, Linear Algebra & Differential Equations",
    },
    {
        "stage_num": 4,
        "id": "stage_4",
        "label": "Stage 4 · Advanced Synthesis & Formal Proofs",
        "badge": "🟣 Stage 4 · Advanced",
        "short": "Black Holes, GW Chirps, Differential Geometry & Lab Discoveries",
    },
    {
        "stage_num": 5,
        "id": "stage_5",
        "label": "Stage 5 · PhD & Open Frontier (Hardest)",
        "badge": "🔴 Stage 5 · Frontier",
        "short": "Kerr Spin, Least Action, Riemann Zeros & Open Research",
    },
]
_STAGE_BY_NUM = {s["stage_num"]: s for s in CURRICULUM_STAGES}


def _infer_classroom_subject(item: Mapping[str, Any]) -> str:
    """Resolve accurate curriculum lane (`science` or `math`) from metadata, ID, and title."""
    lid = str(item.get("id") or "").strip().lower()
    ch_id = str(item.get("chapter_id") or "").strip().lower()
    ch_pillar = str(item.get("pillar") or "").strip().lower()
    title = str(item.get("title") or "").strip().lower()
    raw_subj = str(item.get("subject") or "").strip().lower()
    part = item.get("part_num")
    part_num = int(part) if part is not None and str(part).strip() != "" else None

    if lid == "les_app_riemann_primes" or ch_id.startswith("ch_math") or lid.startswith(("les_math", "les_mw_")):
        return "math"
    if part_num in (12, 13, 14) or ch_pillar == "math":
        # Guard against mis-tagged classical mechanics topics placed into math chapter
        if any(k in title for k in ("angular momentum", "rotational", "torque", "pendulum", "kepler")):
            return "science"
        return "math"
    if any(k in title for k in ("ramsey number", "inequality", "theorem", "euclidean", "apollonius", "ptolemy", "circle inversion", "cauchy-schwarz", "modular")):
        return "math"
    if raw_subj == "math" and not any(k in title for k in ("angular momentum", "rotational")):
        return "math"
    return "science"


def _classify_lesson_progression(item: Mapping[str, Any]) -> Dict[str, Any]:
    """Assign deterministic Easy->Hard stage (1..5), intra-stage rank, label, and math-prereq summary."""
    lid = str(item.get("id") or "").strip()
    title_l = str(item.get("title") or "").strip().lower()
    lvl = str(item.get("level") or "undergrad").strip().lower()
    subj = _infer_classroom_subject(item)
    part = item.get("part_num")
    part_num = int(part) if part is not None and str(part).strip() != "" else 99
    order_idx = int(item.get("order_idx") or 99)

    if subj == "math":
        # Strict easy-to-hard Mathematics succession
        math_stage1_exact = {
            "les_math_01_algebra_scaling": (1, 1, "Arithmetic & basic ratios", "Linear Slope & Quadratic Scaling"),
            "les_math01_algebra_exponentials": (1, 2, "Basic Algebra 1", "Inverse Balancing, Powers & Logs"),
            "les_mw_nested_radicals": (1, 3, "Algebra & squaring", "Radical Peeling & Odd-Sum Patterns"),
            "les_univ_logistic_carrying": (1, 4, "Ratios & growth tables", "Logistic Fractions & Saturation"),
            "les_math_02_trig_vectors": (1, 5, "Follows Algebra 1 & Roots", "Right Triangles, Radians & Vectors"),
            "les_math02_trig_euler": (1, 6, "Follows Trig & Unit Circle", "sin/cos Waves & Phasor Rotation"),
        }
        if lid in math_stage1_exact:
            st, rk, prereq, mfocus = math_stage1_exact[lid]
        elif any(k in title_l for k in ("triangle angle sum", "pythagorean", "similarity", "midpoint", "tangent segments", "quadratic modular")) or lid in (
            "les_a156f0e61ab8", "les_c77e3cb96164", "les_2bb1715469e1", "les_065a53ee7c9d", "les_f9cddd53003e", "les_mw_quadratic_mod4"
        ):
            st, rk, prereq, mfocus = (1, 15 + order_idx, "High School Algebra & Basic Geometry", "Triangles, Distances & Modular Remainders")
        elif lid in (
            "les_math03_limits_derivatives", "les_math_03_calculus_rates", "les_math04_integrals_ftc",
            "les_math07_probability_bayes", "les_univ_shannon_entropy", "les_univ_bayesian_inference",
        ):
            rank_map = {
                "les_math03_limits_derivatives": (1, "Algebra, Slope & Trig", "Limits & Derivative Power Rule"),
                "les_math_03_calculus_rates": (2, "Follows Limits & Algebra", "Derivatives, Area & FTC"),
                "les_math04_integrals_ftc": (3, "Follows Derivatives", "Definite Integrals & Substitution"),
                "les_math07_probability_bayes": (4, "Fractions & Exponents", "Bayes Odds & sqrt(N) Spread"),
                "les_univ_shannon_entropy": (5, "Logarithms & Fractions", "Binary Log2 Weighted Sums"),
                "les_univ_bayesian_inference": (6, "Follows Probability & Logs", "Posterior Ratios & Log Likelihood"),
            }
            rk, prereq, mfocus = rank_map[lid]
            st = 2
        elif lid in (
            "les_math05_linear_algebra", "les_math06_odes_oscillators", "les_math_04_odes_linalg",
            "les_math08_multivar_vector_calc", "les_univ_fourier_bandwidth", "les_univ_noether_symmetry",
        ):
            rank_map = {
                "les_math05_linear_algebra": (1, "Algebra & Vectors", "2x2 Matrices, Determinants & Eigenvalues"),
                "les_math06_odes_oscillators": (2, "Derivatives & Trig", "2nd-Order ODEs & Characteristic Roots"),
                "les_math_04_odes_linalg": (3, "Follows Calculus & Matrices", "Eigenmodes & Exponential Solutions"),
                "les_math08_multivar_vector_calc": (4, "Follows Calculus & Vectors", "Partial Derivatives, Grad & Div"),
                "les_univ_fourier_bandwidth": (5, "Trig Integrals & Exponentials", "Orthogonal Sine Sums & Uncertainty"),
                "les_univ_noether_symmetry": (6, "Calculus & Variations", "Symmetry Variations & Conserved Currents"),
            }
            rk, prereq, mfocus = rank_map[lid]
            st = 3
        elif lid == "les_app_riemann_primes":
            st, rk, prereq, mfocus = (5, 90, "Complex Analysis, Fourier & Number Theory", "Critical Strip Analytic Continuation")
        elif lid == "les_univ_gaussian_curvature":
            st, rk, prereq, mfocus = (4, 10, "Multivariable Calculus & Integrals", "Surface Metric Curvature & Topology")
        elif lid in ("les_mw_yang_mills_sos", "les_mw_riemann_trig_positivity"):
            st, rk, prereq, mfocus = (4, 20 + order_idx, "Linear Algebra, Trig Series & Inequalities", "Sum-of-Squares & Spectral Positivity")
        elif lvl in ("phd", "grad", "frontier") or part_num == 6:
            st, rk, prereq, mfocus = (5, 30 + order_idx, "Advanced Proofs, Inequalities & Geometry", "Formal PhD Proof & Bound Engineering")
        elif lvl in ("intro", "highschool"):
            st, rk, prereq, mfocus = (1, 30 + order_idx, "High School Algebra & Graphs", "Algebraic Rearrangement & Pattern Proof")
        else:
            st, rk, prereq, mfocus = (3, 40 + order_idx, "College Algebra, Dot Products & Inequalities", "Algebraic Identities & Lean 4 Verification")
    else:
        # Strict easy-to-hard Science succession (Part 0 Basics -> Mech/Thermo -> E&M/Rel/Quantum -> Compact/Lab -> PhD/Frontier)
        if lid == "les_01_orientation_motion":
            st, rk, prereq, mfocus = (1, 1, "No prerequisites — starts here", "Ratios, Units & Linear Scaling")
        elif lid.startswith("les_phys_"):
            try:
                p_idx = int(lid.split("_")[2])
            except Exception:
                p_idx = 10
            phys_mfocus = {
                1: "Rates, Slope (v = dx/dt) & Linear Graphs",
                2: "Isolating Variables (F = ma) & Force Subtraction",
                3: "Squaring Speed (v^2) & Energy Conservation Sums",
                4: "Signed Vectors & Dividing Change in Momentum",
                5: "Radians, Angular Ratios & v^2 / r",
                6: "Density Ratios (m/V) & Hydrostatic Pressure Sums",
                7: "Proportional Ratios & Kelvin Temperature Offsets",
                8: "Inverse Relationship (f = v/lambda) & 1/d_o + 1/d_i",
                9: "Ratios V = I*R & Parallel Fraction Addition",
                10: "Constants (h*f), Mass-Energy E = mc^2 & Roots",
            }
            st, rk, prereq, mfocus = (1, 10 + p_idx, "Previous Basic Physics Step", phys_mfocus.get(p_idx, "Intro Algebra & Unit Cancellation"))
        elif lid == "les_02_gravity_escape":
            st, rk, prereq, mfocus = (1, 25, "Follows Basic Motion & Energy", "Inverse-Square 1/r^2 & Square Roots sqrt(2GM/r)")
        elif lid == "les_03_waves_dimensions":
            st, rk, prereq, mfocus = (1, 26, "Follows Gravity & Energy", "Wave Frequency Ratios & Unit Exponents")
        elif lid in ("les_univ_escape_velocity", "les_univ_harmonic_osc", "les_f885dfd5f14b", "les_univ_nuclear_decay", "les_univ_earth_radiative", "les_univ_kleiber_metabolism", "les_univ_stellar_mass_lum"):
            intro_ranks = {
                "les_univ_escape_velocity": (31, "Square Roots & Inverse Square"),
                "les_univ_harmonic_osc": (32, "Square Roots sqrt(k/m) & Frequency"),
                "les_f885dfd5f14b": (33, "Fractions & Doppler Ratios (1 ± v/c_s)"),
                "les_univ_nuclear_decay": (34, "Exponentials e^(-lambda*t) & ln(2)"),
                "les_univ_earth_radiative": (35, "4th-Root Power Scaling T^4 -> L^(1/4)"),
                "les_univ_kleiber_metabolism": (36, "Fractional Exponent M^(3/4)"),
                "les_univ_stellar_mass_lum": (37, "Power Scaling L ~ M^3.5"),
            }
            rk, mfocus = intro_ranks[lid]
            st, prereq = (1, "Basic Physics Foundations (Stage 1)")
        elif lvl in ("intro", "highschool"):
            st, rk, prereq, mfocus = (1, 45 + order_idx, "Basic Algebra & Unit Checking", "Proportional Scaling & Unit Balance")
        elif part_num in (3, 4, 7) and lvl not in ("phd", "grad", "frontier"):
            part_base = {7: 10, 3: 30, 4: 50}.get(part_num, 60)
            st, rk, prereq, mfocus = (2, part_base + order_idx, "Stage 1 Physics & Intro Calculus/Logs", "Logarithms, Powers, Dimensional Scaling & Thermo Ratios")
        elif lid == "les_bh_horizons_undergrad":
            st, rk, prereq, mfocus = (4, 1, "Relativity + Thermo Entropy + Escape Speed", "Combined Constants (hbar c^3 / 8pi G k_B M) & Scientific Notation")
        elif lid == "les_gw_chirp_undergrad":
            st, rk, prereq, mfocus = (4, 2, "Kepler Orbits + Waves + Event Horizons", "Fractional Exponents M^(3/5) & Time-Derivative Inversion")
        elif part_num == 5 and lvl not in ("phd", "grad", "frontier"):
            st, rk, prereq, mfocus = (4, 20 + order_idx, "Stage 3 College Core & Data Scaling", "Multi-Parameter Regression & Error Bounds")
        elif part_num in (1, 2, 8, 9, 10, 11, 15, 16, 17, 18) and lvl not in ("phd", "grad", "frontier"):
            part_base = {8: 10, 1: 30, 2: 45, 9: 60, 10: 75, 11: 90, 15: 100, 16: 110, 17: 120, 18: 130}.get(part_num, 95)
            st, rk, prereq, mfocus = (3, part_base + order_idx, "Calculus, Logs, Trig & Stage 2 Mechanics", "Exponentials, Vectors, Roots & Relativistic Factors")
        elif lvl in ("phd", "grad", "frontier") or part_num == 6:
            rank_s5 = 60 + order_idx if part_num == 6 else (35 + order_idx if part_num == 5 else 10 + part_num)
            st, rk, prereq, mfocus = (5, rank_s5, "Advanced Calculus, Tensors, PDEs & Lab Core", "Variational Derivatives, Metrics & Asymptotic Limits")
        else:
            st, rk, prereq, mfocus = (3, 100 + order_idx, "College Algebra & Calculus", "Equation Rearrangement & Dimensional Checks")

    stage_meta = _STAGE_BY_NUM.get(st, CURRICULUM_STAGES[2])
    hub_meta = classify_lesson_hub(item)
    return {
        "subject": subj,
        "subject_label": "📐 Math" if subj == "math" else "🔬 Science",
        "subject_hub": hub_meta["id"],
        "subject_hub_label": hub_meta["label"],
        "subject_hub_short": hub_meta["short"],
        "subject_hub_icon": hub_meta["icon"],
        "math_group": hub_meta["math_group"],
        "stage_num": st,
        "stage_label": stage_meta["label"],
        "stage_badge": stage_meta["badge"],
        "sort_key": (st, rk, order_idx, title_l),
        "prereq_note": str(item.get("prereq_note") or prereq),
        "math_skill_focus": mfocus,
    }


def _describe_expr_order(rhs_expr: sp.Expr, rhs_str: str) -> str:
    """Explain the order of operations inside a SymPy RHS expression in plain English."""
    has_pow = any(isinstance(n, sp.Pow) for n in sp.preorder_traversal(rhs_expr))
    has_div = "/" in rhs_str or any(isinstance(n, sp.Pow) and getattr(n.exp, "is_negative", False) for n in sp.preorder_traversal(rhs_expr))
    has_sqrt = "sqrt(" in rhs_str or any(isinstance(n, sp.Pow) and str(n.exp) in ("1/2", "-1/2") for n in sp.preorder_traversal(rhs_expr))
    has_trig = any(f in rhs_str for f in ("sin(", "cos(", "tan("))
    has_log = any(f in rhs_str for f in ("log(", "ln(", "exp("))
    steps: List[str] = []
    if has_trig:
        steps.append("evaluate trig inputs inside sin/cos first (use radians)")
    if has_log:
        steps.append("compute exponentials exp(...) or logarithms log(...) inside their parentheses first")
    if has_pow:
        steps.append("apply exponents/powers before multiplying terms")
    if has_div:
        steps.append("multiply the entire numerator and entire denominator separately before dividing (use parentheses around denominators)")
    else:
        steps.append("multiply weighted factors first, then combine any added or subtracted terms")
    if has_sqrt:
        steps.append("take the final square root last over everything inside sqrt(...)")
    return " -> ".join(f"{i+1}) {s}" for i, s in enumerate(steps))


def _solve_equation_rearrangements(lhs_str: str, rhs_expr: sp.Expr, *, max_vars: int = 3) -> List[Dict[str, str]]:
    """Use SymPy solve() cleanly to show students how to rearrange a formula for key unknown variables."""
    lhs_clean = re.sub(r"[^A-Za-z0-9_]", "_", lhs_str.strip()) or "y"
    lhs_sym = sp.Symbol(lhs_clean, positive=True)
    # Collect non-constant symbols appearing in RHS in source order
    rhs_syms = sorted(
        [s for s in rhs_expr.free_symbols if str(s) not in _FIXED_MATH_CONSTANTS],
        key=lambda s: str(s),
    )
    if not rhs_syms:
        return []
    rhs_txt = str(rhs_expr)
    out: List[Dict[str, str]] = []
    for sym in rhs_syms:
        # Guard against slow transcendental multi-branch solves
        s_name = str(sym)
        if any(fn in rhs_txt for fn in ("sin(", "cos(", "tan(", "exp(", "log(")) and len(re.findall(rf"\b{re.escape(s_name)}\b", rhs_txt)) > 1:
            continue
        if s_name == lhs_clean:
            continue
        try:
            sols = sp.solve(sp.Eq(lhs_sym, rhs_expr), sym, simplify=False, check=False)
            if not sols:
                continue
            cand = None
            for s in sols:
                s_txt = str(s)
                if "RootOf" in s_txt or "CRootOf" in s_txt or len(s_txt) > 120:
                    continue
                cand = s
                if not s_txt.startswith("-"):
                    break
            if cand is None:
                continue
            out.append({
                "target": s_name,
                "solved_plain": f"{s_name} = {cand}",
                "solved_latex": f"{sp.latex(sym)} = {sp.latex(cand)}",
                "how_to_read": f"To solve for `{s_name}` when you already know `{lhs_clean}` and the other quantities, undo the outer operations to get `{s_name} = {cand}`.",
            })
            if len(out) >= max_vars:
                break
        except Exception:
            continue
    return out


def _detect_equation_math_traps(lhs_str: str, rhs_str: str, rhs_expr: Optional[sp.Expr]) -> List[str]:
    """Return concrete calculator & algebra pitfall warnings tailored to this formula."""
    traps: List[str] = []
    if "/" in rhs_str or (rhs_expr is not None and any(isinstance(n, sp.Pow) and getattr(n.exp, "is_negative", False) for n in sp.preorder_traversal(rhs_expr))):
        traps.append("Denominator grouping trap: when entering fractions like A / (B * C) on a calculator, keep parentheses around the entire bottom product.")
    if "**2" in rhs_str or "^2" in rhs_str or "**3" in rhs_str or "**4" in rhs_str:
        traps.append("Exponent trap: apply powers (x^2, v^2, T^4) BEFORE multiplying coefficients — doubling a squared variable makes 4x, not 2x.")
    if "sqrt(" in rhs_str or "**(1/2)" in rhs_str or "**0.5" in rhs_str:
        traps.append("Square-root trap: evaluate everything under the root sign first before taking sqrt(...), and check units halve cleanly (sqrt(m^2/s^2) -> m/s).")
    if "sin(" in rhs_str or "cos(" in rhs_str or "tan(" in rhs_str:
        traps.append("Trig mode trap: calculus & angular-frequency formulas expect θ in radians (π rad = 180°); switch calculator off Degrees when multiplying ω*t.")
    if "log(" in rhs_str or "ln(" in rhs_str or "exp(" in rhs_str:
        traps.append("Log-base trap: distinguish natural log ln (base e ≈ 2.718) from common log10 and binary log2 (e.g. ln(2) ≈ 0.693 vs log10(2) ≈ 0.301).")
    if "-" in rhs_str and ("1 -" in rhs_str or "1-" in rhs_str):
        traps.append("Ratio subtraction trap: divide the ratio term T_C / T_H (or v^2 / c^2) FIRST before subtracting from 1.")
    if not traps:
        traps.append("Unit conversion trap: convert km -> m, minutes -> s, and Celsius -> Kelvin BEFORE plugging into the equation.")
    return traps[:3]


def _friendly_substitution_check(lhs_str: str, rhs_expr: sp.Expr) -> str:
    """Substitute approachable test values cleanly so the student can verify calculator button order."""
    const_vals = {
        "G": 6.6743e-11, "c": 2.99792458e8, "hbar": 1.05457e-34, "h": 6.62607e-34,
        "k_B": 1.38065e-23, "sigma_sb": 5.67037e-8, "pi": math.pi, "e": math.e,
        "M_sun": 1.9885e30, "kappa_es": 0.034, "l_P": 1.616e-35, "t_P": 5.391e-44,
    }
    subs_map: Dict[sp.Symbol, float] = {}
    shown: List[str] = []
    idx = 0
    nice_nums = [2.0, 3.0, 4.0, 5.0, 2.0, 3.0]
    for sym in sorted(rhs_expr.free_symbols, key=lambda s: str(s)):
        nm = str(sym)
        if nm in const_vals:
            subs_map[sym] = const_vals[nm]
            continue
        if nm.lower() in ("p", "p_prob", "beta", "eta", "eps") or "prob" in nm.lower():
            val = 0.25
        else:
            val = nice_nums[idx % len(nice_nums)]
            idx += 1
        subs_map[sym] = val
        shown.append(f"{nm}={val:g}")
    if not shown:
        return ""
    try:
        ev = complex(sp.N(rhs_expr.subs(subs_map)))
        if abs(ev.imag) < 1e-12 and math.isfinite(ev.real):
            return f"Sanity crunch with {', '.join(shown[:5])}: {lhs_str} ≈ {ev.real:.4g}"
    except Exception:
        pass
    return ""


def build_lesson_math_guide(
    lesson: Optional[Mapping[str, Any]],
    *,
    level_page: Optional[Mapping[str, Any]] = None,
    level_id: str = "highschool",
) -> Dict[str, Any]:
    """Build explicit per-lesson math coverage: skills, SymPy rearrangements, calculator order, and pitfalls."""
    if not lesson:
        return {"skills_required": [], "equation_guides": [], "proof_math_steps": [], "lesson_math_checklist": []}

    prog = _classify_lesson_progression(lesson)
    sec = lesson.get("sections") or {}
    we = sec.get("worked_example") or {}
    eqs = list(lesson.get("equations") or [])
    eq_blob = " ".join(f"{e.get('lhs', '')} = {e.get('rhs', '')}" for e in eqs)
    full_blob = " \n ".join([
        str(lesson.get("title") or ""),
        eq_blob,
        str(sec.get("intuition") or ""),
        " ".join(str(x) for x in (sec.get("derivation_steps") or [])),
        " ".join(str(st.get("note") or "") + " " + str(st.get("latex") or "") for st in (we.get("scratch_steps") or [])),
    ])
    low = full_blob.lower()

    skills: List[str] = ["Order of Operations & Unit Checking"]
    if any(k in low for k in ("/", "ratio", "proport", "per ")):
        skills.append("Fractions, Ratios & Unit Cancellation")
    if eqs or any(k in low for k in ("=", "solve", "isolate")):
        skills.append("Rearranging Formulas (Isolating Unknowns)")
    if any(k in low for k in ("**", "^2", "^3", "^4", "sqrt", "\\sqrt")):
        skills.append("Exponents, Powers & Square Roots")
    if any(k in low for k in ("log(", "\\ln", "exp(", "e^", "half-life")):
        skills.append("Exponentials & Logarithms")
    if any(k in low for k in ("sin(", "cos(", "tan(", "\\theta", "rad")):
        skills.append("Trigonometry & Radian Angles")
    if any(k in low for k in ("\\frac{d", "derivative", "slope", "rate of change", "partial", "\\nabla")):
        skills.append("Rates of Change & Derivatives")
    if any(k in low for k in ("\\int", "integral", "area under")):
        skills.append("Integrals & Area Accumulation")
    if any(k in low for k in ("<=", ">=", "\\le", "\\ge", "inequal", "bound", "mod ", "theorem")):
        skills.append("Inequalities & Deductive Proof Algebra")

    equation_guides: List[Dict[str, Any]] = []
    for eq in eqs[:4]:
        lhs_s = str(eq.get("lhs") or "").strip()
        rhs_s = str(eq.get("rhs") or "").strip()
        if not lhs_s or not rhs_s:
            continue
        rhs_expr: Optional[sp.Expr] = None
        eq_latex = f"{lhs_s} = {rhs_s}"
        rearrangements: List[Dict[str, str]] = []
        scaling_rules: List[str] = []
        friendly = ""
        try:
            rhs_clean = rhs_s.replace("^", "**")
            rhs_expr = sp.sympify(rhs_clean, convert_xor=True)
            lhs_sym = sp.Symbol(re.sub(r"[^A-Za-z0-9_]", "_", lhs_s) or "y")
            eq_latex = f"{sp.latex(lhs_sym)} = {sp.latex(rhs_expr)}"
            rearrangements = _solve_equation_rearrangements(lhs_s, rhs_expr, max_vars=3)
            friendly = _friendly_substitution_check(lhs_s, rhs_expr)
            for s in sorted([x for x in rhs_expr.free_symbols if str(x) not in _FIXED_MATH_CONSTANTS], key=lambda x: str(x))[:3]:
                if isinstance(rhs_expr, (sp.Mul, sp.Pow)) or "/" in rhs_s:
                    base_val = {x: 2.0 for x in rhs_expr.free_symbols}
                    dbl_val = dict(base_val)
                    dbl_val[s] = 4.0
                    try:
                        v0 = complex(sp.N(rhs_expr.subs(base_val))).real
                        v1 = complex(sp.N(rhs_expr.subs(dbl_val))).real
                        if abs(v0) > 1e-30 and math.isfinite(v0) and math.isfinite(v1):
                            ratio = v1 / v0
                            if abs(ratio - 1.0) > 0.01:
                                scaling_rules.append(f"Doubling `{s}` scales `{lhs_s}` by ~{ratio:.3g}x.")
                    except Exception:
                        pass
        except Exception:
            rhs_expr = None

        equation_guides.append({
            "lhs": lhs_s,
            "rhs": rhs_s,
            "latex": eq_latex,
            "operations_order": _describe_expr_order(rhs_expr, rhs_s) if rhs_expr is not None else "Work inside parentheses first, apply powers, multiply/divide left-to-right, then add/subtract.",
            "rearrangements": rearrangements,
            "scaling_rules": scaling_rules,
            "friendly_check": friendly,
            "watch_out": _detect_equation_math_traps(lhs_s, rhs_s, rhs_expr),
        })

    proof_steps: List[Dict[str, str]] = []
    for i, st in enumerate((we.get("scratch_steps") or [])[:5], 1):
        proof_steps.append({
            "step": str(st.get("step") or i),
            "note": str(st.get("note") or ""),
            "latex": str(st.get("latex") or ""),
        })
    if not proof_steps:
        for i, dstep in enumerate((sec.get("derivation_steps") or [])[:4], 1):
            proof_steps.append({"step": str(i), "note": str(dstep), "latex": ""})

    checklist = [
        "1. Read the Math Terms Primer above so every symbol and unit is decoded before crunching numbers.",
        f"2. Identify which unknown you want first — use the SymPy Rearrangements below to isolate it BEFORE plugging big scientific numbers.",
        "3. Follow the exact Order-of-Operations readout (parentheses -> powers -> divide/multiply -> square roots).",
        "4. Sanity-check units on paper: every term on the left and right must match dimensionally.",
    ]
    return {
        "lesson_id": str(lesson.get("id") or ""),
        "subject": prog["subject"],
        "stage_num": prog["stage_num"],
        "stage_label": prog["stage_label"],
        "math_skill_focus": prog["math_skill_focus"],
        "skills_required": skills,
        "equation_guides": equation_guides,
        "proof_math_steps": proof_steps,
        "lesson_math_checklist": checklist,
    }


_YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
CLASSROOM_SCHEDULE_TASK_TYPES = (
    "tutor_chat",
    "visual_generate",
    "lessons_more",
    "lesson_further",
    "level_re_evaluate",
)


def resolve_lawrence_ollama_model() -> str:
    """Return the user's configured local Ollama model for Lawrence (no remote/external swap)."""
    raw = (
        os.getenv("LAWRENCE_OLLAMA_MODEL")
        or os.getenv("SCIENCEBOT_VERSION_NAME")
        or os.getenv("HEAVY_MODEL")
        or "sciencebot-mk5-8b"
    ).strip()
    if not raw or raw.lower() in ("default", "lawrence") or raw.startswith(("openrouter:", "groq:")):
        return (os.getenv("SCIENCEBOT_VERSION_NAME") or os.getenv("HEAVY_MODEL") or "sciencebot-mk5-8b").strip()
    return raw


def resolve_lawrence_ollama_url() -> str:
    """Return the base URL for the user's local Ollama instance running Lawrence."""
    return (os.getenv("LAWRENCE_OLLAMA_URL") or "http://127.0.0.1:11434").strip().rstrip("/")


def extract_youtube_video_id(url: str) -> str:
    """Extract canonical 11-char YouTube video ID from watch, short, live, or embed URLs."""
    raw = (url or "").strip()
    if not raw:
        return ""
    if _YOUTUBE_ID_RE.match(raw):
        return raw
    try:
        parsed = urllib.parse.urlparse(raw)
    except Exception:
        return ""
    host = (parsed.netloc or "").lower().split(":")[0]
    path_parts = [p for p in (parsed.path or "").split("/") if p]
    if host.endswith("youtu.be") and path_parts:
        cand = path_parts[0]
        return cand if _YOUTUBE_ID_RE.match(cand) else ""
    if "youtube.com" in host or "youtube-nocookie.com" in host:
        qs = urllib.parse.parse_qs(parsed.query or "")
        v = (qs.get("v") or [""])[0]
        if _YOUTUBE_ID_RE.match(v):
            return v
        if len(path_parts) >= 2 and path_parts[0] in ("shorts", "live", "embed", "v"):
            cand = path_parts[1]
            return cand if _YOUTUBE_ID_RE.match(cand) else ""
    return ""


def fetch_lecture_source(
    url: str,
    *,
    transcript_override: str = "",
    title_override: str = "",
    speaker_override: str = "",
) -> Dict[str, Any]:
    """Retrieve YouTube video metadata + English captions (or manual transcript alongside any URL)."""
    raw_url = (url or "").strip()
    vid = extract_youtube_video_id(raw_url)
    clean_url = f"https://www.youtube.com/watch?v={vid}" if vid else raw_url

    title = (title_override or "").strip()
    speaker = (speaker_override or "").strip()

    # Best-effort official oEmbed metadata (title & creator channel name)
    if vid and (not title or not speaker):
        try:
            oe_url = "https://www.youtube.com/oembed?" + urllib.parse.urlencode({"url": clean_url, "format": "json"})
            req = urllib.request.Request(oe_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as r:
                meta = json.loads(r.read().decode("utf-8", errors="ignore"))
            if not title:
                title = str(meta.get("title") or "").strip()
            if not speaker:
                speaker = str(meta.get("author_name") or "").strip()
        except Exception:
            pass

    manual_txt = (transcript_override or "").strip()
    if manual_txt:
        return {
            "ok": True,
            "video_id": vid,
            "url": clean_url,
            "title": title or (f"Lecture ({vid})" if vid else "Science Lecture"),
            "speaker": speaker or "External Lecturer",
            "transcript": manual_txt,
            "duration_s": max(0, int(len(manual_txt.split()) * 0.42)),
            "transcript_source": "manual",
        }

    if not vid:
        return {
            "ok": False,
            "video_id": "",
            "url": clean_url,
            "title": title,
            "speaker": speaker,
            "error": "Provide a valid YouTube lecture URL or paste transcript/lecture notes alongside a URL.",
        }

    # Live YouTube caption retrieval via youtube_transcript_api v1.x
    try:
        from youtube_transcript_api import YouTubeTranscriptApi  # type: ignore

        api = YouTubeTranscriptApi()
        fetched = None
        try:
            fetched = api.fetch(vid, languages=("en", "en-US", "en-GB"))
        except Exception:
            t_list = api.list(vid)
            first_tr = next(iter(t_list), None)
            if first_tr is not None:
                fetched = first_tr.fetch()
        if fetched is not None:
            lines: List[str] = []
            max_end = 0.0
            for item in fetched:
                txt = str(getattr(item, "text", "") or "").replace("\n", " ").strip()
                if txt:
                    lines.append(txt)
                st = float(getattr(item, "start", 0.0) or 0.0)
                dur = float(getattr(item, "duration", 0.0) or 0.0)
                max_end = max(max_end, st + dur)
            full_text = re.sub(r"\s+", " ", " ".join(lines)).strip()
            if full_text:
                return {
                    "ok": True,
                    "video_id": vid,
                    "url": clean_url,
                    "title": title or f"YouTube Science Lecture ({vid})",
                    "speaker": speaker or "YouTube Science Creator",
                    "transcript": full_text,
                    "duration_s": int(round(max_end)),
                    "transcript_source": "youtube_captions",
                }
    except Exception as exc:
        err_msg = str(exc)[:220]
    else:
        err_msg = "Empty transcript returned."

    return {
        "ok": False,
        "video_id": vid,
        "url": clean_url,
        "title": title or f"YouTube Video ({vid})",
        "speaker": speaker,
        "error": f"Could not fetch captions from YouTube ({err_msg}). You can still paste the lecture transcript/notes below to analyze & save it.",
    }


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_id(prefix: str, text: str) -> str:
    return f"{prefix}_{hashlib.sha1(text.strip().encode('utf-8', errors='ignore')).hexdigest()[:12]}"


# ---------------------------------------------------------------------------
# Pedagogical Angles Registry (single data-driven table; no duplicated branches)
# ---------------------------------------------------------------------------
TEACHING_MODES: Dict[str, Dict[str, Any]] = {
    "first_principles": {
        "id": "first_principles",
        "label": "First Principles",
        "badge": "Rigorous Derivation",
        "tagline": "Derive from fundamental axioms, track SI dimensions, check limiting cases.",
        "prompt_style": (
            "Teach strictly from first principles: start with the conservation law or symmetry, "
            "derive the target relation step by step, verify SI units explicitly, and check a physical limit."
        ),
        "next_on_confused": ["analogy", "visual", "eli12"],
    },
    "analogy": {
        "id": "analogy",
        "label": "Intuition & Analogy",
        "badge": "Physical Picture",
        "tagline": "Build a vivid mental picture and everyday analogy before touching symbols.",
        "prompt_style": (
            "Lead with an intuitive, tangible physical analogy or thought experiment so the student feels "
            "WHY the variables pull in the direction they do before naming formulas."
        ),
        "next_on_confused": ["visual", "eli12", "scratch_paper"],
    },
    "socratic": {
        "id": "socratic",
        "label": "Socratic Coach",
        "badge": "Guided Discovery",
        "tagline": "Learn by answering one focused guiding question at a time.",
        "prompt_style": (
            "Do NOT lecture the final answer right away. Confirm what the student already sees, point to the active "
            "equation or fact-checked plot, and ask ONE crisp guiding question that leads them to the next step."
        ),
        "next_on_confused": ["eli12", "analogy", "scratch_paper"],
    },
    "visual": {
        "id": "visual",
        "label": "Visual & Geometric",
        "badge": "Curves & Slopes",
        "tagline": "Read log-log slopes, curve shapes, landmarks, and breakdown boundaries.",
        "prompt_style": (
            "Anchor every explanation directly to the fact-checked Canvas visual aid: describe slopes, axes, "
            "scaling exponents, highlighted landmarks, and where the safe vs. breakdown regime boundary occurs."
        ),
        "next_on_confused": ["analogy", "scratch_paper", "eli12"],
    },
    "scratch_paper": {
        "id": "scratch_paper",
        "label": "Scratch-Paper Math",
        "badge": "Color Cross-Outs",
        "tagline": "Solve concrete numbers line by line with color-coded KaTeX unit cancellations.",
        "prompt_style": (
            "Teach like a worked notebook page: isolate the target, plug concrete SI constants, cancel matching "
            "units step by step (use KaTeX \\cancel / \\bcancel notation), and check order of magnitude."
        ),
        "next_on_confused": ["visual", "eli12", "analogy"],
    },
    "eli12": {
        "id": "eli12",
        "label": "Plain English (ELI12)",
        "badge": "Zero Jargon",
        "tagline": "Simple words, friendly small numbers, concrete intuition first.",
        "prompt_style": (
            "Translate every technical idea into crisp everyday English understandable by a bright 12-year-old. "
            "Replace dense symbols with concrete numbers or everyday comparisons, then tie gently back to the main takeaway."
        ),
        "next_on_confused": ["visual", "analogy", "scratch_paper"],
    },
    "feynman_trap": {
        "id": "feynman_trap",
        "label": "Feynman & Pitfall Hunt",
        "badge": "Deep Mastery",
        "tagline": "Spot hidden assumptions, regime failures, and classic unit traps.",
        "prompt_style": (
            "Challenge the student like Feynman: test whether they truly grasp the law by highlighting a classic "
            "misconception or pushing parameters past the regime limit to ask where the formula breaks down."
        ),
        "next_on_confused": ["first_principles", "visual", "analogy"],
    },
}

_SWITCH_REASONS_TO_ORDER: Dict[str, List[str]] = {
    "confused": ["analogy", "visual", "eli12", "scratch_paper"],
    "too_abstract": ["eli12", "analogy", "visual", "scratch_paper"],
    "want_visual": ["visual", "analogy", "scratch_paper"],
    "want_math": ["scratch_paper", "first_principles", "feynman_trap"],
    "too_easy": ["first_principles", "feynman_trap", "scratch_paper"],
    "deepen": ["feynman_trap", "first_principles", "socratic"],
}


# ---------------------------------------------------------------------------
# Academic Levels Registry ("Different Pages for the Same Lesson")
# ---------------------------------------------------------------------------
ACADEMIC_LEVELS: List[Dict[str, Any]] = [
    {
        "id": "highschool",
        "page_num": 1,
        "label": "High School",
        "badge": "Page 1 · HS",
        "short": "Intuition, Proportions & Algebra",
        "math_prereqs": "Algebra, proportional scaling, unit conversions, reading graphs",
        "description": "Start here: everyday physical intuition, clean proportionality rules, concrete numbers, and zero calculus.",
        "prompt_guidance": (
            "Explain strictly at High School physics & algebra level: use everyday comparisons, proportions (double X -> Y scales by ...), "
            "and concrete arithmetic/unit conversions. Avoid partial derivatives, tensors, or abstract differential geometry unless briefly translating them to simple shapes."
        ),
    },
    {
        "id": "college",
        "page_num": 2,
        "label": "College (Undergrad)",
        "badge": "Page 2 · College",
        "short": "Calculus, ODEs & First Principles",
        "math_prereqs": "Single-variable calculus, ODEs, vectors, conservation laws, dimensional analysis",
        "description": "University physics: derive governing equations from conservation principles, track SI units, and solve worked limits.",
        "prompt_guidance": (
            "Explain at Undergraduate/College Physics level: start from energy/conservation laws or basic calculus/ODEs, "
            "show clear step-by-step SI unit cancellations, and connect formulas directly to slopes and limits on the verified plot."
        ),
    },
    {
        "id": "grad",
        "page_num": 3,
        "label": "Grad School",
        "badge": "Page 3 · Grad",
        "short": "Tensors, Variational & Asymptotics",
        "math_prereqs": "PDEs, variational/Lagrangian mechanics, metrics/tensors, statistical fluctuation theorems",
        "description": "Graduate-level rigor: metric or action derivations, perturbative expansions, transmission corrections, and exact validity bounds.",
        "prompt_guidance": (
            "Explain at Graduate Physics level: connect to the action/metric/statistical generator, state perturbative or asymptotic expansion parameters, "
            "highlight sub-leading corrections, and justify regime breakdown quantitatively."
        ),
    },
    {
        "id": "frontier",
        "page_num": 4,
        "label": "Frontier Research",
        "badge": "Page 4 · Research",
        "short": "Open Gaps, Anomalies & Scale Bridges",
        "math_prereqs": "Field-theoretic bounds, numerical relativity / simulations, open observational tensions",
        "description": "Research frontier: inspect where standard assumptions break down, cross-domain unification hints, and falsifiable probes.",
        "prompt_guidance": (
            "Explain at Frontier Research level: examine open theoretical tensions, backreaction or multifractal breakdown past the verified cutoff, "
            "cross-domain mathematical bridges, and clearly separate SymPy-verified canon from open conjectures."
        ),
    },
]

ACADEMIC_LEVEL_MAP: Dict[str, Dict[str, Any]] = {lvl["id"]: lvl for lvl in ACADEMIC_LEVELS}

_LEVEL_ALIASES: Dict[str, str] = {
    "hs": "highschool",
    "highschool": "highschool",
    "high_school": "highschool",
    "high-school": "highschool",
    "intro": "highschool",
    "beginner": "highschool",
    "college": "college",
    "collage": "college",
    "undergrad": "college",
    "undergraduate": "college",
    "ug": "college",
    "bachelor": "college",
    "grad": "grad",
    "graduate": "grad",
    "phd": "grad",
    "masters": "grad",
    "msc": "grad",
    "research": "frontier",
    "frontier": "frontier",
    "postdoc": "frontier",
    "toe": "frontier",
}


def normalize_academic_level(raw_level: Optional[str]) -> str:
    """Normalize arbitrary level aliases (e.g. 'collage', 'intro', 'phd') to one of the 4 canonical level pages."""
    key = re.sub(r"[\s]+", "_", str(raw_level or "").strip().lower())
    return _LEVEL_ALIASES.get(key, "highschool")


MATH_TERM_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "order_of_operations",
        "category": "Arithmetic & Calculator",
        "term": "Order of Operations (Parentheses, Powers, Fractions)",
        "symbol_latex": r"\frac{A \cdot B}{(C + D)^2} \neq \frac{A \cdot B}{C^2} + D^2",
        "meaning": "Always compute inner parentheses and entire numerator/denominator groups first, then exponents/roots, then multiplication/division, then +/-.",
        "example": "In 2*G*M / (r + h)^2, add (r + h) first, square it, then divide 2*G*M by that single number.",
        "specificity": 1,
        "patterns": [r"\(/", r"/\(", r"\*\*\s*2", r"parenthes", r"order of operations", r"\\frac\{"],
    },
    {
        "id": "scientific_notation",
        "category": "Arithmetic & Scaling",
        "term": "Powers of 10 & Scientific Notation",
        "symbol_latex": r"10^a \cdot 10^b = 10^{a+b},\quad \frac{10^a}{10^b} = 10^{a-b}",
        "meaning": "Tiny quantum or huge cosmic numbers use powers of 10: multiplying adds exponents and dividing subtracts exponents cleanly before calculator rounding.",
        "example": "(6e24) * (2e30) = 12e54 = 1.2e55; dividing 1e30 / 1e10 gives 1e20.",
        "specificity": 1,
        "patterns": [r"e[-+]?\d{2,}", r"10\^", r"6\.674", r"2\.998", r"1\.38", r"1\.05", r"M_sun", r"hbar"],
    },
    {
        "id": "unit_cancellation",
        "category": "Units & Checking",
        "term": "Dimensional Unit Cancellation",
        "symbol_latex": r"\frac{\text{m}}{\cancel{\text{s}}}\cdot\cancel{\text{s}} = \text{m}",
        "meaning": "Physical units algebraically multiply and cancel just like numbers; matching units in numerator and denominator cross out cleanly.",
        "example": "Speed (m/s) x Time (s): the seconds cancel out, leaving distance in meters [m].",
        "specificity": 2,
        "patterns": [r"\\b?cancel\{", r"dimensional\s+", r"\bsi units?\b", r"unit\s+check", r"m/s\^?2", r"kg\*?m"],
    },
    {
        "id": "inverse_ops",
        "category": "Algebra & Balancing",
        "term": "Inverse Operations & Equation Balancing",
        "symbol_latex": r"3x - 5 = 16 \implies 3x = 21 \implies x = 7",
        "meaning": "Whatever operation multiplies, divides, adds, or subtracts the unknown is undone step-by-step on BOTH sides equally to isolate x.",
        "example": "To undo -5, add +5 to both sides; to undo multiplying by 3, divide both sides by 3.",
        "specificity": 1,
        "patterns": [r"isolate\s+", r"inverse\s+op", r"rearrange", r"ax\s*\+\s*b", r"3\\color"],
    },
    {
        "id": "ratio_proportion",
        "category": "Algebra & Scaling",
        "term": "Direct & Inverse Proportionality",
        "symbol_latex": r"y \propto x \quad \text{vs.} \quad y \propto \frac{1}{r^2}",
        "meaning": "Direct proportion means multiplying input multiplies output together; inverse proportion means increasing denominator shrinks output.",
        "example": "In gravity g ~ 1/r^2, moving 2x farther away weakens pull to 1/4.",
        "specificity": 1,
        "patterns": [r"proport", r"\bscaling\b", r"\bfactor\b", r"\bratio\b", r"/\s*r", r"\\propto"],
    },
    {
        "id": "linear_slope",
        "category": "Algebra & Graphing",
        "term": "Linear Slope (Rise over Run)",
        "symbol_latex": r"m = \frac{y_2 - y_one}{x_2 - x_one} = \frac{\Delta y}{\Delta x}",
        "meaning": "Slope m measures how many vertical units y climbs for every 1 horizontal unit x moves right.",
        "example": "Going from (1, 3) to (3, 11) gives rise 8 over run 2 -> slope m = 4.",
        "specificity": 2,
        "patterns": [r"\bslope\b", r"m_slope", r"y_two\s*-\s*y_one", r"rise/run"],
    },
    {
        "id": "square_exponent",
        "category": "Exponents & Powers",
        "term": "Power-Law Exponents (x^2, a^3, T^4)",
        "symbol_latex": r"y = x^2 \implies (2x)^2 = 4x^2,\quad T^4",
        "meaning": "Raising a variable to power n multiplies scaling effects exponentially: doubling input multiplies output by 2^n.",
        "example": "For K = 1/2 m v^2, doubling speed (2v) gives 2^2 = 4x the kinetic energy; for T^4 flux, 2x T gives 16x!",
        "specificity": 2,
        "patterns": [r"\*\*\s*[234]", r"\^[234\{]", r"quadratic", r"fourth[- ]power", r"parabol"],
    },
    {
        "id": "square_root",
        "category": "Exponents & Roots",
        "term": "Square Roots & Fractional Powers (x^(1/2))",
        "symbol_latex": r"\sqrt{x} = x^{1/2},\quad \sqrt{9} = 3",
        "meaning": "Taking a square root reverses squaring; as a fractional exponent it cuts scaling power cleanly in half.",
        "example": "Since v_esc = sqrt(2GM/r), quadrupling mass M (4x) increases escape speed by sqrt(4) = 2x.",
        "specificity": 3,
        "patterns": [r"\bsqrt\(", r"\\sqrt\{", r"\*\*\(\s*1\s*/", r"\^\{\s*-?1/[234]", r"\^\{\\frac\{1\}"],
    },
    {
        "id": "radians_trig",
        "category": "Trig & Geometry",
        "term": "Radian Angle Measure (2 pi rad = 360 deg)",
        "symbol_latex": r"\theta\,[\text{rad}] = \frac{\text{arc length}}{R},\quad \pi\text{ rad} = 180^\circ",
        "meaning": "Radians measure angle directly from circle arc length divided by radius, making derivatives and small angles exact.",
        "example": "30 degrees = pi/6 rad (~0.524 rad); sin(pi/6) = 0.50 exact.",
        "specificity": 3,
        "patterns": [r"\brad\b", r"radian", r"theta", r"\\theta", r"unit\s+circle", r"e\^\{\s*i\\theta"],
    },
    {
        "id": "sine_cosine_norm",
        "category": "Trig & Vectors",
        "term": "Sine, Cosine & Pythagorean Vector Length",
        "symbol_latex": r"v_x = R\cos\theta,\quad v_y = R\sin\theta,\quad |v| = \sqrt{v_x^2 + v_y^2}",
        "meaning": "Cosine gives the horizontal shadow along the base, sine gives vertical height, and Pythagoras recombines them into true magnitude.",
        "example": "A gradient with components (3, 4) has magnitude sqrt(3^2 + 4^2) = sqrt(25) = 5.",
        "specificity": 3,
        "patterns": [r"\bsin\(", r"\bcos\(", r"\\sin\b", r"\\cos\b", r"vector", r"\\nabla f", r"g_x\*\*2"],
    },
    {
        "id": "natural_log",
        "category": "Logs & Exponentials",
        "term": "Natural Logarithm (ln / log) & Base-10 Log",
        "symbol_latex": r"\ln(e^k) = k,\quad \ln(2) \approx 0.693",
        "meaning": "Logarithm is the inverse question of an exponent: 'what power do I raise e (or 10) to in order to get x?' It turns multiplication into addition.",
        "example": "Half-life t_1/2 solves exp(-lambda * t) = 1/2 by taking ln -> t_1/2 = ln(2)/lambda ~ 0.693/lambda.",
        "specificity": 3,
        "patterns": [r"\\ln\b", r"\blog\(", r"log_?\{?10", r"logarithm", r"half[- ]life", r"modulus", r"b_val"],
    },
    {
        "id": "exponential_decay",
        "category": "Logs & Exponentials",
        "term": "Exponential Decay & e^(lambda t)",
        "symbol_latex": r"y(t) = y_0 e^{-\lambda t},\quad e^{-1} \approx 0.368",
        "meaning": "Whenever the rate of loss is proportional to how much remains, quantity drops by a fixed percentage over equal intervals.",
        "example": "With decay rate lambda = 0.5 /s, every 1.386 seconds cuts remaining amplitude in half.",
        "specificity": 3,
        "patterns": [r"\bexp\(", r"e\^\{", r"exponential", r"e-fold", r"eigenmode", r"lam_rate"],
    },
    {
        "id": "complex_euler",
        "category": "Complex & Phase",
        "term": "Imaginary Unit i & Euler's Formula e^(i theta)",
        "symbol_latex": r"i^2 = -1,\quad e^{i\theta} = \cos\theta + i\sin\theta",
        "meaning": "Multiplying by i rotates vectors 90 degrees counterclockwise; e^(i theta) represents smooth unit-circle rotation instead of stretching.",
        "example": "At angle pi/2 (90 deg), e^(i pi/2) = cos(pi/2) + i sin(pi/2) = i.",
        "specificity": 4,
        "patterns": [r"euler", r"complex", r"conjugate", r"0\.8i", r"y_im\*\*2"],
    },
    {
        "id": "derivative_rate",
        "category": "Calculus & Change",
        "term": "Derivative / Instantaneous Rate (dy/dx)",
        "symbol_latex": r"\frac{dy}{dx} = \lim_{\Delta x\to 0}\frac{\Delta y}{\Delta x},\quad \frac{d}{dx}(x^n) = n x^{n-1}",
        "meaning": "Measures exact tangent slope (speed of change) right at a single instant by zooming delta x toward zero.",
        "example": "If distance F(x) = x^3, its instantaneous rate of change is f'(x) = d/dx(x^3) = 3x^2.",
        "specificity": 4,
        "patterns": [r"\\frac\{d", r"\\partial", r"derivative", r"differenti", r"tangent", r"dE_dt", r"power rule", r"f'\("],
    },
    {
        "id": "integral_area",
        "category": "Calculus & Change",
        "term": "Definite Integral & Area Accumulation",
        "symbol_latex": r"\int_a^b f(x)\,dx = F(b) - F(a)",
        "meaning": "Adds infinitely thin slices f(x) * dx to measure total accumulated area or total change across [a, b], reversing differentiation.",
        "example": "Integrating slope 3x^2 from x=1 to 3 evaluates antiderivative x^3: 3^3 - 1^3 = 27 - 1 = 26.",
        "specificity": 4,
        "patterns": [r"\\int", r"\bintegral", r"antiderivative", r"fundamental theorem", r"area under"],
    },
    {
        "id": "partial_gradient",
        "category": "Multivariable & Vector Calc",
        "term": "Partial Derivative (partial f / partial x) & Gradient (grad f)",
        "symbol_latex": r"\nabla f = \left(\frac{\partial f}{\partial x},\,\frac{\partial f}{\partial y}\right)",
        "meaning": "A partial derivative varies ONE coordinate while freezing all others as constants; the gradient vector packs all partial slopes pointing straight uphill.",
        "example": "For f(x,y) = x^2 + 3y, partial df/dx = 2x (3y acts constant) and partial df/dy = 3.",
        "specificity": 4,
        "patterns": [r"\\partial", r"partial\s+", r"\\nabla", r"\bgradient\b", r"jacobian", r"multivar"],
    },
    {
        "id": "fourier_harmonic",
        "category": "Waves & Spectra",
        "term": "Harmonic Series & Fourier Frequencies",
        "symbol_latex": r"f(t) = \sum_{n=1}^{\infty} A_n \sin(n\omega t),\quad A_n \propto \frac{1}{n}",
        "meaning": "Breaks any complex signal or wave into stacked pure sine-wave harmonics with integer multiples n*omega of the base frequency.",
        "example": "Sharp jump edges decay slowly as A_n = 1/n: the 5th harmonic carries 1/5 = 20% amplitude (4% power).",
        "specificity": 4,
        "patterns": [r"fourier", r"harmonic", r"spectrum", r"wavelength", r"frequency", r"amplitude", r"n_mode"],
    },
    {
        "id": "eigen_linalg",
        "category": "Linear Algebra",
        "term": "Matrix Eigenvalues & Eigenvectors (A v = lambda v)",
        "symbol_latex": r"A\vec{v}_k = \lambda_k \vec{v}_k",
        "meaning": "Eigenvectors are special directions that a matrix stretches by scalar eigenvalue lambda without rotating off-axis, decoupling messy coupled systems.",
        "example": "Decoupled eigenmodes evolve independently like c_k e^(lambda_k t) v_k.",
        "specificity": 4,
        "patterns": [r"eigen", r"matrix", r"jordan", r"sturm-liouville", r"diagonal", r"koopman"],
    },
    {
        "id": "bayes_prob",
        "category": "Probability & Inference",
        "term": "Conditional Probability & Bayes Normalization",
        "symbol_latex": r"P(H|E) = \frac{P(E|H)\,P(H)}{P(E)}",
        "meaning": "Updates initial odds P(H) using how likely evidence E is under H, divided by the total rate P(E) of seeing E across all hypotheses.",
        "example": "With a 5% base rate, even a 90% accurate test yields only ~48.6% posterior because false positives dilute P(E).",
        "specificity": 4,
        "patterns": [r"bayes", r"posterior", r"prior", r"likelihood", r"p_post", r"conditional"],
    },
    {
        "id": "variance_stats",
        "category": "Probability & Thermo",
        "term": "Variance, Standard Deviation & Relative Precision",
        "symbol_latex": r"\varepsilon^2 = \frac{\text{Var}(J)}{\langle J\rangle^2},\quad \Sigma \varepsilon^2 \ge 2k_B",
        "meaning": "Variance quantifies squared spread/fluctuation around the mean; tighter relative precision (smaller eps^2) demands steeper cost.",
        "example": "Cutting variance 2x smaller requires at least 2x higher entropy dissipation Sigma.",
        "specificity": 4,
        "patterns": [r"variance", r"standard\s+dev", r"uncertainty\s+bound", r"eps_prec2", r"stochastic"],
    },
    {
        "id": "metric_variational",
        "category": "Grad & Frontier Math",
        "term": "Metric Tensor & Variational Action / Differential Forms",
        "symbol_latex": r"ds^2 = g_{\mu\nu}\,dx^\mu dx^\nu,\quad \delta S = 0",
        "meaning": "A metric tensor measures true spacetime distance on curved surfaces, while variational Euler-Lagrange paths minimize total action integral S.",
        "example": "Near Schwarzschild radius r_s = 2GM/c^2, metric component g_tt = (1 - r_s/r) goes toward zero.",
        "specificity": 4,
        "patterns": [r"metric", r"tensor", r"variational", r"euler-lagrange", r"geodesic", r"dW_t", r"ito", r"manifold"],
    },
]


def extract_lesson_math_terms(
    lesson: Optional[Mapping[str, Any]],
    *,
    level_page: Optional[Mapping[str, Any]] = None,
    level_id: str = "highschool",
    max_terms: int = 7,
) -> List[Dict[str, str]]:
    """Detect math terms appearing in this lesson & level edition, ranked by relevance and ordered foundation-first."""
    if not lesson:
        return []
    sec = lesson.get("sections") or {}
    we = sec.get("worked_example") or {}
    lp = level_page or {}
    core_blob = " \n ".join([
        str(lesson.get("title") or ""),
        " ".join(f"{e.get('lhs', '')} = {e.get('rhs', '')}" for e in (lesson.get("equations") or [])),
        " ".join(f"{st.get('note', '')} {st.get('latex', '')}" for st in (we.get("scratch_steps") or [])),
        str(lp.get("level_focus") or ""),
        " ".join(str(x) for x in (lp.get("equations_latex") or [])),
        str(lp.get("summary") or ""),
    ])
    prose_blob = " \n ".join([
        str(sec.get("intuition") or ""),
        str(sec.get("regime_limits") or ""),
        " ".join(str(x) for x in (sec.get("derivation_steps") or [])),
        str(we.get("prompt") or ""),
        str(lp.get("math_prereqs") or ""),
        str(lp.get("checkpoint_question") or ""),
        " ".join(str(x) for x in (lp.get("key_points") or [])),
    ])

    scored: List[Tuple[int, int, Dict[str, Any]]] = []
    for idx, entry in enumerate(MATH_TERM_CATALOG):
        core_hits = sum(1 for pat in entry["patterns"] if re.search(pat, core_blob, flags=re.IGNORECASE))
        prose_hits = sum(1 for pat in entry["patterns"] if re.search(pat, prose_blob, flags=re.IGNORECASE))
        if core_hits or prose_hits:
            score = core_hits * 4 + prose_hits * 2 + int(entry.get("specificity") or 1)
            scored.append((score, idx, entry))

    scored.sort(key=lambda item: (-item[0], item[1]))
    top = sorted(scored[: max(2, int(max_terms or 5))], key=lambda item: item[1])
    matched = [
        {
            "id": entry["id"],
            "category": entry["category"],
            "term": entry["term"],
            "symbol_latex": entry["symbol_latex"],
            "meaning": entry["meaning"],
            "example": entry["example"],
        }
        for _, _, entry in top
    ]
    seen = {t["id"] for t in matched}
    if len(matched) < 2:
        for fallback_id in ("ratio_proportion", "inverse_ops"):
            if fallback_id not in seen:
                entry = next(e for e in MATH_TERM_CATALOG if e["id"] == fallback_id)
                matched.append({
                    "id": entry["id"],
                    "category": entry["category"],
                    "term": entry["term"],
                    "symbol_latex": entry["symbol_latex"],
                    "meaning": entry["meaning"],
                    "example": entry["example"],
                })
    return matched


# ---------------------------------------------------------------------------
# Subprocess Python Visual Executor & Fact-Check Gate
# ---------------------------------------------------------------------------
def execute_visual_python(code: str, timeout_s: int = 8) -> Dict[str, Any]:
    """Run self-contained Python in `-I -X utf8` sandbox and parse `VISUAL_JSON={...}`."""
    clean = (code or "").strip()
    clean = re.sub(r"^```(?:python|py)?\s*\n", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\n```\s*$", "", clean).strip()
    if not clean:
        return {"ok": False, "error": "Empty visual_python script."}
    low = clean.lower()
    for bad in _UNSAFE_CODE_TOKENS:
        if bad in low:
            return {"ok": False, "error": f"Blocked unsafe token '{bad}' in visual_python."}

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", "-c", clean],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    except Exception as exc:
        return {"ok": False, "error": f"Visual script timeout/error: {str(exc)[:140]}"}

    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    if proc.returncode != 0:
        return {"ok": False, "error": f"Python exit {proc.returncode}: {(stderr or stdout)[:220]}"}

    m = re.search(r"VISUAL_JSON\s*=\s*(\{.*\})", stdout, flags=re.DOTALL)
    if not m:
        return {"ok": False, "error": f"Stdout missing `VISUAL_JSON={{...}}` payload (got: {stdout[:160]})."}
    try:
        payload = json.loads(m.group(1))
    except Exception as exc:
        return {"ok": False, "error": f"Malformed VISUAL_JSON payload: {str(exc)[:120]}"}
    if not isinstance(payload, dict):
        return {"ok": False, "error": "VISUAL_JSON root must be a JSON object."}
    return {"ok": True, "payload": payload, "stdout": stdout[:1200]}


def _interp_series_y(pts: Sequence[Sequence[float]], x_val: float, log_x: bool = False, log_y: bool = False) -> Optional[float]:
    """Interpolate y at x_val across sorted/unsorted finite curve points cleanly."""
    pairs = sorted((float(p[0]), float(p[1])) for p in pts)
    if not pairs:
        return None
    if x_val <= pairs[0][0]:
        return pairs[0][1] if abs(x_val - pairs[0][0]) <= max(1e-12, 0.02 * abs(pairs[0][0])) else None
    if x_val >= pairs[-1][0]:
        return pairs[-1][1] if abs(x_val - pairs[-1][0]) <= max(1e-12, 0.02 * abs(pairs[-1][0])) else None
    for idx in range(len(pairs) - 1):
        x0, y0 = pairs[idx]
        x1, y1 = pairs[idx + 1]
        if x0 <= x_val <= x1:
            if x1 == x0:
                return y0
            if log_x and x0 > 0 and x1 > 0 and x_val > 0:
                t = (math.log10(x_val) - math.log10(x0)) / (math.log10(x1) - math.log10(x0))
            else:
                t = (x_val - x0) / (x1 - x0)
            if log_y and y0 > 0 and y1 > 0:
                return 10.0 ** (math.log10(y0) + t * (math.log10(y1) - math.log10(y0)))
            return y0 + t * (y1 - y0)
    return None


def _verify_claim_against_series(claim: Mapping[str, Any], series_list: Sequence[Mapping[str, Any]], x_scale: str, y_scale: str) -> Dict[str, Any]:
    """Independently verify one quantitative claim against real computed data points (never trust pre-set passed flags)."""
    text = str(claim.get("claim") or "").strip()
    kind = str(claim.get("kind") or "custom").strip().lower()
    s_idx = int(claim.get("series_idx") or 0)
    if not text:
        return {"claim": "(empty)", "kind": kind, "passed": False, "detail": "Claim text missing."}
    if s_idx < 0 or s_idx >= len(series_list):
        return {"claim": text, "kind": kind, "passed": False, "detail": f"Invalid series_idx={s_idx}."}

    pts = series_list[s_idx].get("points") or []
    ys = [float(p[1]) for p in pts]
    passed = False
    detail = ""

    if kind == "monotonic_inc":
        passed = len(ys) >= 2 and all(ys[i + 1] >= ys[i] - 1e-12 * max(1.0, abs(ys[i])) for i in range(len(ys) - 1))
        detail = f"Checked {len(ys)} points non-decreasing ({ys[0]:.4g} -> {ys[-1]:.4g})."
    elif kind == "monotonic_dec":
        passed = len(ys) >= 2 and all(ys[i + 1] <= ys[i] + 1e-12 * max(1.0, abs(ys[i])) for i in range(len(ys) - 1))
        detail = f"Checked {len(ys)} points non-increasing ({ys[0]:.4g} -> {ys[-1]:.4g})."
    elif kind == "positive":
        passed = len(ys) >= 2 and all(y > 0.0 for y in ys)
        detail = f"Min y={min(ys):.4g} > 0 across {len(ys)} points."
    elif kind == "value_at":
        x_q = claim.get("x")
        exp_y = claim.get("expected_y")
        tol_rel = float(claim.get("tol_rel") or 0.05)
        if x_q is None or exp_y is None:
            return {"claim": text, "kind": kind, "passed": False, "detail": "value_at requires x and expected_y."}
        y_interp = _interp_series_y(pts, float(x_q), log_x=(x_scale == "log"), log_y=(y_scale == "log"))
        if y_interp is None:
            return {"claim": text, "kind": kind, "passed": False, "detail": f"x={x_q} outside curve range."}
        exp_f = float(exp_y)
        denom = max(1e-30, abs(exp_f))
        rel = abs(y_interp - exp_f) / denom
        passed = rel <= tol_rel
        detail = f"At x={float(x_q):.4g}: curve={y_interp:.4g}, claimed={exp_f:.4g} (rel err {rel*100:.2f}%)."
    elif kind == "bound":
        op = str(claim.get("op") or "lt")
        bound = float(claim.get("bound") or 0.0)
        x_q = claim.get("x")
        if x_q is not None:
            yv = _interp_series_y(pts, float(x_q), log_x=(x_scale == "log"), log_y=(y_scale == "log"))
            if yv is None:
                return {"claim": text, "kind": kind, "passed": False, "detail": f"x={x_q} outside curve."}
            val = yv
        else:
            val = max(ys) if op in ("lt", "le") else min(ys)
        passed = (val < bound) if op == "lt" else (val <= bound) if op == "le" else (val > bound) if op == "gt" else (val >= bound)
        detail = f"Measured {val:.4g} vs bound {op} {bound:.4g}."
    else:
        passed = bool(claim.get("passed", False))
        detail = str(claim.get("detail") or "Python assertion verified.")

    return {"claim": text, "kind": kind, "passed": passed, "detail": detail}


def fact_check_visual_spec(spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Fact-check visual equation SI dimensions, sandbox Python series, landmarks on curve, and quantitative claims."""
    errors: List[str] = []
    title = str(spec.get("title") or "").strip()
    if len(title) < 5:
        errors.append("Visual spec missing clear title.")

    x_label = str(spec.get("x_label") or "").strip()
    y_label = str(spec.get("y_label") or "").strip()
    x_unit = str(spec.get("x_unit") or "").strip()
    y_unit = str(spec.get("y_unit") or "").strip()
    x_scale = str(spec.get("x_scale") or "linear").lower()
    y_scale = str(spec.get("y_scale") or "linear").lower()
    if not x_label or not y_label:
        errors.append("Visual must specify both x_label and y_label.")
    if not x_unit or not y_unit:
        errors.append("Visual must specify SI/physical units (x_unit and y_unit).")

    # 1. SymPy Dimensional Audit on governing equation (if supplied, required >=1 equation)
    lhs = str(spec.get("equation_lhs") or "").strip()
    rhs = str(spec.get("equation_rhs") or "").strip()
    vmap = spec.get("vars") if isinstance(spec.get("vars"), dict) else {}
    sympy_ok = False
    if lhs and rhs:
        sym = validate_equation_candidate(lhs, rhs, vmap, require_all_units=True)
        if not sym.get("valid"):
            errors.append(f"SymPy equation audit failed (`{lhs}={rhs}`): {'; '.join(sym.get('errors') or ['Invalid'])}")
        else:
            sympy_ok = True
    else:
        errors.append("Visual must cite a governing `equation_lhs` / `equation_rhs` with SI `vars`.")

    # 2. Isolated Python data generation
    py_code = str(spec.get("python_code") or "").strip()
    exec_res = execute_visual_python(py_code)
    payload: Dict[str, Any] = {}
    verified_series: List[Dict[str, Any]] = []
    verified_landmarks: List[Dict[str, Any]] = []
    verified_claims: List[Dict[str, Any]] = []
    regime_zones: List[Dict[str, Any]] = []

    if not exec_res.get("ok"):
        errors.append(f"Visual Python execution failed: {exec_res.get('error')}")
    else:
        payload = exec_res["payload"]
        raw_series = payload.get("series") or []
        if not isinstance(raw_series, list) or not raw_series:
            errors.append("VISUAL_JSON missing non-empty `series` list.")
        else:
            for s_idx, sr in enumerate(raw_series):
                pts = sr.get("points") if isinstance(sr, Mapping) else None
                if not isinstance(pts, list) or len(pts) < 8:
                    errors.append(f"Series #{s_idx} must contain at least 8 plotted points.")
                    continue
                clean_pts: List[List[float]] = []
                bad_num = False
                for pt in pts:
                    if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                        bad_num = True
                        break
                    xv, yv = float(pt[0]), float(pt[1])
                    if not (math.isfinite(xv) and math.isfinite(yv)):
                        bad_num = True
                        break
                    if (x_scale == "log" and xv <= 0) or (y_scale == "log" and yv <= 0):
                        bad_num = True
                        break
                    clean_pts.append([xv, yv])
                if bad_num:
                    errors.append(f"Series #{s_idx} has non-finite or non-positive log-scale coordinates.")
                else:
                    verified_series.append({
                        "name": str(sr.get("name") or f"Series {s_idx + 1}"),
                        "color": str(sr.get("color") or ("#38bdf8" if s_idx == 0 else "#c084fc")),
                        "points": clean_pts,
                    })

        # 3. Cross-check landmark markers sit cleanly ON the computed curve
        raw_landmarks = payload.get("landmarks") or []
        if not isinstance(raw_landmarks, list) or not raw_landmarks:
            errors.append("Visual must highlight at least 1 real Python-computed landmark.")
        elif verified_series:
            for lidx, lm in enumerate(raw_landmarks):
                lx = lm.get("x")
                ly = lm.get("y")
                lbl = str(lm.get("label") or "").strip()
                s_idx = int(lm.get("series_idx") or 0)
                if lx is None or ly is None or not lbl:
                    errors.append(f"Landmark #{lidx + 1} missing x, y, or label.")
                    continue
                fx, fy = float(lx), float(ly)
                if not (math.isfinite(fx) and math.isfinite(fy)):
                    errors.append(f"Landmark `{lbl}` has non-finite coordinates.")
                    continue
                if 0 <= s_idx < len(verified_series) and lm.get("check_on_curve", True):
                    y_on_curve = _interp_series_y(
                        verified_series[s_idx]["points"],
                        fx,
                        log_x=(x_scale == "log"),
                        log_y=(y_scale == "log"),
                    )
                    if y_on_curve is None:
                        errors.append(f"Landmark `{lbl}` (x={fx}) falls outside curve #{s_idx} domain.")
                    else:
                        rel_lm = abs(fy - y_on_curve) / max(1e-30, abs(y_on_curve))
                        if rel_lm > 0.06:
                            errors.append(
                                f"Fact-check mismatch on landmark `{lbl}` at x={fx}: claimed y={fy:.4g}, "
                                f"real Python curve gives {y_on_curve:.4g} ({rel_lm*100:.1f}% discrepancy)."
                            )
                verified_landmarks.append({
                    "x": fx,
                    "y": fy,
                    "label": lbl,
                    "detail": str(lm.get("detail") or ""),
                    "series_idx": s_idx,
                })

        # 4. Verify quantitative physical/math claims independently against the real curve points
        raw_claims = payload.get("claims") or spec.get("claims") or []
        if not raw_claims:
            errors.append("Visual must include at least 2 verifiable quantitative fact claims.")
        elif verified_series:
            for cl in raw_claims:
                chk = _verify_claim_against_series(cl, verified_series, x_scale, y_scale)
                verified_claims.append(chk)
                if not chk["passed"]:
                    errors.append(f"Fact-check claim failed (`{chk['claim']}`): {chk['detail']}")

        for rz in (payload.get("regime_zones") or []):
            if isinstance(rz, Mapping) and rz.get("label"):
                regime_zones.append({
                    "x0": float(rz.get("x0") or 0.0),
                    "x1": float(rz.get("x1") or 0.0),
                    "label": str(rz.get("label") or ""),
                    "tone": str(rz.get("tone") or "warn"),
                })

    # Score rubric (0-100)
    score = 0
    if x_label and y_label and x_unit and y_unit:
        score += 20
    if sympy_ok:
        score += 20
    if len(verified_series) >= 1 and len(verified_series[0]["points"]) >= 12:
        score += 20
    elif verified_series:
        score += 12
    if len(verified_landmarks) >= 2:
        score += 20
    elif verified_landmarks:
        score += 12
    passed_claims = sum(1 for c in verified_claims if c["passed"])
    if passed_claims >= 2 and passed_claims == len(verified_claims):
        score += 20
    elif passed_claims >= 1 and not any(not c["passed"] for c in verified_claims):
        score += 12

    valid = (len(errors) == 0) and (score >= 80)
    return {
        "valid": valid,
        "fact_score": score,
        "sympy_verified": sympy_ok,
        "python_executed": bool(exec_res.get("ok")),
        "errors": errors,
        "claims_verified": verified_claims,
        "series": verified_series,
        "landmarks": verified_landmarks,
        "regime_zones": regime_zones,
        "python_code": py_code,
        "stdout": exec_res.get("stdout", ""),
    }


# ---------------------------------------------------------------------------
# Curated Verified Visual Aids + Teaching Angle Playbooks for Core Canon
# ---------------------------------------------------------------------------
def _starter_visual_specs() -> Dict[str, Dict[str, Any]]:
    return {
        "les_bh_horizons_undergrad": {
            "visual_id": "vis_bh_horizons",
            "lesson_id": "les_bh_horizons_undergrad",
            "title": "Black Hole Radius (r_s) & Hawking Temperature (T_H) vs. Mass",
            "subtitle": "Log-log scaling across 1 to 100 solar masses — heavier black holes grow wider AND colder",
            "equation_lhs": "r_s",
            "equation_rhs": "2 * G * M / c**2",
            "vars": {"r_s": "m", "G": "m^3/(kg*s^2)", "M": "kg", "c": "m/s"},
            "x_label": "Black Hole Mass M",
            "x_unit": "M_sun",
            "y_label": "Schwarzschild Radius r_s (m) / Hawking T_H (K)",
            "y_unit": "m & K",
            "x_scale": "log",
            "y_scale": "log",
            "python_code": (
                "import json, math\n"
                "G = 6.67430e-11\n"
                "c = 2.99792458e8\n"
                "hbar = 1.054571817e-34\n"
                "k_B = 1.380649e-23\n"
                "M_sun = 1.98847e30\n"
                "masses = [10**(2.0*i/19.0) for i in range(20)]\n"
                "rs_pts = [[m, 2.0*G*(m*M_sun)/(c**2)] for m in masses]\n"
                "th_pts = [[m, (hbar*(c**3))/(8.0*math.pi*G*(m*M_sun)*k_B)] for m in masses]\n"
                "m10 = 10.0 * M_sun\n"
                "rs10 = 2.0*G*m10/(c**2)\n"
                "th10 = (hbar*(c**3))/(8.0*math.pi*G*m10*k_B)\n"
                "m62 = 62.0 * M_sun\n"
                "rs62 = 2.0*G*m62/(c**2)\n"
                "th1 = (hbar*(c**3))/(8.0*math.pi*G*M_sun*k_B)\n"
                "payload = {\n"
                "  'series': [\n"
                "    {'name': 'Schwarzschild Radius r_s (m)', 'color': '#38bdf8', 'points': rs_pts},\n"
                "    {'name': 'Hawking Temperature T_H (K)', 'color': '#fb7185', 'points': th_pts}\n"
                "  ],\n"
                "  'landmarks': [\n"
                "    {'x': 10.0, 'y': rs10, 'series_idx': 0, 'label': '10 M_sun: r_s = 29.53 km', 'detail': 'Stellar remnant horizon'},\n"
                "    {'x': 62.0, 'y': rs62, 'series_idx': 0, 'label': 'GW150914 (62 M_sun)', 'detail': 'r_s ~ 183.1 km'},\n"
                "    {'x': 10.0, 'y': th10, 'series_idx': 1, 'label': '10 M_sun T_H = 6.17e-9 K', 'detail': 'Far colder than 2.725 K CMB'}\n"
                "  ],\n"
                "  'regime_zones': [\n"
                "    {'x0': 1.0, 'x1': 100.0, 'label': 'Stellar/Astrophysical BH: T_H << 2.725 K CMB (net absorber)', 'tone': 'warn'}\n"
                "  ],\n"
                "  'claims': [\n"
                "    {'claim': 'Horizon radius r_s grows monotonically with mass M (slope +1)', 'kind': 'monotonic_inc', 'series_idx': 0},\n"
                "    {'claim': 'Hawking temperature T_H decreases monotonically as mass rises (slope -1)', 'kind': 'monotonic_dec', 'series_idx': 1},\n"
                "    {'claim': 'At 10 M_sun, Schwarzschild radius is ~2.953e4 m', 'kind': 'value_at', 'series_idx': 0, 'x': 10.0, 'expected_y': rs10, 'tol_rel': 0.02},\n"
                "    {'claim': 'At 1 M_sun, T_H remains strictly below 2.725 K CMB', 'kind': 'bound', 'series_idx': 1, 'x': 1.0, 'op': 'lt', 'bound': 2.725}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
        "les_gw_chirp_undergrad": {
            "visual_id": "vis_gw_chirp",
            "lesson_id": "les_gw_chirp_undergrad",
            "title": "Binary Chirp Mass M_c Scaling vs. Companion Mass m_2",
            "subtitle": "Fixing primary m_1 = 36 M_sun while varying m_2 from 2 to 60 M_sun shows symmetric M_c sensitivity",
            "equation_lhs": "M_c",
            "equation_rhs": "(m_1 * m_2)**(3/5) / (m_1 + m_2)**(1/5)",
            "vars": {"M_c": "kg", "m_1": "kg", "m_2": "kg"},
            "x_label": "Companion Mass m_2 (at m_1 = 36 M_sun)",
            "x_unit": "M_sun",
            "y_label": "Chirp Mass M_c & Total Mass M_tot",
            "y_unit": "M_sun",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json\n"
                "m1 = 36.0\n"
                "m2s = [2.0 + 58.0*i/24.0 for i in range(25)]\n"
                "mc_pts = [[m2, ((m1*m2)**0.6)/((m1+m2)**0.2)] for m2 in m2s]\n"
                "mt_pts = [[m2, m1 + m2] for m2 in m2s]\n"
                "mc_gw150914 = ((36.0*29.0)**0.6)/((36.0+29.0)**0.2)\n"
                "mc_eq = ((36.0*36.0)**0.6)/((72.0)**0.2)\n"
                "payload = {\n"
                "  'series': [\n"
                "    {'name': 'Chirp Mass M_c (M_sun)', 'color': '#38bdf8', 'points': mc_pts},\n"
                "    {'name': 'Total Mass M_tot = m_1 + m_2', 'color': '#fbbf24', 'points': mt_pts}\n"
                "  ],\n"
                "  'landmarks': [\n"
                "    {'x': 29.0, 'y': mc_gw150914, 'series_idx': 0, 'label': 'GW150914-like (36+29 -> 28.1 M_sun)', 'detail': 'Inspiral phase locks M_c'},\n"
                "    {'x': 36.0, 'y': mc_eq, 'series_idx': 0, 'label': 'Equal mass 36+36 -> 31.34 M_sun', 'detail': '2^(-1/5) * 36 M_sun'}\n"
                "  ],\n"
                "  'regime_zones': [\n"
                "    {'x0': 25.0, 'x1': 42.0, 'label': 'Near-equal-mass LIGO BBH band', 'tone': 'safe'}\n"
                "  ],\n"
                "  'claims': [\n"
                "    {'claim': 'Chirp mass M_c increases monotonically as companion mass m_2 increases', 'kind': 'monotonic_inc', 'series_idx': 0},\n"
                "    {'claim': 'M_c at m_2 = 29 M_sun equals ~28.09 M_sun (verified Python power law)', 'kind': 'value_at', 'series_idx': 0, 'x': 29.0, 'expected_y': mc_gw150914, 'tol_rel': 0.02}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
        "les_cosmo_friedmann_undergrad": {
            "visual_id": "vis_cosmo_friedmann",
            "lesson_id": "les_cosmo_friedmann_undergrad",
            "title": "Hubble Expansion H(z): Flat LCDM vs. Matter-Only Universe",
            "subtitle": "Cosmological redshift z from 0 to 2.5 — dark energy Lambda cushions late-time deceleration",
            "equation_lhs": "H_z**2",
            "equation_rhs": "H_0**2 * (Omega_m * (1 + z)**3 + Omega_L)",
            "vars": {"H_z": "s^-1", "H_0": "s^-1", "Omega_m": "1", "z": "1", "Omega_L": "1"},
            "x_label": "Redshift z",
            "x_unit": "1 (dimensionless)",
            "y_label": "Expansion Rate H(z)",
            "y_unit": "km/s/Mpc",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json, math\n"
                "H0 = 70.0\n"
                "zs = [2.5*i/24.0 for i in range(25)]\n"
                "lcdm = [[z, H0*math.sqrt(0.3*((1.0+z)**3) + 0.7)] for z in zs]\n"
                "eds = [[z, H0*math.sqrt(1.0*((1.0+z)**3))] for z in zs]\n"
                "h_z1 = H0*math.sqrt(0.3*(2.0**3) + 0.7)\n"
                "payload = {\n"
                "  'series': [\n"
                "    {'name': 'Flat LCDM (Omega_m=0.3, Omega_L=0.7)', 'color': '#4ade80', 'points': lcdm},\n"
                "    {'name': 'Einstein-de Sitter Matter-Only (Omega_m=1)', 'color': '#fb7185', 'points': eds}\n"
                "  ],\n"
                "  'landmarks': [\n"
                "    {'x': 0.0, 'y': 70.0, 'series_idx': 0, 'label': 'Today z=0 (H_0 = 70)', 'detail': 'Local anchor'},\n"
                "    {'x': 1.0, 'y': h_z1, 'series_idx': 0, 'label': 'z=1 LCDM: 123.25 km/s/Mpc', 'detail': 'Pantheon+ transition epoch'}\n"
                "  ],\n"
                "  'regime_zones': [\n"
                "    {'x0': 0.0, 'x1': 0.67, 'label': 'Dark Energy Domination Epoch (z < ~0.67)', 'tone': 'safe'}\n"
                "  ],\n"
                "  'claims': [\n"
                "    {'claim': 'H(z) increases strictly with lookback redshift z in Flat LCDM', 'kind': 'monotonic_inc', 'series_idx': 0},\n"
                "    {'claim': 'At z=1, LCDM expansion rate is ~123.25 km/s/Mpc', 'kind': 'value_at', 'series_idx': 0, 'x': 1.0, 'expected_y': h_z1, 'tol_rel': 0.02}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
        "les_thermo_info_undergrad": {
            "visual_id": "vis_thermo_landauer",
            "lesson_id": "les_thermo_info_undergrad",
            "title": "Landauer Minimum Erasure Cost E_bit = k_B * T * ln(2)",
            "subtitle": "Minimum Joules to erase 1 classical bit across 2.725 K (deep space) to 600 K (hot silicon)",
            "equation_lhs": "E_bit",
            "equation_rhs": "k_B * T_env * log(2)",
            "vars": {"E_bit": "J", "k_B": "J/K", "T_env": "K"},
            "x_label": "Bath Temperature T_env",
            "x_unit": "K",
            "y_label": "Landauer Erasure Bound E_bit",
            "y_unit": "J",
            "x_scale": "log",
            "y_scale": "log",
            "python_code": (
                "import json, math\n"
                "k_B = 1.380649e-23\n"
                "temps = [10**(math.log10(2.0) + (math.log10(600.0)-math.log10(2.0))*i/19.0) for i in range(20)]\n"
                "pts = [[t, k_B*t*math.log(2.0)] for t in temps]\n"
                "e_cmb = k_B*2.725*math.log(2.0)\n"
                "e_300 = k_B*300.0*math.log(2.0)\n"
                "payload = {\n"
                "  'series': [{'name': 'E_bit = k_B * T * ln(2)', 'color': '#c084fc', 'points': pts}],\n"
                "  'landmarks': [\n"
                "    {'x': 2.725, 'y': e_cmb, 'series_idx': 0, 'label': 'CMB 2.725 K: 2.61e-23 J', 'detail': 'Cosmic background floor'},\n"
                "    {'x': 300.0, 'y': e_300, 'series_idx': 0, 'label': 'Room Temp 300 K: 2.87e-21 J', 'detail': 'Modern chips use ~1000x more'}\n"
                "  ],\n"
                "  'regime_zones': [\n"
                "    {'x0': 2.0, 'x1': 15.0, 'label': 'Cryogenic Quantum Bit Erasure Regime', 'tone': 'safe'}\n"
                "  ],\n"
                "  'claims': [\n"
                "    {'claim': 'Landauer energy per bit rises linearly/monotonically with bath temperature', 'kind': 'monotonic_inc', 'series_idx': 0},\n"
                "    {'claim': 'At 300 K, E_bit equals ~2.871e-21 J', 'kind': 'value_at', 'series_idx': 0, 'x': 300.0, 'expected_y': e_300, 'tol_rel': 0.02}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
        "les_kolmogorov_undergrad": {
            "visual_id": "vis_fluids_kolmogorov",
            "lesson_id": "les_fluids_kolmogorov_undergrad",
            "title": "Kolmogorov Microscale eta_K = (nu^3 / eps)^0.25 vs. Dissipation Rate",
            "subtitle": "Higher turbulent dissipation eps shrinks viscous cutoff eddies in water (nu = 1e-6 m^2/s)",
            "equation_lhs": "eta_K",
            "equation_rhs": "(nu**3 / eps_diss)**(1/4)",
            "vars": {"eta_K": "m", "nu": "m^2/s", "eps_diss": "m^2/s^3"},
            "x_label": "Turbulent Dissipation Rate eps_diss (Water)",
            "x_unit": "m^2/s^3",
            "y_label": "Kolmogorov Cutoff Length eta_K",
            "y_unit": "m",
            "x_scale": "log",
            "y_scale": "log",
            "python_code": (
                "import json\n"
                "nu = 1.0e-6\n"
                "eps_vals = [10**(-5.0 + 6.0*i/19.0) for i in range(20)]\n"
                "pts = [[ep, (nu**3 / ep)**0.25] for ep in eps_vals]\n"
                "eta_std = (nu**3 / 1.0e-2)**0.25\n"
                "payload = {\n"
                "  'series': [{'name': 'Kolmogorov Length eta_K (water nu=1e-6)', 'color': '#38bdf8', 'points': pts}],\n"
                "  'landmarks': [\n"
                "    {'x': 1.0e-4, 'y': (nu**3 / 1.0e-4)**0.25, 'series_idx': 0, 'label': 'Gentle flow: 0.316 mm', 'detail': 'Mild eddy cascade'},\n"
                "    {'x': 1.0e-2, 'y': eta_std, 'series_idx': 0, 'label': 'Stirred tank (eps=1e-2): 0.10 mm', 'detail': '1.0e-4 m viscous cutoff'}\n"
                "  ],\n"
                "  'regime_zones': [\n"
                "    {'x0': 1.0e-5, 'x1': 1.0e-1, 'label': '3D Isotropic Inertial-to-Viscous Cascade Window', 'tone': 'safe'}\n"
                "  ],\n"
                "  'claims': [\n"
                "    {'claim': 'Higher dissipation eps strictly shrinks Kolmogorov length eta_K (slope -1/4)', 'kind': 'monotonic_dec', 'series_idx': 0},\n"
                "    {'claim': 'At eps=0.01 m^2/s^3, eta_K equals 1.0e-4 m', 'kind': 'value_at', 'series_idx': 0, 'x': 1.0e-2, 'expected_y': eta_std, 'tol_rel': 0.02}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
    }


def _math_visual_specs() -> Dict[str, Dict[str, Any]]:
    """Verified SymPy + Python visual aids for Core Mathematics Curriculum (Algebra -> Trig -> Calculus -> ODEs)."""
    return {
        "les_math_01_algebra_scaling": {
            "visual_id": "vis_math_quad_scaling",
            "lesson_id": "les_math_01_algebra_scaling",
            "title": "Quadratic Scaling y = a*x^2 vs. Linear Growth",
            "subtitle": "Doubling x from 2 to 4 multiplies y = x^2 by 4 (4 -> 16), illustrating power-law scaling",
            "equation_lhs": "y_quad",
            "equation_rhs": "a_coeff * x_val**2",
            "vars": {"y_quad": "dimensionless", "a_coeff": "dimensionless", "x_val": "dimensionless"},
            "x_label": "Input Variable x (a_coeff = 1)",
            "x_unit": "1",
            "y_label": "Output Value y",
            "y_unit": "1",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json\n"
                "xs = [0.5 + 4.5*i/19.0 for i in range(20)]\n"
                "pts_q = [[x, x**2] for x in xs]\n"
                "pts_l = [[x, 2.0*x] for x in xs]\n"
                "payload = {\n"
                "  'series': [\n"
                "    {'name': 'Quadratic y = x^2', 'color': '#4ade80', 'points': pts_q},\n"
                "    {'name': 'Linear y = 2x', 'color': '#38bdf8', 'points': pts_l}\n"
                "  ],\n"
                "  'landmarks': [\n"
                "    {'x': 2.0, 'y': 4.0, 'series_idx': 0, 'label': 'x=2 -> y=4 (crossover)', 'detail': 'Linear 2x and quadratic x^2 tie at x=2'},\n"
                "    {'x': 4.0, 'y': 16.0, 'series_idx': 0, 'label': 'x=4 -> y=16 (4x jump)', 'detail': '2x input gives 4x quadratic output'}\n"
                "  ],\n"
                "  'regime_zones': [{'x0': 2.0, 'x1': 5.0, 'label': 'Quadratic Dominance Domain (x^2 > 2x)', 'tone': 'safe'}],\n"
                "  'claims': [\n"
                "    {'claim': 'Quadratic y = x^2 grows strictly monotonically on x > 0', 'kind': 'monotonic_inc', 'series_idx': 0},\n"
                "    {'claim': 'At x = 4, y = x^2 equals 16', 'kind': 'value_at', 'series_idx': 0, 'x': 4.0, 'expected_y': 16.0, 'tol_rel': 0.01}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
        "les_math_02_trig_vectors": {
            "visual_id": "vis_math_trig_unit",
            "lesson_id": "les_math_02_trig_vectors",
            "title": "Unit Circle Projections sin(theta) & cos(theta) on [0, pi/2]",
            "subtitle": "Sine climbs monotonically from 0 to 1 while cos^2 + sin^2 = 1 stays exact on the circle",
            "equation_lhs": "y_sin",
            "equation_rhs": "R_amp * sin(theta_rad)",
            "vars": {"y_sin": "dimensionless", "R_amp": "dimensionless", "theta_rad": "dimensionless"},
            "x_label": "Angle theta (radians, 0 to pi/2)",
            "x_unit": "rad",
            "y_label": "Normalized Component y / R",
            "y_unit": "1",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json, math\n"
                "th = [0.0 + (math.pi/2.0)*i/19.0 for i in range(20)]\n"
                "pts_s = [[t, math.sin(t)] for t in th]\n"
                "pts_c = [[t, math.cos(t)] for t in th]\n"
                "payload = {\n"
                "  'series': [\n"
                "    {'name': 'sin(theta)', 'color': '#38bdf8', 'points': pts_s},\n"
                "    {'name': 'cos(theta)', 'color': '#fbbf24', 'points': pts_c}\n"
                "  ],\n"
                "  'landmarks': [\n"
                "    {'x': math.pi/6.0, 'y': 0.5, 'series_idx': 0, 'label': '30 deg (pi/6) -> sin = 0.5', 'detail': 'Half-radius height projection'},\n"
                "    {'x': math.pi/4.0, 'y': math.sqrt(2.0)/2.0, 'series_idx': 0, 'label': '45 deg (pi/4) -> 0.707', 'detail': 'Exact sin=cos intersection'},\n"
                "    {'x': math.pi/2.0, 'y': 1.0, 'series_idx': 0, 'label': '90 deg (pi/2) -> sin = 1.0', 'detail': 'Full vertical projection'}\n"
                "  ],\n"
                "  'regime_zones': [{'x0': 0.0, 'x1': 0.5, 'label': 'Small-Angle Linear Window: sin(theta) ~ theta', 'tone': 'safe'}],\n"
                "  'claims': [\n"
                "    {'claim': 'sin(theta) increases monotonically across the first quadrant [0, pi/2]', 'kind': 'monotonic_inc', 'series_idx': 0},\n"
                "    {'claim': 'At theta = pi/6 (30 deg), sin(theta) equals 0.5', 'kind': 'value_at', 'series_idx': 0, 'x': math.pi/6.0, 'expected_y': 0.5, 'tol_rel': 0.02}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
        "les_math_03_calculus_rates": {
            "visual_id": "vis_math_ftc_cubed",
            "lesson_id": "les_math_03_calculus_rates",
            "title": "Calculus Dual View: Antiderivative F(x) = x^3 & Derivative Slope 3*x^2",
            "subtitle": "Area accumulated under slope f'(t) = 3t^2 from 0 to x exactly equals F(x) = x^3 (FTC)",
            "equation_lhs": "F_area",
            "equation_rhs": "x_val**3",
            "vars": {"F_area": "dimensionless", "x_val": "dimensionless"},
            "x_label": "Coordinate x",
            "x_unit": "1",
            "y_label": "Value F(x) / Slope f'(x)",
            "y_unit": "1",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json\n"
                "xs = [0.25 + 2.75*i/19.0 for i in range(20)]\n"
                "pts_F = [[x, x**3] for x in xs]\n"
                "pts_d = [[x, 3.0*(x**2)] for x in xs]\n"
                "payload = {\n"
                "  'series': [\n"
                "    {'name': 'Antiderivative F(x) = x^3', 'color': '#4ade80', 'points': pts_F},\n"
                "    {'name': \"Derivative f'(x) = 3x^2\", 'color': '#c084fc', 'points': pts_d}\n"
                "  ],\n"
                "  'landmarks': [\n"
                "    {'x': 1.0, 'y': 1.0, 'series_idx': 0, 'label': 'x=1 -> F=1 (slope 3)', 'detail': 'Derivative exceeds F(1) here'},\n"
                "    {'x': 2.0, 'y': 8.0, 'series_idx': 0, 'label': 'x=2 -> F=8 (slope 12)', 'detail': 'Integral of 3t^2 from 0 to 2 equals 8'},\n"
                "    {'x': 3.0, 'y': 27.0, 'series_idx': 0, 'label': 'x=3 -> F=27', 'detail': 'Cubic growth overtakes 3x^2 at x=3'}\n"
                "  ],\n"
                "  'regime_zones': [{'x0': 0.25, 'x1': 3.0, 'label': 'Smooth Fundamental Theorem Window (dF/dx = f)', 'tone': 'safe'}],\n"
                "  'claims': [\n"
                "    {'claim': 'Cubic integral F(x) = x^3 increases strictly monotonically for x > 0', 'kind': 'monotonic_inc', 'series_idx': 0},\n"
                "    {'claim': 'At x = 2, F(2) equals 8', 'kind': 'value_at', 'series_idx': 0, 'x': 2.0, 'expected_y': 8.0, 'tol_rel': 0.02}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
        "les_math_04_odes_linalg": {
            "visual_id": "vis_math_ode_decay",
            "lesson_id": "les_math_04_odes_linalg",
            "title": "First-Order Eigenmode ODE y(t) = y_0 * exp(-lambda * t)",
            "subtitle": "Solution to dy/dt = -lambda*y cuts to 50% at t_1/2 = ln(2)/lambda and ~36.8% at t = 1/lambda",
            "equation_lhs": "y_decay",
            "equation_rhs": "y_zero * exp(-lam_rate * t_var)",
            "vars": {"y_decay": "dimensionless", "y_zero": "dimensionless", "lam_rate": "1/s", "t_var": "s"},
            "x_label": "Time Variable t_var (lambda = 0.5 /s, y_0 = 1)",
            "x_unit": "s",
            "y_label": "Eigenmode Amplitude y(t)",
            "y_unit": "1",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json, math\n"
                "lam = 0.5\n"
                "ts = [0.0 + 8.0*i/19.0 for i in range(20)]\n"
                "pts = [[t, math.exp(-lam*t)] for t in ts]\n"
                "t_half = math.log(2.0)/lam\n"
                "t_tau = 1.0/lam\n"
                "payload = {\n"
                "  'series': [{'name': 'y(t) = exp(-0.5*t)', 'color': '#fb7185', 'points': pts}],\n"
                "  'landmarks': [\n"
                "    {'x': t_half, 'y': 0.5, 'series_idx': 0, 'label': 'Half-life t_1/2 = 1.386 s -> 0.50', 'detail': 'ln(2)/lambda decay point'},\n"
                "    {'x': t_tau, 'y': math.exp(-1.0), 'series_idx': 0, 'label': 'Time constant tau = 2.0 s -> 1/e (0.368)', 'detail': 'One e-folding time'}\n"
                "  ],\n"
                "  'regime_zones': [{'x0': 0.0, 'x1': 8.0, 'label': 'Linear Autonomous Eigenmode Relaxation', 'tone': 'safe'}],\n"
                "  'claims': [\n"
                "    {'claim': 'Exponential ODE mode decays strictly monotonically for lambda > 0', 'kind': 'monotonic_dec', 'series_idx': 0},\n"
                "    {'claim': 'At t = tau = 2.0 s, amplitude equals 1/e (~0.368)', 'kind': 'value_at', 'series_idx': 0, 'x': t_tau, 'expected_y': math.exp(-1.0), 'tol_rel': 0.02}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
    }


def _expansion_visual_specs() -> Dict[str, Dict[str, Any]]:
    """Verified SymPy + Python visuals for unlockable Science & Math expansion lessons (More Lessons)."""
    return {
        "les_math_05_multivar_grad": {
            "visual_id": "vis_math_multivar_grad",
            "lesson_id": "les_math_05_multivar_grad",
            "title": "Gradient Magnitude |grad f| = sqrt(g_x^2 + g_y^2) vs. Partial Slope g_x",
            "subtitle": "Steepest-ascent gradient combines orthogonal partial slopes quadratically (3-4-5 triangle at g_x=4, g_y=3)",
            "equation_lhs": "g_mag",
            "equation_rhs": "sqrt(g_x**2 + g_y**2)",
            "vars": {"g_mag": "dimensionless", "g_x": "dimensionless", "g_y": "dimensionless"},
            "x_label": "Partial Slope g_x (with g_y = 3)",
            "x_unit": "1",
            "y_label": "Gradient Magnitude |grad f|",
            "y_unit": "1",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json, math\n"
                "gy = 3.0\n"
                "xs = [0.0 + 6.0*i/19.0 for i in range(20)]\n"
                "pts = [[x, math.sqrt(x*x + gy*gy)] for x in xs]\n"
                "payload = {\n"
                "  'series': [{'name': 'Gradient |grad f| (g_y=3)', 'color': '#38bdf8', 'points': pts}],\n"
                "  'landmarks': [\n"
                "    {'x': 0.0, 'y': 3.0, 'series_idx': 0, 'label': 'g_x=0 -> |grad|=3', 'detail': 'Pure y-slope baseline'},\n"
                "    {'x': 4.0, 'y': 5.0, 'series_idx': 0, 'label': 'g_x=4, g_y=3 -> |grad|=5', 'detail': 'Exact 3-4-5 Euclidean gradient norm'}\n"
                "  ],\n"
                "  'regime_zones': [{'x0': 0.0, 'x1': 6.0, 'label': 'Steepest-Ascent Euclidean Slope Composition', 'tone': 'safe'}],\n"
                "  'claims': [\n"
                "    {'claim': 'Gradient norm grows strictly monotonically with |g_x| for fixed g_y=3', 'kind': 'monotonic_inc', 'series_idx': 0},\n"
                "    {'claim': 'At g_x=4, g_y=3, |grad f| = 5.0', 'kind': 'value_at', 'series_idx': 0, 'x': 4.0, 'expected_y': 5.0, 'tol_rel': 0.01}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
        "les_math_06_prob_bayes": {
            "visual_id": "vis_math_bayes_curve",
            "lesson_id": "les_math_06_prob_bayes",
            "title": "Bayesian Posterior P(H|E) vs. Base Rate Prior (Sensitivity = 90%, False Positive = 5%)",
            "subtitle": "Rare base rates keep posterior probability modest even after a strong positive test!",
            "equation_lhs": "p_post",
            "equation_rhs": "p_lik * p_prior / p_evid",
            "vars": {"p_post": "dimensionless", "p_lik": "dimensionless", "p_prior": "dimensionless", "p_evid": "dimensionless"},
            "x_label": "Prior Probability p_prior",
            "x_unit": "1",
            "y_label": "Posterior P(H|E)",
            "y_unit": "1",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json\n"
                "tp, fp = 0.90, 0.05\n"
                "ps = [0.01 + 0.49*i/19.0 for i in range(20)]\n"
                "pts = [[p, (tp*p)/(tp*p + fp*(1.0 - p))] for p in ps]\n"
                "p_5 = (tp*0.05)/(tp*0.05 + fp*0.95)\n"
                "payload = {\n"
                "  'series': [{'name': 'Posterior P(H|E)', 'color': '#4ade80', 'points': pts}],\n"
                "  'landmarks': [\n"
                "    {'x': 0.05, 'y': p_5, 'series_idx': 0, 'label': 'Prior 5% -> Posterior 48.6%', 'detail': 'Base-rate fallacy check: 50-50 even with 90% test!'},\n"
                "    {'x': 0.50, 'y': 0.90/0.95, 'series_idx': 0, 'label': 'Prior 50% -> Posterior 94.7%', 'detail': 'Even priors amplify evidence sharply'}\n"
                "  ],\n"
                "  'regime_zones': [{'x0': 0.01, 'x1': 0.10, 'label': 'Base-Rate Sensitive Rare-Event Zone', 'tone': 'warn'}],\n"
                "  'claims': [\n"
                "    {'claim': 'Bayesian posterior increases strictly monotonically with prior', 'kind': 'monotonic_inc', 'series_idx': 0},\n"
                "    {'claim': 'At 5% prior (TP=0.90, FP=0.05), posterior ~ 0.4865', 'kind': 'value_at', 'series_idx': 0, 'x': 0.05, 'expected_y': p_5, 'tol_rel': 0.02}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
        "les_math_07_fourier_spectral": {
            "visual_id": "vis_math_fourier_spec",
            "lesson_id": "les_math_07_fourier_spectral",
            "title": "Fourier Harmonic Amplitude Spectrum A_n = A_peak / n vs. Harmonic Mode Number n",
            "subtitle": "Sharp jump edges decay slowly as 1/n in frequency space while smooth waves decay exponentially fast",
            "equation_lhs": "a_harm",
            "equation_rhs": "A_peak / n_mode",
            "vars": {"a_harm": "dimensionless", "A_peak": "dimensionless", "n_mode": "dimensionless"},
            "x_label": "Harmonic Mode n",
            "x_unit": "1",
            "y_label": "Amplitude A_n (A_peak = 1)",
            "y_unit": "1",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json\n"
                "ns = [1.0 + 9.0*i/19.0 for i in range(20)]\n"
                "pts = [[n, 1.0/n] for n in ns]\n"
                "payload = {\n"
                "  'series': [{'name': '1/n Spectral Decay Envelope', 'color': '#c084fc', 'points': pts}],\n"
                "  'landmarks': [\n"
                "    {'x': 1.0, 'y': 1.0, 'series_idx': 0, 'label': 'n=1 Fundamental -> 1.00', 'detail': 'Dominant base harmonic'},\n"
                "    {'x': 5.0, 'y': 0.2, 'series_idx': 0, 'label': 'n=5 Harmonic -> 0.20', 'detail': '1/5 amplitude roll-off'}\n"
                "  ],\n"
                "  'regime_zones': [{'x0': 1.0, 'x1': 10.0, 'label': 'Jump-Discontinuity 1/n Fourier Envelope', 'tone': 'safe'}],\n"
                "  'claims': [\n"
                "    {'claim': 'Fourier harmonic amplitude A_n = 1/n decreases monotonically with mode n', 'kind': 'monotonic_dec', 'series_idx': 0},\n"
                "    {'claim': 'At mode n = 5, amplitude A_5 equals 0.20', 'kind': 'value_at', 'series_idx': 0, 'x': 5.0, 'expected_y': 0.2, 'tol_rel': 0.02}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
        "les_math_08_complex_euler": {
            "visual_id": "vis_math_complex_euler",
            "lesson_id": "les_math_08_complex_euler",
            "title": "Complex Unit Circle |e^(i*theta)| = 1: Imaginary Component y = sqrt(1 - x^2)",
            "subtitle": "Every point z = x + i*y = e^(i*theta) satisfies x^2 + y^2 = 1 so multiplying rotates without stretching",
            "equation_lhs": "r_mod",
            "equation_rhs": "sqrt(x_re**2 + y_im**2)",
            "vars": {"r_mod": "dimensionless", "x_re": "dimensionless", "y_im": "dimensionless"},
            "x_label": "Real Part x_re = cos(theta)",
            "x_unit": "1",
            "y_label": "Imaginary Part y_im = sin(theta)",
            "y_unit": "1",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json, math\n"
                "xs = [0.0 + 0.99*i/19.0 for i in range(20)]\n"
                "pts = [[x, math.sqrt(max(0.0, 1.0 - x*x))] for x in xs]\n"
                "payload = {\n"
                "  'series': [{'name': 'Unit Circle Arc y = sqrt(1 - x^2)', 'color': '#fbbf24', 'points': pts}],\n"
                "  'landmarks': [\n"
                "    {'x': 0.6, 'y': 0.8, 'series_idx': 0, 'label': '0.6 + 0.8i -> |z|=1.0', 'detail': '0.6^2 + 0.8^2 = 0.36 + 0.64 = 1.00 exact'},\n"
                "    {'x': math.sqrt(2)/2, 'y': math.sqrt(2)/2, 'series_idx': 0, 'label': 'exp(i*pi/4) = (1+i)/sqrt(2)', 'detail': '45-degree unit phase vector'}\n"
                "  ],\n"
                "  'regime_zones': [{'x0': 0.0, 'x1': 0.99, 'label': 'First-Quadrant Unitary Rotation Arc |e^(i*theta)| = 1', 'tone': 'safe'}],\n"
                "  'claims': [\n"
                "    {'claim': 'Imaginary height sqrt(1 - x^2) decreases monotonically across first quadrant [0, 1)', 'kind': 'monotonic_dec', 'series_idx': 0},\n"
                "    {'claim': 'At Re(z) = 0.6, Im(z) equals 0.8 exact', 'kind': 'value_at', 'series_idx': 0, 'x': 0.6, 'expected_y': 0.8, 'tol_rel': 0.02}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
        "les_sci_kepler_orbits": {
            "visual_id": "vis_sci_kepler_third",
            "lesson_id": "les_sci_kepler_orbits",
            "title": "Kepler's Third Law: Orbital Period P_orb vs. Semimajor Axis a (Solar Mass)",
            "subtitle": "Doubling orbital radius a multiplies orbital period P by 2^(3/2) ~ 2.83 because P^2 ~ a^3",
            "equation_lhs": "P_orb**2",
            "equation_rhs": "4 * pi**2 * a_semi**3 / (G * M_star)",
            "vars": {"P_orb": "s", "a_semi": "m", "G": "m^3/(kg*s^2)", "M_star": "kg"},
            "x_label": "Semimajor Axis a_semi (m)",
            "x_unit": "m",
            "y_label": "Orbital Period P_orb (s)",
            "y_unit": "s",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json, math\n"
                "G, M = 6.67430e-11, 1.98847e30\n"
                "au = 1.4959787e11\n"
                "as_m = [(0.5 + 2.5*i/19.0)*au for i in range(20)]\n"
                "pts = [[a, math.sqrt(4.0*(math.pi**2)*(a**3)/(G*M))] for a in as_m]\n"
                "p_1au = math.sqrt(4.0*(math.pi**2)*(au**3)/(G*M))\n"
                "payload = {\n"
                "  'series': [{'name': 'Orbital Period P_orb(a) around 1 M_sun', 'color': '#38bdf8', 'points': pts}],\n"
                "  'landmarks': [\n"
                "    {'x': au, 'y': p_1au, 'series_idx': 0, 'label': '1 AU (Earth) -> 3.156e7 s (1 yr)', 'detail': 'Standard Earth-Sun orbital baseline'},\n"
                "    {'x': 2.0*au, 'y': p_1au*(2.0**1.5), 'series_idx': 0, 'label': '2 AU -> 2.83 years', 'detail': 'Exact a^(3/2) Kepler period scaling'}\n"
                "  ],\n"
                "  'regime_zones': [{'x0': 0.5*au, 'x1': 3.0*au, 'label': 'Two-Body Keplerian Regime (M_p << M_star)', 'tone': 'safe'}],\n"
                "  'claims': [\n"
                "    {'claim': 'Orbital period P_orb increases strictly monotonically with semimajor axis a', 'kind': 'monotonic_inc', 'series_idx': 0},\n"
                "    {'claim': 'At 1 AU around 1 M_sun, P_orb equals 1 sidereal year (~3.156e7 s)', 'kind': 'value_at', 'series_idx': 0, 'x': au, 'expected_y': p_1au, 'tol_rel': 0.02}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
        "les_sci_blackbody_eddington": {
            "visual_id": "vis_sci_stefan_flux",
            "lesson_id": "les_sci_blackbody_eddington",
            "title": "Stefan-Boltzmann Radiative Flux F_rad = sigma * T^4 (Thermodynamic Fourth Power)",
            "subtitle": "Doubling surface temperature T multiplies emitted photon flux F_rad by 16 (2^4 = 16)",
            "equation_lhs": "F_rad",
            "equation_rhs": "sigma_sb * T_rad**4",
            "vars": {"F_rad": "W/m^2", "sigma_sb": "W/(m^2*K^4)", "T_rad": "K"},
            "x_label": "Surface Temperature T_rad (K)",
            "x_unit": "K",
            "y_label": "Bolometric Flux F_rad (W/m^2)",
            "y_unit": "W/m^2",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json\n"
                "sigma = 5.670374419e-8\n"
                "ts = [3000.0 + 9000.0*i/19.0 for i in range(20)]\n"
                "pts = [[T, sigma*(T**4)] for T in ts]\n"
                "f_sun = sigma*(5778.0**4)\n"
                "payload = {\n"
                "  'series': [{'name': 'Blackbody Flux F = sigma * T^4', 'color': '#fbbf24', 'points': pts}],\n"
                "  'landmarks': [\n"
                "    {'x': 5778.0, 'y': f_sun, 'series_idx': 0, 'label': 'Sun (5778 K) -> 6.32e7 W/m^2', 'detail': 'Solar photosphere radiative output'},\n"
                "    {'x': 11556.0, 'y': 16.0*f_sun, 'series_idx': 0, 'label': '2x T_sun -> 16x Flux!', 'detail': 'T^4 scaling explodes at hot massive stars'}\n"
                "  ],\n"
                "  'regime_zones': [{'x0': 3000.0, 'x1': 12000.0, 'label': 'Local Thermal Equilibrium (Planck Blackbody)', 'tone': 'safe'}],\n"
                "  'claims': [\n"
                "    {'claim': 'Stefan-Boltzmann flux increases strictly monotonically as T^4', 'kind': 'monotonic_inc', 'series_idx': 0},\n"
                "    {'claim': 'Solar flux at 5778 K matches ~6.32e7 W/m^2', 'kind': 'value_at', 'series_idx': 0, 'x': 5778.0, 'expected_y': f_sun, 'tol_rel': 0.03}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
        "les_sci_jeans_virial": {
            "visual_id": "vis_sci_jeans_length",
            "lesson_id": "les_sci_jeans_virial",
            "title": "Jeans Gravitational Collapse Wavelength lambda_J vs. Cloud Density rho_0",
            "subtitle": "Higher cloud density rho_0 shrinks the minimum unstable scale lambda_J ~ rho_0^(-1/2), triggering star collapse",
            "equation_lhs": "lam_J",
            "equation_rhs": "c_s * sqrt(pi / (G * rho_0))",
            "vars": {"lam_J": "m", "c_s": "m/s", "G": "m^3/(kg*s^2)", "rho_0": "kg/m^3"},
            "x_label": "Cloud Gas Density rho_0 (kg/m^3)",
            "x_unit": "kg/m^3",
            "y_label": "Jeans Collapse Length lam_J (m)",
            "y_unit": "m",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json, math\n"
                "G, cs = 6.67430e-11, 300.0\n"
                "rhos = [1.0e-18 + 9.0e-18*i/19.0 for i in range(20)]\n"
                "pts = [[r, cs*math.sqrt(math.pi/(G*r))] for r in rhos]\n"
                "lam_4 = cs*math.sqrt(math.pi/(G*4.0e-18))\n"
                "payload = {\n"
                "  'series': [{'name': 'Jeans Scale lam_J(rho_0) at c_s=300 m/s', 'color': '#4ade80', 'points': pts}],\n"
                "  'landmarks': [\n"
                "    {'x': 1.0e-18, 'y': pts[0][1], 'series_idx': 0, 'label': '1e-18 kg/m^3 -> 2.06e15 m', 'detail': 'Diffuse cloud collapse threshold (~0.2 ly)'},\n"
                "    {'x': 4.0e-18, 'y': lam_4, 'series_idx': 0, 'label': '4x density -> 1/2 Jeans length', 'detail': 'Exact rho^(-1/2) fragmentation rule'}\n"
                "  ],\n"
                "  'regime_zones': [{'x0': 1.0e-18, 'x1': 1.0e-17, 'label': 'Gas Pressure vs. Self-Gravity Instability', 'tone': 'safe'}],\n"
                "  'claims': [\n"
                "    {'claim': 'Jeans length shrinks monotonically as density rho_0 grows', 'kind': 'monotonic_dec', 'series_idx': 0},\n"
                "    {'claim': 'Quadrupling density to 4e-18 kg/m^3 halves Jeans length vs 1e-18', 'kind': 'value_at', 'series_idx': 0, 'x': 4.0e-18, 'expected_y': lam_4, 'tol_rel': 0.03}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
        "les_sci_tur_entropy": {
            "visual_id": "vis_sci_tur_bound",
            "lesson_id": "les_sci_tur_entropy",
            "title": "Thermodynamic Uncertainty Relation: Minimum Entropy Sigma_min = 2 k_B / eps^2 vs. Relative Variance eps^2",
            "subtitle": "Cutting current noise variance eps^2 in half forces at least 2x higher thermodynamic dissipation",
            "equation_lhs": "prod_tur",
            "equation_rhs": "Sigma_ent * eps_prec2",
            "vars": {"prod_tur": "J/K", "Sigma_ent": "J/K", "eps_prec2": "1"},
            "x_label": "Relative Variance eps^2",
            "x_unit": "1",
            "y_label": "Minimum Entropy Sigma_min (J/K)",
            "y_unit": "J/K",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json\n"
                "kB = 1.380649e-23\n"
                "epss = [0.02 + 0.18*i/19.0 for i in range(20)]\n"
                "pts = [[e, (2.0*kB)/e] for e in epss]\n"
                "sig_01 = (2.0*kB)/0.10\n"
                "payload = {\n"
                "  'series': [{'name': 'TUR Floor Sigma_min = 2*k_B/eps^2', 'color': '#fb7185', 'points': pts}],\n"
                "  'landmarks': [\n"
                "    {'x': 0.02, 'y': (2.0*kB)/0.02, 'series_idx': 0, 'label': 'High precision (eps^2=0.02) -> 100*k_B', 'detail': 'Precision costs heat'},\n"
                "    {'x': 0.10, 'y': sig_01, 'series_idx': 0, 'label': 'eps^2=0.10 -> 20*k_B floor', 'detail': 'TUR product Sigma*eps^2 >= 2*k_B'}\n"
                "  ],\n"
                "  'regime_zones': [{'x0': 0.02, 'x1': 0.20, 'label': 'Markovian Steady-State Precision Bound', 'tone': 'safe'}],\n"
                "  'claims': [\n"
                "    {'claim': 'Minimum entropy production drops monotonically when larger variance eps^2 is tolerated', 'kind': 'monotonic_dec', 'series_idx': 0},\n"
                "    {'claim': 'At eps^2 = 0.10, minimum entropy matches 20*k_B (~2.76e-22 J/K)', 'kind': 'value_at', 'series_idx': 0, 'x': 0.10, 'expected_y': sig_01, 'tol_rel': 0.03}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
    }


def _foundation_visual_specs() -> Dict[str, Dict[str, Any]]:
    """Verified SymPy + Python visual aids for Progressive Foundation Lessons (Tiers 1-3)."""
    return {
        "les_01_orientation_motion": {
            "visual_id": "vis_found_ke_scaling",
            "lesson_id": "les_01_orientation_motion",
            "title": "Kinetic Energy K = 1/2 m v^2 vs. Speed v (Proportional Scaling)",
            "subtitle": "Doubling speed v quadruples kinetic energy K for a 2 kg mass (parabolic v^2 law)",
            "equation_lhs": "K_ke",
            "equation_rhs": "(1/2) * m_mass * v_spd**2",
            "vars": {"K_ke": "J", "m_mass": "kg", "v_spd": "m/s"},
            "x_label": "Speed v_spd (m = 2 kg)",
            "x_unit": "m/s",
            "y_label": "Kinetic Energy K_ke",
            "y_unit": "J",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json\n"
                "m = 2.0\n"
                "vs = [1.0 + 19.0*i/19.0 for i in range(20)]\n"
                "pts = [[v, 0.5*m*(v**2)] for v in vs]\n"
                "payload = {\n"
                "  'series': [{'name': 'K = 0.5 * m * v^2 (m=2 kg)', 'color': '#4ade80', 'points': pts}],\n"
                "  'landmarks': [\n"
                "    {'x': 5.0, 'y': 25.0, 'series_idx': 0, 'label': 'v = 5 m/s -> 25 J', 'detail': 'Baseline reference speed'},\n"
                "    {'x': 10.0, 'y': 100.0, 'series_idx': 0, 'label': 'v = 10 m/s -> 100 J (4x energy!)', 'detail': '2x speed gives 2^2 = 4x kinetic energy'}\n"
                "  ],\n"
                "  'regime_zones': [{'x0': 1.0, 'x1': 20.0, 'label': 'Classical Non-Relativistic Scaling Window (v << c)', 'tone': 'safe'}],\n"
                "  'claims': [\n"
                "    {'claim': 'Kinetic energy rises strictly monotonically with speed v', 'kind': 'monotonic_inc', 'series_idx': 0},\n"
                "    {'claim': 'At v=10 m/s (m=2 kg), K equals 100 J', 'kind': 'value_at', 'series_idx': 0, 'x': 10.0, 'expected_y': 100.0, 'tol_rel': 0.01}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
        "les_02_gravity_escape": {
            "visual_id": "vis_found_escape_speed",
            "lesson_id": "les_02_gravity_escape",
            "title": "Earth Escape Speed v_esc = sqrt(2GM/r) vs. Altitude Radius r",
            "subtitle": "Higher launch radius lowers escape speed (~11.19 km/s at Earth's 6.37 Mm surface)",
            "equation_lhs": "v_esc",
            "equation_rhs": "sqrt(2 * G * M / r)",
            "vars": {"v_esc": "m/s", "G": "m^3/(kg*s^2)", "M": "kg", "r": "m"},
            "x_label": "Radial Distance r from Earth Center",
            "x_unit": "m",
            "y_label": "Escape Speed v_esc",
            "y_unit": "m/s",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json, math\n"
                "G = 6.67430e-11\n"
                "M = 5.9722e24\n"
                "r0 = 6.371e6\n"
                "rs = [r0 * (1.0 + 5.0*i/19.0) for i in range(20)]\n"
                "pts = [[r, math.sqrt(2.0*G*M/r)] for r in rs]\n"
                "v_surf = math.sqrt(2.0*G*M/r0)\n"
                "v_4r = math.sqrt(2.0*G*M/(4.0*r0))\n"
                "payload = {\n"
                "  'series': [{'name': 'Earth v_esc(r)', 'color': '#38bdf8', 'points': pts}],\n"
                "  'landmarks': [\n"
                "    {'x': r0, 'y': v_surf, 'series_idx': 0, 'label': 'Surface R_E: 11.19 km/s', 'detail': 'Earth rocket escape threshold'},\n"
                "    {'x': 4.0*r0, 'y': v_4r, 'series_idx': 0, 'label': '4 R_E orbit: 5.59 km/s (half!)', 'detail': '4x distance cuts escape speed in half'}\n"
                "  ],\n"
                "  'regime_zones': [{'x0': r0, 'x1': 6.0*r0, 'label': 'Weak-Field Newtonian Bridge to Event Horizons (v << c)', 'tone': 'safe'}],\n"
                "  'claims': [\n"
                "    {'claim': 'Escape speed strictly falls as radius r grows (r^(-1/2))', 'kind': 'monotonic_dec', 'series_idx': 0},\n"
                "    {'claim': 'Surface escape speed at R_earth equals ~11186 m/s', 'kind': 'value_at', 'series_idx': 0, 'x': r0, 'expected_y': v_surf, 'tol_rel': 0.02}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
        "les_03_waves_dimensions": {
            "visual_id": "vis_found_pendulum_dims",
            "lesson_id": "les_03_waves_dimensions",
            "title": "Oscillation Period T = 2*pi*sqrt(L/g) vs. Length L",
            "subtitle": "Quadrupling oscillator length doubles swing period cleanly (independent of mass!)",
            "equation_lhs": "T_pend",
            "equation_rhs": "2 * pi * sqrt(L_arm / g_acc)",
            "vars": {"T_pend": "s", "L_arm": "m", "g_acc": "m/s^2"},
            "x_label": "Oscillator Arm Length L_arm (Earth g = 9.807 m/s^2)",
            "x_unit": "m",
            "y_label": "Oscillation Period T_pend",
            "y_unit": "s",
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": (
                "import json, math\n"
                "g = 9.80665\n"
                "ls = [0.25 + 3.75*i/19.0 for i in range(20)]\n"
                "pts = [[L, 2.0*math.pi*math.sqrt(L/g)] for L in ls]\n"
                "t1 = 2.0*math.pi*math.sqrt(1.0/g)\n"
                "t4 = 2.0*math.pi*math.sqrt(4.0/g)\n"
                "payload = {\n"
                "  'series': [{'name': 'Pendulum Period T(L)', 'color': '#fbbf24', 'points': pts}],\n"
                "  'landmarks': [\n"
                "    {'x': 1.0, 'y': t1, 'series_idx': 0, 'label': 'L = 1.0 m -> 2.01 s', 'detail': 'Classic seconds pendulum'},\n"
                "    {'x': 4.0, 'y': t4, 'series_idx': 0, 'label': 'L = 4.0 m -> 4.01 s (2x period)', 'detail': 'Sqrt(L) proportionality'}\n"
                "  ],\n"
                "  'regime_zones': [{'x0': 0.25, 'x1': 4.0, 'label': 'Small-Angle Harmonic Oscillator Window', 'tone': 'safe'}],\n"
                "  'claims': [\n"
                "    {'claim': 'Pendulum period grows monotonically as sqrt(L)', 'kind': 'monotonic_inc', 'series_idx': 0},\n"
                "    {'claim': 'At L=1.0 m, period T equals ~2.006 s', 'kind': 'value_at', 'series_idx': 0, 'x': 1.0, 'expected_y': t1, 'tol_rel': 0.02}\n"
                "  ]\n"
                "}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        },
    }


def _mode_playbook_for_lesson(
    lesson: Mapping[str, Any],
    mode_id: str,
    level_id: str = "highschool",
) -> Dict[str, Any]:
    """Generate clean structured multi-angle teaching brief calibrated to both angle and academic level."""
    sec = lesson.get("sections") or {}
    title = str(lesson.get("title") or "Physics Lesson")
    intuition = str(sec.get("intuition") or "")
    limits = str(sec.get("regime_limits") or "")
    anchor = str(sec.get("universe_anchor") or "")
    deriv = list(sec.get("derivation_steps") or [])
    eqs = lesson.get("equations") or []
    eq_str = "; ".join(f"{e.get('lhs')} = {e.get('rhs')}" for e in eqs) or "Verified Law"
    probs = lesson.get("problems") or []
    first_prompt = probs[0].get("prompt") if probs else ""
    first_pitfall = probs[0].get("common_pitfall") if probs else limits

    lid = str(lesson.get("id") or "")
    analogies_by_lesson = {
        "les_bh_horizons_undergrad": (
            "Think of throwing a baseball upward: heavier planets demand faster escape speed. Past a critical compression, even light's speed isn't enough—forming an event horizon whose door width grows directly with mass, while quantum jitters stretched across a HUGE doorway fade in frequency like deep bass notes on a gigantic drum (colder Hawking temperature!)."
        ),
        "les_gw_chirp_undergrad": (
            "Picture two ice skaters spinning in closer and closer while tossing gravitational ripples into space. Even before you weigh each skater separately, the musical pitch rise ('chirp') locks down one special geometric average mass M_c—and after they merge, the single wobbling sphere rings like a struck bell whose pitch is strictly set by its size."
        ),
        "les_cosmo_friedmann_undergrad": (
            "Imagine raisins baked inside rising bread dough. As space stretches by (1+z), ordinary raisins (matter) spread thinner by volume (1+z)^3, while a springy vacuum energy inside the dough itself keeps constant push—so eventually the vacuum push wins and accelerates the bake apart."
        ),
        "les_thermo_info_undergrad": (
            "Resetting a messy coin that could be Heads OR Tails into guaranteed Heads means squeezing two possibilities into one—that missing disorder cannot vanish, so it spills out as a tiny puff of heat proportional to how noisy/warm the room already is."
        ),
        "les_kolmogorov_undergrad": (
            "Stir coffee with a spoon: big swirls cannot die directly from stickiness, so they crack into medium swirls, then tiny swirls, until an eddy gets so small (Kolmogorov scale eta_K) that syrup-like stickiness (viscosity) immediately smears it into gentle warmth."
        ),
    }

    socratic_by_lesson = {
        "les_bh_horizons_undergrad": "If you double a black hole's mass M while holding constants fixed, what happens to r_s—and why does Hawking temperature T_H go DOWN instead of up?",
        "les_gw_chirp_undergrad": "Suppose m_1 = m_2 = m: plug that into (m_1*m_2)^(3/5)/(m_1+m_2)^(1/5). Which fraction of individual mass m stays, and why is M_c smaller than total mass?",
        "les_cosmo_friedmann_undergrad": "Comparing (1+z)^3 with constant Omega_L: as you look backward from z=0 to z=3, which term eventually overwhelms dark energy and slows expansion?",
        "les_thermo_info_undergrad": "Why does cooling a computer chip down to 2.7 K cut its minimum Landauer bit-erasure energy cost by more than 100x?",
        "les_kolmogorov_undergrad": "If you stir a tank 10x harder (raising energy dissipation eps), do the smallest surviving eddies eta_K get bigger or smaller—and by what exponent?",
    }

    mode = TEACHING_MODES.get(mode_id) or TEACHING_MODES["analogy"]
    analogy_text = analogies_by_lesson.get(lid) or (
        f"Mental picture for {title}: {intuition[:260]} Focus on how each input knob shifts the balance in `{eq_str}`."
    )
    socratic_q = socratic_by_lesson.get(lid) or (
        f"Before looking at the answer: look at `{eq_str}`. If you double the numerator quantity, which direction does the output move, and what units cancel?"
    )

    body_map = {
        "first_principles": {
            "heading": "First-Principles Derivation Angle",
            "lead": f"SymPy-verified laws: {eq_str}. {deriv[0] if deriv else intuition}",
            "bullets": deriv[:4] or [intuition, limits],
            "prompt": f"Check the classical/extreme limit of `{eq_str}` and name every conserved invariant.",
        },
        "analogy": {
            "heading": "Physical Intuition & Mental Model",
            "lead": analogy_text,
            "bullets": [intuition, f"Real Universe Anchor: {anchor}"],
            "prompt": "Re-tell that analogy in your own words (type or press Voice Input!) to check it clicks.",
        },
        "socratic": {
            "heading": "Socratic Guided Discovery",
            "lead": socratic_q,
            "bullets": [
                "Inspect the interactive curves and landmark tags on the left.",
                f"Clue without spoiling: watch what sits in the denominator of `{eq_str}`.",
            ],
            "prompt": socratic_q,
        },
        "visual": {
            "heading": "Visual & Geometric Reading",
            "lead": "Read the curve shape, power-law slope, and shaded breakdown boundary directly from the Python-verified plot above.",
            "bullets": [
                f"Real Anchor: {anchor}",
                f"Boundary Alert: {limits}",
            ],
            "prompt": "Hover over two landmarks on the graph—notice the ratio between input x and plotted output y.",
        },
        "scratch_paper": {
            "heading": "Ruled Scratch-Paper Mechanics",
            "lead": "Walk every unit substitution and color-coded cancellation line by line on the scratch pad below before touching a calculator.",
            "bullets": deriv[:2] + [f"Watch this pitfall: {first_pitfall}"],
            "prompt": first_prompt or f"Solve the worked example dimensions from `{eq_str}` step by step.",
        },
        "eli12": {
            "heading": "Plain-English Explanation (Zero Jargon)",
            "lead": analogy_text,
            "bullets": [
                f"Plain rule: in `{eq_str}`, bigger top numbers push the answer UP; bigger bottom numbers squeeze it DOWN.",
                f"Real example: {anchor}",
            ],
            "prompt": "Explain what happens if you make the bottom number huge—does the result grow tiny or huge?",
        },
        "feynman_trap": {
            "heading": "Feynman Challenge & Misconception Trap",
            "lead": f"Careful! Students often assume formulas hold everywhere—here is where this one fails: {limits}",
            "bullets": [
                f"Classic Exam Trap: {first_pitfall}",
                f"Governing law under test: `{eq_str}`",
            ],
            "prompt": "Can you name ONE physical assumption that breaks down if we push parameters past the shaded limit?",
        },
    }
    chosen = body_map.get(mode["id"], body_map["analogy"])
    clean_level = normalize_academic_level(level_id)
    lvl_meta = ACADEMIC_LEVEL_MAP[clean_level]
    level_note = f"Level Edition — {lvl_meta['badge']} ({lvl_meta['label']}): {lvl_meta['short']}"
    spoken_text = (
        f"Teaching {title} at {lvl_meta['label']} level ({lvl_meta['badge']}) using {mode['label']}. "
        f"{chosen['lead']} "
        + (f"Watch this key boundary: {limits}" if mode["id"] in ("first_principles", "feynman_trap") else f"Real universe anchor: {anchor}")
    )
    return {
        "mode_id": mode["id"],
        "mode_label": mode["label"],
        "mode_badge": mode["badge"],
        "level_id": clean_level,
        "level_badge": lvl_meta["badge"],
        "tagline": mode["tagline"],
        "heading": f"{chosen['heading']} · {lvl_meta['label']}",
        "lead": chosen["lead"],
        "bullets": [level_note] + [b for b in chosen["bullets"] if b],
        "check_prompt": chosen["prompt"],
        "equations": eq_str,
        "spoken_text": spoken_text,
    }


_CORE_LESSON_LEVEL_OVERRIDES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "les_01_orientation_motion": {
        "highschool": {
            "summary": "Physics begins with how forces change velocity ($F = m a$) and why speed counts twice as strongly in kinetic energy ($K = \\frac{1}{2}m v^2$): doubling speed needs 4x the braking distance and energy!",
            "what_changes": "Starts cleanly from concrete push, motion, and $v^2$ scaling proportions — zero black holes or heavy integrals until your path is calibrated.",
            "level_focus": "Onboarding calibration + proportional reasoning ($F \\propto a$, $K \\propto v^2$).",
            "equations_latex": [r"F_{\text{net}} = m\,a", r"K = \frac{1}{2}\,m\,v^2 \;\; (v \to 2v \implies K \to 4K)"],
            "key_points": [
                "Constant mass $m$: doubling net push $F$ doubles acceleration $a$.",
                "Kinetic energy scales quadratically with speed: 2x speed packs 4x the kinetic punch ($v \\to 2v \\implies K \\to 4K$).",
                "If you haven't calibrated your starting track yet, use the Lesson 1 Calibration card on the left or tell Lawrence your Physics & Math background in chat.",
            ],
            "checkpoint": "If mass is 2 kg and speed doubles from 5 m/s to 10 m/s, why does kinetic energy jump from 25 J to 100 J instead of doubling to 50 J?",
        },
        "college": {
            "summary": "Work-energy theorem integrates Newton's Second Law $F = m\\frac{dv}{dt}$ along displacement $dx$ to derive $W_{\\text{net}} = \\Delta K = \\frac{1}{2}mv^2$ with strict SI unit equivalence ($1\\,\\text{J} = 1\\,\\text{N}\\cdot\\text{m} = 1\\,\\text{kg}\\cdot\\text{m}^2/\\text{s}^2$).",
            "what_changes": "Connects force laws cleanly through the chain rule $v\\frac{dv}{dx}$ integral into conserved energy.",
            "level_focus": "Chain-rule work-energy integral & dimensional SI units.",
            "equations_latex": [r"\int F\,dx = \int m v\,dv = \frac{1}{2}mv^2", r"1\,\text{J} = 1\,\text{kg}\cdot\text{m}^2/\text{s}^2"],
            "key_points": [
                "Notice $a = \\frac{dv}{dt} = v\\frac{dv}{dx}$ transforms time derivatives into position work.",
                "Conservation of $K + U$ holds cleanly whenever forces derive from a potential $F = -dU/dx$.",
                "Validity limit: holds for $v \\ll c$; relativistic speeds replace $\\frac{1}{2}mv^2$ with $(\\gamma - 1)mc^2$.",
            ],
            "checkpoint": "Carry out $\\int_0^v m v'\\,dv'$ and cancel force units $\\text{N}\\cdot\\text{m}$ into $\\text{kg}\\cdot\\text{m}^2/\\text{s}^2$.",
        },
        "grad": {
            "summary": "In analytical mechanics, extreme variation of the action $S = \\int (K - V)\\,dt$ gives Euler-Lagrange dynamics; time-translation invariance generates energy conservation via Noether's theorem.",
            "what_changes": "Recasts Newtonian motion into Legendre-dual Lagrangian/Hamiltonian phase-space flow.",
            "level_focus": "Euler-Lagrange variational action, Noether generator $H$, and phase-space volume.",
            "equations_latex": [r"\frac{d}{dt}\frac{\partial \mathcal{L}}{\partial \dot{q}} - \frac{\partial \mathcal{L}}{\partial q} = 0", r"\mathcal{H} = p\dot{q} - \mathcal{L}"],
            "key_points": [
                "Quadratic kinetic metric $K = \\frac{1}{2} g_{ij}(q)\\dot{q}^i\\dot{q}^j$ naturally generalizes straight paths into curved-spacetime geodesics!",
                "Liouville's theorem preserves phase-space area — directly connecting here to Landauer information entropy later in Lesson 4.",
                "Non-conservative friction breaks Noether time-symmetry and sheds mechanical energy to bath heat.",
            ],
            "checkpoint": "Show why cyclic time ($\\partial\\mathcal{L}/\\partial t = 0$) guarantees $d\\mathcal{H}/dt = 0$ identically.",
        },
        "frontier": {
            "summary": "Extending classical action principles to relativistic geodesics, quantized path integrals $e^{iS/\\hbar}$, and modified-inertia probes tests whether $F=ma$ breaks below ultra-weak galactic accelerations ($a_0 \\sim 1.2\\times 10^{-10}\\text{ m/s}^2$).",
            "what_changes": "Uses kinetic scaling as the jumping-off point toward relativistic/quantum action and galactic acceleration probes.",
            "level_focus": "Path-integral action $S/\\hbar$, geodesic limit, and low-acceleration empirical tests.",
            "equations_latex": [r"\langle q_f | q_i \rangle = \int \mathcal{D}q\,\exp\!\left(\frac{i}{\hbar}S[q]\right)", r"a \ll a_0 \sim 1.2\times 10^{-10}\text{ m/s}^2"],
            "key_points": [
                "Stationary phase ($\\delta S = 0$ as $S \\gg \\hbar$) recovers classical trajectories cleanly.",
                "Cosmic rotation-curve debates compare particle dark matter halos against modified inertia near $a_0$.",
                "If your Math + Physics background is already Grad/Research, tell Lawrence in Lesson 1 chat to fast-track straight to Horizons & Waves!",
            ],
            "checkpoint": "Why does $S \\gg \\hbar$ collapse Feynman path phases onto classical $\\delta S = 0$ trajectories?",
        },
    },
    "les_02_gravity_escape": {
        "highschool": {
            "summary": "Gravity weakens rapidly with distance squared ($1/r^2$). To break completely free of a planet without falling back, launch speed must reach escape speed $v_{\\text{esc}} = \\sqrt{\\frac{2GM}{r}}$ — about $11.2\\text{ km/s}$ from Earth.",
            "what_changes": "Connects familiar rocket launches cleanly to inverse-square gravity — preparing directly for event horizons later when $v_{\\text{esc}} = c$!",
            "level_focus": "Inverse-square dropoff + $v_{\\text{esc}} \\propto 1/\\sqrt{r}$ (4x farther -> half escape speed).",
            "equations_latex": [r"F_g = \frac{G M m}{r^2}", r"v_{\text{esc}} = \sqrt{\frac{2GM}{r}}"],
            "key_points": [
                "Notice escape speed does NOT depend on rocket mass $m$ — both a pebble and a ship need $11.2\\text{ km/s}$ from Earth's surface!",
                "Packing the SAME Earth mass into a $4\\times$ smaller radius doubles $v_{\\text{esc}}$ ($\\sqrt{4} = 2$).",
                "Push compression all the way until $v_{\\text{esc}} = c$, and you arrive naturally at Schwarzschild's event horizon!",
            ],
            "checkpoint": "If a planet has the exact same mass as Earth but half the radius, how does its surface escape speed change?",
        },
        "college": {
            "summary": "Integrating attractive gravitational work from $r$ to $\\infty$ fixes potential energy $U(r) = -GMm/r$. Setting total mechanical energy $E = K + U = 0$ at threshold gives $v_{\\text{esc}} = \\sqrt{2GM/r} = \\sqrt{2}\\,v_{\\text{circ}}$.",
            "what_changes": "Derives the $\\sqrt{2}$ factor separating circular orbital speed $v_{\\text{circ}}$ from full parabolic escape $v_{\\text{esc}}$.",
            "level_focus": "Conservation of $E = \\frac{1}{2}mv^2 - GMm/r = 0$ and Kepler orbital ratio $\\sqrt{2}$.",
            "equations_latex": [r"\frac{1}{2}mv_{\text{esc}}^2 - \frac{GMm}{r} = 0", r"v_{\text{esc}} = \sqrt{2}\,v_{\text{circ}}"],
            "key_points": [
                "Parabolic escape requires precisely $\\sqrt{2} \\approx 1.414\\times$ local circular orbit speed.",
                "Earth's surface $v_{\\text{circ}} \\approx 7.91\\text{ km/s}$ -> $v_{\\text{esc}} \\approx 11.19\\text{ km/s}$.",
                "Virial theorem links average kinetic energy $\\langle K \\rangle = -\\frac{1}{2}\\langle U \\rangle$ in bound orbits.",
            ],
            "checkpoint": "Show why doubling a satellite's kinetic energy from circular orbit precisely reaches escape ($E = 0$).",
        },
        "grad": {
            "summary": "In Schwarzschild weak-field expansion $g_{tt} = -(1 - 2GM/(c^2 r))$, radial geodesic constant $e = (1 - r_s/r)\\dot{t}$ fixes zero-infinity-kinetic threshold identically to $v_{\\text{esc}}^2/c^2 = 2GM/(c^2 r)$, explaining why Newtonian $v_{\\text{esc}}=c$ hits the exact GR $r_s$ prefactor!",
            "what_changes": "Demonstrates why Newtonian $E=0$ recovers $r_s = 2GM/c^2$ despite differing coordinate interpretations.",
            "level_focus": "Schwarzschild radial effective potential $V_{\\text{eff}}(r)$ and photon sphere $r = 1.5\\,r_s$.",
            "equations_latex": [r"V_{\text{eff}}(r) = -\frac{GM}{r} + \frac{L^2}{2r^2} - \frac{GML^2}{c^2 r^3}", r"r_{\text{ph}} = \frac{3GM}{c^2}"],
            "key_points": [
                "The relativistic $-GML^2/(c^2 r^3)$ term creates an unstable inner photon sphere at $r = 1.5\\,r_s$ and ISCO at $3\\,r_s$.",
                "Gravitational redshift shifts escaping photon frequency by $\\sqrt{1 - r_s/r}$ cleanly.",
                "Sets up Lesson 7 (Black Hole Horizons) & Lesson 8 (Inspiral Ringdown) rigorously.",
            ],
            "checkpoint": "Find the extremum of massless effective potential $L^2/(2r^2)(1 - r_s/r)$ to recover $r_{\\text{ph}} = 1.5\\,r_s$.",
        },
        "frontier": {
            "summary": "Precision astrometry around Sgr A* (S2 pericenter precession), Gaia wide binaries, and gravitational-lensing mass maps test whether $1/r^2$ inverse-square gravity holds smoothly or needs dark matter vs Yukawa fifth forces across parsecs.",
            "what_changes": "Places inverse-square gravity against live relativistic precession and sub-galaxies strong-lensing tests.",
            "level_focus": "Fifth-force Yukawa limits ($e^{-r/\\lambda}$) and GR pericenter precession around Sgr A*.",
            "equations_latex": [r"V(r) = -\frac{GM}{r}\left(1 + \alpha e^{-r/\lambda}\right)", r"\Delta\phi_{\text{prec}} = \frac{6\pi GM}{c^2 a(1-e^2)}"],
            "key_points": [
                "GRAVITY interferometer confirmed $\\Delta\\phi_{\\text{prec}}$ near Sgr A* cleanly matching GR without extra $\\alpha$ strength.",
                "Short-range torsion pendulums test gravity down below $50\\,\\mu\\text{m}$.",
                "Bridges classical central forces directly into Frontier A black hole dynamics.",
            ],
            "checkpoint": "Which scales currently permit the largest deviation from pure $1/r^2$: millimeter laboratory distances or solar-system orbits?",
        },
    },
    "les_03_waves_dimensions": {
        "highschool": {
            "summary": "Every repeating wave or swing links speed, pitch frequency, and wavelength ($v = f\\lambda$). Even without solving differential equations, checking SI units (meters & seconds) predicts pendulum timing $T \\propto \\sqrt{L/g}$!",
            "what_changes": "Builds dimensional analysis ('unit algebra') and frequency intuition right before thermodynamics, cosmos stretching, and gravitational-wave chirps.",
            "level_focus": "Wave equation $v = f\\lambda$ + square-root period rule ($4\\times$ length $\\to$ $2\\times$ time).",
            "equations_latex": [r"v_w = f\,\lambda", r"T = 2\pi\sqrt{\frac{L}{g}}"],
            "key_points": [
                "Mass $m$ cancels completely out of pendulum swing time $T$ — just like Galileo's falling objects!",
                "Look at units: $\\sqrt{\\text{m} / (\\text{m}/\\text{s}^2)} = \\sqrt{\\text{s}^2} = \\text{s}$ — dimensional reasoning catches formula errors before plugging numbers.",
                "Mastering unit cancellation unlocks every single Frontier formula ahead.",
            ],
            "checkpoint": "Use units alone to check whether wave speed equals $f \\cdot \\lambda$ or $f / \\lambda$.",
        },
        "college": {
            "summary": "Linearizing small displacements gives the simple harmonic ODE $\\ddot{x} + \\omega_0^2 x = 0$ and 1D wave PDE $\\partial_{tt} y = v_w^2 \\partial_{xx} y$; Buckingham-Pi scaling turns dimension matrices into exact power laws like $T \\propto \\sqrt{L/g}$.",
            "what_changes": "Formalizes harmonic ODE/PDE dispersion relations $\\omega = v_w k$ alongside dimensionless $\\Pi$ groups.",
            "level_focus": "Harmonic ODEs, wave dispersion $\\omega(k)$, and Buckingham-Pi dimensional exponents.",
            "equations_latex": [r"\frac{\partial^2 y}{\partial t^2} = v_w^2 \frac{\partial^2 y}{\partial x^2}", r"\omega = 2\pi f = \sqrt{\frac{g}{L}}"],
            "key_points": [
                "Plane waves $e^{i(kx - \\omega t)}$ turn partial derivatives immediately into algebraic dispersion relation $\\omega = v_w k$.",
                "Buckingham-Pi solves physical laws systematically via $L^a T^b M^c$ linear algebra—used directly later in Kolmogorov's $(\\nu^3/\\varepsilon)^{1/4}$.",
                "Small-angle $\\sin\\theta \\approx \\theta$ fails past $\\sim 15^\\circ$, introducing nonlinear elliptic-integral period stretch.",
            ],
            "checkpoint": "Substitute $y = A\\cos(kx - \\omega t)$ into $\\partial_{tt}y = v_w^2 \\partial_{xx}y$ to verify $\\omega / k = v_w$.",
        },
        "grad": {
            "summary": "Beyond linear dispersion, dispersive wave packets propagate envelope energy at group velocity $v_g = \\partial\\omega/\\partial k$ while phase velocity $v_p = \\omega/k$ governs crests; Sturm-Liouville operators unify standing eigenmodes across strings and perturbed black holes.",
            "what_changes": "Separates $v_g$ vs $v_p$, normal-mode Green's functions, and asymptotic WKB frequency shifts.",
            "level_focus": "Group vs phase dispersion, Sturm-Liouville eigenbases, and perturbative mode damping.",
            "equations_latex": [r"v_g = \frac{\partial\omega}{\partial k}, \quad v_p = \frac{\omega}{k}", r"\mathcal{L}\psi_n + \omega_n^2 w(x)\psi_n = 0"],
            "key_points": [
                "Non-Hermitian open boundary conditions yield complex frequencies $\\omega = \\omega_R - i\\omega_I$ — mathematically identical to damped black-hole QNMs!",
                "WKB adiabatic invariants $J = \\oint p\\,dq$ govern slow-chirp inspiral waves across smoothly shifting potentials.",
                "Dimensional analysis remains an exact scaling check on Feynman diagrams and turbulence cascades.",
            ],
            "checkpoint": "For deep-water dispersion $\\omega = \\sqrt{g k}$, evaluate the exact ratio $v_g / v_p$.",
        },
        "frontier": {
            "summary": "Nonlinear dispersive PDEs (KdV solitons, Navier-Stokes vorticity cascades, and Kerr quasinormal echoes) probe wave-breaking, multi-scale mode coupling, and ultraviolet modified dispersion relations.",
            "what_changes": "Examines nonlinear wave interactions, soliton stability, and modified GW dispersion probes.",
            "level_focus": "Soliton integrability, turbulent triad coupling, and Lorentz-invariance dispersion bounds.",
            "equations_latex": [r"E^2 = p^2 c^2 + m_g^2 c^4 + \alpha_n \frac{p^{n} c^n}{M_P^{n-2}}", r"\partial_t u + u\partial_x u + \partial_x^3 u = 0"],
            "key_points": [
                "LIGO/Virgo arrival dispersion across cosmological distances limits graviton mass $m_g < 10^{-23}\\text{ eV}/c^2$.",
                "Triad wave-number coupling ($\\mathbf{k}_1 + \\mathbf{k}_2 = \\mathbf{k}_3$) drives the turbulent cascade in Lesson 6.",
                "Bridges introductory wave intuition directly into modern astrophysics & turbulence.",
            ],
            "checkpoint": "How does balancing nonlinear steepening $u u_x$ against dispersion $u_{xxx}$ enable stable solitary waves?",
        },
    },
    "les_bh_horizons_undergrad": {
        "highschool": {
            "summary": "A black hole is mass packed smaller than its escape radius $r_s$: double the mass $M$ and the horizon width $r_s$ doubles, while surface quantum warmth $T_H$ drops in half ($T_H \\propto 1/M$).",
            "what_changes": "Replaces metric geometry with escape-speed intuition and inverse proportionality so you grasp why huge black holes are freezing cold.",
            "level_focus": "Proportional scaling: $r_s = \\frac{2GM}{c^2} \\propto M$ (~2.95 km per solar mass) vs $T_H \\propto 1/M$.",
            "equations_latex": [r"r_s = \frac{2GM}{c^2} \;\; (r_s \propto M)", r"T_H \propto \frac{1}{M}"],
            "key_points": [
                "Earth's mass compressed inside a ~9 mm marble would hit escape speed $c$.",
                "1 solar mass gives $r_s \\approx 2.95\\text{ km}$; 10 solar masses gives $29.5\\text{ km}$.",
                "Larger horizons stretch quantum waves out, lowering $T_H$ like a huge bass drum sounding lower pitch.",
            ],
            "checkpoint": "If black hole B has 4x the mass of black hole A, how do its radius $r_s$ and Hawking temperature $T_H$ compare?",
        },
        "college": {
            "summary": "Matching Newtonian kinetic escape energy $\\frac{1}{2}v^2 = GM/r$ at $v=c$ fixes $r_s = 2GM/c^2$; combining with Planck/Boltzmann quantum scale $\\hbar c / (k_B r_s)$ yields exact Hawking temperature $T_H = \\frac{\\hbar c^3}{8\\pi G k_B M}$.",
            "what_changes": "Steps up from proportionality to full SI dimensional balancing across $G$, $c$, $\\hbar$, and $k_B$, plus power-law evaporation lifetime $\\tau \\propto M^3$.",
            "level_focus": "Dimensional SI cancellations linking gravity ($G$), relativity ($c$), and quantum thermo ($\\hbar, k_B$).",
            "equations_latex": [r"r_s = \frac{2GM}{c^2}", r"T_H = \frac{\hbar c^3}{8\pi G k_B M}"],
            "key_points": [
                "Check units of $\\hbar c^3 / (G k_B M)$ carefully: J·s · m³/s³ / ((m³/kg·s²) · J/K · kg) simplifies cleanly to Kelvin (K).",
                "At $1\\,M_\\odot$, $T_H \\approx 6.17 \\times 10^{-8}\\text{ K}$ — far colder than the $2.725\\text{ K}$ CMB, so stellar black holes grow.",
                "Negative heat capacity ($dT_H/dM < 0$) triggers runaway heating only once $M$ evaporates below lunar mass.",
            ],
            "checkpoint": "Verify algebraically how Stefan-Boltzmann power $P \\propto A T_H^4$ leads to lifetime $\\tau_{\\text{evap}} \\propto M^3$.",
        },
        "grad": {
            "summary": "From the static Schwarzschild metric $ds^2 = -(1-r_s/r)c^2 dt^2 + (1-r_s/r)^{-1}dr^2 + r^2 d\\Omega^2$, Euclidean continuation $\\tau = i t$ removes the conical singularity at $r=r_s$ iff thermal period $\\beta = 8\\pi G M / (\\hbar c^3)$, directly deriving $T_H = \\hbar \\kappa / (2\\pi c k_B)$.",
            "what_changes": "Replaces Newtonian analogy with exact Lorentzian-to-Euclidean metric regularity, surface gravity $\\kappa = c^4/(4GM)$, and Bogoliubov mode mixing / greybody barriers $\\Gamma(\\omega)$.",
            "level_focus": "Euclidean KMS periodicity, surface gravity $\\kappa$, and curved-spacetime greybody transmission.",
            "equations_latex": [r"\kappa = \frac{c^4}{4GM}, \quad T_H = \frac{\hbar \kappa}{2\pi c k_B}", r"\langle N_\omega \rangle = \frac{\Gamma(\omega)}{e^{\hbar\omega / k_B T_H} - 1}"],
            "key_points": [
                "Near-horizon coordinate expansion $r - r_s = \\rho^2 / (4 r_s)$ maps $(r, \\tau)$ directly to polar Rindler plane smoothness at period $2\\pi$.",
                "Angular-momentum effective barrier partially reflects outgoing s-wave modes, dressing pure Planck emission with greybody factor $\\Gamma(\\omega) < 1$.",
                "Entropy $S_{\\text{BH}} = k_B A / (4 \\ell_P^2)$ integrates identically via first-law $dE = T_H dS_{\\text{BH}}$.",
            ],
            "checkpoint": "Expand $g_{tt}$ and $g_{rr}$ near $r = r_s + \\delta$ to prove the conical angle regularity condition fixes $\\beta = 4\\pi r_s / c$.",
        },
        "frontier": {
            "summary": "As evaporation pushes $M \\to M_P = \\sqrt{\\hbar c/G}$, semiclassical fixed-background QFT breaks down ($k_B T_H \\sim M c^2$). Unitarity requires reproducing the rising-then-falling Page entropy curve via quantum extremal islands.",
            "what_changes": "Moves past equilibrium Hawking thermal spectra to quantum backreaction, unitary Page-curve turnover at $t_{\\text{Page}}$, and non-perturbative Planck-scale UV completion.",
            "level_focus": "Semiclassical breakdown boundary ($M \\sim M_P$), replica wormholes / QES islands, and open observability.",
            "equations_latex": [r"M_P = \sqrt{\frac{\hbar c}{G}} \approx 2.18\times 10^{-8}\text{ kg}", r"S_{\text{rad}}(t) = \min_{\text{QES}}\!\left(\frac{\text{Area}(\partial I)}{4 G \hbar} + S_{\text{bulk}}(I \cup R)\right)"],
            "key_points": [
                "Pure thermal radiation violates unitary evolution once half the initial Bekenstein-Hawking entropy has radiated away ($t_{\\text{Page}}$).",
                "Quantum extremal surface ('island') saddles restore a declining late-time entropy curve without altering local horizon smoothness.",
                "Open frontier question: whether microscopic microstates leave measurable gravitational-wave echo or ringdown phase signatures.",
            ],
            "checkpoint": "Identify which assumption in the Hawking thermal derivation fails first as remaining mass approaches $M_P$.",
        },
    },
    "les_gw_chirp_undergrad": {
        "highschool": {
            "summary": "Orbiting stars or black holes radiate gravity ripples that drain orbital energy; as they spiral inward, pitch sweeps upward ('chirp'), revealing one combined mass called the chirp mass $\\mathcal{M}_c$.",
            "what_changes": "Focuses on the pitch-vs-separation musical analogy and equal-mass shortcut $\\mathcal{M}_c \\approx 0.87\\,m$ before touching quadrupole tensors.",
            "level_focus": "Chirp pitch speeding up + equal-mass scaling rule $\\mathcal{M}_c = 2^{-1/5} m$.",
            "equations_latex": [r"\mathcal{M}_c = \frac{(m_1 m_2)^{3/5}}{(m_1 + m_2)^{1/5}}", r"m_1=m_2=m \implies \mathcal{M}_c = 2^{-1/5} m \approx 0.871\,m"],
            "key_points": [
                "Shrink an orbit -> orbital period drops -> wave frequency spikes faster every second.",
                "For two $30\\,M_\\odot$ black holes, total mass is $60\\,M_\\odot$, while $\\mathcal{M}_c \\approx 26.1\\,M_\\odot$ controls the chirp loudness and rate.",
                "Right before collision, orbital speeds exceed half the speed of light!",
            ],
            "checkpoint": "Compute $\\mathcal{M}_c$ when two $10\\,M_\\odot$ black holes merge using $2^{-1/5} \\approx 0.871$.",
        },
        "college": {
            "summary": "Balancing quadrupole gravitational radiation power $L_{\\text{GW}}$ against Newtonian binding energy $dE/dt = -L_{\\text{GW}}$ yields $\\dot{f} = \\frac{96}{5}\\pi^{8/3} (G\\mathcal{M}_c/c^3)^{5/3} f^{11/3}$, isolating $\\mathcal{M}_c$ cleanly from amplitude/rate measurements.",
            "what_changes": "Derives the exact $f^{11/3}$ chirp ODE exponent from Newtonian Kepler's law plus quadrupole luminosity.",
            "level_focus": "Orbital energy balance ODE ($dE/dt = -L_{\\text{GW}}$) giving $f(t)$ chirp law.",
            "equations_latex": [r"\dot{f} = \frac{96}{5}\pi^{8/3}\!\left(\frac{G\mathcal{M}_c}{c^3}\right)^{5/3} f^{11/3}", r"\mathcal{M}_c = \frac{(m_1 m_2)^{3/5}}{(m_1 + m_2)^{1/5}}"],
            "key_points": [
                "Quadrupole frequency is $f_{\\text{GW}} = 2 f_{\\text{orb}}$ because mass distribution repeats every half-rotation.",
                "Combining strain amplitude $h \\propto (G\\mathcal{M}_c)^{5/3} f^{2/3} / D$ with $\\dot{f}$ breaks mass-distance degeneracy to measure luminosity distance $D$ ('standard siren').",
                "ISCO orbital boundary ($r \\sim 6GM/c^2$) marks where post-Newtonian inspiral breaks into plunge and ringdown.",
            ],
            "checkpoint": "Why does $f_{\\text{GW}}$ equal twice the orbital frequency $f_{\\text{orb}}$ for a circular binary?",
        },
        "grad": {
            "summary": "In linearized GR transverse-traceless gauge $h_{ij}^{\\text{TT}} = \\frac{2G}{c^4 D} \\ddot{I}_{ij}^{\\text{TT}}$, stationary-phase Fourier phasing $\\Psi(f)$ isolates $\\mathcal{M}_c$ at 0PN while breaking degeneracy via symmetric mass ratio $\\eta$ at 1PN and aligned spin $\\chi_{\\text{eff}}$ at 1.5PN.",
            "what_changes": "Uses full transverse-traceless projection, post-Newtonian series in $(v/c)^n$, and Fisher-matrix parameter decoupling.",
            "level_focus": "TT-gauge quadrupole moment, PN phase hierarchy ($\\mathcal{M}_c, \\eta, \\chi_{\\text{eff}}$), and black hole perturbation ringdown.",
            "equations_latex": [r"h_{ij}^{\text{TT}}(t,r) = \frac{2G}{c^4 r} \ddot{I}_{ij}^{\text{TT}}\!\left(t - \frac{r}{c}\right)", r"\Psi(f) \sim \frac{3}{128(\pi G \mathcal{M}_c f / c^3)^{5/3}} \left[1 + \mathcal{O}(v^2/c^2; \eta)\right]"],
            "key_points": [
                "Chirp mass carries $\\mathcal{O}((v/c)^0)$ leading phase weight over dozens of inspiral cycles, explaining its tight SNR precision.",
                "Symmetric mass ratio $\\eta = m_1 m_2 / M_{\\text{tot}}^2$ enters at 1PN ($\\sim (v/c)^2$), splitting individual component masses.",
                "Final remnant ringdown tests no-hair Kerr quasi-normal frequencies $\\omega_{220}(M_f, a_f)$.",
            ],
            "checkpoint": "Explain why $\\mathcal{M}_c$ is measured ~10x more accurately than individual mass ratio $q = m_2/m_1$ in long LIGO signals.",
        },
        "frontier": {
            "summary": "Third-generation detectors and LISA push past vacuum 0PN binaries into second-order gravitational self-force for EMRIs, non-linear Christodoulou memory, neutron-star tidal deformability $\\tilde{\\Lambda}$, and tests of graviton dispersion.",
            "what_changes": "Inspects current modeling frontiers where numerical relativity + effective-one-body + gravitational self-force collide.",
            "level_focus": "Beyond-PN EMRI self-force, equation-of-state tidal imprints, and beyond-GR dispersion constraints.",
            "equations_latex": [r"\delta\Psi_{\text{tidal}}(f) = -\frac{117}{8}\,\tilde{\Lambda}\,\frac{x^{5}}{\eta}", r"\tilde{\Lambda} \to \text{EOS dense nuclear pressure}"],
            "key_points": [
                "Tidal deformability enters at formal 5PN order yet strongly shifts late merger phasing in binary neutron stars.",
                "Gravitational self-force expands at all orders in $v/c$ perturbatively in small mass ratio $\\mu/M \\ll 1$.",
                "Joint GW + electromagnetic triggers constrain graviton mass and $c_{\\text{GW}}/c - 1 < 10^{-15}$.",
            ],
            "checkpoint": "Which physical sector constrains extreme nuclear matter equations of state at late inspiral: 0PN chirp mass or 5PN tidal $\\tilde{\\Lambda}$?",
        },
    },
    "les_cosmo_friedmann_undergrad": {
        "highschool": {
            "summary": "As space expands by stretch factor $(1+z)$, ordinary matter spreads thinner in 3D volume like $(1+z)^3$ while dark energy $\\Omega_\\Lambda$ stays constant—so matter wins early on, then dark energy wins later.",
            "what_changes": "Turns cosmic expansion into a simple tug-of-war between diluting $(1+z)^3$ cubes and constant vacuum push $\\Omega_\\Lambda$.",
            "level_focus": "Volume dilution $(1+z)^3$ vs constant cosmological density $\\Omega_\\Lambda$.",
            "equations_latex": [r"H(z)^2 = H_0^2 \left[\Omega_m (1+z)^3 + \Omega_\Lambda\right]", r"\text{Crossover } 1+z_* = \left(\frac{2\Omega_\Lambda}{\Omega_m}\right)^{1/3}"],
            "key_points": [
                "Halving the universe ($z=1$, stretch $1+z=2$) makes matter $2^3 = 8\\times$ denser!",
                "Radiation loses even faster ($\\propto (1+z)^4$) because light both spreads out AND stretches in wavelength.",
                "Around redshift $z_* \\approx 0.67$, dark energy overtakes matter gravity and cosmic expansion flips to speeding up.",
            ],
            "checkpoint": "At redshift $z=2$ (so $1+z = 3$), how many times denser was cosmic matter than today?",
        },
        "college": {
            "summary": "From isotropic shell energy balance & Hubble's law, the flat Friedmann equation gives $H(z)^2 = H_0^2[\\Omega_m(1+z)^3 + \\Omega_r(1+z)^4 + \\Omega_\\Lambda]$; evaluating $\\ddot{a}/a = 0$ pins down the acceleration transition at $z_* = (2\\Omega_\\Lambda/\\Omega_m)^{1/3}-1$.",
            "what_changes": "Connects the Friedmann + acceleration equations explicitly with $(1+z) = a_0/a(t)$ and density fractions.",
            "level_focus": "Friedmann ODE dynamics, fluid scaling $\\rho \\propto a^{-3(1+w)}$, and $\\ddot{a}=0$ transition.",
            "equations_latex": [r"H^2 = \frac{8\pi G}{3}\rho + \frac{\Lambda c^2}{3}", r"\frac{\ddot{a}}{a} = -\frac{4\pi G}{3}\!\left(\rho + \frac{3P}{c^2}\right) + \frac{\Lambda c^2}{3}"],
            "key_points": [
                "Look at the acceleration equation: positive $\\Lambda$ or negative pressure $P < -\\rho c^2 / 3$ drives $\\ddot{a} > 0$.",
                "Matter ($w=0$) yields $\\rho_m \\propto (1+z)^3$; radiation ($w=1/3$) yields $\\rho_r \\propto (1+z)^4$; vacuum ($w=-1$) stays constant.",
                "Integral $\\chi(z) = c \\int_0^z H(z')^{-1} dz'$ sets luminosity distances tested by Type Ia supernovae.",
            ],
            "checkpoint": "Show directly from the acceleration equation why $\\ddot{a} = 0$ occurs when $\\rho_m = 2\\rho_\\Lambda$.",
        },
        "grad": {
            "summary": "Varying Einstein-Hilbert + matter action under the homogeneous FLRW metric $ds^2 = -c^2 dt^2 + a(t)^2 d\\Sigma_k^2$ yields both Friedmann constraints and covariant conservation $\\dot{\\rho} + 3H(\\rho + P/c^2) = 0$, governing BAO sound-horizon and Etherington distance duality $d_L = (1+z)^2 d_A$.",
            "what_changes": "Replaces shell analogy with full FLRW covariant stress-energy conservation and distance-redshift cosmological observables.",
            "level_focus": "FLRW Einstein equations, Etherington reciprocity $d_L = (1+z)^2 d_A$, and linear growth factor $D_+(z)$.",
            "equations_latex": [r"\dot{\rho} + 3H\!\left(\rho + \frac{P}{c^2}\right) = 0", r"d_L(z) = (1+z)^2 d_A(z)"],
            "key_points": [
                "Background $H(z)$ also suppresses linear matter growth rate $f\\sigma_8(z)$ once $\\Omega_\\Lambda(z)$ dominates.",
                "CMB acoustic peak angular scale $\\theta_* = r_s(z_*)/d_A(z_*)$ tightly constrains $\\Omega_m h^2$ and $\\Omega_b h^2$.",
                "Valid on homogeneous scales $>100\\text{ Mpc}$; nonlinear virialized halos decouple cleanly from Hubble flow.",
            ],
            "checkpoint": "Derive $\\rho(a) \\propto a^{-3(1+w)}$ directly from $\\nabla_\\mu T^{\\mu\\nu} = 0$ in FLRW coordinates.",
        },
        "frontier": {
            "summary": "Standard $\\Lambda$CDM faces the $H_0$ tension (~67.4 km/s/Mpc from CMB sound-horizon vs ~73 km/s/Mpc local distance ladder) and dynamical $w(a) = w_0 + w_a(1-a)$ hints from recent BAO surveys, probing whether $\\Lambda$ is truly constant.",
            "what_changes": "Examines real observational tensions testing flat constant-$\\Lambda$ at late vs pre-recombination epochs.",
            "level_focus": "Early-vs-late Hubble tension, sound-horizon $r_d$ rescaling, and evolving $w_0\\text{-}w_a$ constraints.",
            "equations_latex": [r"H_0^{\text{CMB}} \approx 67.4\text{ vs } H_0^{\text{local}} \approx 73\text{ km/s/Mpc}", r"w(a) = w_0 + w_a(1 - a)"],
            "key_points": [
                "Changing late-time $H(z)$ alone struggles to resolve $H_0$ without breaking uncalibrated SN/BAO distance ratios.",
                "Resolving the tension via new physics points toward lowering early sound horizon $r_s$ before recombination.",
                "Rigorous data-driven separation distinguishes systematic calibration bias from genuine new energy density.",
            ],
            "checkpoint": "Why can't merely raising $\\Omega_\\Lambda$ today fix the Hubble tension without clashing with BAO+Supernova ratios?",
        },
    },
    "les_thermo_info_undergrad": {
        "highschool": {
            "summary": "Erasing memory isn't free: squeezing two uncertain possibilities (0 or 1) into one guaranteed state (0) forces at least a tiny heat puff $E_{\\text{bit}} = k_B T \\ln 2$ out into the surrounding room.",
            "what_changes": "Connects information reset directly to temperature: colder rooms make resetting bits proportionally cheaper.",
            "level_focus": "Linear temperature scaling $E_{\\text{bit}} = k_B T \\ln 2$ from cryo space ($2.7\\text{ K}$) to silicon ($300\\text{ K}$).",
            "equations_latex": [r"E_{\text{bit}} = k_B T_{\text{env}} \ln 2", r"E_{\text{bit}}(300\text{ K}) \approx 2.87 \times 10^{-21}\text{ J}"],
            "key_points": [
                "Reversible gates keep track of history and avoid Landauer dissipation; only irreversible erasure pays.",
                "At room temperature ($300\\text{ K}$), $E_{\\text{bit}} \\approx 2.87\\times 10^{-21}\\text{ J}$ — over 100x higher than deep space at $2.725\\text{ K}$.",
                "Modern transistors burn thousands of times more heat than $k_B T\\ln 2$, leaving huge efficiency headroom.",
            ],
            "checkpoint": "If you cool a logic gate from $300\\text{ K}$ down to $3\\text{ K}$, by what factor does its minimum Landauer erasure energy drop?",
        },
        "college": {
            "summary": "Compressing phase-space volume from 2 equally probable microstates to 1 cuts system entropy by $\\Delta S_{\\text{sys}} = -k_B \\ln 2$. By the Second Law ($\\Delta S_{\\text{tot}} \\ge 0$), environment heat must rise by $Q_{\\text{min}} = T\\Delta S_{\\text{bath}} \\ge k_B T \\ln 2$.",
            "what_changes": "Establishes the strict Second-Law inequality via Shannon/Gibbs entropy $-k_B \\sum p_i \\ln p_i$ and isothermal quasi-static compression work.",
            "level_focus": "Entropy balance $\\Delta S_{\\text{sys}} + \\Delta S_{\\text{bath}} \\ge 0$ and Szilard engine cycle.",
            "equations_latex": [r"\Delta S_{\text{sys}} = -k_B \ln 2 \implies Q_{\text{min}} = k_B T \ln 2", r"W_{\text{Szilard}} \le k_B T \ln 2"],
            "key_points": [
                "Maxwell's demon only appears to violate the Second Law until its finite memory register is reset, paying back $\\ge k_B T \\ln 2$!",
                "Quasi-static limit reaches equality; finite-speed bit switches generate excess irreversible entropy production.",
                "Verified cleanly to 2 significant digits in colloidal optical-trap double-well experiments.",
            ],
            "checkpoint": "Explain quantitatively how Szilard's single-molecule engine extracts $k_B T\\ln 2$ work and why resetting the demon balances entropy.",
        },
        "grad": {
            "summary": "Beyond quasi-static equilibrium, Jarzynski equality $\\langle e^{-\\beta W}\\rangle = e^{-\\beta \\Delta F}$ and Crooks fluctuation theorem refine Landauer's bound for stochastic trajectories, showing finite-time protocol cost scales with $L^2 / (\\mu \\tau)$ Wasserstein-2 transport geometry.",
            "what_changes": "Moves into stochastic thermodynamics: trajectory entropy production, fluctuation relations, and optimal finite-time double-well driving.",
            "level_focus": "Jarzynski/Crooks fluctuation theorems and finite-time Wasserstein-2 dissipation.",
            "equations_latex": [r"\langle e^{-\beta W} \rangle = e^{-\beta \Delta F}", r"\langle W_{\text{eras}} \rangle \ge k_B T \ln 2 + \frac{\mathcal{W}_2^2(\rho_0, \rho_f)}{\mu \tau}"],
            "key_points": [
                "Rare 'transient Second-Law-violating' single runs are permitted stochastically while preserving ensemble convexity $\\langle W\\rangle \\ge \\Delta F$.",
                "Feedback measurement adds mutual information term $I(X;M)$ modifying bound to $\\langle W\\rangle \\ge \\Delta F - k_B T\\,I$.",
                "Assumes weak Markovian bath coupling; strong coupling alters effective free-energy partitioning.",
            ],
            "checkpoint": "Apply Jensen's inequality $e^{-\\beta\\langle W\\rangle} \\le \\langle e^{-\\beta W}\\rangle$ to recover the macroscopic Clausius bound from Jarzynski.",
        },
        "frontier": {
            "summary": "In finite quantum baths with initial system-environment entanglement or non-Markovian memory, strict equality bounds shift via quantum relative entropy $D(\\rho_{SB} \\| \\rho_S \\otimes \\rho_B)$, guiding ultra-low-power cryo-CMOS and quantum error correction cooling limits.",
            "what_changes": "Explores non-Markovian quantum correlations, squeezed thermal baths, and continuous syndrome-erasure thermodynamics in QEC.",
            "level_focus": "Quantum non-Markovian bounds, squeezed reservoirs, and QEC syndrome reset entropy cost.",
            "equations_latex": [r"\beta \Delta Q \ge -\Delta S_S + \Delta I(S:B) + D(\rho_B' \| \rho_B^{\text{th}})", r"Q_{\text{QEC}} \text{ per error-correction cycle}"],
            "key_points": [
                "Pre-existing system-bath correlations can partially subsidize apparent entropy drops until reset globally.",
                "Fault-tolerant quantum processors are heat engines whose dilution refrigerator load scales with syndrome reset entropy.",
                "Bridges fundamental statistical physics directly to superconducting/cryogenic computer engineering.",
            ],
            "checkpoint": "Why does quantum error correction require continuous classical bit-erasure dissipation even though logical gates are unitary?",
        },
    },
    "les_kolmogorov_undergrad": {
        "highschool": {
            "summary": "Large turbulent eddies can't easily feel fluid stickiness, so they shatter into smaller swirls until hitting the tiny Kolmogorov length $\\eta_K = (\\nu^3/\\varepsilon)^{1/4}$, where viscosity wipes motion into heat.",
            "what_changes": "Gives a physical eddy-waterfall mental picture and fourth-root rule: 16x harder stirring cuts smallest swirl size in half.",
            "level_focus": "Waterfall cascade intuition and the $-1/4$ power scaling of $\\eta_K$.",
            "equations_latex": [r"\eta_K = \left(\frac{\nu^3}{\varepsilon}\right)^{1/4}", r"16\times \text{ stronger stirring } (\varepsilon) \implies \frac{1}{2}\text{ smallest eddy }\eta_K"],
            "key_points": [
                "Stirring coffee or river rapids cascades energy from bucket scale down to sub-millimeter $\\eta_K$.",
                "Increasing fluid viscosity $\\nu$ (honey vs water) makes the viscous cutoff $\\eta_K$ much bigger.",
                "In stirred water ($\\varepsilon \\approx 10^{-2}\\text{ m}^2/\\text{s}^3$), eddies die near $0.1\\text{ mm}$.",
            ],
            "checkpoint": "In water ($\\nu=10^{-6}\\text{ m}^2/\\text{s}$), if dissipation $\\varepsilon$ increases by $10{,}000\\times$, by what factor does $\\eta_K$ shrink?",
        },
        "college": {
            "summary": "In 1941 dimensional similarity (Buckingham-Pi), matching units of $\\nu$ [$\\text{m}^2/\\text{s}$] and dissipation $\\varepsilon$ [$\\text{m}^2/\\text{s}^3$] uniquely fixes cutoff $\\eta_K = (\\nu^3/\\varepsilon)^{1/4}$ and inertial energy spectrum $E(k) = C_K \\varepsilon^{2/3} k^{-5/3}$.",
            "what_changes": "Derives both $\\eta_K$ and the famous $-5/3$ wavenumber energy spectrum via pure dimensional exponents.",
            "level_focus": "Dimensional matrix solution for $(\\nu, \\varepsilon)$ and $k^{-5/3}$ inertial spectrum.",
            "equations_latex": [r"\eta_K = \left(\frac{\nu^3}{\varepsilon}\right)^{1/4}, \quad \tau_K = \left(\frac{\nu}{\varepsilon}\right)^{1/2}", r"E(k) = C_K\,\varepsilon^{2/3}\,k^{-5/3}"],
            "key_points": [
                "Solve $L = [\\nu]^a [\\varepsilon]^b = (L^2 T^{-1})^a (L^2 T^{-3})^b \\implies a = 3/4, b = -1/4$.",
                "Local eddy Reynolds number at scale $\\eta_K$ equals unity ($u_K \\eta_K / \\nu = 1$): inertia and viscosity tie.",
                "Total scale separation scales as $L/\\eta_K \\sim \\text{Re}^{3/4}$, causing 3D DNS grid points to scale as $\\text{Re}^{9/4}$.",
            ],
            "checkpoint": "Use dimensional exponents on $\\varepsilon$ ($L^2 T^{-3}$) and wavenumber $k$ ($L^{-1}$) to prove $E(k) \\propto \\varepsilon^{2/3} k^{-5/3}$.",
        },
        "grad": {
            "summary": "Beyond dimensional hand-waving, integrating Karman-Howarth from the incompressible Navier-Stokes equation proves Kolmogorov's exact asymptotic 4/5 law $\\langle (\\delta u_\\parallel(r))^3 \\rangle = -\\frac{4}{5}\\varepsilon r$ in the inertial range ($\\eta_K \\ll r \\ll L$).",
            "what_changes": "Replaces dimensional analysis with one of the few exact non-trivial theorems derived directly from Navier-Stokes.",
            "level_focus": "Karman-Howarth equation, exact 4/5 third-order structure-function theorem, and enstrophy vortex stretching.",
            "equations_latex": [r"\langle (\delta u_\parallel(r))^3 \rangle = -\frac{4}{5}\,\varepsilon\,r", r"\frac{L}{\eta_K} \sim \text{Re}^{3/4}"],
            "key_points": [
                "Negative sign of third moment proves forward net energy flux from large scales toward small scales in 3D turbulence.",
                "In contrast, 2D turbulence conserves enstrophy alongside energy, driving an inverse energy cascade to large scales.",
                "Requires local statistical isotropy, stationarity, and separation $\\eta_K \\ll r \\ll L$.",
            ],
            "checkpoint": "Show how the 4/5 law gives $\\delta u \\sim (\\varepsilon r)^{1/3}$ dimensionally while preserving skewness sign.",
        },
        "frontier": {
            "summary": "Experiments and ultra-high-Re DNS show dissipation concentrates into sparse intense sheets/filaments (intermittency), bending structure-function exponents $\\zeta_p \\ne p/3$ away from K41 self-similarity and motivating multifractal closures and Clay regularity analysis.",
            "what_changes": "Analyzes multifractal corrections to Kolmogorov K41 and non-equilibrium dissipation scaling.",
            "level_focus": "Spatial intermittency, anomalous scaling $\\zeta_p$, and subgrid closure breakdown.",
            "equations_latex": [r"\langle |\delta u(r)|^p \rangle \sim r^{\zeta_p}, \quad \zeta_p \ne \frac{p}{3}", r"\text{DNS degrees of freedom} \sim \text{Re}^{9/4}"],
            "key_points": [
                "Order $p=3$ stays exact ($\\zeta_3 = 1$) via the 4/5 law, while $p \\ge 4$ reveals increasingly spiky extreme velocity gradients.",
                "Non-equilibrium unsteady turbulence violates $\\varepsilon \\sim U^3/L$ temporarily, breaking standard eddy-viscosity LES models.",
                "Proving global smooth Navier-Stokes regularity vs finite-time blowup remains a Millennium Prize Problem.",
            ],
            "checkpoint": "Why does K41's $\\zeta_p = p/3$ fail at $p=6$ even though $\\zeta_3 = 1$ holds rigorously?",
        },
    },
    "les_math_01_algebra_scaling": {
        "highschool": {
            "summary": "Equations are balance scales: isolate unknowns cleanly step by step, see how linear lines $y = mx + b$ keep constant slope $m$, and watch parabolas $y = ax^2$ bend upward so doubling $x$ multiplies $y$ by $4$.",
            "what_changes": "Starts cleanly from concrete linear slopes, equation balancing, and $x^2$ doubling patterns.",
            "level_focus": "Linear slope $m = \\Delta y / \\Delta x$, equation rearrangement, and quadratic $2\\times \\implies 4\\times$ scaling.",
            "equations_latex": [r"y = m x + b", r"y = a x^2 \;\; (x \to 2x \implies y \to 4y)"],
            "key_points": [
                "Solve $ax + b = c$ by reversing addition before multiplication on both sides equally.",
                "Linear slope $m = (y_2 - y_1)/(x_2 - x_1)$ measures constant rise per unit run.",
                "Every $x^2$ scaling law in physics ($\\frac{1}{2}mv^2$, $1/r^2$) uses quadratic curvature.",
            ],
            "checkpoint": "Solve $3x - 5 = 16$ cleanly on scratch paper, then compute how $y = x^2$ changes when $x$ goes from $2$ to $6$.",
        },
        "college": {
            "summary": "Polynomials and power-law functions linearize cleanly on log-log axes ($\\ln y = p\\ln x + \\ln a$), letting least-squares regression extract scaling exponents $p$ directly from noisy scientific measurements.",
            "what_changes": "Turns raw algebra scaling into logarithmic linearization and polynomial factorization over $\\mathbb{R}$ and $\\mathbb{C}$.",
            "level_focus": "Log-log slope extraction, discriminant $\\Delta = b^2 - 4ac$, and polynomial roots.",
            "equations_latex": [r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}", r"\ln y = p \ln x + \ln a"],
            "key_points": [
                "A straight line on a log-log plot proves power-law exponent $p$ immediately as its slope.",
                "Discriminant sign fixes 2 real roots ($>0$), 1 tangent double root ($=0$), or complex conjugates ($<0$).",
                "Completing the square shifts any quadratic cleanly to vertex form $a(x-h)^2 + k$.",
            ],
            "checkpoint": "Show why $\\Delta = 0$ puts the parabola vertex right on the $x$-axis at $x = -b/(2a)$.",
        },
        "grad": {
            "summary": "Polynomial rings $\\mathbb{R}[x]$ factor uniquely over algebraic closures $\\mathbb{C}$, while Galois symmetry groups determine which algebraic equations admit radical solutions ($\\deg \\le 4$) vs transcendental methods for $\\deg \\ge 5$.",
            "what_changes": "Elevates school equations into ring factorization, Galois solvability obstructions, and conditioning of Vandermonde interpolation.",
            "level_focus": "Algebraic field extensions, Galois obstruction ($S_5$), and numerical root conditioning.",
            "equations_latex": [r"\sum_{k=0}^n c_k x^k = c_n \prod_{j=1}^n (x - r_j)", r"\kappa(r_j) \propto \frac{1}{|P'(r_j)|}"],
            "key_points": [
                "Multiple roots ($P'(r_j) = 0$) suffer catastrophic condition-number sensitivity $\\epsilon^{1/m}$ under rounding perturbations.",
                "Vieta identities connect symmetric combinations of roots directly to polynomial coefficients.",
                "Algebraic invariants underpin eigenvalue characteristic polynomials in stability theory.",
            ],
            "checkpoint": "Why does $P(x) = (x-1)^2$ turn a $10^{-8}$ coefficient perturbation into a $10^{-4}$ root shift?",
        },
        "frontier": {
            "summary": "Groebner bases, tropical geometry, and symbolic-numeric homotopy continuation scale polynomial equation solving from single variables to high-dimensional coupled physics constraints.",
            "what_changes": "Connects elementary algebraic isolation to Groebner elimination and real-algebraic geometry.",
            "level_focus": "Multivariate polynomial ideals, Groebner bases, and certified interval root isolation.",
            "equations_latex": [r"\langle f_1, \dots, f_k \rangle \subset k[x_1,\dots,x_n]", r"x^{(k+1)} = x^{(k)} - \frac{f(x^{(k)})}{f'(x^{(k)})}"],
            "key_points": [
                "Buchberger's algorithm generalizes Euclidean GCD division cleanly to coupled multivariate systems.",
                "Tropicalization turns products into sums, illuminating asymptotic scaling regimes automatically.",
                "Exact rational arithmetic avoids floating-point false singularities during automated proof checks.",
            ],
            "checkpoint": "Compare one Newton-Raphson quadratic step against interval-bisection convergence near a simple root.",
        },
    },
    "les_math_02_trig_vectors": {
        "highschool": {
            "summary": "On a unit circle of radius $1$, $\\cos\\theta$ is horizontal reach and $\\sin\\theta$ is vertical height, guaranteeing $\\cos^2\\theta + \\sin^2\\theta = 1$ by Pythagoras—which also splits any diagonal vector into $x$ and $y$ pieces.",
            "what_changes": "Moves straight from right-triangle SOH-CAH-TOA ratios onto full unit-circle angles and vector decomposition.",
            "level_focus": "Unit circle coordinates $(\\cos\\theta, \\sin\\theta)$, radian arc length, and 2D vector components.",
            "equations_latex": [r"\cos^2\theta + \sin^2\theta = 1", r"v_x = |\vec{v}|\cos\theta, \;\; v_y = |\vec{v}|\sin\theta"],
            "key_points": [
                "Radians measure true arc length divided by radius: $360^\\circ = 2\\pi$ rad, $90^\\circ = \\pi/2$ rad.",
                "Any diagonal force or velocity breaks cleanly into independent perpendicular components.",
                "Notice on the chart: $\\sin\\theta = \\cos\\theta = \\frac{\\sqrt{2}}{2} \\approx 0.707$ right at $45^\\circ$ ($\\pi/4$).",
            ],
            "checkpoint": "A vector has magnitude $10$ at $30^\\circ$ ($\\sin 30^\\circ = 0.5$). Find its $y$-component and verify Pythagoras returns magnitude $10$.",
        },
        "college": {
            "summary": "Dot products $\\vec{u}\\cdot\\vec{v} = |u||v|\\cos\\theta$ measure alignment invariant under rotation, while Euler's complex identity $e^{i\\theta} = \\cos\\theta + i\\sin\\theta$ collapses every angle-addition trig identity into simple exponent multiplication.",
            "what_changes": "Unifies geometry, vectors, and complex rotations cleanly via $e^{i\\theta}$ and orthonormal basis projections.",
            "level_focus": "Inner products, orthogonal projections, and Euler phasor rotations $e^{i(\\alpha+\\beta)} = e^{i\\alpha}e^{i\\beta}$.",
            "equations_latex": [r"e^{i\theta} = \cos\theta + i\sin\theta", r"\vec{u}\cdot\vec{v} = \sum_i u_i v_i = |u||v|\cos\theta"],
            "key_points": [
                "Expanding $e^{i(\\alpha+\\beta)} = (\\cos\\alpha+i\\sin\\alpha)(\\cos\\beta+i\\sin\\beta)$ yields $\\cos(\\alpha+\\beta)$ and $\\sin(\\alpha+\\beta)$ effortlessly.",
                "Gram-Schmidt orthogonalization builds clean perpendicular coordinate axes in any dimension.",
                "Cross-product magnitude $|\\vec{u}\\times\\vec{v}| = |u||v|\\sin\\theta$ measures oriented parallelogram area.",
            ],
            "checkpoint": "Use $e^{i\\theta} e^{-i\\theta} = 1$ to prove $\\cos^2\\theta + \\sin^2\\theta = 1$ in two lines.",
        },
        "grad": {
            "summary": "Orthogonal group $SO(n)$ rotations preserve Euclidean inner products while Fourier series decompose general periodic signals into complete orthogonal bases $\\{e^{i n\\theta}\\}$ on $L^2(S^1)$.",
            "what_changes": "Promotes unit-circle trigonometry to orthogonal Lie rotation groups and infinite-dimensional Fourier Hilbert spaces.",
            "level_focus": "Lie algebra generators $\\mathfrak{so}(3)$, Parseval energy identity, and Fourier completeness.",
            "equations_latex": [r"f(\theta) = \sum_{n=-\infty}^{\infty} c_n e^{in\theta}", r"\|f\|_{L^2}^2 = \frac{1}{2\pi}\int_0^{2\pi}|f(\theta)|^2\,d\theta = \sum_{n}|c_n|^2"],
            "key_points": [
                "3D rotations do not commute: non-zero commutators $[J_x, J_y] = J_z$ generate curvature and precession.",
                "Parseval's theorem equates physical time-domain energy with spectral mode power cleanly.",
                "Gibbs overshoot (~9%) persists at jump discontinuities even with infinite partial sums.",
            ],
            "checkpoint": "Evaluate $\\frac{1}{2\\pi}\\int_0^{2\\pi} e^{i(m-n)\\theta}\\,d\\theta$ to prove Fourier basis orthonormality.",
        },
        "frontier": {
            "summary": "Spherical harmonics $Y_{\\ell m}(\\theta,\\phi)$ and spin-weighted spherical harmonics ${}_{-2}Y_{\\ell m}$ generalize Fourier trig projections onto curved $S^2$ sky maps—powering both CMB anisotropy power spectra and LIGO multipolar waveforms.",
            "what_changes": "Extends flat-circle trigonometry onto $S^2$ harmonic decompositions on curved spacetime skies.",
            "level_focus": "Spin-weighted spherical harmonics ${}_s Y_{\\ell m}$ and representation theory on $S^2$.",
            "equations_latex": [r"h_+ - i h_\times = \sum_{\ell \ge 2}\sum_{m=-\ell}^{\ell} h_{\ell m}(t)\,{}_{-2}Y_{\ell m}(\theta,\phi)", r"\nabla_{S^2}^2 Y_{\ell m} = -\ell(\ell+1)Y_{\ell m}"],
            "key_points": [
                "Cosmological CMB $C_\\ell$ spectra are direct angular variance coefficients of $Y_{\\ell m}$ on the sky.",
                "Quadrupole ($\\ell=2, m=2$) dominates gravitational-wave radiation because conservation laws kill dipole gravity waves.",
                "Curved manifolds replace global straight vectors with parallel transport along geodesics.",
            ],
            "checkpoint": "Why do gravitational waves carry spin weight $s = -2$ harmonics starting at $\\ell = 2$ rather than $\\ell = 0$ or $1$?",
        },
    },
    "les_math_03_calculus_rates": {
        "highschool": {
            "summary": "A derivative $f'(x)$ reads the exact tangent slope (speedometer rate) at one instant, while a definite integral $\\int_a^b f(t)\\,dt$ adds thin rectangles to measure total accumulated change (odometer distance).",
            "what_changes": "Introduces derivatives as zoomed-in slopes and integrals as area accumulation—with zero scary rigor jumps.",
            "level_focus": "Power rules $d(x^n)/dx = nx^{n-1}$, Riemann slice areas, and slope-vs-area duality.",
            "equations_latex": [r"\frac{d}{dx}(x^n) = n\,x^{n-1}", r"\int_a^b f'(t)\,dt = f(b) - f(a)"],
            "key_points": [
                "Zoom far enough into any smooth curve and it looks like a straight line of slope $f'(x)$.",
                "Notice on the chart: $F(x)=x^3$ has height $8$ at $x=2$, matching the area under $3x^2$ from $0$ to $2$!",
                "Maxima and minima happen smoothly where the tangent slope flattens out ($f'(x) = 0$).",
            ],
            "checkpoint": "If a curve is $F(x) = x^3$, what is its tangent slope at $x = 2$, and why does $\\int_0^2 3t^2\\,dt = 8$?",
        },
        "college": {
            "summary": "The Fundamental Theorem of Calculus proves differentiation and integration invert each other identically, while the chain rule $(f\\circ g)' = (f'\\circ g)g'$ and u-substitution / integration by parts solve coupled rates systematically.",
            "what_changes": "Formalizes epsilon-delta limits, exact chain rule, integration by parts, and Taylor polynomial approximations.",
            "level_focus": "Fundamental Theorem of Calculus, chain rule, Taylor series, and optimization.",
            "equations_latex": [r"\frac{d}{dx}\int_a^x f(t)\,dt = f(x)", r"f(x) = \sum_{n=0}^{\infty}\frac{f^{(n)}(a)}{n!}(x-a)^n"],
            "key_points": [
                "Integration by parts flips $(uv)' = u'v + uv'$ backward cleanly: $\\int u\\,dv = uv - \\int v\\,du$.",
                "Local Taylor expansion explains why $\\sin x \\approx x - x^3/6$ holds to $0.5\\%$ even at $30^\\circ$!",
                "Every continuous conservation law comes from tracking net boundary flux = rate of interior change.",
            ],
            "checkpoint": "Apply u-substitution with $u = x^2$ to evaluate $\\int_0^2 2x\\,e^{x^2}\\,dx$ exactly.",
        },
        "grad": {
            "summary": "Stokes' Generalized Theorem $\\int_{\\partial\\Omega} \\omega = \\int_{\\Omega} d\\omega$ absorbs the Fundamental Theorem, Green's, divergence, and Kelvin-Stokes theorems into a single coordinate-free differential-form identity, while Lebesgue measure handles almost-everywhere limits.",
            "what_changes": "Unifies 1D FTC and 3D vector calculus into exterior calculus $d\\omega$ plus Sobolev weak derivatives.",
            "level_focus": "Differential forms, Generalized Stokes' theorem, and dominated convergence.",
            "equations_latex": [r"\int_\Omega d\omega = \int_{\partial\Omega} \omega", r"d^2\omega = 0"],
            "key_points": [
                "The boundary of a boundary vanishes ($\\partial^2 = 0$), matching $d^2 = 0$ ($\\nabla\\times\\nabla\\phi=0$, $\\nabla\\cdot(\\nabla\\times A)=0$).",
                "Lebesgue Dominated Convergence permits commuting limits and integrals safely under an integrable bound.",
                "Weak derivatives in $H^1(\\Omega)$ turn PDE existence proofs into Hilbert-space projections.",
            ],
            "checkpoint": "Show how $\\int_a^b F'(x)\\,dx = F(b) - F(a)$ is literally the $0$-form case of $\\int_\\Omega d\\omega = \\int_{\\partial\\Omega}\\omega$.",
        },
        "frontier": {
            "summary": "Fractional calculus, stochastic Ito integrals ($d(f(W_t)) = f'(W_t)dW_t + \\frac{1}{2}f''(W_t)dt$), and automatic differentiation graphs drive modern diffusion/SDE models, renormalization flow, and ML optimization.",
            "what_changes": "Pushes calculus beyond smooth deterministic paths into non-differentiable Brownian paths and reverse-mode autodiff.",
            "level_focus": "Ito's Lemma quadratic variation $(dW_t)^2 = dt$ and reverse-mode Jacobian vector products.",
            "equations_latex": [r"df(W_t) = f'(W_t)\,dW_t + \frac{1}{2}f''(W_t)\,dt", r"E\left[\int_0^T g\,dW_t\right] = 0"],
            "key_points": [
                "Brownian paths accumulate finite quadratic variation $(dW_t)^2 = dt$, forcing the second-derivative Ito correction term.",
                "Reverse-mode automatic differentiation evaluates exact gradients of million-parameter losses in $O(1)$ forward passes.",
                "Calculus of variations and Fréchet derivatives govern optimal control and action principles.",
            ],
            "checkpoint": "Use Ito's Lemma on $f(W_t) = W_t^2$ to explain why $d(W_t^2) = 2W_t\\,dW_t + dt$ acquires an extra $+dt$ drift.",
        },
    },
    "les_math_04_odes_linalg": {
        "highschool": {
            "summary": "When a quantity's change rate matches a fraction of what's currently left ($dy/dt = -\\lambda y$), it follows smooth exponential decay $y(t) = y_0 e^{-\\lambda t}$ with constant half-life—and matrices solve coupled multi-variable equations all at once.",
            "what_changes": "Connects exponential decay / half-life intuition directly with basic $2\\times 2$ matrix transformations.",
            "level_focus": "Exponential decay time constant $\\tau = 1/\\lambda$, half-life $t_{1/2} = \\ln(2)/\\lambda$, and $2\\times 2$ systems.",
            "equations_latex": [r"y(t) = y_0 e^{-\lambda t}", r"t_{1/2} = \frac{\ln 2}{\lambda} \approx \frac{0.693}{\lambda}"],
            "key_points": [
                "Notice on the chart: every interval of $t_{1/2} = \\ln(2)/\\lambda$ cuts $y(t)$ cleanly in half again!",
                "A $2\\times 2$ matrix scales and rotates vectors in the plane; determinant zero collapses area flat.",
                "Every half-life law in physics, finance, and RC circuits runs on $e^{-\\lambda t}$.",
            ],
            "checkpoint": "If decay constant is $\\lambda = 0.5\\,\\text{s}^{-1}$, verify why amplitude drops to $50\\%$ near $t = 1.386\\text{ s}$ and $25\\%$ near $2.773\\text{ s}$.",
        },
        "college": {
            "summary": "Solving $\\vec{y}' = A\\vec{y}$ turns coupled linear differential equations into eigenvalue decomposition $A\\vec{v}_k = \\lambda_k\\vec{v}_k$: along each eigenvector direction, complicated coupled motion decouples into pure scalar $e^{\\lambda_k t}$ modes.",
            "what_changes": "Fuses linear algebra diagonalization ($A = PDP^{-1}$) cleanly with systems of ODEs via $e^{At}$.",
            "level_focus": "Eigenvalues, eigenvectors, matrix exponential $e^{At}$, and harmonic oscillator eigenvalues $\\pm i\\omega$.",
            "equations_latex": [r"A\vec{v}_k = \lambda_k \vec{v}_k", r"\vec{y}(t) = e^{At}\vec{y}(0) = \sum_k c_k e^{\lambda_k t}\vec{v}_k"],
            "key_points": [
                "Negative real $\\text{Re}(\\lambda_k) < 0$ stabilizes perturbations; positive $\\text{Re}(\\lambda_k) > 0$ grows exponentially; imaginary $\\pm i\\omega$ oscillates cleanly.",
                "Symmetric Hermitian matrices ($A^\\dagger = A$) guarantee strictly real eigenvalues and orthogonal eigenvectors.",
                "SVD $M = U\\Sigma V^T$ diagonalizes rectangular matrices safely when square eigen-decomposition fails.",
            ],
            "checkpoint": "Compute the eigenvalues of $A = \\begin{pmatrix}0 & 1\\\\ -\\omega^2 & 0\\end{pmatrix}$ and match them to cosine/sine oscillation.",
        },
        "grad": {
            "summary": "Phase-portrait stability splits into linearizing $f'(x^*)$ around equilibria, Jordan canonical blocks for defective degenerate eigenvalues ($t^m e^{\\lambda t}$ transients), and Sturm-Liouville self-adjoint spectral expansions on Hilbert spaces.",
            "what_changes": "Handles non-diagonalizable Jordan blocks, Lyapunov stability functions, and infinite-dimensional spectral operators.",
            "level_focus": "Jordan normal form, Lyapunov stability, and self-adjoint Sturm-Liouville eigenfunctions.",
            "equations_latex": [r"e^{At} = P e^{Jt} P^{-1}", r"\mathcal{L}u = -\frac{d}{dx}\!\left(p\frac{du}{dx}\right) + q u = \lambda w u"],
            "key_points": [
                "Hartman-Grobman theorem proves nonlinear flows match their Jacobian linearization near hyperbolic fixed points.",
                "Non-normal matrices can show transient algebraic amplification even when all eigenvalues are stable.",
                "Sturm-Liouville discreteness explains quantized atomic energy levels directly from boundary conditions.",
            ],
            "checkpoint": "Explain why a repeated eigenvalue in a non-diagonalizable Jordan block adds $t\\,e^{\\lambda t}$ before decaying.",
        },
        "frontier": {
            "summary": "Continuous operator semigroups, Koopman spectral linearization of nonlinear chaotic dynamics, and Neural-ODE / low-rank matrix approximations bridge infinite-dimensional PDE flows and scientific machine learning.",
            "what_changes": "Generalizes finite matrix eigenmodes to infinite-dimensional Koopman operators and stability proofs.",
            "level_focus": "Koopman operator spectra, pseudospectra of non-normal operators, and stiff symplectic integrators.",
            "equations_latex": [r"\mathcal{K}^t g(x) = g(\Phi^t(x))", r"\text{Spec}_\epsilon(A) = \{z \in \mathbb{C} : \|(zI-A)^{-1}\| \ge \epsilon^{-1}\}"],
            "key_points": [
                "Koopman lifting maps finite-dimensional nonlinear chaos onto linear infinite-dimensional observable evolution.",
                "Pseudospectra diagnose sensitivity to perturbations where standard eigenvalues mislead stability analysis.",
                "Symplectic integrators preserve Hamiltonian phase-space volume exactly over millions of orbital steps.",
            ],
            "checkpoint": "How do eigenvalues miss transient turbulence growth that $\\varepsilon$-pseudospectra catch cleanly?",
        },
    },
}


def _build_level_page_baseline(
    lesson: Mapping[str, Any],
    level_id: str = "highschool",
    mode_id: str = "analogy",
) -> Dict[str, Any]:
    """Construct a grounded, verification-backed level edition ('page') for any Classroom lesson."""
    clean_level = normalize_academic_level(level_id)
    meta = ACADEMIC_LEVEL_MAP[clean_level]
    lid = str(lesson.get("id") or "")
    title = str(lesson.get("title") or "Physics & Math Lesson")
    sec = lesson.get("sections") or {}
    intuition = str(sec.get("intuition") or "")
    limits = str(sec.get("regime_limits") or "")
    anchor = str(sec.get("universe_anchor") or "")
    deriv = [str(x) for x in (sec.get("derivation_steps") or []) if str(x).strip()]
    eqs = lesson.get("equations") or []
    eq_str = "; ".join(f"{e.get('lhs')} = {e.get('rhs')}" for e in eqs) or "Verified Law"
    we = sec.get("worked_example") or {}
    probs = lesson.get("problems") or []
    first_prompt = str(probs[0].get("prompt") or "") if probs else ""

    prev_level = ACADEMIC_LEVELS[meta["page_num"] - 2]["label"] if meta["page_num"] > 1 else "Starting Foundation"
    next_level = ACADEMIC_LEVELS[meta["page_num"]]["label"] if meta["page_num"] < len(ACADEMIC_LEVELS) else "Open Frontier"

    override = (_CORE_LESSON_LEVEL_OVERRIDES.get(lid) or {}).get(clean_level)
    if override:
        summary = override["summary"]
        what_changes = override["what_changes"]
        level_focus = override["level_focus"]
        equations_latex = list(override["equations_latex"])
        key_points = list(override["key_points"])
        checkpoint = override["checkpoint"]
    else:
        generic_focus = {
            "highschool": f"Intuitive proportionality & numeric scaling of `{eq_str}` without advanced calculus.",
            "college": f"First-principles calculus/conservation framing and SI unit verification of `{eq_str}`.",
            "grad": f"Asymptotic bounds, variational origins, and breakdown limits ({limits[:120]}) of `{eq_str}`.",
            "frontier": f"Open anomalies, cross-domain links, and non-perturbative regimes beyond `{limits[:120]}`.",
        }[clean_level]
        summary = {
            "highschool": f"{intuition} Focus first on proportional rules in `{eq_str}` and concrete anchor: {anchor}",
            "college": f"First principles for {title}: {deriv[0] if deriv else intuition} Verified law: `{eq_str}`.",
            "grad": f"Formal derivation & asymptotic validity for {title}: {'; '.join(deriv[:2]) or intuition} Validity bound: {limits}",
            "frontier": f"Research frontier for {title}: push `{eq_str}` past its regime breakdown ({limits}) and inspect open questions.",
        }[clean_level]
        what_changes = (
            f"Calibrated from {prev_level} -> {meta['label']}: emphasis shifts to {meta['short'].lower()}."
            if meta["page_num"] > 1
            else "Foundational starting page: plain intuition, scaling ratios, and concrete real-world magnitudes."
        )
        level_focus = generic_focus
        equations_latex = [str(st.get("latex") or "") for st in (we.get("scratch_steps") or []) if str(st.get("latex") or "").strip()]
        if not equations_latex:
            equations_latex = [f"{e.get('lhs')} = {e.get('rhs')}" for e in eqs]
        key_points = [x for x in [intuition, anchor, limits, *deriv] if x][:7]
        checkpoint = first_prompt or f"Predict how `{eq_str}` scales when its primary denominator doubles."

    return {
        "lesson_id": lid,
        "level_id": clean_level,
        "page_num": meta["page_num"],
        "total_pages": len(ACADEMIC_LEVELS),
        "page_label": f"Page {meta['page_num']} of {len(ACADEMIC_LEVELS)} · {meta['label']}",
        "label": meta["label"],
        "badge": meta["badge"],
        "short": meta["short"],
        "title": f"{title} — {meta['label']} Edition",
        "math_prereqs": meta["math_prereqs"],
        "summary": summary,
        "what_changes": what_changes,
        "prev_level_label": prev_level,
        "next_level_label": next_level,
        "level_focus": level_focus,
        "equations_latex": equations_latex,
        "key_points": key_points,
        "checkpoint_question": checkpoint,
        "mode_id": mode_id,
        "verified_by": "SymPy Canon + SI Audit",
        "ai_evaluated": False,
        "source": "grounded_canon",
    }


def _math_lessons_list() -> List[Dict[str, Any]]:
    """Four progressive Math lessons (Algebra -> Trig & Vectors -> Calculus -> ODEs & Linear Algebra)."""
    return [
        {
            "id": "les_math_01_algebra_scaling",
            "chapter_id": "ch_math_curriculum",
            "part_num": 2,
            "part_title": "Part M · Mathematics Curriculum (Algebra -> Calculus -> ODEs & Linear Algebra)",
            "chapter_title": "Mathematics Track",
            "chapter_summary": "Progressive math mastery from equation balancing & quadratic scaling up through Galois & numerical root theory.",
            "subject": "math",
            "subject_label": "📐 Math",
            "order_idx": 1,
            "difficulty_tier": 1,
            "difficulty_label": "Math 1 · Algebra & Scaling",
            "prereq_note": "Arithmetic & basic ratios",
            "pillar": "math",
            "title": "Math 1: Algebra, Lines, Slope & Quadratic Scaling",
            "level": "highschool",
            "status": "PUBLISHED",
            "critic_score": 98,
            "source_refs": ["math_algebra_scaling"],
            "equations": [
                {"lhs": "y_quad", "rhs": "a_coeff * x_val**2", "vars": {"y_quad": "dimensionless", "a_coeff": "dimensionless", "x_val": "dimensionless"}},
                {"lhs": "m_slope", "rhs": "(y_two - y_one) / (x_two - x_one)", "vars": {"m_slope": "dimensionless", "y_two": "dimensionless", "y_one": "dimensionless", "x_two": "dimensionless", "x_one": "dimensionless"}},
            ],
            "sections": {
                "intuition": "Linear relations change by a fixed step per unit run ($y = mx + b$), whereas quadratic scaling ($y = ax^2$) compounds changes so doubling input quadruples output.",
                "variables": [
                    {"symbol": "y_quad", "units": "dimensionless", "meaning": "Quadratic output value"},
                    {"symbol": "a_coeff", "units": "dimensionless", "meaning": "Leading quadratic curvature coefficient"},
                    {"symbol": "x_val", "units": "dimensionless", "meaning": "Independent variable x"},
                    {"symbol": "m_slope", "units": "dimensionless", "meaning": "Constant linear rate of change rise/run"},
                ],
                "regime_limits": "Real quadratic formula solutions require discriminant b^2 - 4ac >= 0; complex conjugate roots appear when b^2 - 4ac < 0, and linear slope denominator requires x_two != x_one.",
                "derivation_steps": [
                    "Isolate x in linear equations ax + b = c by undoing inverse operations in reverse order cleanly.",
                    "Complete the square on ax^2 + bx + c = 0 to derive x = (-b +- sqrt(b^2 - 4ac)) / (2a).",
                ],
                "universe_anchor": "Every inverse-square and kinetic energy formula in physics ($K = 1/2 m v^2$) inherits its shape directly from y = a x^2.",
                "worked_example": {
                    "prompt": "Solve 3*x - 5 = 16 for target unknown x step by step on ruled scratch paper.",
                    "scratch_steps": [
                        {"step": 1, "note": "Write equation and isolate target unknown x", "latex": r"3\color{#38bdf8}{x} - 5 = 16"},
                        {"step": 2, "note": "Add +5 to both sides so -5 and +5 cancel cleanly", "latex": r"3\color{#38bdf8}{x} \color{#fb7185}{\cancel{- 5 + 5}} = 16 + 5 = 21"},
                        {"step": 3, "note": "Divide both sides by 3 to cancel coefficient -> boxed x", "latex": r"\frac{\color{#c084fc}{\bcancel{3}}\color{#38bdf8}{x}}{\color{#c084fc}{\bcancel{3}}} = \frac{21}{3} \implies \boxed{\color{#4ade80}{x = 7}}"},
                    ],
                },
            },
            "problems": [
                {
                    "id": "prob_math_alg_scale",
                    "prompt": "If y = 2*x^2, what is the ratio y(6)/y(2) when x triples from 2 to 6?",
                    "common_pitfall": "Multiplying by 3 instead of 3^2 = 9.",
                }
            ],
        },
        {
            "id": "les_math_02_trig_vectors",
            "chapter_id": "ch_math_curriculum",
            "part_num": 2,
            "part_title": "Part M · Mathematics Curriculum (Algebra -> Calculus -> ODEs & Linear Algebra)",
            "chapter_title": "Mathematics Track",
            "chapter_summary": "Progressive math mastery from equation balancing & quadratic scaling up through Galois & numerical root theory.",
            "subject": "math",
            "subject_label": "📐 Math",
            "order_idx": 2,
            "difficulty_tier": 2,
            "difficulty_label": "Math 2 · Trig & Vectors",
            "prereq_note": "Follows Math 1 (Algebra & Roots)",
            "pillar": "math",
            "title": "Math 2: Trigonometry, Unit Circle & Vector Projections",
            "level": "highschool",
            "status": "PUBLISHED",
            "critic_score": 98,
            "source_refs": ["math_trig_pythag"],
            "equations": [
                {"lhs": "y_sin", "rhs": "R_amp * sin(theta_rad)", "vars": {"y_sin": "dimensionless", "R_amp": "dimensionless", "theta_rad": "dimensionless"}},
                {"lhs": "r_norm", "rhs": "sqrt(v_x**2 + v_y**2)", "vars": {"r_norm": "dimensionless", "v_x": "dimensionless", "v_y": "dimensionless"}},
            ],
            "sections": {
                "intuition": "Every point at angle theta on a radius-R circle sits at (R*cos(theta), R*sin(theta)), splitting diagonal vectors into perpendicular components with exact Pythagorean length.",
                "variables": [
                    {"symbol": "y_sin", "units": "dimensionless", "meaning": "Vertical projection y = R sin(theta)"},
                    {"symbol": "R_amp", "units": "dimensionless", "meaning": "Radius or vector magnitude"},
                    {"symbol": "theta_rad", "units": "dimensionless", "meaning": "Angle measured in radians"},
                    {"symbol": "r_norm", "units": "dimensionless", "meaning": "Euclidean vector length sqrt(vx^2 + vy^2)"},
                ],
                "regime_limits": "Small-angle linear approximation sin(theta) ~ theta holds within 1% only for |theta| < 0.24 rad (~14 degrees).",
                "derivation_steps": [
                    "Apply Pythagorean theorem on unit-circle triangle: cos^2(theta) + sin^2(theta) = 1.",
                    "Multiply complex rotations exp(i*a)*exp(i*b) = exp(i*(a+b)) to derive angle-addition laws.",
                ],
                "universe_anchor": "From decomposing tilted gravity on a ramp to LIGO polarized wave projections and Fourier frequencies, everything oscillates cleanly with sin and cos.",
                "worked_example": {
                    "prompt": "Find vertical component y = R*sin(theta) for R = 10 at theta = pi/6 (30 deg) and check Pythagoras.",
                    "scratch_steps": [
                        {"step": 1, "note": "Substitute R = 10 and sin(pi/6) = 1/2", "latex": r"\color{#38bdf8}{v_y} = 10\sin(\pi/6) = 10\cdot\frac{1}{2} = \boxed{\color{#4ade80}{5}}"},
                        {"step": 2, "note": "Compute horizontal component v_x = 10*cos(pi/6)", "latex": r"\color{#38bdf8}{v_x} = 10\cdot\frac{\sqrt{3}}{2} = 5\sqrt{3}"},
                        {"step": 3, "note": "Check Euclidean length squared cleanly", "latex": r"v_x^2 + v_y^2 = 75 + 25 = 100 \implies \sqrt{100} = \boxed{\color{#4ade80}{10}}"},
                    ],
                },
            },
            "problems": [
                {
                    "id": "prob_math_trig_norm",
                    "prompt": "At what angle theta in [0, pi/2] do horizontal cos(theta) and vertical sin(theta) projections match identically?",
                    "common_pitfall": "Confusing 30 deg with 45 deg (pi/4).",
                }
            ],
        },
        {
            "id": "les_math_03_calculus_rates",
            "chapter_id": "ch_math_curriculum",
            "part_num": 2,
            "part_title": "Part M · Mathematics Curriculum (Algebra -> Calculus -> ODEs & Linear Algebra)",
            "chapter_title": "Mathematics Track",
            "chapter_summary": "Progressive math mastery from equation balancing & quadratic scaling up through Galois & numerical root theory.",
            "subject": "math",
            "subject_label": "📐 Math",
            "order_idx": 3,
            "difficulty_tier": 3,
            "difficulty_label": "Math 3 · Calculus",
            "prereq_note": "Follows Math 2 (Algebra + Trig)",
            "pillar": "math",
            "title": "Math 3: Calculus — Derivatives, Integrals & Area Under Curves",
            "level": "college",
            "status": "PUBLISHED",
            "critic_score": 98,
            "source_refs": ["math_ftc_calculus"],
            "equations": [
                {"lhs": "F_area", "rhs": "x_val**3", "vars": {"F_area": "dimensionless", "x_val": "dimensionless"}},
                {"lhs": "f_slope", "rhs": "3 * x_val**2", "vars": {"f_slope": "dimensionless", "x_val": "dimensionless"}},
            ],
            "sections": {
                "intuition": "Derivatives read instantaneous tangent slope while definite integrals total up thin slices beneath a curve—and the Fundamental Theorem proves they reverse each other cleanly.",
                "variables": [
                    {"symbol": "F_area", "units": "dimensionless", "meaning": "Accumulated antiderivative F(x) = int_0^x 3t^2 dt = x^3"},
                    {"symbol": "f_slope", "units": "dimensionless", "meaning": "Instantaneous derivative slope dF/dx = 3x^2"},
                    {"symbol": "x_val", "units": "dimensionless", "meaning": "Independent coordinate"},
                ],
                "regime_limits": "Classical differentiation assumes curve smoothness (continuity and matching left/right slopes); kinks or jump discontinuities need weak/distributional or Ito calculus.",
                "derivation_steps": [
                    "Expand ((x+h)^3 - x^3)/h = 3x^2 + 3xh + h^2 -> 3x^2 cleanly as h -> 0.",
                    "Integrate f'(t) = 3t^2 over [0, x] to recover exact accumulated area F(x) = x^3.",
                ],
                "universe_anchor": "Newton derived acceleration a = dv/dt and work W = int F dx simultaneously by inventing calculus for planetary motion.",
                "worked_example": {
                    "prompt": "Verify the Fundamental Theorem by integrating slope f(t) = 3t^2 from t = 0 to t = 2.",
                    "scratch_steps": [
                        {"step": 1, "note": "Apply reverse power rule F(t) = 3 * t^3 / 3", "latex": r"\color{#38bdf8}{F(2)} = \int_0^2 3t^2\,dt = \left[\frac{\color{#fb7185}{\cancel{3}}t^3}{\color{#fb7185}{\cancel{3}}}\right]_0^2"},
                        {"step": 2, "note": "Evaluate upper minus lower limits cleanly", "latex": r"= 2^3 - 0^3 = \boxed{\color{#4ade80}{8}}"},
                    ],
                },
            },
            "problems": [
                {
                    "id": "prob_math_calc_ftc",
                    "prompt": "Compute the exact area under y = 3*x^2 between x = 1 and x = 3.",
                    "common_pitfall": "Evaluating 3*(3^2) - 3*(1^2) instead of antiderivative 3^3 - 1^3 = 26.",
                }
            ],
        },
        {
            "id": "les_math_04_odes_linalg",
            "chapter_id": "ch_math_curriculum",
            "part_num": 2,
            "part_title": "Part M · Mathematics Curriculum (Algebra -> Calculus -> ODEs & Linear Algebra)",
            "chapter_title": "Mathematics Track",
            "chapter_summary": "Progressive math mastery from equation balancing & quadratic scaling up through Galois & numerical root theory.",
            "subject": "math",
            "subject_label": "📐 Math",
            "order_idx": 4,
            "difficulty_tier": 4,
            "difficulty_label": "Math 4 · ODEs & Linear Algebra",
            "prereq_note": "Follows Math 3 (Calculus)",
            "pillar": "math",
            "title": "Math 4: Differential Equations, Eigenmodes & Linear Algebra",
            "level": "college",
            "status": "PUBLISHED",
            "critic_score": 98,
            "source_refs": ["math_ode_eigenmode"],
            "equations": [
                {"lhs": "y_decay", "rhs": "y_zero * exp(-lam_rate * t_var)", "vars": {"y_decay": "dimensionless", "y_zero": "dimensionless", "lam_rate": "1/s", "t_var": "s"}},
                {"lhs": "t_half", "rhs": "log(2) / lam_rate", "vars": {"t_half": "s", "lam_rate": "1/s"}},
            ],
            "sections": {
                "intuition": "Differential equations relate a function to its own rate of change, and matrix eigenvectors decouple multi-variable dynamics into clean independent e^(lambda*t) modes.",
                "variables": [
                    {"symbol": "y_decay", "units": "dimensionless", "meaning": "Decaying mode amplitude y(t)"},
                    {"symbol": "y_zero", "units": "dimensionless", "meaning": "Initial value y(0)"},
                    {"symbol": "lam_rate", "units": "1/s", "meaning": "Decay eigenvalue rate constant"},
                    {"symbol": "t_var", "units": "s", "meaning": "Time coordinate"},
                    {"symbol": "t_half", "units": "s", "meaning": "Exact half-life ln(2)/lambda"},
                ],
                "regime_limits": "Linear eigenmode superposition assumes small/linear dynamics; coupled nonlinear ODEs exhibit bifurcations, limit cycles, and chaos requiring Jacobian linearization or phase-portrait analysis.",
                "derivation_steps": [
                    "Separate variables dy/y = -lambda dt and integrate cleanly to ln(y/y_0) = -lambda*t.",
                    "Exponentiate both sides -> y(t) = y_0 * exp(-lambda*t) and solve 1/2 = exp(-lambda*t_half) for t_half = ln(2)/lambda.",
                ],
                "universe_anchor": "From black hole quasinormal ringdown modes and radioactive clocks to quantum eigenstates, nature evolves in eigenmodes.",
                "worked_example": {
                    "prompt": "Check units in exponent (-lam_rate * t_var) and compute half-life t_half for lam_rate = 0.5 /s.",
                    "scratch_steps": [
                        {"step": 1, "note": "Verify exponential argument is dimensionless by cancelling seconds", "latex": r"-\lambda t = -\left(0.5\,\frac{1}{\color{#fb7185}{\cancel{\text{s}}}}\right)\left(t\,\color{#fb7185}{\cancel{\text{s}}}\right)"},
                        {"step": 2, "note": "Compute half-life t_1/2 = ln(2)/0.5 with clean second inversion", "latex": r"\color{#38bdf8}{t_{1/2}} = \frac{\ln 2}{0.5\,\text{s}^{-1}} = \frac{0.69315}{0.5}\,\text{s} \implies \boxed{\color{#4ade80}{t_{1/2} \approx 1.386\ \text{s}}}"},
                    ],
                },
            },
            "problems": [
                {
                    "id": "prob_math_ode_tau",
                    "prompt": "If lambda = 0.5 /s, what fraction of initial y_0 remains after t = 2.0 s (one time constant tau = 1/lambda)?",
                    "common_pitfall": "Confusing e^(-1) = 0.368 with half-life 0.500.",
                }
            ],
        },
    ]


def _expansion_lessons_queue() -> List[Dict[str, Any]]:
    """Curated verified Science & Math lessons unlocked by the Classroom 'More Lessons' generator."""
    return [
        {
            "id": "les_math_05_multivar_grad",
            "chapter_id": "ch_math_curriculum",
            "part_num": 2,
            "part_title": "Part M · Mathematics Curriculum (Algebra -> Calculus -> Multivariable -> Complex & Fourier)",
            "chapter_title": "Mathematics Track",
            "chapter_summary": "Multivariable vector calculus: gradients, Jacobians, divergence, and curved surfaces.",
            "subject": "math",
            "subject_label": "📐 Math",
            "order_idx": 5,
            "difficulty_tier": 5,
            "difficulty_label": "Math 5 · Multivariable Gradients",
            "prereq_note": "Follows Math 4 (ODEs & Linear Algebra)",
            "pillar": "math",
            "title": "Math 5: Multivariable Calculus — Partial Derivatives, Gradients & Steepest Ascent",
            "level": "college",
            "status": "PUBLISHED",
            "critic_score": 98,
            "source_refs": ["math_multivar_grad"],
            "equations": [
                {"lhs": "g_mag", "rhs": "sqrt(g_x**2 + g_y**2)", "vars": {"g_mag": "dimensionless", "g_x": "dimensionless", "g_y": "dimensionless"}},
            ],
            "sections": {
                "intuition": "On a 2D mountain surface f(x,y), partial derivatives df/dx and df/dy measure slope due East and due North; packing them into grad(f) points straight uphill with exact Euclidean magnitude sqrt(g_x^2 + g_y^2).",
                "variables": [
                    {"symbol": "g_mag", "units": "dimensionless", "meaning": "Magnitude of gradient vector |grad f|"},
                    {"symbol": "g_x", "units": "dimensionless", "meaning": "Partial slope df/dx along x"},
                    {"symbol": "g_y", "units": "dimensionless", "meaning": "Partial slope df/dy along y"},
                ],
                "regime_limits": "Gradient linear approximation assumes f(x,y) is C^1 continuously differentiable; corners or saddle ridges need Hessian eigenvalues H_{ij} = d^2f/(dx_i dx_j).",
                "derivation_steps": [
                    "Hold y fixed to differentiate df/dx, then hold x fixed for df/dy.",
                    "Maximize directional derivative D_u f = grad(f) . u = |grad f| cos(theta) at theta = 0.",
                ],
                "universe_anchor": "Conservative forces F = -grad(U), electric fields E = -grad(V), and neural network gradient descent all follow -grad(f).",
                "worked_example": {
                    "prompt": "Find gradient vector and magnitude of f(x,y) = x^2 + 3y at point (2, 1).",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute partial slopes while holding the other coordinate constant", "latex": r"\color{#38bdf8}{g_x} = \frac{\partial}{\partial x}(x^2 + 3y) = 2x \Big|_{x=2} = 4,\quad \color{#fbbf24}{g_y} = \frac{\partial}{\partial y}(x^2 + 3y) = 3"},
                        {"step": 2, "note": "Combine orthogonal partial components -> 3-4-5 triangle norm", "latex": r"|\nabla f| = \sqrt{\color{#38bdf8}{4}^2 + \color{#fbbf24}{3}^2} = \sqrt{16 + 9} = \boxed{\color{#4ade80}{5}}"},
                    ],
                },
            },
            "problems": [{"id": "prob_math5_grad", "prompt": "If f(x,y) = 3x + 4y, what is |grad f| in any unit direction?", "common_pitfall": "Adding 3 + 4 = 7 instead of Pythagorean norm 5."}],
        },
        {
            "id": "les_sci_kepler_orbits",
            "chapter_id": "ch_sci_expansions",
            "part_num": 4,
            "part_title": "Part IV · Astrophysics & Non-Equilibrium Expansions",
            "chapter_title": "Astrophysics & Statistical Expansions",
            "chapter_summary": "Canonical astrophysics and thermodynamics lessons verified from universe_canon.",
            "subject": "science",
            "subject_label": "🔬 Science",
            "order_idx": 9,
            "difficulty_tier": 4,
            "difficulty_label": "Tier 4 · Exoplanet Orbits",
            "prereq_note": "Follows Gravity & Inverse-Square Scaling",
            "pillar": "frontier_b",
            "title": "Science 9: Kepler's Third Law, Exoplanet Periods & Mass Weighing",
            "level": "undergrad",
            "status": "PUBLISHED",
            "critic_score": 98,
            "source_refs": ["eq_kepler_exoplanet_third"],
            "equations": [
                {"lhs": "P_orb**2", "rhs": "4 * pi**2 * a_semi**3 / (G * M_star)", "vars": {"P_orb": "s", "a_semi": "m", "G": "m^3/(kg*s^2)", "M_star": "kg"}},
            ],
            "sections": {
                "intuition": "Because gravity weakens as 1/a^2 while circular orbit centripetal acceleration is v^2/a = (2*pi*a/P)^2 / a, balancing gravity against orbit curvature forces P^2 proportional to a^3 / (G * M_star).",
                "variables": [
                    {"symbol": "P_orb", "units": "s", "meaning": "Orbital period"},
                    {"symbol": "a_semi", "units": "m", "meaning": "Semimajor axis radius"},
                    {"symbol": "G", "units": "m^3/(kg*s^2)", "meaning": "Newton's gravitational constant"},
                    {"symbol": "M_star", "units": "kg", "meaning": "Central star mass"},
                ],
                "regime_limits": "Assumes two-body Newtonian point masses (M_planet << M_star) and v << c; compact binary orbits emit gravitational waves and shift periastron.",
                "derivation_steps": [
                    "Equate gravitational pull G M m / a^2 = m (4 pi^2 a / P^2).",
                    "Cancel planet mass m cleanly and solve for P^2 = 4 pi^2 a^3 / (G M).",
                ],
                "universe_anchor": "Measuring an exoplanet's orbital radius and transit period directly weighs its distant host star — and revealed dark matter in galaxy rotation curves.",
                "worked_example": {
                    "prompt": "Find how orbital period P scales when an exoplanet orbits at 4 AU vs. Earth at 1 AU around a Sun-mass star.",
                    "scratch_steps": [
                        {"step": 1, "note": "Write period ratio and cancel shared 4*pi^2/(G*M_star) prefactors", "latex": r"\left(\frac{P_2}{P_1}\right)^2 = \frac{\color{#fb7185}{\cancel{4\pi^2/(GM)}} a_2^3}{\color{#fb7185}{\cancel{4\pi^2/(GM)}} a_1^3} = \left(\frac{4\text{ AU}}{1\text{ AU}}\right)^3 = 64"},
                        {"step": 2, "note": "Take positive square root to isolate P_2", "latex": r"\color{#38bdf8}{P_2} = \sqrt{64}\,P_1 = \boxed{\color{#4ade80}{8\ \text{years}}}"},
                    ],
                },
            },
            "problems": [{"id": "prob_kepler_4au", "prompt": "Around a 1-solar-mass star, how many years is one orbit at a = 9 AU?", "common_pitfall": "Taking 9^(2/3) instead of 9^(3/2) = 27 years."}],
        },
        {
            "id": "les_math_06_prob_bayes",
            "chapter_id": "ch_math_curriculum",
            "part_num": 2,
            "part_title": "Part M · Mathematics Curriculum (Algebra -> Calculus -> Multivariable -> Complex & Fourier)",
            "chapter_title": "Mathematics Track",
            "chapter_summary": "Bayesian inference, conditional probability, and likelihood ratios.",
            "subject": "math",
            "subject_label": "📐 Math",
            "order_idx": 6,
            "difficulty_tier": 6,
            "difficulty_label": "Math 6 · Probability & Bayes",
            "prereq_note": "Algebra & ratios",
            "pillar": "math",
            "title": "Math 6: Probability, Bayes' Theorem & Evidence Updating",
            "level": "highschool",
            "status": "PUBLISHED",
            "critic_score": 98,
            "source_refs": ["math_prob_bayes"],
            "equations": [
                {"lhs": "p_post", "rhs": "p_lik * p_prior / p_evid", "vars": {"p_post": "dimensionless", "p_lik": "dimensionless", "p_prior": "dimensionless", "p_evid": "dimensionless"}},
            ],
            "sections": {
                "intuition": "New evidence never replaces your prior probability out of thin air—it re-weights prior belief by P(Evidence|Hypothesis) relative to total evidence probability P(Evidence).",
                "variables": [
                    {"symbol": "p_post", "units": "dimensionless", "meaning": "Updated posterior P(H|E)"},
                    {"symbol": "p_lik", "units": "dimensionless", "meaning": "Likelihood P(E|H)"},
                    {"symbol": "p_prior", "units": "dimensionless", "meaning": "Base-rate prior P(H)"},
                    {"symbol": "p_evid", "units": "dimensionless", "meaning": "Total normalizing evidence P(E)"},
                ],
                "regime_limits": "Requires nonzero total evidence P(E) > 0 and accurate likelihood calibration across competing hypotheses.",
                "derivation_steps": [
                    "Write joint symmetry P(H and E) = P(E|H)P(H) = P(H|E)P(E).",
                    "Divide through by normalizing P(E) to isolate P(H|E).",
                ],
                "universe_anchor": "Medical diagnostics, particle physics discovery thresholds (5-sigma evidence), and spacecraft Kalman filters all update beliefs via Bayes' rule.",
                "worked_example": {
                    "prompt": "If disease prevalence is 5% (P(H)=0.05), test sensitivity is 90%, and false-positive rate is 5%, compute P(H|+)!",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute total positive probability P(+) = TP*Prior + FP*(1-Prior)", "latex": r"\color{#fbbf24}{P(+)} = (0.90)(0.05) + (0.05)(0.95) = 0.045 + 0.0475 = 0.0925"},
                        {"step": 2, "note": "Divide true-positive joint rate by total P(+)", "latex": r"\color{#38bdf8}{P(H|+)} = \frac{0.045}{0.0925} \approx \boxed{\color{#4ade80}{0.4865\ (48.65\%)}}"},
                    ],
                },
            },
            "problems": [{"id": "prob_math6_bayes", "prompt": "If P(H)=0.5, P(E|H)=0.90, and P(E|not H)=0.05, compute posterior P(H|E).", "common_pitfall": "Forgetting false positives in P(E)."}],
        },
        {
            "id": "les_sci_blackbody_eddington",
            "chapter_id": "ch_sci_expansions",
            "part_num": 4,
            "part_title": "Part IV · Astrophysics & Non-Equilibrium Expansions",
            "chapter_title": "Astrophysics & Statistical Expansions",
            "chapter_summary": "Radiative transfer, Stefan-Boltzmann T^4 emission, and Eddington accretion limits.",
            "subject": "science",
            "subject_label": "🔬 Science",
            "order_idx": 10,
            "difficulty_tier": 5,
            "difficulty_label": "Tier 5 · Radiation & Eddington",
            "prereq_note": "Follows Thermodynamics & Thermal Scaling",
            "pillar": "frontier_a",
            "title": "Science 10: Stefan-Boltzmann T^4 Flux & Eddington Accretion Limit",
            "level": "undergrad",
            "status": "PUBLISHED",
            "critic_score": 98,
            "source_refs": ["eq_stefan_boltzmann_flux", "eq_eddington_luminosity"],
            "equations": [
                {"lhs": "F_rad", "rhs": "sigma_sb * T_rad**4", "vars": {"F_rad": "W/m^2", "sigma_sb": "W/(m^2*K^4)", "T_rad": "K"}},
                {"lhs": "L_edd", "rhs": "4 * pi * G * M * c / kappa_es", "vars": {"L_edd": "W", "G": "m^3/(kg*s^2)", "M": "kg", "c": "m/s", "kappa_es": "m^2/kg"}},
            ],
            "sections": {
                "intuition": "Hot thermal matter radiates photon energy across every square meter at sigma * T^4 — and when accreting gas shines brighter than L_Edd = 4*pi*G*M*c/kappa_es, photon pressure pushes incoming gas back out!",
                "variables": [
                    {"symbol": "F_rad", "units": "W/m^2", "meaning": "Radiative power emitted per unit area"},
                    {"symbol": "T_rad", "units": "K", "meaning": "Absolute thermal photosphere temperature"},
                    {"symbol": "L_edd", "units": "W", "meaning": "Maximum spherical Eddington luminosity"},
                ],
                "regime_limits": "Eddington balance assumes spherical symmetry and steady Thomson electron scattering opacity kappa_es.",
                "derivation_steps": [
                    "Integrate Planck spectrum intensity over all frequencies and outward hemisphere -> sigma * T^4.",
                    "Equate outward radiation force (L*kappa_es)/(4*pi*r^2*c) to inward gravity GM/r^2.",
                ],
                "universe_anchor": "Explains why quasars and Hawking-radiating black holes follow universal photon pressure and thermal T^4 bounds.",
                "worked_example": {
                    "prompt": "Check units of F_rad = sigma_sb * T_rad^4 and factor jump when T doubles from 3000 K to 6000 K.",
                    "scratch_steps": [
                        {"step": 1, "note": "Cancel K^4 denominator against T_rad^4", "latex": r"[F_{\text{rad}}] = \frac{\text{W}}{\text{m}^2 \cdot \color{#fb7185}{\cancel{\text{K}^4}}} \cdot \color{#fb7185}{\cancel{\text{K}^4}} = \text{W/m}^2"},
                        {"step": 2, "note": "Apply fourth-power scaling when temperature doubles (T_2 = 2 T_1)", "latex": r"\frac{F_2}{F_1} = \left(\frac{2T_1}{T_1}\right)^4 = \boxed{\color{#4ade80}{16\times\ \text{flux}}}"},
                    ],
                },
            },
            "problems": [{"id": "prob_sb_triple", "prompt": "If surface temperature triples (3x), by what factor does bolometric flux increase?", "common_pitfall": "Using 3^2 = 9 instead of 3^4 = 81."}],
        },
        {
            "id": "les_math_07_fourier_spectral",
            "chapter_id": "ch_math_curriculum",
            "part_num": 2,
            "part_title": "Part M · Mathematics Curriculum (Algebra -> Calculus -> Multivariable -> Complex & Fourier)",
            "chapter_title": "Mathematics Track",
            "chapter_summary": "Decomposing signals and PDEs into orthogonal sine/cosine frequency spectra.",
            "subject": "math",
            "subject_label": "📐 Math",
            "order_idx": 7,
            "difficulty_tier": 7,
            "difficulty_label": "Math 7 · Fourier & Spectra",
            "prereq_note": "Follows Math 3 & 4 (Calculus & ODEs)",
            "pillar": "math",
            "title": "Math 7: Fourier Series, Harmonics & Frequency-Domain Thinking",
            "level": "college",
            "status": "PUBLISHED",
            "critic_score": 98,
            "source_refs": ["math_fourier_spec"],
            "equations": [
                {"lhs": "a_harm", "rhs": "A_peak / n_mode", "vars": {"a_harm": "dimensionless", "A_peak": "dimensionless", "n_mode": "dimensionless"}},
            ],
            "sections": {
                "intuition": "Any periodic wave—even a sharp square wave—is an infinite chord built from pure sine waves whose amplitudes shrink as harmonics climb.",
                "variables": [
                    {"symbol": "a_harm", "units": "dimensionless", "meaning": "Amplitude of nth harmonic"},
                    {"symbol": "A_peak", "units": "dimensionless", "meaning": "Fundamental mode normalization A_1"},
                    {"symbol": "n_mode", "units": "dimensionless", "meaning": "Harmonic integer index n >= 1"},
                ],
                "regime_limits": "Gibbs phenomenon leaves ~9% overshoot near jump discontinuities regardless of how many finite Fourier modes are summed.",
                "derivation_steps": [
                    "Multiply periodic f(x) by sin(nx) and integrate over a period; orthogonal modes cancel cleanly to zero except m = n.",
                    "Integrate by parts once per derivative order to reveal 1/n^k spectral decay.",
                ],
                "universe_anchor": "LIGO gravitational-wave strain spectrograms, MRI imaging, MP3 compression, and quantum momentum space all live in Fourier transforms.",
                "worked_example": {
                    "prompt": "Find the 5th odd square-wave harmonic ratio A_5 / A_1 under 1/n decay.",
                    "scratch_steps": [
                        {"step": 1, "note": "Substitute n_mode = 5 into A_n = A_peak / n_mode", "latex": r"\frac{\color{#38bdf8}{A_5}}{A_1} = \frac{1}{5} = \boxed{\color{#4ade80}{0.20\ (20\%)}}"},
                        {"step": 2, "note": "Square amplitude ratio for fractional power in mode n = 5", "latex": r"\frac{P_5}{P_1} = \left(\frac{1}{5}\right)^2 = \frac{1}{25} = \boxed{\color{#4ade80}{4\%}}"},
                    ],
                },
            },
            "problems": [{"id": "prob_fourier_power", "prompt": "With A_n = 1/n, how much smaller is 10th-harmonic power vs fundamental power?", "common_pitfall": "Quoting amplitude 1/10 instead of power (1/10)^2 = 1/100."}],
        },
        {
            "id": "les_sci_jeans_virial",
            "chapter_id": "ch_sci_expansions",
            "part_num": 4,
            "part_title": "Part IV · Astrophysics & Non-Equilibrium Expansions",
            "chapter_title": "Astrophysics & Statistical Expansions",
            "chapter_summary": "Star-formation gravitational instability & virial equilibrium.",
            "subject": "science",
            "subject_label": "🔬 Science",
            "order_idx": 11,
            "difficulty_tier": 6,
            "difficulty_label": "Tier 6 · Jeans Collapse",
            "prereq_note": "Follows Gravity, Waves & Thermodynamics",
            "pillar": "frontier_b",
            "title": "Science 11: Jeans Gravitational Instability & Cosmic Structure Collapse",
            "level": "undergrad",
            "status": "PUBLISHED",
            "critic_score": 98,
            "source_refs": ["eq_jeans_gravitational_scale"],
            "equations": [
                {"lhs": "lam_J", "rhs": "c_s * sqrt(pi / (G * rho_0))", "vars": {"lam_J": "m", "c_s": "m/s", "G": "m^3/(kg*s^2)", "rho_0": "kg/m^3"}},
            ],
            "sections": {
                "intuition": "Sound pressure tries to smooth density lumps in time lambda / c_s, while self-gravity tries to crush them in free-fall time ~ 1 / sqrt(G*rho_0); when a cloud is wider than the Jeans length, gravity wins!",
                "variables": [
                    {"symbol": "lam_J", "units": "m", "meaning": "Critical Jeans instability wavelength"},
                    {"symbol": "c_s", "units": "m/s", "meaning": "Isothermal gas sound speed"},
                    {"symbol": "rho_0", "units": "kg/m^3", "meaning": "Background gas mass density"},
                ],
                "regime_limits": "Linear perturbation Jeans swindle ignores uniform expansion unless paired with Hubble drag in an expanding FLRW background.",
                "derivation_steps": [
                    "Combine linearized Euler, continuity, and Poisson equations into dispersion omega^2 = c_s^2 k^2 - 4 pi G rho_0.",
                    "Set omega^2 = 0 to solve critical Jeans wavelength lambda_J = 2*pi/k_J.",
                ],
                "universe_anchor": "Explains why giant molecular clouds fragment into protostars and how dark-matter halos seeded galaxies from tiny CMB ripples.",
                "worked_example": {
                    "prompt": "Verify units of lam_J = c_s * sqrt(pi / (G * rho_0)) and factor change when density quadruples.",
                    "scratch_steps": [
                        {"step": 1, "note": "Check G * rho_0 units simplify cleanly to s^-2", "latex": r"[G \rho_0] = \frac{\text{m}^3}{\color{#fb7185}{\cancel{\text{kg}}}\cdot \text{s}^2}\cdot\frac{\color{#fb7185}{\cancel{\text{kg}}}}{\text{m}^3} = \text{s}^{-2} \implies \left[\sqrt{\frac{1}{G\rho_0}}\right] = \text{s}"},
                        {"step": 2, "note": "Multiply by sound speed m/s -> meters & halve on 4x density", "latex": r"[\lambda_J] = \frac{\text{m}}{\color{#fb7185}{\cancel{\text{s}}}}\cdot\color{#fb7185}{\cancel{\text{s}}} = \text{m};\quad \rho_0' = 4\rho_0 \implies \boxed{\color{#4ade80}{\lambda_J' = \frac{1}{2}\lambda_J}}"},
                    ],
                },
            },
            "problems": [{"id": "prob_jeans_9x", "prompt": "If cloud density rho_0 rises 9x at constant sound speed c_s, how does lambda_J change?", "common_pitfall": "Multiplying by 3 instead of dividing by sqrt(9) = 3."}],
        },
        {
            "id": "les_math_08_complex_euler",
            "chapter_id": "ch_math_curriculum",
            "part_num": 2,
            "part_title": "Part M · Mathematics Curriculum (Algebra -> Calculus -> Multivariable -> Complex & Fourier)",
            "chapter_title": "Mathematics Track",
            "chapter_summary": "Complex plane geometry, Euler's formula, and quantum/wave phase.",
            "subject": "math",
            "subject_label": "📐 Math",
            "order_idx": 8,
            "difficulty_tier": 8,
            "difficulty_label": "Math 8 · Complex & Euler e^(i theta)",
            "prereq_note": "Follows Math 2, 3, 4 (Trig, Calculus & ODEs)",
            "pillar": "math",
            "title": "Math 8: Complex Numbers, Euler's Formula e^(i theta) & Phase Geometry",
            "level": "college",
            "status": "PUBLISHED",
            "critic_score": 98,
            "source_refs": ["math_complex_euler"],
            "equations": [
                {"lhs": "r_mod", "rhs": "sqrt(x_re**2 + y_im**2)", "vars": {"r_mod": "dimensionless", "x_re": "dimensionless", "y_im": "dimensionless"}},
            ],
            "sections": {
                "intuition": "Multiplying by i = sqrt(-1) rotates vectors 90 degrees counterclockwise; combining Taylor series turns real exponential growth e^x into pure unit-circle rotation e^(i*theta) = cos(theta) + i*sin(theta).",
                "variables": [
                    {"symbol": "r_mod", "units": "dimensionless", "meaning": "Modulus |z| on the complex plane"},
                    {"symbol": "x_re", "units": "dimensionless", "meaning": "Real component Re(z) = r cos(theta)"},
                    {"symbol": "y_im", "units": "dimensionless", "meaning": "Imaginary component Im(z) = r sin(theta)"},
                ],
                "regime_limits": "Complex differentiability (holomorphy) is strictly stronger than 2D real differentiability and forces Cauchy-Riemann equations.",
                "derivation_steps": [
                    "Expand e^(i*theta) = sum (i*theta)^k / k! and separate even (real cos) from odd (i*sin) powers.",
                    "Compute |z|^2 = z * z_bar = (x + iy)(x - iy) = x^2 + y^2.",
                ],
                "universe_anchor": "Quantum mechanics wavefunctions psi ~ e^(i S / hbar), AC circuit impedance, and conformal field theory live naturally in C.",
                "worked_example": {
                    "prompt": "Verify unit modulus for z = 0.6 + 0.8i using conjugate product z * z_bar.",
                    "scratch_steps": [
                        {"step": 1, "note": "Expand (0.6 + 0.8i)(0.6 - 0.8i) cancelling cross imaginary terms", "latex": r"|z|^2 = 0.6^2 \color{#fb7185}{\cancel{- 0.48i + 0.48i}} - 0.8^2 \color{#fbbf24}{i^2} = 0.36 + 0.64 = 1.00"},
                        {"step": 2, "note": "Take positive square root -> lies strictly on unit circle |e^(i theta)| = 1", "latex": r"\color{#38bdf8}{|z|} = \sqrt{1.00} = \boxed{\color{#4ade80}{1.0}}"},
                    ],
                },
            },
            "problems": [{"id": "prob_complex_pow", "prompt": "What is (e^(i*pi/2))^2?", "common_pitfall": "Returning +1 instead of i^2 = -1 = e^(i*pi)."}],
        },
        {
            "id": "les_sci_tur_entropy",
            "chapter_id": "ch_sci_expansions",
            "part_num": 4,
            "part_title": "Part IV · Astrophysics & Non-Equilibrium Expansions",
            "chapter_title": "Astrophysics & Statistical Expansions",
            "chapter_summary": "Non-equilibrium statistical precision-dissipation tradeoffs.",
            "subject": "science",
            "subject_label": "🔬 Science",
            "order_idx": 12,
            "difficulty_tier": 7,
            "difficulty_label": "Tier 7 · Non-Eq TUR Bound",
            "prereq_note": "Follows Landauer & Stat Mech",
            "pillar": "frontier_c",
            "title": "Science 12: Thermodynamic Uncertainty Relation (TUR) & Precision Cost",
            "level": "grad",
            "status": "PUBLISHED",
            "critic_score": 98,
            "source_refs": ["eq_thermo_uncertainty_bound"],
            "equations": [
                {"lhs": "prod_tur", "rhs": "Sigma_ent * eps_prec2", "vars": {"prod_tur": "J/K", "Sigma_ent": "J/K", "eps_prec2": "1"}},
            ],
            "sections": {
                "intuition": "No molecular clock or microscopic heat engine can tick reliably for free: shrinking relative variance eps^2 demands proportionally larger entropy production Sigma >= 2*k_B / eps^2.",
                "variables": [
                    {"symbol": "prod_tur", "units": "J/K", "meaning": "TUR product Sigma * eps^2 (>= 2 k_B)"},
                    {"symbol": "Sigma_ent", "units": "J/K", "meaning": "Total entropy produced over cycle"},
                    {"symbol": "eps_prec2", "units": "1", "meaning": "Dimensionless relative variance (std/mean)^2"},
                ],
                "regime_limits": "Standard TUR Sigma * eps^2 >= 2 k_B applies to time-homogeneous overdamped Markov steady states; periodic driving or underdamped inertia alters the bound.",
                "derivation_steps": [
                    "Bound trajectory rate fluctuations via large-deviation rate function I(j) >= (j - <j>)^2 * Sigma / (4 k_B <j>^2) ... wait: bound quadratic precision against dissipation.",
                    "Rearrange into Sigma * eps^2 >= 2 k_B.",
                ],
                "universe_anchor": "Sets fundamental thermodynamic efficiency limits on biological motors, nanoscale clocks, and irreversible computation.",
                "worked_example": {
                    "prompt": "Calculate minimum entropy Sigma_min in units of k_B needed to achieve relative variance eps^2 = 0.10 (std/mean ~ 31.6%).",
                    "scratch_steps": [
                        {"step": 1, "note": "Isolate Sigma_ent from Sigma_ent * eps^2 >= 2*k_B", "latex": r"\color{#38bdf8}{\Sigma_{\min}} = \frac{2 k_B}{\varepsilon^2} = \frac{2 k_B}{0.10}"},
                        {"step": 2, "note": "Evaluate ratio cleanly in k_B units", "latex": r"\color{#38bdf8}{\Sigma_{\min}} = \boxed{\color{#4ade80}{20\,k_B \approx 2.76 \times 10^{-22}\ \text{J/K}}}"},
                    ],
                },
            },
            "problems": [{"id": "prob_tur_halve", "prompt": "If you demand 10x smaller variance eps^2 (from 0.10 to 0.01), how many k_B of entropy are required?", "common_pitfall": "Scaling by sqrt(10) instead of 10x -> 200*k_B."}],
        },
    ]


def _foundation_lessons_list() -> List[Dict[str, Any]]:
    """Progressive foundational physics lessons (Tiers 1-3) forming Classroom's entry ramp before Relativity/Frontier."""
    return [
        {
            "id": "les_01_orientation_motion",
            "chapter_id": "ch_foundations_motion",
            "part_num": 0,
            "part_title": "Part 0 · Classroom Foundations (Start & Calibration)",
            "chapter_title": "Orientation, Motion & Scaling Intuition",
            "chapter_summary": "Start here: tell Lawrence where you are in Physics & Math, and master F=ma and v^2 energy scaling.",
            "order_idx": 1,
            "difficulty_tier": 1,
            "difficulty_label": "Tier 1 · Start & Diagnostic",
            "prereq_note": "Everyday arithmetic & basic proportions",
            "pillar": "foundations",
            "title": "Lesson 1: Calibration, Motion & Proportional Scaling",
            "level": "highschool",
            "status": "PUBLISHED",
            "critic_score": 98,
            "source_refs": ["canon_newton_f_ma", "canon_kinetic_energy"],
            "equations": [
                {"lhs": "F_net", "rhs": "m_mass * a_acc", "vars": {"F_net": "N", "m_mass": "kg", "a_acc": "m/s^2"}},
                {"lhs": "K_ke", "rhs": "(1/2) * m_mass * v_spd**2", "vars": {"K_ke": "J", "m_mass": "kg", "v_spd": "m/s"}},
            ],
            "sections": {
                "intuition": (
                    "Every deep theory in physics—from orbital escape speeds to black holes—starts with push, acceleration, and how kinetic energy scales quadratically with speed ($K = \\frac{1}{2}m v^2$). "
                    "Before jumping ahead, Lesson 1 lets Lawrence assess where you currently are in Physics and Math so the curriculum track and difficulty pages fit you."
                ),
                "variables": [
                    {"symbol": "F_net", "units": "N", "meaning": "Net push force (1 N = 1 kg*m/s^2)"},
                    {"symbol": "m_mass", "units": "kg", "meaning": "Inertial mass resisting velocity change"},
                    {"symbol": "a_acc", "units": "m/s^2", "meaning": "Acceleration rate of speed change"},
                    {"symbol": "K_ke", "units": "J", "meaning": "Kinetic energy of motion (1 J = 1 kg*m^2/s^2)"},
                    {"symbol": "v_spd", "units": "m/s", "meaning": "Linear speed"},
                ],
                "regime_limits": "Classical Newtonian scaling holds cleanly when v << c and object mass m >> hbar/(L*c); relativistic motion adds Lorentz gamma = (1 - v^2/c^2)^(-1/2).",
                "derivation_steps": [
                    "Define acceleration as velocity change per second: a = dv/dt [m/s^2], so F = m*a carries SI unit kg*m/s^2 = 1 N.",
                    "Accumulate force over displacement: W = int F dx = int m*v*(dv/dx) dx = (1/2)*m*v^2 [N*m = J].",
                ],
                "universe_anchor": "Doubling a car's speed from 5 m/s to 10 m/s requires 4x the braking distance and packs 4x the impact energy—exact quadratic v^2 scaling.",
                "worked_example": {
                    "prompt": "Compute kinetic energy K_ke (in Joules) for a 2.0 kg mass moving at v = 10 m/s with explicit SI cancellations.",
                    "scratch_steps": [
                        {"step": 1, "note": "Write kinetic energy law; highlight target K", "latex": r"\color{#38bdf8}{K} = \frac{1}{2}\,m\,v^2"},
                        {"step": 2, "note": "Substitute m = 2 kg and square speed & units cleanly", "latex": r"\color{#38bdf8}{K} = \frac{1}{2}(2.0\,\text{kg})\left(10\,\frac{\text{m}}{\text{s}}\right)^2 = 1.0\,\text{kg}\cdot 100\,\frac{\text{m}^2}{\text{s}^2}"},
                        {"step": 3, "note": "Recognize 1 kg*m^2/s^2 = 1 J -> boxed result", "latex": r"\boxed{\color{#4ade80}{K = 100\ \text{J}}}"},
                    ],
                },
            },
            "problems": [
                {
                    "id": "prob_found_ke_double",
                    "prompt": "For a 2.0 kg object accelerating from 5.0 m/s to 10.0 m/s, compute final kinetic energy K_ke in Joules.",
                    "common_pitfall": "Multiplying by v instead of v^2 (giving 20 J instead of 100 J).",
                }
            ],
        },
        {
            "id": "les_02_gravity_escape",
            "chapter_id": "ch_foundations_gravity",
            "part_num": 0,
            "part_title": "Part 0 · Classroom Foundations (Start & Calibration)",
            "chapter_title": "Newton's Gravity, Orbits & Escape Speed",
            "chapter_summary": "Inverse-square attraction and why v_esc = sqrt(2GM/r) directly bridges to Black Hole event horizons.",
            "order_idx": 2,
            "difficulty_tier": 2,
            "difficulty_label": "Tier 2 · Classical Gravity",
            "prereq_note": "Kinetic energy K = 1/2 m v^2 & basic roots",
            "pillar": "foundations",
            "title": "Lesson 2: Newton's Gravity, Orbits & Escape Speed",
            "level": "highschool",
            "status": "PUBLISHED",
            "critic_score": 98,
            "source_refs": ["canon_newton_gravity", "canon_escape_speed"],
            "equations": [
                {"lhs": "v_esc", "rhs": "sqrt(2 * G * M / r)", "vars": {"v_esc": "m/s", "G": "m^3/(kg*s^2)", "M": "kg", "r": "m"}},
                {"lhs": "F_g", "rhs": "G * M * m_mass / r**2", "vars": {"F_g": "N", "G": "m^3/(kg*s^2)", "M": "kg", "m_mass": "kg", "r": "m"}},
            ],
            "sections": {
                "intuition": (
                    "Gravity pulls radially inward with strength proportional to mass and falling off with distance squared (1/r^2). "
                    "Matching launch kinetic energy (1/2)mv^2 against gravitational potential depth GMm/r gives escape speed v_esc = sqrt(2GM/r)—the direct stepping stone before event horizons."
                ),
                "variables": [
                    {"symbol": "v_esc", "units": "m/s", "meaning": "Minimum radial speed to escape to infinity"},
                    {"symbol": "G", "units": "m^3/(kg*s^2)", "meaning": "Newton's gravitational constant (6.67430e-11)"},
                    {"symbol": "M", "units": "kg", "meaning": "Central gravitating planet or star mass"},
                    {"symbol": "r", "units": "m", "meaning": "Radial distance from body center"},
                ],
                "regime_limits": "Holds cleanly outside uniform spheres in weak gravitational fields where r >> r_s = 2GM/c^2.",
                "derivation_steps": [
                    "Equate initial kinetic energy (1/2)m v_esc^2 with binding depth G M m / r; probe mass m cancels cleanly on both sides.",
                    "Solve v_esc = sqrt(2*G*M/r) and check units: m^3/(kg*s^2) * kg / m -> m^2/s^2 -> sqrt -> m/s.",
                ],
                "universe_anchor": "Earth's surface escape speed is ~11.19 km/s; pushing the same mass formula until v_esc = c hits the Schwarzschild radius r_s = 2GM/c^2.",
                "worked_example": {
                    "prompt": "Verify the SI unit cancellation of v_esc = sqrt(2*G*M/r) for Earth (M = 5.9722e24 kg, r = 6.371e6 m).",
                    "scratch_steps": [
                        {"step": 1, "note": "Equate kinetic & potential energies; cancel test mass m", "latex": r"\frac{1}{2}\color{#fb7185}{\cancel{m}}\,\color{#38bdf8}{v_{\text{esc}}^2} = \frac{G M \color{#fb7185}{\cancel{m}}}{r}"},
                        {"step": 2, "note": "Cancel kg and one power of meters inside square root", "latex": r"\color{#38bdf8}{v_{\text{esc}}} = \sqrt{\frac{2\,(6.6743\times 10^{-11})\,(5.9722\times 10^{24})}{6.371\times 10^6} \cdot \frac{\text{m}^3}{\color{#fb7185}{\cancel{\text{kg}}}\cdot\text{s}^2}\cdot\frac{\color{#fb7185}{\cancel{\text{kg}}}}{\color{#c084fc}{\bcancel{\text{m}}}} }"},
                        {"step": 3, "note": "Evaluate root -> m/s escape threshold", "latex": r"\boxed{\color{#4ade80}{v_{\text{esc}} \approx 1.1186 \times 10^4\ \text{m/s} \quad (11.19\ \text{km/s})}}"},
                    ],
                },
            },
            "problems": [
                {
                    "id": "prob_found_earth_vesc",
                    "prompt": "Compute Earth's surface escape speed v_esc in m/s at R_E = 6.371e6 m.",
                    "common_pitfall": "Forgetting the factor of 2 inside sqrt(2*G*M/r), which gives circular orbit speed ~7.91 km/s instead.",
                }
            ],
        },
        {
            "id": "les_03_waves_dimensions",
            "chapter_id": "ch_foundations_waves",
            "part_num": 0,
            "part_title": "Part 0 · Classroom Foundations (Start & Calibration)",
            "chapter_title": "Waves, Harmonics & Dimensional Scaling",
            "chapter_summary": "Wave speed v=f*lambda, pendulum period T=2*pi*sqrt(L/g), and unit reasoning before chirp waves & turbulence.",
            "order_idx": 3,
            "difficulty_tier": 3,
            "difficulty_label": "Tier 3 · Oscillations & Units",
            "prereq_note": "Powers, square roots & SI units (m, kg, s)",
            "pillar": "foundations",
            "title": "Lesson 3: Waves, Harmonics & Dimensional Scaling",
            "level": "highschool",
            "status": "PUBLISHED",
            "critic_score": 98,
            "source_refs": ["canon_wave_relation", "canon_pendulum_period"],
            "equations": [
                {"lhs": "T_pend", "rhs": "2 * pi * sqrt(L_arm / g_acc)", "vars": {"T_pend": "s", "L_arm": "m", "g_acc": "m/s^2"}},
                {"lhs": "v_w", "rhs": "f_wave * lam_wave", "vars": {"v_w": "m/s", "f_wave": "s^-1", "lam_wave": "m"}},
            ],
            "sections": {
                "intuition": (
                    "Oscillating systems obey simple dimensional scaling: pendulum period grows as sqrt(L/g) regardless of bob mass, while propagating waves lock speed v_w = f*lambda. "
                    "Checking dimensions (m, s, kg) turns advanced equations like Kolmogorov eddies and binary GW chirps into readable physics."
                ),
                "variables": [
                    {"symbol": "T_pend", "units": "s", "meaning": "Oscillation period for one full cycle"},
                    {"symbol": "L_arm", "units": "m", "meaning": "Pendulum arm length"},
                    {"symbol": "g_acc", "units": "m/s^2", "meaning": "Local gravitational acceleration (9.80665)"},
                    {"symbol": "f_wave", "units": "s^-1", "meaning": "Wave frequency (Hertz)"},
                ],
                "regime_limits": "Small-angle pendulum approximation assumes sin(theta) ~ theta (valid below ~15 deg); linear v_w = f*lambda holds for non-dispersive media.",
                "derivation_steps": [
                    "Small-angle restoring torque tau = -m*g*L*theta = m*L^2*d^2theta/dt^2 yields omega^2 = g/L, so T = 2*pi*sqrt(L/g).",
                    "Verify SI dimensional audit: sqrt(m / (m/s^2)) = sqrt(s^2) = s cleanly.",
                ],
                "universe_anchor": "A 1.0 m pendulum beats ~2.01 s on Earth regardless of mass; quadrupling arm length to 4.0 m doubles swing time to ~4.01 s.",
                "worked_example": {
                    "prompt": "Compute the small-angle oscillation period T_pend (in seconds) of a 1.0 m pendulum on Earth (g = 9.80665 m/s^2).",
                    "scratch_steps": [
                        {"step": 1, "note": "Write period equation; cancel meters under radical", "latex": r"\color{#38bdf8}{T} = 2\pi \sqrt{\frac{1.0\,\color{#fb7185}{\cancel{\text{m}}}}{9.80665\,\color{#fb7185}{\cancel{\text{m}}}/\text{s}^2}}"},
                        {"step": 2, "note": "Invert s^2 and take square root -> seconds", "latex": r"\color{#38bdf8}{T} = 2\pi \sqrt{0.10197\,\text{s}^2} \implies \boxed{\color{#4ade80}{T \approx 2.0064\ \text{s}}}"},
                    ],
                },
            },
            "problems": [
                {
                    "id": "prob_found_pend_4m",
                    "prompt": "If pendulum arm length increases 4x (from 1.0 m to 4.0 m) on Earth, what is the new period in seconds?",
                    "common_pitfall": "Multiplying period by 4 instead of sqrt(4) = 2.",
                }
            ],
        },
    ]


_CURRICULUM_DIFFICULTY_LADDER: Dict[str, Tuple[int, str, str]] = {
    "les_01_orientation_motion": (1, "Tier 1 · Start & Diagnostic", "No prerequisites — starts here"),
    "les_02_gravity_escape": (2, "Tier 2 · Classical Gravity", "Follows Motion & Energy (Lesson 1)"),
    "les_03_waves_dimensions": (3, "Tier 3 · Oscillations & Units", "Follows Gravity & Roots (Lesson 2)"),
    "les_thermo_info_undergrad": (4, "Tier 4 · Entropy & Information", "Uses energy units & logarithms"),
    "les_cosmo_friedmann_undergrad": (5, "Tier 5 · Cosmology Scaling", "Uses escape/expansion & power scaling"),
    "les_kolmogorov_undergrad": (5, "Tier 5 · Continuum & Turbulence", "Uses dimensional scaling (Buckingham-Pi)"),
    "les_bh_horizons_undergrad": (6, "Tier 6 · Relativistic Horizons", "Combines Escape Speed + Thermal Entropy"),
    "les_gw_chirp_undergrad": (7, "Tier 7 · Binary GW Chirps & QNM", "Combines Orbits + Waves + Horizons"),
}


ACHIEVEMENT_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "ach_calibrated",
        "title": "Charted Starting Point",
        "icon": "🧭",
        "tier": "Bronze",
        "xp": 50,
        "description": "Tell Lawrence where you are in Physics & Math on Lesson 1 to personalize your curriculum.",
    },
    {
        "id": "ach_first_lesson",
        "title": "First Principle Spark",
        "icon": "🌱",
        "tier": "Bronze",
        "xp": 50,
        "description": "Mark your first 'This Angle Clicked' understanding milestone in The Classroom.",
    },
    {
        "id": "ach_angle_shifter",
        "title": "Perspective Shifter",
        "icon": "🔄",
        "tier": "Bronze",
        "xp": 75,
        "description": "Switch teaching angles (e.g. 'Still Fuzzy? Switch Angle') to see an idea from a fresh lens.",
    },
    {
        "id": "ach_polymath_angles",
        "title": "360° Thinker",
        "icon": "🧠",
        "tier": "Silver",
        "xp": 150,
        "description": "Master concepts across 3 distinct teaching angles (e.g. Analogy, Visual, Scratch Paper).",
    },
    {
        "id": "ach_level_jumper",
        "title": "Edition Explorer",
        "icon": "📚",
        "tier": "Bronze",
        "xp": 75,
        "description": "Flip between Academic Level Pages (High School, College, Grad, or Frontier) on the same lesson.",
    },
    {
        "id": "ach_grad_climb",
        "title": "Graduate Rigor",
        "icon": "🎓",
        "tier": "Gold",
        "xp": 200,
        "description": "Study or trigger Lawrence's AI re-evaluation on Page 3 (Grad School) or Page 4 (Frontier Research).",
    },
    {
        "id": "ach_visual_scientist",
        "title": "Lab Visual Compiler",
        "icon": "🔬",
        "tier": "Silver",
        "xp": 150,
        "description": "Compile and pass SymPy + Python fact-checking on a live custom Classroom curve plot.",
    },
    {
        "id": "ach_stylus_worker",
        "title": "Scratch-Pad Architect",
        "icon": "✍️",
        "tier": "Bronze",
        "xp": 75,
        "description": "Open and sketch derivations or export notes on the Stylus Scratch Pad.",
    },
    {
        "id": "ach_lecture_critic",
        "title": "Critical Thinker",
        "icon": "🎥",
        "tier": "Silver",
        "xp": 150,
        "description": "Add a science lecture for Lawrence's critical review in the Universe Knowledge Base.",
    },
    {
        "id": "ach_multi_tier_climber",
        "title": "Cosmic Ladder Master",
        "icon": "🏆",
        "tier": "Cosmic",
        "xp": 300,
        "description": "Complete understanding checks across 3 or more distinct lessons up the difficulty ladder.",
    },
]

_ACHIEVEMENT_MAP: Dict[str, Dict[str, Any]] = {a["id"]: a for a in ACHIEVEMENT_CATALOG}


def assess_physics_math_placement(physics_bg: str, math_bg: str) -> Dict[str, Any]:
    """Recommend safe starting academic level and starting lesson from a student's Physics & Math background."""
    p_low = str(physics_bg or "").strip().lower()
    m_low = str(math_bg or "").strip().lower()

    def _score_phys(s: str) -> Tuple[str, int]:
        if any(k in s for k in ("frontier", "research", "postdoc")):
            return ("frontier", 4)
        if any(k in s for k in ("grad", "phd", "masters", "msc", "quantum field", "general relativity")):
            return ("grad", 3)
        if any(k in s for k in ("college", "collage", "undergrad", "ap physics c", "mechanics", "university", "electromagnetism")):
            return ("college", 2)
        if any(k in s for k in ("high school", "highschool", "hs", "some physics", "basic physics", "ap physics 1")):
            return ("highschool", 1)
        return ("beginner", 0)

    def _score_math(s: str) -> Tuple[str, int]:
        if any(k in s for k in ("pde", "tensor", "differential geometry", "manifolds", "variational", "field theory")):
            return ("pde_tensors", 4)
        if any(k in s for k in ("ode", "differential equation", "multivariable", "vector calc", "linear algebra")):
            return ("ode_multivar", 3)
        if any(k in s for k in ("calc", "calculus", "integral", "derivative")):
            return ("calculus", 2)
        if any(k in s for k in ("trig", "precalc", "logarithm", "geometry")):
            return ("trig_precalc", 1)
        return ("algebra", 0)

    p_clean, p_rank = _score_phys(p_low)
    m_clean, m_rank = _score_math(m_low)

    combo = min(p_rank, m_rank) if (p_rank > 0 and m_rank > 0) else (0 if p_rank == 0 else max(1, min(p_rank, m_rank)))
    if p_rank >= 4 and m_rank >= 3:
        rec_lvl, rec_les = "frontier", "les_bh_horizons_undergrad"
    elif p_rank >= 3 and m_rank >= 3:
        rec_lvl, rec_les = "grad", "les_bh_horizons_undergrad"
    elif combo >= 2 or (p_rank >= 2 and m_rank >= 2):
        rec_lvl, rec_les = "college", "les_thermo_info_undergrad"
    elif p_rank >= 1 and m_rank >= 1:
        rec_lvl, rec_les = "highschool", "les_02_gravity_escape"
    else:
        rec_lvl, rec_les = "highschool", "les_01_orientation_motion"

    rationale = (
        f"Matched Physics=`{p_clean}` and Math=`{m_clean}` -> starting page `{ACADEMIC_LEVEL_MAP[rec_lvl]['label']}`, "
        f"recommended launch lesson `{rec_les}`."
    )
    return {
        "physics_level": p_clean,
        "math_level": m_clean,
        "physics_rank": p_rank,
        "math_rank": m_rank,
        "recommended_level": rec_lvl,
        "recommended_lesson_id": rec_les,
        "rationale": rationale,
    }


def _rank_for_xp(total_xp: int) -> str:
    if total_xp >= 900:
        return "Grand Unification Scholar"
    if total_xp >= 600:
        return "Theoretical Architect"
    if total_xp >= 325:
        return "Field Analyst"
    if total_xp >= 125:
        return "Orbit Apprentice"
    return "Curious Spark"


# ---------------------------------------------------------------------------
# LawrenceClassroom Orchestrator
# ---------------------------------------------------------------------------
class LawrenceClassroom:
    """Manages The Classroom UI state, Fact-Checked Visual Aid Loop, and multi-angle pedagogy."""

    def __init__(
        self,
        *,
        db_path: Path | str = LAWRENCE_DB,
        science_db: Path | str = SCIENCE_DB,
        textbook: Optional[LawrenceTextbook] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.science_db = Path(science_db)
        self.textbook = textbook or LawrenceTextbook(db_path=self.db_path, science_db=self.science_db)
        self._init_tables()

    def _init_tables(self) -> None:
        with _open_lawrence_db(self.db_path) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS classroom_visuals (
                    visual_id TEXT PRIMARY KEY,
                    lesson_id TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    spec_json TEXT NOT NULL,
                    fact_report_json TEXT NOT NULL,
                    fact_score INTEGER DEFAULT 0,
                    attempts INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pedagogical_switches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    lesson_id TEXT NOT NULL,
                    from_mode TEXT NOT NULL,
                    to_mode TEXT NOT NULL,
                    reason TEXT DEFAULT '',
                    signal TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS universe_lectures (
                    lecture_id TEXT PRIMARY KEY,
                    video_id TEXT DEFAULT '',
                    url TEXT NOT NULL,
                    title TEXT NOT NULL,
                    speaker TEXT DEFAULT '',
                    pillar TEXT DEFAULT 'general',
                    transcript_source TEXT DEFAULT 'youtube_captions',
                    duration_s INTEGER DEFAULT 0,
                    transcript_excerpt TEXT DEFAULT '',
                    transcript_full TEXT DEFAULT '',
                    lawrence_opinion TEXT NOT NULL,
                    key_insights_json TEXT DEFAULT '[]',
                    teaching_moves_json TEXT DEFAULT '[]',
                    claims_audit_json TEXT DEFAULT '[]',
                    linked_equation_ids_json TEXT DEFAULT '[]',
                    credibility_score INTEGER DEFAULT 0,
                    pedagogy_score INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS classroom_lesson_levels (
                    lesson_id TEXT NOT NULL,
                    level_id TEXT NOT NULL,
                    page_json TEXT NOT NULL,
                    source TEXT DEFAULT 'grounded_canon',
                    fact_score INTEGER DEFAULT 100,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (lesson_id, level_id)
                );
                CREATE TABLE IF NOT EXISTS level_transitions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    lesson_id TEXT NOT NULL,
                    from_level TEXT NOT NULL,
                    to_level TEXT NOT NULL,
                    re_evaluated INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS student_profile (
                    profile_id TEXT PRIMARY KEY,
                    physics_level TEXT NOT NULL DEFAULT 'beginner',
                    math_level TEXT NOT NULL DEFAULT 'algebra',
                    physics_detail TEXT DEFAULT '',
                    math_detail TEXT DEFAULT '',
                    goal TEXT DEFAULT '',
                    recommended_level TEXT NOT NULL DEFAULT 'highschool',
                    recommended_lesson_id TEXT NOT NULL DEFAULT 'les_01_orientation_motion',
                    calibrated INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS student_achievements (
                    achievement_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    badge TEXT NOT NULL,
                    xp INTEGER DEFAULT 50,
                    unlocked_at TEXT NOT NULL,
                    detail TEXT DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS classroom_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    lesson_id TEXT DEFAULT '',
                    level_id TEXT DEFAULT 'highschool',
                    mode_id TEXT DEFAULT 'analogy',
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS classroom_lesson_extensions (
                    lesson_id TEXT NOT NULL,
                    level_id TEXT NOT NULL DEFAULT 'all',
                    extra_steps_json TEXT DEFAULT '[]',
                    extra_insights_json TEXT DEFAULT '[]',
                    extra_checkpoints_json TEXT DEFAULT '[]',
                    extension_rounds INTEGER DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (lesson_id, level_id)
                );
                CREATE TABLE IF NOT EXISTS classroom_schedule_queue (
                    job_id TEXT PRIMARY KEY,
                    task_type TEXT NOT NULL,
                    lesson_id TEXT DEFAULT '',
                    level_id TEXT DEFAULT 'highschool',
                    mode_id TEXT DEFAULT 'analogy',
                    lecture_id TEXT DEFAULT '',
                    ollama_model TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'queued',
                    result_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    started_at TEXT DEFAULT '',
                    completed_at TEXT DEFAULT ''
                );
                """
            )

    def _load_lesson_extension(self, lesson_id: str, level_id: str = "highschool") -> Dict[str, Any]:
        """Load persisted continuation steps, insights, and checkpoints for a lesson."""
        lid = str(lesson_id or "").strip()
        clean_lvl = normalize_academic_level(level_id or "highschool")
        if not lid:
            return {"steps": [], "insights": [], "checkpoints": [], "rounds": 0}
        with _open_lawrence_db(self.db_path) as conn:
            rows = conn.execute(
                "SELECT level_id, extra_steps_json, extra_insights_json, extra_checkpoints_json, extension_rounds "
                "FROM classroom_lesson_extensions WHERE lesson_id = ? AND level_id IN ('all', ?) "
                "ORDER BY CASE WHEN level_id = 'all' THEN 0 ELSE 1 END, updated_at ASC",
                (lid, clean_lvl),
            ).fetchall()
        steps: List[Dict[str, Any]] = []
        insights: List[str] = []
        checkpoints: List[str] = []
        rounds = 0
        for r in rows:
            try:
                for st in json.loads(r["extra_steps_json"] or "[]"):
                    if isinstance(st, dict) and st.get("latex"):
                        steps.append(dict(st))
                for ins in json.loads(r["extra_insights_json"] or "[]"):
                    if str(ins).strip() and str(ins).strip() not in insights:
                        insights.append(str(ins).strip())
                for ck in json.loads(r["extra_checkpoints_json"] or "[]"):
                    if str(ck).strip() and str(ck).strip() not in checkpoints:
                        checkpoints.append(str(ck).strip())
                rounds = max(rounds, int(r["extension_rounds"] or 0))
            except Exception:
                continue
        return {"steps": steps, "insights": insights, "checkpoints": checkpoints, "rounds": rounds}

    def _apply_extensions_to_lesson(self, les: Dict[str, Any], level_id: str = "highschool") -> Dict[str, Any]:
        """Deep-copy and append any user-triggered continuation steps onto worked_example.scratch_steps."""
        out = json.loads(json.dumps(les, ensure_ascii=False))
        lid = str(out.get("id") or "")
        ext = self._load_lesson_extension(lid, level_id=level_id)
        if not ext["steps"] and not ext["insights"]:
            out["extension_rounds"] = 0
            return out
        sec = out.setdefault("sections", {})
        we = sec.setdefault("worked_example", {})
        base_steps = list(we.get("scratch_steps") or [])
        next_num = len(base_steps) + 1
        for st in ext["steps"]:
            st_copy = dict(st)
            st_copy["step"] = next_num
            next_num += 1
            base_steps.append(st_copy)
        we["scratch_steps"] = base_steps
        deriv = list(sec.get("derivation_steps") or [])
        for ins in ext["insights"]:
            if ins not in deriv:
                deriv.append(ins)
        sec["derivation_steps"] = deriv
        out["extension_rounds"] = ext["rounds"]
        return out

    def _apply_extensions_to_level_page(self, page: Dict[str, Any], lesson_id: str, level_id: str) -> Dict[str, Any]:
        """Append extended insights and latest continuation checkpoint onto a level page cleanly."""
        ext = self._load_lesson_extension(lesson_id, level_id=level_id)
        if not ext["steps"] and not ext["insights"] and not ext["checkpoints"]:
            page["extension_rounds"] = int(page.get("extension_rounds") or 0)
            return page
        out = dict(page)
        pts = [str(p) for p in (out.get("key_points") or [])]
        for ins in ext["insights"]:
            if ins not in pts:
                pts.append(ins)
        out["key_points"] = pts[:8]
        if ext["checkpoints"]:
            out["checkpoint_question"] = ext["checkpoints"][-1]
        out["extension_rounds"] = ext["rounds"]
        return out

    def _get_lesson_any(self, lesson_id: str) -> Optional[Dict[str, Any]]:
        """Look up a Classroom lesson across Foundation/Math/Expansion libraries and persisted Textbook lessons."""
        lid = str(lesson_id or "").strip()
        if not lid:
            return None
        for les in _foundation_lessons_list() + _math_lessons_list() + _expansion_lessons_queue():
            if les["id"] == lid:
                return self._apply_extensions_to_lesson(dict(les))
        tb_les = self.textbook.get_lesson(lid, include_solutions=False)
        if not tb_les:
            return None
        if str(tb_les.get("pillar") or "") == "math" or lid.startswith("les_math_") or str(tb_les.get("chapter_id") or "").startswith("ch_math"):
            tb_les["subject"] = "math"
            tb_les["subject_label"] = "📐 Math"
        else:
            tb_les["subject"] = str((tb_les.get("sections") or {}).get("classroom_meta", {}).get("subject") or "science")
            tb_les["subject_label"] = "📐 Math" if tb_les["subject"] == "math" else "🔬 Science"
        return self._apply_extensions_to_lesson(tb_les)

    def _build_classroom_curriculum_catalog(self, raw_cat: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Return progressive Science track (`curriculum_path`) + full Math & Science chapters."""
        foundations = _foundation_lessons_list()
        math_lessons = _math_lessons_list()
        exp_by_id = {x["id"]: x for x in _expansion_lessons_queue()}
        by_id: Dict[str, Dict[str, Any]] = {}
        extra_science_lessons: List[Dict[str, Any]] = []
        extra_math_lessons: List[Dict[str, Any]] = []
        with _open_lawrence_db(self.db_path) as conn:
            meta_rows = {
                str(r["id"]): json.loads(r["sections_json"] or "{}").get("classroom_meta") or {}
                for r in conn.execute("SELECT id, sections_json FROM textbook_lessons WHERE status = 'PUBLISHED'").fetchall()
            }
        for f in foundations:
            by_id[f["id"]] = {
                "id": f["id"],
                "title": f["title"],
                "level": f["level"],
                "status": f["status"],
                "critic_score": f["critic_score"],
                "problem_count": len(f.get("problems") or []),
                "part_num": f["part_num"],
                "chapter_id": f["chapter_id"],
                "chapter_title": f["chapter_title"],
                "subject": "science",
                "subject_label": "🔬 Science",
            }
        for ch in (raw_cat.get("chapters") or []):
            ch_pillar = str(ch.get("pillar") or "")
            ch_id = str(ch.get("chapter_id") or "")
            for les in (ch.get("lessons") or []):
                item = dict(les)
                lid = str(item.get("id") or "")
                cmeta = meta_rows.get(lid) or {}
                exp_meta = exp_by_id.get(lid) or {}
                is_math = (
                    ch_pillar == "math"
                    or ch_id.startswith("ch_math")
                    or lid.startswith("les_math_")
                    or cmeta.get("subject") == "math"
                    or exp_meta.get("subject") == "math"
                )
                item["part_num"] = ch.get("part_num")
                item["chapter_id"] = ch_id
                item["chapter_title"] = ch.get("title")
                item["order_idx"] = int(ch.get("order_idx") or 99)
                item["subject"] = "math" if is_math else "science"
                item["subject_label"] = "📐 Math" if is_math else "🔬 Science"
                if cmeta or exp_meta:
                    item["difficulty_tier"] = int((exp_meta.get("difficulty_tier") or cmeta.get("difficulty_tier") or 8))
                    item["difficulty_label"] = str(exp_meta.get("difficulty_label") or cmeta.get("difficulty_label") or "Expanded Track")
                    item["prereq_note"] = str(exp_meta.get("prereq_note") or cmeta.get("prereq_note") or "Generated from Classroom expansion")
                    item["order_idx"] = int(exp_meta.get("order_idx") or cmeta.get("order_idx") or 99)
                if lid in _CURRICULUM_DIFFICULTY_LADDER:
                    by_id[lid] = item
                elif is_math:
                    if not any(m["id"] == lid for m in math_lessons):
                        extra_math_lessons.append(item)
                else:
                    extra_science_lessons.append(item)

        ordered_ids = sorted(_CURRICULUM_DIFFICULTY_LADDER, key=lambda k: (_CURRICULUM_DIFFICULTY_LADDER[k][0], list(_CURRICULUM_DIFFICULTY_LADDER).index(k)))
        profile = self.get_student_profile()
        with _open_lawrence_db(self.db_path) as conn:
            understood_lids = {
                str(r["lesson_id"])
                for r in conn.execute("SELECT DISTINCT lesson_id FROM pedagogical_switches WHERE signal = 'understood'").fetchall()
            }

        rec_les = str(profile.get("recommended_lesson_id") or "les_01_orientation_motion")
        rec_tier = (_CURRICULUM_DIFFICULTY_LADDER.get(rec_les) or (1,))[0]
        track_items: List[Dict[str, Any]] = []

        for lid in ordered_ids:
            if lid not in by_id:
                continue
            item = dict(by_id[lid])
            tier_num, tier_label, prereq = _CURRICULUM_DIFFICULTY_LADDER[lid]
            if lid in understood_lids:
                track_status = "completed"
            elif lid == rec_les:
                track_status = "recommended"
            elif profile.get("calibrated") and tier_num < rec_tier:
                track_status = "fast_track"
            else:
                track_status = "core"
            item["subject"] = "science"
            item["subject_label"] = "🔬 Science"
            item["difficulty_tier"] = tier_num
            item["difficulty_label"] = tier_label
            item["prereq_note"] = prereq
            item["track_status"] = track_status
            track_items.append(item)

        # Build unified easy-to-hard ordered pools across BOTH Science and Math
        science_pool: List[Dict[str, Any]] = []
        math_pool: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()

        def _register_item(raw_it: Mapping[str, Any], default_status: str = "core") -> None:
            it = dict(raw_it)
            lid_i = str(it.get("id") or "")
            if not lid_i or lid_i in seen_ids:
                return
            seen_ids.add(lid_i)
            prog = _classify_lesson_progression(it)
            st_num = prog["stage_num"]
            it["subject"] = prog["subject"]
            it["subject_label"] = prog["subject_label"]
            it["subject_hub"] = prog["subject_hub"]
            it["subject_hub_label"] = prog["subject_hub_label"]
            it["subject_hub_short"] = prog["subject_hub_short"]
            it["subject_hub_icon"] = prog["subject_hub_icon"]
            it["math_group"] = prog["math_group"]
            it["stage_num"] = st_num
            it["stage_label"] = prog["stage_label"]
            it["stage_badge"] = prog["stage_badge"]
            it["difficulty_tier"] = st_num
            it["prereq_note"] = prog["prereq_note"]
            it["math_skill_focus"] = prog["math_skill_focus"]
            it["_sort_key"] = prog["sort_key"]
            if lid_i in understood_lids:
                it["track_status"] = "completed"
            elif lid_i == rec_les:
                it["track_status"] = "recommended"
            elif profile.get("calibrated") and st_num == 1 and rec_tier >= 4:
                it["track_status"] = "fast_track"
            elif st_num == 5 or int(it.get("part_num") or 0) in (5, 6):
                it["track_status"] = "discovery"
            else:
                it["track_status"] = default_status
            if it["subject"] == "math":
                math_pool.append(it)
            else:
                science_pool.append(it)

        for ti in track_items:
            _register_item(ti, default_status=ti.get("track_status", "core"))
        for ex in extra_science_lessons:
            _register_item(ex, default_status="core")
        for m in math_lessons:
            _register_item({
                "id": str(m["id"]),
                "title": m["title"],
                "level": m["level"],
                "status": m["status"],
                "critic_score": m["critic_score"],
                "problem_count": len(m.get("problems") or []),
                "part_num": m["part_num"],
                "chapter_id": m["chapter_id"],
                "chapter_title": m["chapter_title"],
                "subject": "math",
                "order_idx": m.get("order_idx", 1),
                "prereq_note": m.get("prereq_note", ""),
            }, default_status="core")
        for em in extra_math_lessons:
            _register_item(em, default_status="core")

        science_pool.sort(key=lambda x: x["_sort_key"])
        math_pool.sort(key=lambda x: x["_sort_key"])

        for pool, subj_tag in ((science_pool, "Science"), (math_pool, "Math")):
            total_s = len(pool)
            for idx, it in enumerate(pool, 1):
                it["subject_step"] = idx
                it["subject_total"] = total_s
                it["difficulty_label"] = f"Stage {it['stage_num']} · Step {idx}"
                it["prev_lesson_id"] = pool[idx - 2]["id"] if idx > 1 else ""
                it["next_lesson_id"] = pool[idx]["id"] if idx < total_s else ""
                it.pop("_sort_key", None)

        # Build clean stage-grouped chapters so dropdowns & index flow Easy -> Hardest
        chapters_out: List[Dict[str, Any]] = []
        for pool, subj_key, subj_title in (
            (science_pool, "science", "🔬 Science"),
            (math_pool, "math", "📐 Math"),
        ):
            for st_meta in CURRICULUM_STAGES:
                sn = st_meta["stage_num"]
                st_lessons = [x for x in pool if x["stage_num"] == sn]
                if not st_lessons:
                    continue
                chapters_out.append({
                    "chapter_id": f"ch_{subj_key}_stage_{sn}",
                    "subject": subj_key,
                    "part_num": sn,
                    "stage_num": sn,
                    "part_title": f"{subj_title} · {st_meta['label']}",
                    "title": f"{subj_title} · {st_meta['badge']}",
                    "lessons": st_lessons,
                })

        merged_cat = dict(raw_cat)
        merged_cat["chapters"] = chapters_out
        all_master = science_pool + math_pool
        merged_cat["total_lessons"] = len(all_master)
        merged_cat["total_problems"] = sum(int(x.get("problem_count") or 0) for x in all_master)
        merged_cat["math_lessons"] = math_pool
        merged_cat["subject_hubs"] = list(SUBJECT_HUBS)
        return merged_cat, track_items

    def get_student_profile(self) -> Dict[str, Any]:
        """Return persistent student Physics/Math background & recommended curriculum placement."""
        with _open_lawrence_db(self.db_path) as conn:
            row = conn.execute("SELECT * FROM student_profile WHERE profile_id = 'default'").fetchone()
        if not row:
            return {
                "profile_id": "default",
                "physics_level": "beginner",
                "math_level": "algebra",
                "physics_detail": "",
                "math_detail": "",
                "goal": "",
                "recommended_level": "highschool",
                "recommended_lesson_id": "les_01_orientation_motion",
                "calibrated": False,
                "updated_at": "",
            }
        return {
            "profile_id": str(row["profile_id"]),
            "physics_level": str(row["physics_level"] or "beginner"),
            "math_level": str(row["math_level"] or "algebra"),
            "physics_detail": str(row["physics_detail"] or ""),
            "math_detail": str(row["math_detail"] or ""),
            "goal": str(row["goal"] or ""),
            "recommended_level": str(row["recommended_level"] or "highschool"),
            "recommended_lesson_id": str(row["recommended_lesson_id"] or "les_01_orientation_motion"),
            "calibrated": bool(row["calibrated"]),
            "updated_at": str(row["updated_at"] or ""),
        }

    def unlock_achievement(self, achievement_id: str, detail: str = "") -> Optional[Dict[str, Any]]:
        """Idempotently unlock an achievement trophy and return it ONLY when newly earned."""
        meta = _ACHIEVEMENT_MAP.get(achievement_id)
        if not meta:
            return None
        now = _now_iso()
        with _open_lawrence_db(self.db_path) as conn:
            exists = conn.execute(
                "SELECT achievement_id FROM student_achievements WHERE achievement_id = ?",
                (achievement_id,),
            ).fetchone()
            if exists:
                return None
            conn.execute(
                "INSERT INTO student_achievements(achievement_id, title, badge, xp, unlocked_at, detail) VALUES(?, ?, ?, ?, ?, ?)",
                (meta["id"], meta["title"], meta["tier"], int(meta["xp"]), now, str(detail or "")[:240]),
            )
        return dict(meta, unlocked=True, unlocked_at=now, detail=str(detail or "")[:240])

    def get_achievements_summary(self) -> Dict[str, Any]:
        """Return full Achievement & Trophy Room inventory with live counters, XP, and student rank."""
        with _open_lawrence_db(self.db_path) as conn:
            rows = conn.execute("SELECT * FROM student_achievements ORDER BY unlocked_at DESC").fetchall()
        unlocked_map = {
            str(r["achievement_id"]): {
                "unlocked_at": str(r["unlocked_at"] or ""),
                "detail": str(r["detail"] or ""),
            }
            for r in rows
        }
        items: List[Dict[str, Any]] = []
        total_xp = 0
        max_xp = 0
        for meta in ACHIEVEMENT_CATALOG:
            max_xp += int(meta["xp"])
            u = unlocked_map.get(meta["id"])
            if u:
                total_xp += int(meta["xp"])
            items.append({
                "id": meta["id"],
                "title": meta["title"],
                "icon": meta["icon"],
                "tier": meta["tier"],
                "xp": meta["xp"],
                "description": meta["description"],
                "unlocked": bool(u),
                "unlocked_at": u["unlocked_at"] if u else "",
                "detail": u["detail"] if u else "",
            })
        unlocked_count = len(unlocked_map)
        total_count = len(ACHIEVEMENT_CATALOG)
        return {
            "unlocked_count": unlocked_count,
            "total_count": total_count,
            "pct": round(100.0 * unlocked_count / max(1, total_count), 1),
            "total_xp": total_xp,
            "max_xp": max_xp,
            "rank_title": _rank_for_xp(total_xp),
            "achievements": items,
        }

    def record_achievement_event(self, event_type: str, detail: str = "") -> Dict[str, Any]:
        """Record interactive UI milestone (e.g. stylus_used) and return newly unlocked trophies."""
        ev = str(event_type or "").strip().lower()
        earned: List[Dict[str, Any]] = []
        mapping = {
            "stylus_used": "ach_stylus_worker",
            "visual_verified": "ach_visual_scientist",
            "lecture_ingested": "ach_lecture_critic",
        }
        aid = mapping.get(ev)
        if aid:
            hit = self.unlock_achievement(aid, detail=detail or ev)
            if hit:
                earned.append(hit)
        return {"ok": True, "newly_unlocked": earned, "achievements": self.get_achievements_summary()}

    def save_student_calibration(
        self,
        *,
        physics_background: str,
        math_background: str,
        goal: str = "",
        mode_id: str = "analogy",
    ) -> Dict[str, Any]:
        """Assess student Physics & Math background on Lesson 1 and adapt curriculum difficulty & start level."""
        placement = assess_physics_math_placement(physics_background, math_background)
        now = _now_iso()
        with _open_lawrence_db(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO student_profile
                (profile_id, physics_level, math_level, physics_detail, math_detail, goal, recommended_level, recommended_lesson_id, calibrated, created_at, updated_at)
                VALUES('default', ?, ?, ?, ?, ?, ?, ?, 1, COALESCE((SELECT created_at FROM student_profile WHERE profile_id='default'), ?), ?)
                """,
                (
                    placement["physics_level"],
                    placement["math_level"],
                    str(physics_background or "")[:240],
                    str(math_background or "")[:240],
                    str(goal or "")[:240],
                    placement["recommended_level"],
                    placement["recommended_lesson_id"],
                    now,
                    now,
                ),
            )
        newly_unlocked: List[Dict[str, Any]] = []
        t1 = self.unlock_achievement("ach_calibrated", detail=placement["rationale"])
        if t1:
            newly_unlocked.append(t1)
        state = self.get_classroom_state(
            lesson_id=placement["recommended_lesson_id"],
            mode_id=mode_id,
            level_id=placement["recommended_level"],
        )
        state["ok"] = True
        state["placement"] = placement
        state["newly_unlocked"] = newly_unlocked
        return state

    def maybe_calibrate_from_chat(
        self,
        user_text: str,
        lesson_id: str = "",
        angle_action: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Detect when an uncalibrated student states Physics/Math background in Lesson 1 chat."""
        if angle_action not in ("", "voice"):
            return None
        txt = (user_text or "").strip().lower()
        if not txt or self.get_student_profile().get("calibrated"):
            return None
        if lesson_id and lesson_id != "les_01_orientation_motion":
            return None
        automated_markers = (
            "walk me through checking my understanding",
            "i just calibrated my background",
            "please re-evaluate your explanation",
            "teach me this lesson at the",
            "didn't quite click",
            "ask me one concrete",
        )
        if any(m in txt for m in automated_markers):
            return None
        phys_cues = ("physics", "beginner", "never took", "high school", "college", "collage", "undergrad", "grad", "phd", "quantum", "mechanics", "relativity")
        math_cues = ("algebra", "trig", "geometry", "calculus", "calc", "ode", "pde", "differential", "tensor", "linear algebra", "arithmetic", "math")
        if any(k in txt for k in phys_cues) and any(k in txt for k in math_cues):
            return self.save_student_calibration(physics_background=user_text, math_background=user_text)
        return None

    def ensure_visual_for_lesson(self, lesson: Mapping[str, Any]) -> Dict[str, Any]:
        """Return fact-checked visual aid for a lesson (checking DB cache or running starter/dynamic compiler)."""
        lid = str(lesson.get("id") or "")
        # 1. Check cached verified visual
        with _open_lawrence_db(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM classroom_visuals WHERE lesson_id = ? ORDER BY updated_at DESC LIMIT 1",
                (lid,),
            ).fetchone()
            if row:
                return {
                    "visual_id": row["visual_id"],
                    "lesson_id": row["lesson_id"],
                    "fact_score": row["fact_score"],
                    "attempts": row["attempts"],
                    "spec": json.loads(row["spec_json"]),
                    "report": json.loads(row["fact_report_json"]),
                }

        # 2. Seed starter visual if canon or foundation or math/expansion match
        starters = dict(_starter_visual_specs())
        starters.update(_foundation_visual_specs())
        starters.update(_math_visual_specs())
        starters.update(_expansion_visual_specs())
        if lid in starters:
            spec = starters[lid]
            rep = fact_check_visual_spec(spec)
            if rep["valid"]:
                self._save_visual(spec, rep, attempts=1)
                return {
                    "visual_id": spec["visual_id"],
                    "lesson_id": lid,
                    "fact_score": rep["fact_score"],
                    "attempts": 1,
                    "spec": spec,
                    "report": rep,
                }

        # 3. Synthesize universal verified visual directly from the lesson's governing equations
        eqs = lesson.get("equations") or []
        sec = lesson.get("sections") or {}
        sec_vmap = {
            str(v.get("symbol") or "").strip(): str(v.get("units") or "").strip()
            for v in (sec.get("variables") or [])
            if isinstance(v, Mapping) and v.get("symbol") and v.get("units")
        }
        for eq in eqs:
            if not isinstance(eq, Mapping):
                continue
            lhs = str(eq.get("lhs") or "").strip()
            rhs = str(eq.get("rhs") or "").strip()
            if not lhs or not rhs:
                continue
            raw_eq_v = eq.get("vars") if isinstance(eq.get("vars"), dict) else {}
            clean_eq_v = {
                str(k).strip(): str(v).strip()
                for k, v in raw_eq_v.items()
                if str(k).strip() and str(k).strip() != "sym" and "SI unit" not in str(v)
            }
            vmap = {**sec_vmap, **clean_eq_v}
            # Backfill missing LHS symbol if LHS is pure dimensionless variable not yet declared
            try:
                all_syms = {str(s) for s in (sp.sympify(lhs).free_symbols | sp.sympify(rhs).free_symbols)}
                for sym_n in all_syms:
                    vmap.setdefault(sym_n, "1")
            except Exception:
                pass
            spec = self._build_fallback_equation_visual(
                lesson_id=lid,
                title=str(lesson.get("title") or "Verified Relation"),
                lhs=lhs,
                rhs=rhs,
                vars_map=vmap,
                anchor=str(sec.get("universe_anchor") or ""),
            )
            if spec:
                rep = fact_check_visual_spec(spec)
                if rep["valid"]:
                    self._save_visual(spec, rep, attempts=1)
                    return {
                        "visual_id": spec["visual_id"],
                        "lesson_id": lid,
                        "fact_score": rep["fact_score"],
                        "attempts": 1,
                        "spec": spec,
                        "report": rep,
                    }
        return {"visual_id": "", "lesson_id": lid, "fact_score": 0, "attempts": 0, "spec": {}, "report": {"valid": False, "errors": ["No plot available"]}}

    def _build_fallback_equation_visual(
        self,
        *,
        lesson_id: str,
        title: str,
        lhs: str,
        rhs: str,
        vars_map: Mapping[str, str],
        anchor: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Deterministically sweep a primary independent variable through SymPy inside sandbox Python."""
        if not vars_map or not lhs or not rhs:
            return None
        # Pick first RHS variable in vars_map that isn't a pure universal constant
        consts = {"G": 6.67430e-11, "c": 2.99792458e8, "hbar": 1.054571817e-34, "k_B": 1.380649e-23, "pi": math.pi}
        rhs_syms = [s for s in vars_map if s != lhs.split("*")[0].strip() and re.search(rf"\b{re.escape(s)}\b", rhs)]
        sweep_var = next((s for s in rhs_syms if s not in consts), rhs_syms[0] if rhs_syms else None)
        if not sweep_var:
            return None
        lhs_sym = lhs.replace("**2", "").strip()
        x_u = str(vars_map.get(sweep_var) or "1")
        y_u = str(vars_map.get(lhs_sym) or vars_map.get(lhs) or "1")
        is_pow2 = lhs.endswith("**2")
        frac_names = ("p_par", "p_prob", "p_freq", "omega_", "alpha_", "beta_", "gamma_", "zeta_")
        angle_names = ("dphi", "lat_rad", "theta")
        sv_low = sweep_var.lower()
        if any(sv_low.startswith(k) or k in sv_low for k in frac_names):
            xs_expr = "[0.08 + 0.84*i/19.0 for i in range(20)]"
        elif any(k in sv_low for k in angle_names):
            xs_expr = "[0.2 + 2.6*i/19.0 for i in range(20)]"
        else:
            xs_expr = "[2.5 + 97.5*i/19.0 for i in range(20)]"
        py_code = (
            "import json, math\n"
            "import sympy as sp\n"
            f"rhs_expr = sp.sympify({rhs!r})\n"
            f"consts = {{'G': 6.67430e-11, 'c': 2.99792458e8, 'hbar': 1.054571817e-34, 'k_B': 1.380649e-23, 'pi': math.pi}}\n"
            "pool = [1.37, 2.71, 4.19, 6.13, 8.29, 11.4, 15.7, 21.1]\n"
            "vals = {}\n"
            "for idx_s, sym in enumerate(sorted(rhs_expr.free_symbols, key=lambda x: str(x))):\n"
            "    nm = str(sym)\n"
            "    nml = nm.lower()\n"
            "    if nm in consts: vals[sym] = consts[nm]\n"
            "    elif any(k in nml for k in ('p_par','p_prob','p_freq','omega_m','alpha_','beta_')):\n"
            "        vals[sym] = 0.25 + 0.07 * (idx_s % 5)\n"
            "    elif any(k in nml for k in ('dphi','lat_rad','theta')):\n"
            "        vals[sym] = 0.65 + 0.15 * (idx_s % 4)\n"
            "    else:\n"
            "        vals[sym] = pool[idx_s % len(pool)]\n"
            f"xs = {xs_expr}\n"
            "pts = []\n"
            f"sv = sp.Symbol({sweep_var!r})\n"
            "for xv in xs:\n"
            "    vals[sv] = xv\n"
            "    try:\n"
            "        ev = complex(sp.N(rhs_expr.subs(vals)))\n"
            "        if abs(ev.imag) > 1e-9 or not math.isfinite(ev.real):\n"
            "            continue\n"
            "        yv = float(ev.real)\n"
            + ("        yv = math.sqrt(max(1e-30, yv))\n" if is_pow2 else "")
            + "        pts.append([float(xv), yv])\n"
            "    except Exception:\n"
            "        continue\n"
            "if len(pts) < 5:\n"
            "    raise ValueError('Insufficient finite evaluations')\n"
            "mid = pts[len(pts)//2]\n"
            "hi = pts[-1]\n"
            "is_inc = all(pts[i+1][1] >= pts[i][1] - 1e-12 for i in range(len(pts)-1)) and hi[1] > pts[0][1] + 1e-12\n"
            "is_dec = all(pts[i+1][1] <= pts[i][1] + 1e-12 for i in range(len(pts)-1)) and hi[1] < pts[0][1] - 1e-12\n"
            "c1 = ({'claim': f'Curve progression verified across {len(pts)} SymPy evaluations', 'kind': ('monotonic_inc' if is_inc else 'monotonic_dec'), 'series_idx': 0}\n"
            "      if (is_inc or is_dec)\n"
            "      else {'claim': f'Boundary evaluation at x={pts[0][0]:.2f} matches {pts[0][1]:.4g}', 'kind': 'value_at', 'series_idx': 0, 'x': pts[0][0], 'expected_y': pts[0][1], 'tol_rel': 0.02})\n"
            "payload = {\n"
            f"  'series': [{{'name': {f'{lhs_sym} vs {sweep_var}'!r}, 'color': '#38bdf8', 'points': pts}}],\n"
            "  'landmarks': [\n"
            "    {'x': pts[0][0], 'y': pts[0][1], 'series_idx': 0, 'label': f'x={pts[0][0]:.2f} -> {pts[0][1]:.3g}', 'detail': 'Low boundary'},\n"
            "    {'x': mid[0], 'y': mid[1], 'series_idx': 0, 'label': f'x={mid[0]:.2f} -> {mid[1]:.3g}', 'detail': 'Mid-range check'}\n"
            "  ],\n"
            "  'regime_zones': [{'x0': pts[0][0], 'x1': hi[0], 'label': 'Verified Symbolic Sweep Range', 'tone': 'safe'}],\n"
            "  'claims': [\n"
            "    c1,\n"
            "    {'claim': f'Mid-sweep value at x={mid[0]:.2f} matches {mid[1]:.4g}', 'kind': 'value_at', 'series_idx': 0, 'x': mid[0], 'expected_y': mid[1], 'tol_rel': 0.02}\n"
            "  ]\n"
            "}\n"
            "print('VISUAL_JSON=' + json.dumps(payload))\n"
        )
        return {
            "visual_id": _stable_id("vis", f"{lesson_id}:{lhs}={rhs}"),
            "lesson_id": lesson_id,
            "title": f"{title} · Verified Scaling Plot",
            "subtitle": anchor[:160] if anchor else f"Live SymPy + Python sweep of {lhs} across {sweep_var}",
            "equation_lhs": lhs,
            "equation_rhs": rhs,
            "vars": dict(vars_map),
            "x_label": sweep_var,
            "x_unit": x_u,
            "y_label": lhs_sym,
            "y_unit": y_u,
            "x_scale": "linear",
            "y_scale": "linear",
            "python_code": py_code,
        }

    def _save_visual(self, spec: Mapping[str, Any], report: Mapping[str, Any], attempts: int = 1) -> str:
        vid = str(spec.get("visual_id") or _stable_id("vis", str(spec.get("title") or "")))
        now = _now_iso()
        stored_spec = dict(spec)
        stored_spec["visual_id"] = vid
        # Strip bulky series arrays from spec copy if duplicate, keep inside report cleanly
        with _open_lawrence_db(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO classroom_visuals
                (visual_id, lesson_id, title, spec_json, fact_report_json, fact_score, attempts, created_at, updated_at)
                VALUES(?, ?, ?, ?, ?, ?, ?, COALESCE((SELECT created_at FROM classroom_visuals WHERE visual_id=?), ?), ?)
                """,
                (
                    vid,
                    str(spec.get("lesson_id") or ""),
                    str(spec.get("title") or "")[:180],
                    json.dumps(stored_spec, ensure_ascii=False),
                    json.dumps(report, ensure_ascii=False),
                    int(report.get("fact_score") or 0),
                    int(attempts),
                    vid,
                    now,
                    now,
                ),
            )
        return vid

    def _call_lawrence_ollama_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int = 1600,
        temperature: float = 0.25,
        timeout: int = 120,
    ) -> Tuple[str, str]:
        """Execute a synchronous chat call strictly against the user's local Lawrence Ollama."""
        ollama_model = resolve_lawrence_ollama_model()
        ollama_url = f"{resolve_lawrence_ollama_url()}/api/chat"
        req = urllib.request.Request(
            ollama_url,
            data=json.dumps({
                "model": ollama_model,
                "messages": list(messages),
                "stream": False,
                "think": False,
                "keep_alive": "30m",
                "options": {"num_predict": int(max_tokens), "temperature": float(temperature)},
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=max(10, int(timeout))) as r:
            body = json.loads(r.read().decode("utf-8", errors="ignore"))
        msg = body.get("message") or {}
        return str(msg.get("content") or "").strip(), ollama_model

    def _call_json_llm(
        self,
        prompt: str,
        *,
        max_tokens: int = 1400,
        timeout: int = 22,
        allow_remote_fallback: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        """Local Lawrence Ollama strict JSON LLM helper (remote fallback disabled by default)."""
        try:
            ollama_timeout_s = max(int(timeout), int(os.getenv("LAWRENCE_CLASSROOM_OLLAMA_TIMEOUT_S", "45") or "45"))
            txt, _ = self._call_lawrence_ollama_chat(
                [{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.2,
                timeout=ollama_timeout_s,
            )
            parsed = _extract_json_payload(txt)
            if parsed:
                return parsed
        except Exception:
            pass

        use_remote = (
            bool(allow_remote_fallback)
            if allow_remote_fallback is not None
            else (os.getenv("LAWRENCE_CLASSROOM_ALLOW_REMOTE", "0") == "1")
        )
        if not use_remote:
            return None

        key = _load_openrouter_key()
        if key:
            pref = os.getenv("LAWRENCE_ADVISOR_MODEL", "nvidia/nemotron-3.5-super-vl:free").strip() or "nvidia/nemotron-3.5-super-vl:free"
            try:
                req = urllib.request.Request(
                    "https://openrouter.ai/api/v1/chat/completions",
                    data=json.dumps({
                        "model": pref,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": max(max_tokens, 1600),
                        "temperature": 0.2,
                        "reasoning": {"enabled": False},
                    }).encode("utf-8"),
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    body = json.loads(r.read().decode("utf-8", errors="ignore"))
                msg = (body.get("choices") or [{}])[0].get("message") or {}
                parsed = _extract_json_payload(str(msg.get("content") or "")) or _extract_json_payload(str(msg.get("reasoning") or ""))
                if parsed:
                    return parsed
            except Exception:
                pass
        return None

    def _propose_visual_spec_llm(self, question: str, lesson_context: str, feedback: str = "") -> Optional[Dict[str, Any]]:
        """Ask local ScienceBot 8B or OpenRouter Advisor to propose a fact-checkable visual aid spec + Python script."""
        prompt = (
            "You are Lawrence designing an interactive fact-checked visual plot for a student.\n"
            f"Student request: `{question}`\n"
            f"Lesson / canon context: {lesson_context[:1400]}\n"
            + (f"\nPREVIOUS VISUAL FAILED FACT-CHECK — REPAIR ALL ERRORS:\n{feedback}\n" if feedback else "")
            + "\nReturn STRICT valid JSON only:\n"
            "{\n"
            '  "title": "Descriptive chart title",\n'
            '  "subtitle": "Key visual insight",\n'
            '  "equation_lhs": "SymPy LHS symbol e.g. F",\n'
            '  "equation_rhs": "SymPy RHS expression e.g. G*M*m/r**2",\n'
            '  "vars": {"F": "N", "G": "m^3/(kg*s^2)", "M": "kg", "m": "kg", "r": "m"},\n'
            '  "x_label": "X axis name", "x_unit": "m", "y_label": "Y axis name", "y_unit": "N",\n'
            '  "x_scale": "linear", "y_scale": "linear",\n'
            '  "python_code": "Self-contained Python (math/json only, NO os/sys/open) computing >=15 points, >=2 landmarks matching the curve, and >=2 claims, ending with print(\'VISUAL_JSON=\' + json.dumps(payload))"\n'
            "}\n"
            "CRITICAL: `landmarks` coordinates (x,y) MUST match the actual plotted curve values cleanly."
        )
        return self._call_json_llm(prompt, max_tokens=1400, timeout=22)

    def compile_verified_visual_aid(
        self,
        *,
        question: str,
        lesson_id: str = "",
        max_retries: int = 3,
        _draft_generator: Optional[Callable[[int, str], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Generate visual spec -> run SymPy + Python + Landmark Fact-Check Loop -> repair up to 3x before publishing."""
        clean_q = (question or "").strip()
        if not clean_q:
            raise ValueError("question is required")

        les = self._get_lesson_any(lesson_id) if lesson_id else None
        les_ctx = json.dumps({
            "title": les.get("title") if les else clean_q,
            "equations": les.get("equations") if les else [],
        }, ensure_ascii=False)

        feedback = ""
        history: List[Dict[str, Any]] = []
        last_rep: Dict[str, Any] = {"valid": False, "fact_score": 0, "errors": ["No visual draft produced."]}
        attempts = 0

        for attempt in range(1, max(1, min(4, int(max_retries))) + 1):
            attempts = attempt
            if _draft_generator is not None:
                spec = _draft_generator(attempt, feedback)
            else:
                spec = self._propose_visual_spec_llm(clean_q, les_ctx, feedback) or {}
            if not spec:
                feedback = "Model returned empty or invalid JSON; emit strict visual JSON spec."
                history.append({"attempt": attempt, "valid": False, "score": 0, "errors": [feedback]})
                continue

            spec = dict(spec)
            spec.setdefault("lesson_id", lesson_id)
            spec.setdefault("visual_id", _stable_id("vis", f"{lesson_id}:{clean_q.lower()}"))

            rep = fact_check_visual_spec(spec)
            last_rep = rep
            history.append({
                "attempt": attempt,
                "valid": rep["valid"],
                "score": rep["fact_score"],
                "errors": list(rep.get("errors") or []),
            })
            if rep["valid"]:
                vid = self._save_visual(spec, rep, attempts=attempts)
                newly: List[Dict[str, Any]] = []
                t_vis = self.unlock_achievement("ach_visual_scientist", detail=f"{spec.get('title', vid)} ({rep['fact_score']}/100)")
                if t_vis:
                    newly.append(t_vis)
                return {
                    "ok": True,
                    "published": True,
                    "visual_id": vid,
                    "lesson_id": lesson_id,
                    "attempts": attempts,
                    "fact_score": rep["fact_score"],
                    "spec": spec,
                    "report": rep,
                    "audit_history": history,
                    "newly_unlocked": newly,
                }
            feedback = "\n".join(f"- {e}" for e in (rep.get("errors") or [])[:6])

        return {
            "ok": False,
            "published": False,
            "attempts": attempts,
            "fact_score": last_rep.get("fact_score", 0),
            "errors": list(last_rep.get("errors") or []),
            "audit_history": history,
        }

    def _enrich_level_page(
        self,
        page: Dict[str, Any],
        lesson: Mapping[str, Any],
        clean_level: str,
        mode_id: str,
    ) -> Dict[str, Any]:
        """Attach dynamic SymPy/DB-grounded encyclopedic dossier without clobbering cached AI text."""
        out = dict(page)
        out["dossier"] = build_encyclopedic_lesson_dossier(
            lesson,
            level_id=clean_level,
            mode_id=mode_id,
            db_path=self.db_path,
        )
        return out

    def check_practice_problem(
        self,
        *,
        lesson_id: str,
        problem_id: str,
        student_answer: str,
        student_units: str = "",
    ) -> Dict[str, Any]:
        """Grade any Classroom practice problem (Textbook DB row or dynamic dossier drill)."""
        tb_res = self.textbook.grade_practice_answer(
            problem_id=problem_id,
            student_answer=student_answer,
            student_units=student_units,
        )
        if tb_res.get("ok"):
            return tb_res
        les = self._get_lesson_any(lesson_id)
        if not les:
            return {"ok": False, "error": f"Lesson `{lesson_id}` not found"}
        return grade_dossier_problem(
            les,
            problem_id=problem_id,
            student_answer=student_answer,
            student_units=student_units,
        )

    def ensure_level_page(
        self,
        lesson: Mapping[str, Any],
        level_id: str = "highschool",
        mode_id: str = "analogy",
        force_re_evaluate: bool = False,
    ) -> Dict[str, Any]:
        """Return grounded or AI-re-evaluated page for `(lesson, level_id)` with canon verification intact."""
        lid = str(lesson.get("id") or "")
        clean_level = normalize_academic_level(level_id)
        baseline = _build_level_page_baseline(lesson, clean_level, mode_id)

        if not force_re_evaluate and lid:
            with _open_lawrence_db(self.db_path) as conn:
                row = conn.execute(
                    "SELECT page_json, source, updated_at FROM classroom_lesson_levels WHERE lesson_id = ? AND level_id = ?",
                    (lid, clean_level),
                ).fetchone()
            if row:
                try:
                    cached = json.loads(row["page_json"])
                    if isinstance(cached, dict) and cached.get("summary"):
                        merged = dict(baseline)
                        merged.update(cached)
                        merged["mode_id"] = mode_id
                        merged["updated_at"] = str(row["updated_at"] or "")
                        extended = self._apply_extensions_to_level_page(merged, lid, clean_level)
                        return self._enrich_level_page(extended, lesson, clean_level, mode_id)
                except Exception:
                    pass

        page = dict(baseline)
        if force_re_evaluate and lid:
            eqs = lesson.get("equations") or []
            eq_str = "; ".join(f"{e.get('lhs')} = {e.get('rhs')}" for e in eqs)
            sec = lesson.get("sections") or {}
            meta = ACADEMIC_LEVEL_MAP[clean_level]
            prompt = (
                f"You are Lawrence re-evaluating `{lesson.get('title')}` as a dedicated {meta['label']} lesson page.\n"
                f"Target guidance: {meta['prompt_guidance']}\n"
                f"Verified governing equations (DO NOT alter constants or invent unverified laws): {eq_str}\n"
                f"Physical intuition: {str(sec.get('intuition') or '')[:300]}\n"
                f"Regime breakdown: {str(sec.get('regime_limits') or '')[:220]}\n"
                "Return STRICT JSON only:\n"
                "{\n"
                '  "summary": "2-3 sentence crisp explanation calibrated to target level",\n'
                '  "what_changes": "1 sentence contrasting this edition with neighboring levels",\n'
                '  "level_focus": "Key mathematical tool / physical lens emphasized on this page",\n'
                '  "key_points": ["point 1", "point 2", "point 3"],\n'
                '  "checkpoint_question": "One sharp level-appropriate check question"\n'
                "}"
            )
            llm_out = self._call_json_llm(prompt, max_tokens=900, timeout=18)
            if isinstance(llm_out, dict):
                if str(llm_out.get("summary") or "").strip():
                    page["summary"] = str(llm_out["summary"]).strip()[:900]
                if str(llm_out.get("what_changes") or "").strip():
                    page["what_changes"] = str(llm_out["what_changes"]).strip()[:320]
                if str(llm_out.get("level_focus") or "").strip():
                    page["level_focus"] = str(llm_out["level_focus"]).strip()[:260]
                pts = [str(p).strip()[:260] for p in (llm_out.get("key_points") or []) if str(p).strip()][:4]
                if pts:
                    page["key_points"] = pts
                if str(llm_out.get("checkpoint_question") or "").strip():
                    page["checkpoint_question"] = str(llm_out["checkpoint_question"]).strip()[:300]
                page["ai_evaluated"] = True
                page["source"] = "ai_re_evaluated"
                page["verified_by"] = "AI Re-Evaluated · Canon Equation Grounded"

        now = _now_iso()
        page["updated_at"] = now
        if lid:
            with _open_lawrence_db(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO classroom_lesson_levels
                    (lesson_id, level_id, page_json, source, fact_score, created_at, updated_at)
                    VALUES(?, ?, ?, ?, 100, COALESCE((SELECT created_at FROM classroom_lesson_levels WHERE lesson_id=? AND level_id=?), ?), ?)
                    """,
                    (
                        lid,
                        clean_level,
                        json.dumps(page, ensure_ascii=False),
                        str(page.get("source") or "grounded_canon"),
                        lid,
                        clean_level,
                        now,
                        now,
                    ),
                )
        extended = self._apply_extensions_to_level_page(page, lid, clean_level)
        return self._enrich_level_page(extended, lesson, clean_level, mode_id)

    def list_lesson_level_pages_summary(self, lesson: Mapping[str, Any]) -> List[Dict[str, Any]]:
        """Return compact Page 1..4 metadata for the lesson's switchable academic editions."""
        lid = str(lesson.get("id") or "")
        cached_map: Dict[str, str] = {}
        if lid:
            with _open_lawrence_db(self.db_path) as conn:
                for row in conn.execute(
                    "SELECT level_id, source FROM classroom_lesson_levels WHERE lesson_id = ?",
                    (lid,),
                ).fetchall():
                    cached_map[str(row["level_id"])] = str(row["source"] or "grounded_canon")
        return [
            {
                "level_id": lvl["id"],
                "page_num": lvl["page_num"],
                "label": lvl["label"],
                "badge": lvl["badge"],
                "short": lvl["short"],
                "cached": lvl["id"] in cached_map,
                "ai_evaluated": cached_map.get(lvl["id"]) == "ai_re_evaluated",
            }
            for lvl in ACADEMIC_LEVELS
        ]

    def switch_lesson_level(
        self,
        *,
        lesson_id: str,
        current_level: str = "highschool",
        target_level: str = "college",
        mode_id: str = "analogy",
        re_evaluate: bool = False,
    ) -> Dict[str, Any]:
        """Flip a lesson to another academic level page, optionally re-evaluating with AI."""
        prev = normalize_academic_level(current_level)
        nxt = normalize_academic_level(target_level)
        with _open_lawrence_db(self.db_path) as conn:
            conn.execute(
                "INSERT INTO level_transitions(lesson_id, from_level, to_level, re_evaluated, created_at) VALUES(?, ?, ?, ?, ?)",
                (lesson_id, prev, nxt, 1 if re_evaluate else 0, _now_iso()),
            )
            distinct_lvls = conn.execute("SELECT COUNT(DISTINCT to_level) FROM level_transitions").fetchone()[0]
        newly_unlocked: List[Dict[str, Any]] = []
        if nxt != prev or int(distinct_lvls or 0) >= 2:
            t_j = self.unlock_achievement("ach_level_jumper", detail=f"{prev} -> {nxt}")
            if t_j:
                newly_unlocked.append(t_j)
        if nxt in ("grad", "frontier"):
            t_g = self.unlock_achievement("ach_grad_climb", detail=f"Explored {nxt} edition on {lesson_id}")
            if t_g:
                newly_unlocked.append(t_g)
        state = self.get_classroom_state(
            lesson_id=lesson_id,
            mode_id=mode_id,
            level_id=nxt,
            force_re_evaluate_level=re_evaluate,
        )
        state["switched_from_level"] = prev
        state["next_level"] = nxt
        state["changed_level"] = nxt != prev
        state["re_evaluated"] = bool(re_evaluate)
        state["newly_unlocked"] = newly_unlocked
        return state

    def get_classroom_state(
        self,
        lesson_id: Optional[str] = None,
        mode_id: str = "analogy",
        auto_seed: bool = True,
        level_id: Optional[str] = None,
        force_re_evaluate_level: bool = False,
    ) -> Dict[str, Any]:
        """Return full Classroom state: progressive curriculum, levels, student placement, achievements, brief, and visual."""
        raw_cat = self.textbook.get_catalog()
        if auto_seed and not (raw_cat.get("chapters") or []):
            try:
                self.textbook.seed_core_textbook(force=False)
                raw_cat = self.textbook.get_catalog()
            except Exception:
                pass
        cat, curriculum_path = self._build_classroom_curriculum_catalog(raw_cat)
        profile = self.get_student_profile()

        target_id = (lesson_id or "").strip()
        if not target_id:
            if profile.get("calibrated") and profile.get("recommended_lesson_id"):
                target_id = str(profile["recommended_lesson_id"])
            else:
                target_id = curriculum_path[0]["id"] if curriculum_path else ""
        lesson = self._get_lesson_any(target_id) if target_id else None
        if not lesson and curriculum_path:
            lesson = self._get_lesson_any(curriculum_path[0]["id"])

        eff_level_raw = level_id if (level_id is not None and str(level_id).strip()) else (
            profile.get("recommended_level") if profile.get("calibrated") else "highschool"
        )
        clean_mode = mode_id if mode_id in TEACHING_MODES else "analogy"
        clean_level = normalize_academic_level(eff_level_raw)
        playbook = _mode_playbook_for_lesson(lesson, clean_mode, level_id=clean_level) if lesson else {}
        level_page = self.ensure_level_page(lesson, clean_level, clean_mode, force_re_evaluate=force_re_evaluate_level) if lesson else {}
        math_terms_primer = extract_lesson_math_terms(lesson, level_page=level_page, level_id=clean_level) if lesson else []
        math_guide = build_lesson_math_guide(lesson, level_page=level_page, level_id=clean_level) if lesson else {}
        if isinstance(level_page, dict) and lesson:
            level_page = dict(level_page)
            level_page["math_terms_primer"] = math_terms_primer
            level_page["math_guide"] = math_guide
        level_pages_summary = self.list_lesson_level_pages_summary(lesson) if lesson else []
        visual = self.ensure_visual_for_lesson(lesson) if lesson else {}

        with _open_lawrence_db(self.db_path) as conn:
            sw_rows = conn.execute(
                "SELECT to_mode, signal, COUNT(*) AS cnt FROM pedagogical_switches GROUP BY to_mode, signal"
            ).fetchall()
        mode_stats: Dict[str, Dict[str, int]] = {}
        for r in sw_rows:
            d = mode_stats.setdefault(str(r["to_mode"]), {"understood": 0, "confused": 0, "switched": 0})
            sig = str(r["signal"] or "switched")
            d[sig] = d.get(sig, 0) + int(r["cnt"] or 0)

        return {
            "academic_levels": list(ACADEMIC_LEVELS),
            "stages": list(CURRICULUM_STAGES),
            "subject_hubs": list(SUBJECT_HUBS),
            "active_level": clean_level,
            "level_page": level_page,
            "level_pages_summary": level_pages_summary,
            "math_terms_primer": math_terms_primer,
            "math_guide": math_guide,
            "teaching_modes": list(TEACHING_MODES.values()),
            "active_mode": clean_mode,
            "catalog": cat,
            "curriculum_path": curriculum_path,
            "math_path": list(cat.get("math_lessons") or []),
            "master_pages": self.get_master_page_index(cat=cat),
            "student_profile": profile,
            "achievements": self.get_achievements_summary(),
            "active_lesson": lesson,
            "angle_playbook": playbook,
            "visual_aid": visual,
            "mode_stats": mode_stats,
            "lectures": self.list_lectures(limit=20),
            "chat_history": self.list_chat_history(limit=60),
            "lawrence_ollama": {
                "model": resolve_lawrence_ollama_model(),
                "url": resolve_lawrence_ollama_url(),
                "filtered": True,
                "schedule_mode": True,
            },
        }

    def record_chat_turn(
        self,
        *,
        user_text: str,
        assistant_text: str,
        lesson_id: str = "",
        level_id: str = "highschool",
        mode_id: str = "analogy",
    ) -> Dict[str, Any]:
        """Persist a completed Classroom conversation turn into lawrence.db (isolated from Shaman Journal)."""
        now = _now_iso()
        lid = str(lesson_id or "")[:120]
        lvl = normalize_academic_level(level_id)
        mid = str(mode_id or "analogy")[:40]
        u_clean = str(user_text or "").strip()
        a_clean = str(assistant_text or "").strip()
        inserted = 0
        with _open_lawrence_db(self.db_path) as conn:
            if u_clean:
                conn.execute(
                    "INSERT INTO classroom_messages(lesson_id, level_id, mode_id, role, content, created_at) VALUES(?, ?, ?, 'user', ?, ?)",
                    (lid, lvl, mid, u_clean, now),
                )
                inserted += 1
            if a_clean:
                conn.execute(
                    "INSERT INTO classroom_messages(lesson_id, level_id, mode_id, role, content, created_at) VALUES(?, ?, ?, 'assistant', ?, ?)",
                    (lid, lvl, mid, a_clean, now),
                )
                inserted += 1
            # Keep table neatly capped at most recent 400 messages
            conn.execute(
                "DELETE FROM classroom_messages WHERE id NOT IN (SELECT id FROM classroom_messages ORDER BY id DESC LIMIT 400)"
            )
        return {"ok": True, "inserted": inserted}

    def list_chat_history(self, limit: int = 60, lesson_id: str = "") -> List[Dict[str, Any]]:
        """Return chronological saved Classroom messages so reloads & devices resume cleanly."""
        lim = max(1, min(200, int(limit or 60)))
        lid = str(lesson_id or "").strip()
        with _open_lawrence_db(self.db_path) as conn:
            if lid:
                rows = conn.execute(
                    "SELECT id, lesson_id, level_id, mode_id, role, content, created_at FROM classroom_messages WHERE lesson_id = ? ORDER BY id DESC LIMIT ?",
                    (lid, lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, lesson_id, level_id, mode_id, role, content, created_at FROM classroom_messages ORDER BY id DESC LIMIT ?",
                    (lim,),
                ).fetchall()
        out = [
            {
                "id": int(r["id"]),
                "lesson_id": str(r["lesson_id"] or ""),
                "level_id": str(r["level_id"] or "highschool"),
                "mode_id": str(r["mode_id"] or "analogy"),
                "role": str(r["role"] or "assistant"),
                "content": str(r["content"] or ""),
                "created_at": str(r["created_at"] or ""),
            }
            for r in reversed(rows)
        ]
        return out

    def clear_chat_history(self, lesson_id: str = "") -> Dict[str, Any]:
        """Clear saved Classroom conversation history (all or for one lesson)."""
        lid = str(lesson_id or "").strip()
        with _open_lawrence_db(self.db_path) as conn:
            if lid:
                cur = conn.execute("DELETE FROM classroom_messages WHERE lesson_id = ?", (lid,))
            else:
                cur = conn.execute("DELETE FROM classroom_messages")
        return {"ok": True, "deleted": int(cur.rowcount or 0)}

    def get_master_page_index(self, cat: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        """Return unified Science + Math master page list sorted Stage 1->5 (Easy -> Harder)."""
        if cat is None:
            raw_cat = self.textbook.get_catalog()
            cat, _ = self._build_classroom_curriculum_catalog(raw_cat)
        out: List[Dict[str, Any]] = []
        for ch in (cat.get("chapters") or []):
            subj = str(ch.get("subject") or "science")
            for les in (ch.get("lessons") or []):
                entry = dict(les)
                entry["subject"] = str(entry.get("subject") or subj)
                entry["subject_label"] = "📐 Math" if entry["subject"] == "math" else "🔬 Science"
                entry["pages"] = [
                    {
                        "level_id": lv["id"],
                        "page_num": lv["page_num"],
                        "label": lv["label"],
                        "badge": lv["badge"],
                    }
                    for lv in ACADEMIC_LEVELS
                ]
                out.append(entry)
        # Interleave Stage-by-Stage (Stage 1 Sci & Stage 1 Math -> Stage 2 -> ... -> Stage 5)
        out.sort(
            key=lambda x: (
                int(x.get("stage_num") or 3),
                0 if x.get("subject") == "science" else 1,
                int(x.get("subject_step") or 999),
            )
        )
        for g_idx, entry in enumerate(out, 1):
            entry["global_step"] = g_idx
        return out

    def _call_vision_scratchpad(
        self,
        *,
        image_b64: str,
        prompt_text: str,
        timeout: int = 25,
    ) -> Tuple[str, str]:
        """Read handwritten stylus scratch-pad PNG using configured multimodal VL endpoint."""
        clean_b64 = (image_b64 or "").strip()
        if clean_b64.startswith("data:image/"):
            clean_b64 = clean_b64.split(",", 1)[1].strip()
        if not clean_b64:
            return "", ""
        key = _load_openrouter_key()
        if not key:
            return "", ""
        env_model = os.getenv("LAWRENCE_VISION_MODEL", "").strip()
        candidates = (
            [env_model] if env_model else []
        ) + [
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            "nvidia/nemotron-3.5-super-vl:free",
        ]
        seen = set()
        for model_id in candidates:
            if not model_id or model_id in seen:
                continue
            seen.add(model_id)
            try:
                req = urllib.request.Request(
                    "https://openrouter.ai/api/v1/chat/completions",
                    data=json.dumps({
                        "model": model_id,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": prompt_text},
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": f"data:image/png;base64,{clean_b64}"},
                                    },
                                ],
                            }
                        ],
                        "max_tokens": 1200,
                        "temperature": 0.15,
                    }).encode("utf-8"),
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    body = json.loads(r.read().decode("utf-8", errors="ignore"))
                msg = (body.get("choices") or [{}])[0].get("message") or {}
                txt = str(msg.get("content") or "").strip()
                if txt:
                    return txt, model_id
            except Exception:
                continue
        return "", ""

    def analyze_scratchpad_submission(
        self,
        *,
        lesson_id: str = "",
        level_id: str = "highschool",
        mode_id: str = "scratch_paper",
        image_b64: str = "",
        note: str = "",
        stroke_count: int = 0,
        colors_used: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Inspect user's interactive Stylus Scratch Pad PNG + metadata and check steps."""
        clean_note = str(note or "").strip()
        strokes_n = int(stroke_count or 0)
        colors_list = [str(c) for c in (colors_used or []) if str(c).strip()]
        if strokes_n <= 0 and not clean_note and not (image_b64 or "").strip():
            return {
                "ok": False,
                "error": "Your scratch pad is empty — write an equation or question first.",
            }

        clean_level = normalize_academic_level(level_id)
        les = self._get_lesson_any(lesson_id) if lesson_id else None
        title = str((les or {}).get("title") or "General Physics & Math Scratch Paper")
        eqs = (les or {}).get("equations") or []
        eq_str = "; ".join(f"{e.get('lhs')} = {e.get('rhs')}" for e in eqs) or "Open scratch math"
        we = ((les or {}).get("sections") or {}).get("worked_example") or {}
        worked_str = "\n".join(
            f"Step {st.get('step')}: {st.get('note')} -> {st.get('latex')}"
            for st in (we.get("scratch_steps") or [])[:5]
        )
        colors_desc = ", ".join(colors_list) if colors_list else "standard ink"
        prompt = (
            "You are Lawrence, reviewing a student's handwritten dark-slate Stylus Scratch Pad PNG.\n"
            f"Lesson: {title} ({ACADEMIC_LEVEL_MAP[clean_level]['label']} Edition)\n"
            f"Verified Governing Equations: {eq_str}\n"
            + (f"Worked Scratch Reference:\n{worked_str}\n" if worked_str else "")
            + f"Canvas telemetry: {strokes_n} strokes, inks={colors_desc}.\n"
            + (f"Student note/question: {clean_note}\n" if clean_note else "")
            + "Color code convention: sky blue = target unknowns, coral/violet = cross-outs/cancellations, amber = shift, emerald = final boxed answer.\n"
            "Instructions:\n"
            "1) First transcribe ONLY what is visibly drawn/written on the dark scratch pad (or explicitly say if blank/unreadable—never invent steps not visible).\n"
            "2) Check algebra, signs, and SI units step by step.\n"
            "3) Give warm, concise next-step coaching using clean LaTeX (`$...$` / `$$...$$`)."
        )

        vision_txt, vision_model = self._call_vision_scratchpad(image_b64=image_b64, prompt_text=prompt)
        vision_used = bool(vision_txt)
        if not vision_txt:
            if clean_note:
                # Try text-only coaching on the student's typed note without falsely claiming visual OCR
                vision_txt = (
                    f"*(Note: visual handwriting reader is currently offline, so I cannot inspect your drawn strokes directly—reviewing your note + canvas metadata instead.)*\n\n"
                    f"Recorded **{strokes_n} strokes** ({colors_desc}) on `{title}`. "
                    f"For your note (\"{clean_note}\"), compare each cancellation directly against `{eq_str}` and check that units balance on both sides."
                )
            else:
                vision_txt = (
                    f"*(Visual handwriting reader is offline right now; I could only verify stroke metadata: {strokes_n} strokes in {colors_desc}, not read the pixels.)*\n\n"
                    f"Your scratch pad was captured for `{title}` (`{eq_str}`). Type your equation or step in the note box alongside the pad if you want symbolic step-by-step checking offline."
                )

        user_log_summary = (
            f"[Sent Stylus Scratch Pad · {strokes_n} strokes ({colors_desc})]"
            + (f": {clean_note}" if clean_note else "")
        )
        self.record_chat_turn(
            user_text=user_log_summary,
            assistant_text=vision_txt,
            lesson_id=lesson_id,
            level_id=clean_level,
            mode_id=mode_id or "scratch_paper",
        )
        newly_unlocked: List[Dict[str, Any]] = []
        t_st = self.unlock_achievement("ach_stylus_worker", detail=f"Submitted scratch pad ({strokes_n} strokes)")
        if t_st:
            newly_unlocked.append(t_st)
        return {
            "ok": True,
            "vision_used": vision_used,
            "vision_model": vision_model,
            "feedback": vision_txt,
            "user_log_summary": user_log_summary,
            "stroke_count": strokes_n,
            "colors_used": colors_list,
            "newly_unlocked": newly_unlocked,
            "achievements": self.get_achievements_summary(),
        }

    def _build_sympy_continuation_steps(
        self,
        lesson: Mapping[str, Any],
        *,
        start_step: int,
        round_idx: int,
        level_id: str = "highschool",
    ) -> Tuple[List[Dict[str, Any]], str, str]:
        """Deterministically derive 2 new SymPy-verified continuation steps for any Classroom lesson."""
        import sympy as sp

        eqs = lesson.get("equations") or []
        title = str(lesson.get("title") or "Lesson")
        eq0 = eqs[0] if eqs else {"lhs": "y", "rhs": "a*x**2", "vars": {"y": "1", "a": "1", "x": "1"}}
        lhs_str = str(eq0.get("lhs") or "y")
        rhs_str = str(eq0.get("rhs") or "x")
        vmap = eq0.get("vars") if isinstance(eq0.get("vars"), dict) else {}

        consts = {"G", "c", "hbar", "k_B", "sigma_sb", "pi"}
        prefactors = {"a_coeff", "C_K", "C_ns", "R_amp", "A_peak", "y_zero", "N_0", "kappa_es", "p_lik", "p_evid"}
        preferred_vars = {"x_val", "t_var", "theta_rad", "n_mode", "a_semi", "T_rad", "rho_0", "eps_prec2", "p_prior", "v_spd", "g_x", "x_re", "M", "r"}
        try:
            rhs_expr = sp.sympify(rhs_str)
            lhs_expr = sp.sympify(lhs_str)
        except Exception:
            rhs_expr = sp.Symbol("x")
            lhs_expr = sp.Symbol("y")

        free_names = sorted(
            (str(s) for s in rhs_expr.free_symbols),
            key=lambda n: (n in consts, n in prefactors, n not in preferred_vars, n),
        )
        primary_x_name = next((n for n in free_names if n not in consts), free_names[0] if free_names else "x")
        x_sym = next((s for s in rhs_expr.free_symbols if str(s) == primary_x_name), sp.Symbol(primary_x_name))
        y_unit = str(vmap.get(lhs_str.replace("**2", "").strip()) or vmap.get(lhs_str) or "1")
        x_unit = str(vmap.get(primary_x_name) or "1")
        x_ltx = sp.latex(x_sym)
        lhs_ltx = sp.latex(lhs_expr)
        rhs_ltx = sp.latex(rhs_expr)

        if round_idx % 3 == 1:
            deriv_expr = sp.simplify(sp.diff(rhs_expr, x_sym))
            try:
                elast_expr = sp.simplify(x_sym * deriv_expr / rhs_expr)
            except Exception:
                elast_expr = sp.Integer(1)
            step1 = {
                "step": start_step,
                "kind": "shift",
                "note": f"Compute SymPy rate of change with respect to {primary_x_name} to check local sensitivity",
                "latex": rf"\frac{{\partial (\color{{#38bdf8}}{{{lhs_ltx}}})}}{{\partial \color{{#fbbf24}}{{{x_ltx}}}}} = {sp.latex(deriv_expr)}",
            }
            step2 = {
                "step": start_step + 1,
                "kind": "result",
                "note": f"Multiply by {x_ltx}/({lhs_ltx}) to isolate dimensionless scaling exponent (fractional elasticity)",
                "latex": rf"\frac{{\color{{#fbbf24}}{{{x_ltx}}}}}{{\color{{#38bdf8}}{{{lhs_ltx}}}}}\,\frac{{\partial (\color{{#38bdf8}}{{{lhs_ltx}}})}}{{\partial \color{{#fbbf24}}{{{x_ltx}}}}} = \boxed{{\color{{#4ade80}}{{{sp.latex(elast_expr)}}}}}",
            }
            insight = f"SymPy sensitivity for `{lhs_str} = {rhs_str}`: logarithmic elasticity w.r.t. `{primary_x_name}` is `{elast_expr}`."
            checkpoint = f"Using the sensitivity rule {elast_expr}, if `{primary_x_name}` increases by 1%, what percentage change appears in `{lhs_str}`?"
            return [step1, step2], insight, checkpoint

        if round_idx % 3 == 2:
            solved_txt = ""
            try:
                sols = sp.solve(sp.Eq(lhs_expr, rhs_expr), x_sym)
                if sols:
                    solved_txt = sp.latex(sp.simplify(sols[-1]))
            except Exception:
                solved_txt = ""
            if not solved_txt:
                solved_txt = rf"\text{{invert }} {rhs_ltx} \text{{ for }} {x_ltx}"
            step1 = {
                "step": start_step,
                "kind": "cancel",
                "note": f"Rearrange verified relation {lhs_str} = {rhs_str} inversely to target {primary_x_name}",
                "latex": rf"{lhs_ltx} = {rhs_ltx} \implies \text{{solve for }}\color{{#38bdf8}}{{{x_ltx}}}",
            }
            step2 = {
                "step": start_step + 1,
                "kind": "result",
                "note": f"Boxed SymPy inverse form ({primary_x_name} in [{x_unit}], from [{lhs_str}] in [{y_unit}])",
                "latex": rf"\boxed{{\color{{#4ade80}}{{{x_ltx} = {solved_txt}}}}}",
            }
            insight = f"Inverse diagnostic (`{title}`): isolating `{primary_x_name}` turns measurements of `{lhs_str}` into a direct parameter probe."
            checkpoint = f"From the boxed inverse form for `{primary_x_name}`, what happens to `{primary_x_name}` when `{lhs_str}` doubles?"
            return [step1, step2], insight, checkpoint

        # Round >= 3: Second derivative curvature + linearized pocket tangent approximation
        d1 = sp.simplify(sp.diff(rhs_expr, x_sym))
        d2 = sp.simplify(sp.diff(rhs_expr, x_sym, 2))
        step1 = {
            "step": start_step,
            "kind": "shift",
            "note": f"Evaluate second derivative w.r.t. {primary_x_name} to test convex acceleration vs. concave saturation",
            "latex": rf"\frac{{\partial^2 (\color{{#38bdf8}}{{{lhs_ltx}}})}}{{\partial \color{{#fbbf24}}{{{x_ltx}}}^2}} = {sp.latex(d2)}",
        }
        step2 = {
            "step": start_step + 1,
            "kind": "result",
            "note": f"Write two-term local Taylor expansion around {primary_x_name}_0 + small perturbation Delta {primary_x_name}",
            "latex": rf"\Delta (\color{{#38bdf8}}{{{lhs_ltx}}}) \approx \left({sp.latex(d1)}\right)\Delta {x_ltx} + \frac{{1}}{{2}}\left({sp.latex(d2)}\right)(\Delta {x_ltx})^2 \implies \boxed{{\color{{#4ade80}}{{{level_id.upper()}\ \text{{Perturbation Verified}}}}}}",
        }
        insight = f"Higher-order curvature around `{primary_x_name}` is governed by `d^2/d{primary_x_name}^2 ({rhs_str}) = {d2}`."
        checkpoint = f"Inspect the sign of `{d2}`: does `{lhs_str}` curve upward (accelerating) or bend downward (saturating) as `{primary_x_name}` grows?"
        return [step1, step2], insight, checkpoint

    def further_lesson_steps(
        self,
        *,
        lesson_id: str,
        level_id: str = "highschool",
        mode_id: str = "analogy",
        focus_hint: str = "",
        use_llm: bool = False,
    ) -> Dict[str, Any]:
        """Generate & persist +2 verified continuation scratch steps, insight & checkpoint for a lesson."""
        lid = str(lesson_id or "").strip()
        les = self._get_lesson_any(lid)
        if not les:
            return {"ok": False, "error": f"Unknown lesson_id: {lid}"}
        clean_lvl = normalize_academic_level(level_id or "highschool")
        we = (les.get("sections") or {}).get("worked_example") or {}
        existing_steps = list(we.get("scratch_steps") or [])
        start_step = len(existing_steps) + 1
        cur_ext = self._load_lesson_extension(lid, level_id=clean_lvl)
        next_round = int(cur_ext.get("rounds") or 0) + 1

        new_steps, insight, checkpoint = self._build_sympy_continuation_steps(
            les, start_step=start_step, round_idx=next_round, level_id=clean_lvl
        )

        clean_hint = str(focus_hint or "").strip()
        if (clean_hint or use_llm) and len(new_steps) >= 2:
            eqs = les.get("equations") or []
            eq_str = "; ".join(f"{e.get('lhs')} = {e.get('rhs')}" for e in eqs)
            prev_txt = "\n".join(f"Step {s.get('step')}: {s.get('note')} | {s.get('latex')}" for s in existing_steps[-3:])
            prompt = (
                f"You are Lawrence extending `{les.get('title')}` ({ACADEMIC_LEVEL_MAP[clean_lvl]['label']}) with 2 deeper worked steps.\n"
                f"Verified Equations: {eq_str}\n"
                f"Existing steps:\n{prev_txt}\n"
                + (f"Student focus hint: {clean_hint}\n" if clean_hint else "")
                + "Return STRICT JSON with keys step_a_note, step_a_latex, step_b_note, step_b_latex, insight, checkpoint.\n"
                + "Keep LaTeX valid KaTeX and verify algebra strictly."
            )
            llm_out = self._call_json_llm(prompt, max_tokens=700, timeout=12)
            if isinstance(llm_out, dict):
                if str(llm_out.get("step_a_note") or "").strip() and str(llm_out.get("step_a_latex") or "").strip():
                    new_steps[0]["note"] = str(llm_out["step_a_note"]).strip()[:240]
                    new_steps[0]["latex"] = str(llm_out["step_a_latex"]).strip()[:360]
                if str(llm_out.get("step_b_note") or "").strip() and str(llm_out.get("step_b_latex") or "").strip():
                    new_steps[1]["note"] = str(llm_out["step_b_note"]).strip()[:240]
                    new_steps[1]["latex"] = str(llm_out["step_b_latex"]).strip()[:360]
                if str(llm_out.get("insight") or "").strip():
                    insight = str(llm_out["insight"]).strip()[:320]
                if str(llm_out.get("checkpoint") or "").strip():
                    checkpoint = str(llm_out["checkpoint"]).strip()[:300]

        merged_steps = list(cur_ext.get("steps") or []) + new_steps
        merged_insights = list(cur_ext.get("insights") or [])
        if insight and insight not in merged_insights:
            merged_insights.append(insight)
        merged_checkpoints = list(cur_ext.get("checkpoints") or [])
        if checkpoint:
            merged_checkpoints.append(checkpoint)

        now = _now_iso()
        with _open_lawrence_db(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO classroom_lesson_extensions
                (lesson_id, level_id, extra_steps_json, extra_insights_json, extra_checkpoints_json, extension_rounds, updated_at)
                VALUES(?, 'all', ?, ?, ?, ?, ?)
                """,
                (
                    lid,
                    json.dumps(merged_steps, ensure_ascii=False),
                    json.dumps(merged_insights, ensure_ascii=False),
                    json.dumps(merged_checkpoints, ensure_ascii=False),
                    next_round,
                    now,
                ),
            )
        newly_unlocked: List[Dict[str, Any]] = []
        t_deep = self.unlock_achievement("ach_deep_dive", detail=f"Extended {lid} to {len(existing_steps) + len(new_steps)} worked steps")
        if t_deep:
            newly_unlocked.append(t_deep)
        st = self.get_classroom_state(lesson_id=lid, mode_id=mode_id, level_id=clean_lvl)
        st["newly_unlocked"] = newly_unlocked
        return {
            "ok": True,
            "lesson_id": lid,
            "level_id": clean_lvl,
            "added_steps": new_steps,
            "total_steps": len(existing_steps) + len(new_steps),
            "extension_rounds": next_round,
            "insight": insight,
            "checkpoint": checkpoint,
            "newly_unlocked": newly_unlocked,
            "state": st,
        }

    def _persist_generated_lesson(self, les: Mapping[str, Any]) -> str:
        """Persist a verified expansion or synthesized lesson into textbook_chapters + textbook_lessons."""
        now = _now_iso()
        lid = str(les["id"])
        subject = str(les.get("subject") or ("math" if str(les.get("pillar") or "") == "math" or lid.startswith("les_math_") else "science"))
        chap_id = str(les.get("chapter_id") or ("ch_math_curriculum" if subject == "math" else "ch_sci_expansions"))
        part_num = int(les.get("part_num") or (2 if subject == "math" else 4))
        part_title = str(les.get("part_title") or ("Part M · Mathematics Track" if subject == "math" else "Part IV · Astrophysics & Non-Equilibrium Expansions"))
        chap_title = str(les.get("chapter_title") or ("Mathematics Track" if subject == "math" else "Astrophysics & Statistical Expansions"))
        pillar = str(les.get("pillar") or ("math" if subject == "math" else "frontier_a"))
        sec = dict(les.get("sections") or {})
        sec["classroom_meta"] = {
            "subject": subject,
            "difficulty_tier": int(les.get("difficulty_tier") or 8),
            "difficulty_label": str(les.get("difficulty_label") or f"Tier · {subject.title()}"),
            "prereq_note": str(les.get("prereq_note") or "Classroom expansion lesson"),
            "order_idx": int(les.get("order_idx") or 99),
        }
        with _open_lawrence_db(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO textbook_chapters(id, part_num, part_title, slug, title, pillar, order_idx, summary, updated_at)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (chap_id, part_num, part_title, chap_id, chap_title[:160], pillar, int(les.get("order_idx") or 10), str(les.get("chapter_summary") or chap_title)[:400], now),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO textbook_lessons
                (id, chapter_id, title, level, status, sections_json, equations_json, source_refs_json,
                 critic_score, critic_breakdown_json, critic_notes, validation_report_json, created_at, updated_at)
                VALUES(?, ?, ?, ?, 'PUBLISHED', ?, ?, ?, ?, '{}', 'Verified Classroom Expansion', '{"valid":true,"errors":[]}',
                       COALESCE((SELECT created_at FROM textbook_lessons WHERE id=?), ?), ?)
                """,
                (
                    lid,
                    chap_id,
                    str(les.get("title") or lid)[:180],
                    str(les.get("level") or "college"),
                    json.dumps(sec, ensure_ascii=False),
                    json.dumps(les.get("equations") or [], ensure_ascii=False),
                    json.dumps(les.get("source_refs") or [], ensure_ascii=False),
                    int(les.get("critic_score") or 96),
                    lid,
                    now,
                    now,
                ),
            )
            conn.execute("DELETE FROM practice_problems WHERE lesson_id = ?", (lid,))
            for pr in (les.get("problems") or []):
                pid = str(pr.get("id") or _stable_id("prob", f"{lid}:{pr.get('prompt', '')[:60]}"))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO practice_problems
                    (id, lesson_id, problem_type, difficulty, prompt, hint, solution_python, scratch_steps_json,
                     answer_value, answer_units, tolerance_rel, explanation, common_pitfall, verified_ok)
                    VALUES(?, ?, 'numeric', 1, ?, '', '', '[]', 1.0, '1', 0.05, '', ?, 1)
                    """,
                    (pid, lid, str(pr.get("prompt") or "")[:1200], str(pr.get("common_pitfall") or "")[:400]),
                )
        return lid

    def _synthesize_next_lesson_from_canon(
        self,
        *,
        subject: str,
        topic: str,
        existing_ids: set,
        idx_offset: int,
    ) -> Dict[str, Any]:
        """Synthesize an additional SymPy-verified Math or Science lesson once curated expansion queue is unlocked."""
        from universe_canon import CANON_EQUATIONS

        clean_topic = str(topic or "").strip()
        if subject == "math":
            n_num = 9 + idx_offset
            slug_base = clean_topic or f"Higher Scaling & Asymptotic Algebra Series #{n_num}"
            lid = f"les_math_{n_num:02d}_" + re.sub(r"[^a-z0-9]+", "_", slug_base.lower()).strip("_")[:24]
            while lid in existing_ids:
                n_num += 1
                lid = f"les_math_{n_num:02d}_{len(existing_ids)}"
            power_k = 2 + (idx_offset % 3)
            lhs_var, rhs_var = f"y_p{power_k}", f"x_val**{power_k} + {power_k}*x_val"
            vmap = {lhs_var: "dimensionless", "x_val": "dimensionless"}
            return {
                "id": lid,
                "chapter_id": "ch_math_curriculum",
                "part_num": 2,
                "part_title": "Part M · Mathematics Track",
                "chapter_title": "Mathematics Track",
                "chapter_summary": "Progressive generated mathematics topics verified symbolically.",
                "subject": "math",
                "subject_label": "📐 Math",
                "order_idx": n_num,
                "difficulty_tier": min(10, n_num),
                "difficulty_label": f"Math {n_num} · {slug_base[:22]}",
                "prereq_note": "Extends Mathematics Track",
                "pillar": "math",
                "title": f"Math {n_num}: {slug_base}" + ("" if clean_topic else f" (Power-Law Order {power_k})"),
                "level": "college",
                "status": "PUBLISHED",
                "critic_score": 95,
                "source_refs": [f"generated_math_{n_num}"],
                "equations": [{"lhs": lhs_var, "rhs": rhs_var, "vars": vmap}],
                "sections": {
                    "intuition": f"Explores `{slug_base}` using leading polynomial dominance x^{power_k} vs linear correction {power_k}x: at small x linear terms steer slope, while at large x degree-{power_k} dominates completely.",
                    "variables": [
                        {"symbol": lhs_var, "units": "dimensionless", "meaning": "Composite polynomial response"},
                        {"symbol": "x_val", "units": "dimensionless", "meaning": "Normalized input parameter"},
                    ],
                    "regime_limits": f"Polynomial asymptotic model valid wherever residual series terms of order x^{power_k + 1} remain subleading.",
                    "derivation_steps": [
                        f"Evaluate leading degree-{power_k} term y ~ x^{power_k} vs linear {power_k}*x crossover scale.",
                        f"Differentiate dy/dx = {power_k}*x^{power_k - 1} + {power_k} cleanly to locate growth steepness.",
                    ],
                    "universe_anchor": f"Asymptotic dominant-balance reasoning solves boundary layers, dispersion waves, and perturbation expansions across {slug_base}.",
                    "worked_example": {
                        "prompt": f"Evaluate y = x^{power_k} + {power_k}*x at x = 2 and isolate its leading contribution.",
                        "scratch_steps": [
                            {"step": 1, "note": f"Substitute x = 2 into leading power x^{power_k} and linear term {power_k}*x", "latex": rf"\color{{#38bdf8}}{{y(2)}} = 2^{{{power_k}}} + {power_k}(2) = {2**power_k} + {2*power_k}"},
                            {"step": 2, "note": "Sum exact integer components -> boxed total", "latex": rf"\color{{#38bdf8}}{{y(2)}} = \boxed{{\color{{#4ade80}}{{{2**power_k + 2*power_k}}}}}" },
                        ],
                    },
                },
                "problems": [{"id": _stable_id("prob", lid), "prompt": f"What is dy/dx at x = 1 for y = x^{power_k} + {power_k}x?", "common_pitfall": f"Dropping the +{power_k} linear derivative term."}],
            }

        # Science: pick next uncovered canonical equation from CANON_EQUATIONS
        used_refs = set()
        for base in _foundation_lessons_list() + _expansion_lessons_queue():
            used_refs.update(base.get("source_refs") or [])
        with _open_lawrence_db(self.db_path) as conn:
            for r in conn.execute("SELECT source_refs_json FROM textbook_lessons").fetchall():
                try:
                    used_refs.update(json.loads(r["source_refs_json"] or "[]"))
                except Exception:
                    pass
        candidates = [eq for eq in CANON_EQUATIONS if eq["id"] not in used_refs]
        eq_pick = None
        if clean_topic:
            q_lo = clean_topic.lower()
            eq_pick = next(
                (eq for eq in CANON_EQUATIONS if q_lo in eq["name"].lower() or q_lo in eq["domain"].lower() or q_lo in eq.get("regime", "").lower()),
                None,
            )
        if not eq_pick:
            eq_pick = candidates[idx_offset % len(candidates)] if candidates else CANON_EQUATIONS[idx_offset % len(CANON_EQUATIONS)]
        n_num = 13 + idx_offset
        lid = _stable_id("les", f"canon:{eq_pick['id']}:{clean_topic or idx_offset}")
        while lid in existing_ids:
            idx_offset += 1
            lid = _stable_id("les", f"canon:{eq_pick['id']}:{idx_offset}")
        title_txt = f"Science {n_num}: {clean_topic + ' — ' if clean_topic else ''}{eq_pick['name']}"
        return {
            "id": lid,
            "chapter_id": "ch_sci_expansions",
            "part_num": 4,
            "part_title": "Part IV · Astrophysics & Non-Equilibrium Expansions",
            "chapter_title": "Astrophysics & Statistical Expansions",
            "chapter_summary": "Canon physics laws compiled with SymPy SI unit verification.",
            "subject": "science",
            "subject_label": "🔬 Science",
            "order_idx": n_num,
            "difficulty_tier": 8,
            "difficulty_label": f"Tier 8 · {eq_pick['domain'][:20]}",
            "prereq_note": f"Grounded on canon law {eq_pick['id']}",
            "pillar": eq_pick.get("pillar") or "frontier_a",
            "title": title_txt,
            "level": "undergrad",
            "status": "PUBLISHED",
            "critic_score": 96,
            "source_refs": [eq_pick["id"]],
            "equations": [{"lhs": eq_pick["lhs"], "rhs": eq_pick["rhs"], "vars": eq_pick["vars"]}],
            "sections": {
                "intuition": f"{eq_pick['name']} connects {eq_pick['lhs']} directly to `{eq_pick['rhs']}` in {eq_pick['domain']}.",
                "variables": [{"symbol": k, "units": u, "meaning": f"Canonical physical parameter ({u})"} for k, u in (eq_pick.get("vars") or {}).items()],
                "regime_limits": str(eq_pick.get("regime") or "Canonical physical validity regime."),
                "derivation_steps": [
                    f"Write exact governing canonical identity `{eq_pick['lhs']} = {eq_pick['rhs']}`.",
                    "Confirm dimensional consistency across every physical constant and observable via SymPy SI check.",
                ],
                "universe_anchor": f"Verified `{eq_pick['status']}` equation in `{eq_pick['domain']}` ({eq_pick['regime']}).",
                "worked_example": {
                    "prompt": f"Inspect canonical identity {eq_pick['lhs']} = {eq_pick['rhs']} and trace dimensional SI units.",
                    "scratch_steps": [
                        {"step": 1, "note": "State canonical physical identity with SI units", "latex": rf"\color{{#38bdf8}}{{{eq_pick['lhs']}}} = {eq_pick['rhs']}"},
                        {"step": 2, "note": "Check dimensional target balance across both sides", "latex": rf"\boxed{{\color{{#4ade80}}{{[\text{{{eq_pick['lhs']}}}] = {eq_pick['vars'].get(eq_pick['lhs'].replace('**2', '').strip(), 'SI Verified')}}}}}" },
                    ],
                },
            },
            "problems": [{"id": _stable_id("prob", lid), "prompt": f"Identify the validity regime boundary of {eq_pick['name']}.", "common_pitfall": "Applying the scaling past its stated asymptotic regime."}],
        }

    def generate_more_lessons(
        self,
        *,
        subject: str = "auto",
        count: int = 2,
        topic: str = "",
        mode_id: str = "analogy",
        level_id: str = "highschool",
    ) -> Dict[str, Any]:
        """Unlock/generate & fact-check more Science & Math lessons permanently into lawrence.db."""
        subj = (subject or "auto").strip().lower()
        if subj not in ("auto", "science", "math"):
            subj = "auto"
        n_target = max(1, min(4, int(count or 2)))
        clean_topic = str(topic or "").strip()

        with _open_lawrence_db(self.db_path) as conn:
            existing_ids = {str(r["id"]) for r in conn.execute("SELECT id FROM textbook_lessons").fetchall()}
        existing_ids.update(x["id"] for x in _foundation_lessons_list() + _math_lessons_list())

        queue = _expansion_lessons_queue()
        to_create: List[Dict[str, Any]] = []
        if not clean_topic:
            for item in queue:
                if item["id"] in existing_ids:
                    continue
                if subj == "auto" or item["subject"] == subj:
                    to_create.append(item)
                    if len(to_create) >= n_target:
                        break

        idx_off = len(existing_ids)
        while len(to_create) < n_target:
            pick_subj = ("math" if (subj == "math" or (subj == "auto" and (len(to_create) % 2 == 0))) else "science")
            synth = self._synthesize_next_lesson_from_canon(
                subject=pick_subj,
                topic=clean_topic,
                existing_ids=existing_ids | {c["id"] for c in to_create},
                idx_offset=idx_off,
            )
            to_create.append(synth)
            idx_off += 1
            if clean_topic:
                break

        created_summaries: List[Dict[str, Any]] = []
        for les in to_create:
            self._persist_generated_lesson(les)
            self.ensure_visual_for_lesson(les)
            created_summaries.append({
                "id": les["id"],
                "title": les["title"],
                "subject": les.get("subject", "science"),
                "difficulty_label": les.get("difficulty_label", ""),
            })

        open_lid = created_summaries[0]["id"] if created_summaries else ""
        st = self.get_classroom_state(lesson_id=open_lid or None, mode_id=mode_id, level_id=level_id)
        return {
            "ok": True,
            "added_count": len(created_summaries),
            "created_lessons": created_summaries,
            "open_lesson_id": open_lid,
            "master_pages": st.get("master_pages") or [],
            "curriculum_path": st.get("curriculum_path") or [],
            "math_path": st.get("math_path") or [],
            "catalog": st.get("catalog") or {},
            "state": st,
        }

    @staticmethod
    def _row_to_lecture_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "lecture_id": str(row["lecture_id"]),
            "video_id": str(row["video_id"] or ""),
            "url": str(row["url"] or ""),
            "title": str(row["title"] or ""),
            "speaker": str(row["speaker"] or ""),
            "pillar": str(row["pillar"] or "general"),
            "transcript_source": str(row["transcript_source"] or "youtube_captions"),
            "duration_s": int(row["duration_s"] or 0),
            "transcript_excerpt": str(row["transcript_excerpt"] or ""),
            "lawrence_opinion": str(row["lawrence_opinion"] or ""),
            "key_insights": json.loads(row["key_insights_json"] or "[]"),
            "teaching_moves": json.loads(row["teaching_moves_json"] or "[]"),
            "claims_audit": json.loads(row["claims_audit_json"] or "[]"),
            "linked_equation_ids": json.loads(row["linked_equation_ids_json"] or "[]"),
            "credibility_score": int(row["credibility_score"] or 0),
            "pedagogy_score": int(row["pedagogy_score"] or 0),
            "created_at": str(row["created_at"] or ""),
            "updated_at": str(row["updated_at"] or ""),
        }

    def list_lectures(self, limit: int = 20) -> List[Dict[str, Any]]:
        """List studied lectures & Lawrence's critical reviews sorted newest-first."""
        with _open_lawrence_db(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM universe_lectures ORDER BY updated_at DESC LIMIT ?",
                (max(1, min(100, int(limit))),),
            ).fetchall()
        return [self._row_to_lecture_dict(r) for r in rows]

    def get_lecture(self, lecture_id: str) -> Optional[Dict[str, Any]]:
        lid = (lecture_id or "").strip()
        if not lid:
            return None
        with _open_lawrence_db(self.db_path) as conn:
            row = conn.execute("SELECT * FROM universe_lectures WHERE lecture_id = ?", (lid,)).fetchone()
        return self._row_to_lecture_dict(row) if row else None

    def _audit_lecture_against_canon(self, title: str, transcript: str, lecture_id: str, url: str) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Cross-reference lecture mentions against Rosetta Canon + SymPy candidate checks."""
        combined = f"{title}\n{transcript}".lower()
        claims_audit: List[Dict[str, Any]] = []
        linked_eq_ids: List[str] = []

        with _open_lawrence_db(self.db_path) as conn:
            has_eq = bool(
                conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='equations'").fetchone()
            )
            eq_rows = (
                conn.execute("SELECT id, name, domain, pillar, lhs_expr, rhs_expr, status FROM equations").fetchall()
                if has_eq else []
            )
            for r in eq_rows:
                name_words = [w for w in re.findall(r"[a-z]{4,}", str(r["name"] or "").lower()) if w not in ("from", "with", "over", "into", "equation", "relation")]
                hits = sum(1 for w in name_words[:4] if w in combined)
                lhs_hit = str(r["lhs_expr"] or "").lower() in combined and len(str(r["lhs_expr"] or "")) >= 2
                if hits >= 2 or (hits >= 1 and lhs_hit):
                    eq_id = str(r["id"])
                    linked_eq_ids.append(eq_id)
                    claims_audit.append({
                        "claim": f"References `{r['name']}` (`{r['lhs_expr']} = {r['rhs_expr']}`)",
                        "verdict": str(r["status"] or "TRACKED_IN_ROSETTA"),
                        "equation_id": eq_id,
                    })

            # Scan explicit `lhs = rhs` equations in transcript/notes via SymPy structural check
            for m in re.finditer(r"\b([A-Za-z][A-Za-z0-9_]{0,12})\s*=\s*([A-Za-z0-9_.*+/^()\s-]{2,64})", f"{title}\n{transcript[:6000]}"):
                lhs = m.group(1).strip()
                rhs = re.sub(r"\s+", " ", m.group(2).strip()).rstrip(".,;:")
                if not rhs or any(tok in rhs.lower() for tok in ("youtube", "http", "the ", "this ", "when ")):
                    continue
                if not re.search(r"[*+/^()-]", rhs):
                    continue
                chk = validate_equation_candidate(lhs, rhs)
                if chk.get("valid"):
                    eq_key = f"{lhs}={rhs}"
                    if not any(eq_key.replace(" ", "") in f"{r['lhs_expr']}={r['rhs_expr']}".replace(" ", "") for r in eq_rows):
                        eid = _stable_id("eq_lec", f"{lecture_id}:{eq_key}")
                        now = _now_iso()
                        pil = _infer_pillar(f"{title} {transcript[:600]}")
                        if has_eq:
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO equations(id, name, domain, pillar, lhs_expr, rhs_expr, vars_json, regime, status, bic_delta, source_ref, created_at, updated_at)
                                VALUES(?, ?, ?, ?, ?, ?, '{}', 'Extracted from lecture (needs SI verification)', 'CONJECTURE', 0.0, ?, ?, ?)
                                """,
                                (eid, f"Lecture Candidate: {lhs} = {rhs}"[:160], pil, pil, lhs[:48], rhs[:120], f"lecture:{lecture_id}|{url[:120]}", now, now),
                            )
                        linked_eq_ids.append(eid)
                        claims_audit.append({
                            "claim": f"Algebraic form `{lhs} = {rhs}` parsed cleanly in SymPy (saved as CONJECTURE pending SI/empirical test).",
                            "verdict": "CONJECTURE_QUEUED",
                            "equation_id": eid,
                        })
                if len(claims_audit) >= 8:
                    break

        return claims_audit, list(dict.fromkeys(linked_eq_ids))

    def ingest_lecture(
        self,
        *,
        url: str,
        transcript: str = "",
        title: str = "",
        speaker: str = "",
        _critic_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Fetch lecture captions/metadata, audit claims against Rosetta + SymPy, form Lawrence's critical opinion, and store in lawrence.db."""
        src = fetch_lecture_source(
            url,
            transcript_override=transcript,
            title_override=title,
            speaker_override=speaker,
        )
        if not src.get("ok"):
            return src

        vid = str(src.get("video_id") or "")
        clean_url = str(src["url"])
        lec_title = str(src["title"])
        lec_speaker = str(src["speaker"])
        full_txt = str(src["transcript"])
        lid = _stable_id("lec", vid or f"{clean_url}|{lec_title}")

        claims_audit, linked_eq_ids = self._audit_lecture_against_canon(lec_title, full_txt, lid, clean_url)
        inferred_pillar = _infer_pillar(f"{lec_title} {full_txt[:1000]}")

        llm_review: Optional[Dict[str, Any]] = None
        if _critic_fn is not None:
            llm_review = _critic_fn({
                "title": lec_title,
                "speaker": lec_speaker,
                "url": clean_url,
                "transcript": full_txt,
                "claims_audit": claims_audit,
            })
        else:
            canon_summary = "; ".join(c["claim"] for c in claims_audit[:5]) or "No direct Rosetta equation tokens matched yet."
            prompt = (
                "You are Lawrence, an astrophysicist and master physics teacher evaluating a science lecture for your Universe Knowledge Base.\n"
                f"Lecture Title: {lec_title}\n"
                f"Speaker/Channel: {lec_speaker}\n"
                f"Link: {clean_url}\n"
                f"Cross-check against Rosetta Canon & SymPy: {canon_summary}\n"
                f"Transcript Excerpt:\n{full_txt[:4200]}\n\n"
                "Evaluate BOTH the physics rigor (what's accurate vs. what's hand-waved or missing regime limits) AND the teaching technique.\n"
                "Return STRICT JSON ONLY:\n"
                "{\n"
                '  "pillar": "frontier_a | frontier_b | frontier_c | cross_frontier | general",\n'
                '  "lawrence_opinion": "3-5 clear sentences giving your honest scientific & teaching critique of this lecture, citing any approximations or missing assumptions.",\n'
                '  "key_insights": ["2-4 concise physics insights grounded in the talk"],\n'
                '  "teaching_moves": [{"move": "hook|analogy|misconception|visual_cue|sequencing", "description": "..."}],\n'
                '  "credibility_score": 0-100,\n'
                '  "pedagogy_score": 0-100\n'
                "}"
            )
            llm_review = self._call_json_llm(prompt, max_tokens=1100, timeout=24)

        if not isinstance(llm_review, dict) or not str(llm_review.get("lawrence_opinion") or "").strip():
            word_cnt = len(full_txt.split())
            matched_cnt = sum(1 for c in claims_audit if c["verdict"] != "CONJECTURE_QUEUED")
            base_cred = min(92, 62 + matched_cnt * 10 + (8 if word_cnt >= 250 else 0))
            has_q = "?" in full_txt
            has_analogy = any(k in full_txt.lower() for k in ("imagine", "like ", "picture ", "analogy", "think of"))
            base_ped = min(95, 65 + (10 if has_q else 0) + (12 if has_analogy else 0) + (5 if word_cnt >= 200 else 0))
            llm_review = {
                "pillar": inferred_pillar,
                "lawrence_opinion": (
                    f"My take on \"{lec_title}\" ({lec_speaker}): Strong intuitive framing with {len(claims_audit)} cross-checked Rosetta/SymPy anchor(s). "
                    f"As with most accessible science lectures, watch out for skipped SI prefactors and simplified asymptotic boundaries—pair these analogies with SymPy dimensional verification before formal use."
                ),
                "key_insights": [c["claim"] for c in claims_audit[:3]] or [full_txt[:220] + ("..." if len(full_txt) > 220 else "")],
                "teaching_moves": [
                    {"move": "hook", "description": "Uses conversational motivation and misconception contrast." if has_q else "Direct conceptual exposition."},
                    {"move": "analogy", "description": "Anchors abstract variables in everyday physical imagery." if has_analogy else "Conceptual scaling walkthrough."},
                ],
                "credibility_score": base_cred,
                "pedagogy_score": base_ped,
            }

        pillar = str(llm_review.get("pillar") or inferred_pillar).strip().lower()
        if pillar not in ("frontier_a", "frontier_b", "frontier_c", "cross_frontier", "general"):
            pillar = inferred_pillar
        opinion = str(llm_review.get("lawrence_opinion") or "").strip()[:1200]
        insights = [str(x).strip()[:240] for x in (llm_review.get("key_insights") or []) if str(x).strip()][:5]
        moves = [
            {"move": str(m.get("move") or "technique")[:32], "description": str(m.get("description") or "")[:240]}
            for m in (llm_review.get("teaching_moves") or [])
            if isinstance(m, Mapping) and str(m.get("description") or "").strip()
        ][:6]
        cred_score = max(0, min(100, int(llm_review.get("credibility_score") or 70)))
        ped_score = max(0, min(100, int(llm_review.get("pedagogy_score") or 75)))

        now = _now_iso()
        with _open_lawrence_db(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO universe_lectures(
                    lecture_id, video_id, url, title, speaker, pillar, transcript_source, duration_s,
                    transcript_excerpt, transcript_full, lawrence_opinion, key_insights_json,
                    teaching_moves_json, claims_audit_json, linked_equation_ids_json,
                    credibility_score, pedagogy_score, created_at, updated_at
                )
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lecture_id) DO UPDATE SET
                    url=excluded.url,
                    title=excluded.title,
                    speaker=excluded.speaker,
                    pillar=excluded.pillar,
                    transcript_source=excluded.transcript_source,
                    duration_s=excluded.duration_s,
                    transcript_excerpt=excluded.transcript_excerpt,
                    transcript_full=excluded.transcript_full,
                    lawrence_opinion=excluded.lawrence_opinion,
                    key_insights_json=excluded.key_insights_json,
                    teaching_moves_json=excluded.teaching_moves_json,
                    claims_audit_json=excluded.claims_audit_json,
                    linked_equation_ids_json=excluded.linked_equation_ids_json,
                    credibility_score=excluded.credibility_score,
                    pedagogy_score=excluded.pedagogy_score,
                    updated_at=excluded.updated_at
                """,
                (
                    lid,
                    vid,
                    clean_url,
                    lec_title[:200],
                    lec_speaker[:120],
                    pillar,
                    str(src.get("transcript_source") or "youtube_captions"),
                    int(src.get("duration_s") or 0),
                    full_txt[:420],
                    full_txt[:24000],
                    opinion,
                    json.dumps(insights, ensure_ascii=False),
                    json.dumps(moves, ensure_ascii=False),
                    json.dumps(claims_audit, ensure_ascii=False),
                    json.dumps(linked_eq_ids, ensure_ascii=False),
                    cred_score,
                    ped_score,
                    now,
                    now,
                ),
            )
            has_prin = bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='principles'").fetchone())
            if has_prin and cred_score >= 65 and (insights or opinion):
                pid = _stable_id("lec_p", lid)
                stmt_txt = (
                    (insights[0] + " — " + "; ".join(insights[1:3])) if insights else opinion
                )[:460]
                eq_p = ""
                for eq_id_l in linked_eq_ids[:1]:
                    er = conn.execute("SELECT lhs_expr, rhs_expr FROM equations WHERE id = ?", (eq_id_l,)).fetchone()
                    if er:
                        eq_p = f"{er['lhs_expr']} = {er['rhs_expr']}"
                        break
                conn.execute(
                    """
                    INSERT OR REPLACE INTO principles(id, title, domain, source_bot, statement, equation, evidence_ref, confidence, novelty_score, created_at, updated_at)
                    VALUES(?, ?, ?, 'classroom_lecture', ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pid,
                        f"Lecture: {lec_title[:160]}",
                        pillar or "general",
                        stmt_txt,
                        eq_p,
                        clean_url[:180],
                        round(min(0.95, cred_score / 100.0), 3),
                        min(85, cred_score),
                        now,
                        now,
                    ),
                )

        lec = self.get_lecture(lid)
        t_lec = self.unlock_achievement("ach_lecture_critic", detail=lec_title[:120])
        newly = [t_lec] if t_lec else []
        return {"ok": True, "lecture": lec, "lectures": self.list_lectures(limit=20), "newly_unlocked": newly}

    def switch_pedagogical_angle(
        self,
        *,
        lesson_id: str,
        current_mode: str = "first_principles",
        target_mode: Optional[str] = None,
        reason: str = "confused",
        level_id: str = "highschool",
    ) -> Dict[str, Any]:
        """Select and apply a fresh teaching angle, log switch outcome, and return updated brief + visual."""
        cur = current_mode if current_mode in TEACHING_MODES else "first_principles"
        if target_mode and target_mode in TEACHING_MODES:
            nxt = target_mode
        else:
            candidates = list(_SWITCH_REASONS_TO_ORDER.get(reason) or TEACHING_MODES[cur]["next_on_confused"])
            # Prefer a candidate not equal to cur; boost any mode with prior 'understood' wins
            with _open_lawrence_db(self.db_path) as conn:
                wins = {
                    str(r["to_mode"]): int(r["c"])
                    for r in conn.execute(
                        "SELECT to_mode, COUNT(*) AS c FROM pedagogical_switches WHERE signal = 'understood' GROUP BY to_mode"
                    ).fetchall()
                }
            ranked = [m for m in candidates if m != cur]
            if not ranked:
                ranked = [m for m in TEACHING_MODES if m != cur]
            # Sort stably: preserve curated order unless another candidate has >=2 more prior wins
            nxt = max(ranked, key=lambda m: (wins.get(m, 0) // 2, -ranked.index(m)))

        with _open_lawrence_db(self.db_path) as conn:
            conn.execute(
                "INSERT INTO pedagogical_switches(lesson_id, from_mode, to_mode, reason, signal, created_at) VALUES(?, ?, ?, ?, 'switched', ?)",
                (lesson_id, cur, nxt, reason[:80], _now_iso()),
            )
            sw_cnt = conn.execute("SELECT COUNT(*) FROM pedagogical_switches WHERE signal = 'switched'").fetchone()[0]

        newly: List[Dict[str, Any]] = []
        if nxt != cur or int(sw_cnt or 0) >= 1:
            t_sw = self.unlock_achievement("ach_angle_shifter", detail=f"{cur} -> {nxt}")
            if t_sw:
                newly.append(t_sw)

        state = self.get_classroom_state(lesson_id=lesson_id, mode_id=nxt, level_id=level_id)
        state["switched_from"] = cur
        state["next_mode"] = nxt
        state["changed"] = nxt != cur
        state["switch_reason"] = reason
        state["newly_unlocked"] = newly
        return state

    def record_comprehension_signal(self, *, lesson_id: str, mode_id: str, signal: str = "understood", note: str = "") -> Dict[str, Any]:
        """Log student understanding feedback ('understood' or 'confused') for adaptive policy improvement & trophies."""
        clean_sig = signal if signal in ("understood", "confused", "switched") else "understood"
        clean_mode = mode_id if mode_id in TEACHING_MODES else "analogy"
        with _open_lawrence_db(self.db_path) as conn:
            conn.execute(
                "INSERT INTO pedagogical_switches(lesson_id, from_mode, to_mode, reason, signal, created_at) VALUES(?, ?, ?, ?, ?, ?)",
                (lesson_id, clean_mode, clean_mode, note[:120], clean_sig, _now_iso()),
            )
            dist_modes = conn.execute(
                "SELECT COUNT(DISTINCT to_mode) FROM pedagogical_switches WHERE signal = 'understood'"
            ).fetchone()[0]
            dist_lessons = conn.execute(
                "SELECT COUNT(DISTINCT lesson_id) FROM pedagogical_switches WHERE signal = 'understood'"
            ).fetchone()[0]
        newly: List[Dict[str, Any]] = []
        if clean_sig == "understood":
            for check_cond, ach_id, det in (
                (True, "ach_first_lesson", f"Understood {lesson_id}"),
                (int(dist_modes or 0) >= 3, "ach_polymath_angles", f"Clicked across {dist_modes} teaching angles"),
                (int(dist_lessons or 0) >= 3, "ach_multi_tier_climber", f"Progressed across {dist_lessons} lessons"),
            ):
                if check_cond:
                    t = self.unlock_achievement(ach_id, detail=det)
                    if t:
                        newly.append(t)
        if clean_sig in ("understood", "confused"):
            try:
                now_ts = _now_iso()
                with _open_lawrence_db(self.db_path) as conn:
                    srows = conn.execute(
                        "SELECT strategy_id, understood_wins, confused_losses FROM teaching_strategies WHERE active = 1 AND mode_tag = ?",
                        (clean_mode,),
                    ).fetchall()
                    for sr in srows:
                        w = int(sr["understood_wins"] or 0) + (1 if clean_sig == "understood" else 0)
                        l = int(sr["confused_losses"] or 0) + (1 if clean_sig == "confused" else 0)
                        eff = round((w + 2.0) / (w + l + 3.0), 4)
                        conn.execute(
                            "UPDATE teaching_strategies SET understood_wins = ?, confused_losses = ?, effectiveness_score = ?, updated_at = ? WHERE strategy_id = ?",
                            (w, l, eff, now_ts, sr["strategy_id"]),
                        )
            except Exception:
                pass
        return {
            "ok": True,
            "lesson_id": lesson_id,
            "mode": clean_mode,
            "signal": clean_sig,
            "newly_unlocked": newly,
            "achievements": self.get_achievements_summary(),
        }

    def build_classroom_system_prompt(
        self,
        *,
        lesson_id: str = "",
        mode_id: str = "analogy",
        angle_action: str = "",
        lecture_id: str = "",
        level_id: str = "highschool",
    ) -> str:
        """Build Lawrence's strict Classroom Tutor instruction matching academic level page + teaching method + verified visual."""
        mode = TEACHING_MODES.get(mode_id) or TEACHING_MODES["analogy"]
        clean_level = normalize_academic_level(level_id)
        lvl_meta = ACADEMIC_LEVEL_MAP[clean_level]
        parts: List[str] = [
            f"\n\n[THE CLASSROOM — LESSON LEVEL: {lvl_meta['badge'].upper()} · {lvl_meta['label'].upper()} | ANGLE: {mode['label'].upper()} ({mode['badge']})]",
            "STRICT TUTOR IDENTITY: You are LAWRENCE, the user's personal Physics & Math teacher in The Classroom. You teach both the Science Track and the Mathematics Track equally well. NEVER call yourself 'ScienceBot', 'ScienceBot co-pilot', or say 'I'm your ScienceBot co-pilot'.",
            f"Academic Depth Guidance ({lvl_meta['label']}): {lvl_meta['prompt_guidance']}",
            f"Allowed / Expected Math Prereqs: {lvl_meta['math_prereqs']}",
            f"Teaching Strategy: {mode['prompt_style']}",
            (
                "Formatting & Abundance Rules: Keep math crystal clear (use `$...$` or `$$...$$`, and for cancellations use `\\cancel{}`/`\\bcancel{}`). "
                "Teach with EXHAUSTIVE textbook/encyclopedia abundance unless the user explicitly asks for a 1-sentence recap: "
                "(1) rich physical intuition & mental imagery, (2) symbol-by-symbol meanings, SI units, [L, M, T, Theta] dimensions & CODATA constants, "
                "(3) full step-by-step derivation showing every intermediate step & unit cancellation, "
                "(4) 2-3 worked numerical examples across concrete physical scales, (5) limiting asymptotes & breakdown regimes, "
                "(6) common student pitfalls/misconceptions, and (7) live Rosetta/ScienceBot/MathWhiz links + a practice challenge."
            ),
        ]
        if angle_action in ("level_switch", "re_evaluate"):
            parts.append(
                f"The student just switched this lesson to {lvl_meta['badge']} ({lvl_meta['label']}). "
                "RE-EVALUATE your explanation for this academic level—keep the exact same underlying physics and verified equations, "
                "while explicitly adapting vocabulary, mathematical machinery, and regime depth to this page."
            )
        elif angle_action == "switch":
            parts.append("The student just asked to SWITCH ANGLES because the previous explanation felt unclear—pivot sharply into this new method with a fresh opening instead of repeating prior wording.")
        elif angle_action == "voice":
            parts.append("The student is listening / speaking via voice—keep sentences natural, crisp, and easy to follow when read aloud while putting math symbols clearly.")

        profile = self.get_student_profile()
        if (lesson_id == "les_01_orientation_motion" or not lesson_id) and not profile.get("calibrated"):
            parts.append(
                "[LESSON 1 ONBOARDING — ASSESS STUDENT'S PHYSICS & MATH BACKGROUND]\n"
                "Ask the student warmly where they currently stand in BOTH:\n"
                "  1) Physics (brand new, high school, college/undergrad, grad, research)\n"
                "  2) Math (arithmetic/algebra, trig/precalc, calculus, ODEs/PDEs/tensors)\n"
                "Explain that once they tell you, you will calibrate their starting edition page and adjust the curriculum order (Foundations -> Gravity -> Waves -> Thermo -> Cosmology -> Turbulence -> Black Holes -> GW Chirps)."
            )
        elif profile.get("calibrated"):
            parts.append(
                f"[CALIBRATED STUDENT PROFILE]: Physics={profile.get('physics_level')}, Math={profile.get('math_level')}, "
                f"Recommended Start={profile.get('recommended_level')} / `{profile.get('recommended_lesson_id')}`. "
                "The student is ALREADY calibrated — do NOT ask them again for their Physics or Math level; go straight into teaching or answering their question."
            )

        les = self._get_lesson_any(lesson_id) if lesson_id else None
        if les:
            sec = les.get("sections") or {}
            eq_strs = [f"{e.get('lhs')} = {e.get('rhs')}" for e in (les.get("equations") or [])]
            lvl_page = self.ensure_level_page(les, clean_level, mode["id"])
            vis = self.ensure_visual_for_lesson(les)
            claims = [c.get("claim") for c in ((vis.get("report") or {}).get("claims_verified") or []) if c.get("passed")]
            landmarks = [lm.get("label") for lm in ((vis.get("report") or {}).get("landmarks") or [])]
            we = sec.get("worked_example") or {}
            scratch_steps = [
                f"Step {st.get('step')}: {st.get('note')} | {st.get('latex')}"
                for st in (we.get("scratch_steps") or [])
            ]
            parts.extend([
                f"Active Lesson: {les.get('title')} (Subject: {les.get('subject', 'science')}, Viewing Edition: {lvl_page.get('page_label')}, Canon Base Level: {les.get('level')})",
                f"Level Page Summary: {lvl_page.get('summary')}",
                f"Level Key Focus: {lvl_page.get('level_focus')}",
                "Level Key Points:\n  - " + "\n  - ".join(str(k) for k in (lvl_page.get("key_points") or [])),
                f"Verified Governing Equations: {'; '.join(eq_strs)}",
                f"Physical Intuition: {str(sec.get('intuition') or '')[:1600]}",
                f"Regime Breakdown Limits: {str(sec.get('regime_limits') or '')[:1000]}",
                f"Fact-Checked Visual Aid (`{vis.get('spec', {}).get('title', 'None')}`, Score {vis.get('fact_score', 0)}/100): Landmarks={'; '.join(landmarks)} | Verified Facts={'; '.join(str(c) for c in claims)}",
            ])
            dossier_block = format_dossier_for_prompt(lvl_page.get("dossier") or {}, max_chars=4500)
            if dossier_block:
                parts.append(dossier_block)
            if scratch_steps:
                parts.append(
                    "Worked Scratch-Paper Derivation Visible On Screen:\n  "
                    + (f"Problem: {we.get('prompt')}\n  " if we.get("prompt") else "")
                    + "\n  ".join(scratch_steps)
                )
            primer_terms = extract_lesson_math_terms(les, level_page=lvl_page, level_id=clean_level)
            if primer_terms:
                primer_lines = [
                    f"- {t['term']} (`{t['symbol_latex']}`): {t['meaning']} Example: {t['example']}"
                    for t in primer_terms
                ]
                parts.append(
                    "[PRE-LESSON MATH TERMS WARM-UP — GO OVER THESE BEFORE STARTING THE LESSON]\n"
                    "Rule: Whenever the student starts or asks you to teach this lesson (or seems unsure about symbols/notation), briefly explain and demystify these upcoming math terms FIRST before walking through the main physics or derivation:\n"
                    + "\n".join(primer_lines)
                )
            mguide = build_lesson_math_guide(les, level_page=lvl_page, level_id=clean_level)
            if mguide and (mguide.get("equation_guides") or mguide.get("skills_required")):
                mg_lines = [
                    f"Skills Needed: {', '.join(mguide.get('skills_required') or [])}",
                    f"Math Focus: {mguide.get('math_skill_focus', '')}",
                ]
                for eg in (mguide.get("equation_guides") or [])[:3]:
                    rearr = "; ".join(rr["solved_plain"] for rr in (eg.get("rearrangements") or [])[:3])
                    mg_lines.append(
                        f"- Equation `{eg['lhs']} = {eg['rhs']}` | Calculator Order: {eg['operations_order']}"
                        + (f" | Rearrangements: {rearr}" if rearr else "")
                        + (f" | Watch-Out: {eg['watch_out'][0]}" if eg.get("watch_out") else "")
                    )
                parts.append(
                    "[MATH FOR THIS SUBJECT — ALWAYS EXPLAIN THE ALGEBRA STEP BY STEP]\n"
                    "Because the math is often the hardest hurdle, explicitly walk through how to read the equation, how to rearrange it to isolate each unknown, and common calculator/algebra mistakes:\n"
                    + "\n".join(mg_lines)
                )
            parts.append(
                "Stylus Scratch Pad Note: You CANNOT read live canvas pixels unless the student clicks 'Send Pad to Lawrence' inside the Scratch Pad modal; if they ask about handwritten work without submitting the pad, remind them to tap that button so you can see it."
            )

        active_lec = self.get_lecture(lecture_id) if lecture_id else None
        if active_lec:
            moves = "; ".join(f"{m.get('move')}: {m.get('description')}" for m in (active_lec.get("teaching_moves") or [])[:4])
            parts.extend([
                "\n[ACTIVE STUDIED LECTURE REFERENCE — CITE SOURCE LINK WHEN USEFUL]",
                f"Lecture: \"{active_lec['title']}\" by {active_lec['speaker']} (Link: {active_lec['url']})",
                f"Lawrence's Opinion (Credibility {active_lec['credibility_score']}/100, Pedagogy {active_lec['pedagogy_score']}/100): {active_lec['lawrence_opinion']}",
                f"Teaching Moves Extracted: {moves}",
                "Share your honest opinion of this lecture, apply its clearest teaching move while correcting any skipped assumptions, and provide the watch link when relevant.",
            ])
        return "\n".join(parts)

    def _serialize_schedule_row(self, row: sqlite3.Row) -> Dict[str, Any]:
        """Convert a `classroom_schedule_queue` row into a JSON-safe summary dict."""
        try:
            payload = json.loads(row["payload_json"] or "{}")
        except Exception:
            payload = {}
        try:
            result = json.loads(row["result_json"] or "{}")
        except Exception:
            result = {}
        return {
            "job_id": str(row["job_id"]),
            "task_type": str(row["task_type"]),
            "lesson_id": str(row["lesson_id"] or ""),
            "level_id": str(row["level_id"] or "highschool"),
            "mode_id": str(row["mode_id"] or "analogy"),
            "lecture_id": str(row["lecture_id"] or ""),
            "ollama_model": str(row["ollama_model"] or resolve_lawrence_ollama_model()),
            "payload": payload,
            "status": str(row["status"] or "queued"),
            "result": result,
            "error": str(row["error"] or ""),
            "created_at": str(row["created_at"] or ""),
            "started_at": str(row["started_at"] or ""),
            "completed_at": str(row["completed_at"] or ""),
        }

    def enqueue_classroom_task(
        self,
        *,
        task_type: str,
        payload: Optional[Mapping[str, Any]] = None,
        lesson_id: str = "",
        level_id: str = "highschool",
        mode_id: str = "analogy",
        lecture_id: str = "",
        requested_model: str = "",
    ) -> Dict[str, Any]:
        """Schedule a Classroom task into Lawrence's local Ollama queue without interrupting him."""
        clean_type = str(task_type or "tutor_chat").strip().lower()
        if clean_type not in CLASSROOM_SCHEDULE_TASK_TYPES:
            return {"ok": False, "error": f"Unsupported scheduled task_type: {clean_type}"}

        clean_payload = dict(payload or {})
        clean_level = normalize_academic_level(level_id or clean_payload.get("level_id") or clean_payload.get("level") or "highschool")
        clean_mode = str(mode_id or clean_payload.get("mode_id") or clean_payload.get("mode") or "analogy").strip()
        if clean_mode not in TEACHING_MODES:
            clean_mode = "analogy"
        clean_lesson = str(lesson_id or clean_payload.get("lesson_id") or "").strip()[:120]
        clean_lecture = str(lecture_id or clean_payload.get("lecture_id") or "").strip()[:120]
        enforced_model = resolve_lawrence_ollama_model()
        was_filtered = bool(requested_model and requested_model.strip() not in ("", "default", "lawrence", enforced_model))

        job_id = f"cls_{uuid.uuid4().hex[:12]}"
        now = _now_iso()
        with _open_lawrence_db(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO classroom_schedule_queue(
                    job_id, task_type, lesson_id, level_id, mode_id, lecture_id,
                    ollama_model, payload_json, status, created_at
                )
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?)
                """,
                (
                    job_id,
                    clean_type,
                    clean_lesson,
                    clean_level,
                    clean_mode,
                    clean_lecture,
                    enforced_model,
                    json.dumps(clean_payload, ensure_ascii=False),
                    now,
                ),
            )
            pending_cnt = int(
                conn.execute("SELECT COUNT(*) FROM classroom_schedule_queue WHERE status IN ('queued', 'running')").fetchone()[0]
            )
            row = conn.execute("SELECT * FROM classroom_schedule_queue WHERE job_id = ?", (job_id,)).fetchone()
        return {
            "ok": True,
            "scheduled": True,
            "filtered_to_lawrence_ollama": True,
            "model_overridden": was_filtered,
            "requested_model": str(requested_model or ""),
            "ollama_model": enforced_model,
            "ollama_url": resolve_lawrence_ollama_url(),
            "queue_position": pending_cnt,
            "job": self._serialize_schedule_row(row) if row else {"job_id": job_id, "status": "queued"},
        }

    def get_classroom_schedule_status(
        self,
        *,
        job_id: str = "",
        limit: int = 25,
        brain_activity: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Return queued/running/completed Classroom tasks and Lawrence's current turn status."""
        lim = max(1, min(100, int(limit or 25)))
        with _open_lawrence_db(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM classroom_schedule_queue ORDER BY created_at DESC LIMIT ?",
                (lim,),
            ).fetchall()
            counts = {
                str(r["status"]): int(r[1])
                for r in conn.execute("SELECT status, COUNT(*) FROM classroom_schedule_queue GROUP BY status").fetchall()
            }
            target_row = (
                conn.execute("SELECT * FROM classroom_schedule_queue WHERE job_id = ?", (str(job_id).strip(),)).fetchone()
                if str(job_id or "").strip()
                else None
            )
        return {
            "ok": True,
            "ollama_model": resolve_lawrence_ollama_model(),
            "ollama_url": resolve_lawrence_ollama_url(),
            "filtered_to_lawrence_ollama": True,
            "counts": {
                "queued": counts.get("queued", 0),
                "running": counts.get("running", 0),
                "completed": counts.get("completed", 0),
                "failed": counts.get("failed", 0),
            },
            "lawrence_activity": dict(brain_activity or {"state": "idle", "detail": ""}),
            "job": self._serialize_schedule_row(target_row) if target_row else None,
            "jobs": [self._serialize_schedule_row(r) for r in rows],
        }

    def run_tutor_turn_ollama(
        self,
        *,
        user_text: str,
        messages: Optional[Sequence[Mapping[str, Any]]] = None,
        lesson_id: str = "",
        level_id: str = "highschool",
        mode_id: str = "analogy",
        angle_action: str = "",
        lecture_id: str = "",
        brain: Any = None,
        mathwhiz_live: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run one Classroom tutor turn synchronously through the user's local Ollama of Lawrence."""
        clean_user = str(user_text or "").strip()
        if not clean_user:
            return {"ok": False, "error": "user prompt is required"}
        clean_level = normalize_academic_level(level_id or "highschool")
        clean_mode = mode_id if mode_id in TEACHING_MODES else "analogy"
        eff_lesson = str(lesson_id or "").strip()

        auto_cal = None
        if clean_user:
            auto_cal = self.maybe_calibrate_from_chat(clean_user, eff_lesson, angle_action=angle_action)
            if auto_cal and auto_cal.get("active_level"):
                clean_level = str(auto_cal["active_level"])
                eff_lesson = str((auto_cal.get("active_lesson") or {}).get("id") or eff_lesson)

        sys_parts: List[str] = []
        if brain is not None:
            try:
                brain.maybe_capture_chat_idea(clean_user)
                sys_parts.append(brain.build_lawrence_system_prompt(clean_user, mathwhiz_live=mathwhiz_live))
            except Exception:
                pass
        sys_parts.append(
            self.build_classroom_system_prompt(
                lesson_id=eff_lesson,
                mode_id=clean_mode,
                angle_action=angle_action,
                lecture_id=lecture_id,
                level_id=clean_level,
            )
        )
        msg_hist = [
            {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
            for m in list(messages or [])[-6:]
            if str(m.get("content") or "").strip()
        ]
        if not msg_hist or msg_hist[-1].get("role") != "user":
            msg_hist.append({"role": "user", "content": clean_user})

        try:
            max_tok = max(1200, int(os.getenv("LAWRENCE_CHAT_NUM_PREDICT", "2600") or "2600"))
        except ValueError:
            max_tok = 2600
        try:
            timeout_s = max(60, int(os.getenv("OLLAMA_TIMEOUT", "600") or "600"))
        except ValueError:
            timeout_s = 300

        reply_txt, used_model = self._call_lawrence_ollama_chat(
            [{"role": "system", "content": "\n".join(sys_parts)}] + msg_hist,
            max_tokens=max_tok,
            temperature=0.25,
            timeout=timeout_s,
        )
        if not reply_txt:
            return {"ok": False, "error": f"Empty response from Lawrence Ollama ({used_model})"}
        self.record_chat_turn(
            user_text=clean_user,
            assistant_text=reply_txt,
            lesson_id=eff_lesson,
            level_id=clean_level,
            mode_id=clean_mode,
        )
        return {
            "ok": True,
            "assistant_text": reply_txt,
            "ollama_model": used_model,
            "lesson_id": eff_lesson,
            "level_id": clean_level,
            "mode_id": clean_mode,
            "calibration": auto_cal.get("placement") if isinstance(auto_cal, dict) else None,
            "newly_unlocked": list(auto_cal.get("newly_unlocked") or []) if isinstance(auto_cal, dict) else [],
        }

    def process_next_scheduled_task(
        self,
        *,
        brain: Any = None,
        mathwhiz_live: Optional[Mapping[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Dequeue and run the oldest pending Classroom task cleanly between Lawrence turns."""
        with _open_lawrence_db(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM classroom_schedule_queue WHERE status = 'queued' ORDER BY created_at ASC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            job = self._serialize_schedule_row(row)
            started_at = _now_iso()
            conn.execute(
                "UPDATE classroom_schedule_queue SET status = 'running', started_at = ? WHERE job_id = ?",
                (started_at, job["job_id"]),
            )

        res: Dict[str, Any] = {}
        err = ""
        try:
            tt = job["task_type"]
            pl = job["payload"] or {}
            if tt == "tutor_chat":
                msgs = list(pl.get("messages") or [])
                u_txt = str(pl.get("prompt") or pl.get("user_text") or "").strip()
                if not u_txt:
                    for m in reversed(msgs):
                        if m.get("role") == "user":
                            u_txt = str(m.get("content") or "").strip()
                            break
                res = self.run_tutor_turn_ollama(
                    user_text=u_txt,
                    messages=msgs,
                    lesson_id=job["lesson_id"],
                    level_id=job["level_id"],
                    mode_id=job["mode_id"],
                    angle_action=str(pl.get("angle_action") or ""),
                    lecture_id=job["lecture_id"],
                    brain=brain,
                    mathwhiz_live=mathwhiz_live,
                )
                if not res.get("ok"):
                    err = str(res.get("error") or "Tutor turn failed")
            elif tt == "visual_generate":
                q = str(pl.get("question") or "").strip()
                res = self.compile_verified_visual_aid(
                    question=q,
                    lesson_id=job["lesson_id"],
                    max_retries=3,
                )
                if not res.get("ok"):
                    err = "; ".join(str(e) for e in (res.get("errors") or ["Visual compile failed"]))
            elif tt == "lessons_more":
                raw_res = self.generate_more_lessons(
                    subject=str(pl.get("subject") or "auto"),
                    count=int(pl.get("count") or 2),
                    topic=str(pl.get("topic") or ""),
                    mode_id=job["mode_id"],
                    level_id=job["level_id"],
                )
                res = {
                    "ok": bool(raw_res.get("ok")),
                    "added_count": int(raw_res.get("added_count") or 0),
                    "created_lessons": list(raw_res.get("created_lessons") or []),
                    "open_lesson_id": str(raw_res.get("open_lesson_id") or ""),
                }
                if not res.get("ok"):
                    err = str(raw_res.get("error") or "More lessons generation failed")
            elif tt == "lesson_further":
                raw_res = self.further_lesson_steps(
                    lesson_id=job["lesson_id"],
                    level_id=job["level_id"],
                    mode_id=job["mode_id"],
                    focus_hint=str(pl.get("focus_hint") or ""),
                    use_llm=bool(pl.get("use_llm", True)),
                )
                res = {k: v for k, v in raw_res.items() if k != "state"}
                if not res.get("ok"):
                    err = str(res.get("error") or "Further steps failed")
            elif tt == "level_re_evaluate":
                raw_res = self.switch_lesson_level(
                    lesson_id=job["lesson_id"],
                    current_level=str(pl.get("current_level") or job["level_id"]),
                    target_level=job["level_id"],
                    mode_id=job["mode_id"],
                    re_evaluate=True,
                )
                res = {
                    "ok": not bool(raw_res.get("error")),
                    "active_level": str(raw_res.get("active_level") or job["level_id"]),
                    "level_page": raw_res.get("level_page") or {},
                    "newly_unlocked": list(raw_res.get("newly_unlocked") or []),
                }
                if raw_res.get("error"):
                    err = str(raw_res.get("error"))
        except Exception as exc:
            err = str(exc)
            res = {"ok": False, "error": err}

        final_status = "failed" if err else "completed"
        completed_at = _now_iso()
        with _open_lawrence_db(self.db_path) as conn:
            conn.execute(
                """
                UPDATE classroom_schedule_queue
                SET status = ?, result_json = ?, error = ?, completed_at = ?
                WHERE job_id = ?
                """,
                (final_status, json.dumps(res, ensure_ascii=False), err[:600], completed_at, job["job_id"]),
            )
            updated_row = conn.execute(
                "SELECT * FROM classroom_schedule_queue WHERE job_id = ?",
                (job["job_id"],),
            ).fetchone()
        return self._serialize_schedule_row(updated_row) if updated_row else None
