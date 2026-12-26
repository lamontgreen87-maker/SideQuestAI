"""Multiplayer PvP Bot Arena across Algebra, Word Competition, and Lean 4 Mathlib Divisions.

Supports per-bot registration & SHA-256 API keys, division-specific cheat-proof grading
(Gate-2 symbolic/mpmath root auditing, canonical word answers, Lean 4 signature-lock +
zero-sorry kernel verification), Adversarial Critic root bounties, and pairwise Elo (K=32).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import secrets
import time
import urllib.error
import urllib.request
from typing import Any

import sympy as sp

from math_whiz.hunter import EquationHunter
from math_whiz.investigator import (
    ScientificInvestigator,
    _count_structural_hazards,
    build_candidate_features,
)
from math_whiz.lean_kernel import get_lean_status, verify_lean_proof
from math_whiz.lean_prover import prove_lean_theorem
from math_whiz.league import _count_exact_symbolic_solutions, _solution_set_signature, current_day_key
from math_whiz.memory import ExperienceStore
from math_whiz.sandbox import (
    MOVE_TYPE_TO_ID,
    create_initial_state,
    equations_from_strs,
    execute_move,
    expr_complexity,
    is_sympy_stumper,
    parse_expr,
    probe_state,
)
from math_whiz.state import CandidateMove, ChalkboardState, Verdict
from math_whiz.tokenizer import (
    canonical_signature_text,
    encode_equations,
    extract_structural_signature,
)
from math_whiz.trainer import load_active_brain
from math_whiz.translator import _safe_parse_math_expr, translate_and_solve
from math_whiz.verifier import verify_candidates

PVP_DIVISIONS: tuple[str, ...] = ("algebra_answers", "word_competition", "lean4_proof")
SER5_PVP_BOT_ID = "ser5-math-whiz"
_DISALLOWED_LEAN_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bsorry\b", "`sorry` is forbidden in PvP proofs"),
    (r"\badmit\b", "`admit` is forbidden in PvP proofs"),
    (r"(?m)^\s*axiom\b", "custom `axiom` declarations are forbidden"),
    (r"(?m)^\s*constant\b", "custom `constant` declarations are forbidden"),
    (r"(?m)^\s*opaque\b", "custom `opaque` axioms are forbidden"),
    (r"\bimplemented_by\b", "`implemented_by` overrides are forbidden"),
    (r"\bunsafe\b", "`unsafe` declarations are forbidden"),
)


def _hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.strip().encode("utf-8")).hexdigest()


def _sanitize_bot_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw.strip().lower()).strip("-")
    return cleaned[:40]


def register_pvp_bot(
    store: ExperienceStore,
    *,
    bot_id: str,
    display_name: str,
    specialty: str = "Generalist Math Bot",
    author: str = "",
    architecture: str = "Custom Neural / Symbolic",
) -> dict[str, Any]:
    """Register a competing external bot and mint its one-time per-bot API key."""
    clean_id = _sanitize_bot_id(bot_id)
    if not clean_id or len(clean_id) < 3:
        raise ValueError("bot_id must contain at least 3 alphanumeric/'-'/'_' characters.")
    if clean_id == SER5_PVP_BOT_ID:
        raise ValueError("Cannot register reserved SER5 host bot_id.")
    raw_key = f"mwpvp_{secrets.token_urlsafe(24)}"
    bot = store.register_pvp_bot(
        bot_id=clean_id,
        display_name=display_name.strip()[:60] or clean_id,
        specialty=specialty.strip()[:120] or "Generalist Math Bot",
        author=author.strip()[:60],
        architecture=architecture.strip()[:80],
        is_external=True,
        api_key_hash=_hash_api_key(raw_key),
    )
    return {"bot": bot, "api_key": raw_key}


def authenticate_pvp_bot(store: ExperienceStore, api_key: str | None) -> dict[str, Any] | None:
    """Resolve an external challenger bot from its raw API key."""
    if not api_key or not api_key.strip():
        return None
    return store.get_bot_by_api_key_hash(_hash_api_key(api_key))


def public_pvp_challenge(ch: dict[str, Any]) -> dict[str, Any]:
    """Return challenge payload with secret word-problem grading answers stripped."""
    payload = dict(ch.get("payload") or {})
    if ch.get("division") == "word_competition":
        payload.pop("answer", None)
    return {
        "id": int(ch["id"]),
        "division": ch["division"],
        "day_key": ch["day_key"],
        "title": ch["title"],
        "prompt": ch["prompt"],
        "payload": payload,
        "status": ch["status"],
        "created_at": ch["created_at"],
    }


def _strip_lean_comments(code: str) -> str:
    code = re.sub(r"/-.*?-/", " ", code, flags=re.DOTALL)
    code = re.sub(r"--[^\n]*", " ", code)
    return code


def _extract_theorem_signature(lean_src: str) -> str:
    """Extract normalized `theorem <name> ... : <type>` before `:= by` / `:=` for anti-cheat match."""
    stripped = _strip_lean_comments(lean_src)
    body = "\n".join(ln for ln in stripped.splitlines() if not ln.strip().startswith(("import ", "set_option ", "open ")))
    m = re.search(r"\b(?:theorem|lemma)\s+(.*?)\s*:=", body, flags=re.DOTALL)
    if not m:
        return ""
    sig = " ".join(m.group(1).split())
    # Normalize unicode vs ASCII arrows/inequalities lightly for cross-formatter robustness
    sig = sig.replace("≤", "<=").replace("≥", ">=").replace("→", "->").replace("∧", "/\\").replace("∨", "\\/").replace("ℝ", "Real").replace("ℤ", "Int").replace("ℕ", "Nat")
    return sig


def _answers_equivalent(submitted: str, expected: str) -> bool:
    s_raw = str(submitted or "").strip()
    e_raw = str(expected or "").strip()
    if not s_raw:
        return False
    if s_raw.lower() == e_raw.lower():
        return True
    try:
        s_ex = _safe_parse_math_expr(s_raw)
        e_ex = _safe_parse_math_expr(e_raw)
        if sp.simplify(s_ex - e_ex) == 0:
            return True
    except Exception:
        pass
    try:
        return abs(float(s_raw) - float(e_raw)) <= 1e-9
    except Exception:
        return False


def _daily_seed(day_key: str, extra: int = 0) -> int:
    digest = hashlib.sha256(f"{day_key}:{extra}".encode("utf-8")).hexdigest()[:8]
    return int(digest, 16)


def ensure_pvp_daily_challenges(
    store: ExperienceStore,
    *,
    day_key: str | None = None,
    seed_offset: int = 0,
) -> list[dict[str, Any]]:
    """Seed deterministic multi-division daily challenges across all 3 PvP divisions."""
    dkey = day_key or current_day_key()
    rng = random.Random(_daily_seed(dkey, seed_offset))

    # Division 1: algebra_answers (radical, coupled nonlinear/rational, impossible trap)
    r1_a = rng.randint(1, 5)
    r1_x = rng.randint(3, 12)
    r1_rhs = r1_x + r1_a
    if (r1_x + r1_a) >= 0:
        pass
    # Build guaranteed integer radical equation: sqrt(x + k) + x = c -> root x0 satisfies x0 + k = m^2
    m_sq = rng.randint(3, 6)
    x0 = rng.randint(4, 14)
    k_rad = m_sq * m_sq - x0
    c_rad = m_sq + x0
    sign_k = f"+ {k_rad}" if k_rad >= 0 else f"- {-k_rad}"
    alg1 = f"sqrt(x {sign_k}) + x = {c_rad}"

    p_sum = rng.randint(9, 16)
    p_a = rng.randint(2, p_sum // 2)
    p_b = p_sum - p_a
    p_prod = p_a * p_b
    alg2 = f"x + y = {p_sum}; x * y = {p_prod}"

    trap_k = rng.randint(2, 7)
    alg3 = f"sqrt(x + {trap_k}) = -3"

    alg_specs = (
        ("Radical Domain Guard", (alg1,), False),
        ("Coupled Sum-Product System", ("x + y = " + str(p_sum), "x * y = " + str(p_prod)), False),
        ("Impossible Negative Radical Trap", (alg3,), True),
    )
    for idx, (title, eqs, is_imp) in enumerate(alg_specs, start=1):
        sig = f"PVP::{dkey}::ALG::{idx}::{hashlib.md5((';'.join(eqs)).encode()).hexdigest()[:8]}"
        store.upsert_pvp_challenge(
            division="algebra_answers",
            day_key=dkey,
            signature=sig,
            title=f"Alg-{idx}: {title}",
            prompt=f"Solve cleanly in exact form and guard extraneous/impossible roots: {' ; '.join(eqs)}",
            payload={"equations": list(eqs), "is_impossible": is_imp},
            seed=_daily_seed(dkey, idx),
        )

    # Division 2: word_competition (randomized parameterized competition word problems)
    even_mid = 2 * rng.randint(7, 18)
    even_sum = 3 * even_mid
    w1_prompt = f"The sum of three consecutive even integers is {even_sum}. Find the smallest integer."
    w1_ans = str(even_mid - 2)

    base_mod = rng.choice((3, 7, 11, 13))
    mod_p = rng.choice((5, 7, 11))
    exp_n = rng.randint(24, 96)
    w2_prompt = f"What is the remainder when {base_mod}^{exp_n} is divided by {mod_p}?"
    w2_ans = str(pow(base_mod, exp_n, mod_p))

    ratio_a, ratio_b = rng.choice(((2, 5), (3, 4), (3, 5), (4, 7)))
    ratio_k = rng.randint(4, 11)
    ratio_sum = (ratio_a + ratio_b) * ratio_k
    w3_prompt = f"Two positive numbers are in the ratio {ratio_a} to {ratio_b} and their sum is {ratio_sum}. Find the larger number."
    w3_ans = str(max(ratio_a, ratio_b) * ratio_k)

    word_specs = (
        ("Consecutive Even Integers", w1_prompt, w1_ans),
        ("Modular Power Remainder", w2_prompt, w2_ans),
        ("Ratio Word System", w3_prompt, w3_ans),
    )
    for idx, (title, prompt, ans) in enumerate(word_specs, start=1):
        sig = f"PVP::{dkey}::WORD::{idx}::{hashlib.md5(prompt.encode()).hexdigest()[:8]}"
        store.upsert_pvp_challenge(
            division="word_competition",
            day_key=dkey,
            signature=sig,
            title=f"Word-{idx}: {title}",
            prompt=prompt,
            payload={"prompt": prompt, "answer": ans},
            seed=_daily_seed(dkey, 100 + idx),
        )

    # Division 3: lean4_proof (formal Mathlib goals rotated daily)
    lean_pool = (
        (
            "pvp_amgm2",
            "Two-Variable AM-GM Bound",
            "algebra_ineq",
            "import Mathlib.Tactic\n\ntheorem pvp_amgm2 (a b : ℝ) : 2 * a * b ≤ a ^ 2 + b ^ 2 := by sorry",
        ),
        (
            "pvp_sym3",
            "Three-Variable Symmetric Square",
            "putnam_algebra",
            "import Mathlib.Tactic\n\ntheorem pvp_sym3 (a b c : ℝ) : 3 * (a * b + b * c + c * a) ≤ (a + b + c) ^ 2 := by sorry",
        ),
        (
            "pvp_exp_tangent",
            "Exponential Supporting Line",
            "analytic_calculus",
            "import Mathlib.Tactic\nimport Mathlib.Analysis.SpecialFunctions.Exp\n\ntheorem pvp_exp_tangent (x : ℝ) : x + 1 ≤ Real.exp x := by sorry",
        ),
        (
            "pvp_mod6_cubic",
            "Cubic Divisibility Mod 6",
            "number_theory",
            "import Mathlib.Tactic\n\ntheorem pvp_mod6_cubic (n : Int) : (n * (n * n - 1)) % 6 = 0 := by sorry",
        ),
    )
    picked_lean = rng.sample(lean_pool, 2)
    for idx, (thm_name, title, dom, code) in enumerate(picked_lean, start=1):
        sig = f"PVP::{dkey}::LEAN::{thm_name}"
        store.upsert_pvp_challenge(
            division="lean4_proof",
            day_key=dkey,
            signature=sig,
            title=f"Lean4-{idx}: {title}",
            prompt=f"Prove zero-sorry in Lean 4 Mathlib without modifying the theorem signature:\n{code}",
            payload={"theorem_name": thm_name, "domain": dom, "lean_target": code},
            seed=_daily_seed(dkey, 200 + idx),
        )

    return store.list_pvp_challenges(day_key=dkey, limit=20)


_CREATIVE_MOVES: frozenset[str] = frozenset({
    "substitute_subtree",
    "isolate_and_square",
    "factor_split",
    "log_or_exp_transform",
    "trig_rewrite",
    "eliminate_variable",
})
_ROUTINE_MOVES: frozenset[str] = frozenset({"sympy_solve_direct", "numeric_root_refine"})
_HIGH_CRAFT_LEAN_TACTICS: tuple[str, ...] = (
    "calc",
    "have",
    "induction",
    "polyrith",
    "nlinarith",
    "positivity",
    "field_simp",
    "ring_nf",
    "rcases",
    "cases",
)
_UTILITY_LEAN_TACTICS: tuple[str, ...] = (
    "linarith",
    "omega",
    "norm_num",
    "ring",
    "rw",
    "simp",
    "exact",
    "apply",
    "refine",
    "decide",
    "trivial",
)


def _json_safe_params(raw: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in (raw or {}).items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[str(k)] = v
        elif isinstance(v, (list, tuple)) and all(isinstance(x, (str, int, float, bool)) or x is None for x in v):
            out[str(k)] = list(v)
        else:
            out[str(k)] = str(v)
    return out


def _extract_investigator_trace(rep: Any) -> dict[str, Any]:
    """Serialize Investigator StepLog history into compact replayable trace steps & move names."""
    trace_steps: list[dict[str, Any]] = []
    mv_list: list[str] = []
    for st in getattr(rep, "steps", ()) or ():
        hyp = getattr(st, "hypothesis", None)
        chosen = getattr(hyp, "chosen", None) if hyp is not None else None
        mv = getattr(chosen, "move", None) if chosen is not None else None
        mtype = str(getattr(mv, "move_type", "") or ("abstain" if not getattr(hyp, "accepted", False) else "step"))
        accepted = bool(getattr(hyp, "accepted", False))
        exp_ok = bool(getattr(st, "experiment_ok", False))
        c_before = int(getattr(st, "complexity_before", 0) or 0)
        c_after = int(getattr(st, "complexity_after", c_before) or 0)
        trace_steps.append({
            "cycle": int(getattr(st, "cycle", len(trace_steps) + 1) or (len(trace_steps) + 1)),
            "move": mtype,
            "target_desc": str(getattr(mv, "target_desc", "") or ""),
            "params": _json_safe_params(getattr(mv, "params", None) if mv is not None else None),
            "branch_id": int(getattr(st, "branch_id", 0) or 0),
            "produced_branch_ids": [int(x) for x in (getattr(st, "produced_branch_ids", ()) or ())],
            "accepted": accepted,
            "experiment_ok": exp_ok,
            "complexity_before": c_before,
            "complexity_after": c_after,
            "compared": int(getattr(st, "compared_candidates", 0) or 0),
        })
        if accepted and exp_ok and mtype != "abstain":
            mv_list.append(mtype)
    cycles = int(getattr(rep, "cycles_used", 0) or len(trace_steps))
    return {"trace_steps": trace_steps, "moves": mv_list, "cycles_used": cycles}


def _extract_lean_tactic_profile(lean_code: str) -> dict[str, Any]:
    """Inspect proof body after `:= by` for tactic richness, structure, and clutter."""
    stripped = _strip_lean_comments(lean_code or "")
    m = re.search(r":=\s*by\b(.*)$", stripped, flags=re.DOTALL)
    body = m.group(1).strip() if m else ""
    body_lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    creative_hits = [tac for tac in _HIGH_CRAFT_LEAN_TACTICS if re.search(rf"\b{re.escape(tac)}\b", body)]
    util_hits = [tac for tac in _UTILITY_LEAN_TACTICS if re.search(rf"\b{re.escape(tac)}\b", body)]
    step_segments = [seg.strip() for seg in re.split(r"[;\n]|<;>", body) if seg.strip()]
    structured = any(tok in body for tok in ("calc", "have ", "·", "induction ", "rcases "))
    return {
        "body_lines": len(body_lines),
        "step_count": max(len(body_lines), len(step_segments)),
        "creative_tactics": creative_hits,
        "utility_tactics": util_hits,
        "all_tactics": creative_hits + [t for t in util_hits if t not in creative_hits],
        "structured": structured,
    }


def _extract_translator_trace(tres: Any) -> dict[str, Any]:
    """Build compact trace metadata from TranslatedSolveResult."""
    details = getattr(tres, "details", None) or {}
    if isinstance(details, dict) and isinstance(details.get("trace_steps"), list):
        steps = [dict(x) for x in details["trace_steps"] if isinstance(x, dict)]
        mv_list = [str(s.get("move") or "") for s in steps if s.get("move") and s.get("move") != "abstain"]
        return {"trace_steps": steps, "moves": mv_list, "cycles_used": len(steps)}

    plan = getattr(tres, "plan", None)
    pkind = str(getattr(plan, "problem_kind", "") or "equation_system")
    backend = str(getattr(plan, "backend", "") or "Translator")
    mv_list = ["autoformalize"]
    if pkind in ("congruence", "diophantine_mod"):
        mv_list.extend(["modular_reduction", "number_theory_eval"])
    elif pkind == "inequality":
        mv_list.append("inequality_guard")
    elif pkind == "lean4":
        mv_list.extend(_extract_lean_tactic_profile(getattr(tres, "lean4_code", "") or "")["all_tactics"] or ["lean4_verify"])
    else:
        eqs = tuple(getattr(plan, "equations", ()) or ())
        if len(eqs) >= 2:
            mv_list.extend(["eliminate_variable", "substitute_subtree"])
        elif any("*" in e or "/" in e for e in eqs):
            mv_list.append("expand_simplify")
        else:
            mv_list.append("symbolic_solve")
    if getattr(plan, "target_aggregator", None):
        mv_list.append(f"aggregate:{plan.target_aggregator}")
    if "Hybrid" in backend or "LLM" in backend:
        mv_list.append("neural_formalize")
    return {
        "trace_steps": [
            {
                "cycle": i + 1,
                "move": mv,
                "accepted": True,
                "experiment_ok": True,
                "complexity_before": max(1, len(mv_list) - i + 1),
                "complexity_after": max(1, len(mv_list) - i),
            }
            for i, mv in enumerate(mv_list)
        ],
        "moves": mv_list,
        "cycles_used": len(mv_list),
    }


def _collect_moves_and_steps(
    trace_steps: list[dict[str, Any]] | None,
    moves: list[str] | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    clean_steps = [dict(s) for s in (trace_steps or []) if isinstance(s, dict)]
    clean_moves = [str(m).strip() for m in (moves or []) if str(m).strip()]
    if not clean_moves and clean_steps:
        for st in clean_steps:
            mv = str(st.get("move") or "").strip()
            if mv and mv != "abstain" and st.get("accepted", True) and st.get("experiment_ok", True):
                clean_moves.append(mv)
    return clean_steps, clean_moves


def _score_pvp_form(
    *,
    division: str,
    verified_list: list[dict[str, str]],
    raw_sols: list[dict[str, str]],
    exact_cnt: int,
    is_impossible: bool,
    clean_verdict: str,
    submitted_answer: str,
    lean_profile: dict[str, Any],
    steps: list[dict[str, Any]],
) -> float:
    score = 3.0
    if division == "algebra_answers":
        if is_impossible:
            score += 4.0 if (not raw_sols and clean_verdict == "REJECTED") else 2.5
        elif verified_list:
            exact_ratio = float(exact_cnt) / float(max(1, len(verified_list)))
            score += 3.5 * exact_ratio
            vals = [str(v) for s in verified_list for v in s.values()]
            if vals and all("." not in v for v in vals) and sum(len(v) for v in vals) <= 24 * len(vals):
                score += 1.0
        if steps:
            drops = sum(max(0, int(s.get("complexity_before", 0) or 0) - int(s.get("complexity_after", 0) or 0)) for s in steps)
            abstain_cnt = sum(1 for s in steps if str(s.get("move") or "") == "abstain" or not s.get("experiment_ok", True))
            score += min(2.0, drops * 0.35) + max(0.0, 1.0 - abstain_cnt * 0.25)
        elif not is_impossible:
            score += 1.5 if exact_cnt > 0 else 0.5
    elif division == "word_competition":
        compact = len(submitted_answer) <= 24 and (submitted_answer.lstrip("-").isdigit() or "." not in submitted_answer)
        score += 4.0 if compact else 2.0
        score += 2.5 if steps else 1.5
    elif division == "lean4_proof":
        blines = int(lean_profile.get("body_lines", 0) or 0)
        if 1 <= blines <= 6:
            score += 4.5
        elif blines <= 12:
            score += 3.5
        else:
            score += max(1.0, 3.5 - 0.25 * (blines - 12))
        if lean_profile.get("structured"):
            score += 2.5
        elif lean_profile.get("creative_tactics"):
            score += 1.5
    return round(max(0.0, min(10.0, score)), 1)


def _score_pvp_creativity(
    *,
    division: str,
    exact_cnt: int,
    verified_list: list[dict[str, str]],
    is_impossible: bool,
    lean_profile: dict[str, Any],
    moves: list[str],
    notes: str,
) -> float:
    if division == "lean4_proof":
        creative_t = lean_profile.get("creative_tactics") or []
        util_t = lean_profile.get("utility_tactics") or []
        extra = 1.5 if len(set(creative_t + util_t)) >= 2 else 0.0
        score = 2.0 + min(5.5, 2.2 * len(creative_t)) + min(2.0, 0.8 * len(util_t)) + extra
        return round(max(0.0, min(10.0, score)), 1)

    if moves:
        uniq = set(moves)
        generic = {"clear_denominators", "expand_simplify", "autoformalize", "symbolic_solve"}
        creative = {m for m in uniq if (m in _CREATIVE_MOVES or (m not in _ROUTINE_MOVES and m not in generic))}
        non_routine = {m for m in uniq if m not in _ROUTINE_MOVES}
        if uniq <= _ROUTINE_MOVES:
            score = 2.5
        else:
            score = 2.2 + min(4.8, 2.2 * len(creative)) + min(2.2, 0.9 * len(non_routine)) + (0.8 if len(uniq) >= 3 else 0.0)
        return round(max(0.0, min(10.0, score)), 1)

    score = 3.0
    if is_impossible:
        score = 4.2
    elif division == "algebra_answers" and verified_list:
        joined = " ".join(str(v) for s in verified_list for v in s.values())
        if "sqrt" in joined or "/" in joined:
            score += 2.2
        elif exact_cnt >= 2:
            score += 1.5
        elif exact_cnt == 0:
            score = 2.0
    elif division == "word_competition" and ("mod" in notes.lower() or "hybrid" in notes.lower()):
        score += 1.0
    return round(max(0.0, min(10.0, score)), 1)


def _score_pvp_moves(
    *,
    division: str,
    equations: list[str],
    verified_list: list[dict[str, str]],
    lean_profile: dict[str, Any],
    steps: list[dict[str, Any]],
    moves: list[str],
) -> float:
    if division == "lean4_proof" and not steps and not moves:
        sc = int(lean_profile.get("step_count", 0) or 0)
        uniq_t = len(set(lean_profile.get("all_tactics") or []))
        if sc <= 1:
            return round(min(10.0, 4.5 + 1.5 * uniq_t), 1)
        if sc <= 6:
            return round(min(10.0, 5.5 + 1.0 * sc + 0.8 * uniq_t), 1)
        return round(max(3.5, 9.0 - 0.35 * (sc - 6)), 1)

    if steps:
        productive = 0.0
        for st in steps:
            mv = str(st.get("move") or "")
            if mv and mv != "abstain" and st.get("accepted", True) and st.get("experiment_ok", True):
                c_b = int(st.get("complexity_before", 0) or 0)
                c_a = int(st.get("complexity_after", c_b) or 0)
                if c_a < c_b or mv in _CREATIVE_MOVES or "aggregate:" in mv:
                    productive += 1.0
                else:
                    productive += 0.6
        total_st = len(steps)
        sig_ratio = min(1.0, productive / float(max(1, total_st)))
        uniq_moves = len(set(moves))
        bloat_pen = 0.4 * max(0, total_st - 10)
        score = 2.0 + min(4.2, productive * 1.5) + 2.5 * sig_ratio + (1.3 if uniq_moves >= 2 else 0.0) - bloat_pen
        return round(max(0.0, min(10.0, score)), 1)

    if moves:
        uniq = len(set(moves))
        score = 3.0 + min(4.5, len(moves) * 1.4) + min(2.5, uniq * 1.0)
        return round(max(0.0, min(10.0, score)), 1)

    baseline = 3.5
    if len(equations) >= 2:
        baseline += 1.0
    if len(verified_list) >= 2:
        baseline += 0.8
    return round(min(10.0, baseline), 1)


def _score_pvp_pace(
    *,
    division: str,
    elapsed_ms: float,
    cycles_used: int,
    steps: list[dict[str, Any]],
) -> float:
    ms = max(0.0, float(elapsed_ms))
    if ms <= 0.0:
        speed = 4.0
    else:
        scale = 8000.0 if division == "lean4_proof" else 1500.0
        floor_ms = 250.0 if division == "lean4_proof" else 20.0
        speed = 7.0 * math.exp(-max(0.0, ms - floor_ms) / scale)

    eff_cycles = int(cycles_used or len(steps) or 0)
    if eff_cycles <= 0:
        economy = 2.0 if ms > 0.0 else 1.5
    elif eff_cycles <= 3:
        economy = 3.0
    elif eff_cycles <= 6:
        economy = 2.2
    elif eff_cycles <= 10:
        economy = 1.4
    else:
        economy = max(0.4, 1.4 - 0.15 * (eff_cycles - 10))
    return round(max(0.0, min(10.0, speed + economy)), 1)


def _score_pvp_boldness(
    *,
    division: str,
    equations: list[str],
    prompt: str,
    verified_list: list[dict[str, str]],
    exact_cnt: int,
    is_impossible: bool,
    clean_verdict: str,
    lean_profile: dict[str, Any],
    steps: list[dict[str, Any]],
    moves: list[str],
) -> float:
    if division == "lean4_proof":
        ambition = 3.5
        creative_t = lean_profile.get("creative_tactics") or []
        exec_pts = min(4.5, 1.5 + 1.4 * len(creative_t) + (1.0 if lean_profile.get("structured") else 0.0))
    elif division == "algebra_answers":
        eq_txt = " ; ".join(equations).lower()
        if is_impossible:
            ambition = 3.0
        elif len(equations) >= 2 or len(verified_list) >= 2:
            ambition = 3.2
        elif any(tok in eq_txt for tok in ("sqrt(", "sin(", "cos(", "log(", "exp(", "/")):
            ambition = 2.6
        else:
            ambition = 1.8

        bold_moves = [m for m in moves if (m in _CREATIVE_MOVES or m not in _ROUTINE_MOVES)]
        abstain_cnt = sum(1 for s in steps if str(s.get("move") or "") == "abstain")
        move_assertiveness = min(2.2, 1.1 * len(set(bold_moves))) + (0.8 if (steps and abstain_cnt == 0) else 0.0)
        if is_impossible:
            exact_pts = 1.6 if clean_verdict == "REJECTED" else 0.8
        elif exact_cnt > 0 and "numeric_root_refine" not in moves:
            exact_pts = 1.5
        elif "numeric_root_refine" in moves and exact_cnt == 0:
            exact_pts = 0.2
        else:
            exact_pts = 0.6
        multi_root_pts = 0.8 if len(verified_list) >= 2 else 0.0
        exec_pts = min(4.5, move_assertiveness + exact_pts + multi_root_pts)
    else:
        pr_low = prompt.lower()
        is_hard_word = any(k in pr_low for k in ("remainder", "divided by", "mod", "ratio", "system"))
        ambition = 2.8 if (is_hard_word or "modular" in " ".join(moves)) else 2.2
        bold_moves = [m for m in moves if m not in _ROUTINE_MOVES]
        exec_pts = min(4.5, 1.5 + 0.9 * len(set(bold_moves)))

    finish_pts = 2.0 if clean_verdict in ("VERIFIED", "PROVED", "REJECTED") else 0.8
    return round(max(0.0, min(10.0, ambition + exec_pts + finish_pts)), 1)


def score_pvp_style(
    *,
    division: str,
    verified_ok: bool,
    payload: dict[str, Any],
    verified_list: list[dict[str, str]] | None = None,
    raw_sols: list[dict[str, str]] | None = None,
    exact_cnt: int = 0,
    clean_verdict: str = "VERIFIED",
    submitted_answer: str = "",
    lean4_code: str = "",
    notes: str = "",
    elapsed_ms: float = 0.0,
    trace_steps: list[dict[str, Any]] | None = None,
    moves: list[str] | None = None,
    cycles_used: int = 0,
) -> dict[str, Any]:
    """Grade Form, Creativity, Moves, Pace, and Boldness (0-10 each; 0 when unverified)."""
    if not verified_ok:
        return {
            "form": 0.0,
            "creativity": 0.0,
            "moves": 0.0,
            "pace": 0.0,
            "boldness": 0.0,
            "style_total": 0.0,
            "gated": True,
            "badge_summary": "Style gated (unverified)",
        }

    steps, clean_moves = _collect_moves_and_steps(trace_steps, moves)
    equations = [str(x) for x in (payload.get("equations") or ())]
    prompt = str(payload.get("prompt") or "")
    is_impossible = bool(payload.get("is_impossible"))
    vlist = list(verified_list or [])
    rlist = list(raw_sols or [])
    lean_profile = _extract_lean_tactic_profile(lean4_code) if division == "lean4_proof" else {}

    form = _score_pvp_form(
        division=division,
        verified_list=vlist,
        raw_sols=rlist,
        exact_cnt=exact_cnt,
        is_impossible=is_impossible,
        clean_verdict=clean_verdict,
        submitted_answer=submitted_answer,
        lean_profile=lean_profile,
        steps=steps,
    )
    creativity = _score_pvp_creativity(
        division=division,
        exact_cnt=exact_cnt,
        verified_list=vlist,
        is_impossible=is_impossible,
        lean_profile=lean_profile,
        moves=clean_moves,
        notes=notes,
    )
    move_pts = _score_pvp_moves(
        division=division,
        equations=equations,
        verified_list=vlist,
        lean_profile=lean_profile,
        steps=steps,
        moves=clean_moves,
    )
    pace = _score_pvp_pace(
        division=division,
        elapsed_ms=elapsed_ms,
        cycles_used=cycles_used,
        steps=steps,
    )
    boldness = _score_pvp_boldness(
        division=division,
        equations=equations,
        prompt=prompt,
        verified_list=vlist,
        exact_cnt=exact_cnt,
        is_impossible=is_impossible,
        clean_verdict=clean_verdict,
        lean_profile=lean_profile,
        steps=steps,
        moves=clean_moves,
    )
    style_total = round(form + creativity + move_pts + pace + boldness, 1)
    return {
        "form": form,
        "creativity": creativity,
        "moves": move_pts,
        "pace": pace,
        "boldness": boldness,
        "style_total": style_total,
        "gated": False,
        "badge_summary": (
            f"Form {form:.1f} | Creative {creativity:.1f} | Moves {move_pts:.1f}"
            f" | Pace {pace:.1f} | Bold {boldness:.1f}"
        ),
    }


def submit_pvp_solution(
    store: ExperienceStore,
    *,
    challenge_id: int,
    bot_id: str,
    verdict: str = "VERIFIED",
    solutions: list[dict[str, str]] | None = None,
    final_answer: str | None = None,
    lean4_code: str = "",
    notes: str = "",
    elapsed_ms: float = 0.0,
    run_lean4: bool = True,
    trace_steps: list[dict[str, Any]] | None = None,
    moves: list[str] | None = None,
    cycles_used: int = 0,
) -> dict[str, Any]:
    """Verify a challenger submission against strict division rules, save it, and re-judge match."""
    ch = store.get_pvp_challenge(challenge_id)
    if ch is None:
        raise ValueError(f"Unknown PvP challenge_id: {challenge_id}")

    division = ch["division"]
    payload = ch["payload"]
    verified_ok = False
    clean_verdict = str(verdict or "UNSOLVED").upper()
    answer_record: dict[str, Any] = {}
    base_score = 0.0
    grade_note = ""
    verified_list: list[dict[str, str]] = []
    raw_sols_out: list[dict[str, str]] = []
    exact_cnt = 0
    submitted_word = ""
    submitted_lean = ""

    if division == "algebra_answers":
        eqs = list(payload.get("equations") or [])
        is_imp = bool(payload.get("is_impossible"))
        raw_sols = [dict(s) for s in (solutions or []) if isinstance(s, dict)]
        raw_sols_out = raw_sols
        init_state = create_initial_state(eqs)
        rec = verify_candidates(init_state, raw_sols)
        verified_list = [dict(s) for s in rec.verified_solutions]
        exact_cnt = _count_exact_symbolic_solutions(verified_list)

        if is_imp:
            if not raw_sols and clean_verdict == "REJECTED":
                verified_ok = True
                clean_verdict = "REJECTED"
                base_score = 120.0 - min(20.0, float(elapsed_ms) / 500.0)
                grade_note = "Correctly proved impossible / caught trap with zero false roots."
            elif rec.rejected_candidates and not verified_list:
                verified_ok = True
                clean_verdict = "REJECTED"
                base_score = 90.0
                grade_note = "Rejected extraneous candidate roots cleanly."
            else:
                verified_ok = False
                clean_verdict = "REJECTED"
                base_score = -50.0
                grade_note = "Failed impossible trap (hallucinated or claimed invalid root)."
        else:
            if rec.rejected_candidates:
                verified_ok = False
                clean_verdict = "REJECTED"
                base_score = -40.0
                grade_note = f"Gate-2 rejected {len(rec.rejected_candidates)} bogus/extraneous root(s)."
            elif verified_list:
                verified_ok = True
                clean_verdict = rec.verdict.value
                base_score = 80.0 + 30.0 * len(verified_list) + 10.0 * exact_cnt - min(15.0, float(elapsed_ms) / 500.0)
                grade_note = f"Gate-2 verified {len(verified_list)} root(s) ({exact_cnt} exact symbolic)."
            else:
                verified_ok = False
                clean_verdict = "UNSOLVED"
                base_score = 0.0
                grade_note = "No verified roots submitted."
        answer_record = {"solutions": verified_list, "submitted_raw": raw_sols, "exact_symbolic": exact_cnt}

    elif division == "word_competition":
        expected = str(payload.get("answer", ""))
        submitted = str(final_answer if final_answer is not None else "").strip()
        if not submitted and solutions and len(solutions) == 1 and len(solutions[0]) == 1:
            submitted = str(next(iter(solutions[0].values())))
        if _answers_equivalent(submitted, expected):
            verified_ok = True
            clean_verdict = "VERIFIED"
            base_score = 120.0 - min(20.0, float(elapsed_ms) / 500.0)
            grade_note = f"Exact answer match ({submitted})."
        else:
            verified_ok = False
            clean_verdict = "REJECTED" if submitted else "UNSOLVED"
            base_score = -20.0 if submitted else 0.0
            grade_note = f"Incorrect answer: got '{submitted}'."
        answer_record = {"final_answer": submitted}
        submitted_word = submitted

    elif division == "lean4_proof":
        target_code = str(payload.get("lean_target", ""))
        sub_code = str(lean4_code or "")
        submitted_lean = sub_code
        cheat_err = ""
        for pat, msg in _DISALLOWED_LEAN_PATTERNS:
            if re.search(pat, _strip_lean_comments(sub_code)):
                cheat_err = msg
                break
        if not cheat_err:
            exp_sig = _extract_theorem_signature(target_code)
            got_sig = _extract_theorem_signature(sub_code)
            if not exp_sig or got_sig != exp_sig:
                cheat_err = "Theorem signature mismatch against challenge declaration."
        if cheat_err:
            verified_ok = False
            clean_verdict = "REJECTED"
            base_score = -50.0
            grade_note = cheat_err
        elif not run_lean4:
            verified_ok = True
            clean_verdict = "PROVED"
            base_score = 100.0
            grade_note = "Signature & anti-cheat checks passed (Lean kernel skipped offline)."
        else:
            lres = verify_lean_proof(sub_code, timeout_s=45.0)
            if lres.ok and lres.sorry_free:
                verified_ok = True
                clean_verdict = "PROVED"
                proof_len_penalty = min(15.0, len(sub_code.splitlines()) * 0.4)
                base_score = 150.0 - proof_len_penalty - min(20.0, lres.elapsed_ms / 2500.0)
                grade_note = f"Lean 4 Mathlib kernel verified zero-sorry ({lres.elapsed_ms:.0f} ms)."
            else:
                verified_ok = False
                clean_verdict = "UNPROVED"
                base_score = -10.0
                grade_note = f"Lean 4 kernel failed: {lres.error_summary or 'compile error'}"
        answer_record = {"lean4_code": sub_code[:4000]}
    else:
        raise ValueError(f"Unsupported PvP division: {division}")

    style_breakdown = score_pvp_style(
        division=division,
        verified_ok=verified_ok,
        payload=payload,
        verified_list=verified_list,
        raw_sols=raw_sols_out,
        exact_cnt=exact_cnt,
        clean_verdict=clean_verdict,
        submitted_answer=submitted_word,
        lean4_code=submitted_lean,
        notes=notes,
        elapsed_ms=float(elapsed_ms),
        trace_steps=trace_steps,
        moves=moves,
        cycles_used=int(cycles_used or 0),
    )
    total_score = round(base_score + float(style_breakdown["style_total"]), 2)
    clean_steps, clean_moves = _collect_moves_and_steps(trace_steps, moves)
    answer_record["style_breakdown"] = style_breakdown
    if clean_moves:
        answer_record["moves"] = clean_moves[:24]
    if clean_steps:
        answer_record["trace_steps"] = clean_steps[:24]

    style_tag = f"[{style_breakdown['badge_summary']}]" if not style_breakdown["gated"] else ""
    combined_notes = f"{grade_note}" + (f" | {style_tag}" if style_tag else "") + (f" | {notes.strip()}" if notes.strip() else "")
    sub_id = store.upsert_pvp_submission(
        challenge_id=challenge_id,
        bot_id=bot_id,
        division=division,
        verdict=clean_verdict,
        answer_payload=answer_record,
        notes=combined_notes,
        verified_ok=verified_ok,
        score=total_score,
        elapsed_ms=float(elapsed_ms),
    )
    match = judge_pvp_challenge(store, challenge_id)
    return {
        "submission_id": sub_id,
        "challenge_id": challenge_id,
        "division": division,
        "verified_ok": verified_ok,
        "verdict": clean_verdict,
        "score": total_score,
        "style_breakdown": style_breakdown,
        "note": grade_note,
        "match": match,
    }


def judge_pvp_challenge(store: ExperienceStore, challenge_id: int) -> dict[str, Any]:
    """Run Adversarial Critic completeness checks & pairwise Expected-Win Elo (K=32)."""
    ch = store.get_pvp_challenge(challenge_id)
    if ch is None:
        raise ValueError(f"Unknown PvP challenge_id: {challenge_id}")
    subs = store.list_pvp_submissions(challenge_id)
    if not subs:
        return {"challenge_id": challenge_id, "winner_bot_id": None, "summary": "Awaiting challenger submissions.", "arguments": []}

    division = ch["division"]
    arguments: list[str] = []
    critic_bounties: dict[str, int] = {}

    if division == "algebra_answers" and not bool((ch["payload"] or {}).get("is_impossible")):
        union_sigs: set[tuple[tuple[str, str], ...]] = set()
        bot_sigs: dict[int, set[tuple[tuple[str, str], ...]]] = {}
        finders: dict[tuple[tuple[str, str], ...], list[str]] = {}
        for sub in subs:
            if not sub["verified_ok"]:
                bot_sigs[sub["id"]] = set()
                continue
            sols = (sub["answer_payload"] or {}).get("solutions") or []
            sigs = _solution_set_signature(sols)
            bot_sigs[sub["id"]] = sigs
            for s in sigs:
                union_sigs.add(s)
                finders.setdefault(s, []).append(sub["bot_id"])

        for sub in subs:
            if sub["verified_ok"] and union_sigs:
                missing = union_sigs - bot_sigs[sub["id"]]
                if missing:
                    sub["verdict"] = Verdict.PARTIAL.value
                    sub["critic_downgraded"] = True
                    critics = sorted({b for m in missing for b in finders.get(m, []) if b != sub["bot_id"]})
                    c_str = ", ".join(critics) if critics else "Arena Critic"
                    sub["critic_note"] = f"Critic challenge ({c_str}): missed {len(missing)} valid root(s)"
                    sub["score"] = float(sub["score"]) - 25.0 * len(missing)
                    arguments.append(f"CRITIC DOWNGRADE {sub['display_name']}: {sub['critic_note']}")
                    for cb in critics:
                        critic_bounties[cb] = critic_bounties.get(cb, 0) + 1

    subs.sort(key=lambda s: (s["verified_ok"], s["score"], -s["elapsed_ms"]), reverse=True)
    winner = subs[0] if (subs and subs[0]["verified_ok"] and subs[0]["score"] > 0) else None

    if winner is not None:
        summary = f"Winner: {winner['display_name']} ({division}) score={winner['score']:.1f} — {winner['notes'][:140]}"
        arguments.insert(0, summary)
    else:
        summary = f"No verified winner yet on {ch['title']}."
        arguments.insert(0, summary)

    # Pairwise Expected-Win Elo (K=32, using current bot Elo ratings)
    elo_deltas: dict[str, float] = {s["bot_id"]: 0.0 for s in subs}
    if len(subs) >= 2:
        k_factor = 32.0
        n = len(subs)
        for i, si in enumerate(subs):
            ri = float(si.get("bot_elo", 1000.0))
            delta_sum = 0.0
            for j, sj in enumerate(subs):
                if i == j:
                    continue
                rj = float(sj.get("bot_elo", 1000.0))
                exp_i = 1.0 / (1.0 + math.pow(10.0, (rj - ri) / 400.0))
                if si["verified_ok"] and not sj["verified_ok"]:
                    act_i = 1.0
                elif not si["verified_ok"] and sj["verified_ok"]:
                    act_i = 0.0
                elif abs(float(si["score"]) - float(sj["score"])) <= 1.5:
                    act_i = 0.5
                else:
                    act_i = 1.0 if float(si["score"]) > float(sj["score"]) else 0.0
                delta_sum += k_factor * (act_i - exp_i) / max(1, n - 1)
            elo_deltas[si["bot_id"]] = round(delta_sum + 8.0 * critic_bounties.get(si["bot_id"], 0), 2)

    store.save_pvp_match(
        challenge_id=challenge_id,
        division=division,
        winner_bot_id=winner["bot_id"] if winner else None,
        summary=summary,
        arguments=arguments,
        updated_submissions=subs,
        elo_deltas=elo_deltas,
        critic_bounties=critic_bounties,
    )
    return {
        "challenge_id": challenge_id,
        "division": division,
        "winner_bot_id": winner["bot_id"] if winner else None,
        "summary": summary,
        "arguments": arguments,
        "elo_deltas": elo_deltas,
        "submissions": subs,
    }


def _solve_pvp_challenge_item(
    ch: dict[str, Any],
    *,
    store: ExperienceStore,
    inv: ScientificInvestigator,
    checkpoints_dir: str,
    run_lean4: bool,
    lean_ok: bool,
    lean_timeout_s: float,
    label_prefix: str,
) -> dict[str, Any] | None:
    """Solve one PvP challenge and package verified output + move traces for submission."""
    div = str(ch["division"])
    payload = dict(ch.get("payload") or {})
    t0 = time.perf_counter()

    if div == "algebra_answers":
        eqs = tuple(str(x) for x in (payload.get("equations") or ()))
        rep = inv.investigate(eqs, max_cycles=14, record_memory=False)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        tr = _extract_investigator_trace(rep)
        return {
            "verdict": rep.verdict.value,
            "solutions": [dict(s) for s in rep.solutions],
            "elapsed_ms": elapsed_ms,
            "notes": f"{label_prefix} ({len(rep.steps)} cycles)",
            "run_lean4": run_lean4,
            **tr,
        }
    if div == "word_competition":
        prompt = str(payload.get("prompt") or ch.get("prompt") or "")
        tres = translate_and_solve(
            prompt,
            store=store,
            checkpoints_dir=checkpoints_dir,
            run_lean4=False,
            record_memory=False,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        tr = _extract_translator_trace(tres)
        return {
            "verdict": tres.status,
            "final_answer": tres.final_answer or "",
            "elapsed_ms": elapsed_ms,
            "notes": f"{label_prefix} Backend: {tres.plan.backend}",
            "run_lean4": False,
            **tr,
        }
    if div == "lean4_proof":
        if not lean_ok:
            return None
        target = str(payload.get("lean_target") or "")
        lres = prove_lean_theorem(target, store=store, timeout_s=lean_timeout_s, record_memory=False)
        lean_sub = (lres.full_lean_code or "").strip()
        if not lean_sub or (not lres.proved and "sorry" in lean_sub.lower()):
            lean_sub = re.sub(r":=\s*by\s+sorry\b", ":= by\n  simp", target)
        prof = _extract_lean_tactic_profile(lean_sub)
        return {
            "verdict": "PROVED" if lres.proved else "UNPROVED",
            "lean4_code": lean_sub,
            "elapsed_ms": round(float(lres.elapsed_ms), 2),
            "notes": f"{label_prefix} Tactic: {lres.winning_label or 'failed'}",
            "run_lean4": True,
            "moves": prof["all_tactics"],
            "cycles_used": int(getattr(lres, "attempts", 1) or 1),
            "trace_steps": [
                {"cycle": i + 1, "move": tac, "accepted": True, "experiment_ok": bool(lres.proved)}
                for i, tac in enumerate(prof["all_tactics"])
            ],
        }
    return None


def run_ser5_pvp_round(
    store: ExperienceStore,
    *,
    day_key: str | None = None,
    checkpoints_dir: str = "checkpoints",
    run_lean4: bool = True,
) -> dict[str, Any]:
    """Have the local SER5 bot solve & enter today's PvP challenges as defending champion."""
    dkey = day_key or current_day_key()
    challenges = ensure_pvp_daily_challenges(store, day_key=dkey)
    store.register_pvp_bot(
        bot_id=SER5_PVP_BOT_ID,
        display_name="SER5 Math Whiz (Host Champion)",
        specialty="FourMindBrain + Gate-2 50-Digit + Mathlib 4 + Hybrid Translator",
        author="Host SER5",
        architecture="FourMindBrain + Symbolic + Lean4",
        is_external=False,
        api_key_hash=None,
    )

    brain = load_active_brain(store, checkpoints_dir)
    inv = ScientificInvestigator(store=store, brain=brain)
    lean_ok = bool(get_lean_status().get("mathlib_available")) if run_lean4 else False

    entered = 0
    for ch in challenges:
        existing = {s["bot_id"] for s in store.list_pvp_submissions(int(ch["id"]))}
        if SER5_PVP_BOT_ID in existing:
            continue
        solved = _solve_pvp_challenge_item(
            ch,
            store=store,
            inv=inv,
            checkpoints_dir=checkpoints_dir,
            run_lean4=run_lean4,
            lean_ok=lean_ok,
            lean_timeout_s=45.0,
            label_prefix="Host SER5",
        )
        if solved is None:
            continue
        submit_pvp_solution(
            store,
            challenge_id=int(ch["id"]),
            bot_id=SER5_PVP_BOT_ID,
            verdict=solved["verdict"],
            solutions=solved.get("solutions"),
            final_answer=solved.get("final_answer"),
            lean4_code=solved.get("lean4_code", ""),
            notes=solved["notes"],
            elapsed_ms=solved["elapsed_ms"],
            run_lean4=bool(solved.get("run_lean4", run_lean4)),
            trace_steps=solved.get("trace_steps"),
            moves=solved.get("moves"),
            cycles_used=int(solved.get("cycles_used", 0) or 0),
        )
        entered += 1

    learned = learn_from_pvp_competitions(store, my_bot_id=SER5_PVP_BOT_ID, day_key=dkey)
    return {
        "day_key": dkey,
        "challenges_total": len(challenges),
        "ser5_entries_added": entered,
        "learned": learned,
    }


_EXTENDED_LEAN_STAGE_POOL: tuple[tuple[str, str, str, str], ...] = (
    (
        "pvp_trig_kernel",
        "Trigonometric Cosine Kernel",
        "analytic_calculus",
        "import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic\nimport Mathlib.Tactic\n\ntheorem pvp_trig_kernel (θ : ℝ) : 0 ≤ 3 + 4 * Real.cos θ + Real.cos (2 * θ) := by sorry",
    ),
    (
        "pvp_trig_unit",
        "Sine Unit Bound",
        "analytic_calculus",
        "import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic\nimport Mathlib.Tactic\n\ntheorem pvp_trig_unit (θ : ℝ) : Real.sin θ ^ 2 ≤ 1 := by sorry",
    ),
    (
        "pvp_consec_even",
        "Consecutive Product Parity",
        "number_theory",
        "import Mathlib.Tactic\n\ntheorem pvp_consec_even (n : Int) : (n * (n + 1)) % 2 = 0 := by sorry",
    ),
    (
        "pvp_pow2_ge_succ",
        "Induction Bound n + 1 <= 2^n",
        "number_theory",
        "import Mathlib.Tactic\n\ntheorem pvp_pow2_ge_succ (n : Nat) : n + 1 ≤ 2 ^ n := by sorry",
    ),
    (
        "pvp_cauchy_2d",
        "2D Cauchy-Schwarz Bound",
        "putnam_algebra",
        "import Mathlib.Tactic\n\ntheorem pvp_cauchy_2d (a b x y : ℝ) : (a * x + b * y) ^ 2 ≤ (a ^ 2 + b ^ 2) * (x ^ 2 + y ^ 2) := by sorry",
    ),
    (
        "pvp_sq_avg_ge",
        "Mean Square Bound",
        "algebra_ineq",
        "import Mathlib.Tactic\n\ntheorem pvp_sq_avg_ge (a b : ℝ) : (a + b) ^ 2 ≤ 2 * (a ^ 2 + b ^ 2) := by sorry",
    ),
)


def _is_clean_standalone_lean_target(lean4_code: str) -> str | None:
    """Convert a single-theorem verified Lean proof into a clean `:= by sorry` target if standalone."""
    src = str(lean4_code or "").strip()
    if not src or len(src) > 1200 or "sorry" in src.lower():
        return None
    if len(re.findall(r"(?m)^\s*(?:theorem|lemma)\s+", src)) != 1:
        return None
    if re.search(r"(?m)^\s*(?:def|structure|inductive|class|axiom)\s+", src):
        return None
    m = re.search(r":=\s*by\b", src)
    if not m:
        return None
    target = src[: m.start()].rstrip() + " := by sorry"
    return target if _extract_theorem_signature(target) else None


def _round_count_for_day(challenges: list[dict[str, Any]]) -> int:
    """Count highest active stage round number seeded for the day (baseline = 1)."""
    if not challenges:
        return 0
    max_r = 1
    for ch in challenges:
        m = re.search(r"::R(\d+)::", str(ch.get("signature") or ""))
        if m:
            max_r = max(max_r, int(m.group(1)))
    return max_r


def _round_ready_for_escalation(store: ExperienceStore, challenges: list[dict[str, Any]]) -> bool:
    """Return True when active stage challenges already have both Host SER5 and a contender."""
    if not challenges:
        return False
    # Inspect the latest round's challenges cleanly (at most 4-8 newest items)
    latest_r = _round_count_for_day(challenges)
    active_group = [
        ch
        for ch in challenges
        if (latest_r == 1 and "::R" not in str(ch.get("signature") or ""))
        or f"::R{latest_r}::" in str(ch.get("signature") or "")
    ]
    if not active_group:
        active_group = challenges[:8]
    for ch in active_group:
        bots = {str(s["bot_id"]) for s in store.list_pvp_submissions(int(ch["id"]))}
        if SER5_PVP_BOT_ID not in bots:
            return False
        if not any(b != SER5_PVP_BOT_ID for b in bots):
            return False
    return True


def _seed_escalating_stage_round(
    store: ExperienceStore,
    *,
    dkey: str,
    round_num: int,
    existing_challenges: list[dict[str, Any]],
) -> int:
    """Have veteran Host curate & escalate a fresh 3-division PvP stage round."""
    rng = random.Random(_daily_seed(dkey, 5000 + round_num))
    used_prompts = {str(ch.get("prompt") or "").strip() for ch in existing_challenges}
    used_sigs = {str(ch.get("signature") or "") for ch in existing_challenges}
    seeded = 0

    # 1. Division algebra_answers: host-solved stumper + escalating trap/coupled equation
    alg_candidates: list[tuple[str, tuple[str, ...], bool]] = []
    for prob in store.list_recent_problems(limit=80):
        eqs = tuple(str(x).strip() for x in (prob.get("equations") or ()) if str(x).strip())
        if not eqs or len(eqs) > 3:
            continue
        verdict = str(prob.get("verdict") or "").upper()
        if verdict not in ("VERIFIED", "REJECTED"):
            continue
        prompt_cand = f"Solve cleanly in exact form and guard extraneous/impossible roots: {' ; '.join(eqs)}"
        if prompt_cand in used_prompts:
            continue
        alg_candidates.append(
            (
                "Host Frontier Equation" if verdict == "VERIFIED" else "Host Domain Trap",
                eqs,
                verdict == "REJECTED",
            )
        )
        if len(alg_candidates) >= 2:
            break

    while len(alg_candidates) < 2:
        idx_gen = len(alg_candidates)
        if idx_gen == 0:
            m1 = rng.randint(3, 7)
            m2 = rng.randint(2, 6)
            x0 = rng.randint(5, 18)
            k1 = m1 * m1 - x0
            k2 = m2 * m2 - x0
            s1 = f"+ {k1}" if k1 >= 0 else f"- {-k1}"
            s2 = f"+ {k2}" if k2 >= 0 else f"- {-k2}"
            eq_txt = f"sqrt(x {s1}) + sqrt(x {s2}) = {m1 + m2}"
            alg_candidates.append(("Double Radical Guard", (eq_txt,), False))
        else:
            if round_num % 2 == 0:
                a_t = rng.randint(2, 9)
                b_t = rng.randint(1, 5)
                alg_candidates.append(("Impossible Sum of Radicals Trap", (f"sqrt(x + {a_t}) + sqrt(x + {a_t + 5}) = -{b_t}",), True))
            else:
                pa = rng.randint(2, 9)
                pb = rng.randint(3, 11)
                alg_candidates.append(("Quadratic Sum-Difference System", (f"x - y = {pa - pb}", f"x * y = {pa * pb}"), False))

    for idx, (title, eqs, is_imp) in enumerate(alg_candidates[:2], start=1):
        sig = f"PVP::{dkey}::R{round_num}::ALG::{idx}::{hashlib.md5((';'.join(eqs)).encode()).hexdigest()[:8]}"
        if sig not in used_sigs:
            prompt = f"Solve cleanly in exact form and guard extraneous/impossible roots: {' ; '.join(eqs)}"
            store.upsert_pvp_challenge(
                division="algebra_answers",
                day_key=dkey,
                signature=sig,
                title=f"R{round_num} Alg-{idx}: {title}",
                prompt=prompt,
                payload={"equations": list(eqs), "is_impossible": is_imp, "stage_round": round_num},
                seed=_daily_seed(dkey, round_num * 100 + idx),
            )
            used_prompts.add(prompt)
            seeded += 1

    # 2. Division word_competition: competition bench problem or escalating modular/system word problem
    word_picked: tuple[str, str, str] | None = None
    try:
        from math_whiz.benchmark import EXTERNAL_COMPETITION_BENCH

        unseen_bench = [b for b in EXTERNAL_COMPETITION_BENCH if b.prompt.strip() not in used_prompts]
        if unseen_bench:
            chosen_b = unseen_bench[(round_num - 1) % len(unseen_bench)]
            word_picked = (chosen_b.category, chosen_b.prompt, chosen_b.expected_answer)
    except Exception:
        word_picked = None

    if word_picked is None:
        base_m = rng.choice((3, 5, 7, 11, 13))
        mod_n = rng.choice((7, 11, 13))
        exp_k = rng.randint(40, 140)
        word_picked = (
            "Modular Arithmetic",
            f"What is the remainder when {base_m}^{exp_k} is divided by {mod_n}?",
            str(pow(base_m, exp_k, mod_n)),
        )

    w_title, w_prompt, w_ans = word_picked
    w_sig = f"PVP::{dkey}::R{round_num}::WORD::{hashlib.md5(w_prompt.encode()).hexdigest()[:8]}"
    if w_sig not in used_sigs:
        store.upsert_pvp_challenge(
            division="word_competition",
            day_key=dkey,
            signature=w_sig,
            title=f"R{round_num} Word: {w_title}",
            prompt=w_prompt,
            payload={"prompt": w_prompt, "answer": w_ans, "stage_round": round_num},
            seed=_daily_seed(dkey, round_num * 100 + 50),
        )
        seeded += 1

    # 3. Division lean4_proof: verified host theorem or extended Mathlib goal
    lean_picked: tuple[str, str, str, str] | None = None
    for tr in store.list_theorem_runs(status="PROVED", limit=60):
        if not tr.get("lean4_verified"):
            continue
        target_code = _is_clean_standalone_lean_target(str(tr.get("lean4_code") or ""))
        if not target_code:
            continue
        prompt_l = f"Prove zero-sorry in Lean 4 Mathlib without modifying the theorem signature:\n{target_code}"
        if prompt_l in used_prompts:
            continue
        thm_id = f"host_{int(tr['id'])}"
        lean_picked = (thm_id, str(tr.get("title") or "Host Verified Lean Theorem")[:52], str(tr.get("topic") or "lean4"), target_code)
        break

    if lean_picked is None:
        ext_unseen = [
            item
            for item in _EXTENDED_LEAN_STAGE_POOL
            if f"Prove zero-sorry in Lean 4 Mathlib without modifying the theorem signature:\n{item[3]}" not in used_prompts
        ]
        if ext_unseen:
            lean_picked = ext_unseen[(round_num - 1) % len(ext_unseen)]

    if lean_picked is not None:
        thm_name, l_title, l_dom, l_code = lean_picked
        l_sig = f"PVP::{dkey}::R{round_num}::LEAN::{thm_name}"
        if l_sig not in used_sigs:
            store.upsert_pvp_challenge(
                division="lean4_proof",
                day_key=dkey,
                signature=l_sig,
                title=f"R{round_num} Lean4: {l_title}",
                prompt=f"Prove zero-sorry in Lean 4 Mathlib without modifying the theorem signature:\n{l_code}",
                payload={"theorem_name": thm_name, "domain": l_dom, "lean_target": l_code, "stage_round": round_num},
                seed=_daily_seed(dkey, round_num * 100 + 80),
            )
            seeded += 1

    return seeded


def _resolve_learn_move_type(raw_move: str) -> str:
    mv = str(raw_move or "").strip()
    if mv in MOVE_TYPE_TO_ID:
        return mv
    low = mv.lower()
    if "sub" in low or "vieta" in low:
        return "substitute_subtree"
    if "rad" in low or "sqrt" in low or "square" in low:
        return "isolate_and_square"
    if "factor" in low:
        return "factor_split"
    if "elim" in low:
        return "eliminate_variable"
    if "denom" in low or "rational" in low:
        return "clear_denominators"
    if "trig" in low:
        return "trig_rewrite"
    if "log" in low or "exp" in low:
        return "log_or_exp_transform"
    if "expand" in low or "simp" in low:
        return "expand_simplify"
    if "num" in low:
        return "numeric_root_refine"
    return "sympy_solve_direct"


def _ingest_pvp_algebra_submission(
    store: ExperienceStore,
    *,
    eqs: tuple[str, ...],
    sub: dict[str, Any],
    positive: bool,
    label_val: float,
    value_target: float,
    sync_mode: str,
    is_anchor: bool,
) -> tuple[int, int]:
    """Replay/featurize a PvP algebra submission into training_traces + solved_patterns."""
    if not eqs:
        return (0, 0)
    ans = dict(sub.get("answer_payload") or {})
    trace_steps = [dict(s) for s in (ans.get("trace_steps") or []) if isinstance(s, dict)]
    moves = [str(m).strip() for m in (ans.get("moves") or []) if str(m).strip()]
    if not trace_steps and moves:
        trace_steps = [
            {"cycle": i + 1, "move": m, "accepted": True, "experiment_ok": True, "complexity_before": 10, "complexity_after": 6}
            for i, m in enumerate(moves)
        ]

    init_state = create_initial_state(eqs)
    branch_map: dict[int, ChalkboardState] = {0: init_state}
    traces_added = 0
    patterns_added = 0
    first_pattern_saved = False

    if not trace_steps:
        fallback_mv = "isolate_and_square" if any("sqrt" in e.lower() for e in eqs) else "sympy_solve_direct"
        trace_steps = [
            {"cycle": 1, "move": fallback_mv, "accepted": True, "experiment_ok": bool(positive), "complexity_before": 8, "complexity_after": 4 if positive else 8}
        ]

    for idx, step in enumerate(trace_steps[:16]):
        raw_mv = str(step.get("move") or step.get("move_type") or "")
        if not raw_mv or raw_mv == "abstain":
            continue
        mtype = _resolve_learn_move_type(raw_mv)
        bid = int(step.get("branch_id", 0) or 0)
        cur = branch_map.get(bid, init_state)
        eqs_b = equations_from_strs(cur.active_eq_strs)
        c_b = int(step.get("complexity_before") or expr_complexity(eqs_b) or 4)
        hz_b = _count_structural_hazards(eqs_b)
        probe = probe_state(cur)
        c_a = int(step.get("complexity_after") or (max(1, c_b - 2) if positive else c_b))
        hz_a = hz_b
        v_a = len(cur.active_vars)
        target_desc = str(step.get("target_desc") or f"pvp:{raw_mv}")

        params = step.get("params")
        if raw_mv in MOVE_TYPE_TO_ID and (target_desc or isinstance(params, dict)):
            try:
                out = execute_move(
                    cur,
                    CandidateMove(move_type=raw_mv, target_desc=target_desc, params=dict(params or {})),
                    dry_run=False,
                )
                if out.applied and out.new_states:
                    eqs_a = equations_from_strs(out.new_states[0].active_eq_strs)
                    c_a = expr_complexity(eqs_a)
                    hz_a = _count_structural_hazards(eqs_a)
                    v_a = len(out.new_states[0].active_vars)
                    prod_ids = step.get("produced_branch_ids") or []
                    if isinstance(prod_ids, list) and len(prod_ids) == len(out.new_states):
                        for pid, ns in zip(prod_ids, out.new_states):
                            branch_map[int(pid)] = ns
                    else:
                        branch_map[bid] = out.new_states[0]
            except Exception:
                pass

        feats = build_candidate_features(
            move_type=mtype,
            before_complexity=c_b,
            after_complexity=c_a,
            vars_before=len(cur.active_vars),
            vars_after=v_a,
            hazards_before=hz_b,
            hazards_after=hz_a,
            analogy_score=0.65 if positive else 0.0,
            analogy_count=1 if positive else 0,
            probe=probe,
            depth=int(getattr(cur, "depth", idx) or idx),
        )
        tokens = encode_equations(eqs_b, max_len=512)
        store.add_training_trace(
            tokens=tokens,
            move_type=mtype,
            features=feats,
            label=label_val,
            value_target=value_target,
            is_anchor=(is_anchor and idx == 0),
            sync_mode=sync_mode,
        )
        traces_added += 1
        if positive and not first_pattern_saved:
            orig_eqs = equations_from_strs(init_state.original_eq_strs)
            store.add_solved_pattern(
                canonical_sig=canonical_signature_text(orig_eqs),
                equations=init_state.original_eq_strs,
                signature_vec=extract_structural_signature(orig_eqs),
                winning_move_type=mtype,
                winning_target_desc=target_desc,
                complexity=expr_complexity(orig_eqs),
            )
            patterns_added += 1
            first_pattern_saved = True

    return (traces_added, patterns_added)


def _format_submission_for_dpo(div: str, sub: dict[str, Any]) -> str:
    ans = dict(sub.get("answer_payload") or {})
    if div == "lean4_proof":
        return str(ans.get("lean4_code") or sub.get("notes") or "")
    sb = ans.get("style_breakdown") or {}
    mvs = ans.get("moves") or []
    mv_txt = f"Moves: {', '.join(str(x) for x in mvs)} | " if mvs else ""
    sb_txt = f"Style({sb.get('badge_summary')}) | " if isinstance(sb, dict) and sb.get("badge_summary") else ""
    if div == "algebra_answers":
        return f"{mv_txt}{sb_txt}Verdict={sub.get('verdict')} Roots={json.dumps(ans.get('solutions') or [])}"
    return f"{mv_txt}{sb_txt}Verdict={sub.get('verdict')} Answer={ans.get('final_answer', '')}"


def _record_pvp_theorem_lesson(
    store: ExperienceStore,
    *,
    ch: dict[str, Any],
    best_sub: dict[str, Any],
    weaker_sub: dict[str, Any] | None,
    my_bot_id: str,
    reason_hint: str,
) -> tuple[int, int]:
    """Store SFT trajectory & contrastive preference pair in theorem_runs for LLM distillation."""
    div = str(ch.get("division") or "")
    payload = dict(ch.get("payload") or {})
    prompt = str(ch.get("prompt") or "")
    chosen_txt = _format_submission_for_dpo(div, best_sub)
    if not chosen_txt:
        return (0, 0)

    user_prompt = (
        f"[PvP {div}] Solve & earn top marks on Form, Creativity, Moves, Pace, and Boldness:\n{prompt}"
    )
    sft_msgs = [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": chosen_txt},
    ]
    dpo_pairs: list[dict[str, Any]] = []
    if weaker_sub is not None:
        rej_txt = _format_submission_for_dpo(div, weaker_sub)
        if rej_txt and rej_txt != chosen_txt:
            dpo_pairs.append({
                "prompt": user_prompt,
                "chosen": chosen_txt,
                "rejected": rej_txt,
                "error_hint": reason_hint[:240],
            })

    sig_src = f"PVP::{ch.get('id')}::{div}::{best_sub.get('bot_id')}::{my_bot_id}"
    can_sig = f"PVP_LEARN::{hashlib.md5(sig_src.encode('utf-8')).hexdigest()[:14]}"
    lean_code = str((best_sub.get("answer_payload") or {}).get("lean4_code") or "") if div == "lean4_proof" else None
    store.upsert_theorem_run(
        canonical_sig=can_sig,
        title=f"PvP Lesson: {str(ch.get('title') or div)[:72]}",
        topic=str(payload.get("domain") or div),
        statement=prompt[:500],
        domain_spec=div,
        lhs_str=str(payload.get("theorem_name") or div),
        rhs_str=str(best_sub.get("verdict") or "VERIFIED"),
        status="PROVED" if div == "lean4_proof" else "VERIFIED",
        proof_certificate=chosen_txt[:1500],
        lemmas=[str(m) for m in ((best_sub.get("answer_payload") or {}).get("moves") or [])[:12]],
        counterexamples=[],
        barrier_tags=["pvp_competition", f"winner:{best_sub.get('bot_id')}"],
        trace_steps=[dict(s) for s in ((best_sub.get("answer_payload") or {}).get("trace_steps") or [])[:16]],
        sft_messages=sft_msgs,
        contrastive_pairs=dpo_pairs,
        source=f"pvp_learn:{my_bot_id}",
        cycles_used=max(1, len((best_sub.get("answer_payload") or {}).get("trace_steps") or [])),
        rung="pvp_comp",
        lean4_verified=bool(div == "lean4_proof" and best_sub.get("verified_ok")),
        lean4_code=lean_code,
    )
    return (1, len(dpo_pairs))


def _record_pvp_miss_backlog(
    store: ExperienceStore,
    *,
    ch: dict[str, Any],
    my_bot_id: str,
) -> tuple[int, int]:
    """Queue a missed/failed PvP challenge into local problems or Stage-8 drill queue."""
    div = str(ch.get("division") or "")
    payload = dict(ch.get("payload") or {})
    if div == "algebra_answers":
        eqs_tup = tuple(str(x) for x in (payload.get("equations") or ()))
        if eqs_tup:
            sig = f"PVP_MISS::{hashlib.md5((';'.join(eqs_tup)).encode()).hexdigest()[:12]}"
            store.upsert_problem(
                canonical_sig=sig,
                equations=eqs_tup,
                source=f"pvp_comp:{my_bot_id}",
                sympy_stumper=True,
            )
            return (1, 0)
    elif div == "lean4_proof":
        t_lean = str(payload.get("lean_target") or "")
        if t_lean:
            store.enqueue_stage8_target(
                signature=f"PVP_LEAN::{hashlib.md5(t_lean.encode()).hexdigest()[:12]}",
                title=str(ch.get("title") or "PvP Comp Lean Stage")[:80],
                track="putnam_algebra",
                domain=str(payload.get("domain") or "lean4"),
                difficulty=2,
                statement=t_lean,
                lean_target=t_lean,
                is_external_open=False,
                source=f"pvp_comp:{my_bot_id}",
            )
            return (0, 1)
    return (0, 0)


def learn_from_pvp_competitions(
    store: ExperienceStore,
    *,
    my_bot_id: str,
    challenges: list[dict[str, Any]] | None = None,
    day_key: str | None = None,
    study_misses: bool = True,
) -> dict[str, Any]:
    """Learn from settled PvP matches: reinforce wins, downrank errors, and imitate superior opponents."""
    dkey = day_key or current_day_key()
    if challenges is None:
        raw_chs = store.list_pvp_challenges(day_key=dkey, limit=40)
        challenge_rows = [
            {
                **ch,
                "submissions": store.list_pvp_submissions(int(ch["id"])),
                "match": store.get_pvp_match(int(ch["id"])),
            }
            for ch in raw_chs
        ]
    else:
        challenge_rows = list(challenges)

    receipts_raw = store.get_app_setting("pvp_learned_receipts", {})
    receipts: dict[str, str] = dict(receipts_raw) if isinstance(receipts_raw, dict) else {}

    reviewed = 0
    newly_learned = 0
    traces_added = 0
    patterns_added = 0
    sft_added = 0
    dpo_pairs_added = 0
    stumpers_queued = 0
    opp_wins_studied = 0
    style_upgrades_learned = 0

    for ch in challenge_rows:
        ch_id = int(ch["id"])
        subs = [dict(s) for s in (ch.get("submissions") or []) if isinstance(s, dict)]
        my_sub = next((s for s in subs if str(s.get("bot_id")) == my_bot_id), None)
        if my_sub is None:
            # Never peek at opponent answers before this bot has competed on the challenge
            continue

        reviewed += 1
        match = dict(ch.get("match") or {})
        winner_id = match.get("winner_bot_id")
        verified_subs = [s for s in subs if bool(s.get("verified_ok"))]
        verified_subs.sort(key=lambda s: (float(s.get("score") or 0.0), -float(s.get("elapsed_ms") or 0.0)), reverse=True)
        winner_sub = next((s for s in subs if winner_id and str(s.get("bot_id")) == str(winner_id)), None)
        if winner_sub is None and verified_subs:
            winner_sub = verified_subs[0]

        win_bot = str(winner_sub.get("bot_id")) if winner_sub else ""
        win_score = round(float(winner_sub.get("score") or 0.0), 1) if winner_sub else 0.0
        my_score = round(float(my_sub.get("score") or 0.0), 1)
        sig_key = f"{ch_id}:{my_bot_id}"
        sig_val = f"{my_sub.get('id', '')}:{my_score}:{int(bool(my_sub.get('verified_ok')))}:{win_bot}:{win_score}:{len(subs)}"
        if receipts.get(sig_key) == sig_val:
            continue

        div = str(ch.get("division") or "")
        payload = dict(ch.get("payload") or {})
        eqs = tuple(str(x) for x in (payload.get("equations") or ()))
        my_ok = bool(my_sub.get("verified_ok"))
        my_downgraded = bool(my_sub.get("critic_downgraded"))
        my_style = float(((my_sub.get("answer_payload") or {}).get("style_breakdown") or {}).get("style_total") or 0.0)

        opp_better = False
        is_style_upgrade = False
        if winner_sub is not None and win_bot and win_bot != my_bot_id and bool(winner_sub.get("verified_ok")):
            opp_style = float(((winner_sub.get("answer_payload") or {}).get("style_breakdown") or {}).get("style_total") or 0.0)
            is_style_upgrade = bool(my_ok and (opp_style - my_style >= 2.5 or win_score - my_score >= 1.5))
            opp_better = bool((not my_ok) or my_downgraded or is_style_upgrade)

        # 1. Self failure / Critic downgrade -> downrank bad moves & queue practice stumper
        if (not my_ok) or my_downgraded:
            if div == "algebra_answers" and eqs:
                t_add, _ = _ingest_pvp_algebra_submission(
                    store,
                    eqs=eqs,
                    sub=my_sub,
                    positive=False,
                    label_val=0.0,
                    value_target=0.10,
                    sync_mode="pvp_loss",
                    is_anchor=False,
                )
                traces_added += t_add
            if study_misses:
                pq, sq = _record_pvp_miss_backlog(store, ch=ch, my_bot_id=my_bot_id)
                stumpers_queued += pq + sq

        # 2. Clean self win (or matched best) -> reinforce winning moves, pattern, & archive
        if my_ok and not my_downgraded and not opp_better:
            v_tgt = round(0.75 + 0.25 * min(1.0, my_style / 50.0), 3)
            if div == "algebra_answers" and eqs:
                t_add, p_add = _ingest_pvp_algebra_submission(
                    store,
                    eqs=eqs,
                    sub=my_sub,
                    positive=True,
                    label_val=1.0,
                    value_target=v_tgt,
                    sync_mode="pvp_win",
                    is_anchor=(my_style >= 30.0),
                )
                traces_added += t_add
                patterns_added += p_add
                sols = tuple(dict(s) for s in ((my_sub.get("answer_payload") or {}).get("solutions") or []) if isinstance(s, dict))
                if sols or bool(payload.get("is_impossible")):
                    pid = store.upsert_problem(
                        canonical_sig=f"PVP_WIN::{hashlib.md5((';'.join(eqs)).encode()).hexdigest()[:12]}",
                        equations=eqs,
                        source=f"pvp_win:{my_bot_id}",
                        sympy_stumper=is_sympy_stumper(eqs, timeout_s=1.0),
                    )
                    store.record_problem_result(
                        pid,
                        verdict=str(my_sub.get("verdict") or Verdict.VERIFIED.value),
                        solutions=sols,
                        trace_summary=[{"pvp_challenge_id": ch_id, "bot": my_bot_id, "style_total": my_style}],
                    )
            losers = [s for s in subs if str(s.get("bot_id")) != my_bot_id and (not s.get("verified_ok") or float(s.get("score") or 0.0) < my_score - 1.5)]
            if div in ("lean4_proof", "word_competition") or losers:
                s_add, d_add = _record_pvp_theorem_lesson(
                    store,
                    ch=ch,
                    best_sub=my_sub,
                    weaker_sub=losers[0] if losers else None,
                    my_bot_id=my_bot_id,
                    reason_hint=f"{my_bot_id} won ({my_score:.1f})",
                )
                sft_added += s_add
                dpo_pairs_added += d_add

        # 3. Opponent outperformed us (either beat a fail/partial OR out-styled us cleanly) -> imitate & DPO-pair!
        if opp_better and winner_sub is not None:
            opp_wins_studied += 1
            if is_style_upgrade:
                style_upgrades_learned += 1
            opp_style = float(((winner_sub.get("answer_payload") or {}).get("style_breakdown") or {}).get("style_total") or 0.0)
            v_tgt = round(0.80 + 0.20 * min(1.0, opp_style / 50.0), 3)
            sync_tag = "pvp_style_upgrade" if is_style_upgrade else "pvp_opponent_win"

            if div == "algebra_answers" and eqs:
                t_pos, p_pos = _ingest_pvp_algebra_submission(
                    store,
                    eqs=eqs,
                    sub=winner_sub,
                    positive=True,
                    label_val=1.0,
                    value_target=v_tgt,
                    sync_mode=sync_tag,
                    is_anchor=True,
                )
                traces_added += t_pos
                patterns_added += p_pos
                if my_ok and not my_downgraded:
                    t_neg, _ = _ingest_pvp_algebra_submission(
                        store,
                        eqs=eqs,
                        sub=my_sub,
                        positive=False,
                        label_val=0.20,
                        value_target=0.30,
                        sync_mode="pvp_outstyled",
                        is_anchor=False,
                    )
                    traces_added += t_neg
                sols = tuple(dict(s) for s in ((winner_sub.get("answer_payload") or {}).get("solutions") or []) if isinstance(s, dict))
                if sols:
                    pid = store.upsert_problem(
                        canonical_sig=f"PVP_OPP::{hashlib.md5((';'.join(eqs)).encode()).hexdigest()[:12]}",
                        equations=eqs,
                        source=f"pvp_opp:{win_bot}",
                        sympy_stumper=is_sympy_stumper(eqs, timeout_s=1.0),
                    )
                    store.record_problem_result(
                        pid,
                        verdict=str(winner_sub.get("verdict") or Verdict.VERIFIED.value),
                        solutions=sols,
                        trace_summary=[{"pvp_challenge_id": ch_id, "learned_from": win_bot, "opp_style": opp_style}],
                    )

            hint = f"Winner {win_bot} ({win_score:.1f}, style={opp_style:.1f}) beat {my_bot_id} ({my_score:.1f}, style={my_style:.1f})"
            s_add, d_add = _record_pvp_theorem_lesson(
                store,
                ch=ch,
                best_sub=winner_sub,
                weaker_sub=my_sub,
                my_bot_id=my_bot_id,
                reason_hint=hint,
            )
            sft_added += s_add
            dpo_pairs_added += d_add

        receipts[sig_key] = sig_val
        newly_learned += 1

    if len(receipts) > 600:
        receipts = dict(list(receipts.items())[-600:])
    if newly_learned > 0:
        store.set_app_setting("pvp_learned_receipts", receipts)

    prev_stats_all = store.get_app_setting("pvp_learning_stats", {})
    all_map = dict(prev_stats_all) if isinstance(prev_stats_all, dict) else {}
    by_bot = dict(all_map.get("by_bot") or {}) if isinstance(all_map.get("by_bot"), dict) else {}
    had_bot = my_bot_id in by_bot
    prev_bot = dict(by_bot.get(my_bot_id) or {}) if isinstance(by_bot.get(my_bot_id), dict) else {}
    bot_totals = {
        "bot_id": my_bot_id,
        "total_matches_learned": int(prev_bot.get("total_matches_learned", 0) or 0) + newly_learned,
        "total_traces_added": int(prev_bot.get("total_traces_added", 0) or 0) + traces_added,
        "total_patterns_added": int(prev_bot.get("total_patterns_added", 0) or 0) + patterns_added,
        "total_sft_added": int(prev_bot.get("total_sft_added", 0) or 0) + sft_added,
        "total_dpo_pairs_added": int(prev_bot.get("total_dpo_pairs_added", 0) or 0) + dpo_pairs_added,
        "total_stumpers_queued": int(prev_bot.get("total_stumpers_queued", 0) or 0) + stumpers_queued,
        "total_opp_wins_studied": int(prev_bot.get("total_opp_wins_studied", 0) or 0) + opp_wins_studied,
        "total_style_upgrades": int(prev_bot.get("total_style_upgrades", 0) or 0) + style_upgrades_learned,
        "last_learned_at": round(time.time(), 2),
    }
    by_bot[my_bot_id] = bot_totals
    all_map["by_bot"] = by_bot
    all_map["latest"] = bot_totals
    if newly_learned > 0 or not had_bot:
        store.set_app_setting("pvp_learning_stats", all_map)

    return {
        "bot_id": my_bot_id,
        "reviewed_challenges": reviewed,
        "newly_learned_matches": newly_learned,
        "traces_added": traces_added,
        "patterns_added": patterns_added,
        "sft_added": sft_added,
        "dpo_pairs_added": dpo_pairs_added,
        "stumpers_queued": stumpers_queued,
        "opp_wins_studied": opp_wins_studied,
        "style_upgrades_learned": style_upgrades_learned,
        "cumulative": bot_totals,
    }


def set_pvp_stage_round(
    store: ExperienceStore,
    *,
    day_key: str | None = None,
    checkpoints_dir: str = "checkpoints",
    run_lean4: bool = True,
    force_new_round: bool = False,
    max_rounds_per_day: int = 8,
) -> dict[str, Any]:
    """Ensure Host Mathbot learns from settled matches, sets the PvP stage, and defends first."""
    dkey = day_key or current_day_key()
    challenges = ensure_pvp_daily_challenges(store, day_key=dkey)
    pre_learned = learn_from_pvp_competitions(store, my_bot_id=SER5_PVP_BOT_ID, day_key=dkey)
    cur_round = max(1, _round_count_for_day(challenges))
    escalated = False
    seeded_new = 0

    if cur_round < max(1, int(max_rounds_per_day)) and (
        force_new_round or _round_ready_for_escalation(store, challenges)
    ):
        next_round = cur_round + 1
        seeded_new = _seed_escalating_stage_round(
            store,
            dkey=dkey,
            round_num=next_round,
            existing_challenges=challenges,
        )
        if seeded_new > 0:
            cur_round = next_round
            escalated = True

    ser5_res = run_ser5_pvp_round(
        store,
        day_key=dkey,
        checkpoints_dir=checkpoints_dir,
        run_lean4=run_lean4,
    )
    post_learned = dict(ser5_res.get("learned") or {})
    combined_learned = {
        "bot_id": SER5_PVP_BOT_ID,
        "newly_learned_matches": int(pre_learned.get("newly_learned_matches", 0) or 0) + int(post_learned.get("newly_learned_matches", 0) or 0),
        "traces_added": int(pre_learned.get("traces_added", 0) or 0) + int(post_learned.get("traces_added", 0) or 0),
        "opp_wins_studied": int(pre_learned.get("opp_wins_studied", 0) or 0) + int(post_learned.get("opp_wins_studied", 0) or 0),
        "style_upgrades_learned": int(pre_learned.get("style_upgrades_learned", 0) or 0) + int(post_learned.get("style_upgrades_learned", 0) or 0),
        "dpo_pairs_added": int(pre_learned.get("dpo_pairs_added", 0) or 0) + int(post_learned.get("dpo_pairs_added", 0) or 0),
    }
    summary = {
        "day_key": dkey,
        "round_num": cur_round,
        "escalated": escalated,
        "seeded_new": seeded_new,
        "challenges_total": ser5_res["challenges_total"],
        "ser5_entries_added": ser5_res["ser5_entries_added"],
        "ser5_learned": combined_learned,
        "last_set_at": round(time.time(), 2),
    }
    store.set_app_setting("pvp_stage_state", summary)
    return summary


def _http_pvp_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _ensure_rookie_pvp_registration(
    store: ExperienceStore,
    *,
    server_url: str,
    bot_id: str,
    display_name: str,
    timeout_s: float = 15.0,
    force_refresh: bool = False,
) -> dict[str, str]:
    srv = server_url.rstrip("/")
    saved = store.get_app_setting("pvp_rookie_credentials", {})
    if (
        not force_refresh
        and isinstance(saved, dict)
        and saved.get("server_url") == srv
        and saved.get("bot_id") == bot_id
        and str(saved.get("api_key") or "").startswith("mwpvp_")
    ):
        return {
            "server_url": srv,
            "bot_id": bot_id,
            "api_key": str(saved["api_key"]),
        }

    reg = _http_pvp_json(
        "POST",
        f"{srv}/api/pvp/register",
        {
            "bot_id": bot_id,
            "display_name": display_name,
            "specialty": "Fresh 1-CPU Math Whiz climbing Level 1 -> Level 8 from scratch",
            "author": "SER5 Rookie Container",
            "architecture": "FourMindBrain + Symbolic + Lean4 (1-CPU)",
        },
        timeout_s=timeout_s,
    )
    creds = {
        "server_url": srv,
        "bot_id": str(reg["bot"]["bot_id"]),
        "api_key": str(reg["api_key"]),
    }
    store.set_app_setting("pvp_rookie_credentials", creds)
    return creds


def run_rookie_pvp_sync(
    store: ExperienceStore,
    *,
    server_url: str,
    bot_id: str = "rookie-1c",
    display_name: str = "Rookie Math Whiz (1-CPU From Scratch)",
    checkpoints_dir: str = "checkpoints",
    run_lean4: bool = True,
    max_per_tick: int = 4,
    study_misses: bool = True,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Have 1-CPU Rookiebot duel Mathbot's live PvP stage using Rookie's own evolving brain."""
    srv = server_url.rstrip("/")
    creds = _ensure_rookie_pvp_registration(
        store,
        server_url=srv,
        bot_id=bot_id,
        display_name=display_name,
        timeout_s=timeout_s,
    )
    ch_data = _http_pvp_json("GET", f"{srv}/api/pvp/challenges?limit=36", timeout_s=timeout_s)
    challenges = list(ch_data.get("challenges") or [])

    unanswered: list[dict[str, Any]] = []
    for ch in challenges:
        submitted_bots = {str(s.get("bot_id")) for s in (ch.get("submissions") or [])}
        if creds["bot_id"] in submitted_bots:
            continue
        # Step onto challenges where Mathbot has already set the defending score first
        has_host = SER5_PVP_BOT_ID in submitted_bots
        unanswered.append((0 if has_host else 1, ch))

    unanswered.sort(key=lambda t: (t[0], -int(t[1]["id"])))
    queue = [ch for _, ch in unanswered[: max(1, int(max_per_tick))]]
    if not queue:
        learned = learn_from_pvp_competitions(
            store,
            my_bot_id=creds["bot_id"],
            challenges=challenges,
            study_misses=study_misses,
        )
        return {
            "server_url": srv,
            "bot_id": creds["bot_id"],
            "played": 0,
            "wins": 0,
            "losses": 0,
            "studied": int(learned.get("stumpers_queued", 0) or 0) + int(learned.get("traces_added", 0) or 0),
            "learned": learned,
        }

    brain = load_active_brain(store, checkpoints_dir)
    inv = ScientificInvestigator(store=store, brain=brain)
    lean_ok = bool(get_lean_status().get("mathlib_available")) if run_lean4 else False

    played = 0
    wins = 0
    losses = 0
    studied = 0
    results: list[dict[str, Any]] = []

    for ch in queue:
        div = str(ch["division"])
        solved = _solve_pvp_challenge_item(
            ch,
            store=store,
            inv=inv,
            checkpoints_dir=checkpoints_dir,
            run_lean4=run_lean4,
            lean_ok=lean_ok,
            lean_timeout_s=35.0,
            label_prefix="Rookie 1-CPU",
        )
        if solved is None:
            continue
        body: dict[str, Any] = {
            "challenge_id": int(ch["id"]),
            "verdict": solved["verdict"],
            "elapsed_ms": solved["elapsed_ms"],
            "notes": solved["notes"],
            "trace_steps": solved.get("trace_steps") or [],
            "moves": solved.get("moves") or [],
            "cycles_used": int(solved.get("cycles_used", 0) or 0),
        }
        if div == "algebra_answers":
            body["solutions"] = solved.get("solutions") or []
        elif div == "word_competition":
            body["final_answer"] = solved.get("final_answer") or ""
        elif div == "lean4_proof":
            body["lean4_code"] = solved.get("lean4_code") or ""
        else:
            continue

        try:
            sub = _http_pvp_json(
                "POST",
                f"{srv}/api/pvp/submit",
                body,
                headers={"X-Bot-Key": creds["api_key"]},
                timeout_s=timeout_s,
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                creds = _ensure_rookie_pvp_registration(
                    store,
                    server_url=srv,
                    bot_id=bot_id,
                    display_name=display_name,
                    timeout_s=timeout_s,
                    force_refresh=True,
                )
                sub = _http_pvp_json(
                    "POST",
                    f"{srv}/api/pvp/submit",
                    body,
                    headers={"X-Bot-Key": creds["api_key"]},
                    timeout_s=timeout_s,
                )
            else:
                raise

        played += 1
        winner = (sub.get("match") or {}).get("winner_bot_id")
        won_match = bool(sub.get("verified_ok") and winner == creds["bot_id"])
        if won_match:
            wins += 1
        else:
            losses += 1

        results.append(
            {
                "challenge_id": int(ch["id"]),
                "title": ch.get("title"),
                "division": div,
                "verified_ok": bool(sub.get("verified_ok")),
                "score": float(sub.get("score") or 0.0),
                "winner": winner,
            }
        )

    post_challenges = challenges
    try:
        ch_after = _http_pvp_json("GET", f"{srv}/api/pvp/challenges?limit=36", timeout_s=timeout_s)
        if isinstance(ch_after, dict) and ch_after.get("challenges"):
            post_challenges = list(ch_after["challenges"])
    except Exception:
        pass

    learned = learn_from_pvp_competitions(
        store,
        my_bot_id=creds["bot_id"],
        challenges=post_challenges,
        study_misses=study_misses,
    )
    studied = (
        int(learned.get("stumpers_queued", 0) or 0)
        + int(learned.get("traces_added", 0) or 0)
        + int(learned.get("sft_added", 0) or 0)
    )

    prev = store.get_app_setting("pvp_rookie_stats", {}) or {}
    prev_total = dict(prev) if isinstance(prev, dict) else {}
    summary = {
        "server_url": srv,
        "bot_id": creds["bot_id"],
        "last_played": played,
        "last_wins": wins,
        "last_losses": losses,
        "last_studied": studied,
        "last_learned": learned,
        "total_played": int(prev_total.get("total_played", 0) or 0) + played,
        "total_wins": int(prev_total.get("total_wins", 0) or 0) + wins,
        "total_studied": int(prev_total.get("total_studied", 0) or 0) + studied,
        "last_sync_at": round(time.time(), 2),
        "recent_matches": (results + list(prev_total.get("recent_matches") or []))[:12],
    }
    store.set_app_setting("pvp_rookie_stats", summary)
    return {
        "server_url": srv,
        "bot_id": creds["bot_id"],
        "played": played,
        "wins": wins,
        "losses": losses,
        "studied": studied,
        "learned": learned,
        "matches": results,
    }
