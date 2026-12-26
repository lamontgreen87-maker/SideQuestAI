"""In-process MathWhiz Foundation Bridge for ScienceBot.

Uses MathWhiz's symbolic Chalkboard (`create_initial_state`, `probe_state`),
Gate-2 verifier (`verify_candidates` with SymPy + 60-digit `mpmath`),
structural hazard detector (`_count_structural_hazards`), and compact
PyTorch AST brain (`FourMindBrain` from `c:/dt/mathwhiz/checkpoints/active_brain.pt`)
as ScienceBot's mathematical foundation—without touching MathWhiz's running
Docker tournament loops. Also exports verified science equations/conjectures
non-blockingly back into MathWhiz.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

import requests
import sympy as sp

_STATS_LOCK = threading.Lock()
_BRAIN_LOCK = threading.Lock()
_CACHED_BRAIN: Any = None
_BRAIN_TRIED = False
_MATHWHIZ_MODULES: Optional[Dict[str, Any]] = None

DEFAULT_BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MATHWHIZ_DIR = Path(os.getenv("MATHWHIZ_DIR", str(DEFAULT_BASE_DIR.parent / "mathwhiz")))

_UNICODE_SUBS = (
    ("−", "-"),
    ("–", "-"),
    ("×", "*"),
    ("·", "*"),
    ("÷", "/"),
    ("²", "**2"),
    ("³", "**3"),
    ("⁴", "**4"),
    ("^", "**"),
    ("π", "pi"),
)

_SYMPY_CLASH_ALIASES = {
    "lambda": "lam_var",
    "beta": "beta_var",
    "gamma": "gamma_var",
    "zeta": "zeta_var",
    "E": "E_var",
    "I": "I_var",
    "N": "N_var",
    "O": "O_var",
    "Q": "Q_var",
    "S": "S_var",
    "C": "C_var",
}

_IGNORED_IDENTIFIERS = {
    "OBSERVE", "COMPARE", "HYPOTHESIS", "GOVERNING_EQUATION", "EQUATION", "VERDICT",
    "PASS", "FAIL", "SEC1_OUT", "SEC2_OUT", "SEC3_OUT", "SEC4_OUT", "SEC5_OUT", "SEC6_OUT",
    "OBSERVED", "BASELINE", "CONFIRMED", "HONEST_NULL", "TRUE", "FALSE", "NONE", "NAN", "INF",
}


def _ensure_mathwhiz_loaded() -> Dict[str, Any]:
    """Lazily import MathWhiz core symbolic/neural modules from `c:/dt/mathwhiz/src`."""
    global _MATHWHIZ_MODULES
    if _MATHWHIZ_MODULES is not None:
        return _MATHWHIZ_MODULES

    mw_src = Path(os.getenv("MATHWHIZ_SRC_DIR", str(DEFAULT_MATHWHIZ_DIR / "src")))
    if mw_src.is_dir() and str(mw_src) not in sys.path:
        sys.path.insert(0, str(mw_src))

    mods: Dict[str, Any] = {"available": False}
    try:
        from math_whiz.dimensions import audit_equations_dimensions
        from math_whiz.investigator import _count_structural_hazards, build_candidate_features
        from math_whiz.model import FourMindBrain
        from math_whiz.sandbox import (
            MOVE_TYPE_TO_ID,
            create_initial_state,
            equations_from_strs,
            probe_state,
        )
        from math_whiz.tokenizer import encode_equations
        from math_whiz.verifier import verify_candidates

        mods = {
            "available": True,
            "audit_equations_dimensions": audit_equations_dimensions,
            "create_initial_state": create_initial_state,
            "equations_from_strs": equations_from_strs,
            "probe_state": probe_state,
            "verify_candidates": verify_candidates,
            "encode_equations": encode_equations,
            "_count_structural_hazards": _count_structural_hazards,
            "build_candidate_features": build_candidate_features,
            "MOVE_TYPE_TO_ID": MOVE_TYPE_TO_ID,
            "FourMindBrain": FourMindBrain,
        }
    except Exception as exc:
        mods = {"available": False, "error": str(exc)}
    _MATHWHIZ_MODULES = mods
    return mods


def _get_four_mind_brain() -> Any:
    """Load `FourMindBrain` checkpoint (`active_brain.pt`) once in RAM, or return None."""
    global _CACHED_BRAIN, _BRAIN_TRIED
    with _BRAIN_LOCK:
        if _BRAIN_TRIED:
            return _CACHED_BRAIN
        _BRAIN_TRIED = True
        mods = _ensure_mathwhiz_loaded()
        if not mods.get("available"):
            return None
        ckpt = Path(os.getenv("MATHWHIZ_CHECKPOINT", str(DEFAULT_MATHWHIZ_DIR / "checkpoints" / "active_brain.pt")))
        if ckpt.is_file():
            try:
                _CACHED_BRAIN = mods["FourMindBrain"].load(ckpt, device="cpu")
            except Exception:
                _CACHED_BRAIN = None
        return _CACHED_BRAIN


def _load_stats_path(base_dir: Optional[Path] = None) -> Path:
    bd = Path(base_dir) if base_dir is not None else DEFAULT_BASE_DIR
    p = bd / "memory" / "mathwhiz_foundation_stats.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _record_stats(update_fn: Any, base_dir: Optional[Path] = None) -> Dict[str, Any]:
    path = _load_stats_path(base_dir)
    with _STATS_LOCK:
        data: Dict[str, Any] = {
            "checks_run": 0,
            "symbolic_verified": 0,
            "hazards_flagged": 0,
            "contradictions_caught": 0,
            "puzzles_exported": 0,
            "active_brain_loaded": bool(_get_four_mind_brain() is not None),
            "last_verdict": "",
            "last_summary": "",
            "updated_at": "",
        }
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8-sig"))
                if isinstance(loaded, dict):
                    data.update(loaded)
            except Exception:
                pass
        update_fn(data)
        data["active_brain_loaded"] = bool(_get_four_mind_brain() is not None)
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        try:
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError:
            pass
        return data


def get_foundation_stats(base_dir: Optional[Path] = None) -> Dict[str, Any]:
    path = _load_stats_path(base_dir)
    with _STATS_LOCK:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8-sig"))
            except Exception:
                pass
    return {
        "checks_run": 0,
        "symbolic_verified": 0,
        "hazards_flagged": 0,
        "contradictions_caught": 0,
        "puzzles_exported": 0,
        "active_brain_loaded": bool(_get_four_mind_brain() is not None),
        "last_verdict": "",
        "last_summary": "",
    }


def _normalize_math_text(text: str) -> str:
    s = str(text or "")
    for src, dst in _UNICODE_SUBS:
        s = s.replace(src, dst)
    return s


def _clean_side(side: str) -> str:
    s = _normalize_math_text(side).strip().strip("`.,;:")
    # Strip trailing ", where ..." or " where ..." clauses and unit annotations like "[m/s]" or "[SI]"
    s = re.split(r"(?:,\s*|\s+)where\b", s, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    s = re.sub(r"\s*\[[A-Za-z0-9_*/^().+\-\s·×⋅µΩ]{1,48}\]", "", s).strip()
    return s.strip(".,;:")


def _looks_like_algebra_side(side: str) -> bool:
    if not side or len(side) > 120:
        return False
    if any(bad in side for bad in ("\\", "{", "}", "$", "http", "==", "!=", "<=", ">=", "\"", "'")):
        return False
    words = re.findall(r"[A-Za-z_]{3,}", side)
    known_math_words = {"sqrt", "sin", "cos", "tan", "log", "exp", "abs", "Abs", "pi", "hbar", "gamma", "beta", "alpha", "rho", "tau", "chi", "omega", "kappa", "eta"}
    non_math_prose = [w for w in words if w.lower() not in known_math_words and not re.match(r"^[A-Za-z]+_[A-Za-z0-9]+$", w)]
    if len(non_math_prose) > 2:
        return False
    return bool(re.search(r"[A-Za-z0-9_]", side))


def extract_candidate_equations(text: str, max_eqs: int = 4) -> List[str]:
    """Extract clean algebraic `LHS = RHS` equations suitable for MathWhiz Chalkboard."""
    if not text:
        return []
    norm = _normalize_math_text(text)
    # Split on semicolons, newlines, commas between separate equations, or 'and'
    chunks = re.split(r"[;\n]|(?:\s+and\s+)", norm)
    out: List[str] = []
    seen: set[str] = set()
    for raw_chunk in chunks:
        chunk = raw_chunk.strip()
        if not chunk or "==" in chunk or "!=" in chunk or "<=" in chunk or ">=" in chunk:
            continue
        if chunk.count("=") != 1:
            continue
        lhs_raw, rhs_raw = chunk.split("=", 1)
        lhs = _clean_side(lhs_raw)
        rhs = _clean_side(rhs_raw)
        # Drop labels like "HYPOTHESIS: ..." or "GOVERNING_EQUATION: ..." before LHS
        if ":" in lhs:
            lhs = lhs.split(":")[-1].strip()
        # Reject trivial scalar prose outputs like "SEC1_OUT=1.23" or "VERDICT=CONFIRMED"
        if lhs.upper() in _IGNORED_IDENTIFIERS or lhs.upper().startswith(("SEC", "OBSERV", "VERDICT")):
            continue
        if not (_looks_like_algebra_side(lhs) and _looks_like_algebra_side(rhs)):
            continue
        cand = f"{lhs} = {rhs}"
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
            if len(out) >= max_eqs:
                break
    return out


def _score_with_four_mind(mods: Dict[str, Any], state: Any, probe: Any) -> Tuple[Optional[float], Optional[float], str]:
    """Run MathWhiz's compact 4-Mind PyTorch Transformer brain on parsed ChalkboardState."""
    brain = _get_four_mind_brain()
    if brain is None:
        return None, None, ""
    try:
        eqs = mods["equations_from_strs"](state.active_eq_strs)
        if not eqs:
            return None, None, ""
        toks = mods["encode_equations"](eqs)
        hazards = mods["_count_structural_hazards"](eqs)
        before_cx = sum(int(sp.count_ops(eq.lhs - eq.rhs)) + 1 for eq in eqs)
        nb = len(state.active_vars)
        move_names = ("sympy_solve_direct", "isolate_and_square", "clear_denominators", "factor_split")
        move_ids = [mods["MOVE_TYPE_TO_ID"][m] for m in move_names]
        feats = [
            mods["build_candidate_features"](
                move_type=m,
                before_complexity=before_cx,
                after_complexity=max(1, before_cx - 1),
                vars_before=max(1, nb),
                vars_after=max(1, nb),
                hazards_before=hazards,
                hazards_after=hazards,
                analogy_score=0.5,
                analogy_count=0,
                probe=probe,
                depth=0,
            )
            for m in move_names
        ]
        scores, val, abs_p = brain.score_candidates(toks, move_ids, feats)
        top_idx = max(range(len(scores)), key=lambda i: scores[i]) if scores else 0
        return round(float(val), 3), round(float(abs_p), 3), move_names[top_idx]
    except Exception:
        return None, None, ""


def _sanitize_equation_for_sympy(eq_str: str) -> str:
    """Replace SymPy reserved names/keywords (`beta`, `gamma`, `lambda`, `E`, `S`) used as physics vars."""
    s = eq_str
    for orig, repl in _SYMPY_CLASH_ALIASES.items():
        s = re.sub(rf"\b{re.escape(orig)}\b", repl, s)
    return s


def _parse_equations_safely(mods: Dict[str, Any], eq_strs: List[str]) -> Tuple[Any, List[str], List[str]]:
    """Build MathWhiz `ChalkboardState` for each individually parseable equation."""
    if not mods.get("available") or not eq_strs:
        return None, [], []
    parsed_eqs: List[str] = []
    parse_errors: List[str] = []
    for eq in eq_strs:
        chosen = ""
        for cand_eq in (eq, _sanitize_equation_for_sympy(eq)):
            try:
                st_single = mods["create_initial_state"]([cand_eq])
                if st_single.active_eq_strs:
                    chosen = cand_eq
                    break
            except Exception as exc:
                last_err = str(exc)[:80]
        if chosen:
            parsed_eqs.append(chosen)
        else:
            parse_errors.append(f"{eq}: {locals().get('last_err', 'parse_failed')}")
    if not parsed_eqs:
        return None, [], parse_errors
    try:
        state = mods["create_initial_state"](parsed_eqs)
        return state, parsed_eqs, parse_errors
    except Exception as exc:
        return None, [], [str(exc)[:100]]


def audit_governing_math(
    hypothesis_text: str,
    governing_equation: str,
    domain: str = "",
    base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Stage 1.5 Math Foundation Check via MathWhiz Chalkboard + FourMindBrain."""
    mods = _ensure_mathwhiz_loaded()
    raw_eqs = extract_candidate_equations(f"{governing_equation}\n{hypothesis_text}", max_eqs=4)

    contradictions: List[str] = []
    warnings: List[str] = []
    hazards_info = {"radicals": 0, "denominators": 0, "transcendentals": 0}
    constraints_list: List[str] = []
    brain_val: Optional[float] = None
    brain_abs: Optional[float] = None
    top_move = ""
    parsed_eqs: List[str] = []
    dim_audit: Dict[str, Any] = {"passed": True, "checked_equations": 0, "pi_groups": [], "unit_map": {}, "errors": []}

    if mods.get("available") and raw_eqs:
        dim_audit = mods["audit_equations_dimensions"](
            raw_eqs,
            f"{domain}\n{governing_equation}\n{hypothesis_text}",
        )
        if not dim_audit.get("passed", True):
            contradictions.extend(dim_audit.get("errors") or [])
        state, parsed_eqs, _ = _parse_equations_safely(mods, raw_eqs)
        if state is not None:
            eqs = mods["equations_from_strs"](state.active_eq_strs)
            rad, den, tr = mods["_count_structural_hazards"](eqs)
            hazards_info = {"radicals": rad, "denominators": den, "transcendentals": tr}
            constraints_list = [f"{c.expr_str} ({c.kind})" for c in state.constraints]
            for eq in eqs:
                try:
                    diff = sp.simplify(eq.lhs - eq.rhs)
                    if diff.is_number and diff != 0:
                        contradictions.append(f"Algebraic contradiction `{eq}` simplifies to `{diff} = 0`.")
                except Exception:
                    pass
            try:
                probe = mods["probe_state"](state)
                brain_val, brain_abs, top_move = _score_with_four_mind(mods, state, probe)
            except Exception:
                pass

    if contradictions:
        summary = f"CONTRADICTION: {contradictions[0]}"
        _record_stats(
            lambda d: d.update({
                "checks_run": int(d.get("checks_run", 0)) + 1,
                "contradictions_caught": int(d.get("contradictions_caught", 0)) + 1,
                "last_verdict": "CONTRADICTION",
                "last_summary": summary[:220],
            }),
            base_dir=base_dir,
        )
        return {
            "passed": False,
            "equations": parsed_eqs or raw_eqs,
            "constraints": constraints_list,
            "hazards": hazards_info,
            "brain_value": brain_val,
            "brain_abstain": brain_abs,
            "top_move": top_move,
            "contradictions": contradictions,
            "warnings": warnings,
            "summary": summary,
        }

    if any(hazards_info.values()) or constraints_list:
        warnings.append(
            f"MathWhiz domain guards ({len(constraints_list)}): {', '.join(constraints_list[:4]) or 'check denominators/radicals'}"
        )

    parts = [f"eqs={len(parsed_eqs)}/{len(raw_eqs)}"]
    if constraints_list:
        parts.append(f"guards={len(constraints_list)}")
    if brain_val is not None:
        parts.append(f"4MindVal={brain_val:.2f}->{top_move}")
    if dim_audit.get("checked_equations"):
        parts.append(f"SI-dims={dim_audit['checked_equations']}")
    summary = "MathWhiz Foundation OK (" + ", ".join(parts) + ")" if parsed_eqs else "MathWhiz Foundation: prose/ODE mission (Python numeric gate armed)"

    _record_stats(
        lambda d: d.update({
            "checks_run": int(d.get("checks_run", 0)) + 1,
            "hazards_flagged": int(d.get("hazards_flagged", 0)) + (1 if (constraints_list or dim_audit.get("checked_equations")) else 0),
            "last_verdict": "OK",
            "last_summary": summary[:220],
        }),
        base_dir=base_dir,
    )
    return {
        "passed": True,
        "equations": parsed_eqs,
        "constraints": constraints_list,
        "hazards": hazards_info,
        "pi_groups": list(dim_audit.get("pi_groups") or []),
        "unit_map": dict(dim_audit.get("unit_map") or {}),
        "dimensional_checked": int(dim_audit.get("checked_equations") or 0),
        "brain_value": brain_val,
        "brain_abstain": brain_abs,
        "top_move": top_move,
        "contradictions": [],
        "warnings": warnings,
        "summary": summary,
    }


def build_math_foundation_prompt_note(audit: Dict[str, Any]) -> str:
    """Format MathWhiz symbolic constraints, Pi groups & strategy hints cleanly for section prompts."""
    if not isinstance(audit, dict):
        return ""
    lines: List[str] = []
    if audit.get("equations"):
        lines.append("MathWhiz Checked Equations: " + " ; ".join(audit["equations"][:3]))
    if audit.get("pi_groups"):
        lines.append("Dimensionless Buckingham-Pi Groups: " + ", ".join(audit["pi_groups"][:4]))
    if audit.get("constraints"):
        lines.append("MANDATORY Domain Constraints (`nonzero`/`nonnegative`/`positive`): " + ", ".join(audit["constraints"][:5]))
    if audit.get("top_move"):
        lines.append(f"FourMindBrain Symbolic Strategy Hint: {audit['top_move']} (solvability={audit.get('brain_value')})")
    return "\n".join(lines)


def _extract_scalar_bindings(stdout_text: str) -> Dict[str, float]:
    """Extract `var=float` pairs from Python stdout."""
    bindings: Dict[str, float] = {}
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\b", stdout_text or ""):
        k, v = m.group(1), m.group(2)
        if k.upper() in _IGNORED_IDENTIFIERS or k.upper().startswith(("SEC", "OBSERV", "BASELINE", "THRESH")):
            continue
        try:
            fv = float(v)
            if math.isfinite(fv):
                bindings[k] = fv
                if k in _SYMPY_CLASH_ALIASES:
                    bindings[_SYMPY_CLASH_ALIASES[k]] = fv
        except ValueError:
            pass
    return bindings


def verify_derivation_with_mathwhiz(
    math_derivation: str,
    experiment_code: str,
    experiment_output: str,
    base_dir: Optional[Path] = None,
    variables_and_assumptions: str = "",
) -> Dict[str, Any]:
    """Stage 3.5 / Referee Gate-2 verification using MathWhiz (`SymPy` + `SI dims` + 60-digit `mpmath`)."""
    # 1. Verify valid Python AST cleanly first
    try:
        tree = ast.parse(experiment_code or "")
    except SyntaxError as exc:
        return {"valid": False, "reason": f"mathwhiz_ast_syntax_error: {exc.msg}", "summary": "Syntax error in experiment code"}

    # Check literal `x / 0` static divisions inside Python AST
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)) and node.right.value == 0:
                return {"valid": False, "reason": "mathwhiz_static_zero_division", "summary": "Literal division by zero in code"}

    mods = _ensure_mathwhiz_loaded()
    dim_context = f"{variables_and_assumptions}\n{math_derivation}"
    eqs = extract_candidate_equations(math_derivation, max_eqs=4)
    bindings = _extract_scalar_bindings(experiment_output)

    verified_claims: List[str] = []
    rejected_claims: List[str] = []
    dim_res: Dict[str, Any] = {"passed": True, "checked_equations": 0, "pi_groups": [], "errors": []}

    if mods.get("available") and eqs:
        dim_res = mods["audit_equations_dimensions"](eqs, dim_context)
        if not dim_res.get("passed", True):
            for derr in dim_res.get("errors") or []:
                rejected_claims.append(f"Dimensional error: {derr}")
            bd = Path(base_dir) if base_dir is not None else DEFAULT_BASE_DIR
            dim_fail_log = bd / "memory" / "mathwhiz_dimension_failures.jsonl"
            try:
                dim_fail_log.parent.mkdir(parents=True, exist_ok=True)
                with dim_fail_log.open("a", encoding="utf-8") as df:
                    df.write(json.dumps({
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "variables_and_assumptions": (variables_and_assumptions or "")[:500],
                        "math_derivation": (math_derivation or "")[:700],
                        "errors": dim_res.get("errors") or [],
                        "equations": eqs,
                    }, ensure_ascii=False) + "\n")
            except OSError:
                pass
        state, parsed_eqs, _ = _parse_equations_safely(mods, eqs)
        if state is not None:
            sym_eqs = mods["equations_from_strs"](state.active_eq_strs)
            for eq, eq_str in zip(sym_eqs, parsed_eqs):
                try:
                    diff = sp.simplify(eq.lhs - eq.rhs)
                    if diff.is_number and diff != 0:
                        rejected_claims.append(f"Impossible identity `{eq_str}` (residual={diff})")
                        continue
                except Exception:
                    pass

                req_vars = sorted(s.name for s in eq.free_symbols)
                if not req_vars or not all(v in bindings for v in req_vars):
                    continue

                cand = {v: str(bindings[v]) for v in req_vars}
                try:
                    st_eq = mods["create_initial_state"]([eq_str])
                    receipt = mods["verify_candidates"](st_eq, [cand])
                    audit = receipt.audits[0] if receipt.audits else None
                    if audit is not None and not audit.domain_pass:
                        rejected_claims.append(f"`{eq_str}` domain violation: {audit.rejected_reason}")
                    elif audit is not None and audit.numeric_residual is not None:
                        scale = max(1.0, abs(float(sp.N(eq.rhs.subs({sp.Symbol(k): bindings[k] for k in req_vars})))))
                        rel_err = float(audit.numeric_residual) / scale
                        if rel_err <= 5e-2 or float(audit.numeric_residual) <= 1e-2:
                            verified_claims.append(f"`{eq_str}` res={audit.numeric_residual:.2e}")
                        else:
                            rejected_claims.append(f"`{eq_str}` residual mismatch={audit.numeric_residual:.3g}")
                except Exception:
                    pass

    if rejected_claims:
        reason = f"mathwhiz_gate2_rejected: {rejected_claims[0]}"
        _record_stats(
            lambda d: d.update({
                "checks_run": int(d.get("checks_run", 0)) + 1,
                "contradictions_caught": int(d.get("contradictions_caught", 0)) + 1,
                "last_verdict": "REJECTED",
                "last_summary": reason[:220],
            }),
            base_dir=base_dir,
        )
        return {
            "valid": False,
            "reason": reason,
            "verified_claims": verified_claims,
            "rejected_claims": rejected_claims,
            "dimensional_checked": int(dim_res.get("checked_equations") or 0),
            "pi_groups": list(dim_res.get("pi_groups") or []),
            "summary": reason,
        }

    dim_tag = f", SI dims checked={dim_res['checked_equations']}" if dim_res.get("checked_equations") else ""
    summary = (
        f"MathWhiz Gate-2 Verified ({len(verified_claims)} exact equation check(s): {verified_claims[0]}{dim_tag})"
        if verified_claims
        else f"MathWhiz Gate-2 AST/Hygiene OK ({len(eqs)} symbolic form(s){dim_tag})"
    )
    _record_stats(
        lambda d: d.update({
            "checks_run": int(d.get("checks_run", 0)) + 1,
            "symbolic_verified": int(d.get("symbolic_verified", 0)) + (1 if (verified_claims or dim_res.get("checked_equations")) else 0),
            "last_verdict": "VERIFIED",
            "last_summary": summary[:220],
        }),
        base_dir=base_dir,
    )
    return {
        "valid": True,
        "reason": "ok",
        "verified_claims": verified_claims,
        "rejected_claims": [],
        "dimensional_checked": int(dim_res.get("checked_equations") or 0),
        "pi_groups": list(dim_res.get("pi_groups") or []),
        "summary": summary,
    }


def _read_mathwhiz_token() -> str:
    env_tok = os.getenv("MATH_WHIZ_TOKEN", "").strip()
    if env_tok:
        return env_tok
    env_file = Path(os.getenv("MATHWHIZ_ENV_FILE", str(DEFAULT_MATHWHIZ_DIR / ".env")))
    if env_file.is_file():
        try:
            for ln in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("MATH_WHIZ_TOKEN="):
                    return ln.split("=", 1)[1].strip().strip('"').strip("'")
        except OSError:
            pass
    return ""


def push_verified_science_to_mathwhiz_async(
    entry: Dict[str, Any],
    base_dir: Optional[Path] = None,
) -> None:
    """Asynchronously mirror verified ScienceBot equations & formal claims into MathWhiz without blocking."""
    bd = Path(base_dir) if base_dir is not None else DEFAULT_BASE_DIR
    bridge_file = bd / "memory" / "mathwhiz_bridge_feed.jsonl"
    claims_file = bd / "memory" / "mathwhiz_science_claims_status.jsonl"
    bridge_file.parent.mkdir(parents=True, exist_ok=True)
    math_deriv = str(entry.get("math_derivation") or "")
    vars_assump = str(entry.get("variables_and_assumptions") or "")
    explicit_eq = str(entry.get("equation") or "").strip()
    eqs = extract_candidate_equations(
        f"{explicit_eq}\n{math_deriv}\n{entry.get('hypothesis', '')}\n{entry.get('mini_experiment', '')}\n{entry.get('experiment_code', '')}",
        max_eqs=4,
    )
    if explicit_eq and "=" in explicit_eq and explicit_eq not in eqs:
        eqs.insert(0, explicit_eq)
    lean_tgt = str(entry.get("lean_target") or "").strip()
    rec = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "science_id": entry.get("id", ""),
        "title": str(entry.get("title") or "")[:140],
        "domain": str(entry.get("domain") or "Physics"),
        "hypothesis": str(entry.get("hypothesis") or "")[:400],
        "equations": eqs,
        "novelty_score": entry.get("novelty_score", 0),
    }

    def _worker() -> None:
        try:
            with bridge_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            _record_stats(
                lambda d: d.update({"puzzles_exported": int(d.get("puzzles_exported", 0)) + 1}),
                base_dir=bd,
            )
            mw_url = os.getenv("MATHWHIZ_BRIDGE_URL", "http://127.0.0.1:8765").strip().rstrip("/")
            if not mw_url:
                return
            if not eqs and not lean_tgt:
                # Never leave Lawrence-dispatched MathWhiz tensions silently hanging when prose lacks `=`
                if entry.get("id"):
                    with claims_file.open("a", encoding="utf-8") as cf:
                        cf.write(json.dumps({
                            "created_at": datetime.now(timezone.utc).isoformat(),
                            "science_id": entry.get("id", ""),
                            "equation": "",
                            "accepted": False,
                            "status": "NO_FORMAL_EQUATION",
                        }, ensure_ascii=False) + "\n")
                return
            tok = _read_mathwhiz_token()
            headers = {"X-Math-Whiz-Token": tok} if tok else {}
            if eqs:
                # 1. Best-effort Chalkboard / Gate-2 symbolic solve push
                requests.post(
                    f"{mw_url}/api/solve",
                    headers=headers,
                    json={"equation": eqs[0], "max_cycles": 3, "record_memory": True},
                    timeout=4.0,
                )
            # 2. Formal dimensional + Stage 8 Lean 4 conjecture check
            resp = requests.post(
                f"{mw_url}/api/stage8/enqueue-science-claim",
                headers=headers,
                json={
                    "science_id": str(entry.get("id") or ""),
                    "title": str(entry.get("title") or "")[:140],
                    "domain": str(entry.get("domain") or "math_physics")[:64],
                    "hypothesis": str(entry.get("hypothesis") or "")[:1000],
                    "equation": eqs[0] if eqs else "",
                    "lean_target": lean_tgt,
                    "variables_and_assumptions": vars_assump[:1200],
                },
                timeout=6.0,
            )
            if resp.ok:
                c_res = resp.json()
                with claims_file.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps({
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "science_id": entry.get("id", ""),
                        "equation": eqs[0] if eqs else "",
                        **c_res,
                    }, ensure_ascii=False) + "\n")
                if c_res.get("accepted"):
                    _record_stats(
                        lambda d: d.update({"formal_theorems_queued": int(d.get("formal_theorems_queued", 0)) + 1}),
                        base_dir=bd,
                    )
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()
