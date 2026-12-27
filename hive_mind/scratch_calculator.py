"""Numbered Graphing-Calculator & Live Step-by-Step Math Checker for Lawrence's Classroom.

Safely parses numbered scratch-paper lines with SymPy (`parse_expr`, zero Python `eval`),
tracks variable assignments across lines, verifies algebraic steps & equations, checks
progress against the active problem's verified answer, and generates real `(x, y)` curves
for any function or expression of a free variable (like `y = x^2 - 4` or `sin(x)`).
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)

# Pre-seeded CODATA / standard math constants (student can override any on a line)
_BASE_CONSTANTS: Dict[str, Any] = {
    "pi": sp.pi,
    "E": sp.E,
    "e": sp.E,
    "G": sp.Float("6.67430e-11"),
    "c": sp.Float("2.99792458e8"),
    "h": sp.Float("6.62607015e-34"),
    "hbar": sp.Float("1.054571817e-34"),
    "k_B": sp.Float("1.380649e-23"),
    "sigma_sb": sp.Float("5.670374419e-8"),
    "M_sun": sp.Float("1.98847e30"),
    "M_earth": sp.Float("5.9722e24"),
    "R_earth": sp.Float("6.371e6"),
    "AU": sp.Float("1.495978707e11"),
    "ly": sp.Float("9.4607304725808e15"),
    "pc": sp.Float("3.085677581491367e16"),
    "e_charge": sp.Float("1.602176634e-19"),
    "m_e": sp.Float("9.1093837015e-31"),
    "m_p": sp.Float("1.67262192369e-27"),
    "l_P": sp.Float("1.616255e-35"),
    "t_P": sp.Float("5.391247e-44"),
    "g_0": sp.Float("9.80665"),
    "deg": sp.pi / 180,
    "rad": sp.Integer(1),
    "sqrt": sp.sqrt,
    "cbrt": lambda z: sp.cbrt(z),
    "abs": sp.Abs,
    "Abs": sp.Abs,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "ln": sp.log,
    "log": sp.log,
    "log10": lambda z: sp.log(z, 10),
    "log2": lambda z: sp.log(z, 2),
}

_PLOT_COLORS = ("#38bdf8", "#4ade80", "#f472b6", "#fbbf24", "#c084fc", "#fb7185")


def _fmt_num(val: float) -> str:
    if not math.isfinite(val):
        return str(val)
    if val == 0.0:
        return "0"
    av = abs(val)
    if 1e-3 <= av < 1e6:
        s = f"{val:.6g}"
        return s
    return f"{val:.4e}"


def _try_float(expr: Any) -> Optional[float]:
    try:
        ev = complex(sp.N(expr, 15))
        if abs(ev.imag) < 1e-11 and math.isfinite(ev.real):
            return float(ev.real)
    except Exception:
        pass
    return None


def _clean_math_text(raw: str) -> str:
    s = (raw or "").strip()
    # Strip inline comments (`# ...` or `// ...`)
    s = re.sub(r"(?:#|//).*$", "", s).strip()
    # Strip optional manual line numbering prefixes like `1) `, `2. `, `L1: `
    s = re.sub(r"^(?:L\d+\s*:\s*|\d+\s*[)\.]\s+)", "", s).strip()
    # Replace common Unicode math symbols with SymPy-friendly ASCII
    repls = (
        ("×", "*"),
        ("·", "*"),
        ("÷", "/"),
        ("−", "-"),
        ("–", "-"),
        ("π", "pi"),
        ("√(", "sqrt("),
        ("²", "^2"),
        ("³", "^3"),
    )
    for a, b in repls:
        s = s.replace(a, b)
    # Scientific shorthand: `3x10^8` -> `3*10^8`
    s = re.sub(r"(\d(?:\.\d+)?)\s*[xX]\s*10\^", r"\1*10^", s)
    # Percentage shorthand: `15% of 200` -> `(15/100)*(200)` and `50%` -> `(50/100)`
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*([A-Za-z0-9_.()+\-*/^]+)", r"(\1/100)*(\2)", s, flags=re.I)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", s)
    # Handle bare √x -> sqrt(x)
    s = re.sub(r"√([A-Za-z0-9_.]+)", r"sqrt(\1)", s)
    return s.strip()


def _record_line_value(
    user_env: Dict[str, sp.Expr],
    idx: int,
    expr_val: Any,
    num_val: Optional[float],
) -> None:
    stored = sp.Float(num_val) if num_val is not None else expr_val
    user_env[f"L{idx}"] = stored
    user_env[f"line{idx}"] = stored
    if num_val is not None:
        user_env["ans"] = sp.Float(num_val)
        user_env["ANS"] = sp.Float(num_val)


def _inline_badge(status: str, val_str: str, fallback: str = "") -> str:
    if status == "match":
        return f"= {val_str} 🎯"
    if status == "hint":
        return f"= {val_str} 💡"
    if status == "warn":
        return fallback or f"⚠️ {val_str}"
    if status == "graph":
        return "📈 graph"
    if status == "error":
        return "⚠️ check"
    if status == "note":
        return ""
    return f"= {val_str}" if val_str else fallback


def _parse_safe(expr_str: str, env: Mapping[str, Any]) -> sp.Expr:
    local_d = dict(_BASE_CONSTANTS)
    local_d.update(env)
    return parse_expr(expr_str, local_dict=local_d, transformations=_TRANSFORMS, evaluate=True)


def _sample_curve(
    expr: sp.Expr,
    var: sp.Symbol,
    *,
    line_num: int,
    label: str,
    x_min: float = -10.0,
    x_max: float = 10.0,
    n_pts: int = 120,
    color_idx: int = 0,
) -> Optional[Dict[str, Any]]:
    try:
        fn = sp.lambdify(var, expr, modules=["math"])
    except Exception:
        return None
    if x_max <= x_min:
        x_min, x_max = -10.0, 10.0

    # If the expression has log/sqrt/negative-power singularities on (-10, 0], shift to positive domain if needed
    def _eval_range(lo: float, hi: float) -> List[List[float]]:
        pts: List[List[float]] = []
        step = (hi - lo) / max(1, n_pts - 1)
        for i in range(n_pts):
            xv = lo + i * step
            try:
                yv = fn(xv)
                if isinstance(yv, complex):
                    if abs(yv.imag) > 1e-9:
                        continue
                    yv = yv.real
                yv_f = float(yv)
                if math.isfinite(yv_f) and abs(yv_f) < 1e12:
                    pts.append([round(xv, 5), round(yv_f, 6)])
            except Exception:
                continue
        return pts

    points = _eval_range(x_min, x_max)
    if x_min < -0.25 and x_max > 0:
        if len(points) < 6 or (points and points[0][0] >= -1e-6):
            # Expression is undefined on the negative axis (e.g. sqrt(x), log(x)): resample cleanly on [0, x_max]
            x_min = 0.0
            points = _eval_range(0.0, x_max)
            if len(points) < 6:
                x_min = 0.05
                points = _eval_range(0.05, x_max)
    if len(points) < 3:
        return None

    ys = [p[1] for p in points]
    y_lo, y_hi = min(ys), max(ys)
    if abs(y_hi - y_lo) < 1e-9:
        y_lo -= 1.0
        y_hi += 1.0
    else:
        pad = 0.1 * (y_hi - y_lo)
        y_lo -= pad
        y_hi += pad

    # Detect approximate x-intercepts (sign changes)
    zeros: List[float] = []
    for i in range(len(points) - 1):
        x1, y1 = points[i]
        x2, y2 = points[i + 1]
        if y1 == 0.0:
            zeros.append(round(x1, 4))
        elif (y1 < 0 < y2) or (y2 < 0 < y1):
            if abs(y2 - y1) > 1e-12:
                xz = x1 - y1 * (x2 - x1) / (y2 - y1)
                zeros.append(round(xz, 4))

    return {
        "line_num": line_num,
        "label": label[:48],
        "var": str(var),
        "color": _PLOT_COLORS[color_idx % len(_PLOT_COLORS)],
        "x_min": round(x_min, 4),
        "x_max": round(x_max, 4),
        "y_min": round(y_lo, 5),
        "y_max": round(y_hi, 5),
        "points": points,
        "zeros": zeros[:6],
    }


def _target_comparison_note(
    val: float,
    target_val: Optional[float],
    target_units: str = "",
    tol_rel: float = 0.03,
) -> Tuple[Optional[str], Optional[str]]:
    """Compare a numeric scratch result to the active problem's verified target answer."""
    if target_val is None or not math.isfinite(val) or not math.isfinite(target_val):
        return None, None
    denom = max(1e-30, abs(target_val))
    rel = abs(val - target_val) / denom
    u_tag = f" {target_units}" if target_units and target_units != "1" else ""
    if rel <= tol_rel:
        return "match", f"Matches problem target ({_fmt_num(target_val)}{u_tag}) within {rel * 100:.2f}%!"
    if abs(val + target_val) / denom <= tol_rel:
        return "warn", "Right magnitude, opposite sign! Check your negative sign."
    if abs(val) > 0 and abs(target_val) > 0:
        ratio = abs(val / target_val)
        for factor, hint in (
            (1000.0, "Off by 1000× (check km vs m, or g vs kg!)"),
            (0.001, "Off by 1/1000× (check m vs km, or kg vs g!)"),
            (1e6, "Off by 10^6× (check Mpc/MJ/micro unit scaling!)"),
            (1e-6, "Off by 10^-6× (check unit prefix scaling!)"),
            (2.0, "Off by a factor of 2 (check factor of 2 or 1/2 in formula!)"),
            (0.5, "Off by a factor of 1/2 (check factor of 2 in formula!)"),
            (math.pi, "Off by a factor of π!"),
            (1.0 / math.pi, "Off by a factor of 1/π!"),
            (2.0 * math.pi, "Off by 2π (check h vs ħ or rad vs cycles)!"),
        ):
            if abs(ratio - factor) / factor <= 0.04:
                return "hint", hint
    return None, None


def _build_var_aliases(symbol: str, taken_shorts: set[str]) -> Tuple[str, set[str]]:
    """Derive a clean short alias (e.g. `m_mass` -> `m`, `v_spd` -> `v`) without colliding."""
    aliases = {symbol}
    short = ""
    if "_" in symbol:
        head = symbol.split("_", 1)[0]
        if (
            head
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", head)
            and head not in _BASE_CONSTANTS
            and head not in taken_shorts
        ):
            short = head
            aliases.add(head)
            taken_shorts.add(head)
        no_us = symbol.replace("_", "")
        if no_us not in _BASE_CONSTANTS:
            aliases.add(no_us)
    else:
        short = symbol
    return short, aliases


def _select_problem_equation(
    equations: Optional[Sequence[Mapping[str, Any]]],
    problem_prompt: str = "",
    expected_units: str = "",
) -> Optional[Dict[str, Any]]:
    """Pick the active lesson equation that matches the problem prompt & extract its input variable slots."""
    if not equations:
        return None
    prompt_low = (problem_prompt or "").lower()
    best_eq = None
    best_score = -1
    for eq in equations:
        if not isinstance(eq, Mapping):
            continue
        lhs = str(eq.get("lhs") or "").strip()
        rhs = str(eq.get("rhs") or "").strip()
        if not lhs or not rhs:
            continue
        vars_map = eq.get("vars") if isinstance(eq.get("vars"), Mapping) else {}
        score = 0
        if lhs and re.search(rf"\b{re.escape(lhs)}\b", problem_prompt or ""):
            score += 12
        elif lhs and lhs.lower() in prompt_low:
            score += 6
        if expected_units and vars_map.get(lhs) and str(vars_map.get(lhs)).strip() == expected_units.strip():
            score += 4
        for vname in vars_map:
            if vname != lhs and re.search(rf"\b{re.escape(str(vname))}\b", problem_prompt or ""):
                score += 3
        if score > best_score:
            best_score = score
            best_eq = eq

    if best_eq is None:
        return None

    lhs = str(best_eq.get("lhs") or "").strip()
    rhs = str(best_eq.get("rhs") or "").strip()
    vars_map = best_eq.get("vars") if isinstance(best_eq.get("vars"), Mapping) else {}
    # Find ordered input variables in RHS (excluding known physical/math constants & function names)
    rhs_tokens = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", rhs)
    seen_order: List[str] = []
    for tok in rhs_tokens:
        if tok == lhs or tok in _BASE_CONSTANTS or tok in seen_order:
            continue
        seen_order.append(tok)
    # Also include any non-lhs var listed in vars_map that wasn't caught
    for vname in vars_map:
        vs = str(vname).strip()
        if vs and vs != lhs and vs not in _BASE_CONSTANTS and vs not in seen_order:
            seen_order.append(vs)

    if not seen_order:
        return None

    taken_shorts: set[str] = set(seen_order) | {lhs}
    slots: List[Dict[str, Any]] = []
    for sym in seen_order:
        short, aliases = _build_var_aliases(sym, taken_shorts)
        slots.append({
            "symbol": sym,
            "short": short or sym,
            "aliases": aliases,
            "units": str(vars_map.get(sym) or "").strip(),
            "status": "pending",
            "value": None,
            "value_str": "",
            "line_num": None,
        })

    rhs_display = rhs.replace("**", "^")
    return {
        "lhs": lhs,
        "lhs_units": str(vars_map.get(lhs) or expected_units or "").strip(),
        "rhs": rhs,
        "rhs_display": rhs_display,
        "formula_display": f"{lhs} = {rhs_display}",
        "slots": slots,
    }


def evaluate_scratch_paper(
    raw_lines: Sequence[str] | str,
    *,
    target_answer: Optional[float] = None,
    target_units: str = "",
    tolerance_rel: float = 0.03,
    x_min: float = -10.0,
    x_max: float = 10.0,
    problem_hint: str = "",
    scratch_steps: Optional[Sequence[Mapping[str, Any]]] = None,
    problem_equations: Optional[Sequence[Mapping[str, Any]]] = None,
    problem_prompt: str = "",
) -> Dict[str, Any]:
    """Evaluate numbered scratch-paper lines like a live guided SymPy co-calculator & graphing tutor."""
    if isinstance(raw_lines, str):
        lines_in = raw_lines.splitlines()
    else:
        lines_in = [str(x) for x in raw_lines]

    active_eq = _select_problem_equation(problem_equations, problem_prompt, target_units)
    guide_slots: List[Dict[str, Any]] = active_eq["slots"] if active_eq else []

    user_env: Dict[str, sp.Expr] = {}
    user_vars_display: Dict[str, str] = {}
    results: List[Dict[str, Any]] = []
    plots: List[Dict[str, Any]] = []
    last_numeric: Optional[float] = None
    first_issue: Optional[Dict[str, Any]] = None
    latest_good: Optional[Dict[str, Any]] = None
    last_hint_ratio_expr: Optional[str] = None
    last_seen_slot: Optional[Dict[str, Any]] = None

    def _bind_guide_slot(slot: Dict[str, Any], num_v: float, val_s: str, ln_idx: int) -> None:
        nonlocal last_seen_slot
        slot["status"] = "filled"
        slot["value"] = num_v
        slot["value_str"] = val_s
        slot["line_num"] = ln_idx
        user_env[slot["symbol"]] = sp.Float(num_v)
        if slot["short"]:
            user_env[slot["short"]] = sp.Float(num_v)
        for al in slot["aliases"]:
            user_env[al] = sp.Float(num_v)
        u_sfx = f" {slot['units']}" if slot["units"] and slot["units"] != "1" else ""
        user_vars_display[slot["symbol"]] = f"{val_s}{u_sfx}"
        last_seen_slot = slot

    def _next_open_slot() -> Optional[Dict[str, Any]]:
        return next((s for s in guide_slots if s["status"] != "filled"), None)

    def _match_slot_by_name(name: str) -> Optional[Dict[str, Any]]:
        for s in guide_slots:
            if name == s["symbol"] or name in s["aliases"]:
                return s
        return None

    for idx, raw in enumerate(lines_in, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        cleaned = _clean_math_text(stripped)
        if not cleaned:
            results.append({
                "line_num": idx,
                "raw": stripped,
                "status": "note",
                "result_str": "",
                "inline_result": "",
                "note": "Comment / note line",
            })
            continue

        # Leading-operator continuation (`+ 5`, `* 2`, `/ 1000`, `^ 2`, or `- 5` with space) -> chain from `ans`!
        chained_from_ans = False
        if last_numeric is not None and re.match(r"^(?:[+*/^]|-\s+)\s*\S", cleaned):
            cleaned = f"ans {cleaned}"
            chained_from_ans = True

        # Trailing `=` auto-complete (`5 + 5 =` or `r_s = 2*G*M/c^2 =`): strip trailing `=` and mark autocomplete
        trailing_eq = False
        if cleaned.endswith("=") and not cleaned.endswith(("==", "<=", ">=", "!=")):
            cleaned = cleaned[:-1].strip()
            trailing_eq = True
            if not cleaned:
                continue

        # 1. Function definition: `f(x) = expr` or `y(t) = expr`
        m_fn = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*=\s*(.+)$", cleaned)
        if m_fn:
            fname, vname, rhs_s = m_fn.group(1), m_fn.group(2), m_fn.group(3)
            var_sym = sp.Symbol(vname, real=True)
            try:
                env_fn = dict(user_env)
                env_fn[vname] = var_sym
                expr = _parse_safe(rhs_s, env_fn)
                expr_s = sp.simplify(expr)
                _record_line_value(user_env, idx, expr_s, None)
                curve = _sample_curve(
                    expr_s, var_sym, line_num=idx, label=f"{fname}({vname}) = {rhs_s}",
                    x_min=x_min, x_max=x_max, color_idx=len(plots),
                )
                note = f"Function {fname}({vname}) defined"
                if curve:
                    plots.append(curve)
                    z_txt = f" · zeros at {', '.join(str(z) for z in curve['zeros'][:3])}" if curve["zeros"] else ""
                    note = f"Plotted {fname}({vname}) on [{curve['x_min']}, {curve['x_max']}]{z_txt}"
                item = {
                    "line_num": idx,
                    "raw": stripped,
                    "status": "graph" if curve else "ok",
                    "result_str": f"{fname}({vname}) = {expr_s}",
                    "inline_result": "📈 graph" if curve else f"{fname}({vname})",
                    "latex": sp.latex(sp.Eq(sp.Function(fname)(var_sym), expr_s)),
                    "note": note,
                }
                results.append(item)
                latest_good = item
                continue
            except Exception as exc:
                err_item = {
                    "line_num": idx,
                    "raw": stripped,
                    "status": "error",
                    "result_str": "",
                    "inline_result": "⚠️ check",
                    "note": f"Could not parse function: {str(exc)[:80]}",
                }
                results.append(err_item)
                if first_issue is None:
                    first_issue = err_item
                continue

        # 2. Assignment or Equation (`LHS = RHS`, excluding `==`, `<=`, `>=`, `!=`)
        eq_parts = re.split(r"(?<![<>!=])=(?!=)", cleaned)
        if len(eq_parts) == 2:
            lhs_s, rhs_s = eq_parts[0].strip(), eq_parts[1].strip()
            # Case 2a: `y = expr(x)` graphing shortcut!
            if lhs_s in ("y", "Y") and ("x" in rhs_s or "t" in rhs_s):
                vname = "x" if "x" in rhs_s else "t"
                var_sym = sp.Symbol(vname, real=True)
                try:
                    env_g = dict(user_env)
                    env_g[vname] = var_sym
                    expr = _parse_safe(rhs_s, env_g)
                    _record_line_value(user_env, idx, expr, None)
                    curve = _sample_curve(
                        expr, var_sym, line_num=idx, label=f"y = {rhs_s}",
                        x_min=x_min, x_max=x_max, color_idx=len(plots),
                    )
                    z_txt = f" · zeros: {', '.join(str(z) for z in curve['zeros'][:3])}" if (curve and curve["zeros"]) else ""
                    if curve:
                        plots.append(curve)
                    item = {
                        "line_num": idx,
                        "raw": stripped,
                        "status": "graph" if curve else "ok",
                        "result_str": f"y = {sp.simplify(expr)}",
                        "inline_result": "📈 graph" if curve else f"= {sp.simplify(expr)}",
                        "latex": sp.latex(sp.Eq(sp.Symbol("y"), expr)),
                        "note": (f"Graphed y = {rhs_s}{z_txt}" if curve else f"Parsed y = {expr}"),
                    }
                    results.append(item)
                    latest_good = item
                    continue
                except Exception as exc:
                    err_item = {"line_num": idx, "raw": stripped, "status": "error", "result_str": "", "inline_result": "⚠️ check", "note": f"Graph parse error: {str(exc)[:80]}"}
                    results.append(err_item)
                    if first_issue is None:
                        first_issue = err_item
                    continue

            # Case 2b: Variable assignment (`name = expr`) where LHS is a clean variable name
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", lhs_s):
                try:
                    rhs_expr = _parse_safe(rhs_s, user_env)
                    num_val = _try_float(rhs_expr)
                    user_env[lhs_s] = sp.Float(num_val) if num_val is not None else rhs_expr
                    _record_line_value(user_env, idx, rhs_expr, num_val)
                    if num_val is not None:
                        last_numeric = num_val
                        val_str = _fmt_num(num_val)
                        user_vars_display[lhs_s] = val_str
                        matched_slot = _match_slot_by_name(lhs_s)
                        if matched_slot is not None:
                            _bind_guide_slot(matched_slot, num_val, val_str, idx)
                        t_kind, t_note = _target_comparison_note(num_val, target_answer, target_units, tolerance_rel)
                        status = t_kind if t_kind in ("match", "warn", "hint") else "ok"
                        if status == "hint" and target_answer is not None and abs(num_val) > 0:
                            ratio = target_answer / num_val
                            if abs(ratio - 1000.0) < 40:
                                last_hint_ratio_expr = f"{lhs_s} * 1000"
                            elif abs(ratio - 0.001) < 4e-5:
                                last_hint_ratio_expr = f"{lhs_s} / 1000"
                            elif abs(ratio - 2.0) < 0.08:
                                last_hint_ratio_expr = f"{lhs_s} * 2"
                            elif abs(ratio - 0.5) < 0.02:
                                last_hint_ratio_expr = f"{lhs_s} / 2"
                        if matched_slot is not None and status == "ok":
                            u_sfx = f" {matched_slot['units']}" if matched_slot["units"] and matched_slot["units"] != "1" else ""
                            note = f"Seen as {matched_slot['symbol']} = {val_str}{u_sfx}"
                            inline_r = f"→ {matched_slot['symbol']} = {val_str}"
                        else:
                            note = t_note or f"Calculated {lhs_s} = {val_str}"
                            inline_r = _inline_badge(status, val_str)
                        item = {
                            "line_num": idx,
                            "raw": stripped,
                            "status": status,
                            "result_str": f"{lhs_s} = {val_str}",
                            "inline_result": inline_r,
                            "seen_as": matched_slot["symbol"] if matched_slot else "",
                            "numeric_value": num_val,
                            "autocomplete": val_str if trailing_eq else "",
                            "latex": f"{lhs_s} = {val_str}",
                            "note": note,
                        }
                        results.append(item)
                        if status == "warn" and first_issue is None:
                            first_issue = item
                        else:
                            latest_good = item
                    else:
                        simp = sp.simplify(rhs_expr)
                        user_vars_display[lhs_s] = str(simp)
                        free = sorted(simp.free_symbols, key=lambda s: s.name)
                        curve = None
                        if len(free) == 1:
                            curve = _sample_curve(
                                simp, free[0], line_num=idx, label=f"{lhs_s}({free[0]}) = {rhs_s}",
                                x_min=x_min, x_max=x_max, color_idx=len(plots),
                            )
                            if curve:
                                plots.append(curve)
                        item = {
                            "line_num": idx,
                            "raw": stripped,
                            "status": "graph" if curve else "ok",
                            "result_str": f"{lhs_s} = {simp}",
                            "inline_result": "📈 graph" if curve else f"= {str(simp)[:22]}",
                            "latex": sp.latex(sp.Eq(sp.Symbol(lhs_s), simp)),
                            "note": f"Symbolic formula stored & graphed vs `{free[0]}`" if curve else f"Stored symbolic expression for `{lhs_s}`",
                        }
                        results.append(item)
                        latest_good = item
                    continue
                except Exception as exc:
                    err_item = {"line_num": idx, "raw": stripped, "status": "error", "result_str": "", "inline_result": "⚠️ check", "note": f"Could not evaluate `{lhs_s}`: {str(exc)[:80]}"}
                    results.append(err_item)
                    if first_issue is None:
                        first_issue = err_item
                    continue

            # Case 2c: Equation / algebraic step check (`LHS = RHS`!)
            try:
                lhs_e = _parse_safe(lhs_s, user_env)
                rhs_e = _parse_safe(rhs_s, user_env)
                diff = sp.simplify(lhs_e - rhs_e)
                diff_num = _try_float(diff)
                l_num, r_num = _try_float(lhs_e), _try_float(rhs_e)

                if diff == 0 or (diff_num is not None and abs(diff_num) <= 1e-9 * max(1.0, abs(l_num or 0.0), abs(r_num or 0.0))):
                    if r_num is not None:
                        last_numeric = r_num
                        _record_line_value(user_env, idx, rhs_e, r_num)
                    item = {
                        "line_num": idx,
                        "raw": stripped,
                        "status": "ok",
                        "result_str": f"{_fmt_num(l_num)} = {_fmt_num(r_num)}" if (l_num is not None and r_num is not None) else "LHS = RHS ✓",
                        "inline_result": f"✓ {_fmt_num(r_num)}" if r_num is not None else "✓ equal",
                        "numeric_value": r_num,
                        "latex": sp.latex(sp.Eq(lhs_e, rhs_e)),
                        "note": "Verified! Both sides are mathematically equal.",
                    }
                    results.append(item)
                    latest_good = item
                    continue

                # Both numeric but unequal -> concrete arithmetic slip!
                if l_num is not None and r_num is not None:
                    item = {
                        "line_num": idx,
                        "raw": stripped,
                        "status": "warn",
                        "result_str": f"{_fmt_num(l_num)} ≠ {_fmt_num(r_num)}",
                        "inline_result": f"⚠️ is {_fmt_num(l_num)}",
                        "note": f"Math slip: left side is {_fmt_num(l_num)}, right side is {_fmt_num(r_num)} (diff {_fmt_num(l_num - r_num)})",
                    }
                    results.append(item)
                    if first_issue is None:
                        first_issue = item
                    continue

                # Single unknown -> solve equation!
                free = sorted(diff.free_symbols, key=lambda s: s.name)
                if len(free) == 1:
                    sols = sp.solve(diff, free[0])
                    real_sols = [s for s in sols if _try_float(s) is not None]
                    if real_sols:
                        sol_strs = [_fmt_num(_try_float(s)) for s in real_sols[:4]]
                        last_numeric = _try_float(real_sols[0])
                        _record_line_value(user_env, idx, real_sols[0], last_numeric)
                        user_env[str(free[0])] = sp.Float(last_numeric)
                        user_vars_display[str(free[0])] = sol_strs[0]
                        item = {
                            "line_num": idx,
                            "raw": stripped,
                            "status": "ok",
                            "result_str": f"{free[0]} = {', '.join(sol_strs)}",
                            "inline_result": f"⇒ {free[0]} = {sol_strs[0]}",
                            "numeric_value": last_numeric,
                            "note": f"Equation solved: {free[0]} = {', '.join(sol_strs)}",
                        }
                        results.append(item)
                        latest_good = item
                        continue

                # Multi-symbol inequality -> algebra slip!
                item = {
                    "line_num": idx,
                    "raw": stripped,
                    "status": "warn",
                    "result_str": f"diff = {diff}",
                    "inline_result": "⚠️ not equal",
                    "note": f"Not an identity! LHS − RHS = {diff}",
                }
                results.append(item)
                if first_issue is None:
                    first_issue = item
                continue
            except Exception as exc:
                err_item = {"line_num": idx, "raw": stripped, "status": "error", "result_str": "", "inline_result": "⚠️ check", "note": f"Check syntax: {str(exc)[:80]}"}
                results.append(err_item)
                if first_issue is None:
                    first_issue = err_item
                continue

        # 3. Bare expression (evaluate numerically or graph if 1 free variable!)
        try:
            expr = _parse_safe(cleaned, user_env)
            num_val = _try_float(expr)
            if num_val is not None:
                last_numeric = num_val
                _record_line_value(user_env, idx, expr, num_val)
                val_str = _fmt_num(num_val)
                t_kind, t_note = _target_comparison_note(num_val, target_answer, target_units, tolerance_rel)
                status = t_kind if t_kind in ("match", "warn", "hint") else "ok"
                # If the problem still has an open input variable, SEE this bare line as that next variable!
                seen_slot = None
                if status != "match" and not chained_from_ans:
                    open_slot = _next_open_slot()
                    if open_slot is not None:
                        _bind_guide_slot(open_slot, num_val, val_str, idx)
                        seen_slot = open_slot
                        # Don't falsely warn on an intermediate variable just because its value happens to be 1/2 or 1/1000 of the target
                        if status in ("hint", "warn"):
                            status = "ok"
                            t_note = None
                if status == "hint" and target_answer is not None and abs(num_val) > 0:
                    ratio = target_answer / num_val
                    if abs(ratio - 1000.0) < 40:
                        last_hint_ratio_expr = f"L{idx} * 1000"
                    elif abs(ratio - 0.001) < 4e-5:
                        last_hint_ratio_expr = f"L{idx} / 1000"
                    elif abs(ratio - 2.0) < 0.08:
                        last_hint_ratio_expr = f"L{idx} * 2"
                    elif abs(ratio - 0.5) < 0.02:
                        last_hint_ratio_expr = f"L{idx} / 2"
                if seen_slot is not None:
                    u_sfx = f" {seen_slot['units']}" if seen_slot["units"] and seen_slot["units"] != "1" else ""
                    base_note = f"Saw Line {idx} as {seen_slot['symbol']} = {val_str}{u_sfx}"
                    res_str = f"{seen_slot['symbol']} = {val_str}{u_sfx}"
                    inline_r = f"→ {seen_slot['symbol']} = {val_str}"
                else:
                    base_note = f"Chained {cleaned} = {val_str}" if chained_from_ans else (f"Completed: {cleaned} = {val_str}" if trailing_eq else f"Evaluates to {val_str}")
                    res_str = f"= {val_str}"
                    inline_r = _inline_badge(status, val_str)
                item = {
                    "line_num": idx,
                    "raw": stripped,
                    "status": status,
                    "result_str": res_str,
                    "inline_result": inline_r,
                    "seen_as": seen_slot["symbol"] if seen_slot else "",
                    "numeric_value": num_val,
                    "autocomplete": val_str if trailing_eq else "",
                    "latex": val_str,
                    "note": t_note or base_note,
                }
                results.append(item)
                if status == "warn" and first_issue is None:
                    first_issue = item
                else:
                    latest_good = item
            else:
                simp = sp.simplify(expr)
                _record_line_value(user_env, idx, simp, None)
                free = sorted(simp.free_symbols, key=lambda s: s.name)
                curve = None
                if len(free) == 1:
                    curve = _sample_curve(
                        simp, free[0], line_num=idx, label=f"{cleaned}",
                        x_min=x_min, x_max=x_max, color_idx=len(plots),
                    )
                    if curve:
                        plots.append(curve)
                item = {
                    "line_num": idx,
                    "raw": stripped,
                    "status": "graph" if curve else "ok",
                    "result_str": str(simp),
                    "inline_result": "📈 graph" if curve else f"= {str(simp)[:22]}",
                    "latex": sp.latex(simp),
                    "note": f"Graphed vs `{free[0]}`" if curve else f"Simplified: {simp}",
                }
                results.append(item)
                latest_good = item
        except Exception:
            # Treat non-parseable English text lines gracefully as notes instead of harsh errors
            if re.search(r"[A-Za-z]{3,}\s+[A-Za-z]{3,}", stripped) and not re.search(r"[=+\-*/^]", stripped):
                results.append({
                    "line_num": idx,
                    "raw": stripped,
                    "status": "note",
                    "result_str": "",
                    "inline_result": "",
                    "note": "Text note",
                })
            else:
                err_item = {
                    "line_num": idx,
                    "raw": stripped,
                    "status": "error",
                    "result_str": "",
                    "inline_result": "⚠️ check",
                    "note": "Syntax check needed (use `*` or `^` for powers, e.g. `2*G*M/c^2`)",
                }
                results.append(err_item)
                if first_issue is None:
                    first_issue = err_item

    # Build the Problem-Aware Variable Guide (`problem_guide`)!
    matched_item = next((r for r in reversed(results) if r.get("status") == "match"), None)
    problem_guide: Optional[Dict[str, Any]] = None
    if active_eq and guide_slots:
        next_open = _next_open_slot()
        if next_open is not None:
            next_open["status"] = "next"
        all_filled = next_open is None
        computed_val: Optional[float] = None
        computed_str = ""
        if all_filled:
            try:
                f_expr = _parse_safe(active_eq["rhs"].replace("**", "^"), user_env)
                computed_val = _try_float(f_expr)
                if computed_val is not None:
                    computed_str = _fmt_num(computed_val)
            except Exception:
                pass
        lhs_sym = active_eq["lhs"]
        lhs_u = f" {active_eq['lhs_units']}" if active_eq["lhs_units"] and active_eq["lhs_units"] != "1" else ""
        ready_expr = f"{lhs_sym} = {active_eq['rhs_display']}"
        next_line_num = (results[-1]["line_num"] + 1) if results else 1

        if matched_item is not None:
            guide_line = f"🎯 Solved! {lhs_sym} = {matched_item.get('result_str', '').lstrip('= ')} matches the verified answer!"
        elif all_filled:
            filled_bits = ", ".join(f"{s['symbol']}={s['value_str']}" for s in guide_slots)
            comp_txt = f" = {computed_str}{lhs_u}" if computed_str else ""
            guide_line = f"🧮 Got {filled_bits}! Next: plug into {ready_expr}{comp_txt} (or click ⚡ Compute {lhs_sym})"
        elif last_seen_slot is not None and next_open is not None:
            su = f" {last_seen_slot['units']}" if last_seen_slot["units"] and last_seen_slot["units"] != "1" else ""
            nu = f" ({next_open['units']})" if next_open["units"] and next_open["units"] != "1" else ""
            guide_line = f"✓ Saw Line {last_seen_slot['line_num']} as {last_seen_slot['symbol']} = {last_seen_slot['value_str']}{su} · 👉 Next: type {next_open['symbol']}{nu} on Line {next_line_num}"
        elif next_open is not None:
            nu = f" ({next_open['units']})" if next_open["units"] and next_open["units"] != "1" else ""
            guide_line = f"👉 Step 1 ({active_eq['formula_display']}): Type {next_open['symbol']}{nu} on Line 1 — I'll see it as {next_open['symbol']}!"
        else:
            guide_line = f"Formula: {active_eq['formula_display']}"

        problem_guide = {
            "has_formula": True,
            "lhs": lhs_sym,
            "lhs_units": active_eq["lhs_units"],
            "rhs": active_eq["rhs"],
            "rhs_display": active_eq["rhs_display"],
            "formula_display": active_eq["formula_display"],
            "slots": [
                {
                    "symbol": s["symbol"],
                    "short": s["short"],
                    "units": s["units"],
                    "status": s["status"],
                    "value": s["value"],
                    "value_str": s["value_str"],
                    "line_num": s["line_num"],
                }
                for s in guide_slots
            ],
            "next_var": (
                {"symbol": next_open["symbol"], "short": next_open["short"], "units": next_open["units"]}
                if next_open is not None
                else None
            ),
            "all_filled": all_filled,
            "computed_value": computed_val,
            "computed_str": computed_str,
            "ready_expression": ready_expr,
            "guide_line": guide_line,
        }

    # Build a helpful co-calculator `next_step` suggestion (without spoiling the answer prematurely!)
    next_step: Optional[Dict[str, str]] = None
    if matched_item is not None:
        next_step = {
            "text": "You hit the target! Click 'Use Last Result' to submit your answer.",
            "insert_template": "",
        }
    elif last_hint_ratio_expr:
        next_step = {
            "text": f"Unit/factor adjustment looks close — try calculating `{last_hint_ratio_expr}` on the next line.",
            "insert_template": last_hint_ratio_expr,
        }
    elif first_issue is not None:
        next_step = {
            "text": f"Fix Line {first_issue['line_num']} first: {first_issue['note']}",
            "insert_template": "",
        }
    elif problem_guide and problem_guide["all_filled"]:
        next_step = {
            "text": f"All variables are set! Plug into `{problem_guide['ready_expression']}` on the next line.",
            "insert_template": problem_guide["ready_expression"],
        }
    elif problem_guide and problem_guide["next_var"]:
        nv = problem_guide["next_var"]
        nu = f" ({nv['units']})" if nv["units"] and nv["units"] != "1" else ""
        next_step = {
            "text": f"Enter a value for `{nv['symbol']}`{nu} on the next line (just type the number — I'll see it as `{nv['symbol']}`).",
            "insert_template": f"{nv['symbol']} = ",
        }
    elif scratch_steps:
        step_idx = min(len(results), max(0, len(scratch_steps) - 1))
        step_obj = scratch_steps[step_idx]
        step_note = str(step_obj.get("note") or "").strip()
        if step_note:
            next_step = {
                "text": f"Step {step_idx + 1} guide: {step_note}",
                "insert_template": f"# Step {step_idx + 1}: {step_note}",
            }
    elif problem_hint and not results:
        next_step = {
            "text": f"Start by listing your givens on Line 1 ({problem_hint[:110]})",
            "insert_template": "",
        }

    # Build the crisp SINGLE-LINE summary note for the expandable drawer bar!
    if first_issue is not None:
        summary_line = f"⚠️ Line {first_issue['line_num']}: {first_issue['note']}"
        summary_tone = "warn"
    elif matched_item is not None:
        plot_tag = f" · 📈 {len(plots)} graph{'s' if len(plots) != 1 else ''}" if plots else ""
        summary_line = f"🎯 Line {matched_item['line_num']}: {matched_item['note']}{plot_tag}"
        summary_tone = "match"
    elif problem_guide and (not results or last_seen_slot is not None or problem_guide["all_filled"]):
        plot_tag = f" · 📈 {len(plots)} graph{'s' if len(plots) != 1 else ''}" if plots else ""
        summary_line = f"{problem_guide['guide_line']}{plot_tag}"
        summary_tone = "match" if (problem_guide["all_filled"] and matched_item) else ("ok" if results else "info")
    elif not results:
        summary_line = "Type math on any line (try 2*G*M_sun/c^2 or / 1000 to chain from ans) — calculates live beside each line."
        summary_tone = "info"
    elif latest_good is not None:
        st = latest_good["status"]
        icon = "💡" if st == "hint" else ("📈" if st == "graph" else "✓")
        plot_tag = f" · 📈 {len(plots)} graph{'s' if len(plots) != 1 else ''}" if plots else ""
        res_tag = f" ({latest_good['result_str']})" if latest_good.get("result_str") and latest_good["result_str"] not in latest_good["note"] else ""
        summary_line = f"{icon} Line {latest_good['line_num']}: {latest_good['note']}{res_tag}{plot_tag}"
        summary_tone = "warn" if st == "hint" else "ok"
    else:
        summary_line = f"📝 {len(results)} note line(s) recorded — add an equation or expression to calculate/graph."
        summary_tone = "info"

    return {
        "ok": True,
        "summary_line": summary_line,
        "summary_tone": summary_tone,
        "line_count": len(results),
        "lines": results,
        "plots": plots,
        "variables": user_vars_display,
        "last_numeric": last_numeric,
        "next_step": next_step,
        "problem_guide": problem_guide,
    }
