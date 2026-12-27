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
    "l_P": sp.Float("1.616255e-35"),
    "t_P": sp.Float("5.391247e-44"),
    "g_0": sp.Float("9.80665"),
    "sqrt": sp.sqrt,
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
    # Handle bare √x -> sqrt(x)
    s = re.sub(r"√([A-Za-z0-9_.]+)", r"sqrt(\1)", s)
    return s.strip()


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


def evaluate_scratch_paper(
    raw_lines: Sequence[str] | str,
    *,
    target_answer: Optional[float] = None,
    target_units: str = "",
    tolerance_rel: float = 0.03,
    x_min: float = -10.0,
    x_max: float = 10.0,
) -> Dict[str, Any]:
    """Evaluate numbered scratch-paper lines like a live SymPy graphing calculator + math tutor."""
    if isinstance(raw_lines, str):
        lines_in = raw_lines.splitlines()
    else:
        lines_in = [str(x) for x in raw_lines]

    user_env: Dict[str, sp.Expr] = {}
    user_vars_display: Dict[str, str] = {}
    results: List[Dict[str, Any]] = []
    plots: List[Dict[str, Any]] = []
    last_numeric: Optional[float] = None
    first_issue: Optional[Dict[str, Any]] = None
    latest_good: Optional[Dict[str, Any]] = None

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
                "note": "Comment / note line",
            })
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
                        "latex": sp.latex(sp.Eq(sp.Symbol("y"), expr)),
                        "note": (f"Graphed y = {rhs_s}{z_txt}" if curve else f"Parsed y = {expr}"),
                    }
                    results.append(item)
                    latest_good = item
                    continue
                except Exception as exc:
                    err_item = {"line_num": idx, "raw": stripped, "status": "error", "result_str": "", "note": f"Graph parse error: {str(exc)[:80]}"}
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
                    if num_val is not None:
                        last_numeric = num_val
                        val_str = _fmt_num(num_val)
                        user_vars_display[lhs_s] = val_str
                        t_kind, t_note = _target_comparison_note(num_val, target_answer, target_units, tolerance_rel)
                        status = t_kind if t_kind in ("match", "warn", "hint") else "ok"
                        note = t_note or f"Set {lhs_s} = {val_str}"
                        item = {
                            "line_num": idx,
                            "raw": stripped,
                            "status": status,
                            "result_str": f"{lhs_s} = {val_str}",
                            "numeric_value": num_val,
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
                            "latex": sp.latex(sp.Eq(sp.Symbol(lhs_s), simp)),
                            "note": f"Symbolic formula stored & graphed vs `{free[0]}`" if curve else f"Stored symbolic expression for `{lhs_s}`",
                        }
                        results.append(item)
                        latest_good = item
                    continue
                except Exception as exc:
                    err_item = {"line_num": idx, "raw": stripped, "status": "error", "result_str": "", "note": f"Could not evaluate `{lhs_s}`: {str(exc)[:80]}"}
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
                    item = {
                        "line_num": idx,
                        "raw": stripped,
                        "status": "ok",
                        "result_str": f"{_fmt_num(l_num)} = {_fmt_num(r_num)}" if (l_num is not None and r_num is not None) else "LHS = RHS ✓",
                        "latex": sp.latex(sp.Eq(lhs_e, rhs_e)),
                        "note": "Verified! Both sides are mathematically equal.",
                    }
                    results.append(item)
                    latest_good = item
                    if r_num is not None:
                        last_numeric = r_num
                    continue

                # Both numeric but unequal -> concrete arithmetic slip!
                if l_num is not None and r_num is not None:
                    item = {
                        "line_num": idx,
                        "raw": stripped,
                        "status": "warn",
                        "result_str": f"{_fmt_num(l_num)} ≠ {_fmt_num(r_num)}",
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
                        item = {
                            "line_num": idx,
                            "raw": stripped,
                            "status": "ok",
                            "result_str": f"{free[0]} = {', '.join(sol_strs)}",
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
                    "note": f"Not an identity! LHS − RHS = {diff}",
                }
                results.append(item)
                if first_issue is None:
                    first_issue = item
                continue
            except Exception as exc:
                err_item = {"line_num": idx, "raw": stripped, "status": "error", "result_str": "", "note": f"Check syntax: {str(exc)[:80]}"}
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
                val_str = _fmt_num(num_val)
                t_kind, t_note = _target_comparison_note(num_val, target_answer, target_units, tolerance_rel)
                status = t_kind if t_kind in ("match", "warn", "hint") else "ok"
                item = {
                    "line_num": idx,
                    "raw": stripped,
                    "status": status,
                    "result_str": f"= {val_str}",
                    "numeric_value": num_val,
                    "latex": val_str,
                    "note": t_note or f"Evaluates to {val_str}",
                }
                results.append(item)
                if status == "warn" and first_issue is None:
                    first_issue = item
                else:
                    latest_good = item
            else:
                simp = sp.simplify(expr)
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
                    "note": "Text note",
                })
            else:
                err_item = {
                    "line_num": idx,
                    "raw": stripped,
                    "status": "error",
                    "result_str": "",
                    "note": "Syntax check needed (use `*` or `^` for powers, e.g. `2*G*M/c^2`)",
                }
                results.append(err_item)
                if first_issue is None:
                    first_issue = err_item

    # Build the crisp SINGLE-LINE summary note for the expandable drawer bar!
    matched_item = next((r for r in reversed(results) if r.get("status") == "match"), None)
    if not results:
        summary_line = "Type numbered math steps (e.g. M = 10*M_sun, r_s = 2*G*M/c^2, or y = x^2 - 4) — live math check & grapher ready."
        summary_tone = "info"
    elif first_issue is not None:
        summary_line = f"⚠️ Line {first_issue['line_num']}: {first_issue['note']}"
        summary_tone = "warn"
    elif matched_item is not None:
        plot_tag = f" · 📈 {len(plots)} graph{'s' if len(plots) != 1 else ''}" if plots else ""
        summary_line = f"🎯 Line {matched_item['line_num']}: {matched_item['note']}{plot_tag}"
        summary_tone = "match"
    elif latest_good is not None:
        st = latest_good["status"]
        icon = "💡" if st == "hint" else ("📈" if st == "graph" else "✓")
        plot_tag = f" · 📈 {len(plots)} graph{'s' if len(plots) != 1 else ''}" if plots else ""
        res_tag = f" ({latest_good['result_str']})" if latest_good.get("result_str") and latest_good["result_str"] not in latest_good["note"] else ""
        summary_line = f"{icon} Line {latest_good['line_num']}: {latest_good['note']}{res_tag}{plot_tag}"
        summary_tone = "warn" if st == "hint" else "ok"
    else:
        summary_line = f"📝 {len(results)} note line(s) recorded — add an equation or expression to check/graph."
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
    }
