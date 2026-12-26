"""Autonomous Stage 8 Practice Conjecture Generator with Pre-Proof Counterexample Falsifier.

Continuously synthesizes novel, non-trivial Lean 4 Mathlib practice targets across
Putnam/Olympiad algebra, analytic/trig/Hilbert bounds, modular/inductive number theory,
and optional Ollama LLM-proposed theorems. Every candidate passes:
  1. Anti-triviality & syntactic binder audit
  2. Fast numerical/adversarial counterexample falsification (discards false claims early)
  3. Queue deduplication (`stage8_queue`)

Generated conjectures ALWAYS enqueue with `is_external_open=False` so Auto-Pilot can
practice indefinitely and grow SFT/DPO theorem traces without falsely unlocking Stage 8/8.
"""

from __future__ import annotations

import collections
import hashlib
import inspect
import itertools
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Any, Sequence

import sympy as sp

from math_whiz.discovery_audit import _normalize_lean_skeleton
from math_whiz.lean_kernel import get_lean_status, verify_lean_declaration_header
from math_whiz.lean_prover import _extract_json_object, _split_imports_and_header
from math_whiz.llm_client import is_local_llm_url, post_chat_completions, resolve_local_math_model
from math_whiz.memory import ExperienceStore
from math_whiz.sandbox import _PARSE_TRANSFORMS, _SAFE_LOCALS
from sympy.parsing.sympy_parser import parse_expr


@dataclass(frozen=True)
class PracticeCandidate:
    signature: str
    title: str
    track: str
    domain: str
    difficulty: int
    statement: str
    lean_target: str
    source: str


def _strip_lean_type_casts(expr_s: str) -> str:
    """Strip Lean explicit type casts such as `(8 : Real)`, `(-6 : Int)`, `(x : ℝ)`."""
    cleaned = expr_s.replace("−", "-").strip()
    for _ in range(4):
        nxt = re.sub(r"\(([^():]+):\s*(?:ℝ|Real|Int|ℤ|Nat|ℕ|ℚ|Rat)\)", r"(\1)", cleaned)
        if nxt == cleaned:
            break
        cleaned = nxt
    return cleaned


def _extract_simple_nat_rec(body: str) -> tuple[str, list[int]] | None:
    """Parse `def <fn> : Nat → Int | 0 => c0 | 1 => c1 | k + 2 => p * <fn>(k+1) + q * <fn>(k)`."""
    m = re.search(
        r"def\s+([A-Za-z_][A-Za-z0-9_']*)\s*:\s*(?:Nat|ℕ)\s*(?:→|->)\s*(?:Int|ℤ|ℝ|Real)\s*\n"
        r"\s*\|\s*0\s*=>\s*([^\n]+)\n"
        r"\s*\|\s*1\s*=>\s*([^\n]+)\n"
        r"\s*\|\s*([A-Za-z_][A-Za-z0-9_]*)\s*\+\s*2\s*=>\s*([^\n]+)",
        body,
    )
    if m is None:
        return None
    fn_name = m.group(1)
    c0_s = _strip_lean_type_casts(m.group(2))
    c1_s = _strip_lean_type_casts(m.group(3))
    rec_raw = _strip_lean_type_casts(m.group(5))
    k_var = m.group(4)
    try:
        vals: list[int] = [int(round(_eval_math_expr(c0_s, {}))), int(round(_eval_math_expr(c1_s, {})))]
        for k in range(11):
            expr_k = rec_raw
            expr_k = re.sub(
                rf"\b{re.escape(fn_name)}\s*\(\s*{re.escape(k_var)}\s*\+\s*1\s*\)",
                str(vals[k + 1]),
                expr_k,
            )
            expr_k = re.sub(rf"\b{re.escape(fn_name)}\s+{re.escape(k_var)}\b", str(vals[k]), expr_k)
            vals.append(int(round(_eval_math_expr(expr_k, {}))))
        return fn_name, vals
    except Exception:
        return None


def _eval_math_expr(expr_s: str, env: dict[str, int | float]) -> float:
    cleaned = _strip_lean_type_casts(expr_s)
    cleaned = (
        cleaned.replace("Real.exp", "exp")
        .replace("Real.cos", "cos")
        .replace("Real.sin", "sin")
        .replace("Real.log", "log")
        .replace("Real.sqrt", "sqrt")
    )
    cleaned = re.sub(r"\b(abs|exp|log|sin|cos|sqrt)\s+([^\s()+\-*/^≤≥=<>]+)", r"\1(\2)", cleaned)
    cleaned = cleaned.replace("^", "**")
    local_map: dict[str, Any] = {**_SAFE_LOCALS, "abs": sp.Abs}
    for k, v in env.items():
        local_map[k] = sp.Integer(v) if isinstance(v, int) else sp.Float(v)
    parsed = parse_expr(cleaned, local_dict=local_map, transformations=_PARSE_TRANSFORMS)
    val = complex(sp.N(parsed, 25))
    if abs(val.imag) > 1e-8 or not math.isfinite(val.real):
        raise ValueError("Non-real or infinite value")
    return float(val.real)


def _split_top_rel(prop: str) -> tuple[str, str, str] | None:
    """Split binary top-level comparison `lhs op rhs` cleanly without matching `:=` or `→`."""
    for op in ("≤", "<=", "≥", ">=", "≠", "!=", "="):
        # Match outside parentheses depth == 0
        depth = 0
        i = 0
        while i <= len(prop) - len(op):
            ch = prop[i]
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth = max(0, depth - 1)
            elif depth == 0 and prop.startswith(op, i):
                # Avoid splitting on `=>`
                if op == "=" and i + 1 < len(prop) and prop[i + 1] == ">":
                    i += 1
                    continue
                lhs = prop[:i].strip()
                rhs = prop[i + len(op) :].strip()
                if lhs and rhs:
                    return lhs, op, rhs
            i += 1
    return None


def _extract_binders_and_prop(body: str) -> tuple[str, str] | None:
    """Split Lean theorem declaration into (binders_raw, proposition_str) using top-level `:`."""
    m = re.search(r"\b(?:theorem|lemma)\s+[A-Za-z_][A-Za-z0-9_.']*\s*", body)
    if m is None:
        return None
    rest = body[m.end() :]
    m_def = re.search(r":=", rest)
    if m_def is None:
        return None
    decl = rest[: m_def.start()]
    depth = 0
    for idx, ch in enumerate(decl):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            return decl[:idx].strip(), " ".join(decl[idx + 1 :].split())
    return None


def _iter_top_paren_groups(binders_raw: str) -> list[str]:
    """Extract top-level `(...)` binder groups even when types contain nested parens like `(Fin 2)`."""
    groups: list[str] = []
    depth = 0
    start = -1
    for idx, ch in enumerate(binders_raw):
        if ch == "(":
            if depth == 0:
                start = idx + 1
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                groups.append(binders_raw[start:idx])
                start = -1
    return groups


def _eval_vec2(
    expr_s: str,
    pts: dict[str, tuple[float, float]],
    scalars: dict[str, float],
) -> tuple[float, float]:
    """Evaluate linear 2D vector expressions supporting +, -, scalar `•`, and `midpoint`."""
    s = _strip_lean_type_casts(expr_s).strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        wrapped = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    wrapped = False
                    break
        if not wrapped:
            break
        s = s[1:-1].strip()

    depth = 0
    for idx in range(len(s) - 1, 0, -1):
        ch = s[idx]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth = max(0, depth - 1)
        elif depth == 0 and ch in ("+", "-"):
            left_s = s[:idx].strip()
            right_s = s[idx + 1 :].strip()
            if left_s and right_s and not left_s.endswith(("•", "+", "-", "*", "/")):
                lx, ly = _eval_vec2(left_s, pts, scalars)
                rx, ry = _eval_vec2(right_s, pts, scalars)
                return (lx + rx, ly + ry) if ch == "+" else (lx - rx, ly - ry)

    if s.startswith("-"):
        rx, ry = _eval_vec2(s[1:].strip(), pts, scalars)
        return (-rx, -ry)

    depth = 0
    for idx, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and ch == "•":
            k = _eval_math_expr(s[:idx].strip(), scalars)
            vx, vy = _eval_vec2(s[idx + 1 :].strip(), pts, scalars)
            return (k * vx, k * vy)

    m_mid = re.match(r"^midpoint\s+(?:ℝ|Real|R)\s+(.+)$", s)
    if m_mid:
        rest = m_mid.group(1).strip()
        args: list[str] = []
        pos = 0
        while pos < len(rest) and len(args) < 2:
            while pos < len(rest) and rest[pos].isspace():
                pos += 1
            if pos >= len(rest):
                break
            if rest[pos] == "(":
                d = 0
                start = pos
                while pos < len(rest):
                    if rest[pos] == "(":
                        d += 1
                    elif rest[pos] == ")":
                        d -= 1
                        if d == 0:
                            pos += 1
                            break
                    pos += 1
                args.append(rest[start:pos])
            else:
                start = pos
                while pos < len(rest) and not rest[pos].isspace():
                    pos += 1
                args.append(rest[start:pos])
        if len(args) == 2 and pos >= len(rest.rstrip()):
            ax, ay = _eval_vec2(args[0], pts, scalars)
            bx, by = _eval_vec2(args[1], pts, scalars)
            return (0.5 * (ax + bx), 0.5 * (ay + by))

    if s in pts:
        return pts[s]
    raise ValueError(f"Unsupported 2D vector expression: {s}")


def _sub_geom2_scalars(
    expr_s: str,
    pts: dict[str, tuple[float, float]],
    scalars: dict[str, float],
) -> str:
    """Replace `dist u v`, `‖v‖`, and `p 0`/`p 1` with evaluated real literals."""
    cur = expr_s
    for _ in range(16):
        m_d = re.search(r"\bdist\s+", cur)
        if m_d is None:
            break
        pos = m_d.end()
        args: list[str] = []
        while len(args) < 2 and pos < len(cur):
            while pos < len(cur) and cur[pos].isspace():
                pos += 1
            if pos >= len(cur):
                break
            if cur[pos] == "(":
                d = 0
                start = pos
                while pos < len(cur):
                    if cur[pos] == "(":
                        d += 1
                    elif cur[pos] == ")":
                        d -= 1
                        if d == 0:
                            pos += 1
                            break
                    pos += 1
                args.append(cur[start:pos])
            else:
                start = pos
                while pos < len(cur) and (cur[pos].isalnum() or cur[pos] in "_'"):
                    pos += 1
                args.append(cur[start:pos])
        if len(args) != 2:
            raise ValueError("Could not parse dist arguments")
        ax, ay = _eval_vec2(args[0], pts, scalars)
        bx, by = _eval_vec2(args[1], pts, scalars)
        dval = math.hypot(ax - bx, ay - by)
        cur = cur[: m_d.start()] + f"({dval:.12g})" + cur[pos:]

    cur = re.sub(
        r"‖([^‖]+)‖",
        lambda m: f"({math.hypot(*_eval_vec2(m.group(1), pts, scalars)):.12g})",
        cur,
    )
    cur = re.sub(r"\|([^|]+)\|", r"abs(\1)", cur)
    for vn, (vx, vy) in pts.items():
        cur = re.sub(rf"\b{re.escape(vn)}\s+0\b", f"({vx:.12g})", cur)
        cur = re.sub(rf"\b{re.escape(vn)}\s+1\b", f"({vy:.12g})", cur)
    return cur


def _try_eval_2d_metric_falsifier(
    prop: str,
    real_vars: list[str],
    geom2_vars: list[str],
    orth_pairs: list[tuple[str, str]],
    pos_vars: set[str],
    nonneg_vars: set[str],
    trials: int,
    seed: int,
) -> tuple[bool, str] | None:
    """Fast 2ms numerical falsifier for unconditional/orthogonal 2D Euclidean & Metric theorems."""
    concl = prop.split("→")[-1].strip() if "→" in prop else prop
    rel = _split_top_rel(concl)
    if rel is None:
        return None
    lhs_s, op, rhs_s = rel
    if lhs_s == rhs_s:
        return False, "Syntactically trivial identity"

    rng = random.Random(seed)
    orth_map = {v: u for u, v in orth_pairs}
    for t in range(trials):
        scalars: dict[str, float] = {}
        for rv in real_vars:
            if rv in pos_vars:
                scalars[rv] = rng.uniform(0.25, 4.0) if t > 0 else 1.0
            elif rv in nonneg_vars:
                scalars[rv] = rng.uniform(0.0, 4.0) if t > 0 else 0.0
            else:
                scalars[rv] = rng.uniform(-4.0, 4.0) if t > 0 else 1.0
        pts: dict[str, tuple[float, float]] = {}
        for idx, gv in enumerate(geom2_vars):
            if gv in orth_map and orth_map[gv] in pts:
                ux, uy = pts[orth_map[gv]]
                scale = rng.uniform(-2.0, 2.0) if t > 0 else 1.0
                pts[gv] = (-scale * uy, scale * ux)
            elif t == 0 and idx % 2 == 1:
                pts[gv] = (1.5, -0.5)
            else:
                pts[gv] = (rng.uniform(-4.0, 4.0), rng.uniform(-4.0, 4.0))
        try:
            lv = _eval_math_expr(_sub_geom2_scalars(lhs_s, pts, scalars), scalars)
            rv = _eval_math_expr(_sub_geom2_scalars(rhs_s, pts, scalars), scalars)
        except Exception:
            return None
        if op in ("≤", "<=") and lv > rv + 1e-6:
            return False, f"Counterexample violated 2D/metric ≤: {lv:.4g} > {rv:.4g}"
        if op in ("≥", ">=") and lv + 1e-6 < rv:
            return False, f"Counterexample violated 2D/metric ≥: {lv:.4g} < {rv:.4g}"
        if op == "=" and abs(lv - rv) > 1e-6:
            return False, f"Counterexample violated 2D/metric =: {lv:.4g} != {rv:.4g}"
    return True, f"Verified across {trials} random 2D Euclidean/metric samples"


def passes_numerical_falsifier(
    lean_target: str,
    *,
    trials: int = 40,
    seed: int = 0,
    allow_lean_typecheck: bool = True,
) -> tuple[bool, str]:
    """Screen a candidate Lean 4 theorem against random & edge-case counterexamples + triviality."""
    body = "\n".join(
        ln for ln in (lean_target or "").splitlines()
        if not ln.strip().startswith(("import ", "set_option ", "section", "end", "variable "))
    )
    parsed_hdr = _extract_binders_and_prop(body)
    if parsed_hdr is None:
        return False, "Could not parse theorem header"

    binders_raw, prop = parsed_hdr
    if prop in ("True", "False") or len(prop) < 5:
        return False, "Trivial constant proposition"

    # Parse variable binders `(a b : ℝ)` / `(n : Int)` / `(u v : E)`
    real_vars: list[str] = []
    int_vars: list[str] = []
    nat_vars: list[str] = []
    bool_vars: list[str] = []
    vec_vars: list[str] = []
    geom2_vars: list[str] = []
    pos_vars: set[str] = set()
    nonneg_vars: set[str] = set()
    orth_pairs: list[tuple[str, str]] = []
    unknown_hyps = 0

    for grp in _iter_top_paren_groups(binders_raw):
        if ":" not in grp:
            continue
        lhs_g, typ_g = grp.split(":", 1)
        t_clean = typ_g.strip()
        names = [tok.strip() for tok in lhs_g.split() if tok.strip().isidentifier()]
        if t_clean in ("ℝ", "Real"):
            real_vars.extend(names)
        elif t_clean in ("ℤ", "Int"):
            int_vars.extend(names)
        elif t_clean in ("ℕ", "Nat"):
            nat_vars.extend(names)
        elif t_clean == "Bool":
            bool_vars.extend(names)
        elif re.search(r"EuclideanSpace\s+(?:ℝ|Real)\s*\(\s*Fin\s+2\s*\)", t_clean):
            geom2_vars.extend(names)
        elif t_clean in ("α", "E", "P") and re.search(r"PseudoMetricSpace|MetricSpace", binders_raw):
            geom2_vars.extend(names)
        elif len(t_clean) <= 3 and t_clean[:1].isupper():
            vec_vars.extend(names)
        else:
            # Check hypothesis positivity/nonnegativity/orthogonality constraints (ASCII + Unicode like ε, θ)
            hm_pos = re.match(r"^0\s*<\s*([^\W\d_]\w*)$", t_clean) or re.match(r"^([^\W\d_]\w*)\s*>\s*0$", t_clean)
            hm_nn = re.match(r"^0\s*(?:≤|<=)\s*([^\W\d_]\w*)$", t_clean) or re.match(r"^([^\W\d_]\w*)\s*(?:≥|>=)\s*0$", t_clean)
            hm_orth = re.match(
                r"([^\W\d_]\w*)\s+0\s*\*\s*([^\W\d_]\w*)\s+0\s*\+\s*\1\s+1\s*\*\s*\2\s+1\s*=\s*0$",
                t_clean,
            )
            if hm_pos:
                pos_vars.add(hm_pos.group(1))
            elif hm_nn:
                nonneg_vars.add(hm_nn.group(1))
            elif hm_orth:
                orth_pairs.append((hm_orth.group(1), hm_orth.group(2)))
            else:
                unknown_hyps += 1

    if "→" in prop:
        for ant in prop.split("→")[:-1]:
            ant_s = ant.strip()
            hm_orth2 = re.search(
                r"\b([^\W\d_]\w*)\s+0\s*\*\s*([^\W\d_]\w*)\s+0\s*\+\s*\1\s+1\s*\*\s*\2\s+1\s*=\s*0\b",
                ant_s,
            )
            if hm_orth2:
                orth_pairs.append((hm_orth2.group(1), hm_orth2.group(2)))
            elif re.search(r"0\s*(?:≤|<=)\s*([^\W\d_]\w*)|([^\W\d_]\w*)\s*(?:≥|>=)\s*0", ant_s):
                hm_nv = re.search(r"0\s*(?:≤|<=)\s*([^\W\d_]\w*)|([^\W\d_]\w*)\s*(?:≥|>=)\s*0", ant_s)
                if hm_nv:
                    nonneg_vars.add(hm_nv.group(1) or hm_nv.group(2))
            elif re.search(r"0\s*<\s*([^\W\d_]\w*)|([^\W\d_]\w*)\s*>\s*0", ant_s):
                hm_pv = re.search(r"0\s*<\s*([^\W\d_]\w*)|([^\W\d_]\w*)\s*>\s*0", ant_s)
                if hm_pv:
                    pos_vars.add(hm_pv.group(1) or hm_pv.group(2))
            else:
                unknown_hyps += 1

    # 2a. Fast 2ms numerical falsifier for unconditional / orthogonal 2D Euclidean & Metric theorems
    higher_geom_tokens = (
        "EuclideanGeometry",
        "∠",
        "Collinear",
        "Sbtw",
        "Wbtw",
        "segment",
        "orthogonalProjection",
        "Congruent",
        "Similar",
        "Cospherical",
        "circumcenter",
        "ninePointCircle",
        "altitudeFoot",
        "perpBisector",
        "convexHull",
        "Sphere",
        "Filter.Tendsto",
        "HasSum",
        "tsum",
        "∑'",
        "HasDerivAt",
        "DifferentiableAt",
        "HasFDerivAt",
        "Finset.sum",
        "∑ ",
        "SimpleGraph",
        "Matrix.",
        "PosDef",
        "PosSemidef",
        "dotProduct",
        "ContractingWith",
        "IsSelfAdjoint",
        "WeierstrassCurve",
        "ZMod",
        "Nat.Prime",
        "Nat.Coprime",
        "riemannZeta",
        "circleIntegral",
        "∮",
        "Measure",
        "ConvexOn",
    )
    if (
        geom2_vars
        and not unknown_hyps
        and any(tok in prop for tok in ("dist ", "midpoint", "‖"))
        and not any(tok in body for tok in higher_geom_tokens)
    ):
        g2_res = _try_eval_2d_metric_falsifier(
            prop,
            real_vars,
            geom2_vars,
            orth_pairs,
            pos_vars,
            nonneg_vars,
            trials,
            seed,
        )
        if g2_res is not None:
            return g2_res

    # 2b. Graduate Mathlib declarations (SimpleGraph, Matrix, Finset, Filter, Series, Zeta, ZMod, Primes)
    # Run before scalar `all_vars` empty-check since binders may be `{V : Type*}`, `(G : SimpleGraph V)`, etc.
    grad_tokens = (
        "Filter.Tendsto",
        "HasSum",
        "tsum",
        "∑'",
        "HasDerivAt",
        "DifferentiableAt",
        "HasFDerivAt",
        "Finset.sum",
        "∑ ",
        "SimpleGraph",
        "Matrix.",
        "PosDef",
        "PosSemidef",
        "dotProduct",
        "ContractingWith",
        "IsSelfAdjoint",
        "WeierstrassCurve",
        "ZMod",
        "Nat.Prime",
        "Nat.Coprime",
        "riemannZeta",
        "circleIntegral",
        "∮",
        "Measure",
        "ConvexOn",
        "EuclideanSpace",
        "EuclideanGeometry",
        "dist ",
        "∠",
        "Collinear",
        "Sbtw",
        "Wbtw",
        "segment",
        "orthogonalProjection",
        "Congruent",
        "Similar",
        "Cospherical",
        "circumcenter",
        "ninePointCircle",
        "altitudeFoot",
        "midpoint",
        "perpBisector",
        "convexHull",
        "Sphere",
    )
    if any(tok in body for tok in grad_tokens):
        if not re.search(r"[({∀]", binders_raw + prop):
            return False, "Graduate target must quantify over at least one parameter"
        if "import " not in (lean_target or ""):
            return False, "Graduate target missing Mathlib import"
        top_rel = _split_top_rel(prop.split("→")[-1].strip() if "→" in prop else prop)
        if top_rel is not None and top_rel[0] == top_rel[2]:
            return False, "Syntactically trivial graduate identity"
        if allow_lean_typecheck and bool(get_lean_status().get("mathlib_available")):
            imports, decl_hdr, _ = _split_imports_and_header(lean_target)
            check_src = "\n".join(imports) + f"\n\n{decl_hdr}\n  sorry\n"
            vres = verify_lean_declaration_header(check_src, timeout_s=35.0)
            if vres.ok:
                return True, "Mathlib 4 declaration typechecked"
            return False, f"Invalid Mathlib declaration: {vres.error_summary}"
        return True, "Graduate Mathlib declaration syntax accepted"

    all_vars = real_vars + int_vars + nat_vars + bool_vars + vec_vars
    if not all_vars:
        return False, "Must quantify over at least one variable"

    rng = random.Random(seed)

    # 1. InnerProductSpace vector norm check (`‖u + v‖`, `‖u - v‖`, `‖u‖`, `‖v‖`)
    if vec_vars and "‖" in prop:
        rel = _split_top_rel(prop)
        if rel is None:
            return True, "Inner-product statement skipped top-level split"
        lhs_s, op, rhs_s = rel
        for _ in range(trials):
            vecs = {vn: (rng.uniform(-4.0, 4.0), rng.uniform(-4.0, 4.0), rng.uniform(-4.0, 4.0)) for vn in vec_vars}
            def _sub_norms(s: str) -> str:
                def _norm_repl(nm: re.Match[str]) -> str:
                    inner = nm.group(1).strip()
                    parts = re.split(r"\s*([+-])\s*", inner)
                    acc = [0.0, 0.0, 0.0]
                    sign = 1.0
                    for tok in parts:
                        if tok == "+":
                            sign = 1.0
                        elif tok == "-":
                            sign = -1.0
                        elif tok in vecs:
                            for idx in range(3):
                                acc[idx] += sign * vecs[tok][idx]
                    n_val = math.sqrt(sum(c * c for c in acc))
                    return f"({n_val:.12g})"
                return re.sub(r"‖([^‖]+)‖", _norm_repl, s)
            try:
                lv = _eval_math_expr(_sub_norms(lhs_s), {})
                rv = _eval_math_expr(_sub_norms(rhs_s), {})
            except Exception as exc:
                return False, f"Norm evaluation error: {exc}"
            if op in ("≤", "<=") and lv > rv + 1e-6:
                return False, f"Counterexample violated norm ≤: {lv:.4g} > {rv:.4g}"
            if op == "=" and abs(lv - rv) > 1e-6:
                return False, f"Counterexample violated norm =: {lv:.4g} != {rv:.4g}"
        return True, f"Verified across {trials} random Euclidean norm samples"

    # 2. Exhaustive Bool SAT / resolution verification (up to 5 vars = 32 truth assignments)
    if bool_vars and not real_vars and not int_vars and not nat_vars:
        if len(bool_vars) > 5:
            return False, "Too many Bool variables"
        py_prop = prop.replace("→", " <= ").replace("∨", " or ").replace("∧", " and ")
        py_prop = re.sub(r"\btrue\b", "True", py_prop)
        py_prop = re.sub(r"\bfalse\b", "False", py_prop)
        py_prop = py_prop.replace("=", "==")
        # Clean `==` vs `<=` arrow ordering safely by parsing implications at `→`
        imp_parts = [p.strip() for p in prop.split("→")]
        for combo in itertools.product((False, True), repeat=len(bool_vars)):
            benv = dict(zip(bool_vars, combo))
            def _eval_b(clause: str) -> bool:
                c = clause.strip().strip("()")
                disj = [d.strip().strip("()") for d in c.split("∨")]
                for d in disj:
                    conj = [k.strip().strip("()") for k in d.split("∧")]
                    all_ok = True
                    for atom in conj:
                        m_eq = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(true|false)$", atom)
                        if m_eq:
                            want = m_eq.group(2) == "true"
                            if benv.get(m_eq.group(1)) != want:
                                all_ok = False
                                break
                        else:
                            all_ok = False
                            break
                    if all_ok:
                        return True
                return False
            # All antecedent hypotheses true -> last clause must be true
            if all(_eval_b(ant) for ant in imp_parts[:-1]):
                if not _eval_b(imp_parts[-1]):
                    return False, f"Bool counterexample: {benv}"
        return True, f"Truth-table verified across {2 ** len(bool_vars)} assignments"

    # 3. Real / Int / Nat arithmetic & transcendental fuzzing
    # Handle implications `hyp → conc` simply by splitting on last `→` if present
    concl = prop.split("→")[-1].strip() if "→" in prop else prop
    rel = _split_top_rel(concl)
    if rel is None:
        return False, "Conclusion is not a valid equality/inequality"
    lhs_s, op, rhs_s = rel
    if lhs_s == rhs_s:
        return False, "Syntactically trivial identity"

    # If hypotheses exist (`→`), check simple positivity/bounds in antecedents
    if "→" in prop:
        for ant in prop.split("→")[:-1]:
            hm = re.search(r"0\s*<\s*([A-Za-z_][A-Za-z0-9_]*)", ant)
            if hm:
                pos_vars.add(hm.group(1))

    # Symbolic exact check for unconstrained real quadratic inequalities (catches narrow negative cones)
    if (
        len(real_vars) in (2, 3)
        and not int_vars
        and not nat_vars
        and not pos_vars
        and not nonneg_vars
        and op in ("≤", "<=", "≥", ">=")
    ):
        try:
            diff_raw = _strip_lean_type_casts(
                f"({rhs_s}) - ({lhs_s})" if op in ("≤", "<=") else f"({lhs_s}) - ({rhs_s})"
            ).replace("^", "**")
            if not any(tok in diff_raw for tok in ("Real.", "/", "‖", "abs", "exp", "sin", "cos", "log", "sqrt")):
                q_syms = [sp.Symbol(v, real=True) for v in real_vars]
                q_expr = sp.expand(
                    parse_expr(diff_raw, local_dict=dict(zip(real_vars, q_syms)), transformations=_PARSE_TRANSFORMS)
                )
                q_poly = sp.Poly(q_expr, *q_syms)
                if q_poly.total_degree() == 2 and all(sum(m) == 2 for m in q_poly.monoms()):
                    n_q = len(q_syms)
                    hess = [[sp.Rational(0) for _ in range(n_q)] for _ in range(n_q)]
                    for mon, coef in q_poly.terms():
                        rc = sp.Rational(coef)
                        nz = [(i_m, pw) for i_m, pw in enumerate(mon) if pw > 0]
                        if len(nz) == 1 and nz[0][1] == 2:
                            hess[nz[0][0]][nz[0][0]] = rc
                        elif len(nz) == 2:
                            hess[nz[0][0]][nz[1][0]] = rc / 2
                            hess[nz[1][0]][nz[0][0]] = rc / 2
                    # SymPy LDL / leading minor PSD check
                    m_sp = sp.Matrix(hess)
                    for k_m in range(1, n_q + 1):
                        if sp.Rational(m_sp[:k_m, :k_m].det()) < 0:
                            return False, f"Indefinite quadratic form (leading minor {k_m} det < 0)"
                    for k_m in range(n_q):
                        if m_sp[k_m, k_m] < 0 or (m_sp[k_m, k_m] == 0 and any(m_sp[k_m, j_m] != 0 for j_m in range(n_q))):
                            return False, f"Indefinite quadratic form at diagonal {real_vars[k_m]}"
        except Exception:
            pass

    if unknown_hyps > 0:
        return True, "Skipped numeric falsifier due to constrained hypotheses"

    nat_rec = _extract_simple_nat_rec(body)
    edge_reals = (0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 3.5, -3.5)
    eval_ok = 0
    for t_idx in range(trials):
        env: dict[str, int | float] = {}
        for rv_name in real_vars:
            if rv_name in pos_vars:
                env[rv_name] = rng.choice((0.25, 0.5, 1.0, 2.0, 4.0)) if t_idx < 10 else rng.uniform(0.05, 8.0)
            elif rv_name in nonneg_vars:
                env[rv_name] = rng.choice((0.0, 0.5, 1.0, 3.0)) if t_idx < 10 else rng.uniform(0.0, 8.0)
            else:
                env[rv_name] = edge_reals[t_idx % len(edge_reals)] if t_idx < 12 else rng.uniform(-5.0, 5.0)
        for iv_name in int_vars:
            env[iv_name] = int((t_idx - trials // 2) if t_idx < 25 else rng.randint(-50, 50))
        for nv_name in nat_vars:
            env[nv_name] = int(t_idx % 10)
        l_eval, r_eval = lhs_s, rhs_s
        if nat_rec is not None:
            rec_fn, rec_vals = nat_rec
            for nv_name in nat_vars:
                idx_v = max(0, min(len(rec_vals) - 1, int(env[nv_name])))
                pat_rec = rf"\b{re.escape(rec_fn)}\s+(?:\(\s*{re.escape(nv_name)}\s*\)|{re.escape(nv_name)})\b"
                l_eval = re.sub(pat_rec, str(rec_vals[idx_v]), l_eval)
                r_eval = re.sub(pat_rec, str(rec_vals[idx_v]), r_eval)
        try:
            lv = _eval_math_expr(l_eval, env)
            rv = _eval_math_expr(r_eval, env)
        except Exception:
            continue
        eval_ok += 1
        if op in ("≤", "<=") and lv > rv + 1e-7:
            return False, f"Counterexample violated ≤ at {env}: {lv:.4g} > {rv:.4g}"
        if op == "<" and lv >= rv - 1e-9:
            return False, f"Counterexample violated < at {env}: {lv:.4g} >= {rv:.4g}"
        if op in ("≥", ">=") and lv < rv - 1e-7:
            return False, f"Counterexample violated ≥ at {env}: {lv:.4g} < {rv:.4g}"
        if op == ">" and lv <= rv + 1e-9:
            return False, f"Counterexample violated > at {env}: {lv:.4g} <= {rv:.4g}"
        if op == "=" and abs(lv - rv) > 1e-7:
            return False, f"Counterexample violated = at {env}: {lv:.4g} != {rv:.4g}"
        if op in ("≠", "!=") and abs(lv - rv) <= 1e-7:
            return False, f"Counterexample violated ≠ at {env}: {lv:.4g} == {rv:.4g}"

    if eval_ok < min(5, max(1, trials)):
        return False, f"Could not numerically evaluate conjecture ({eval_ok}/{trials} valid trials)"

    return True, f"Survived {eval_ok} numerical falsification trials"


def _synth_parametric_candidates(rng: random.Random, count: int) -> list[PracticeCandidate]:
    """Synthesize diverse mathematical practice targets across Tracks A, B, and C."""
    out: list[PracticeCandidate] = []
    uid = uuid.uuid4().hex[:6]

    families = [
        "sym3_weighted",
        "quartic_amgm",
        "sum_sq_4var",
        "skew_sos",
        "cubic_amgm3",
        "recip_amgm2",
        "cauchy_weighted_2d",
        "matrix2_det_trace",
        "pos_quad_div",
        "exp_shifted",
        "log_scaled_tangent",
        "trig_scaled_vp",
        "trig_cauchy_norm",
        "hilbert_bound",
        "mod6_prod3",
        "mod2_shifted",
        "odd_sq_mod8",
        "sq_plus_mod4_obs",
        "nat_exp_tower",
        "order2_rec_true",
        "bool_res4",
        "geom_2d_orth_pythag",
        "geom_2d_apollonius_scale",
        "geom_2d_cauchy_schwarz",
        "geom_2d_polarization",
        "geom_metric_quad_scale",
    ]
    fam_deck: list[str] = []
    for i in range(max(count * 3, len(families))):
        if not fam_deck:
            fam_deck = list(families)
            rng.shuffle(fam_deck)
        family = fam_deck.pop()
        tag = f"{uid}_{i}"
        if family == "geom_2d_orth_pythag":
            a = rng.randint(1, 5)
            b = rng.randint(1, 5)
            sig = f"GEN8::GEOM::ORTH2::{a}_{b}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"2D Orthogonal Weighted Pythagoras ({a}x - {b}y)",
                    track="euclidean_geometry",
                    domain="euclidean_geometry",
                    difficulty=3,
                    statement=f"x0*y0 + x1*y1 = 0 -> ||({a} • x) - ({b} • y)||^2 = {a*a}*||x||^2 + {b*b}*||y||^2",
                    lean_target=(
                        "import Mathlib\n\n"
                        f"theorem gen8_geom_orth2_{tag} (x y : EuclideanSpace ℝ (Fin 2)) "
                        "(h : x 0 * y 0 + x 1 * y 1 = 0) : "
                        f"‖({a} : ℝ) • x - ({b} : ℝ) • y‖ ^ 2 = {a * a} * ‖x‖ ^ 2 + {b * b} * ‖y‖ ^ 2 := by sorry"
                    ),
                    source="generator:stage8_practice",
                )
            )
            continue
        if family == "geom_2d_apollonius_scale":
            c = rng.randint(1, 5)
            sig = f"GEN8::GEOM::APOLL::{c}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Scaled 2D Apollonius Median Identity (c={c})",
                    track="euclidean_geometry",
                    domain="euclidean_geometry",
                    difficulty=4,
                    statement=f"{c}*(dist a b^2 + dist a c^2) = {2*c}*dist a (midpoint R b c)^2 + {c}*dist b c^2 / 2",
                    lean_target=(
                        "import Mathlib\n\n"
                        f"theorem gen8_geom_apoll_{tag} (a b d : EuclideanSpace ℝ (Fin 2)) : "
                        f"{c} * (dist a b ^ 2 + dist a d ^ 2) = {2 * c} * dist a (midpoint ℝ b d) ^ 2 + {c} * dist b d ^ 2 / 2 := by sorry"
                    ),
                    source="generator:stage8_practice",
                )
            )
            continue
        if family == "geom_metric_quad_scale":
            c = rng.randint(1, 5)
            sig = f"GEN8::GEOM::TRI4::{c}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Scaled 4-Point Metric Perimeter Bound (c={c})",
                    track="euclidean_geometry",
                    domain="euclidean_geometry",
                    difficulty=2,
                    statement=f"{c}*dist a d <= {c}*(dist a b + dist b c + dist c d)",
                    lean_target=(
                        "import Mathlib\n\n"
                        f"theorem gen8_geom_tri4_{tag} {{α : Type*}} [PseudoMetricSpace α] (a b c d : α) : "
                        f"{c} * dist a d ≤ {c} * (dist a b + dist b c + dist c d) := by sorry"
                    ),
                    source="generator:stage8_practice",
                )
            )
            continue
        if family == "geom_2d_cauchy_schwarz":
            c = rng.randint(1, 6)
            sig = f"GEN8::GEOM::CS2::{c}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Scaled 2D Coordinate Cauchy-Schwarz Inequality (c={c})",
                    track="euclidean_geometry",
                    domain="euclidean_geometry",
                    difficulty=3,
                    statement=f"{c}*(x 0 * y 0 + x 1 * y 1)^2 <= {c}*(||x||^2 * ||y||^2)",
                    lean_target=(
                        "import Mathlib\n\n"
                        f"theorem gen8_geom_cs2_{tag} (x y : EuclideanSpace ℝ (Fin 2)) : "
                        f"{c} * (x 0 * y 0 + x 1 * y 1) ^ 2 ≤ {c} * (‖x‖ ^ 2 * ‖y‖ ^ 2) := by sorry"
                    ),
                    source="generator:stage8_practice",
                )
            )
            continue
        if family == "geom_2d_polarization":
            c = rng.randint(1, 6)
            sig = f"GEN8::GEOM::POLAR2::{c}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Scaled 2D Coordinate Polarization Identity (c={c})",
                    track="euclidean_geometry",
                    domain="euclidean_geometry",
                    difficulty=3,
                    statement=f"{c}*(||x + y||^2 - ||x - y||^2) = {4 * c}*(x 0 * y 0 + x 1 * y 1)",
                    lean_target=(
                        "import Mathlib\n\n"
                        f"theorem gen8_geom_polar2_{tag} (x y : EuclideanSpace ℝ (Fin 2)) : "
                        f"{c} * (‖x + y‖ ^ 2 - ‖x - y‖ ^ 2) = {4 * c} * (x 0 * y 0 + x 1 * y 1) := by sorry"
                    ),
                    source="generator:stage8_practice",
                )
            )
            continue
        if family == "cubic_amgm3":
            w = rng.randint(1, 6)
            sig = f"GEN8::ALG::CUBIC3::{w}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"3-Var Cubic AM-GM Bound (w={w})",
                    track="putnam_algebra",
                    domain="algebra_ineq",
                    difficulty=4,
                    statement=f"{3*w}*a*b*c <= {w}*(a^3 + b^3 + c^3)",
                    lean_target=(
                        "import Mathlib.Tactic\n\n"
                        f"theorem gen8_cubic3_{tag} (a b c : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) : "
                        f"{3*w} * a * b * c ≤ {w} * (a ^ 3 + b ^ 3 + c ^ 3) := by sorry"
                    ),
                    source="generator:stage8_practice",
                )
            )
        elif family == "recip_amgm2":
            w = rng.randint(1, 6)
            sig = f"GEN8::ALG::RECIP2::{w}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Reciprocal Sum AM-GM Bound (w={w})",
                    track="putnam_algebra",
                    domain="algebra_ineq",
                    difficulty=3,
                    statement=f"{2*w} <= {w}*(a / b + b / a)",
                    lean_target=(
                        "import Mathlib.Tactic\n\n"
                        f"theorem gen8_recip2_{tag} (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : "
                        f"{2*w} ≤ {w} * (a / b + b / a) := by sorry"
                    ),
                    source="generator:stage8_practice",
                )
            )
        elif family == "order2_rec_true":
            r1 = rng.randint(2, 5)
            r2 = r1 + rng.randint(1, 4)
            p_c = r1 + r2
            q_c = -(r1 * r2)
            sig = f"GEN8::NT::REC2::{r1}_{r2}"
            fn_nm = f"gen8Rec_{tag}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Order-2 Recurrence Roots ({r1}, {r2})",
                    track="number_theory",
                    domain="combinatorics",
                    difficulty=4,
                    statement=f"a_0=2, a_1={p_c}, a_(k+2)={p_c}a_(k+1)+({q_c})a_k => a_n={r1}^n+{r2}^n",
                    lean_target=(
                        "import Mathlib.Tactic\n\n"
                        f"def {fn_nm} : Nat → Int\n"
                        f"  | 0 => 2\n"
                        f"  | 1 => {p_c}\n"
                        f"  | k + 2 => ({p_c} : Int) * {fn_nm} (k + 1) + ({q_c} : Int) * {fn_nm} k\n\n"
                        f"theorem gen8_rec2_{tag} (n : Nat) : {fn_nm} n = (({r1} : Int) ^ n) + (({r2} : Int) ^ n) := by sorry"
                    ),
                    source="generator:stage8_practice",
                )
            )
        elif family == "sym3_weighted":
            w = rng.randint(2, 7)
            sig = f"GEN8::ALG::SYM3W::{w}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Weighted Symmetric Bound (w={w})",
                    track="putnam_algebra",
                    domain="algebra_ineq",
                    difficulty=3,
                    statement=f"{3*w}*(a*b + b*c + c*a) <= {w}*(a + b + c)^2",
                    lean_target=f"import Mathlib.Tactic\n\ntheorem gen8_sym3_{tag} (a b c : ℝ) : {3*w} * (a * b + b * c + c * a) ≤ {w} * (a + b + c) ^ 2 := by sorry",
                    source="generator:stage8_practice",
                )
            )
        elif family == "quartic_amgm":
            w = rng.randint(1, 5)
            sig = f"GEN8::ALG::QUARTIC::{w}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Quartic AM-GM Scale (w={w})",
                    track="putnam_algebra",
                    domain="algebra_ineq",
                    difficulty=3,
                    statement=f"{2*w}*a^2*b^2 <= {w}*(a^4 + b^4)",
                    lean_target=f"import Mathlib.Tactic\n\ntheorem gen8_quartic_{tag} (a b : ℝ) : {2*w} * a ^ 2 * b ^ 2 ≤ {w} * (a ^ 4 + b ^ 4) := by sorry",
                    source="generator:stage8_practice",
                )
            )
        elif family == "sum_sq_4var":
            w = rng.randint(1, 4)
            sig = f"GEN8::ALG::CAUCHY4::{w}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"4-Variable Cauchy-Schwarz Sum Bound (w={w})",
                    track="putnam_algebra",
                    domain="algebra_ineq",
                    difficulty=4,
                    statement=f"{w}*(a + b + c + d)^2 <= {4*w}*(a^2 + b^2 + c^2 + d^2)",
                    lean_target=f"import Mathlib.Tactic\n\ntheorem gen8_cauchy4_{tag} (a b c d : ℝ) : {w} * (a + b + c + d) ^ 2 ≤ {4*w} * (a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2) := by sorry",
                    source="generator:stage8_practice",
                )
            )
        elif family == "skew_sos":
            p = rng.randint(2, 5)
            sig = f"GEN8::ALG::SKEW_SOS::{p}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Asymmetric Quadratic Coupling ({p}ab <= ...)",
                    track="putnam_algebra",
                    domain="algebra_ineq",
                    difficulty=2,
                    statement=f"{2*p}*a*b <= a^2 + {p*p}*b^2",
                    lean_target=f"import Mathlib.Tactic\n\ntheorem gen8_skew_{tag} (a b : ℝ) : {2*p} * a * b ≤ a ^ 2 + {p*p} * b ^ 2 := by sorry",
                    source="generator:stage8_practice",
                )
            )
        elif family == "exp_shifted":
            sh = rng.randint(1, 6)
            sig = f"GEN8::ANA::EXP_SHIFT::{sh}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Shifted Exponential Tangent (+{sh})",
                    track="analytic_calculus",
                    domain="riemann_hypothesis",
                    difficulty=2,
                    statement=f"(x + {sh}) + 1 <= Real.exp (x + {sh})",
                    lean_target=f"import Mathlib.Tactic\nimport Mathlib.Analysis.SpecialFunctions.Exp\n\ntheorem gen8_exp_{tag} (x : ℝ) : x + {sh + 1} ≤ Real.exp (x + {sh}) := by sorry",
                    source="generator:stage8_practice",
                )
            )
        elif family == "trig_scaled_vp":
            k = rng.randint(2, 5)
            sig = f"GEN8::ANA::VP_SCALE::{k}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Scaled Fejer Trig Kernel (k={k})",
                    track="analytic_calculus",
                    domain="riemann_hypothesis",
                    difficulty=3,
                    statement=f"0 <= {3*k} + {4*k}*Real.cos θ + {k}*Real.cos (2*θ)",
                    lean_target=f"import Mathlib.Tactic\nimport Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic\n\ntheorem gen8_vp_{tag} (θ : ℝ) : 0 ≤ {3*k} + {4*k} * Real.cos θ + {k} * Real.cos (2 * θ) := by sorry",
                    source="generator:stage8_practice",
                )
            )
        elif family == "hilbert_bound":
            c = rng.randint(1, 4)
            sig = f"GEN8::ANA::HILB_BND::{c}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Hilbert Triangle Norm Square (c={c})",
                    track="analytic_calculus",
                    domain="navier_stokes",
                    difficulty=4,
                    statement=f"{c}*||u + v||^2 <= {2*c}*||u||^2 + {2*c}*||v||^2",
                    lean_target=(
                        "import Mathlib.Tactic\nimport Mathlib.Analysis.InnerProductSpace.Basic\n\n"
                        "section\nvariable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]\n"
                        f"theorem gen8_hilb_{tag} (u v : E) : {c} * ‖u + v‖ ^ 2 ≤ {2*c} * ‖u‖ ^ 2 + {2*c} * ‖v‖ ^ 2 := by sorry\nend"
                    ),
                    source="generator:stage8_practice",
                )
            )
        elif family == "mod6_prod3":
            sh = rng.randint(0, 5)
            sig = f"GEN8::NT::MOD6_P3::{sh}"
            base = "n" if sh == 0 else f"(n + {sh})"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Triple Consecutive Mod 6 (shift={sh})",
                    track="number_theory",
                    domain="bsd",
                    difficulty=3,
                    statement=f"({base}*({base}+1)*({base}+2)) % 6 = 0",
                    lean_target=f"import Mathlib.Tactic\n\ntheorem gen8_mod6p3_{tag} (n : Int) : ({base} * ({base} + 1) * ({base} + 2)) % 6 = 0 := by sorry",
                    source="generator:stage8_practice",
                )
            )
        elif family == "mod2_shifted":
            sh = rng.randint(1, 9)
            sig = f"GEN8::NT::MOD2::{sh}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Shifted Consecutive Parity (s={sh})",
                    track="number_theory",
                    domain="number_theory",
                    difficulty=2,
                    statement=f"((n + {sh})*(n + {sh + 1})) % 2 = 0",
                    lean_target=f"import Mathlib.Tactic\n\ntheorem gen8_mod2_{tag} (n : Int) : ((n + {sh}) * (n + {sh + 1})) % 2 = 0 := by sorry",
                    source="generator:stage8_practice",
                )
            )
        elif family == "nat_exp_tower":
            k = rng.randint(2, 5)
            sig = f"GEN8::NT::EXP_TOWER::{k}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Exponential Growth Induction ({k}*n + 1 <= {k+1}^n)",
                    track="number_theory",
                    domain="combinatorics",
                    difficulty=3,
                    statement=f"{k}*n + 1 <= {k+1}^n for all Nat n",
                    lean_target=f"import Mathlib.Tactic\n\ntheorem gen8_tower_{tag} (n : Nat) : {k} * n + 1 ≤ {k + 1} ^ n := by sorry",
                    source="generator:stage8_practice",
                )
            )
        elif family == "cauchy_weighted_2d":
            p_w = rng.randint(1, 5)
            q_w = rng.randint(1, 5)
            sig = f"GEN8::ALG::CS2W::{p_w}_{q_w}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Weighted 2D Cauchy-Schwarz ({p_w},{q_w})",
                    track="putnam_algebra",
                    domain="algebra_ineq",
                    difficulty=3,
                    statement=f"({p_w}*a + {q_w}*b)^2 <= {p_w*p_w + q_w*q_w}*(a^2 + b^2)",
                    lean_target=(
                        "import Mathlib.Tactic\n\n"
                        f"theorem gen8_csw2_{tag} (a b : ℝ) : ({p_w} * a + {q_w} * b) ^ 2 ≤ ({p_w * p_w + q_w * q_w}) * (a ^ 2 + b ^ 2) := by sorry"
                    ),
                    source="generator:stage8_practice",
                )
            )
        elif family == "matrix2_det_trace":
            w = rng.randint(1, 6)
            sig = f"GEN8::ALG::MAT2DET::{w}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Symmetric 2x2 Det-Trace Inequality (w={w})",
                    track="putnam_algebra",
                    domain="algebra_ineq",
                    difficulty=4,
                    statement=f"{4*w}*(a*c - b^2) <= {w}*(a + c)^2",
                    lean_target=(
                        "import Mathlib.Tactic\n\n"
                        f"theorem gen8_mat2_{tag} (a b c : ℝ) : {4 * w} * (a * c - b ^ 2) ≤ {w} * (a + c) ^ 2 := by sorry"
                    ),
                    source="generator:stage8_practice",
                )
            )
        elif family == "pos_quad_div":
            w = rng.randint(1, 5)
            sig = f"GEN8::ALG::QUADDIV::{w}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Positive Rational AM-GM Square (w={w})",
                    track="putnam_algebra",
                    domain="algebra_ineq",
                    difficulty=4,
                    statement=f"0 < a, b -> {2*w}*a <= {w}*(a^2 / b + b)",
                    lean_target=(
                        "import Mathlib.Tactic\n\n"
                        f"theorem gen8_quaddiv_{tag} (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : {2 * w} * a ≤ {w} * (a ^ 2 / b + b) := by sorry"
                    ),
                    source="generator:stage8_practice",
                )
            )
        elif family == "log_scaled_tangent":
            a_sc = rng.randint(1, 4)
            w_sc = rng.randint(1, 4)
            sig = f"GEN8::ANA::LOGTAN::{a_sc}_{w_sc}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Scaled Log Tangent Bound (a={a_sc}, w={w_sc})",
                    track="analytic_calculus",
                    domain="riemann_hypothesis",
                    difficulty=3,
                    statement=f"0 < x -> {w_sc}*Real.log ({a_sc}*x) <= {w_sc}*({a_sc}*x - 1)",
                    lean_target=(
                        "import Mathlib.Tactic\nimport Mathlib.Analysis.SpecialFunctions.Log.Basic\n\n"
                        f"theorem gen8_logtan_{tag} (x : ℝ) (hx : 0 < x) : {w_sc} * Real.log ({a_sc} * x) ≤ {w_sc} * ({a_sc} * x - 1) := by sorry"
                    ),
                    source="generator:stage8_practice",
                )
            )
        elif family == "trig_cauchy_norm":
            c_sc = rng.randint(2, 6)
            sig = f"GEN8::ANA::TRIGCS::{c_sc}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Trigonometric Cauchy-Schwarz (k={c_sc})",
                    track="analytic_calculus",
                    domain="riemann_hypothesis",
                    difficulty=4,
                    statement=f"(Real.sin θ + {c_sc}*Real.cos θ)^2 <= {1 + c_sc*c_sc}",
                    lean_target=(
                        "import Mathlib.Tactic\nimport Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic\n\n"
                        f"theorem gen8_trigcs_{tag} (θ : ℝ) : (Real.sin θ + {c_sc} * Real.cos θ) ^ 2 ≤ {1 + c_sc * c_sc} := by sorry"
                    ),
                    source="generator:stage8_practice",
                )
            )
        elif family == "odd_sq_mod8":
            sh = rng.randint(0, 5)
            sig = f"GEN8::NT::ODD_MOD8::{sh}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Odd Square Congruence Mod 8 (shift={sh})",
                    track="number_theory",
                    domain="number_theory",
                    difficulty=3,
                    statement=f"((2*(n + {sh}) + 1)^2) % 8 = 1",
                    lean_target=(
                        "import Mathlib.Tactic\n\n"
                        f"theorem gen8_odd8_{tag} (n : Int) : ((2 * (n + {sh}) + 1) ^ 2) % 8 = 1 := by sorry"
                    ),
                    source="generator:stage8_practice",
                )
            )
        elif family == "sq_plus_mod4_obs":
            off = rng.choice((1, 2))
            sh = rng.randint(0, 4)
            sig = f"GEN8::NT::MOD4OBS::{off}_{sh}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title=f"Quadratic Modular Obstruction (+{off} mod 4)",
                    track="number_theory",
                    domain="bsd",
                    difficulty=3,
                    statement=f"((n + {sh})^2 + {off}) % 4 != 0",
                    lean_target=(
                        "import Mathlib.Tactic\n\n"
                        f"theorem gen8_mod4obs_{tag} (n : Int) : ((n + {sh}) ^ 2 + {off}) % 4 ≠ 0 := by sorry"
                    ),
                    source="generator:stage8_practice",
                )
            )
        elif family == "bool_res4":
            # Transitive 2-cut Boolean resolution
            sig = f"GEN8::NT::SAT4_{rng.randint(1, 9)}"
            out.append(
                PracticeCandidate(
                    signature=sig,
                    title="4-Literal Boolean Cut Chain",
                    track="number_theory",
                    domain="p_vs_np",
                    difficulty=2,
                    statement="(a v b) & (~a v c) & (~c v d) -> (b v d)",
                    lean_target=(
                        "import Mathlib.Tactic\n\n"
                        f"theorem gen8_sat4_{tag} (a b c d : Bool) : "
                        "(a = true ∨ b = true) → (a = false ∨ c = true) → (c = false ∨ d = true) → (b = true ∨ d = true) := by sorry"
                    ),
                    source="generator:stage8_practice",
                )
            )
    return out


def _resolve_researcher_llm() -> tuple[str, str, str, bool]:
    """Resolve frontier researcher endpoint (Runpod GLM-5.3 / Pod GPU when keyed, else local LLM)."""
    prover_url = (os.environ.get("MATH_WHIZ_RESEARCHER_URL") or os.environ.get("MATH_WHIZ_PROVER_URL") or "").strip().rstrip("/")
    prover_model = (os.environ.get("MATH_WHIZ_RESEARCHER_MODEL") or os.environ.get("MATH_WHIZ_PROVER_MODEL") or "").strip()
    api_key = (
        os.environ.get("MATH_WHIZ_PROVER_KEY")
        or os.environ.get("RUNPOD_API_KEY")
        or os.environ.get("MATH_WHIZ_LLM_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()
    local_url = os.environ.get("MATH_WHIZ_LLM_URL", "").strip().rstrip("/")
    local_model = resolve_local_math_model(local_url, os.environ.get("MATH_WHIZ_LLM_MODEL", "").strip())
    if prover_url and "api.runpod.ai" in prover_url and not api_key:
        url, model = local_url, local_model
    else:
        url = prover_url or local_url
        model = resolve_local_math_model(url, prover_model or local_model)
    is_local = is_local_llm_url(url)
    return url, model, api_key, is_local


def call_stage8_researcher_json(
    system: str,
    prompt: str,
    *,
    temperature: float = 0.35,
    timeout_s: float | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Call configured Stage 8 researcher LLM and parse strict JSON response safely."""
    base_url, model, api_key, is_local = _resolve_researcher_llm()
    if not base_url or not model:
        return None, ""
    if "api.runpod.ai" in base_url and not api_key:
        return None, model

    req_timeout = float(timeout_s) if timeout_s is not None else (60.0 if is_local else 90.0)
    eff_effort = (
        (os.environ.get("MATH_WHIZ_PROVER_REASONING_EFFORT") or "low").strip()
        if (not is_local and ("glm-5" in model.lower() or "b1dd8hy2hqo1nb" in base_url))
        else ""
    )
    endpoints_to_try: list[tuple[str, str, str, bool, str]] = [
        (base_url, model, api_key, is_local, eff_effort)
    ]
    local_url = os.environ.get("MATH_WHIZ_LLM_URL", "").strip().rstrip("/")
    local_model = resolve_local_math_model(local_url, os.environ.get("MATH_WHIZ_LLM_MODEL", "").strip())
    local_key = (os.environ.get("MATH_WHIZ_LLM_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    if local_url and local_model and (local_url != base_url or local_model != model):
        endpoints_to_try.append((local_url, local_model, local_key, is_local_llm_url(local_url), ""))

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]
    for cur_url, cur_mod, cur_key, cur_local, cur_effort in endpoints_to_try:
        res = post_chat_completions(
            base_url=cur_url,
            model=cur_mod,
            api_key=cur_key,
            temperature=float(temperature),
            max_tokens=700 if cur_local else 4096,
            json_mode=True,
            reasoning_effort=cur_effort,
            timeout_s=req_timeout,
            messages=messages,
        )
        if not res["ok"]:
            continue
        parsed = _extract_json_object(str(res["text"] or ""))
        if parsed is not None:
            return parsed, cur_mod
    return None, model


def compute_stage8_adaptive_difficulty(
    store: ExperienceStore,
    *,
    window: int = 24,
) -> dict[str, Any]:
    """Compute Goldilocks adaptive difficulty (2..5) from rolling Stage 8 solve rate."""
    rows = store.fetch_stage8_queue(status="ALL", limit=max(30, int(window) * 4))
    resolved = [r for r in rows if str(r.get("status") or "") in ("PROVED", "DEFERRED")][: max(4, int(window))]
    sample_n = len(resolved)
    proved_n = sum(1 for r in resolved if str(r.get("status") or "") == "PROVED")
    pass_rate = round(proved_n / sample_n, 4) if sample_n > 0 else 0.5
    if sample_n < 4:
        target_diff, band = 3, "warmup_balanced"
    elif pass_rate < 0.35:
        target_diff, band = 2, "remediate_easy"
    elif pass_rate < 0.50:
        target_diff, band = 3, "step_up_bridge"
    elif pass_rate <= 0.72:
        target_diff, band = 4, "goldilocks_sweet_spot"
    else:
        target_diff, band = 5, "frontier_push"
    return {
        "target_difficulty": target_diff,
        "band": band,
        "pass_rate": pass_rate,
        "proved": proved_n,
        "sample_size": sample_n,
    }


def _propose_llm_conjectures(
    max_count: int = 2,
    *,
    avoid_families: Sequence[str] = (),
    focus_topic: str = "",
    target_difficulty: int = 4,
) -> list[PracticeCandidate]:
    """Ask the configured LLM (Runpod GLM-5.3 / Pod GPU / local Ollama) to synthesize novel Lean 4 conjectures."""
    if max_count <= 0:
        return []
    diff_clamped = max(1, min(5, int(target_difficulty)))
    avoid_block = ""
    if avoid_families:
        avoid_lines = "\n".join(f"  - {ex[:140]}" for ex in avoid_families[:8])
        avoid_block = (
            "\nOVER-SATURATED FAMILIES (STRICTLY FORBIDDEN — do NOT emit coefficient scalings, sign flips, or renamings of these):\n"
            f"{avoid_lines}\n"
        )
    topic_hint = f"\nPreferred frontier topic for this round: {focus_topic}.\n" if focus_topic else ""
    if diff_clamped <= 2:
        depth_spec = (
            "Target approachable intermediate Mathlib v4.36.0 bridge lemmas (Difficulty 2/5) solvable cleanly in 1–4 tactics "
            "(`nlinarith`, `positivity`, `ring`, `omega`, `norm_num`, `Finset.sum` monotonicity, basic `Real.exp`/`sq` bounds). "
            "Keep statements clean and concrete so they build stepping stones toward harder theorems."
        )
    elif diff_clamped == 3:
        depth_spec = (
            "Target structured Putnam warmup / Olympiad theorems (Difficulty 3/5): symmetric inequalities, Finset Cauchy-Schwarz, "
            "modular divisibility (`ZMod`, `% m`), elementary `Real.log`/`Real.exp` inequalities, and 2D Euclidean coordinate identities."
        )
    else:
        depth_spec = (
            "Target Millennium-adjacent / Putnam / FormalConjectures depth rather than toy 2- or 3-variable quadratics:\n"
            "- `Finset.sum` / `Fin n` Cauchy-Schwarz, discrete energy, Turan / pigeonhole bounds\n"
            "- `SimpleGraph V` [Fintype V] [DecidableRel G.Adj] or `Matrix n n ℝ` PosDef / PosSemidef / trace spectral gap inequalities\n"
            "- `InnerProductSpace ℝ E` / `IsSelfAdjoint` / `ContractingWith` operator & fixed-point bounds\n"
            "- `Nat.Prime` / `ZMod p` / Erdős-style bounded or modular obstructions (`≠`, `∣`, `% m`)\n"
            "- `Filter.Tendsto`, `HasSum`, `HasDerivAt`, `DifferentiableAt ℂ`, `Real.log`, `Real.exp` inequalities\n"
            "- `EuclideanGeometry` / `EuclideanSpace ℝ (Fin 2)` metric, triangle (`∠`), `midpoint`, `AffineSubspace.perpBisector`, or `Sphere` theorems (`import Mathlib`)"
        )
    prompt = (
        f"Propose {max_count} GENUINELY NOVEL, mathematically TRUE, non-trivial Lean 4.36 Mathlib theorems ending with `:= by sorry`.\n"
        + depth_spec
        + "\nKeep every type/symbol strictly valid in Mathlib v4.36.0 (`ℝ`, `ℤ`, `ℕ`, `ℂ`). NO custom undefined helpers, NO `sorry` inside types, NO `x = x`.\n"
        + avoid_block
        + topic_hint
        + "\nReturn strict JSON ONLY: "
        '{"conjectures": [{"title": "...", "track": "putnam_algebra|analytic_calculus|number_theory|euclidean_geometry|open_conjecture_queue", '
        f'"domain": "algebra_ineq|number_theory|analytic_limits|euclidean_geometry|yang_mills|navier_stokes|riemann_hypothesis|bsd|p_vs_np", "difficulty": {diff_clamped}, '
        '"lean_target": "import Mathlib.Tactic\\n\\ntheorem llm_conj_1 ... := by sorry"}]}'
    )
    parsed, model = call_stage8_researcher_json(
        "You are a research mathematician & Lean 4 Mathlib conjecture proposer.",
        prompt,
        temperature=0.45,
    )
    if not parsed or not model:
        return []

    out: list[PracticeCandidate] = []
    items = parsed.get("conjectures") or ([parsed] if "lean_target" in parsed else [])
    for item in items[:max_count]:
        tgt = str(item.get("lean_target") or "").strip()
        if "theorem " not in tgt:
            continue
        tgt = re.sub(r"\b(abs|Real\.exp|Real\.log|Real\.sin|Real\.cos|Real\.sqrt)\(", r"\1 (", tgt)
        if ":= by" not in tgt:
            tgt = tgt.rstrip() + " := by sorry"
        elif not tgt.rstrip().endswith("sorry"):
            tgt = re.sub(r":=\s*by\b.*$", ":= by sorry", tgt, flags=re.DOTALL)
        if "import " not in tgt:
            tgt = "import Mathlib.Tactic\n\n" + tgt
        # Assign unique theorem name to avoid collisions
        uniq = uuid.uuid4().hex[:6]
        tgt = re.sub(r"\btheorem\s+([A-Za-z_][A-Za-z0-9_.']*)", rf"theorem \1_{uniq}", tgt, count=1)
        body_sig = re.sub(r"\btheorem\s+[A-Za-z0-9_.']+", "theorem _", tgt)
        sig = f"LLM8::{hashlib.md5(body_sig.encode('utf-8')).hexdigest()[:12]}"
        trk = str(item.get("track") or "putnam_algebra")
        if trk not in ("putnam_algebra", "analytic_calculus", "number_theory", "euclidean_geometry", "open_conjecture_queue"):
            trk = "putnam_algebra"
        out.append(
            PracticeCandidate(
                signature=sig,
                title=str(item.get("title") or "LLM Proposed Conjecture")[:70],
                track=trk,
                domain=str(item.get("domain") or "open_research")[:40],
                difficulty=max(1, min(5, int(item.get("difficulty") or 4))),
                statement=tgt.splitlines()[-1][:140],
                lean_target=tgt,
                source=f"llm_proposer:{model}",
            )
        )
    return out


def generate_stage8_practice_batch(
    store: ExperienceStore,
    *,
    count: int = 4,
    use_llm: bool = True,
    seed: int | None = None,
    max_llm_per_family: int = 3,
    max_gen_per_family: int = 3,
) -> dict[str, Any]:
    """Generate fresh, counterexample-screened & novelty-gated Stage 8 practice targets."""
    t0 = time.perf_counter()
    rng = random.Random(seed if seed is not None else int(time.time() * 1000) & 0xFFFFFFFF)
    target_n = max(1, min(20, int(count)))

    existing_rows = store.fetch_stage8_queue(status="ALL", limit=5000)
    existing_sigs = {r["signature"] for r in existing_rows}
    family_counts: collections.Counter[str] = collections.Counter()
    family_samples: dict[str, str] = {}
    for row in existing_rows:
        fam = _normalize_lean_skeleton(row.get("lean_target") or "", semantic_family=True)
        if fam:
            family_counts[fam] += 1
            family_samples.setdefault(fam, str(row.get("statement") or row.get("lean_target") or "")[:140])

    saturated_examples = [
        family_samples[fam]
        for fam, cnt in family_counts.most_common(8)
        if cnt >= max_llm_per_family and fam in family_samples
    ]
    focus_topics = (
        "Euclidean & 2D Coordinate Geometry (`EuclideanSpace ℝ (Fin 2)`, `dist`, `midpoint`, `EuclideanGeometry`, `∠`, `Sphere`, `AffineSubspace.perpBisector`)",
        "arbitrary Finite SimpleGraph G Laplacian Dirichlet / degree spectral bounds (`SimpleGraph`, `Finset.sum`)",
        "Matrix PosDef / PosSemidef quadratic form & trace mass-gap bounds over `Fin n`",
        "Infinite series `HasSum` / `Filter.Tendsto` / `Real.log` & `HasFDerivAt` Hilbert bounds",
        "Erdős / Fermat / BSD modular obstructions (`ZMod p`, `Nat.Prime`, `Nat.Coprime`, `Finset` counting)",
        "Higher-degree / rational AM-GM / Cauchy-Schwarz inequalities over `Finset` or `0 < a` (`a^2/b + ...`)",
    )
    focus_topic = rng.choice(focus_topics)

    diff_info = compute_stage8_adaptive_difficulty(store)
    target_diff = int(diff_info["target_difficulty"])

    pool: list[PracticeCandidate] = []
    llm_proposed = 0
    _r_url, _r_model, _r_key, r_is_local = _resolve_researcher_llm()
    if use_llm:
        llm_quota = min(4 if not r_is_local else 2, target_n)
        propose_kwargs: dict[str, Any] = {
            "max_count": llm_quota,
            "avoid_families": saturated_examples,
            "focus_topic": focus_topic,
        }
        if "target_difficulty" in inspect.signature(_propose_llm_conjectures).parameters:
            propose_kwargs["target_difficulty"] = target_diff
        llm_cands = _propose_llm_conjectures(**propose_kwargs)
        llm_proposed = len(llm_cands)
        pool.extend(llm_cands)
    synth_cands = _synth_parametric_candidates(rng, max(target_n * 2, 8))
    synth_cands.sort(key=lambda c: abs(int(c.difficulty) - target_diff))
    pool.extend(synth_cands)

    enqueued_ids: list[int] = []
    enqueued_titles: list[str] = []
    falsified: list[dict[str, str]] = []
    novelty_rejected: list[dict[str, Any]] = []

    for cand in pool:
        if len(enqueued_ids) >= target_n:
            break
        if cand.signature in existing_sigs:
            continue
        cand_fam = _normalize_lean_skeleton(cand.lean_target, semantic_family=True)
        fam_cap = max_llm_per_family if str(cand.source).startswith("llm_proposer:") else max_gen_per_family
        if cand_fam and family_counts[cand_fam] >= fam_cap:
            novelty_rejected.append(
                {
                    "title": cand.title,
                    "source": cand.source,
                    "existing_in_family": int(family_counts[cand_fam]),
                    "reason": f"Saturated semantic family ({family_counts[cand_fam]} >= {fam_cap})",
                }
            )
            continue
        ok, reason = passes_numerical_falsifier(cand.lean_target, seed=rng.randint(1, 10000))
        if not ok:
            falsified.append({"title": cand.title, "source": cand.source, "reason": reason})
            continue
        row_id = store.enqueue_stage8_target(
            signature=cand.signature,
            title=cand.title,
            track=cand.track,
            domain=cand.domain,
            difficulty=cand.difficulty,
            statement=cand.statement,
            lean_target=cand.lean_target,
            is_external_open=False,
            source=cand.source,
        )
        existing_sigs.add(cand.signature)
        if cand_fam:
            family_counts[cand_fam] += 1
        enqueued_ids.append(row_id)
        enqueued_titles.append(cand.title)

    return {
        "requested": target_n,
        "enqueued": len(enqueued_ids),
        "queued_ids": enqueued_ids,
        "queued_titles": enqueued_titles,
        "llm_proposed": llm_proposed,
        "falsified_count": len(falsified),
        "falsified": falsified,
        "novelty_rejected_count": len(novelty_rejected),
        "novelty_rejected": novelty_rejected,
        "active_distinct_families": len(family_counts),
        "adaptive_difficulty": diff_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "queue_stats": store.get_stage8_queue_stats(),
    }
