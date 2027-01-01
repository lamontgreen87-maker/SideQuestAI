"""Iterative Freeform Lean 4 Tactic-Search & Mathlib Lemma Hint Prover.

Unlike Stage 4/7 domain templates, ``lean_prover`` accepts arbitrary standalone
``theorem <name> ... : <goal> := by`` declarations, searches multi-tactic candidate
trees (fast native Lean ``first | ...`` screen -> structural pre-tactics &
``sq_nonneg`` / ``Real.cos_two_mul`` / induction / mod-exhaustion decomposition ->
retrieved Mathlib lemma hints & optional LLM tactic proposals from compiler errors),
verifies every winning proof with zero ``sorry``, and persists SFT + DPO traces.
"""

from __future__ import annotations

import heapq
import inspect
import json
import re
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

from math_whiz.grad_mathlib import get_mathlib_lemma_index
from math_whiz.lean_kernel import (
    DEFAULT_LEAN_WORKSPACE,
    LeanVerifyResult,
    verify_lean_proof,
    verify_lean_proofs_grouped,
)
from math_whiz.llm_client import is_local_llm_url, post_chat_completions, resolve_local_math_model
from math_whiz.memory import ExperienceStore


class LeanTacticProposer(Protocol):
    """Protocol for pluggable tactic proposers reading theorem goals & Lean compiler errors."""

    def propose_tactics(
        self,
        header: str,
        *,
        retrieved_lemmas: Sequence[str] = (),
        prior_error: str | None = None,
    ) -> Sequence[tuple[str, str]]: ...


@dataclass(frozen=True)
class LeanProveResult:
    """Formal verification and trace receipt from the iterative Lean 4 tactic prover."""

    proved: bool
    theorem_name: str
    header: str
    winning_label: str | None
    winning_tactic: str | None
    full_lean_code: str
    retrieved_lemmas: tuple[str, ...]
    attempts: int
    rejected_tactics: tuple[tuple[str, str], ...] = ()
    error_summary: str | None = None
    elapsed_ms: float = 0.0


def _split_imports_and_header(lean_target: str) -> tuple[tuple[str, ...], str, str]:
    """Normalize a Lean 4 target (with or without ``:= by sorry``) into (imports, decl_header, thm_name)."""
    lines = [ln for ln in (lean_target or "").splitlines()]
    imports: list[str] = []
    body_lines: list[str] = []
    for ln in lines:
        if ln.strip().startswith("import "):
            imports.append(ln.strip())
        else:
            body_lines.append(ln)
    body = "\n".join(body_lines).strip()
    if "import Mathlib" in imports:
        pass
    else:
        if "import Mathlib.Tactic" not in imports:
            imports.append("import Mathlib.Tactic")
        if ("Real.sin" in body or "Real.cos" in body) and "import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic" not in imports:
            imports.append("import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic")
        if ("Real.sin" in body or "Real.cos" in body) and ("≤" in body or "<=" in body) and "import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds" not in imports:
            imports.append("import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds")
        if "Real.exp" in body and "import Mathlib.Analysis.SpecialFunctions.ExpDeriv" not in imports:
            imports.append("import Mathlib.Analysis.SpecialFunctions.ExpDeriv")
        if "Real.log" in body and "import Mathlib.Analysis.SpecialFunctions.Log.Basic" not in imports:
            imports.append("import Mathlib.Analysis.SpecialFunctions.Log.Basic")
        if ("inner" in body or "InnerProductSpace" in body) and "import Mathlib.Analysis.InnerProductSpace.Basic" not in imports:
            imports.append("import Mathlib.Analysis.InnerProductSpace.Basic")
        if ("ℂ" in body or "Complex." in body) and "import Mathlib.Analysis.Complex.Basic" not in imports:
            imports.append("import Mathlib.Analysis.Complex.Basic")
        if ("ℂ" in body or "Complex." in body) and "import Mathlib.Analysis.InnerProductSpace.PiL2" not in imports:
            imports.append("import Mathlib.Analysis.InnerProductSpace.PiL2")
        if "ConvexOn" in body and "import Mathlib.Analysis.Convex.Function" not in imports:
            imports.append("import Mathlib.Analysis.Convex.Function")
        if ("intervalIntegral" in body or "∫" in body) and "Measure" not in body and "import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic" not in imports:
            imports.append("import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic")
        if ("Measure" in body or "∂μ" in body) and "import Mathlib.MeasureTheory.Integral.Bochner.Basic" not in imports:
            imports.append("import Mathlib.MeasureTheory.Integral.Bochner.Basic")
        if "ContractingWith" in body and "import Mathlib.Topology.MetricSpace.Contracting" not in imports:
            imports.append("import Mathlib.Topology.MetricSpace.Contracting")
        if any(tok in body for tok in ("IsSelfAdjoint", "adjoint", "→L[ℝ]", "ContinuousLinearMap.id")) and "import Mathlib.Analysis.InnerProductSpace.Adjoint" not in imports:
            imports.append("import Mathlib.Analysis.InnerProductSpace.Adjoint")
        if any(tok in body for tok in ("HasFDerivAt", "innerSL")) and "import Mathlib.Analysis.InnerProductSpace.Calculus" not in imports:
            imports.append("import Mathlib.Analysis.InnerProductSpace.Calculus")
        if any(tok in body for tok in ("∮", "circleIntegral", "C(")) and "import Mathlib.Analysis.Complex.CauchyIntegral" not in imports:
            imports.append("import Mathlib.Analysis.Complex.CauchyIntegral")
        if "riemannZeta" in body and "import Mathlib.NumberTheory.LSeries.RiemannZeta" not in imports:
            imports.append("import Mathlib.NumberTheory.LSeries.RiemannZeta")
        if any(tok in body for tok in ("PosDef", "PosSemidef", "dotProduct")) and "import Mathlib.LinearAlgebra.Matrix.PosDef" not in imports:
            imports.append("import Mathlib.LinearAlgebra.Matrix.PosDef")
        if "SimpleGraph" in body and "import Mathlib.Combinatorics.SimpleGraph.Basic" not in imports:
            imports.append("import Mathlib.Combinatorics.SimpleGraph.Basic")
        if "WeierstrassCurve" in body and "import Mathlib.AlgebraicGeometry.EllipticCurve.Weierstrass" not in imports:
            imports.append("import Mathlib.AlgebraicGeometry.EllipticCurve.Weierstrass")
        if any(tok in body for tok in ("Nat.Prime", "Nat.Coprime")) and "import Mathlib.Data.Nat.Prime.Basic" not in imports:
            imports.append("import Mathlib.Data.Nat.Prime.Basic")
        if "Matrix" in body and "import Mathlib.LinearAlgebra.Matrix.Trace" not in imports:
            imports.append("import Mathlib.LinearAlgebra.Matrix.Trace")
        if "%" in body and "import Mathlib.Data.ZMod.Basic" not in imports:
            imports.append("import Mathlib.Data.ZMod.Basic")
        if any(tok in body for tok in ("EuclideanSpace", "EuclideanGeometry", "∠", "perpBisector", "Sphere", "Sbtw", "Wbtw", "Collinear", "segment", "orthogonalProjection", "inversion", "IsTangent", "Congruent", "Similar", "Cospherical", "circumcenter", "ninePointCircle", "altitudeFoot")):
            for geo_imp in (
                "import Mathlib.Geometry.Euclidean.Basic",
                "import Mathlib.Geometry.Euclidean.Triangle",
                "import Mathlib.Geometry.Euclidean.Angle.Unoriented.Affine",
                "import Mathlib.Geometry.Euclidean.Angle.Unoriented.RightAngle",
                "import Mathlib.Geometry.Euclidean.Angle.Unoriented.Projection",
                "import Mathlib.Geometry.Euclidean.Angle.Sphere",
                "import Mathlib.Geometry.Euclidean.Sphere.Power",
                "import Mathlib.Geometry.Euclidean.Sphere.Tangent",
                "import Mathlib.Geometry.Euclidean.Sphere.Ptolemy",
                "import Mathlib.Geometry.Euclidean.Inversion.Basic",
                "import Mathlib.Geometry.Euclidean.Congruence",
                "import Mathlib.Geometry.Euclidean.Similarity",
                "import Mathlib.Geometry.Euclidean.Circumcenter",
                "import Mathlib.Geometry.Euclidean.NinePointCircle",
                "import Mathlib.Geometry.Euclidean.Projection",
                "import Mathlib.Geometry.Euclidean.BritishFlag",
                "import Mathlib.Geometry.Euclidean.PerpBisector",
                "import Mathlib.LinearAlgebra.AffineSpace.Midpoint",
                "import Mathlib.Analysis.InnerProductSpace.PiL2",
                "import Mathlib.Analysis.Convex.Between",
                "import Mathlib.Analysis.Normed.Affine.Convex",
            ):
                if geo_imp not in imports:
                    imports.append(geo_imp)
        if "midpoint" in body and "import Mathlib.LinearAlgebra.AffineSpace.Midpoint" not in imports:
            imports.append("import Mathlib.LinearAlgebra.AffineSpace.Midpoint")
        if "convexHull" in body and "import Mathlib.Geometry.Convex.Hull" not in imports:
            imports.append("import Mathlib.Geometry.Convex.Hull")
        if any(tok in body for tok in ("Filter.Tendsto", "nhds", "atTop")) and "import Mathlib.Analysis.SpecificLimits.Basic" not in imports:
            imports.append("import Mathlib.Analysis.SpecificLimits.Basic")
        if any(tok in body for tok in ("HasSum", "∑'", "Summable", "tsum")) and "import Mathlib.Topology.Algebra.InfiniteSum.Real" not in imports:
            imports.append("import Mathlib.Topology.Algebra.InfiniteSum.Real")
        if any(tok in body for tok in ("HasDerivAt", "Differentiable", "deriv")):
            for cal_imp in (
                "import Mathlib.Analysis.Calculus.Deriv.Pow",
                "import Mathlib.Analysis.Calculus.Deriv.Add",
                "import Mathlib.Analysis.Calculus.Deriv.Mul",
                "import Mathlib.Analysis.Calculus.Deriv.MeanValue",
            ):
                if cal_imp not in imports:
                    imports.append(cal_imp)
            if ("Real.exp" in body or "Complex.exp" in body) and "import Mathlib.Analysis.SpecialFunctions.ExpDeriv" not in imports:
                imports.append("import Mathlib.Analysis.SpecialFunctions.ExpDeriv")
            if ("Real.sin" in body or "Real.cos" in body) and "import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv" not in imports:
                imports.append("import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv")

    # Normalize LLM/Python-style no-space calls like `abs(a + b)` -> `abs (a + b)` before parsing
    body = re.sub(r"\b(abs|Real\.exp|Real\.log|Real\.sin|Real\.cos|Real\.sqrt)\(", r"\1 (", body)

    # Strip trailing `:= by ...` / `:= sorry` ONLY after the last theorem/lemma declaration
    m_thm = None
    for m_cur in re.finditer(r"\b(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)\b", body):
        m_thm = m_cur
    if m_thm is not None:
        prefix = body[: m_thm.start()]
        tail = body[m_thm.start() :]
        tail = re.sub(r":=\s*by\b.*$", ":= by", tail, flags=re.DOTALL)
        tail = re.sub(r":=\s*sorry\s*$", ":= by", tail)
        if not tail.endswith(":= by"):
            if ":=" in tail:
                tail = re.sub(r":=.*$", ":= by", tail, flags=re.DOTALL)
            else:
                tail = tail.rstrip() + " := by"
        body = prefix + tail
        thm_name = m_thm.group(1)
    else:
        body = re.sub(r":=\s*by\b.*$", ":= by", body, flags=re.DOTALL)
        body = re.sub(r":=\s*sorry\s*$", ":= by", body)
        if not body.endswith(":= by"):
            body = re.sub(r":=.*$", ":= by", body, flags=re.DOTALL) if ":=" in body else (body.rstrip() + " := by")
        thm_name = "open_goal"
    return tuple(imports), body, thm_name


def _extract_cholesky_sos_witnesses(header: str) -> list[str]:
    """Compute exact rational LDL^T (Cholesky) SOS linear witnesses for PSD quadratic/biquadratic goals."""
    real_vars: list[str] = []
    for grp in re.findall(r"\(([^():]+):\s*(?:ℝ|Real)\)", header):
        for tok in grp.split():
            tok_c = tok.strip()
            if tok_c.isidentifier() and tok_c not in real_vars:
                real_vars.append(tok_c)
    if len(real_vars) < 2 or len(real_vars) > 6:
        return []

    body_no_by = re.sub(r":=\s*by\b.*$", "", header, flags=re.DOTALL).strip()
    depth = 0
    split_i = -1
    for i, ch in enumerate(body_no_by):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            split_i = i
    if split_i < 0:
        return []
    prop = body_no_by[split_i + 1 :].strip()
    if "→" in prop:
        prop = prop.split("→")[-1].strip()

    # Split top-level ≤ / <= / ≥ / >= outside parentheses
    rel_match: tuple[str, str, str] | None = None
    for op in ("≤", "<=", "≥", ">="):
        d = 0
        idx = 0
        while idx <= len(prop) - len(op):
            c = prop[idx]
            if c in "([":
                d += 1
            elif c in ")]":
                d = max(0, d - 1)
            elif d == 0 and prop.startswith(op, idx):
                lhs, rhs = prop[:idx].strip(), prop[idx + len(op) :].strip()
                if lhs and rhs:
                    rel_match = (lhs, op, rhs)
                    break
            idx += 1
        if rel_match is not None:
            break
    if rel_match is None:
        return []

    lhs_s, op_s, rhs_s = rel_match
    diff_raw = f"({rhs_s}) - ({lhs_s})" if op_s in ("≤", "<=") else f"({lhs_s}) - ({rhs_s})"
    if any(tok in diff_raw for tok in ("Real.", "/", "‖", "∑", "abs")):
        return []

    for _ in range(4):
        nxt = re.sub(r"\(([^():]+):\s*(?:ℝ|Real|Int|ℤ|Nat|ℕ|ℚ|Rat)\)", r"(\1)", diff_raw)
        if nxt == diff_raw:
            break
        diff_raw = nxt
    diff_raw = diff_raw.replace("−", "-").replace("^", "**")

    try:
        import math
        import sympy as sp
        from sympy.parsing.sympy_parser import parse_expr
        from math_whiz.sandbox import _PARSE_TRANSFORMS

        syms = [sp.Symbol(v, real=True) for v in real_vars]
        expr = sp.expand(parse_expr(diff_raw, local_dict={v: s for v, s in zip(real_vars, syms)}, transformations=_PARSE_TRANSFORMS))
        poly = sp.Poly(expr, *syms)
        if poly.is_zero:
            return []

        biquad = False
        tot_deg = poly.total_degree()
        if tot_deg == 4:
            # Check pure even exponents -> substitute x_i^2 = u_i
            if all(all(e % 2 == 0 for e in mon) for mon in poly.monoms()):
                u_syms = [sp.Symbol(f"_u_{i}", real=True) for i in range(len(syms))]
                expr_u = sum(
                    coeff * sp.Mul(*(u_syms[j] ** (mon[j] // 2) for j in range(len(syms))))
                    for mon, coeff in poly.terms()
                )
                poly_u = sp.Poly(sp.expand(expr_u), *u_syms)
                if poly_u.total_degree() <= 2:
                    poly = poly_u
                    biquad = True
                else:
                    return []
            else:
                return []
        elif tot_deg != 2:
            return []

        n = len(syms)
        has_lower = any(sum(mon) < 2 for mon in poly.monoms())
        m = n + 1 if has_lower else n
        mat: list[list[sp.Rational]] = [[sp.Rational(0) for _ in range(m)] for _ in range(m)]

        for mon, coeff in poly.terms():
            r_c = sp.Rational(coeff)
            deg = sum(mon)
            if deg == 2:
                nz = [(idx, pow_v) for idx, pow_v in enumerate(mon) if pow_v > 0]
                if len(nz) == 1 and nz[0][1] == 2:
                    mat[nz[0][0]][nz[0][0]] = r_c
                elif len(nz) == 2:
                    i0, i1 = nz[0][0], nz[1][0]
                    mat[i0][i1] = r_c / 2
                    mat[i1][i0] = r_c / 2
            elif deg == 1 and has_lower:
                idx = next(j for j, p in enumerate(mon) if p == 1)
                mat[idx][n] = r_c / 2
                mat[n][idx] = r_c / 2
            elif deg == 0 and has_lower:
                mat[n][n] = r_c

        # Exact rational LDL^T decomposition
        factors: list[list[sp.Rational]] = []
        for i in range(m):
            piv = mat[i][i]
            if piv < 0:
                return []
            if piv == 0:
                if any(mat[i][j] != 0 for j in range(i + 1, m)):
                    return []
                continue
            row = [sp.Rational(0)] * m
            row[i] = sp.Rational(1)
            for j in range(i + 1, m):
                row[j] = mat[i][j] / piv
            factors.append(row)
            for r in range(i + 1, m):
                for c in range(i + 1, m):
                    mat[r][c] -= mat[i][r] * mat[i][c] / piv

        witnesses: list[str] = []
        basis_names = [f"{v} ^ 2" if biquad else v for v in real_vars] + (["1"] if has_lower else [])
        for row in factors:
            if sum(1 for v in row if v != 0) < 2 and len(factors) <= 1:
                continue
            den_lcm = 1
            for w in row:
                if w != 0:
                    den_lcm = math.lcm(den_lcm, int(sp.fraction(w)[1]))
            ints = [int(w * den_lcm) for w in row]
            nz_ints = [abs(v) for v in ints if v != 0]
            if not nz_ints:
                continue
            g = math.gcd(*nz_ints)
            ints = [v // g for v in ints]
            first_nz = next(v for v in ints if v != 0)
            if first_nz < 0:
                ints = [-v for v in ints]
            parts: list[str] = []
            for idx, coef in enumerate(ints):
                if coef == 0:
                    continue
                bname = basis_names[idx]
                ac = abs(coef)
                term = f"{ac}" if bname == "1" else (bname if ac == 1 else f"{ac} * {bname}")
                if not parts:
                    parts.append(term if coef > 0 else f"-{term}")
                else:
                    parts.append(f"+ {term}" if coef > 0 else f"- {term}")
            if parts:
                witnesses.append(" ".join(parts))
        return witnesses[:8]
    except Exception:
        return []


def _extract_goal_witness_exprs(header: str) -> list[str]:
    """Extract likely non-negative expressions & variables from a Lean goal header."""
    real_vars: list[str] = []
    for grp in re.findall(r"\(([^():]+):\s*(?:ℝ|Real)\)", header):
        for tok in grp.split():
            tok_c = tok.strip()
            if tok_c.isidentifier() and tok_c not in real_vars:
                real_vars.append(tok_c)

    exprs: list[str] = _extract_cholesky_sos_witnesses(header)
    if "/" in header and len(real_vars) >= 2:
        # Rational cross-product & weighted Young witnesses FIRST so slices keep them
        if len(real_vars) == 4:
            a, b, x, y = real_vars[:4]
            exprs.extend([f"{a} * {y} - {b} * {x}", f"{a} * {x} - {b} * {y}", f"{a} * {b} - {x} * {y}"])
        elif len(real_vars) == 3:
            a, b, e = real_vars[:3]
            exprs.extend(
                [
                    f"2 * {e} * {a} - {b}",
                    f"2 * {a} * {e} - {b}",
                    f"2 * {e} * {b} - {a}",
                    f"2 * {b} * {e} - {a}",
                    f"{e} * {a} - {b}",
                ]
            )
    # Pairwise differences (crucial for 3-var/4-var Cauchy-Schwarz, Schur, AM-GM)
    for i, a in enumerate(real_vars[:4]):
        for b in real_vars[i + 1 : 4]:
            exprs.append(f"{a} - {b}")
    if "^ 4" in header or "^4" in header:
        for i, a in enumerate(real_vars[:3]):
            for b in real_vars[i + 1 : 3]:
                exprs.append(f"{a} ^ 2 - {b} ^ 2")
    for i, a in enumerate(real_vars[:4]):
        for b in real_vars[i + 1 : 4]:
            exprs.append(f"{a} + {b}")
    if len(real_vars) >= 3:
        exprs.append(" + ".join(real_vars[:4]))
    exprs.extend(real_vars[:3])
    if "Real.cos" in header:
        m = re.search(r"Real\.cos\s+([^\s()]+|\([^()]+\))", header)
        arg = m.group(1) if m else "θ"
        exprs.extend([f"1 + Real.cos {arg}", f"1 - Real.cos {arg}", f"2 + Real.cos {arg}"])
    if "Real.sin" in header and "Real.cos" not in header:
        m = re.search(r"Real\.sin\s+([^\s()]+|\([^()]+\))", header)
        arg = m.group(1) if m else "θ"
        exprs.append(f"Real.cos {arg}")
    return list(dict.fromkeys(exprs))[:16]


def _extract_int_mod_goal(header: str) -> tuple[str, int, str, str] | None:
    """Extract `(lhs_expr, modulus, rel_op, rhs_expr)` from a modular Int goal `(expr) % m = r` or `≠ r`."""
    m_mod = _extract_int_mod_modulus(header)
    if m_mod is None:
        return None
    # Split theorem body at top-level `:` before `:= by`
    body_no_by = re.sub(r":=\s*by\b.*$", "", header, flags=re.DOTALL).strip()
    depth = 0
    split_i = -1
    for i, ch in enumerate(body_no_by):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            split_i = i
    goal = body_no_by[split_i + 1 :].strip() if split_i >= 0 else ""
    mg = re.match(r"^(.*?)\s*%\s*(\d+)\s*(=|≠)\s*(.+)$", goal)
    if mg is None:
        return None
    lhs_e, mod_s, rel, rhs_e = mg.group(1).strip(), int(mg.group(2)), mg.group(3), mg.group(4).strip()
    if lhs_e.startswith("(") and lhs_e.endswith(")"):
        # Trim outer balanced parens only if they match end-to-end
        d = 0
        bal = True
        for j, c in enumerate(lhs_e):
            if c == "(":
                d += 1
            elif c == ")":
                d -= 1
                if d == 0 and j < len(lhs_e) - 1:
                    bal = False
                    break
        if bal:
            lhs_e = lhs_e[1:-1].strip()
    return lhs_e, mod_s, rel, rhs_e


def _build_zmod_expr(expr: str, int_vars: Sequence[str], mod_v: int) -> str:
    """Substitute integer variables `v` with fresh `ZMod` dummy params `z_<v>` for finite decide check."""
    out = expr
    for idx, v in enumerate(int_vars):
        out = re.sub(rf"\b{re.escape(v)}\b", f"z{idx}", out)
    return out


def _extract_nonneg_real_hyps(header: str) -> list[tuple[str, str]]:
    """Extract `(hyp_name, var_name)` pairs for `0 ≤ v`, `v ≥ 0`, or `0 < v` hypotheses."""
    out: list[tuple[str, str]] = []
    for m in re.finditer(r"\(([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^()]+)\)", header):
        hname, prop = m.group(1), " ".join(m.group(2).split())
        m1 = re.match(r"^0\s*(?:≤|<|<=)\s*([A-Za-z_][A-Za-z0-9_]*)$", prop)
        m2 = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:≥|>|>=)\s*0$", prop)
        var = m1.group(1) if m1 else (m2.group(1) if m2 else None)
        if var:
            out.append((hname, var))
    return out


def _extract_int_mod_modulus(header: str) -> int | None:
    m = re.search(r"%\s*(\d+)\s*(?:=|≠)|(\d+)\s*\*\s*\(", header)
    if m:
        val = int(m.group(1) or m.group(2))
        if 2 <= val <= 30:
            return val
    return None


def _build_candidate_tactics(
    header: str,
    retrieved_lemmas: Sequence[str],
) -> list[tuple[str, str]]:
    """Construct prioritized, goal-aware Lean 4 candidate tactic blocks."""
    core_fast: list[tuple[str, str]] = [
        ("norm_num", "  norm_num"),
        ("decide", "  decide"),
        ("ring", "  ring"),
        ("omega", "  omega"),
        ("simp_all", "  simp_all"),
        ("positivity", "  positivity"),
        ("linarith", "  linarith"),
        ("nlinarith", "  nlinarith"),
        ("gcongr_done", "  gcongr"),
        ("gcongr_linarith", "  gcongr <;> linarith"),
    ]
    domain_priority: list[tuple[str, str]] = []
    tail_general: list[tuple[str, str]] = [
        ("ring_nf_linarith", "  ring_nf\n  linarith"),
        ("ring_nf_nlinarith", "  ring_nf\n  nlinarith"),
        ("field_simp_ring", "  field_simp\n  ring"),
        ("intro_simp_all", "  intro h\n  simp_all"),
        ("intro_linarith", "  intro h\n  nlinarith"),
        ("intro_omega", "  intro h\n  omega"),
    ]

    # Trigonometric & InnerProduct lemmas
    if "Real.sin" in header or "Real.cos" in header:
        m_trig = re.search(r"(?:Real\.sin|Real\.cos)\s+([^\s()]+|\([^()]+\))", header)
        th = m_trig.group(1) if m_trig else "θ"
        domain_priority.extend(
            [
                ("trig_id_exact", f"  have h := Real.sin_sq_add_cos_sq {th}\n  nlinarith [sq_nonneg (Real.sin {th}), sq_nonneg (Real.cos {th})]"),
                ("cos2_id", f"  rw [Real.cos_two_mul]\n  nlinarith [sq_nonneg (1 + Real.cos {th}), sq_nonneg (2 + Real.cos {th}), Real.cos_le_one {th}, Real.neg_one_le_cos {th}]"),
                ("cos3_fejer_nlinarith", f"  (try rw [Real.cos_two_mul])\n  (try rw [Real.cos_three_mul])\n  nlinarith [mul_nonneg (sq_nonneg (Real.cos {th})) (sub_nonneg.mpr (Real.neg_one_le_cos {th})), sq_nonneg (Real.cos {th}), sq_nonneg (1 + Real.cos {th}), Real.cos_le_one {th}, Real.neg_one_le_cos {th}]"),
                ("trig_pythag_simp", f"  have h := Real.sin_sq_add_cos_sq {th}\n  linarith"),
            ]
        )

    if "Real.sin" in header and "Real.cos" not in header:
        m_sin = re.search(r"Real\.sin\s+([^\s()]+|\([^()]+\))", header)
        sx = m_sin.group(1) if m_sin else "x"
        nn_hyps_s = dict((v, h) for h, v in _extract_nonneg_real_hyps(header))
        sb = sx.strip("() ")
        if sb in nn_hyps_s:
            domain_priority.append(("sin_le_self", f"  exact Real.sin_le {nn_hyps_s[sb]}"))
            domain_priority.append(("sin_le_linarith", f"  linarith [Real.sin_le {nn_hyps_s[sb]}]"))

    if "Real.exp" in header or "Real.log" in header:
        m_exp = re.search(r"Real\.exp\s+([^\s()]+|\([^()]+\))", header)
        rv = re.findall(r"\(([^():]+):\s*(?:ℝ|Real)\)", header)
        vx = rv[0].split()[0].strip() if rv and rv[0].split() else "x"
        exp_arg = m_exp.group(1) if m_exp else vx
        nn_hyps = dict((v, h) for h, v in _extract_nonneg_real_hyps(header))
        domain_priority.extend(
            [
                ("exp_tangent", f"  linarith [Real.add_one_le_exp {exp_arg}]"),
                ("exp_pos_nlinarith", f"  nlinarith [Real.add_one_le_exp {exp_arg}, Real.exp_pos {exp_arg}]"),
                ("exp_gronwall_le_one", f"  have h1 : Real.exp {exp_arg} ≤ 1 := Real.exp_le_one_iff.mpr (by nlinarith)\n  nlinarith"),
                ("exp_le_exp_nlinarith", "  exact Real.exp_le_exp.mpr (by nlinarith)"),
            ]
        )
        _exp_le_hs = re.findall(r"\(([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:≤|<=)\s*([A-Za-z_][A-Za-z0-9_]*)\)", header)
        if nn_hyps and _exp_le_hs:
            _exp_wits = ", ".join(
                f"mul_nonneg {hn} (sub_nonneg.mpr {hl})"
                for hn in list(nn_hyps.values())[:3]
                for hl, _, _ in _exp_le_hs[:2]
            )
            domain_priority.append(("exp_le_exp_nonneg_nlin", f"  exact Real.exp_le_exp.mpr (by nlinarith [{_exp_wits}])"))
        if "Real.log" in header:
            m_log = re.search(r"Real\.log\s+([^\s()]+|\([^()]+\))", header)
            lx = (m_log.group(1) if m_log else vx).strip("() ")
            hlx = nn_hyps.get(lx)
            if hlx:
                domain_priority.extend(
                    [
                        ("log_lower_one_sub_inv", f"  simpa [one_div] using Real.one_sub_inv_le_log_of_pos {hlx}"),
                        ("log_upper_sub_one", f"  linarith [Real.log_le_sub_one_of_pos {hlx}]"),
                    ]
                )
            else:
                domain_priority.append(("log_tangent", f"  have hx : 0 < {vx} := by assumption\n  linarith [Real.log_le_sub_one_of_pos hx]"))
        # Taylor partial sum envelope for non-negative `exp_arg` (`Real.sum_le_exp_of_nonneg`)
        base_v = exp_arg.strip("() ")
        if base_v in nn_hyps:
            hx_name = nn_hyps[base_v]
            for deg_k in (3, 4, 5):
                domain_priority.append(
                    (
                        f"exp_taylor_{deg_k}",
                        f"  have h := Real.sum_le_exp_of_nonneg {hx_name} {deg_k}\n"
                        "  simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, zero_add] at h\n"
                        "  norm_num [Nat.factorial] at h\n"
                        "  linarith",
                    )
                )

    # Calculus: Convex Jensen midpoint / convex combinations & Definite Interval Integrals
    if "ConvexOn" in header:
        m_cv = re.search(r"\(([A-Za-z_][A-Za-z0-9_]*)\s*:\s*ConvexOn\b", header)
        if m_cv:
            hcv = m_cv.group(1)
            domain_priority.extend(
                [
                    ("convex_midpoint_univ", f"  exact {hcv}.2 (Set.mem_univ _) (Set.mem_univ _) (by norm_num) (by norm_num) (by norm_num)"),
                    ("convex_apply", f"  exact {hcv}.2 (by simp) (by simp) (by positivity) (by positivity) (by norm_num)"),
                ]
            )

    if "intervalIntegral" in header or "∫" in header:
        m_hab = re.search(r"\(([A-Za-z_][A-Za-z0-9_]*)\s*:\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:≤|<=)\s*[A-Za-z_][A-Za-z0-9_]*\)", header)
        m_fnn = re.search(r"\(([A-Za-z_][A-Za-z0-9_]*)\s*:\s*∀\s*[A-Za-z_][^,]*,\s*0\s*(?:≤|<=)\s*[^()]+\)", header)
        if m_hab and m_fnn:
            domain_priority.append(("integral_nonneg_hyp", f"  exact intervalIntegral.integral_nonneg {m_hab.group(1)} (fun x _ => {m_fnn.group(1)} x)"))
        elif m_hab:
            domain_priority.append(("integral_nonneg_pos", f"  exact intervalIntegral.integral_nonneg {m_hab.group(1)} (fun _ _ => by positivity)"))

    # Complex analysis: triangle inequality & InnerProductSpace parallelogram identity
    if "ℂ" in header or "Complex." in header:
        c_vars: list[str] = []
        for grp in re.findall(r"\(([^():]+):\s*(?:ℂ|Complex)\)", header):
            c_vars.extend(tok.strip() for tok in grp.split() if tok.strip().isidentifier())
        c1 = c_vars[0] if c_vars else "z"
        c2 = c_vars[1] if len(c_vars) >= 2 else "w"
        domain_priority.extend(
            [
                ("complex_norm_triangle", f"  exact norm_add_le {c1} {c2}"),
                ("complex_parallelogram", f"  have h1 := norm_add_sq_real {c1} {c2}\n  have h2 := norm_sub_sq_real {c1} {c2}\n  linarith"),
                ("complex_norm_sq", f"  nlinarith [sq_nonneg ‖{c1}‖, sq_nonneg ‖{c2}‖]"),
            ]
        )

    # Finite sums (`Finset.sum` / `∑`): Cauchy-Schwarz, triangle inequality, card CS, range induction
    if "Finset." in header or "∑" in header:
        domain_priority.extend(
            [
                ("finset_cauchy_schwarz", "  exact Finset.sum_mul_sq_le_sq_mul_sq _ _ _"),
                ("finset_card_cs_left", "  simpa using Finset.sum_mul_sq_le_sq_mul_sq _ (fun _ => (1 : ℝ)) _"),
                ("finset_card_cs_right", "  simpa using Finset.sum_mul_sq_le_sq_mul_sq _ _ (fun _ => (1 : ℝ))"),
                ("finset_abs_sum_le", "  exact Finset.abs_sum_le_sum_abs _ _"),
                ("finset_sum_nonneg_sq", "  exact Finset.sum_nonneg (fun _ _ => sq_nonneg _)"),
                ("finset_sum_nonneg_pos", "  exact Finset.sum_nonneg (fun _ _ => by positivity)"),
                ("finset_sum_le_sum", "  exact Finset.sum_le_sum (fun _ _ => by nlinarith)"),
            ]
        )
        m_nat_r = re.search(r"\(([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:ℕ|Nat)\)", header)
        if m_nat_r and "Finset.range" in header:
            nv = m_nat_r.group(1)
            domain_priority.extend(
                [
                    (
                        f"finset_range_ind_{nv}_lin",
                        f"  induction {nv} with\n  | zero => (simp; done)\n  | succ k ih => (rw [Finset.sum_range_succ]; linarith)",
                    ),
                    (
                        f"finset_range_ind_{nv}_nlin",
                        f"  induction {nv} with\n  | zero => (simp; done)\n  | succ k ih => (rw [Finset.sum_range_succ]; nlinarith)",
                    ),
                ]
            )

    # Exact SymPy Cholesky / LDL^T SOS witness discharge (asymmetric & multi-var PSD forms)
    cholesky_wits = _extract_cholesky_sos_witnesses(header)
    if cholesky_wits:
        chol_sq = ", ".join(f"sq_nonneg ({w})" for w in cholesky_wits)
        domain_priority.append(("cholesky_sos_nlinarith", f"  nlinarith [{chol_sq}]"))

    # Infinite Limits, Series (`Filter.Tendsto`, `HasSum`, `Summable`, `tsum`)
    if "Filter.Tendsto" in header:
        m_nhds = re.search(r"nhds\s+\(?\s*([0-9]+(?:\s*/\s*[0-9]+)?)\s*\)?", header)
        if m_nhds:
            lim_v = m_nhds.group(1).strip()
            m_num_div = re.search(r"\+\s*\(?\s*([0-9]+)\s*(?::\s*ℝ)?\s*\)?\s*/", header)
            if m_num_div:
                a_num = m_num_div.group(1)
                domain_priority.append(
                    (
                        "tendsto_const_add_scaled_div",
                        f"  simpa [div_eq_mul_inv] using (tendsto_one_div_add_atTop_nhds_zero_nat.const_mul ({a_num} : ℝ)).const_add ({lim_v} : ℝ)",
                    )
                )
            domain_priority.append(
                (
                    "tendsto_const_add_one_div",
                    f"  simpa using Filter.Tendsto.const_add ({lim_v} : ℝ) tendsto_one_div_add_atTop_nhds_zero_nat",
                )
            )
            for m_rat in re.finditer(r"\(\s*\(?\s*([0-9]+)\s*(?::\s*ℝ)?\s*\)?\s*/\s*([0-9]+)\s*\)\s*\^", header):
                r_expr = f"({m_rat.group(1)} : ℝ) / {m_rat.group(2)}"
                domain_priority.append(
                    (
                        f"tendsto_const_add_pow_{m_rat.group(1)}_{m_rat.group(2)}",
                        f"  simpa using Filter.Tendsto.const_add ({lim_v} : ℝ) (tendsto_pow_atTop_nhds_zero_of_lt_one (r := {r_expr}) (by norm_num) (by norm_num))",
                    )
                )
        for m_rat in re.finditer(r"\(\s*\(?\s*([0-9]+)\s*(?::\s*ℝ)?\s*\)?\s*/\s*([0-9]+)\s*\)\s*\^", header):
            r_expr = f"({m_rat.group(1)} : ℝ) / {m_rat.group(2)}"
            domain_priority.append(
                (
                    f"tendsto_pow_lt_one_{m_rat.group(1)}_{m_rat.group(2)}",
                    f"  exact tendsto_pow_atTop_nhds_zero_of_lt_one (r := {r_expr}) (by norm_num) (by norm_num)",
                )
            )
        if "+" in header and "/" in header:
            domain_priority.append(("tendsto_one_div_add_zero", "  exact tendsto_one_div_add_atTop_nhds_zero_nat"))
        domain_priority.append(("tendsto_inv_zero", "  exact tendsto_inv_atTop_zero"))

    if "Summable" in header:
        domain_priority.append(("summable_geom_lt_one", "  exact summable_geometric_of_lt_one (by norm_num) (by norm_num)"))

    if "∑'" in header or "tsum" in header:
        domain_priority.extend(
            [
                (
                    "tsum_add_geom_lt_one",
                    "  rw [Summable.tsum_add (summable_geometric_of_lt_one (by norm_num) (by norm_num)) (summable_geometric_of_lt_one (by norm_num) (by norm_num)), tsum_geometric_of_lt_one (by norm_num) (by norm_num), tsum_geometric_of_lt_one (by norm_num) (by norm_num)]\n  norm_num",
                ),
                ("tsum_mul_geom_lt_one", "  rw [tsum_mul_left, tsum_geometric_of_lt_one (by norm_num) (by norm_num)]\n  norm_num"),
                ("tsum_geom_lt_one", "  rw [tsum_geometric_of_lt_one (by norm_num) (by norm_num)]\n  norm_num"),
            ]
        )

    if "HasSum" in header:
        for m_rat in re.finditer(r"\(\s*\(?\s*([0-9]+)\s*(?::\s*ℝ)?\s*\)?\s*/\s*([0-9]+)\s*\)\s*\^", header):
            r_expr = f"({m_rat.group(1)} : ℝ) / {m_rat.group(2)}"
            m_coef = re.search(r"\(?\s*([0-9]+)\s*(?::\s*ℝ)?\s*\)?\s*\*\s*\(\s*\(?\s*" + re.escape(m_rat.group(1)), header)
            if m_coef:
                c_val = m_coef.group(1)
                domain_priority.append(
                    (
                        f"hasSum_scaled_{c_val}_{m_rat.group(1)}_{m_rat.group(2)}",
                        f"  have _h_gs := (hasSum_geometric_of_lt_one (r := {r_expr}) (by norm_num) (by norm_num)).mul_left ({c_val} : ℝ)\n  convert _h_gs using 1\n  norm_num",
                    )
                )
            domain_priority.append(
                (
                    f"hasSum_geom_{m_rat.group(1)}_{m_rat.group(2)}",
                    f"  have _h_gs := hasSum_geometric_of_lt_one (r := {r_expr}) (by norm_num) (by norm_num)\n  convert _h_gs using 1\n  norm_num",
                )
            )

    # Continuous & Complex Calculus (`HasDerivAt`, `DifferentiableAt`, `deriv`, MVT)
    if any(tok in header for tok in ("HasDerivAt", "Differentiable", "deriv")):
        domain_priority.extend(
            [
                ("calculus_fun_prop", "  fun_prop"),
                ("calculus_mvt_mono", "  intros\n  apply monotone_of_deriv_nonneg <;> assumption"),
                ("calculus_mvt_anti", "  intros\n  apply antitone_of_deriv_nonpos <;> assumption"),
                ("calculus_exp_le", "  exact Real.exp_le_exp.mpr (by linarith)"),
            ]
        )
        _hdr_noby = re.sub(r":=\s*by\b.*$", "", header, flags=re.DOTALL).strip()
        m_pt = re.search(r"\bHasDerivAt\b.*?\s([A-Za-z_][A-Za-z0-9_]*)\s*$", _hdr_noby)
        pt = m_pt.group(1) if m_pt else "x"
        for m_exp_c in re.finditer(r"Real\.exp\s*\(\s*([0-9]+)\s*\*", header):
            c_e = m_exp_c.group(1)
            domain_priority.append(("hasDerivAt_exp_mul", f"  simpa [mul_comm] using ((hasDerivAt_id {pt}).const_mul ({c_e} : ℝ)).exp"))
        for m_sin_c in re.finditer(r"Real\.sin\s*\(\s*([0-9]+)\s*\*", header):
            c_s = m_sin_c.group(1)
            domain_priority.append(("hasDerivAt_sin_mul", f"  simpa [mul_comm] using ((hasDerivAt_id {pt}).const_mul ({c_s} : ℝ)).sin"))
        for m_cos_c in re.finditer(r"Real\.cos\s*\(\s*([0-9]+)\s*\*", header):
            c_c = m_cos_c.group(1)
            domain_priority.append(("hasDerivAt_cos_mul", f"  simpa [mul_comm] using ((hasDerivAt_id {pt}).const_mul ({c_c} : ℝ)).cos"))
        m_pw = re.search(r"\^\s*([0-9]+)", header)
        m_lin = re.search(r"\+\s*([0-9]+)\s*\*\s*[A-Za-z_]", header)
        if m_pw and m_lin:
            domain_priority.append(
                (
                    "hasDerivAt_pow_add_mul",
                    f"  simpa using ((hasDerivAt_pow {m_pw.group(1)} {pt}).fun_add ((hasDerivAt_id {pt}).const_mul ({m_lin.group(1)} : ℝ)))",
                )
            )
        elif m_pw:
            domain_priority.append(("hasDerivAt_pow", f"  simpa using (hasDerivAt_pow {m_pw.group(1)} {pt})"))

    # Primes & Divisibility (`Nat.Prime`, `Nat.Coprime`, `∣`)
    if "Nat.Prime" in header or "Nat.Coprime" in header or "∣" in header:
        m_pr = re.search(r"\(([A-Za-z_][A-Za-z0-9_]*)\s*:\s*Nat\.Prime\b", header)
        if m_pr:
            hp = m_pr.group(1)
            domain_priority.append(("prime_two_le", f"  exact {hp}.two_le"))
            m_nd = re.search(r"\(([A-Za-z_][A-Za-z0-9_]*)\s*:\s*¬\s*[^()]+\)", header)
            if m_nd:
                domain_priority.append(("prime_coprime_not_dvd", f"  exact {hp}.coprime_iff_not_dvd.mpr {m_nd.group(1)}"))
            m_dv = re.search(r"\(([A-Za-z_][A-Za-z0-9_]*)\s*:\s*[^()]*∣[^()]*\)", header)
            if m_dv:
                hdv = m_dv.group(1)
                domain_priority.extend(
                    [
                        ("prime_dvd_sq", f"  rw [sq] at {hdv}\n  rcases {hp}.dvd_mul.mp {hdv} with h1 | h1 <;> exact h1"),
                        ("prime_dvd_mul", f"  exact {hp}.dvd_mul.mp {hdv}"),
                    ]
                )

    # Matrices & Gram trace quadratic forms
    if "Matrix" in header:
        domain_priority.extend(
            [
                ("matrix_gram_trace_nonneg", "  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]\n  exact Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => mul_self_nonneg _))"),
                ("matrix_trace_nonneg_pos", "  simp only [Matrix.trace, Matrix.diag]\n  exact Finset.sum_nonneg (fun _ _ => by positivity)"),
            ]
        )

    if "inner" in header or "InnerProductSpace" in header:
        m_ip_ty = re.search(r"\[InnerProductSpace\s+[^\]]*\s+([A-Za-z_][A-Za-z0-9_]*)\]", header)
        found_ip: list[str] = []
        if m_ip_ty:
            ty_name = m_ip_ty.group(1)
            for grp in re.findall(rf"\(([^():]+):\s*{re.escape(ty_name)}\)", header):
                found_ip.extend(tok.strip() for tok in grp.split() if tok.strip().isidentifier())
        if len(found_ip) >= 2:
            iu, iv = found_ip[0], found_ip[1]
            domain_priority.extend(
                [
                    ("inner_both_sq", f"  have h1 := norm_add_sq_real {iu} {iv}\n  have h2 := norm_sub_sq_real {iu} {iv}\n  linarith"),
                    (
                        "inner_both_sq_nlinarith",
                        f"  have h1 := norm_add_sq_real {iu} {iv}\n"
                        f"  have h2 := norm_sub_sq_real {iu} {iv}\n"
                        f"  have h3 : 0 ≤ ‖{iu} - {iv}‖ ^ 2 := sq_nonneg _\n"
                        f"  have h4 : 0 ≤ ‖{iu} + {iv}‖ ^ 2 := sq_nonneg _\n"
                        "  nlinarith",
                    ),
                    ("inner_sub_sq", f"  have h0 : 0 ≤ ‖{iu} - {iv}‖ ^ 2 := sq_nonneg _\n  have h1 := norm_sub_sq_real {iu} {iv}\n  nlinarith"),
                    ("inner_add_sq", f"  have h0 : 0 ≤ ‖{iu} + {iv}‖ ^ 2 := sq_nonneg _\n  have h1 := norm_add_sq_real {iu} {iv}\n  nlinarith"),
                ]
            )

    if "abs " in header or "|" in header:
        domain_priority.extend(
            [
                ("abs_add_le", "  exact abs_add_le _ _"),
                ("abs_sub_le", "  exact abs_sub_le _ _ _"),
                ("abs_le_linarith", "  simp only [abs_le]\n  constructor <;> linarith"),
            ]
        )
        _abs_real_vars: list[str] = []
        for _grp in re.findall(r"\(([^():]+):\s*(?:ℝ|Real)\)", header):
            _abs_real_vars.extend(tok.strip() for tok in _grp.split() if tok.strip().isidentifier())
        _abs_nn = _extract_nonneg_real_hyps(header)
        _abs_nn_vars = [v for _, v in _abs_nn]
        _abs_free = [v for v in _abs_real_vars if v not in _abs_nn_vars]
        if _abs_real_vars:
            _sq_abs_w = ", ".join(f"sq_abs {v}" for v in _abs_real_vars[:6])
            domain_priority.append(("abs_mul_sq_abs_nlinarith", f"  (try rw [abs_mul])\n  nlinarith [{_sq_abs_w}]"))
        if len(_abs_nn) >= 2 and len(_abs_free) >= 2:
            _hm_name, _ = _abs_nn[0]
            _w_var = _abs_nn[1][1]
            _fa, _fb = _abs_free[0], _abs_free[1]
            for _tag_v, _lhs_abs, _rhs_abs in (("ba", _fb, _fa), ("ab", _fa, _fb)):
                domain_priority.append(
                    (
                        f"abs_virial_weighted_{_tag_v}",
                        f"  (try rw [abs_mul])\n"
                        f"  have _hv : 0 ≤ {_hm_name.strip()} * (|{_lhs_abs}| - {_w_var} * |{_rhs_abs}|) ^ 2 := by positivity\n"
                        f"  simp only [sub_sq, mul_pow, sq_abs] at _hv\n"
                        f"  linarith",
                    )
                )

    # Euclidean, Metric, Affine & 2D Coordinate Geometry tactics
    if any(
        tok in header
        for tok in (
            "dist ",
            "Euclidean",
            "∠",
            "midpoint",
            "perpBisector",
            "Sphere",
            "power",
            "Collinear",
            "Sbtw",
            "Wbtw",
            "segment",
            "orthogonalProjection",
            "inversion",
            "IsTangent",
            "Congruent",
            "Similar",
            "Cospherical",
            "circumcenter",
            "ninePointCircle",
            "altitudeFoot",
        )
    ):
        eq_hyps: list[tuple[str, str]] = []
        _hdepth = 0
        _hstart = -1
        for _hi, _hch in enumerate(header):
            if _hch == "(":
                if _hdepth == 0:
                    _hstart = _hi + 1
                _hdepth += 1
            elif _hch == ")" and _hdepth > 0:
                _hdepth -= 1
                if _hdepth == 0 and _hstart >= 0:
                    _grp = header[_hstart:_hi]
                    _m_h = re.match(r"^\s*([^\s:(){}\[\]]+)\s*:\s*(.+)$", _grp, flags=re.DOTALL)
                    if _m_h:
                        eq_hyps.append((_m_h.group(1).strip(), " ".join(_m_h.group(2).split())))
                    _hstart = -1

        if "EuclideanSpace" in header:
            e2_vars: list[str] = []
            for grp in re.findall(r"\(([^():]+):\s*EuclideanSpace\s+ℝ\s*\(\s*Fin\s+2\s*\)\s*\)", header):
                e2_vars.extend(tok.strip() for tok in grp.split() if tok.strip().isidentifier())
            if len(e2_vars) >= 2:
                v0, v1 = e2_vars[0], e2_vars[1]
                domain_priority.append(
                    (
                        "coord2d_cauchy_schwarz",
                        f"  simp [EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two]\n"
                        f"  nlinarith [sq_nonneg ({v0} 0 * {v1} 1 - {v0} 1 * {v1} 0)]",
                    )
                )
            domain_priority.extend(
                [
                    (
                        "coord2d_dist_sq_simp",
                        "  simp [EuclideanSpace.dist_sq_eq, EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two, Real.dist_eq, sq_abs]",
                    ),
                    (
                        "coord2d_dist_sq_ring",
                        "  simp [EuclideanSpace.dist_sq_eq, EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two, Real.dist_eq, sq_abs] at *\n  ring",
                    ),
                    (
                        "coord2d_dist_sq_nlinarith",
                        "  simp [EuclideanSpace.dist_sq_eq, EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two, Real.dist_eq, sq_abs] at *\n  linarith",
                    ),
                    (
                        "coord2d_dist_sq_nlinarith_mul",
                        "  simp [EuclideanSpace.dist_sq_eq, EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two, Real.dist_eq, sq_abs] at *\n  nlinarith",
                    ),
                    (
                        "coord2d_midpoint_ring",
                        "  simp [EuclideanSpace.dist_sq_eq, EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two, Real.dist_eq, sq_abs, midpoint_eq_smul_add, invOf_eq_inv]\n  ring",
                    ),
                ]
            )
            for hn, hp in eq_hyps:
                if "=" in hp and not any(k in hp for k in ("0 =", "= 0", "dist ", "∠")):
                    domain_priority.append(
                        (
                            f"coord2d_vec_eq_{hn}",
                            f"  have _c0 := congrArg (fun v : EuclideanSpace ℝ (Fin 2) => v 0) {hn}\n"
                            f"  have _c1 := congrArg (fun v : EuclideanSpace ℝ (Fin 2) => v 1) {hn}\n"
                            f"  simp at _c0 _c1\n"
                            f"  simp [EuclideanSpace.dist_sq_eq, EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two, Real.dist_eq, sq_abs]\n"
                            f"  nlinarith",
                        )
                    )

        if "midpoint" in header and "dist " in header:
            domain_priority.extend(
                [
                    (
                        "geom_midpoint_dist_half",
                        "  rw [dist_eq_norm_sub, left_sub_midpoint, norm_smul, Real.norm_of_nonneg (by norm_num), dist_eq_norm_sub, invOf_eq_inv]\n  ring",
                    ),
                    (
                        "geom_midpoint_dist_vsub_half",
                        "  rw [dist_eq_norm_vsub, left_vsub_midpoint, norm_smul, Real.norm_of_nonneg (by norm_num), dist_eq_norm_vsub, invOf_eq_inv]\n  ring",
                    ),
                ]
            )

        if "dist " in header:
            domain_priority.extend(
                [
                    ("metric_triangle", "  exact dist_triangle _ _ _"),
                    ("metric_rev_triangle", "  exact abs_dist_sub_le _ _ _"),
                    ("metric_quad_left", "  exact (dist_triangle _ _ _).trans (add_le_add (dist_triangle _ _ _) le_rfl)"),
                    ("metric_quad_right", "  exact (dist_triangle _ _ _).trans (add_le_add le_rfl (dist_triangle _ _ _))"),
                    ("metric_triangle_scaled", "  exact mul_le_mul_of_nonneg_left (dist_triangle _ _ _) (by positivity)"),
                    ("metric_rev_triangle_scaled", "  exact mul_le_mul_of_nonneg_left (abs_dist_sub_le _ _ _) (by positivity)"),
                    ("metric_quad_left_scaled", "  exact mul_le_mul_of_nonneg_left ((dist_triangle _ _ _).trans (add_le_add (dist_triangle _ _ _) le_rfl)) (by positivity)"),
                    ("metric_quad_right_scaled", "  exact mul_le_mul_of_nonneg_left ((dist_triangle _ _ _).trans (add_le_add le_rfl (dist_triangle _ _ _))) (by positivity)"),
                ]
            )

        if "perpBisector" in header:
            domain_priority.extend(
                [
                    ("euclid_perp_bisector_dist", "  exact AffineSubspace.mem_perpBisector_iff_dist_eq"),
                    ("euclid_perp_bisector_inner", "  exact AffineSubspace.mem_perpBisector_iff_inner_eq_zero"),
                ]
            )

        if "Sphere" in header or ".power" in header:
            diam_hs = [hn for hn, hp in eq_hyps if "IsDiameter" in hp]
            rad_hs = [hn for hn, hp in eq_hyps if "radius" in hp and ("≤" in hp or "<=" in hp)]
            for dh in diam_hs:
                domain_priority.append(("euclid_thales_diam", f"  exact EuclideanGeometry.Sphere.angle_eq_pi_div_two_iff_mem_sphere_of_isDiameter {dh}"))
            for rh in rad_hs:
                domain_priority.append(("euclid_sphere_power_zero", f"  exact EuclideanGeometry.Sphere.power_eq_zero_iff_mem_sphere {rh}"))

        if "∠" in header or "EuclideanGeometry" in header:
            dist_eq_hs = [hn for hn, hp in eq_hyps if "dist " in hp and "=" in hp]
            ne_hs = [hn for hn, hp in eq_hyps if "≠" in hp or "!=" in hp]
            right_hs = [hn for hn, hp in eq_hyps if "∠" in hp and "/ 2" in hp]
            mid_eq_hs = [hn for hn, hp in eq_hyps if "midpoint" in hp and "=" in hp]
            if not any(k in header for k in ("Congruent", "≅", "Similar", "∼", "Cospherical", "inversion", "IsTangent")):
                for hh in dist_eq_hs:
                    domain_priority.append(("euclid_isosceles_angles", f"  exact EuclideanGeometry.angle_eq_angle_of_dist_eq {hh}"))
                for nh in ne_hs:
                    domain_priority.append(("euclid_triangle_angle_sum", f"  exact EuclideanGeometry.angle_add_angle_add_angle_eq_pi _ {nh}"))
            for m_h in mid_eq_hs:
                for rh in right_hs:
                    domain_priority.append(("euclid_british_flag", f"  exact EuclideanGeometry.dist_sq_add_dist_sq_eq_dist_sq_add_dist_sq_of_angle_eq_pi_div_two {m_h} {rh} _"))
            for rh in right_hs:
                domain_priority.append(("euclid_pythag_right", f"  simpa [sq, dist_comm] using (EuclideanGeometry.dist_sq_eq_dist_sq_add_dist_sq_iff_angle_eq_pi_div_two _ _ _).mpr {rh}"))
                domain_priority.append(("euclid_pythag_right_sym", f"  simpa [sq, dist_comm, add_comm] using (EuclideanGeometry.dist_sq_eq_dist_sq_add_dist_sq_iff_angle_eq_pi_div_two _ _ _).mpr {rh}"))
            if "Real.cos" in header and "∠" in header:
                domain_priority.append(("euclid_law_of_cosines", "  simpa [sq] using EuclideanGeometry.dist_sq_eq_dist_sq_add_dist_sq_sub_two_mul_dist_mul_dist_mul_cos_angle _ _ _"))
                domain_priority.append(("euclid_law_of_cosines_comm", "  simpa [sq, dist_comm, EuclideanGeometry.angle_comm] using EuclideanGeometry.dist_sq_eq_dist_sq_add_dist_sq_sub_two_mul_dist_mul_dist_mul_cos_angle _ _ _"))

        if "Wbtw" in header:
            wbtw_hs = [hn for hn, hp in eq_hyps if "Wbtw" in hp]
            for wh in wbtw_hs:
                domain_priority.append(("euclid_wbtw_dist_add", f"  exact {wh}.dist_add_dist"))
                domain_priority.append(("euclid_wbtw_dist_add_sym", f"  simpa [dist_comm] using {wh}.dist_add_dist"))
            if "midpoint" in header:
                domain_priority.append(("euclid_wbtw_midpoint", "  exact wbtw_midpoint ℝ _ _"))

        if "segment" in header:
            seg_hs = [hn for hn, hp in eq_hyps if "segment" in hp]
            for sh in seg_hs:
                domain_priority.append(("euclid_segment_dist_add", f"  exact dist_add_dist_of_mem_segment {sh}"))

        if "orthogonalProjection" in header:
            domain_priority.append(("euclid_orth_proj_mem", "  exact orthogonalProjection_mem _"))

        if "inversion" in header:
            sph_hs = [hn for hn, hp in eq_hyps if "Metric.sphere" in hp]
            inv_ne_hs = [hn for hn, hp in eq_hyps if "≠" in hp or "!=" in hp]
            for sh in sph_hs:
                domain_priority.append(("euclid_inversion_on_sphere", f"  exact EuclideanGeometry.inversion_of_mem_sphere {sh}"))
            for nh in inv_ne_hs:
                domain_priority.append(("euclid_inversion_involutive", f"  exact EuclideanGeometry.inversion_inversion _ {nh} _"))
            if len(inv_ne_hs) >= 2:
                domain_priority.append(("euclid_inversion_dist_inv", f"  exact EuclideanGeometry.dist_inversion_inversion {inv_ne_hs[0]} {inv_ne_hs[1]} _"))
                domain_priority.append(("euclid_inversion_dist_inv_swap", f"  exact EuclideanGeometry.dist_inversion_inversion {inv_ne_hs[1]} {inv_ne_hs[0]} _"))
            domain_priority.append(("euclid_inversion_dist_center", "  exact EuclideanGeometry.dist_inversion_center _ _ _"))

        if "IsTangent" in header:
            tan_hs = [hn for hn, hp in eq_hyps if "IsTangent" in hp]
            mem_hs = [hn for hn, hp in eq_hyps if "∈" in hp]
            if len(tan_hs) >= 2 and len(mem_hs) >= 2:
                domain_priority.append(("euclid_tangent_segments_equal", f"  exact {tan_hs[0]}.dist_eq_of_mem_of_mem {tan_hs[1]} {mem_hs[0]} {mem_hs[1]}"))
                domain_priority.append(("euclid_tangent_segments_equal_swap", f"  exact {tan_hs[0]}.dist_eq_of_mem_of_mem {tan_hs[1]} {mem_hs[1]} {mem_hs[0]}"))
            for th in tan_hs:
                for mh in mem_hs:
                    domain_priority.append(("euclid_tangent_inner_zero", f"  exact {th}.inner_left_eq_zero_of_mem {mh}"))
                    domain_priority.append(("euclid_tangent_dist_sq", f"  simpa [sq] using {th}.dist_sq_eq_of_mem {mh}"))
                domain_priority.append(("euclid_tangent_infDist", f"  exact {th}.infDist_eq_radius"))

        if "Congruent" in header or "≅" in header:
            c_dist_hs = [hn for hn, hp in eq_hyps if "dist " in hp and "=" in hp]
            c_ang_hs = [hn for hn, hp in eq_hyps if "∠" in hp and "=" in hp]
            if len(c_dist_hs) >= 3:
                domain_priority.append(("euclid_sss_congruence", f"  exact EuclideanGeometry.side_side_side {c_dist_hs[0]} {c_dist_hs[1]} {c_dist_hs[2]}"))
            if c_ang_hs and len(c_dist_hs) >= 2:
                domain_priority.append(("euclid_sas_congruence", f"  exact EuclideanGeometry.side_angle_side {c_ang_hs[0]} {c_dist_hs[0]} {c_dist_hs[1]}"))

        if "Similar" in header or "∼" in header:
            s_col_hs = [hn for hn, hp in eq_hyps if "Collinear" in hp]
            s_ang_hs = [hn for hn, hp in eq_hyps if "∠" in hp and "=" in hp]
            if s_col_hs and len(s_ang_hs) >= 2:
                domain_priority.append(("euclid_aa_similarity", f"  exact EuclideanGeometry.similar_of_angle_angle {s_col_hs[0]} {s_ang_hs[0]} {s_ang_hs[1]}"))
            if len(s_col_hs) >= 2 and s_ang_hs:
                s_dist_hs = [hn for hn, hp in eq_hyps if "dist " in hp and "=" in hp]
                if s_dist_hs:
                    domain_priority.append(("euclid_sas_similarity", f"  exact EuclideanGeometry.similar_of_side_angle_side {s_col_hs[0]} {s_col_hs[1]} {s_ang_hs[0]} {s_dist_hs[0]}"))

        if "circumcenter" in header or "circumradius" in header:
            domain_priority.append(("euclid_circumcenter_eq_radius", "  exact Affine.Simplex.dist_circumcenter_eq_circumradius _ _"))

        if "ninePointCircle" in header or "altitudeFoot" in header:
            domain_priority.append(("euclid_altitude_foot_nine_point", "  exact Affine.Triangle.altitudeFoot_mem_ninePointCircle _ _"))
            domain_priority.append(("euclid_euler_point_nine_point", "  exact Affine.Simplex.eulerPoint_mem_ninePointCircle _ _"))

        if "Cospherical" in header:
            cosph_hs = [hn for hn, hp in eq_hyps if "Cospherical" in hp]
            pi_hs = [hn for hn, hp in eq_hyps if "∠" in hp and ("Real.pi" in hp or " π" in hp) and "/ 2" not in hp]
            for ch in cosph_hs:
                if len(pi_hs) >= 2:
                    domain_priority.append(("euclid_ptolemy_cospherical", f"  exact EuclideanGeometry.mul_dist_add_mul_dist_eq_mul_dist_of_cospherical {ch} {pi_hs[0]} {pi_hs[1]}"))
                    domain_priority.append(("euclid_ptolemy_cospherical_swap", f"  exact EuclideanGeometry.mul_dist_add_mul_dist_eq_mul_dist_of_cospherical {ch} {pi_hs[1]} {pi_hs[0]}"))

        if "dist " in header and "*" in header:
            pi_hs_s = [hn for hn, hp in eq_hyps if "∠" in hp and ("Real.pi" in hp or " π" in hp) and "/ 2" not in hp]
            for ph in pi_hs_s:
                domain_priority.append(("euclid_stewart", f"  exact EuclideanGeometry.dist_sq_mul_dist_add_dist_sq_mul_dist _ _ _ _ {ph}"))
                domain_priority.append(("euclid_stewart_comm", f"  simpa [dist_comm, EuclideanGeometry.angle_comm] using EuclideanGeometry.dist_sq_mul_dist_add_dist_sq_mul_dist _ _ _ _ {ph}"))
            if "≤" in header or "<=" in header:
                domain_priority.append(("euclid_ptolemy_ineq", "  exact EuclideanGeometry.mul_dist_le_mul_dist_add_mul_dist _ _ _ _"))
                domain_priority.append(("euclid_ptolemy_ineq_comm", "  simpa [dist_comm, mul_comm, add_comm] using EuclideanGeometry.mul_dist_le_mul_dist_add_mul_dist _ _ _ _"))

    # Boolean SAT / CNF resolution cuts
    bool_vars = re.findall(r"\(([^():]+):\s*Bool\)", header)
    if bool_vars:
        bnames: list[str] = []
        for grp in bool_vars:
            bnames.extend(tok.strip() for tok in grp.split() if tok.strip().isidentifier())
        if bnames:
            cases_chain = " <;> ".join(f"cases {b}" for b in bnames[:5])
            domain_priority.append(("bool_cases_all", f"  intros\n  {cases_chain} <;> simp_all"))

    # Modular congruence / Diophantine mod obstructions (1-, 2-, and 3-var ZMod + decide)
    mod_v = _extract_int_mod_modulus(header)
    if mod_v is not None:
        int_vars: list[str] = []
        for grp in re.findall(r"\(([^():]+):\s*(?:ℤ|Int)\)", header):
            int_vars.extend(tok.strip() for tok in grp.split() if tok.strip().isidentifier())
        v0 = int_vars[0] if int_vars else "n"
        mod_goal = _extract_int_mod_goal(header)
        if mod_goal is not None and int_vars and (mod_v ** len(int_vars[:3])) <= 1024:
            lhs_e, m_g, rel_op, rhs_e = mod_goal
            used_vars = [v for v in int_vars[:3] if re.search(rf"\b{re.escape(v)}\b", lhs_e)] or int_vars[:1]
            zparams = " ".join(f"z{i}" for i in range(len(used_vars)))
            zargs = " ".join(f"({v} : ZMod {m_g})" for v in used_vars)
            zexpr = _build_zmod_expr(lhs_e, used_vars, m_g)
            if rel_op == "≠":
                domain_priority.append(
                    (
                        f"mod_{m_g}_multivar_zmod_ne",
                        f"  intro h\n"
                        f"  have hm : (({lhs_e} : ℤ) : ZMod {m_g}) = (({rhs_e} : ℤ) : ZMod {m_g}) :=\n"
                        f"    (ZMod.intCast_eq_intCast_iff ({lhs_e}) ({rhs_e}) {m_g}).mpr (by simpa [Int.ModEq] using congrArg (· % ({m_g} : ℤ)) h)\n"
                        f"  push_cast at hm\n"
                        f"  have hfin : ∀ {zparams} : ZMod {m_g}, {zexpr} ≠ {rhs_e} := by decide\n"
                        f"  exact hfin {zargs} (by simpa using hm)",
                    )
                )
            elif rel_op == "=" and rhs_e == "0" and len(used_vars) >= 2:
                domain_priority.append(
                    (
                        f"mod_{m_g}_multivar_zmod_eq0",
                        f"  have hfin : ∀ {zparams} : ZMod {m_g}, {zexpr} = 0 := by decide\n"
                        f"  exact Int.emod_eq_zero_of_dvd ((ZMod.intCast_zmod_eq_zero_iff_dvd ({lhs_e}) {m_g}).mp (by push_cast; exact hfin {zargs}))",
                    )
                )
        if re.search(rf"{re.escape(v0)}\s*\*\s*\(\s*{re.escape(v0)}\s*\*\s*{re.escape(v0)}\s*-\s*1\s*\)", header):
            domain_priority.append(
                (
                    f"mod_{mod_v}_cubic_decide",
                    f"  have h0 : 0 ≤ {v0} % {mod_v} := Int.emod_nonneg {v0} (by decide)\n"
                    f"  have h1 : {v0} % {mod_v} < {mod_v} := Int.emod_lt_of_pos {v0} (by decide)\n"
                    f"  rw [Int.mul_emod {v0} ({v0} * {v0} - 1) {mod_v}, Int.sub_emod ({v0} * {v0}) 1 {mod_v}, Int.mul_emod {v0} {v0} {mod_v}]\n"
                    f"  interval_cases {v0} % {mod_v} <;> decide",
                )
            )
        domain_priority.extend(
            [
                (
                    f"mod_{mod_v}_zmod_decide",
                    f"  exact Int.emod_eq_zero_of_dvd ((ZMod.intCast_zmod_eq_zero_iff_dvd _ {mod_v}).mp (by push_cast; generalize ({v0} : ZMod {mod_v}) = z; fin_cases z <;> rfl))",
                ),
                (
                    f"mod_{mod_v}_mul_add_decide",
                    f"  have h0 : 0 ≤ {v0} % {mod_v} := Int.emod_nonneg {v0} (by decide)\n"
                    f"  have h1 : {v0} % {mod_v} < {mod_v} := Int.emod_lt_of_pos {v0} (by decide)\n"
                    f"  (try rw [Int.mul_emod])\n"
                    f"  (try rw [Int.mul_emod])\n"
                    f"  (try rw [Int.add_emod])\n"
                    f"  (try rw [Int.add_emod])\n"
                    f"  interval_cases {v0} % {mod_v} <;> decide",
                ),
                (
                    f"mod_{mod_v}_mul_decide",
                    f"  have h0 : 0 ≤ {v0} % {mod_v} := Int.emod_nonneg {v0} (by decide)\n"
                    f"  have h1 : {v0} % {mod_v} < {mod_v} := Int.emod_lt_of_pos {v0} (by decide)\n"
                    f"  rw [Int.mul_emod]\n"
                    f"  interval_cases {v0} % {mod_v} <;> decide",
                ),
                (
                    f"mod_{mod_v}_omega_cases",
                    f"  have h0 : 0 ≤ {v0} % {mod_v} := Int.emod_nonneg {v0} (by decide)\n"
                    f"  have h1 : {v0} % {mod_v} < {mod_v} := Int.emod_lt_of_pos {v0} (by decide)\n"
                    f"  interval_cases {v0} % {mod_v} <;> omega",
                ),
            ]
        )

    # Real algebraic, rational clearing & symmetric/ordered non-negative SOS enhancements
    sq_wits = _extract_goal_witness_exprs(header)
    if sq_wits:
        sq_list = ", ".join(f"sq_nonneg ({e})" for e in sq_wits[:16])
        domain_priority.append(("sq_nonneg_nlinarith", f"  nlinarith [{sq_list}]"))
        if "/" in header:
            domain_priority.append(("div_le_field_simp_sq", f"  rw [div_le_iff₀ (by positivity)]\n  field_simp\n  nlinarith [{sq_list}]"))
            domain_priority.append(("field_simp_sq", f"  field_simp\n  nlinarith [{sq_list}]"))
        else:
            domain_priority.append(("field_simp_sq", f"  field_simp\n  nlinarith [{sq_list}]"))

    nn_real_hyps = _extract_nonneg_real_hyps(header)
    _le_real_hyps = [
        (m.group(1).strip(), m.group(2).strip())
        for m in re.finditer(
            r"\(([A-Za-z_][A-Za-z0-9_]*)\s*:\s*[A-Za-z_][A-Za-z0-9_]*\s*(≤|<=|<)\s*[A-Za-z_][A-Za-z0-9_]*\)",
            header,
        )
    ]
    if nn_real_hyps:
        _pair_wits = [f"mul_nonneg (by positivity : 0 ≤ {v}) (sq_nonneg ({v}))" for _, v in nn_real_hyps[:2]]
        for _i_n in range(min(3, len(nn_real_hyps))):
            for _j_n in range(_i_n + 1, min(4, len(nn_real_hyps))):
                _pair_wits.append(f"mul_nonneg {nn_real_hyps[_i_n][0]} {nn_real_hyps[_j_n][0]}")
        for _hl, _op in _le_real_hyps[:2]:
            _le_proof = f"(le_of_lt {_hl})" if _op == "<" else _hl
            for _hn, _hv in nn_real_hyps[:3]:
                _pair_wits.append(f"mul_nonneg {_hn} (sub_nonneg.mpr {_le_proof})")
        if _pair_wits:
            _pw_str = ", ".join(dict.fromkeys(_pair_wits))
            domain_priority.append(("nonneg_hyp_pairs_nlinarith", f"  nlinarith [{_pw_str}]"))
            domain_priority.append(("gcongr_nlinarith", f"  gcongr <;> nlinarith [{_pw_str}]"))
    _pos_real_hyps = [
        m.group(1).strip()
        for m in re.finditer(r"\(([A-Za-z_][A-Za-z0-9_]*)\s*:\s*0\s*<\s*[A-Za-z_][A-Za-z0-9_]*\)", header)
    ]
    if "<" in header and _pos_real_hyps:
        _pow_wits = ", ".join(f"pow_pos {_hp} 2, pow_pos {_hp} 4" for _hp in _pos_real_hyps[:3])
        if len(_pos_real_hyps) >= 2:
            _pow_wits += f", mul_pos (pow_pos {_pos_real_hyps[0]} 2) (pow_pos {_pos_real_hyps[1]} 4)"
        domain_priority.append(
            (
                "real_contra_pos_nlinarith",
                f"  by_contra _h_neg\n  rw [not_lt] at _h_neg\n  nlinarith [{_pow_wits}]",
            )
        )
    if len(nn_real_hyps) >= 2:
        nn_sq = ", ".join(
            f"mul_nonneg (by positivity : 0 ≤ {v}) (sq_nonneg ({e}))"
            for _h, v in nn_real_hyps[:3]
            for e in sq_wits[:3]
        )
        if nn_sq:
            domain_priority.append(("nonneg_mul_sq_nlinarith", f"  nlinarith [{nn_sq}]"))
        nn_vars = [v for _, v in nn_real_hyps[:3]]
        if len(nn_vars) == 3:
            a, b, c = nn_vars
            domain_priority.append(
                (
                    "sym3_ordered_split_nlinarith",
                    f"  rcases le_total {a} {b} with _mw_hab | _mw_hab <;> rcases le_total {b} {c} with _mw_hbc | _mw_hbc <;> rcases le_total {a} {c} with _mw_hac | _mw_hac <;>\n"
                    f"    nlinarith [mul_nonneg (by positivity : 0 ≤ {a}) (mul_nonneg (sub_nonneg.mpr _mw_hab) (sub_nonneg.mpr _mw_hac)),\n"
                    f"               mul_nonneg (by positivity : 0 ≤ {b}) (mul_nonneg (sub_nonneg.mpr _mw_hab) (sub_nonneg.mpr _mw_hbc)),\n"
                    f"               mul_nonneg (by positivity : 0 ≤ {c}) (mul_nonneg (sub_nonneg.mpr _mw_hac) (sub_nonneg.mpr _mw_hbc)),\n"
                    f"               sq_nonneg ({a} - {b}), sq_nonneg ({b} - {c}), sq_nonneg ({a} - {c}),\n"
                    f"               mul_nonneg (by positivity : 0 ≤ {a}) (sq_nonneg ({b} - {c})), mul_nonneg (by positivity : 0 ≤ {b}) (sq_nonneg ({a} - {c})), mul_nonneg (by positivity : 0 ≤ {c}) (sq_nonneg ({a} - {b}))]",
                )
            )
            if "/" in header:
                domain_priority.append(
                    (
                        "sym3_field_simp_nlinarith",
                        f"  field_simp\n  nlinarith [mul_nonneg (by positivity : 0 ≤ {a}) (sq_nonneg ({b} - {c})), mul_nonneg (by positivity : 0 ≤ {b}) (sq_nonneg ({a} - {c})), mul_nonneg (by positivity : 0 ≤ {c}) (sq_nonneg ({a} - {b})), sq_nonneg ({a} - {b}), sq_nonneg ({b} - {c}), sq_nonneg ({a} - {c})]",
                    )
                )

    # DeFi & Discrete Accounting Nat Division / Floor-Ceiling Rounding tactics
    if ("/" in header) and (": ℕ" in header or ": Nat" in header):
        nat_all_vars: list[str] = []
        for _ngrp in re.findall(r"\(([^():]+):\s*(?:ℕ|Nat)\)", header):
            nat_all_vars.extend(tok.strip() for tok in _ngrp.split() if tok.strip().isidentifier())
        _nat_hyps: list[tuple[str, str]] = []
        for _mnh in re.finditer(r"\(([^\s:(){}\[\]]+)\s*:\s*([^()]+)\)", header):
            _nat_hyps.append((_mnh.group(1).strip(), " ".join(_mnh.group(2).split())))
        _pos_nat_hs = [
            hn for hn, hp in _nat_hyps
            if re.search(r"\b0\s*<\s*[A-Za-z_]", hp) or re.search(r"[A-Za-z_]\s*>\s*0\b", hp) or "NeZero" in hp
        ]
        _le_nat_hs = [hn for hn, hp in _nat_hyps if "≤" in hp or "<=" in hp]
        _hdr_goal_raw = re.sub(r":=\s*by\b.*$", "", header, flags=re.DOTALL).strip()
        _colon_i = -1
        _cd = 0
        for _ci, _cch in enumerate(_hdr_goal_raw):
            if _cch in "([{":
                _cd += 1
            elif _cch in ")]}":
                _cd = max(0, _cd - 1)
            elif _cch == ":" and _cd == 0:
                _colon_i = _ci
        _goal_only = _hdr_goal_raw[_colon_i + 1 :].strip() if _colon_i >= 0 else _hdr_goal_raw
        _div_pairs: list[tuple[str, str]] = []
        for _si, _sch in enumerate(_goal_only):
            if _sch != "/":
                continue
            _li = _si - 1
            while _li >= 0 and _goal_only[_li].isspace():
                _li -= 1
            if _li < 0:
                continue
            if _goal_only[_li] == ")":
                _d, _lj = 1, _li - 1
                while _lj >= 0 and _d > 0:
                    if _goal_only[_lj] == ")":
                        _d += 1
                    elif _goal_only[_lj] == "(":
                        _d -= 1
                    _lj -= 1
                _np_s = _goal_only[_lj + 1 : _li + 1].strip() if _d == 0 else ""
            else:
                _lj = _li
                while _lj >= 0 and (_goal_only[_lj].isalnum() or _goal_only[_lj] in "_'"):
                    _lj -= 1
                _np_s = _goal_only[_lj + 1 : _li + 1].strip()
            _ri = _si + 1
            while _ri < len(_goal_only) and _goal_only[_ri].isspace():
                _ri += 1
            if _ri >= len(_goal_only):
                continue
            if _goal_only[_ri] == "(":
                _d, _rj = 1, _ri + 1
                while _rj < len(_goal_only) and _d > 0:
                    if _goal_only[_rj] == "(":
                        _d += 1
                    elif _goal_only[_rj] == ")":
                        _d -= 1
                    _rj += 1
                _dp_s = _goal_only[_ri:_rj].strip() if _d == 0 else ""
            else:
                _rj = _ri
                while _rj < len(_goal_only) and (_goal_only[_rj].isalnum() or _goal_only[_rj] in "_'"):
                    _rj += 1
                _dp_s = _goal_only[_ri:_rj].strip()
            if _np_s and _dp_s:
                _div_pairs.append((_np_s, _dp_s))

        _hyp_type_map = dict(_nat_hyps)
        domain_priority.extend(
            [
                ("nat_div_mul_le_self", "  exact Nat.div_mul_le_self _ _"),
                ("nat_sub_add_cancel_div", "  exact Nat.sub_add_cancel (Nat.div_le_of_le_mul (by nlinarith))"),
            ]
        )
        for _np, _dp in _div_pairs[:3]:
            domain_priority.append(
                (
                    "nat_div_le_of_le_mul_self",
                    f"  exact Nat.div_le_of_le_mul (by nlinarith [Nat.div_mul_le_self {_np} {_dp}])",
                )
            )
            _dp_clean = _dp.strip("() ")
            _matched_nh = [
                _hn for _hn in _pos_nat_hs if re.search(rf"\b{re.escape(_dp_clean)}\b", _hyp_type_map.get(_hn, ""))
            ]
            _nh_order = _matched_nh + [_hn for _hn in _pos_nat_hs if _hn not in _matched_nh]
            if _nh_order:
                domain_priority.append(
                    (
                        "nat_div_ceil_lt_succ_omega",
                        f"  have _h := Nat.lt_mul_div_succ {_np} {_nh_order[0]}\n"
                        f"  rw [Nat.mul_add, Nat.mul_one, Nat.mul_comm {_dp}] at _h\n"
                        f"  omega",
                    )
                )
            for _nh in _nh_order[:2]:
                domain_priority.append(
                    (
                        "nat_div_ceil_pos_nlinarith",
                        f"  have _h := Nat.lt_mul_div_succ {_np} {_nh}\n"
                        f"  rw [Nat.mul_add, Nat.mul_one, Nat.mul_comm {_dp}] at _h\n"
                        f"  nlinarith",
                    )
                )
        if len(_div_pairs) >= 2:
            (_n1, _d1), (_n2, _d2) = _div_pairs[0], _div_pairs[1]
            domain_priority.append(
                (
                    "nat_div_pair_nlinarith",
                    f"  have _h1 := Nat.div_mul_le_self {_n1} {_d1}\n"
                    f"  have _h2 := Nat.div_mul_le_self {_n2} {_d2}\n"
                    f"  nlinarith",
                )
            )
        if len(nat_all_vars) >= 2:
            _nv0, _nv1 = nat_all_vars[0], nat_all_vars[1]
            domain_priority.append(
                (
                    "nat_div_mul_comm_cases",
                    f"  by_cases _hb : {_nv1} = 0\n"
                    f"  · simp [_hb]\n"
                    f"  · rw [Nat.le_div_iff_mul_le (Nat.pos_of_ne_zero _hb)]\n"
                    f"    nlinarith [Nat.div_mul_le_self {_nv0} {_nv1}]",
                )
            )
        for _lhb in _le_nat_hs[:2]:
            domain_priority.append(
                (
                    "nat_le_div_succ_pos",
                    f"  exact (Nat.le_div_iff_mul_le (Nat.succ_pos _)).mpr (by simpa using {_lhb})",
                )
            )

    # Natural-number induction decomposition (1-step & 2-step strong recurrence)
    if re.search(r"\(([^():]+):\s*(?:ℕ|Nat)\)", header):
        _nat_binders: list[str] = []
        for _ngrp in re.findall(r"\(([^():]+):\s*(?:ℕ|Nat)\)", header):
            _nat_binders.extend(tok.strip() for tok in _ngrp.split() if tok.strip().isidentifier())
        nv = _nat_binders[0] if _nat_binders else ""
        if nv:
            def_names = re.findall(r"\bdef\s+([A-Za-z_][A-Za-z0-9_']*)\b", header)
            dsimp_stmt = f"      (try dsimp only [{', '.join(def_names)}] at *)\n" if def_names else ""
            domain_priority.extend(
                [
                    (
                        f"nat_ind_{nv}_pow_nlinarith",
                        f"  induction {nv} with\n  | zero => (norm_num; done)\n  | succ k ih => (rw [pow_succ]; nlinarith; done)",
                    ),
                    (
                        f"nat_ind_{nv}_omega",
                        f"  induction {nv} with\n  | zero => (decide; done)\n  | succ k ih => (omega; done)",
                    ),
                    (
                        f"nat_ind_{nv}_ring",
                        f"  induction {nv} with\n  | zero => (norm_num; done)\n  | succ k ih => (ring_nf at ih ⊢; nlinarith; done)",
                    ),
                    (
                        f"nat_ind_{nv}_two_step_pow_ring",
                        f"  induction {nv} using Nat.strongRecOn with\n"
                        f"  | ind _mw_m _mw_ih =>\n"
                        f"    rcases _mw_m with _ | _ | _mw_k\n"
                        f"    {{\n"
                        f"      decide\n"
                        f"    }}\n"
                        f"    {{\n"
                        f"      decide\n"
                        f"    }}\n"
                        f"    {{\n"
                        f"      have _ih0 := _mw_ih _mw_k (by omega)\n"
                        f"      have _ih1 := _mw_ih (_mw_k + 1) (by omega)\n"
                        f"{dsimp_stmt}"
                        f"      (try rw [_ih0, _ih1])\n"
                        f"      (try simp only [pow_add, pow_one])\n"
                        f"      (first | ring | omega | norm_num | linarith)\n"
                        f"    }}",
                    ),
                    (
                        f"nat_ind_{nv}_two_step_norm_omega",
                        f"  induction {nv} using Nat.strongRecOn with\n"
                        f"  | ind _mw_m _mw_ih =>\n"
                        f"    rcases _mw_m with _ | _ | _mw_k\n"
                        f"    {{\n"
                        f"      norm_num\n"
                        f"    }}\n"
                        f"    {{\n"
                        f"      norm_num\n"
                        f"    }}\n"
                        f"    {{\n"
                        f"      have _ih0 := _mw_ih _mw_k (by omega)\n"
                        f"      have _ih1 := _mw_ih (_mw_k + 1) (by omega)\n"
                        f"{dsimp_stmt}"
                        f"      (try rw [_ih0, _ih1])\n"
                        f"      (try simp only [pow_add, pow_one])\n"
                        f"      (first | ring | omega | norm_num | linarith)\n"
                        f"    }}",
                    ),
                ]
            )

    if retrieved_lemmas:
        clean_lemmas = [
            l.strip()
            for l in retrieved_lemmas[:6]
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.']*", str(l).strip())
            and ("." in l or "_" in l)
            and "._" not in str(l)
        ][:2]
        if clean_lemmas:
            tail_general.append(("mathlib_simp_nlinarith", f"  simp only [{', '.join(clean_lemmas)}]\n  nlinarith"))

    if domain_priority:
        light_fast = [p for p in core_fast if p[0] not in ("simp_all", "linarith", "nlinarith")]
        heavy_fast = [p for p in core_fast if p[0] in ("simp_all", "linarith", "nlinarith")]
        return light_fast + domain_priority + heavy_fast + tail_general
    return core_fast + domain_priority + tail_general


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the best valid JSON object from LLM output (handles fences & Lean `{...}` braces)."""
    raw = (text or "").strip()
    if not raw:
        return None
    candidates: list[str] = []
    for block in re.findall(r"```(?:json)?\s*(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE):
        if block.strip():
            candidates.append(block.strip())
    candidates.append(raw)

    decoder = json.JSONDecoder()
    preferred: list[dict[str, Any]] = []
    fallback: list[dict[str, Any]] = []
    for cand in candidates:
        for idx, ch in enumerate(cand):
            if ch != "{":
                continue
            try:
                obj, _end = decoder.raw_decode(cand, idx)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            if any(k in obj for k in ("tactics", "subgoals", "steps", "conjectures")):
                preferred.append(obj)
            else:
                fallback.append(obj)
    if preferred:
        return preferred[-1]
    if fallback:
        return fallback[-1]
    return None


def _clean_tactic_item(item: Any) -> str:
    """Normalize a string or `{code/tactic/step}` dict tactic entry, preserving relative indentation, and reject `sorry`/`admit`."""
    if isinstance(item, dict):
        raw = str(item.get("code") or item.get("tactic") or item.get("step") or "").strip("\r\n")
    else:
        raw = str(item or "").strip("\r\n")
    if not raw.strip():
        return ""
    if raw.lstrip().startswith("```"):
        raw = re.sub(r"^\s*```(?:lean4?|tactic)?\s*\r?\n?", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\r?\n?```\s*$", "", raw).strip("\r\n")
    # If model echoed full `theorem ... := by ...` preamble, strip header & extract body only.
    m_decls = list(re.finditer(r"^\s*(?:private\s+)?(?:theorem|lemma)\b", raw, flags=re.MULTILINE))
    if m_decls:
        tail = raw[m_decls[-1].start() :]
        parts = re.split(r":=\s*by\b", tail, maxsplit=1)
        if len(parts) >= 2:
            raw = parts[1].strip("\r\n")
    kept: list[str] = []
    for ln in raw.splitlines():
        s = ln.strip()
        if not s:
            continue
        if re.match(r"^(?:import|open|variable|set_option|section|universe|end)\b", s):
            continue
        kept.append(ln.replace("\t", "  ").rstrip())
    if not kept:
        return ""
    min_indent = min(len(ln) - len(ln.lstrip(" ")) for ln in kept)
    cleaned_lines = ["  " + ln[min_indent:] for ln in kept]
    body = "\n".join(cleaned_lines)
    if not body.strip() or re.search(r"\b(sorry|admit|axiom|opaque)\b", body):
        return ""
    return body


def _extract_missing_lean_identifiers(err_text: str) -> list[str]:
    """Extract missing Lean constant/identifier/field names from compiler errors."""
    if not err_text:
        return []
    found = re.findall(
        r"unknown\s+(?:identifier|constant|namespace)\s+[`'\"]?([A-Za-z_][A-Za-z0-9_.']*)[`'\"]?",
        err_text,
        flags=re.IGNORECASE,
    )
    # Also catch `Invalid field `foo`: The environment does not contain `Bar.foo``
    found.extend(
        re.findall(
            r"does\s+not\s+contain\s+[`'\"]?([A-Za-z_][A-Za-z0-9_.']*)[`'\"]?",
            err_text,
            flags=re.IGNORECASE,
        )
    )
    out: list[str] = []
    seen: set[str] = set()
    for ident in found:
        clean = ident.strip("`'\".,:;()")
        if clean and len(clean) >= 3 and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _repair_lemma_hints_from_error(
    err_text: str,
    *,
    workspace_dir: str | Path = DEFAULT_LEAN_WORKSPACE,
    limit: int = 8,
) -> tuple[str, ...]:
    """Extract missing Lean identifiers from compiler errors and look up real Mathlib 4.29 candidates."""
    missing = _extract_missing_lean_identifiers(err_text)
    if not missing:
        return ()
    try:
        idx = get_mathlib_lemma_index(workspace_dir)
    except Exception:
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for ident in missing[:4]:
        for hit in idx.lookup_by_suffix(ident, limit=max(3, limit // len(missing[:4]) + 1)):
            sig = " ".join((hit.signature or "").split())[:96]
            entry = f"{hit.name} : {sig}" if sig else hit.name
            if entry not in seen:
                seen.add(entry)
                out.append(entry)
            if len(out) >= limit:
                return tuple(out)
    return tuple(out)


def _extract_lean4_proof_body(raw_text: str) -> str:
    """Extract the full Lean 4 tactic proof body after the theorem's `:= by` (preserving nested `have ... := by` blocks!)."""
    if not raw_text:
        return ""
    # Strip <think>...</think> chain-of-thought (handles both closed and truncated think tags)
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    if "<think>" in cleaned.lower():
        cleaned = cleaned.split("</think>")[-1].strip()
    # Grab the last ```lean4 / ```lean / ``` code fence if present
    blocks = re.findall(r"```(?:lean4|lean)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    candidate = blocks[-1].strip() if blocks else cleaned
    # Anchor at the final top-level `theorem`/`lemma` declaration so we split on ITS `:= by`,
    # NOT on an inner `have h_n : ... := by` inside the proof!
    m_decls = list(re.finditer(r"^\s*(?:private\s+)?(?:theorem|lemma)\b", candidate, flags=re.MULTILINE))
    slice_from = m_decls[-1].start() if m_decls else 0
    tail = candidate[slice_from:]
    parts = re.split(r":=\s*by\b", tail, maxsplit=1)
    body_raw = parts[1] if len(parts) >= 2 else tail
    # Reject cheat placeholders
    if re.search(r"\b(?:sorry|admit|axiom)\b", body_raw):
        return ""
    return _clean_tactic_item(body_raw)


class OpenAICompatTacticProposer:
    """Optional external/Ollama LLM tactic proposer guided by Mathlib hints & compiler errors."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout_s: float | None = None,
    ) -> None:
        import os

        raw_prover_url = (base_url or os.environ.get("MATH_WHIZ_PROVER_URL") or "").strip().rstrip("/")
        raw_prover_model = (model or os.environ.get("MATH_WHIZ_PROVER_MODEL") or "").strip()
        self.api_key = (
            api_key
            or os.environ.get("MATH_WHIZ_PROVER_KEY")
            or os.environ.get("RUNPOD_API_KEY")
            or os.environ.get("MATH_WHIZ_LLM_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        if base_url is None and raw_prover_url and "api.runpod.ai" in raw_prover_url and not self.api_key:
            self.pending_remote_provider = (
                f"Runpod endpoint ({raw_prover_model or raw_prover_url}) awaits MATH_WHIZ_PROVER_KEY / RUNPOD_API_KEY"
            )
            self.base_url = (os.environ.get("MATH_WHIZ_LLM_URL") or "").strip().rstrip("/")
            self.model = (os.environ.get("MATH_WHIZ_LLM_MODEL") or "").strip()
        else:
            self.pending_remote_provider = ""
            self.base_url = raw_prover_url or (os.environ.get("MATH_WHIZ_LLM_URL") or "").strip().rstrip("/")
            self.model = raw_prover_model or (os.environ.get("MATH_WHIZ_LLM_MODEL") or "").strip()
            if not self.base_url and (os.environ.get("MATH_WHIZ_CODEBOT_MODEL") or os.environ.get("MATH_WHIZ_CODEBOT_ENABLE") == "1"):
                self.base_url = (os.environ.get("MATH_WHIZ_CODEBOT_URL") or "http://127.0.0.1:11434/v1").strip().rstrip("/")
                self.model = self.model or (os.environ.get("MATH_WHIZ_CODEBOT_MODEL") or "qwen2.5-coder:14b").strip()
        if model is None and self.base_url and self.model:
            self.model = resolve_local_math_model(self.base_url, self.model)

        self._is_local = is_local_llm_url(self.base_url)
        env_timeout = (
            os.environ.get("MATH_WHIZ_PROVER_TIMEOUT_S")
            or os.environ.get("MATH_WHIZ_LLM_TIMEOUT_S")
            or ""
        ).strip()
        if timeout_s is not None:
            self.timeout_s = float(timeout_s)
        elif env_timeout:
            self.timeout_s = float(env_timeout)
        else:
            self.timeout_s = 25.0 if self._is_local else 120.0
        env_max_tok = (os.environ.get("MATH_WHIZ_PROVER_MAX_TOKENS") or "").strip()
        self.max_tokens_override = int(env_max_tok) if env_max_tok.isdigit() else None
        is_reasoning = (
            "glm-5" in self.model.lower()
            or "b1dd8hy2hqo1nb" in self.base_url
            or "deepseek-r1" in self.model.lower()
        )
        self.reasoning_effort = (
            (os.environ.get("MATH_WHIZ_PROVER_REASONING_EFFORT") or ("low" if is_reasoning else "")).strip()
            if is_reasoning
            else ""
        )
        self.last_usage: dict[str, Any] = {}
        self.last_cost: float | None = None
        self._is_lean_specialist = any(
            tok in self.model.lower()
            for tok in ("goedel", "deepseek-prover", "kimina-prover", "prover-v2")
        )

    @property
    def is_configured(self) -> bool:
        if not (self.base_url and self.model):
            return False
        if "api.runpod.ai" in self.base_url and not self.api_key:
            return False
        return True

    def _call_chat(
        self,
        system: str,
        prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 420,
        json_mode: bool = True,
    ) -> str:
        if not self.is_configured:
            return ""
        eff_max_tokens = (
            self.max_tokens_override
            if self.max_tokens_override is not None
            else (int(max_tokens) if self._is_local else max(int(max_tokens), 4096))
        )
        res = post_chat_completions(
            base_url=self.base_url,
            model=self.model,
            api_key=self.api_key,
            temperature=temperature,
            max_tokens=eff_max_tokens,
            json_mode=json_mode,
            reasoning_effort=self.reasoning_effort if not self._is_local else "",
            timeout_s=self.timeout_s,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        raw_resp = res.get("raw")
        if isinstance(raw_resp, dict):
            if isinstance(raw_resp.get("usage"), dict):
                self.last_usage = dict(raw_resp["usage"])
            if raw_resp.get("cost") is not None:
                try:
                    self.last_cost = float(raw_resp["cost"])
                except Exception:
                    pass
        return str(res.get("text") or "")

    def propose_tactics(
        self,
        header: str,
        *,
        retrieved_lemmas: Sequence[str] = (),
        retrieved_proofs: Sequence[tuple[str, str]] = (),
        prior_error: str | None = None,
    ) -> Sequence[tuple[str, str]]:
        if not self.is_configured:
            return ()
        examples_txt = ""
        if retrieved_proofs:
            chunks = [
                f"Solved Reference #{i + 1}:\n{code.strip()[:380]}"
                for i, (_stmt, code) in enumerate(retrieved_proofs[:3])
            ]
            examples_txt = "Relevant previously verified Mathlib proofs (mirror their valid Lean 4 tactics):\n" + "\n\n".join(chunks) + "\n\n"

        hint_items: list[str] = list(dict.fromkeys(str(x).strip() for x in retrieved_lemmas if str(x).strip()))
        if not any(":" in x for x in hint_items):
            enriched = _retrieve_goal_lemmas(header, cur_state=prior_error, limit=8, include_signatures=True)
            hint_items = list(dict.fromkeys([*enriched, *hint_items]))
        hint_block = (
            "Verified Mathlib lemmas (cite ONLY verified names below or standard tactics; NEVER invent unseen lemma names):\n"
            + "\n".join(f"  - {h}" for h in hint_items[:8])
            + "\n"
            if hint_items
            else ""
        )

        if self._is_lean_specialist:
            # Native whole-proof & Lean-compiler self-correction prompt for Goedel-Prover-V2 / DeepSeek-Prover-V2!
            lean_stub = header.rstrip()
            if not re.search(r":=\s*by\s*$", lean_stub):
                lean_stub = lean_stub + " := by"
            spec_prompt = (
                "Complete the following Lean 4 code:\n\n"
                f"```lean4\n{lean_stub}\n  sorry\n```\n\n"
                + (hint_block + "\n" if hint_block else "")
                + (
                    f"The previous attempt failed with this Lean 4 compiler error. Fix the error and output the complete corrected Lean 4 proof (no `sorry`) in a ```lean4 code block:\n{prior_error[:900]}\n"
                    if prior_error
                    else "Output the complete valid Lean 4 proof (no `sorry`, no `admit`, no `axiom`) inside a ```lean4 code block."
                )
            )
            content = self._call_chat(
                "You are an expert Lean 4 formal theorem prover. Keep thoughts concise and output the complete Lean 4 proof quickly.",
                spec_prompt,
                temperature=0.2 if prior_error else 0.25,
                max_tokens=900,
                json_mode=False,
            )
            body = _extract_lean4_proof_body(content)
            if body:
                return (("goedel_prover_1", body),)
            # Fallback if it returned JSON anyway
            obj_fb = _extract_json_object(content)
            if obj_fb:
                out_fb: list[tuple[str, str]] = []
                for idx, tac in enumerate(obj_fb.get("tactics") or []):
                    indented = _clean_tactic_item(tac)
                    if indented:
                        out_fb.append((f"goedel_prop_{idx + 1}", indented))
                return tuple(out_fb)
            return ()

        prompt = (
            "Write 3 distinct COMPLETE Lean 4.36 Mathlib tactic proof bodies (WITHOUT sorry/admit/axiom, indented by 2 spaces, "
            "each closing the goal cleanly using valid Lean 4 tactics such as nlinarith, positivity, field_simp, omega, "
            "ZMod.intCast_eq_intCast_iff, Real.sum_le_exp_of_nonneg, Finset.sum_mul_sq_le_sq_mul_sq, sq_nonneg, mul_nonneg, "
            "EuclideanGeometry.angle_eq_angle_of_dist_eq, EuclideanGeometry.angle_add_angle_add_angle_eq_pi, "
            "EuclideanGeometry.dist_sq_eq_dist_sq_add_dist_sq_iff_angle_eq_pi_div_two, "
            "EuclideanGeometry.Sphere.angle_eq_pi_div_two_iff_mem_sphere_of_isDiameter, "
            "EuclideanGeometry.mul_dist_add_mul_dist_eq_mul_dist_of_cospherical, EuclideanGeometry.mul_dist_le_mul_dist_add_mul_dist, "
            "EuclideanGeometry.inversion_inversion, EuclideanGeometry.dist_inversion_center, EuclideanGeometry.Sphere.IsTangentAt.dist_sq_eq_of_mem, "
            "EuclideanGeometry.side_side_side, EuclideanGeometry.similar_of_angle_angle, Affine.Simplex.dist_circumcenter_eq_circumradius, "
            "Affine.Triangle.altitudeFoot_mem_ninePointCircle, Wbtw.dist_add_dist, orthogonalProjection_mem, "
            "AffineSubspace.mem_perpBisector_iff_dist_eq, EuclideanSpace.dist_sq_eq, EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two, "
            "or `have h_sub : ... := by ...`). Keep reasoning brief; avoid repeating phrases. Return complete multi-line bodies, not single lines.\n\n"
            + examples_txt
            + f"Target theorem:\n{header}\n"
            + hint_block
            + (f"Previous compiler error to fix:\n{prior_error}\n" if prior_error else "")
            + 'Return JSON ONLY: {"tactics": ["  tactic1", "  tactic2", "  tactic3"]}'
        )
        content = self._call_chat("You are a formal Lean 4 Mathlib tactic synthesizer.", prompt, temperature=0.2)
        obj = _extract_json_object(content)
        if not obj:
            return ()
        out: list[tuple[str, str]] = []
        for idx, tac in enumerate(obj.get("tactics") or []):
            indented = _clean_tactic_item(tac)
            if indented:
                out.append((f"llm_prop_{idx + 1}", indented))
        return tuple(out)

    def propose_subgoals(
        self,
        header: str,
        *,
        retrieved_lemmas: Sequence[str] = (),
        retrieved_proofs: Sequence[tuple[str, str]] = (),
        prior_error: str | None = None,
    ) -> Sequence[tuple[str, str]]:
        """Propose intermediate stepping-stone Lean 4 lemmas (`have h_sub : <prop>`) + closing tactics."""
        if not self.is_configured:
            return ()
        examples_txt = ""
        if retrieved_proofs:
            examples_txt = "Solved reference patterns:\n" + "\n".join(code.strip()[:240] for _s, code in retrieved_proofs[:2]) + "\n\n"
        prompt = (
            "Given this unsolved Lean 4 theorem, propose up to 2 concise intermediate helper lemmas `subgoal` "
            "(valid Lean 4 Prop using variables already in scope) plus a short `closing` tactic using `h_sub`. NO sorry/admit.\n\n"
            + examples_txt
            + f"Target:\n{header}\n"
            + (f"Error context:\n{prior_error[:500]}\n" if prior_error else "")
            + 'Return JSON ONLY: {"subgoals": [{"subgoal": "0 ≤ ...", "closing": "  nlinarith [h_sub]"}]}'
        )
        content = self._call_chat("You decompose hard Lean 4 theorems into provable subgoals.", prompt, temperature=0.25)
        obj = _extract_json_object(content)
        if not obj:
            return ()
        out: list[tuple[str, str]] = []
        for item in (obj.get("subgoals") or [])[:2]:
            if not isinstance(item, dict):
                continue
            sg = str(item.get("subgoal") or "").strip()
            cl_raw = str(item.get("closing") or "  nlinarith [h_sub]").strip("\n")
            if not sg or re.search(r"\b(sorry|admit|axiom|opaque)\b", sg):
                continue
            cl_ind = _clean_tactic_item(cl_raw) or "  nlinarith [h_sub]"
            out.append((sg, cl_ind))
        return tuple(out)

    def propose_next_steps(
        self,
        header: str,
        state_txt: str,
        prefix_tactics: Sequence[str] = (),
        *,
        retrieved_lemmas: Sequence[str] = (),
        retrieved_proofs: Sequence[tuple[str, str]] = (),
    ) -> Sequence[tuple[str, str]]:
        """Propose 3 distinct single-step or closing Lean 4 tactics from a live `trace_state`."""
        if not self.is_configured:
            return ()
        hint_items: list[str] = list(dict.fromkeys(str(x).strip() for x in retrieved_lemmas if str(x).strip()))
        if not any(":" in x for x in hint_items):
            enriched = _retrieve_goal_lemmas(header, cur_state=state_txt, limit=8, include_signatures=True)
            hint_items = list(dict.fromkeys([*enriched, *hint_items]))
        hint_block = (
            "Verified Mathlib lemmas for this state (do NOT invent unseen names):\n"
            + "\n".join(f"  - {h}" for h in hint_items[:8])
            + "\n"
            if hint_items
            else ""
        )
        prefix_block = "\n".join(prefix_tactics) if prefix_tactics else "(none — root goal)"
        prompt = (
            "Given a Lean 4.36 proof prefix and the LIVE remaining goal state, output up to 4 distinct next tactic steps.\n"
            "Mix useful goal-transforming forward steps (e.g. `intro h`, `constructor`, `by_contra hc`, `push_neg at *`, "
            "`field_simp`, `ring_nf at *`, `rcases ... with ...`, `rw [...]`, `have h : ... := (by ...)`) and direct closers "
            "(`nlinarith [...]`, `linarith`, `omega`, `exact ...`, `decide`, `ring`). NO sorry/admit/axiom.\n\n"
            f"Theorem:\n{header}\n\n"
            f"Applied prefix so far:\n{prefix_block}\n\n"
            f"Current live goal state:\n{state_txt[:900]}\n"
            + hint_block
            + 'Return JSON ONLY: {"steps": ["  step1", "  step2", "  step3", "  step4"]}'
        )
        content = self._call_chat("You run best-first tactic search over Lean 4 Mathlib states.", prompt, temperature=0.25)
        obj = _extract_json_object(content)
        if not obj:
            return ()
        out: list[tuple[str, str]] = []
        for idx, st in enumerate((obj.get("steps") or [])[:4]):
            indented = _clean_tactic_item(st)
            if indented:
                out.append((f"bfs_step_{idx + 1}", indented))
        return tuple(out)


_GEOM_NOISE_WORDS = frozenset(
    {
        "theorem",
        "lemma",
        "section",
        "variable",
        "open",
        "Prop",
        "Type",
        "Sort",
        "Real",
        "Nat",
        "Int",
        "Bool",
        "sorry",
        "Mathlib",
        "Tactic",
        "NormedAddCommGroup",
        "InnerProductSpace",
        "MetricSpace",
        "NormedAddTorsor",
        "PseudoMetricSpace",
        "NormedSpace",
        "Fintype",
        "Fin",
    }
)


def _retrieve_goal_lemmas(
    header: str,
    *,
    cur_state: str | None = None,
    limit: int = 8,
    include_signatures: bool = False,
    workspace_dir: str | Path = DEFAULT_LEAN_WORKSPACE,
    imports: Sequence[str] = (),
) -> tuple[str, ...]:
    """Retrieve Mathlib declarations relevant to both theorem header and live tactic state."""
    tokens: list[str] = []

    def _add_tok(tok: str) -> None:
        if tok and tok not in tokens:
            tokens.append(tok)

    combined = f"{header}\n{cur_state or ''}"
    symbol_map = (
        ("∠", ("angle", "EuclideanGeometry")),
        ("∫", ("integral", "intervalIntegral", "MeasureTheory")),
        ("∑", ("sum", "Finset")),
        ("∏", ("prod", "Finset")),
        ("‖", ("norm", "InnerProductSpace")),
        ("Tendsto", ("tendsto", "Filter")),
        ("HasDerivAt", ("deriv", "HasDerivAt")),
        ("HasFDerivAt", ("fderiv", "HasFDerivAt")),
        ("EuclideanSpace", ("EuclideanSpace", "dist")),
        ("SimpleGraph", ("SimpleGraph", "Adj")),
        ("Matrix", ("Matrix", "PosDef")),
        ("ZMod", ("ZMod", "zmod")),
        ("Nat.Prime", ("Prime", "Nat")),
        ("ConvexOn", ("ConvexOn", "convex")),
    )
    for marker, extras in symbol_map:
        if marker in combined:
            for ex in extras:
                _add_tok(ex)

    # Prioritize tokens appearing near the active goal `⊢` first
    state_goal = cur_state.split("⊢", 1)[1] if cur_state and "⊢" in cur_state else (cur_state or "")
    for chunk in (state_goal, cur_state or "", header):
        for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", chunk):
            if t in _GEOM_NOISE_WORDS or len(t) <= 2:
                continue
            _add_tok(t)
    if not tokens:
        return ()
    try:
        idx = get_mathlib_lemma_index(workspace_dir)
        allowed_imps = imports if imports else None
        if include_signatures:
            return tuple(idx.retrieve_hints(tokens[:14], limit=limit, allowed_imports=allowed_imps))
        hits = idx.retrieve(tokens[:14], limit=limit, allowed_imports=allowed_imps)
        return tuple(h.name for h in hits)
    except Exception:
        return ()


_PROOF_FEATURE_MARKERS = (
    "Real.exp",
    "Real.cos",
    "Real.sin",
    "Real.log",
    "InnerProductSpace",
    "EuclideanSpace",
    "EuclideanGeometry",
    "perpBisector",
    "IsDiameter",
    "midpoint",
    "Collinear",
    "Wbtw",
    "segment",
    "orthogonalProjection",
    "inversion",
    "IsTangentAt",
    "Congruent",
    "Similar",
    "Cospherical",
    "circumcenter",
    "ninePointCircle",
    "altitudeFoot",
    "Sphere",
    "dist",
    "∠",
    "ZMod",
    "Finset.sum",
    "Finset.range",
    "Nat.Prime",
    "Complex",
    "ConvexOn",
    "intervalIntegral",
    "deriv",
    "Matrix",
    "%",
    "/",
    "‖",
    "ℝ",
    "ℤ",
    "ℕ",
    "ℂ",
    "∑",
    "abs",
    "sq_nonneg",
)


def retrieve_similar_lean_proofs(
    store: ExperienceStore | None,
    header: str,
    *,
    limit: int = 3,
) -> tuple[tuple[str, str], ...]:
    """Retrieve the top `k` previously proved Lean 4 Mathlib proofs matching domain features & tokens."""
    if store is None or limit <= 0:
        return ()
    m_thm = re.search(r"\btheorem\s+([A-Za-z_][A-Za-z0-9_.']*)\b", header)
    self_name = m_thm.group(1) if m_thm else ""
    goal_markers = {mk for mk in _PROOF_FEATURE_MARKERS if mk in header}
    goal_words = {
        w
        for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}", header)
        if w not in {"theorem", "lemma", "sorry", "by", "Prop", "Type"}
    }

    candidates: list[tuple[str, str]] = []
    seen_codes: set[str] = set()
    try:
        for row in store.list_theorem_runs(status="PROVED", limit=350):
            if row.get("lean4_verified") and row.get("lean4_code"):
                code = str(row["lean4_code"]).strip()
                stmt = str(row.get("statement") or row.get("title") or "").strip()
                if code and "sorry" not in code and code not in seen_codes:
                    seen_codes.add(code)
                    candidates.append((stmt, code))
    except Exception:
        pass
    try:
        for qrow in store.fetch_stage8_queue(status="PROVED", limit=350):
            code = str(qrow.get("proof_code") or "").strip()
            stmt = str(qrow.get("statement") or qrow.get("title") or "").strip()
            if code and "sorry" not in code and code not in seen_codes:
                seen_codes.add(code)
                candidates.append((stmt, code))
    except Exception:
        pass

    geom_mk_set = {
        "EuclideanSpace",
        "EuclideanGeometry",
        "perpBisector",
        "IsDiameter",
        "midpoint",
        "Collinear",
        "Sphere",
        "dist",
        "∠",
        "PseudoMetricSpace",
    }
    goal_is_geom = bool(goal_markers & geom_mk_set)

    scored: list[tuple[float, int, str, str]] = []
    for idx, (stmt, code) in enumerate(candidates):
        if self_name and re.search(rf"\b{re.escape(self_name)}\b", code):
            continue
        blob = f"{stmt}\n{code}"
        cand_markers = {mk for mk in _PROOF_FEATURE_MARKERS if mk in blob}
        mk_hits = len(goal_markers & cand_markers)
        cand_words = {
            w
            for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}", blob)
            if w not in {"theorem", "lemma", "import", "Mathlib", "Tactic"}
        }
        word_hits = len(goal_words & cand_words)
        geom_bonus = 4.0 if (goal_is_geom and (cand_markers & geom_mk_set)) else 0.0
        score = mk_hits * 3.5 + min(6.0, float(word_hits)) * 0.7 + geom_bonus - (0.2 if len(code) > 600 else 0.0)
        if score > 0.5:
            scored.append((score, -idx, stmt, code))
    scored.sort(reverse=True)
    return tuple((s, c) for _sc, _ni, s, c in scored[:limit])


def _learned_proof_memory_tactics(
    store: ExperienceStore | None,
    header: str,
    *,
    limit: int = 4,
) -> list[tuple[str, str]]:
    """Adapt tactic idioms & lemmas from previously proved RAG memory theorems."""
    if store is None:
        return []
    mem_proofs = retrieve_similar_lean_proofs(store, header, limit=limit)
    out: list[tuple[str, str]] = []
    seen_tacs: set[str] = set()
    # Extract local hypothesis names so we can try binding them to `exact <lemma> h`
    hyp_names = [
        h
        for grp in re.findall(r"\(([^():]+):\s*[^()]+\)", header)
        for h in grp.split()
        if h.strip().isidentifier() and h.startswith("h")
    ]
    for idx, (_stmt, code) in enumerate(mem_proofs):
        m_by = re.search(r":=\s*by\b(.*)$", code, flags=re.DOTALL)
        if m_by is None:
            continue
        tac_body = m_by.group(1).strip("\r\n")
        lines = [ln for ln in tac_body.splitlines() if ln.strip()]
        if not lines or len(lines) > 4:
            continue
        norm_tac = "\n".join("  " + ln.strip() for ln in lines)
        if norm_tac not in seen_tacs and len(norm_tac) <= 260:
            seen_tacs.add(norm_tac)
            out.append((f"mem_replay_{idx}", norm_tac))
        for lem in re.findall(
            r"\b((?:EuclideanGeometry|InnerProductSpace|AffineSubspace|Real|Int|Nat|ZMod)\.[A-Za-z0-9_.']+|dist_triangle|abs_dist_sub_le)\b",
            tac_body,
        )[:2]:
            for cand in (
                f"  exact {lem}",
                f"  exact {lem} _ _ _",
                f"  simpa [sq, dist_comm] using {lem}",
                f"  simpa [sq, dist_comm] using {lem} _ _ _",
            ):
                if cand not in seen_tacs:
                    seen_tacs.add(cand)
                    out.append((f"mem_lemma_{idx}", cand))
            if hyp_names:
                c_h = f"  exact {lem} {hyp_names[0]}"
                if c_h not in seen_tacs:
                    seen_tacs.add(c_h)
                    out.append((f"mem_lemma_hyp_{idx}", c_h))
    return out[:10]


def _extract_header_context(header: str) -> str:
    """Extract binders and hypotheses between `theorem <name>` and top-level `:`."""
    m = re.search(r"\b(?:theorem|lemma)\s+[A-Za-z_][A-Za-z0-9_.']*\s*", header)
    rest = header[m.end() :] if m else header
    rest_no_by = re.sub(r":=\s*by\b.*$", "", rest, flags=re.DOTALL).strip()
    depth = 0
    for i, ch in enumerate(rest_no_by):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            return rest_no_by[:i].strip()
    return ""


def _extract_have_subgoals(tactic: str) -> list[tuple[str, str, str]]:
    """Extract `(hyp_name, prop_str, remaining_tail_after_have)` from LLM tactics with `have h : P := ...`."""
    out: list[tuple[str, str, str]] = []
    lines = tactic.splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"^\s*have\s+([A-Za-z_][A-Za-z0-9_']*)\s*:\s*(.+?)\s*:=\s*by\b", ln)
        if m:
            tail = "\n".join(ln_t for ln_t in lines[i + 1 :] if not re.match(r"^\s*\|", ln_t)).strip()
            out.append((m.group(1), m.group(2).strip(), tail))
    return out


def _try_recursive_subgoal(
    imports: tuple[str, ...],
    header: str,
    hyp_name: str,
    sub_prop: str,
    closing_hints: Sequence[str],
    *,
    store: ExperienceStore | None,
    proposer: LeanTacticProposer | None,
    timeout_s: float,
    workspace_dir: str | Path,
    record_memory: bool,
    depth: int,
    attempts_box: list[int],
    allow_pass1_heuristics: bool = True,
) -> tuple[str, str] | None:
    """Prove intermediate lemma `sub_prop` via Pass 1 + RAG prover, then close `header` using `hyp_name`."""
    if depth >= 1 or not sub_prop.strip() or "sorry" in sub_prop or "admit" in sub_prop:
        return None
    ctx = _extract_header_context(header)
    sub_name = f"mw_sub_{uuid.uuid5(uuid.NAMESPACE_DNS, sub_prop).hex[:8]}"
    sub_decl = f"theorem {sub_name} {ctx} : {sub_prop} := by" if ctx else f"theorem {sub_name} : {sub_prop} := by"
    sub_target = "\n".join(imports) + f"\n\n{sub_decl}\n"
    sub_res = prove_lean_theorem(
        sub_target,
        store=store,
        proposer=None if allow_pass1_heuristics else proposer,
        timeout_s=min(timeout_s, 20.0),
        workspace_dir=workspace_dir,
        record_memory=record_memory,
        _depth=depth + 1,
        allow_pass1_heuristics=allow_pass1_heuristics,
    )
    attempts_box[0] += sub_res.attempts
    if not sub_res.proved or not sub_res.winning_tactic:
        return None

    sub_lines = [ln.strip() for ln in sub_res.winning_tactic.splitlines() if ln.strip()]
    if len(sub_lines) == 1:
        have_prefix = f"  have {hyp_name} : {sub_prop} := (by {sub_lines[0]})"
    else:
        sub_body = "\n".join("    " + ln for ln in sub_lines)
        have_prefix = f"  have {hyp_name} : {sub_prop} := (by\n    {{\n{sub_body}\n    }})"
    closers = list(closing_hints) + [
        f"  linarith [{hyp_name}]",
        f"  nlinarith [{hyp_name}]",
        f"  nlinarith [{hyp_name}, sq_nonneg _]",
        f"  field_simp\n  nlinarith [{hyp_name}]",
        f"  simp_all [{hyp_name}]",
        "  positivity",
        "  omega",
        f"  exact {hyp_name}",
    ]
    seen_cl: set[str] = set()
    uniq_closers: list[str] = []
    for cl in closers:
        cl_norm = "\n".join("  " + ln.lstrip() for ln in cl.splitlines() if ln.strip())
        if cl_norm and cl_norm not in seen_cl:
            seen_cl.add(cl_norm)
            uniq_closers.append(cl_norm)
    if not uniq_closers:
        return None

    closer_cands = [(f"sub_{idx}", f"{have_prefix}\n{cl_norm}") for idx, cl_norm in enumerate(uniq_closers)]
    attempts_box[0] += 1
    b_res, b_hit = _fast_first_probe(
        imports,
        header,
        closer_cands,
        timeout_s=min(timeout_s, 30.0),
        workspace_dir=workspace_dir,
    )
    if b_res.ok and b_res.sorry_free:
        if b_hit is not None:
            _lbl, tac_one = closer_cands[b_hit]
            attempts_box[0] += 1
            r_one = verify_lean_proof(
                "\n".join(imports) + f"\n\n{header}\n{tac_one}\n",
                timeout_s=min(timeout_s, 30.0),
                workspace_dir=workspace_dir,
            )
            if r_one.ok and r_one.sorry_free:
                return (f"subgoal_{sub_res.winning_label or 'proved'}", tac_one)
        rejected_tmp: list[tuple[str, str]] = []
        hit_bis = _bisect_winning_tactic(
            imports,
            header,
            closer_cands,
            timeout_s=min(timeout_s, 30.0),
            workspace_dir=workspace_dir,
            attempts_box=attempts_box,
            rejected=rejected_tmp,
        )
        if hit_bis is not None:
            return (f"subgoal_{sub_res.winning_label or 'proved'}", hit_bis[1])
    elif any(tok in (b_res.error_summary or "").lower() for tok in ("unexpected ", "unknown ", "expected ")):
        # Retry standard closers without potentially malformed LLM closing hint
        std_cands = [(f"std_{idx}", f"{have_prefix}\n{cl_norm}") for idx, cl_norm in enumerate(uniq_closers[-6:])]
        attempts_box[0] += 1
        s_res, s_hit = _fast_first_probe(
            imports,
            header,
            std_cands,
            timeout_s=min(timeout_s, 30.0),
            workspace_dir=workspace_dir,
        )
        if s_res.ok and s_res.sorry_free and s_hit is not None:
            _lbl, tac_one = std_cands[s_hit]
            attempts_box[0] += 1
            r_one = verify_lean_proof(
                "\n".join(imports) + f"\n\n{header}\n{tac_one}\n",
                timeout_s=min(timeout_s, 30.0),
                workspace_dir=workspace_dir,
            )
            if r_one.ok and r_one.sorry_free:
                return (f"subgoal_{sub_res.winning_label or 'proved'}", tac_one)
    return None


def _fast_first_probe(
    imports: tuple[str, ...],
    header: str,
    tactics: Sequence[tuple[str, str]],
    *,
    timeout_s: float,
    workspace_dir: str | Path,
) -> tuple[LeanVerifyResult, int | None]:
    """Test whether ANY candidate closes the ENTIRE goal cleanly inside ONE `first | ...` Lean pass."""
    import textwrap

    arms = []
    for idx, (_lbl, tac) in enumerate(tactics):
        dedented = textwrap.dedent(tac).strip("\r\n")
        raw_lines = [ln for ln in dedented.splitlines() if ln.strip()]
        if not raw_lines:
            continue
        lines = [ln.strip() for ln in raw_lines]
        hit_tag = f'trace "MW_HIT:{idx}"'
        if any(
            ln.startswith(("|", "case ", "by_cases ", "by_contra ", "·", "intro ", "try "))
            or "induction " in ln
            or "rcases " in ln
            or "<;>" in ln
            or " try " in ln
            or ln.rstrip().endswith(("by", "{", "}"))
            for ln in lines
        ):
            inner = "\n".join(f"      {ln}" for ln in raw_lines)
            arms.append(f"  | ((\n{inner}\n      all_goals done); {hit_tag})")
        else:
            joined = "; ".join(lines)
            arms.append(f"  | (({joined}; done); {hit_tag})")
    first_body = "  first\n" + "\n".join(arms)
    full_src = (
        "\n".join(imports)
        + "\nset_option linter.unusedTactic false\nset_option linter.unreachableTactic false\n\n"
        + f"{header}\n{first_body}\n"
    )
    res = verify_lean_proof(full_src, timeout_s=timeout_s, workspace_dir=workspace_dir)
    hit_idx: int | None = None
    if res.ok and res.sorry_free:
        m = re.search(r"(?m)^MW_HIT:(\d+)\s*$", (res.stdout or "") + "\n" + (res.stderr or ""))
        if m:
            cand_i = int(m.group(1))
            if 0 <= cand_i < len(tactics):
                hit_idx = cand_i
    return res, hit_idx


def _bisect_winning_tactic(
    imports: tuple[str, ...],
    header: str,
    tactics: Sequence[tuple[str, str]],
    *,
    timeout_s: float,
    workspace_dir: str | Path,
    attempts_box: list[int],
    rejected: list[tuple[str, str]],
) -> tuple[str, str] | None:
    """Binary-search winning single tactic from a verified `first` slice in O(log N) Lean passes."""
    if not tactics:
        return None
    if len(tactics) == 1:
        lbl, tac = tactics[0]
        attempts_box[0] += 1
        r = verify_lean_proof("\n".join(imports) + f"\n\n{header}\n{tac}\n", timeout_s=timeout_s, workspace_dir=workspace_dir)
        if r.ok and r.sorry_free:
            return (lbl, tac)
        rejected.append((tac, r.error_summary or "single verify failed"))
        return None

    mid = len(tactics) // 2
    left = tactics[:mid]
    right = tactics[mid:]
    attempts_box[0] += 1
    rl, rl_hit = _fast_first_probe(imports, header, left, timeout_s=timeout_s, workspace_dir=workspace_dir)
    if rl.ok and rl.sorry_free:
        if rl_hit is not None:
            lbl, tac = left[rl_hit]
            attempts_box[0] += 1
            rs = verify_lean_proof("\n".join(imports) + f"\n\n{header}\n{tac}\n", timeout_s=timeout_s, workspace_dir=workspace_dir)
            if rs.ok and rs.sorry_free:
                return (lbl, tac)
            rejected.append((tac, rs.error_summary or "single verify failed"))
        hit = _bisect_winning_tactic(
            imports,
            header,
            left,
            timeout_s=timeout_s,
            workspace_dir=workspace_dir,
            attempts_box=attempts_box,
            rejected=rejected,
        )
        if hit is not None:
            return hit
    else:
        rejected.append((left[0][1], rl.error_summary or "left slice failed"))
    return _bisect_winning_tactic(
        imports,
        header,
        right,
        timeout_s=timeout_s,
        workspace_dir=workspace_dir,
        attempts_box=attempts_box,
        rejected=rejected,
    )


def _record_lean_prove_traces(
    store: ExperienceStore,
    res: LeanProveResult,
    *,
    rung: str = "stage8_prover",
) -> None:
    """Persist verified theorem & SFT/DPO contrastive tactic pairs into memory store."""
    sig = f"PROVER::{res.theorem_name}::{uuid.uuid5(uuid.NAMESPACE_DNS, res.header).hex[:10]}"
    if res.proved and res.winning_tactic:
        sft = [
            {"role": "system", "content": "You are Math Whiz Lean 4 Tactic Prover. Emit minimal sorry-free Mathlib 4 tactic proofs."},
            {"role": "user", "content": f"Prove in Lean 4:\n{res.header}"},
            {"role": "assistant", "content": f"```lean\n{res.full_lean_code.strip()}\n```"},
        ]
        contrast = [
            {
                "prompt": res.header,
                "chosen": res.winning_tactic.strip(),
                "rejected": rej_tac.strip() or "sorry",
                "error_hint": rej_err,
            }
            for rej_tac, rej_err in res.rejected_tactics[:4]
        ]
        geom_tags = (
            "EuclideanSpace",
            "EuclideanGeometry",
            "PseudoMetricSpace",
            "perpBisector",
            "IsDiameter",
            "Sphere",
            "midpoint",
            "∠",
            "dist ",
        )
        is_geom_thm = any(tok in res.full_lean_code for tok in geom_tags)
        store.upsert_theorem_run(
            canonical_sig=sig,
            title=res.theorem_name,
            topic="Lean 4 Geometry" if is_geom_thm else "Lean 4 Tactic Search",
            statement=res.header,
            domain_spec="Euclidean & Coordinate Geometry" if is_geom_thm else "Lean 4 Mathlib Freeform Prover",
            lhs_str=res.header,
            rhs_str="0",
            status="PROVED",
            proof_certificate=f"Proved via tactic '{res.winning_label}' ({res.attempts} attempt(s))",
            lemmas=list(res.retrieved_lemmas),
            counterexamples=[],
            barrier_tags=["geometry", "lean4"] if is_geom_thm else [],
            trace_steps=[
                {
                    "cycle": 1,
                    "tactic": res.winning_label or "tactic_search",
                    "goal_before": res.header,
                    "goal_after": "no goals",
                }
            ],
            sft_messages=sft,
            contrastive_pairs=contrast,
            source="lean_prover:geometry" if is_geom_thm else "lean_prover:tactic_search",
            cycles_used=res.attempts,
            rung=rung,
            lean4_verified=True,
            lean4_code=res.full_lean_code,
        )


def _wrap_have_by(tac: str) -> str:
    """Wrap trailing `have ... := by <single_tac>` in `(by ...)` so sequential combinators stay safe."""
    lines_out: list[str] = []
    for ln in tac.splitlines():
        ln_w = re.sub(r":=\s*by\s+(?!\()([^\n]+)$", r":= (by \1)", ln)
        lines_out.append(ln_w)
    return "\n".join(lines_out)


def _probe_lean_step_state(
    imports: tuple[str, ...],
    header: str,
    prefix_lines: Sequence[str],
    step_tac: str,
    *,
    timeout_s: float,
    workspace_dir: str | Path,
) -> tuple[bool, bool, str, LeanVerifyResult]:
    """Execute one tactic step in Lean 4 and capture whether it progressed plus its live goal state."""
    safe_step = _wrap_have_by(step_tac)
    full_prefix = "\n".join([*prefix_lines, safe_step]).strip("\n")
    probe_src = (
        "\n".join(imports)
        + f"\n\n{header}\n{full_prefix}\n  trace \"MW_STEP_OK\"\n  all_goals trace_state\n"
    )
    res = verify_lean_proof(probe_src, timeout_s=min(timeout_s, 20.0), workspace_dir=workspace_dir)
    out_txt = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
    if "MW_STEP_OK" not in out_txt:
        return False, False, "", res

    after_marker = out_txt.split("MW_STEP_OK", 1)[1].strip()
    # Check if the step closed ALL goals before trace_state ran
    if "⊢" not in after_marker and "unsolved goals" not in after_marker and "error:" not in after_marker:
        clean_src = "\n".join(imports) + f"\n\n{header}\n{full_prefix}\n"
        v_clean = verify_lean_proof(clean_src, timeout_s=min(timeout_s, 20.0), workspace_dir=workspace_dir)
        if v_clean.ok and v_clean.sorry_free:
            return True, True, "", v_clean

    if "error: unsolved goals" in after_marker:
        state_part = after_marker.split("error: unsolved goals", 1)[1].strip()
    else:
        state_part = after_marker
    if "⊢" not in state_part:
        return False, False, "", res
    return False, True, state_part[:900], res


def _best_first_proof_search(
    imports: tuple[str, ...],
    header: str,
    proposer: Any,
    *,
    init_state: str,
    retrieved_lemmas: Sequence[str],
    retrieved_proofs: Sequence[tuple[str, str]],
    timeout_s: float,
    workspace_dir: str | Path,
    allow_pass1_heuristics: bool,
    attempts_box: list[int],
    rejected: list[tuple[str, str]],
    max_expansions: int = 8,
    max_depth: int = 5,
    max_budget_s: float | None = None,
) -> tuple[tuple[str, str] | None, int]:
    """Best-first tactic tree search branching on live Lean 4 `trace_state` goal reduction."""
    t_start = time.perf_counter()
    budget_s = float(max_budget_s) if max_budget_s is not None else max(180.0, float(timeout_s) * 4.0)
    per_probe_timeout = max(float(timeout_s), 40.0)

    def _norm_s(s: str) -> str:
        return " ".join((s or "").split())

    def _gcount(s: str) -> int:
        return max(1, (s or "").count("⊢"))

    heap: list[tuple[int, int, int, int, tuple[str, ...], str]] = []
    seq = 0
    heapq.heappush(heap, (_gcount(init_state), 0, len(init_state), seq, (), init_state))
    visited: set[str] = {_norm_s(init_state)}
    expansions = 0

    auto_closers = (
        ("bfs_close_norm_num", "  all_goals norm_num"),
        ("bfs_close_linarith", "  all_goals linarith"),
        ("bfs_close_nlinarith", "  all_goals nlinarith"),
        ("bfs_close_omega", "  all_goals omega"),
        ("bfs_close_decide", "  all_goals decide"),
        ("bfs_close_ring", "  all_goals ring"),
        ("bfs_close_positivity", "  all_goals positivity"),
        ("bfs_close_simp_all", "  all_goals simp_all"),
    )

    while heap and expansions < max_expansions and (time.perf_counter() - t_start) < budget_s:
        _gc, depth, _slen, _sq, prefix, cur_state = heapq.heappop(heap)
        expansions += 1
        state_lemmas = _retrieve_goal_lemmas(
            header,
            cur_state=cur_state,
            limit=8,
            include_signatures=True,
            workspace_dir=workspace_dir,
            imports=imports,
        )
        merged_lemmas = tuple(dict.fromkeys([*state_lemmas, *retrieved_lemmas]))[:10]
        try:
            raw_steps = list(
                proposer.propose_next_steps(
                    header,
                    cur_state,
                    prefix,
                    retrieved_lemmas=merged_lemmas,
                    retrieved_proofs=retrieved_proofs,
                )
                or ()
            )
        except Exception:
            continue
        if not raw_steps:
            continue

        # 1. Batch-check whether ANY proposed step finishes the proof outright from `prefix`
        full_cands: list[tuple[str, str]] = []
        for lbl, st in raw_steps[:6]:
            safe_st = _wrap_have_by(st)
            full_tac = "\n".join([*prefix, safe_st])
            full_cands.append((lbl, full_tac))

        attempts_box[0] += 1
        b_res, b_hit = _fast_first_probe(
            imports,
            header,
            full_cands,
            timeout_s=per_probe_timeout,
            workspace_dir=workspace_dir,
        )
        if b_res.ok and b_res.sorry_free:
            hit_pair: tuple[str, str] | None = None
            if b_hit is not None:
                lbl_h, tac_h = full_cands[b_hit]
                attempts_box[0] += 1
                v_one = verify_lean_proof(
                    "\n".join(imports) + f"\n\n{header}\n{tac_h}\n",
                    timeout_s=per_probe_timeout,
                    workspace_dir=workspace_dir,
                )
                if v_one.ok and v_one.sorry_free:
                    hit_pair = (f"bfs_d{depth + 1}_{lbl_h}", tac_h)
            if hit_pair is None:
                bis = _bisect_winning_tactic(
                    imports,
                    header,
                    full_cands,
                    timeout_s=per_probe_timeout,
                    workspace_dir=workspace_dir,
                    attempts_box=attempts_box,
                    rejected=rejected,
                )
                if bis is not None:
                    hit_pair = (f"bfs_d{depth + 1}_{bis[0]}", bis[1])
            if hit_pair is not None:
                return hit_pair, attempts_box[0]

        if depth + 1 >= max_depth:
            continue

        # 2. Expand up to 4 forward steps that mutate/shrink the live Lean goal state
        terminal_only = {"norm_num", "decide", "ring", "omega", "positivity", "linarith", "nlinarith", "simp_all"}
        expanded_children = 0
        for lbl, st in raw_steps:
            if expanded_children >= 4 or (time.perf_counter() - t_start) >= budget_s:
                break
            st_stripped = " ".join(st.strip().split())
            if st_stripped in terminal_only:
                continue
            attempts_box[0] += 1
            closed_all, step_ok, new_state, step_res = _probe_lean_step_state(
                imports,
                header,
                prefix,
                st,
                timeout_s=per_probe_timeout,
                workspace_dir=workspace_dir,
            )
            if closed_all:
                return (f"bfs_d{depth + 1}_{lbl}", "\n".join([*prefix, _wrap_have_by(st)])), attempts_box[0]
            if not step_ok:
                rejected.append((st, step_res.error_summary or "bfs forward step failed"))
                continue
            expanded_children += 1
            safe_st = _wrap_have_by(st)
            new_prefix = (*prefix, safe_st)

            # Optional hybrid check: did this neural/structural step reduce the state so built-ins close it?
            if allow_pass1_heuristics:
                close_cands = [
                    (f"{lbl}_{cl_lbl}", "\n".join([*new_prefix, cl_tac]))
                    for cl_lbl, cl_tac in auto_closers
                ]
                attempts_box[0] += 1
                c_res, c_hit = _fast_first_probe(
                    imports,
                    header,
                    close_cands,
                    timeout_s=per_probe_timeout,
                    workspace_dir=workspace_dir,
                )
                if c_res.ok and c_res.sorry_free:
                    c_pair: tuple[str, str] | None = None
                    if c_hit is not None:
                        cl_l, cl_t = close_cands[c_hit]
                        attempts_box[0] += 1
                        vc = verify_lean_proof(
                            "\n".join(imports) + f"\n\n{header}\n{cl_t}\n",
                            timeout_s=min(timeout_s, 20.0),
                            workspace_dir=workspace_dir,
                        )
                        if vc.ok and vc.sorry_free:
                            c_pair = (f"bfs_d{depth + 1}_{cl_l}", cl_t)
                    if c_pair is None:
                        bis_c = _bisect_winning_tactic(
                            imports,
                            header,
                            close_cands,
                            timeout_s=min(timeout_s, 20.0),
                            workspace_dir=workspace_dir,
                            attempts_box=attempts_box,
                            rejected=rejected,
                        )
                        if bis_c is not None:
                            c_pair = (f"bfs_d{depth + 1}_{bis_c[0]}", bis_c[1])
                    if c_pair is not None:
                        return c_pair, attempts_box[0]

            norm_new = _norm_s(new_state)
            if norm_new and norm_new not in visited:
                visited.add(norm_new)
                seq += 1
                heapq.heappush(heap, (_gcount(new_state), depth + 1, len(new_state), seq, new_prefix, new_state))

    return None, attempts_box[0]


_CLOSED_GOAL_ERR_RE = re.compile(
    r"(?:<stdin>|[^:\s]+\.lean):(\d+):\d+:\s*error:\s*(?:Goal was closed before the tactic could be applied|no goals to be solved)",
    re.IGNORECASE,
)


_MATHLIB429_DIRECT_RENAMES: dict[str, tuple[str, ...]] = {
    "Real.pi_gt_314": ("Real.pi_gt_d2",),
    "Real.pi_lt_315": ("Real.pi_lt_d2",),
    "Real.pi_gt_31415": ("Real.pi_gt_d4",),
    "Real.pi_lt_31416": ("Real.pi_lt_d4",),
    "Real.pi_gt_3141592": ("Real.pi_gt_d6",),
    "Real.pi_lt_3141593": ("Real.pi_lt_d6",),
    "Real.sqrt_eq_iff_sq_eq": ("Real.sqrt_eq_iff_eq_sq",),
    "sqrt_eq_iff_sq_eq": ("Real.sqrt_eq_iff_eq_sq",),
    "pi_gt_314": ("Real.pi_gt_d2",),
    "pi_lt_315": ("Real.pi_lt_d2",),
    "pi_gt_31415": ("Real.pi_gt_d4",),
    "pi_lt_31416": ("Real.pi_lt_d4",),
    "pi_gt_3141592": ("Real.pi_gt_d6",),
    "pi_lt_3141593": ("Real.pi_lt_d6",),
    "Real.sqrt_mul_self_eq_abs": ("Real.sqrt_sq_eq_abs",),
    "Int.emod_eq_of_lt": ("Int.emod_eq_of_lt",),
}


def _try_auto_rewrite_unknown_mathlib_ident(
    imports: tuple[str, ...],
    header: str,
    tactic_body: str,
    verify_res: LeanVerifyResult,
    *,
    timeout_s: float,
    workspace_dir: str | Path,
) -> tuple[str, LeanVerifyResult] | None:
    """Deterministically rescue Lean 4.9 -> Mathlib 4.29 renamed identifiers via direct/fuzzy lookup + kernel check."""
    try:
        idx = get_mathlib_lemma_index(workspace_dir)
    except Exception:
        return None
    prefix_text = "\n".join(imports) + f"\n\n{header}\n"
    cur_tac = tactic_body
    cur_res = verify_res
    for _step in range(2):
        err_blob = "\n".join(
            part for part in (cur_res.error_summary, cur_res.stdout, cur_res.stderr) if part
        )
        missing = _extract_missing_lean_identifiers(err_blob)
        if not missing:
            return None
        # Match either the full qualified name OR its unqualified suffix (e.g. `open Real` + `sqrt_eq_iff_sq_eq`)
        target_ident = None
        token_in_body = None
        for m in missing:
            if m in cur_tac:
                target_ident = m
                token_in_body = m
                break
            short_m = m.rsplit(".", 1)[-1]
            if len(short_m) >= 4 and re.search(rf"(?<![A-Za-z0-9_.']){re.escape(short_m)}(?![A-Za-z0-9_.'])", cur_tac):
                target_ident = m
                token_in_body = short_m
                break
        if not target_ident or not token_in_body:
            return None

        cand_names: list[str] = list(_MATHLIB429_DIRECT_RENAMES.get(target_ident, ()))
        cand_names.extend(_MATHLIB429_DIRECT_RENAMES.get(token_in_body, ()))
        hits = idx.lookup_by_suffix(target_ident, limit=3)
        for h in hits:
            if h.name and h.name not in cand_names:
                cand_names.append(h.name)
        cand_names = [c for c in cand_names if c and c != target_ident and c != token_in_body][:3]
        if not cand_names:
            return None

        progressed = False
        for cname in cand_names:
            rewritten = re.sub(
                rf"(?<![A-Za-z0-9_.']){re.escape(token_in_body)}(?![A-Za-z0-9_.'])",
                cname,
                cur_tac,
            )
            if rewritten == cur_tac:
                continue
            v = verify_lean_proof(f"{prefix_text}{rewritten}\n", timeout_s=min(timeout_s, 25.0), workspace_dir=workspace_dir)
            if v.ok and v.sorry_free:
                return rewritten, v
            new_blob = "\n".join(part for part in (v.error_summary, v.stdout, v.stderr) if part)
            new_missing = _extract_missing_lean_identifiers(new_blob)
            if not new_missing:
                t2 = _try_auto_truncate_closed_goal_proof(imports, header, rewritten, v, timeout_s=min(timeout_s, 20.0), workspace_dir=workspace_dir)
                if t2 is not None:
                    return t2
                c2 = _try_auto_close_unsolved_goals(imports, header, rewritten, v, timeout_s=min(timeout_s, 20.0), workspace_dir=workspace_dir)
                if c2 is not None:
                    return c2
            elif target_ident not in new_missing and len(new_missing) <= len(missing):
                # Fixed this identifier; loop once more to fix a second missing identifier (e.g. pi_gt + pi_lt)
                cur_tac = rewritten
                cur_res = v
                progressed = True
                break
        if not progressed:
            return None
    return None


def _try_auto_close_unsolved_goals(
    imports: tuple[str, ...],
    header: str,
    tactic_body: str,
    verify_res: LeanVerifyResult,
    *,
    timeout_s: float,
    workspace_dir: str | Path,
) -> tuple[str, LeanVerifyResult] | None:
    """Rescue partial Lean 4 proofs that compiled cleanly up to `unsolved goals` by applying Lean 4.36 fast closers."""
    err_blob = "\n".join(
        part for part in (verify_res.error_summary, verify_res.stdout, verify_res.stderr) if part
    )
    if "unsolved goals" not in err_blob.lower():
        return None
    # Skip if there are earlier hard compiler errors (syntax/unknown/type mismatch) before unsolved goals
    err_lines = [ln for ln in err_blob.splitlines() if "error:" in ln.lower()]
    if any("unsolved goals" not in ln.lower() for ln in err_lines):
        return None
    tac_lines = [ln for ln in tactic_body.splitlines() if ln.strip()]
    if not tac_lines:
        return None
    # Match indentation of the top-level proof body (minimum non-empty leading spaces, default 2)
    indents = [len(ln) - len(ln.lstrip(" ")) for ln in tac_lines]
    base_indent = " " * (min(indents) if indents else 2)
    prefix_text = "\n".join(imports) + f"\n\n{header}\n"
    closers = (
        f"{base_indent}all_goals (first | omega | linarith | nlinarith | positivity | norm_num | ring_nf | grind | simp_all | aesop | tauto | decide)",
        f"{base_indent}all_goals ((try ring_nf); (try field_simp); first | linarith | nlinarith | positivity | norm_num | omega | grind | simp_all | aesop)",
    )
    for closer in closers:
        cand_tac = tactic_body.rstrip() + "\n" + closer
        v = verify_lean_proof(f"{prefix_text}{cand_tac}\n", timeout_s=min(timeout_s, 25.0), workspace_dir=workspace_dir)
        if v.ok and v.sorry_free:
            return cand_tac, v
    return None


def _try_auto_truncate_closed_goal_proof(
    imports: tuple[str, ...],
    header: str,
    tactic_body: str,
    verify_res: LeanVerifyResult,
    *,
    timeout_s: float,
    workspace_dir: str | Path,
) -> tuple[str, LeanVerifyResult] | None:
    """Rescue proofs that already closed the goal but errored on a redundant trailing tactic line.

    When Lean 4 reports `Goal was closed before the tactic could be applied` or
    `no goals to be solved` at line L inside the tactic body, truncating from line L
    onward and re-verifying against the Lean 4 kernel yields a 100% sorry-free proof.
    """
    prefix_text = "\n".join(imports) + f"\n\n{header}\n"
    prefix_line_count = len(prefix_text.splitlines())
    cur_tac = tactic_body
    cur_res = verify_res
    for _ in range(2):
        err_blob = "\n".join(
            part for part in (cur_res.error_summary, cur_res.stdout, cur_res.stderr) if part
        )
        m = _CLOSED_GOAL_ERR_RE.search(err_blob)
        if not m:
            return None
        err_line = int(m.group(1))
        tac_lines = cur_tac.splitlines()
        cut_idx = err_line - 1 - prefix_line_count
        if cut_idx < 1 or cut_idx >= len(tac_lines):
            return None
        trimmed_tac = "\n".join(tac_lines[:cut_idx]).rstrip()
        dropped_line_tac = "\n".join([*tac_lines[:cut_idx], *tac_lines[cut_idx + 1 :]]).rstrip()
        candidates = [c for c in (dropped_line_tac, trimmed_tac) if c.strip() and c != cur_tac]
        if not candidates:
            return None
        next_tac = None
        next_res = None
        for cand in candidates:
            v = verify_lean_proof(f"{prefix_text}{cand}\n", timeout_s=timeout_s, workspace_dir=workspace_dir)
            if v.ok and v.sorry_free:
                return cand, v
            if next_tac is None:
                next_tac, next_res = cand, v
        cur_tac = next_tac or cur_tac
        cur_res = next_res or cur_res
    return None


def prove_lean_theorem(
    lean_target: str,
    *,
    store: ExperienceStore | None = None,
    proposer: LeanTacticProposer | None = None,
    timeout_s: float = 60.0,
    workspace_dir: str | Path = DEFAULT_LEAN_WORKSPACE,
    record_memory: bool = True,
    _depth: int = 0,
    allow_pass1_heuristics: bool = True,
    overall_budget_s: float | None = None,
    check_falsifier: bool = True,
    prior_rejected: Sequence[tuple[str, str]] = (),
    extra_hints: Sequence[str] = (),
) -> LeanProveResult:
    """Autonomously search for a sorry-free Lean 4 proof of an arbitrary theorem header."""
    t0 = time.perf_counter()
    deadline_ts = t0 + (
        float(overall_budget_s)
        if overall_budget_s is not None
        else (max(float(timeout_s) * 2.2, 95.0) if _depth == 0 else max(float(timeout_s), 25.0))
    )
    imports, header, thm_name = _split_imports_and_header(lean_target)
    base_retrieved = _retrieve_goal_lemmas(header, workspace_dir=workspace_dir, imports=imports)
    retrieved = tuple(dict.fromkeys([*(str(h) for h in extra_hints if str(h).strip()), *base_retrieved]))[:8]

    if check_falsifier:
        try:
            from math_whiz.stage8_researcher import passes_numerical_falsifier

            ok_num, reason_num = passes_numerical_falsifier(
                lean_target,
                trials=20,
                seed=42,
                allow_lean_typecheck=False,
            )
            r_low = str(reason_num or "").lower()
            if not ok_num and any(
                tok in r_low for tok in ("counterexample", "violated", "indefinite quadratic", "trivial constant")
            ):
                err_s = f"Numerical falsifier: {reason_num}"
                if store is not None and record_memory:
                    sig = f"TRAP::{thm_name}::{uuid.uuid5(uuid.NAMESPACE_DNS, header).hex[:10]}"
                    store.upsert_theorem_run(
                        canonical_sig=sig,
                        title=thm_name,
                        topic="Lean 4 Trap Refutation",
                        statement=header,
                        domain_spec="Numerical Counterexample Guard",
                        lhs_str=header,
                        rhs_str="False",
                        status="REFUTED",
                        proof_certificate=err_s,
                        lemmas=[],
                        counterexamples=[{"reason": reason_num}],
                        barrier_tags=["numerical_falsifier", "trap"],
                        trace_steps=[
                            {
                                "cycle": 0,
                                "tactic": "numerical_falsifier",
                                "goal_before": header,
                                "goal_after": err_s,
                            }
                        ],
                        sft_messages=[
                            {
                                "role": "system",
                                "content": "You are Math Whiz Formal Critic. Identify false conjectures with concrete counterexamples rather than hallucinating proofs.",
                            },
                            {"role": "user", "content": f"Verify or refute in Lean 4:\n{header}"},
                            {
                                "role": "assistant",
                                "content": json.dumps({"impossible_or_false": True, "reason": reason_num}, ensure_ascii=False),
                            },
                        ],
                        contrastive_pairs=[
                            {
                                "prompt": header,
                                "chosen": f"-- REFUTED: {reason_num}",
                                "rejected": "  nlinarith",
                                "error_hint": err_s,
                            }
                        ],
                        source="lean_prover:numerical_falsifier",
                        cycles_used=0,
                        rung="stage8_prover",
                        lean4_verified=False,
                        lean4_code="",
                    )
                return LeanProveResult(
                    proved=False,
                    theorem_name=thm_name,
                    header=header,
                    winning_label=None,
                    winning_tactic=None,
                    full_lean_code="",
                    retrieved_lemmas=retrieved,
                    attempts=0,
                    rejected_tactics=tuple(prior_rejected),
                    error_summary=err_s,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
        except Exception:
            pass

    candidates = _build_candidate_tactics(header, retrieved) if allow_pass1_heuristics else []
    learned_mem: list[tuple[str, str]] = []
    if allow_pass1_heuristics and store is not None:
        learned = _learned_proof_memory_tactics(store, header, limit=4)
        if learned:
            seen_base = {tac for _lbl, tac in candidates}
            learned_mem = [(lbl, tac) for lbl, tac in learned if tac not in seen_base]
    rejected: list[tuple[str, str]] = list(prior_rejected)
    attempts_box = [0]
    last_err: str | None = None

    # Pass 1: screen domain/fast tactics first, then learned RAG replay, retrieved-lemma simp, and induction
    non_ind = [(lbl, tac) for lbl, tac in candidates if not lbl.startswith(("nat_ind_", "finset_range_ind_", "mathlib_simp_"))]
    idx_simp_cands = [(lbl, tac) for lbl, tac in candidates if lbl.startswith("mathlib_simp_")]
    ind_cands = [(lbl, tac) for lbl, tac in candidates if lbl.startswith(("nat_ind_", "finset_range_ind_"))]
    phases = [c for c in (non_ind, learned_mem, idx_simp_cands, ind_cands) if c] if allow_pass1_heuristics else []

    for phase in phases:
        is_idx_simp = phase is idx_simp_cands
        attempts_box[0] += 1
        first_res, hit_idx = _fast_first_probe(imports, header, phase, timeout_s=timeout_s, workspace_dir=workspace_dir)
        if not is_idx_simp or not last_err:
            if not (is_idx_simp and first_res.error_summary and any(tok in first_res.error_summary.lower() for tok in ("unknown identifier", "unknown constant"))):
                last_err = first_res.error_summary
        if not first_res.available:
            return LeanProveResult(
                proved=False,
                theorem_name=thm_name,
                header=header,
                winning_label=None,
                winning_tactic=None,
                full_lean_code="",
                retrieved_lemmas=retrieved,
                attempts=attempts_box[0],
                error_summary="Lean 4 binary not available",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        if first_res.ok and first_res.sorry_free:
            hit: tuple[str, str] | None = None
            if hit_idx is not None:
                lbl, tac = phase[hit_idx]
                attempts_box[0] += 1
                verify_single = verify_lean_proof(
                    "\n".join(imports) + f"\n\n{header}\n{tac}\n",
                    timeout_s=timeout_s,
                    workspace_dir=workspace_dir,
                )
                if verify_single.ok and verify_single.sorry_free:
                    hit = (lbl, tac)
                else:
                    rejected.append((tac, verify_single.error_summary or "single verify failed"))
            if hit is None:
                hit = _bisect_winning_tactic(
                    imports,
                    header,
                    phase,
                    timeout_s=timeout_s,
                    workspace_dir=workspace_dir,
                    attempts_box=attempts_box,
                    rejected=rejected,
                )
            if hit is not None:
                lbl, tac = hit
                full_code = "\n".join(imports) + f"\n\n{header}\n{tac}\n"
                out = LeanProveResult(
                    proved=True,
                    theorem_name=thm_name,
                    header=header,
                    winning_label=lbl,
                    winning_tactic=tac,
                    full_lean_code=full_code,
                    retrieved_lemmas=retrieved,
                    attempts=attempts_box[0],
                    rejected_tactics=tuple(rejected),
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
                if store is not None and record_memory:
                    _record_lean_prove_traces(store, out)
                return out
        elif not is_idx_simp:
            for _r_lbl, r_tac in phase[:2]:
                rejected.append((r_tac, first_res.error_summary or "phase failed"))

    attempts = attempts_box[0]

    # Pass 2: Multi-turn error-, RAG-memory- & subgoal-guided proposer
    active_prop = proposer or OpenAICompatTacticProposer()
    can_propose = proposer is not None or bool(getattr(active_prop, "is_configured", False))
    if can_propose:
        retrieved_proofs = retrieve_similar_lean_proofs(store, header, limit=3)
        goal_hint = last_err
        # Extract live unsolved goal context via Lean 4 `trace_state` when guiding multi-step LLM search
        trace_src = "\n".join(imports) + f"\n\n{header}\n  try intros\n  trace_state\n"
        attempts += 1
        tr = verify_lean_proof(trace_src, timeout_s=min(timeout_s, 30.0), workspace_dir=workspace_dir)
        prior_block = ""
        if prior_rejected:
            prior_block = "\nPrior failed tactics (do NOT repeat):\n" + "\n".join(
                f"  - {tac.strip()[:90]} -> {err[:120]}" for tac, err in list(prior_rejected)[-3:]
            )
        repair_lemmas = _repair_lemma_hints_from_error(
            "\n".join(err for _, err in prior_rejected[-3:]) + "\n" + str(last_err or ""),
            workspace_dir=workspace_dir,
            limit=6,
        )
        if repair_lemmas:
            retrieved = tuple(dict.fromkeys([*repair_lemmas, *retrieved]))[:10]
        if tr.stdout or tr.stderr:
            goal_hint = (
                f"Remaining subgoal state:\n{(tr.stdout + '\n' + tr.stderr).strip()[:900]}\n"
                f"Last error: {last_err}{prior_block}"
            )
        elif prior_block:
            goal_hint = f"Last error: {last_err or ''}{prior_block}".strip()

        sig_params = inspect.signature(active_prop.propose_tactics).parameters
        rescued_subgoals: list[tuple[str, str, str]] = []
        for _round in range(2):
            if time.perf_counter() >= deadline_ts - 2.0:
                break
            if "retrieved_proofs" in sig_params:
                extra = active_prop.propose_tactics(
                    header,
                    retrieved_lemmas=retrieved,
                    retrieved_proofs=retrieved_proofs,
                    prior_error=goal_hint,
                )
            else:
                extra = active_prop.propose_tactics(header, retrieved_lemmas=retrieved, prior_error=goal_hint)
            if not extra:
                break
            extra_list = list(extra)[:6]
            if len(extra_list) > 1:
                attempts += 1
                batch_res, batch_hit = _fast_first_probe(
                    imports,
                    header,
                    extra_list,
                    timeout_s=timeout_s,
                    workspace_dir=workspace_dir,
                )
                if batch_res.ok and batch_res.sorry_free:
                    hit_pair: tuple[str, str] | None = None
                    if batch_hit is not None:
                        lbl, tac = extra_list[batch_hit]
                        attempts += 1
                        v_one = verify_lean_proof(
                            "\n".join(imports) + f"\n\n{header}\n{tac}\n",
                            timeout_s=timeout_s,
                            workspace_dir=workspace_dir,
                        )
                        if v_one.ok and v_one.sorry_free:
                            hit_pair = (lbl, tac)
                    if hit_pair is None:
                        att_box = [attempts]
                        hit_pair = _bisect_winning_tactic(
                            imports,
                            header,
                            extra_list,
                            timeout_s=timeout_s,
                            workspace_dir=workspace_dir,
                            attempts_box=att_box,
                            rejected=rejected,
                        )
                        attempts = att_box[0]
                    if hit_pair is not None:
                        lbl, tac = hit_pair
                        full_code = "\n".join(imports) + f"\n\n{header}\n{tac}\n"
                        out = LeanProveResult(
                            proved=True,
                            theorem_name=thm_name,
                            header=header,
                            winning_label=lbl,
                            winning_tactic=tac,
                            full_lean_code=full_code,
                            retrieved_lemmas=retrieved,
                            attempts=attempts,
                            rejected_tactics=tuple(rejected),
                            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                        if store is not None and record_memory:
                            _record_lean_prove_traces(store, out)
                        return out
                last_err = batch_res.error_summary
                err_low = (batch_res.error_summary or "").lower()
                if any(
                    tok in err_low
                    for tok in (
                        "unexpected ",
                        "unknown ",
                        "expected ",
                        "goal was closed",
                        "no goals to be solved",
                        "unsolved goals",
                    )
                ):
                    pass  # Fall back to single-tactic checks so one malformed/over-long LLM line doesn't mask a valid proof
                else:
                    err_txt = batch_res.error_summary or ""
                    repl = _repair_lemma_hints_from_error(err_txt, workspace_dir=workspace_dir, limit=6)
                    if repl:
                        retrieved = tuple(dict.fromkeys([*repl, *retrieved]))[:10]
                    repl_txt = ("\nVerified Mathlib replacement candidates:\n  - " + "\n  - ".join(repl)) if repl else ""
                    goal_hint = f"Fix compiler error:\n{err_txt}\n{(batch_res.stdout or '')[:500]}{repl_txt}"
                    for _lbl, tac in extra_list:
                        rejected.append((tac, err_txt or "batch proposer failed"))
                        rescued_subgoals.extend(_extract_have_subgoals(tac))
                    continue
            for lbl, tac in extra_list:
                if time.perf_counter() >= deadline_ts:
                    break
                attempts += 1
                full_code = "\n".join(imports) + f"\n\n{header}\n{tac}\n"
                r = verify_lean_proof(full_code, timeout_s=timeout_s, workspace_dir=workspace_dir)
                if not (r.ok and r.sorry_free):
                    rescued = _try_auto_truncate_closed_goal_proof(
                        imports,
                        header,
                        tac,
                        r,
                        timeout_s=timeout_s,
                        workspace_dir=workspace_dir,
                    )
                    if rescued is not None:
                        tac, r = rescued
                        attempts += 1
                        full_code = "\n".join(imports) + f"\n\n{header}\n{tac}\n"
                        lbl = f"{lbl}_autotrim"
                if not (r.ok and r.sorry_free) and (deadline_ts - time.perf_counter()) > 6.0:
                    rescued_id = _try_auto_rewrite_unknown_mathlib_ident(
                        imports,
                        header,
                        tac,
                        r,
                        timeout_s=min(timeout_s, 25.0),
                        workspace_dir=workspace_dir,
                    )
                    if rescued_id is not None:
                        tac, r = rescued_id
                        attempts += 1
                        full_code = "\n".join(imports) + f"\n\n{header}\n{tac}\n"
                        lbl = f"{lbl}_mathlib429"
                if not (r.ok and r.sorry_free) and (deadline_ts - time.perf_counter()) > 6.0:
                    rescued_ug = _try_auto_close_unsolved_goals(
                        imports,
                        header,
                        tac,
                        r,
                        timeout_s=min(timeout_s, 25.0),
                        workspace_dir=workspace_dir,
                    )
                    if rescued_ug is not None:
                        tac, r = rescued_ug
                        attempts += 1
                        full_code = "\n".join(imports) + f"\n\n{header}\n{tac}\n"
                        lbl = f"{lbl}_autoclose"
                if r.ok and r.sorry_free:
                    out = LeanProveResult(
                        proved=True,
                        theorem_name=thm_name,
                        header=header,
                        winning_label=lbl,
                        winning_tactic=tac,
                        full_lean_code=full_code,
                        retrieved_lemmas=retrieved,
                        attempts=attempts,
                        rejected_tactics=tuple(rejected),
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
                    if store is not None and record_memory:
                        _record_lean_prove_traces(store, out)
                    return out
                err_txt = r.error_summary or "proposer tactic failed"
                full_err_blob = "\n".join(p for p in (err_txt, r.stdout or "", r.stderr or "") if p)
                rejected.append((tac, err_txt))
                last_err = r.error_summary
                repl = _repair_lemma_hints_from_error(full_err_blob, workspace_dir=workspace_dir, limit=6)
                if repl:
                    retrieved = tuple(dict.fromkeys([*repl, *retrieved]))[:10]
                repl_txt = ("\nVerified Mathlib 4.29 replacement candidates:\n  - " + "\n  - ".join(repl)) if repl else ""
                ug_txt = ""
                if "unsolved goals" in full_err_blob.lower():
                    ug_part = full_err_blob.split("unsolved goals", 1)[-1].strip()[:500]
                    ug_txt = f"\nYour previous proof compiled cleanly up to these remaining unsolved goals — keep the working prefix and close them:\n{ug_part}"
                goal_hint = f"Fix compiler error:\n{err_txt}\n{(r.stdout or '')[:500]}{ug_txt}{repl_txt}"
                rescued_subgoals.extend(_extract_have_subgoals(tac))

        # Pass 2B: Best-First Proof Tree Search over live `trace_state`
        if _depth == 0 and hasattr(active_prop, "propose_next_steps") and (deadline_ts - time.perf_counter()) > 8.0:
            rem_bfs = min(90.0, max(1.0, deadline_ts - time.perf_counter()))
            bfs_hit = _best_first_proof_search(
                imports,
                header,
                active_prop,
                init_state=goal_hint or header,
                retrieved_lemmas=retrieved,
                retrieved_proofs=retrieved_proofs,
                timeout_s=timeout_s,
                workspace_dir=workspace_dir,
                allow_pass1_heuristics=allow_pass1_heuristics,
                attempts_box=[attempts],
                rejected=rejected,
                max_expansions=10 if rem_bfs >= 30.0 else 6,
                max_depth=5 if rem_bfs >= 30.0 else 4,
                max_budget_s=rem_bfs,
            )
            attempts = bfs_hit[1]
            if bfs_hit[0] is not None:
                b_lbl, b_tac = bfs_hit[0]
                full_code = "\n".join(imports) + f"\n\n{header}\n{b_tac}\n"
                out = LeanProveResult(
                    proved=True,
                    theorem_name=thm_name,
                    header=header,
                    winning_label=b_lbl,
                    winning_tactic=b_tac,
                    full_lean_code=full_code,
                    retrieved_lemmas=retrieved,
                    attempts=attempts,
                    rejected_tactics=tuple(rejected),
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
                if store is not None and record_memory:
                    _record_lean_prove_traces(store, out)
                return out

        # Pass 3 (Phase A): Recursive Subgoal Decomposition (`have h_sub : P := by ...`)
        if _depth < 1 and (deadline_ts - time.perf_counter()) > 12.0:
            sub_attempts_box = [attempts]
            cand_subgoals: list[tuple[str, str, Sequence[str]]] = [
                (hn, prop_s, ([tail] if tail else [])) for hn, prop_s, tail in rescued_subgoals[:2]
            ]
            if hasattr(active_prop, "propose_subgoals") and (deadline_ts - time.perf_counter()) > 10.0:
                try:
                    for sub_prop, close_tac in active_prop.propose_subgoals(
                        header,
                        retrieved_lemmas=retrieved,
                        retrieved_proofs=retrieved_proofs,
                        prior_error=goal_hint,
                    ):
                        cand_subgoals.append(("h_sub", sub_prop, [close_tac]))
                except Exception:
                    pass
            for hn, sub_prop, close_hints in cand_subgoals[:3]:
                if time.perf_counter() >= deadline_ts:
                    break
                sub_hit = _try_recursive_subgoal(
                    imports,
                    header,
                    hn,
                    sub_prop,
                    close_hints,
                    store=store,
                    proposer=active_prop,
                    timeout_s=timeout_s,
                    workspace_dir=workspace_dir,
                    record_memory=record_memory,
                    depth=_depth,
                    attempts_box=sub_attempts_box,
                    allow_pass1_heuristics=allow_pass1_heuristics,
                )
                if sub_hit is not None:
                    sub_lbl, sub_tac = sub_hit
                    full_code = "\n".join(imports) + f"\n\n{header}\n{sub_tac}\n"
                    out = LeanProveResult(
                        proved=True,
                        theorem_name=thm_name,
                        header=header,
                        winning_label=sub_lbl,
                        winning_tactic=sub_tac,
                        full_lean_code=full_code,
                        retrieved_lemmas=retrieved,
                        attempts=sub_attempts_box[0],
                        rejected_tactics=tuple(rejected),
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
                    if store is not None and record_memory:
                        _record_lean_prove_traces(store, out)
                    return out
            attempts = sub_attempts_box[0]

    return LeanProveResult(
        proved=False,
        theorem_name=thm_name,
        header=header,
        winning_label=None,
        winning_tactic=None,
        full_lean_code="",
        retrieved_lemmas=retrieved,
        attempts=attempts,
        rejected_tactics=tuple(rejected),
        error_summary=last_err or "Exhausted Lean tactic search budget",
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def request_codebot_falsifier(
    statement: str,
    *,
    domain: str = "real_inequality",
    constraints: str = "",
    bridge_url: str | None = None,
    timeout_s: float = 25.0,
) -> dict[str, Any]:
    """Ask the CodeBot bridge for a sandbox-verified Python numerical falsifier probe."""
    import json as _json
    import os as _os
    import urllib.request as _req

    base = (bridge_url or _os.environ.get("CODEBOT_BRIDGE_URL") or "http://127.0.0.1:8000").strip().rstrip("/")
    url = f"{base}/api/codebot/falsifier"
    body = _json.dumps({"statement": statement, "domain": domain, "constraints": constraints}).encode("utf-8")
    try:
        r = _req.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with _req.urlopen(r, timeout=timeout_s) as resp:
            return _json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"ok": False, "reason": f"CodeBot bridge unavailable: {exc}"}
