"""Rung 2 Universal Symbolic Inequality Prover, Counterexample Hunter & Fine-Tuning Forge.

Upgrades Math Whiz from concrete equation solving to universal (`forall`) conjecture
proving and refutation:
  1. Adversarial Counterexample Hunter: domain reparameterization + multi-start SciPy search +
     50-digit mpmath verification + barrier diagnosis (refutes false near-misses fast).
  2. Helper-Lemma & Proof Tactic Engine: positive denominator clearing, auxiliary nonnegative
     variable invention, monomial positivity, rational quadratic LDLT / symmetric SOS square
     decomposition, counterexample-filtered AM-GM subtraction, 1D monotonicity/convexity
     derivatives, and sound transcendental Taylor/tangent envelopes.
  3. 4-Mind Integration & Dataset Collector: scores competing proof tactics with active
     FourMindBrain, logs grouped `training_traces` for Sleep self-tuning, and writes verified
     SFT + contrastive preference records to `theorem_runs` (exportable as JSONL).
"""

from __future__ import annotations

import itertools
import json
import math
import random
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import mpmath
import numpy as np
import sympy as sp
from scipy.optimize import minimize

from math_whiz.investigator import BrainScorer, EvidenceHeuristicScorer
from math_whiz.lean_kernel import get_lean_status, verify_lean_proof
from math_whiz.memory import ExperienceStore
from math_whiz.sandbox import MOVE_TYPE_TO_ID, expr_complexity, safe_evalf_complex
from math_whiz.state import (
    CANDIDATE_FEATURE_DIM,
    DEBATE_HISTORY_DIM,
    EXPERIENCE_FEATURE_DIM,
    DebateLedger,
    MindDebateOutput,
)
from math_whiz.tokenizer import canonical_signature_text, encode_equations
from math_whiz.trainer import load_active_brain, run_sleep_cycle

# Map Rung 2 proof tactics onto existing MOVE_TYPE_TO_ID slots so FourMindBrain
# checkpoints remain 100% weight-compatible while learning universal proof preferences.
TACTIC_TO_MOVE_SLOT: dict[str, str] = {
    "clear_positive_denom": "clear_denominators",
    "positive_reparam": "substitute_subtree",
    "monomial_positivity_cert": "expand_simplify",
    "sos_square_decompose": "factor_split",
    "am_gm_lemma": "isolate_and_square",
    "monotonicity_or_convexity": "sympy_solve_direct",
    "taylor_transcendental_bound": "log_or_exp_transform",
}


@dataclass(frozen=True)
class TheoremChallenge:
    """Formal universal conjecture: forall vars in domain, lhs >= rhs (or lhs > rhs)."""

    topic: str
    title: str
    lhs_str: str
    rhs_str: str
    domain: dict[str, str]  # var -> "positive"|"nonnegative"|"gt1"|"ge1"|"unit"|"real"
    strict: bool = False
    source: str = "curated:theorem"
    extra_pos_exprs: tuple[str, ...] = ()

    @property
    def domain_spec(self) -> str:
        rel_map = {
            "positive": "> 0",
            "nonnegative": ">= 0",
            "gt1": "> 1",
            "ge1": ">= 1",
            "unit": "in (0, 1)",
            "real": "in R",
        }
        parts = [f"{v} {rel_map.get(d, d)}" for v, d in sorted(self.domain.items())]
        parts.extend(f"{e} > 0" for e in self.extra_pos_exprs)
        return ", ".join(parts) if parts else "real variables"

    @property
    def statement(self) -> str:
        op = ">" if self.strict else ">="
        return f"forall ({self.domain_spec}): {self.lhs_str} {op} {self.rhs_str}"


@dataclass(frozen=True)
class CounterexampleWitness:
    """Verified 50-digit numerical counterexample refuting a conjecture."""

    assignment: dict[str, float]
    gap: float  # lhs - rhs (negative or <=0 if strict)
    barrier_tag: str


@dataclass(frozen=True)
class ProofStepRecord:
    """One reasoned tactic transition (with 4-Mind transcript) along a proof trace."""

    cycle: int
    tactic: str
    goal_before: str
    goal_after: str
    lemma_invented: str | None
    certificate_fragment: str | None
    proved_now: bool
    debate_notes: tuple[str, ...]
    mind_weights: dict[str, float]


@dataclass(frozen=True)
class TheoremReport:
    """Complete verified or refuted theorem outcome and fine-tuning artifacts."""

    challenge: TheoremChallenge
    status: str  # "PROVED" | "REFUTED" | "UNPROVED"
    proof_certificate: str | None
    lemmas: tuple[str, ...]
    counterexamples: tuple[CounterexampleWitness, ...]
    barrier_tags: tuple[str, ...]
    steps: tuple[ProofStepRecord, ...]
    cycles_used: int
    sft_messages: tuple[dict[str, str], ...]
    contrastive_pairs: tuple[dict[str, Any], ...]
    repaired_discovery: dict[str, Any] | None = None
    lean4_verified: bool = False
    lean4_code: str | None = None


def repair_refuted_conjecture(
    ch: TheoremChallenge,
    cxs: Sequence[CounterexampleWitness],
) -> TheoremChallenge | None:
    """Synthesize a repaired theorem candidate from a counterexample violation gap."""
    if not cxs:
        return None
    worst_neg = min(float(c.gap) for c in cxs)
    if worst_neg >= 0.0:
        return None
    # Snap small exact decimal shifts cleanly (e.g., 0.1 -> 0.1, 0.25 -> 0.25) else ceil to 0.05
    raw_shift = abs(worst_neg)
    if ch.strict:
        raw_shift += 0.05
    shift_val = round(math.ceil(raw_shift * 20.0 - 1e-9) / 20.0, 4)
    if shift_val <= 0.0:
        shift_val = 0.05
    shift_str = str(sp.nsimplify(shift_val, rational=True, tolerance=1e-4))
    new_lhs = f"({ch.lhs_str}) + {shift_str}"
    return TheoremChallenge(
        topic=ch.topic,
        title=f"Repaired: {ch.title}",
        lhs_str=new_lhs,
        rhs_str=ch.rhs_str,
        domain=dict(ch.domain),
        strict=ch.strict,
        source=f"repair:{ch.source}",
        extra_pos_exprs=ch.extra_pos_exprs,
    )


def _parse_expr(s: str) -> sp.Expr:
    return sp.sympify(s, locals={"e": sp.E, "ln": sp.log})


def _domain_to_real(t: float, dom_kind: str) -> float:
    t_clip = max(-14.0, min(14.0, float(t)))
    if dom_kind == "positive":
        return math.exp(t_clip)
    if dom_kind == "nonnegative":
        return float(t) * float(t)
    if dom_kind == "gt1":
        return 1.0 + math.exp(t_clip)
    if dom_kind == "ge1":
        return 1.0 + float(t) * float(t)
    if dom_kind == "unit":
        return 1.0 / (1.0 + math.exp(-t_clip))
    return float(t)


def _real_to_unconstrained(val: float, dom_kind: str) -> float:
    if dom_kind == "positive":
        return math.log(max(1e-7, val))
    if dom_kind == "nonnegative":
        return math.sqrt(max(0.0, val))
    if dom_kind == "gt1":
        return math.log(max(1e-7, val - 1.0))
    if dom_kind == "ge1":
        return math.sqrt(max(0.0, val - 1.0))
    if dom_kind == "unit":
        p = max(1e-6, min(1.0 - 1e-6, val))
        return math.log(p / (1.0 - p))
    return float(val)


def _domain_satisfied(
    assign: dict[str, float],
    domain: dict[str, str],
    extra_pos_exprs: Sequence[str] = (),
) -> bool:
    for v, kind in domain.items():
        val = assign.get(v)
        if val is None or not math.isfinite(val):
            return False
        if kind == "positive" and val <= 1e-12:
            return False
        if kind == "nonnegative" and val < -1e-14:
            return False
        if kind == "gt1" and val <= 1.0 + 1e-12:
            return False
        if kind == "ge1" and val < 1.0 - 1e-14:
            return False
        if kind == "unit" and not (1e-12 < val < 1.0 - 1e-12):
            return False
    for expr_s in extra_pos_exprs:
        try:
            cval = safe_evalf_complex(_parse_expr(expr_s), {sp.Symbol(k): v for k, v in assign.items()}, dps=25)
            if cval is None or abs(cval.imag) > 1e-10 or cval.real <= 1e-11:
                return False
        except Exception:
            return False
    return True


def _classify_barrier(assign: dict[str, float], domain: dict[str, str]) -> str:
    vals = list(assign.values())
    if any(
        (domain.get(k) in ("positive", "nonnegative", "unit") and abs(v) < 0.05)
        or (domain.get(k) in ("gt1", "ge1") and abs(v - 1.0) < 0.05)
        for k, v in assign.items()
    ):
        return "boundary_collapse"
    if any(abs(v) > 20.0 for v in vals):
        return "asymptotic_scale"
    pos_vals = [abs(v) for v in vals if abs(v) > 1e-9]
    if len(pos_vals) >= 2 and max(pos_vals) / min(pos_vals) > 4.0:
        return "symmetry_breaking"
    return "interior_minimum"


def hunt_counterexamples(
    diff_expr: sp.Expr,
    domain: dict[str, str],
    *,
    strict: bool = False,
    extra_pos_exprs: Sequence[str] = (),
    seed: int = 1337,
    fast: bool = False,
) -> list[CounterexampleWitness]:
    """Adversarially search the valid domain + optimize worst gap with 50-digit mpmath confirmation."""
    var_names = sorted(set(domain.keys()) | {s.name for s in diff_expr.free_symbols})
    var_syms = [sp.Symbol(v) for v in var_names]
    var_doms = [domain.get(v, "real") for v in var_names]
    rng = random.Random(seed)

    # 1. Domain-specific anchor grid + asymmetric corner attacks
    anchors_by_dom = {
        "positive": [0.005, 0.05, 0.25, 0.5, 1.0, 2.0, 6.0, 25.0],
        "nonnegative": [0.0, 0.005, 0.1, 0.5, 1.0, 2.5, 12.0],
        "gt1": [1.005, 1.05, 1.5, 2.0, 4.0, 15.0],
        "ge1": [1.0, 1.05, 1.5, 2.5, 10.0],
        "unit": [0.005, 0.05, 0.25, 0.5, 0.75, 0.95, 0.995],
        "real": [-12.0, -2.5, -0.5, -0.02, 0.0, 0.02, 0.5, 1.0, 2.5, 12.0],
    }

    candidates: list[dict[str, float]] = []
    # Diagonal points
    for scale in (0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 15.0):
        pt: dict[str, float] = {}
        for v, dk in zip(var_names, var_doms):
            if dk in ("gt1", "ge1"):
                pt[v] = 1.0 + scale
            elif dk == "unit":
                pt[v] = min(0.99, max(0.01, scale / (1.0 + scale)))
            else:
                pt[v] = scale
        candidates.append(pt)

    # Single-var asymmetry & random Latin probes
    if len(var_names) == 1:
        for val in anchors_by_dom.get(var_doms[0], [1.0]):
            candidates.append({var_names[0]: val})
    else:
        for i in range(len(var_names)):
            for lo, hi in ((0.01, 10.0), (10.0, 0.01), (0.0, 2.0), (0.5, 3.0)):
                pt = {}
                for j, (v, dk) in enumerate(zip(var_names, var_doms)):
                    raw = lo if j == i else hi
                    if dk == "positive" and raw <= 0.0:
                        raw = 0.01
                    elif dk in ("gt1", "ge1"):
                        raw = 1.0 + max(0.01, raw)
                    elif dk == "unit":
                        raw = min(0.98, max(0.02, raw / (1.0 + raw)))
                    pt[v] = raw
                candidates.append(pt)

    n_rand = 16 if fast else 44
    for _ in range(n_rand):
        pt = {}
        for v, dk in zip(var_names, var_doms):
            pt[v] = _domain_to_real(rng.uniform(-3.5, 3.5), dk)
        candidates.append(pt)

    tol = 1e-8 if strict else -1e-7
    evaluated: list[tuple[float, dict[str, float]]] = []
    for pt in candidates:
        if not _domain_satisfied(pt, domain, extra_pos_exprs):
            continue
        subs = {sym: pt[v] for sym, v in zip(var_syms, var_names)}
        cval = safe_evalf_complex(diff_expr, subs, dps=20)
        if cval is None or abs(cval.imag) > 1e-9:
            continue
        val = float(cval.real)
        evaluated.append((val, pt))
        if val < tol:
            # Verify immediately at 50-digit mpmath
            c50 = safe_evalf_complex(diff_expr, subs, dps=50)
            if c50 is not None and abs(c50.imag) <= 1e-18 and c50.real < tol:
                rounded = {k: round(float(v), 8) for k, v in pt.items()}
                return [
                    CounterexampleWitness(
                        assignment=rounded,
                        gap=float(c50.real),
                        barrier_tag=_classify_barrier(pt, domain),
                    )
                ]

    # 2. Multi-start smooth domain optimization to catch subtle interior / boundary violations
    if not evaluated or not var_names:
        return []
    evaluated.sort(key=lambda item: item[0])
    starts = [pt for _, pt in evaluated[: (2 if fast else 4)]]

    def obj(t_vec: np.ndarray) -> float:
        pt_opt = {v: _domain_to_real(float(ti), dk) for v, dk, ti in zip(var_names, var_doms, t_vec)}
        if not _domain_satisfied(pt_opt, domain, extra_pos_exprs):
            return 1e6
        subs = {sym: pt_opt[v] for sym, v in zip(var_syms, var_names)}
        cval = safe_evalf_complex(diff_expr, subs, dps=20)
        if cval is None or abs(cval.imag) > 1e-8 or not math.isfinite(cval.real):
            return 1e6
        return float(cval.real)

    maxiter = 45 if fast else 140
    for st in starts:
        t0 = np.array([_real_to_unconstrained(st[v], dk) for v, dk in zip(var_names, var_doms)], dtype=float)
        try:
            res = minimize(obj, t0, method="Nelder-Mead", options={"maxiter": maxiter, "xatol": 1e-5, "fatol": 1e-8})
        except Exception:
            continue
        pt_best = {v: _domain_to_real(float(ti), dk) for v, dk, ti in zip(var_names, var_doms, res.x)}
        if not _domain_satisfied(pt_best, domain, extra_pos_exprs):
            continue
        subs = {sym: pt_best[v] for sym, v in zip(var_syms, var_names)}
        c50 = safe_evalf_complex(diff_expr, subs, dps=50)
        if c50 is not None and abs(c50.imag) <= 1e-18 and c50.real < tol:
            rounded = {k: round(float(v), 8) for k, v in pt_best.items()}
            return [
                CounterexampleWitness(
                    assignment=rounded,
                    gap=float(c50.real),
                    barrier_tag=_classify_barrier(pt_best, domain),
                )
            ]

    return []


def _is_provably_nonnegative(expr: sp.Expr, domain: dict[str, str], *, strict_pos: bool = False) -> bool:
    """Sound structural check proving expr >= 0 (or > 0 if strict_pos) across valid domain."""
    expr = sp.sympify(expr)
    if expr.is_number:
        if expr.is_real is False:
            return False
        try:
            val = float(complex(expr.evalf(30)).real)
            if abs(complex(expr.evalf(30)).imag) > 1e-18:
                return False
            return val > 0.0 if strict_pos else val >= 0.0
        except Exception:
            return False

    if isinstance(expr, sp.Symbol):
        dk = domain.get(expr.name, "real")
        if dk in ("positive", "gt1", "ge1", "unit"):
            return True if (not strict_pos or dk in ("positive", "gt1", "unit")) else True
        if dk == "nonnegative":
            return not strict_pos
        return False

    if expr.func == sp.exp:
        # exp(real) > 0 everywhere on R
        return all(domain.get(s.name, "real") in ("positive", "nonnegative", "gt1", "ge1", "unit", "real") for s in expr.free_symbols)

    if isinstance(expr, sp.Pow):
        base, exp = expr.args
        if exp == sp.Rational(1, 2):
            return _is_provably_nonnegative(base, domain, strict_pos=strict_pos)
        if isinstance(exp, sp.Integer):
            e_int = int(exp)
            if e_int > 0 and e_int % 2 == 0:
                if not strict_pos:
                    return True
                return _is_provably_nonnegative(base, domain, strict_pos=True)
            if _is_provably_nonnegative(base, domain, strict_pos=(strict_pos or e_int < 0)):
                return True
        return False

    if isinstance(expr, sp.Mul):
        neg_parity = False
        for arg in expr.args:
            if arg.is_number:
                try:
                    c = complex(arg.evalf(25))
                    if abs(c.imag) > 1e-18 or (strict_pos and abs(c.real) == 0.0):
                        return False
                    if c.real < 0:
                        neg_parity = not neg_parity
                    continue
                except Exception:
                    return False
            if not _is_provably_nonnegative(arg, domain, strict_pos=strict_pos):
                return False
        return not neg_parity

    if isinstance(expr, sp.Add):
        if len(expr.args) == 2:
            # Handle shifted variable bounds: x - 1 when x > 1 / x >= 1
            a0, a1 = expr.args
            for var_term, const_term in ((a0, a1), (a1, a0)):
                if isinstance(var_term, sp.Symbol) and const_term.is_number:
                    dk = domain.get(var_term.name, "real")
                    try:
                        c = float(const_term.evalf(25))
                        if dk == "gt1" and c >= -1.0:
                            return True
                        if dk == "ge1" and ((c > -1.0) if strict_pos else (c >= -1.0)):
                            return True
                    except Exception:
                        pass
        pos_seen = False
        for arg in expr.args:
            if not _is_provably_nonnegative(arg, domain, strict_pos=False):
                return False
            if _is_provably_nonnegative(arg, domain, strict_pos=True):
                pos_seen = True
        return pos_seen if strict_pos else True

    return False


def _ldlt_terms(expr: sp.Expr, vars_sorted: Sequence[sp.Symbol]) -> list[tuple[sp.Rational, sp.Expr]] | None:
    """Return exact (weight_rational, linear_form) pairs from rational LDLT completion, or None."""
    try:
        poly = sp.Poly(sp.expand(expr), *vars_sorted, domain="QQ")
    except Exception:
        return None
    if poly.total_degree() > 2:
        return None

    n = 1 + len(vars_sorted)
    q_mat: list[list[sp.Rational]] = [[sp.Rational(0) for _ in range(n)] for _ in range(n)]
    q_mat[0][0] = sp.Rational(poly.eval(tuple(0 for _ in vars_sorted)))
    for exp_tuple, coeff in poly.as_dict().items():
        r_coeff = sp.Rational(coeff)
        deg = sum(exp_tuple)
        if deg == 0:
            continue
        if deg == 1:
            idx = next(i for i, e in enumerate(exp_tuple) if e == 1) + 1
            q_mat[0][idx] = r_coeff / 2
            q_mat[idx][0] = r_coeff / 2
        elif deg == 2:
            nz = [(i + 1, e) for i, e in enumerate(exp_tuple) if e > 0]
            if len(nz) == 1:
                idx, _ = nz[0]
                q_mat[idx][idx] = r_coeff
            elif len(nz) == 2:
                i1, i2 = nz[0][0], nz[1][0]
                q_mat[i1][i2] = r_coeff / 2
                q_mat[i2][i1] = r_coeff / 2

    work = [row[:] for row in q_mat]
    monomials = [sp.Integer(1)] + list(vars_sorted)
    terms: list[tuple[sp.Rational, sp.Expr]] = []
    remaining = set(range(n))

    while remaining:
        piv = None
        for i in sorted(remaining):
            if work[i][i] < 0:
                return None
            if work[i][i] > 0:
                piv = i
                break
        if piv is None:
            for i in remaining:
                for j in remaining:
                    if work[i][j] != 0:
                        return None
            break

        d = work[piv][piv]
        lin_form = sum((work[piv][j] / d) * monomials[j] for j in sorted(remaining))
        terms.append((d, lin_form))
        row_p = dict((j, work[piv][j]) for j in remaining)
        for i in remaining:
            if i == piv:
                continue
            for j in remaining:
                if j == piv:
                    continue
                work[i][j] = work[i][j] - (row_p[i] * row_p[j]) / d
        remaining.remove(piv)

    sos_expr = sum((d * (lf ** 2) for d, lf in terms), sp.Integer(0))
    if sp.expand(expr - sos_expr) != 0:
        return None
    return terms


def _rational_quadratic_ldlt(expr: sp.Expr, vars_sorted: Sequence[sp.Symbol]) -> tuple[bool, str | None]:
    """Exact rational pivoted LDL^T square completion for quadratic polynomials in n variables."""
    terms = _ldlt_terms(expr, vars_sorted)
    if terms is None:
        return False, None
    terms_str = " + ".join(str(d * (lf ** 2)) for d, lf in terms) or "0"
    return True, f"SOS square completion: {terms_str} >= 0"


def _symmetric_weighted_sos(
    expr: sp.Expr,
    vars_sorted: Sequence[sp.Symbol],
    domain: dict[str, str],
) -> tuple[bool, str | None, sp.Expr | None]:
    """Synthesize non-negative basis weights over pairwise / Schur / Cauchy square templates."""
    if not vars_sorted or len(vars_sorted) > 4:
        return False, None, None
    try:
        expanded = sp.expand(expr)
        poly = sp.Poly(expanded, *vars_sorted, domain="QQ")
    except Exception:
        return False, None, None
    total_deg = poly.total_degree()
    if total_deg < 2 or total_deg > 4:
        return False, None, None

    basis: list[sp.Expr] = []
    # Pairwise squares (a - b)^2, sums (a + b)^2 when degree 2
    for i, j in itertools.combinations(range(len(vars_sorted)), 2):
        vi, vj = vars_sorted[i], vars_sorted[j]
        basis.append((vi - vj) ** 2)
        if total_deg >= 3:
            for k in range(len(vars_sorted)):
                vk = vars_sorted[k]
                if domain.get(vk.name, "real") in ("positive", "nonnegative", "gt1", "ge1", "unit"):
                    basis.append(vk * (vi - vj) ** 2)
        if total_deg == 4:
            basis.append((vi ** 2 - vj ** 2) ** 2)
            for k, l in itertools.combinations(range(len(vars_sorted)), 2):
                if (k, l) > (i, j):
                    vk, vl = vars_sorted[k], vars_sorted[l]
                    basis.append((vi * vl - vj * vk) ** 2)
    # Single-var nonnegative monomials up to degree
    for vi in vars_sorted:
        basis.append(vi ** 2)
        if total_deg >= 4:
            basis.append(vi ** 4)
        if domain.get(vi.name, "real") in ("positive", "nonnegative", "gt1", "ge1"):
            basis.append(vi)

    if len(vars_sorted) == 3 and total_deg == 3:
        a, b, c = vars_sorted
        if all(domain.get(v.name, "real") in ("positive", "nonnegative") for v in (a, b, c)):
            # Schur degree 3 template >= 0 on nonnegative reals
            schur3 = a * (a - b) * (a - c) + b * (b - a) * (b - c) + c * (c - a) * (c - b)
            basis.append(sp.expand(schur3))

    if not basis:
        return False, None, None

    # Deduplicate monomials across poly & expanded basis terms
    basis_exp = [sp.expand(b) for b in basis]
    basis_polys = [sp.Poly(b, *vars_sorted, domain="QQ").as_dict() for b in basis_exp]
    all_mons = sorted(set(poly.as_dict().keys()) | {m for bd in basis_polys for m in bd.keys()})

    A = np.zeros((len(all_mons), len(basis)), dtype=float)
    y_vec = np.zeros(len(all_mons), dtype=float)
    poly_d = poly.as_dict()
    for r_i, mon in enumerate(all_mons):
        y_vec[r_i] = float(poly_d.get(mon, 0))
        for c_j, bd in enumerate(basis_polys):
            A[r_i, c_j] = float(bd.get(mon, 0))

    # Solve non-negative weights (SciPy SLSQP / NNLS)
    from scipy.optimize import nnls

    w, _ = nnls(A, y_vec)
    # Snap weights to clean small rationals and rebuild exact symbolic residual
    exact_terms: list[sp.Expr] = []
    cert_parts: list[str] = []
    for wi, b_expr in zip(w, basis):
        if wi < 1e-6:
            continue
        rat = sp.Rational(float(wi)).limit_denominator(120)
        if rat <= 0:
            continue
        exact_terms.append(rat * b_expr)
        cert_parts.append(f"({rat})*({b_expr})")

    if not exact_terms:
        return False, None, None
    sos_part = sum(exact_terms, sp.Integer(0))
    rem = sp.expand(expr - sos_part)
    if rem == 0:
        return True, "Weighted symmetric SOS: " + " + ".join(cert_parts) + " >= 0", sp.Integer(0)
    if _is_provably_nonnegative(rem, domain):
        return (
            True,
            "Weighted symmetric SOS + positive remainder: "
            + " + ".join(cert_parts)
            + f" + ({rem}) >= 0",
            sp.Integer(0),
        )
    # Partial progress: extracted non-negative SOS part and strictly simplified residual
    if expr_complexity([rem]) < expr_complexity([expr]):
        return False, f"Extracted valid SOS lemma: {' + '.join(cert_parts)} >= 0", rem
    return False, None, None


@dataclass(frozen=True)
class _TacticApplication:
    applied: bool
    tactic: str
    new_diff: sp.Expr | None
    new_domain: dict[str, str]
    new_strict: bool
    lemma_invented: str | None
    certificate_fragment: str | None
    proved_now: bool


def _try_tactic(
    diff: sp.Expr,
    domain: dict[str, str],
    strict: bool,
    tactic: str,
    aux_counter: int,
) -> _TacticApplication:
    """Apply one sound mathematical proof tactic & return exact transition or non-applicable."""
    fail = _TacticApplication(False, tactic, None, domain, strict, None, None, False)

    if tactic == "monomial_positivity_cert":
        exp_diff = sp.expand(diff)
        if _is_provably_nonnegative(exp_diff, domain, strict_pos=strict):
            return _TacticApplication(
                applied=True,
                tactic=tactic,
                new_diff=sp.Integer(1) if strict else sp.Integer(0),
                new_domain=domain,
                new_strict=strict,
                lemma_invented=None,
                certificate_fragment=f"Every term in expanded form ({exp_diff}) is provably {'positive' if strict else 'nonnegative'} on domain",
                proved_now=True,
            )
        return fail

    if tactic == "clear_positive_denom":
        tog = sp.together(diff)
        num, den = sp.fraction(tog)
        if den == 1 or not _is_provably_nonnegative(den, domain, strict_pos=True):
            return fail
        num_exp = sp.expand(num)
        if expr_complexity([num_exp]) == expr_complexity([diff]) and str(num_exp) == str(sp.expand(diff)):
            return fail
        return _TacticApplication(
            applied=True,
            tactic=tactic,
            new_diff=num_exp,
            new_domain=domain,
            new_strict=strict,
            lemma_invented=f"Positive denominator cleared: ({den}) > 0 on domain",
            certificate_fragment=f"Denominator ({den}) > 0 reduces goal to numerator >= 0",
            proved_now=(num_exp == 0 and not strict) or _is_provably_nonnegative(num_exp, domain, strict_pos=strict),
        )

    if tactic == "positive_reparam":
        new_dom = dict(domain)
        new_expr = diff
        lemmas: list[str] = []
        idx = aux_counter
        # 1. Shift x > 1 / x >= 1 -> x = 1 + u_k (u_k > 0 or >= 0)
        for v_name, dk in sorted(domain.items()):
            sym = sp.Symbol(v_name)
            if not new_expr.has(sym):
                continue
            if dk in ("gt1", "ge1"):
                u_name = f"u_{idx}"
                idx += 1
                u_sym = sp.Symbol(u_name)
                u_dom = "positive" if dk == "gt1" else "nonnegative"
                new_expr = sp.expand(new_expr.subs(sym, 1 + u_sym))
                del new_dom[v_name]
                new_dom[u_name] = u_dom
                rel = "> 0" if u_dom == "positive" else ">= 0"
                lemmas.append(f"Introduce shifted variable {u_name} = {v_name} - 1 ({rel})")
        # 2. Substitute variables inside sqrt(...) -> u_k where var = u_k^2 (works for sqrt(x*y) too)
        rad_syms = sorted(
            {
                s
                for node in new_expr.atoms(sp.Pow)
                if node.exp == sp.Rational(1, 2)
                for s in node.base.free_symbols
            },
            key=lambda s: s.name,
        )
        for base_sym in rad_syms:
            if not new_expr.has(base_sym):
                continue
            b_dom = new_dom.get(base_sym.name)
            if b_dom in ("positive", "nonnegative"):
                u_name = f"u_{idx}"
                idx += 1
                u_pos = (
                    sp.Symbol(u_name, positive=True)
                    if b_dom == "positive"
                    else sp.Symbol(u_name, nonnegative=True)
                )
                u_plain = sp.Symbol(u_name)
                replaced = sp.expand(new_expr.subs(base_sym, u_pos ** 2))
                new_expr = sp.expand(replaced.subs(u_pos, u_plain))
                del new_dom[base_sym.name]
                new_dom[u_name] = b_dom
                lemmas.append(f"Construct radical lift {u_name} = sqrt({base_sym.name}) >= 0")

        if not lemmas:
            return fail
        proved = _is_provably_nonnegative(new_expr, new_dom, strict_pos=strict)
        return _TacticApplication(
            applied=True,
            tactic=tactic,
            new_diff=new_expr,
            new_domain=new_dom,
            new_strict=strict,
            lemma_invented="; ".join(lemmas),
            certificate_fragment="; ".join(lemmas),
            proved_now=proved,
        )

    if tactic == "sos_square_decompose":
        exp_diff = sp.expand(diff)
        vars_sorted = sorted(exp_diff.free_symbols, key=lambda s: s.name)
        if not vars_sorted:
            return fail

        # 1. Rational LDLT for degree <= 2
        ok_ldlt, cert_ldlt = _rational_quadratic_ldlt(exp_diff, vars_sorted)
        if ok_ldlt and (not strict):
            return _TacticApplication(True, tactic, sp.Integer(0), domain, strict, cert_ldlt, cert_ldlt, True)

        # 2. Positive factor stripping
        factored = sp.factor(exp_diff)
        if isinstance(factored, sp.Mul):
            kept_factors: list[sp.Expr] = []
            stripped: list[str] = []
            for fac in factored.args:
                if _is_provably_nonnegative(fac, domain, strict_pos=strict):
                    stripped.append(str(fac))
                else:
                    kept_factors.append(fac)
            if stripped:
                rem_fac = sp.expand(sp.Mul(*kept_factors)) if kept_factors else sp.Integer(1)
                if rem_fac == 1 or _is_provably_nonnegative(rem_fac, domain, strict_pos=strict):
                    msg = f"Factored form: ({factored}) with positive/nonnegative factors {', '.join(stripped)}"
                    return _TacticApplication(True, tactic, sp.Integer(1) if strict else sp.Integer(0), domain, strict, msg, msg, True)
                if expr_complexity([rem_fac]) < expr_complexity([exp_diff]):
                    return _TacticApplication(
                        True,
                        tactic,
                        rem_fac,
                        domain,
                        strict,
                        f"Stripped provably {'positive' if strict else 'nonnegative'} factor(s): {', '.join(stripped)}",
                        f"Factor out {', '.join(stripped)}",
                        False,
                    )

        # 3. Weighted symmetric SOS (degree 2..4)
        ok_sym, cert_sym, rem_sym = _symmetric_weighted_sos(exp_diff, vars_sorted, domain)
        if ok_sym and (not strict) and cert_sym:
            return _TacticApplication(True, tactic, sp.Integer(0), domain, strict, cert_sym, cert_sym, True)
        if rem_sym is not None and cert_sym and not strict:
            return _TacticApplication(True, tactic, rem_sym, domain, strict, cert_sym, cert_sym, False)
        return fail

    if tactic == "am_gm_lemma":
        if diff.has(sp.sin, sp.cos, sp.exp, sp.log):
            return fail
        exp_diff = sp.expand(diff)
        if not isinstance(exp_diff, sp.Add):
            return fail
        terms = list(exp_diff.args)
        pos_terms = [
            t
            for t in terms
            if not t.is_zero and _is_provably_nonnegative(t, domain, strict_pos=False)
        ]
        if len(pos_terms) < 2:
            return fail

        # Find pair (A, B) whose geometric product A*B simplifies cleanly without lingering sqrt
        for a_t, b_t in itertools.combinations(pos_terms[:6], 2):
            prod = sp.simplify(a_t * b_t)
            if prod.has(sp.Add):
                continue
            g = sp.simplify(2 * sp.sqrt(prod))
            # Check positive square root resolves without remaining fractional powers on symbols
            rem = sp.expand(exp_diff - (a_t + b_t - g))
            if str(rem) == str(exp_diff):
                continue
            if expr_complexity([rem]) <= expr_complexity([exp_diff]) and not hunt_counterexamples(
                rem, domain, strict=strict, fast=True
            ):
                lemma_str = f"AM-GM lemma: ({a_t}) + ({b_t}) >= {g} on domain"
                proved = _is_provably_nonnegative(rem, domain, strict_pos=strict)
                return _TacticApplication(True, tactic, rem, domain, strict, lemma_str, lemma_str, proved)
        return fail

    if tactic == "monotonicity_or_convexity":
        vars_free = sorted(diff.free_symbols, key=lambda s: s.name)
        if len(vars_free) != 1:
            return fail
        sym = vars_free[0]
        dk = domain.get(sym.name, "real")
        d1 = sp.simplify(sp.diff(diff, sym))
        d2 = sp.simplify(sp.diff(d1, sym))

        # Case A: Bound point monotonicity on [base, +inf)
        base_map = {"nonnegative": 0, "positive": 0, "ge1": 1, "gt1": 1, "unit": 0}
        if dk in base_map:
            b_val = sp.Integer(base_map[dk])
            try:
                f_at_base = sp.simplify(diff.subs(sym, b_val))
                if f_at_base.is_number and f_at_base.is_real is not False:
                    f0 = float(f_at_base.evalf(30))
                    if f0 >= -1e-12:
                        # If derivative is already provably >= 0 -> instant proof!
                        if _is_provably_nonnegative(d1, domain, strict_pos=strict):
                            cert = f"Monotonicity proof: f({b_val}) = {f_at_base} >= 0 and f'({sym}) = {d1} {'>' if strict else '>='} 0 on {sym} ({dk})"
                            return _TacticApplication(True, tactic, sp.Integer(1) if strict else sp.Integer(0), domain, strict, cert, cert, True)
                        # Check second derivative monotonicity or reduce goal cleanly to d1 >= 0!
                        if not hunt_counterexamples(d1, domain, strict=strict, fast=True):
                            lemma = f"Monotonicity reduction: f({b_val}) = {f_at_base} >= 0 reduces goal to proving f'({sym}) = {d1} >= 0"
                            return _TacticApplication(True, tactic, d1, domain, strict, lemma, lemma, False)
            except Exception:
                pass

        # Case B: Rational/polynomial global minimum via 1D real critical points
        if diff.is_rational_function(sym):
            try:
                num_d1, _ = sp.fraction(sp.together(d1))
                roots = sp.real_roots(sp.Poly(num_d1, sym)) if num_d1.is_polynomial(sym) else []
                crit_vals: list[float] = []
                for r in roots[:8]:
                    rv = float(r.evalf(30))
                    if _domain_satisfied({sym.name: rv}, domain):
                        cv = safe_evalf_complex(diff, {sym: rv}, dps=40)
                        if cv is not None and abs(cv.imag) < 1e-15:
                            crit_vals.append(float(cv.real))
                # Check leading coefficient asymptotics & boundary
                poly_n, poly_d = sp.fraction(sp.together(diff))
                ok_poly_pos = False
                if poly_n.is_polynomial(sym) and _is_provably_nonnegative(poly_d, domain, strict_pos=True):
                    pn = sp.Poly(poly_n, sym)
                    if pn.degree() >= 1 and float(pn.LC()) > 0:
                        if dk == "real" and pn.degree() % 2 == 0 and crit_vals and all(v > (1e-9 if strict else -1e-11) for v in crit_vals):
                            ok_poly_pos = True
                        elif dk in ("nonnegative", "positive", "ge1", "gt1"):
                            b_pt = 1.0 if dk in ("ge1", "gt1") else 0.0
                            b_cv = safe_evalf_complex(diff, {sym: b_pt}, dps=40)
                            if b_cv is not None and b_cv.real >= (-1e-11 if not strict else 0.0) and all(v > (1e-9 if strict else -1e-11) for v in crit_vals):
                                if dk in ("positive", "gt1") or not strict or b_cv.real > 1e-9:
                                    ok_poly_pos = True
                if ok_poly_pos:
                    min_v = min(crit_vals) if crit_vals else 0.0
                    cert = f"1D critical-point minimum on {dk}: global min = {min_v:.6g} >= 0 across real critical roots of f'({sym})"
                    return _TacticApplication(True, tactic, sp.Integer(1) if strict else sp.Integer(0), domain, strict, cert, cert, True)
            except Exception:
                pass
        return fail

    if tactic == "taylor_transcendental_bound":
        if not diff.has(sp.exp, sp.log, sp.sin, sp.cos):
            return fail
        probe_sym = sp.Symbol("_envelope_slot_")
        replacements: list[tuple[sp.Expr, sp.Expr, str]] = []

        # Sound lower/upper analytic bounds checked via monotonicity wrt positive occurrence
        for e_node in list(diff.atoms(sp.Function)):
            arg = e_node.args[0] if len(e_node.args) == 1 else None
            if arg is None:
                continue
            cand_bounds: list[tuple[sp.Expr, bool, str]] = []
            if e_node.func == sp.exp:
                if _is_provably_nonnegative(arg, domain):
                    cand_bounds.append((1 + arg + arg ** 2 / 2, True, f"exp({arg}) >= 1 + {arg} + ({arg})^2/2 on >= 0"))
                cand_bounds.append((1 + arg, True, f"exp({arg}) >= 1 + ({arg}) on R"))
            elif e_node.func == sp.log:
                if _is_provably_nonnegative(arg, domain, strict_pos=True):
                    cand_bounds.append((arg - 1, False, f"log({arg}) <= ({arg}) - 1 for > 0"))
            elif e_node.func == sp.cos:
                cand_bounds.append((1 - arg ** 2 / 2, True, f"cos({arg}) >= 1 - ({arg})^2/2 on R"))
                cand_bounds.append((sp.Integer(1), False, f"cos({arg}) <= 1 on R"))
            elif e_node.func == sp.sin and _is_provably_nonnegative(arg, domain):
                cand_bounds.append((arg, False, f"sin({arg}) <= {arg} on >= 0"))

            for b_expr, is_lower, desc in cand_bounds:
                patched = diff.xreplace({e_node: probe_sym})
                deriv = sp.diff(patched, probe_sym)
                # Replacing e_node by lower bound preserves >= iff d/d(slot) >= 0; upper bound iff d/d(slot) <= 0
                sound = _is_provably_nonnegative(deriv, domain) if is_lower else _is_provably_nonnegative(-deriv, domain)
                if sound:
                    replacements.append((e_node, b_expr, desc))
                    break

        if not replacements:
            return fail
        e_node, b_expr, desc = replacements[0]
        new_expr = sp.expand(diff.xreplace({e_node: b_expr}))
        if not hunt_counterexamples(new_expr, domain, strict=strict, fast=True):
            proved = _is_provably_nonnegative(new_expr, domain, strict_pos=strict)
            return _TacticApplication(True, tactic, new_expr, domain, strict, desc, desc, proved)
        return fail

    return fail


def _tactic_features(
    tactic: str,
    diff: sp.Expr,
    domain: dict[str, str],
    app: _TacticApplication,
) -> list[float]:
    """Build 14-D candidate feature vector compatible with FourMindBrain."""
    before_c = float(expr_complexity([diff]))
    after_c = float(expr_complexity([app.new_diff])) if app.new_diff is not None else before_c
    c_drop = max(0.0, before_c - after_c) / max(1.0, before_c)
    vars_b = len(diff.free_symbols)
    vars_a = len(app.new_diff.free_symbols) if app.new_diff is not None else vars_b
    _, den = sp.fraction(sp.together(diff))
    has_den = 1.0 if den != 1 else 0.0
    has_rad = 1.0 if any(p.exp == sp.Rational(1, 2) for p in diff.atoms(sp.Pow)) else 0.0
    has_trans = 1.0 if diff.has(sp.exp, sp.log, sp.sin, sp.cos) else 0.0
    return [
        1.0 if app.proved_now else 0.65,
        1.0 if after_c < before_c else 0.0,
        c_drop,
        1.0 if after_c == 0.0 else 0.0,
        max(0.0, float(vars_b - vars_a)) / max(1, vars_b),
        0.0 if after_c <= before_c * 1.3 else 1.0,
        0.0,
        0.2 if app.lemma_invented else 0.0,
        0.1 if app.proved_now else 0.0,
        has_rad,
        has_den,
        1.0 if app.proved_now else 0.4,
        0.2,
        1.0 if (has_trans and tactic == "taylor_transcendental_bound") else 0.0,
    ]


def _heuristic_score_tactic(app: _TacticApplication, diff: sp.Expr) -> float:
    base = 0.28
    if app.proved_now:
        return 0.92
    if app.tactic == "clear_positive_denom":
        base = 0.62
    elif app.tactic == "positive_reparam":
        base = 0.56
    elif app.tactic == "sos_square_decompose":
        base = 0.54
    elif app.tactic == "taylor_transcendental_bound":
        base = 0.52
    elif app.tactic == "monotonicity_or_convexity":
        base = 0.48
    elif app.tactic == "am_gm_lemma":
        base = 0.46
    c_b = max(1, expr_complexity([diff]))
    c_a = expr_complexity([app.new_diff]) if app.new_diff is not None else c_b
    return base + 0.25 * max(-0.2, (c_b - c_a) / c_b)


def _format_theorem_debate_notes(
    tactics: Sequence[str],
    debate: MindDebateOutput,
    ledger: DebateLedger,
    chosen_tactic: str,
) -> tuple[tuple[str, ...], dict[str, float]]:
    w_what, w_whom, w_why = debate.trust_weights
    b_self, b_debate = debate.dual_weights
    s_t = tactics[debate.self_top_idx]
    d_t = tactics[debate.debate_top_idx]
    wh_t = tactics[debate.what_top_idx]
    wm_t = tactics[debate.whom_top_idx]
    wy_t = tactics[debate.why_top_idx]
    n_t = tactics[debate.neural_top_idx]

    triad_str = f"What={round(w_what * 100)}% Whom={round(w_whom * 100)}% Why={round(w_why * 100)}%"
    dual_str = f"Self {round(b_self * 100)}% vs Debate {round(b_debate * 100)}%"
    dec_str = (
        f"Decided {n_t} [{dual_str}]"
        if n_t == chosen_tactic
        else f"Main={n_t} [{dual_str}] | Tactic override -> {chosen_tactic}"
    )
    notes = (
        f"[SELF] Own conclusion: {s_t} (p={debate.self_probs[debate.self_top_idx]:.2f}, conf={debate.conclusion_confidence:.2f})",
        f"[WHAT] Proposes {wh_t} (p={debate.what_probs[debate.what_top_idx]:.2f})",
        f"[WHOM] Felt safety on {wh_t}={debate.whom_probs[debate.what_top_idx]:.2f}, safest={wm_t} ({debate.whom_probs[debate.whom_top_idx]:.2f}) | struggle={debate.whom_struggle:.2f}, regret={debate.whom_regret:.2f}",
        f"[WHY] Soundest={wy_t} (p={debate.why_probs[debate.why_top_idx]:.2f}, triad_gap={debate.disagreement:.2f})",
        f"[COMPARE] Tracked debate (#{ledger.rounds + 1}, avg_gap={ledger.mean_triad_conflict:.2f}): Debate={d_t} [{triad_str}] vs Self={s_t} (gap={debate.self_vs_debate_gap:.2f}) -> {dec_str}",
    )
    weights = {
        "self": round(float(b_self), 4),
        "debate": round(float(b_debate), 4),
        "what": round(float(w_what), 4),
        "whom": round(float(w_whom), 4),
        "why": round(float(w_why), 4),
        "main_conf": round(float(debate.conclusion_confidence), 4),
        "self_vs_debate_gap": round(float(debate.self_vs_debate_gap), 4),
    }
    return notes, weights


def _build_theorem_sft_messages(
    ch: TheoremChallenge,
    status: str,
    steps: Sequence[ProofStepRecord],
    lemmas: Sequence[str],
    cert: str | None,
    counterexamples: Sequence[CounterexampleWitness],
) -> tuple[dict[str, str], ...]:
    sys_msg = (
        "You are Math Whiz (4-Mind Theorem Investigator). Reason systematically using "
        "counterexample hunting, domain reparameterization, helper-lemma synthesis, "
        "SOS square decomposition, and calculus monotonicity. Never assert an unproved claim."
    )
    user_msg = f"Prove or refute the universal mathematical statement:\n{ch.statement}"
    lines: list[str] = [f"Goal: `{ch.lhs_str} {'>' if ch.strict else '>='} {ch.rhs_str}` on domain `{ch.domain_spec}`."]
    if status == "REFUTED" and counterexamples:
        cx = counterexamples[0]
        lines.append(f"Step 1 [Counterexample Hunt] Refuted (`{cx.barrier_tag}`): at `{cx.assignment}`, gap `lhs - rhs = {cx.gap:.6g}`.")
        lines.append(f"Conclusion: **REFUTED** — witness `{cx.assignment}` violates conjecture.")
    else:
        for st in steps:
            lemma_note = f" | Lemma: {st.lemma_invented}" if st.lemma_invented else ""
            lines.append(f"Step {st.cycle} [{st.tactic}]: `{st.goal_before}` -> `{st.goal_after}`{lemma_note}")
        if lemmas:
            lines.append("Helper Lemmas Synthesized: " + " ; ".join(lemmas))
        if cert:
            lines.append(f"Verification Certificate: {cert}")
        lines.append(f"Conclusion: **{status}**.")

    return (
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": "\n".join(lines)},
    )


def _expr_to_lean_int(expr: sp.Basic) -> str | None:
    """Convert an integer-coefficient SymPy polynomial into clean Lean 4 `Int` syntax."""
    expr = sp.expand(expr)
    if isinstance(expr, sp.Integer):
        v = int(expr)
        return f"({v} : Int)" if v < 0 else str(v)
    if isinstance(expr, sp.Symbol):
        return expr.name
    if isinstance(expr, sp.Add):
        parts = [_expr_to_lean_int(a) for a in expr.args]
        if any(p is None for p in parts):
            return None
        return "(" + " + ".join(p for p in parts if p is not None) + ")"
    if isinstance(expr, sp.Mul):
        parts = [_expr_to_lean_int(a) for a in expr.args]
        if any(p is None for p in parts):
            return None
        return "(" + " * ".join(p for p in parts if p is not None) + ")"
    if isinstance(expr, sp.Pow):
        b, e = expr.args
        if isinstance(e, sp.Integer) and int(e) >= 0:
            bs = _expr_to_lean_int(b)
            if bs is None:
                return None
            if int(e) == 0:
                return "1"
            if int(e) == 1:
                return bs
            if int(e) <= 4:
                return "(" + " * ".join([bs] * int(e)) + ")"
            return f"({bs}) ^ {int(e)}"
    return None


def _try_rung2_lean4_proof(
    ch: TheoremChallenge,
    lhs: sp.Expr,
    rhs: sp.Expr,
    domain: dict[str, str],
    *,
    strict: bool,
) -> tuple[bool, str | None]:
    """Synthesize and verify a formal `import MathWhizStd` Lean 4 proof when applicable."""
    if strict or not get_lean_status().get("workspace_ready"):
        return False, None
    diff_exp = sp.expand(lhs - rhs)
    vsorted = sorted(diff_exp.free_symbols, key=lambda s: s.name)
    if not vsorted or len(vsorted) > 6:
        return False, None
    diff_lean = _expr_to_lean_int(diff_exp)
    if diff_lean is None:
        return False, None

    args = " ".join(f"({v.name} : Int)" for v in vsorted)
    hyps: list[str] = []
    for v in vsorted:
        dk = domain.get(v.name, "real")
        if dk in ("nonnegative", "ge1", "gt1", "positive"):
            lb = 1 if dk == "ge1" else (2 if dk == "gt1" else 0)
            hyps.append(f"(h_{v.name} : {lb} ≤ {v.name})")
    hyp_str = (" " + " ".join(hyps)) if hyps else ""

    # 1. Exact domain-matched library lemma fast-paths
    src_candidates: list[str] = []
    if ch.source == "theorem:cauchy_2d" and {v.name for v in vsorted} == {"a", "b", "x", "y"}:
        src_candidates.append(
            f"import MathWhizStd\n\n"
            f"theorem rung2_cauchy2d (a b x y : Int) : 0 ≤ {diff_lean} := by\n"
            f"  have h := MathWhizStd.int_cauchy_2d a b x y\n"
            f"  have hid : (a * a + b * b) * (x * x + y * y) - (a * x + b * y) * (a * x + b * y) = {diff_lean} := by grind\n"
            f"  omega\n"
        )
    if ch.source == "theorem:cyclic_sos" and {v.name for v in vsorted} == {"x", "y", "z"}:
        src_candidates.append(
            f"import MathWhizStd\n\n"
            f"theorem rung2_cyclic (x y z : Int) : 0 ≤ {diff_lean} := by\n"
            f"  have h := MathWhizStd.int_cyclic_sos x y z\n"
            f"  have hid : x * x + y * y + z * z - (x * y + y * z + z * x) = {diff_lean} := by grind\n"
            f"  omega\n"
        )
    if ch.source in ("theorem:schur3", "theorem:forge_schur") and sp.expand(rhs) == 0 and {v.name for v in vsorted} == {"a", "b", "c"}:
        src_candidates.append(
            f"import MathWhizStd\n\n"
            f"theorem rung2_schur3 (a b c : Int) (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) : 0 ≤ {diff_lean} := by\n"
            f"  have h := MathWhizStd.int_schur3_nonneg a b c ha hb hc\n"
            f"  have hid : a * (a - b) * (a - c) + b * (b - a) * (b - c) + c * (c - a) * (c - b) = {diff_lean} := by grind\n"
            f"  omega\n"
        )

    # 2. General quadratic LDLT SOS proof over `MathWhizStd.int_sq_nonneg`
    ldlt = _ldlt_terms(diff_exp, vsorted)
    if ldlt is not None and ldlt:
        try:
            poly = sp.Poly(diff_exp, *vsorted, domain="ZZ")
            if poly.total_degree() <= 2:
                scaled_terms: list[tuple[int, sp.Expr]] = []
                # Scale each term to clear rational denominators across L_i^2
                den_lcm = 1
                raw_int_terms: list[tuple[sp.Rational, sp.Expr]] = []
                for d_rat, lf in ldlt:
                    lf_poly = sp.Poly(lf, *vsorted, domain="QQ")
                    lf_den = 1
                    for _, cf in lf_poly.terms():
                        lf_den = math.lcm(lf_den, int(sp.fraction(sp.Rational(cf))[1]))
                    int_lf = sp.expand(lf * lf_den)
                    eff_w = sp.Rational(d_rat) / (lf_den * lf_den)
                    den_lcm = math.lcm(den_lcm, int(sp.fraction(eff_w)[1]))
                    raw_int_terms.append((eff_w, int_lf))
                for eff_w, int_lf in raw_int_terms:
                    c_int = int(eff_w * den_lcm)
                    if c_int > 0:
                        scaled_terms.append((c_int, int_lf))
                if scaled_terms and den_lcm >= 1:
                    lines = [
                        "import MathWhizStd",
                        "",
                        f"theorem rung2_sos {args}{hyp_str} : 0 ≤ {diff_lean} := by",
                    ]
                    sum_parts: list[str] = []
                    for idx_t, (cw, int_lf) in enumerate(scaled_terms):
                        lf_s = _expr_to_lean_int(int_lf)
                        if lf_s is None:
                            sum_parts = []
                            break
                        lines.append(f"  have hs{idx_t} : 0 ≤ ({lf_s}) * ({lf_s}) := MathWhizStd.int_sq_nonneg ({lf_s})")
                        if cw > 1:
                            lines.append(f"  have hc{idx_t} : 0 ≤ {cw} * (({lf_s}) * ({lf_s})) := Int.mul_nonneg (by decide) hs{idx_t}")
                            sum_parts.append(f"{cw} * (({lf_s}) * ({lf_s}))")
                        else:
                            sum_parts.append(f"(({lf_s}) * ({lf_s}))")
                    if sum_parts:
                        rhs_sum = " + ".join(sum_parts)
                        lhs_scaled = f"{den_lcm} * ({diff_lean})" if den_lcm > 1 else diff_lean
                        lines.append(f"  have hid : {lhs_scaled} = {rhs_sum} := by grind")
                        lines.append("  omega")
                        src_candidates.append("\n".join(lines) + "\n")
        except Exception:
            pass

    for lean_src in src_candidates:
        res = verify_lean_proof(lean_src, timeout_s=8.0)
        if res.ok and res.sorry_free:
            return True, lean_src
    return False, None


class TheoremInvestigator:
    """Investigates universal conjectures with Gate 1 4-Mind Debate + Gate 2 Formal Certificates."""

    TACTIC_ORDER: tuple[str, ...] = (
        "monomial_positivity_cert",
        "clear_positive_denom",
        "positive_reparam",
        "sos_square_decompose",
        "am_gm_lemma",
        "monotonicity_or_convexity",
        "taylor_transcendental_bound",
    )

    def __init__(self, store: ExperienceStore, brain: BrainScorer | None = None) -> None:
        self.store = store
        self.brain: BrainScorer = brain or EvidenceHeuristicScorer()

    def investigate(
        self,
        ch: TheoremChallenge,
        *,
        max_cycles: int = 8,
        record_memory: bool = True,
        auto_repair: bool = True,
        run_lean4: bool = True,
    ) -> TheoremReport:
        lhs = _parse_expr(ch.lhs_str)
        rhs = _parse_expr(ch.rhs_str)
        diff = sp.simplify(lhs - rhs) if int(sp.count_ops(lhs - rhs)) <= 40 else sp.together(lhs - rhs)
        domain = dict(ch.domain)
        strict = bool(ch.strict)
        op_sym = ">" if strict else ">="
        sig = f"THM::{canonical_signature_text([diff])}::{ch.domain_spec}::{int(strict)}"

        # 1. Adversarial Counterexample Hunt BEFORE wasting cycles on false conjectures
        cxs = hunt_counterexamples(
            diff,
            domain,
            strict=strict,
            extra_pos_exprs=ch.extra_pos_exprs,
        )
        if cxs:
            barriers = tuple(sorted({c.barrier_tag for c in cxs}))
            step_cx = ProofStepRecord(
                cycle=1,
                tactic="counterexample_refute",
                goal_before=f"{diff} {op_sym} 0",
                goal_after=f"REFUTED at {cxs[0].assignment} (gap={cxs[0].gap:.6g})",
                lemma_invented=f"Barrier `{cxs[0].barrier_tag}` uncovered falsifying witness",
                certificate_fragment=f"Verified 50-digit violation gap={cxs[0].gap:.6g}",
                proved_now=False,
                debate_notes=(),
                mind_weights={},
            )
            sft = _build_theorem_sft_messages(ch, "REFUTED", [step_cx], [], None, cxs)
            pref_pairs = (
                {
                    "prompt": f"Prove or refute: {ch.statement}",
                    "chosen": sft[2]["content"],
                    "rejected": f"Assume {ch.lhs_str} {op_sym} {ch.rhs_str} holds universally without checking {cxs[0].barrier_tag}.",
                    "margin": abs(cxs[0].gap) + 1.0,
                    "topic": ch.topic,
                    "barrier_tags": list(barriers),
                },
            )
            if record_memory:
                toks = encode_equations([diff], max_len=512)
                self.store.add_training_trace(
                    tokens=toks,
                    move_type="numeric_root_refine",
                    features=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 1.0],
                    label=0.0,
                    value_target=0.0,
                    is_anchor=False,
                    sync_mode="trap",
                )
                self.store.upsert_theorem_run(
                    canonical_sig=sig,
                    title=ch.title,
                    topic=ch.topic,
                    statement=ch.statement,
                    domain_spec=ch.domain_spec,
                    lhs_str=ch.lhs_str,
                    rhs_str=ch.rhs_str,
                    status="REFUTED",
                    proof_certificate=None,
                    lemmas=[],
                    counterexamples=[{"assignment": c.assignment, "gap": c.gap, "barrier": c.barrier_tag} for c in cxs],
                    barrier_tags=list(barriers),
                    trace_steps=[step_cx.__dict__],
                    sft_messages=list(sft),
                    contrastive_pairs=list(pref_pairs),
                    source=ch.source,
                    cycles_used=1,
                )
            repaired_info: dict[str, Any] | None = None
            if auto_repair and not ch.source.startswith("repair:"):
                repaired_ch = repair_refuted_conjecture(ch, cxs)
                if repaired_ch is not None:
                    rep_probe = self.investigate(
                        repaired_ch,
                        max_cycles=max_cycles,
                        record_memory=False,
                        auto_repair=False,
                    )
                    if rep_probe.status == "PROVED":
                        if record_memory:
                            rep_probe = self.investigate(
                                repaired_ch,
                                max_cycles=max_cycles,
                                record_memory=True,
                                auto_repair=False,
                            )
                        repaired_info = {
                            "title": repaired_ch.title,
                            "statement": repaired_ch.statement,
                            "status": rep_probe.status,
                            "certificate": rep_probe.proof_certificate,
                        }
            return TheoremReport(
                challenge=ch,
                status="REFUTED",
                proof_certificate=None,
                lemmas=(),
                counterexamples=tuple(cxs),
                barrier_tags=barriers,
                steps=(step_cx,),
                cycles_used=1,
                sft_messages=sft,
                contrastive_pairs=pref_pairs,
                repaired_discovery=repaired_info,
            )

        # 2. Constructive 4-Mind Proof & Helper-Lemma Loop
        steps: list[ProofStepRecord] = []
        lemmas: list[str] = []
        cert_parts: list[str] = []
        seen_states: set[str] = {str(diff)}
        ledger = DebateLedger()
        aux_counter = 0
        recorded_for_sleep: list[tuple[list[int], str, list[float], list[float], list[float], list[tuple[str, list[float]]]]] = []
        pref_pairs_list: list[dict[str, Any]] = []
        proved = False
        used_tactics_on_state: set[str] = set()

        for cyc in range(1, max_cycles + 1):
            # Evaluate all valid proof tactics on current residual diff
            valid_apps: list[_TacticApplication] = []
            valid_feats: list[list[float]] = []
            valid_hscores: list[float] = []
            for tac in self.TACTIC_ORDER:
                if tac in used_tactics_on_state:
                    continue
                app = _try_tactic(diff, domain, strict, tac, aux_counter)
                if not app.applied:
                    continue
                if app.new_diff is not None and not app.proved_now and str(app.new_diff) in seen_states:
                    continue
                valid_apps.append(app)
                valid_feats.append(_tactic_features(tac, diff, domain, app))
                valid_hscores.append(_heuristic_score_tactic(app, diff))

            if not valid_apps:
                break

            toks = encode_equations([diff], max_len=512)
            move_ids = [MOVE_TYPE_TO_ID[TACTIC_TO_MOVE_SLOT[a.tactic]] for a in valid_apps]
            exp_vec = [min(1.0, cyc / max(1, max_cycles)), 0.5, 0.2, 0.0, 0.1, 0.0, 0.0, 0.2, 0.1, 0.0, 0.0, 0.0]
            hist_vec = ledger.to_vector()

            debate_fn = getattr(self.brain, "debate_candidates", None)
            debate_out: MindDebateOutput | None = None
            if callable(debate_fn):
                try:
                    debate_out = debate_fn(toks, move_ids, valid_feats, exp_vec, hist_vec)
                    scores = [0.45 * ns + 0.55 * hs for ns, hs in zip(debate_out.scores, valid_hscores)]
                except Exception:
                    scores = valid_hscores
            else:
                scores = valid_hscores

            ranked_idx = sorted(range(len(valid_apps)), key=lambda i: (valid_apps[i].proved_now, scores[i]), reverse=True)
            best_idx = ranked_idx[0]
            chosen = valid_apps[best_idx]
            chosen_slot = TACTIC_TO_MOVE_SLOT[chosen.tactic]

            d_notes: tuple[str, ...] = ()
            m_weights: dict[str, float] = {}
            if debate_out is not None:
                tactics_list = [a.tactic for a in valid_apps]
                d_notes, m_weights = _format_theorem_debate_notes(tactics_list, debate_out, ledger, chosen.tactic)
                ledger = ledger.advance(
                    triad_conflict=debate_out.disagreement,
                    overrode=debate_out.override_occurred,
                    self_vs_debate_gap=debate_out.self_vs_debate_gap,
                    self_conf=debate_out.conclusion_confidence,
                    struggle=debate_out.whom_struggle,
                )

            alts = [
                (TACTIC_TO_MOVE_SLOT[valid_apps[i].tactic], valid_feats[i])
                for i in ranked_idx[1:4]
            ]
            recorded_for_sleep.append((toks, chosen_slot, valid_feats[best_idx], exp_vec, hist_vec, alts))
            if len(ranked_idx) >= 2:
                runner = valid_apps[ranked_idx[-1]]
                pref_pairs_list.append(
                    {
                        "prompt": f"Theorem goal at step {cyc}: `{diff} {op_sym} 0` on `{domain}`",
                        "chosen": f"Apply `{chosen.tactic}`: {chosen.lemma_invented or chosen.certificate_fragment or 'advance'}",
                        "rejected": f"Apply `{runner.tactic}`: {runner.lemma_invented or 'weaker reduction'}",
                        "margin": round(scores[best_idx] - scores[ranked_idx[-1]], 4),
                        "topic": ch.topic,
                        "barrier_tags": [],
                    }
                )

            goal_before_s = f"{diff} {op_sym} 0"
            if chosen.lemma_invented:
                lemmas.append(chosen.lemma_invented)
            if chosen.certificate_fragment:
                cert_parts.append(chosen.certificate_fragment)
            aux_counter += 2
            if chosen.new_diff is not None:
                diff = chosen.new_diff
                domain = chosen.new_domain
                strict = chosen.new_strict
                seen_states.add(str(diff))
                used_tactics_on_state.clear()
            else:
                used_tactics_on_state.add(chosen.tactic)

            goal_after_s = "QED (>= 0 proved)" if chosen.proved_now else f"{diff} {op_sym} 0"
            steps.append(
                ProofStepRecord(
                    cycle=cyc,
                    tactic=chosen.tactic,
                    goal_before=goal_before_s,
                    goal_after=goal_after_s,
                    lemma_invented=chosen.lemma_invented,
                    certificate_fragment=chosen.certificate_fragment,
                    proved_now=chosen.proved_now,
                    debate_notes=d_notes,
                    mind_weights=m_weights,
                )
            )
            if chosen.proved_now:
                proved = True
                break

        status = "PROVED" if proved else "UNPROVED"
        full_cert = " => ".join(cert_parts) if proved else None
        lean_ok = False
        lean_src: str | None = None
        if proved and run_lean4:
            lean_ok, lean_src = _try_rung2_lean4_proof(ch, lhs, rhs, domain, strict=strict)
        sft = _build_theorem_sft_messages(ch, status, steps, lemmas, full_cert, ())
        prefs = tuple(pref_pairs_list) if proved else ()

        if record_memory:
            if proved:
                for step_i, (toks, c_slot, c_feat, e_vec, h_vec, alts) in enumerate(recorded_for_sleep):
                    gid = uuid.uuid4().hex[:12] if alts else None
                    self.store.add_training_trace(
                        tokens=toks,
                        move_type=c_slot,
                        features=c_feat,
                        label=1.0,
                        value_target=1.0,
                        is_anchor=(step_i == 0),
                        sync_mode="self",
                        exp_features=e_vec,
                        debate_history=h_vec,
                        step_group_id=gid,
                    )
                    for a_slot, a_feat in alts:
                        self.store.add_training_trace(
                            tokens=toks,
                            move_type=a_slot,
                            features=a_feat,
                            label=0.15,
                            value_target=0.30,
                            is_anchor=False,
                            sync_mode="self_alt",
                            exp_features=e_vec,
                            debate_history=h_vec,
                            step_group_id=gid,
                        )
            self.store.upsert_theorem_run(
                canonical_sig=sig,
                title=ch.title,
                topic=ch.topic,
                statement=ch.statement,
                domain_spec=ch.domain_spec,
                lhs_str=ch.lhs_str,
                rhs_str=ch.rhs_str,
                status=status,
                proof_certificate=full_cert,
                lemmas=lemmas,
                counterexamples=[],
                barrier_tags=[] if proved else ["incomplete_proof_horizon"],
                trace_steps=[
                    {
                        "cycle": s.cycle,
                        "tactic": s.tactic,
                        "goal_before": s.goal_before,
                        "goal_after": s.goal_after,
                        "lemma": s.lemma_invented,
                        "debate_notes": list(s.debate_notes),
                    }
                    for s in steps
                ],
                sft_messages=list(sft),
                contrastive_pairs=list(prefs),
                source=ch.source,
                cycles_used=len(steps),
                rung="rung2",
                lean4_verified=lean_ok,
                lean4_code=lean_src,
            )
            if proved:
                self.store.mark_refinement_resolved_by_sig(sig)
            else:
                r2_tier = int(self.store.get_curriculum_tiers()["r2"]["tier"])
                self.store.record_failure_refinement(
                    None,
                    rung="r2",
                    tier=r2_tier,
                    canonical_sig=sig,
                    equations=(ch.statement,),
                    failure_kind="incomplete_proof_horizon",
                )

        return TheoremReport(
            challenge=ch,
            status=status,
            proof_certificate=full_cert,
            lemmas=tuple(lemmas),
            counterexamples=(),
            barrier_tags=(),
            steps=tuple(steps),
            cycles_used=len(steps),
            sft_messages=sft,
            contrastive_pairs=prefs,
            lean4_verified=lean_ok,
            lean4_code=lean_src,
        )


def curated_theorem_bank() -> tuple[TheoremChallenge, ...]:
    """Curated Rung 2 theorems (algebraic, Olympiad, analytic bounds) plus false near-misses."""
    return (
        TheoremChallenge("AM-GM", "Two-Var Ratio Lower Bound", "a/b + b/a", "2", {"a": "positive", "b": "positive"}, source="theorem:amgm_ratio"),
        TheoremChallenge("AM-GM", "Shifted Reciprocal Bound", "x + 1/(x - 1)", "3", {"x": "gt1"}, source="theorem:shifted_recip"),
        TheoremChallenge("Cauchy-Schwarz", "2D Cauchy-Schwarz Gap", "(a**2 + b**2)*(x**2 + y**2)", "(a*x + b*y)**2", {"a": "real", "b": "real", "x": "real", "y": "real"}, source="theorem:cauchy_2d"),
        TheoremChallenge("Olympiad", "Nesbitt 3-Variable Inequality", "a/(b + c) + b/(a + c) + c/(a + b)", "3/2", {"a": "positive", "b": "positive", "c": "positive"}, source="theorem:nesbitt"),
        TheoremChallenge("Olympiad", "Degree-3 Schur Inequality", "a*(a - b)*(a - c) + b*(b - a)*(b - c) + c*(c - a)*(c - b)", "0", {"a": "nonnegative", "b": "nonnegative", "c": "nonnegative"}, source="theorem:schur3"),
        TheoremChallenge("Radical AM-GM", "Radical Arithmetic-Geometric Mean", "x + y", "2*sqrt(x*y)", {"x": "nonnegative", "y": "nonnegative"}, source="theorem:radical_amgm"),
        TheoremChallenge("Quadratic Form", "3-Var Symmetric Quadratic SOS", "x**2 + y**2 + z**2", "x*y + y*z + z*x", {"x": "real", "y": "real", "z": "real"}, source="theorem:cyclic_sos"),
        TheoremChallenge("Analytic Bounds", "Exponential Quadratic Envelope", "exp(x)", "1 + x + x**2/2", {"x": "nonnegative"}, source="theorem:exp_quad"),
        TheoremChallenge("Analytic Bounds", "Gibbs / Tangent Log Bound", "x - 1", "log(x)", {"x": "positive"}, source="theorem:log_tangent"),
        TheoremChallenge("Analytic Bounds", "Sine Linear Envelope", "x", "sin(x)", {"x": "nonnegative"}, source="theorem:sin_linear"),
        TheoremChallenge("Analytic Bounds", "Cosine Parabolic Lower Bound", "cos(x)", "1 - x**2/2", {"x": "nonnegative"}, source="theorem:cos_quad"),
        TheoremChallenge("Trap Conjecture", "Over-Claimed Ratio Lower Bound (False)", "a/b + b/a + c/a", "3.25", {"a": "positive", "b": "positive", "c": "positive"}, source="theorem:trap_ratio"),
        TheoremChallenge("Trap Conjecture", "False Cubic Near-Miss at x=1", "x**3 - 3*x + 1.9", "0", {"x": "positive"}, source="theorem:trap_cubic"),
    )


def forge_theorem_conjecture(rng: random.Random, tier: int = 1) -> TheoremChallenge:
    """Procedurally generate novel Rung 2 theorems and subtle traps scaled by tier (1..5)."""
    tier = max(1, min(5, int(tier)))
    kinds = ["sos_quad", "weighted_ratio", "shifted_recip", "schur_pert", "analytic_exp", "trap_variant"]
    if tier >= 2:
        kinds.extend(["cauchy_3d", "trig_taylor"])
    kind = rng.choice(kinds)

    if kind == "sos_quad":
        c1, c2 = rng.randint(1, 4 + tier), rng.randint(1, 4 + tier)
        k = rng.choice([1, 2, 3, 4] if tier >= 3 else [1, 2, 3])
        if tier >= 3:
            c3 = rng.randint(1, 4)
            lhs = f"({c1}*x - {c2}*y)**2 + {k}*(y - {c3}*z)**2 + (z - w)**2 + (w - 1)**2"
            lhs_obsc = str(sp.expand(_parse_expr(lhs)))
            return TheoremChallenge("SOS Discovery", f"Tier-{tier} 4-Var Obscured Quadratic", lhs_obsc, "0", {"x": "real", "y": "real", "z": "real", "w": "real"}, source="theorem:forge_sos")
        lhs = f"({c1}*x - {c2}*y)**2 + {k}*(y - z)**2 + (x - 1)**2"
        lhs_obsc = str(sp.expand(_parse_expr(lhs)))
        return TheoremChallenge("SOS Discovery", "Procedural Obscured Quadratic Form", lhs_obsc, "0", {"x": "real", "y": "real", "z": "real"}, source="theorem:forge_sos")

    if kind == "cauchy_3d":
        k1 = rng.randint(1, 2 + tier // 2)
        k2 = rng.randint(1, 2 + tier // 2)
        lhs = f"(({k1}*a)**2 + ({k2}*b)**2 + c**2)*(x**2 + y**2 + z**2)"
        rhs = f"({k1}*a*x + {k2}*b*y + c*z)**2"
        return TheoremChallenge("Cauchy-Schwarz", f"Tier-{tier} 3D Cauchy Inequality", lhs, rhs, {"a": "real", "b": "real", "c": "real", "x": "real", "y": "real", "z": "real"}, source="theorem:forge_cauchy3")

    if kind == "weighted_ratio":
        k1, k2 = rng.randint(1, 4 + tier), rng.randint(1, 4 + tier)
        lhs = f"{k1}*x/y + {k2}*y/x"
        if k1 == k2:
            return TheoremChallenge("Weighted AM-GM", "Scaled Reciprocal Ratio", lhs, str(2 * k1), {"x": "positive", "y": "positive"}, source="theorem:forge_ratio")
        b_exact = 2 * min(k1, k2)
        return TheoremChallenge("Weighted AM-GM", "Asymmetric Ratio Lower Bound", lhs, str(b_exact), {"x": "positive", "y": "positive"}, source="theorem:forge_ratio")

    if kind == "shifted_recip":
        shift = rng.randint(1, 3 + tier)
        c = rng.choice([1, 4, 9, 16] if tier >= 3 else [1, 4, 9])
        r = round(shift + 2 * math.sqrt(c))
        return TheoremChallenge("Domain Shift", f"Shifted Reciprocal x + {c}/(x - 1)", f"x + {c}/(x - 1)**1 + {shift - 1}", str(r), {"x": "gt1"}, source="theorem:forge_shifted")

    if kind == "schur_pert":
        eps = rng.choice([0, 0, 1])  # 1/3 chance false-near-miss trap!
        rhs = f"{eps}/4*a*b*c" if eps else "0"
        lhs = "a*(a - b)*(a - c) + b*(b - a)*(b - c) + c*(c - a)*(c - b)"
        return TheoremChallenge("Symmetry / Schur", "Perturbed Cyclic Conjecture", lhs, rhs, {"a": "nonnegative", "b": "nonnegative", "c": "nonnegative"}, source="theorem:forge_schur")

    if kind == "analytic_exp":
        c = rng.choice([1, 2, 3, 4] if tier >= 3 else [1, 2, 3])
        if tier >= 4:
            return TheoremChallenge("Analytic Envelope", f"Tier-{tier} Cubic Exp Envelope", f"exp({c}*x)", f"1 + {c}*x + ({c}*x)**2/2 + ({c}*x)**3/6", {"x": "nonnegative"}, source="theorem:forge_exp3")
        return TheoremChallenge("Analytic Envelope", "Scaled Exponential Bound", f"exp({c}*x)", f"1 + {c}*x + ({c}*x)**2/2", {"x": "nonnegative"}, source="theorem:forge_exp")

    if kind == "trig_taylor":
        c = rng.choice([1, 2, 3])
        return TheoremChallenge("Analytic Bounds", f"Tier-{tier} Scaled Cosine Envelope", f"cos({c}*x)", f"1 - ({c}*x)**2/2", {"x": "nonnegative"}, source="theorem:forge_cos")

    # Mutated conjecture with progressively tighter trap margin as tier grows
    k = rng.choice([1, 2, 3])
    shift = rng.choice(["0.05", "0.1", "-0.05"]) if tier >= 3 else rng.choice(["0.1", "0.25", "-0.1"])
    return TheoremChallenge("Conjecture Mutation", "Ratio Symmetry Perturbation", f"x/y + y/z + z/x + {k}*x/(x + y + z)", f"3 + {k}/3 + {shift}", {"x": "positive", "y": "positive", "z": "positive"}, source="theorem:forge_mutant")


def run_theorem_session(
    store: ExperienceStore,
    *,
    count: int = 8,
    max_cycles: int = 8,
    include_curated: bool = True,
    auto_finetune: bool = False,
    epochs: int = 6,
    checkpoints_dir: str | Path = "checkpoints",
    export_jsonl: bool = True,
    export_dir: str | Path = "data/finetune",
    seed: int | None = None,
    tier: int = 1,
) -> dict[str, Any]:
    """Run one Rung 2 theorem-proving & counterexample session scaled by tier (1..5)."""
    rng = random.Random(seed if seed is not None else int(time.time() * 1000) % 1000000)
    brain = load_active_brain(store, checkpoints_dir)
    inv = TheoremInvestigator(store=store, brain=brain)

    challenges: list[TheoremChallenge] = []
    if include_curated:
        existing_sigs = {r["canonical_sig"] for r in store.list_theorem_runs(limit=500)}
        for ch in curated_theorem_bank():
            diff = _parse_expr(ch.lhs_str) - _parse_expr(ch.rhs_str)
            sig = f"THM::{canonical_signature_text([diff])}::{ch.domain_spec}::{int(ch.strict)}"
            if sig not in existing_sigs:
                challenges.append(ch)
            if len(challenges) >= count:
                break

    while len(challenges) < count:
        challenges.append(forge_theorem_conjecture(rng, tier=tier))

    items: list[dict[str, Any]] = []
    proved_cnt = 0
    refuted_cnt = 0
    unproved_cnt = 0

    for ch in challenges[:count]:
        rep = inv.investigate(ch, max_cycles=max_cycles, record_memory=True)
        if rep.status == "PROVED":
            proved_cnt += 1
        elif rep.status == "REFUTED":
            refuted_cnt += 1
        else:
            unproved_cnt += 1
        items.append(
            {
                "title": ch.title,
                "topic": ch.topic,
                "statement": ch.statement,
                "status": rep.status,
                "lemmas": list(rep.lemmas),
                "certificate": rep.proof_certificate,
                "counterexamples": [{"assignment": c.assignment, "gap": c.gap, "barrier": c.barrier_tag} for c in rep.counterexamples],
                "cycles_used": rep.cycles_used,
            }
        )

    export_info: dict[str, Any] | None = None
    if export_jsonl:
        export_info = store.export_theorem_jsonl(out_dir=export_dir)

    sleep_info = None
    if auto_finetune:
        srep = run_sleep_cycle(store, checkpoint_dir=checkpoints_dir, epochs=epochs, min_samples=8)
        sleep_info = {
            "trained": srep.trained,
            "promoted": srep.promoted,
            "reason": srep.reason,
        }

    return {
        "count": len(items),
        "proved_count": proved_cnt,
        "refuted_count": refuted_cnt,
        "unproved_count": unproved_cnt,
        "items": items,
        "export": export_info,
        "sleep": sleep_info,
    }
