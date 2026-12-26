"""Rung 3 Mathematical Discovery: Number Theory, Induction, Congruences & Lean 4 Formal Proofs.

Extends Math Whiz beyond continuous inequalities into discrete/number-theoretic reasoning:
  - Universal modular congruences (divisibility, non-residues) via residue exhaustion + Lean 4
  - Mathematical induction on finite sums, power divisibility, and discrete growth bounds
  - Integer Diophantine impossibility via modulo obstruction sieves + Lean 4 formal proofs
  - Counterexample integer/modular falsification + 4-Mind tactic debate + Lean 4 DPO/SFT export
"""

from __future__ import annotations

import itertools
import math
import random
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import sympy as sp

from math_whiz.investigator import BrainScorer, EvidenceHeuristicScorer
from math_whiz.lean_kernel import LeanVerifyResult, try_lean_tactics, verify_lean_proof
from math_whiz.memory import ExperienceStore
from math_whiz.sandbox import MOVE_TYPE_TO_ID, expr_complexity
from math_whiz.state import DebateLedger, MindDebateOutput
from math_whiz.theorems import _format_theorem_debate_notes
from math_whiz.tokenizer import encode_equations
from math_whiz.trainer import load_active_brain, run_sleep_cycle

RUNG3_TACTIC_TO_SLOT: dict[str, str] = {
    "residue_exhaustion_lean": "factor_split",
    "induction_base_step_lean": "isolate_and_square",
    "induction_pow_mod_lean": "log_or_exp_transform",
    "induction_ineq_step_lean": "expand_simplify",
    "diophantine_mod_obstruction": "clear_denominators",
}


@dataclass(frozen=True)
class Rung3Challenge:
    """Structured Rung 3 integer / inductive / modular theorem or conjecture."""

    topic: str
    title: str
    kind: str  # "congruence" | "induction_sum" | "induction_pow_mod" | "induction_ineq" | "diophantine_mod"
    params: dict[str, Any]
    source: str = "curated:rung3"

    @property
    def statement(self) -> str:
        p = self.params
        if self.kind == "congruence":
            if p.get("not_equal"):
                return f"forall n in Z: ({p['expr']}) mod {p['modulus']} != {p.get('forbidden_rem', 0)}"
            return f"forall n in Z: ({p['expr']}) mod {p['modulus']} = 0"
        if self.kind == "induction_sum":
            fac = int(p.get("lhs_factor", 1))
            prefix = f"{fac} * " if fac != 1 else ""
            return f"forall n in N: {prefix}sum_{{i=0}}^n ({p['term_expr']}) = {p['closed_rhs']}"
        if self.kind == "induction_pow_mod":
            off = int(p["const_offset"])
            sign_s = f"+ {off}" if off >= 0 else f"- {abs(off)}"
            return f"forall n in N: ({p['base']}^n {sign_s}) mod {p['modulus']} = 0"
        if self.kind == "induction_ineq":
            mn = int(p.get("min_n", 0))
            dom = f"n >= {mn}" if mn > 0 else "n in N"
            return f"forall {dom}: {p['base']}^n >= {p['poly_rhs']}"
        if self.kind == "diophantine_mod":
            vars_s = ", ".join(p["vars"])
            return f"forall {vars_s} in Z: {p['lhs_expr']} != {p['rhs_int']}"
        return f"Rung3[{self.kind}]"


@dataclass(frozen=True)
class Rung3Witness:
    """Concrete integer counterexample refuting a Rung 3 conjecture."""

    assignment: dict[str, int]
    observed_desc: str
    barrier_tag: str


@dataclass(frozen=True)
class Rung3StepRecord:
    cycle: int
    tactic: str
    goal_before: str
    goal_after: str
    lemma_invented: str | None
    lean4_verified: bool
    debate_notes: tuple[str, ...]


@dataclass(frozen=True)
class Rung3Report:
    challenge: Rung3Challenge
    status: str  # "PROVED" | "REFUTED" | "UNPROVED"
    lean4_verified: bool
    lean4_code: str | None
    proof_certificate: str | None
    lemmas: tuple[str, ...]
    counterexamples: tuple[Rung3Witness, ...]
    barrier_tags: tuple[str, ...]
    steps: tuple[Rung3StepRecord, ...]
    cycles_used: int
    sft_messages: tuple[dict[str, str], ...]
    contrastive_pairs: tuple[dict[str, Any], ...]
    lean_attempts: int = 0
    neural_picked_winner: bool = False
    repaired_discovery: dict[str, Any] | None = None


def repair_refuted_rung3(ch: Rung3Challenge, cx: Rung3Witness) -> Rung3Challenge | None:
    """Synthesize a valid theorem repair from a Rung 3 integer/modular counterexample."""
    p = dict(ch.params)
    if ch.kind == "induction_ineq":
        bad_n = int(cx.assignment.get("n", 0))
        new_mn = max(int(p.get("min_n", 0)) + 1, bad_n + 1)
        if new_mn > 12:
            return None
        p["min_n"] = new_mn
        return Rung3Challenge(
            topic=ch.topic,
            title=f"Repaired (n >= {new_mn}): {ch.title}",
            kind="induction_ineq",
            params=p,
            source=f"repair:{ch.source}",
        )

    if ch.kind == "induction_pow_mod":
        b = int(p["base"])
        m = int(p["modulus"])
        # Classic (b^n + off) mod m = 0: when (b - 1) mod m == 0, off = -1 restores divisibility
        if m >= 2 and (b - 1) % m == 0 and int(p.get("const_offset", -1)) != -1:
            p["const_offset"] = -1
            return Rung3Challenge(
                topic=ch.topic,
                title=f"Repaired Offset: {ch.title}",
                kind="induction_pow_mod",
                params=p,
                source=f"repair:{ch.source}",
            )
        new_m = math.gcd(abs(b - 1), abs(1 + int(p.get("const_offset", -1))))
        if new_m >= 2 and new_m != m:
            p["modulus"] = new_m
            return Rung3Challenge(
                topic=ch.topic,
                title=f"Repaired Mod {new_m}: {ch.title}",
                kind="induction_pow_mod",
                params=p,
                source=f"repair:{ch.source}",
            )
        return None

    if ch.kind == "congruence":
        m = int(p["modulus"])
        n_sym = sp.Symbol("n")
        expr = sp.sympify(p["expr"])
        if not bool(p.get("not_equal", False)) and expr.is_polynomial(n_sym):
            imgs = {(_sym_eval_int(expr, {n_sym: r}) % m) for r in range(m)}
            g = m
            for r in imgs:
                if r != 0:
                    g = math.gcd(g, r)
            if 2 <= g < m:
                p["modulus"] = g
                return Rung3Challenge(
                    topic=ch.topic,
                    title=f"Repaired Mod {g}: {ch.title}",
                    kind="congruence",
                    params=p,
                    source=f"repair:{ch.source}",
                )
        return None

    if ch.kind == "induction_sum":
        i_sym = sp.Symbol("i")
        n_sym = sp.Symbol("n")
        term = sp.sympify(p["term_expr"])
        fac = int(p.get("lhs_factor", 1))
        try:
            closed = sp.factor(sp.expand(fac * sp.summation(term, (i_sym, 0, n_sym))))
        except Exception:
            return None
        p["closed_rhs"] = str(closed)
        return Rung3Challenge(
            topic=ch.topic,
            title=f"Repaired Series: {ch.title}",
            kind="induction_sum",
            params=p,
            source=f"repair:{ch.source}",
        )

    if ch.kind == "diophantine_mod":
        expr = sp.sympify(p["lhs_expr"])
        vsyms = [sp.Symbol(v) for v in p["vars"]]
        if len(vsyms) <= 2:
            # Find smallest modulus m in 2..5 and a forbidden residue near target
            for mod_m in (3, 4, 5):
                img = {
                    _sym_eval_int(expr, dict(zip(vsyms, vec))) % mod_m
                    for vec in itertools.product(range(mod_m), repeat=len(vsyms))
                }
                for rem in range(1, mod_m):
                    if rem not in img:
                        p["rhs_int"] = rem
                        return Rung3Challenge(
                            topic=ch.topic,
                            title=f"Repaired Obstruction RHS={rem}: {ch.title}",
                            kind="diophantine_mod",
                            params=p,
                            source=f"repair:{ch.source}",
                        )
    return None


def _sym_eval_int(expr: sp.Expr, subs: dict[sp.Symbol, int]) -> int:
    val = sp.expand(expr).subs(subs)
    return int(val)


def _hunt_rung3_counterexamples(ch: Rung3Challenge) -> list[Rung3Witness]:
    """Fast integer & modular counterexample sweep before attempting proof or Lean compilation."""
    p = ch.params
    if ch.kind == "congruence":
        n_sym = sp.Symbol("n")
        expr = sp.sympify(p["expr"])
        m = int(p["modulus"])
        not_eq = bool(p.get("not_equal", False))
        forb = int(p.get("forbidden_rem", 0))
        for val in range(-250, 251):
            r = _sym_eval_int(expr, {n_sym: val}) % m
            if not_eq and r == forb:
                tag = "prime_formula_collapse" if abs(val) >= 15 else "residue_collision"
                return [Rung3Witness({"n": val}, f"({p['expr']}) mod {m} = {r} == {forb}", tag)]
            if (not not_eq) and r != 0:
                tag = "boundary_mod_mismatch" if val in (0, 1, -1) else "residue_nonzero"
                return [Rung3Witness({"n": val}, f"({p['expr']}) mod {m} = {r} != 0", tag)]
        return []

    if ch.kind == "induction_sum":
        i_sym = sp.Symbol("i")
        n_sym = sp.Symbol("n")
        term = sp.sympify(p["term_expr"])
        rhs = sp.sympify(p["closed_rhs"])
        fac = int(p.get("lhs_factor", 1))
        acc = 0
        for nv in range(45):
            acc += _sym_eval_int(term, {i_sym: nv})
            lhs_val = fac * acc
            rhs_val = _sym_eval_int(rhs, {n_sym: nv})
            if lhs_val != rhs_val:
                tag = "base_case_mismatch" if nv == 0 else "formula_drift"
                return [Rung3Witness({"n": nv}, f"lhs={lhs_val} vs rhs={rhs_val}", tag)]
        return []

    if ch.kind == "induction_pow_mod":
        b = int(p["base"])
        off = int(p["const_offset"])
        m = int(p["modulus"])
        for nv in range(30):
            r = (pow(b, nv, m) + off) % m
            if r != 0:
                return [Rung3Witness({"n": nv}, f"({b}^{nv} + {off}) mod {m} = {r} != 0", "base_modulus_mismatch")]
        return []

    if ch.kind == "induction_ineq":
        b = int(p["base"])
        mn = int(p.get("min_n", 0))
        n_sym = sp.Symbol("n")
        rhs = sp.sympify(p["poly_rhs"])
        for nv in range(mn, mn + 60):
            lhs_val = pow(b, nv)
            rhs_val = _sym_eval_int(rhs, {n_sym: nv})
            if lhs_val < rhs_val:
                return [Rung3Witness({"n": nv}, f"{b}^{nv}={lhs_val} < rhs={rhs_val}", "small_n_inversion")]
        return []

    if ch.kind == "diophantine_mod":
        expr = sp.sympify(p["lhs_expr"])
        vnames = list(p["vars"])
        vsyms = [sp.Symbol(v) for v in vnames]
        target = int(p["rhs_int"])
        span = range(-12, 13) if len(vnames) <= 2 else range(-6, 7)
        for combo in itertools.product(span, repeat=len(vnames)):
            subs = dict(zip(vsyms, combo))
            if _sym_eval_int(expr, subs) == target:
                assign = dict(zip(vnames, combo))
                return [Rung3Witness(assign, f"{p['lhs_expr']} = {target} (solvable witness)", "explicit_integer_witness")]
        return []

    return []


def _to_lean_int_expr(expr: sp.Expr, *, expand: bool = True) -> str:
    """Translate clean SymPy integer polynomial into standalone Lean 4 Int/Nat expression."""
    if expand:
        expr = sp.expand(expr)
    if expr.is_Integer:
        v = int(expr)
        return f"({v})" if v < 0 else str(v)
    if isinstance(expr, sp.Symbol):
        return expr.name
    if isinstance(expr, sp.Add):
        parts = [_to_lean_int_expr(a, expand=False) for a in expr.args]
        return "(" + " + ".join(parts) + ")"
    if isinstance(expr, sp.Mul):
        parts = [_to_lean_int_expr(a, expand=False) for a in expr.args]
        return "(" + " * ".join(parts) + ")"
    if isinstance(expr, sp.Pow):
        base, exp = expr.args
        if exp.is_Integer and int(exp) >= 1:
            b_s = _to_lean_int_expr(base, expand=False)
            e_n = int(exp)
            if e_n == 1:
                return b_s
            return "(" + " * ".join([b_s] * e_n) + ")"
    return str(expr)


def _lean_theorem_for_congruence(ch: Rung3Challenge) -> tuple[str, list[tuple[str, str]]]:
    p = ch.params
    expr = sp.sympify(p["expr"])
    m = int(p["modulus"])
    lean_expr = _to_lean_int_expr(expr)
    if p.get("not_equal"):
        goal = f"{lean_expr} % ({m} : Int) ≠ ({int(p.get('forbidden_rem', 0))} : Int)"
    else:
        goal = f"{lean_expr} % ({m} : Int) = 0"
    header = f"set_option linter.unusedSimpArgs false in\ntheorem rung3_cong (n : Int) : {goal} := by"
    cases_disj = " ∨ ".join(f"n % ({m} : Int) = {i}" for i in range(m))
    cases_bind = " | ".join(f"h{i}" for i in range(m))
    tactics = [
        ("omega_direct", "  omega"),
        ("naive_mod_simp", "  simp only [Int.sub_emod, Int.add_emod, Int.mul_emod]\n  omega"),
        (
            f"residue_exhaust_mod_{m}",
            f"  have h : {cases_disj} := by omega\n"
            f"  rcases h with {cases_bind} <;>\n"
            f"    (try simp [Int.sub_emod, Int.add_emod, Int.mul_emod, *]) <;> omega",
        ),
    ]
    return header, tactics


def _lean_theorem_for_sum(ch: Rung3Challenge) -> tuple[str, list[tuple[str, str]]]:
    p = ch.params
    term = sp.sympify(p["term_expr"])
    rhs = sp.sympify(p["closed_rhs"])
    fac = int(p.get("lhs_factor", 1))
    is_pow = term.has(sp.Pow) and any(not pw.exp.is_number for pw in term.atoms(sp.Pow))

    if is_pow:
        # Geometric base^i pattern, e.g. 2^i or 3^i
        pw = next(iter(term.atoms(sp.Pow)))
        base_n = int(pw.base)
        term_base = _to_lean_int_expr(term.subs(sp.Symbol("i"), 0))
        term_succ = f"{base_n} ^ (k + 1)"
        rhs_n = str(rhs).replace("**", "^")
        header = (
            f"def seqSum : Nat → Nat\n"
            f"  | 0 => {term_base}\n"
            f"  | k + 1 => seqSum k + {term_succ}\n\n"
            f"theorem rung3_sum (n : Nat) : {fac} * seqSum n = {rhs_n} := by"
        )
        tactics = [
            ("omega_only", "  induction n with\n  | zero => decide\n  | succ k ih =>\n    simp [seqSum]\n    omega"),
            (
                "pow_succ_induction",
                f"  induction n with\n"
                f"  | zero => decide\n"
                f"  | succ k ih =>\n"
                f"    have hpow : {base_n} ^ (k + 1 + 1) = {base_n} ^ (k + 1) * {base_n} := by rfl\n"
                f"    have hk : 1 ≤ {base_n} ^ (k + 1) := Nat.one_le_pow (k + 1) {base_n} (by decide)\n"
                f"    rw [seqSum, Nat.mul_add]\n"
                f"    omega",
            ),
        ]
        return header, tactics

    term_k_succ = _to_lean_int_expr(term.subs(sp.Symbol("i"), sp.Symbol("k") + 1))
    term_zero = int(term.subs(sp.Symbol("i"), 0))
    rhs_n = _to_lean_int_expr(rhs)
    header = (
        f"def seqSum : Nat → Nat\n"
        f"  | 0 => {term_zero}\n"
        f"  | k + 1 => seqSum k + {term_k_succ}\n\n"
        f"theorem rung3_sum (n : Nat) : {fac} * seqSum n = {rhs_n} := by"
    )
    tactics = [
        ("omega_only", "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    rw [seqSum, Nat.mul_add, ih]\n    omega"),
        ("induction_grind_ring", "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    rw [seqSum, Nat.mul_add, ih]\n    grind"),
    ]
    return header, tactics


def _lean_theorem_for_pow_mod(ch: Rung3Challenge) -> tuple[str, list[tuple[str, str]]]:
    p = ch.params
    b = int(p["base"])
    off = int(p["const_offset"])
    m = int(p["modulus"])
    if off < 0:
        abs_off = abs(off)
        header = f"theorem rung3_pow_mod (n : Nat) : ({b} ^ n - {abs_off}) % {m} = 0 := by"
        tactics = [
            ("decide_direct", "  decide"),
            (
                "nat_pow_induction",
                f"  induction n with\n"
                f"  | zero => decide\n"
                f"  | succ k ih =>\n"
                f"    have hk : 1 ≤ {b} ^ k := Nat.one_le_pow k {b} (by decide)\n"
                f"    have hpow : {b} ^ (k + 1) = {b} ^ k * {b} := by rfl\n"
                f"    have hsplit : {b} ^ k * {b} - {abs_off} = ({b} ^ k - {abs_off}) * {b} + ({b * abs_off - abs_off}) := by omega\n"
                f"    rw [hpow, hsplit, Nat.add_mod, Nat.mul_mod, ih]\n"
                f"    try decide",
            ),
        ]
    else:
        header = f"theorem rung3_pow_mod (n : Nat) : ({b} ^ n + {off}) % {m} = 0 := by"
        tactics = [
            ("decide_direct", "  decide"),
            (
                "nat_pow_add_induction",
                f"  induction n with\n"
                f"  | zero => decide\n"
                f"  | succ k ih =>\n"
                f"    have hpow : {b} ^ (k + 1) = {b} ^ k * {b} := by rfl\n"
                f"    have hsplit : {b} ^ k * {b} + {off} = ({b} ^ k + {off}) * {b} - ({b * off - off}) := by\n"
                f"      have hk : 1 ≤ {b} ^ k := Nat.one_le_pow k {b} (by decide)\n"
                f"      omega\n"
                f"    rw [hpow, hsplit]\n"
                f"    omega",
            ),
        ]
    return header, tactics


def _lean_theorem_for_ineq(ch: Rung3Challenge) -> tuple[str, list[tuple[str, str]]]:
    p = ch.params
    b = int(p["base"])
    mn = int(p.get("min_n", 0))
    rhs_expr = sp.sympify(p["poly_rhs"])
    deg = sp.Poly(rhs_expr, sp.Symbol("n")).total_degree() if rhs_expr.is_polynomial(sp.Symbol("n")) else 1
    rhs_n = _to_lean_int_expr(rhs_expr)

    if mn == 0 and deg <= 1:
        header = f"theorem rung3_exp_ineq (n : Nat) : {b} ^ n ≥ {rhs_n} := by"
        tactics = [
            ("omega_direct", "  omega"),
            (
                "linear_exp_induction",
                f"  induction n with\n"
                f"  | zero => decide\n"
                f"  | succ k ih =>\n"
                f"    have hpow : {b} ^ (k + 1) = {b} ^ k * {b} := by rfl\n"
                f"    omega",
            ),
        ]
        return header, tactics

    # Shifted quadratic exponential bound e.g. n >= 4 -> 2^n >= n*n (keep unexpanded (r+mn) shape to match ih)
    rhs_n_raw = _to_lean_int_expr(rhs_expr, expand=False)
    header = f"theorem rung3_exp_ineq (n : Nat) (h : n ≥ {mn}) : {b} ^ n ≥ {rhs_n_raw} := by"
    cases_lt = " | ".join(str(i) for i in range(mn))
    rhs_cur = _to_lean_int_expr(rhs_expr.subs(sp.Symbol("n"), sp.Symbol("r") + mn), expand=False)
    rhs_next = _to_lean_int_expr(rhs_expr.subs(sp.Symbol("n"), sp.Symbol("r") + 1 + mn), expand=False)
    tactics = [
        ("omega_direct", "  omega"),
        (
            "shifted_induction_grind",
            f"  match n with\n"
            f"  | {cases_lt} => omega\n"
            f"  | m + {mn} =>\n"
            f"    clear h\n"
            f"    induction m with\n"
            f"    | zero => decide\n"
            f"    | succ r ih =>\n"
            f"      have hpow : {b} ^ (r + 1 + {mn}) = {b} * {b} ^ (r + {mn}) := by\n"
            f"        rw [Nat.add_right_comm, Nat.pow_succ]; omega\n"
            f"      have hstep : {rhs_next} ≤ {b} * {rhs_cur} := by grind\n"
            f"      have h_rhs : ({rhs_next}) = ({rhs_expr.subs(sp.Symbol('n'), sp.Symbol('r') + 1 + mn)}) := by rfl\n"
            f"      omega",
        ),
    ]
    return header, tactics


def _lean_theorem_for_diophantine(ch: Rung3Challenge, mod_witness: int) -> tuple[str, list[tuple[str, str]]]:
    p = ch.params
    vnames = list(p["vars"])
    args = " ".join(f"({v} : Int)" for v in vnames)
    lhs_s = _to_lean_int_expr(sp.sympify(p["lhs_expr"]))
    rhs_int = int(p["rhs_int"])
    header = f"theorem rung3_dioph {args} : {lhs_s} ≠ ({rhs_int} : Int) := by"
    tactics = [("omega_direct", "  omega")]
    # When all coefficients divide evenly or small mod residue check works cleanly
    if len(vnames) <= 2 and mod_witness <= 5:
        v0 = vnames[0]
        disj0 = " ∨ ".join(f"{v0} % ({mod_witness} : Int) = {i}" for i in range(mod_witness))
        bind0 = " | ".join(f"hx{i}" for i in range(mod_witness))
        if len(vnames) == 1:
            script = (
                f"  have h0 : {disj0} := by omega\n"
                f"  intro heq\n"
                f"  have hm : ({lhs_s}) % ({mod_witness} : Int) = ({rhs_int} : Int) % ({mod_witness} : Int) := congrArg (· % ({mod_witness} : Int)) heq\n"
                f"  rcases h0 with {bind0} <;> simp only [Int.add_emod, Int.sub_emod, Int.mul_emod, *] at hm <;> revert hm <;> decide"
            )
        else:
            v1 = vnames[1]
            disj1 = " ∨ ".join(f"{v1} % ({mod_witness} : Int) = {i}" for i in range(mod_witness))
            bind1 = " | ".join(f"hy{i}" for i in range(mod_witness))
            script = (
                f"  have h0 : {disj0} := by omega\n"
                f"  have h1 : {disj1} := by omega\n"
                f"  intro heq\n"
                f"  have hm : ({lhs_s}) % ({mod_witness} : Int) = ({rhs_int} : Int) % ({mod_witness} : Int) := congrArg (· % ({mod_witness} : Int)) heq\n"
                f"  rcases h0 with {bind0} <;> rcases h1 with {bind1} <;>\n"
                f"    simp only [Int.add_emod, Int.sub_emod, Int.mul_emod, *] at hm <;> revert hm <;> decide"
            )
        tactics.append((f"mod_{mod_witness}_obstruction", script))
    return header, tactics


def _rung3_blind_features(ch: Rung3Challenge, surrogate_eq: sp.Expr, tac: str) -> list[float]:
    """Build non-leaking 14-D structural features from problem shape & candidate tactic family."""
    comp = min(1.0, float(expr_complexity([surrogate_eq])) / 25.0)
    is_cong = 1.0 if ch.kind == "congruence" else 0.0
    is_sum = 1.0 if ch.kind == "induction_sum" else 0.0
    is_pow = 1.0 if ch.kind == "induction_pow_mod" else 0.0
    is_ineq = 1.0 if ch.kind == "induction_ineq" else 0.0
    is_dioph = 1.0 if ch.kind == "diophantine_mod" else 0.0
    match_score = {
        "residue_exhaustion_lean": is_cong,
        "induction_base_step_lean": is_sum,
        "induction_pow_mod_lean": is_pow,
        "induction_ineq_step_lean": is_ineq,
        "diophantine_mod_obstruction": is_dioph,
    }.get(tac, 0.0)
    return [
        0.35 + 0.55 * match_score,
        match_score,
        0.4 * match_score,
        is_sum * match_score,
        is_dioph,
        0.0,
        0.2 * (1.0 - match_score),
        0.25 * match_score,
        0.1,
        0.0,
        1.0 if (is_cong or is_dioph) else 0.0,
        0.5 * match_score,
        comp,
        1.0 if tac in ("residue_exhaustion_lean", "induction_pow_mod_lean", "induction_base_step_lean") else 0.0,
    ]


def _lean_subtactic_features(
    ch: Rung3Challenge,
    surrogate_eq: sp.Expr,
    label: str,
    idx: int,
    total_tacs: int,
) -> list[float]:
    """Non-leaking 14-D features distinguishing direct vs structural Lean 4 tactic scripts."""
    is_direct = 1.0 if any(k in label for k in ("direct", "only", "decide_direct")) else 0.0
    is_structural = 1.0 - is_direct
    comp = min(1.0, float(expr_complexity([surrogate_eq])) / 25.0)
    mod_val = float(ch.params.get("modulus", ch.params.get("min_n", 2)) or 2)
    mod_norm = min(1.0, abs(mod_val) / 12.0)
    is_ind = 1.0 if ch.kind.startswith("induction") else 0.0
    is_dioph = 1.0 if ch.kind == "diophantine_mod" else 0.0
    pos_ratio = float(idx) / max(1, total_tacs - 1) if total_tacs > 1 else 0.0
    return [
        0.4 + 0.4 * is_structural,
        is_structural,
        0.3 * is_ind,
        0.35 * mod_norm,
        is_dioph,
        0.0,
        0.15 * is_direct,
        0.2 * is_structural,
        0.25 * is_ind * is_structural,
        0.1 * pos_ratio,
        0.0,
        0.85 * is_structural,
        comp,
        mod_norm * is_structural,
    ]


def _run_lean_ordered(
    hdr: str,
    tacs: list[tuple[str, str]],
    *,
    run_lean4: bool,
    prefer_strong_first: bool,
    ch: Rung3Challenge | None = None,
    surrogate_eq: sp.Expr | None = None,
    tactic_ranker: Any = None,
) -> tuple[bool, str | None, list[tuple[str, str]], int, str | None, dict[str, list[float]]]:
    if not run_lean4:
        return False, None, [], 0, None, {}
    feats_by_lbl: dict[str, list[float]] = {}
    if ch is not None and surrogate_eq is not None:
        for i, (lbl, _) in enumerate(tacs):
            feats_by_lbl[lbl] = _lean_subtactic_features(ch, surrogate_eq, lbl, i, len(tacs))

    if tactic_ranker is not None and len(tacs) > 1 and feats_by_lbl:
        order = tactic_ranker(tacs, feats_by_lbl)
        ordered = [tacs[i] for i in order]
    else:
        ordered = list(reversed(tacs)) if prefer_strong_first else list(tacs)

    l_ok, win_lbl, l_src, rejected_raw, _ = try_lean_tactics(hdr, ordered)
    rej = [(f"Lean tactic `{lbl}`", err) for lbl, err in rejected_raw]
    attempts = len(rejected_raw) + (1 if l_ok else 0)
    return l_ok, l_src, rej, attempts, win_lbl, feats_by_lbl


def _verify_symbolically_and_lean(
    ch: Rung3Challenge,
    *,
    run_lean4: bool = True,
    prefer_strong_first: bool = False,
    surrogate_eq: sp.Expr | None = None,
    tactic_ranker: Any = None,
) -> tuple[bool, str, str | None, str | None, bool, str | None, list[tuple[str, str]], int, str | None, dict[str, list[float]]]:
    """Run exact discrete proof + real Lean 4 tactic check; return winning tactic, rejects & contrast feats."""
    p = ch.params
    if ch.kind == "congruence":
        n_sym = sp.Symbol("n")
        expr = sp.sympify(p["expr"])
        m = int(p["modulus"])
        not_eq = bool(p.get("not_equal", False))
        forb = int(p.get("forbidden_rem", 0))
        if m <= 0 or not expr.is_polynomial(n_sym):
            return False, "residue_exhaustion_lean", None, None, False, None, [], 0, None, {}
        residues = {(_sym_eval_int(expr, {n_sym: r}) % m) for r in range(m)}
        sym_ok = (forb not in residues) if not_eq else (residues == {0})
        if not sym_ok:
            return False, "residue_exhaustion_lean", None, None, False, None, [], 0, None, {}
        cert = f"Exhaustive residue check over Z/{m}Z verifies image={sorted(residues)}"
        lemma = f"Periodic residue class equivalence modulo {m}"
        l_ok, l_src, rej, att, wlbl, fdict = False, None, [], 0, None, {}
        if m <= 8:
            hdr, tacs = _lean_theorem_for_congruence(ch)
            l_ok, l_src, rej, att, wlbl, fdict = _run_lean_ordered(
                hdr, tacs, run_lean4=run_lean4, prefer_strong_first=prefer_strong_first,
                ch=ch, surrogate_eq=surrogate_eq, tactic_ranker=tactic_ranker,
            )
        return True, "residue_exhaustion_lean", cert, lemma, l_ok, l_src, rej, att, wlbl, fdict

    if ch.kind == "induction_sum":
        i_sym = sp.Symbol("i")
        n_sym = sp.Symbol("n")
        term = sp.sympify(p["term_expr"])
        rhs = sp.sympify(p["closed_rhs"])
        fac = int(p.get("lhs_factor", 1))
        base_ok = fac * _sym_eval_int(term, {i_sym: 0}) == _sym_eval_int(rhs, {n_sym: 0})
        step_diff = sp.simplify(rhs.subs(n_sym, n_sym + 1) - rhs - fac * term.subs(i_sym, n_sym + 1))
        if not (base_ok and step_diff == 0):
            return False, "induction_base_step_lean", None, None, False, None, [], 0, None, {}
        cert = f"Induction on N: P(0) holds and step diff = 0 ({fac}*term(n+1) = rhs(n+1) - rhs(n))"
        lemma = f"Inductive step identity {fac} * ({term.subs(i_sym, n_sym + 1)}) = rhs(n+1) - rhs(n)"
        hdr, tacs = _lean_theorem_for_sum(ch)
        l_ok, l_src, rej, att, wlbl, fdict = _run_lean_ordered(
            hdr, tacs, run_lean4=run_lean4, prefer_strong_first=prefer_strong_first,
            ch=ch, surrogate_eq=surrogate_eq, tactic_ranker=tactic_ranker,
        )
        return True, "induction_base_step_lean", cert, lemma, l_ok, l_src, rej, att, wlbl, fdict

    if ch.kind == "induction_pow_mod":
        b = int(p["base"])
        off = int(p["const_offset"])
        m = int(p["modulus"])
        base_rem = (1 + off) % m
        step_shift = ((b - 1) * off) % m
        if base_rem != 0 or step_shift != 0:
            return False, "induction_pow_mod_lean", None, None, False, None, [], 0, None, {}
        cert = f"Inductive modular proof: ({b}^0 + {off}) mod {m} = 0 and ({b}-1)*({off}) mod {m} = 0"
        lemma = f"Identity {b}^(k+1) + ({off}) = {b}*({b}^k + ({off})) - ({(b - 1) * off})"
        hdr, tacs = _lean_theorem_for_pow_mod(ch)
        l_ok, l_src, rej, att, wlbl, fdict = _run_lean_ordered(
            hdr, tacs, run_lean4=run_lean4, prefer_strong_first=prefer_strong_first,
            ch=ch, surrogate_eq=surrogate_eq, tactic_ranker=tactic_ranker,
        )
        return True, "induction_pow_mod_lean", cert, lemma, l_ok, l_src, rej, att, wlbl, fdict

    if ch.kind == "induction_ineq":
        b = int(p["base"])
        mn = int(p.get("min_n", 0))
        n_sym = sp.Symbol("n")
        rhs = sp.sympify(p["poly_rhs"])
        if b < 2 or _sym_eval_int(rhs, {n_sym: mn}) > pow(b, mn):
            return False, "induction_ineq_step_lean", None, None, False, None, [], 0, None, {}
        k_sym = sp.Symbol("k")
        shift_step = sp.expand(b * rhs.subs(n_sym, k_sym + mn) - rhs.subs(n_sym, k_sym + 1 + mn))
        try:
            poly = sp.Poly(shift_step, k_sym)
            coeffs_ok = all(float(c) >= 0.0 for c in poly.all_coeffs())
        except Exception:
            coeffs_ok = False
        if not coeffs_ok:
            return False, "induction_ineq_step_lean", None, None, False, None, [], 0, None, {}
        cert = f"Inductive growth bound: {b}^{mn} >= rhs({mn}) and {b}*rhs(m+{mn}) - rhs(m+1+{mn}) = {shift_step} >= 0 for m >= 0"
        lemma = f"Inductive step inequality {b}*rhs(k) >= rhs(k+1) verified symbolically"
        hdr, tacs = _lean_theorem_for_ineq(ch)
        l_ok, l_src, rej, att, wlbl, fdict = _run_lean_ordered(
            hdr, tacs, run_lean4=run_lean4, prefer_strong_first=prefer_strong_first,
            ch=ch, surrogate_eq=surrogate_eq, tactic_ranker=tactic_ranker,
        )
        return True, "induction_ineq_step_lean", cert, lemma, l_ok, l_src, rej, att, wlbl, fdict

    if ch.kind == "diophantine_mod":
        expr = sp.sympify(p["lhs_expr"])
        vnames = list(p["vars"])
        vsyms = [sp.Symbol(v) for v in vnames]
        target = int(p["rhs_int"])
        if len(vnames) > 3:
            return False, "diophantine_mod_obstruction", None, None, False, None, [], 0, None, {}
        for mod_m in (2, 3, 4, 5, 6, 7, 8, 9, 12):
            img = {
                _sym_eval_int(expr, dict(zip(vsyms, vec))) % mod_m
                for vec in itertools.product(range(mod_m), repeat=len(vnames))
            }
            t_rem = target % mod_m
            if t_rem not in img:
                cert = f"Modulo {mod_m} obstruction: LHS image mod {mod_m} is {sorted(img)}, never hits RHS mod {mod_m} = {t_rem}"
                lemma = f"Finite image obstruction mod {mod_m}: {t_rem} not in {sorted(img)}"
                l_ok, l_src, rej, att, wlbl, fdict = False, None, [], 0, None, {}
                if mod_m <= 5 and len(vnames) <= 2:
                    hdr, tacs = _lean_theorem_for_diophantine(ch, mod_m)
                    l_ok, l_src, rej, att, wlbl, fdict = _run_lean_ordered(
                        hdr, tacs, run_lean4=run_lean4, prefer_strong_first=prefer_strong_first,
                        ch=ch, surrogate_eq=surrogate_eq, tactic_ranker=tactic_ranker,
                    )
                return True, "diophantine_mod_obstruction", cert, lemma, l_ok, l_src, rej, att, wlbl, fdict
        return False, "diophantine_mod_obstruction", None, None, False, None, [], 0, None, {}

    return False, "residue_exhaustion_lean", None, None, False, None, [], 0, None, {}


class Rung3Investigator:
    """Investigates Number Theory, Modular, Induction & Diophantine claims with Lean 4 + 4-Mind Debate."""

    TACTIC_CATALOG: tuple[str, ...] = tuple(RUNG3_TACTIC_TO_SLOT.keys())

    def __init__(self, store: ExperienceStore, brain: BrainScorer | None = None) -> None:
        self.store = store
        self.brain: BrainScorer = brain or EvidenceHeuristicScorer()

    def investigate(
        self,
        ch: Rung3Challenge,
        *,
        record_memory: bool = True,
        run_lean4: bool = True,
        auto_repair: bool = True,
    ) -> Rung3Report:
        sig = f"R3::{ch.kind}::{ch.statement}"
        surrogate_eq = sp.sympify(
            ch.params.get("expr")
            or ch.params.get("closed_rhs")
            or ch.params.get("poly_rhs")
            or ch.params.get("lhs_expr")
            or "n**2 - 1"
        )
        toks = encode_equations([surrogate_eq], max_len=512)

        # 1. Integer / Modular Counterexample Sieve
        cxs = _hunt_rung3_counterexamples(ch)
        if cxs:
            cx = cxs[0]
            barriers = (cx.barrier_tag,)
            st = Rung3StepRecord(1, "counterexample_mod_sieve", ch.statement, f"REFUTED at {cx.assignment}: {cx.observed_desc}", f"Barrier `{cx.barrier_tag}`", False, ())
            sft = (
                {"role": "system", "content": "You are Math Whiz (Rung 3 + Lean 4 Investigator). Check counterexamples across residues and base cases before attempting formal proofs."},
                {"role": "user", "content": f"Prove or refute:\n{ch.statement}"},
                {"role": "assistant", "content": f"Step 1 [Counterexample Sieve] `{cx.barrier_tag}` found witness `{cx.assignment}` ({cx.observed_desc}).\nConclusion: **REFUTED**."},
            )
            prefs = (
                {
                    "prompt": f"Prove or refute: {ch.statement}",
                    "chosen": sft[2]["content"],
                    "rejected": f"Assume `{ch.statement}` holds without checking `{cx.assignment}`.",
                    "margin": 1.0,
                    "topic": ch.topic,
                    "barrier_tags": list(barriers),
                },
            )
            if record_memory:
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
                    domain_spec="Integer / Nat (Rung 3)",
                    lhs_str=ch.statement,
                    rhs_str="0",
                    status="REFUTED",
                    proof_certificate=None,
                    lemmas=[],
                    counterexamples=[{"assignment": cx.assignment, "detail": cx.observed_desc, "barrier": cx.barrier_tag}],
                    barrier_tags=list(barriers),
                    trace_steps=[{"cycle": 1, "tactic": st.tactic, "goal_before": st.goal_before, "goal_after": st.goal_after}],
                    sft_messages=list(sft),
                    contrastive_pairs=list(prefs),
                    source=ch.source,
                    cycles_used=1,
                    rung="rung3_nt_induction",
                    lean4_verified=False,
                    lean4_code=None,
                )
            repaired_info: dict[str, Any] | None = None
            if auto_repair and not ch.source.startswith("repair:"):
                repaired_ch = repair_refuted_rung3(ch, cx)
                if repaired_ch is not None:
                    rep_probe = self.investigate(
                        repaired_ch,
                        record_memory=False,
                        run_lean4=run_lean4,
                        auto_repair=False,
                    )
                    if rep_probe.status == "PROVED":
                        if record_memory:
                            rep_probe = self.investigate(
                                repaired_ch,
                                record_memory=True,
                                run_lean4=run_lean4,
                                auto_repair=False,
                            )
                        repaired_info = {
                            "title": repaired_ch.title,
                            "statement": repaired_ch.statement,
                            "status": rep_probe.status,
                            "lean4_verified": rep_probe.lean4_verified,
                            "certificate": rep_probe.proof_certificate,
                        }
            return Rung3Report(
                ch,
                "REFUTED",
                False,
                None,
                None,
                (),
                (cx,),
                barriers,
                (st,),
                1,
                sft,
                prefs,
                repaired_discovery=repaired_info,
            )

        # 2. Blind 4-Mind Debate ranks proof strategies BEFORE symbolic/Lean 4 compilation
        ledger = DebateLedger()
        feats_list = [_rung3_blind_features(ch, surrogate_eq, tac) for tac in self.TACTIC_CATALOG]
        move_ids = [MOVE_TYPE_TO_ID[RUNG3_TACTIC_TO_SLOT[tac]] for tac in self.TACTIC_CATALOG]
        exp_vec = [0.2, 0.4, 0.2, 0.0, 0.1, 0.0, 0.0, 0.3, 0.1, 0.0, 0.0, 0.0]
        hist_vec = ledger.to_vector()
        debate_notes: tuple[str, ...] = ()
        d_out: MindDebateOutput | None = None
        debate_fn = getattr(self.brain, "debate_candidates", None)
        if callable(debate_fn):
            try:
                d_out = debate_fn(toks, move_ids, feats_list, exp_vec, hist_vec)
            except Exception:
                d_out = None

        neural_top_tac = self.TACTIC_CATALOG[d_out.neural_top_idx] if d_out is not None else self.TACTIC_CATALOG[0]
        prefer_strong = (
            d_out is not None
            and d_out.conclusion_confidence >= 0.40
            and d_out.whom_regret < 0.55
        )

        def _rank_lean_tactics(
            tacs: Sequence[tuple[str, str]],
            feats_by_lbl: dict[str, list[float]],
        ) -> list[int]:
            if callable(debate_fn):
                sub_feats = [feats_by_lbl[lbl] for lbl, _ in tacs]
                slot_id = MOVE_TYPE_TO_ID.get("factor_split", 0)
                sub_mids = [slot_id for _ in tacs]
                try:
                    sub_out = debate_fn(toks, sub_mids, sub_feats, exp_vec, hist_vec)
                    return sorted(range(len(tacs)), key=lambda i: sub_out.scores[i], reverse=True)
                except Exception:
                    pass
            return list(reversed(range(len(tacs)))) if prefer_strong else list(range(len(tacs)))

        (
            ok_sym,
            win_tactic,
            cert,
            lemma,
            lean_ok,
            lean_src,
            lean_rejects,
            lean_att,
            win_lean_lbl,
            sub_feats_by_lbl,
        ) = _verify_symbolically_and_lean(
            ch,
            run_lean4=run_lean4,
            prefer_strong_first=prefer_strong,
            surrogate_eq=surrogate_eq,
            tactic_ranker=_rank_lean_tactics,
        )
        neural_picked_winner = bool(ok_sym and neural_top_tac == win_tactic)
        if d_out is not None:
            debate_notes, _ = _format_theorem_debate_notes(self.TACTIC_CATALOG, d_out, ledger, win_tactic)

        if not ok_sym:
            st = Rung3StepRecord(1, win_tactic, ch.statement, "UNPROVED (insufficient finite/inductive template)", None, False, debate_notes)
            sft = (
                {"role": "system", "content": "You are Math Whiz (Rung 3 + Lean 4 Investigator)."},
                {"role": "user", "content": f"Prove or refute:\n{ch.statement}"},
                {"role": "assistant", "content": "Unable to construct verified proof or counterexample witness (`UNPROVED`)."},
            )
            if record_memory:
                self.store.upsert_theorem_run(
                    canonical_sig=sig,
                    title=ch.title,
                    topic=ch.topic,
                    statement=ch.statement,
                    domain_spec="Integer / Nat (Rung 3)",
                    lhs_str=ch.statement,
                    rhs_str="0",
                    status="UNPROVED",
                    proof_certificate=None,
                    lemmas=[],
                    counterexamples=[],
                    barrier_tags=["unsupported_rung3_pattern"],
                    trace_steps=[{"cycle": 1, "tactic": st.tactic, "goal_before": st.goal_before, "goal_after": st.goal_after}],
                    sft_messages=list(sft),
                    contrastive_pairs=[],
                    source=ch.source,
                    cycles_used=1,
                    rung="rung3_nt_induction",
                    lean4_verified=False,
                    lean4_code=None,
                )
                r3_tier = int(self.store.get_curriculum_tiers()["r3"]["tier"])
                self.store.record_failure_refinement(
                    None,
                    rung="r3",
                    tier=r3_tier,
                    canonical_sig=sig,
                    equations=(ch.statement,),
                    failure_kind="unsupported_rung3_pattern",
                )
            return Rung3Report(ch, "UNPROVED", False, None, None, (), (), ("unsupported_rung3_pattern",), (st,), 1, sft, ())

        lemmas = (lemma,) if lemma else ()
        goal_after = "QED [Lean 4 Kernel Verified]" if lean_ok else "QED [Symbolic / Modular Proof]"
        st = Rung3StepRecord(1, win_tactic, ch.statement, goal_after, lemma, lean_ok, debate_notes)
        lean_section = f"\n\nLean 4 Formal Proof (Verified):\n```lean\n{lean_src.strip()}\n```" if (lean_ok and lean_src) else ""
        sft = (
            {"role": "system", "content": "You are Math Whiz (Rung 3 + Lean 4 Investigator). Produce rigorous modular/inductive reasoning and typecheckable Lean 4 code with zero `sorry`."},
            {"role": "user", "content": f"Prove formally (and provide Lean 4 proof if possible):\n{ch.statement}"},
            {"role": "assistant", "content": f"Step 1 [{win_tactic}]: {cert}\nLemma: {lemma or 'Direct'}{lean_section}\nConclusion: **PROVED**."},
        )

        win_idx = self.TACTIC_CATALOG.index(win_tactic)
        prefs: list[dict[str, Any]] = []
        for lbl, err in lean_rejects:
            prefs.append(
                {
                    "prompt": f"Lean 4 proof synthesis for: {ch.statement}",
                    "chosen": lean_src or cert,
                    "rejected": f"Failing tactic ({lbl}): {err}",
                    "margin": 0.9,
                    "topic": ch.topic,
                    "barrier_tags": ["lean4_tactic_repair"],
                }
            )
        if not prefs:
            alt_tac = next(t for t in self.TACTIC_CATALOG if t != win_tactic)
            prefs.append(
                {
                    "prompt": f"Select Rung 3 proof strategy for: {ch.statement}",
                    "chosen": f"`{win_tactic}`: {cert}",
                    "rejected": f"`{alt_tac}` (inapplicable)",
                    "margin": 0.65,
                    "topic": ch.topic,
                    "barrier_tags": [],
                }
            )

        if record_memory:
            gid = uuid.uuid4().hex[:12]
            self.store.add_training_trace(
                tokens=toks,
                move_type=RUNG3_TACTIC_TO_SLOT[win_tactic],
                features=feats_list[win_idx],
                label=1.0,
                value_target=1.0,
                is_anchor=True,
                sync_mode="self",
                exp_features=exp_vec,
                debate_history=hist_vec,
                step_group_id=gid,
            )
            alt_indices = [i for i in range(len(self.TACTIC_CATALOG)) if i != win_idx][:3]
            for ai in alt_indices:
                self.store.add_training_trace(
                    tokens=toks,
                    move_type=RUNG3_TACTIC_TO_SLOT[self.TACTIC_CATALOG[ai]],
                    features=feats_list[ai],
                    label=0.15,
                    value_target=0.30,
                    is_anchor=False,
                    sync_mode="self_alt",
                    exp_features=exp_vec,
                    debate_history=hist_vec,
                    step_group_id=gid,
                )
            # Train 4-Mind PyTorch Brain directly from Lean compiler pass vs fail tactics
            if win_lean_lbl and len(sub_feats_by_lbl) >= 2:
                lean_gid = uuid.uuid4().hex[:12]
                slot_name = RUNG3_TACTIC_TO_SLOT[win_tactic]
                self.store.add_training_trace(
                    tokens=toks,
                    move_type=slot_name,
                    features=sub_feats_by_lbl[win_lean_lbl],
                    label=1.0,
                    value_target=1.0,
                    is_anchor=True,
                    sync_mode="self",
                    exp_features=exp_vec,
                    debate_history=hist_vec,
                    step_group_id=lean_gid,
                )
                for lbl_s, sfeats in sub_feats_by_lbl.items():
                    if lbl_s == win_lean_lbl:
                        continue
                    failed_cleanly = any(lbl_s in rej_lbl for rej_lbl, _ in lean_rejects)
                    self.store.add_training_trace(
                        tokens=toks,
                        move_type=slot_name,
                        features=sfeats,
                        label=0.0 if failed_cleanly else 0.15,
                        value_target=0.0 if failed_cleanly else 0.25,
                        is_anchor=False,
                        sync_mode="trap" if failed_cleanly else "self_alt",
                        exp_features=exp_vec,
                        debate_history=hist_vec,
                        step_group_id=lean_gid,
                    )
            self.store.upsert_theorem_run(
                canonical_sig=sig,
                title=ch.title,
                topic=ch.topic,
                statement=ch.statement,
                domain_spec="Integer / Nat (Rung 3)",
                lhs_str=ch.statement,
                rhs_str="0",
                status="PROVED",
                proof_certificate=cert,
                lemmas=list(lemmas),
                counterexamples=[],
                barrier_tags=[],
                trace_steps=[{"cycle": 1, "tactic": st.tactic, "goal_before": st.goal_before, "goal_after": st.goal_after, "lean4_verified": lean_ok, "debate_notes": list(debate_notes)}],
                sft_messages=list(sft),
                contrastive_pairs=prefs,
                source=ch.source,
                cycles_used=1,
                rung="rung3_nt_induction",
                lean4_verified=lean_ok,
                lean4_code=lean_src,
            )
            self.store.mark_refinement_resolved_by_sig(sig)

        return Rung3Report(
            ch,
            "PROVED",
            lean_ok,
            lean_src,
            cert,
            lemmas,
            (),
            (),
            (st,),
            1,
            sft,
            tuple(prefs),
            lean_attempts=lean_att,
            neural_picked_winner=neural_picked_winner,
        )


def curated_rung3_bank() -> tuple[Rung3Challenge, ...]:
    """Curated Rung 3 Number Theory, Induction & Diophantine suite + classic near-miss traps."""
    return (
        Rung3Challenge("Modular Arithmetic", "Consecutive Product Parity", "congruence", {"expr": "n*(n + 1)", "modulus": 2}, source="rung3:mod2_pair"),
        Rung3Challenge("Number Theory", "Cubic Factor Divisibility mod 6", "congruence", {"expr": "n**3 - n", "modulus": 6}, source="rung3:cubic_mod6"),
        Rung3Challenge("Number Theory", "Quadratic Residue Mod 4 Obstruction", "congruence", {"expr": "n**2", "modulus": 4, "not_equal": True, "forbidden_rem": 3}, source="rung3:sq_mod4"),
        Rung3Challenge("Induction", "Sum of First n Naturals", "induction_sum", {"term_expr": "i", "lhs_factor": 2, "closed_rhs": "n*(n + 1)"}, source="rung3:sum_n"),
        Rung3Challenge("Induction", "Sum of Squares Formula", "induction_sum", {"term_expr": "i**2", "lhs_factor": 6, "closed_rhs": "n*(n + 1)*(2*n + 1)"}, source="rung3:sum_sq"),
        Rung3Challenge("Induction", "Sum of Cubes Identity", "induction_sum", {"term_expr": "i**3", "lhs_factor": 4, "closed_rhs": "n**2*(n + 1)**2"}, source="rung3:sum_cube"),
        Rung3Challenge("Induction", "Powers of 2 Geometric Sum", "induction_sum", {"term_expr": "2**i", "lhs_factor": 1, "closed_rhs": "2**(n + 1) - 1"}, source="rung3:sum_pow2"),
        Rung3Challenge("Divisibility Induction", "Exponential Congruence 7^n - 1 mod 6", "induction_pow_mod", {"base": 7, "const_offset": -1, "modulus": 6}, source="rung3:pow7_mod6"),
        Rung3Challenge("Discrete Bounds", "Exponential Dominates Linear", "induction_ineq", {"base": 2, "poly_rhs": "n + 1", "min_n": 0}, source="rung3:exp_lin"),
        Rung3Challenge("Discrete Bounds", "Exponential Dominates Quadratic (n >= 4)", "induction_ineq", {"base": 2, "poly_rhs": "n**2", "min_n": 4}, source="rung3:exp_sq"),
        Rung3Challenge("Diophantine", "Impossible Quadratic Sum mod 4", "diophantine_mod", {"lhs_expr": "4*x**2 + 4*y**2", "rhs_int": 3, "vars": ["x", "y"]}, source="rung3:dioph_mod4"),
        Rung3Challenge("Trap Conjecture", "Euler Prime Polynomial False Conjecture", "congruence", {"expr": "n**2 + n + 41", "modulus": 41, "not_equal": True, "forbidden_rem": 0}, source="rung3:trap_euler41"),
        Rung3Challenge("Trap Conjecture", "False Base-5 Divisibility Conjecture", "induction_pow_mod", {"base": 5, "const_offset": -1, "modulus": 6}, source="rung3:trap_pow5"),
    )


def forge_rung3_conjecture(rng: random.Random, tier: int = 1) -> Rung3Challenge:
    """Procedurally generate novel true Rung 3 theorems and subtle traps scaled by tier (1..5)."""
    tier = max(1, min(5, int(tier)))
    kind = rng.choice(["congruence", "induction_sum", "induction_pow_mod", "induction_ineq", "diophantine_mod"])

    if kind == "congruence":
        if rng.random() < 0.72:
            c = rng.randint(1, 5)
            if tier >= 3:
                return Rung3Challenge("Modular Identity", f"Tier-{tier} Shifted Cubic Congruence mod 6", "congruence", {"expr": f"n**3 - n + {6 * c}", "modulus": 6}, source="rung3:forge_cong6")
            return Rung3Challenge("Modular Identity", "Shifted Product Congruence mod 3", "congruence", {"expr": f"n*(n + 1)*(n + 2) + {3 * c}", "modulus": 3}, source="rung3:forge_cong3")
        if tier >= 3:
            # Subtle trap: n^2 + n + 17 is not divisible by 17 for small n, fails at n=16/17!
            p = rng.choice([7, 11, 13, 17])
            return Rung3Challenge("Modular Trap", f"Delayed Prime Collapse mod {p}", "congruence", {"expr": f"n**2 + n + {p}", "modulus": p, "not_equal": True, "forbidden_rem": 0}, source="rung3:forge_cong_trap")
        return Rung3Challenge("Modular Trap", "Overclaimed Parity Mod 4", "congruence", {"expr": "n*(n + 1)", "modulus": 4}, source="rung3:forge_cong_trap")

    if kind == "induction_sum":
        if tier >= 3:
            a = rng.randint(1, 3)
            b = rng.randint(0, 3)
            c = rng.randint(1, 4)
            if rng.random() < 0.78:
                return Rung3Challenge(
                    "Quadratic Series",
                    f"Tier-{tier} Weighted Square Series ({a}*i^2 + {b}*i + {c})",
                    "induction_sum",
                    {"term_expr": f"{a}*i**2 + {b}*i + {c}", "lhs_factor": 6, "closed_rhs": f"(n + 1)*({a}*n*(2*n + 1) + {3 * b}*n + {6 * c})"},
                    source="rung3:forge_quad_sum",
                )
            return Rung3Challenge(
                "Series Trap",
                f"Tier-{tier} Perturbed Square Series Trap",
                "induction_sum",
                {"term_expr": f"{a}*i**2 + {b}*i + {c}", "lhs_factor": 6, "closed_rhs": f"(n + 1)*({a}*n*(2*n + 1) + {3 * b + 1}*n + {6 * c})"},
                source="rung3:forge_sum_trap",
            )
        a = rng.randint(1, 4 + tier)
        b = rng.randint(1, 4 + tier)
        if rng.random() < 0.75:
            return Rung3Challenge("Arithmetic Series", f"Linear Series Sum ({a}*i + {b})", "induction_sum", {"term_expr": f"{a}*i + {b}", "lhs_factor": 2, "closed_rhs": f"(n + 1)*({a}*n + {2 * b})"}, source="rung3:forge_sum")
        return Rung3Challenge("Series Trap", "Mis-scaled Linear Series Sum", "induction_sum", {"term_expr": f"{a}*i + {b}", "lhs_factor": 2, "closed_rhs": f"(n + 1)*({a}*n + {2 * b + 1})"}, source="rung3:forge_sum_trap")

    if kind == "induction_pow_mod":
        m = rng.choice([4, 5, 6, 7, 8] if tier >= 3 else [3, 4, 5, 6, 7])
        k = rng.randint(1, 2 + tier // 2)
        b = k * m + 1
        off = -1 if rng.random() < 0.75 else -2
        return Rung3Challenge("Pow Modularity", f"Tier-{tier} Base {b}^n Divisibility Mod {m}", "induction_pow_mod", {"base": b, "const_offset": off, "modulus": m}, source="rung3:forge_pow")

    if kind == "induction_ineq":
        if tier >= 3:
            b = rng.choice([2, 3])
            mn = 4 if b == 2 else 2
            coeff = rng.randint(1, 2) if b == 3 else 1
            return Rung3Challenge("Discrete Growth", f"Tier-{tier} Quadratic Growth {b}^n >= {coeff}*n^2", "induction_ineq", {"base": b, "poly_rhs": f"{coeff}*n**2" if coeff > 1 else "n**2", "min_n": mn}, source="rung3:forge_ineq_quad")
        b = rng.choice([2, 3])
        c = rng.randint(1, b)
        shift = 0 if (c == 1 or b == 3) else 2
        return Rung3Challenge("Discrete Bounds", f"Discrete Growth {b}^n >= {c}*n + 1", "induction_ineq", {"base": b, "poly_rhs": f"{c}*n + 1", "min_n": shift}, source="rung3:forge_ineq")

    m_coeff = rng.choice([3, 4, 5] if tier >= 3 else [2, 3, 4, 5])
    rhs = rng.choice([1, 2, 3, m_coeff])
    if tier >= 4:
        return Rung3Challenge("Diophantine Sieve", f"Tier-{tier} 3-Var Congruence {m_coeff}*(x^2+y^2+z^2) != {rhs}", "diophantine_mod", {"lhs_expr": f"{m_coeff}*x**2 + {m_coeff}*y**2 + {m_coeff}*z**2", "rhs_int": rhs, "vars": ["x", "y", "z"]}, source="rung3:forge_dioph3")
    return Rung3Challenge("Diophantine Sieve", f"Quadratic Congruence Form {m_coeff}*(x^2+y^2) != {rhs}", "diophantine_mod", {"lhs_expr": f"{m_coeff}*x**2 + {m_coeff}*y**2", "rhs_int": rhs, "vars": ["x", "y"]}, source="rung3:forge_dioph")


def run_rung3_session(
    store: ExperienceStore,
    *,
    count: int = 8,
    include_curated: bool = True,
    auto_finetune: bool = False,
    epochs: int = 6,
    checkpoints_dir: str | Path = "checkpoints",
    export_jsonl: bool = True,
    export_dir: str | Path = "data/finetune",
    seed: int | None = None,
    tier: int = 1,
) -> dict[str, Any]:
    """Run one Rung 3 NT + Induction + Lean 4 verification session scaled by tier (1..5)."""
    rng = random.Random(seed if seed is not None else int(time.time() * 1000) % 1000000)
    brain = load_active_brain(store, checkpoints_dir)
    inv = Rung3Investigator(store=store, brain=brain)

    challenges: list[Rung3Challenge] = []
    if include_curated:
        existing_sigs = {r["canonical_sig"] for r in store.list_theorem_runs(limit=500)}
        for ch in curated_rung3_bank():
            sig = f"R3::{ch.kind}::{ch.statement}"
            if sig not in existing_sigs:
                challenges.append(ch)
            if len(challenges) >= count:
                break

    while len(challenges) < count:
        challenges.append(forge_rung3_conjecture(rng, tier=tier))

    items: list[dict[str, Any]] = []
    proved_cnt = 0
    refuted_cnt = 0
    unproved_cnt = 0
    lean4_cnt = 0

    for ch in challenges[:count]:
        rep = inv.investigate(ch, record_memory=True)
        if rep.status == "PROVED":
            proved_cnt += 1
        elif rep.status == "REFUTED":
            refuted_cnt += 1
        else:
            unproved_cnt += 1
        if rep.lean4_verified:
            lean4_cnt += 1
        items.append(
            {
                "title": ch.title,
                "topic": ch.topic,
                "statement": ch.statement,
                "status": rep.status,
                "lean4_verified": rep.lean4_verified,
                "certificate": rep.proof_certificate,
                "counterexamples": [{"assignment": c.assignment, "detail": c.observed_desc, "barrier": c.barrier_tag} for c in rep.counterexamples],
            }
        )

    export_info = store.export_theorem_jsonl(out_dir=export_dir) if export_jsonl else None
    sleep_info = None
    if auto_finetune:
        srep = run_sleep_cycle(store, checkpoint_dir=checkpoints_dir, epochs=epochs, min_samples=8)
        sleep_info = {"trained": srep.trained, "promoted": srep.promoted, "reason": srep.reason}

    return {
        "count": len(items),
        "proved_count": proved_cnt,
        "refuted_count": refuted_cnt,
        "unproved_count": unproved_cnt,
        "lean4_verified_count": lean4_cnt,
        "items": items,
        "export": export_info,
        "sleep": sleep_info,
    }
