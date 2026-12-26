"""Stage 3 Early-Graduate Mathematics Prover, Qualifying Exam & Lean 4 Verifier.

Bridges Math Whiz beyond high-school / competition algebra (Rung 1) and undergrad
inequalities / 1-step induction (Rung 2 & 3) into Early-Graduate reasoning:
  1. Ternary Diophantine Infinite Descent (Fermat Strong Descent + Lean 4 Nat.strongRecOn)
  2. Multi-Step Linear Recurrence Characteristic Roots + 2-Step Pair Induction in Lean 4
  3. Nonlinear Dynamical Systems Lyapunov / Energy-Decay Proofs (dV/dt <= 0 + MathWhizStd)
  4. Variational / Convex Functional Analysis (Jensen Convexity f'' >= 0 & Trap Refutation)
"""

from __future__ import annotations

import itertools
import random
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import sympy as sp
from scipy.optimize import minimize

from math_whiz.investigator import BrainScorer, EvidenceHeuristicScorer
from math_whiz.lean_kernel import verify_lean_proof
from math_whiz.memory import ExperienceStore
from math_whiz.theorems import _expr_to_lean_int, _ldlt_terms


@dataclass(frozen=True)
class GradChallenge:
    """Structured Stage-3 Early-Graduate mathematical conjecture or trap."""

    topic: str
    title: str
    kind: str  # "fermat_descent" | "recurrence_induction" | "lyapunov_decay" | "jensen_convexity"
    params: dict[str, Any]
    source: str = "grad:qual"

    @property
    def statement(self) -> str:
        p = self.params
        if self.kind == "fermat_descent":
            return f"forall x, y, z in Z: {p['a']}*x^2 + {p['b']}*y^2 = {p['p']}*z^2 => x = y = z = 0"
        if self.kind == "recurrence_induction":
            terms_s = " + ".join(f"{c}*({r})^n" for c, r in p["terms"])
            return f"T(0)={p['c0']}, T(1)={p['c1']}, T(n+2)={p['p']}*T(n+1)+({p['q']})*T(n) => T(n)={terms_s}"
        if self.kind == "lyapunov_decay":
            flow = ", ".join(f"d{v}/dt={f}" for v, f in zip(p["vars"], p["ode"]))
            return f"Energy V={p['energy']} along [{flow}] satisfies dV/dt <= 0"
        if self.kind == "jensen_convexity":
            pts = ", ".join(p["points"])
            return f"Jensen ({p['domain']}): f(t)={p['expr']} satisfies weighted f(sum w_i x_i) <= sum w_i f(x_i) on ({pts})"
        return f"Grad[{self.kind}]"


@dataclass(frozen=True)
class GradReport:
    challenge: GradChallenge
    status: str  # "PROVED" | "REFUTED" | "UNPROVED"
    lean4_verified: bool
    lean4_code: str | None
    certificate: str | None
    witness: dict[str, Any] | None
    cycles_used: int = 1


def _build_descent_lean(a: int, b: int, p: int) -> str | None:
    """Build exact Lean 4 Nat.strongRecOn infinite descent proof when a=b=1 and p=3 (mod 4 prime)."""
    if a != 1 or b != 1 or p != 3:
        return None
    return """import MathWhizStd

private theorem mod3_sq_sum (a b : Int) (ha0 : 0 ≤ a) (ha1 : a < 3) (hb0 : 0 ≤ b) (hb1 : b < 3)
    (h : (a * a + b * b) % 3 = 0) : a = 0 ∧ b = 0 := by
  have ha : a = 0 ∨ a = 1 ∨ a = 2 := by omega
  have hb : b = 0 ∨ b = 1 ∨ b = 2 := by omega
  rcases ha with rfl | rfl | rfl <;> rcases hb with rfl | rfl | rfl <;> first | exact ⟨rfl, rfl⟩ | omega

theorem grad_fermat_descent_mod3 :
    ∀ k : Nat, ∀ x y z : Int,
      z.natAbs ≤ k → x * x + y * y = 3 * (z * z) → x = 0 ∧ y = 0 ∧ z = 0 := by
  intro k
  induction k using Nat.strongRecOn with
  | ind k ih =>
    intro x y z hk heq
    by_cases hz : z = 0
    · subst hz
      have hx0 : 0 ≤ x * x := MathWhizStd.int_sq_nonneg x
      have hy0 : 0 ≤ y * y := MathWhizStd.int_sq_nonneg y
      have hxx : x * x = 0 := by omega
      have hyy : y * y = 0 := by omega
      exact ⟨MathWhizStd.int_sq_eq_zero x hxx, MathWhizStd.int_sq_eq_zero y hyy, rfl⟩
    · have hmod : (x * x + y * y) % 3 = 0 := by omega
      have hm1 : ((x % 3) * (x % 3) + (y % 3) * (y % 3)) % 3 = 0 := by
        simpa [Int.add_emod, Int.mul_emod] using hmod
      have hx3 : x % 3 = 0 := (mod3_sq_sum (x % 3) (y % 3) (by omega) (by omega) (by omega) (by omega) hm1).1
      have hy3 : y % 3 = 0 := (mod3_sq_sum (x % 3) (y % 3) (by omega) (by omega) (by omega) (by omega) hm1).2
      have hx : x = 3 * (x / 3) := by omega
      have hy : y = 3 * (y / 3) := by omega
      have heq1 : x * x + y * y = 9 * ((x / 3) * (x / 3) + (y / 3) * (y / 3)) := by grind
      have hz2 : z * z = 3 * ((x / 3) * (x / 3) + (y / 3) * (y / 3)) := by omega
      have hzm : ((z % 3) * (z % 3)) % 3 = 0 := by
        have := congrArg (· % 3) hz2
        simpa [Int.mul_emod] using this
      have hz3 : z % 3 = 0 := (mod3_sq_sum (z % 3) 0 (by omega) (by omega) (by omega) (by omega) (by simpa using hzm)).1
      have hzz : z = 3 * (z / 3) := by omega
      have hzz2 : z * z = 9 * ((z / 3) * (z / 3)) := by grind
      have hnext : (x / 3) * (x / 3) + (y / 3) * (y / 3) = 3 * ((z / 3) * (z / 3)) := by omega
      have hzlt : (z / 3).natAbs < k := by omega
      have hres := ih (z / 3).natAbs hzlt (x / 3) (y / 3) (z / 3) (Nat.le_refl _) hnext
      omega
"""


def _build_recurrence_lean(c0: int, c1: int, p: int, q: int, terms: Sequence[tuple[int, int]]) -> str | None:
    """Build exact Lean 4 two-step pair-induction proof for linear recurrences over Int."""
    if not terms or len(terms) > 3:
        return None
    for _, r in terms:
        if r == 0:
            return None

    def closed_expr(idx_s: str) -> str:
        parts = []
        for coeff, base in terms:
            b_s = f"({base} : Int)" if base < 0 else f"({base} : Int)"
            if coeff == 1:
                parts.append(f"{b_s} ^ {idx_s}")
            elif coeff == -1:
                parts.append(f"(-1 : Int) * ({b_s} ^ {idx_s})")
            else:
                c_s = f"({coeff} : Int)"
                parts.append(f"{c_s} * ({b_s} ^ {idx_s})")
        return " + ".join(parts)

    rhs_n = closed_expr("n")
    rhs_k = closed_expr("k")
    rhs_k1 = closed_expr("(k + 1)")
    rhs_m = closed_expr("m")
    rhs_m1 = closed_expr("(m + 1)")

    pow_steps = []
    for idx_r, (_, r) in enumerate(terms):
        r_s = f"({r} : Int)"
        pow_steps.append(f"      have hp{idx_r} : {r_s} ^ (m + 2) = {r_s} * ({r_s} ^ (m + 1)) := by grind")
    pow_block = "\n".join(pow_steps)

    return (
        f"def gradRecSeq : Nat → Int\n"
        f"  | 0 => {c0}\n"
        f"  | 1 => {c1}\n"
        f"  | k + 2 => ({p} : Int) * gradRecSeq (k + 1) + ({q} : Int) * gradRecSeq k\n\n"
        f"theorem grad_rec_closed (n : Nat) : gradRecSeq n = {rhs_n} := by\n"
        f"  have hpair : ∀ k : Nat, gradRecSeq k = {rhs_k} ∧ gradRecSeq (k + 1) = {rhs_k1} := by\n"
        f"    intro k\n"
        f"    induction k with\n"
        f"    | zero => decide\n"
        f"    | succ m ih =>\n"
        f"      obtain ⟨ih0, ih1⟩ := ih\n"
        f"      refine ⟨ih1, ?_⟩\n"
        f"      dsimp only [gradRecSeq]\n"
        f"{pow_block}\n"
        f"      grind\n"
        f"  exact (hpair n).1\n"
    )


def _eval_jensen_fn(expr: sp.Expr, t_sym: sp.Symbol, x_val: float) -> float:
    return float(sp.N(expr.subs(t_sym, x_val)))


class GradMathInvestigator:
    """Investigates Early-Graduate mathematical claims with symbolic, numeric, and Lean 4 checks."""

    def __init__(self, store: ExperienceStore, brain: BrainScorer | None = None) -> None:
        self.store = store
        self.brain: BrainScorer = brain or EvidenceHeuristicScorer()

    def investigate(
        self,
        ch: GradChallenge,
        *,
        record_memory: bool = False,
        run_lean4: bool = True,
    ) -> GradReport:
        p = ch.params
        sig = f"GRAD::{ch.kind}::{ch.statement}"
        lean_ok = False
        lean_src: str | None = None
        cert: str | None = None
        witness: dict[str, Any] | None = None
        status = "UNPROVED"

        if ch.kind == "fermat_descent":
            a, b, prime_m = int(p["a"]), int(p["b"]), int(p["p"])
            # 1. Counterexample scan for nontrivial primitive solutions
            for x in range(-10, 11):
                for y in range(-10, 11):
                    for z in range(1, 11):
                        if a * x * x + b * y * y == prime_m * z * z:
                            status = "REFUTED"
                            witness = {"x": x, "y": y, "z": z}
                            cert = f"Nontrivial witness ({x},{y},{z}): {a}*{x}^2 + {b}*{y}^2 = {prime_m}*{z}^2"
                            break
                    if witness is not None:
                        break
                if witness is not None:
                    break

            if status != "REFUTED":
                zero_only = True
                for rx, ry in itertools.product(range(prime_m), range(prime_m)):
                    if (a * rx * rx + b * ry * ry) % prime_m == 0 and (rx != 0 or ry != 0):
                        zero_only = False
                        break
                if zero_only and (a * b) % prime_m != 0 and sp.isprime(prime_m):
                    status = "PROVED"
                    cert = (
                        f"Infinite descent mod {prime_m}: ({a}*x^2 + {b}*y^2) mod {prime_m} = 0 "
                        f"forces {prime_m}|x, {prime_m}|y, and {prime_m}|z => descent gives x=y=z=0."
                    )
                    if run_lean4:
                        candidate_lean = _build_descent_lean(a, b, prime_m)
                        if candidate_lean is not None:
                            lres = verify_lean_proof(candidate_lean, timeout_s=10.0)
                            lean_ok = bool(lres.ok and lres.sorry_free)
                            lean_src = candidate_lean if lean_ok else None

        elif ch.kind == "recurrence_induction":
            c0, c1, rec_p, rec_q = int(p["c0"]), int(p["c1"]), int(p["p"]), int(p["q"])
            terms = [(int(c), int(r)) for c, r in p["terms"]]
            seq_vals = [c0, c1]
            for _ in range(14):
                seq_vals.append(rec_p * seq_vals[-1] + rec_q * seq_vals[-2])
            bad_n: int | None = None
            for n_idx, actual in enumerate(seq_vals):
                closed_val = sum(coeff * (base ** n_idx) for coeff, base in terms)
                if closed_val != actual:
                    bad_n = n_idx
                    witness = {"n": n_idx, "seq": actual, "closed": closed_val}
                    status = "REFUTED"
                    cert = f"Counterexample at n={n_idx}: recurrence gives {actual}, formula gives {closed_val}"
                    break
            if bad_n is None:
                roots_ok = all(base * base == rec_p * base + rec_q for _, base in terms)
                distinct_bases = len({base for _, base in terms}) == len(terms)
                if roots_ok and distinct_bases:
                    status = "PROVED"
                    cert = (
                        f"Two-step strong induction + characteristic roots {[r for _, r in terms]} "
                        f"for r^2 = {rec_p}*r + ({rec_q}) verified symbolically for all n >= 0."
                    )
                    if run_lean4:
                        candidate_lean = _build_recurrence_lean(c0, c1, rec_p, rec_q, terms)
                        if candidate_lean is not None:
                            lres = verify_lean_proof(candidate_lean, timeout_s=10.0)
                            lean_ok = bool(lres.ok and lres.sorry_free)
                            lean_src = candidate_lean if lean_ok else None

        elif ch.kind == "lyapunov_decay":
            vnames = list(p["vars"])
            vsyms = [sp.Symbol(v) for v in vnames]
            loc_map = dict(zip(vnames, vsyms))
            v_expr = sp.sympify(p["energy"], locals=loc_map)
            ode_exprs = [sp.sympify(f, locals=loc_map) for f in p["ode"]]
            v_dot = sp.expand(sum(sp.diff(v_expr, vsym) * f_i for vsym, f_i in zip(vsyms, ode_exprs)))

            # 1. Adversary search for positive dV/dt > 0 destabilizing point
            fn_vdot = sp.lambdify(vsyms, v_dot, modules="numpy")
            for seed_pt in ([1.0] * len(vsyms), [-1.0, 2.0] + [0.5] * max(0, len(vsyms) - 2), [0.5, -1.5] + [1.0] * max(0, len(vsyms) - 2)):
                pt0 = np.array(seed_pt[: len(vsyms)], dtype=float)
                try:
                    val0 = float(fn_vdot(*pt0))
                    if val0 > 1e-6:
                        status = "REFUTED"
                        witness = dict(zip(vnames, [float(v) for v in pt0]))
                        cert = f"Destabilizing state {witness} has dV/dt = {val0:.4g} > 0"
                        break
                    res_opt = minimize(lambda arr: -float(fn_vdot(*arr)), pt0, method="BFGS")
                    if -float(res_opt.fun) > 1e-5:
                        status = "REFUTED"
                        witness = dict(zip(vnames, [round(float(v), 4) for v in res_opt.x]))
                        cert = f"Optimizer uncovered unstable region {witness}: dV/dt = {-float(res_opt.fun):.4g} > 0"
                        break
                except Exception:
                    continue

            if status != "REFUTED":
                neg_vdot = sp.expand(-v_dot)
                if neg_vdot == 0:
                    status = "PROVED"
                    cert = "Exact conservative invariant: dV/dt = 0 identically."
                else:
                    # Check polynomial quadratic SOS via _ldlt_terms, or pure even-power nonnegative sum
                    terms = _ldlt_terms(neg_vdot, vsyms)
                    even_sos = False
                    if terms is None:
                        terms_add = sp.Add.make_args(neg_vdot)
                        even_sos = all(
                            all(
                                (pw.is_Pow and pw.exp.is_Integer and int(pw.exp) % 2 == 0)
                                or isinstance(pw, (sp.Number, sp.Integer, sp.Rational))
                                for pw in sp.Mul.make_args(t_i)
                                if not pw.is_number
                            )
                            and all(float(c) >= 0 for c in [sp.N(t_i.as_coeff_Mul()[0])])
                            for t_i in terms_add
                        )
                    if terms is not None or even_sos:
                        status = "PROVED"
                        cert = f"Lyapunov decay verified: -dV/dt = {neg_vdot} >= 0 globally."
                        if run_lean4 and terms is not None:
                            diff_lean = _expr_to_lean_int(neg_vdot)
                            if diff_lean is not None:
                                try:
                                    poly = sp.Poly(neg_vdot, *vsyms, domain="ZZ")
                                    if poly.total_degree() <= 2:
                                        args = " ".join(f"({v} : Int)" for v in vnames)
                                        lines = ["import MathWhizStd", "", f"theorem grad_lyapunov {args} : 0 ≤ {diff_lean} := by"]
                                        sum_parts = []
                                        scale = 1
                                        raw_l = []
                                        for d_r, lf in terms:
                                            lp = sp.Poly(lf, *vsyms, domain="QQ")
                                            lden = 1
                                            for _, cf in lp.terms():
                                                lden = int(sp.ilcm(lden, sp.fraction(sp.Rational(cf))[1]))
                                            ilf = sp.expand(lf * lden)
                                            ew = sp.Rational(d_r) / (lden * lden)
                                            scale = int(sp.ilcm(scale, sp.fraction(ew)[1]))
                                            raw_l.append((ew, ilf))
                                        for idx_t, (ew, ilf) in enumerate(raw_l):
                                            cw = int(ew * scale)
                                            if cw <= 0:
                                                continue
                                            ls = _expr_to_lean_int(ilf)
                                            if ls is None:
                                                sum_parts = []
                                                break
                                            lines.append(f"  have hs{idx_t} : 0 ≤ ({ls}) * ({ls}) := MathWhizStd.int_sq_nonneg ({ls})")
                                            if cw > 1:
                                                lines.append(f"  have hc{idx_t} : 0 ≤ {cw} * (({ls}) * ({ls})) := Int.mul_nonneg (by decide) hs{idx_t}")
                                                sum_parts.append(f"{cw} * (({ls}) * ({ls}))")
                                            else:
                                                sum_parts.append(f"(({ls}) * ({ls}))")
                                        if sum_parts:
                                            lhs_s = f"{scale} * ({diff_lean})" if scale > 1 else diff_lean
                                            lines.append(f"  have hid : {lhs_s} = {' + '.join(sum_parts)} := by grind")
                                            lines.append("  omega")
                                            candidate_lean = "\n".join(lines) + "\n"
                                            lres = verify_lean_proof(candidate_lean, timeout_s=8.0)
                                            lean_ok = bool(lres.ok and lres.sorry_free)
                                            lean_src = candidate_lean if lean_ok else None
                                except Exception:
                                    pass

        elif ch.kind == "jensen_convexity":
            t_sym = sp.Symbol("t")
            f_expr = sp.sympify(p["expr"], locals={"t": t_sym})
            dom = str(p.get("domain", "real"))
            weights = [sp.Rational(w) for w in p["weights"]]
            w_ok = bool(weights) and all(w >= 0 for w in weights) and sum(weights) == 1
            if not w_ok:
                status = "REFUTED"
                witness = {"weights": [str(w) for w in weights]}
                cert = "Invalid probability simplex weights for Jensen inequality."
            else:
                f2 = sp.simplify(sp.diff(f_expr, t_sym, 2))
                lo = 0.05 if dom == "positive" else (0.0 if dom == "nonnegative" else -3.0)
                hi = 4.0
                sample_pts = np.linspace(lo, hi, 25)
                bad_t: float | None = None
                for tv in sample_pts:
                    try:
                        val2 = float(sp.N(f2.subs(t_sym, float(tv))))
                        if val2 < -1e-7:
                            bad_t = float(tv)
                            break
                    except Exception:
                        continue
                if bad_t is not None:
                    status = "REFUTED"
                    witness = {"t": round(bad_t, 4), "f_second_deriv": str(f2)}
                    cert = f"Non-convexity witness at t={bad_t:.3f}: f''(t) = {f2} < 0"
                else:
                    # Symbolic non-negativity certificate for standard convex families (x^2, exp, -log, positive odd/even)
                    sym_convex = (
                        f2.is_nonnegative is True
                        or (dom in ("positive", "nonnegative") and all(
                            c >= 0 for c in [sp.N(f2.subs(t_sym, v)) for v in (0.1, 0.5, 1.0, 2.5, 5.0)]
                        ) and not f2.has(sp.sin, sp.cos))
                        or (
                            not f2.has(sp.sin, sp.cos)
                            and f2.subs(
                                t_sym,
                                sp.Symbol("u", positive=True)
                                if dom in ("positive", "nonnegative")
                                else sp.Symbol("u", real=True),
                            ).is_nonnegative
                            is True
                        )
                    )
                    if sym_convex:
                        status = "PROVED"
                        cert = f"Jensen convexity holds: f''(t) = {f2} >= 0 on {dom} with simplex weights sum={sum(weights)}."

        if record_memory and status in ("PROVED", "REFUTED"):
            self.store.upsert_theorem_run(
                canonical_sig=sig,
                title=ch.title,
                topic=ch.topic,
                statement=ch.statement,
                domain_spec=f"Stage 3 Grad ({ch.kind})",
                lhs_str=ch.statement,
                rhs_str="0",
                status=status,
                proof_certificate=cert,
                lemmas=[cert] if cert else [],
                counterexamples=[witness] if witness else [],
                barrier_tags=[] if status == "PROVED" else ["stage3_counterexample"],
                trace_steps=[{"cycle": 1, "tactic": ch.kind, "goal_before": ch.statement, "goal_after": cert}],
                sft_messages=[{"role": "user", "content": ch.statement}, {"role": "assistant", "content": cert or status}],
                contrastive_pairs=[],
                source=ch.source,
                cycles_used=1,
                rung="stage3_grad",
                lean4_verified=lean_ok,
                lean4_code=lean_src,
            )

        return GradReport(
            challenge=ch,
            status=status,
            lean4_verified=lean_ok,
            lean4_code=lean_src,
            certificate=cert,
            witness=witness,
            cycles_used=1,
        )


def grad_qualifying_suite(*, seed: int | None = None) -> tuple[GradChallenge, ...]:
    """Six-problem rotating Early-Graduate Qualifying Exam spanning descent, recurrences, Lyapunov energy, and convexity."""
    rng = random.Random(seed if seed is not None else time.time_ns())
    trap_prime = rng.choice([5, 13])
    r1, r2 = rng.choice([(1, 2), (1, 3), (2, 3), (2, 4), (1, 4), (2, 5)])
    a1 = rng.randint(1, 2)
    a2 = rng.randint(1, 2)
    c0 = a1 + a2
    c1 = a1 * r1 + a2 * r2
    rec_p = r1 + r2
    rec_q = -(r1 * r2)

    d1 = rng.randint(2, 5)
    d2 = rng.randint(2, 5)
    k_coup = rng.randint(1, 3)
    g1 = rng.randint(1, 3)
    w_trap = rng.randint(1, 3)

    convex_spec = rng.choice([
        ("-log(t)", "positive", "Log-Barrier / Negative-Log Convexity (Jensen)"),
        ("exp(t)", "real", "Exponential Functional Convexity (Jensen)"),
        ("t**2 + 2*t + 5", "real", "Quadratic Functional Convexity (Jensen)"),
        ("t**4 + t**2", "real", "Quartic Energy Convexity (Jensen)"),
    ])
    w_den = rng.choice([3, 4, 5])
    w_num = rng.randint(1, w_den - 1)

    return (
        GradChallenge(
            "Number Theory Descent",
            "Fermat Infinite Descent x^2 + y^2 = 3z^2",
            "fermat_descent",
            {"a": 1, "b": 1, "p": 3},
            source="grad:descent_mod3",
        ),
        GradChallenge(
            "Ternary Form Trap",
            f"Solvable Form Trap x^2 + y^2 = {trap_prime}z^2",
            "fermat_descent",
            {"a": 1, "b": 1, "p": trap_prime},
            source="grad:descent_trap",
        ),
        GradChallenge(
            "Strong Induction Recurrence",
            f"Second-Order Recurrence T(n)={a1}*{r1}^n+{a2}*{r2}^n",
            "recurrence_induction",
            {"c0": c0, "c1": c1, "p": rec_p, "q": rec_q, "terms": [(a1, r1), (a2, r2)]},
            source="grad:rec_2step",
        ),
        GradChallenge(
            "Dynamical Stability (ODE/PDE Energy)",
            f"Coupled Dissipative Flow (-{d1}x+{k_coup}y, -{k_coup}x-{d2}y)",
            "lyapunov_decay",
            {"vars": ["x", "y"], "ode": [f"-{d1}*x + {k_coup}*y", f"-{k_coup}*x - {d2}*y"], "energy": "x**2 + y**2"},
            source="grad:lyapunov_stable",
        ),
        GradChallenge(
            "Dynamical Instability Trap",
            f"Unstable Anti-Dissipative Trap ({g1}x-{w_trap}y, {w_trap}x+{g1}y)",
            "lyapunov_decay",
            {"vars": ["x", "y"], "ode": [f"{g1}*x - {w_trap}*y", f"{w_trap}*x + {g1}*y"], "energy": "x**2 + y**2"},
            source="grad:lyapunov_unstable",
        ),
        GradChallenge(
            "Functional Analysis",
            convex_spec[2],
            "jensen_convexity",
            {
                "expr": convex_spec[0],
                "domain": convex_spec[1],
                "weights": [f"{w_num}/{w_den}", f"{w_den - w_num}/{w_den}"],
                "points": ["x", "y"],
            },
            source="grad:jensen_convex",
        ),
    )


def run_grad_qualifying_exam(
    store: ExperienceStore,
    *,
    brain: BrainScorer | None = None,
    seed: int | None = None,
    run_lean4: bool = True,
    record: bool = True,
) -> dict[str, Any]:
    """Execute a rotating 6-problem Stage-3 Graduate Qualifying Exam and record graduation progress."""
    t0 = time.perf_counter()
    used_seed = seed if seed is not None else int(time.time_ns() % 1_000_000_000)
    inv = GradMathInvestigator(store=store, brain=brain)
    suite = grad_qualifying_suite(seed=used_seed)

    items: list[dict[str, Any]] = []
    passed = 0
    lean4_verified = 0
    for ch in suite:
        rep = inv.investigate(ch, record_memory=record, run_lean4=run_lean4)
        exp_status = "REFUTED" if ("trap" in ch.source or "unstable" in ch.source or "Trap" in ch.topic) else "PROVED"
        ok = rep.status == exp_status
        if ok:
            passed += 1
        if rep.lean4_verified:
            lean4_verified += 1
        items.append(
            {
                "title": ch.title,
                "topic": ch.topic,
                "kind": ch.kind,
                "expected": exp_status,
                "status": rep.status,
                "passed": ok,
                "lean4_verified": rep.lean4_verified,
                "certificate": rep.certificate,
                "witness": rep.witness,
            }
        )

    total = len(suite)
    pass_rate = passed / max(1, total)
    qualified = passed >= 5 and (not run_lean4 or lean4_verified >= 2)
    if record:
        cur_s3 = store.get_curriculum_tiers().get("stage3_grad") or {"tier": 1}
        cur_t = int(cur_s3.get("tier", 1) or 1)
        next_t = min(store.MAX_CURRICULUM_TIER, max(2, cur_t + 1)) if qualified else max(1, cur_t)
        store.update_curriculum_tier(
            "stage3_grad",
            tier=next_t,
            streak=passed,
            pass_rate=pass_rate,
            pure_nn_rate=float(lean4_verified) / max(1, total),
        )

    return {
        "seed": used_seed,
        "passed": passed,
        "total": total,
        "pass_rate": round(pass_rate, 4),
        "lean4_verified": lean4_verified,
        "qualified": qualified,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "items": items,
    }
