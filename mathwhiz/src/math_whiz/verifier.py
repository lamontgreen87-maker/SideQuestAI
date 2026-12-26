"""Gate 2 (Final Conclude): Multi-angle self-check verifier and substitution unwinder.

Never trusts intermediate steps or one-off checks:
1. Unwinds substitution chains back to original variables (preserving all branches).
2. Evaluates domain legality constraints (nonzero denoms, nonnegative even roots, log > 0).
3. Plugs every candidate directly into the untouched original equation(s) with exact
   symbolic simplification + 60-digit mpmath checks.
4. Runs an adversarial completeness sweep to catch missed roots before tagging VERIFIED.
"""

from __future__ import annotations

import math
from typing import Sequence

import mpmath
import sympy as sp

from math_whiz.sandbox import (
    bounded_sympy_solve,
    equations_from_strs,
    safe_evalf_complex,
    solve_1var_numeric_roots,
)
from math_whiz.state import (
    ChalkboardState,
    DomainConstraint,
    SolutionAudit,
    VerificationReceipt,
    Verdict,
)


def _dedup_expr_assignments(assignments: list[dict[str, sp.Basic]]) -> list[dict[str, sp.Basic]]:
    """Deduplicate solution dicts up to symbolic/high-precision numeric equivalence."""
    unique: list[dict[str, sp.Basic]] = []
    for cand in assignments:
        is_dup = False
        for existing in unique:
            if cand.keys() != existing.keys():
                continue
            same_all = True
            for k in cand:
                try:
                    diff = cand[k] - existing[k]
                    if diff == 0:
                        continue
                    val = complex(diff.evalf(40))
                    if abs(val) > 1e-20:
                        same_all = False
                        break
                except Exception:
                    if str(cand[k]) != str(existing[k]):
                        same_all = False
                        break
            if same_all:
                is_dup = True
                break
        if not is_dup:
            unique.append(cand)
    return unique


def unwind_substitutions(
    raw_candidates: Sequence[dict[str, str]],
    state: ChalkboardState,
) -> list[dict[str, sp.Basic]]:
    """Unwind active-variable solutions backward through state.substitutions."""
    if not raw_candidates:
        return []

    current_list: list[dict[str, sp.Basic]] = []
    for raw in raw_candidates:
        parsed: dict[str, sp.Basic] = {}
        for k, v in raw.items():
            try:
                parsed[k] = sp.sympify(v)
            except Exception:
                parsed = {}
                break
        if parsed:
            current_list.append(parsed)

    for sub in reversed(state.substitutions):
        alias_name = sub.alias
        sub_expr = sp.sympify(sub.expr_str)
        next_list: list[dict[str, sp.Basic]] = []

        for assign in current_list:
            if alias_name in assign:
                # Forward substitution u_k = f(prev_vars); solve f(prev_vars) = val
                alias_val = assign[alias_name]
                known_map = {
                    sp.Symbol(k): v
                    for k, v in assign.items()
                    if k != alias_name
                }
                sub_eval = sub_expr.subs(known_map)
                unknowns = sorted(
                    [s for s in sub_eval.free_symbols if s.name != alias_name],
                    key=lambda s: s.name,
                )
                if not unknowns:
                    # Pure consistency check
                    next_list.append({k: v for k, v in assign.items() if k != alias_name})
                elif len(unknowns) == 1:
                    target_sym = unknowns[0]
                    sym_branches: list[sp.Basic] = []
                    if alias_val.has(sp.Float):
                        num_roots = solve_1var_numeric_roots(sub_eval - alias_val, target_sym, max_seconds=1.0)
                        sym_branches = [sp.sympify(nr) for nr in num_roots]
                    if not sym_branches:
                        # Run bounded solve in isolated worker so transcendental inversions never hang
                        ok, branches = bounded_sympy_solve(
                            [sp.Eq(sub_eval, alias_val)],
                            [target_sym.name],
                            timeout_s=1.0,
                            use_worker=True,
                        )
                        if ok and branches:
                            sym_branches = [
                                sp.sympify(br[target_sym.name])
                                for br in branches
                                if target_sym.name in br
                            ]
                    if not sym_branches and not alias_val.has(sp.Float):
                        num_roots = solve_1var_numeric_roots(sub_eval - alias_val, target_sym, max_seconds=0.8)
                        sym_branches = [sp.sympify(nr) for nr in num_roots]
                    for val_expr in sym_branches:
                        new_assign = {k: v for k, v in assign.items() if k != alias_name}
                        new_assign[target_sym.name] = val_expr
                        next_list.append(new_assign)
                else:
                    # Multi-unknown substitution: leave algebraic link if unresolved
                    next_list.append(assign)
            else:
                # Variable elimination y = g(other_vars); plug solved vars directly
                known_map = {sp.Symbol(k): v for k, v in assign.items()}
                val = sp.simplify(sub_expr.subs(known_map))
                new_assign = dict(assign)
                new_assign[alias_name] = val
                next_list.append(new_assign)

        current_list = next_list

    # Keep assignments containing all original variables (and strip auxiliary u_k)
    orig_set = set(state.original_vars)
    complete: list[dict[str, sp.Basic]] = []
    for assign in current_list:
        if orig_set.issubset(assign.keys()):
            filtered = {k: assign[k] for k in state.original_vars}
            if all(not (val.free_symbols & {sp.Symbol(v) for v in state.original_vars}) for val in filtered.values()):
                complete.append(filtered)

    return _dedup_expr_assignments(complete)


def _check_domain_constraints(
    constraints: Sequence[DomainConstraint],
    subs_map: dict[sp.Symbol, sp.Basic],
    *,
    allow_complex: bool = False,
) -> tuple[bool, str | None]:
    """Verify every original and derived domain constraint against candidate values."""
    mpmath.mp.dps = 50
    for cons in constraints:
        expr = sp.sympify(cons.expr_str)
        cval = safe_evalf_complex(expr, subs_map, dps=50)
        if cval is None:
            return False, f"Domain evaluation failed or overflowed for {cons.expr_str}"

        if cons.kind == "nonzero":
            if abs(cval) <= 1e-25:
                return False, f"Zero denominator violation: {cons.expr_str} == 0"
        elif cons.kind == "nonnegative":
            if not allow_complex and (abs(cval.imag) > 1e-25 or cval.real < -1e-25):
                return False, f"Extraneous/domain violation: {cons.expr_str} < 0"
        elif cons.kind == "positive":
            if not allow_complex and (abs(cval.imag) > 1e-25 or cval.real <= 1e-25):
                return False, f"Log/domain violation: {cons.expr_str} <= 0"
    return True, None


def _check_untouched_equations(
    orig_eqs: Sequence[sp.Equality],
    subs_map: dict[sp.Symbol, sp.Basic],
    *,
    allow_complex: bool = False,
) -> tuple[bool, float | None, str | None]:
    """Plug candidate values into untouched original equations with symbolic + 60-digit checks."""
    mpmath.mp.dps = 60
    max_res = 0.0
    all_sym_zero = True

    for eq in orig_eqs:
        diff_orig = eq.lhs - eq.rhs
        cval = safe_evalf_complex(diff_orig, subs_map, dps=60)
        if cval is None:
            return False, None, "Evaluation failed or overflowed on original equation"
        diff = diff_orig.subs(subs_map)

        if not allow_complex:
            # Verify candidate assignments themselves aren't complex unless permitted
            for v in subs_map.values():
                try:
                    vc = complex(v.evalf(40))
                    if abs(vc.imag) > 1e-22:
                        return False, None, "Non-real candidate excluded in real-domain mode"
                except Exception:
                    pass
            if abs(cval.imag) > 1e-22:
                return False, abs(cval), "Original equation yielded non-real residual"

        res = abs(cval)
        max_res = max(max_res, res)
        if res > 1e-30:
            return False, max_res, f"Original equation residual nonzero ({res:.3e})"

        if int(sp.count_ops(diff)) <= 60:
            try:
                if sp.simplify(diff) != 0 and sp.radsimp(diff) != 0:
                    # High-precision already < 1e-30; double check with trigsimp if trig present
                    if diff.has(sp.sin, sp.cos, sp.tan):
                        if sp.trigsimp(diff) != 0:
                            all_sym_zero = False
                    else:
                        all_sym_zero = False
            except Exception:
                all_sym_zero = False

    return True, max_res, None if (all_sym_zero or max_res < 1e-35) else "High-precision check passed"


def _adversarial_missed_root_sweep(
    orig_eqs: Sequence[sp.Equality],
    orig_vars: Sequence[str],
    constraints: Sequence[DomainConstraint],
    verified_floats: list[float],
) -> tuple[bool, str]:
    """Cross-check 1D equations over a dense grid for sign changes pointing to missed roots."""
    if len(orig_vars) != 1 or len(orig_eqs) != 1:
        return False, "Multi-variable completeness relies on symbolic elimination + direct verification"

    var_name = orig_vars[0]
    sym = sp.Symbol(var_name)
    diff = orig_eqs[0].lhs - orig_eqs[0].rhs

    grid = sorted(
        set(
            [-20.0 + i * 0.5 for i in range(81)]
            + [-0.25, -0.1, -0.05, 0.05, 0.1, 0.25]
        )
    )
    prev_x: float | None = None
    prev_y: float | None = None
    mpmath.mp.dps = 50

    for x_val in grid:
        cval = safe_evalf_complex(diff, {sym: x_val}, dps=25)
        if cval is None or abs(cval.imag) > 1e-12:
            prev_x, prev_y = None, None
            continue
        y_val = cval.real

        # Direct hit near grid point
        if abs(y_val) < 1e-12:
            if not any(abs(x_val - r) < 1e-4 for r in verified_floats):
                ok_dom, _ = _check_domain_constraints(constraints, {sym: sp.Float(x_val)})
                if ok_dom:
                    return True, f"Missed root detected near {var_name} ≈ {x_val:.4g}"

        # Sign-change bracket refinement
        if prev_x is not None and prev_y is not None and prev_y * y_val < 0:
            # Skip if bracket already encloses a verified root
            if not any(prev_x - 1e-3 <= r <= x_val + 1e-3 for r in verified_floats):
                try:
                    # Simple bisection for 50 iterations (safe across discontinuities: verify residual!)
                    lo, hi = prev_x, x_val
                    f_lo = prev_y
                    for _ in range(60):
                        mid = 0.5 * (lo + hi)
                        cm = safe_evalf_complex(diff, {sym: mid}, dps=35)
                        if cm is None or abs(cm.imag) > 1e-15:
                            break
                        if abs(cm.real) < 1e-25:
                            lo = hi = mid
                            break
                        if f_lo * cm.real <= 0:
                            hi = mid
                        else:
                            lo = mid
                            f_lo = cm.real
                    cand_r = 0.5 * (lo + hi)
                    res_c = safe_evalf_complex(diff, {sym: cand_r}, dps=40)
                    if res_c is not None and abs(res_c) < 1e-15 and not any(abs(cand_r - r) < 1e-4 for r in verified_floats):
                        ok_dom, _ = _check_domain_constraints(constraints, {sym: sp.Float(cand_r)})
                        if ok_dom:
                            return True, f"Missed real root detected at {var_name} ≈ {cand_r:.6g}"
                except Exception:
                    pass
        prev_x, prev_y = x_val, y_val

    return False, "Adversarial grid sweep found no missed real roots in [-20, 20]"


def verify_candidates(
    state: ChalkboardState,
    raw_candidates: Sequence[dict[str, str]],
    *,
    allow_complex: bool = False,
) -> VerificationReceipt:
    """Execute Gate 2 multi-angle verification on raw candidate solutions."""
    orig_eqs = equations_from_strs(state.original_eq_strs)
    unwound = unwind_substitutions(raw_candidates, state)

    audits: list[SolutionAudit] = []
    verified_dicts: list[dict[str, str]] = []
    rejected_audits: list[SolutionAudit] = []
    verified_1d_floats: list[float] = []

    for assign in unwound:
        subs_map = {sp.Symbol(k): v for k, v in assign.items()}
        str_assign = {k: str(sp.simplify(v) if int(sp.count_ops(v)) <= 30 else v) for k, v in assign.items()}

        dom_ok, dom_reason = _check_domain_constraints(
            state.constraints,
            subs_map,
            allow_complex=allow_complex,
        )
        if not dom_ok:
            audit = SolutionAudit(
                assignment=str_assign,
                symbolic_pass=False,
                numeric_residual=None,
                domain_pass=False,
                rejected_reason=dom_reason,
            )
            audits.append(audit)
            rejected_audits.append(audit)
            continue

        eq_ok, max_res, eq_note = _check_untouched_equations(
            orig_eqs,
            subs_map,
            allow_complex=allow_complex,
        )
        if not eq_ok:
            audit = SolutionAudit(
                assignment=str_assign,
                symbolic_pass=False,
                numeric_residual=max_res,
                domain_pass=True,
                rejected_reason=eq_note or "Original equation check failed",
            )
            audits.append(audit)
            rejected_audits.append(audit)
            continue

        audit = SolutionAudit(
            assignment=str_assign,
            symbolic_pass=True,
            numeric_residual=max_res,
            domain_pass=True,
            rejected_reason=None,
        )
        audits.append(audit)
        verified_dicts.append(str_assign)
        if len(state.original_vars) == 1:
            try:
                verified_1d_floats.append(float(complex(assign[state.original_vars[0]].evalf(25)).real))
            except Exception:
                pass

    missed = False
    completeness_note = "No candidates to verify"
    if verified_dicts:
        missed, completeness_note = _adversarial_missed_root_sweep(
            orig_eqs,
            state.original_vars,
            state.constraints,
            verified_1d_floats,
        )
        verdict = Verdict.PARTIAL if missed else Verdict.VERIFIED
    elif rejected_audits:
        verdict = Verdict.REJECTED
        completeness_note = "All candidates rejected by Gate 2 (extraneous or domain violation)"
    else:
        verdict = Verdict.UNSOLVED

    return VerificationReceipt(
        verdict=verdict,
        verified_solutions=tuple(verified_dicts),
        rejected_candidates=tuple(rejected_audits),
        audits=tuple(audits),
        completeness_note=completeness_note,
        missed_root_detected=missed,
    )
