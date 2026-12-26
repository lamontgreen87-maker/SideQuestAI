"""Gate-2 Honesty Audit: verify every candidate root against untouched original constraints."""

from __future__ import annotations

from typing import Any

import mpmath as mp
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
mp.mp.dps = 50


def parse_math(raw: str) -> sp.Expr:
    return parse_expr(raw.strip().replace("^", "**"), transformations=_TRANSFORMS)


def verify_candidates_strict(
    equations: list[str] | tuple[str, ...],
    candidates: list[dict[str, str]],
) -> dict[str, Any]:
    """Independently check every candidate root against untouched original equations & domain guards."""
    parsed_eqs: list[tuple[sp.Expr, sp.Expr]] = []
    for eq in equations:
        lhs_s, rhs_s = eq.split("=", 1)
        parsed_eqs.append((parse_math(lhs_s), parse_math(rhs_s)))

    verified: list[dict[str, str]] = []
    rejected: list[dict[str, Any]] = []

    for cand in candidates:
        subs_map = {sp.Symbol(k): parse_math(v) for k, v in cand.items()}
        ok = True
        reason = "verified"

        # 1. Exact real-domain & denominator/radical checks via high-precision complex evaluation
        for lhs, rhs in parsed_eqs:
            try:
                l_val = sp.simplify(lhs.subs(subs_map))
                r_val = sp.simplify(rhs.subs(subs_map))
                if not bool(l_val.is_real is not False and r_val.is_real is not False):
                    pass
                l_num = complex(sp.N(l_val, 50))
                r_num = complex(sp.N(r_val, 50))
                if abs(l_num.imag) > 1e-12 or abs(r_num.imag) > 1e-12:
                    ok = False
                    reason = "non-real / negative radical domain violation"
                    break
                if abs(l_num - r_num) > 1e-12:
                    ok = False
                    reason = f"residual mismatch ({l_num.real:.6g} != {r_num.real:.6g})"
                    break
            except Exception as exc:
                ok = False
                reason = f"evaluation guard failed: {exc}"
                break

        if ok:
            verified.append({k: str(cand[k]) for k in sorted(cand)})
        else:
            rejected.append({"candidate": cand, "reason": reason})

    if verified and not rejected:
        verdict = "VERIFIED"
    elif verified:
        verdict = "PARTIAL"
    else:
        verdict = "REJECTED"
    return {"verdict": verdict, "verified": verified, "rejected": rejected}
