"""Unified Challenger Bot Agent answering Algebra, Word Competition, and Lean 4 Arena challenges."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import sympy as sp

from bot.brain_paths import get_ckpt_path
from bot.lean_solver import solve_lean4_challenge
from bot.neural_net import StarterPolicyValueNet
from bot.verifier_gate import parse_math, verify_candidates_strict

CKPT_PATH = get_ckpt_path()


def _load_starter_net() -> StarterPolicyValueNet:
    import torch

    net = StarterPolicyValueNet()
    ckpt_path = get_ckpt_path()
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = ckpt.get("state_dict") if isinstance(ckpt, dict) else None
        if sd:
            net.load_state_dict(sd)
    return net


class ChallengerBotAgent:
    """Reference autonomous bot connecting trained StarterPolicyValueNet + Gate-2 verifier + Lean 4."""

    def __init__(self) -> None:
        self.net = _load_starter_net()

    def solve_algebra(self, equations: list[str]) -> dict[str, Any]:
        t0 = time.perf_counter()
        ranked, val, abs_p = self.net.rank_strategies(equations)
        top_strategy = ranked[0][0]
        if top_strategy == "reject_impossible" and abs_p > 0.7:
            # Verify via quick sign check before trusting neural rejection
            pass

        sym_eqs: list[sp.Eq] = []
        free_syms: set[sp.Symbol] = set()
        for eq in equations:
            lhs_s, rhs_s = eq.split("=", 1)
            lhs_e, rhs_e = parse_math(lhs_s), parse_math(rhs_s)
            sym_eqs.append(sp.Eq(lhs_e, rhs_e))
            free_syms.update(lhs_e.free_symbols | rhs_e.free_symbols)

        vars_sorted = sorted(free_syms, key=lambda s: s.name)
        raw_cands: list[dict[str, str]] = []
        try:
            sols = sp.solve(sym_eqs, vars_sorted, dict=True)
            if isinstance(sols, list):
                for d in sols:
                    raw_cands.append({k.name: str(sp.simplify(v)) for k, v in d.items()})
        except Exception:
            raw_cands = []

        # Radical fallback: iteratively isolate one sqrt & square (up to 3 steps for double-radical equations)
        if not raw_cands and len(sym_eqs) == 1 and len(vars_sorted) == 1 and "sqrt" in equations[0].lower():
            x = vars_sorted[0]
            cur_eq = sym_eqs[0]
            for _ in range(3):
                expr = sp.expand(cur_eq.lhs - cur_eq.rhs)
                rads = [n for n in sp.preorder_traversal(expr) if isinstance(n, sp.Pow) and n.exp == sp.Rational(1, 2)]
                if not rads:
                    for sol_val in sp.solve(cur_eq, x):
                        raw_cands.append({x.name: str(sp.simplify(sol_val))})
                    break
                r0 = rads[0]
                coeff_r = sp.simplify(expr.coeff(r0))
                rest = sp.simplify(expr - coeff_r * r0)
                cur_eq = sp.Eq(sp.expand((coeff_r * r0) ** 2), sp.expand((-rest) ** 2))
            if not raw_cands:
                try:
                    for sol_val in sp.solve(cur_eq, x):
                        raw_cands.append({x.name: str(sp.simplify(sol_val))})
                except Exception:
                    pass

        audit = verify_candidates_strict(equations, raw_cands)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "verdict": audit["verdict"],
            "solutions": audit["verified"],
            "notes": f"NN={top_strategy} (val={val:.2f}) | rejected={len(audit['rejected'])}",
            "elapsed_ms": elapsed_ms,
        }

    def solve_word(self, prompt: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        low = prompt.lower()
        ans = ""

        # 1. Consecutive even/odd integers: "sum of three consecutive even integers is 48"
        m_even = re.search(r"sum of three consecutive (even|odd) integers is (\d+).*?(smallest|largest)", low)
        if m_even:
            mid = int(m_even.group(2)) // 3
            ans = str(mid - 2 if m_even.group(3) == "smallest" else mid + 2)
        else:
            # 2. Modular power: "remainder when a^n is divided by p"
            m_mod = re.search(r"(\d+)\s*\^\s*(\d+)\s*is divided by\s*(\d+)", low)
            if m_mod:
                a, b, p = int(m_mod.group(1)), int(m_mod.group(2)), int(m_mod.group(3))
                ans = str(pow(a, b, p))
            else:
                # 3. Ratios: "ratio 3 to 5 and their sum is 64 ... larger/smaller"
                m_rat = re.search(r"ratio\s+(\d+)\s+to\s+(\d+).*?sum is\s+(\d+).*?(larger|smaller)", low)
                if m_rat:
                    ra, rb, total = int(m_rat.group(1)), int(m_rat.group(2)), int(m_rat.group(3))
                    unit = total // (ra + rb)
                    ans = str(max(ra, rb) * unit if m_rat.group(4) == "larger" else min(ra, rb) * unit)

        return {
            "final_answer": ans,
            "notes": "Challenger starter word solver",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def solve_challenge(self, ch: dict[str, Any]) -> dict[str, Any]:
        div = ch["division"]
        payload = ch.get("payload") or {}
        if div == "algebra_answers":
            return self.solve_algebra(list(payload.get("equations") or []))
        if div == "word_competition":
            return self.solve_word(str(payload.get("prompt") or ch.get("prompt") or ""))
        if div == "lean4_proof":
            return solve_lean4_challenge(str(payload.get("lean_target") or ""))
        raise ValueError(f"Unsupported division: {div}")
