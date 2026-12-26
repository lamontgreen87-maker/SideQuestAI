"""Deterministic Novelty Scoring (0-100) for evaluating competition-worthy discoveries."""

from __future__ import annotations

from typing import Any, Sequence

import sympy as sp

from math_whiz.memory import ExperienceStore
from math_whiz.sandbox import create_initial_state, equations_from_strs
from math_whiz.state import InvestigationReport
from math_whiz.tokenizer import extract_structural_signature

SYMBOLIC_STRATEGY_MOVES = frozenset(
    {
        "substitute_subtree",
        "isolate_and_square",
        "clear_denominators",
        "factor_split",
        "eliminate_variable",
        "log_or_exp_transform",
        "trig_rewrite",
    }
)


def count_exact_symbolic(solutions: Sequence[dict[str, str]]) -> int:
    """Count solutions expressed purely symbolically without floating-point decimals."""
    exact = 0
    for sol in solutions:
        ok = True
        for v in sol.values():
            try:
                if sp.sympify(v).has(sp.Float):
                    ok = False
                    break
            except Exception:
                ok = False
                break
        if ok:
            exact += 1
    return exact


def compute_novelty_score(
    store: ExperienceStore,
    report: InvestigationReport,
    *,
    source: str,
    sympy_stumper: bool,
) -> tuple[float, dict[str, Any]]:
    """Compute a 0-100 Novelty Score from stumper hardness, freshness, strategy, purity, and origin."""
    init_eqs = equations_from_strs(create_initial_state(report.equations).original_eq_strs)
    sig_vec = extract_structural_signature(init_eqs)
    matches = store.search_similar_patterns(sig_vec, top_k=3, min_similarity=0.0)
    max_sim = max((m.similarity for m in matches), default=0.0)

    # 1. SymPy stumper hardness (+30)
    stumper_pts = 30.0 if sympy_stumper else 0.0

    # 2. Structural freshness vs previously solved patterns (+0..25)
    freshness_pts = round(25.0 * max(0.0, 1.0 - max_sim), 1)

    # 3. Reasoning depth & non-trivial symbolic strategy (+0..20)
    sym_moves = {
        s.hypothesis.chosen.move.move_type
        for s in report.steps
        if s.experiment_ok
        and s.hypothesis.chosen is not None
        and s.hypothesis.chosen.move.move_type in SYMBOLIC_STRATEGY_MOVES
    }
    strategy_pts = min(20.0, round(len(sym_moves) * 6.0 + min(4, report.cycles_used) * 2.0, 1))

    # 4. Exact symbolic purity + trap rejection bonus (+0..15)
    sol_count = max(1, len(report.solutions))
    exact_cnt = count_exact_symbolic(report.solutions)
    purity_pts = 12.0 * (exact_cnt / sol_count)
    if report.verification.rejected_candidates:
        purity_pts += 3.0
    purity_pts = min(15.0, round(purity_pts, 1))

    # 5. Self-invented origin bonus (+0..10)
    if source.startswith("brainstorm"):
        origin_pts = 10.0
    elif source.startswith("physics"):
        origin_pts = 7.0
    elif source.startswith("remote") or source.startswith("custom"):
        origin_pts = 5.0
    else:
        origin_pts = 3.0

    total = round(min(100.0, stumper_pts + freshness_pts + strategy_pts + purity_pts + origin_pts), 1)
    breakdown = {
        "stumper_pts": stumper_pts,
        "freshness_pts": freshness_pts,
        "strategy_pts": strategy_pts,
        "purity_pts": purity_pts,
        "origin_pts": origin_pts,
        "max_prior_similarity": round(max_sim, 3),
        "symbolic_moves": sorted(sym_moves),
        "exact_symbolic_count": exact_cnt,
    }
    return total, breakdown
