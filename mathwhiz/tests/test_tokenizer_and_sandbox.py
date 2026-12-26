"""Tests for canonical math AST tokenization, sandbox moves, and domain extraction."""

from __future__ import annotations

from pathlib import Path

import sympy as sp

from math_whiz.memory import ExperienceStore
from math_whiz.sandbox import (
    create_initial_state,
    equations_from_strs,
    execute_move,
    expr_complexity,
    probe_state,
)
from math_whiz.state import CandidateMove
from math_whiz.tokenizer import (
    VOCAB_SIZE,
    canonical_signature_text,
    encode_equations,
    extract_structural_signature,
)


def test_isomorphic_equations_have_identical_tokens_and_signatures() -> None:
    eqs_a = equations_from_strs(create_initial_state("a**2 + 3*a - 4 = 0").active_eq_strs)
    eqs_b = equations_from_strs(create_initial_state("z**2 + 3*z - 4 = 0").active_eq_strs)

    assert encode_equations(eqs_a) == encode_equations(eqs_b)
    assert canonical_signature_text(eqs_a) == canonical_signature_text(eqs_b)
    assert extract_structural_signature(eqs_a) == extract_structural_signature(eqs_b)
    assert all(0 <= tid < VOCAB_SIZE for tid in encode_equations(eqs_a))


def test_domain_constraint_extraction_and_substitution() -> None:
    state = create_initial_state("(x + 1/x)**2 - 5*(x + 1/x) + 6 = 0")
    assert any(c.kind == "nonzero" for c in state.constraints)

    probe = probe_state(state)
    assert probe.has_denominators
    assert any("1/x" in s for s in probe.repeated_subexprs)

    move = CandidateMove(
        move_type="substitute_subtree",
        target_desc="u = x + 1/x",
        params={"subexpr": "x + 1/x"},
    )
    out = execute_move(state, move)
    assert out.applied
    assert len(out.new_states) == 1
    ns = out.new_states[0]
    assert "u_0" in ns.active_vars
    assert "x" not in ns.active_vars
    assert expr_complexity(equations_from_strs(ns.active_eq_strs)) < expr_complexity(
        equations_from_strs(state.active_eq_strs)
    )


def test_reciprocal_power_substitution_folds_squares() -> None:
    state = create_initial_state("x**2 + 1/x**2 - 3*(x + 1/x) + 2 = 0")
    move = CandidateMove(
        move_type="substitute_subtree",
        target_desc="u = x + 1/x",
        params={"subexpr": "x + 1/x"},
    )
    out = execute_move(state, move)
    assert out.applied
    ns = out.new_states[0]
    assert "x" not in ns.active_vars
    assert ns.active_vars == ("u_0",)


def test_multi_variable_elimination_preserves_ledger() -> None:
    state = create_initial_state(["x + y = 7", "y + z = 9", "x*z - 2*y = 6"])
    assert len(state.active_vars) == 3
    move = CandidateMove(
        move_type="eliminate_variable",
        target_desc="eliminate x via eq[0]",
        params={"var_name": "x", "eq_index": 0},
    )
    out = execute_move(state, move)
    assert out.applied
    ns = out.new_states[0]
    assert len(ns.active_vars) == 2
    assert len(ns.substitutions) == 1
    assert ns.substitutions[0].alias == "x"


def test_indexed_variable_names_preserved_during_parsing() -> None:
    state = create_initial_state("R1 + R2 = 25; 1/R1 + 1/R2 = 1/6")
    assert state.original_vars == ("R1", "R2")
    sys_state = create_initial_state(["x0 + 3*x1 = 23", "-x1 + 3*x2 = 0"])
    assert sys_state.original_vars == ("x0", "x1", "x2")


def test_recursive_subpattern_extraction_and_folding() -> None:
    # 1. Fold x + 2/x inside denominator (x + 1 + 2/x) and radical sqrt(2*x + 5 + 4/x)
    s_recip = create_initial_state("(x + 2/x)/(x + 1 + 2/x) + sqrt(2*x + 5 + 4/x) - 65/11 = 0")
    out_recip = execute_move(
        s_recip,
        CandidateMove("substitute_subtree", "u = x + 2/x", {"subexpr": "x + 2/x"}),
    )
    assert out_recip.applied
    assert out_recip.new_states[0].active_vars == ("u_0",)

    # 2. Fold sqrt(x + 4) + 1/sqrt(x + 4) inside exp(2*sqrt(x + 4) + 2/sqrt(x + 4))
    s_exp = create_initial_state(
        "(sqrt(x + 4) + 1/sqrt(x + 4))**2 + exp(2*sqrt(x + 4) + 2/sqrt(x + 4)) - 60 = 0"
    )
    sub_exp = execute_move(
        s_exp,
        CandidateMove(
            "substitute_subtree",
            "u = sqrt(x + 4) + 1/sqrt(x + 4)",
            {"subexpr": "sqrt(x + 4) + 1/sqrt(x + 4)"},
        ),
    )
    assert sub_exp.applied
    assert sub_exp.new_states[0].active_vars == ("u_0",)


def test_wide_numeric_root_refine_and_outer_radical_squaring() -> None:
    s1 = create_initial_state("sqrt(10*x + sqrt(x + 15)) = sqrt(4*sqrt(2) + 170)")
    assert probe_state(s1).sign_changes >= 1
    sq_out = execute_move(s1, CandidateMove("isolate_and_square", "outer radical", {"eq_index": 0}))
    assert sq_out.applied
    assert sq_out.new_states[0].active_vars == ("x",)

    num1 = execute_move(s1, CandidateMove("numeric_root_refine", "root refine", {}))
    assert num1.applied
    assert {"x": "17"} in num1.candidate_solutions

    s2 = create_initial_state("sqrt(x + sqrt(x + 7)) + sqrt(x + 3) = sqrt(21) + sqrt(23)")
    assert probe_state(s2).sign_changes >= 1
    num2 = execute_move(s2, CandidateMove("numeric_root_refine", "root refine", {}))
    assert num2.applied
    assert {"x": "18"} in num2.candidate_solutions


def test_structural_signature_and_family_analogy_lookup(tmp_path: Path) -> None:
    eqs_recip = equations_from_strs(
        create_initial_state("(x + 2/x)/(x + 1 + 2/x) + sqrt(2*x + 5 + 4/x) - 65/11 = 0").active_eq_strs
    )
    sig_recip = extract_structural_signature(eqs_recip)
    assert len(sig_recip) == 16
    assert sig_recip[13] > 0.0  # Normalized repeated add pattern detected
    assert sig_recip[14] >= 0.80  # Reciprocal symmetry detected

    eqs_nested = equations_from_strs(
        create_initial_state("sqrt(10*x + sqrt(x + 15)) = sqrt(4*sqrt(2) + 170)").active_eq_strs
    )
    sig_nested = extract_structural_signature(eqs_nested)
    assert sig_nested[14] >= 0.55  # Nested radical depth detected

    store = ExperienceStore(tmp_path / "analogy.db")
    eqs_sys = equations_from_strs(create_initial_state(["a + b = 5", "b + c = 7"]).active_eq_strs)
    store.add_solved_pattern(
        canonical_sig=canonical_signature_text(eqs_sys),
        equations=("a + b = 5", "b + c = 7"),
        signature_vec=extract_structural_signature(eqs_sys),
        winning_move_type="eliminate_variable",
        winning_target_desc="eliminate a",
        complexity=8,
    )
    eqs_like = equations_from_strs(
        create_initial_state("(x + 1/x)/(x + 2 + 1/x) + sqrt(2*x + 7 + 2/x) - 5 = 0").active_eq_strs
    )
    store.add_solved_pattern(
        canonical_sig=canonical_signature_text(eqs_like),
        equations=("(x + 1/x)/(x + 2 + 1/x) + sqrt(2*x + 7 + 2/x) - 5 = 0",),
        signature_vec=extract_structural_signature(eqs_like),
        winning_move_type="substitute_subtree",
        winning_target_desc="u = x + 1/x",
        complexity=18,
    )
    matches = store.search_similar_patterns(sig_recip, top_k=2, min_similarity=0.2)
    assert matches
    assert matches[0].winning_move_type == "substitute_subtree"
