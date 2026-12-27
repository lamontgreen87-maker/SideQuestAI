"""Unit tests for Lawrence's Numbered Graphing-Calculator Scratch Paper (`scratch_calculator.py`)."""
from __future__ import annotations

import math

import pytest

from scratch_calculator import evaluate_scratch_paper


def test_numbered_physics_chain_matches_schwarzschild_target():
    text = "\n".join([
        "# 10 solar mass black hole",
        "M = 10*M_sun",
        "r_s = 2*G*M/c^2",
    ])
    res = evaluate_scratch_paper(text, target_answer=29532.5, target_units="m")
    assert res["ok"] is True
    assert res["summary_tone"] == "match"
    assert "Line 3" in res["summary_line"]
    assert "Matches problem target" in res["summary_line"]
    assert res["last_numeric"] == pytest.approx(29532.5, rel=0.01)
    assert "M" in res["variables"] and "r_s" in res["variables"]
    assert [ln["line_num"] for ln in res["lines"]] == [1, 2, 3]
    assert res["lines"][0]["status"] == "note"
    assert res["lines"][2]["status"] == "match"


def test_unit_scaling_hint_factor_of_1000():
    # Student computes km instead of m (29.5325 instead of 29532.5)
    res = evaluate_scratch_paper("r_km = 29.5325", target_answer=29532.5, target_units="m")
    assert res["ok"] is True
    assert res["lines"][0]["status"] == "hint"
    assert "1/1000" in res["lines"][0]["note"] or "1000" in res["lines"][0]["note"]
    assert res["summary_tone"] == "warn"


def test_algebraic_identity_and_slip_detection():
    good = evaluate_scratch_paper("(a + b)^2 = a^2 + 2*a*b + b^2")
    assert good["lines"][0]["status"] == "ok"
    assert "Verified" in good["lines"][0]["note"]

    bad = evaluate_scratch_paper("(a + b)^2 = a^2 + b^2")
    assert bad["lines"][0]["status"] == "warn"
    assert bad["summary_tone"] == "warn"
    assert "2*a*b" in bad["lines"][0]["note"]


def test_arithmetic_slip_and_equation_solver():
    slip = evaluate_scratch_paper("3*4 + 5 = 20")
    assert slip["lines"][0]["status"] == "warn"
    assert "17" in slip["lines"][0]["note"]
    assert slip["summary_tone"] == "warn"

    solved = evaluate_scratch_paper("2*x + 4 = 10")
    assert solved["lines"][0]["status"] == "ok"
    assert solved["last_numeric"] == pytest.approx(3.0)
    assert "x = 3" in solved["lines"][0]["result_str"]


def test_live_graphing_curve_and_zeros():
    text = "y = x^2 - 4\nf(x) = sin(x)"
    res = evaluate_scratch_paper(text, x_min=-5.0, x_max=5.0)
    assert res["ok"] is True
    assert len(res["plots"]) == 2
    p0 = res["plots"][0]
    assert p0["line_num"] == 1
    assert len(p0["points"]) >= 60
    assert any(abs(z - (-2.0)) < 0.12 for z in p0["zeros"])
    assert any(abs(z - 2.0) < 0.12 for z in p0["zeros"])
    assert "2 graphs" in res["summary_line"]


def test_positive_domain_auto_shift_for_sqrt_and_log():
    res = evaluate_scratch_paper("y = sqrt(x)", x_min=-10.0, x_max=10.0)
    assert res["ok"] is True
    assert len(res["plots"]) == 1
    assert res["plots"][0]["x_min"] >= 0.0
    assert all(p[1] >= 0.0 and math.isfinite(p[1]) for p in res["plots"][0]["points"])


def test_live_co_calculation_chaining_ans_L_refs_and_leading_ops():
    text = "\n".join([
        "10 * M_sun",
        "2 * G * L1 / c^2",
        "/ 1000",
        "ans * 1000",
    ])
    res = evaluate_scratch_paper(text, target_answer=29532.5, target_units="m")
    assert res["ok"] is True
    assert res["lines"][0]["inline_result"].startswith("=")
    assert res["lines"][1]["numeric_value"] == pytest.approx(29533.4, rel=0.01)
    assert res["lines"][2]["numeric_value"] == pytest.approx(29.5334, rel=0.01)
    assert res["lines"][2]["status"] == "hint"
    assert res["lines"][3]["numeric_value"] == pytest.approx(29533.4, rel=0.01)
    assert res["lines"][3]["status"] == "match"
    assert "🎯" in res["lines"][3]["inline_result"]


def test_trailing_equals_autocomplete_and_natural_shorthand():
    text = "\n".join([
        "1) 5 + 5 =",
        "15% of 200 =",
        "sin(30*deg) =",
        "3x10^8",
    ])
    res = evaluate_scratch_paper(text)
    assert res["ok"] is True
    assert res["lines"][0]["autocomplete"] == "10"
    assert res["lines"][1]["autocomplete"] == "30"
    assert res["lines"][2]["autocomplete"] == "0.5"
    assert res["lines"][3]["numeric_value"] == pytest.approx(3e8)


def test_next_step_unit_fix_suggestion():
    res = evaluate_scratch_paper("29.5325", target_answer=29532.5, target_units="m")
    assert res["next_step"] is not None
    assert "L1 * 1000" in res["next_step"]["insert_template"]


def test_problem_variable_seeing_guides_step_by_step():
    eqs = [
        {"lhs": "F_net", "rhs": "m_mass * a_acc", "vars": {"F_net": "N", "m_mass": "kg", "a_acc": "m/s^2"}},
        {"lhs": "K_ke", "rhs": "(1/2) * m_mass * v_spd**2", "vars": {"K_ke": "J", "m_mass": "kg", "v_spd": "m/s"}},
    ]
    prompt = "For a 2.0 kg object accelerating from 5.0 m/s to 10.0 m/s, compute final kinetic energy K_ke in Joules."

    # Step 0: Empty scratch pad selects K_ke equation and prompts for m_mass
    r0 = evaluate_scratch_paper("", target_answer=100.0, target_units="J", problem_equations=eqs, problem_prompt=prompt)
    assert r0["problem_guide"]["lhs"] == "K_ke"
    assert r0["problem_guide"]["next_var"]["symbol"] == "m_mass"
    assert "m_mass" in r0["summary_line"]

    # Step 1: Bare `2.0` on Line 1 is SEEN as `m_mass`, advancing guide to `v_spd`!
    r1 = evaluate_scratch_paper("2.0", target_answer=100.0, target_units="J", problem_equations=eqs, problem_prompt=prompt)
    assert r1["lines"][0]["seen_as"] == "m_mass"
    assert "m_mass = 2" in r1["lines"][0]["inline_result"]
    assert r1["problem_guide"]["next_var"]["symbol"] == "v_spd"
    assert "Saw Line 1 as m_mass" in r1["summary_line"]
    assert "v_spd" in r1["summary_line"]

    # Step 2: Bare `10` on Line 2 is SEEN as `v_spd`, filling all variables and previewing K_ke = 100 J!
    r2 = evaluate_scratch_paper("2.0\n10", target_answer=100.0, target_units="J", problem_equations=eqs, problem_prompt=prompt)
    assert r2["lines"][1]["seen_as"] == "v_spd"
    assert r2["problem_guide"]["all_filled"] is True
    assert r2["problem_guide"]["computed_value"] == pytest.approx(100.0)
    assert "100" in r2["summary_line"]

    # Step 3: Student plugs in using short aliases `(1/2)*m*v^2` -> hits verified target 100 J!
    r3 = evaluate_scratch_paper("2.0\n10\n(1/2)*m*v^2", target_answer=100.0, target_units="J", problem_equations=eqs, problem_prompt=prompt)
    assert r3["lines"][2]["status"] == "match"
    assert r3["lines"][2]["numeric_value"] == pytest.approx(100.0)
    assert r3["summary_tone"] == "match"

    # Out-of-order named input `v = 10` binds v_spd and still asks for m_mass!
    r_ooo = evaluate_scratch_paper("v = 10", target_answer=100.0, target_units="J", problem_equations=eqs, problem_prompt=prompt)
    assert r_ooo["lines"][0]["seen_as"] == "v_spd"
    assert r_ooo["problem_guide"]["next_var"]["symbol"] == "m_mass"


