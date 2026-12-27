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

