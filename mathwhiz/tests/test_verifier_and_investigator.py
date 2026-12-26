"""Tests for Gate 1 (no-guessing hypothesis loop), Gate 2 self-checking, and investigator."""

from __future__ import annotations

from pathlib import Path

from math_whiz.investigator import ScientificInvestigator
from math_whiz.memory import ExperienceStore
from math_whiz.sandbox import create_initial_state
from math_whiz.state import Verdict
from math_whiz.verifier import verify_candidates


def test_gate2_rejects_extraneous_radical_root(tmp_path: Path) -> None:
    # sqrt(x + 2) + 4 = 1 has NO real solution; naive squaring invents x = 7
    state = create_initial_state("sqrt(x + 2) + 4 = 1")
    receipt = verify_candidates(state, [{"x": "7"}])
    assert receipt.verdict == Verdict.REJECTED
    assert not receipt.verified_solutions
    assert len(receipt.rejected_candidates) == 1
    assert receipt.rejected_candidates[0].rejected_reason is not None


def test_gate2_catches_missed_root_as_partial() -> None:
    # (x - 2)*(x + 3) = 0; giving only x=2 must trigger PARTIAL completeness flag
    state = create_initial_state("x**2 + x - 6 = 0")
    receipt = verify_candidates(state, [{"x": "2"}])
    assert receipt.verdict == Verdict.PARTIAL
    assert receipt.missed_root_detected


def test_investigator_solves_nested_radical_and_filters_extraneous(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "test.db")
    inv = ScientificInvestigator(store=store)

    report = inv.investigate("sqrt(x + 3) + sqrt(2*x - 1) = 7")
    assert report.verdict == Verdict.VERIFIED
    assert len(report.solutions) == 1
    # Check actual root numerically (~6.09...) or exact
    sol_val = float(eval(report.solutions[0]["x"].replace("sqrt", "__import__('math').sqrt")))
    import math

    assert abs(math.sqrt(sol_val + 3) + math.sqrt(2 * sol_val - 1) - 7.0) < 1e-9
    # Verify Gate 1 compared multiple candidates
    assert any(step.compared_candidates >= 2 for step in report.steps)


def test_investigator_catches_impossible_radical_without_bluffing(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "test.db")
    inv = ScientificInvestigator(store=store)

    report = inv.investigate("sqrt(x + 2) + 4 = 1")
    assert report.verdict in (Verdict.REJECTED, Verdict.UNSOLVED)
    assert len(report.solutions) == 0


def test_investigator_solves_reciprocal_and_multivar_system(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "test.db")
    inv = ScientificInvestigator(store=store)

    rep_recip = inv.investigate("(x + 1/x)**2 - 5*(x + 1/x) + 6 = 0")
    assert rep_recip.verdict == Verdict.VERIFIED
    # Roots of x + 1/x = 2 (x=1) and x + 1/x = 3 ((3 +- sqrt(5))/2) -> 3 distinct real roots
    assert len(rep_recip.solutions) == 3

    rep_sys = inv.investigate(["a + b = 5", "b + c = 7", "c + d = 9", "a*d - b = 1"])
    assert rep_sys.verdict == Verdict.VERIFIED
    assert len(rep_sys.solutions) >= 1
    for sol in rep_sys.solutions:
        assert set(sol.keys()) == {"a", "b", "c", "d"}


def test_transcendental_reciprocal_unwind_does_not_hang(tmp_path: Path) -> None:
    import time

    store = ExperienceStore(tmp_path / "nohang.db")
    inv = ScientificInvestigator(store=store)
    t0 = time.monotonic()
    rep = inv.investigate(
        "x + log((x + 2/x)**2 + 2) - 2 + 2/x = 0",
        max_cycles=10,
        max_seconds=8.0,
        record_memory=False,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 9.0
    assert rep.verdict in (Verdict.UNSOLVED, Verdict.REJECTED, Verdict.VERIFIED)


def test_nested_exp_tower_does_not_hang(tmp_path: Path) -> None:
    import time

    store = ExperienceStore(tmp_path / "exp_nohang.db")
    inv = ScientificInvestigator(store=store)
    t0 = time.monotonic()
    rep = inv.investigate(
        "3*exp(2*exp(x)) + exp(2*exp(exp(x))) - 12 = 0",
        max_cycles=10,
        max_seconds=8.0,
        record_memory=False,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 6.0
    assert rep.verdict == Verdict.VERIFIED


def test_range_contradiction_prunes_impossible_stumpers_and_replays(tmp_path: Path) -> None:
    """Range/sign contradiction proves #13732-style impossible equations REJECTED and replays cleanly."""
    from math_whiz.league import packet_from_report, replay_and_verify_submission

    store = ExperienceStore(tmp_path / "imp.db")
    inv = ScientificInvestigator(store=store)

    impossible_eqs = (
        "sqrt(x + 2) + exp(sqrt(sqrt(x + 2) + 4)) = 0",
        "sin(x) + cos(y) + 3 = 0",
        "sqrt(-x**2 - 1) = 0",
    )
    for eq in impossible_eqs:
        rep = inv.investigate(eq, max_cycles=8, record_memory=True)
        assert rep.verdict == Verdict.REJECTED, f"Expected REJECTED for {eq}, got {rep.verdict}: {rep.summary}"
        assert len(rep.solutions) == 0
        pkt = packet_from_report(
            bot_id="ser5-neural",
            display_name="SER5",
            specialty="general",
            day_key="2026-12-07",
            report=rep,
        )
        replay = replay_and_verify_submission(pkt)
        assert replay.replay_ok is True
        assert replay.verified_verdict == Verdict.REJECTED

    # Solvable mixed radical+exp equation MUST NOT be falsely pruned
    solvable = inv.investigate("sqrt(x + 2) + exp(x) - 3 = 0", max_cycles=10, record_memory=False)
    assert solvable.verdict == Verdict.VERIFIED
    assert len(solvable.solutions) >= 1


def test_investigator_solves_recursive_subpatterns_and_nested_surds(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "patterns.db")
    inv = ScientificInvestigator(store=store)

    exact_cases = (
        ("sqrt(10*x + sqrt(x + 15)) = sqrt(4*sqrt(2) + 170)", "17"),
        ("sqrt(x + sqrt(x + 7)) + sqrt(x + 3) = sqrt(21) + sqrt(23)", "18"),
    )
    for eq, expected in exact_cases:
        rep = inv.investigate(eq, max_cycles=14, max_seconds=10.0, record_memory=False)
        assert rep.verdict == Verdict.VERIFIED, f"Failed {eq}: {rep.summary}"
        assert {"x": expected} in rep.solutions

    folded_cases = (
        "sqrt(exp(2*sqrt(2*x + 1)) + 4) + exp(2*sqrt(2*x + 1)) - 13 = 0",
        "(sqrt(x + 4) + 1/sqrt(x + 4))**2 + exp(2*sqrt(x + 4) + 2/sqrt(x + 4)) - 60 = 0",
        "(x + 2/x)/(x + 1 + 2/x) + sqrt(2*x + 5 + 4/x) - 65/11 = 0",
    )
    for eq in folded_cases:
        rep = inv.investigate(eq, max_cycles=16, max_seconds=12.0, record_memory=False)
        assert rep.verdict == Verdict.VERIFIED, f"Failed {eq}: {rep.summary}"
        assert len(rep.solutions) >= 1
