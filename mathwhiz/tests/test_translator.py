"""Tests for English-to-Formal Translator, round-trip checks, and competition upgrades."""

from __future__ import annotations

from pathlib import Path

from math_whiz.lean_kernel import get_lean_status
from math_whiz.memory import ExperienceStore
from math_whiz.translator import (
    DeterministicAutoformalizer,
    OpenAICompatAutoformalizer,
    TranslationPlan,
    get_active_autoformalizer,
    register_autoformalizer_backend,
    translate_and_solve,
    translate_english_to_formal,
)


def test_base_translator_routes_equations_systems_inequalities_and_congruences(tmp_path: Path) -> None:
    """Verify core English -> Formal extraction & verified execution across Rungs 1-3."""
    store = ExperienceStore(tmp_path / "base_trans.db")

    # 1. Radical equation wrapped in English (exact root 151 - 14*sqrt(105))
    r1 = translate_and_solve(
        "Solve for x: sqrt(x + 3) + sqrt(2*x - 1) = 7",
        store=store,
        run_lean4=False,
    )
    assert r1.plan.problem_kind == "equation_system"
    assert r1.status == "VERIFIED"
    assert r1.solutions == ({"x": "151 - 14*sqrt(105)"},)

    # 2. Simultaneous system in English
    r1_sys = translate_and_solve(
        "Given that x + y = 10 and x - y = 4, find x and y.",
        store=store,
        run_lean4=False,
    )
    assert r1_sys.plan.problem_kind == "equation_system"
    assert len(r1_sys.plan.equations) == 2
    assert r1_sys.status == "VERIFIED"
    assert r1_sys.solutions == ({"x": "7", "y": "3"},)

    # 3. Universal inequality -> Rung 2 TheoremInvestigator + Lean 4
    lean_ok = bool(get_lean_status(refresh=True).get("available"))
    r2 = translate_and_solve(
        "Prove that for all positive real numbers a and b, a/b + b/a >= 2.",
        store=store,
        run_lean4=lean_ok,
    )
    assert r2.plan.problem_kind == "inequality"
    assert r2.plan.domain == {"a": "positive", "b": "positive"}
    assert r2.status == "PROVED"

    # 4. Divisibility claim -> Rung 3 congruence + Lean 4
    r3 = translate_and_solve(
        "Prove that n*(n + 1) is divisible by 2 for all integers n.",
        store=store,
        run_lean4=lean_ok,
    )
    assert r3.plan.problem_kind == "congruence"
    assert r3.status == "PROVED"
    if lean_ok:
        assert r3.lean4_verified is True


def test_pluggable_llm_backend_fallback_and_registration(tmp_path: Path) -> None:
    """Verify unconfigured LLM backend falls back cleanly and custom backends integrate cleanly."""
    llm_unconf = OpenAICompatAutoformalizer(base_url="", model="")
    assert llm_unconf.is_configured is False
    plan = translate_english_to_formal("Solve x^2 - 9 = 0", backend=llm_unconf)
    assert plan.problem_kind == "equation_system"
    assert plan.equations == ("x^2 - 9 = 0",)

    class _MockCompetitionLLM:
        def autoformalize(self, english_text: str, *, repair_hint: str | None = None) -> TranslationPlan:
            return TranslationPlan(
                original_text=english_text,
                problem_kind="equation_system",
                equations=("x + 4 = 11",),
                backend="MockLLM",
                round_trip_english="Solve equation system [x + 4 = 11].",
            )

    prev = get_active_autoformalizer()
    try:
        register_autoformalizer_backend(_MockCompetitionLLM())
        res = translate_and_solve("mock english problem", store=ExperienceStore(tmp_path / "mock.db"), run_lean4=False)
        assert res.status == "VERIFIED"
        assert res.solutions == ({"x": "7"},)
        assert res.plan.backend == "MockLLM"
    finally:
        register_autoformalizer_backend(prev)


def test_upgraded_competition_word_problems_target_queries_and_filters(tmp_path: Path) -> None:
    """Verify Upgrade A & B: pure English word problems, constraint filtering, and target evaluation."""
    store = ExperienceStore(tmp_path / "comp_words.db")

    # 1. Pure English prose system + product target
    res1 = translate_and_solve(
        "The sum of two positive numbers is 12 and their difference is 4. What is their product?",
        store=store,
        run_lean4=False,
    )
    assert res1.status == "VERIFIED"
    assert res1.final_answer == "32"
    assert res1.consistency_ok is True

    # 2. Three consecutive integers + largest query
    res2 = translate_and_solve(
        "The sum of three consecutive integers is 45. Find the largest integer.",
        store=store,
        run_lean4=False,
    )
    assert res2.status == "VERIFIED"
    assert res2.solutions == ({"x": "14"},)
    assert res2.final_answer == "16"

    # 3. Quadratic consecutive positive integers: filters out negative root (-9, -8), keeps (8, 9), sum = 17!
    res3 = translate_and_solve(
        "The product of two consecutive positive integers is 72. Find their sum.",
        store=store,
        run_lean4=False,
    )
    assert res3.status == "VERIFIED"
    assert res3.solutions == ({"x": "8"},)
    assert res3.final_answer == "17"

    # 4. Twice a number plus 5 equals 19
    res4 = translate_and_solve(
        "Twice a number plus 5 equals 19. Find the number.",
        store=store,
        run_lean4=False,
    )
    assert res4.status == "VERIFIED"
    assert res4.final_answer == "7"

    # 5. Symmetric nonlinear word problem: sum & sum of squares -> product
    res5 = translate_and_solve(
        "The sum of two numbers is 10 and the sum of their squares is 58. Compute their product.",
        store=store,
        run_lean4=False,
    )
    assert res5.status == "VERIFIED"
    assert res5.final_answer == "21"

    # 6. Domain filter drops invalid negative/complex branches cleanly
    res6 = translate_and_solve(
        "Solve x^2 - x - 6 = 0 where x is positive",
        store=store,
        run_lean4=False,
    )
    assert res6.status == "VERIFIED"
    assert res6.solutions == ({"x": "3"},)
    assert res6.final_answer == "3"

    res_impossible_real = translate_and_solve(
        "How many real solutions does x^2 + 4 = 0 have?",
        store=store,
        run_lean4=False,
    )
    assert res_impossible_real.status in ("REJECTED", "UNSOLVED")
    assert len(res_impossible_real.solutions) == 0


def test_upgraded_lean4_solution_receipt_and_llm_repair_loop(tmp_path: Path) -> None:
    """Verify Upgrade C: formal Lean 4 solution receipt check and automatic LLM error-feedback repair."""
    lean_ok = bool(get_lean_status(refresh=True).get("mathlib_available"))
    store = ExperienceStore(tmp_path / "lean_trans.db")

    res = translate_and_solve(
        "If x + y = 10 and x - y = 4, what is x * y?",
        store=store,
        run_lean4=lean_ok,
    )
    assert res.status == "VERIFIED"
    assert res.final_answer == "21"
    if lean_ok:
        assert res.lean4_verified is True
        assert "theorem algebra_solution_receipt" in res.lean4_code

    class _FlakyRepairLLM:
        def __init__(self) -> None:
            self.calls = 0
            self.last_hint: str | None = None

        def autoformalize(self, english_text: str, *, repair_hint: str | None = None) -> TranslationPlan:
            self.calls += 1
            self.last_hint = repair_hint
            if self.calls == 1:
                return TranslationPlan(
                    original_text=english_text,
                    problem_kind="equation_system",
                    equations=("x + = 5",),
                    backend="FlakyLLM",
                )
            return TranslationPlan(
                original_text=english_text,
                problem_kind="equation_system",
                equations=("x + 2 = 5",),
                backend="FlakyLLM",
                round_trip_english="Solve [x + 2 = 5].",
            )

    flaky = _FlakyRepairLLM()
    repaired = translate_and_solve(
        "What number plus 2 equals 5?",
        store=store,
        backend=flaky,
        run_lean4=False,
        max_repairs=1,
    )
    assert flaky.calls == 2
    assert flaky.last_hint is not None
    assert repaired.status == "VERIFIED"
    assert repaired.solutions == ({"x": "3"},)


def test_translator_web_api_engine_interrupt_and_cli(tmp_path: Path, capsys) -> None:
    """Verify Web UI/API routes, EngineCoordinator interrupt, and CLI `translate` subcommand."""
    from fastapi.testclient import TestClient

    from math_whiz.cli import main as cli_main
    from math_whiz.engine import EngineCoordinator
    from math_whiz.web import create_app

    db_path = tmp_path / "web_trans.db"
    ExperienceStore(db_path)

    # 1. Web UI & API routes
    app = create_app(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", start_engine=False)
    with TestClient(app) as client:
        html = client.get("/").text
        assert "Translate &amp; Solve English" in html
        assert "Draft Lean 4 Skeleton from Statement" in html

        st = client.get("/api/translator")
        assert st.status_code == 200
        assert st.json()["deterministic_fallback"] is True

        prev = client.post(
            "/api/translate",
            json={"text": "Prove that for all positive reals a and b, a/b + b/a >= 2"},
        )
        assert prev.status_code == 200
        pbody = prev.json()
        assert pbody["problem_kind"] == "inequality"
        assert "theorem translated_inequality" in pbody["lean4_draft"]

        solved = client.post(
            "/api/translate-solve",
            json={
                "text": "The sum of two positive numbers is 12 and their difference is 4. What is their product?",
                "run_lean4": False,
            },
        )
        assert solved.status_code == 200
        sbody = solved.json()
        assert sbody["status"] == "VERIFIED"
        assert sbody["final_answer"] == "32"
        assert sbody["consistency_ok"] is True

    # 2. Engine interrupt job
    coord = EngineCoordinator(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", auto_pilot=False)
    j = coord._run_interrupt_job(
        {
            "kind": "translate_solve",
            "payload": {"text": "Twice a number plus 5 equals 19. Find the number.", "run_lean4": False},
        }
    )
    assert j["status"] == "VERIFIED"
    assert j["final_answer"] == "7"

    # 3. CLI command
    rc = cli_main(
        [
            "--db",
            str(db_path),
            "translate",
            "--no-lean4",
            "The sum of three consecutive integers is 45. Find the largest integer.",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Final Ans:   16" in out
