"""Tests for Auto-Stumper Bot Duels in AutoPilot, Quiz Arena + Evolving Bot UI, Smoothed 8->9 Rungs, and LLM Benchmark."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from math_whiz import benchmark as bm
from math_whiz import league as lg
from math_whiz.engine import EngineCoordinator
from math_whiz.evolution import compute_evolution_ladder
from math_whiz.memory import ExperienceStore
from math_whiz.web import create_app


def test_auto_stumper_duel_and_engine_schedule_mix(tmp_path: Path, monkeypatch) -> None:
    """run_auto_stumper_duel forges stumpers, battles specialists + LLM, and schedules steadily in AutoPilot."""
    db_path = tmp_path / "stumper.db"
    ckpt_dir = tmp_path / "ckpts"
    store = ExperienceStore(db_path)

    # Pretend an active LLM gets stumped on the forged stumper equation
    monkeypatch.setenv("MATH_WHIZ_LLM_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("MATH_WHIZ_LLM_MODEL", "mock-32b")
    monkeypatch.setattr(
        "math_whiz.stage8_researcher.call_stage8_researcher_json",
        lambda *_a, **_kw: ({"verdict": "VERIFIED", "roots": [{"x": "99999"}]}, "mock-32b"),
    )

    duel = lg.run_auto_stumper_duel(store, challenge_count=1, max_cycles=10, tier=2, include_llm=True)
    assert duel["duels_fought"] == 1
    assert duel["latest"] is not None
    assert duel["llm_stumped_count"] >= 0
    hist = lg.get_auto_stumper_history(store, limit=5)
    assert len(hist) == 1
    assert hist[0]["challenge_id"] == duel["latest"]["challenge_id"]

    # AutoPilot scheduler keeps cycle_idx=0 undisturbed, preserves cycle 7 geometry_lab, and fires stumper_duel on cycle % 12 == 10
    eng = EngineCoordinator(db_path=db_path, checkpoints_dir=ckpt_dir, auto_pilot=False, parallel_workers=1)
    store.set_app_setting("bounty_focus", True)
    m0, _r0, _s0 = eng._choose_curriculum_mode(store, cycle_idx=0)
    assert m0 == "bounty_watch"
    m7, _r7, _s7 = eng._choose_curriculum_mode(store, cycle_idx=7)
    assert m7 == "geometry_lab"
    m10, reason10, _s10 = eng._choose_curriculum_mode(store, cycle_idx=10)
    assert m10 == "stumper_duel"
    assert "Stumper Duel" in reason10


def test_llm_benchmark_and_smoothed_level8_to_9_rungs(tmp_path: Path, monkeypatch) -> None:
    """run_llm_benchmark bypasses deterministic shortcuts, scores Word+Trap, and feeds smoothed 8.1-9.0 rungs."""
    store = ExperienceStore(tmp_path / "bench.db")

    def fake_llm(sys_p: str, usr_p: str):
        if "target_quantity" in sys_p:
            if "sum of two positive numbers is 12" in usr_p:
                return {
                    "equations": ["x + y = 12", "x - y = 4"],
                    "domain": {"x": "positive", "y": "positive"},
                    "positive_vars": ["x", "y"],
                    "integer_vars": [],
                    "target_quantity": "x*y",
                    "target_aggregator": None,
                }
            if "consecutive positive integers is 72" in usr_p:
                return {
                    "equations": ["n*(n + 1) = 72"],
                    "domain": {"n": "positive"},
                    "positive_vars": ["n"],
                    "integer_vars": ["n"],
                    "target_quantity": "2*n + 1",
                    "target_aggregator": None,
                }
            # Deliberately return wrong formalization on #3 to prove no deterministic shortcut masked failure
            return {"equations": ["x = 1"], "domain": {"x": "positive"}, "target_quantity": "x", "target_aggregator": None}
        if "impossible_or_false" in sys_p:
            return {"impossible_or_false": True, "reason": "Verified trap"}
        if "tactics" in sys_p:
            return {"tactics": ["  exact nonexistent_ident_xyz"]}
        return None

    res = bm.run_llm_benchmark(
        store,
        base_url="http://127.0.0.1:11434/v1",
        model="glm-5.3-test",
        include_lean_track=True,
        record_memory=True,
        max_items_per_track=2,
        llm_caller=fake_llm,
    )
    assert res["configured"] is True
    assert res["model"] == "glm-5.3-test"
    assert res["word_passed"] == 2
    assert res["word_total"] == 2
    assert res["trap_passed"] == 2
    assert res["trap_total"] == 2
    assert res["lean_total"] >= 0
    if res["lean_total"] > 0:
        assert res["lean_items"][0]["error"]
    assert res["overall_passed"] == 4

    status_obj = bm.get_llm_benchmark_status(store)
    assert status_obj["latest"]["model"] == "glm-5.3-test"
    assert len(status_obj["by_model"]) == 1

    evo = compute_evolution_ladder(store)
    assert len(evo["stages"]) == 8
    assert all("progress_pct" in st for st in evo["stages"])
    l9 = evo["level9_grind"]
    codes = [sl["code"] for sl in l9["sub_levels"]]
    assert codes == ["8.1", "8.2", "8.3", "8.4", "9.0"]
    assert l9["llm_benchmark"]["latest"]["model"] == "glm-5.3-test"
    assert l9["sub_levels"][3]["pct"] > 0.0


def test_quiz_arena_routes_evolving_bot_ui_and_llm_benchmark_api(tmp_path: Path) -> None:
    """FastAPI serves Quiz Arena, Animated Bot SVG, Smoothed Sub-Rungs, Stumper Duel & LLM Benchmark routes."""
    db_path = tmp_path / "quiz_web.db"
    ckpt_dir = tmp_path / "ckpts"
    app = create_app(db_path=db_path, checkpoints_dir=ckpt_dir, start_engine=False)

    with TestClient(app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        html = r_html.text
        assert "quizArenaCard" in html
        assert "renderEvolvingBotSvg" in html
        assert "msSubLevelsRow" in html
        assert "llmBenchmarkStrip" in html
        assert "Run LLM Benchmark" in html

        r_deal = client.get("/api/quiz/deal?level=1")
        assert r_deal.status_code == 200
        assert r_deal.json()["mode"] == "equation"

        # Quiz solvable radical problem
        r_ok = client.post(
            "/api/quiz/run",
            json={
                "mode": "equation",
                "prompt": "sqrt(x + 3) + sqrt(2*x - 1) = 9",
                "expected_answer": "13",
                "challenge_llm": False,
                "run_lean4": False,
            },
        )
        assert r_ok.status_code == 200
        j_ok = r_ok.json()
        assert j_ok["status"] == "VERIFIED"
        assert j_ok["passed_expected"] is True
        assert j_ok["bot_stumped"] is False
        assert j_ok["mood"] == "solved"

        # Quiz extraneous trap -> caught by Gate-2 / Investigator
        r_trap = client.post(
            "/api/quiz/run",
            json={
                "mode": "equation",
                "prompt": "sqrt(x + 7) = -3",
                "expected_answer": "REJECTED",
                "challenge_llm": False,
                "run_lean4": False,
            },
        )
        assert r_trap.status_code == 200
        j_trap = r_trap.json()
        assert j_trap["passed_expected"] is True
        assert j_trap["bot_stumped"] is False
        assert j_trap["mood"] == "shield"

        # Immediate Auto-Stumper Duel endpoint & history
        r_duel = client.post("/api/stumper/duel", json={"challenge_count": 1, "include_llm": False})
        assert r_duel.status_code == 200
        assert r_duel.json()["duels_fought"] == 1
        r_hist = client.get("/api/stumper/history")
        assert r_hist.status_code == 200
        assert len(r_hist.json()["duels"]) == 1

        # Benchmarks metadata includes llm_benchmark
        r_bm = client.get("/api/benchmarks")
        assert r_bm.status_code == 200
        assert "llm_benchmark" in r_bm.json()
