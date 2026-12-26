"""Tests proving Stage 3 Early-Graduate Mathematics & 8-Stage Millennium Evolution Ladder."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from math_whiz.evolution import compute_evolution_ladder
from math_whiz.grad_math import GradChallenge, GradMathInvestigator, run_grad_qualifying_exam
from math_whiz.memory import ExperienceStore
from math_whiz.web import create_app


def test_grad_stage3_fermat_descent_recurrence_lyapunov_jensen_and_lean4(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "grad3.db")
    inv = GradMathInvestigator(store=store)

    # 1. Fermat infinite descent x^2 + y^2 = 3*z^2 proved formally via Nat.strongRecOn in Lean 4
    r_desc = inv.investigate(
        GradChallenge("Descent", "x^2+y^2=3z^2", "fermat_descent", {"a": 1, "b": 1, "p": 3}),
        record_memory=True,
        run_lean4=True,
    )
    assert r_desc.status == "PROVED"
    assert r_desc.lean4_verified is True
    assert r_desc.lean4_code is not None and "Nat.strongRecOn" in r_desc.lean4_code

    # Solvable ternary form refuted cleanly
    r_trap = inv.investigate(
        GradChallenge("Trap", "x^2+y^2=5z^2", "fermat_descent", {"a": 1, "b": 1, "p": 5}),
        record_memory=True,
        run_lean4=False,
    )
    assert r_trap.status == "REFUTED"
    assert r_trap.witness is not None

    # 2. 2-step strong induction closed form for T(n+2)=5T(n+1)-6T(n) verified in Lean 4
    r_rec = inv.investigate(
        GradChallenge(
            "Recurrence",
            "T(n)=2^n+3^n",
            "recurrence_induction",
            {"c0": 2, "c1": 5, "p": 5, "q": -6, "terms": [(1, 2), (1, 3)]},
        ),
        record_memory=True,
        run_lean4=True,
    )
    assert r_rec.status == "PROVED"
    assert r_rec.lean4_verified is True
    assert r_rec.lean4_code is not None and "grad_rec_closed" in r_rec.lean4_code

    # 3. Lyapunov ODE/PDE energy stability (-dV/dt >= 0) proved in Lean 4 importing MathWhizStd
    r_lyap = inv.investigate(
        GradChallenge(
            "Stability",
            "Dissipative flow",
            "lyapunov_decay",
            {"vars": ["x", "y"], "ode": ["-2*x + y", "-x - 3*y"], "energy": "x**2 + y**2"},
        ),
        record_memory=True,
        run_lean4=True,
    )
    assert r_lyap.status == "PROVED"
    assert r_lyap.lean4_verified is True
    assert r_lyap.lean4_code is not None and "MathWhizStd" in r_lyap.lean4_code

    # Unstable dynamical system refuted with positive dV/dt witness
    r_lyap_bad = inv.investigate(
        GradChallenge(
            "Instability",
            "Anti-dissipative flow",
            "lyapunov_decay",
            {"vars": ["x", "y"], "ode": ["x - y", "x + y"], "energy": "x**2 + y**2"},
        ),
        record_memory=False,
        run_lean4=False,
    )
    assert r_lyap_bad.status == "REFUTED"

    # 4. Functional convexity (Jensen) + non-convex trap refutation
    r_jen = inv.investigate(
        GradChallenge(
            "Convexity",
            "-log Jensen",
            "jensen_convexity",
            {"expr": "-log(t)", "domain": "positive", "weights": ["1/3", "2/3"], "points": ["x", "y"]},
        ),
        record_memory=True,
        run_lean4=False,
    )
    assert r_jen.status == "PROVED"

    r_jen_bad = inv.investigate(
        GradChallenge(
            "Non-convex trap",
            "sin(t) on positive",
            "jensen_convexity",
            {"expr": "sin(t)", "domain": "positive", "weights": ["1/2", "1/2"], "points": ["x", "y"]},
        ),
        record_memory=False,
        run_lean4=False,
    )
    assert r_jen_bad.status == "REFUTED"


def test_grad_qualifying_exam_and_8stage_evolution_ladder(tmp_path: Path) -> None:
    db_path = tmp_path / "evo.db"
    store = ExperienceStore(db_path)

    # Seed verified Stage 1 + Stage 2 checkpoint baseline
    store.record_checkpoint(
        path=str(tmp_path / "active_brain.pt"),
        arena_score=14.58,
        solved_count=14,
        total_eval=16,
        promoted=True,
        notes="Stage 1+2 ready",
        metrics={
            "r1_blend_solved": 14,
            "r1_pure_nn_solved": 13,
            "r1_pure_nn_total": 16,
            "r2_proved": 5,
            "r2_refuted": 1,
            "r2_total": 6,
            "r3_proved": 5,
            "r3_refuted": 1,
            "r3_total": 6,
            "r3_lean4": 5,
            "neural_blend": 0.75,
        },
    )

    before_evo = compute_evolution_ladder(store)
    assert before_evo["highest_verified_stage"] == 2
    assert before_evo["target_stage"] == 3
    assert len(before_evo["stages"]) == 8

    # Pass Stage 3 Qualifying Exam via API endpoint and confirm Evolution jumps Stage 2 -> Stage 3
    app = create_app(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", start_engine=False)
    with TestClient(app) as client:
        res = client.post("/api/evolution/qualify", json={})
        assert res.status_code == 200
        body = res.json()
        assert body["passed"] == 6
        assert body["total"] == 6
        assert body["lean4_verified"] >= 3
        assert body["qualified"] is True
        assert body["evolution"]["highest_verified_stage"] == 3
        assert body["evolution"]["target_stage"] == 4

        prog = client.get("/api/progress").json()
        assert prog["evolution"]["highest_verified_stage"] == 3
        assert prog["evolution"]["stages"][2]["status"] == "VERIFIED"
        assert prog["evolution"]["stages"][3]["status"] == "ACTIVE_TARGET"
