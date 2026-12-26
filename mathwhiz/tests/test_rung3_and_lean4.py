"""Tests for Lean 4 Formal Kernel & Rung 3 Number Theory / Induction / Diophantine Prover."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from math_whiz.lean_kernel import get_lean_status, verify_lean_proof
from math_whiz.memory import ExperienceStore
from math_whiz.model import FourMindBrain, MainNet, MathWhizNet, WhomNet, WhyNet
from math_whiz.rung3 import (
    Rung3Challenge,
    Rung3Investigator,
    curated_rung3_bank,
    run_rung3_session,
)
from math_whiz.web import create_app


def test_lean4_kernel_rejects_sorry_and_verifies_inductive_proof() -> None:
    st = get_lean_status()
    assert st["available"] is True
    assert st["version"] is not None

    bad = verify_lean_proof("theorem bogus (n : Nat) : n = n + 1 := by sorry")
    assert not bad.ok
    assert not bad.sorry_free
    assert "sorry" in (bad.error_summary or "").lower()

    good = verify_lean_proof(
        "theorem mod2_even (n : Int) : (2 * n) % 2 = 0 := by omega"
    )
    assert good.ok
    assert good.sorry_free

    # Persistent LSP server keeps Mathlib hot so consecutive checks finish quickly and safely
    ml_ok = verify_lean_proof(
        "import Mathlib.Tactic\ntheorem lsp_warm_ok (a : ℝ) : a * (2 - a) ≤ 1 := by nlinarith [sq_nonneg (a - 1)]",
        timeout_s=45.0,
    )
    assert ml_ok.ok and ml_ok.sorry_free
    ml_err = verify_lean_proof(
        "import Mathlib.Tactic\ntheorem lsp_warm_err (a : ℝ) : a * (2 - a) ≤ 1 := by ring",
        timeout_s=45.0,
    )
    assert not ml_err.ok and "error:" in (ml_err.stderr or "").lower()
    assert ml_err.elapsed_ms < 10000.0


def test_rung3_proves_congruences_induction_diophantine_and_refutes_traps(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "r3.db")
    four = FourMindBrain(
        what_net=MathWhizNet(d_model=64, nhead=4, num_layers=1, dim_feedforward=128),
        whom_net=WhomNet(d_whom=32, nhead=4, num_layers=1, dim_feedforward=64),
        why_net=WhyNet(d_what=64, d_whom=32, d_why=48),
        main_net=MainNet(d_what=64, d_whom=32, d_why=48, d_main=48, nhead=4),
    )
    inv = Rung3Investigator(store=store, brain=four)

    # 1. Inductive sum with Lean 4 formal proof & 4-Mind transcript
    sum_sq = next(c for c in curated_rung3_bank() if "Squares" in c.title)
    r_sq = inv.investigate(sum_sq, record_memory=True)
    assert r_sq.status == "PROVED"
    assert r_sq.lean4_verified is True
    assert r_sq.lean4_code is not None
    assert "induction n with" in r_sq.lean4_code
    assert len(r_sq.steps[0].debate_notes) == 5

    # 2. Congruence + Diophantine modulo obstruction verified in Lean 4
    cubic = next(c for c in curated_rung3_bank() if "Cubic Factor" in c.title)
    r_cub = inv.investigate(cubic, record_memory=True)
    assert r_cub.status == "PROVED"
    assert r_cub.lean4_verified is True

    dioph = next(c for c in curated_rung3_bank() if "Impossible Quadratic" in c.title)
    r_dioph = inv.investigate(dioph, record_memory=True)
    assert r_dioph.status == "PROVED"
    assert r_dioph.lean4_verified is True

    # 3. False trap refuted by modular/integer sieve
    euler_trap = next(c for c in curated_rung3_bank() if "Euler Prime" in c.title)
    r_trap = inv.investigate(euler_trap, record_memory=True)
    assert r_trap.status == "REFUTED"
    assert r_trap.lean4_verified is False
    assert r_trap.counterexamples

    # Verify grouped Sleep training traces logged from Rung 3
    samples = store.load_training_samples(limit=50)
    assert any(s.label >= 0.5 and s.step_group_id for s in samples)
    assert any(s.label < 0.5 for s in samples)


def test_rung3_session_jsonl_export_and_web_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "web_r3.db"
    store = ExperienceStore(db_path)
    res = run_rung3_session(
        store,
        count=13,
        include_curated=True,
        checkpoints_dir=tmp_path / "ckpts",
        export_jsonl=True,
        export_dir=tmp_path / "finetune",
        seed=21,
    )
    assert res["proved_count"] == 11
    assert res["refuted_count"] == 2
    assert res["lean4_verified_count"] >= 9

    exp = res["export"]
    assert exp is not None
    lines = Path(exp["sft_path"]).read_text(encoding="utf-8").strip().splitlines()
    # 13 curated runs + repaired theorem discovered & Lean-verified from trap_pow5
    assert len(lines) == 14
    parsed = [json.loads(ln) for ln in lines]
    assert any(obj["lean4_verified"] and obj["lean4_code"] for obj in parsed)
    assert any(obj["source"].startswith("repair:") and obj["lean4_verified"] for obj in parsed)

    app = create_app(
        db_path=db_path,
        checkpoints_dir=tmp_path / "ckpts",
        start_engine=False,
    )
    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert st["lean4"]["available"] is True
        assert st["lean4_verified"] >= 10
        assert st["rung3_proved"] == 12
        assert st["rung3_refuted"] == 2
        r3s = client.get("/api/rung3/status").json()
        assert r3s["lean4"]["available"] is True
        assert r3s["lean4_verified"] >= 10


def test_multi_rung_arena_checkpoint_metrics_and_progress_api(tmp_path: Path) -> None:
    from math_whiz.engine import EngineCoordinator
    from math_whiz.trainer import evaluate_multi_rung_arena

    db_path = tmp_path / "prog.db"
    store = ExperienceStore(db_path)
    four = FourMindBrain(
        what_net=MathWhizNet(d_model=64, nhead=4, num_layers=1, dim_feedforward=128),
        whom_net=WhomNet(d_whom=32, nhead=4, num_layers=1, dim_feedforward=64),
        why_net=WhyNet(d_what=64, d_whom=32, d_why=48),
        main_net=MainNet(d_what=64, d_whom=32, d_why=48, d_main=48, nhead=4),
    )

    m_eval = evaluate_multi_rung_arena(store, four, run_lean4=True)
    assert m_eval.r2_total == 6
    assert m_eval.r3_total == 6
    assert m_eval.r2_proved + m_eval.r2_refuted >= 5
    assert m_eval.r3_proved == 5
    assert m_eval.r3_refuted == 1
    assert m_eval.r3_lean4 >= 4
    assert m_eval.r3_lean_attempts >= 4
    assert 0.0 <= m_eval.r3_neural_winner_rate <= 1.0

    # Persist structured metrics and verify checkpoint history + between-lesson summary
    metrics_payload = {
        "r1_blend_solved": 14,
        "r1_pure_nn_solved": 12,
        "r1_blend_total": 16,
        "r2_proved": m_eval.r2_proved,
        "r2_refuted": m_eval.r2_refuted,
        "r2_total": m_eval.r2_total,
        "r3_proved": m_eval.r3_proved,
        "r3_refuted": m_eval.r3_refuted,
        "r3_total": m_eval.r3_total,
        "r3_lean4": m_eval.r3_lean4,
    }
    store.record_checkpoint(
        path=str(tmp_path / "active_brain.pt"),
        arena_score=14.5,
        solved_count=14,
        total_eval=16,
        promoted=True,
        notes="Multi-rung test checkpoint",
        metrics=metrics_payload,
    )
    hist = store.list_checkpoint_history(limit=5)
    assert len(hist) == 1
    assert hist[0]["metrics"] is not None
    assert hist[0]["metrics"]["r3_lean4"] == m_eval.r3_lean4

    bl_before = store.get_between_lesson_summary()
    assert bl_before["r3_proved"] == 0

    inv = Rung3Investigator(store=store, brain=four)
    sum_odd = Rung3Challenge(
        "Induction",
        "Sum Odd",
        "induction_sum",
        {"term_expr": "2*i + 1", "lhs_factor": 1, "closed_rhs": "(n + 1)**2"},
        source="test:odd",
    )
    rep = inv.investigate(sum_odd, record_memory=True, run_lean4=True)
    assert rep.status == "PROVED"
    assert rep.lean_attempts >= 1

    bl_after = store.get_between_lesson_summary()
    assert bl_after["r3_proved"] == 1
    assert bl_after["traces_pos"] >= 1

    eng = EngineCoordinator(db_path=db_path, checkpoints_dir=tmp_path / "ckpts")
    mode, reason, _ = eng._choose_curriculum_mode(store, 0)
    assert mode in ("brainstorm", "hunt", "theorems", "rung3", "refine")
    assert reason

    app = create_app(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", start_engine=False)
    with TestClient(app) as client:
        prog = client.get("/api/progress").json()
        assert len(prog["checkpoints"]) == 1
        assert prog["between_lesson"]["r3_proved"] == 1
        assert "curriculum_focus" in prog
        assert "curriculum_tiers" in prog
        assert "refinements" in prog
        assert prog["lean4"]["available"] is True


def test_tiered_ratchet_bridge_refinement_and_lean_contrast(tmp_path: Path) -> None:
    import random
    from math_whiz.engine import EngineCoordinator
    from math_whiz.hunter import synthesize_bridge_drills
    from math_whiz.rung3 import forge_rung3_conjecture
    from math_whiz.theorems import TheoremInvestigator, forge_theorem_conjecture
    from math_whiz.trainer import TieredMasteryReport, _advance_curriculum_tiers, evaluate_tiered_mastery

    db_path = tmp_path / "ratchet.db"
    store = ExperienceStore(db_path)
    four = FourMindBrain(
        what_net=MathWhizNet(d_model=64, nhead=4, num_layers=1, dim_feedforward=128),
        whom_net=WhomNet(d_whom=32, nhead=4, num_layers=1, dim_feedforward=64),
        why_net=WhyNet(d_what=64, d_whom=32, d_why=48),
        main_net=MainNet(d_what=64, d_whom=32, d_why=48, d_main=48, nhead=4),
    )

    # 1. Tiered Rung 2 & Rung 3 generators scale smoothly without syntax errors
    rng = random.Random(99)
    th_inv = TheoremInvestigator(store=store, brain=four)
    for t in (1, 3):
        ch2 = forge_theorem_conjecture(rng, tier=t)
        rep2 = th_inv.investigate(ch2, max_cycles=6, record_memory=False)
        assert rep2.status in ("PROVED", "REFUTED", "UNPROVED")

    r3_inv = Rung3Investigator(store=store, brain=four)
    # Force a quadratic series (uses Lean induction + grind) to exercise Lean sub-tactic trace logging
    quad_ch = Rung3Challenge(
        "Quadratic Series",
        "Sum of Odd Squares Test",
        "induction_sum",
        {"term_expr": "i**2 + 1", "lhs_factor": 6, "closed_rhs": "(n + 1)*(n*(2*n + 1) + 6)"},
        source="test:quad_sum",
    )
    rep3 = r3_inv.investigate(quad_ch, record_memory=True, run_lean4=True)
    assert rep3.status == "PROVED"
    assert rep3.lean4_verified is True
    all_samples = store.load_training_samples(limit=50)
    # Must record grouped traces for both strategy selection & Lean sub-tactic selection
    assert any(s.step_group_id for s in all_samples)

    ch3_t3 = forge_rung3_conjecture(rng, tier=3)
    assert ch3_t3.statement

    # 2. Tier mastery evaluation + graduation ratchet (T1 -> T2)
    t_eval = evaluate_tiered_mastery(store, four, {"r1": 1, "r2": 1, "r3": 1}, per_rung=2, run_lean4=False)
    assert t_eval.r1_total == 2
    assert 0.0 <= t_eval.combined_rate <= 1.0

    perf_report = TieredMasteryReport(
        r1_tier=1,
        r2_tier=1,
        r3_tier=1,
        r1_passed=4,
        r1_total=4,
        r1_pure_passed=4,
        r2_passed=4,
        r2_total=4,
        r3_passed=4,
        r3_total=4,
        r1_pass_rate=1.0,
        r1_pure_pass_rate=1.0,
        r2_pass_rate=1.0,
        r3_pass_rate=1.0,
        r3_lean_first_try_rate=1.0,
        combined_rate=1.0,
    )
    grads = _advance_curriculum_tiers(
        store,
        perf_report,
        promoted=True,
        lean_first_try=1.0,
        lean_checked=True,
    )
    assert set(grads) == {"R1:T1->T2", "R2:T1->T2", "R3:T1->T2"}
    new_tiers = store.get_curriculum_tiers()
    assert new_tiers["r1"]["tier"] == 2
    assert new_tiers["r2"]["tier"] == 2
    assert new_tiers["r3"]["tier"] == 2

    # 3. Failure-to-bridge refinement synthesis & Auto-Pilot steering
    drills = synthesize_bridge_drills(
        ("x0 + x1 = 5", "x1 + x2 = 7", "sqrt(x0 + x2 + 4) + x1 = 5"),
        "depth_exhausted",
        rng,
        max_bridges=3,
    )
    assert len(drills) >= 2
    ref_id = store.record_failure_refinement(
        None,
        rung="r1",
        tier=2,
        canonical_sig="TEST::FAILURE::BRIDGE",
        equations=("sqrt(x + sqrt(x + 11)) + x = 20",),
        failure_kind="structural_gap",
    )
    assert ref_id >= 1
    eng = EngineCoordinator(db_path=db_path, checkpoints_dir=tmp_path / "ckpts")
    mode, reason, _ = eng._choose_curriculum_mode(store, 0)
    assert mode == "refine"
    assert "bridge drills" in reason
    ref_res = eng._run_refinement_pass(store, limit=2)
    assert ref_res["refined_failures"] == 1
    assert ref_res["queued_bridge_drills"] >= 2
    stats_ref = store.get_refinement_stats()
    assert stats_ref["drilling"] == 1
