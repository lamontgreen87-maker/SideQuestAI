"""Tests verifying Stage 4 Mathlib 4 Lemma Retrieval, 25+ Formal Proofs, Evolution Promotion, and Auto-Pilot `grad` Loop."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from math_whiz.engine import EngineCoordinator
from math_whiz.grad_math import run_grad_qualifying_exam
from math_whiz.grad_mathlib import get_mathlib_lemma_index, run_grad_session
from math_whiz.lean_kernel import get_lean_status
from math_whiz.memory import ExperienceStore
from math_whiz.web import create_app


def _seed_stage1_and_stage2(store: ExperienceStore, tmp_path: Path) -> None:
    store.record_checkpoint(
        path=str(tmp_path / "active_brain.pt"),
        arena_score=14.6,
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


def test_mathlib_lemma_retriever_and_stage4_evolution_promotion(tmp_path: Path) -> None:
    lean_st = get_lean_status(refresh=True)
    assert lean_st["mathlib_available"] is True

    lemma_idx = get_mathlib_lemma_index()
    hits = lemma_idx.retrieve(["inner", "integral_mono", "convexOn_exp"], limit=6)
    assert len(hits) >= 3
    assert all(h.module.startswith("Mathlib.") for h in hits)

    db_path = tmp_path / "stage4.db"
    store = ExperienceStore(db_path)
    _seed_stage1_and_stage2(store, tmp_path)

    # Qualify Stage 3 first, then verify Stage 4 Mathlib Exam (25+ formal proofs) unlocks Stage 4
    s3 = run_grad_qualifying_exam(store, run_lean4=True, record=True)
    assert s3["qualified"] is True

    app = create_app(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", start_engine=False)
    with TestClient(app) as client:
        res = client.post(
            "/api/evolution/qualify?stage=4",
            json={},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["stage"] == 4
        assert body["passed"] == 28
        assert body["mathlib_verified"] == 25
        assert body["qualified"] is True
        assert body["evolution"]["highest_verified_stage"] == 4
        assert body["evolution"]["target_stage"] == 5
        assert body["evolution"]["stages"][3]["status"] == "VERIFIED"
        assert body["evolution"]["stages"][4]["status"] == "ACTIVE_TARGET"

        # Verify between-lesson buckets isolate Stage 3/4 from Rung 2
        bl = store.get_between_lesson_summary()
        assert bl["r2_proved"] == 0
        assert bl["grad_proved"] >= 25
        assert bl["grad_refuted"] >= 3
        assert bl["mathlib_new"] >= 25
        assert store.get_stats()["mathlib_proved"] >= 25


def test_autopilot_continuous_grad_mode_and_trace_synthesis(tmp_path: Path) -> None:
    db_path = tmp_path / "grad_loop.db"
    store = ExperienceStore(db_path)
    _seed_stage1_and_stage2(store, tmp_path)

    coord = EngineCoordinator(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", auto_pilot=False)
    mode, reason, _summary = coord._choose_curriculum_mode(store, cycle_idx=4)
    assert mode in ("brainstorm", "hunt", "theorems", "rung3", "grad", "refine")
    assert reason

    # Exercise EngineCoordinator's grad interrupt handler directly + verify continuous Stage 3/4 traces
    eng_res = coord._run_interrupt_job(
        {"job_id": "test-grad-1", "kind": "grad", "payload": {"count": 4, "export_jsonl": False}}
    )
    assert eng_res["count"] == 4
    assert (eng_res["proved_count"] + eng_res["refuted_count"]) >= 3

    sess = run_grad_session(
        store,
        count=4,
        tier=2,
        include_stage3=True,
        run_lean4=True,
        export_jsonl=True,
        export_dir=tmp_path / "ft_export",
        seed=42,
    )
    assert sess["count"] == 4
    assert (sess["proved_count"] + sess["refuted_count"]) >= 3
    assert sess["mathlib_verified_count"] >= 1
    stats = store.get_stats()
    assert stats["training_traces"] >= 4
    assert (tmp_path / "ft_export" / "theorem_sft.jsonl").is_file()
    assert (tmp_path / "ft_export" / "theorem_preferences.jsonl").is_file()


def test_stage5_evolution_gate_checkpoint_pruning_and_wal_maintenance(tmp_path: Path) -> None:
    import time
    from math_whiz.evolution import compute_evolution_ladder
    from math_whiz.trainer import _prune_old_checkpoints

    # 1. Stage 5 unlocks cleanly when Pure-NN solves all 14 solvable + catches traps (>=15/16), blend>=0.90, Tiers>=T4
    db_path = tmp_path / "stage5_gate.db"
    store = ExperienceStore(db_path)
    store.record_checkpoint(
        path=str(tmp_path / "active_brain.pt"),
        arena_score=15.08,
        solved_count=14,
        total_eval=16,
        promoted=True,
        notes="Stage 5 ready",
        metrics={
            "r1_blend_solved": 14,
            "r1_pure_nn_solved": 14,
            "r1_pure_nn_traps": 1,
            "r1_pure_nn_total": 16,
            "r2_proved": 5,
            "r2_refuted": 1,
            "r2_total": 6,
            "r3_proved": 5,
            "r3_refuted": 1,
            "r3_total": 6,
            "r3_lean4": 5,
            "neural_blend": 0.91,
        },
    )
    run_grad_qualifying_exam(store, run_lean4=True, record=True)
    for idx in range(25):
        store.upsert_theorem_run(
            canonical_sig=f"S4MOCK::{idx}",
            title=f"Mock Mathlib {idx}",
            topic="Analysis",
            statement=f"forall x, {idx}*x^2 >= 0",
            domain_spec="Real",
            lhs_str="x",
            rhs_str="0",
            status="PROVED",
            proof_certificate="ok",
            lemmas=["positivity"],
            counterexamples=[],
            barrier_tags=[],
            trace_steps=[],
            sft_messages=[],
            contrastive_pairs=[],
            source="test:mock",
            cycles_used=1,
            rung="stage4_mathlib",
            lean4_verified=True,
            lean4_code="import Mathlib\ntheorem t : True := trivial\n",
        )
    for r in ("r1", "r2", "r3"):
        store.update_curriculum_tier(r, tier=4, streak=1, pass_rate=1.0, pure_nn_rate=0.95)
    evo5 = compute_evolution_ladder(store)
    assert evo5["highest_verified_stage"] == 5
    assert evo5["target_stage"] == 6

    # 2. Checkpoint pruning preserves active_brain.pt and caps stale brain_*.pt files
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "active_brain.pt").write_bytes(b"active")
    for idx in range(6):
        fp = ckpt_dir / f"brain_{1000 + idx}.pt"
        fp.write_bytes(b"backup")
        time.sleep(0.01)
    removed = _prune_old_checkpoints(ckpt_dir, keep_recent=2)
    assert removed == 4
    assert (ckpt_dir / "active_brain.pt").is_file()
    assert len(list(ckpt_dir.glob("brain_*.pt"))) == 2

    # 3. DB periodic maintenance runs WAL checkpoint and trims excess consumed non-anchor rows
    for idx in range(15):
        store.add_training_trace(
            tokens=[1, 3, 2],
            move_type="factor_split",
            features=[0.1] * 14,
            label=1.0 if idx % 2 == 0 else 0.0,
            value_target=0.5,
            is_anchor=(idx == 0),
        )
    store.mark_traces_learned()
    maint = store.periodic_maintenance(max_consumed_traces=8)
    assert maint["wal_checkpoint_ok"] is True
    assert maint["pruned_traces"] == 7
    assert store.get_stats()["training_traces"] == 8


def test_rotating_exams_and_anti_memorization_stage5_gate(tmp_path: Path) -> None:
    from math_whiz.evolution import compute_evolution_ladder
    from math_whiz.grad_math import grad_qualifying_suite
    from math_whiz.grad_mathlib import stage4_qualifying_suite
    from math_whiz.trainer import generate_rotating_r1_probe_set

    # 1. R1 rotating probes, Stage 3, and Stage 4 exams rotate across seeds
    p1 = generate_rotating_r1_probe_set(eval_seed=1001, tier=2, per_family=2)
    p2 = generate_rotating_r1_probe_set(eval_seed=2002, tier=2, per_family=2)
    assert len(p1) == 8 and len(p2) == 8
    assert p1 != p2

    s3_a = grad_qualifying_suite(seed=101)
    s3_b = grad_qualifying_suite(seed=202)
    assert [c.statement for c in s3_a] != [c.statement for c in s3_b]

    s4_a = stage4_qualifying_suite(count=28, seed=303)
    s4_b = stage4_qualifying_suite(count=28, seed=404)
    assert {c.statement for c in s4_a} != {c.statement for c in s4_b}

    # 2. Evolution Stage 5 refuses promotion if rotating unseen accuracy drops below 75%
    db_path = tmp_path / "rot_gate.db"
    store = ExperienceStore(db_path)
    run_grad_qualifying_exam(store, seed=555, run_lean4=True, record=True)
    for idx in range(25):
        store.upsert_theorem_run(
            canonical_sig=f"S4ROT::{idx}",
            title=f"Mock Mathlib {idx}",
            topic="Analysis",
            statement=f"forall x, {idx}*x^2 >= 0",
            domain_spec="Real",
            lhs_str="x",
            rhs_str="0",
            status="PROVED",
            proof_certificate="ok",
            lemmas=["positivity"],
            counterexamples=[],
            barrier_tags=[],
            trace_steps=[],
            sft_messages=[],
            contrastive_pairs=[],
            source="test:mock",
            cycles_used=1,
            rung="stage4_mathlib",
            lean4_verified=True,
            lean4_code="import Mathlib\ntheorem t : True := trivial\n",
        )
    for r in ("r1", "r2", "r3"):
        store.update_curriculum_tier(r, tier=4, streak=1, pass_rate=1.0, pure_nn_rate=0.95)

    store.record_checkpoint(
        path=str(tmp_path / "memorized.pt"),
        arena_score=15.08,
        solved_count=14,
        total_eval=16,
        promoted=True,
        notes="Memorized static arena, failed rotating unseen",
        metrics={
            "r1_pure_nn_solved": 14,
            "r1_pure_nn_traps": 1,
            "r1_pure_nn_total": 16,
            "r2_proved": 5,
            "r2_refuted": 1,
            "r2_total": 6,
            "r3_proved": 5,
            "r3_refuted": 1,
            "r3_total": 6,
            "r3_lean4": 5,
            "neural_blend": 0.92,
            "rotating_r1_pure_acc": 1,
            "rotating_r1_total": 4,
            "tiered_r1_pure_pass_rate": 0.50,
        },
    )
    evo_blocked = compute_evolution_ladder(store)
    assert evo_blocked["highest_verified_stage"] == 4

    store.record_checkpoint(
        path=str(tmp_path / "generalized.pt"),
        arena_score=15.09,
        solved_count=14,
        total_eval=16,
        promoted=True,
        notes="Generalized cleanly on rotating unseen",
        metrics={
            "r1_pure_nn_solved": 14,
            "r1_pure_nn_traps": 1,
            "r1_pure_nn_total": 16,
            "r2_proved": 5,
            "r2_refuted": 1,
            "r2_total": 6,
            "r3_proved": 5,
            "r3_refuted": 1,
            "r3_total": 6,
            "r3_lean4": 5,
            "neural_blend": 0.92,
            "rotating_r1_pure_acc": 3,
            "rotating_r1_total": 4,
            "tiered_r1_pure_pass_rate": 0.75,
        },
    )
    evo_passed = compute_evolution_ladder(store)
    assert evo_passed["highest_verified_stage"] == 5

    # 3. Rejected Gatekeeper candidates (promoted=False) must NOT revoke Stage 5
    store.record_checkpoint(
        path=str(tmp_path / "rejected_candidate.pt"),
        arena_score=14.07,
        solved_count=14,
        total_eval=16,
        promoted=False,
        notes="Rejected by Gatekeeper on tiny 4-problem noise draw",
        metrics={
            "r1_pure_nn_solved": 14,
            "r1_pure_nn_traps": 0,
            "r1_pure_nn_total": 16,
            "r2_proved": 5,
            "r2_refuted": 1,
            "r2_total": 6,
            "r3_proved": 5,
            "r3_refuted": 1,
            "r3_total": 6,
            "r3_lean4": 5,
            "neural_blend": 0.95,
            "rotating_r1_pure_acc": 4,
            "rotating_r1_total": 4,
            "tiered_r1_pure_pass_rate": 0.50,
        },
    )
    assert compute_evolution_ladder(store)["highest_verified_stage"] == 5

    # 4. Two prior strong promoted runs + one 2/4 noise draw remain >=75% pooled -> keep Stage 5
    store.record_checkpoint(
        path=str(tmp_path / "generalized_2.pt"),
        arena_score=15.10,
        solved_count=14,
        total_eval=16,
        promoted=True,
        notes="Promoted strong unseen run",
        metrics={
            "r1_pure_nn_solved": 14,
            "r1_pure_nn_traps": 1,
            "r1_pure_nn_total": 16,
            "r2_proved": 5,
            "r2_refuted": 1,
            "r2_total": 6,
            "r3_proved": 5,
            "r3_refuted": 1,
            "r3_total": 6,
            "r3_lean4": 5,
            "neural_blend": 0.95,
            "rotating_r1_pure_acc": 4,
            "rotating_r1_total": 4,
            "tiered_r1_pure_pass_rate": 1.0,
        },
    )
    store.record_checkpoint(
        path=str(tmp_path / "generalized_2of4_draw.pt"),
        arena_score=15.11,
        solved_count=14,
        total_eval=16,
        promoted=True,
        notes="Promoted with 2/4 draw on tiny rotating probe",
        metrics={
            "r1_pure_nn_solved": 14,
            "r1_pure_nn_traps": 1,
            "r1_pure_nn_total": 16,
            "r2_proved": 5,
            "r2_refuted": 1,
            "r2_total": 6,
            "r3_proved": 5,
            "r3_refuted": 1,
            "r3_total": 6,
            "r3_lean4": 5,
            "neural_blend": 0.95,
            "rotating_r1_pure_acc": 2,
            "rotating_r1_total": 4,
            "tiered_r1_pure_pass_rate": 0.75,
        },
    )
    evo_pooled = compute_evolution_ladder(store)
    assert evo_pooled["highest_verified_stage"] == 5
    assert "pooled" in evo_pooled["stages"][4]["evidence"]

    # 4b. Rolling >12 promoted checkpoints must NOT suffer Stage-5 amnesia when earlier peak >=14 Pure-NN exists
    for idx in range(14):
        store.record_checkpoint(
            path=str(tmp_path / f"later_12plus3_{idx}.pt"),
            arena_score=13.56,
            solved_count=12,
            total_eval=16,
            promoted=True,
            notes="Later promoted run preserving 15/16 via 12 solved + 3 traps",
            metrics={
                "r1_pure_nn_solved": 12,
                "r1_pure_nn_traps": 3,
                "r1_pure_nn_total": 16,
                "r2_proved": 5,
                "r2_refuted": 1,
                "r2_total": 6,
                "r3_proved": 5,
                "r3_refuted": 1,
                "r3_total": 6,
                "r3_lean4": 5,
                "neural_blend": 0.95,
                "rotating_r1_pure_acc": 3,
                "rotating_r1_total": 4,
                "tiered_r1_pure_pass_rate": 0.75,
            },
        )
    assert compute_evolution_ladder(store)["highest_verified_stage"] == 5

    # 5. Severe promoted regression (<50% unseen) MUST still drop back to Stage 4
    store.record_checkpoint(
        path=str(tmp_path / "regressed_promoted.pt"),
        arena_score=15.12,
        solved_count=14,
        total_eval=16,
        promoted=True,
        notes="Promoted regression on unseen",
        metrics={
            "r1_pure_nn_solved": 14,
            "r1_pure_nn_traps": 1,
            "r1_pure_nn_total": 16,
            "r2_proved": 5,
            "r2_refuted": 1,
            "r2_total": 6,
            "r3_proved": 5,
            "r3_refuted": 1,
            "r3_total": 6,
            "r3_lean4": 5,
            "neural_blend": 0.95,
            "rotating_r1_pure_acc": 1,
            "rotating_r1_total": 4,
            "tiered_r1_pure_pass_rate": 0.50,
        },
    )
    assert compute_evolution_ladder(store)["highest_verified_stage"] == 4
