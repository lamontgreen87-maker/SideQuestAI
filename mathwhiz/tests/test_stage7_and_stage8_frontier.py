"""Comprehensive tests for Stage 6 SQL fix, Stage 7 Millennium-adjacent Frontier reductions, and strict Stage 8 Workbench."""

from __future__ import annotations

import random
import time
from pathlib import Path

from fastapi.testclient import TestClient

from math_whiz.engine import EngineCoordinator
from math_whiz.evolution import compute_evolution_ladder
from math_whiz.lean_kernel import get_lean_status
from math_whiz.memory import ExperienceStore
from math_whiz.stage7_frontier import (
    FRONTIER_DOMAINS,
    forge_frontier_problem,
    investigate_frontier_batch,
    run_frontier_session,
    run_stage7_qualifying_exam,
    stage7_qualifying_suite,
    submit_stage8_open_conjecture,
)
from math_whiz.web import create_app


def _seed_stages_1_to_6(store: ExperienceStore, tmp_path: Path, *, extra_nonrepair_thms: int = 0) -> None:
    """Populate Stages 1-6 prerequisites cleanly via real persisted metrics/records."""
    store.record_checkpoint(
        path=str(tmp_path / "stage6_brain.pt"),
        arena_score=15.0,
        solved_count=15,
        total_eval=16,
        promoted=True,
        notes="Stage 1-6 verified seed",
        metrics={
            "r1_blend_solved": 15,
            "r1_blend_total": 16,
            "r1_pure_nn_solved": 14,
            "r1_pure_nn_traps": 1,
            "r1_pure_nn_total": 16,
            "r2_proved": 6,
            "r2_refuted": 1,
            "r2_total": 7,
            "r3_proved": 6,
            "r3_refuted": 1,
            "r3_total": 7,
            "r3_lean4": 6,
            "neural_blend": 0.95,
            "rotating_r1_pure_acc": 4,
            "rotating_r1_total": 4,
            "tiered_r1_pure_pass_rate": 1.0,
        },
    )
    store.update_curriculum_tier("r1", tier=5, streak=3, pass_rate=1.0, pure_nn_rate=1.0)
    store.update_curriculum_tier("r2", tier=5, streak=3, pass_rate=1.0, pure_nn_rate=1.0)
    store.update_curriculum_tier("r3", tier=5, streak=3, pass_rate=1.0, pure_nn_rate=1.0)
    store.update_curriculum_tier("stage3_grad", tier=6, streak=6, pass_rate=1.0, pure_nn_rate=1.0)

    # Seed 26 Stage 4 Mathlib theorems for Stage 4 prerequisite
    for idx in range(26):
        store.upsert_theorem_run(
            canonical_sig=f"SEED::STAGE4::{idx}",
            title=f"Mathlib Seed {idx}",
            topic="Stage 4 Mathlib",
            statement=f"Seed theorem {idx}",
            domain_spec="Stage 4",
            lhs_str="x",
            rhs_str="0",
            status="PROVED",
            proof_certificate="Seeded Mathlib certificate",
            lemmas=["InnerProductSpace.norm_add_sq_real"],
            counterexamples=[],
            barrier_tags=[],
            trace_steps=[],
            sft_messages=[],
            contrastive_pairs=[],
            source="stage4:seed",
            cycles_used=1,
            rung="stage4_mathlib",
            lean4_verified=True,
            lean4_code="import Mathlib\ntheorem seed : True := by trivial",
        )

    # Seed 12 older `repair:` theorems BEFORE any newer non-repair rows
    for idx in range(12):
        store.upsert_theorem_run(
            canonical_sig=f"SEED::REPAIR::{idx}",
            title=f"Repaired Theorem {idx}",
            topic="Counterexample Repair",
            statement=f"Repaired conjecture {idx}",
            domain_spec="Rung 2",
            lhs_str="x^2",
            rhs_str="0",
            status="PROVED",
            proof_certificate="Repaired bound",
            lemmas=[],
            counterexamples=[],
            barrier_tags=[],
            trace_steps=[],
            sft_messages=[],
            contrastive_pairs=[],
            source="repair:counterexample",
            cycles_used=1,
            rung="rung2",
            lean4_verified=False,
            lean4_code="",
        )

    for idx in range(extra_nonrepair_thms):
        store.upsert_theorem_run(
            canonical_sig=f"SEED::NEWER::{idx}",
            title=f"Newer R2 Theorem {idx}",
            topic="Newer Theorems",
            statement=f"Newer statement {idx}",
            domain_spec="Rung 2",
            lhs_str="x^2 + 1",
            rhs_str="0",
            status="PROVED",
            proof_certificate="Newer SOS",
            lemmas=[],
            counterexamples=[],
            barrier_tags=[],
            trace_steps=[],
            sft_messages=[],
            contrastive_pairs=[],
            source="auto:newer",
            cycles_used=1,
            rung="rung2",
            lean4_verified=False,
            lean4_code="",
        )


def test_stage6_full_db_sql_count_not_truncated_beyond_500_rows(tmp_path: Path) -> None:
    """Verify Stage 6 stays unlocked even when >500 newer theorem_runs follow older repair:* rows."""
    db_path = tmp_path / "stage6_trunc.db"
    store = ExperienceStore(db_path)
    _seed_stages_1_to_6(store, tmp_path, extra_nonrepair_thms=560)

    # Confirm the old list_theorem_runs(limit=500) slice hides all 12 repair rows,
    # whereas store.get_stats() sees all 12 via full SQL aggregation.
    recent_500 = store.list_theorem_runs(status="ALL", limit=500)
    assert sum(1 for r in recent_500 if str(r.get("source", "")).startswith("repair:")) == 0
    stats = store.get_stats()
    assert stats["repaired_proved"] == 12

    evo = compute_evolution_ladder(store)
    assert evo["highest_verified_stage"] == 6
    assert evo["target_stage"] == 7
    assert evo["stages"][5]["status"] == "VERIFIED"
    assert evo["stages"][6]["status"] == "ACTIVE_TARGET"


def test_stage7_rotating_suite_and_all_five_trap_evaluators(tmp_path: Path) -> None:
    """Verify Stage 7 problem rotation across seeds and counterexample traps in all 5 domains."""
    suite_a = stage7_qualifying_suite(count=12, seed=101)
    suite_b = stage7_qualifying_suite(count=12, seed=202)
    assert len(suite_a) == 12
    assert {c.domain for c in suite_a if not c.is_trap} == set(FRONTIER_DOMAINS)
    assert {c.signature for c in suite_a} != {c.signature for c in suite_b}

    rng = random.Random(99)
    traps = []
    for dom in FRONTIER_DOMAINS:
        for _ in range(40):
            cand = forge_frontier_problem(rng, domain=dom, tier=3, allow_traps=True)
            if cand.is_trap:
                traps.append(cand)
                break
    assert len(traps) == len(FRONTIER_DOMAINS)

    store = ExperienceStore(tmp_path / "traps.db")
    reps = investigate_frontier_batch(store, traps, run_lean4=False, record_memory=True)
    assert len(reps) == len(FRONTIER_DOMAINS)
    for r in reps:
        assert r.status == "REFUTED"
        assert r.witness is not None

    rows = store.list_frontier_conjectures(status="REFUTED", limit=20)
    assert len(rows) == len(FRONTIER_DOMAINS)


def test_stage7_qual_exam_lean4_unlocks_stage7_and_engine_frontier_mode(tmp_path: Path) -> None:
    """Verify full grouped Lean 4 Stage 7 exam promotes Evolution 6 -> 7 while keeping Stage 8 honest."""
    lean_st = get_lean_status(refresh=True)
    assert lean_st["mathlib_available"] is True

    db_path = tmp_path / "stage7_qual.db"
    store = ExperienceStore(db_path)
    _seed_stages_1_to_6(store, tmp_path)

    res = run_stage7_qualifying_exam(
        store,
        count=12,
        seed=777,
        run_lean4=True,
        record=True,
        export_jsonl=False,
    )
    assert res["qualified"] is True
    assert res["passed"] >= 11
    assert res["lean4_verified"] >= 10
    assert res["domains_proved"] == 5

    evo = compute_evolution_ladder(store)
    assert evo["highest_verified_stage"] == 7
    assert evo["target_stage"] == 8
    assert evo["stages"][6]["status"] == "VERIFIED"
    assert evo["stages"][7]["status"] == "ACTIVE_TARGET"
    assert evo["stages"][7]["passed"] is False

    # Verify between-lesson summary isolates stage7 from seeded rung2 (12) and stage4 (26) rows
    bl = store.get_between_lesson_summary()
    assert bl["frontier_new"] >= 10
    assert bl["r2_proved"] == 12
    assert bl["grad_proved"] == 26

    coord = EngineCoordinator(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", auto_pilot=False)
    job = coord._run_interrupt_job({"kind": "frontier", "payload": {"count": 5, "run_lean4": False}})
    assert job["proved"] + job["refuted"] == 5

    # Also verify _choose_curriculum_mode elevates 'frontier' when Stage 1-6 is steady and Stage 7 lags
    lag_db = ExperienceStore(tmp_path / "lag_choose.db")
    _seed_stages_1_to_6(lag_db, tmp_path)
    lag_db.record_checkpoint(
        path=str(tmp_path / "stage6_equal_nn.pt"),
        arena_score=15.0,
        solved_count=15,
        total_eval=16,
        promoted=True,
        notes="Pure-NN caught up",
        metrics={
            "r1_blend_solved": 15,
            "r1_blend_total": 16,
            "r1_pure_nn_solved": 15,
            "r1_pure_nn_traps": 1,
            "r1_pure_nn_total": 16,
            "neural_blend": 0.95,
        },
    )
    for idx in range(22):
        lag_db.add_training_trace(
            tokens=[1, 2, 3],
            move_type="factor_split",
            features=[0.5] * 14,
            label=1.0 if idx < 14 else 0.1,
            value_target=1.0 if idx < 14 else 0.1,
            sync_mode="self" if idx < 14 else "self_alt",
        )
    for idx in range(6):
        lag_db.add_training_trace(
            tokens=[1, 2, 3],
            move_type="expand_simplify",
            features=[0.2] * 14,
            label=0.0,
            value_target=0.0,
            sync_mode="trap" if idx < 4 else "self_alt",
        )
    for idx in range(12):
        lag_db.add_training_trace(
            tokens=[1, 2, 3],
            move_type="expand_simplify",
            features=[0.2] * 14,
            label=0.1,
            value_target=0.1,
            sync_mode="self_alt",
        )
    coord2 = EngineCoordinator(db_path=tmp_path / "lag_choose.db", checkpoints_dir=tmp_path / "ckpts", auto_pilot=False)
    mode, reason, _ = coord2._choose_curriculum_mode(lag_db, cycle_idx=5)
    assert mode == "frontier"
    assert "Stage 7 Frontier" in reason


def test_stage8_workbench_strict_guards_and_web_api(tmp_path: Path) -> None:
    """Verify Stage 8 rejects trivial/synthetic proofs and unlocks Stage 8 only on real external Mathlib proofs."""
    lean_st = get_lean_status(refresh=True)
    assert lean_st["mathlib_available"] is True

    db_path = tmp_path / "stage8_web.db"
    store = ExperienceStore(db_path)
    _seed_stages_1_to_6(store, tmp_path)
    res7 = run_stage7_qualifying_exam(store, count=12, seed=888, run_lean4=True, record=True, export_jsonl=False)
    assert res7["qualified"] is True

    app = create_app(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", start_engine=False)
    with TestClient(app) as client:
        # 1) HTML & GET /api/frontier sanity
        idx = client.get("/")
        assert idx.status_code == 200
        assert "Stage 7/8 Open Frontier" in idx.text

        front_res = client.get("/api/frontier?limit=20")
        assert front_res.status_code == 200
        fbody = front_res.json()
        assert fbody["summary"]["frontier_domains"] == 5
        assert fbody["summary"]["open_frontier_proved"] == 0

        # 2) Reject trivial goal (`True`), synthetic template name, and `sorry`
        bad_trivial = client.post(
            "/api/frontier/submit",
            json={
                "title": "Fake Trivial",
                "domain": "open_research",
                "statement": "True holds trivially",
                "lean4_code": "import Mathlib.Tactic\n\ntheorem fake_trivial_prop : True := by\n  trivial\n  -- padding to exceed char limit cleanly\n",
            },
        ).json()
        assert bad_trivial["accepted"] is False
        assert bad_trivial["evolution"]["highest_verified_stage"] == 7

        bad_sorry = client.post(
            "/api/frontier/submit",
            json={
                "title": "Unsound Sorry",
                "domain": "riemann_hypothesis",
                "statement": "Unsound external claim",
                "lean4_code": "import Mathlib.Tactic\n\ntheorem external_riemann_fake (x : ℝ) : x ^ 2 ≥ 0 := by\n  sorry -- padded theorem body\n",
            },
        ).json()
        assert bad_sorry["accepted"] is False
        assert bad_sorry["evolution"]["highest_verified_stage"] == 7

        bad_template = client.post(
            "/api/frontier/submit",
            json={
                "title": "Duplicate Stage 7",
                "domain": "bsd",
                "statement": "Duplicate name test",
                "lean4_code": "import Mathlib.Tactic\n\ntheorem bsd_local_obstruction (x : Int) : x * x ≥ 0 := by\n  nlinarith\n",
            },
        ).json()
        assert bad_template["accepted"] is False
        assert bad_template["evolution"]["highest_verified_stage"] == 7

        # 3) Accept genuine non-trivial external Mathlib 4 theorem
        good_code = (
            "import Mathlib.Tactic\n\n"
            "theorem external_weighted_young_damping (a b c : ℝ) (hc : 0 ≤ c) :\n"
            "    2 * a * b ≤ a ^ 2 + b ^ 2 + c * (a - b) ^ 2 := by\n"
            "  have h1 : 0 ≤ (a - b) ^ 2 := sq_nonneg (a - b)\n"
            "  nlinarith\n"
        )
        good_sub = client.post(
            "/api/frontier/submit",
            json={
                "title": "External Energy Damping Lemma",
                "domain": "navier_stokes",
                "statement": "Non-negative damped quadratic functional for c >= 0",
                "lean4_code": good_code,
            },
        )
        assert good_sub.status_code == 200
        gbody = good_sub.json()
        assert gbody["accepted"] is True
        assert gbody["lean4_verified"] is True
        assert gbody["status"] == "PROVED"
        assert gbody["evolution"]["highest_verified_stage"] == 8
        assert gbody["evolution"]["evolution_percent"] == 100.0


def test_long_run_parametric_variety_and_coordinator_fault_recovery(tmp_path: Path) -> None:
    """Verify wide Stage 7 parameterized diversity (mod 8 BSD, polarized SAT/Horn/Tseitin) and coordinator resilience."""
    lean_st = get_lean_status(refresh=True)
    assert lean_st["mathlib_available"] is True

    rng = random.Random(2026)
    pnp_sigs: set[str] = set()
    sample_problems = []
    for _ in range(36):
        ch = forge_frontier_problem(rng, domain="complexity_pnp_reduction", tier=4, allow_traps=False)
        pnp_sigs.add(ch.signature)
        if len(sample_problems) < 4:
            sample_problems.append(ch)
    assert len(pnp_sigs) >= 12

    bsd_mod8 = []
    for _ in range(60):
        ch = forge_frontier_problem(rng, domain="bsd_elliptic_descent", tier=4, allow_traps=False)
        if ch.params.get("mod") == 8:
            bsd_mod8.append(ch)
            break
    assert len(bsd_mod8) == 1

    store = ExperienceStore(tmp_path / "variety.db")
    reps = investigate_frontier_batch(
        store,
        [*sample_problems, *bsd_mod8],
        run_lean4=True,
        record_memory=True,
    )
    assert all(r.status == "PROVED" and r.lean4_verified for r in reps)

    # Verify coordinator thread recovers cleanly from transient _run_loop_tick errors
    # and never double-spawns concurrent 'autopilot_frontier' or 'autopilot_grad' tasks.
    db_path = tmp_path / "recover.db"
    rec_store = ExperienceStore(db_path)
    from math_whiz.investigator import ScientificInvestigator

    pid = rec_store.upsert_problem(
        canonical_sig="REC::SEED::1",
        equations=("x - 1 = 0",),
        source="seed:recover",
        sympy_stumper=False,
    )
    ScientificInvestigator(store=rec_store).investigate("x - 1 = 0", record_memory=True, problem_id=pid)
    coord = EngineCoordinator(
        db_path=db_path,
        checkpoints_dir=tmp_path / "ckpts",
        auto_pilot=False,
        parallel_workers=2,
    )
    calls = {"n": 0}
    orig_tick = coord._run_loop_tick

    def _flaky_tick() -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient sqlite backup hiccup")
        orig_tick()

    coord._run_loop_tick = _flaky_tick  # type: ignore[method-assign]
    coord.start()
    try:
        import time as _t

        deadline = _t.perf_counter() + 8.0
        while calls["n"] < 2 and _t.perf_counter() < deadline:
            _t.sleep(0.1)
        assert calls["n"] >= 2
        assert coord.get_status()["running"] is True
    finally:
        coord.stop(timeout=3.0)

    # Also verify an in-flight autopilot_frontier worker blocks spawning a duplicate discovery batch
    from concurrent.futures import Future, ThreadPoolExecutor

    coord_dup = EngineCoordinator(
        db_path=db_path,
        checkpoints_dir=tmp_path / "ckpts",
        auto_pilot=True,
        parallel_workers=2,
    )
    coord_dup._executor = ThreadPoolExecutor(max_workers=2)
    try:
        dummy_fut: Future[None] = Future()
        coord_dup._active_futures[dummy_fut] = {
            "label": "Auto-Frontier Queue",
            "kind": "autopilot_frontier",
            "started_at": 0.0,
            "job": None,
            "exclusive": False,
        }
        coord_dup._run_loop_tick()
        assert len(coord_dup._active_futures) == 1
        dummy_fut.set_result(None)
    finally:
        coord_dup._executor.shutdown(wait=False, cancel_futures=True)
        coord_dup._executor = None
