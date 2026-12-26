"""Tests for Layer 8 Curriculum Roadmap, Stage 8 Readiness Exam, Queue Autonomy, Engine, Web & CLI."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from math_whiz.cli import main as cli_main
from math_whiz.engine import EngineCoordinator
from math_whiz.evolution import compute_evolution_ladder
from math_whiz.lean_kernel import get_lean_status
from math_whiz.memory import ExperienceStore
from math_whiz.stage7_frontier import FRONTIER_DOMAINS
from math_whiz.stage8_curriculum import (
    CURATED_STAGE8_CURRICULUM,
    STAGE8_CURRICULUM_TRACKS,
    get_stage8_curriculum_status,
    import_lean_targets_from_text,
    run_stage8_queue_batch,
    run_stage8_readiness_exam,
    seed_stage8_curriculum_queue,
)
from math_whiz.web import create_app


def _seed_stages_1_to_7(store: ExperienceStore, tmp_path: Path) -> None:
    """Populate Stages 1-7 prerequisites using persisted metrics and verified records."""
    store.record_checkpoint(
        path=str(tmp_path / "stage7_brain.pt"),
        arena_score=15.5,
        solved_count=15,
        total_eval=16,
        promoted=True,
        notes="Stage 1-7 test seed",
        metrics={
            "r1_blend_solved": 15,
            "r1_blend_total": 16,
            "r1_pure_nn_solved": 15,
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

    for idx in range(26):
        store.upsert_theorem_run(
            canonical_sig=f"SEED8::S4::{idx}",
            title=f"Mathlib Seed {idx}",
            topic="Stage 4 Mathlib",
            statement=f"Mathlib theorem {idx}",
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
            contrastive_pairs=[{"chosen": "by nlinarith", "rejected": "sorry"}],
            source="stage4:seed",
            cycles_used=1,
            rung="stage4_mathlib",
            lean4_verified=True,
            lean4_code="import Mathlib\ntheorem seed : True := by trivial",
        )

    for idx in range(12):
        store.upsert_theorem_run(
            canonical_sig=f"SEED8::REPAIR::{idx}",
            title=f"Repair Seed {idx}",
            topic="Repair",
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

    idx = 0
    for dom in FRONTIER_DOMAINS:
        for k in range(2):
            store.upsert_frontier_conjecture(
                signature=f"SEED8::F7::{dom}::{k}",
                title=f"Frontier Seed {idx}",
                domain=dom,
                statement=f"Verified frontier lemma {idx}",
                status="PROVED",
                source_kind="stage7_reduction",
                proof_certificate="Verified",
                counterexamples=[],
                lean4_verified=True,
                lean4_code="import Mathlib\ntheorem f_seed : True := by trivial",
                lemma_dag=[{"id": "L1", "status": "PROVED"}],
            )
            idx += 1


def test_stage8_queue_seeding_import_and_priority(tmp_path: Path) -> None:
    """Verify idempotent Stage 8 seeding, multi-theorem .lean import, and open priority."""
    store = ExperienceStore(tmp_path / "queue.db")
    inserted = seed_stage8_curriculum_queue(store)
    assert inserted == len(CURATED_STAGE8_CURRICULUM)
    assert seed_stage8_curriculum_queue(store) == 0

    raw_lean = """
import Mathlib.Tactic

theorem ext_one (a b : ℝ) : 2 * a * b ≤ a ^ 2 + b ^ 2 := by sorry

theorem ext_two (x : ℝ) : 0 ≤ x ^ 2 + 1 := by sorry
"""
    ids = import_lean_targets_from_text(store, raw_lean, domain="navier_stokes", is_external_open=True)
    assert len(ids) == 2
    # Importing same declarations again dedupes cleanly
    ids2 = import_lean_targets_from_text(store, raw_lean, domain="navier_stokes", is_external_open=True)
    assert ids2 == ids

    top = store.fetch_stage8_queue(status="QUEUED", limit=3)
    assert top[0]["is_external_open"] is True
    assert top[1]["is_external_open"] is True
    assert top[2]["is_external_open"] is False

    stats = store.get_stage8_queue_stats()
    assert stats["external_open_queued"] == 2
    assert stats["total"] == len(CURATED_STAGE8_CURRICULUM) + 2


def test_stage8_drill_honesty_vs_external_promotion(tmp_path: Path) -> None:
    """Curated drills must NOT unlock Stage 8; genuine external open Lean proofs MUST unlock it."""
    assert get_lean_status(refresh=True)["mathlib_available"] is True

    store = ExperienceStore(tmp_path / "honesty.db")
    _seed_stages_1_to_7(store, tmp_path)
    assert compute_evolution_ladder(store)["highest_verified_stage"] == 7

    drill = run_stage8_queue_batch(store, limit=2, run_lean4=True, seed_if_empty=True)
    assert drill["attempted"] == 2
    assert drill["proved"] == 2
    assert drill["open_submitted"] == 0
    assert compute_evolution_ladder(store)["highest_verified_stage"] == 7

    ext_ids = import_lean_targets_from_text(
        store,
        "import Mathlib.Tactic\n\ntheorem ext_sym3_stage8 (a b c : ℝ) : 3 * (a * b + b * c + c * a) ≤ (a + b + c) ^ 2 := by sorry",
        title_prefix="External Open",
        domain="open_research",
        is_external_open=True,
    )
    assert len(ext_ids) == 1

    ext_run = run_stage8_queue_batch(store, limit=1, run_lean4=True, seed_if_empty=False)
    assert ext_run["attempted"] == 1
    assert ext_run["proved"] == 1
    assert ext_run["open_submitted"] == 1
    assert compute_evolution_ladder(store)["highest_verified_stage"] == 8


def test_stage8_readiness_exam_lean_traps_and_llm_gate(tmp_path: Path, monkeypatch) -> None:
    """Verify full Stage 8 Readiness Exam passes formal stack + traps cleanly & flags missing LLM."""
    assert get_lean_status(refresh=True)["mathlib_available"] is True

    store = ExperienceStore(tmp_path / "exam.db")
    _seed_stages_1_to_7(store, tmp_path)
    monkeypatch.delenv("MATH_WHIZ_LLM_URL", raising=False)
    monkeypatch.delenv("MATH_WHIZ_LLM_MODEL", raising=False)

    exam = run_stage8_readiness_exam(store, run_lean4=True, record=True)
    assert exam["part1_lean"]["total"] == 10
    assert exam["part1_lean"]["passed"] == 10, [x for x in exam["part1_lean"]["items"] if not x["passed"]]
    assert exam["part2_english"]["total"] == 4
    assert exam["part2_english"]["passed"] == 4, [x for x in exam["part2_english"]["items"] if not x["passed"]]
    assert exam["formal_stack_ready"] is True
    assert exam["llm_configured"] is False
    assert exam["open_discovery_ready"] is False

    tiers = store.get_curriculum_tiers()
    assert tiers["stage8_ready"]["tier"] == 5

    # Now simulate connecting an Ollama / OpenAI-compatible proposer endpoint
    monkeypatch.setenv("MATH_WHIZ_LLM_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("MATH_WHIZ_LLM_MODEL", "qwen2.5-math:7b")
    exam_llm = run_stage8_readiness_exam(store, run_lean4=False, record=False)
    assert exam_llm["llm_configured"] is True
    assert exam_llm["open_discovery_ready"] is True


def test_stage8_engine_web_and_cli_integration(tmp_path: Path, capsys) -> None:
    """Verify EngineCoordinator steering/interrupt, FastAPI routes, and CLI subcommands."""
    db_path = tmp_path / "integration.db"
    ckpt_dir = tmp_path / "ckpts"
    store = ExperienceStore(db_path)
    _seed_stages_1_to_7(store, tmp_path)
    seed_stage8_curriculum_queue(store)

    # 1. Engine steering + interrupt
    eng = EngineCoordinator(
        db_path=db_path,
        checkpoints_dir=ckpt_dir,
        auto_pilot=False,
        parallel_workers=1,
    )
    import_lean_targets_from_text(
        store,
        "import Mathlib.Tactic\n\ntheorem ext_q_prio (x : ℝ) : 0 ≤ x ^ 2 := by sorry",
        is_external_open=True,
    )
    mode, reason, summary = eng._choose_curriculum_mode(store, cycle_idx=0)
    assert "stage8_queue" in summary
    assert mode == "stage8_drill", f"Expected stage8_drill when external open target queued, got {mode} ({reason})"

    eng.start()
    try:
        job_info = eng.submit_interrupt("stage8_drill", {"limit": 1, "run_lean4": False})
        deadline = time.time() + 10.0
        job = None
        while time.time() < deadline:
            job = eng.get_job(job_info["job_id"])
            if job and job["status"] in ("DONE", "ERROR"):
                break
            time.sleep(0.05)
        assert job is not None and job["status"] == "DONE"
        assert job["result"]["attempted"] == 1
    finally:
        eng.stop()

    # 2. Web API & UI HTML
    app = create_app(db_path=db_path, checkpoints_dir=ckpt_dir, start_engine=False)
    with TestClient(app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "Layer 8 Curriculum Roadmap" in r_html.text
        assert "Run Stage 8 Readiness Exam" in r_html.text

        r_cur = client.get("/api/stage8/curriculum")
        assert r_cur.status_code == 200
        j_cur = r_cur.json()
        assert len(j_cur["tracks"]) == len(STAGE8_CURRICULUM_TRACKS)
        assert j_cur["queue_stats"]["total"] >= len(CURATED_STAGE8_CURRICULUM)

        r_bad = client.post("/api/stage8/enqueue", json={"lean_text": "not a theorem declaration at all"})
        assert r_bad.status_code == 422

        r_add = client.post(
            "/api/stage8/enqueue",
            json={
                "lean_text": "import Mathlib.Tactic\n\ntheorem web_s8_one (a b : ℝ) : a ^ 2 + b ^ 2 ≥ 0 := by sorry",
                "domain": "yang_mills",
                "is_external_open": True,
            },
        )
        assert r_add.status_code == 200
        assert r_add.json()["queued_count"] == 1

        r_pack = client.post("/api/stage8/load-pack")
        assert r_pack.status_code == 200
        j_pack = r_pack.json()
        assert j_pack["loaded"] is True
        assert j_pack["parsed_count"] == 38
        assert j_pack["queue_stats"]["external_open_queued"] >= 27
        assert "Load Millennium-Bridge Pack" in r_html.text

        r_ex = client.post("/api/stage8/readiness-exam?run_lean4=false&record=false")
        assert r_ex.status_code == 200
        assert r_ex.json()["part2_english"]["passed"] == 4

        r_dr = client.post("/api/stage8/drill", json={"limit": 1, "run_lean4": False})
        assert r_dr.status_code == 200
        assert r_dr.json()["attempted"] == 1

    # 3. CLI commands
    lean_file = tmp_path / "cli_open.lean"
    lean_file.write_text("import Mathlib.Tactic\n\ntheorem cli_s8_t (n : Nat) : 0 ≤ n := by sorry\n", encoding="utf-8")

    rc_add = cli_main(["--db", str(db_path), "stage8-add", str(lean_file), "--domain", "bsd"])
    assert rc_add == 0

    rc_road = cli_main(["--db", str(db_path), "stage8-roadmap"])
    assert rc_road == 0

    rc_exam = cli_main(["--db", str(db_path), "stage8-exam", "--no-lean4"])
    assert rc_exam == 0

    out = capsys.readouterr().out
    assert "Stage 8 Curriculum Roadmap" in out
    assert "Stage 8 Readiness Exam" in out


def test_millennium_bridge_pack_loader_and_upgraded_tactics(tmp_path: Path) -> None:
    """Verify multi-line pack metadata parsing, deferred requeue, RAG + subgoals, and 5 new domains."""
    from math_whiz.lean_prover import prove_lean_theorem, retrieve_similar_lean_proofs
    from math_whiz.stage8_curriculum import load_external_problem_pack

    store = ExperienceStore(tmp_path / "pack.db")
    old_id = store.enqueue_stage8_target(
        signature="DEFERRED::OLD::1",
        title="Deferred Pell Mod 4",
        track="open_conjecture_queue",
        domain="bsd",
        difficulty=5,
        statement="(x^2 - 3*y^2) % 4 != 3",
        lean_target="import Mathlib.Tactic\n\ntheorem old_def (x y : ℤ) : (x ^ 2 - 3 * y ^ 2) % 4 ≠ 3 := by sorry",
        is_external_open=True,
    )
    store.update_stage8_target(old_id, status="DEFERRED", error_summary="prior miss")
    assert store.get_stage8_queue_stats()["external_open_queued"] == 0

    res = load_external_problem_pack(store, retry_deferred=True)
    assert res["loaded"] is True
    assert res["parsed_count"] == 38
    assert res["requeued_deferred"] == 1
    assert res["queue_stats"]["external_open_queued"] == 39

    # Verify full multi-line statement was captured cleanly (not truncated to signature line)
    items = store.fetch_stage8_queue(status="QUEUED", limit=40)
    nesbitt = next(it for it in items if "Nesbitt" in it["title"])
    assert "a / (b + c)" in nesbitt["statement"]

    # Verify upgraded Lean 4 tactics across Pack 1 + Pack 2 domains
    p_young = prove_lean_theorem(
        next(it for it in items if "Young" in it["title"])["lean_target"],
        store=store,
        timeout_s=45.0,
    )
    assert p_young.proved is True

    p_pell = prove_lean_theorem(
        next(it for it in items if "Pell" in it["title"])["lean_target"],
        store=store,
        timeout_s=45.0,
    )
    assert p_pell.proved is True

    p_cs = prove_lean_theorem(
        next(it for it in items if "Finite Sum Cauchy-Schwarz" in it["title"])["lean_target"],
        store=store,
        timeout_s=45.0,
    )
    assert p_cs.proved is True

    p_gram = prove_lean_theorem(
        next(it for it in items if "Gram Matrix Trace" in it["title"])["lean_target"],
        store=store,
        timeout_s=45.0,
    )
    assert p_gram.proved is True

    # Phase A: RAG proof memory retrieves newly proved theorems & recursive subgoal rescues stepped proofs
    hits = retrieve_similar_lean_proofs(
        store,
        "theorem new_zmod_conjecture (a b : ℤ) : (a ^ 2 - 3 * b ^ 2) % 4 ≠ 3 := by",
        limit=3,
    )
    assert len(hits) >= 1
    hits_cs = retrieve_similar_lean_proofs(
        store,
        "theorem new_finset_cs {ι : Type*} (s : Finset ι) (u v : ι → ℝ) : (∑ i ∈ s, u i * v i) ^ 2 ≤ (∑ i ∈ s, u i ^ 2) * (∑ i ∈ s, v i ^ 2) := by",
        limit=3,
    )
    assert len(hits_cs) >= 1

    class _SubProposer:
        def propose_tactics(self, header, *, retrieved_lemmas=(), retrieved_proofs=(), prior_error=None):
            return ()

        def propose_subgoals(self, header, *, retrieved_lemmas=(), retrieved_proofs=(), prior_error=None):
            return (("0 ≤ (x - 1) ^ 2", "  linarith [h_sub]"),)

    sub_res = prove_lean_theorem(
        "import Mathlib.Tactic\n\ntheorem sub_chain_test (x : ℝ) : 0 ≤ x ^ 2 - 2 * x + 1 := by sorry",
        store=store,
        proposer=_SubProposer(),
        timeout_s=45.0,
        record_memory=False,
    )
    assert sub_res.proved is True
    assert "subgoal" in str(sub_res.winning_label or "")

    # Frontier Pack 3 + Cholesky SOS + 2-Step Recurrence + Limits/Series/Calculus
    p_skew = prove_lean_theorem(
        "import Mathlib.Tactic\n\ntheorem p_skew24 (a b : ℝ) : 6 * a * b ≤ a ^ 2 + 9 * b ^ 2 := by sorry",
        store=store,
        timeout_s=45.0,
    )
    assert p_skew.proved is True
    assert p_skew.winning_label == "cholesky_sos_nlinarith"

    p_ym3 = prove_lean_theorem(
        next(it for it in items if "4-Variable Lattice Gauge Spectral Mass Gap" in it["title"])["lean_target"],
        store=store,
        timeout_s=45.0,
    )
    assert p_ym3.proved is True
    assert p_ym3.winning_label == "cholesky_sos_nlinarith"

    p_rec = prove_lean_theorem(
        "import Mathlib.Tactic\n\ndef recSeqT : Nat → Int\n  | 0 => 2\n  | 1 => 11\n  | k + 2 => (11 : Int) * recSeqT (k + 1) + (-30 : Int) * recSeqT k\n\ntheorem rec_closed_t (n : Nat) : recSeqT n = ((5 : Int) ^ n) + ((6 : Int) ^ n) := by sorry",
        store=store,
        timeout_s=45.0,
    )
    assert p_rec.proved is True
    assert "two_step" in str(p_rec.winning_label or "")

    for pack3_title in (
        "Asymptotic Dissipation Scaling Limit",
        "Scaled Geometric L-Series HasSum Evaluation",
        "Coupled Two-Mode Fourier Energy Tsum",
        "Exponential Damping Mode Derivative Law",
        "Complex Entire Zeta-Kernel Differentiability",
    ):
        p3 = prove_lean_theorem(
            next(it for it in items if pack3_title in it["title"])["lean_target"],
            store=store,
            timeout_s=60.0,
        )
        assert p3.proved is True, f"Pack 3 theorem failed: {pack3_title} -> {p3.error_summary}"


def test_stage8_deferred_bridge_remediation_screens_false_and_enqueues_valid(tmp_path: Path, monkeypatch) -> None:
    """Deferred Stage 8 theorems spawn verified simpler stepping-stone bridge lemmas."""
    from math_whiz import stage8_curriculum as sc

    db_path = tmp_path / "bridges.db"
    store = ExperienceStore(db_path)
    parent_id = store.enqueue_stage8_target(
        signature="PARENT_HARD_1",
        title="Hard Algebraic Inequality",
        track="putnam_algebra",
        domain="algebra_ineq",
        difficulty=5,
        statement="0 <= (a - b)^2 + (b - c)^2",
        lean_target="import Mathlib.Tactic\n\ntheorem parent_hard (a b c : ℝ) : 0 ≤ (a - b) ^ 2 + (b - c) ^ 2 := by sorry",
        source="llm_proposer:test",
    )
    store.update_stage8_target(parent_id, status="DEFERRED", error_summary="unsolved goal")

    monkeypatch.setattr(
        sc,
        "call_stage8_researcher_json",
        lambda *_args, **_kwargs: (
            {
                "bridges": [
                    {
                        "title": "Valid Nonnegative Square Helper",
                        "domain": "algebra_ineq",
                        "difficulty": 2,
                        "lean_target": "import Mathlib.Tactic\n\ntheorem bridge_sq_valid (x : ℝ) : 0 ≤ x ^ 2 := by sorry",
                    },
                    {
                        "title": "False Helper Rejected",
                        "domain": "algebra_ineq",
                        "difficulty": 2,
                        "lean_target": "import Mathlib.Tactic\n\ntheorem bridge_false_claim (x : ℝ) : x ^ 2 ≤ x := by sorry",
                    },
                ]
            },
            "qwen2.5-coder:32b",
        ),
    )

    rem = sc.remediate_deferred_stage8_targets(store, max_parents=1, max_bridges_per_parent=2)
    assert rem["parents_checked"] == 1
    assert rem["bridges_spawned"] == 1
    queued = store.fetch_stage8_queue(status="QUEUED", limit=10)
    assert len(queued) == 1
    assert queued[0]["source"] == f"stage8_bridge:{parent_id}"
    assert queued[0]["difficulty"] <= 4
    assert "Valid Nonnegative Square Helper" in queued[0]["title"]

    # Idempotent: does not re-spawn bridges for an already-bridged parent
    rem2 = sc.remediate_deferred_stage8_targets(store, max_parents=1, max_bridges_per_parent=2)
    assert rem2["bridges_spawned"] == 0


def test_stage8_deferred_bridge_remediation_accepts_single_top_level_dict(tmp_path: Path, monkeypatch) -> None:
    """Single top-level dict bridge responses from 32B must still enqueue valid bridges."""
    from math_whiz import stage8_curriculum as sc

    db_path = tmp_path / "bridges_single_dict.db"
    store = ExperienceStore(db_path)
    parent_id = store.enqueue_stage8_target(
        signature="PARENT_HARD_DICT_1",
        title="Hard Algebraic Inequality Dict",
        track="putnam_algebra",
        domain="algebra_ineq",
        difficulty=5,
        statement="0 <= x^2 + y^2",
        lean_target="import Mathlib.Tactic\n\ntheorem parent_hard_dict (x y : ℝ) : 0 ≤ x ^ 2 + y ^ 2 := by sorry",
        source="llm_proposer:test",
    )
    store.update_stage8_target(parent_id, status="DEFERRED", error_summary="unsolved goal")

    monkeypatch.setattr(
        sc,
        "call_stage8_researcher_json",
        lambda *_args, **_kwargs: (
            {
                "title": "Single Dict Valid Helper",
                "domain": "algebra_ineq",
                "difficulty": 2,
                "lean_target": "import Mathlib.Tactic\n\ntheorem bridge_single_dict_valid (x : ℝ) : 0 ≤ x ^ 2 := by sorry",
            },
            "qwen2.5-coder:32b",
        ),
    )

    rem = sc.remediate_deferred_stage8_targets(store, max_parents=1, max_bridges_per_parent=2)
    assert rem["parents_checked"] == 1
    assert rem["bridges_spawned"] == 1
    queued = store.fetch_stage8_queue(status="QUEUED", limit=10)
    assert len(queued) == 1
    assert queued[0]["source"] == f"stage8_bridge:{parent_id}"
    assert "Single Dict Valid Helper" in queued[0]["title"]
