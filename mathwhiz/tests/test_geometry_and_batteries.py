"""Tests for Geometry learning loop, Translator geometry rules, 5-Pillar Geometry Lab, Olympiad Battery & AutoPilot wiring."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from math_whiz.cli import main as cli_main
from math_whiz.distill import build_distillation_bundle
from math_whiz.engine import EngineCoordinator
from math_whiz.geometry_lab import run_geometry_battery_session
from math_whiz.lean_prover import _learned_proof_memory_tactics, prove_lean_theorem, retrieve_similar_lean_proofs
from math_whiz.llm_export import export_llm_finetune_bundle
from math_whiz.memory import ExperienceStore
from math_whiz.olympiad_battery import run_olympiad_battery_session
from math_whiz.stage8_curriculum import import_lean_targets_from_text, run_stage8_queue_batch
from math_whiz.translator import translate_and_solve
from math_whiz.web import create_app
from tests.test_stage8_curriculum_and_readiness import _seed_stages_1_to_7


def test_geometry_learning_memory_replay_export_and_distill(tmp_path: Path) -> None:
    """Verify proved Geometry theorems stay in RAG memory, replay tactics, and export to SFT/Distill."""
    store = ExperienceStore(tmp_path / "geom_mem.db")

    # 1. Seed a proved EuclideanGeometry theorem into stage8_queue, then bury it under 80 algebra theorems
    src_geom = (
        "import Mathlib\n\n"
        "open EuclideanGeometry\n\n"
        "theorem mem_geom_pyth {V P : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] "
        "[MetricSpace P] [NormedAddTorsor V P] {p₁ p₂ p₃ : P} "
        "(h : ∠ p₁ p₂ p₃ = Real.pi / 2) : "
        "dist p₁ p₃ ^ 2 = dist p₁ p₂ ^ 2 + dist p₂ p₃ ^ 2 := by\n"
        "  simpa [sq, dist_comm] using (EuclideanGeometry.dist_sq_eq_dist_sq_add_dist_sq_iff_angle_eq_pi_div_two _ _ _).mpr h\n"
    )
    gid = store.enqueue_stage8_target(
        signature="MEM::GEOM::PYTH",
        title="Geometry: mem_geom_pyth",
        track="euclidean_geometry",
        domain="euclidean_geometry",
        difficulty=4,
        statement="right angle pythagoras",
        lean_target=src_geom.replace("simpa", "sorry --"),
        is_external_open=True,
        source="pack:stage8_geometry_v6.lean",
    )
    store.update_stage8_target(
        gid,
        status="PROVED",
        proof_code=src_geom,
        winning_tactic="euclid_pythag_right",
    )
    for k in range(85):
        aid = store.enqueue_stage8_target(
            signature=f"MEM::ALG::{k}",
            title=f"Alg {k}",
            track="putnam_algebra",
            domain="algebra_ineq",
            difficulty=3,
            statement=f"(x : ℝ) : 0 <= x^2 + {k}",
            lean_target=f"import Mathlib.Tactic\n\ntheorem mem_alg_{k} (x : ℝ) : 0 ≤ x ^ 2 + {k} := by sorry",
            is_external_open=True,
            source="comp9:minif2f",
        )
        store.update_stage8_target(
            aid,
            status="PROVED",
            proof_code=f"import Mathlib.Tactic\n\ntheorem mem_alg_{k} (x : ℝ) : 0 ≤ x ^ 2 + {k} := by\n  positivity\n",
            winning_tactic="positivity",
        )

    # Also seed a second proved geometry theorem so _build_conjecture_examples pairs >=2 items cleanly
    coord_thm = (
        "import Mathlib\n\n"
        "theorem mem_coord_dist (x y : EuclideanSpace ℝ (Fin 2)) : "
        "dist x y ^ 2 = (x 0 - y 0) ^ 2 + (x 1 - y 1) ^ 2 := by sorry"
    )
    pres = prove_lean_theorem(coord_thm, store=store, timeout_s=45.0, record_memory=True)
    assert pres.proved is True
    runs = store.list_theorem_runs(status="PROVED", limit=10)
    assert any(r["topic"] == "Lean 4 Geometry" and r["source"] == "lean_prover:geometry" for r in runs)

    # 2. RAG proof memory STILL retrieves mem_geom_pyth despite >60 newer algebra proofs, & replays tactics
    new_hdr = (
        "open EuclideanGeometry\n"
        "theorem query_pyth {V P : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] "
        "[MetricSpace P] [NormedAddTorsor V P] {a b c : P} (h : ∠ a b c = Real.pi / 2) : "
        "dist a c ^ 2 = dist a b ^ 2 + dist b c ^ 2 := by"
    )
    sims = retrieve_similar_lean_proofs(store, new_hdr, limit=3)
    assert any("EuclideanGeometry.dist_sq_eq_dist_sq_add_dist_sq_iff_angle_eq_pi_div_two" in code for _s, code in sims)
    replayed = _learned_proof_memory_tactics(store, new_hdr, limit=3)
    assert any("EuclideanGeometry.dist_sq_eq_dist_sq_add_dist_sq_iff_angle_eq_pi_div_two" in tac for _lbl, tac in replayed)

    # 3. Export SFT/DPO & 3-task GGUF distillation preserve euclidean_geometry & open EuclideanGeometry
    ft_dir = tmp_path / "finetune"
    exp = export_llm_finetune_bundle(store, out_dir=ft_dir)
    assert exp["stage8_exported"] >= 80
    assert exp["geometry_sft_count"] >= 1
    sft_txt = (ft_dir / "math_whiz_sft_all.jsonl").read_text(encoding="utf-8")
    assert "mem_geom_pyth" in sft_txt and "euclidean_geometry" in sft_txt

    dist_res = build_distillation_bundle(store, out_dir=ft_dir / "distill")
    assert dist_res["task_counts"]["conjecture"] >= 1
    all_distill = (
        (ft_dir / "distill" / "distill_sft_train.jsonl").read_text(encoding="utf-8")
        + "\n"
        + (ft_dir / "distill" / "distill_sft_eval.jsonl").read_text(encoding="utf-8")
    )
    assert "open EuclideanGeometry" in all_distill
    assert "euclidean_geometry" in all_distill


def test_translator_geometry_word_problems_and_track_rotation(tmp_path: Path) -> None:
    """Verify English geometry autoformalization & round-robin track rotation preventing geometry starvation."""
    cases = [
        ("A right triangle has legs 5 and x and hypotenuse 13. Find x.", "12"),
        ("Find the distance between (1, 2) and (4, 6).", "5"),
        ("The perimeter of a rectangle is 20 and its area is 24. Find l.", "6, 4"),
        ("The angles of a triangle are x, 2*x, and 60 degrees. Find x.", "40"),
        ("Two complementary angles are x and x + 10. Find x.", "40"),
    ]
    for prompt, expected in cases:
        res = translate_and_solve(prompt, run_lean4=False)
        assert res.status == "VERIFIED", f"Failed prompt={prompt}: {res.details}"
        assert res.final_answer == expected, f"Prompt={prompt} got {res.final_answer}, expected {expected}"
        assert res.consistency_ok is True

    # Track rotation picks queued euclidean_geometry right alongside earlier D3 algebra rows
    store = ExperienceStore(tmp_path / "rot.db")
    for k in range(5):
        import_lean_targets_from_text(
            store,
            f"import Mathlib.Tactic\n\ntheorem rot_alg_{k} (x : ℝ) : 0 ≤ x ^ 2 + {k} := by sorry",
            title_prefix="CompMix",
            domain="algebra_ineq",
            track="putnam_algebra",
            difficulty=3,
            is_external_open=True,
            source="comp9:minif2f",
        )
    import_lean_targets_from_text(
        store,
        "import Mathlib\n\ntheorem rot_geom_0 (x y : EuclideanSpace ℝ (Fin 2)) : dist x y ^ 2 = (x 0 - y 0) ^ 2 + (x 1 - y 1) ^ 2 := by sorry",
        title_prefix="Geometry",
        domain="euclidean_geometry",
        track="euclidean_geometry",
        difficulty=4,
        is_external_open=True,
        source="pack:stage8_geometry_v6.lean",
    )
    rot_res = run_stage8_queue_batch(store, limit=2, run_lean4=False, seed_if_empty=False, rotate_tracks=True)
    tracks_picked = {it["track"] for it in rot_res["items"]}
    assert tracks_picked == {"euclidean_geometry", "putnam_algebra"}


def test_geometry_battery_olympiad_battery_autopilot_ui_and_cli(tmp_path: Path, capsys) -> None:
    """Verify 5-pillar Geometry Battery, Olympiad Battery, AutoPilot cycle rotation, Web API, UI & CLI."""
    db_path = tmp_path / "bat.db"
    ckpt_dir = tmp_path / "ckpts"
    store = ExperienceStore(db_path)
    _seed_stages_1_to_7(store, tmp_path)

    # 1. Run real 5-Pillar Geometry Battery (including live Lean 4 theorems, Rung 1, traps, translation, bridge)
    g_res = run_geometry_battery_session(
        store,
        count=2,
        seed=7,
        run_lean4=True,
        checkpoints_dir=ckpt_dir,
    )
    assert g_res["coord_verified"] >= 1
    assert g_res["ineq_proved"] >= 1
    assert g_res["traps_refuted"] >= 1
    assert g_res["lean_proved"] >= 1
    assert g_res["translated_ok"] >= 1
    assert g_res["bridge_proved"] == 1
    stats_after_g = store.get_stats()
    assert stats_after_g["training_traces"] > 0
    assert stats_after_g["traps_caught"] >= 1
    assert stats_after_g["solved_patterns"] >= 1

    # 2. Run 4-Pillar Olympiad Battery + SFT/DPO Distill Sync
    o_res = run_olympiad_battery_session(
        store,
        count=2,
        seed=7,
        run_lean4=True,
        checkpoints_dir=ckpt_dir,
        export_distill=True,
        finetune_dir=tmp_path / "finetune",
    )
    assert o_res["nt_completed"] >= 1
    assert o_res["analysis_proved"] >= 1
    assert o_res["traps_refuted"] >= 1
    assert o_res["lean_proved"] >= 1
    assert o_res["distill_sync"]["sft_count"] > 0

    # 3. AutoPilot mode rotation with stage8_open > 0: cycles 0..3 -> stage8_drill, 4 -> geometry_lab, 5 -> olympiad_battery
    import_lean_targets_from_text(
        store,
        "import Mathlib.Tactic\n\ntheorem auto_open_0 (x : ℝ) : 0 ≤ x ^ 2 := by sorry",
        domain="euclidean_geometry",
        track="euclidean_geometry",
        difficulty=3,
        is_external_open=True,
        source="pack:stage8_geometry_v6.lean",
    )
    eng = EngineCoordinator(db_path=db_path, checkpoints_dir=ckpt_dir, auto_pilot=False, parallel_workers=1)
    assert eng._choose_curriculum_mode(store, cycle_idx=0)[0] == "stage8_drill"
    assert eng._choose_curriculum_mode(store, cycle_idx=1)[0] == "stage8_drill"
    assert eng._choose_curriculum_mode(store, cycle_idx=2)[0] == "stage8_drill"
    assert eng._choose_curriculum_mode(store, cycle_idx=3)[0] == "stage8_drill"
    assert eng._choose_curriculum_mode(store, cycle_idx=4)[0] == "geometry_lab"
    assert eng._choose_curriculum_mode(store, cycle_idx=5)[0] == "olympiad_battery"

    eng.start()
    try:
        for kind in ("geometry_lab", "olympiad_battery"):
            h = eng.submit_interrupt(kind, {"count": 1, "run_lean4": False})
            deadline = time.time() + 20.0
            job = None
            while time.time() < deadline:
                job = eng.get_job(h["job_id"])
                if job and job["status"] in ("DONE", "ERROR"):
                    break
                time.sleep(0.05)
            assert job is not None and job["status"] == "DONE", f"{kind} job failed: {job}"
            assert job["result"]["total_completed"] >= 2
    finally:
        eng.stop()

    # 4. Web API routes, /api/progress telemetry & UI controls
    app = create_app(db_path=db_path, checkpoints_dir=ckpt_dir, start_engine=False)
    with TestClient(app) as client:
        html = client.get("/").text
        for needle in (
            "runGeometryBatteryUI",
            "runOlympiadBatteryUI",
            "Run Geometry Battery",
            "Run Olympiad Battery",
            "Geometry Learning &amp; Auto-Batteries",
        ):
            assert needle in html, f"Missing UI battery control: {needle}"

        r_g = client.post("/api/geometry/battery", json={"count": 1, "run_lean4": False})
        assert r_g.status_code == 200 and r_g.json()["total_completed"] >= 2

        r_o = client.post("/api/olympiad/battery", json={"count": 1, "run_lean4": False, "export_distill": False})
        assert r_o.status_code == 200 and r_o.json()["total_completed"] >= 2

        r_prog = client.get("/api/progress").json()
        gl = r_prog["evolution"]["level9_grind"]["geometry_learning"]
        assert gl["dynamic_proved"] >= 1
        assert gl["traps_refuted"] >= 1
        assert gl["bridges_proved"] >= 1
        assert gl["auto_rotate"] is True

    # 5. CLI subcommands
    assert cli_main(["--db", str(db_path), "--checkpoints", str(ckpt_dir), "geometry-battery", "--count", "1", "--no-lean4"]) == 0
    assert "Geometry 5-Pillar Mastery Battery" in capsys.readouterr().out
    assert cli_main(["--db", str(db_path), "--checkpoints", str(ckpt_dir), "olympiad-battery", "--count", "1", "--no-lean4", "--no-distill"]) == 0
    assert "Olympiad Cross-Domain Battery" in capsys.readouterr().out


def test_autopilot_parallel_stage8_fanout_and_config_persistence(tmp_path: Path, monkeypatch) -> None:
    """Verify AutoPilot fills all configured N worker slots concurrently on Stage 8 items and saves config."""
    import threading
    from math_whiz import engine as engine_mod
    from math_whiz.engine import load_saved_engine_config

    db_path = tmp_path / "fanout.db"
    ckpt_dir = tmp_path / "ckpts"
    store = ExperienceStore(db_path)
    _seed_stages_1_to_7(store, tmp_path)

    for k in range(8):
        import_lean_targets_from_text(
            store,
            f"import Mathlib.Tactic\n\ntheorem fan_s8_{k} (x : ℝ) : 0 ≤ x ^ 2 + {k} := by sorry",
            title_prefix="FanOut",
            domain="euclidean_geometry" if k % 2 == 0 else "algebra_ineq",
            track="euclidean_geometry" if k % 2 == 0 else "putnam_algebra",
            difficulty=3,
            is_external_open=True,
            source="pack:fanout_test",
        )

    eng = EngineCoordinator(db_path=db_path, checkpoints_dir=ckpt_dir, auto_pilot=True, parallel_workers=4, finetune_threads=6)
    st_saved = eng.update_config(parallel_workers=5, finetune_threads=8)
    assert st_saved["parallel_workers"] == 5
    saved = load_saved_engine_config(db_path)
    assert saved["parallel_workers"] == 5 and saved["finetune_threads"] == 8

    # Hold concurrent Stage 8 workers in flight briefly via a barrier so active_worker_count reaches >=4
    barrier = threading.Barrier(4, timeout=5.0)
    seen_ids: set[int] = set()
    seen_lock = threading.Lock()
    peak_active = [0]

    def _fake_single(s_inst: ExperienceStore, it: dict, *, run_lean4: bool = True) -> dict:
        sid = int(it["id"])
        with seen_lock:
            seen_ids.add(sid)
        try:
            barrier.wait()
        except Exception:
            pass
        s_inst.update_stage8_target(sid, status="PROVED", winning_tactic="positivity", proof_code="ok")
        return {"id": sid, "title": it["title"], "track": it["track"], "status": "PROVED", "tactic": "positivity", "proved": True, "deferred": False, "open_submitted": False}

    monkeypatch.setattr(engine_mod, "run_stage8_single_target", _fake_single)
    # Keep Auto-Sleep off during this short fan-out assertion
    monkeypatch.setattr(eng, "_compute_lesson_cadence", lambda s, stats=None: {"stage_level": 8, "effective_cooldown_sec": 3600.0, "effective_threshold": 9999, "sleep_due": False, "reason": "test"})

    eng.start()
    try:
        deadline = time.time() + 8.0
        while time.time() < deadline:
            cur = eng.get_status()
            peak_active[0] = max(peak_active[0], int(cur["active_worker_count"]))
            if len(seen_ids) >= 5 and int(cur["session_completed"]) >= 5:
                break
            time.sleep(0.05)
    finally:
        eng.stop()

    assert peak_active[0] >= 4, f"Expected >=4 concurrent Stage 8 workers, peak was {peak_active[0]}"
    assert len(seen_ids) >= 5


def test_advanced_geometry_v7_pack_translator_synth_ui_and_cli(tmp_path: Path, capsys) -> None:
    """Verify Geometry Pack v7 (Ptolemy, Inversion, Tangency, Similarity, Nine-Point, Cauchy-Schwarz),
    synthetic v7 families, new Translator word-problem rules, API/UI wiring, and CLI `--load-geometry-v7`.
    """
    from math_whiz.stage8_curriculum import load_advanced_geometry_pack, load_stage9_research_packs
    from math_whiz.stage8_researcher import passes_numerical_falsifier

    # 1. Translator new geometry rules (tangent-radius, regular/convex polygon angle sum, similar triangles)
    t_cases = [
        ("A tangent to a circle of radius 5 from a point at distance 13 from the center. Find tangent length t.", "12"),
        ("Each interior angle of a regular 8-sided polygon is x. Find x.", "135"),
        ("Find the sum of the interior angles of a convex 7-gon.", "900"),
        ("Two similar triangles have sides 3 and 5 correspond to 12 and x. Find x.", "20"),
    ]
    for prompt, expected in t_cases:
        tres = translate_and_solve(prompt, run_lean4=False)
        assert tres.status == "VERIFIED", f"Failed prompt={prompt}: {tres.details}"
        assert tres.final_answer == expected, f"Prompt={prompt} got {tres.final_answer}, expected {expected}"
        assert tres.consistency_ok is True

    # 2. Synthetic 2D Cauchy-Schwarz & Polarization pass 2ms numerical falsifier and prove in Lean 4
    cs_thm = (
        "import Mathlib\n\n"
        "theorem synth_cs2_test (x y : EuclideanSpace ℝ (Fin 2)) : "
        "3 * (x 0 * y 0 + x 1 * y 1) ^ 2 ≤ 3 * (‖x‖ ^ 2 * ‖y‖ ^ 2) := by sorry"
    )
    pol_thm = (
        "import Mathlib\n\n"
        "theorem synth_polar2_test (x y : EuclideanSpace ℝ (Fin 2)) : "
        "2 * (‖x + y‖ ^ 2 - ‖x - y‖ ^ 2) = 8 * (x 0 * y 0 + x 1 * y 1) := by sorry"
    )
    for lean_src in (cs_thm, pol_thm):
        ok_f, reason = passes_numerical_falsifier(lean_src, trials=15, seed=11)
        assert ok_f is True, f"2ms falsifier rejected valid theorem: {reason}"
        pres = prove_lean_theorem(lean_src, timeout_s=45.0, allow_pass1_heuristics=True, record_memory=False)
        assert pres.proved is True, f"Pass-1 failed for {lean_src}: {pres.error_summary}"

    # 3. Default Stage 9 loader remains unchanged (40 items); v7 loader imports all 20 theorems
    db_s9 = tmp_path / "s9.db"
    s9_res = load_stage9_research_packs(ExperienceStore(db_s9), include_blind_competition=True, retry_deferred=False)
    assert s9_res["parsed_count"] == 40

    db_path = tmp_path / "geom_v7.db"
    ckpt_dir = tmp_path / "ckpts"
    store = ExperienceStore(db_path)
    _seed_stages_1_to_7(store, tmp_path)

    v7_res = load_advanced_geometry_pack(store, retry_deferred=True)
    assert v7_res["loaded"] is True
    assert v7_res["parsed_count"] == 20
    assert v7_res["newly_inserted"] == 20

    # Verify representative D3-D5 Pack v7 theorems prove cleanly via Lean 4 Pass-1
    v7_rows = {
        r["title"]: r
        for r in store.fetch_stage8_queue(status="QUEUED", limit=50)
        if "geometry_advanced_v7" in str(r.get("source") or "")
    }
    assert len(v7_rows) == 20
    for must_prove in (
        "2D Coordinate Cauchy-Schwarz Inequality",
        "Weak Betweenness Distance Additivity",
        "Affine Orthogonal Projection Containment",
        "Euclidean Stewart's Cevian Identity",
        "Circle Inversion Cross-Distance Scaling Law",
        "Equal Tangent Segments from an External Point",
        "Euclidean SSS Triangle Congruence",
        "Euclidean AA Triangle Similarity",
        "Triangle Altitude Foot on Nine-Point Circle",
        "Cyclic Quadrilateral Ptolemy's Theorem",
    ):
        row = v7_rows[must_prove]
        pr = prove_lean_theorem(row["lean_target"], store=store, timeout_s=45.0, allow_pass1_heuristics=True, record_memory=True)
        assert pr.proved is True, f"Pack v7 theorem failed Pass-1: {must_prove} -> {pr.error_summary}"
        store.update_stage8_target(int(row["id"]), status="PROVED", winning_tactic=pr.winning_label or "", proof_code=pr.full_lean_code)

    # 4. Evolution telemetry, Web API, UI controls & CLI `--load-geometry-v7`
    app = create_app(db_path=db_path, checkpoints_dir=ckpt_dir, start_engine=False)
    with TestClient(app) as client:
        html = client.get("/").text
        for needle in ("loadGeometryV7PackUI", "Load Geometry v7", "msFiltGeom_v7", "s8FiltGeom_v7", "GEOM_V7"):
            assert needle in html, f"Missing Geometry v7 UI element: {needle}"

        r_load = client.post("/api/stage8/load-geometry-v7")
        assert r_load.status_code == 200
        assert r_load.json()["parsed_count"] == 20

        r_prog = client.get("/api/progress").json()
        l9 = r_prog["evolution"]["level9_grind"]
        gl = l9["geometry_learning"]
        assert gl["v7_total"] == 20 and gl["v7_proved"] == 10
        assert any(pk["key"] == "geom_v7" and pk["total"] == 20 for pk in l9["packs"])

    assert cli_main(["--db", str(db_path), "stage8-roadmap", "--load-geometry-v7"]) == 0
    assert "Geometry Advanced Curriculum v7" in capsys.readouterr().out


