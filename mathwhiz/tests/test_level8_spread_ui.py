"""Tests for Level 8 Progress Spread, Readiness Pillars, Timing Telemetry, and Web UI Trigger."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from math_whiz.evolution import compute_evolution_ladder
from math_whiz.memory import ExperienceStore
from math_whiz.stage8_curriculum import seed_stage8_curriculum_queue
from math_whiz.web import create_app
from tests.test_stage8_curriculum_and_readiness import _seed_stages_1_to_7


def test_level8_spread_trigger_progress_timing_and_web_ui(tmp_path: Path) -> None:
    """Verify Level 8 Spread stays dormant below Stage 7, triggers at Stage 7, and hits 100% only at Stage 8."""
    db_path = tmp_path / "l8_spread.db"
    ckpt_dir = tmp_path / "ckpts"
    store = ExperienceStore(db_path)

    # Below Stage 7: card stays untriggered
    evo_early = compute_evolution_ladder(store)
    assert evo_early["highest_verified_stage"] < 7
    assert evo_early["level8_spread"]["triggered"] is False

    # Reach Stage 7 + seed Stage 8 practice queue
    _seed_stages_1_to_7(store, tmp_path)
    seed_stage8_curriculum_queue(store)
    evo_s7 = compute_evolution_ladder(store)
    assert evo_s7["highest_verified_stage"] == 7
    sp7 = evo_s7["level8_spread"]
    assert sp7["triggered"] is True
    assert sp7["stage8_unlocked"] is False
    assert 87.5 <= evo_s7["evolution_percent"] < 100.0
    assert sp7["overall_stage8_pct"] <= 80.0
    assert [p["key"] for p in sp7["pillars"]] == [
        "formal_exam",
        "proof_corpus",
        "llm_sidekick",
        "track_mastery",
        "external_gate",
    ]
    assert len(sp7["tracks"]) == 3
    assert len(sp7["timing"]["typical_horizons"]) == 4

    # Web HTML & JSON routes reflect triggered Stage 7+ spread
    app = create_app(db_path=db_path, checkpoints_dir=ckpt_dir, start_engine=False)
    with TestClient(app) as client:
        html = client.get("/").text
        assert "level8SpreadCard" in html
        assert "l8PrepBarFill" in html
        assert "l8GateBarFill" in html
        assert "renderLevel8Spread" in html
        assert "How Long Level 8 Takes" in html
        assert "✓ DONE" in html
        assert "✓ VERIFIED" in html
        assert "✓ PROVED" in html
        assert "--font-math" in html
        assert "Cambria Math" in html
        assert "renderMathExpr" in html
        assert "renderMathBox" in html
        assert ".math-pretty" in html
        assert "millenniumStruggleCard" in html
        assert "renderMillenniumStruggle" in html
        assert "msPrizesGrid" in html
        assert "msQueueList" in html
        assert "togglePastStuff" in html

        r_prog = client.get("/api/progress").json()
        assert r_prog["evolution"]["level8_spread"]["triggered"] is True
        assert r_prog["evolution"]["level8_spread"]["data_metrics"]["open_frontier_proved"] == 0

        r_cur = client.get("/api/stage8/curriculum").json()
        assert r_cur["level8_spread"]["triggered"] is True

    # Simulate an accepted Stage 8 external open proof -> Stage 8 unlocks cleanly to 100%
    store.upsert_frontier_conjecture(
        signature="EXT8::OPEN_DEMO",
        title="External Open Lemma",
        domain="open_research",
        statement="(a - b)^2 >= 0",
        status="PROVED",
        source_kind="stage8_open",
        proof_certificate="Verified in Mathlib",
        counterexamples=[],
        lean4_verified=True,
        lean4_code="import Mathlib.Tactic\n\ntheorem ext_open_demo (a b : ℝ) : 0 ≤ (a - b) ^ 2 := by nlinarith [sq_nonneg (a - b)]",
        lemma_dag=[{"id": "G1", "status": "PROVED"}],
    )
    evo_s8 = compute_evolution_ladder(store)
    assert evo_s8["highest_verified_stage"] == 8
    assert evo_s8["evolution_percent"] == 100.0
    assert evo_s8["level8_spread"]["stage8_unlocked"] is True
    assert evo_s8["level8_spread"]["pillars"][-1]["met"] is True
    assert evo_s8["level8_spread"]["overall_stage8_pct"] >= 20.0
    assert evo_s8["level8_spread"]["overall_stage8_pct"] == round(
        0.80 * evo_s8["level8_spread"]["prep_readiness_pct"] + 20.0, 1
    )
    ms = evo_s8["millennium_struggle"]
    assert ms["triggered"] is True
    assert ms["millennium_solved"] == 0
    assert ms["millennium_total"] == 6
    assert len(ms["prizes"]) == 6
    assert any("Navier-Stokes" in p["name"] and p["open_gap"] for p in ms["prizes"])
    assert len(ms["capabilities"]) >= 6


def test_level9_grind_web_ui_packs_and_glm53_redaction(tmp_path: Path, monkeypatch) -> None:
    """Verify Level 9 Grind UI elements, /api/stage8/load-stage9, pack counts, & Runpod key safety."""
    import json

    db_path = tmp_path / "l9_ui.db"
    ckpt_dir = tmp_path / "ckpts"
    store = ExperienceStore(db_path)
    _seed_stages_1_to_7(store, tmp_path)
    store.upsert_frontier_conjecture(
        signature="EXT9::OPEN_DEMO",
        title="Level 9 Entry Proof",
        domain="riemann_hypothesis",
        statement="0 <= x^2",
        status="PROVED",
        source_kind="stage8_open",
        proof_certificate="Verified in Mathlib",
        counterexamples=[],
        lean4_verified=True,
        lean4_code="import Mathlib.Tactic\n\ntheorem l9_entry (x : ℝ) : 0 ≤ x ^ 2 := by positivity",
        lemma_dag=[{"id": "G1", "status": "PROVED"}],
    )

    monkeypatch.setenv("MATH_WHIZ_PROVER_URL", "https://api.runpod.ai/v2/b1dd8hy2hqo1nb/openai/v1")
    monkeypatch.setenv("MATH_WHIZ_PROVER_MODEL", "glm-5.3")
    monkeypatch.setenv("MATH_WHIZ_PROVER_KEY", "rpa_ui_secret_should_never_leak")

    app = create_app(db_path=db_path, checkpoints_dir=ckpt_dir, start_engine=False)
    with TestClient(app) as client:
        html = client.get("/").text
        for needle in (
            "loadStage9PackUI",
            "msLevel9Badge",
            "msLevel9Strip",
            "s8Level9Strip",
            "engineFocusBanner",
            "renderLevel9StripHtml",
            "filterQueueRows",
            "GRAD_V4",
            "OPEN_V5",
            "Level 9 Grind &amp; Frontier",
        ):
            assert needle in html, f"Missing UI element/handler: {needle}"
        assert "rpa_ui_secret_should_never_leak" not in html

        r_l9 = client.post("/api/stage8/load-stage9")
        assert r_l9.status_code == 200
        j_l9 = r_l9.json()
        assert j_l9["loaded"] is True
        assert j_l9["parsed_count"] == 40
        assert j_l9["newly_inserted"] == 40

        r_prog = client.get("/api/progress").json()
        assert r_prog["evolution"]["highest_verified_stage"] == 8
        assert r_prog["evolution"]["evolution_percent"] == 100.0
        l9 = r_prog["evolution"]["level9_grind"]
        assert l9["active"] is True
        assert l9["anti_spin_locked"] is True
        assert l9["packs_loaded"] is True
        assert l9["total_count"] == 40
        by_pack = {p["key"]: p for p in l9["packs"]}
        assert by_pack["grad_v4"]["total"] == 16
        assert by_pack["open_v5"]["total"] == 8
        assert by_pack["blind"]["total"] == 16
        assert l9["llm_stack"]["prover_configured"] is True
        assert l9["llm_stack"]["prover_model"] == "glm-5.3"
        assert l9["llm_stack"]["prover_provider"] == "Runpod Serverless"
        assert "rpa_ui_secret_should_never_leak" not in json.dumps(r_prog)

        r_cur = client.get("/api/stage8/curriculum").json()
        assert r_cur["prover_configured"] is True
        assert r_cur["prover_model"] == "glm-5.3"
        assert r_cur["level9_grind"]["total_count"] == 40
        tags = {it.get("pack_tag") for it in r_cur["queue_items"]}
        assert {"grad_v4", "open_v5", "blind"}.issubset(tags)
        assert "rpa_ui_secret_should_never_leak" not in json.dumps(r_cur)


def test_competition_mix_extraction_cli_api_and_ui(tmp_path: Path, capsys) -> None:
    """Verify MiniF2F+PutnamBench+Compfiles parser normalization, CLI, Web API & Level 9 UI wiring."""
    from math_whiz.cli import main as cli_main
    from math_whiz.competition_loader import (
        DEFAULT_COMPETITION_MIX_PACK,
        _normalize_compfile,
        _normalize_standard_competition_file,
        extract_competition_candidates,
        load_competition_mix,
    )

    assert DEFAULT_COMPETITION_MIX_PACK.is_file()

    # 1. Synthetic extraction tests for MiniF2F, PutnamBench, and Compfiles stripping
    fake_cache = tmp_path / "cache"
    (fake_cache / "minif2f" / "MiniF2F" / "Valid").mkdir(parents=True)
    (fake_cache / "minif2f" / "MiniF2F" / "Valid" / "amc12_demo.lean").write_text(
        "import Mathlib\n\ntheorem amc12_demo (x : ℝ) : 0 ≤ x ^ 2 := by sorry\n",
        encoding="utf-8",
    )
    (fake_cache / "putnambench" / "lean4" / "src").mkdir(parents=True)
    (fake_cache / "putnambench" / "lean4" / "src" / "putnam_1999_a1.lean").write_text(
        "import Mathlib\n\ntheorem putnam_1999_a1 (n : ℕ) : n = n := sorry\n",
        encoding="utf-8",
    )
    (fake_cache / "putnambench" / "lean4" / "src" / "putnam_1999_a2.lean").write_text(
        "import Mathlib\nabbrev putnam_1999_a2_solution : ℕ := sorry\ntheorem putnam_1999_a2 : putnam_1999_a2_solution = 0 := sorry\n",
        encoding="utf-8",
    )
    (fake_cache / "compfiles" / "Compfiles").mkdir(parents=True)
    (fake_cache / "compfiles" / "Compfiles" / "Imo2001P1.lean").write_text(
        "module\npublic import Mathlib.Tactic\npublic import ProblemExtraction\n"
        "@[expose] public section\nproblem_file {\n  tags := [.NumberTheory]\n}\n"
        "namespace Imo2001P1\nsnip begin\nlemma spoiler : True := trivial\nsnip end\n"
        "problem imo_2001_p1 (x : ℤ) : x + 0 = x := by\n  simp\nend Imo2001P1\n",
        encoding="utf-8",
    )
    (fake_cache / "compfiles" / "Compfiles" / "SkipDetermine.lean").write_text(
        "module\npublic import Mathlib.Tactic\ndetermine ans : ℕ := 3\nproblem skip_det : ans = 3 := by rfl\n",
        encoding="utf-8",
    )

    cands = extract_competition_candidates(fake_cache)
    assert len(cands) == 3
    by_rp = {c["repo"]: c for c in cands}
    assert by_rp["minif2f"]["difficulty"] == 3
    assert ":= by sorry" in by_rp["putnambench"]["lean_target"]
    cf_src = by_rp["compfiles"]["lean_target"]
    assert "ProblemExtraction" not in cf_src
    assert "spoiler" not in cf_src
    assert "theorem imo_2001_p1" in cf_src
    assert cf_src.strip().endswith(":= by sorry")
    assert _normalize_standard_competition_file("abbrev putnam_x_solution := sorry\ntheorem t : True := sorry", "t") is None
    assert _normalize_compfile("determine a : ℕ := 1\nproblem p : a = 1 := by rfl", "p") is None

    # 2. CLI `--load-competitions --comp-limit 4`
    cli_db = tmp_path / "cli_comp.db"
    rc = cli_main(["--db", str(cli_db), "stage8-roadmap", "--load-competitions", "--comp-limit", "4"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Loaded Competition Mix" in out
    assert "Newly Queued: 4" in out

    # 3. Web API `/api/stage8/load-competitions` & Level 9 `comp9` telemetry + UI buttons
    db_path = tmp_path / "web_comp.db"
    store = ExperienceStore(db_path)
    _seed_stages_1_to_7(store, tmp_path)
    res_direct = load_competition_mix(store, limit=6, retry_deferred=False)
    assert res_direct["loaded"] is True
    assert res_direct["newly_inserted"] == 6

    app = create_app(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", start_engine=False)
    with TestClient(app) as client:
        html = client.get("/").text
        for needle in ("loadCompetitionMixUI", "msFiltComp9", "s8FiltComp9", "COMP9", "Load Competition Mix"):
            assert needle in html, f"Missing competition UI wiring: {needle}"

        r_mix = client.post("/api/stage8/load-competitions?limit=12")
        assert r_mix.status_code == 200
        j_mix = r_mix.json()
        assert j_mix["loaded"] is True
        assert j_mix["parsed_count"] == 12
        assert j_mix["newly_inserted"] == 6

        r_prog = client.get("/api/progress").json()
        l9 = r_prog["evolution"]["level9_grind"]
        by_pack = {p["key"]: p for p in l9["packs"]}
        assert by_pack["comp9"]["total"] == 12
        assert any(it.get("pack_tag") == "comp9" for it in l9["queue_preview"])


def test_geometry_curriculum_prover_researcher_and_ui(tmp_path: Path, capsys) -> None:
    """Verify Geometry disk index, synthetic conjecturer + falsifier, Pack v6 Lean proofs, CLI, API & UI."""
    import random

    from math_whiz.cli import main as cli_main
    from math_whiz.grad_mathlib import MathlibLemmaIndex
    from math_whiz.lean_prover import prove_lean_theorem
    from math_whiz.stage8_curriculum import (
        DEFAULT_GEOMETRY_V6_PACK,
        STAGE8_CURRICULUM_TRACKS,
        load_geometry_pack,
    )
    from math_whiz.stage8_researcher import (
        _synth_parametric_candidates,
        generate_stage8_practice_batch,
        passes_numerical_falsifier,
    )

    assert DEFAULT_GEOMETRY_V6_PACK.is_file()
    assert any(t["track"] == "euclidean_geometry" for t in STAGE8_CURRICULUM_TRACKS)

    # 1. Mathlib disk index covers Geometry/Euclidean & Sphere/angle lemmas
    hits = MathlibLemmaIndex().retrieve(["EuclideanGeometry", "angle", "Sphere"], limit=8)
    assert hits and any("Geometry" in h.module or "AffineSpace" in h.module for h in hits)

    # 2. Autonomous Geometry Conjecture Synthesis & Numerical Falsifier
    cands = _synth_parametric_candidates(random.Random(7), 30)
    geom_cands = [c for c in cands if c.track == "euclidean_geometry" and c.domain == "euclidean_geometry"]
    assert len(geom_cands) >= 3
    for cand in geom_cands[:3]:
        ok_fals, reason = passes_numerical_falsifier(cand.lean_target, seed=7)
        assert ok_fals, f"Geometry candidate rejected by falsifier: {cand.title} -> {reason}"

    bad_apoll = (
        "import Mathlib\n\n"
        "theorem bad_apollonius (a b d : EuclideanSpace ℝ (Fin 2)) : "
        "dist a b ^ 2 + dist a d ^ 2 = dist a (midpoint ℝ b d) ^ 2 + dist b d ^ 2 := by sorry"
    )
    ok_bad, reason_bad = passes_numerical_falsifier(bad_apoll, seed=7)
    assert ok_bad is False and "Counterexample" in reason_bad

    gen_db = tmp_path / "geom_gen.db"
    gen_store = ExperienceStore(gen_db)
    batch_res = generate_stage8_practice_batch(gen_store, count=17, use_llm=False, seed=7, max_gen_per_family=3)
    assert batch_res["enqueued"] == 17
    queued_gen = gen_store.fetch_stage8_queue(status="QUEUED", limit=32)
    assert any(q["track"] == "euclidean_geometry" for q in queued_gen)

    # 3. CLI `--load-geometry` & Lean 4 verification on representative Pack v6 targets
    cli_db = tmp_path / "cli_geom.db"
    rc = cli_main(["--db", str(cli_db), "stage8-roadmap", "--load-geometry"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Loaded Geometry Curriculum v6" in out
    assert "Parsed: 16" in out
    assert "Newly Queued: 16" in out

    # 4. Pack v6 preserves `open EuclideanGeometry` & Pass-1 proves coordinate + Euclidean theorems
    db_path = tmp_path / "web_geom.db"
    store = ExperienceStore(db_path)
    _seed_stages_1_to_7(store, tmp_path)
    gres = load_geometry_pack(store, retry_deferred=True)
    assert gres["loaded"] is True
    assert gres["parsed_count"] == 16
    assert gres["newly_inserted"] == 16

    all_queued = store.fetch_stage8_queue(status="QUEUED", limit=32)
    by_name = {q["title"].split()[-1]: q for q in all_queued}
    for req_thm in ("geom6_coord2d_apollonius", "geom6_euclid_pythagoras", "geom6_euclid_thales", "geom6_euclid_british_flag"):
        assert req_thm in by_name
    assert "open EuclideanGeometry" in by_name["geom6_euclid_thales"]["lean_target"]
    assert "open EuclideanGeometry" in by_name["geom6_euclid_british_flag"]["lean_target"]

    for target_name in ("geom6_coord2d_apollonius", "geom6_euclid_pythagoras", "geom6_euclid_thales"):
        pres = prove_lean_theorem(
            by_name[target_name]["lean_target"],
            store=store,
            timeout_s=45.0,
            record_memory=True,
            allow_pass1_heuristics=True,
        )
        assert pres.proved is True, f"Failed proving {target_name}: {pres.error}"

    # 5. Web API `/api/stage8/load-geometry`, `/api/progress` geom_v6 pack & HTML controls
    app = create_app(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", start_engine=False)
    with TestClient(app) as client:
        html = client.get("/").text
        for needle in (
            "loadGeometryPackUI",
            "msFiltGeom_v6",
            "s8FiltGeom_v6",
            "GEOM_V6",
            "euclidean_geometry",
            "Load Geometry v6",
        ):
            assert needle in html, f"Missing Geometry UI wiring: {needle}"

        r_api = client.post("/api/stage8/load-geometry")
        assert r_api.status_code == 200
        j_api = r_api.json()
        assert j_api["loaded"] is True
        assert j_api["parsed_count"] == 16

        r_prog = client.get("/api/progress").json()
        l9 = r_prog["evolution"]["level9_grind"]
        by_pack = {p["key"]: p for p in l9["packs"]}
        assert "geom_v6" in by_pack
        assert by_pack["geom_v6"]["total"] == 16
        assert any(it.get("pack_tag") == "geom_v6" for it in l9["queue_preview"])
        caps = [c["label"] for c in r_prog["evolution"]["millennium_struggle"]["capabilities"]]
        assert "EuclideanGeometry & 2D Coordinate Prover" in caps
        for needle in (
            "runSingleFlight",
            "POLL_IN_FLIGHT",
            "LAST_PROGRESS_SIG",
            "Promise.allSettled",
            "&limit=18",
        ):
            assert needle in html, f"Missing UI anti-stall poll control: {needle}"



