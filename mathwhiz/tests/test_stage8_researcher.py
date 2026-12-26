"""Tests for Autonomous Stage 8 Practice Conjecture Generator & Counterexample Falsifier."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from math_whiz.cli import main as cli_main
from math_whiz.engine import EngineCoordinator
from math_whiz.evolution import compute_evolution_ladder
from math_whiz.lean_kernel import get_lean_status
from math_whiz.lean_prover import prove_lean_theorem
from math_whiz.memory import ExperienceStore
from math_whiz.stage8_researcher import generate_stage8_practice_batch, passes_numerical_falsifier
from math_whiz.web import create_app
from tests.test_stage8_curriculum_and_readiness import _seed_stages_1_to_7


def test_numerical_falsifier_accepts_true_and_rejects_false_conjectures() -> None:
    """Pre-proof falsifier must allow sound conjectures across tracks and reject bogus claims."""
    valid_targets = [
        "import Mathlib.Tactic\n\ntheorem t_sym (a b c : ℝ) : 6 * (a * b + b * c + c * a) ≤ 2 * (a + b + c) ^ 2 := by sorry",
        "import Mathlib.Tactic\n\ntheorem t_q (a b : ℝ) : 4 * a ^ 2 * b ^ 2 ≤ 2 * (a ^ 4 + b ^ 4) := by sorry",
        "import Mathlib.Tactic\n\ntheorem t_c4 (a b c d : ℝ) : (a + b + c + d) ^ 2 ≤ 4 * (a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2) := by sorry",
        "import Mathlib.Tactic\nimport Mathlib.Analysis.SpecialFunctions.Exp\n\ntheorem t_exp (x : ℝ) : x + 3 ≤ Real.exp (x + 2) := by sorry",
        "import Mathlib.Tactic\nimport Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic\n\ntheorem t_trig_unicode (θ : ℝ) : 0 ≤ 3 + 4 * Real.cos θ + Real.cos (2 * θ) := by sorry",
        "import Mathlib.Tactic\nimport Mathlib.Analysis.InnerProductSpace.Basic\n\nsection\nvariable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]\ntheorem t_h (u v : E) : ‖u + v‖ ^ 2 ≤ 2 * ‖u‖ ^ 2 + 2 * ‖v‖ ^ 2 := by sorry\nend",
        "import Mathlib.Tactic\n\ntheorem t_m6 (n : Int) : ((n + 2) * (n + 3) * (n + 4)) % 6 = 0 := by sorry",
        "import Mathlib.Tactic\n\ntheorem t_tower (n : Nat) : 3 * n + 1 ≤ 4 ^ n := by sorry",
        "import Mathlib.Tactic\n\ntheorem t_skew (a b : ℝ) : 6 * a * b ≤ a ^ 2 + 9 * b ^ 2 := by sorry",
        "import Mathlib.Tactic\n\ndef recValidTest : Nat → Int\n  | 0 => 2\n  | 1 => 11\n  | k + 2 => (11 : Int) * recValidTest (k + 1) + (-30 : Int) * recValidTest k\n\ntheorem t_rec (n : Nat) : recValidTest n = ((5 : Int) ^ n) + ((6 : Int) ^ n) := by sorry",
        "import Mathlib.Tactic\n\ntheorem t_sat (a b c d : Bool) : (a = true ∨ b = true) → (a = false ∨ c = true) → (c = false ∨ d = true) → (b = true ∨ d = true) := by sorry",
    ]
    for idx, src in enumerate(valid_targets):
        ok, msg = passes_numerical_falsifier(src, seed=idx + 1)
        assert ok is True, f"Valid target #{idx} unexpectedly falsified: {msg}"

    false_targets = [
        "import Mathlib.Tactic\n\ntheorem f_sq (x : ℝ) : x ^ 2 ≤ x := by sorry",
        "import Mathlib.Tactic\n\ntheorem f_sos (a b : ℝ) : (a + b) ^ 2 ≤ a ^ 2 + b ^ 2 := by sorry",
        "import Mathlib.Tactic\nimport Mathlib.Analysis.InnerProductSpace.Basic\n\nsection\nvariable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]\ntheorem f_hilb (u v : E) : ‖u + v‖ ^ 2 ≤ ‖u‖ ^ 2 + ‖v‖ ^ 2 := by sorry\nend",
        "import Mathlib.Tactic\n\ntheorem f_mod (n : Int) : (n * (n + 1)) % 4 = 0 := by sorry",
        "import Mathlib.Tactic\n\ntheorem f_nat (n : Nat) : 3 * n + 1 ≤ 2 ^ n := by sorry",
        "import Mathlib.Tactic\n\ntheorem f_sat (a b c : Bool) : (a = true ∨ b = true) → (a = false ∨ c = true) → (b = true ∧ c = true) := by sorry",
        "import Mathlib.Tactic\n\ntheorem f_triv (x : ℝ) : x = x := by sorry",
        "import Mathlib.Tactic\n\ntheorem f_cast_quad (x y : Real) : (8 : Real) * (x * y) ≤ (1 : Real) * x ^ 2 + (3 : Real) * y ^ 2 := by sorry",
        "import Mathlib.Tactic\n\ntheorem f_narrow_cone (x y : Real) : (-10 : Real) * (x * y) ≤ (3 : Real) * x ^ 2 + (8 : Real) * y ^ 2 := by sorry",
        "import Mathlib.Tactic\n\ndef recBadTest : Nat → Int\n  | 0 => 1\n  | 1 => 9\n  | k + 2 => (11 : Int) * recBadTest (k + 1) + (-6 : Int) * recBadTest k\n\ntheorem f_rec (n : Nat) : recBadTest n = ((5 : Int) ^ n) + ((6 : Int) ^ n) := by sorry",
        "import Mathlib.Tactic\n\ntheorem f_opaque (x : ℝ) : myOpaqueHelper x = 0 := by sorry",
    ]
    for idx, src in enumerate(false_targets):
        ok, _ = passes_numerical_falsifier(src, seed=100 + idx)
        assert ok is False, f"False/trivial target #{idx} slipped past falsifier: {src}"


def test_stage8_practice_generator_honesty_lean4_engine_web_and_cli(tmp_path: Path, capsys, monkeypatch) -> None:
    """Generated Stage 8 targets practice in Lean 4 cleanly, NEVER unlock Stage 8/8, & wire everywhere."""
    assert get_lean_status(refresh=True)["mathlib_available"] is True

    db_path = tmp_path / "gen.db"
    ckpt_dir = tmp_path / "ckpts"
    store = ExperienceStore(db_path)
    _seed_stages_1_to_7(store, tmp_path)

    gen = generate_stage8_practice_batch(store, count=6, use_llm=False, seed=2026)
    assert gen["enqueued"] == 6
    assert gen["falsified_count"] == 0

    rows = store.fetch_stage8_queue(status="QUEUED", limit=10)
    assert len(rows) == 6
    assert all(r["is_external_open"] is False for r in rows)

    # Prove 3 generated targets (covering new exp-shift / mod6-prod3 / quartic / hilbert families) in real Lean 4
    sample_specs = [
        "import Mathlib.Tactic\nimport Mathlib.Analysis.SpecialFunctions.Exp\n\ntheorem p_exp_sh (x : ℝ) : x + 3 ≤ Real.exp (x + 2) := by sorry",
        "import Mathlib.Tactic\n\ntheorem p_m6_sh (n : Int) : ((n + 1) * (n + 2) * (n + 3)) % 6 = 0 := by sorry",
        "import Mathlib.Tactic\n\ntheorem p_c4 (a b c d : ℝ) : (a + b + c + d) ^ 2 ≤ 4 * (a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2) := by sorry",
        "import Mathlib.Tactic\n\ntheorem p_abs (a b : ℝ) : abs(a + b) <= abs a + abs b := by sorry",
    ]
    for tgt in sample_specs:
        lres = prove_lean_theorem(tgt, store=store, timeout_s=45.0, record_memory=True)
        assert lres.proved is True, f"Failed generated pattern: {tgt} -> {lres.error_summary}"

    # Verify Stage 8 stays strictly ACTIVE_TARGET (7/8), never falsely promoted by practice drills
    assert compute_evolution_ladder(store)["highest_verified_stage"] == 7

    # EngineCoordinator automatically selects stage8_drill on cycle % 4 == 0 even when queue is empty
    # once baseline between-lesson yields are met, and stage8_drill refills empty queues cleanly.
    store2 = ExperienceStore(tmp_path / "empty_q.db")
    _seed_stages_1_to_7(store2, tmp_path)
    monkeypatch.setattr(
        store2,
        "get_between_lesson_summary",
        lambda: {
            "r1_verified": 5,
            "r1_traps": 1,
            "r1_unsolved": 0,
            "r2_proved": 4,
            "r2_refuted": 0,
            "r3_proved": 4,
            "r3_refuted": 0,
            "grad_proved": 4,
            "grad_refuted": 0,
            "frontier_new": 4,
            "lean4_new": 8,
            "mathlib_new": 4,
            "traces_pos": 15,
            "traces_neg": 5,
            "contrast_alt_traces": 25,
            "trap_traces": 5,
        },
    )
    eng = EngineCoordinator(db_path=tmp_path / "empty_q.db", checkpoints_dir=ckpt_dir, auto_pilot=False, parallel_workers=1)
    mode, _, _ = eng._choose_curriculum_mode(store2, cycle_idx=0)
    assert mode == "stage8_drill"

    eng.start()
    try:
        j = eng.submit_interrupt("stage8_generate", {"count": 2, "use_llm": False})
        deadline = time.time() + 10.0
        job = None
        while time.time() < deadline:
            job = eng.get_job(j["job_id"])
            if job and job["status"] in ("DONE", "ERROR"):
                break
            time.sleep(0.05)
        assert job is not None and job["status"] == "DONE"
        assert job["result"]["enqueued"] == 2

        # Verify stage8_drill interrupt works cleanly too
        j2 = eng.submit_interrupt("stage8_drill", {"limit": 1, "run_lean4": False, "generate_if_empty": True})
        deadline2 = time.time() + 10.0
        job2 = None
        while time.time() < deadline2:
            job2 = eng.get_job(j2["job_id"])
            if job2 and job2["status"] in ("DONE", "ERROR"):
                break
            time.sleep(0.05)
        assert job2 is not None and job2["status"] == "DONE"
        assert job2["result"]["attempted"] == 1
    finally:
        eng.stop()

    # Web UI & API
    app = create_app(db_path=db_path, checkpoints_dir=ckpt_dir, start_engine=False)
    with TestClient(app) as client:
        assert "Generate Practice Conjectures" in client.get("/").text
        r_gen = client.post("/api/stage8/generate", json={"count": 3, "use_llm": False})
        assert r_gen.status_code == 200
        assert r_gen.json()["enqueued"] == 3

    # CLI stage8-generate
    assert cli_main(["--db", str(db_path), "stage8-generate", "--count", "2", "--no-llm"]) == 0
    assert "Stage 8 Practice Conjecture Generator" in capsys.readouterr().out


def test_semantic_family_novelty_gate_blocks_clone_saturation(tmp_path: Path, monkeypatch) -> None:
    """Over-represented semantic families must be passed to LLM avoidance & dropped before queueing."""
    from math_whiz import stage8_researcher as sr

    store = ExperienceStore(tmp_path / "novelty.db")
    for k in range(3):
        rid = store.enqueue_stage8_target(
            signature=f"LLM::YM::{k}",
            title="Yang-Mills Discrete Mass Gap",
            track="putnam_algebra",
            domain="yang_mills_spectral_gap",
            difficulty=4,
            statement=f"2*(x^2+y^2+z^2) <= {6+k}*x^2 - 4*x*y + 10*y^2 - 8*y*z + 9*z^2",
            lean_target=(
                "import Mathlib.Tactic\n\n"
                f"theorem ym_clone_{k} (x y z : ℝ) : (2 : ℝ) * (x ^ 2 + y ^ 2 + z ^ 2) ≤ "
                f"{6 + k} * x ^ 2 - 4 * x * y + 10 * y ^ 2 - 8 * y * z + 9 * z ^ 2 := by sorry"
            ),
            is_external_open=False,
            source="llm_proposer:test",
        )
        store.update_stage8_target(rid, status="PROVED", winning_tactic="cholesky_sos_nlinarith")

    seen_avoid: list[list[str]] = []

    def _fake_propose(max_count: int = 2, *, avoid_families=(), focus_topic: str = ""):
        seen_avoid.append(list(avoid_families))
        return [
            sr.PracticeCandidate(
                signature="LLM::YM::CLONE4",
                title="Yang-Mills Clone 4",
                track="putnam_algebra",
                domain="yang_mills_spectral_gap",
                difficulty=4,
                statement="2*(x^2+y^2+z^2) <= 9*x^2 - 4*x*y + 12*y^2 - 8*y*z + 9*z^2",
                lean_target=(
                    "import Mathlib.Tactic\n\n"
                    "theorem ym_clone_99 (x y z : ℝ) : (2 : ℝ) * (x ^ 2 + y ^ 2 + z ^ 2) ≤ "
                    "9 * x ^ 2 - 4 * x * y + 12 * y ^ 2 - 8 * y * z + 9 * z ^ 2 := by sorry"
                ),
                source="llm_proposer:test",
            ),
            sr.PracticeCandidate(
                signature="LLM::RECIP::NEW",
                title="Reciprocal AM-GM Lower Bound",
                track="putnam_algebra",
                domain="algebra_ineq",
                difficulty=3,
                statement="2 <= a / b + b / a",
                lean_target=(
                    "import Mathlib.Tactic\n\n"
                    "theorem recip_amgm_novel (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : 2 ≤ a / b + b / a := by sorry"
                ),
                source="llm_proposer:test",
            ),
        ]

    monkeypatch.setattr(sr, "_propose_llm_conjectures", _fake_propose)
    res = generate_stage8_practice_batch(store, count=2, use_llm=True, seed=7, max_llm_per_family=3)
    assert len(seen_avoid) == 1 and len(seen_avoid[0]) >= 1
    assert res["novelty_rejected_count"] >= 1
    assert any("Yang-Mills Clone 4" in rej["title"] for rej in res["novelty_rejected"])
    assert "Reciprocal AM-GM Lower Bound" in res["queued_titles"]


def test_stage9_packs_glm53_researcher_and_anti_spin_engine(tmp_path: Path, monkeypatch) -> None:
    """Verify Stage 9/Open packs load, GLM-5.3 researcher authenticates, & AutoPilot stops R1-7 spin."""
    import io
    import json
    import urllib.request
    from math_whiz import stage8_researcher as sr
    from math_whiz.stage8_curriculum import load_stage9_research_packs

    # 1. Load Stage 9 graduate + open conjectures + blind competition packs
    store = ExperienceStore(tmp_path / "stage9.db")
    _seed_stages_1_to_7(store, tmp_path)
    lres = load_stage9_research_packs(store, include_blind_competition=True, retry_deferred=True)
    assert lres["loaded"] is True
    assert lres["parsed_count"] == 40
    assert lres["queue_stats"]["external_open_queued"] == 40

    # 2. Graduate Mathlib falsifier accepts valid SimpleGraph / PosDef / Weierstrass declarations & rejects bogus ones
    ok_g, _ = passes_numerical_falsifier(
        "import Mathlib.Tactic\nimport Mathlib.Combinatorics.SimpleGraph.Basic\n\n"
        "theorem sg_ok {V : Type*} [Fintype V] (G : SimpleGraph V) [DecidableRel G.Adj] (x : V → ℝ) : "
        "0 ≤ ∑ u : V, ∑ v : V, (if G.Adj u v then (x u - x v) ^ 2 else 0) := by sorry"
    )
    assert ok_g is True
    bad_g, _ = passes_numerical_falsifier(
        "import Mathlib.Tactic\n\ntheorem sg_bad (n : ℕ) (h : Nat.Prime n) : UnknownBogusSymbol n = 0 := by sorry"
    )
    assert bad_g is False

    # 3. _propose_llm_conjectures uses Runpod GLM-5.3 with Bearer header when keyed, falls back when unkeyed
    monkeypatch.setenv("MATH_WHIZ_LLM_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("MATH_WHIZ_LLM_MODEL", "mathwhiz-distill:1.5b")
    monkeypatch.setenv("MATH_WHIZ_PROVER_URL", "https://api.runpod.ai/v2/b1dd8hy2hqo1nb/openai/v1")
    monkeypatch.setenv("MATH_WHIZ_PROVER_MODEL", "glm-5.3")
    monkeypatch.delenv("MATH_WHIZ_PROVER_KEY", raising=False)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    assert sr._resolve_researcher_llm()[:2] == ("http://127.0.0.1:11434/v1", "mathwhiz-distill:1.5b")

    monkeypatch.setenv("MATH_WHIZ_PROVER_KEY", "rpa_test_key")
    assert sr._resolve_researcher_llm()[:2] == ("https://api.runpod.ai/v2/b1dd8hy2hqo1nb/openai/v1", "glm-5.3")

    captured_auth: list[str] = []

    def _fake_urlopen(req, timeout=0):
        captured_auth.append(req.headers.get("Authorization", ""))
        payload = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "conjectures": [
                                        {
                                            "title": "Finset Mean LB",
                                            "track": "open_conjecture_queue",
                                            "domain": "p_vs_np",
                                            "difficulty": 5,
                                            "lean_target": "import Mathlib.Tactic\n\ntheorem llm_mean_lb {ι : Type*} (s : Finset ι) (f : ι → ℝ) (c : ℝ) (hf : ∀ i ∈ s, c ≤ f i) : c * (s.card : ℝ) ≤ ∑ i ∈ s, f i := by sorry",
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            }
        ).encode("utf-8")

        class _R:
            def __enter__(self_r): return self_r
            def __exit__(self_r, *a): pass
            def read(self_r): return payload

        return _R()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    cands = sr._propose_llm_conjectures(max_count=1)
    assert len(cands) == 1
    assert captured_auth == ["Bearer rpa_test_key"]
    assert "llm_proposer:glm-5.3" == cands[0].source

    # 4. Anti-spin EngineCoordinator stays locked on stage8_drill on ALL cycles (even odd cycle_idx=1)
    store_idle = ExperienceStore(tmp_path / "idle_stage8.db")
    _seed_stages_1_to_7(store_idle, tmp_path)
    monkeypatch.setattr(
        store_idle,
        "get_between_lesson_summary",
        lambda: {
            "r1_verified": 0, "r1_traps": 0, "r1_unsolved": 0,
            "r2_proved": 0, "r2_refuted": 0, "r3_proved": 0, "r3_refuted": 0,
            "grad_proved": 0, "grad_refuted": 0, "frontier_new": 0,
            "lean4_new": 0, "mathlib_new": 0, "traces_pos": 0,
            "traces_neg": 0, "contrast_alt_traces": 0, "trap_traces": 0,
        },
    )
    eng = EngineCoordinator(db_path=tmp_path / "idle_stage8.db", checkpoints_dir=tmp_path / "ckpts", auto_pilot=False, parallel_workers=1)
    mode_odd, _reason, _ = eng._choose_curriculum_mode(store_idle, cycle_idx=1)
    assert mode_odd == "stage8_drill"


def test_goldilocks_adaptive_difficulty_and_smooth_bounty_rotation(tmp_path: Path) -> None:
    """Verify rolling solve-rate difficulty pacing and non-starving bounty_focus cycle rotation."""
    from math_whiz import stage8_researcher as sr

    db_path = tmp_path / "smooth_curric.db"
    store = ExperienceStore(db_path)

    # Low solve rate (<35%) eases target difficulty down to 2
    for i in range(5):
        rid = store.enqueue_stage8_target(
            signature=f"G_FAIL_{i}",
            title=f"Hard Miss {i}",
            track="putnam_algebra",
            domain="algebra_ineq",
            difficulty=5,
            statement="sorry",
            lean_target=f"import Mathlib.Tactic\n\ntheorem gf_{i} (x : ℝ) : 0 ≤ x ^ 2 := by sorry",
            source="test",
        )
        store.update_stage8_target(rid, status="DEFERRED" if i < 4 else "PROVED")
    low_diff = sr.compute_stage8_adaptive_difficulty(store, window=10)
    assert low_diff["target_difficulty"] == 2
    assert low_diff["band"] == "remediate_easy"

    # High solve rate (>72%) pushes target difficulty up to 5
    for i in range(12):
        rid = store.enqueue_stage8_target(
            signature=f"G_PASS_{i}",
            title=f"Solved {i}",
            track="putnam_algebra",
            domain="algebra_ineq",
            difficulty=3,
            statement="sorry",
            lean_target=f"import Mathlib.Tactic\n\ntheorem gp_{i} (x : ℝ) : 0 ≤ x ^ 2 := by sorry",
            source="test",
        )
        store.update_stage8_target(rid, status="PROVED")
    high_diff = sr.compute_stage8_adaptive_difficulty(store, window=10)
    assert high_diff["target_difficulty"] == 5
    assert high_diff["band"] == "frontier_push"

    # Smooth 8-cycle bounty_focus preserves 0->bounty_watch, 1->defi_lab, and rotates math/grad tracks
    store.set_app_setting("bounty_focus", {"enabled": True})
    eng = EngineCoordinator(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", auto_pilot=False, parallel_workers=1)
    modes = [eng._choose_curriculum_mode(store, cycle_idx=c)[0] for c in range(24)]
    assert modes[0] == "bounty_watch"
    assert modes[1] == "defi_lab"
    assert "stage8_drill" in modes
    assert "geometry_lab" in modes
    assert "olympiad_battery" in modes
    assert "grad" in modes
