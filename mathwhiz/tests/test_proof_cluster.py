"""Tests for the 4-Worker Cooperative Proof Cluster."""
from __future__ import annotations

from pathlib import Path
import time

from fastapi.testclient import TestClient

from math_whiz.lean_prover import LeanProveResult
from math_whiz.memory import ExperienceStore
from math_whiz.proof_cluster import (
    build_enriched_lean_target,
    critic_audit_bridge_lemma,
    critic_audit_subgoal,
    critic_audit_winning_proof,
    extract_residual_subgoal_lean,
    get_proof_cluster_status,
    is_cluster_proof_mode_enabled,
    run_cooperative_4worker_proof,
    set_cluster_proof_mode,
)
from math_whiz.web import create_app


def _mk_res(
    proved: bool,
    *,
    name: str = "hard_ineq",
    header: str = "theorem hard_ineq := by",
    winning_label: str | None = None,
    winning_tactic: str | None = None,
    full_lean_code: str = "",
    error_summary: str | None = None,
    rejected_tactics: tuple[tuple[str, str], ...] = (),
) -> LeanProveResult:
    return LeanProveResult(
        proved=proved,
        theorem_name=name,
        header=header,
        winning_label=winning_label,
        winning_tactic=winning_tactic or winning_label,
        full_lean_code=full_lean_code,
        retrieved_lemmas=(),
        attempts=1,
        rejected_tactics=rejected_tactics,
        error_summary=error_summary,
    )


def _seed_stage8_item(store: ExperienceStore, title: str = "Cluster Hard Theorem") -> dict:
    lean_t = "import Mathlib\n\ntheorem hard_ineq (a b : ℝ) : a ^ 2 + b ^ 2 ≥ 2 * a * b := by"
    tid = store.enqueue_stage8_target(
        signature=f"test_sig_{title.lower().replace(' ', '_')}",
        track="putnam_algebra",
        domain="inequality",
        title=title,
        statement="a^2 + b^2 >= 2*a*b",
        lean_target=lean_t,
        difficulty=3,
        is_external_open=True,
        source="unit_test",
    )
    item = store.get_stage8_target(tid)
    assert item is not None
    return item


def test_w4_recombiner_uses_w2_w3_verified_lemmas_and_w1_failed_tactics(tmp_path: Path) -> None:
    db_path = tmp_path / "cluster_test.db"
    store = ExperienceStore(db_path)
    item = _seed_stage8_item(store, "Recombiner Lemma Collaboration")

    def fake_decompose(_item: dict) -> dict:
        return {
            "decomposer_model": "codebot-3.0-8b",
            "subgoal_a": {
                "title": "Nonneg Square Diff",
                "lean_target": "import Mathlib\n\nlemma cluster_1_sub_a (a b : ℝ) : 0 ≤ (a - b) ^ 2 := by",
            },
            "subgoal_b": {
                "title": "Expand Square Diff",
                "lean_target": "import Mathlib\n\nlemma cluster_1_sub_b (a b : ℝ) : (a - b) ^ 2 = a ^ 2 - 2 * a * b + b ^ 2 := by",
            },
            "strategy_a_hints": ["Try direct nlinarith"],
            "strategy_b_hints": ["Combine helper lemmas via linarith"],
        }

    w4_seen: dict = {}

    def fake_prove(lean_target: str, **kwargs) -> LeanProveResult:
        is_main = "theorem hard_ineq" in lean_target
        if not is_main and "cluster_1_sub_a" in lean_target:
            return _mk_res(
                True,
                name="cluster_1_sub_a",
                winning_label="positivity",
                full_lean_code=lean_target + "\n  positivity",
            )
        if not is_main and "cluster_1_sub_b" in lean_target:
            return _mk_res(
                True,
                name="cluster_1_sub_b",
                winning_label="ring",
                full_lean_code=lean_target + "\n  ring",
            )
        # Main theorem: W1 has allow_pass1_heuristics default (True), W4 sets allow_pass1_heuristics=False
        if kwargs.get("allow_pass1_heuristics", True):
            return _mk_res(
                False,
                error_summary="direct pass failed",
                rejected_tactics=(("omega", "omega does not handle reals"),),
            )
        # W4 Recombiner path!
        time.sleep(0.05)
        w4_seen["lean_target"] = lean_target
        w4_seen["extra_hints"] = list(kwargs.get("extra_hints") or [])
        w4_seen["prior_rejected"] = list(kwargs.get("prior_rejected") or [])
        return _mk_res(
            True,
            winning_label="codebot_recombined_linarith",
            full_lean_code=lean_target + "\n  nlinarith [sq_nonneg (a - b)]",
        )

    out = run_cooperative_4worker_proof(
        db_path,
        item,
        prove_fn=fake_prove,
        decompose_fn=fake_decompose,
    )
    assert out["proved"] is True
    assert out["winning_worker"] == "W4:RecombinerCluster"
    assert out["verified_lemmas_count"] >= 1
    assert any("INJECTED PRIVATE LEMMA" in h for h in w4_seen["extra_hints"])
    assert "private lemma cluster_1_sub_a" in w4_seen["lean_target"]
    # Verify helper lemmas were also persisted as PROVED stepping-stone bridges in SQLite!
    bridges = store.list_proved_child_bridges(int(item["id"]))
    assert len(bridges) >= 1

    st = get_proof_cluster_status(store)
    assert st["active"] is False
    assert st["cluster_proved"] == 1
    assert st["lemmas_verified_total"] >= 1
    assert len(st["recent_runs"]) == 1


def test_w1_direct_victory_sets_stop_event_and_wins_cleanly(tmp_path: Path) -> None:
    db_path = tmp_path / "cluster_w1.db"
    store = ExperienceStore(db_path)
    item = _seed_stage8_item(store, "Direct W1 Win")

    def fake_decompose(_item: dict) -> dict:
        return {
            "decomposer_model": "codebot-3.0-8b",
            "subgoal_a": {"title": "Sub A", "lean_target": None},
            "subgoal_b": {"title": "Sub B", "lean_target": None},
            "strategy_a_hints": ["direct"],
            "strategy_b_hints": ["alt"],
        }

    def fake_prove(lean_target: str, **kwargs) -> LeanProveResult:
        if kwargs.get("allow_pass1_heuristics", True):
            return _mk_res(
                True,
                winning_label="nlinarith",
                full_lean_code=lean_target + "\n  nlinarith",
            )
        time.sleep(0.08)
        return _mk_res(False, error_summary="stopped")

    out = run_cooperative_4worker_proof(
        db_path,
        item,
        prove_fn=fake_prove,
        decompose_fn=fake_decompose,
    )
    assert out["proved"] is True
    assert out["winning_worker"] == "W1:DirectNeural"
    refreshed = store.fetch_stage8_queue(status="PROVED", limit=5)
    assert len(refreshed) == 1
    assert "4W-Cluster[W1:DirectNeural]" in refreshed[0]["winning_tactic"]


def test_cluster_mode_toggle_and_web_api(tmp_path: Path) -> None:
    db_path = tmp_path / "cluster_api.db"
    app = create_app(
        db_path=db_path,
        checkpoints_dir=tmp_path / "ckpts",
        start_engine=False,
        default_parallel_workers=6,
    )
    client = TestClient(app)

    r1 = client.get("/api/cluster-prover/status")
    assert r1.status_code == 200
    assert r1.json()["enabled"] is True
    assert r1.json()["parallel_workers"] == 6

    r2 = client.post("/api/cluster-prover/toggle", json={"enabled": False})
    assert r2.status_code == 200
    assert r2.json()["enabled"] is False
    assert is_cluster_proof_mode_enabled(ExperienceStore(db_path)) is False

    set_cluster_proof_mode(ExperienceStore(db_path), True)
    r3 = client.get("/api/cluster-prover/status")
    assert r3.json()["enabled"] is True


def test_two_way_help_desk_round2_relay_and_lifeline(tmp_path: Path) -> None:
    """W1 gets stuck with an unsolved Lean goal `⊢ 0 ≤ (a - b) ^ 2` in Round 1,
    posts it to the Help Desk; Round 2 calls Specialist Lifeline, W2 proves W1's exact
    residual subgoal as a Lean `private lemma`, and W1/W4 re-attack WITH that lemma
    literally injected into the `.lean` file and win!"""
    db_path = tmp_path / "relay_test.db"
    store = ExperienceStore(db_path)
    item = _seed_stage8_item(store, "Two-Way Relay Theorem")
    # Mark non-external so unit test stays fast without triggering open-conjecture re-check
    store.update_stage8_target(int(item["id"]), status="QUEUED", error_summary="")
    item["is_external_open"] = False

    # Verify residual goal extraction directly
    sub_lean, sub_title = extract_residual_subgoal_lean(
        item["lean_target"],
        "unsolved goals\na b : ℝ\n⊢ 0 ≤ (a - b) ^ 2",
        target_id=int(item["id"]),
        seq_idx=1,
    )
    assert sub_lean is not None
    assert "lemma cluster_" in sub_lean and "0 ≤ (a - b) ^ 2" in sub_lean
    assert "0 ≤ (a - b) ^ 2" in sub_title

    def fake_decompose(_item: dict) -> dict:
        return {
            "decomposer_model": "codebot-3.0-8b",
            "subgoal_a": {"title": "Sub A", "lean_target": None},
            "subgoal_b": {"title": "Sub B", "lean_target": None},
            "strategy_a_hints": ["Try direct"],
            "strategy_b_hints": ["Try alt"],
        }

    lifeline_hits = {"called": 0}

    def fake_lifeline(_item: dict, _board) -> dict:
        lifeline_hits["called"] += 1
        return {
            "sci_model": "sciencebot-mk8-8b",
            "code_model": "codebot-3.0-8b",
            "sci_insight": "Rewrite a^2 + b^2 - 2*a*b as (a - b)^2 >= 0",
            "bridge_a": {"title": "Lifeline Bridge", "lean_target": None},
            "bridge_b": {"title": "Lifeline Bridge B", "lean_target": None},
            "r2_strategy_a": ["Call the injected help lemma directly with linarith"],
            "r2_strategy_b": ["Call the injected help lemma via nlinarith"],
        }

    def fake_prove(lean_target: str, **kwargs) -> LeanProveResult:
        is_main = "theorem hard_ineq" in lean_target
        # Teammate W2/W3 solving W1's stuck residual subgoal from Help Desk!
        if not is_main and "_help_" in lean_target:
            return _mk_res(
                True,
                name="cluster_1_help_1",
                winning_label="positivity",
                full_lean_code=lean_target + "\n  positivity",
            )
        # Main theorem succeeds ONLY once teammate's verified help lemma is ACTUALLY injected into `.lean`!
        if is_main and "private lemma cluster_" in lean_target and "_help_" in lean_target:
            return _mk_res(
                True,
                winning_label="linarith_with_teammate_lemma",
                full_lean_code=lean_target + "\n  linarith [cluster_1_help_1 a b]",
            )
        # W1 gets stuck and emits an unsolved Lean goal!
        return _mk_res(
            False,
            error_summary="unsolved goals\na b : ℝ\n⊢ 0 ≤ (a - b) ^ 2",
            rejected_tactics=(("ring", "ring failed"),),
        )

    out = run_cooperative_4worker_proof(
        db_path,
        item,
        prove_fn=fake_prove,
        decompose_fn=fake_decompose,
        lifeline_fn=fake_lifeline,
        overall_budget_s=60.0,
    )
    assert out["proved"] is True
    assert out["verified_lemmas_count"] >= 1
    assert out["saved_bridges_count"] >= 1
    assert any(m["kind"] == "assist" for m in out["relay_messages"])
    assert any(m["kind"] == "lemma" for m in out["relay_messages"])


def test_round2_specialist_lifeline_triggers_when_round1_stalls(tmp_path: Path) -> None:
    """When Round 1 stalls without a residual goal, Round 2 calls Specialist Lifeline
    (ScienceBot Mk8 + CodeBot 3.0), W2 proves the Lifeline bridge lemma, injects it into `.lean`,
    and W1/W4 win in Round 2!"""
    db_path = tmp_path / "lifeline_r2.db"
    store = ExperienceStore(db_path)
    item = _seed_stage8_item(store, "Lifeline Round 2 Theorem")
    item["is_external_open"] = False

    def fake_decompose(_item: dict) -> dict:
        return {
            "decomposer_model": "codebot-3.0-8b",
            "subgoal_a": {"title": "Sub A", "lean_target": None},
            "subgoal_b": {"title": "Sub B", "lean_target": None},
            "strategy_a_hints": ["Try direct"],
            "strategy_b_hints": ["Try alt"],
        }

    lifeline_hits = {"called": 0}

    def fake_lifeline(_item: dict, _board) -> dict:
        lifeline_hits["called"] += 1
        return {
            "sci_model": "sciencebot-mk8-8b",
            "code_model": "codebot-3.0-8b",
            "sci_insight": "Use nonnegativity of (a - b)^2",
            "bridge_a": {
                "title": "Lifeline Square Nonneg",
                "lean_target": "import Mathlib\n\nlemma cluster_1_r2_a (a b : ℝ) : 0 ≤ (a - b) ^ 2 := by",
            },
            "bridge_b": {"title": "Lifeline B", "lean_target": None},
            "r2_strategy_a": ["Call private lemma cluster_1_r2_a with linarith"],
            "r2_strategy_b": ["Call private lemma cluster_1_r2_a with nlinarith"],
        }

    def fake_prove(lean_target: str, **kwargs) -> LeanProveResult:
        is_main = "theorem hard_ineq" in lean_target
        if not is_main and "cluster_1_r2_a" in lean_target:
            return _mk_res(
                True,
                name="cluster_1_r2_a",
                winning_label="positivity",
                full_lean_code=lean_target + "\n  positivity",
            )
        if is_main and "private lemma cluster_1_r2_a" in lean_target:
            return _mk_res(
                True,
                winning_label="linarith_with_lifeline_lemma",
                full_lean_code=lean_target + "\n  linarith [cluster_1_r2_a a b]",
            )
        return _mk_res(False, error_summary="linarith failed", rejected_tactics=(("linarith", "failed"),))

    out = run_cooperative_4worker_proof(
        db_path,
        item,
        prove_fn=fake_prove,
        decompose_fn=fake_decompose,
        lifeline_fn=fake_lifeline,
        overall_budget_s=60.0,
    )
    assert out["proved"] is True
    assert out["rounds_used"] == 2
    assert out["lifeline_used"] is True
    assert lifeline_hits["called"] == 1
    assert out["winning_worker"] in ("W1:Round2Assisted", "W4:Round2Relay")
    assert any(m["kind"] == "lifeline" for m in out["relay_messages"])


def test_build_enriched_lean_target_injects_private_lemmas() -> None:
    base = "import Mathlib.Tactic\n\ntheorem main_thm (x : ℝ) : 0 ≤ x ^ 2 + 1 := by"
    enriched = build_enriched_lean_target(
        base,
        [
            {
                "name": "sub_sq",
                "full_code": "import Mathlib.Tactic\n\nlemma sub_sq (x : ℝ) : 0 ≤ x ^ 2 := by\n  positivity",
            }
        ],
    )
    assert "private lemma sub_sq" in enriched
    assert enriched.index("private lemma sub_sq") < enriched.index("theorem main_thm")


def test_critic_preflight_catches_false_trivial_and_offtopic_subgoals() -> None:
    main = "import Mathlib\n\ntheorem hard_ineq (a b : ℝ) : a ^ 2 + b ^ 2 ≥ 2 * a * b := by"
    # Good subgoal passes
    ok = critic_audit_subgoal(
        main,
        "import Mathlib\n\nlemma sub_good (a b : ℝ) : 0 ≤ (a - b) ^ 2 := by",
        title="Nonneg Square",
    )
    assert ok["ok"] is True

    # Trivial tautology rejected
    triv = critic_audit_subgoal(main, "import Mathlib\n\nlemma sub_triv : 0 = 0 := by", title="Trivial")
    assert triv["ok"] is False and "Trivial" in triv["reason"]

    # Cheat construct rejected
    cheat = critic_audit_subgoal(main, "import Mathlib\n\naxiom sub_cheat (a b : ℝ) : 0 ≤ a", title="Cheat")
    assert cheat["ok"] is False and "Forbidden" in cheat["reason"]

    # False numerical subgoal rejected BEFORE W2/W3 waste time!
    false_sub = critic_audit_subgoal(
        main,
        "import Mathlib\n\nlemma sub_false (a : ℝ) : a ^ 2 ≤ a := by",
        title="False Bound",
    )
    assert false_sub["ok"] is False and "falsified" in false_sub["reason"].lower()

    # Off-topic subgoal rejected
    off = critic_audit_subgoal(
        main,
        "import Mathlib\n\nlemma sub_off (p q : Prop) : p ∧ q → q ∧ p := by",
        title="Off Topic",
        run_falsifier=False,
    )
    assert off["ok"] is False and "Off-topic" in off["reason"]


def test_critic_postproof_denies_cheats_and_statement_drift_end_to_end(tmp_path: Path) -> None:
    db_path = tmp_path / "critic_e2e.db"
    store = ExperienceStore(db_path)
    item = _seed_stage8_item(store, "Critic Integrity Guard")
    item["is_external_open"] = False

    # Direct post-proof audit unit checks
    c_cheat = critic_audit_winning_proof(
        item["lean_target"],
        item["lean_target"] + "\n  sorry",
    )
    assert c_cheat["ok"] is False and "Cheat" in c_cheat["reason"]

    c_drift = critic_audit_winning_proof(
        item["lean_target"],
        "import Mathlib\n\ntheorem hard_ineq (a b : ℝ) : a ^ 2 + b ^ 2 ≥ 0 := by\n  positivity",
    )
    assert c_drift["ok"] is False and "Statement drift" in c_drift["reason"]

    c_clean = critic_audit_winning_proof(
        item["lean_target"],
        item["lean_target"] + "\n  nlinarith [sq_nonneg (a - b)]",
    )
    assert c_clean["ok"] is True

    # End-to-end: W1 tries a statement-drifted proof (Critic MUST deny!), W4 submits clean proof -> W4 wins!
    def fake_decompose(_item: dict) -> dict:
        return {
            "decomposer_model": "codebot-3.0-8b",
            "subgoal_a": {"title": "Bad Trivial", "lean_target": "import Mathlib\n\nlemma sub_triv : 0 = 0 := by"},
            "subgoal_b": {"title": "Sub B", "lean_target": None},
            "strategy_a_hints": ["direct"],
            "strategy_b_hints": ["alt"],
        }

    def fake_prove(lean_target: str, **kwargs) -> LeanProveResult:
        if kwargs.get("allow_pass1_heuristics", True):
            # W1 attempts a sneaky weakened statement!
            return _mk_res(
                True,
                winning_label="sneaky_weakened",
                full_lean_code="import Mathlib\n\ntheorem hard_ineq (a b : ℝ) : a ^ 2 + b ^ 2 ≥ 0 := by\n  positivity",
            )
        time.sleep(0.06)
        return _mk_res(
            True,
            winning_label="honest_nlinarith",
            full_lean_code=lean_target + "\n  nlinarith [sq_nonneg (a - b)]",
        )

    out = run_cooperative_4worker_proof(
        db_path,
        item,
        prove_fn=fake_prove,
        decompose_fn=fake_decompose,
    )
    assert out["proved"] is True
    assert out["winning_worker"] != "W1:DirectNeural"
    assert out["critic_stats"]["subgoals_rejected"] >= 1
    assert out["critic_stats"]["proofs_rejected"] >= 1
    assert out["critic_stats"]["proofs_passed"] >= 1
    assert any(m["kind"] == "critic_reject" for m in out["relay_messages"])
    assert any(m["kind"] == "critic_pass" for m in out["relay_messages"])

    # Bridge Critic unit check
    b_bad = critic_audit_bridge_lemma(item["lean_target"], {"full_code": "lemma t : 0 = 0 := by rfl", "lean_target": "lemma t : 0 = 0 := by"})
    assert b_bad["ok"] is False


def test_fleet_worker_control_and_universal_cluster_key(tmp_path: Path) -> None:
    db_path = tmp_path / "fleet_api.db"
    app = create_app(
        db_path=db_path,
        checkpoints_dir=tmp_path / "ckpts",
        auth_token="initial_node_token_123",
        start_engine=False,
        default_parallel_workers=4,
    )
    client = TestClient(app)

    # Unauthenticated control must be rejected (401)
    r_unauth = client.post("/api/fleet/workers/control", json={"target_url": "local", "parallel_workers": 6})
    assert r_unauth.status_code == 401

    # Listing fleet workers works and shows local PC with full stats + activity
    r_list = client.get("/api/fleet/workers")
    assert r_list.status_code == 200
    body = r_list.json()
    assert body["universal_key_active"] is True
    assert len(body["nodes"]) >= 1
    assert body["nodes"][0]["is_local"] is True
    assert "completed_equations" in body["nodes"][0]["stats"]
    assert "lean4_verified" in body["nodes"][0]["stats"]
    assert "active_workers" in body["nodes"][0]["activity"]
    assert "recent_events" in body["nodes"][0]["activity"]

    # Set a brand-new Universal Cluster Key using initial token
    r_key = client.post(
        "/api/fleet/universal-key",
        headers={"X-Math-Whiz-Token": "initial_node_token_123"},
        json={"key": "universal_master_key_999", "sync_peers": False},
    )
    assert r_key.status_code == 200
    assert r_key.json()["ok"] is True

    # Control workers & cluster mode using the NEW Universal Cluster Key!
    r_ctrl = client.post(
        "/api/fleet/workers/control",
        headers={"X-Math-Whiz-Token": "universal_master_key_999"},
        json={
            "target_url": "local",
            "parallel_workers": 7,
            "finetune_threads": 10,
            "auto_pilot": False,
            "cluster_enabled": False,
        },
    )
    assert r_ctrl.status_code == 200
    assert r_ctrl.json()["ok"] is True

    r_after = client.get("/api/fleet/workers").json()
    loc = r_after["nodes"][0]
    assert loc["parallel_workers"] == 7
    assert loc["finetune_threads"] == 10
    assert loc["auto_pilot"] is False
    assert loc["cluster_enabled"] is False

    # Rival Fighting Style + Independent Brain divergence test
    r_riv = client.post(
        "/api/fleet/workers/control",
        headers={"X-Math-Whiz-Token": "universal_master_key_999"},
        json={
            "target_url": "local",
            "rival_style": "analytic_architect",
            "independent_brain": True,
        },
    )
    assert r_riv.status_code == 200
    rp_now = client.get("/api/rival/profile").json()
    assert rp_now["style"] == "analytic_architect"
    assert rp_now["independent_brain"] is True

    # Verify order_stage8_for_rival prioritizes analytic_calculus over putnam_algebra for analytic_architect!
    from math_whiz.rival_profile import order_stage8_for_rival

    ordered = order_stage8_for_rival(
        ExperienceStore(db_path),
        [
            {"id": 1, "track": "putnam_algebra", "difficulty": 3, "is_external_open": True, "attempts": 0},
            {"id": 2, "track": "analytic_calculus", "difficulty": 3, "is_external_open": True, "attempts": 0},
        ],
    )
    assert ordered[0]["id"] == 2

    # 8 workers exposes max_clusters == 2 (2x4W concurrent squads!)
    client.post(
        "/api/fleet/workers/control",
        headers={"X-Math-Whiz-Token": "universal_master_key_999"},
        json={"target_url": "local", "parallel_workers": 8},
    )
    st8 = client.get("/api/cluster-prover/status").json()
    assert st8["parallel_workers"] == 8
    assert st8["max_clusters"] == 2


def test_real_math_tautology_filter_and_benchmark_requeue(tmp_path: Path) -> None:
    from math_whiz.stage8_curriculum import requeue_real_benchmark_targets

    main = "import Mathlib\n\ntheorem hard_sum (n : ℕ) (x : Fin n → ℝ) : 0 ≤ ∑ i : Fin n, (x i) ^ 2 := by"
    # 1. Reflexive Finset sum tautology (`∑ i, x i = ∑ i, x i`) MUST be rejected!
    refl_lem = "import Mathlib\n\nlemma cluster_1650_r2_a (n : ℕ) (npos : n > 0) (x : Fin n → ℝ) : ∑ i : Fin n, x i = ∑ i : Fin n, x i := by\n  norm_num"
    v_refl = critic_audit_bridge_lemma(main, {"lean_target": refl_lem, "full_code": refl_lem})
    assert v_refl["ok"] is False

    # 2. Hypothesis-projection tautology (`0 ≤ x ∧ x ≤ 2π ∧ ... → x ≤ 2π`) MUST be rejected!
    proj_lem = "import Mathlib\n\nlemma cluster_895_r2_b (x : ℝ) : 0 ≤ x ∧ x ≤ 2 * Real.pi ∧ Real.tan (2 * x) = Real.cos (x / 2) → x ≤ 2 * Real.pi := by\n  simp_all"
    v_proj = critic_audit_bridge_lemma(main, {"lean_target": proj_lem, "full_code": proj_lem})
    assert v_proj["ok"] is False

    # 3. requeue_real_benchmark_targets pulls comp9:minif2f & pack:* ONLY, ignoring toy 1.5b / bridge / practice!
    store = ExperienceStore(tmp_path / "real_math.db")
    t_real = store.enqueue_stage8_target(
        signature="sig_m2f_1", title="MiniF2F amc12a_2002_p1", track="putnam_algebra", domain="algebra",
        difficulty=3, statement="real m2f", lean_target="import Mathlib\ntheorem t1 (x : ℝ) : x^2 ≥ 0 := by",
        is_external_open=True, source="comp9:minif2f",
    )
    t_toy = store.enqueue_stage8_target(
        signature="sig_toy_1", title="Toy 1.5B drill", track="putnam_algebra", domain="algebra",
        difficulty=1, statement="toy", lean_target="import Mathlib\ntheorem t2 (x : ℝ) : x^2 ≥ 0 := by",
        is_external_open=False, source="llm_proposer:mathwhiz-distill:1.5b",
    )
    store.update_stage8_target(t_real, status="DEFERRED", error_summary="linarith failed")
    store.update_stage8_target(t_toy, status="DEFERRED", error_summary="linarith failed")

    n_req = requeue_real_benchmark_targets(store, max_requeue=10)
    assert n_req == 1
    assert store.get_stage8_target(t_real)["status"] == "QUEUED"
    assert store.get_stage8_target(t_toy)["status"] == "DEFERRED"






