"""Tests for the 4-Worker Cooperative Proof Cluster."""
from __future__ import annotations

from pathlib import Path
import time

from fastapi.testclient import TestClient

from math_whiz.lean_prover import LeanProveResult
from math_whiz.memory import ExperienceStore
from math_whiz.proof_cluster import (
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
        if "cluster_1_sub_a" in lean_target:
            return _mk_res(
                True,
                name="cluster_1_sub_a",
                winning_label="positivity",
                full_lean_code=lean_target + "\n  positivity",
            )
        if "cluster_1_sub_b" in lean_target:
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
    assert any("VERIFIED HELPER LEMMA" in h for h in w4_seen["extra_hints"])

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
