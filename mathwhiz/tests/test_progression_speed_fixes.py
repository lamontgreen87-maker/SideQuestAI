"""Regression tests for Stage 8/9 progression speed fixes."""

from __future__ import annotations

from pathlib import Path
import time

from math_whiz.engine import EngineCoordinator
from math_whiz.grad_mathlib import _is_noisy_lemma_name, _module_allowed_by_imports
from math_whiz.memory import ExperienceStore
from math_whiz.stage8_curriculum import (
    _stage8_pack_priority,
    remediate_deferred_stage8_targets,
    requeue_recoverable_deferred_targets,
    synthesize_stage8_bridge_lemmas,
)


def test_bridge_recursion_capped_at_depth_one(tmp_path: Path, monkeypatch) -> None:
    store = ExperienceStore(tmp_path / "bridge_cap.db")
    parent_id = store.enqueue_stage8_target(
        signature="BRIDGE_PARENT::1",
        title="[Bridge #100] Broken Child Bridge",
        track="putnam_algebra",
        domain="algebra_ineq",
        difficulty=3,
        statement="a <= b",
        lean_target="import Mathlib.Tactic\n\ntheorem child_bridge (a : ℝ) : a ≤ a := by sorry",
        is_external_open=False,
        source="stage8_bridge:100",
    )
    row = store.get_stage8_target(parent_id)
    assert row is not None

    called = {"n": 0}

    def _boom(*args, **kwargs):
        called["n"] += 1
        return ({"bridges": []}, "fake")

    monkeypatch.setattr("math_whiz.stage8_curriculum.call_stage8_researcher_json", _boom)
    assert synthesize_stage8_bridge_lemmas(store, row, "error") == []
    assert called["n"] == 0

    store.update_stage8_target(parent_id, status="DEFERRED", error_summary="Unknown identifier dx")
    rem = remediate_deferred_stage8_targets(store, max_parents=2, max_bridges_per_parent=2)
    assert rem["parents_checked"] == 0
    assert rem["bridges_spawned"] == 0
    assert called["n"] == 0


def test_requeue_prioritizes_packs_and_handles_olean_errors(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "requeue_prio.db")
    id_bridge = store.enqueue_stage8_target(
        signature="RQ::BRG",
        title="[Bridge #9] Failed Bridge",
        track="putnam_algebra",
        domain="algebra_ineq",
        difficulty=2,
        statement="x = x",
        lean_target="import Mathlib.Tactic\n\ntheorem b1 (x : ℝ) : x = x := by sorry",
        is_external_open=False,
        source="stage8_bridge:9",
    )
    id_minif2f = store.enqueue_stage8_target(
        signature="RQ::MF2F",
        title="MiniF2F Target",
        track="putnam_algebra",
        domain="algebra",
        difficulty=4,
        statement="x = x",
        lean_target="import Mathlib\n\ntheorem m1 (x : ℝ) : x = x := by sorry",
        is_external_open=True,
        source="comp9:minif2f",
    )
    id_geom7 = store.enqueue_stage8_target(
        signature="RQ::GEOM7",
        title="Geom v7 Stewart",
        track="euclidean_geometry",
        domain="euclidean_geometry",
        difficulty=4,
        statement="x = x",
        lean_target="import Mathlib.Tactic\n\ntheorem g1 (x : ℝ) : x = x := by sorry",
        is_external_open=True,
        source="pack:stage8_geometry_advanced_v7.lean",
    )
    store.update_stage8_target(id_bridge, status="DEFERRED", error_summary="Unknown identifier `dx`")
    store.update_stage8_target(id_minif2f, status="DEFERRED", error_summary="Unknown identifier `tendsto_iterate_efixedPoint` | Avoid `simp only [SeparationQuotient.dist_mk]`")
    store.update_stage8_target(id_geom7, status="DEFERRED", error_summary="failed to read file 'C:\\math whiz\\...\\DedekindEta.olean.private' | Avoid `simp only [...]`")

    assert _stage8_pack_priority({"source": "pack:stage8_geometry_advanced_v7.lean"}) < _stage8_pack_priority({"source": "comp9:minif2f"})

    n = requeue_recoverable_deferred_targets(store, max_requeue=1, retry_tag="[speed_opt_v1]")
    assert n == 1
    g7 = store.get_stage8_target(id_geom7)
    mf = store.get_stage8_target(id_minif2f)
    br = store.get_stage8_target(id_bridge)
    assert g7 is not None and g7["status"] == "QUEUED"
    assert "| Avoid" not in str(g7["error_summary"])
    assert mf is not None and mf["status"] == "DEFERRED"
    assert br is not None and br["status"] == "DEFERRED"

    # Second requeue gets minif2f but never the stage8_bridge item
    n2 = requeue_recoverable_deferred_targets(store, max_requeue=5, retry_tag="[speed_opt_v1]")
    assert n2 == 1
    assert store.get_stage8_target(id_minif2f)["status"] == "QUEUED"
    assert store.get_stage8_target(id_bridge)["status"] == "DEFERRED"


def test_lemma_noise_and_import_scope_filters() -> None:
    assert _is_noisy_lemma_name("tendsto_iterate_efixedPoint", ["real", "sum"]) is True
    assert _is_noisy_lemma_name("SeparationQuotient.dist_mk", ["dist", "real"]) is True
    assert _is_noisy_lemma_name("Foo._private_bar", ["foo"]) is True
    assert _is_noisy_lemma_name("Real.exp_add", ["exp", "real"]) is False

    imps = ("import Mathlib.Tactic", "import Mathlib.Analysis.InnerProductSpace.Basic")
    assert _module_allowed_by_imports("Mathlib.Analysis.InnerProductSpace.PiL2", imps) is True
    assert _module_allowed_by_imports("Mathlib.Algebra.Order.Ring.Basic", imps) is True
    assert _module_allowed_by_imports("Mathlib.NumberTheory.ModularForms.DedekindEta", imps) is False
    assert _module_allowed_by_imports("Mathlib.NumberTheory.ModularForms.DedekindEta", ("import Mathlib",)) is True


def test_saturated_stage7_sleep_cadence_throttles(tmp_path: Path, monkeypatch) -> None:
    store = ExperienceStore(tmp_path / "sat_sleep.db")
    monkeypatch.setattr("math_whiz.engine.compute_evolution_ladder", lambda _s: {"highest_verified_stage": 8})
    eng = EngineCoordinator(db_path=tmp_path / "sat_sleep.db", checkpoints_dir=tmp_path / "ckpts")
    eng._last_sleep_at = time.time() - 3600.0  # 1 hour ago
    eng._rounds_since_lesson = 10

    fake_stats = {
        "unlearned_traces": 500,
        "positive_traces": 5000,
        "active_checkpoint": {
            "promoted": True,
            "metrics": {
                "r1_blend_solved": 13,
                "r1_pure_nn_solved": 13,
                "neural_blend": 0.95,
            },
        },
    }
    cad = eng._compute_lesson_cadence(store, stats=fake_stats)
    assert cad["effective_cooldown_sec"] >= 21600.0
    assert cad["effective_threshold"] >= 1500
    assert cad["sleep_due"] is False
    assert "R1-saturated" in cad["reason"]
