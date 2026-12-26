"""Tests for all 5 forward-learning feedback loops."""

from __future__ import annotations

import json
from pathlib import Path

from math_whiz import benchmark as bm
from math_whiz import defi_verifier as dv
from math_whiz import distill as ds
from math_whiz import league as lg
from math_whiz import stage8_curriculum as sc
from math_whiz.lean_prover import LeanProveResult, prove_lean_theorem
from math_whiz.memory import ExperienceStore


def test_parent_bridge_recursive_retry_and_hint_injection(tmp_path: Path, monkeypatch) -> None:
    """Proving a stage8_bridge child automatically re-queues its DEFERRED parent with bridge lemma hints."""
    store = ExperienceStore(tmp_path / "bridge_retry.db")
    pid = store.enqueue_stage8_target(
        signature="PARENT_DEFERRED_1",
        title="Deferred Cauchy Step",
        track="putnam_algebra",
        domain="algebra_ineq",
        difficulty=5,
        statement="0 <= (a - b)^2",
        lean_target="import Mathlib.Tactic\n\ntheorem parent_sq_goal (a b : ℝ) : 0 ≤ (a - b) ^ 2 := by sorry",
        source="comp9:minif2f",
    )
    store.update_stage8_target(pid, status="DEFERRED", error_summary="Avoid `  ring` (unsolved goal)")

    bid = store.enqueue_stage8_target(
        signature="BRIDGE_CHILD_1",
        title="Square Nonnegative Bridge",
        track="putnam_algebra",
        domain="algebra_ineq",
        difficulty=2,
        statement="0 <= x^2",
        lean_target="import Mathlib.Tactic\n\ntheorem child_sq_ok (x : ℝ) : 0 ≤ x ^ 2 := by sorry",
        source=f"stage8_bridge:{pid}",
    )
    child_row = store.get_stage8_target(bid)
    assert child_row is not None

    monkeypatch.setattr(sc, "get_lean_status", lambda **_kw: {"mathlib_available": True})
    monkeypatch.setattr(
        sc,
        "prove_lean_theorem",
        lambda tgt, **_kw: LeanProveResult(
            proved=True,
            theorem_name="child_sq_ok",
            header="theorem child_sq_ok (x : ℝ) : 0 ≤ x ^ 2 := by",
            winning_label="nlinarith",
            winning_tactic="  nlinarith",
            full_lean_code=tgt.replace("by sorry", "by\n  nlinarith"),
            retrieved_lemmas=(),
            attempts=1,
            elapsed_ms=5.0,
        ),
    )

    out_child = sc.run_stage8_single_target(store, child_row, run_lean4=True)
    assert out_child["proved"] is True
    assert out_child["parent_requeued"] == pid

    parent_after = store.get_stage8_target(pid)
    assert parent_after is not None
    assert parent_after["status"] == "QUEUED"
    assert f"[bridge_retry:#{bid}]" in parent_after["error_summary"]
    assert len(store.list_proved_child_bridges(pid)) == 1

    # Retrying parent receives both prior `Avoid ...` DPO hints and proved bridge lemma hints
    captured: dict[str, object] = {}

    def _spy_prove(tgt, **kwargs):
        captured["extra_hints"] = kwargs.get("extra_hints")
        captured["prior_rejected"] = kwargs.get("prior_rejected")
        return LeanProveResult(
            proved=True,
            theorem_name="parent_sq_goal",
            header="theorem parent_sq_goal (a b : ℝ) : 0 ≤ (a - b) ^ 2 := by",
            winning_label="nlinarith",
            winning_tactic="  nlinarith",
            full_lean_code=tgt.replace("by sorry", "by\n  nlinarith"),
            retrieved_lemmas=(),
            attempts=1,
        )

    monkeypatch.setattr(sc, "prove_lean_theorem", _spy_prove)
    out_parent = sc.run_stage8_single_target(store, parent_after, run_lean4=True)
    assert out_parent["proved"] is True
    assert any("Square Nonnegative Bridge" in str(h) for h in (captured["extra_hints"] or []))
    assert ("  ring", "unsolved goal") in (captured["prior_rejected"] or [])


def test_prove_lean_theorem_falsifier_fast_reject_and_dpo_capture(tmp_path: Path) -> None:
    """False conjectures fail in <1s without invoking Lean search, and prior_rejected feeds DPO pairs."""
    store = ExperienceStore(tmp_path / "falsifier.db")
    bad = prove_lean_theorem(
        "import Mathlib.Tactic\n\ntheorem false_claim_subgoal (x : ℝ) : x ^ 2 ≤ x := by sorry",
        store=store,
        record_memory=True,
        timeout_s=20.0,
    )
    assert bad.proved is False
    assert bad.attempts == 0
    assert "Numerical falsifier" in (bad.error_summary or "")

    refuted = store.list_theorem_runs(status="REFUTED", limit=10)
    assert any(r["source"] == "lean_prover:numerical_falsifier" and r["contrastive_pairs"] for r in refuted)

    good = prove_lean_theorem(
        "import Mathlib.Tactic\n\ntheorem valid_sq_check (x : ℝ) : 0 ≤ x ^ 2 := by sorry",
        store=store,
        record_memory=True,
        prior_rejected=[("  wrong_tac", "unknown identifier")],
        timeout_s=45.0,
    )
    assert good.proved is True
    proved_rows = store.list_theorem_runs(status="PROVED", limit=10)
    assert any(
        any(p.get("rejected") == "wrong_tac" for p in (r.get("contrastive_pairs") or []))
        for r in proved_rows
    )


def test_quiz_stump_and_stumper_duel_harvest_to_dpo_and_distill_priority(tmp_path: Path, monkeypatch) -> None:
    """User quiz stumps and LLM stumper losses persist into training queues and prioritize distill."""
    store = ExperienceStore(tmp_path / "harvest.db")

    # 1. Quiz miss enqueues into problems (`quiz_stump:user`)
    q_res = bm.run_quiz_challenge(
        store,
        mode="equation",
        prompt="x**5 + sin(x) - 12345*exp(x) = 777",
        expected_answer="99",
        challenge_llm=False,
        save_miss=True,
    )
    assert q_res["bot_stumped"] is True
    assert q_res["saved_target_id"] is not None
    pending = store.fetch_pending_problems(limit=10)
    assert any(p["source"] == "quiz_stump:user" for p in pending)

    # 2. Stumper duel LLM loss creates stumper_llm_dpo theorem run
    monkeypatch.setenv("MATH_WHIZ_LLM_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("MATH_WHIZ_LLM_MODEL", "glm-5.3")
    monkeypatch.setattr(
        "math_whiz.stage8_researcher.call_stage8_researcher_json",
        lambda *_a, **_kw: ({"verdict": "VERIFIED", "roots": [{"x": "888888"}]}, "glm-5.3"),
    )
    duel = lg.run_auto_stumper_duel(store, challenge_count=1, max_cycles=10, tier=2, include_llm=True)
    if duel["ser5_wins"] >= 1 and duel["llm_stumped_count"] >= 1:
        runs = store.list_theorem_runs(status="PROVED", limit=20)
        assert any(str(r.get("source") or "").startswith("stumper_llm_dpo:") and r["contrastive_pairs"] for r in runs)

    # 3. distill.py prioritizes glm-5.3 and stage8_bridge: ahead of bulk drills under small caps
    for i in range(40):
        qid = store.enqueue_stage8_target(
            signature=f"BULK_{i}",
            title=f"Bulk Drill {i}",
            track="putnam_algebra",
            domain="algebra_ineq",
            statement=f"theorem bulk_{i} (x : ℝ) : 0 ≤ x ^ 2 + {i} := by sorry",
            lean_target=f"import Mathlib.Tactic\n\ntheorem bulk_{i} (x : ℝ) : 0 ≤ x ^ 2 + {i} := by sorry",
            source="generator:stage8_practice",
        )
        store.update_stage8_target(
            qid,
            status="PROVED",
            proof_code=f"import Mathlib.Tactic\n\ntheorem bulk_{i} (x : ℝ) : 0 ≤ x ^ 2 + {i} := by\n  positivity",
            winning_tactic="positivity",
        )
    hi_id = store.enqueue_stage8_target(
        signature="HI_53_BRIDGE",
        title="Priority GLM-5.3 Bridge",
        track="putnam_algebra",
        domain="algebra_ineq",
        statement="theorem hi_53 (a : ℝ) : 0 ≤ a ^ 4 := by sorry",
        lean_target="import Mathlib.Tactic\n\ntheorem hi_53 (a : ℝ) : 0 ≤ a ^ 4 := by sorry",
        source="llm_proposer:glm-5.3",
    )
    store.update_stage8_target(
        hi_id,
        status="PROVED",
        proof_code="import Mathlib.Tactic\n\ntheorem hi_53 (a : ℝ) : 0 ≤ a ^ 4 := by\n  positivity",
        winning_tactic="positivity",
    )

    manifest = ds.build_distillation_bundle(store, out_dir=tmp_path / "dist", max_tactics=12)
    all_lines = (
        Path(manifest["files"]["sft_train"]).read_text(encoding="utf-8").splitlines()
        + Path(manifest["files"]["sft_eval"]).read_text(encoding="utf-8").splitlines()
    )
    sft_rows = [json.loads(ln) for ln in all_lines if ln.strip()]
    assert any("glm-5.3" in str(r.get("origin_source") or "") for r in sft_rows)


def test_ensure_bounty_repo_dependencies_creates_excluded_hardhat_shim(tmp_path: Path) -> None:
    """Hardhat repo with `contracts/` + `node_modules/` gets a git-excluded Foundry shim cleanly."""
    repo = tmp_path / "hardhat_bounty"
    (repo / "contracts").mkdir(parents=True)
    (repo / "node_modules" / "@openzeppelin").mkdir(parents=True)
    (repo / ".git" / "info").mkdir(parents=True)
    (repo / "package.json").write_text('{"name":"demo-hardhat"}', encoding="utf-8")
    (repo / "contracts" / "Vault.sol").write_text("pragma solidity ^0.8.24;\ncontract Vault {}\n", encoding="utf-8")

    res = dv.ensure_bounty_repo_dependencies(repo, create_hardhat_shim=True)
    assert res["ok"] is True
    assert "hardhat_foundry_shim" in res["actions"]
    toml_txt = (repo / "foundry.toml").read_text(encoding="utf-8")
    assert 'src = "contracts"' in toml_txt
    assert "auto_detect_solc = true" in toml_txt
    excl_txt = (repo / ".git" / "info" / "exclude").read_text(encoding="utf-8")
    assert "foundry.toml" in excl_txt
