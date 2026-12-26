"""Unit tests for MathBot upgrades: LLM routing, Lean error repair, Stage 3 Grad progression, Tier-6 Hard Arena, and Distill reporting."""

from __future__ import annotations

import ast
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from math_whiz import distill as ds
from math_whiz import evolution as evo
from math_whiz import grad_math as gm
from math_whiz import grad_mathlib as gml
from math_whiz import lean_prover as lp
from math_whiz import llm_client as lc
from math_whiz import stage8_curriculum as sc
from math_whiz import stage8_researcher as sr
from math_whiz.engine import EngineCoordinator
from math_whiz.lean_kernel import LeanVerifyResult
from math_whiz.memory import ExperienceStore
from math_whiz.trainer import ARENA_BENCHMARK, ARENA_HARD_BENCHMARK


def test_resolve_local_math_model_prefers_distill_then_coder_over_sciencebot(monkeypatch) -> None:
    lc.clear_ollama_model_cache()
    monkeypatch.delenv("MATH_WHIZ_STRICT_MODEL", raising=False)

    # Case 1: Only sciencebot-mk5-8b and qwen2.5-coder:14b installed -> must select qwen2.5-coder:14b
    monkeypatch.setattr(lc, "list_local_ollama_models", lambda *_a, **_kw: ("sciencebot-mk5-8b:latest", "qwen2.5-coder:14b"))
    assert lc.resolve_local_math_model("http://127.0.0.1:11434/v1", "sciencebot-mk5-8b") == "qwen2.5-coder:14b"
    assert lc.resolve_local_math_model("http://127.0.0.1:11434/v1", "mathwhiz-distill:1.5b") == "qwen2.5-coder:14b"

    # Case 2: After Step 3 builds mathwhiz-distill:1.5b -> must prioritize mathwhiz-distill:1.5b
    monkeypatch.setattr(
        lc,
        "list_local_ollama_models",
        lambda *_a, **_kw: ("sciencebot-mk5-8b:latest", "qwen2.5-coder:14b", "mathwhiz-distill:1.5b"),
    )
    assert lc.resolve_local_math_model("http://127.0.0.1:11434/v1", "sciencebot-mk5-8b") == "mathwhiz-distill:1.5b"
    assert lc.resolve_local_math_model("http://127.0.0.1:11434/v1", "mathwhiz-distill:1.5b") == "mathwhiz-distill:1.5b"

    # Case 3: Remote URL or strict override leaves requested model untouched
    assert lc.resolve_local_math_model("https://openrouter.ai/api/v1", "sciencebot-mk5-8b") == "sciencebot-mk5-8b"
    monkeypatch.setenv("MATH_WHIZ_STRICT_MODEL", "1")
    assert lc.resolve_local_math_model("http://127.0.0.1:11434/v1", "sciencebot-mk5-8b") == "sciencebot-mk5-8b"

    # Integration across prover, researcher, and evolution stack status
    monkeypatch.delenv("MATH_WHIZ_STRICT_MODEL", raising=False)
    monkeypatch.setenv("MATH_WHIZ_PROVER_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("MATH_WHIZ_PROVER_MODEL", "sciencebot-mk5-8b")
    monkeypatch.setenv("MATH_WHIZ_RESEARCHER_MODEL", "sciencebot-mk5-8b")
    monkeypatch.setenv("MATH_WHIZ_LLM_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("MATH_WHIZ_LLM_MODEL", "sciencebot-mk5-8b")

    prop = lp.OpenAICompatTacticProposer()
    assert prop.model == "mathwhiz-distill:1.5b"
    _u, r_mod, _k, _loc = sr._resolve_researcher_llm()
    assert r_mod == "mathwhiz-distill:1.5b"
    st = evo._resolve_llm_stack_status()
    assert st["prover_model"] == "mathwhiz-distill:1.5b"
    assert st["primary_model"] == "mathwhiz-distill:1.5b"


def test_clean_tactic_item_strips_imports_and_headers_safely() -> None:
    malformed = (
        "```lean4\n"
        "import Mathlib.Tactic.Linarith\n"
        "open Polynomial Finset\n"
        "theorem putnam_1969_b6 (x : ℝ) : 0 ≤ x ^ 2 := by\n"
        "  have h : 0 ≤ x ^ 2 := by positivity\n"
        "  exact h\n"
        "```"
    )
    cleaned = lp._clean_tactic_item(malformed)
    assert "import " not in cleaned
    assert "theorem " not in cleaned
    assert cleaned.splitlines() == [
        "  have h : 0 ≤ x ^ 2 := by positivity",
        "  exact h",
    ]
    assert lp._clean_tactic_item("  import Mathlib.Tactic\n  sorry") == ""
    cands = lp._build_candidate_tactics(
        "theorem g (x : ℝ) : 0 ≤ x ^ 2 := by",
        ["Helper [Bridge #9]: 0 <= x^2 (via nlinarith)", "Real.add_one_le_exp"],
    )
    simp_tac = [tac for lbl, tac in cands if lbl == "mathlib_simp_nlinarith"]
    assert simp_tac == ["  simp only [Real.add_one_le_exp]\n  nlinarith"]


def test_mathlib_suffix_lookup_and_lean_error_repair_round2(tmp_path: Path, monkeypatch) -> None:
    ws = tmp_path / "lean_ws"
    mroot = ws / ".lake" / "packages" / "mathlib" / "Mathlib" / "Algebra" / "Polynomial"
    mroot.mkdir(parents=True)
    (mroot / "Eval.lean").write_text("-- stub", encoding="utf-8")

    db_file = ws / ".cache" / "mathlib_lemma_index_v2.sqlite"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_file))
    conn.execute("CREATE TABLE index_meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
    conn.execute("CREATE TABLE lemmas (id INTEGER PRIMARY KEY, module TEXT NOT NULL, name TEXT NOT NULL, signature TEXT NOT NULL)")
    conn.execute("INSERT INTO index_meta VALUES ('file_count', '1')")
    conn.execute(
        "INSERT INTO lemmas VALUES (0, 'Mathlib.Algebra.Polynomial.Eval', 'Polynomial.comp_iterate', '{P : Polynomial ℤ} : P.comp^[k] X = ...')"
    )
    conn.execute(
        "INSERT INTO lemmas VALUES (1, 'Mathlib.Logic.Function.Iterate', 'Function.iterate_succ_apply', 'f^[n + 1] x = f^[n] (f x)')"
    )
    conn.commit()
    conn.close()

    idx = gml.MathlibLemmaIndex(ws)
    hits = idx.lookup_by_suffix("Polynomial.comp_iter", limit=4)
    assert hits and hits[0].name == "Polynomial.comp_iterate"

    monkeypatch.setattr(lp, "get_mathlib_lemma_index", lambda _ws=None: idx)
    repaired = lp._repair_lemma_hints_from_error("error: Unknown constant `Polynomial.comp_iter`", workspace_dir=ws)
    assert any("Polynomial.comp_iterate" in h for h in repaired)

    # Verify prove_lean_theorem injects prior_rejected + repaired Mathlib hints into Round 2
    seen_calls: list[dict[str, object]] = []

    class _SpyProposer:
        def __init__(self) -> None:
            self.n = 0

        def propose_tactics(self, header, *, retrieved_lemmas=(), retrieved_proofs=(), prior_error=None):
            self.n += 1
            seen_calls.append({"round": self.n, "lemmas": list(retrieved_lemmas), "prior_error": prior_error})
            if self.n == 1:
                return (("bad_r1", "  rw [Polynomial.comp_iter]"),)
            return (("fixed_r2", "  nlinarith [sq_nonneg x]"),)

    def _fake_verify(code: str, **_kw) -> LeanVerifyResult:
        if "rw [Polynomial.comp_iter]" in code:
            return LeanVerifyResult(
                available=True,
                ok=False,
                sorry_free=False,
                lean_version="4.36.0",
                elapsed_ms=1.0,
                stdout="",
                stderr="error: Unknown constant `Polynomial.comp_iter`",
                error_summary="Unknown constant `Polynomial.comp_iter`",
            )
        if "fixed" in code or "nlinarith [sq_nonneg x]" in code:
            return LeanVerifyResult(
                available=True,
                ok=True,
                sorry_free=True,
                lean_version="4.36.0",
                elapsed_ms=1.0,
                stdout="",
                stderr="",
                error_summary=None,
            )
        return LeanVerifyResult(
            available=True,
            ok=False,
            sorry_free=False,
            lean_version="4.36.0",
            elapsed_ms=1.0,
            stdout="",
            stderr="unsolved goals",
            error_summary="unsolved goals",
        )

    monkeypatch.setattr(lp, "verify_lean_proof", _fake_verify)
    monkeypatch.setattr(
        lp,
        "_fast_first_probe",
        lambda _imp, _hdr, cands, **_kw: (_fake_verify("\n".join(c for _, c in cands)), None),
    )

    store = ExperienceStore(tmp_path / "lean_rep.db")
    res = lp.prove_lean_theorem(
        "import Mathlib.Tactic\n\ntheorem sample_goal (x : ℝ) : 0 ≤ x ^ 2 := by sorry",
        store=store,
        proposer=_SpyProposer(),
        allow_pass1_heuristics=False,
        check_falsifier=False,
        prior_rejected=[("  wrong_old", "failed earlier")],
        workspace_dir=ws,
    )
    assert res.proved is True
    assert res.winning_label == "fixed_r2"
    assert len(seen_calls) == 2
    assert "wrong_old" in str(seen_calls[0]["prior_error"])
    assert any("Polynomial.comp_iterate" in l for l in seen_calls[1]["lemmas"])
    assert "Polynomial.comp_iterate" in str(seen_calls[1]["prior_error"])


def test_requeue_recoverable_deferred_targets_once(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "req.db")
    id_ok = store.enqueue_stage8_target(
        signature="REQ_1",
        title="Recoverable Unknown Id",
        track="open_conjecture_queue",
        domain="number_theory",
        difficulty=4,
        statement="stmt1",
        lean_target="import Mathlib.Tactic\ntheorem rq1 (x : ℝ) : 0 ≤ x ^ 2 := by sorry",
    )
    store.update_stage8_target(id_ok, status="DEFERRED", error_summary="Unknown identifier `Under.forall_iff` | Avoid `simp` (err)")

    id_false = store.enqueue_stage8_target(
        signature="REQ_2",
        title="Refuted False Claim",
        track="open_conjecture_queue",
        domain="algebra",
        difficulty=3,
        statement="stmt2",
        lean_target="import Mathlib.Tactic\ntheorem rq2 (x : ℝ) : x ^ 2 ≤ x := by sorry",
    )
    store.update_stage8_target(id_false, status="DEFERRED", error_summary="Numerical falsifier: counterexample x=2")

    assert sc.requeue_recoverable_deferred_targets(store, max_requeue=10) == 1
    assert store.get_stage8_target(id_ok)["status"] == "QUEUED"
    assert "[llm_stack_retry]" in store.get_stage8_target(id_ok)["error_summary"]
    assert store.get_stage8_target(id_false)["status"] == "DEFERRED"

    # Running again after another defer does NOT requeue twice
    store.update_stage8_target(id_ok, status="DEFERRED", error_summary=store.get_stage8_target(id_ok)["error_summary"])
    assert sc.requeue_recoverable_deferred_targets(store, max_requeue=10) == 0


def test_stage3_grad_scheduler_tier_progression_and_hard_arena(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "grad_prog.db"
    store = ExperienceStore(db_path)
    store.record_checkpoint(
        path=str(tmp_path / "a.pt"),
        arena_score=14.58,
        solved_count=13,
        total_eval=16,
        promoted=True,
        notes="saturated",
        metrics={
            "r1_blend_solved": 13,
            "r1_pure_nn_solved": 13,
            "r2_proved": 5,
            "r2_refuted": 1,
            "r2_total": 6,
            "r3_proved": 5,
            "r3_refuted": 1,
            "r3_total": 6,
            "r3_lean4": 5,
        },
    )
    store.update_curriculum_tier("r1", tier=5, streak=3, pass_rate=1.0, pure_nn_rate=1.0)
    store.update_curriculum_tier("r2", tier=5, streak=3, pass_rate=1.0, pure_nn_rate=1.0)
    store.update_curriculum_tier("r3", tier=5, streak=3, pass_rate=1.0, pure_nn_rate=1.0)
    store.update_curriculum_tier("stage3_grad", tier=2, streak=0, pass_rate=0.5, pure_nn_rate=0.5)
    store.enqueue_stage8_target(
        signature="OPEN_1",
        title="Open Q",
        track="open_conjecture_queue",
        domain="bsd",
        difficulty=5,
        statement="0 <= x^2",
        lean_target="import Mathlib.Tactic\ntheorem o1 (x : ℝ) : 0 ≤ x ^ 2 := by sorry",
        is_external_open=True,
    )

    eng = EngineCoordinator(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", auto_pilot=False)
    mode_lt5, _, _ = eng._choose_curriculum_mode(store, cycle_idx=7)
    assert mode_lt5 == "grad", f"Expected grad when stage3_grad < 5 even with open queue, got {mode_lt5}"

    store.update_curriculum_tier("stage3_grad", tier=5, streak=2, pass_rate=1.0, pure_nn_rate=1.0)
    mode_ge5, _, _ = eng._choose_curriculum_mode(store, cycle_idx=7)
    assert mode_ge5 == "physics"

    # Qualifying exam ratchets stage3_grad tier cleanly from 2 -> 3 (mocked investigator for speed)
    store.update_curriculum_tier("stage3_grad", tier=2, streak=0, pass_rate=1.0, pure_nn_rate=0.5)
    monkeypatch.setattr(
        gm,
        "GradMathInvestigator",
        lambda **_kw: SimpleNamespace(
            investigate=lambda ch, **_k2: SimpleNamespace(
                status="REFUTED" if ("trap" in ch.source or "unstable" in ch.source or "Trap" in ch.topic) else "PROVED",
                lean4_verified=True,
                certificate="ok",
                witness=None,
            )
        ),
    )
    ex = gm.run_grad_qualifying_exam(store, run_lean4=True, record=True)
    assert ex["qualified"] is True
    assert store.get_curriculum_tiers()["stage3_grad"]["tier"] == 3

    # Hard Arena suite is distinct from ARENA_BENCHMARK
    assert len(ARENA_HARD_BENCHMARK) == 6
    assert set(ARENA_HARD_BENCHMARK).isdisjoint(set(ARENA_BENCHMARK))

    # Distill script compiles cleanly and mirrors distill_report.json to DATA_DIR
    out = ds.build_distillation_bundle(store, out_dir=tmp_path / "distill")
    src = Path(out["files"]["train_script"]).read_text(encoding="utf-8")
    ast.parse(src)
    assert "DATA_DIR" in src and 'distill_report.json' in src
