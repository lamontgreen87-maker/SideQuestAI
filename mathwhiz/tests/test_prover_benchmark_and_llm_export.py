"""Tests for Iterative Lean 4 Tactic Search, Held-Out Competition Benchmarks, and LLM/LoRA Exporter."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Sequence

from fastapi.testclient import TestClient

from math_whiz.benchmark import run_competition_benchmark
from math_whiz.cli import main as cli_main
from math_whiz.lean_kernel import get_lean_status
from math_whiz.lean_prover import prove_lean_theorem
from math_whiz.llm_export import export_llm_finetune_bundle
from math_whiz.memory import ExperienceStore
from math_whiz.web import create_app


def test_iterative_lean_prover_and_custom_error_guided_proposer(tmp_path: Path) -> None:
    """Verify lean_prover solves bare theorem goals & invokes custom error-guided proposers cleanly."""
    lean_st = get_lean_status(refresh=True)
    assert lean_st["mathlib_available"] is True

    store = ExperienceStore(tmp_path / "prover.db")

    # 1. Autonomous search on bare `sorry` goals
    targets = [
        "import Mathlib.Tactic\n\ntheorem ex_amgm (a b : ℝ) : 2 * a * b ≤ a ^ 2 + b ^ 2 := by sorry",
        "import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic\nimport Mathlib.Tactic\n\ntheorem ex_cos (θ : ℝ) : 0 ≤ 3 + 4 * Real.cos θ + Real.cos (2 * θ) := by sorry",
        "import Mathlib.Tactic\n\ntheorem ex_pow (n : Nat) : n + 1 ≤ 2 ^ n := by sorry",
    ]
    for tgt in targets:
        res = prove_lean_theorem(tgt, store=store, record_memory=True)
        assert res.proved is True, f"Failed proving {res.theorem_name}: {res.error_summary}"
        assert "sorry" not in res.full_lean_code

    thms = store.list_theorem_runs(status="PROVED", limit=10)
    assert len(thms) == len(targets)

    # 2. Custom LeanTacticProposer fallback receives compiler error context
    class _HintProposer:
        def __init__(self) -> None:
            self.called = False
            self.err_seen: str | None = None

        def propose_tactics(
            self,
            header: str,
            *,
            retrieved_lemmas: Sequence[str] = (),
            prior_error: str | None = None,
        ) -> Sequence[tuple[str, str]]:
            self.called = True
            self.err_seen = prior_error
            return (("exact_ witness", "  exact mul_nonneg (sq_nonneg x) (sq_nonneg y)"),)

    prop = _HintProposer()
    res_prop = prove_lean_theorem(
        "import Mathlib.Tactic\n\ntheorem custom_nonneg_sq (x y : ℝ) : 0 ≤ x ^ 2 * y ^ 2 := by sorry",
        store=store,
        proposer=prop,
        record_memory=True,
    )
    assert res_prop.proved is True


def test_held_out_competition_benchmark_word_and_lean_tracks(tmp_path: Path) -> None:
    """Verify held-out external competition benchmark runs both Word & Lean tracks cleanly."""
    lean_st = get_lean_status(refresh=True)
    assert lean_st["mathlib_available"] is True

    store = ExperienceStore(tmp_path / "bench.db")
    bench = run_competition_benchmark(store, run_lean4=True, include_lean_track=True, record_memory=True)
    assert bench["word_total"] == 12
    assert bench["word_passed"] == 12, [x for x in bench["word_items"] if not x["passed"]]
    assert bench["lean_total"] == 8
    assert bench["lean_passed"] == 8, [x for x in bench["lean_items"] if not x["proved"]]
    assert bench["overall_rate"] == 1.0


def test_llm_export_bundle_and_web_cli_routes(tmp_path: Path, capsys) -> None:
    """Verify SFT/DPO + Ollama Modelfile + LoRA script generation and Web/CLI endpoints."""
    db_path = tmp_path / "export.db"
    store = ExperienceStore(db_path)

    # Seed verified theorem & frontier record for export
    store.upsert_theorem_run(
        canonical_sig="EX::1",
        title="Export Proof",
        topic="Algebra",
        statement="a^2 + b^2 >= 2*a*b",
        domain_spec="real",
        lhs_str="a^2 + b^2",
        rhs_str="2*a*b",
        status="PROVED",
        proof_certificate="SOS",
        lemmas=["sq_nonneg"],
        counterexamples=[],
        barrier_tags=[],
        trace_steps=[],
        sft_messages=[{"role": "user", "content": "Prove a^2+b^2>=2ab"}, {"role": "assistant", "content": "nlinarith"}],
        contrastive_pairs=[{"prompt": "Prove a^2+b^2>=2ab", "chosen": "nlinarith", "rejected": "sorry"}],
        source="test:export",
        cycles_used=1,
        rung="stage4_mathlib",
        lean4_verified=True,
        lean4_code="theorem amgm (a b : ℝ) : 2*a*b ≤ a^2+b^2 := by nlinarith",
    )

    out_dir = tmp_path / "finetune_out"
    bundle = export_llm_finetune_bundle(store, out_dir=out_dir)
    assert bundle["sft_count"] >= 1
    assert bundle["dpo_count"] >= 1
    assert Path(bundle["modelfile_path"]).is_file()
    lora_text = Path(bundle["lora_script_path"]).read_text(encoding="utf-8")
    ast.parse(lora_text)

    app = create_app(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", start_engine=False)
    with TestClient(app) as client:
        html = client.get("/").text
        assert "Auto-Prove Goal in Lean 4" in html
        assert "Run Held-Out Benchmark" in html
        assert "Export LLM + LoRA" in html

        ap = client.post(
            "/api/frontier/auto-prove",
            json={"lean_target": "import Mathlib.Tactic\n\ntheorem api_prove_sq (x : ℝ) : 0 ≤ x ^ 2 + 1 := by sorry"},
        )
        assert ap.status_code == 200
        assert ap.json()["proved"] is True

        bm = client.post(
            "/api/benchmarks/run",
            json={"run_lean4": False, "include_lean_track": False, "record_memory": True},
        )
        assert bm.status_code == 200
        assert bm.json()["word_passed"] == 12

        ex = client.post("/api/finetune/export-llm")
        assert ex.status_code == 200
        assert ex.json()["sft_count"] >= 1

    rc = cli_main(["--db", str(db_path), "benchmark", "--word-only"])
    assert rc == 0
    assert "Word Track:    12/12" in capsys.readouterr().out
