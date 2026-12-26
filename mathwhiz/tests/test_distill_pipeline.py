"""Tests for 3-task knowledge distillation dataset export, trainer generation, and smoke eval."""

from __future__ import annotations

import ast
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

from math_whiz.benchmark import EXTERNAL_COMPETITION_BENCH
from math_whiz.cli import main as cli_main
from math_whiz.distill import build_distillation_bundle, evaluate_ollama_distill_smoke
from math_whiz.memory import ExperienceStore
from math_whiz.translator import _safe_parse_math_expr


def _seed_verified_lean_and_s8(store: ExperienceStore) -> None:
    samples = [
        (
            "D::ALG1",
            "Sum Squares",
            "stage4_mathlib",
            "import Mathlib.Tactic\n\ntheorem d_sq1 (a b : ℝ) : 2 * a * b ≤ a ^ 2 + b ^ 2 := by\n  nlinarith [sq_nonneg (a - b)]\n",
            "sq_nonneg (a + b)",
        ),
        (
            "D::EXP1",
            "Exp Shift",
            "stage7_frontier",
            "import Mathlib.Tactic\nimport Mathlib.Analysis.SpecialFunctions.Exp\n\ntheorem d_exp1 (x : ℝ) : x + 2 ≤ Real.exp (x + 1) := by\n  linarith [Real.add_one_le_exp (x + 1)]\n",
            "linarith",
        ),
        (
            "D::MOD6",
            "Cubic Mod 6",
            "rung3_nt_induction",
            "import Mathlib.Tactic\n\ntheorem d_mod6 (n : Int) : (n * (n + 1) * (n + 2)) % 6 = 0 := by\n  exact Int.emod_eq_zero_of_dvd ((ZMod.intCast_zmod_eq_zero_iff_dvd _ 6).mp (by push_cast; generalize (n : ZMod 6) = z; fin_cases z <;> rfl))\n",
            "omega",
        ),
        (
            "D::ABS",
            "Triangle Abs",
            "stage8_prover",
            "import Mathlib.Tactic\n\ntheorem d_abs1 (a b : ℝ) : abs (a + b) ≤ abs a + abs b := by\n  exact abs_add_le _ _\n",
            "ring",
        ),
    ]
    for sig, title, rung, code, bad in samples:
        store.upsert_theorem_run(
            canonical_sig=sig,
            title=title,
            topic="Lean 4",
            statement=title,
            domain_spec="Mathlib",
            lhs_str=title,
            rhs_str="0",
            status="PROVED",
            proof_certificate="Lean verified",
            lemmas=[],
            counterexamples=[],
            barrier_tags=[],
            trace_steps=[],
            sft_messages=[],
            contrastive_pairs=[{"chosen": "verified", "rejected": f"  {bad}", "error_hint": "unsolved goals"}],
            source="lean_prover:tactic_search",
            cycles_used=1,
            rung=rung,
            lean4_verified=True,
            lean4_code=code,
        )


def test_distill_bundle_export_valid_json_no_bench_leak_and_syntax(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "distill.db"
    out_dir = tmp_path / "distill_out"
    store = ExperienceStore(db_path)
    _seed_verified_lean_and_s8(store)

    res = build_distillation_bundle(store, out_dir=out_dir)
    tc = res["task_counts"]
    assert tc["translator"] >= 100
    assert tc["lean_tactic"] >= 6
    assert tc["conjecture"] >= 1
    assert res["dpo_count"] >= 4
    assert res["gguf_filename"] == "mathwhiz-distill-1.5b-q4_k_m.gguf"

    train_rows = [json.loads(l) for l in Path(res["files"]["sft_train"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_rows = [json.loads(l) for l in Path(res["files"]["sft_eval"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    dpo_rows = [json.loads(l) for l in Path(res["files"]["dpo_train"]).read_text(encoding="utf-8").splitlines() if l.strip()]

    held_out_prompts = {b.prompt.strip() for b in EXTERNAL_COMPETITION_BENCH}
    for row in train_rows + eval_rows:
        assert len(row["messages"]) == 3
        u_txt = row["messages"][1]["content"].strip()
        assert u_txt not in held_out_prompts
        parsed = json.loads(row["messages"][2]["content"])
        if row["task"] == "translator":
            for eq in parsed.get("equations") or []:
                lhs_s, rhs_s = eq.split("=", 1)
                _safe_parse_math_expr(lhs_s)
                _safe_parse_math_expr(rhs_s)
            if parsed.get("problem_kind") == "inequality":
                _safe_parse_math_expr(parsed["lhs_str"])
                _safe_parse_math_expr(parsed["rhs_str"])
        elif row["task"] == "lean_tactic":
            assert isinstance(parsed["tactics"], list) and len(parsed["tactics"]) >= 1
            assert "sorry" not in parsed["tactics"][0]
        elif row["task"] == "conjecture":
            assert isinstance(parsed["conjectures"], list) and len(parsed["conjectures"]) >= 1

    assert len(dpo_rows) == res["dpo_count"]
    for dr in dpo_rows:
        assert json.loads(dr["chosen"])["tactics"]
        assert json.loads(dr["rejected"])["tactics"]

    # Validate generated PyTorch/PEFT/GGUF trainer script compiles cleanly
    train_src = Path(res["files"]["train_script"]).read_text(encoding="utf-8")
    ast.parse(train_src)
    modelfile_src = Path(res["files"]["modelfile"]).read_text(encoding="utf-8")
    assert "FROM ./mathwhiz-distill-1.5b-q4_k_m.gguf" in modelfile_src
    assert '<|im_end|>' in modelfile_src

    # Verify CLI export subcommand
    assert cli_main(["--db", str(db_path), "distill-export", "--out-dir", str(tmp_path / "cli_out")]) == 0
    assert "Exported 3-Task Distillation Bundle" in capsys.readouterr().out


def test_distill_eval_smoke_against_mock_ollama() -> None:
    class _MockHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            usr = body["messages"][-1]["content"]
            if "stamps" in usr:
                ans = json.dumps({"problem_kind": "equation_system", "equations": ["l = 4*o", "l + o = 45"], "target_quantity": "l"})
            elif "Write 3 distinct Lean 4 Mathlib tactic" in usr:
                ans = json.dumps({"tactics": ["  nlinarith [sq_nonneg (a - b)]"]})
            else:
                ans = json.dumps(
                    {
                        "conjectures": [
                            {
                                "title": "Quadratic Sum Bound",
                                "track": "putnam_algebra",
                                "domain": "algebra_ineq",
                                "difficulty": 2,
                                "lean_target": "import Mathlib.Tactic\n\ntheorem mk_q (x y : ℝ) : 2 * x * y ≤ x ^ 2 + y ^ 2 := by sorry",
                            }
                        ]
                    }
                )
            out = json.dumps({"choices": [{"message": {"content": ans}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, format: str, *args) -> None:
            return None

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        ev = evaluate_ollama_distill_smoke(base_url=f"http://127.0.0.1:{srv.server_port}/v1", model="mathwhiz-distill:1.5b")
        assert ev["passed"] == 3 and ev["total"] == 3
    finally:
        srv.shutdown()
        srv.server_close()


def test_distill_7b_preset_and_defi_dpo_repair_export(tmp_path: Path, capsys) -> None:
    """Verify `--preset 7b`, gradient checkpointing, 2048 context, and DeFi teacher DPO repair traces."""
    db_path = tmp_path / "distill_7b.db"
    out_7b = tmp_path / "out_7b"
    store = ExperienceStore(db_path)
    _seed_verified_lean_and_s8(store)
    store.upsert_theorem_run(
        canonical_sig="DEFI_REAL::TEST7B",
        topic="Real Exploit: Vault",
        title="[Forge Verified] Vault (glm-5.3)",
        statement="Vault in demo",
        domain_spec="defi_real_exploit",
        lhs_str="Vault",
        rhs_str="FORGE PASS",
        status="PROVED",
        proof_certificate="[PASS] test_exploit()",
        lemmas=["forge_pass", "glm-5.3"],
        counterexamples=[],
        barrier_tags=["forge_pass"],
        trace_steps=[{"step": "forge_pass"}],
        sft_messages=[
            {"role": "system", "content": "You are Math Whiz DeFi Auditor."},
            {"role": "user", "content": "Audit contract `Vault` for reentrancy."},
            {"role": "assistant", "content": '{"exploitable":true,"poc_solidity":"// PASS"}'},
        ],
        contrastive_pairs=[
            {
                "system": "You are Math Whiz DeFi Auditor.",
                "prompt": "Audit contract `Vault` for reentrancy.",
                "chosen": '{"exploitable":true,"poc_solidity":"// PASS"}',
                "rejected": '{"exploitable":true,"poc_solidity":"// FAIL"}',
                "error_hint": "DeclarationError: undeclared identifier",
            }
        ],
        cycles_used=1,
        rung="defi_z3",
        lean4_verified=False,
        lean4_code="",
        source="defi_lab:real_forge_exploit",
    )
    store.upsert_theorem_run(
        canonical_sig="STUMP_DPO::TEST7B",
        title="Stumper Radical Test",
        topic="Adversarial Equation Stumper",
        statement="sqrt(x + 3) = -2",
        domain_spec="Gate-2 Verified Equation Solving",
        lhs_str="sqrt(x + 3) = -2",
        rhs_str="0",
        status="PROVED",
        proof_certificate="SER5 rejected impossible radical",
        lemmas=[],
        counterexamples=[],
        barrier_tags=["stumper_duel", "dpo"],
        trace_steps=[],
        sft_messages=[
            {"role": "system", "content": "You are Math Whiz Equation Solver. Verify domain/extraneous traps cleanly and return exact roots JSON."},
            {"role": "user", "content": "Solve over the real numbers: sqrt(x + 3) = -2"},
            {"role": "assistant", "content": '{"verdict": "REJECTED", "roots": []}'},
        ],
        contrastive_pairs=[
            {
                "prompt": "Solve over the real numbers: sqrt(x + 3) = -2",
                "chosen": '{"verdict": "REJECTED", "roots": []}',
                "rejected": '{"verdict": "VERIFIED", "roots": [{"x": "1"}]}',
                "error_hint": "LLM missed negative radical trap",
            }
        ],
        cycles_used=1,
        rung="rung2",
        lean4_verified=False,
        lean4_code="",
        source="stumper_llm_dpo:qwen2.5-coder:7b",
    )
    assert cli_main(["--db", str(db_path), "distill-export", "--preset", "7b", "--out-dir", str(out_7b)]) == 0
    out_txt = capsys.readouterr().out
    assert "Qwen/Qwen2.5-Coder-7B-Instruct -> mathwhiz-distill:7b" in out_txt
    mf = json.loads((out_7b / "manifest.json").read_text(encoding="utf-8"))
    assert mf["lesson_version"] == "v2"
    assert mf["dpo_max_pairs"] == 4000
    assert mf["gguf_filename"] == "mathwhiz-distill-7b-q4_k_m.gguf"
    assert mf["task_counts"]["defi_audit"] >= 2
    assert mf["task_counts"]["stumper_solve"] >= 1
    dpo_rows = [json.loads(l) for l in (out_7b / "distill_dpo_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    defi_dpo = [r for r in dpo_rows if r.get("task") == "defi_audit"]
    stump_dpo = [r for r in dpo_rows if r.get("task") == "stumper_solve"]
    assert len(defi_dpo) == 1 and "DeFi Auditor" in defi_dpo[0]["system"]
    assert len(stump_dpo) == 1 and "Equation Solver" in stump_dpo[0]["system"]
    trainer_src = (out_7b / "train_distill_gguf.py").read_text(encoding="utf-8")
    ast.parse(trainer_src)
    assert '"2048"' in trainer_src and '"1"' in trainer_src
    assert 'DPO_MAX_PAIRS = int(os.environ.get("MW_DPO_MAX_PAIRS", "4000"))' in trainer_src
    assert "POST_DPO_EVAL" in trainer_src
    assert "max_new_tokens=480" in trainer_src
    assert "num_predict 1024" in (out_7b / "Modelfile.distill").read_text(encoding="utf-8")
