"""Tests covering Phase A-E capabilities: AST Subgoal Decoder, PUCT lookahead, Counterexample->Repair, MathWhizStd Lake Rung 2 proofs, R2/R3 Fail->Refine, and Narrator API."""

from __future__ import annotations

from pathlib import Path

import sympy as sp
from fastapi.testclient import TestClient

from math_whiz.engine import EngineCoordinator
from math_whiz.investigator import ScientificInvestigator
from math_whiz.lean_kernel import get_lean_status, verify_lean_proof
from math_whiz.memory import ExperienceStore
from math_whiz.model import FourMindBrain, MainNet, MathWhizNet, SubgoalDecoder, WhomNet, WhyNet
from math_whiz.narrator import DeterministicMathNarrator, register_translator_backend
from math_whiz.rung3 import Rung3Challenge, Rung3Investigator
from math_whiz.sandbox import create_initial_state, equations_from_strs
from math_whiz.theorems import TheoremChallenge, TheoremInvestigator
from math_whiz.tokenizer import decode_subexpr_tokens, encode_subexpr_tokens
from math_whiz.web import create_app


def test_ast_subgoal_roundtrip_checkpoint_and_puct_investigator(tmp_path: Path) -> None:
    eqs = equations_from_strs(create_initial_state("sqrt(x + 3) + sqrt(2*x - 1) = 7").active_eq_strs)
    sub = sp.sqrt(sp.Symbol("x") + 3)
    toks = encode_subexpr_tokens(sub, eqs)
    decoded = decode_subexpr_tokens(toks, eqs)
    assert decoded is not None
    assert sp.simplify(decoded - sub) == 0

    four = FourMindBrain(
        what_net=MathWhizNet(d_model=64, nhead=4, num_layers=1, dim_feedforward=128),
        whom_net=WhomNet(d_whom=32, nhead=4, num_layers=1, dim_feedforward=64),
        why_net=WhyNet(d_what=64, d_whom=32, d_why=48),
        main_net=MainNet(d_what=64, d_whom=32, d_why=48, d_main=48, nhead=4),
        subgoal_net=SubgoalDecoder(d_what=64, d_hidden=48),
        neural_blend=0.75,
    )
    ckpt = tmp_path / "four_sub.pt"
    four.save(ckpt)
    loaded = FourMindBrain.load(ckpt)
    assert loaded.subgoal_net.d_hidden == 48
    proposals = loaded.propose_subgoals(toks, top_k=2)
    assert len(proposals) >= 1

    store = ExperienceStore(tmp_path / "puct.db")
    inv = ScientificInvestigator(store=store, brain=loaded)
    rep = inv.investigate("sqrt(x + 3) + sqrt(2*x - 1) = 7", record_memory=True)
    assert rep.verdict.value == "VERIFIED"


def test_counterexample_repair_discovers_proved_theorems(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "repair.db")
    th_inv = TheoremInvestigator(store=store)
    false_cubic = TheoremChallenge(
        "Trap Conjecture",
        "False Cubic Near-Miss",
        "x**3 - 3*x + 1.9",
        "0",
        {"x": "positive"},
        source="test:trap_cubic",
    )
    rep2 = th_inv.investigate(false_cubic, max_cycles=8, record_memory=True, run_lean4=False)
    assert rep2.status == "REFUTED"
    assert rep2.repaired_discovery is not None
    assert rep2.repaired_discovery["status"] == "PROVED"

    r3_inv = Rung3Investigator(store=store)
    false_ineq = Rung3Challenge(
        "Growth",
        "2^n >= n^2 from 0",
        "induction_ineq",
        {"base": 2, "poly_rhs": "n**2", "min_n": 0},
        source="test:bad_ineq",
    )
    rep3_ineq = r3_inv.investigate(false_ineq, record_memory=True, run_lean4=True)
    assert rep3_ineq.status == "REFUTED"
    assert rep3_ineq.repaired_discovery is not None
    assert rep3_ineq.repaired_discovery["status"] == "PROVED"
    assert rep3_ineq.repaired_discovery["lean4_verified"] is True

    false_cong = Rung3Challenge(
        "Congruence",
        "Consecutive Mod 4",
        "congruence",
        {"expr": "n*(n + 1)", "modulus": 4},
        source="test:bad_cong",
    )
    rep3_cong = r3_inv.investigate(false_cong, record_memory=True, run_lean4=True)
    assert rep3_cong.status == "REFUTED"
    assert rep3_cong.repaired_discovery is not None
    assert rep3_cong.repaired_discovery["status"] == "PROVED"
    assert rep3_cong.repaired_discovery["lean4_verified"] is True


def test_lake_workspace_mathwhiz_std_and_rung2_lean4_proof(tmp_path: Path) -> None:
    st = get_lean_status(refresh=True)
    assert st["available"] is True
    assert st["workspace_ready"] is True
    assert st["lake_available"] is True

    direct_check = verify_lean_proof(
        "import MathWhizStd\ntheorem test_am (a b : Int) : 2 * (a * b) ≤ a * a + b * b := MathWhizStd.int_amgm_sq a b\n"
    )
    assert direct_check.ok and direct_check.sorry_free

    store = ExperienceStore(tmp_path / "r2_lean.db")
    th_inv = TheoremInvestigator(store=store)
    sos_ch = TheoremChallenge(
        "SOS",
        "3-Var Quadratic SOS",
        "5*x**2 - 4*x*y + y**2 + 2*(y - z)**2",
        "0",
        {"x": "real", "y": "real", "z": "real"},
        source="test:r2_sos_lean",
    )
    rep = th_inv.investigate(sos_ch, max_cycles=6, record_memory=True, run_lean4=True)
    assert rep.status == "PROVED"
    assert rep.lean4_verified is True
    assert rep.lean4_code is not None and "import MathWhizStd" in rep.lean4_code


def test_r2_r3_fail_refine_and_decoupled_narrator_api(tmp_path: Path) -> None:
    db_path = tmp_path / "narrate.db"
    store = ExperienceStore(db_path)

    inv = ScientificInvestigator(store=store)
    pid = store.upsert_problem(
        canonical_sig="Eq(sqrt(VAR_0 + 2), 4)",
        equations=("sqrt(x + 2) = 4",),
        source="test:narrate",
        sympy_stumper=False,
    )
    inv.investigate("sqrt(x + 2) = 4", record_memory=True, problem_id=pid)

    th_inv = TheoremInvestigator(store=store)
    ch = TheoremChallenge("AM-GM", "Simple Ratio", "a/b + b/a", "2", {"a": "positive", "b": "positive"}, source="theorem:amgm_ratio")
    th_inv.investigate(ch, max_cycles=6, record_memory=True, run_lean4=False)
    thms = store.list_theorem_runs(limit=5)
    assert len(thms) == 1

    store.record_failure_refinement(
        None,
        rung="r2",
        tier=2,
        canonical_sig="TEST::R2::UNPROVED",
        equations=("forall (x > 0): mystery(x) >= 0",),
        failure_kind="incomplete_proof_horizon",
    )
    eng = EngineCoordinator(db_path=db_path, checkpoints_dir=tmp_path / "ckpts")
    ref_out = eng._run_refinement_pass(store, limit=2)
    assert ref_out["refined_failures"] == 1

    app = create_app(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", start_engine=False)
    with TestClient(app) as client:
        np_res = client.get(f"/api/narrate/problem/{pid}")
        assert np_res.status_code == 200
        assert "VERIFIED" in np_res.json()["english"]

        nt_res = client.get(f"/api/narrate/theorem/{thms[0]['id']}")
        assert nt_res.status_code == 200
        assert "PROVED" in nt_res.json()["english"]

    # Verify pluggable translator interface swaps cleanly
    class _StubTranslator:
        def translate_artifact(self, artifact: dict) -> str:
            return f"CUSTOM_TRANSLATED:{artifact.get('kind')}"

    try:
        register_translator_backend(_StubTranslator())
        with TestClient(app) as client2:
            assert client2.get(f"/api/narrate/problem/{pid}").json()["english"] == "CUSTOM_TRANSLATED:problem"
    finally:
        register_translator_backend(DeterministicMathNarrator())
