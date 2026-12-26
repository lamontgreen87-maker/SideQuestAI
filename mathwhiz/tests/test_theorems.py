"""Tests for Rung 2 Universal Inequality Prover, Counterexample Hunter & Fine-Tuning Export."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from math_whiz.memory import ExperienceStore
from math_whiz.model import FourMindBrain, MainNet, MathWhizNet, WhomNet, WhyNet
from math_whiz.theorems import (
    TheoremChallenge,
    TheoremInvestigator,
    curated_theorem_bank,
    run_theorem_session,
)
from math_whiz.web import create_app


def test_rung2_proves_olympiad_radical_and_analytic_inequalities(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "thm.db")
    four = FourMindBrain(
        what_net=MathWhizNet(d_model=64, nhead=4, num_layers=1, dim_feedforward=128),
        whom_net=WhomNet(d_whom=32, nhead=4, num_layers=1, dim_feedforward=64),
        why_net=WhyNet(d_what=64, d_whom=32, d_why=48),
        main_net=MainNet(d_what=64, d_whom=32, d_why=48, d_main=48, nhead=4),
    )
    inv = TheoremInvestigator(store=store, brain=four)

    # 1. Radical AM-GM requires sound 2-step reduction: radical lift -> SOS square
    rad_amgm = TheoremChallenge(
        "Radical AM-GM",
        "Radical Arithmetic-Geometric Mean",
        "x + y",
        "2*sqrt(x*y)",
        {"x": "nonnegative", "y": "nonnegative"},
    )
    r_rad = inv.investigate(rad_amgm, record_memory=True)
    assert r_rad.status == "PROVED"
    assert 1 <= r_rad.cycles_used <= 2
    assert r_rad.proof_certificate is not None
    assert ("(u_0 - u_1)**2" in r_rad.proof_certificate) or ("AM-GM lemma" in r_rad.proof_certificate)
    assert len(r_rad.steps[0].debate_notes) == 5

    # 2. Nesbitt inequality proves cleanly via positive denominator clearing + weighted SOS
    nesbitt = next(c for c in curated_theorem_bank() if "Nesbitt" in c.title)
    r_nes = inv.investigate(nesbitt, record_memory=True)
    assert r_nes.status == "PROVED"
    assert r_nes.proof_certificate is not None

    # 3. Analytic bound exercises competing proof tactics & step_group_id logging
    exp_thm = next(c for c in curated_theorem_bank() if "Exponential" in c.title)
    r_exp = inv.investigate(exp_thm, record_memory=True)
    assert r_exp.status == "PROVED"
    assert r_exp.proof_certificate is not None

    # 4. False inequality must be REFUTED with 50-digit numerical counterexample witness
    false_thm = TheoremChallenge(
        "Trap",
        "False Radical Overclaim",
        "x + y",
        "3*sqrt(x*y)",
        {"x": "nonnegative", "y": "nonnegative"},
    )
    r_false = inv.investigate(false_thm, record_memory=True)
    assert r_false.status == "REFUTED"
    assert len(r_false.counterexamples) == 1
    assert r_false.counterexamples[0].gap < 0.0

    # Verify Sleep training traces include grouped candidates + traps
    samples = store.load_training_samples(limit=50)
    assert any(s.label >= 0.5 and s.step_group_id for s in samples)
    assert any(s.label < 0.5 for s in samples)


def test_rung2_session_jsonl_export_and_web_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "web_thm.db"
    store = ExperienceStore(db_path)
    res = run_theorem_session(
        store,
        count=13,
        include_curated=True,
        checkpoints_dir=tmp_path / "ckpts",
        export_jsonl=True,
        export_dir=tmp_path / "finetune",
        seed=7,
    )
    assert res["proved_count"] >= 10
    assert res["refuted_count"] >= 2
    exp = res["export"]
    assert exp is not None
    assert exp["sft_count"] >= 12
    assert exp["pref_count"] >= 2

    sft_lines = Path(exp["sft_path"]).read_text(encoding="utf-8").strip().splitlines()
    pref_lines = Path(exp["pref_path"]).read_text(encoding="utf-8").strip().splitlines()
    assert len(sft_lines) == exp["sft_count"]
    assert len(pref_lines) == exp["pref_count"]
    sample_sft = json.loads(sft_lines[0])
    assert len(sample_sft["messages"]) == 3
    assert sample_sft["status"] in ("PROVED", "REFUTED")

    app = create_app(
        db_path=db_path,
        checkpoints_dir=tmp_path / "ckpts",
        start_engine=False,
    )
    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert st["theorems_proved"] >= 10
        assert st["theorems_refuted"] >= 2
        listed = client.get("/api/theorems?status=PROVED&limit=5").json()
        assert listed["theorems"]
