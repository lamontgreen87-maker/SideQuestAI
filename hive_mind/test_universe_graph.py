"""Tests for Project Rosetta: Universe Knowledge Canon, SymPy Validator, Closed-Loop Verdicts, & API."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
import pytest


def test_canon_seeding_and_dimensional_validator(tmp_path: Path) -> None:
    from universe_canon import CANON_EQUATIONS, score_model_bic_gain, validate_equation_candidate
    import lawrence_brain as lb_mod

    for eq in CANON_EQUATIONS:
        res = validate_equation_candidate(eq["lhs"], eq["rhs"], eq["vars"])
        assert res["valid"] is True, f"Canon failed: {eq['id']} -> {res}"

    bad_dim = validate_equation_candidate("F", "m * v", {"F": "N", "m": "kg", "v": "m/s"})
    assert bad_dim["valid"] is False

    bad_undecl = validate_equation_candidate("h_0", "x_0 - dy1/dt", {"h_0": "1", "x_0": "1"}, require_all_units=True)
    assert bad_undecl["valid"] is False and any("Missing or unknown SI units" in e for e in bad_undecl["errors"])

    bad_lim = validate_equation_candidate(
        "y",
        "x + eps",
        limit_checks=[{"var": "eps", "val": 0, "expected_rhs": "x**2"}],
    )
    assert bad_lim["valid"] is False

    good_lim = validate_equation_candidate(
        "S_q",
        "S_0 + alpha_q * eps",
        limit_checks=[{"var": "eps", "val": 0, "expected_rhs": "S_0"}],
    )
    assert good_lim["valid"] is True

    bic = score_model_bic_gain(rss_baseline=100.0, rss_candidate=20.0, n_samples=40, delta_params=1)
    assert bic["bic_delta"] <= -6.0 and bic["strong_improvement"] is True

    brain = lb_mod.LawrenceBrain(
        db_path=tmp_path / "lawrence.db",
        weights_path=tmp_path / "lawrence.pt",
        science_db=tmp_path / "sci.db",
        codebot_db=tmp_path / "cb.db",
        publish_index=tmp_path / "pub.json",
    )
    eq_sum = brain.get_equations_summary(limit=50)
    assert len(eq_sum["equations"]) == len(CANON_EQUATIONS)
    assert eq_sum["edges_count"] >= 6
    assert all(f["total"] > 0 for f in eq_sum["frontiers"].values())


def test_legacy_checkpoint_migration_teach_and_closed_verdicts(tmp_path: Path) -> None:
    import lawrence_brain as lb_mod

    # 1. Create a legacy 16-input checkpoint and confirm seamless 16->24 migration
    legacy_ckpt = tmp_path / "legacy_brain.pt"

    class _LegacyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(16, 64)
            self.fc2 = nn.Linear(64, 64)
            self.head = nn.Linear(64, 1)

    torch.save(_LegacyNet().state_dict(), str(legacy_ckpt))
    brain = lb_mod.LawrenceBrain(
        db_path=tmp_path / "lawrence.db",
        weights_path=legacy_ckpt,
        science_db=tmp_path / "sci.db",
        codebot_db=tmp_path / "cb.db",
        publish_index=tmp_path / "pub.json",
    )
    assert brain.policy.backend == "pytorch_cpu"
    pred = brain.policy.predict([0.5] * lb_mod.FEATURE_DIM)
    assert -1.0 <= pred <= 1.0

    # 2. Teach invalid dimensional law -> rejected
    bad_teach = brain.teach_lawrence(
        name="Broken Momentum",
        lhs="E_kin",
        rhs="m * v",
        vars_units={"E_kin": "J", "m": "kg", "v": "m/s"},
    )
    assert bad_teach["ok"] is False and bad_teach["rejected"] is True

    # 3. Teach valid physical scaling law -> stored & queued
    good_teach = brain.teach_lawrence(
        name="Horizon Echo Delay Scaling",
        domain="Gravitational-Wave Astrophysics",
        lhs="t_echo",
        rhs="2 * G * M * log(A / l_P**2) / c**3",
        vars_units={"t_echo": "s", "G": "m^3/(kg*s^2)", "M": "kg", "A": "m^2", "l_P": "m", "c": "m/s"},
        intuition="Logarithmic Planckian cutoff inside horizon boundary generates delayed post-merger echoes.",
    )
    assert good_teach["ok"] is True and good_teach["pillar"] == "frontier_a"

    dec = brain.select_next_decision(mark_assigned=True)
    assert dec is not None

    # 4. Close the loop via record_organ_verdict (confirmed discovery + falsified null)
    vr_ok = brain.record_organ_verdict(
        tension_id=good_teach["tension_id"],
        organ="sciencebot",
        verdict="CONFIRMED",
        extracted_equation="t_echo = 2 * G * M * log(A / l_P**2) / c**3",
        summary="Matched time-slide residuals across GWTC sample",
        bic_delta=-9.4,
        empirical_score=88.0,
        vars_units={"t_echo": "s", "G": "m^3/(kg*s^2)", "M": "kg", "A": "m^2", "l_P": "m", "c": "m/s"},
        verified=True,
    )
    assert vr_ok["ok"] is True and vr_ok["tension_status"] == "RESOLVED"
    assert vr_ok["equation_saved"] is True

    vr_ref = brain.record_organ_verdict(
        tension_id=dec["id"],
        organ="mathwhiz",
        verdict="FALSIFIED",
        extracted_equation="c_false = a_coeff * x_var",
        summary="Counterexample found on boundary regime",
    )
    assert vr_ref["ok"] is True and vr_ref["tension_status"] == "REFUTED"
    st = brain.get_status()
    assert st["neural_updates"] >= 1
    assert any(e["status"] in ("DISCOVERY_CANDIDATE", "REFUTED") for e in st["rosetta"]["equations"])


def test_rosetta_gap_synthesis_codebot_verdict_and_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import api_server
    import lawrence_brain as lb_mod
    from self_improve import _notify_lawrence_order_verdict

    brain = lb_mod.LawrenceBrain(
        db_path=tmp_path / "lawrence.db",
        weights_path=tmp_path / "lawrence_brain.pt",
        science_db=tmp_path / "sci.db",
        codebot_db=tmp_path / "cb.db",
        publish_index=tmp_path / "pub.json",
    )
    monkeypatch.setenv("LAWRENCE_ENABLED", "0")
    monkeypatch.setattr(api_server, "_lawrence_brain_singleton", brain)
    monkeypatch.setattr(api_server, "_fetch_mathwhiz_live_stats", lambda: {"online": False})

    # Seed an open CodeBot-targeted tension & verify self_improve callback updates verdict cleanly
    idea_cb = brain.add_user_idea("Forge fast PSD Welch helper", target_bot="codebot", domain="Gravitational Wave Physics")
    monkeypatch.setattr(lb_mod, "LAWRENCE_DB", brain.db_path)
    orig_init = lb_mod.LawrenceBrain.__init__

    def _patched_init(self, **kw):
        kw.setdefault("db_path", brain.db_path)
        kw.setdefault("weights_path", tmp_path / "lawrence_brain.pt")
        kw.setdefault("science_db", tmp_path / "sci.db")
        orig_init(self, **kw)

    monkeypatch.setattr(lb_mod.LawrenceBrain, "__init__", _patched_init)
    _notify_lawrence_order_verdict(
        {"id": "ord_123", "title": "PSD Helper", "repro_context": json.dumps({"lawrence_tension_id": idea_cb["id"], "domain": "Gravitational Wave Physics"})},
        "CONFIRMED",
        "Promoted tool cleanly",
    )
    with lb_mod._open_lawrence_db(brain.db_path) as conn:
        assert conn.execute("SELECT status FROM tensions WHERE id = ?", (idea_cb["id"],)).fetchone()["status"] == "RESOLVED"

    # Also check chat teach prefix capture
    taught_chat = brain.maybe_capture_chat_idea("teach: Orbital Resonance | P_orb**2 = 4*pi**2*a_semi**3/(G*M_star)")
    assert taught_chat is not None and taught_chat.get("ok") is True

    with TestClient(api_server.app) as client:
        r_eq = client.get("/api/lawrence/equations?limit=40")
        assert r_eq.status_code == 200
        assert len(r_eq.json()["equations"]) >= 25

        r_bad = client.post("/api/lawrence/teach", json={
            "name": "Bad Energy",
            "lhs": "E",
            "rhs": "m * v",
            "vars_units": {"E": "J", "m": "kg", "v": "m/s"},
        })
        assert r_bad.status_code == 400
        assert r_bad.json()["rejected"] is True

        r_ok = client.post("/api/lawrence/teach", json={
            "name": "Dark Halo Jeans Link",
            "lhs": "sigma_v**2",
            "rhs": "G * M_vir / (2 * R_vir)",
            "vars_units": {"sigma_v": "m/s", "G": "m^3/(kg*s^2)", "M_vir": "kg", "R_vir": "m"},
            "pillar": "frontier_b",
        })
        assert r_ok.status_code == 200
        assert r_ok.json()["pillar"] == "frontier_b"

        r_gap = client.post("/api/lawrence/synthesize-gap", json={"use_llm": False})
        assert r_gap.status_code == 200
        assert r_gap.json()["gap"]["ok"] is True

        html = client.get("/science").text
        assert "lawrenceEquationsGrid" in html and "lawrenceTeachBtn" in html and "lawrenceGapBtn" in html


def test_generative_cross_frontier_gap_bridge_and_unit_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import api_server
    import lawrence_brain as lb_mod

    brain = lb_mod.LawrenceBrain(
        db_path=tmp_path / "lawrence.db",
        weights_path=tmp_path / "lawrence_brain.pt",
        science_db=tmp_path / "sci.db",
        codebot_db=tmp_path / "cb.db",
        publish_index=tmp_path / "pub.json",
    )
    monkeypatch.setenv("LAWRENCE_ENABLED", "0")
    monkeypatch.setattr(api_server, "_lawrence_brain_singleton", brain)
    monkeypatch.setattr(api_server, "_fetch_mathwhiz_live_stats", lambda: {"online": False})

    init_edges = brain.get_equations_summary()["edges_count"]
    init_eqs = len(brain.get_equations_summary(limit=100)["equations"])

    # 1. Mock a dimensionally invalid LLM hallucination -> MUST be rejected, never stored
    monkeypatch.setattr(
        brain,
        "_propose_bridge_with_llm",
        lambda eq_a, eq_b: (
            {
                "bridge_name": "Invalid Hallucinated Energy",
                "lhs": "E_gap",
                "rhs": "m * c",
                "vars_units": {"E_gap": "J", "m": "kg", "c": "m/s"},
                "relation": "BRIDGES",
                "target_bot": "sciencebot",
            },
            "mock:bad",
        ),
    )
    res_bad = brain.synthesize_gap_conjecture(use_llm=True)
    assert res_bad["ok"] is True and res_bad["generated"] is False
    assert "Dimensional mismatch" in (res_bad.get("rejected_candidate") or "")
    assert len(brain.get_equations_summary(limit=100)["equations"]) == init_eqs

    # 2. Mock a valid cross-frontier bridge equation via API -> stored + 2 new edges + queued tension
    monkeypatch.setattr(
        brain,
        "_propose_bridge_with_llm",
        lambda eq_a, eq_b: (
            {
                "bridge_name": "Apparent Horizon Information Capacity",
                "lhs": "S_ah",
                "rhs": "k_B * c**5 / (4 * G * hbar * H_z**2)",
                "vars_units": {"S_ah": "J/K", "k_B": "J/K", "c": "m/s", "G": "m^3/(kg*s^2)", "hbar": "J*s", "H_z": "s^-1"},
                "relation": "BRIDGES",
                "regime": "Bridges apparent cosmic horizon entropy with Planck-area gravity scale",
                "target_bot": "mathwhiz",
                "test_question": "Verify S_ah scaling against Pantheon+ H(z) and GWTC-informed horizon entropy bounds.",
                "hypothesis": "Apparent horizon entropy scales inversely with H_z**2 in units of Planck area.",
            },
            "mock:good",
        ),
    )
    with TestClient(api_server.app) as client:
        r_gen = client.post("/api/lawrence/synthesize-gap", json={"use_llm": True})
        assert r_gen.status_code == 200
        g = r_gen.json()["gap"]
        assert g["ok"] is True and g["generated"] is True
        assert g["cross_pillar"] is True and g["dims_checked"] is True
        assert g["target_bot"] == "mathwhiz"
        eq_after = brain.get_equations_summary(limit=100)
        assert eq_after["edges_count"] == init_edges + 2
        assert len(eq_after["equations"]) == init_eqs + 1

