"""Unit & integration tests for ScienceBot Gate-2 dimensional checks, Refute/Queue bridge & Mk6 builder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
MATHWHIZ_SRC = ROOT_DIR.parent / "mathwhiz" / "src"
for p in (ROOT_DIR, MATHWHIZ_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_mk4_grpo_rlvr as rlvr_mod  # noqa: E402
import mathwhiz_foundation as mf  # noqa: E402


def test_gate2_dimensional_audit_and_prompt_notes(tmp_path: Path) -> None:
    audit_ok = mf.audit_governing_math(
        "Compute exact GR compactness redshift",
        "z = (1 - 2*G*M/(R*c**2))**(-1/2) - 1 where G [m^3/(kg*s^2)], M [kg], R [m], c [m/s]",
        domain="Relativistic Astrophysics",
        base_dir=tmp_path,
    )
    assert audit_ok["passed"] is True
    assert audit_ok["dimensional_checked"] == 1
    assert "G*M/(R*c^2)" in audit_ok["pi_groups"]
    note = mf.build_math_foundation_prompt_note(audit_ok)
    assert "Dimensionless Buckingham-Pi Groups" in note

    audit_bad = mf.audit_governing_math(
        "Broken velocity addition",
        "v = a * t**2 where v [m/s], a [m/s^2], t [s]",
        domain="Mechanics",
        base_dir=tmp_path,
    )
    assert audit_bad["passed"] is False
    assert audit_bad["contradictions"]

    ver_bad = mf.verify_derivation_with_mathwhiz(
        "v = a * t**2",
        "v = 50.0\nprint('v=50 a=2 t=5')\nprint('PASS')",
        "v=50 a=2 t=5\nPASS",
        base_dir=tmp_path,
        variables_and_assumptions="v [m/s], a [m/s^2], t [s]",
    )
    assert ver_bad["valid"] is False
    assert "Dimensional" in ver_bad["reason"]
    fail_log = tmp_path / "memory" / "mathwhiz_dimension_failures.jsonl"
    assert fail_log.is_file()
    assert len(fail_log.read_text(encoding="utf-8").splitlines()) == 1


def test_rlvr_includes_new_math_physics_targets() -> None:
    import random

    rows = rlvr_mod._build_blindspot_parametric_rows(random.Random(123))
    domains = {r["domain"] for r in rows}
    assert "physics_buckingham_compactness" in domains
    assert "physics_pi_rad_gas_ratio" in domains
    assert "physics_lyapunov_decay_ratio" in domains
    assert hasattr(rlvr_mod, "main")


def test_mk6_builder_priority_and_dimensional_dpo(tmp_path: Path, monkeypatch) -> None:
    import build_mk6_combined_dataset as mk6_mod
    import science_bot as sb_mod

    fail_file = tmp_path / "dim_fail.jsonl"
    fail_file.write_text(
        json.dumps({
            "variables_and_assumptions": "v [m/s], a [m/s^2], t [s]",
            "math_derivation": "v = a * t**2",
            "errors": ["Dimensional mismatch across `=`"],
        }) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(mk6_mod, "DIM_FAIL_FILE", fail_file)
    pairs = mk6_mod._extract_dimensional_dpo_pairs(set())
    assert len(pairs) == 1
    assert pairs[0]["family"] == "mathwhiz_dimensional_gate"

    assert mk6_mod._priority_sort_mathwhiz_sft({"domain": "math_physics", "rung": "stage8"}) == (1, 1)
    assert mk6_mod._priority_sort_mathwhiz_sft({"domain": "algebra", "rung": "rung2"}) == (0, 0)
    assert "SI unit" in sb_mod._referee_retry_hint("mathwhiz_gate2_rejected: Dimensional error")

