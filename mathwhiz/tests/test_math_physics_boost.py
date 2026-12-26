"""Tests for Formal Mathematical Physics Boost: Dimensional Algebra, Stage 4/8 Lean 4 & Science Claim API."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from math_whiz.dimensions import (
    audit_equations_dimensions,
    check_equation_dimensions,
    compute_pi_groups,
    extract_unit_annotations,
    parse_unit_expr,
)
from math_whiz.engine import EngineCoordinator
from math_whiz.grad_mathlib import Stage4Challenge, investigate_stage4_batch
from math_whiz.lean_kernel import get_lean_status
from math_whiz.memory import ExperienceStore
from math_whiz.stage8_curriculum import (
    STAGE8_CURRICULUM_TRACKS,
    enqueue_science_claim_target,
    load_math_physics_pack,
    run_stage8_queue_batch,
)
from math_whiz.web import create_app


def test_si_dimensional_algebra_and_buckingham_pi() -> None:
    """Verify unit parsing, annotation extraction, mismatch detection, and Buckingham-Pi nullspace."""
    parsed_h0 = parse_unit_expr("km/s/Mpc")
    assert parsed_h0 is not None
    assert parsed_h0[0].format() == "[T^-1]"

    ctx = "G [m^3/(kg*s^2)], M [kg], R [m], c [m/s], T_K [K], T_C [K]"
    umap = extract_unit_annotations(ctx)
    assert "G" in umap and "c" in umap
    pi_groups = compute_pi_groups({k: umap[k] for k in ("G", "M", "R", "c")})
    assert pi_groups == ["G*M/(R*c^2)"]

    ok = audit_equations_dimensions(
        ["z = (1 - 2*G*M/(R*c**2))**(-1/2) - 1", "T_K = T_C + 273.15"],
        ctx,
    )
    assert ok["passed"] is True
    assert ok["checked_equations"] == 2

    bad_missing_c = check_equation_dimensions("z = (1 - 2*G*M/(R*c))**(-1/2) - 1", umap)
    assert bad_missing_c["consistent"] is False
    assert bad_missing_c["errors"]

    bad_trans = check_equation_dimensions("y = exp(R)", umap)
    assert bad_trans["consistent"] is False
    assert "dimensionless argument" in bad_trans["errors"][0]

    # Ensure English prose like `planet(s)` or `Eq. (1)` does not register bogus variables
    prose_umap = extract_unit_annotations("Observe planet(s) in Eq. (1) with speed v (km/s).")
    assert "planet" not in prose_umap
    assert "Eq" not in prose_umap
    assert prose_umap["v"].format() == "[L * T^-1]"


def test_stage4_formal_math_physics_lean4_and_traps(tmp_path: Path) -> None:
    """Prove virial/symplectic, Stefan-Boltzmann/relativistic, and Bonferroni/Chebyshev bounds in Lean 4 + traps."""
    assert get_lean_status(refresh=True)["mathlib_available"] is True
    store = ExperienceStore(tmp_path / "s4_mp.db")

    challenges = (
        Stage4Challenge("Harmonic Virial", "Virial equipartition m=2,w=3", "conservation_invariant", {"variant": "virial_equipartition", "m": 2, "w": 3}, source="test:mp"),
        Stage4Challenge("Symplectic Midpoint", "Midpoint energy invariance", "conservation_invariant", {"variant": "symplectic_midpoint", "m": 2, "k": 5}, source="test:mp"),
        Stage4Challenge("Virial Trap", "Over-tight virial trap", "conservation_invariant", {"variant": "conservation_trap", "m": 2, "w": 2}, source="test:trap"),
        Stage4Challenge("Stefan-Boltzmann", "Quartic tangent gap", "asymptotic_limit_bound", {"variant": "stefan_boltzmann_gap", "c": 3}, source="test:mp"),
        Stage4Challenge("Relativistic Excess", "Doppler factor excess", "asymptotic_limit_bound", {"variant": "relativistic_excess", "c": 2}, source="test:mp"),
        Stage4Challenge("Relativistic Trap", "Reversed relativistic bound", "asymptotic_limit_bound", {"variant": "relativistic_trap", "c": 1}, source="test:trap"),
        Stage4Challenge("Bonferroni Union", "Finite look-elsewhere union", "concentration_union_bound", {"variant": "bonferroni_union", "c": 2}, source="test:mp"),
        Stage4Challenge("Chebyshev Tail", "Chebyshev quadratic indicator", "concentration_union_bound", {"variant": "chebyshev_indicator", "c": 1}, source="test:mp"),
        Stage4Challenge("Union Trap", "Reversed union trap", "concentration_union_bound", {"variant": "union_trap", "k": 4, "c": 1}, source="test:trap"),
    )
    reports = investigate_stage4_batch(store, challenges, run_lean4=True, record_memory=True)
    assert len(reports) == 9
    for rep in reports:
        if "trap" in rep.challenge.source:
            assert rep.status == "REFUTED", f"Expected trap refutation for {rep.challenge.title}: {rep.certificate}"
        else:
            assert rep.status == "PROVED" and rep.lean4_verified is True, f"Failed Lean4 for {rep.challenge.title}: {rep.certificate}"


def test_stage8_math_physics_pack_and_science_claim_endpoints(tmp_path: Path) -> None:
    """Verify Track H pack loading, Lean 4 execution, and /api/stage8/enqueue-science-claim checks."""
    assert any(t["track"] == "math_physics" for t in STAGE8_CURRICULUM_TRACKS)
    assert get_lean_status(refresh=True)["mathlib_available"] is True

    db_path = tmp_path / "s8_mp.db"
    store = ExperienceStore(db_path)

    # Direct enqueue_science_claim_target behaviors
    rej_dim = enqueue_science_claim_target(
        store,
        title="Bad Unit Addition",
        equation="v = a*t**2",
        variables_and_assumptions="v [m/s], a [m/s^2], t [s]",
    )
    assert rej_dim["accepted"] is False
    assert rej_dim["status"] == "REJECTED_DIMENSIONAL"

    ref_false = enqueue_science_claim_target(
        store,
        title="False Algebraic Bound",
        equation="x^2 + 1 <= x",
    )
    assert ref_false["accepted"] is False
    assert ref_false["status"] == "REFUTED_COUNTEREXAMPLE"

    dim_only = enqueue_science_claim_target(
        store,
        title="Empirical Redshift Formula",
        equation="z = (1 - 2*G*M/(R*c**2))**(-1/2) - 1",
        variables_and_assumptions="G [m^3/(kg*s^2)], M [kg], R [m], c [m/s]",
    )
    assert dim_only["accepted"] is False
    assert dim_only["status"] == "DIMENSIONAL_ONLY"
    assert dim_only["dimensional_checked"] == 1
    assert "G*M/(R*c^2)" in dim_only["pi_groups"]

    app = create_app(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", start_engine=False)
    with TestClient(app) as client:
        r_pack = client.post("/api/stage8/load-math-physics")
        assert r_pack.status_code == 200
        jp = r_pack.json()
        assert jp["loaded"] is True
        assert jp["parsed_count"] == 12

        r_claim = client.post(
            "/api/stage8/enqueue-science-claim",
            json={
                "science_id": "sci123",
                "title": "Stefan-Boltzmann Positive Factor",
                "equation": "2*a*b <= a^2 + b^2",
            },
        )
        assert r_claim.status_code == 200
        jc = r_claim.json()
        assert jc["accepted"] is True
        assert jc["status"] == "QUEUED"
        assert len(jc["queued_ids"]) == 1

        # Verify queued science claims keep is_external_open=False (never hijack Stage 8 unlock)
        queued_row = store.get_stage8_target(int(jc["queued_ids"][0]))
        assert queued_row is not None
        assert queued_row["track"] == "math_physics"
        assert queued_row["is_external_open"] is False

    # Run a batch on the loaded math_physics pack using real Lean 4
    batch = run_stage8_queue_batch(store, limit=4, run_lean4=True, seed_if_empty=False, rotate_tracks=True)
    assert batch["attempted"] == 4
    assert batch["proved"] >= 3, f"Expected >=3 of 4 math_physics batch items proved cleanly: {batch}"
    # Smoke check EngineCoordinator physics interrupt path never crashes with math_physics queued
    eng = EngineCoordinator(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", auto_pilot=False, parallel_workers=1)
    phys_res = eng._run_interrupt_job({"kind": "physics", "payload": {"count": 1, "max_cycles": 6}})
    assert phys_res["count"] == 1
