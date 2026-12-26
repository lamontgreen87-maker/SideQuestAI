"""Tests for DeFi Smart-Contract Z3 SMT Auditor, Foundry PoCs, Lean 4 Invariants, Lab & UI/CLI."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from math_whiz.cli import main as cli_main
from math_whiz.defi_auditor import audit_solidity_repo, audit_solidity_source
from math_whiz.defi_lab import run_defi_battery_session
from math_whiz.distill import build_distillation_bundle
from math_whiz.engine import EngineCoordinator
from math_whiz.lean_prover import prove_lean_theorem
from math_whiz.llm_export import export_llm_finetune_bundle
from math_whiz.memory import ExperienceStore
from math_whiz.stage8_curriculum import load_defi_invariants_pack
from math_whiz.web import create_app
from tests.test_stage8_curriculum_and_readiness import _seed_stages_1_to_7

VULN_SUITE = """
pragma solidity ^0.8.20;

contract VulnerableProtocol {
    uint256 totalAssets;
    uint256 totalSupply;

    function deposit(uint256 assets) external view returns (uint256 shares) {
        shares = (assets * totalSupply) / totalAssets;
    }

    function withdraw(uint256 assets) external view returns (uint256 shares) {
        shares = (assets * totalSupply) / totalAssets;
    }

    function mint(uint256 shares) external view returns (uint256 assets) {
        assets = (shares * totalAssets + totalSupply - 1) / totalSupply;
    }

    function redeem(uint256 shares) external view returns (uint256 assets) {
        assets = (shares * totalAssets + totalSupply - 1) / totalSupply;
    }

    function calcReward(uint256 amt, uint256 rate) external pure returns (uint256) {
        return (amt / 1000) * rate;
    }

    function takeFee(uint256 amount) external pure returns (uint256 fee) {
        fee = (amount * 30) / 10000;
    }

    function swapSpot(uint256 dx, uint256 reserveIn, uint256 reserveOut) external pure returns (uint256 out) {
        out = (dx * reserveOut) / reserveIn;
    }

    function valueUsdc(uint256 usdcAmt, uint256 price) external pure returns (uint256) {
        return (usdcAmt * price) / 1e18;
    }

    function packBal(uint256 bal) external pure returns (uint128) {
        return uint128(bal);
    }

    function liquidate(uint256 seizeAmount, uint256 price) external pure returns (uint256 repay) {
        repay = (seizeAmount * price) / 10000;
    }
}
"""

SAFE_SUITE = """
pragma solidity ^0.8.20;

contract HardenedProtocol {
    uint256 totalAssets;
    uint256 totalSupply;

    function deposit(uint256 assets) external view returns (uint256 shares) {
        shares = (assets * (totalSupply + 10**6)) / (totalAssets + 1);
    }

    function withdraw(uint256 assets) external view returns (uint256 shares) {
        shares = (assets * totalSupply + totalAssets - 1) / totalAssets;
    }

    function takeFee(uint256 amount) external pure returns (uint256 fee) {
        fee = (amount * 30 + 10000 - 1) / 10000;
        require(fee > 0, "zero");
    }

    function swapConstantProduct(uint256 dx, uint256 reserveIn, uint256 reserveOut) external pure returns (uint256 out) {
        out = (dx * reserveOut) / (reserveIn + dx);
    }

    function packBal(uint256 bal) external pure returns (uint128) {
        require(bal <= type(uint128).max, "overflow");
        return uint128(bal);
    }
}
"""


def test_defi_z3_auditor_catches_all_8_bug_classes_and_avoids_false_positives(tmp_path: Path) -> None:
    """Verify bit-exact Z3 witnesses & Foundry PoCs across all 8 bug classes with 0 false positives on hardened math."""
    rep_v = audit_solidity_source(VULN_SUITE, file_path="Vault.sol")
    cats = {f.category for f in rep_v.findings}
    expected = {
        "erc4626_inflation",
        "wrong_rounding_direction",
        "div_before_mul",
        "zero_fee_truncation",
        "amm_invariant_leak",
        "decimal_scaling_mismatch",
        "unsafe_downcast",
        "liquidation_truncation",
    }
    assert expected.issubset(cats), f"Missing categories: {expected - cats}"
    for f in rep_v.findings:
        assert f.verified_by_z3 is True
        assert f.z3_witness
        assert "pragma solidity" in f.foundry_poc and "assert" in f.foundry_poc
        assert "theorem " in f.lean4_invariant

    rep_s = audit_solidity_source(SAFE_SUITE, file_path="Safe.sol")
    assert len(rep_s.findings) == 0, f"Unexpected false positives: {rep_s.findings}"
    assert len(rep_s.safe_checks) >= 4

    # Directory scanner skips test/ and node_modules/ cleanly
    src_dir = tmp_path / "contest" / "src"
    test_dir = tmp_path / "contest" / "test"
    src_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)
    (src_dir / "Target.sol").write_text(VULN_SUITE, encoding="utf-8")
    (test_dir / "Mock.t.sol").write_text(VULN_SUITE, encoding="utf-8")
    repo_rep = audit_solidity_repo(tmp_path / "contest")
    assert repo_rep.files_scanned == 1
    assert repo_rep.findings_count >= 8


def test_defi_invariants_pack_and_4pillar_battery_distill_autopilot_ui_cli(tmp_path: Path, capsys) -> None:
    """Verify DeFi v1 Lean invariants, 4-pillar DeFi Lab, SFT/DPO export, AutoPilot, Web UI & CLI."""
    db_path = tmp_path / "defi.db"
    ckpt_dir = tmp_path / "ckpts"
    store = ExperienceStore(db_path)
    _seed_stages_1_to_7(store, tmp_path)

    # 1. Load & prove DeFi Invariants v1 (Nat mulDiv Floor/Ceil, Redeem, Fee Split, AMM)
    lres = load_defi_invariants_pack(store, retry_deferred=True)
    assert lres["loaded"] is True
    assert lres["parsed_count"] == 12
    qrows = {
        r["title"]: r
        for r in store.fetch_stage8_queue(status="QUEUED", limit=50)
        if "defi_invariants_v1" in str(r.get("source") or "")
    }
    assert len(qrows) == 12
    for title in (
        "AMM Constant-Product Fee Surplus Conservation",
        "Integer mulDivDown Never Over-Allocates",
        "Integer mulDivUp Ceiling Never Under-Charges",
        "ERC-4626 Round-Down Deposit-Redeem No Free Money",
        "Division-Before-Multiplication Integer Truncation Bound",
        "Fee Deduction Conservation Identity",
    ):
        row = qrows[title]
        pr = prove_lean_theorem(row["lean_target"], store=store, timeout_s=35.0, allow_pass1_heuristics=True, record_memory=True)
        assert pr.proved is True, f"DeFi invariant failed: {title} -> {pr.error_summary}"
        store.update_stage8_target(int(row["id"]), status="PROVED", winning_tactic=pr.winning_label or "", proof_code=pr.full_lean_code)

    # 2. Run 4-pillar DeFi Bounty Lab + verify SFT/DPO export includes DeFi traces
    d_res = run_defi_battery_session(
        store,
        count=3,
        seed=42,
        run_lean4=True,
        checkpoints_dir=ckpt_dir,
        export_distill=True,
        finetune_dir=tmp_path / "finetune",
    )
    assert d_res["exploits_found"] >= 2
    assert d_res["patches_verified"] >= 1
    assert d_res["ineq_proved"] >= 1
    assert d_res["traps_refuted"] >= 1
    assert d_res["lean_proved"] >= 2
    assert d_res["distill_sync"]["sft_count"] > 0

    exp = export_llm_finetune_bundle(store, out_dir=tmp_path / "finetune")
    assert exp["defi_sft_count"] >= 6
    dist_res = build_distillation_bundle(store, out_dir=tmp_path / "finetune" / "distill")
    assert dist_res["task_counts"]["defi_audit"] >= 3

    # 3. AutoPilot cycle 6 dispatches defi_lab cleanly while keeping 0..3/4/5 unchanged
    eng = EngineCoordinator(db_path=db_path, checkpoints_dir=ckpt_dir, auto_pilot=False, parallel_workers=1)
    assert eng._choose_curriculum_mode(store, cycle_idx=0)[0] == "stage8_drill"
    assert eng._choose_curriculum_mode(store, cycle_idx=4)[0] == "geometry_lab"
    assert eng._choose_curriculum_mode(store, cycle_idx=5)[0] == "olympiad_battery"
    assert eng._choose_curriculum_mode(store, cycle_idx=6)[0] == "defi_lab"

    eng.start()
    try:
        h = eng.submit_interrupt("defi_lab", {"count": 2, "run_lean4": False, "export_distill": False})
        deadline = time.time() + 20.0
        job = None
        while time.time() < deadline:
            job = eng.get_job(h["job_id"])
            if job and job["status"] in ("DONE", "ERROR"):
                break
            time.sleep(0.05)
        assert job is not None and job["status"] == "DONE"
        assert job["result"]["exploits_found"] >= 1
    finally:
        eng.stop()

    # 4. Web UI, FastAPI routes & CLI
    app = create_app(db_path=db_path, checkpoints_dir=ckpt_dir, start_engine=False)
    with TestClient(app) as client:
        html = client.get("/").text
        for needle in ("defiBountyCard", "runDefiAuditUI", "loadDefiPackUI", "msFiltDefi_v1", "DEFI_V1"):
            assert needle in html, f"Missing DeFi UI control: {needle}"

        r_ld = client.post("/api/stage8/load-defi")
        assert r_ld.status_code == 200 and r_ld.json()["parsed_count"] == 12

        r_aud = client.post("/api/defi/audit", json={"source_code": VULN_SUITE})
        assert r_aud.status_code == 200 and r_aud.json()["findings_count"] >= 8

        r_bat = client.post("/api/defi/battery", json={"count": 1, "run_lean4": False, "export_distill": False})
        assert r_bat.status_code == 200 and r_bat.json()["exploits_found"] >= 1

        l9 = client.get("/api/progress").json()["evolution"]["level9_grind"]
        ds = l9["defi_security"]
        assert ds["inv_total"] == 12 and ds["inv_proved"] >= 6
        assert ds["z3_exploits"] >= 2 and ds["z3_safe"] >= 1

    sol_file = tmp_path / "Target.sol"
    sol_file.write_text(VULN_SUITE, encoding="utf-8")
    poc_dir = tmp_path / "pocs"
    assert cli_main(["--db", str(db_path), "stage8-roadmap", "--load-defi"]) == 0
    assert cli_main(["--db", str(db_path), "defi-battery", "--count", "1", "--no-lean4", "--no-distill"]) == 0
    assert cli_main(["--db", str(db_path), "defi-audit", str(sol_file), "--poc-dir", str(poc_dir)]) == 0
    out_txt = capsys.readouterr().out
    assert "Loaded DeFi Invariants v1" in out_txt
    assert "DeFi Security & Invariant Bounty Battery" in out_txt
    assert "Math Whiz DeFi Z3 SMT Audit" in out_txt
    assert len(list(poc_dir.glob("*.t.sol"))) >= 8
