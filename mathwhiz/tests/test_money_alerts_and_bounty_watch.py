"""Tests for Money-Worthy Discovery Alerts, ntfy Phone Push, Windows Toast & Watched Bounty Repo Scanner."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from math_whiz import notifier
from math_whiz.cli import main as cli_main
from math_whiz.defi_auditor import audit_solidity_source
from math_whiz.defi_lab import run_defi_battery_session
from math_whiz.memory import ExperienceStore
from math_whiz.stage8_curriculum import run_stage8_single_target
from math_whiz.web import create_app

VULN_VAULT = """
pragma solidity ^0.8.20;
contract TargetVault {
    uint256 totalAssets;
    uint256 totalSupply;
    function deposit(uint256 assets) external view returns (uint256 shares) {
        shares = (assets * totalSupply) / totalAssets;
    }
    function takeFee(uint256 amount) external pure returns (uint256 fee) {
        fee = (amount * 30) / 10000;
    }
}
"""

SAFE_VAULT = """
pragma solidity ^0.8.20;
contract SafeTargetVault {
    uint256 totalAssets;
    uint256 totalSupply;
    function deposit(uint256 assets) external view returns (uint256 shares) {
        shares = (assets * (totalSupply + 10**6)) / (totalAssets + 1);
    }
}
"""


class _FakeResp:
    def __init__(self, status: int = 200) -> None:
        self.status = status

    def __enter__(self) -> _FakeResp:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


def test_bounty_watcher_dedup_ntfy_toast_and_synthetic_suppression(tmp_path: Path, monkeypatch) -> None:
    """Real repo Z3 exploits alert via ntfy/Toast/inbox + PoC file, while synthetic drills & unchanged files do not spam."""
    db_path = tmp_path / "alerts.db"
    watch_dir = tmp_path / "bounty_repos"
    poc_dir = tmp_path / "bounty_pocs"
    watch_dir.mkdir(parents=True)
    (watch_dir / "TargetVault.sol").write_text(VULN_VAULT, encoding="utf-8")
    (watch_dir / "SafeTargetVault.sol").write_text(SAFE_VAULT, encoding="utf-8")

    ntfy_calls: list[dict[str, Any]] = []
    toast_scripts: list[str] = []

    def fake_urlopen(req, timeout=6.0):
        ntfy_calls.append(
            {
                "url": req.full_url,
                "headers": {k.lower(): v for k, v in req.header_items()},
                "body": req.data.decode("utf-8"),
                "timeout": timeout,
            }
        )
        return _FakeResp(200)

    def fake_toast(script: str, *, timeout_s: float = 6.0):
        toast_scripts.append(script)
        return 0, ""

    monkeypatch.setattr(notifier.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(notifier, "_run_powershell_toast", fake_toast)
    monkeypatch.setenv("MATH_WHIZ_ALLOW_TEST_TOAST", "1")

    store = ExperienceStore(db_path)
    # Default strict mode suppresses unverified static Z3 leads until a `forge test` PoC passes
    unverified_rep = audit_solidity_source(VULN_VAULT, file_path=str(watch_dir / "TargetVault.sol"))
    strict_res = notifier.notify_if_defi_report_money_worthy(store, unverified_rep, is_synthetic_drill=False)
    assert strict_res["alerted_count"] == 0
    assert store.get_money_alert_summary()["total"] == 0

    notifier.save_alert_config(
        store,
        {
            "ntfy_topic": "https://ntfy.sh/lamont-secret-topic/",
            "bounty_watch_dir": str(watch_dir),
            "bounty_poc_dir": str(poc_dir),
            "windows_toast_enabled": True,
            "min_defi_severity": "High",
            "require_forge_poc": False,
        },
    )

    # 1. Synthetic defi_lab drills must NOT create money-worthy alerts
    synth_rep = audit_solidity_source(VULN_VAULT, file_path="defi_lab:synthetic")
    synth_res = notifier.notify_if_defi_report_money_worthy(store, synth_rep, is_synthetic_drill=True)
    assert synth_res["alerted_count"] == 0
    assert store.get_money_alert_summary()["total"] == 0

    bat_res = run_defi_battery_session(store, count=1, run_lean4=False, export_distill=False, scan_watch_dir=False)
    assert bat_res["exploits_found"] >= 1
    assert store.get_money_alert_summary()["total"] == 0

    # 2. Watched repo scan catches High finding in TargetVault.sol (ignoring Medium since min_defi_severity=High)
    scan1 = notifier.scan_watched_bounty_repos(store)
    assert scan1["exists"] is True
    assert scan1["files_scanned"] == 2
    assert scan1["alerted_count"] == 1

    alerts = store.list_money_alerts(limit=10)
    assert len(alerts) == 1
    assert alerts[0]["category"] == "defi_exploit"
    assert alerts[0]["severity"] == "High"
    assert alerts[0]["poc_path"] and Path(alerts[0]["poc_path"]).is_file()
    assert len(ntfy_calls) == 1
    assert ntfy_calls[0]["url"] == "https://ntfy.sh/lamont-secret-topic"
    assert ntfy_calls[0]["headers"].get("priority") == "urgent"
    if sys.platform == "win32":
        assert len(toast_scripts) == 1
        assert "ToastNotificationManager" in toast_scripts[0]

    # 3. Subsequent scans without edits (or even forced rescan) do not re-send duplicate alerts
    scan2 = notifier.scan_watched_bounty_repos(store)
    assert scan2["files_scanned"] == 0
    assert scan2["alerted_count"] == 0
    scan3 = notifier.scan_watched_bounty_repos(store, force_rescan=True)
    assert scan3["alerted_count"] == 0
    assert len(ntfy_calls) == 1


def test_stage8_open_conjecture_alert_trigger_vs_routine_practice(tmp_path: Path, monkeypatch) -> None:
    """Proving Track E / Stage 9 external theorem alerts; routine practice & already-proved items do not."""
    db_path = tmp_path / "stage8_alert.db"
    store = ExperienceStore(db_path)
    ntfy_calls: list[str] = []

    monkeypatch.setattr(
        notifier.urllib.request,
        "urlopen",
        lambda req, timeout=6.0: (ntfy_calls.append(req.full_url) or _FakeResp(200)),
    )
    notifier.save_alert_config(store, {"ntfy_topic": "lamont-open-math", "windows_toast_enabled": False})

    # Routine practice target -> NO money-worthy alert
    prac_id = store.enqueue_stage8_target(
        signature="prac_add_zero_test",
        title="Practice Add Zero",
        track="putnam_algebra",
        domain="algebra",
        difficulty=2,
        statement="n + 0 = n",
        lean_target="import Mathlib.Tactic\n\ntheorem prac_add_zero_test (n : ℕ) : n + 0 = n := by sorry",
        is_external_open=False,
        source="generator:stage8_practice",
    )
    prac_item = [x for x in store.fetch_stage8_queue(status="QUEUED", limit=10) if x["id"] == prac_id][0]
    prac_res = run_stage8_single_target(store, prac_item, run_lean4=True)
    assert prac_res["proved"] is True
    assert prac_res["money_alert"] is False
    assert store.get_money_alert_summary()["total"] == 0

    # Track E / Stage 9 external open theorem -> fires money-worthy alert
    open_id = store.enqueue_stage8_target(
        signature="open_conj_add_comm_test",
        title="Open Conjecture Test Comm",
        track="open_conjecture_queue",
        domain="open_research",
        difficulty=5,
        statement="For natural numbers a b, a + b = b + a",
        lean_target="import Mathlib.Tactic\n\ntheorem open_conj_add_comm_test (a b : ℕ) : a + b = b + a := by sorry",
        is_external_open=True,
        source="pack:stage8_open_conjectures_v5.lean",
    )
    open_item = [x for x in store.fetch_stage8_queue(status="QUEUED", limit=10) if x["id"] == open_id][0]
    open_res = run_stage8_single_target(store, open_item, run_lean4=True)
    assert open_res["proved"] is True
    assert open_res["money_alert"] is True

    summ = store.get_money_alert_summary()
    assert summ["total"] == 1
    assert summ["open_breakthroughs"] == 1
    assert ntfy_calls == ["https://ntfy.sh/lamont-open-math"]


def test_web_alerts_api_ui_and_cli_commands(tmp_path: Path, monkeypatch) -> None:
    """Verify Web UI alert feed, config/test/ack endpoints, /api/bounty/watch-scan, /api/defi/audit & CLI tools."""
    db_path = tmp_path / "web_alerts.db"
    ckpt_dir = tmp_path / "ckpts"
    watch_dir = tmp_path / "repos"
    poc_dir = tmp_path / "pocs"
    watch_dir.mkdir(parents=True)
    (watch_dir / "Vuln.sol").write_text(VULN_VAULT, encoding="utf-8")

    ntfy_posts: list[str] = []
    monkeypatch.setattr(
        notifier.urllib.request,
        "urlopen",
        lambda req, timeout=6.0: (ntfy_posts.append(req.data.decode("utf-8")) or _FakeResp(200)),
    )

    app = create_app(db_path=db_path, checkpoints_dir=ckpt_dir, start_engine=False)
    with TestClient(app) as client:
        html = client.get("/").text
        for needle in ("moneyAlertsCard", "alertNtfyTopic", "saveAlertConfigUI", "sendTestAlertUI", "scanBountyWatchUI"):
            assert needle in html

        cfg_res = client.post(
            "/api/alerts/config",
            json={
                "ntfy_topic": "https://ntfy.sh/lamont-web-alerts",
                "bounty_watch_dir": str(watch_dir),
                "windows_toast_enabled": False,
                "min_defi_severity": "Medium",
                "require_forge_poc": False,
            },
        )
        assert cfg_res.status_code == 200
        cfg_json = cfg_res.json()
        assert cfg_json["ntfy_configured"] is True
        assert cfg_json["ntfy_topic"] == "lamont-web-alerts"

        test_res = client.post("/api/alerts/test")
        assert test_res.status_code == 200
        assert test_res.json()["alerted"] is True

        watch_res = client.post("/api/bounty/watch-scan", json={"watch_dir": str(watch_dir)})
        assert watch_res.status_code == 200
        assert watch_res.json()["alerted_count"] >= 1

        audit_res = client.post("/api/defi/audit", json={"source_code": VULN_VAULT, "notify": True})
        assert audit_res.status_code == 200
        assert audit_res.json()["findings_count"] >= 2

        st_res = client.get("/api/status").json()
        assert st_res["money_alerts"]["unread"] >= 2

        al_res = client.get("/api/alerts?limit=20").json()
        assert len(al_res["alerts"]) >= 2

        ack_res = client.post("/api/alerts/ack", json={}).json()
        assert ack_res["summary"]["unread"] == 0

    out_json = tmp_path / "cli_audit.json"
    assert cli_main(["--db", str(db_path), "notify-config", "--ntfy-topic", "lamont-cli-topic"]) == 0
    assert cli_main(["--db", str(db_path), "notify-test"]) == 0
    assert cli_main(["--db", str(db_path), "bounty-scan", "--watch-dir", str(watch_dir)]) == 0
    assert (
        cli_main(
            [
                "--db",
                str(db_path),
                "defi-audit",
                str(watch_dir / "Vuln.sol"),
                "--poc-dir",
                str(poc_dir),
                "--out-json",
                str(out_json),
            ]
        )
        == 0
    )
    assert json.loads(out_json.read_text(encoding="utf-8"))["findings_count"] >= 2
    assert cli_main(["--db", str(db_path), "alerts", "--ack-all"]) == 0
    assert len(ntfy_posts) >= 2


def test_frontier_only_mode_suppresses_defi_and_competition_alerts(tmp_path: Path, monkeypatch) -> None:
    """When frontier_only is enabled, DeFi exploits & competition drills stay silent while frontier proofs alert."""
    db_path = tmp_path / "frontier_alerts.db"
    ntfy_calls: list[str] = []
    monkeypatch.setattr(
        notifier.urllib.request,
        "urlopen",
        lambda req, timeout=6.0: (ntfy_calls.append(req.full_url) or _FakeResp(200)),
    )

    assert (
        cli_main(
            [
                "--db",
                str(db_path),
                "notify-config",
                "--ntfy-topic",
                "frontier-only-topic",
                "--disable-toast",
                "--frontier-only",
            ]
        )
        == 0
    )
    store = ExperienceStore(db_path)
    cfg = notifier.get_public_alert_config(store)
    assert cfg["frontier_only"] is True
    assert cfg["notify_on_defi_exploit"] is False

    rep = audit_solidity_source(VULN_VAULT, file_path="TargetVault.sol")
    d_res = notifier.notify_if_defi_report_money_worthy(store, rep, is_synthetic_drill=False, require_forge_poc=False)
    assert d_res["alerted_count"] == 0
    assert d_res["reason"] == "frontier_only"

    comp_id = store.enqueue_stage8_target(
        signature="comp_minif2f_add_zero",
        title="Competition Add Zero",
        track="open_conjecture_queue",
        domain="algebra",
        difficulty=5,
        statement="n + 0 = n",
        lean_target="import Mathlib.Tactic\n\ntheorem comp_minif2f_add_zero (n : ℕ) : n + 0 = n := by sorry",
        is_external_open=True,
        source="comp9:minif2f",
    )
    comp_item = [x for x in store.fetch_stage8_queue(status="QUEUED", limit=10) if x["id"] == comp_id][0]
    comp_res = run_stage8_single_target(store, comp_item, run_lean4=True)
    assert comp_res["proved"] is True
    assert comp_res["money_alert"] is False

    front_id = store.enqueue_stage8_target(
        signature="millennium_frontier_comm",
        title="Millennium Frontier Test",
        track="open_conjecture_queue",
        domain="millennium_bridge",
        difficulty=5,
        statement="a + b = b + a",
        lean_target="import Mathlib.Tactic\n\ntheorem millennium_frontier_comm (a b : ℕ) : a + b = b + a := by sorry",
        is_external_open=True,
        source="pack:stage8_millennium_bridge.lean",
    )
    front_item = [x for x in store.fetch_stage8_queue(status="QUEUED", limit=10) if x["id"] == front_id][0]
    front_res = run_stage8_single_target(store, front_item, run_lean4=True)
    assert front_res["proved"] is True
    assert front_res["money_alert"] is True
    assert ntfy_calls == ["https://ntfy.sh/frontier-only-topic"]
