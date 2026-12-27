"""Tests for two-way LAN peer knowledge & neural checkpoint synchronization."""

from __future__ import annotations

import hashlib
import json
import shutil
import socket
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from math_whiz.engine import EngineCoordinator
from math_whiz.memory import ExperienceStore
from math_whiz.model import FourMindBrain
import math_whiz.peer_sync as peer_sync_mod
from math_whiz.peer_sync import (
    PeerDiscoveryService,
    checkpoint_rank,
    detect_tailscale_info,
    discover_lan_peers,
    discover_tailscale_peers,
    get_node_identity,
    get_peer_config,
    get_public_peer_config,
    save_peer_config,
    sync_with_peer,
    validate_and_install_peer_brain,
)
from math_whiz.web import create_app


class _TestClientTransport:
    """In-process FastAPI TestClient adapter matching HttpPeerTransport interface."""

    def __init__(self, client: TestClient, token: str = "") -> None:
        self.client = client
        self.token = token

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs: dict[str, str] = {}
        if self.token:
            hdrs["Authorization"] = f"Bearer {self.token}"
            hdrs["X-Math-Whiz-Token"] = self.token
        if extra:
            hdrs.update(extra)
        return hdrs

    def get_json(self, path: str) -> dict[str, Any]:
        res = self.client.get(path, headers=self._headers())
        res.raise_for_status()
        return res.json()

    def post_json(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        res = self.client.post(path, json=body, headers=self._headers())
        res.raise_for_status()
        return res.json()

    def get_bytes(self, path: str) -> tuple[bytes, dict[str, str]]:
        res = self.client.get(path, headers=self._headers())
        res.raise_for_status()
        return res.content, {k.lower(): v for k, v in res.headers.items()}

    def post_bytes(self, path: str, data: bytes, headers: dict[str, str]) -> dict[str, Any]:
        res = self.client.post(
            path,
            content=data,
            headers=self._headers({"Content-Type": "application/octet-stream", **headers}),
        )
        res.raise_for_status()
        return res.json()


def test_cloned_db_gets_distinct_node_id_and_detects_clone_watermark(tmp_path: Path) -> None:
    db_a = tmp_path / "node_a" / "math_whiz.db"
    db_b = tmp_path / "node_b" / "math_whiz.db"
    store_a = ExperienceStore(db_a)
    ident_a = get_node_identity(store_a)

    pid = store_a.upsert_problem(
        canonical_sig="Eq(VAR_0**2 - 4, 0)",
        equations=("x**2 - 4 = 0",),
        source="curated",
        sympy_stumper=False,
    )
    store_a.record_problem_result(
        pid,
        verdict="VERIFIED",
        solutions=({"x": "2"}, {"x": "-2"}),
        trace_summary=[{"move": "sympy_solve_direct"}],
    )
    store_a.add_training_trace(
        tokens=[1, 2, 3],
        move_type="sympy_solve_direct",
        features=[0.1] * 16,
        label=1.0,
        value_target=1.0,
    )
    manifest_before_clone = store_a.build_peer_manifest()

    # Simulate copying DB to another node/path via bot_transfer_kit
    db_b.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(db_a, db_b)
    store_b = ExperienceStore(db_b)
    ident_b = get_node_identity(store_b)
    assert ident_b["node_id"] != ident_a["node_id"]

    wm = store_b.detect_clone_watermarks(manifest_before_clone)
    assert wm["problems"]["ts"] > 0.0
    assert wm["training_traces"]["ts"] > 0.0

    # New delta added only on A after clone should be detected as unseen
    time.sleep(0.02)
    pid2 = store_a.upsert_problem(
        canonical_sig="Eq(sqrt(VAR_0 + 3) + VAR_0, 9)",
        equations=("sqrt(x + 3) + x = 9",),
        source="brainstorm",
        sympy_stumper=True,
    )
    store_a.record_problem_result(
        pid2,
        verdict="VERIFIED",
        solutions=({"x": "6"},),
        trace_summary=[],
    )
    delta = store_a.export_peer_batch(
        "problems",
        since_ts=wm["problems"]["ts"],
        since_id=wm["problems"]["id"],
    )
    sigs = [item["canonical_sig"] for item in delta["items"]]
    assert "Eq(sqrt(VAR_0 + 3) + VAR_0, 9)" in sigs
    assert "Eq(VAR_0**2 - 4, 0)" not in sigs


def test_two_way_peer_knowledge_and_brain_sync_end_to_end(tmp_path: Path) -> None:
    db_ser5 = tmp_path / "ser5" / "math_whiz.db"
    ckpt_ser5 = tmp_path / "ser5" / "checkpoints"
    db_pc2 = tmp_path / "pc2" / "math_whiz.db"
    ckpt_pc2 = tmp_path / "pc2" / "checkpoints"

    s_ser5 = ExperienceStore(db_ser5)
    s_pc2 = ExperienceStore(db_pc2)

    # Seed SER5 with a verified problem, pattern, discovery, Lean-verified theorem, frontier conjecture, stage8 proof, and trace
    p_ser5 = s_ser5.upsert_problem(
        canonical_sig="Eq(sqrt(VAR_0 + 3) + sqrt(2*VAR_0 - 1), 7)",
        equations=("sqrt(x + 3) + sqrt(2*x - 1) = 7",),
        source="ser5:brainstorm",
        sympy_stumper=True,
    )
    s_ser5.record_problem_result(
        p_ser5,
        verdict="VERIFIED",
        solutions=({"x": "13"},),
        trace_summary=[{"cycle": 1, "move": "isolate_and_square"}],
    )
    s_ser5.add_solved_pattern(
        canonical_sig="Eq(sqrt(VAR_0 + 3) + sqrt(2*VAR_0 - 1), 7)",
        equations=("sqrt(x + 3) + sqrt(2*x - 1) = 7",),
        signature_vec=[0.2] * 16,
        winning_move_type="isolate_and_square",
        winning_target_desc="isolate first radical",
        complexity=14,
    )
    s_ser5.upsert_discovery(
        problem_id=p_ser5,
        canonical_sig="Eq(sqrt(VAR_0 + 3) + sqrt(2*VAR_0 - 1), 7)",
        equations=("sqrt(x + 3) + sqrt(2*x - 1) = 7",),
        source="ser5:brainstorm",
        title="SER5 Radical Breakthrough",
        verdict="VERIFIED",
        solutions=[{"x": "13"}],
        trace_steps=[{"cycle": 1}],
        cycles_used=2,
        peak_complexity=14,
        exact_symbolic_count=1,
        sympy_stumper=True,
        novelty_score=78.0,
        novelty_breakdown={"stumper_pts": 30.0},
    )
    s_ser5.upsert_theorem_run(
        canonical_sig="thm_ser5_amgm",
        title="SER5 Weighted AM-GM",
        topic="AM-GM",
        statement="a/b + b/a >= 2",
        domain_spec='{"a": "positive", "b": "positive"}',
        lhs_str="a/b + b/a",
        rhs_str="2",
        status="PROVED",
        proof_certificate="SOS square (a-b)^2/(a*b) >= 0",
        lemmas=["sq_nonneg"],
        counterexamples=[],
        barrier_tags=[],
        trace_steps=[],
        sft_messages=[{"role": "assistant", "content": "nlinarith"}],
        contrastive_pairs=[{"chosen": "nlinarith", "rejected": "sorry"}],
        source="ser5:rung2",
        cycles_used=1,
        rung="stage4",
        lean4_verified=True,
        lean4_code="import Mathlib.Tactic\ntheorem ser5_amgm : True := by trivial",
    )
    s_ser5.upsert_frontier_conjecture(
        signature="front_ser5_ym",
        title="SER5 Coercive Gap",
        domain="yang_mills",
        statement="2*(x^2+y^2) <= 3*x^2+3*y^2",
        status="PROVED",
        lean4_code="import Mathlib.Tactic\ntheorem ym_gap : True := by trivial",
        lean4_verified=True,
    )
    q_id_ser5 = s_ser5.enqueue_stage8_target(
        signature="s8_shared_target",
        title="Shared Open Target",
        track="open_conjecture_queue",
        domain="open_research",
        difficulty=3,
        statement="0 <= (a - b)^2",
        lean_target="theorem s8_shared (a b : Real) : 0 <= (a - b)^2 := by sorry",
        is_external_open=True,
    )
    s_ser5.update_stage8_target(
        q_id_ser5,
        status="PROVED",
        proof_code="theorem s8_shared (a b : Real) : 0 <= (a - b)^2 := by nlinarith",
        winning_tactic="nlinarith",
    )
    s_ser5.add_training_trace(
        tokens=[5, 6, 7, 8],
        move_type="isolate_and_square",
        features=[0.3] * 16,
        label=1.0,
        value_target=1.0,
    )

    # Seed PC2 with:
    # 1) A weaker UNPROVED version of SER5's theorem (must be upgraded, never downgraded)
    # 2) A QUEUED version of s8_shared_target (must upgrade to PROVED)
    # 3) PC2's own unique verified problem, trace, and a STRONGER FourMindBrain checkpoint!
    s_pc2.upsert_theorem_run(
        canonical_sig="thm_ser5_amgm",
        title="SER5 Weighted AM-GM",
        topic="AM-GM",
        statement="a/b + b/a >= 2",
        domain_spec='{"a": "positive", "b": "positive"}',
        lhs_str="a/b + b/a",
        rhs_str="2",
        status="UNPROVED",
        proof_certificate=None,
        lemmas=[],
        counterexamples=[],
        barrier_tags=[],
        trace_steps=[],
        sft_messages=[],
        contrastive_pairs=[],
        source="pc2:attempt",
        cycles_used=4,
        rung="stage4",
        lean4_verified=False,
        lean4_code=None,
    )
    s_pc2.enqueue_stage8_target(
        signature="s8_shared_target",
        title="Shared Open Target",
        track="open_conjecture_queue",
        domain="open_research",
        difficulty=3,
        statement="0 <= (a - b)^2",
        lean_target="theorem s8_shared (a b : Real) : 0 <= (a - b)^2 := by sorry",
        is_external_open=True,
    )
    p_pc2 = s_pc2.upsert_problem(
        canonical_sig="Eq(exp(2*VAR_0) - 5*exp(VAR_0) + 6, 0)",
        equations=("exp(2*x) - 5*exp(x) + 6 = 0",),
        source="pc2:work",
        sympy_stumper=True,
    )
    s_pc2.record_problem_result(
        p_pc2,
        verdict="VERIFIED",
        solutions=({"x": "log(2)"}, {"x": "log(3)"}),
        trace_summary=[{"cycle": 1, "move": "substitute_subtree"}],
    )
    s_pc2.add_training_trace(
        tokens=[9, 10, 11],
        move_type="substitute_subtree",
        features=[0.4] * 16,
        label=1.0,
        value_target=1.0,
    )

    # Give SER5 an older weaker brain (12/16) and PC2 a stronger brain (15/16)
    brain_ser5 = FourMindBrain(neural_blend=0.75)
    ckpt_ser5.mkdir(parents=True, exist_ok=True)
    brain_ser5.save(ckpt_ser5 / "active_brain.pt")
    s_ser5.record_checkpoint(
        path=str(ckpt_ser5 / "active_brain.pt"),
        arena_score=12.5,
        solved_count=12,
        total_eval=16,
        promoted=True,
        notes="SER5 baseline 12/16",
        metrics={"r1_pure_nn_score": 11.0, "multi_rung_score": 8.0},
    )

    brain_pc2 = FourMindBrain(neural_blend=0.90)
    ckpt_pc2.mkdir(parents=True, exist_ok=True)
    brain_pc2.save(ckpt_pc2 / "active_brain.pt")
    s_pc2.record_checkpoint(
        path=str(ckpt_pc2 / "active_brain.pt"),
        arena_score=15.6,
        solved_count=15,
        total_eval=16,
        promoted=True,
        notes="PC2 upgraded 15/16",
        metrics={"r1_pure_nn_score": 14.5, "multi_rung_score": 10.5},
    )

    app_ser5 = create_app(
        db_path=db_ser5,
        checkpoints_dir=ckpt_ser5,
        auth_token="lan-secret",
        start_engine=False,
        enable_peer_discovery=False,
    )
    app_pc2 = create_app(
        db_path=db_pc2,
        checkpoints_dir=ckpt_pc2,
        auth_token="lan-secret",
        start_engine=False,
        enable_peer_discovery=False,
    )

    with TestClient(app_ser5) as client_ser5, TestClient(app_pc2) as client_pc2:
        # Unauthenticated peer endpoints must return 401
        assert client_ser5.get("/api/peer/manifest").status_code == 401
        assert client_ser5.get("/").status_code == 200
        html_ser5 = client_ser5.get("/").text
        assert "Peer Knowledge Sync" in html_ser5
        assert "Tailscale" in html_ser5

        # PC2 runs bidirectional sync against SER5
        res = sync_with_peer(
            s_pc2,
            ckpt_pc2,
            "http://192.168.1.208:8765",
            token="lan-secret",
            sync_brain=True,
            transport_factory=lambda _u, tok: _TestClientTransport(client_ser5, token=tok),
        )
        assert res["ok"] is True
        assert res["pulled_new"] >= 7  # 1 prob + 1 pat + 1 disc + 1 thm + 1 front + 1 s8 + 1 trace
        assert res["pushed_new"] >= 2  # 1 prob + 1 trace pushed to SER5
        assert res["brain_action"] == "pushed_better_brain"

        # Verify PC2 received SER5's knowledge and upgraded weaker records
        pc2_thms = {t["canonical_sig"]: t for t in s_pc2.list_theorem_runs(limit=10)}
        assert pc2_thms["thm_ser5_amgm"]["status"] == "PROVED"
        assert pc2_thms["thm_ser5_amgm"]["lean4_verified"] is True
        pc2_s8 = {q["signature"]: q for q in s_pc2.fetch_stage8_queue(status="ALL", limit=10)}
        assert pc2_s8["s8_shared_target"]["status"] == "PROVED"
        assert pc2_s8["s8_shared_target"]["winning_tactic"] == "nlinarith"
        assert len(s_pc2.list_discoveries(limit=10)) == 1
        assert len(s_pc2.list_frontier_conjectures(limit=10)) == 1

        # Verify SER5 received PC2's unique problem, unlearned trace, and superior 15/16 brain!
        ser5_probs = {tuple(p["equations"]): p for p in s_ser5.list_recent_problems(limit=10)}
        assert ("exp(2*x) - 5*exp(x) + 6 = 0",) in ser5_probs
        assert ser5_probs[("exp(2*x) - 5*exp(x) + 6 = 0",)]["verdict"] == "VERIFIED"
        assert s_ser5.get_stats()["training_traces"] == 2
        assert s_ser5.get_stats()["unlearned_traces"] == 2
        ser5_ckpt = s_ser5.get_active_checkpoint()
        assert ser5_ckpt is not None
        assert ser5_ckpt["solved_count"] == 15
        assert FourMindBrain.load(ckpt_ser5 / "active_brain.pt", device="cpu").neural_blend == pytest.approx(0.90)

        # Second sync in reverse direction must be idempotent (zero duplicate inserts or downgrades!)
        res2 = sync_with_peer(
            s_ser5,
            ckpt_ser5,
            "http://192.168.1.55:8765",
            token="lan-secret",
            sync_brain=True,
            transport_factory=lambda _u, tok: _TestClientTransport(client_pc2, token=tok),
        )
        assert res2["ok"] is True
        assert res2["pulled_new"] == 0
        assert res2["pushed_new"] == 0
        assert res2["brain_action"] == "equal"
        assert s_ser5.get_stats()["training_traces"] == 2
        assert s_pc2.get_stats()["training_traces"] == 2

        # Reject corrupt brain upload cleanly without overwriting active_brain.pt
        bad_post = client_ser5.post(
            "/api/peer/brain",
            content=b"not-a-valid-pytorch-checkpoint",
            headers={
                "Authorization": "Bearer lan-secret",
                "X-Brain-Sha256": hashlib.sha256(b"not-a-valid-pytorch-checkpoint").hexdigest(),
                "X-Brain-Meta": json.dumps({"solved_count": 16, "arena_score": 16.0}),
            },
        )
        assert bad_post.status_code == 422
        assert FourMindBrain.load(ckpt_ser5 / "active_brain.pt", device="cpu").neural_blend == pytest.approx(0.90)

        # Peer config endpoint persists & masks token
        cfg_res = client_ser5.post(
            "/api/peer/config",
            headers={"Authorization": "Bearer lan-secret"},
            json={"peers": "http://192.168.1.55:8765", "interval_sec": 120},
        )
        assert cfg_res.status_code == 200
        assert cfg_res.json()["peers"] == ["http://192.168.1.55:8765"]
        assert cfg_res.json()["interval_sec"] == 120
        assert "token" not in cfg_res.json()


def test_corrupt_brain_rejected_before_install(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "b.db")
    ckpt_dir = tmp_path / "ckpts"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_and_install_peer_brain(
            store,
            ckpt_dir,
            b"abc",
            {"solved_count": 10},
            expected_sha256="deadbeef",
        )
    assert not (ckpt_dir / "active_brain.pt").exists()


def test_udp_lan_discovery_finds_peer(tmp_path: Path) -> None:
    # Pick an unused UDP port dynamically for isolated test
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        udp_port = s.getsockname()[1]

    svc = PeerDiscoveryService(
        node_id="ser5-test-node",
        hostname="DESKTOP-SER5",
        http_port=8765,
        discovery_port=udp_port,
    )
    assert svc.start() is True
    try:
        found = discover_lan_peers(
            self_node_id="gaming-pc-node",
            self_hostname="GAMING-PC",
            self_port=8765,
            discovery_port=udp_port,
            timeout_s=0.6,
        )
        assert len(found) >= 1
        assert any(p["node_id"] == "ser5-test-node" and p["url"].endswith(":8765") for p in found)
    finally:
        svc.stop()


def test_engine_peer_sync_interrupt_and_config_roundtrip(tmp_path: Path) -> None:
    db_file = tmp_path / "eng.db"
    ckpt_dir = tmp_path / "ckpts"
    store = ExperienceStore(db_file)
    save_peer_config(store, {"peers": [], "discovery": False, "enabled": True})
    cfg = get_peer_config(store)
    assert cfg["discovery"] is False

    eng = EngineCoordinator(
        db_path=db_file,
        checkpoints_dir=ckpt_dir,
        auto_pilot=False,
        parallel_workers=2,
        enable_peer_discovery=False,
    )
    eng.start()
    try:
        handle = eng.submit_interrupt("peer_sync", {"discover": False})
        deadline = time.time() + 8.0
        job = None
        while time.time() < deadline:
            job = eng.get_job(handle["job_id"])
            if job and job["status"] in ("DONE", "ERROR"):
                break
            time.sleep(0.1)
        assert job is not None
        assert job["status"] == "DONE"
        assert job["result"]["peer_count"] == 0
        assert eng.get_status()["rounds_since_lesson"] == 0
    finally:
        eng.stop(timeout=5.0)


def test_real_tcp_http_peer_sync_and_cli(tmp_path: Path) -> None:
    import uvicorn
    from math_whiz import cli

    db_a = tmp_path / "live_a.db"
    ckpt_a = tmp_path / "ckpt_a"
    db_b = tmp_path / "live_b.db"
    ckpt_b = tmp_path / "ckpt_b"

    sa = ExperienceStore(db_a)
    sb = ExperienceStore(db_b)
    pid_a = sa.upsert_problem(
        canonical_sig="Eq(VAR_0**2 - 16, 0)",
        equations=("x**2 - 16 = 0",),
        source="node_a",
        sympy_stumper=False,
    )
    sa.record_problem_result(
        pid_a,
        verdict="VERIFIED",
        solutions=({"x": "4"}, {"x": "-4"}),
        trace_summary=[],
    )
    brain_a = FourMindBrain(neural_blend=0.88)
    ckpt_a.mkdir(parents=True, exist_ok=True)
    brain_a.save(ckpt_a / "active_brain.pt")
    sa.record_checkpoint(
        path=str(ckpt_a / "active_brain.pt"),
        arena_score=14.8,
        solved_count=14,
        total_eval=16,
        promoted=True,
        notes="Live HTTP brain",
    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    app_a = create_app(
        db_path=db_a,
        checkpoints_dir=ckpt_a,
        auth_token="tcp-tok",
        start_engine=False,
        http_port=port,
        enable_peer_discovery=False,
    )
    cfg = uvicorn.Config(app_a, host="127.0.0.1", port=port, log_level="warning")
    srv = uvicorn.Server(cfg)
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    try:
        deadline = time.time() + 8.0
        while not srv.started and time.time() < deadline:
            time.sleep(0.05)
        assert srv.started

        rc = cli.main(
            [
                "--db",
                str(db_b),
                "--checkpoints",
                str(ckpt_b),
                "peer-sync",
                "--peer",
                f"http://127.0.0.1:{port}",
                "--token",
                "tcp-tok",
            ]
        )
        assert rc == 0
        b_probs = {tuple(p["equations"]): p for p in sb.list_recent_problems(limit=10)}
        assert ("x**2 - 16 = 0",) in b_probs
        assert sb.get_active_checkpoint() is not None
        assert sb.get_active_checkpoint()["solved_count"] == 14
        assert FourMindBrain.load(ckpt_b / "active_brain.pt", device="cpu").neural_blend == pytest.approx(0.88)
    finally:
        srv.should_exit = True
        th.join(timeout=5.0)


def test_tailscale_detection_and_peer_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(peer_sync_mod, "_read_tailscale_status_json", lambda: None)
    off = detect_tailscale_info(http_port=8765)
    assert off == {
        "installed": False,
        "online": False,
        "ip": "",
        "dns_name": "",
        "url": "",
        "nas_unc": "",
        "peers": [],
    }
    assert discover_tailscale_peers(http_port=8765) == []

    fake_status = {
        "BackendState": "Running",
        "Self": {
            "TailscaleIPs": ["100.125.54.50", "fd7a:115c:a1e0::1"],
            "DNSName": "ser5.tailnet.ts.net.",
            "Online": True,
        },
        "Peer": {
            "k1": {
                "HostName": "gaming-pc",
                "DNSName": "gaming-pc.tailnet.ts.net.",
                "OS": "windows",
                "TailscaleIPs": ["100.88.1.9"],
                "Online": True,
            },
            "k2": {
                "HostName": "pixel-phone",
                "DNSName": "pixel.tailnet.ts.net.",
                "OS": "android",
                "TailscaleIPs": ["100.88.1.10"],
                "Online": True,
            },
            "k3": {
                "HostName": "offline-box",
                "DNSName": "offline.tailnet.ts.net.",
                "OS": "linux",
                "TailscaleIPs": ["100.88.1.11"],
                "Online": False,
            },
        },
    }
    monkeypatch.setattr(peer_sync_mod, "_read_tailscale_status_json", lambda: fake_status)
    info = detect_tailscale_info(http_port=8765)
    assert info["installed"] is True
    assert info["online"] is True
    assert info["ip"] == "100.125.54.50"
    assert info["dns_name"] == "ser5.tailnet.ts.net"
    assert info["url"] == "http://100.125.54.50:8765"
    assert info["nas_unc"] == r"\\100.125.54.50\nas"
    assert [p["hostname"] for p in info["peers"]] == ["gaming-pc", "pixel-phone", "offline-box"]

    # Bind an ephemeral TCP listener on 127.0.0.1 and verify probe finds only online desktop peer
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(2)
    port = listener.getsockname()[1]
    accepted: list[socket.socket] = []

    def _accept_loop() -> None:
        while True:
            try:
                conn, _ = listener.accept()
                accepted.append(conn)
            except OSError:
                break

    th = threading.Thread(target=_accept_loop, daemon=True)
    th.start()
    try:
        monkeypatch.setattr(
            peer_sync_mod,
            "detect_tailscale_info",
            lambda http_port=8765: {
                "installed": True,
                "online": True,
                "ip": "100.125.54.50",
                "dns_name": "ser5.tailnet.ts.net",
                "url": f"http://127.0.0.1:{http_port}",
                "nas_unc": r"\\100.125.54.50\nas",
                "peers": [
                    {"hostname": "gaming-pc", "dns_name": "gaming-pc.ts.net", "os": "windows", "ip": "127.0.0.1", "online": True},
                    {"hostname": "phone", "dns_name": "phone.ts.net", "os": "android", "ip": "127.0.0.1", "online": True},
                    {"hostname": "sleepy", "dns_name": "sleepy.ts.net", "os": "linux", "ip": "127.0.0.1", "online": False},
                ],
            },
        )
        found = discover_tailscale_peers(http_port=port, probe_timeout_s=0.5)
        assert len(found) == 1
        assert found[0]["node_id"] == "ts:gaming-pc"
        assert found[0]["via"] == "tailscale"
        assert found[0]["url"] == f"http://127.0.0.1:{port}"
    finally:
        for c in accepted:
            try:
                c.close()
            except OSError:
                pass
        listener.close()
        th.join(timeout=2.0)

    # After socket closes, peer probe gracefully skips unreachable peer
    assert discover_tailscale_peers(http_port=port, probe_timeout_s=0.2) == []


def test_peer_config_tailscale_flag_web_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "cfg.db"
    ckpt_dir = tmp_path / "ckpts"
    store = ExperienceStore(db_path)
    pub0 = get_public_peer_config(store)
    assert "tailscale" in pub0

    app = create_app(
        db_path=db_path,
        checkpoints_dir=ckpt_dir,
        auth_token="cfg-tok",
        start_engine=False,
        enable_peer_discovery=False,
    )
    client = TestClient(app)
    res_status = client.get("/api/peer/status")
    assert res_status.status_code == 200
    assert "tailscale" in res_status.json()

    hdrs = {"X-Math-Whiz-Token": "cfg-tok"}
    res_off = client.post("/api/peer/config", json={"tailscale": False}, headers=hdrs)
    assert res_off.status_code == 200
    assert res_off.json()["tailscale"] is False

    res_on = client.post("/api/peer/config", json={"tailscale": True}, headers=hdrs)
    assert res_on.status_code == 200
    assert res_on.json()["tailscale"] is True


def test_smb_snapshot_auto_ingest_and_code_downgrade_guard(tmp_path: Path) -> None:
    import os
    from math_whiz.network_sync import ingest_latest_snapshot_if_newer, sync_mathwhiz_to_share

    live_db = tmp_path / "ser5" / "data" / "math_whiz.db"
    live_ckpt = tmp_path / "ser5" / "checkpoints"
    live_store = ExperienceStore(live_db)

    snap_db = tmp_path / "ser5" / "data" / "math_whiz_latest.db"
    snap_store = ExperienceStore(snap_db)
    pid = snap_store.upsert_problem(
        canonical_sig="Eq(3*VAR_0 - 12, 0)",
        equations=("3*x - 12 = 0",),
        source="gaming_pc:work",
        sympy_stumper=False,
    )
    snap_store.record_problem_result(
        pid,
        verdict="VERIFIED",
        solutions=({"x": "4"},),
        trace_summary=[],
    )
    snap_store.upsert_theorem_run(
        canonical_sig="thm_gaming_pc_sq",
        title="Gaming PC Square Nonneg",
        topic="inequality",
        statement="x^2 >= 0",
        domain_spec='{"x": "real"}',
        lhs_str="x^2",
        rhs_str="0",
        status="PROVED",
        proof_certificate="sq_nonneg",
        lemmas=["sq_nonneg"],
        counterexamples=[],
        barrier_tags=[],
        trace_steps=[],
        sft_messages=[],
        contrastive_pairs=[],
        source="gaming_pc:rung2",
        cycles_used=1,
        rung="stage4",
        lean4_verified=True,
        lean4_code="theorem gpc_sq (x : Real) : 0 <= x^2 := by positivity",
    )

    res1 = ingest_latest_snapshot_if_newer(live_store, live_ckpt)
    assert res1["ok"] is True
    assert res1["skipped"] is False
    assert res1["merged_new"] >= 2
    assert any(tuple(p["equations"]) == ("3*x - 12 = 0",) for p in live_store.list_recent_problems(limit=10))
    assert any(t["canonical_sig"] == "thm_gaming_pc_sq" for t in live_store.list_theorem_runs(limit=10))

    # Re-running against unchanged snapshot skips cleanly
    res2 = ingest_latest_snapshot_if_newer(live_store, live_ckpt)
    assert res2["skipped"] is True
    assert res2["reason"] == "already_ingested"

    # Older source code on peer share must NOT overwrite newer code on target share
    src_root = tmp_path / "gaming_pc_root"
    dst_root = tmp_path / "ser5_share_root"
    (src_root / "src" / "math_whiz").mkdir(parents=True)
    (dst_root / "src" / "math_whiz").mkdir(parents=True)
    src_py = src_root / "src" / "math_whiz" / "web.py"
    dst_py = dst_root / "src" / "math_whiz" / "web.py"
    src_py.write_text("# older code\n", encoding="utf-8")
    dst_py.write_text("# newer peer sync code\n", encoding="utf-8")
    now = time.time()
    os.utime(src_py, (now - 3600, now - 3600))
    os.utime(dst_py, (now, now))

    sync_res = sync_mathwhiz_to_share(
        local_root=src_root,
        share_dir=dst_root,
        sync_code=True,
        sync_db=False,
    )
    assert sync_res["ok"] is True
    assert dst_py.read_text(encoding="utf-8") == "# newer peer sync code\n"


def test_daily_peer_sync_interval_and_hydration(tmp_path: Path) -> None:
    db_path = tmp_path / "daily.db"
    ckpt_dir = tmp_path / "ckpts"
    store = ExperienceStore(db_path)

    app = create_app(
        db_path=db_path,
        checkpoints_dir=ckpt_dir,
        auth_token="daily-tok",
        start_engine=False,
        enable_peer_discovery=False,
    )
    client = TestClient(app)
    res = client.post(
        "/api/peer/config",
        json={"interval_sec": 86400},
        headers={"X-Math-Whiz-Token": "daily-tok"},
    )
    assert res.status_code == 200
    assert res.json()["interval_sec"] == 86400
    assert get_peer_config(store)["interval_sec"] == 86400

    # Persisted last_sync_at prevents restarting nodes from re-syncing early
    last_ts = time.time() - 600.0
    store.set_app_setting("peer_sync_status", {"last_sync_at": last_ts})
    eng = EngineCoordinator(
        db_path=db_path,
        checkpoints_dir=ckpt_dir,
        auto_pilot=False,
        enable_peer_discovery=False,
    )
    eng._hydrate_lesson_state(store)
    assert eng._last_peer_sync_at == pytest.approx(last_ts, abs=1.0)


def test_two_way_makeup_and_piping_reflection_over_http(tmp_path: Path) -> None:
    """Changes on either node reflect two-way over HTTP with syntax, path, and downgrade guards."""
    import base64
    import os
    from math_whiz.makeup_sync import build_makeup_manifest, receive_makeup_file, sync_makeup_with_peer

    repo_a = tmp_path / "node_a"
    repo_b = tmp_path / "node_b"
    base_ts = time.time() - 600.0
    for r, label in ((repo_a, "A"), (repo_b, "B")):
        (r / "src" / "math_whiz").mkdir(parents=True, exist_ok=True)
        (r / "scripts").mkdir(parents=True, exist_ok=True)
        p1 = r / "src" / "math_whiz" / "solver_pipe.py"
        p1.write_text("PIPE_VERSION = 1\n", encoding="utf-8")
        p2 = r / "scripts" / "helper.py"
        p2.write_text("HELPER = 'v1'\n", encoding="utf-8")
        p3 = r / "pyproject.toml"
        p3.write_text('[project]\nname = "math-whiz"\nversion = "0.2.0"\ndependencies = ["sympy"]\n', encoding="utf-8")
        envf = r / ".env"
        envf.write_text(f"MACHINE_SECRET={label}_ONLY\n", encoding="utf-8")
        for pf in (p1, p2, p3):
            os.utime(pf, (base_ts, base_ts))

    store_a = ExperienceStore(tmp_path / "a.db")
    store_b = ExperienceStore(tmp_path / "b.db")
    app_a = create_app(
        db_path=tmp_path / "a.db",
        checkpoints_dir=tmp_path / "a_ckpts",
        auth_token="shared_tok",
        start_engine=False,
        enable_peer_discovery=False,
        project_root=repo_a,
    )
    app_b = create_app(
        db_path=tmp_path / "b.db",
        checkpoints_dir=tmp_path / "b_ckpts",
        auth_token="shared_tok",
        start_engine=False,
        enable_peer_discovery=False,
        project_root=repo_b,
    )
    client_a = TestClient(app_a)
    client_b = TestClient(app_b)

    class _AppTransport:
        def __init__(self, cli: TestClient, tok: str) -> None:
            self.cli = cli
            self.hdrs = {"X-Math-Whiz-Token": tok}

        def get_json(self, path: str) -> dict:
            res = self.cli.get(path, headers=self.hdrs)
            res.raise_for_status()
            return res.json()

        def post_json(self, path: str, body: dict) -> dict:
            res = self.cli.post(path, json=body, headers=self.hdrs)
            res.raise_for_status()
            return res.json()

    # 1. Security & syntax guards: never serve .env, never accept traversal, never accept SyntaxError
    assert client_a.get("/api/peer/makeup/file?path=.env", headers={"X-Math-Whiz-Token": "shared_tok"}).status_code == 400
    assert client_a.get("/api/peer/makeup/file?path=../secret.txt", headers={"X-Math-Whiz-Token": "shared_tok"}).status_code == 400
    bad_syntax = base64.b64encode(b"def broken(:\n  pass\n").decode("ascii")
    syn_res = client_a.post(
        "/api/peer/makeup",
        headers={"X-Math-Whiz-Token": "shared_tok"},
        json={"path": "src/math_whiz/solver_pipe.py", "content_b64": bad_syntax, "force": True},
    )
    assert syn_res.status_code == 422
    assert (repo_a / "src" / "math_whiz" / "solver_pipe.py").read_text(encoding="utf-8") == "PIPE_VERSION = 1\n"

    # 2. Edit existing file + create new pipeline module on Node A -> Node B pulls both cleanly
    newer_ts = base_ts + 120.0
    a_solver = repo_a / "src" / "math_whiz" / "solver_pipe.py"
    a_solver.write_text("PIPE_VERSION = 2\nBOLD_MODE = True\n", encoding="utf-8")
    os.utime(a_solver, (newer_ts, newer_ts))
    a_new = repo_a / "src" / "math_whiz" / "custom_pipe.py"
    a_new.write_text("def pipe_tag():\n    return 'reflected'\n", encoding="utf-8")
    os.utime(a_new, (newer_ts, newer_ts))

    id_b = store_b.get_app_setting("peer_identity") or {"node_id": "node-b", "hostname": "PC-B"}
    res_pull = sync_makeup_with_peer(
        store_b,
        _AppTransport(client_a, "shared_tok"),
        peer_url="http://node-a:8765",
        local_node_id=str(id_b.get("node_id") or "node-b"),
        local_hostname="PC-B",
        project_root=repo_b,
    )
    assert res_pull["ok"] is True
    assert res_pull["in_sync"] is True
    assert set(res_pull["pulled_files"]) == {"src/math_whiz/custom_pipe.py", "src/math_whiz/solver_pipe.py"}
    assert res_pull["restart_needed"] is True
    assert (repo_b / "src" / "math_whiz" / "solver_pipe.py").read_text(encoding="utf-8") == "PIPE_VERSION = 2\nBOLD_MODE = True\n"
    assert (repo_b / "src" / "math_whiz" / "custom_pipe.py").is_file()
    assert (repo_b / ".env").read_text(encoding="utf-8") == "MACHINE_SECRET=B_ONLY\n"

    # 3. Edit helper on Node B (newer mtime) + add new module + edit engine.py -> batch pushes new dep first, defers reload, commits last
    even_newer_ts = newer_ts + 120.0
    (repo_a / "src" / "math_whiz" / "engine.py").write_text("CORE = 1\n", encoding="utf-8")
    os.utime(repo_a / "src" / "math_whiz" / "engine.py", (base_ts, base_ts))
    b_helper = repo_b / "scripts" / "helper.py"
    b_helper.write_text("HELPER = 'v2_from_gaming_pc'\n", encoding="utf-8")
    b_eng = repo_b / "src" / "math_whiz" / "engine.py"
    b_eng.write_text("from math_whiz.zebra_dep import VAL\nCORE = VAL\n", encoding="utf-8")
    b_z = repo_b / "src" / "math_whiz" / "zebra_dep.py"
    b_z.write_text("VAL = 99\n", encoding="utf-8")
    for pf in (b_helper, b_eng, b_z):
        os.utime(pf, (even_newer_ts, even_newer_ts))

    recorded_posts: list[tuple[str, dict]] = []

    class _RecordingTransport(_AppTransport):
        def post_json(self, path: str, body: dict) -> dict:
            recorded_posts.append((path, dict(body)))
            return super().post_json(path, body)

    res_push = sync_makeup_with_peer(
        store_b,
        _RecordingTransport(client_a, "shared_tok"),
        peer_url="http://node-a:8765",
        local_node_id=str(id_b.get("node_id") or "node-b"),
        local_hostname="PC-B",
        project_root=repo_b,
    )
    assert res_push["pushed_files"][0] == "src/math_whiz/zebra_dep.py"
    assert res_push["pushed_files"][-1] == "src/math_whiz/engine.py"
    assert all(b.get("defer_reload") is True for p, b in recorded_posts if p == "/api/peer/makeup")
    assert recorded_posts[-1][0] == "/api/peer/makeup/commit"
    assert res_push["in_sync"] is True
    assert (repo_a / "scripts" / "helper.py").read_text(encoding="utf-8") == "HELPER = 'v2_from_gaming_pc'\n"
    assert (repo_a / "src" / "math_whiz" / "zebra_dep.py").is_file()
    assert (repo_a / ".env").read_text(encoding="utf-8") == "MACHINE_SECRET=A_ONLY\n"
    assert store_a.get_app_setting("peer_makeup_status", {}).get("pending_restart") is True

    # Idempotent when converged
    res_idle = sync_makeup_with_peer(
        store_b,
        _AppTransport(client_a, "shared_tok"),
        peer_url="http://node-a:8765",
        local_node_id=str(id_b.get("node_id") or "node-b"),
        local_hostname="PC-B",
        project_root=repo_b,
    )
    assert res_idle["pulled_files"] == [] and res_idle["pushed_files"] == []

    # 4. Downgrade guard rejects stale timestamp overwrite
    dg = receive_makeup_file(
        rel_path="src/math_whiz/solver_pipe.py",
        raw_bytes=b"PIPE_VERSION = 0\n",
        incoming_mtime=base_ts - 100.0,
        project_root=repo_b,
    )
    assert dg["applied"] is False and dg["reason"] == "local_file_newer"

    # 5. Web status, config persistence, & piping reflection UI HTML checks
    cfg_res = client_b.post(
        "/api/peer/config",
        headers={"X-Math-Whiz-Token": "shared_tok"},
        json={"sync_makeup": True, "makeup_interval_sec": 45, "auto_reload_makeup": False},
    )
    assert cfg_res.status_code == 200
    assert cfg_res.json()["makeup_interval_sec"] == 45
    assert cfg_res.json()["auto_reload_makeup"] is False

    st_b = client_b.get("/api/peer/status").json()
    assert st_b["makeup"]["local_fingerprint"] == build_makeup_manifest(repo_a)["makeup_fingerprint"]
    assert "solver_piping" in st_b["makeup"]["pipeline_snapshot"]
    assert "http://node-a:8765" in st_b["makeup"]["peers"]
    html = client_b.get("/").text
    assert "Reflect Makeup + Piping Now" in html and "peerMakeupBox" in html


def test_engine_reload_signal_defers_during_exclusive_and_fires_on_signal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reload signal defers during exclusive Auto-Sleep training and fires cleanly afterward."""
    import threading

    db_path = tmp_path / "reload.db"
    ckpt_dir = tmp_path / "ckpts"
    store = ExperienceStore(db_path)
    save_peer_config(store, {"auto_reload_makeup": True})

    eng = EngineCoordinator(
        db_path=db_path,
        checkpoints_dir=ckpt_dir,
        auto_pilot=False,
        enable_peer_discovery=False,
    )
    fired = threading.Event()
    eng.set_reload_callback(fired.set)

    # Clear PYTEST_CURRENT_TEST temporarily to verify real signal routing safely on isolated stub
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    eng._exclusive_running = True
    ok_busy = eng.request_reload_if_enabled(store, reason="test_signal_busy")
    assert ok_busy is False
    assert eng._deferred_reload_pending is True
    assert eng.reload_requested is False
    assert not fired.is_set()

    eng._exclusive_running = False
    ok_ready = eng.request_reload_if_enabled(store, reason="deferred makeup reload")
    assert ok_ready is True
    assert eng._deferred_reload_pending is False
    assert eng.reload_requested is True
    assert fired.wait(timeout=2.0) is True





