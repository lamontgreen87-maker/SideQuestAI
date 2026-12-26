"""Tests for Novelty scoring, Trophy Shelf competition submission, and Auto-Pilot Engine."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from math_whiz.engine import EngineCoordinator
from math_whiz.investigator import ScientificInvestigator
from math_whiz.league import submit_discovery_to_competition
from math_whiz.memory import ExperienceStore
from math_whiz.web import create_app


def test_novelty_trophy_shelf_and_submit_to_debate_match(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "novelty.db")
    inv = ScientificInvestigator(store=store)

    pid = store.upsert_problem(
        canonical_sig="Eq(sqrt(VAR_0 + 3) + sqrt(2*VAR_0 - 1), 7)",
        equations=("sqrt(x + 3) + sqrt(2*x - 1) = 7",),
        source="brainstorm:nested_radical",
        sympy_stumper=True,
    )
    rep = inv.investigate(
        "sqrt(x + 3) + sqrt(2*x - 1) = 7",
        record_memory=True,
        problem_id=pid,
    )
    assert rep.verdict.value == "VERIFIED"

    discs = store.list_discoveries(status="READY")
    assert len(discs) == 1
    d = discs[0]
    assert d["novelty_score"] >= 50.0
    assert d["novelty_breakdown"]["stumper_pts"] == 30.0
    assert d["novelty_breakdown"]["origin_pts"] == 10.0

    # Submitting discovery stages a live Debate Match against rival bots
    match = submit_discovery_to_competition(store, d["id"], max_cycles=10)
    assert match["challenge_id"] >= 1
    assert len(match["ruling"]["submissions"]) == 4
    assert match["ruling"]["winner_bot_id"] is not None

    updated = store.get_discovery(d["id"])
    assert updated is not None
    assert updated["status"] == "SUBMITTED"
    assert updated["submitted_challenge_id"] == match["challenge_id"]


def test_engine_coordinator_parallel_config_and_priority_interrupt(tmp_path: Path) -> None:
    db_path = tmp_path / "engine.db"
    ckpt_dir = tmp_path / "ckpts"
    engine = EngineCoordinator(
        db_path=db_path,
        checkpoints_dir=ckpt_dir,
        auto_pilot=True,
        parallel_workers=2,
        finetune_threads=2,
    )
    engine.start()
    try:
        st = engine.get_status()
        assert st["running"] is True
        assert st["auto_pilot"] is True
        assert st["parallel_workers"] == 2

        # Dynamically adjust parallel workers and toggle Auto-Pilot
        cfg = engine.update_config(auto_pilot=False, parallel_workers=3, finetune_threads=4)
        assert cfg["auto_pilot"] is False
        assert cfg["parallel_workers"] == 3
        assert cfg["finetune_threads"] == 4

        # Dispatch priority interrupt and wait for completion
        handle = engine.submit_interrupt("solve", {"equation": "(x + 1/x)**2 - 5*(x + 1/x) + 6 = 0"})
        deadline = time.time() + 20.0
        job = None
        while time.time() < deadline:
            job = engine.get_job(handle["job_id"])
            if job and job["status"] in ("DONE", "ERROR"):
                break
            time.sleep(0.2)
        assert job is not None
        assert job["status"] == "DONE"
        assert job["result"]["verdict"] == "VERIFIED"
        assert len(job["result"]["solutions"]) == 3
    finally:
        engine.stop(timeout=5.0)


def test_web_engine_interrupt_and_discovery_endpoints(tmp_path: Path) -> None:
    db_file = tmp_path / "web_game.db"
    ckpt_dir = tmp_path / "ckpts"
    app = create_app(
        db_path=db_file,
        checkpoints_dir=ckpt_dir,
        auth_token="tok",
        start_engine=True,
        default_autopilot=False,
        default_parallel_workers=2,
    )
    headers = {"Authorization": "Bearer tok"}
    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert st["engine"]["parallel_workers"] == 2
        assert st["engine"]["auto_pilot"] is False
        assert "sleep_cooldown_remaining_sec" in st["engine"]
        assert "auto_sleep_threshold" in st["engine"]
        assert "learning" in st["engine"]
        assert st["engine"]["learning"]["active"] is False

        html = client.get("/").text
        assert "sleepCooldownVal" in html
        assert "sleepTracesVal" in html
        assert "learningProgressWrap" in html
        assert "learn-bar-fill" in html

        cfg = client.post(
            "/api/engine/config",
            headers=headers,
            json={"parallel_workers": 4},
        )
        assert cfg.status_code == 200
        assert cfg.json()["parallel_workers"] == 4

        intr = client.post(
            "/api/engine/interrupt",
            headers=headers,
            json={"kind": "solve", "payload": {"equation": "sqrt(x + 3) + sqrt(2*x - 1) = 7"}},
        )
        assert intr.status_code == 200
        job_id = intr.json()["job_id"]

        deadline = time.time() + 20.0
        job = None
        while time.time() < deadline:
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] in ("DONE", "ERROR"):
                break
            time.sleep(0.2)
        assert job is not None
        assert job["status"] == "DONE"
        discs = client.get("/api/discoveries?status=READY").json()["discoveries"]
        assert len(discs) >= 1
        did = discs[0]["id"]

        sub_res = client.post(f"/api/discoveries/{did}/submit", headers=headers)
        assert sub_res.status_code == 200
        assert sub_res.json()["ruling"]["winner_bot_id"] is not None


def test_adaptive_lesson_cadence_scales_with_stage_and_round_time(tmp_path: Path) -> None:
    """Verify Stage 7/8 lesson threshold/cooldown expand with round time and hydrate persisted timestamps."""
    from tests.test_stage8_curriculum_and_readiness import _seed_stages_1_to_7

    early_db = tmp_path / "early.db"
    early_eng = EngineCoordinator(db_path=early_db, checkpoints_dir=tmp_path / "c1", auto_pilot=False)
    st0 = early_eng.get_status()
    assert st0["stage_level"] < 4
    assert st0["auto_sleep_threshold"] == 120
    assert st0["auto_sleep_cooldown_sec"] == 900.0

    # Stage 7 DB with 2 unpromoted checkpoints & slow ~180s Lean rounds
    s7_db = tmp_path / "stage7.db"
    store7 = ExperienceStore(s7_db)
    _seed_stages_1_to_7(store7, tmp_path)
    for idx in range(2):
        store7.record_checkpoint(
            path=str(tmp_path / f"rej_{idx}.pt"),
            arena_score=14.0,
            solved_count=14,
            total_eval=16,
            promoted=False,
            notes="Gatekeeper hold",
            metrics={
                "r1_pure_nn_solved": 14,
                "r1_pure_nn_traps": 1,
                "r1_pure_nn_total": 16,
                "r2_proved": 6,
                "r2_refuted": 1,
                "r2_total": 7,
                "r3_proved": 6,
                "r3_refuted": 1,
                "r3_total": 7,
                "r3_lean4": 6,
                "neural_blend": 0.95,
                "rotating_r1_pure_acc": 4,
                "rotating_r1_total": 4,
                "tiered_r1_pure_pass_rate": 1.0,
            },
        )
    eng7 = EngineCoordinator(db_path=s7_db, checkpoints_dir=tmp_path / "c2", auto_pilot=False)
    st7 = eng7.get_status()
    assert st7["stage_level"] == 7
    assert st7["auto_sleep_threshold"] >= 240
    assert st7["auto_sleep_cooldown_sec"] >= 2700.0
    assert st7["target_rounds_per_lesson"] == 12
    assert st7["last_sleep_at"] is not None

    # Empirical slow rounds (~180s) scale cooldown cleanly up toward 54m+
    eng7._recent_round_durations.extend([180.0, 190.0, 175.0])
    cad = eng7._compute_lesson_cadence(store7)
    assert cad["avg_round_sec"] >= 175.0
    assert cad["effective_cooldown_sec"] >= 3200.0
    assert cad["sleep_due"] is False

    # External open theorems take #1 priority in Stage 7/8 steering; Stage 8 stays top focus on even cycles
    from math_whiz.stage8_curriculum import import_lean_targets_from_text

    ext_ids = import_lean_targets_from_text(
        store7,
        "import Mathlib.Tactic\n\ntheorem ext_priority_check (a b : ℝ) : 0 ≤ (a - b) ^ 2 := by sorry",
        domain="open_research",
        is_external_open=True,
    )
    assert len(ext_ids) == 1
    mode_open, reason_open, summ_open = eng7._choose_curriculum_mode(store7, cycle_idx=3)
    assert mode_open == "stage8_drill"
    assert summ_open["stage8_queue"]["external_open_queued"] >= 1
    assert "open external" in reason_open.lower()

    # Even with 0 external open targets queued at Stage 7+, Stage 8 stays elevated over normal filler
    store7.update_stage8_target(ext_ids[0], status="PROVED", winning_tactic="nlinarith", proof_code="ok")
    mode_even, _, _ = eng7._choose_curriculum_mode(store7, cycle_idx=2)
    assert mode_even == "stage8_drill"


def test_autosleep_draining_backoff_memory_cleanup_and_sandbox_fast_fail(tmp_path: Path, monkeypatch) -> None:
    """Verify Auto-Sleep never hangs on dead sandbox workers, trims LSPs, drains cleanly, and backs off on errors."""
    import concurrent.futures
    import threading
    from math_whiz import engine as eng_mod
    from math_whiz import lean_kernel
    from math_whiz import sandbox

    # 1. Sandbox _ensure_started must fail fast (<2s) instead of waiting 15s when child dies immediately
    client = sandbox._TimedWorkerClient()

    class _DeadProc:
        def start(self) -> None:
            return None

        def is_alive(self) -> bool:
            return False

        def terminate(self) -> None:
            return None

        def join(self, timeout: float | None = None) -> None:
            return None

    class _DeadCtx:
        def Queue(self):
            import queue as _q

            return _q.Queue()

        def Process(self, target=None, args=(), daemon=False):
            return _DeadProc()

    monkeypatch.setattr(sandbox.mp, "get_context", lambda _kind="spawn": _DeadCtx())
    t0 = time.perf_counter()
    ok, err = client.call("simplify_zero", "x - x", timeout_s=1.0)
    elapsed = time.perf_counter() - t0
    assert ok is False and err == "worker_start_failed"
    assert elapsed < 2.0

    # 2. trim_lean_lsp_pool closes excess idle workers down to `keep=1`
    closed_ids: list[int] = []

    class _FakeLsp:
        def __init__(self, idx: int, locked: bool = False) -> None:
            self.idx = idx
            self._lock = threading.Lock()
            if locked:
                self._lock.acquire()

        def close(self) -> None:
            closed_ids.append(self.idx)

    orig_pools = dict(lean_kernel._LSP_POOLS)
    try:
        lean_kernel._LSP_POOLS["__test_ws__"] = [_FakeLsp(1), _FakeLsp(2), _FakeLsp(3)]
        trimmed = lean_kernel.trim_lean_lsp_pool(keep=1)
        assert trimmed == 2
        assert closed_ids == [2, 3]
        assert len(lean_kernel._LSP_POOLS["__test_ws__"]) == 1
    finally:
        lean_kernel._LSP_POOLS.clear()
        lean_kernel._LSP_POOLS.update(orig_pools)

    # 3. Engine draining progress, pre-sleep resource trim, and auto-sleep error backoff
    db_path = tmp_path / "autosleep_recovery.db"
    store = ExperienceStore(db_path)
    eng = EngineCoordinator(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", auto_pilot=True, parallel_workers=4)

    class _DummyFuture:
        def done(self) -> bool:
            return False

    f_dummy: Any = _DummyFuture()
    eng._active_futures[f_dummy] = {"label": "Stage 8 #99: slow proof", "kind": "autopilot_stage8_item", "started_at": time.time() - 12.0}
    eng._sleep_draining = True
    eng._update_draining_progress_locked(mode="auto", label_prefix="Auto-Sleep queued — draining")
    lp = eng._learning_progress
    assert lp["stage"] == "draining"
    assert lp["percent"] > 2.0
    assert "Stage 8 #99" in str(lp.get("last_note") or "")
    eng._active_futures.clear()
    eng._sleep_draining = False

    trim_calls: list[int] = []
    sb_calls: list[bool] = []
    monkeypatch.setattr(eng_mod, "trim_lean_lsp_pool", lambda keep=1: (trim_calls.append(keep) or 0))
    monkeypatch.setattr(eng_mod, "shutdown_sandbox_worker", lambda: sb_calls.append(True))

    def _boom(*_a, **_kw):
        raise RuntimeError("simulated sleep OOM")

    monkeypatch.setattr(eng_mod, "run_sleep_cycle", _boom)
    eng._last_sleep_at = time.time() - 9999.0
    before_sleep_at = eng._last_sleep_at
    auto_job = {"job_id": "auto-sleep-test", "kind": "finetune", "payload": {"epochs": 2}}
    try:
        eng._run_interrupt_job(auto_job)
        assert False, "Expected RuntimeError"
    except RuntimeError:
        pass
    assert sb_calls == [True]
    assert trim_calls == [1]
    assert eng._last_sleep_at > before_sleep_at
    assert eng._consecutive_rejects == 1

    # 4. Sandbox parent-PID watchdog, Lean LSP memory cap (pool=2, open_docs=1), & watchdog JobObject
    import importlib.util
    import os
    import subprocess
    import sys

    assert sandbox._is_pid_alive(os.getpid()) is True
    assert sandbox._is_pid_alive(99999999) is False
    monkeypatch.delenv("MATH_WHIZ_LEAN_LSP_POOL", raising=False)
    assert lean_kernel._max_lsp_pool_size() == 2
    assert lean_kernel._PersistentLeanLsp(tmp_path, "lean", {})._max_open_docs == 1

    ra_path = Path(__file__).resolve().parents[1] / "scripts" / "run_autonomous.py"
    spec = importlib.util.spec_from_file_location("run_autonomous_mod", str(ra_path))
    assert spec is not None and spec.loader is not None
    ra_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra_mod)

    dummy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    job_h = ra_mod._bind_kill_on_close_job(dummy)
    try:
        if sys.platform == "win32":
            assert job_h is not None
    finally:
        if job_h and sys.platform == "win32":
            import ctypes

            ctypes.windll.kernel32.CloseHandle(job_h)
            dummy.wait(timeout=5.0)
        elif dummy.poll() is None:
            dummy.kill()
            dummy.wait(timeout=5.0)
