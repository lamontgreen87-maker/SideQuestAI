"""Background Auto-Pilot Engine Coordinator with live parallelism and priority interrupts.

Continuously evolves the SER5 bot in the background (hunting, brainstorming, working
through queued equations, and running periodic Sleep fine-tunes) across N adjustable
parallel workers, while allowing instant priority interrupts from the mobile Web UI.
"""

from __future__ import annotations

import collections
import json
import os
import random
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from math_whiz.defi_lab import run_defi_battery_session
from math_whiz.distill import build_distillation_bundle
from math_whiz.evolution import compute_evolution_ladder
from math_whiz.geometry_lab import run_geometry_battery_session
from math_whiz.grad_mathlib import run_grad_session
from math_whiz.llm_export import export_llm_finetune_bundle
from math_whiz.olympiad_battery import run_olympiad_battery_session
from math_whiz.stage7_frontier import run_frontier_session
from math_whiz.stage8_curriculum import (
    _select_rotated_queue_items,
    requeue_real_benchmark_targets,
    requeue_recoverable_deferred_targets,
    run_stage8_queue_batch,
    run_stage8_single_target,
)
from math_whiz.stage8_researcher import generate_stage8_practice_batch
from math_whiz.translator import translate_and_solve
from math_whiz.hunter import EquationHunter, run_brainstorm_session, synthesize_bridge_drills
from math_whiz.investigator import ScientificInvestigator
from math_whiz.league import (
    backfill_discoveries_from_problems,
    ingest_winning_traces_for_sleep,
    run_auto_stumper_duel,
    run_daily_league_round,
    submit_discovery_to_competition,
)
from math_whiz.memory import ExperienceStore
from math_whiz.lean_kernel import trim_lean_lsp_pool
from math_whiz.makeup_sync import mark_makeup_restarted
from math_whiz.peer_sync import (
    PeerDiscoveryService,
    get_node_identity,
    get_peer_config,
    sync_all_configured_peers,
    sync_makeup_all_peers,
)
from math_whiz.physics import run_physics_session
from math_whiz.proof_cluster import (
    get_proof_cluster_status,
    is_cluster_proof_mode_enabled,
    run_cooperative_4worker_proof,
)
from math_whiz.rival_profile import order_stage8_for_rival
from math_whiz.rung3 import run_rung3_session
from math_whiz.sandbox import create_initial_state, equations_from_strs, shutdown_sandbox_worker
from math_whiz.state import Verdict
from math_whiz.theorems import run_theorem_session
from math_whiz.tokenizer import canonical_signature_text
from math_whiz.trainer import load_active_brain, run_sleep_cycle

MAX_PARALLEL_WORKERS = 8
MAX_TRAINING_THREADS = 12


def _env_flag(name: str, default: bool = False) -> bool:
    raw = str(os.environ.get(name, "") or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def load_saved_engine_config(db_path: str | Path) -> dict[str, Any]:
    """Load persisted worker/thread preferences stored next to `db_path`, if any."""
    cfg_path = Path(db_path).parent / "engine_config.json"
    if not cfg_path.is_file():
        return {}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@dataclass
class EngineConfig:
    auto_pilot: bool = True
    parallel_workers: int = 2
    finetune_threads: int = 4
    auto_sleep_threshold: int = 120
    auto_sleep_cooldown_sec: float = 900.0


class EngineCoordinator:
    """Thread-safe orchestrator managing parallel workers, Auto-Pilot, and phone interrupts."""

    def __init__(
        self,
        *,
        db_path: str | Path = "data/math_whiz.db",
        checkpoints_dir: str | Path = "checkpoints",
        auto_pilot: bool = True,
        parallel_workers: int = 2,
        finetune_threads: int = 4,
        http_port: int = 8765,
        enable_peer_discovery: bool | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.checkpoints_dir = Path(checkpoints_dir)
        self.http_port = int(http_port)
        self._enable_peer_discovery = (
            _env_flag("MATH_WHIZ_PEER_DISCOVERY", True)
            if enable_peer_discovery is None
            else bool(enable_peer_discovery)
        )
        self._peer_discovery: PeerDiscoveryService | None = None
        self._last_peer_sync_at: float = 0.0
        self._last_makeup_sync_at: float = 0.0
        self._last_seen_snapshot_sig: str = ""
        self._reload_callback: Any = None
        self.reload_requested: bool = False
        self._deferred_reload_pending: bool = False
        self.config = EngineConfig(
            auto_pilot=auto_pilot,
            parallel_workers=max(1, min(MAX_PARALLEL_WORKERS, parallel_workers)),
            finetune_threads=max(1, min(MAX_TRAINING_THREADS, finetune_threads)),
        )

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._executor: ThreadPoolExecutor | None = None

        self._interrupt_queue: collections.deque[dict[str, Any]] = collections.deque()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._job_order: collections.deque[str] = collections.deque()
        self._active_futures: dict[Future[Any], dict[str, Any]] = {}
        self._in_flight_problem_ids: set[int] = set()
        self._in_flight_stage8_ids: set[int] = set()
        self._frontier_retest_queue: collections.deque[int] = collections.deque(maxlen=6)
        self._recent_events: collections.deque[dict[str, Any]] = collections.deque(maxlen=30)
        self._exclusive_running = False
        self._sleep_draining = False
        self._sleep_drain_started_at: float | None = None
        self._idle_cycle = 0
        self._stage8_empty_streak = 0
        self._session_completed = 0
        self._started_at: float | None = None
        self._last_sleep_at: float = 0.0
        self._rookie_mode: bool = _env_flag("MATH_WHIZ_ROOKIE_MODE", False)
        self._auto_pvp_stage: bool = _env_flag("MATH_WHIZ_AUTO_PVP_STAGE", not self._rookie_mode)
        self._pvp_stage_interval_sec: float = max(
            120.0,
            float(os.environ.get("MATH_WHIZ_PVP_STAGE_INTERVAL_SEC", "900") or 900.0),
        )
        self._last_pvp_stage_at: float = 0.0
        self._pvp_opponent_url: str = str(os.environ.get("MATH_WHIZ_PVP_OPPONENT_URL", "") or "").strip()
        self._pvp_bot_id: str = str(os.environ.get("MATH_WHIZ_PVP_BOT_ID", "rookie-1c") or "rookie-1c").strip()
        self._pvp_bot_name: str = str(
            os.environ.get("MATH_WHIZ_PVP_BOT_NAME", "Rookie Math Whiz (1-CPU From Scratch)")
            or "Rookie Math Whiz (1-CPU From Scratch)"
        ).strip()
        self._pvp_poll_sec: float = max(
            60.0,
            float(os.environ.get("MATH_WHIZ_PVP_POLL_SEC", "240") or 240.0),
        )
        self._last_pvp_duel_at: float = 0.0
        self._recent_round_durations: collections.deque[float] = collections.deque(maxlen=20)
        self._rounds_since_lesson: int = 0
        self._consecutive_rejects: int = 0
        self._lesson_cadence: dict[str, Any] = {}
        self._cached_stage_level: int | None = None
        self._stage_level_cached_at: float = 0.0
        self._last_autopilot_scan_at: float = 0.0
        self._autopilot_scan_cooldown_sec: float = 3.0
        self._mode_last_cycle: dict[str, int] = {}
        self._curriculum_focus: dict[str, Any] = {
            "mode": "brainstorm",
            "reason": "Initializing balanced multi-rung curriculum",
            "updated_at": None,
            "between_lesson": {},
        }
        self._learning_progress: dict[str, Any] = {
            "active": False,
            "mode": None,
            "stage": "idle",
            "label": "Idle",
            "percent": 0.0,
            "epoch": 0,
            "total_epochs": 0,
            "loss": None,
            "eval_done": 0,
            "eval_total": 0,
            "started_at": None,
            "updated_at": None,
            "last_note": None,
        }

    def _hydrate_lesson_state(self, store: ExperienceStore) -> None:
        """Load persisted lesson timestamp & Gatekeeper streak so restarts respect Stage 7/8 cadence."""
        try:
            stats = store.get_stats()
            hist = store.list_checkpoint_history(limit=6)
            last_ts = stats.get("last_lesson_at")
            now = time.time()
            with self._lock:
                if last_ts is not None and float(last_ts) <= now:
                    self._last_sleep_at = float(last_ts)
                elif self._last_sleep_at == 0.0:
                    self._last_sleep_at = self._started_at or now
                rej = 0
                for ck in reversed(hist):
                    if ck.get("promoted"):
                        break
                    rej += 1
                self._consecutive_rejects = min(3, rej)
                last_peer = float((store.get_app_setting("peer_sync_status", {}) or {}).get("last_sync_at") or 0.0)
                if last_peer > 0.0 and last_peer <= now:
                    self._last_peer_sync_at = last_peer
                elif self._last_peer_sync_at == 0.0:
                    if int(get_peer_config(store).get("interval_sec") or 0) >= 3600:
                        self._last_peer_sync_at = self._started_at or now
            self._lesson_cadence = self._compute_lesson_cadence(store, stats=stats, force_refresh=True)
        except Exception:
            pass

    def _compute_lesson_cadence(
        self,
        store: ExperienceStore,
        stats: dict[str, Any] | None = None,
        *,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Scale Sleep lesson cooldown & trace threshold to current Evolution stage and round speed."""
        now_m = time.monotonic()
        with self._lock:
            cached_stage = self._cached_stage_level
            stage_age = now_m - self._stage_level_cached_at

        stats_obj = stats if stats is not None else store.get_stats()
        if not force_refresh and cached_stage is not None and stage_age < 60.0:
            stage = int(cached_stage)
        else:
            evo = compute_evolution_ladder(store, stats=stats_obj)
            stage = int(evo.get("highest_verified_stage", 0) or 0)
            with self._lock:
                self._cached_stage_level = stage
                self._stage_level_cached_at = time.monotonic()

        with self._lock:
            durs = list(self._recent_round_durations)
            rounds_done = int(self._rounds_since_lesson)
            rej_streak = int(self._consecutive_rejects)

        prior_sec = 90.0 if stage >= 7 else (35.0 if stage >= 4 else 6.0)
        if durs:
            emp_sec = sum(durs) / len(durs)
            w = min(len(durs), 3) / 3.0
            avg_round_sec = round(max(1.0, min(600.0, w * emp_sec + (1.0 - w) * prior_sec)), 1)
        else:
            avg_round_sec = prior_sec

        if stage >= 7:
            target_rounds = 12
            eff_threshold = max(int(self.config.auto_sleep_threshold), 240)
            base_cd = max(2700.0, min(5400.0, avg_round_sec * 18.0))
            min_rounds = 3
        elif stage >= 4:
            target_rounds = 10
            eff_threshold = max(int(self.config.auto_sleep_threshold), 180)
            base_cd = max(1800.0, min(3600.0, avg_round_sec * 15.0))
            min_rounds = 2
        else:
            target_rounds = 6
            eff_threshold = int(self.config.auto_sleep_threshold)
            base_cd = max(float(self.config.auto_sleep_cooldown_sec), avg_round_sec * 12.0)
            min_rounds = 0

        backoff_sec = min(1800.0, float(rej_streak) * 600.0) if stage >= 4 else 0.0
        eff_cooldown = round(min(5400.0, base_cd + backoff_sec), 1)

        # When Stage >= 7 and the small R1-R3 PyTorch brain is already saturated (pure-NN matches
        # blend at >=90% neural blend), avoid draining all Lean workers every ~45m for zero R1 gain.
        active_ckpt = stats_obj.get("active_checkpoint") or {}
        ck_metrics = active_ckpt.get("metrics") or {}
        r1_blend_ck = int(ck_metrics.get("r1_blend_solved", 0) or 0)
        r1_pure_ck = int(ck_metrics.get("r1_pure_nn_solved", 0) or 0)
        blend_ck = float(ck_metrics.get("neural_blend", 0.0) or 0.0)
        brain_saturated = bool(
            stage >= 7
            and r1_blend_ck > 0
            and r1_pure_ck >= r1_blend_ck
            and blend_ck >= 0.90
        )
        if brain_saturated:
            sat_cd = max(
                5400.0,
                float(os.environ.get("MATH_WHIZ_SATURATED_SLEEP_COOLDOWN_SEC", "21600") or 21600.0),
            )
            eff_cooldown = round(max(eff_cooldown, sat_cd), 1)
            eff_threshold = max(eff_threshold, 1500)

        unlearned = int(stats_obj.get("unlearned_traces", 0) or 0)
        pos_traces = int(stats_obj.get("positive_traces", 0) or 0)
        if unlearned >= eff_threshold * 2 and min_rounds > 1:
            min_rounds = 1

        now = time.time()
        with self._lock:
            last_at = self._last_sleep_at or self._started_at or now
        elapsed_since = max(0.0, now - last_at)
        rounds_ok = rounds_done >= min_rounds or avg_round_sec < 25.0
        sleep_due = bool(
            pos_traces >= 2
            and unlearned >= eff_threshold
            and elapsed_since >= eff_cooldown
            and rounds_ok
        )

        cd_mins = int(round(eff_cooldown / 60.0))
        bk_txt = f" (+{int(backoff_sec // 60)}m backoff)" if backoff_sec > 0 else ""
        sat_txt = " • R1-saturated" if brain_saturated else ""
        reason = f"Stage {stage}/8 (~{int(round(avg_round_sec))}s/rd • {rounds_done}/{target_rounds} rds • {cd_mins}m{bk_txt}{sat_txt} • ≥{eff_threshold} traces)"
        cadence = {
            "stage_level": stage,
            "avg_round_sec": avg_round_sec,
            "rounds_since_lesson": rounds_done,
            "target_rounds_per_lesson": target_rounds,
            "min_rounds_before_sleep": min_rounds,
            "effective_threshold": eff_threshold,
            "effective_cooldown_sec": eff_cooldown,
            "consecutive_rejects": rej_streak,
            "sleep_due": sleep_due,
            "reason": reason,
        }
        with self._lock:
            self._lesson_cadence = dict(cadence)
        return cadence

    def start(self) -> None:
        """Start the background coordinator thread and worker pool."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._executor = ThreadPoolExecutor(
                max_workers=MAX_PARALLEL_WORKERS,
                thread_name_prefix="math-whiz-worker",
            )
            self._started_at = time.time()
        init_store = ExperienceStore(self.db_path)
        self._hydrate_lesson_state(init_store)
        try:
            mark_makeup_restarted(init_store)
        except Exception:
            pass
        if self._enable_peer_discovery:
            try:
                ident = get_node_identity(init_store)
                if self._peer_discovery is None:
                    self._peer_discovery = PeerDiscoveryService(
                        node_id=str(ident["node_id"]),
                        hostname=str(ident["hostname"]),
                        http_port=self.http_port,
                    )
                self._peer_discovery.start()
            except Exception as exc:
                self._log_event("error", f"Peer discovery startup warning: {exc}")
        with self._lock:
            if self._last_sleep_at == 0.0:
                self._last_sleep_at = self._started_at
            self._log_event(
                "engine",
                f"Engine started (auto_pilot={'ON' if self.config.auto_pilot else 'PAUSED'}, "
                f"workers={self.config.parallel_workers})",
            )
            self._thread = threading.Thread(
                target=self._run_loop,
                name="math-whiz-coordinator",
                daemon=True,
            )
            self._thread.start()

    def set_reload_callback(self, cb: Any) -> None:
        """Register callback used by `cmd_web` watchdog to gracefully restart after code sync."""
        with self._lock:
            self._reload_callback = cb

    def request_reload_if_enabled(self, store: ExperienceStore | None = None, *, reason: str = "makeup_sync") -> bool:
        """Trigger graceful server reload (`exit 42` under watchdog or detached respawn standalone)."""
        if "PYTEST_CURRENT_TEST" in os.environ:
            return False
        st = store if store is not None else ExperienceStore(self.db_path)
        if not bool(get_peer_config(st).get("auto_reload_makeup", True)):
            return False
        with self._lock:
            if self._reload_callback is None:
                return False
            if self.reload_requested:
                return True
            if self._exclusive_running:
                if not self._deferred_reload_pending:
                    self._deferred_reload_pending = True
                    self._log_event(
                        "autopilot",
                        f"Deferring MathBot reload until exclusive training job finishes ({reason})...",
                    )
                return False
            self._deferred_reload_pending = False
            self.reload_requested = True
            cb = self._reload_callback
        self._log_event("autopilot", f"Reloading MathBot server to reflect updated code/piping ({reason})...")
        # Delay slightly (0.35s) so HTTP `/api/peer/makeup/commit` 200 OK flushes cleanly first.
        def _fire() -> None:
            try:
                cb()
            except Exception:
                pass
        t = threading.Timer(0.35, _fire)
        t.daemon = True
        t.start()
        return True

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the coordinator to stop and wait briefly for active workers."""
        self._stop_event.set()
        self._wake_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        if self._peer_discovery is not None:
            try:
                self._peer_discovery.stop()
            except Exception:
                pass
        self._thread = None

    def _log_event(self, kind: str, message: str) -> None:
        with self._lock:
            self._recent_events.appendleft(
                {
                    "ts": time.time(),
                    "kind": kind,
                    "message": message,
                }
            )

    def update_config(
        self,
        *,
        auto_pilot: bool | None = None,
        parallel_workers: int | None = None,
        finetune_threads: int | None = None,
    ) -> dict[str, Any]:
        """Dynamically toggle Auto-Pilot or adjust parallel worker/training thread counts."""
        with self._lock:
            if auto_pilot is not None:
                self.config.auto_pilot = bool(auto_pilot)
                if not self.config.auto_pilot:
                    self._sleep_draining = False
                    self._sleep_drain_started_at = None
                    if self._learning_progress.get("stage") == "draining" and self._learning_progress.get("mode") == "auto":
                        self._learning_progress["active"] = False
                        self._learning_progress["stage"] = "idle"
                self._log_event("config", f"Auto-Pilot set to {'ON' if self.config.auto_pilot else 'PAUSED'}")
            if parallel_workers is not None:
                self.config.parallel_workers = max(1, min(MAX_PARALLEL_WORKERS, int(parallel_workers)))
                self._log_event("config", f"Parallel workers set to {self.config.parallel_workers}")
            if finetune_threads is not None:
                self.config.finetune_threads = max(1, min(MAX_TRAINING_THREADS, int(finetune_threads)))
                self._log_event("config", f"Fine-tune CPU threads set to {self.config.finetune_threads}")
            snap = {
                "auto_pilot": self.config.auto_pilot,
                "parallel_workers": self.config.parallel_workers,
                "finetune_threads": self.config.finetune_threads,
            }
        try:
            cfg_path = self.db_path.parent / "engine_config.json"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(json.dumps(snap, indent=2), encoding="utf-8")
        except Exception:
            pass
        self._last_autopilot_scan_at = 0.0
        self._wake_event.set()
        return self.get_status()

    def submit_interrupt(self, kind: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Enqueue a high-priority interrupt task and return its job handle immediately."""
        job_id = uuid.uuid4().hex[:10]
        job = {
            "job_id": job_id,
            "kind": kind,
            "payload": dict(payload or {}),
            "status": "QUEUED",
            "created_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job
            self._job_order.append(job_id)
            while len(self._job_order) > 120:
                old_id = self._job_order.popleft()
                if old_id in self._jobs and self._jobs[old_id]["status"] in ("DONE", "ERROR"):
                    del self._jobs[old_id]
            self._interrupt_queue.append(job)
        self._log_event("interrupt", f"Queued interrupt: {kind}")
        self._wake_event.set()
        return {
            "job_id": job_id,
            "kind": kind,
            "status": "QUEUED",
        }

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Return status and result of a submitted interrupt job."""
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def _set_learning_progress(self, **updates: Any) -> None:
        with self._lock:
            self._learning_progress.update(updates)
            self._learning_progress["updated_at"] = time.time()

    def _update_draining_progress_locked(self, *, mode: str, label_prefix: str) -> None:
        now_d = time.time()
        if self._sleep_drain_started_at is None:
            self._sleep_drain_started_at = now_d
        n_act = len(self._active_futures)
        oldest = min(self._active_futures.values(), key=lambda m: float(m.get("started_at") or now_d))
        oldest_age = int(max(0.0, now_d - float(oldest.get("started_at") or now_d)))
        pct = round(min(4.8, 2.0 + 2.8 * max(0.0, 1.0 - n_act / max(1, self.config.parallel_workers))), 1)
        self._learning_progress.update(
            {
                "active": True,
                "mode": mode,
                "stage": "draining",
                "label": f"{label_prefix} {n_act}/{self.config.parallel_workers} worker(s)...",
                "percent": pct,
                "started_at": self._sleep_drain_started_at,
                "updated_at": now_d,
                "last_note": f"Waiting on: {str(oldest.get('label') or 'worker')[:48]} ({oldest_age}s)",
            }
        )

    def get_status(self) -> dict[str, Any]:
        """Return live worker activity, thread settings, cooldowns, learning progress, and recent feed."""
        with self._lock:
            needs_hydrate = self._last_sleep_at == 0.0
            cadence = dict(self._lesson_cadence)
        if needs_hydrate:
            self._hydrate_lesson_state(ExperienceStore(self.db_path))
            with self._lock:
                cadence = dict(self._lesson_cadence)
        elif not cadence:
            cadence = self._compute_lesson_cadence(ExperienceStore(self.db_path))
        with self._lock:
            now = time.time()
            active_list = [
                {
                    "label": meta["label"],
                    "kind": meta["kind"],
                    "started_at": meta["started_at"],
                }
                for meta in self._active_futures.values()
            ]
            eff_cooldown = float(cadence.get("effective_cooldown_sec", self.config.auto_sleep_cooldown_sec))
            eff_threshold = int(cadence.get("effective_threshold", self.config.auto_sleep_threshold))
            sleep_remaining = (
                max(0.0, eff_cooldown - (now - self._last_sleep_at))
                if self._last_sleep_at > 0
                else 0.0
            )
            return {
                "running": self._thread is not None and self._thread.is_alive(),
                "auto_pilot": self.config.auto_pilot,
                "parallel_workers": self.config.parallel_workers,
                "max_parallel_workers": MAX_PARALLEL_WORKERS,
                "finetune_threads": self.config.finetune_threads,
                "exclusive_running": self._exclusive_running,
                "active_workers": active_list,
                "active_worker_count": len(active_list),
                "queued_interrupts": len(self._interrupt_queue),
                "session_completed": self._session_completed,
                "recent_events": list(self._recent_events),
                "uptime_sec": (now - self._started_at) if self._started_at else 0.0,
                "started_at": self._started_at,
                "auto_sleep_threshold": eff_threshold,
                "auto_sleep_cooldown_sec": eff_cooldown,
                "last_sleep_at": self._last_sleep_at if self._last_sleep_at > 0 else None,
                "sleep_cooldown_remaining_sec": round(sleep_remaining, 1),
                "sleep_ready_at": (
                    (self._last_sleep_at + eff_cooldown)
                    if self._last_sleep_at > 0
                    else None
                ),
                "stage_level": int(cadence.get("stage_level", 0)),
                "avg_round_sec": float(cadence.get("avg_round_sec", 0.0)),
                "rounds_since_lesson": int(self._rounds_since_lesson),
                "target_rounds_per_lesson": int(cadence.get("target_rounds_per_lesson", 6)),
                "consecutive_rejects": int(self._consecutive_rejects),
                "lesson_cadence_reason": str(cadence.get("reason", "")),
                "curriculum_focus": dict(self._curriculum_focus),
                "frontier_retest_queued": len(self._frontier_retest_queue),
                "peer_discovery_running": bool(self._peer_discovery and self._peer_discovery.running),
                "learning": dict(self._learning_progress),
            }

    def get_curriculum_focus(self) -> dict[str, Any]:
        """Return the latest between-lesson Auto-Pilot curriculum steering state."""
        with self._lock:
            return dict(self._curriculum_focus)

    def _choose_curriculum_mode(
        self,
        store: ExperienceStore,
        cycle_idx: int,
        *,
        stats: dict[str, Any] | None = None,
    ) -> tuple[str, str, dict[str, Any]]:
        """Steer between-lesson Auto-Pilot across tiers, weak rungs, Pure-NN contrast, and failure refinement."""
        summary = store.get_between_lesson_summary()
        tiers = store.get_curriculum_tiers()
        ref_stats = store.get_refinement_stats()
        ckpt = store.get_active_checkpoint()
        metrics = (ckpt or {}).get("metrics") or {}

        r1_blend = int(metrics.get("r1_blend_solved", 0) or 0)
        r1_pure = int(metrics.get("r1_pure_nn_solved", 0) or 0)
        r2_total_eval = int(metrics.get("r2_total", 0) or 0)
        r2_done_eval = int(metrics.get("r2_proved", 0) or 0) + int(metrics.get("r2_refuted", 0) or 0)
        r3_total_eval = int(metrics.get("r3_total", 0) or 0)
        r3_done_eval = int(metrics.get("r3_proved", 0) or 0) + int(metrics.get("r3_refuted", 0) or 0)
        r3_lean_ft = float(metrics.get("r3_lean_first_try_rate", 1.0) or 1.0)

        r1_yield = int(summary["r1_verified"]) + int(summary["r1_traps"])
        r2_yield = int(summary["r2_proved"]) + int(summary["r2_refuted"])
        r3_yield = int(summary["r3_proved"]) + int(summary["r3_refuted"])
        grad_yield = int(summary.get("grad_proved", 0)) + int(summary.get("grad_refuted", 0))

        r2_weak = r2_total_eval > 0 and r2_done_eval < r2_total_eval
        r3_weak = (r3_total_eval > 0 and r3_done_eval < r3_total_eval) or r3_lean_ft < 0.7
        nn_lagging = r1_blend > 0 and r1_pure < r1_blend

        target_r1 = 5 if nn_lagging else 3
        target_r2 = 5 if r2_weak else 3
        target_r3 = 5 if r3_weak else 3
        stats_now = stats if stats is not None else store.get_stats()
        mathlib_cnt = int(stats_now.get("mathlib_proved", 0) or 0)
        mathlib_ok = bool(mathlib_cnt < 25)
        target_grad = 4 if mathlib_ok else 2
        frontier_lean = int(stats_now.get("frontier_lean4", 0) or 0)
        frontier_doms = int(stats_now.get("frontier_domains", 0) or 0)
        frontier_yield = int(summary.get("frontier_new", 0) or 0)
        frontier_lagging = frontier_lean < 10 or frontier_doms < 5
        target_frontier = 4 if frontier_lagging else 2
        qstats = store.get_stage8_queue_stats()
        stage8_total = int(qstats.get("total", 0) or 0)
        stage8_queued = int(qstats.get("queued", 0) or 0)
        stage8_open = int(qstats.get("external_open_queued", 0) or 0)

        need_brainstorm = max(0.0, float(target_r1 - r1_yield))
        if summary["traces_pos"] < 12 or summary["contrast_alt_traces"] < 20:
            need_brainstorm += 2.0
        if nn_lagging:
            need_brainstorm += 1.5

        need_hunt = max(0.0, float(target_r1 - r1_yield)) * 0.85
        if summary["trap_traces"] < 4:
            need_hunt += 2.0

        need_theorems = max(0.0, float(target_r2 - r2_yield)) + (1.5 if r2_weak else 0.0)
        need_rung3 = max(0.0, float(target_r3 - r3_yield)) + (1.5 if r3_weak else 0.0)
        grad_taper = max(0.35, 1.5 - mathlib_cnt / 40.0)
        grad_tier = int((tiers.get("stage3_grad") or {}).get("tier", 1) or 1)
        if grad_tier < 5:
            grad_taper += 0.45
        need_grad = max(0.0, float(target_grad - grad_yield)) + (1.0 if mathlib_ok else grad_taper)
        frontier_taper = max(0.25, 1.2 - frontier_lean / 30.0)
        need_frontier = (
            max(0.0, float(target_frontier - frontier_yield))
            + (1.2 if (not mathlib_ok and frontier_lagging) else frontier_taper)
        )
        need_refine = (5.5 + min(2.5, float(ref_stats["queued"]) * 0.5)) if ref_stats["queued"] > 0 else 0.0
        stage8_ready_focus = bool(
            not mathlib_ok
            and not frontier_lagging
            and min(int(tiers["r1"]["tier"]), int(tiers["r2"]["tier"]), int(tiers["r3"]["tier"])) >= 4
        )
        need_geometry_lab = 0.0
        need_olympiad_battery = 0.0
        need_defi_lab = 0.0
        need_physics = 0.0
        need_bounty_watch = 0.0
        need_stumper_duel = 0.0
        stumper_auto_raw = store.get_app_setting("stumper_duels_auto", True)
        stumper_auto_on = bool(
            stumper_auto_raw.get("enabled") if isinstance(stumper_auto_raw, dict) else stumper_auto_raw
        )
        last_duel_cycle = int(self._mode_last_cycle.get("stumper_duel", -10))
        stumper_duel_due = bool(
            stumper_auto_on
            and cycle_idx > 0
            and (cycle_idx % 12 == 10)
            and (cycle_idx - last_duel_cycle) >= 10
        )
        bounty_focus_raw = store.get_app_setting("bounty_focus", False)
        bounty_focus_on = bool(
            bounty_focus_raw.get("enabled") if isinstance(bounty_focus_raw, dict) else bounty_focus_raw
        )
        if stage8_open > 0:
            need_stage8_drill = 14.0 + min(4.0, float(stage8_open) * 0.5)
            # Rotate Geometry (cycle%8==4), Olympiad (cycle%8==5), DeFi (cycle%8==6), & Grad/Physics (cycle%8==7)
            if cycle_idx % 8 == 4:
                need_geometry_lab = 19.2
            elif cycle_idx % 8 == 5:
                need_olympiad_battery = 19.2
            elif cycle_idx % 8 == 6:
                need_defi_lab = 19.2
            elif cycle_idx % 8 == 7:
                if grad_tier < 5:
                    need_grad = 19.2
                else:
                    need_physics = 19.2
        elif stage8_queued > 0 and stage8_ready_focus:
            need_stage8_drill = 12.0 + min(3.0, float(stage8_queued) * 0.25)
            if cycle_idx % 8 == 4:
                need_geometry_lab = 16.5
            elif cycle_idx % 8 == 5:
                need_olympiad_battery = 16.5
            elif cycle_idx % 8 == 6:
                need_defi_lab = 16.5
            elif cycle_idx % 8 == 7:
                if grad_tier < 5:
                    need_grad = 16.5
                else:
                    need_physics = 16.5
        elif stage8_ready_focus:
            # Stay focused on Stage 8/9 research with steady multi-track smoothing (Geometry/Olympiad/DeFi/Physics/Grad)
            if self._stage8_empty_streak > 0 and stage8_queued == 0 and (cycle_idx % 24 != 0):
                need_stage8_drill = 0.0
            else:
                need_stage8_drill = 8.0
            if cycle_idx % 8 == 4:
                need_geometry_lab = 10.0
            elif cycle_idx % 8 == 5:
                need_olympiad_battery = 10.0
            elif cycle_idx % 8 == 6:
                need_defi_lab = 10.0
            elif cycle_idx % 8 == 7 and grad_tier < 5:
                need_grad = max(need_grad, 9.5)
            elif cycle_idx % 8 == 7 and grad_tier >= 5:
                need_physics = 10.5
        elif not frontier_lagging and stage8_queued > 0:
            need_stage8_drill = 2.8 if (cycle_idx % 4 == 0) else 0.6
        elif not frontier_lagging and stage8_queued == 0 and (cycle_idx % 4 == 0):
            if self._stage8_empty_streak > 0 and (cycle_idx % 24 != 0):
                need_stage8_drill = 0.0
            else:
                need_stage8_drill = 2.6
            if cycle_idx % 8 == 7:
                need_physics = max(need_physics, 3.2)
        else:
            need_stage8_drill = 0.0
            if not frontier_lagging and (cycle_idx % 8 == 7):
                need_physics = max(need_physics, 3.2)

        if bounty_focus_on:
            # Smooth 8-cycle curriculum mix: keeps cycle 0->bounty_watch and cycle 1->defi_lab
            # while allocating Stage 8 adaptive drills & rotating math/grad mastery every 8th turn.
            slot = cycle_idx % 8
            if slot in (0, 2, 4, 6):
                need_bounty_watch = 24.0
            elif slot in (1, 5):
                need_defi_lab = max(need_defi_lab, 21.0)
            elif slot == 3:
                need_stage8_drill = max(need_stage8_drill, 22.0)
            else:
                rot_idx = (cycle_idx // 8) % 4
                if rot_idx == 0:
                    need_geometry_lab = max(need_geometry_lab, 22.5)
                elif rot_idx == 1:
                    need_olympiad_battery = max(need_olympiad_battery, 22.5)
                elif rot_idx == 2:
                    need_grad = max(need_grad, 22.5)
                elif ref_stats["queued"] > 0:
                    need_refine = max(need_refine, 22.5)
                else:
                    need_stage8_drill = max(need_stage8_drill, 22.5)

        if self._rookie_mode:
            need_bounty_watch = 0.0

        if stumper_duel_due:
            need_stumper_duel = 24.5

        modes = (
            "brainstorm",
            "hunt",
            "theorems",
            "rung3",
            "grad",
            "frontier",
            "refine",
            "stage8_drill",
            "geometry_lab",
            "olympiad_battery",
            "defi_lab",
            "physics",
            "bounty_watch",
            "stumper_duel",
        )
        needs = {
            "brainstorm": need_brainstorm,
            "hunt": need_hunt,
            "theorems": need_theorems,
            "rung3": need_rung3,
            "grad": need_grad,
            "frontier": need_frontier,
            "refine": need_refine,
            "stage8_drill": need_stage8_drill,
            "geometry_lab": need_geometry_lab,
            "olympiad_battery": need_olympiad_battery,
            "defi_lab": need_defi_lab,
            "physics": need_physics,
            "bounty_watch": need_bounty_watch,
            "stumper_duel": need_stumper_duel,
        }
        if not bounty_focus_on and stage8_open == 0:
            for m_name, base_val in list(needs.items()):
                if base_val > 0.0 and m_name != "stage8_drill":
                    age = max(0, int(cycle_idx) - int(self._mode_last_cycle.get(m_name, cycle_idx)))
                    needs[m_name] = base_val + min(1.5, age * 0.18)
        best_mode = max(
            modes,
            key=lambda m: (round(needs[m], 3), -((modes.index(m) - (cycle_idx % len(modes))) % len(modes))),
        )
        tier_tag = f"T{tiers['r1']['tier']}/T{tiers['r2']['tier']}/T{tiers['r3']['tier']}"
        if needs[best_mode] <= 0.0:
            best_mode = modes[cycle_idx % 6]
            reason = (
                f"Balanced {tier_tag} ({best_mode}): R1={r1_yield}, R2={r2_yield}, "
                f"R3={r3_yield}, Grad={grad_yield}, Frontier={frontier_yield}, +traces={summary['traces_pos']}"
            )
        else:
            reasons: list[str] = []
            if best_mode == "refine":
                reasons.append(f"{ref_stats['queued']} missed frontier problem(s) need bridge drills")
            if best_mode == "stage8_drill":
                reasons.append(f"Stage 8 Queue ({stage8_queued} queued, {stage8_open} open external)")
            if best_mode == "geometry_lab":
                reasons.append(f"Geometry 5-Pillar Lab (Coord R1 + Traps + Lean4 + Translation + Bridges)")
            if best_mode == "olympiad_battery":
                reasons.append("Olympiad Battery (NT/Pell, Combinatorics, Analysis, SFT/DPO Sync)")
            if best_mode == "defi_lab":
                reasons.append("DeFi Z3 Bounty & Formal Invariant Lab (Exploits + Patches + Lean4 + Distill)")
            if best_mode == "physics":
                reasons.append("Physics Lab (Kinematics, Relativity, Circuits, Oscillators, Orbital)")
            if best_mode == "bounty_watch":
                reasons.append("Bounty Focus: Deep Slither + Forge PoC Audit of Watched Repos")
            if best_mode == "stumper_duel":
                reasons.append("Auto-Stumper Duel: forge fresh traps & battle rival bots + LLM")
            if best_mode in ("brainstorm", "hunt") and nn_lagging:
                reasons.append(f"Pure-NN {r1_pure}/{metrics.get('r1_blend_total', 16)} trails blend {r1_blend}")
            if best_mode == "hunt" and summary["trap_traces"] < 4:
                reasons.append(f"low trap contrast ({summary['trap_traces']})")
            if best_mode == "theorems" and (r2_weak or r2_yield < target_r2):
                reasons.append(f"Rung 2 T{tiers['r2']['tier']} yield {r2_yield}/{target_r2}")
            if best_mode == "rung3" and (r3_weak or r3_yield < target_r3):
                reasons.append(f"Rung 3 T{tiers['r3']['tier']} (Lean 1st-try {int(r3_lean_ft * 100)}%)")
            if best_mode == "grad":
                reasons.append(f"Stage 3/4 Grad+Mathlib yield {grad_yield}/{target_grad}")
            if best_mode == "frontier":
                reasons.append(f"Stage 7 Frontier {frontier_lean}/10 ({frontier_doms}/5 domains, yield {frontier_yield}/{target_frontier})")
            if not reasons:
                reasons.append(f"priority gap need={needs[best_mode]:.1f}")
            reason = f"Steered [{tier_tag}] -> {best_mode}: " + ", ".join(reasons)
        enriched_summary = dict(summary)
        enriched_summary["tiers"] = {k: int(v["tier"]) for k, v in tiers.items()}
        enriched_summary["refinement_stats"] = ref_stats
        enriched_summary["stage8_queue"] = qstats
        return best_mode, reason, enriched_summary

    def _run_refinement_pass(self, store: ExperienceStore, *, limit: int = 2) -> dict[str, Any]:
        """Convert unresolved frontier misses into stepping-stone bridge drills for workers."""
        tiers = store.get_curriculum_tiers()
        pending_refs = [r for r in store.list_pending_refinements(limit=limit * 2) if r["status"] == "QUEUED"]
        if not pending_refs:
            # Backfill from recent UNSOLVED/PARTIAL frontier misses not yet drilled
            for row in store.list_recent_problems(limit=30):
                if row["verdict"] in ("UNSOLVED", "PARTIAL") and 1 <= int(row["attempts"]) <= 3:
                    try:
                        st = create_initial_state(tuple(row["equations"]))
                        sig = canonical_signature_text(equations_from_strs(st.active_eq_strs))
                    except Exception:
                        sig = f"RAW::{row['id']}"
                    store.record_failure_refinement(
                        int(row["id"]),
                        rung="r1",
                        tier=int(tiers["r1"]["tier"]),
                        canonical_sig=sig,
                        equations=row["equations"],
                        failure_kind="missed_branches" if row["verdict"] == "PARTIAL" else "structural_gap",
                    )
            pending_refs = [r for r in store.list_pending_refinements(limit=limit * 2) if r["status"] == "QUEUED"]

        rng = random.Random(int(time.time() * 1000) % 1000000)
        bridge_ids: list[int] = []
        refined_refs = 0
        for item in pending_refs[:limit]:
            if item["rung"] == "r2":
                drill_tier = max(1, int(item["tier"]) - 1)
                res2 = run_theorem_session(
                    store,
                    count=2,
                    max_cycles=6,
                    include_curated=False,
                    auto_finetune=False,
                    checkpoints_dir=str(self.checkpoints_dir),
                    export_jsonl=False,
                    tier=drill_tier,
                )
                store.update_refinement_status(
                    int(item["id"]),
                    status="DRILLING",
                    bump_attempts=True,
                )
                refined_refs += 1
                self._log_event("refine", f"R2 Bridge Drill (T{drill_tier}): {res2['proved_count']}P/{res2['refuted_count']}R")
                continue

            if item["rung"] == "r3":
                drill_tier = max(1, int(item["tier"]) - 1)
                res3 = run_rung3_session(
                    store,
                    count=2,
                    include_curated=False,
                    auto_finetune=False,
                    checkpoints_dir=str(self.checkpoints_dir),
                    export_jsonl=False,
                    tier=drill_tier,
                )
                store.update_refinement_status(
                    int(item["id"]),
                    status="DRILLING",
                    bump_attempts=True,
                )
                refined_refs += 1
                self._log_event("refine", f"R3 Bridge Drill (T{drill_tier}): {res3['proved_count']}P/{res3['refuted_count']}R")
                continue

            drills = synthesize_bridge_drills(
                item["equations"],
                item["failure_kind"],
                rng,
                max_bridges=3,
            )
            local_ids: list[int] = []
            for src_lbl, raw_eqs in drills:
                try:
                    st = create_initial_state(raw_eqs)
                    sig = canonical_signature_text(equations_from_strs(st.active_eq_strs))
                except Exception:
                    continue
                pid = store.upsert_problem(
                    canonical_sig=sig,
                    equations=raw_eqs,
                    source=src_lbl,
                    sympy_stumper=True,
                )
                local_ids.append(pid)
                bridge_ids.append(pid)
            if local_ids:
                store.update_refinement_status(
                    int(item["id"]),
                    status="DRILLING",
                    bridge_problem_ids=local_ids,
                    bump_attempts=True,
                )
                refined_refs += 1
            else:
                store.update_refinement_status(int(item["id"]), status="DEFERRED", bump_attempts=True)

        return {
            "refined_failures": refined_refs,
            "queued_bridge_drills": len(bridge_ids),
            "bridge_problem_ids": bridge_ids,
        }

    def _run_interrupt_job(self, job: dict[str, Any]) -> dict[str, Any]:
        kind = job["kind"]
        payload = job["payload"]
        store = ExperienceStore(self.db_path)
        ckpt_dir = str(self.checkpoints_dir)

        if kind == "solve":
            brain = load_active_brain(store, ckpt_dir)
            inv = ScientificInvestigator(store=store, brain=brain)
            rep = inv.investigate(
                payload["equation"],
                max_cycles=int(payload.get("max_cycles", 14)),
                record_memory=bool(payload.get("record_memory", True)),
            )
            self._log_event("solve", f"Solve '{payload['equation'][:40]}' -> {rep.verdict.value}")
            return {
                "equations": list(rep.equations),
                "verdict": rep.verdict.value,
                "solutions": [dict(d) for d in rep.solutions],
                "summary": rep.summary,
                "completeness_note": rep.verification.completeness_note,
                "steps": [
                    {
                        "cycle": s.cycle,
                        "stage_summary": s.stage_summary,
                        "probe_note": s.probe_note,
                        "compared_candidates": s.compared_candidates,
                        "move_type": s.hypothesis.chosen.move.move_type if s.hypothesis.chosen else "ABSTAIN",
                        "evidence_reasons": list(s.hypothesis.chosen.reasons) if s.hypothesis.chosen else [],
                        "debate_notes": list(s.debate_notes),
                        "mind_weights": dict(s.mind_weights),
                        "experiment_note": s.experiment_note,
                        "complexity_before": s.complexity_before,
                        "complexity_after": s.complexity_after,
                    }
                    for s in rep.steps
                ],
            }

        if kind == "translate_solve":
            res_t = translate_and_solve(
                str(payload.get("text", "")),
                store=store,
                checkpoints_dir=ckpt_dir,
                run_lean4=bool(payload.get("run_lean4", True)),
                record_memory=bool(payload.get("record_memory", False)),
            )
            self._log_event(
                "translate",
                f"English->{res_t.plan.problem_kind}: {res_t.status}"
                + (f" (answer={res_t.final_answer})" if res_t.final_answer else ""),
            )
            return {
                "status": res_t.status,
                "problem_kind": res_t.plan.problem_kind,
                "equations": list(res_t.plan.equations),
                "solutions": [dict(d) for d in res_t.solutions],
                "final_answer": res_t.final_answer,
                "proof_certificate": res_t.proof_certificate,
                "lean4_verified": res_t.lean4_verified,
                "lean4_code": res_t.lean4_code,
                "round_trip_english": res_t.round_trip_english,
                "consistency_ok": res_t.consistency_ok,
                "details": res_t.details,
            }

        if kind == "hunt":
            tiers = store.get_curriculum_tiers()
            hunter = EquationHunter(store=store)
            if store.get_stats()["total_problems"] == 0:
                hunter.seed_curated_corpus()
            hunted = hunter.hunt(
                target_count=int(payload.get("count", 5)),
                prefer_stumpers=True,
                tier=int(payload.get("tier", tiers["r1"]["tier"])),
            )
            self._log_event("hunt", f"Looked for equations (Tier {tiers['r1']['tier']}): queued {len(hunted)} hard challenge(s)")
            return {"hunted_count": len(hunted), "investigated": []}

        if kind == "refine":
            res = self._run_refinement_pass(store, limit=int(payload.get("limit", 2)))
            self._log_event(
                "refine",
                f"Fail->Refine: synthesized {res['queued_bridge_drills']} bridge drill(s) from {res['refined_failures']} missed problem(s)",
            )
            return res

        if kind == "work":
            brain = load_active_brain(store, ckpt_dir)
            inv = ScientificInvestigator(store=store, brain=brain)
            pending = store.fetch_pending_problems(limit=int(payload.get("limit", 6)))
            worked = []
            for item in pending:
                if self._stop_event.is_set():
                    break
                rep = inv.investigate(
                    item["equations"],
                    max_cycles=int(payload.get("max_cycles", 14)),
                    record_memory=True,
                    problem_id=item["id"],
                )
                if rep.verdict == Verdict.VERIFIED:
                    with self._lock:
                        self._session_completed += 1
                worked.append(
                    {
                        "id": item["id"],
                        "equations": list(item["equations"]),
                        "verdict": rep.verdict.value,
                        "solutions": [dict(d) for d in rep.solutions],
                        "cycles_used": rep.cycles_used,
                    }
                )
            ver_cnt = sum(1 for w in worked if w["verdict"] == "VERIFIED")
            self._log_event("work", f"Worked {len(worked)} queued equation(s) -> {ver_cnt} verified")
            return {"worked": worked}

        if kind == "brainstorm":
            tiers = store.get_curriculum_tiers()
            res = run_brainstorm_session(
                store,
                count=int(payload.get("count", 4)),
                max_cycles=int(payload.get("max_cycles", 14)),
                auto_finetune=bool(payload.get("auto_finetune", False)),
                epochs=int(payload.get("epochs", 6)),
                checkpoints_dir=ckpt_dir,
                tier=int(payload.get("tier", tiers["r1"]["tier"])),
            )
            with self._lock:
                self._session_completed += int(res["verified_count"])
            self._log_event(
                "brainstorm",
                f"Brainstormed {res['invented_count']} stumpers -> {res['verified_count']} verified",
            )
            return res

        if kind == "physics":
            res = run_physics_session(
                store,
                count=int(payload.get("count", 4)),
                max_cycles=int(payload.get("max_cycles", 14)),
                auto_finetune=bool(payload.get("auto_finetune", False)),
                epochs=int(payload.get("epochs", 6)),
                checkpoints_dir=ckpt_dir,
            )
            with self._lock:
                self._session_completed += int(res["verified_count"])
            self._log_event(
                "physics",
                f"Physics session: {res['verified_count']}/{res['count']} verified",
            )
            return res

        if kind == "theorems":
            res = run_theorem_session(
                store,
                count=int(payload.get("count", 6)),
                max_cycles=int(payload.get("max_cycles", 8)),
                auto_finetune=bool(payload.get("auto_finetune", False)),
                epochs=int(payload.get("epochs", 6)),
                checkpoints_dir=ckpt_dir,
                export_jsonl=bool(payload.get("export_jsonl", True)),
            )
            with self._lock:
                self._session_completed += int(res["proved_count"]) + int(res["refuted_count"])
            self._log_event(
                "theorems",
                f"Rung 2 Theorems: {res['proved_count']} proved, {res['refuted_count']} refuted",
            )
            return res

        if kind == "rung3":
            res = run_rung3_session(
                store,
                count=int(payload.get("count", 6)),
                auto_finetune=bool(payload.get("auto_finetune", False)),
                epochs=int(payload.get("epochs", 6)),
                checkpoints_dir=ckpt_dir,
                export_jsonl=bool(payload.get("export_jsonl", True)),
            )
            with self._lock:
                self._session_completed += int(res["proved_count"]) + int(res["refuted_count"])
            self._log_event(
                "rung3",
                f"Rung 3 + Lean 4: {res['proved_count']} proved ({res['lean4_verified_count']} Lean4), {res['refuted_count']} refuted",
            )
            return res

        if kind == "grad":
            tiers = store.get_curriculum_tiers()
            res = run_grad_session(
                store,
                count=int(payload.get("count", 6)),
                tier=int(payload.get("tier", max(int(tiers["r2"]["tier"]), int(tiers["r3"]["tier"])))),
                include_stage3=bool(payload.get("include_stage3", True)),
                run_lean4=bool(payload.get("run_lean4", True)),
                export_jsonl=bool(payload.get("export_jsonl", True)),
            )
            with self._lock:
                self._session_completed += int(res["proved_count"]) + int(res["refuted_count"])
            self._log_event(
                "grad",
                f"Stage 3/4 Grad+Mathlib: {res['proved_count']} proved (Mathlib={res['mathlib_verified_count']}, Lean4={res['lean4_verified_count']}), {res['refuted_count']} refuted",
            )
            return res

        if kind == "frontier":
            tiers = store.get_curriculum_tiers()
            res = run_frontier_session(
                store,
                count=int(payload.get("count", 5)),
                tier=int(payload.get("tier", max(int(tiers["r2"]["tier"]), int(tiers["r3"]["tier"])))),
                run_lean4=bool(payload.get("run_lean4", True)),
                export_jsonl=bool(payload.get("export_jsonl", True)),
            )
            with self._lock:
                self._session_completed += int(res["proved"]) + int(res["refuted"])
            self._log_event(
                "frontier",
                f"Stage 7 Frontier: {res['proved']} proved (Lean4={res['lean4_verified']}), {res['refuted']} refuted",
            )
            return res

        if kind == "stage8_drill":
            if store.get_stage8_queue_stats()["queued"] == 0 and bool(payload.get("generate_if_empty", False)):
                generate_stage8_practice_batch(store, count=3, use_llm=True)
            res = run_stage8_queue_batch(
                store,
                limit=int(payload.get("limit", 2)),
                run_lean4=bool(payload.get("run_lean4", True)),
                seed_if_empty=bool(payload.get("seed_if_empty", True)),
                rotate_tracks=bool(payload.get("rotate_tracks", False)),
            )
            with self._lock:
                self._session_completed += int(res.get("proved", 0))
            self._log_event(
                "stage8_drill",
                f"Stage 8 Drill: {res.get('proved', 0)}/{res.get('attempted', 0)} proved (open_submitted={res.get('open_submitted', 0)})",
            )
            return res

        if kind == "geometry_lab":
            res = run_geometry_battery_session(
                store,
                count=int(payload.get("count", 3)),
                seed=payload.get("seed"),
                run_lean4=bool(payload.get("run_lean4", True)),
                checkpoints_dir=ckpt_dir,
            )
            with self._lock:
                self._session_completed += int(res.get("total_completed", 0))
            self._log_event(
                "geometry_lab",
                f"Geometry 5-Pillar Battery: {res.get('total_completed', 0)} completed "
                f"(coord={res.get('coord_verified', 0)}, lean={res.get('lean_proved', 0)}, "
                f"traps={res.get('traps_refuted', 0)}, translate={res.get('translated_ok', 0)})",
            )
            return res

        if kind == "olympiad_battery":
            res = run_olympiad_battery_session(
                store,
                count=int(payload.get("count", 3)),
                seed=payload.get("seed"),
                run_lean4=bool(payload.get("run_lean4", True)),
                checkpoints_dir=ckpt_dir,
                export_distill=bool(payload.get("export_distill", True)),
                finetune_dir=self.db_path.parent / "finetune",
            )
            with self._lock:
                self._session_completed += int(res.get("total_completed", 0))
            self._log_event(
                "olympiad_battery",
                f"Olympiad Cross-Domain Battery: {res.get('total_completed', 0)} completed "
                f"(nt={res.get('nt_completed', 0)}, lean={res.get('lean_proved', 0)}, traps={res.get('traps_refuted', 0)})",
            )
            return res

        if kind == "defi_lab":
            res = run_defi_battery_session(
                store,
                count=int(payload.get("count", 3)),
                seed=payload.get("seed"),
                run_lean4=bool(payload.get("run_lean4", True)),
                checkpoints_dir=ckpt_dir,
                export_distill=bool(payload.get("export_distill", True)),
                finetune_dir=self.db_path.parent / "finetune",
            )
            with self._lock:
                self._session_completed += int(res.get("total_completed", 0))
            ws = res.get("watch_scan") or {}
            if int(ws.get("alerted_count", 0) or 0) > 0:
                self._log_event(
                    "trophy",
                    f"MONEY-WORTHY DEFI ALERT: {ws.get('alerted_count', 0)} exploit(s) found in {ws.get('watch_dir')}",
                )
            self._log_event(
                "defi_lab",
                f"DeFi Security Battery: {res.get('total_completed', 0)} completed "
                f"(exploits={res.get('exploits_found', 0)}, safe={res.get('patches_verified', 0)}, lean={res.get('lean_proved', 0)})",
            )
            return res

        if kind == "bounty_watch":
            from math_whiz.notifier import scan_watched_bounty_repos

            ws = scan_watched_bounty_repos(
                store,
                watch_dir=payload.get("watch_dir") or None,
                force_rescan=bool(payload.get("force_rescan", False)),
                deep_verify=bool(payload.get("deep_verify", True)),
            )
            if int(ws.get("alerted_count", 0) or 0) > 0:
                self._log_event(
                    "trophy",
                    f"MONEY-WORTHY DEFI ALERT: {ws.get('alerted_count', 0)} exploit(s) found in {ws.get('watch_dir')}",
                )
            else:
                self._log_event(
                    "defi_lab",
                    f"Bounty Folder Scan ({ws.get('watch_dir')}): {ws.get('files_scanned', 0)} new/changed file(s), {ws.get('findings_count', 0)} finding(s)",
                )
            return ws

        if kind == "stage8_generate":
            gen = generate_stage8_practice_batch(
                store,
                count=int(payload.get("count", 4)),
                use_llm=bool(payload.get("use_llm", True)),
            )
            self._log_event(
                "stage8_generate",
                f"Stage 8 Practice Generator: +{gen['enqueued']} queued ({gen['falsified_count']} falsified traps rejected)",
            )
            return gen

        if kind == "league_round":
            rulings = run_daily_league_round(
                store,
                day_key=payload.get("day_key"),
                challenge_count=int(payload.get("challenge_count", 4)),
                max_cycles=int(payload.get("max_cycles", 12)),
            )
            self._log_event("league", f"Completed Debate Round across {len(rulings)} challenge(s)")
            return {"rulings": rulings}

        if kind == "stumper_duel":
            duel_res = run_auto_stumper_duel(
                store,
                day_key=payload.get("day_key"),
                challenge_count=int(payload.get("challenge_count", 2)),
                max_cycles=int(payload.get("max_cycles", 12)),
                include_llm=bool(payload.get("include_llm", True)),
            )
            self._log_event(
                "league",
                f"Stumper Duel: SER5 won {duel_res['ser5_wins']}/{duel_res['duels_fought']}, "
                f"rivals_stumped={duel_res['rivals_stumped']}, llm_stumped={duel_res['llm_stumped_count']}",
            )
            return duel_res

        if kind == "swarm_sync":
            mode = str(payload.get("mode", "think"))
            res = ingest_winning_traces_for_sleep(
                store,
                day_key=payload.get("day_key"),
                mode=mode,
            )
            self._log_event(
                "sync",
                f"Swarm Sync ({mode}): +{res['ingested_traces']} traces, +{res['ingested_patterns']} patterns",
            )
            return res

        if kind == "peer_sync":
            from math_whiz.network_sync import ingest_latest_snapshot_if_newer

            snap_res = ingest_latest_snapshot_if_newer(
                store,
                ckpt_dir,
                log_fn=lambda msg: self._log_event("sync", msg),
            )
            res_all = sync_all_configured_peers(
                store,
                ckpt_dir,
                extra_peers=[str(payload["peer_url"])] if payload.get("peer_url") else None,
                discovered_peers=(self._peer_discovery.list_recent() if self._peer_discovery else None),
                include_discovery=bool(payload.get("discover", self._enable_peer_discovery)),
                self_port=self.http_port,
            )
            res_all["smb_snapshot"] = snap_res
            with self._lock:
                self._last_peer_sync_at = time.time()
            self._log_event(
                "sync",
                f"Peer Sync ({res_all['synced_ok']}/{res_all['peer_count']}): "
                f"+{res_all['total_pulled']} pulled, +{res_all['total_pushed']} pushed",
            )
            return res_all

        if kind == "submit_discovery":
            res = submit_discovery_to_competition(
                store,
                int(payload["discovery_id"]),
                day_key=payload.get("day_key"),
                max_cycles=int(payload.get("max_cycles", 12)),
            )
            winner = res["ruling"].get("winner_bot_id")
            self._log_event(
                "compete",
                f"Submitted discovery #{payload['discovery_id']} -> Debate Winner: {winner or 'None'}",
            )
            return res

        if kind == "finetune":
            torch.set_num_threads(self.config.finetune_threads)
            mode = "auto" if str(job.get("job_id", "")).startswith("auto-sleep-") else "manual"
            with self._lock:
                self._sleep_draining = False
                self._sleep_drain_started_at = None
            try:
                shutdown_sandbox_worker()
                trim_lean_lsp_pool(keep=1)
            except Exception:
                pass
            self._set_learning_progress(
                active=True,
                mode=mode,
                stage="preparing",
                label="Starting fine-tune cycle (freed worker cache)...",
                percent=3.0,
                epoch=0,
                total_epochs=int(payload.get("epochs", 8)),
                loss=None,
                eval_done=0,
                eval_total=0,
                started_at=time.time(),
                last_note=None,
            )
            try:
                srep = run_sleep_cycle(
                    store,
                    checkpoint_dir=ckpt_dir,
                    epochs=int(payload.get("epochs", 8)),
                    lr=float(payload.get("lr", 1e-3)),
                    seed=int(payload.get("seed", int(time.time() * 1000) % 10_000_000)),
                    neural_blend=payload.get("neural_blend"),
                    require_gatekeeper=bool(payload.get("require_gatekeeper", True)),
                    min_samples=int(payload.get("min_samples", 8)),
                    sample_limit=int(payload.get("sample_limit", 1200)),
                    export_jsonl_dir=self.db_path.parent / "finetune",
                    progress_cb=lambda info: self._set_learning_progress(active=True, mode=mode, **info),
                )
            except Exception as exc:
                if mode == "auto":
                    with self._lock:
                        self._last_sleep_at = time.time()
                        self._rounds_since_lesson = 0
                        self._consecutive_rejects = min(3, self._consecutive_rejects + 1)
                    self._log_event("finetune", f"Auto-Sleep recovered from error (backing off): {exc}")
                self._set_learning_progress(
                    active=False,
                    stage="error",
                    label=f"Fine-tune error: {exc}",
                    last_note=f"Error: {exc}",
                )
                raise
            with self._lock:
                self._last_sleep_at = time.time()
                self._rounds_since_lesson = 0
                self._consecutive_rejects = 0 if srep.promoted else min(3, self._consecutive_rejects + 1)
            self._compute_lesson_cadence(store, force_refresh=True)
            self._set_learning_progress(
                active=False,
                stage="done",
                percent=100.0,
                label=srep.reason,
                last_note=srep.reason,
            )
            self._log_event("finetune", f"Fine-Tune finished (promoted={srep.promoted}): {srep.reason}")
            try:
                export_llm_finetune_bundle(store, out_dir=self.db_path.parent / "finetune")
                build_distillation_bundle(store, out_dir=self.db_path.parent / "finetune" / "distill")
            except Exception:
                pass
            try:
                from math_whiz.network_sync import trigger_network_sync_async

                trigger_network_sync_async(
                    local_root=self.db_path.parent.parent,
                    db_path=self.db_path,
                    checkpoints_dir=self.checkpoints_dir,
                    min_interval_sec=60.0,
                    log_fn=lambda msg: self._log_event("sync", msg),
                )
            except Exception:
                pass
            if srep.promoted:
                if int(get_peer_config(store).get("interval_sec") or 0) < 3600:
                    with self._lock:
                        self._last_peer_sync_at = 0.0
                drilling_ids = [
                    int(r["problem_id"])
                    for r in store.list_pending_refinements(limit=6)
                    if r["problem_id"] is not None
                ]
                recent_rows = store.list_recent_problems(limit=30)
                miss_ids = [
                    int(r["id"])
                    for r in recent_rows
                    if r["verdict"] in ("UNSOLVED", "PARTIAL") and int(r["attempts"]) <= 3
                ]
                frontier_ids: list[int] = []
                for fid in drilling_ids + miss_ids:
                    if fid not in frontier_ids:
                        frontier_ids.append(fid)
                    if len(frontier_ids) >= 4:
                        break
                if frontier_ids:
                    with self._lock:
                        existing = set(self._frontier_retest_queue)
                        for fid in frontier_ids:
                            if fid not in existing:
                                self._frontier_retest_queue.append(fid)
                    self._log_event(
                        "autopilot",
                        f"Promoted Brain queued {len(frontier_ids)} frontier miss(es) for re-test: {frontier_ids}",
                    )
            return {
                "trained": srep.trained,
                "reason": srep.reason,
                "sample_count": srep.sample_count,
                "positive_count": srep.positive_count,
                "negative_count": srep.negative_count,
                "final_loss": srep.final_loss,
                "promoted": srep.promoted,
                "checkpoint_path": srep.checkpoint_path,
                "pure_nn_solved": srep.pure_nn_eval.solved_verified if srep.pure_nn_eval else None,
                "pure_nn_score": srep.pure_nn_eval.score if srep.pure_nn_eval else None,
                "multi_rung_score": srep.multi_rung_eval.combined_score if srep.multi_rung_eval else None,
                "tiered_combined_rate": srep.tiered_eval.combined_rate if srep.tiered_eval else None,
            }

        raise ValueError(f"Unknown interrupt kind: {kind}")

    def _run_idle_problem(self, item: dict[str, Any], *, frontier_retest: bool = False) -> None:
        pid = int(item["id"])
        try:
            store = ExperienceStore(self.db_path)
            brain = load_active_brain(store, self.checkpoints_dir)
            inv = ScientificInvestigator(store=store, brain=brain)
            rep = inv.investigate(
                item["equations"],
                max_cycles=14,
                record_memory=True,
                problem_id=pid,
            )
            if rep.verdict == Verdict.VERIFIED:
                store.mark_refinement_resolved_by_problem(pid)
                with self._lock:
                    self._session_completed += 1
            elif rep.verdict in (Verdict.UNSOLVED, Verdict.PARTIAL):
                tiers = store.get_curriculum_tiers()
                f_kind = (
                    "missed_branches"
                    if rep.verdict == Verdict.PARTIAL
                    else ("depth_exhausted" if rep.cycles_used >= 14 else "structural_gap")
                )
                try:
                    st0 = create_initial_state(tuple(item["equations"]))
                    csig = canonical_signature_text(equations_from_strs(st0.active_eq_strs))
                except Exception:
                    csig = f"RAW::{pid}"
                store.record_failure_refinement(
                    pid,
                    rung="r1",
                    tier=int(tiers["r1"]["tier"]),
                    canonical_sig=csig,
                    equations=item["equations"],
                    failure_kind=f_kind,
                )
            eq_short = " ; ".join(item["equations"])[:46]
            if frontier_retest and rep.verdict == Verdict.VERIFIED:
                self._log_event("trophy", f"Frontier Breakthrough! Re-solved #{pid} ({eq_short})")
            else:
                tag = "Frontier Re-test" if frontier_retest else "Solved"
                self._log_event("autopilot", f"{tag} #{pid} ({eq_short}) -> {rep.verdict.value}")
        finally:
            with self._lock:
                self._in_flight_problem_ids.discard(pid)
            self._wake_event.set()

    def _run_idle_stage8_target(self, item: dict[str, Any]) -> None:
        """Prove a single Stage 8/9 theorem on an independent worker slot."""
        sid = int(item["id"])
        try:
            store = ExperienceStore(self.db_path)
            res = run_stage8_single_target(store, item, run_lean4=True)
            if res.get("proved"):
                with self._lock:
                    self._session_completed += 1
                if res.get("money_alert"):
                    self._log_event(
                        "trophy",
                        f"MONEY-WORTHY BREAKTHROUGH: Proved [{res.get('track', 'open')}] #{sid} {str(res.get('title') or '')[:44]} ({res.get('tactic')})",
                    )
                self._log_event(
                    "autopilot",
                    f"Proved [{res.get('track', 'open')}] #{sid} {str(res.get('title') or '')[:34]} ({res.get('tactic')})",
                )
            else:
                self._log_event(
                    "autopilot",
                    f"Stage 8 [{res.get('track', 'open')}] #{sid} -> {res.get('status')} ({str(res.get('error') or '')[:55]})",
                )
        finally:
            with self._lock:
                self._in_flight_stage8_ids.discard(sid)
            self._wake_event.set()

    def _run_idle_stage8_cluster(self, item: dict[str, Any]) -> None:
        """Deploy all 4 workers cooperatively onto ONE hard Stage 8/9 theorem."""
        sid = int(item["id"])
        try:
            res = run_cooperative_4worker_proof(self.db_path, item)
            lemmas_n = int(res.get("verified_lemmas_count") or 0)
            elapsed_s = res.get("elapsed_s", 0.0)
            if res.get("proved"):
                with self._lock:
                    self._session_completed += 1
                if res.get("money_alert"):
                    self._log_event(
                        "trophy",
                        f"4-WORKER CLUSTER BREAKTHROUGH: Proved [{res.get('track', 'open')}] #{sid} {str(res.get('title') or '')[:42]} via {res.get('winning_worker')} ({lemmas_n} lemmas, {elapsed_s}s)",
                    )
                self._log_event(
                    "autopilot",
                    f"4W-Cluster PROVED [{res.get('track', 'open')}] #{sid} {str(res.get('title') or '')[:32]} via {res.get('winning_worker')} ({lemmas_n} lemmas, {elapsed_s}s)",
                )
            else:
                self._log_event(
                    "autopilot",
                    f"4W-Cluster [{res.get('track', 'open')}] #{sid} -> {res.get('status')} ({lemmas_n} lemmas, {elapsed_s}s: {str(res.get('error') or '')[:55]})",
                )
        finally:
            with self._lock:
                self._in_flight_stage8_ids.discard(sid)
            self._wake_event.set()

    def trigger_cluster_proof(self, target_id: int | None = None) -> dict[str, Any]:
        """Manually launch a 4-worker cooperative proof cluster on one queued Stage 8 theorem."""
        store = ExperienceStore(self.db_path)
        item: dict[str, Any] | None = None
        if target_id is not None:
            item = store.get_stage8_target(int(target_id))
            if item is None:
                return {"started": False, "error": f"Stage 8 target #{target_id} not found"}
        else:
            cands = store.fetch_stage8_queue(status="QUEUED", limit=60)
            with self._lock:
                in_flight = set(self._in_flight_stage8_ids)
            avail = [c for c in cands if int(c["id"]) not in in_flight]
            if not avail:
                return {"started": False, "error": "No available QUEUED Stage 8 theorem right now"}
            # Prefer this PC's Rival Specialty tracks + node-unique slice so both PCs conquer different theorems!
            avail = order_stage8_for_rival(store, avail)
            item = avail[0]

        qid = int(item["id"])
        with self._lock:
            if qid in self._in_flight_stage8_ids:
                return {"started": False, "error": f"Theorem #{qid} is already in flight"}
            active_clusters_now = sum(
                1 for m in self._active_futures.values() if m.get("kind") == "autopilot_stage8_cluster"
            )
            max_clusters = max(1, int(self.config.parallel_workers) // 4)
            if active_clusters_now >= max_clusters:
                return {
                    "started": False,
                    "error": f"All {max_clusters}×4W cooperative proof cluster slot(s) are already running",
                }
            self._in_flight_stage8_ids.add(qid)
            trk_lbl = str(item.get("track") or "open")
            ttl_lbl = str(item.get("title") or f"Theorem #{qid}")[:30]
            slot_num = active_clusters_now + 1
            if self._executor is not None:
                fut = self._executor.submit(self._run_idle_stage8_cluster, item)
                self._active_futures[fut] = {
                    "label": f"4W Cluster #{slot_num} [{trk_lbl}] #{qid}: {ttl_lbl}",
                    "kind": "autopilot_stage8_cluster",
                    "started_at": time.time(),
                    "job": None,
                    "exclusive": False,
                }
            else:
                threading.Thread(
                    target=self._run_idle_stage8_cluster,
                    args=(item,),
                    name=f"mw-manual-cluster-{qid}",
                    daemon=True,
                ).start()
        self._log_event("autopilot", f"Launched 4-Worker Cooperative Cluster on #{qid}: {str(item.get('title') or '')[:44]}")
        return {
            "started": True,
            "target_id": qid,
            "title": str(item.get("title") or f"Theorem #{qid}"),
            "track": str(item.get("track") or "open"),
        }

    def _run_idle_discovery(self, mode: str) -> None:
        try:
            store = ExperienceStore(self.db_path)
            tiers = store.get_curriculum_tiers()
            with self._lock:
                batch_size = max(4, self.config.parallel_workers * 2)
            if mode == "refine":
                res = self._run_refinement_pass(store, limit=2)
                self._log_event(
                    "autopilot",
                    f"Auto-Refine: synthesized {res['queued_bridge_drills']} bridge drill(s) from {res['refined_failures']} missed challenge(s)",
                )
            elif mode == "brainstorm":
                t1 = int(tiers["r1"]["tier"])
                res = run_brainstorm_session(
                    store,
                    count=batch_size,
                    max_cycles=12,
                    auto_finetune=False,
                    checkpoints_dir=str(self.checkpoints_dir),
                    solve_now=False,
                    tier=t1,
                )
                self._log_event(
                    "autopilot",
                    f"Auto-Brainstorm (T{t1}): queued {res['invented_count']} hard stumper(s) for workers",
                )
            elif mode == "theorems":
                t2 = int(tiers["r2"]["tier"])
                res = run_theorem_session(
                    store,
                    count=min(4, batch_size),
                    max_cycles=8,
                    auto_finetune=False,
                    checkpoints_dir=str(self.checkpoints_dir),
                    export_jsonl=False,
                    tier=t2,
                )
                self._log_event(
                    "autopilot",
                    f"Auto-Theorems (Rung 2 T{t2}): {res['proved_count']} proved, {res['refuted_count']} refuted",
                )
            elif mode == "rung3":
                t3 = int(tiers["r3"]["tier"])
                res = run_rung3_session(
                    store,
                    count=min(4, batch_size),
                    auto_finetune=False,
                    checkpoints_dir=str(self.checkpoints_dir),
                    export_jsonl=False,
                    tier=t3,
                )
                self._log_event(
                    "autopilot",
                    f"Auto-Rung3 (T{t3} + Lean 4): {res['proved_count']} proved ({res['lean4_verified_count']} Lean4), {res['refuted_count']} refuted",
                )
            elif mode == "grad":
                tg = max(int(tiers["r2"]["tier"]), int(tiers["r3"]["tier"]))
                res = run_grad_session(
                    store,
                    count=min(6, batch_size),
                    tier=tg,
                    include_stage3=True,
                    run_lean4=True,
                    export_jsonl=False,
                )
                self._log_event(
                    "autopilot",
                    f"Auto-Grad (Mathlib T{tg}): {res['proved_count']} proved (Mathlib={res['mathlib_verified_count']}, Lean4={res['lean4_verified_count']}), {res['refuted_count']} refuted",
                )
            elif mode == "frontier":
                tf = max(int(tiers["r2"]["tier"]), int(tiers["r3"]["tier"]))
                res = run_frontier_session(
                    store,
                    count=min(5, batch_size),
                    tier=tf,
                    run_lean4=True,
                    export_jsonl=False,
                )
                self._log_event(
                    "autopilot",
                    f"Auto-Frontier (Stage 7 T{tf}): {res['proved']} proved (Lean4={res['lean4_verified']}), {res['refuted']} refuted",
                )
            elif mode == "stage8_drill":
                qstats_now = store.get_stage8_queue_stats()
                open_cnt = int(qstats_now.get("external_open_queued", 0) or 0)
                gen_enq = 0
                if int(qstats_now.get("queued", 0) or 0) <= 4:
                    # Prioritize REAL deferred benchmarks (MiniF2F, Curated Packs, CompFiles, PutnamBench)
                    # instead of generating synthetic toy practice drills!
                    re_real = requeue_real_benchmark_targets(store, max_requeue=24)
                    if re_real > 0:
                        gen_enq = re_real
                        self._log_event(
                            "autopilot",
                            f"Real-Math Priority: re-queued {re_real} real benchmark target(s) (MiniF2F/Packs/Putnam) for 4W Cluster",
                        )
                    elif int(qstats_now.get("queued", 0) or 0) == 0:
                        gen = generate_stage8_practice_batch(
                            store,
                            count=2 if open_cnt > 0 else max(3, min(5, batch_size)),
                            use_llm=not self._rookie_mode,
                        )
                        gen_enq = int(gen.get("enqueued", 0) or 0)
                        if gen_enq > 0:
                            self._log_event(
                                "autopilot",
                                f"Auto-Stage8 Generator: +{gen_enq} practice conjecture(s) ({gen['falsified_count']} falsified)",
                            )
                drill_limit = min(4, max(2, batch_size)) if open_cnt > 0 else min(2, batch_size)
                res = run_stage8_queue_batch(
                    store,
                    limit=drill_limit,
                    run_lean4=True,
                    seed_if_empty=True,
                    rotate_tracks=True,
                )
                att_cnt = int(res.get("attempted", 0) or 0)
                with self._lock:
                    self._session_completed += int(res.get("proved", 0))
                    if gen_enq == 0 and att_cnt == 0 and int(qstats_now.get("queued", 0) or 0) == 0:
                        self._stage8_empty_streak += 1
                    else:
                        self._stage8_empty_streak = 0
                self._log_event(
                    "autopilot",
                    f"Auto-Stage8 Drill (track-balanced): {res.get('proved', 0)}/{att_cnt} proved (open_submitted={res.get('open_submitted', 0)})",
                )
            elif mode == "physics":
                res = run_physics_session(
                    store,
                    count=min(2, max(1, batch_size // 2)),
                    max_cycles=12,
                    auto_finetune=False,
                    checkpoints_dir=str(self.checkpoints_dir),
                )
                mp_proved = 0
                mp_att = 0
                try:
                    mp_targets = [
                        r for r in store.fetch_stage8_queue(status="QUEUED", limit=30)
                        if str(r.get("track") or "") == "math_physics"
                    ][:2]
                    if mp_targets:
                        from math_whiz.stage8_curriculum import run_stage8_single_target
                        for mt in mp_targets:
                            mp_att += 1
                            mres = run_stage8_single_target(store, mt, run_lean4=True)
                            if mres.get("proved"):
                                mp_proved += 1
                except Exception:
                    pass
                with self._lock:
                    self._session_completed += int(res.get("verified_count", 0)) + mp_proved
                self._log_event(
                    "autopilot",
                    f"Auto-Physics Lab: {res.get('verified_count', 0)}/{res.get('count', 0)} verified"
                    + (f" + {mp_proved}/{mp_att} Lean math-physics proved" if mp_att else f" (rejected={res.get('rejected_count', 0)}, unsolved={res.get('unsolved_count', 0)})"),
                )
            elif mode == "geometry_lab":
                res = run_geometry_battery_session(
                    store,
                    count=min(3, max(2, batch_size // 2)),
                    run_lean4=True,
                    checkpoints_dir=str(self.checkpoints_dir),
                )
                with self._lock:
                    self._session_completed += int(res.get("total_completed", 0))
                self._log_event(
                    "autopilot",
                    f"Auto-Geometry Lab: {res.get('total_completed', 0)} completed "
                    f"(coord={res.get('coord_verified', 0)}, lean={res.get('lean_proved', 0)}, "
                    f"traps={res.get('traps_refuted', 0)}, translate={res.get('translated_ok', 0)})",
                )
            elif mode == "olympiad_battery":
                res = run_olympiad_battery_session(
                    store,
                    count=min(3, max(2, batch_size // 2)),
                    run_lean4=True,
                    checkpoints_dir=str(self.checkpoints_dir),
                    export_distill=True,
                    finetune_dir=self.db_path.parent / "finetune",
                )
                with self._lock:
                    self._session_completed += int(res.get("total_completed", 0))
                self._log_event(
                    "autopilot",
                    f"Auto-Olympiad Battery: {res.get('total_completed', 0)} completed "
                    f"(nt={res.get('nt_completed', 0)}, lean={res.get('lean_proved', 0)}, traps={res.get('traps_refuted', 0)})",
                )
            elif mode == "defi_lab":
                res = run_defi_battery_session(
                    store,
                    count=min(3, max(2, batch_size // 2)),
                    run_lean4=True,
                    checkpoints_dir=str(self.checkpoints_dir),
                    export_distill=True,
                    finetune_dir=self.db_path.parent / "finetune",
                )
                with self._lock:
                    self._session_completed += int(res.get("total_completed", 0))
                ws = res.get("watch_scan") or {}
                if int(ws.get("alerted_count", 0) or 0) > 0:
                    self._log_event(
                        "trophy",
                        f"MONEY-WORTHY DEFI ALERT: {ws.get('alerted_count', 0)} exploit(s) in {ws.get('watch_dir')}",
                    )
                self._log_event(
                    "autopilot",
                    f"Auto-DeFi Bounty Lab: {res.get('total_completed', 0)} completed "
                    f"(exploits={res.get('exploits_found', 0)}, safe={res.get('patches_verified', 0)}, lean={res.get('lean_proved', 0)})",
                )
            elif mode == "bounty_watch":
                from math_whiz.bounty_feed import auto_fill_bounty_repos
                from math_whiz.bounty_repos import list_watched_bounty_repos
                from math_whiz.notifier import get_alert_config, scan_watched_bounty_repos

                watch_dir = str(get_alert_config(store).get("bounty_watch_dir") or "data/bounty_repos")
                if len(list_watched_bounty_repos(watch_dir)) < 10:
                    try:
                        sync_res = auto_fill_bounty_repos(store, watch_dir=watch_dir, max_repos=2, verify_build=False)
                        if int(sync_res.get("cloned_count", 0) or 0) > 0:
                            self._log_event(
                                "autopilot",
                                f"Auto-Synced {sync_res['cloned_count']} live Solidity bounty repo(s) into {watch_dir}",
                            )
                    except Exception as exc:
                        self._log_event("error", f"Live bounty auto-sync warning: {exc}")

                ws = scan_watched_bounty_repos(store, deep_verify=True, max_repos=1, max_forge_targets=4)
                if int(ws.get("alerted_count", 0) or 0) > 0:
                    self._log_event(
                        "trophy",
                        f"MONEY-WORTHY DEFI ALERT: {ws.get('alerted_count', 0)} exploit(s) in {ws.get('watch_dir')}",
                    )
                else:
                    self._log_event(
                        "autopilot",
                        f"Auto-Bounty Watch ({ws.get('watch_dir')}): repos={ws.get('repos_scanned', 0)}, files={ws.get('files_scanned', 0)}, forge_verified={ws.get('poc_verified_count', 0)}",
                    )
            elif mode == "stage8_generate":
                gen = generate_stage8_practice_batch(store, count=3, use_llm=not self._rookie_mode)
                self._log_event(
                    "autopilot",
                    f"Auto-Stage8 Generator: +{gen['enqueued']} conjecture(s) ({gen['falsified_count']} falsified)",
                )
            elif mode == "stumper_duel":
                t1 = int(tiers["r1"]["tier"])
                duel_res = run_auto_stumper_duel(
                    store,
                    challenge_count=2,
                    max_cycles=12,
                    tier=t1,
                    include_llm=not self._rookie_mode,
                )
                with self._lock:
                    self._session_completed += int(duel_res.get("ser5_wins", 0))
                ev_kind = "trophy" if (duel_res.get("rivals_stumped", 0) > 0 or duel_res.get("llm_stumped_count", 0) > 0) else "autopilot"
                self._log_event(
                    ev_kind,
                    f"Auto-Stumper Duel (T{t1}): SER5 {duel_res.get('ser5_wins', 0)}/{duel_res.get('duels_fought', 0)} wins • "
                    f"rivals_stumped={duel_res.get('rivals_stumped', 0)} • llm_stumped={duel_res.get('llm_stumped_count', 0)} • "
                    f"bounties={duel_res.get('critic_bounties_total', 0)}",
                )
            elif mode == "pvp_stage":
                from math_whiz.pvp_arena import set_pvp_stage_round

                pvp_res = set_pvp_stage_round(
                    store,
                    checkpoints_dir=str(self.checkpoints_dir),
                    run_lean4=True,
                )
                l_info = pvp_res.get("ser5_learned") or {}
                l_msg = ""
                if int(l_info.get("newly_learned_matches", 0) or 0) > 0:
                    l_msg = (
                        f" | learned {l_info['newly_learned_matches']} match(es)"
                        f" (+{l_info.get('traces_added', 0)} traces, opp={l_info.get('opp_wins_studied', 0)})"
                    )
                self._log_event(
                    "autopilot",
                    f"Host PvP Stage R{pvp_res['round_num']} ({'escalated' if pvp_res['escalated'] else 'ready'}): "
                    f"+{pvp_res['ser5_entries_added']} SER5 entries ({pvp_res['challenges_total']} total challenges){l_msg}",
                )
            elif mode == "pvp_duel":
                from math_whiz.pvp_arena import run_rookie_pvp_sync

                d_res = run_rookie_pvp_sync(
                    store,
                    server_url=self._pvp_opponent_url,
                    bot_id=self._pvp_bot_id,
                    display_name=self._pvp_bot_name,
                    checkpoints_dir=str(self.checkpoints_dir),
                    run_lean4=True,
                )
                l_info = d_res.get("learned") or {}
                l_new = int(l_info.get("newly_learned_matches", 0) or 0)
                if d_res["played"] > 0 or l_new > 0:
                    ev_k = "trophy" if d_res["wins"] > 0 else "autopilot"
                    self._log_event(
                        ev_k,
                        f"PvP Duel ({self._pvp_bot_id}) vs Host: played={d_res['played']} "
                        f"(won={d_res['wins']}, lost={d_res['losses']}, learned={l_new} matches / "
                        f"+{l_info.get('traces_added', 0)} traces, opp={l_info.get('opp_wins_studied', 0)}, "
                        f"style_up={l_info.get('style_upgrades_learned', 0)})",
                    )
            elif mode == "makeup_sync":
                res_m = sync_makeup_all_peers(
                    store,
                    str(self.checkpoints_dir),
                    discovered_peers=(self._peer_discovery.list_recent() if self._peer_discovery else None),
                    include_discovery=bool(self._enable_peer_discovery),
                    self_port=self.http_port,
                )
                mpulled = int(res_m.get("total_pulled") or 0)
                mpushed = int(res_m.get("total_pushed") or 0)
                if mpulled > 0 or mpushed > 0:
                    self._log_event(
                        "sync",
                        f"Makeup & Piping Sync ({res_m['synced_ok']}/{res_m['peer_count']}): "
                        f"+{mpulled} pulled, +{mpushed} pushed",
                    )
                if res_m.get("restart_needed"):
                    self.request_reload_if_enabled(store, reason="pulled updated MathBot makeup")
            elif mode == "peer_sync":
                from math_whiz.network_sync import ingest_latest_snapshot_if_newer

                ingest_latest_snapshot_if_newer(
                    store,
                    self.checkpoints_dir,
                    log_fn=lambda msg: self._log_event("sync", msg),
                )
                res_all = sync_all_configured_peers(
                    store,
                    str(self.checkpoints_dir),
                    discovered_peers=(self._peer_discovery.list_recent() if self._peer_discovery else None),
                    include_discovery=bool(self._enable_peer_discovery),
                    self_port=self.http_port,
                )
                pulled = int(res_all.get("total_pulled") or 0)
                pushed = int(res_all.get("total_pushed") or 0)
                mpulled = int(res_all.get("makeup_pulled") or 0)
                mpushed = int(res_all.get("makeup_pushed") or 0)
                brain_notes = [
                    str(r.get("brain_action") or "")
                    for r in (res_all.get("results") or [])
                    if str(r.get("brain_action") or "") not in ("", "equal", "skipped_self")
                ]
                if pulled > 0 or pushed > 0 or brain_notes or mpulled > 0 or mpushed > 0:
                    btxt = f" | brain: {', '.join(brain_notes)}" if brain_notes else ""
                    mtxt = f" | makeup: +{mpulled}/-{mpushed}" if (mpulled > 0 or mpushed > 0) else ""
                    self._log_event(
                        "trophy" if brain_notes else "autopilot",
                        f"Peer Sync ({res_all['synced_ok']}/{res_all['peer_count']}): +{pulled} pulled, +{pushed} pushed{btxt}{mtxt}",
                    )
                if res_all.get("restart_needed"):
                    self.request_reload_if_enabled(store, reason="peer_sync updated MathBot makeup")
            else:
                t1 = int(tiers["r1"]["tier"])
                hunted = EquationHunter(store=store).hunt(
                    target_count=batch_size,
                    prefer_stumpers=True,
                    max_attempts=max(20, batch_size * 4),
                    tier=t1,
                )
                self._log_event("autopilot", f"Auto-Hunt (T{t1}): queued {len(hunted)} fresh SymPy-stumper(s)")
        finally:
            self._wake_event.set()

    def _reap_finished_futures(self) -> None:
        with self._lock:
            done = [f for f in self._active_futures if f.done()]
            if done:
                self._last_autopilot_scan_at = 0.0
            for f in done:
                meta = self._active_futures.pop(f)
                job = meta.get("job")
                try:
                    res = f.result()
                    if job is not None:
                        job["status"] = "DONE"
                        job["result"] = res
                        job["finished_at"] = time.time()
                except Exception as exc:
                    if job is not None:
                        job["status"] = "ERROR"
                        job["error"] = str(exc)
                        job["finished_at"] = time.time()
                    self._log_event("error", f"Task {meta['label']} failed: {exc}")
                if meta.get("exclusive"):
                    self._exclusive_running = False
                elif str(meta.get("kind", "")).startswith("autopilot_") and meta.get("kind") != "autopilot_work":
                    dur = max(1.0, min(600.0, time.time() - float(meta.get("started_at") or time.time())))
                    self._recent_round_durations.append(dur)
                    self._rounds_since_lesson += 1

    def _run_loop(self) -> None:
        try:
            init_store = ExperienceStore(self.db_path)
            if (
                init_store.get_stats()["total_problems"] == 0
                and int(init_store.get_stage8_queue_stats().get("total", 0) or 0) == 0
            ):
                EquationHunter(store=init_store).seed_curated_corpus()
            added = backfill_discoveries_from_problems(init_store, limit=15)
            if added:
                self._log_event("trophy", f"Indexed {added} prior breakthrough(s) onto Trophy Shelf")
        except Exception as exc:
            self._log_event("error", f"Startup index warning: {exc}")

        while not self._stop_event.is_set():
            try:
                self._run_loop_tick()
                try:
                    snap_p = self.db_path.parent / "math_whiz_latest.db"
                    if snap_p.is_file():
                        st = snap_p.stat()
                        sig = f"{int(st.st_mtime)}:{st.st_size}"
                        if sig != self._last_seen_snapshot_sig:
                            from math_whiz.network_sync import ingest_latest_snapshot_if_newer

                            self._last_seen_snapshot_sig = sig
                            ingest_latest_snapshot_if_newer(
                                ExperienceStore(self.db_path),
                                self.checkpoints_dir,
                                snapshot_path=snap_p,
                                log_fn=lambda msg: self._log_event("sync", msg),
                            )
                except Exception:
                    pass
                try:
                    from math_whiz.network_sync import trigger_network_sync_async

                    interval_s = max(300.0, float(os.getenv("MATH_WHIZ_SHARE_INTERVAL_MIN", "30")) * 60.0)
                    trigger_network_sync_async(
                        local_root=self.db_path.parent.parent,
                        db_path=self.db_path,
                        checkpoints_dir=self.checkpoints_dir,
                        min_interval_sec=interval_s,
                        log_fn=lambda msg: self._log_event("sync", msg),
                    )
                except Exception:
                    pass
            except Exception as exc:
                self._log_event("error", f"Coordinator tick recovered after error: {exc}")
                self._wake_event.wait(timeout=2.0)
                self._wake_event.clear()

    def _run_loop_tick(self) -> None:
        self._reap_finished_futures()
        assert self._executor is not None

        dispatched = False
        need_autopilot_scan = False
        need_deferred_reload_check = False
        fetch_limit = 16

        with self._lock:
            effective_slots_used_pre = sum(
                4 if meta.get("kind") == "autopilot_stage8_cluster" else 1
                for meta in self._active_futures.values()
            )
            now_m_tick = time.monotonic()
            scan_cooldown_ok = (
                self._last_autopilot_scan_at == 0.0
                or (now_m_tick - self._last_autopilot_scan_at) >= self._autopilot_scan_cooldown_sec
            )
            if self._exclusive_running:
                pass
            elif self._interrupt_queue:
                next_job = self._interrupt_queue[0]
                is_exclusive = next_job["kind"] in ("finetune", "league_round", "submit_discovery")
                if is_exclusive and self._active_futures:
                    # Wait for parallel workers to drain current equation before exclusive fine-tune/debate
                    if next_job["kind"] == "finetune":
                        self._update_draining_progress_locked(
                            mode="manual",
                            label_prefix="Waiting for active workers",
                        )
                elif len(self._active_futures) < self.config.parallel_workers or is_exclusive:
                    self._interrupt_queue.popleft()
                    next_job["status"] = "RUNNING"
                    next_job["started_at"] = time.time()
                    if is_exclusive:
                        self._exclusive_running = True
                    fut = self._executor.submit(self._run_interrupt_job, next_job)
                    self._active_futures[fut] = {
                        "label": f"Interrupt: {next_job['kind']}",
                        "kind": next_job["kind"],
                        "started_at": time.time(),
                        "job": next_job,
                        "exclusive": is_exclusive,
                    }
                    dispatched = True
            elif self.config.auto_pilot and self._sleep_draining and self._active_futures:
                self._update_draining_progress_locked(
                    mode="auto",
                    label_prefix="Auto-Sleep queued — draining",
                )
                # Stop launching new workers while draining for Auto-Sleep even if slots opened
                self._wake_event.wait(timeout=0.35)
                self._wake_event.clear()
                return
            elif self.config.auto_pilot and self._sleep_draining:
                need_autopilot_scan = True
                fetch_limit = max(16, self.config.parallel_workers * 3)
                queued_retest_ids = list(self._frontier_retest_queue)
                in_flight_s8_snapshot = set(self._in_flight_stage8_ids)
                scan_cycle = self._idle_cycle
            elif self.config.auto_pilot and effective_slots_used_pre < self.config.parallel_workers and scan_cooldown_ok:
                need_autopilot_scan = True
                fetch_limit = max(16, self.config.parallel_workers * 3)
                queued_retest_ids = list(self._frontier_retest_queue)
                in_flight_s8_snapshot = set(self._in_flight_stage8_ids)
                scan_cycle = self._idle_cycle
            elif self._deferred_reload_pending:
                need_deferred_reload_check = True

        if dispatched:
            return

        if need_deferred_reload_check:
            store_rl = ExperienceStore(self.db_path)
            if self.request_reload_if_enabled(store_rl, reason="deferred makeup reload"):
                return

        if need_autopilot_scan:
            self._last_autopilot_scan_at = time.monotonic()
            # Perform SQLite lookups outside self._lock so status polls never stall behind DB I/O
            store = ExperienceStore(self.db_path)
            stats = store.get_stats()
            pending = store.fetch_pending_problems(limit=fetch_limit)
            curriculum_mode, curriculum_reason, curriculum_summary = self._choose_curriculum_mode(
                store,
                scan_cycle,
                stats=stats,
            )
            s8_summ = curriculum_summary.get("stage8_queue") or {}
            s8_queued_cnt = int(s8_summ.get("queued", 0) or 0)
            if s8_queued_cnt <= 2 and curriculum_mode == "stage8_drill":
                try:
                    req_n = requeue_real_benchmark_targets(store, max_requeue=24)
                    if req_n == 0:
                        req_n = requeue_recoverable_deferred_targets(store, max_requeue=12)
                    if req_n > 0:
                        s8_queued_cnt += req_n
                        self._log_event("autopilot", f"Real-Math Priority: re-queued {req_n} deferred benchmark target(s) for 4W Cluster")
                except Exception:
                    pass
            stage8_candidates = (
                _select_rotated_queue_items(store, fetch_limit, exclude_ids=in_flight_s8_snapshot)
                if s8_queued_cnt > 0
                else []
            )
            retest_map: dict[int, dict[str, Any]] = {}
            if queued_retest_ids:
                recent_rows = store.list_recent_problems(limit=40)
                retest_map = {int(r["id"]): r for r in recent_rows}
            cadence = self._compute_lesson_cadence(store, stats=stats)
            peer_cfg = get_peer_config(store)

            with self._lock:
                if (
                    not self._exclusive_running
                    and not self._interrupt_queue
                    and self.config.auto_pilot
                    and len(self._active_futures) < self.config.parallel_workers
                ):
                    sleep_due = bool(cadence["sleep_due"])
                    if self._deferred_reload_pending and not self._exclusive_running:
                        if self.request_reload_if_enabled(store, reason="deferred makeup reload"):
                            return
                    if sleep_due:
                        if not self._active_futures:
                            # Auto-Sleep fine-tuning when enough new lessons accumulate
                            self._sleep_draining = False
                            self._sleep_drain_started_at = None
                            self._exclusive_running = True
                            auto_job = {
                                "job_id": f"auto-sleep-{int(time.time())}",
                                "kind": "finetune",
                                "payload": {
                                    "epochs": 4,
                                    "require_gatekeeper": True,
                                    "min_samples": 12,
                                    "sample_limit": 1200,
                                    "seed": int(time.time() * 1000) % 10_000_000,
                                },
                                "status": "RUNNING",
                                "created_at": time.time(),
                                "started_at": time.time(),
                                "finished_at": None,
                                "result": None,
                                "error": None,
                            }
                            fut = self._executor.submit(self._run_interrupt_job, auto_job)
                            self._active_futures[fut] = {
                                "label": "Auto-Sleep Fine-Tune",
                                "kind": "finetune",
                                "started_at": time.time(),
                                "job": auto_job,
                                "exclusive": True,
                            }
                        else:
                            self._sleep_draining = True
                            self._update_draining_progress_locked(
                                mode="auto",
                                label_prefix="Auto-Sleep queued — draining",
                            )
                        # If workers are still active, wait for them to finish before exclusive Sleep
                        self._wake_event.wait(timeout=0.35)
                        self._wake_event.clear()
                        return

                    self._curriculum_focus = {
                        "mode": curriculum_mode,
                        "reason": curriculum_reason,
                        "updated_at": time.time(),
                        "between_lesson": curriculum_summary,
                    }

                    # Re-test previously UNSOLVED/PARTIAL frontier misses right after Sleep promotion
                    while (
                        self._frontier_retest_queue
                        and len(self._active_futures) < self.config.parallel_workers
                    ):
                        fid = self._frontier_retest_queue.popleft()
                        if fid in self._in_flight_problem_ids:
                            continue
                        picked_f = retest_map.get(fid)
                        if picked_f is None:
                            continue
                        self._in_flight_problem_ids.add(fid)
                        fut = self._executor.submit(
                            self._run_idle_problem,
                            picked_f,
                            frontier_retest=True,
                        )
                        self._active_futures[fut] = {
                            "label": f"Frontier Re-test #{fid}: {' ; '.join(picked_f['equations'])[:28]}",
                            "kind": "autopilot_work",
                            "started_at": time.time(),
                            "job": None,
                            "exclusive": False,
                        }

                    stage8_open_now = int(((curriculum_summary.get("stage8_queue") or {}).get("external_open_queued")) or 0)
                    stage8_queued_now = int(((curriculum_summary.get("stage8_queue") or {}).get("queued")) or 0)
                    active_kinds = {m["kind"] for m in self._active_futures.values()}
                    aux_kinds = {
                        "autopilot_brainstorm",
                        "autopilot_hunt",
                        "autopilot_theorems",
                        "autopilot_rung3",
                        "autopilot_grad",
                        "autopilot_frontier",
                        "autopilot_refine",
                        "autopilot_stage8_drill",
                        "autopilot_stage8_generate",
                        "autopilot_geometry_lab",
                        "autopilot_olympiad_battery",
                        "autopilot_defi_lab",
                        "autopilot_physics",
                        "autopilot_bounty_watch",
                        "autopilot_stumper_duel",
                        "autopilot_pvp_stage",
                        "autopilot_pvp_duel",
                        "autopilot_peer_sync",
                        "autopilot_makeup_sync",
                    }
                    aux_active = bool(active_kinds & aux_kinds)
                    now_ts = time.time()
                    since_start = (now_ts - self._started_at) if self._started_at else 0.0
                    peer_due = bool(
                        not self._rookie_mode
                        and peer_cfg.get("enabled")
                        and since_start >= 20.0
                        and (now_ts - self._last_peer_sync_at) >= float(peer_cfg.get("interval_sec") or 180)
                    )
                    makeup_due = bool(
                        peer_cfg.get("sync_makeup", True)
                        and since_start >= 15.0
                        and (now_ts - self._last_makeup_sync_at) >= float(peer_cfg.get("makeup_interval_sec") or 60)
                    )
                    host_pvp_due = bool(
                        not self._rookie_mode
                        and self._auto_pvp_stage
                        and since_start >= 40.0
                        and (now_ts - self._last_pvp_stage_at) >= self._pvp_stage_interval_sec
                    )
                    rookie_pvp_due = bool(
                        self._pvp_opponent_url
                        and since_start >= 45.0
                        and (now_ts - self._last_pvp_duel_at) >= self._pvp_poll_sec
                    )

                    if (
                        peer_due
                        and not aux_active
                        and len(self._active_futures) < self.config.parallel_workers
                    ):
                        self._last_peer_sync_at = now_ts
                        self._last_makeup_sync_at = now_ts
                        fut = self._executor.submit(self._run_idle_discovery, "peer_sync")
                        self._active_futures[fut] = {
                            "label": "LAN & Tailscale Peer Knowledge Sync",
                            "kind": "autopilot_peer_sync",
                            "started_at": now_ts,
                            "job": None,
                            "exclusive": False,
                        }
                        aux_active = True
                    elif (
                        makeup_due
                        and not aux_active
                        and len(self._active_futures) < self.config.parallel_workers
                    ):
                        self._last_makeup_sync_at = now_ts
                        fut = self._executor.submit(self._run_idle_discovery, "makeup_sync")
                        self._active_futures[fut] = {
                            "label": "MathBot Makeup & Piping Sync",
                            "kind": "autopilot_makeup_sync",
                            "started_at": now_ts,
                            "job": None,
                            "exclusive": False,
                        }
                        aux_active = True
                    elif (
                        rookie_pvp_due
                        and not aux_active
                        and len(self._active_futures) < self.config.parallel_workers
                    ):
                        self._last_pvp_duel_at = now_ts
                        fut = self._executor.submit(self._run_idle_discovery, "pvp_duel")
                        self._active_futures[fut] = {
                            "label": (
                                f"Rookie PvP Duel ({self._pvp_bot_id})"
                                if self._rookie_mode
                                else f"PvP Duel vs Host ({self._pvp_bot_id})"
                            ),
                            "kind": "autopilot_pvp_duel",
                            "started_at": now_ts,
                            "job": None,
                            "exclusive": False,
                        }
                        aux_active = True
                    elif (
                        host_pvp_due
                        and not aux_active
                        and len(self._active_futures) < self.config.parallel_workers
                    ):
                        self._last_pvp_stage_at = now_ts
                        fut = self._executor.submit(self._run_idle_discovery, "pvp_stage")
                        self._active_futures[fut] = {
                            "label": "Host Setting PvP Stage",
                            "kind": "autopilot_pvp_stage",
                            "started_at": now_ts,
                            "job": None,
                            "exclusive": False,
                        }
                        aux_active = True

                    # 1. Dispatch at most one rotating multi-pillar battery or conjecture generator
                    #    while leaving all remaining worker slots free for parallel theorem solving.
                    if (
                        curriculum_mode in ("geometry_lab", "olympiad_battery", "defi_lab", "physics", "bounty_watch", "stumper_duel", "grad", "refine")
                        and f"autopilot_{curriculum_mode}" not in active_kinds
                        and len(self._active_futures) < self.config.parallel_workers
                    ):
                        self._idle_cycle += 1
                        self._mode_last_cycle[curriculum_mode] = scan_cycle
                        self._log_event("autopilot", curriculum_reason)
                        fut = self._executor.submit(self._run_idle_discovery, curriculum_mode)
                        lbl_map = {
                            "geometry_lab": "Auto-Geometry 5-Pillar Lab",
                            "olympiad_battery": "Auto-Olympiad Battery + Distill",
                            "defi_lab": "Auto-DeFi Z3 Bounty Lab",
                            "physics": "Auto-Physics Lab",
                            "bounty_watch": "Auto-Bounty Repo Deep Audit (Slither + Forge)",
                            "stumper_duel": "Auto-Stumper Bot Duel (+LLM)",
                            "grad": "Auto-Grad & Mathlib Mastery",
                            "refine": "Auto-Frontier Bridge Refinement",
                        }
                        self._active_futures[fut] = {
                            "label": lbl_map[curriculum_mode],
                            "kind": f"autopilot_{curriculum_mode}",
                            "started_at": time.time(),
                            "job": None,
                            "exclusive": False,
                        }
                        aux_active = True
                    elif (
                        (stage8_open_now > 0 or stage8_queued_now > 0)
                        and self._idle_cycle % 6 == 0
                        and "autopilot_stage8_generate" not in active_kinds
                        and not aux_active
                        and len(self._active_futures) < self.config.parallel_workers
                        and self.config.parallel_workers > 1
                    ):
                        self._idle_cycle += 1
                        fut = self._executor.submit(self._run_idle_discovery, "stage8_generate")
                        self._active_futures[fut] = {
                            "label": "Auto-Conjecture Generator (GLM-5.3)",
                            "kind": "autopilot_stage8_generate",
                            "started_at": time.time(),
                            "job": None,
                            "exclusive": False,
                        }
                        aux_active = True

                    # 2. Cooperative 4-Worker Proof Cluster(s) — runs 1x4W at 4-7 workers, or 2x4W simultaneously at 8 workers!
                    will_drain_stage8 = bool(stage8_open_now > 0 or curriculum_mode == "stage8_drill")
                    effective_slots_used = sum(
                        4 if meta.get("kind") == "autopilot_stage8_cluster" else 1
                        for meta in self._active_futures.values()
                    )
                    active_cluster_count = sum(
                        1 for meta in self._active_futures.values() if meta.get("kind") == "autopilot_stage8_cluster"
                    )
                    cluster_mode_on = bool(
                        is_cluster_proof_mode_enabled(store) and self.config.parallel_workers >= 4
                    )
                    max_clusters = max(1, int(self.config.parallel_workers) // 4) if cluster_mode_on else 0
                    dispatched_s8 = 0
                    while (
                        will_drain_stage8
                        and cluster_mode_on
                        and active_cluster_count < max_clusters
                        and (effective_slots_used + 4) <= self.config.parallel_workers
                        and stage8_candidates
                    ):
                        avail_cluster = [
                            c for c in stage8_candidates if int(c["id"]) not in self._in_flight_stage8_ids
                        ]
                        if not avail_cluster:
                            break
                        # Prioritize this PC's Rival Specialty tracks + node-unique hash so both PCs diverge!
                        avail_cluster = order_stage8_for_rival(store, avail_cluster)
                        picked_c = avail_cluster[0]
                        cid = int(picked_c["id"])
                        self._in_flight_stage8_ids.add(cid)
                        self._idle_cycle += 1
                        self._mode_last_cycle["stage8_drill"] = scan_cycle
                        slot_num = active_cluster_count + 1
                        self._log_event("autopilot", f"4W Cluster #{slot_num}/{max_clusters}: {curriculum_reason}")
                        dispatched_s8 += 1
                        fut = self._executor.submit(self._run_idle_stage8_cluster, picked_c)
                        trk_lbl = str(picked_c.get("track") or "open")
                        ttl_lbl = str(picked_c.get("title") or f"Theorem #{cid}")[:28]
                        self._active_futures[fut] = {
                            "label": f"4W Cluster #{slot_num} [{trk_lbl}] #{cid}: {ttl_lbl}",
                            "kind": "autopilot_stage8_cluster",
                            "started_at": time.time(),
                            "job": None,
                            "exclusive": False,
                        }
                        effective_slots_used += 4
                        active_cluster_count += 1

                    # Reserve 4 slots per pending cooperative cluster so solo items never starve 1x4W or 2x4W!
                    needed_clusters = max(0, max_clusters - active_cluster_count)
                    reserve_for_cluster = (
                        needed_clusters * 4
                        if (will_drain_stage8 and cluster_mode_on and needed_clusters > 0 and stage8_candidates)
                        else 0
                    )
                    solo_slot_cap = max(0, self.config.parallel_workers - reserve_for_cluster)

                    s8_idx = 0
                    while (
                        will_drain_stage8
                        and s8_idx < len(stage8_candidates)
                        and effective_slots_used < solo_slot_cap
                    ):
                        picked_q = stage8_candidates[s8_idx]
                        s8_idx += 1
                        qid = int(picked_q["id"])
                        if qid in self._in_flight_stage8_ids:
                            continue
                        self._in_flight_stage8_ids.add(qid)
                        self._idle_cycle += 1
                        self._mode_last_cycle["stage8_drill"] = scan_cycle
                        if dispatched_s8 == 0:
                            self._log_event("autopilot", curriculum_reason)
                        dispatched_s8 += 1
                        fut = self._executor.submit(self._run_idle_stage8_target, picked_q)
                        trk_lbl = str(picked_q.get("track") or "open")
                        ttl_lbl = str(picked_q.get("title") or f"Theorem #{qid}")[:28]
                        self._active_futures[fut] = {
                            "label": f"Stage 8 [{trk_lbl}] #{qid}: {ttl_lbl}",
                            "kind": "autopilot_stage8_item",
                            "started_at": time.time(),
                            "job": None,
                            "exclusive": False,
                        }
                        effective_slots_used += 1

                    fresh_candidates = [
                        p
                        for p in pending
                        if p["id"] not in self._in_flight_problem_ids and p["attempts"] == 0
                    ]
                    idx = 0
                    while (
                        idx < len(fresh_candidates)
                        and effective_slots_used < self.config.parallel_workers
                    ):
                        picked = fresh_candidates[idx]
                        idx += 1
                        self._in_flight_problem_ids.add(int(picked["id"]))
                        fut = self._executor.submit(self._run_idle_problem, picked)
                        self._active_futures[fut] = {
                            "label": f"Solving #{picked['id']}: {' ; '.join(picked['equations'])[:34]}",
                            "kind": "autopilot_work",
                            "started_at": time.time(),
                            "job": None,
                            "exclusive": False,
                        }
                        effective_slots_used += 1

                    # Keep queue fed ahead of workers when neither active Stage 8 drainage nor pending equations fill capacity
                    remaining_fresh = len(fresh_candidates) - idx
                    stage8_blocking = bool(will_drain_stage8 and (stage8_candidates or self._in_flight_stage8_ids))
                    if (
                        not stage8_blocking
                        and remaining_fresh < self.config.parallel_workers
                        and effective_slots_used < self.config.parallel_workers
                        and not aux_active
                    ):
                        self._idle_cycle += 1
                        mode = curriculum_mode
                        self._mode_last_cycle[mode] = scan_cycle
                        self._log_event("autopilot", curriculum_reason)
                        fut = self._executor.submit(self._run_idle_discovery, mode)
                        self._active_futures[fut] = {
                            "label": f"Auto-{mode.title()} Queue",
                            "kind": f"autopilot_{mode}",
                            "started_at": time.time(),
                            "job": None,
                            "exclusive": False,
                        }

        self._wake_event.wait(timeout=0.35)
        self._wake_event.clear()
