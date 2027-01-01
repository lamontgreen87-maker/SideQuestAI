"""FastAPI web server and mobile-first Game Arena UI for Math Whiz."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hmac
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from math_whiz.bounty_feed import auto_fill_bounty_repos, fetch_live_bounty_catalog
from math_whiz.bounty_repos import clone_bounty_repo, list_watched_bounty_repos, save_repo_scope
from math_whiz.engine import EngineCoordinator
from math_whiz.competition_loader import load_competition_mix
from math_whiz.defi_auditor import audit_solidity_repo, audit_solidity_source
from math_whiz.defi_verifier import get_defi_toolchain_status
from math_whiz.defi_lab import run_defi_battery_session
from math_whiz import pre_audit as pre_audit_mod
from math_whiz.pre_audit import list_pre_audit_packages, run_client_pre_audit
from math_whiz.evolution import _resolve_llm_stack_status, compute_evolution_ladder
from math_whiz.geometry_lab import run_geometry_battery_session
from math_whiz.grad_math import run_grad_qualifying_exam
from math_whiz.grad_mathlib import run_grad_session, run_stage4_qualifying_exam
from math_whiz.notifier import (
    get_public_alert_config,
    notify_if_defi_report_money_worthy,
    save_alert_config,
    scan_watched_bounty_repos,
    send_test_money_alert,
)
from math_whiz.olympiad_battery import run_olympiad_battery_session
from math_whiz.makeup_sync import (
    build_makeup_manifest,
    get_makeup_reflection_status,
    read_makeup_file,
    receive_makeup_file,
)
from math_whiz.peer_sync import (
    HttpPeerTransport,
    checkpoint_rank,
    detect_local_ipv4s,
    detect_tailscale_info,
    discover_lan_peers,
    discover_tailscale_peers,
    get_node_identity,
    get_peer_config,
    get_public_peer_config,
    read_active_brain_payload,
    save_peer_config,
    sync_all_configured_peers,
    sync_makeup_all_peers,
    sync_with_peer,
    validate_and_install_peer_brain,
)
from math_whiz.makeup_sync import sync_makeup_with_peer
from math_whiz.proof_cluster import (
    get_proof_cluster_status,
    is_cluster_proof_mode_enabled,
    set_cluster_proof_mode,
)
from math_whiz.rival_profile import get_rival_profile, set_rival_profile
from math_whiz.stage7_frontier import (
    run_frontier_session,
    run_stage7_qualifying_exam,
    submit_stage8_open_conjecture,
)
from math_whiz.stage8_curriculum import (
    enqueue_science_claim_target,
    get_stage8_curriculum_status,
    import_lean_targets_from_text,
    load_advanced_geometry_pack,
    load_defi_invariants_pack,
    load_external_problem_pack,
    load_geometry_pack,
    load_math_physics_pack,
    load_stage9_research_packs,
    run_stage8_queue_batch,
    run_stage8_readiness_exam,
)
from math_whiz.stage8_researcher import generate_stage8_practice_batch
from math_whiz.pvp_arena import (
    SER5_PVP_BOT_ID,
    authenticate_pvp_bot,
    ensure_pvp_daily_challenges,
    learn_from_pvp_competitions,
    public_pvp_challenge,
    register_pvp_bot,
    run_ser5_pvp_round,
    set_pvp_stage_round,
    submit_pvp_solution,
)
from math_whiz.pvp_starter import build_challenger_starter_zip
from math_whiz.lean_prover import prove_lean_theorem
from math_whiz.benchmark import (
    EXTERNAL_COMPETITION_BENCH,
    EXTERNAL_LEAN_BENCH,
    deal_quiz_problem,
    get_llm_benchmark_status,
    run_competition_benchmark,
    run_llm_benchmark,
    run_quiz_challenge,
)
from math_whiz.llm_export import export_llm_finetune_bundle
from math_whiz.translator import (
    _build_lean4_from_plan,
    get_translator_status,
    translate_and_solve,
    translate_english_to_formal,
)
from math_whiz.hunter import EquationHunter, run_brainstorm_session
from math_whiz.investigator import ScientificInvestigator
from math_whiz.lean_kernel import get_lean_status
from math_whiz.league import (
    SubmissionPacket,
    current_day_key,
    download_all_swarm_equations,
    download_swarm_equation,
    ensure_daily_challenges,
    get_auto_stumper_history,
    ingest_winning_traces_for_sleep,
    judge_challenge_debate,
    run_auto_stumper_duel,
    run_daily_league_round,
    submit_discovery_to_competition,
    submit_to_league,
)
from math_whiz.memory import ExperienceStore
from math_whiz.narrator import narrate_problem_record, narrate_theorem_record
from math_whiz.physics import run_physics_session
from math_whiz.rung3 import run_rung3_session
from math_whiz.theorems import run_theorem_session
from math_whiz.trainer import load_active_brain, run_sleep_cycle


class SolveRequest(BaseModel):
    equation: str = Field(..., min_length=1, max_length=600)
    max_cycles: int = Field(default=14, ge=1, le=30)
    record_memory: bool = True


class HuntRequest(BaseModel):
    count: int = Field(default=5, ge=1, le=25)
    investigate_limit: int = Field(default=0, ge=0, le=25)


class WorkRequest(BaseModel):
    limit: int = Field(default=6, ge=1, le=25)
    max_cycles: int = Field(default=14, ge=1, le=30)


class BrainstormRequest(BaseModel):
    count: int = Field(default=4, ge=1, le=15)
    max_cycles: int = Field(default=14, ge=1, le=25)
    auto_finetune: bool = False
    epochs: int = Field(default=6, ge=1, le=30)


class PhysicsRequest(BaseModel):
    count: int = Field(default=4, ge=1, le=12)
    max_cycles: int = Field(default=14, ge=1, le=25)
    auto_finetune: bool = False
    epochs: int = Field(default=6, ge=1, le=30)


class TheoremRunRequest(BaseModel):
    count: int = Field(default=6, ge=1, le=20)
    max_cycles: int = Field(default=8, ge=1, le=16)
    auto_finetune: bool = False
    epochs: int = Field(default=6, ge=1, le=30)
    export_jsonl: bool = True


class Rung3RunRequest(BaseModel):
    count: int = Field(default=6, ge=1, le=20)
    auto_finetune: bool = False
    epochs: int = Field(default=6, ge=1, le=30)
    export_jsonl: bool = True


class SwarmSyncRequest(BaseModel):
    mode: str = Field(default="think", pattern="^(think|full)$")
    day_key: str | None = None


class SwarmDownloadRequest(BaseModel):
    challenge_id: int = Field(..., ge=1)


class LeagueRunRequest(BaseModel):
    day_key: str | None = None
    challenge_count: int = Field(default=4, ge=1, le=12)
    max_cycles: int = Field(default=12, ge=1, le=25)


class FineTuneRequest(BaseModel):
    epochs: int = Field(default=8, ge=1, le=40)
    lr: float = Field(default=1e-3, gt=1e-5, le=0.1)
    neural_blend: float | None = Field(default=None, ge=0.05, le=0.95)
    require_gatekeeper: bool = True
    min_samples: int = Field(default=8, ge=2, le=500)


class EngineConfigRequest(BaseModel):
    auto_pilot: bool | None = None
    parallel_workers: int | None = Field(default=None, ge=1, le=8)
    finetune_threads: int | None = Field(default=None, ge=1, le=12)


class InterruptRequest(BaseModel):
    kind: str = Field(..., min_length=1, max_length=40)
    payload: dict[str, Any] = Field(default_factory=dict)


class LeagueSubmitRequest(BaseModel):
    bot_id: str
    display_name: str
    specialty: str = ""
    day_key: str | None = None
    equations: list[str]
    verdict: str
    solutions: list[dict[str, str]]
    cycles_used: int
    trace_steps: list[dict[str, Any]]
    challenge_id: int | None = None
    title: str = ""


class FrontierSubmitRequest(BaseModel):
    title: str = "Open Conjecture Submission"
    domain: str = "open_research"
    statement: str
    lean4_code: str
    lemma_dag: list[dict[str, Any]] = Field(default_factory=list)


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    run_lean4: bool = True
    record_memory: bool = False


class AutoProveRequest(BaseModel):
    lean_target: str = Field(..., min_length=10, max_length=6000)
    title: str = "Auto-Proved Theorem"
    domain: str = "open_research"
    statement: str = ""
    submit: bool = False


class BenchmarkRequest(BaseModel):
    run_lean4: bool = True
    include_lean_track: bool = True
    record_memory: bool = False


class LlmBenchmarkRequest(BaseModel):
    model: str | None = Field(default=None, max_length=160)
    base_url: str | None = Field(default=None, max_length=300)
    include_lean_track: bool = True
    record_memory: bool = True
    max_items_per_track: int = Field(default=6, ge=1, le=12)


class QuizRunRequest(BaseModel):
    mode: str = Field(default="equation", max_length=24)
    prompt: str = Field(..., min_length=1, max_length=12000)
    expected_answer: str = Field(default="", max_length=300)
    challenge_llm: bool = False
    run_lean4: bool = True


class StumperDuelRequest(BaseModel):
    challenge_count: int = Field(default=2, ge=1, le=4)
    include_llm: bool = True


class Stage8EnqueueRequest(BaseModel):
    lean_text: str = Field(..., min_length=10, max_length=20000)
    title_prefix: str = "External Open"
    domain: str = "open_research"
    track: str = "open_conjecture_queue"
    difficulty: int = Field(default=4, ge=1, le=5)
    is_external_open: bool = True


class Stage8DrillRequest(BaseModel):
    limit: int = Field(default=2, ge=1, le=12)
    run_lean4: bool = True
    rotate_tracks: bool = False


class BatteryRunRequest(BaseModel):
    count: int = Field(default=3, ge=1, le=6)
    run_lean4: bool = True
    export_distill: bool = True


class DeFiAuditRequest(BaseModel):
    source_code: str = Field(default="", max_length=200000)
    repo_path: str = Field(default="", max_length=1000)
    include_tests: bool = False
    notify: bool = True
    run_slither: bool = False
    verify_with_forge: bool = False
    max_targets: int = Field(default=3, ge=1, le=8)


class AlertConfigRequest(BaseModel):
    ntfy_topic: str | None = Field(default=None, max_length=200)
    ntfy_url: str | None = Field(default=None, max_length=300)
    ntfy_enabled: bool | None = None
    windows_toast_enabled: bool | None = None
    notify_on_defi_exploit: bool | None = None
    notify_on_open_conjecture: bool | None = None
    frontier_only: bool | None = None
    require_forge_poc: bool | None = None
    min_defi_severity: str | None = Field(default=None, max_length=16)
    bounty_watch_dir: str | None = Field(default=None, max_length=600)


class AlertAckRequest(BaseModel):
    alert_id: int | None = None


class BountyWatchScanRequest(BaseModel):
    watch_dir: str = Field(default="", max_length=600)
    force_rescan: bool = False
    deep_verify: bool = True


class BountyCloneRequest(BaseModel):
    repo_url: str = Field(..., min_length=3, max_length=600)
    name: str = Field(default="", max_length=120)
    branch: str = Field(default="", max_length=120)
    scope_text: str = Field(default="", max_length=20000)


class BountyModeRequest(BaseModel):
    enabled: bool


class BountyScopeRequest(BaseModel):
    repo_path: str = Field(..., min_length=2, max_length=800)
    scope_text: str = Field(default="", max_length=20000)


class BountySyncRequest(BaseModel):
    max_repos: int = Field(default=3, ge=1, le=8)
    min_reward_usd: float = Field(default=10000.0, ge=0.0)
    max_reward_usd: float = Field(default=500000.0, ge=1000.0)
    verify_build: bool = False


class PreAuditRequest(BaseModel):
    target_path: str = ""
    protocol_name: str = ""
    client_name: str = ""
    run_slither: bool = True
    verify_with_forge: bool = False
    run_invariant_fuzz: bool = True


class Stage8GenerateRequest(BaseModel):
    count: int = Field(default=4, ge=1, le=20)
    use_llm: bool = True


class ScienceClaimEnqueueRequest(BaseModel):
    title: str = Field(default="ScienceBot Claim", max_length=200)
    domain: str = Field(default="math_physics", max_length=80)
    hypothesis: str = Field(default="", max_length=2000)
    equation: str = Field(default="", max_length=600)
    lean_target: str = Field(default="", max_length=8000)
    science_id: str = Field(default="", max_length=80)
    variables_and_assumptions: str = Field(default="", max_length=2000)


class PvpRegisterRequest(BaseModel):
    bot_id: str = Field(..., min_length=3, max_length=48)
    display_name: str = Field(..., min_length=2, max_length=60)
    specialty: str = "Generalist Math Bot"
    author: str = ""
    architecture: str = "Custom Neural / Symbolic"


class PvpSubmitRequest(BaseModel):
    challenge_id: int = Field(..., ge=1)
    verdict: str = "VERIFIED"
    solutions: list[dict[str, str]] = Field(default_factory=list)
    final_answer: str | None = None
    lean4_code: str = ""
    notes: str = ""
    elapsed_ms: float = 0.0
    trace_steps: list[dict[str, Any]] = Field(default_factory=list)
    moves: list[str] = Field(default_factory=list)
    cycles_used: int = 0


class PeerIngestRequest(BaseModel):
    source_node_id: str = ""
    source_hostname: str = ""
    table: str
    items: list[dict[str, Any]] = Field(default_factory=list)


class PeerConfigRequest(BaseModel):
    enabled: bool | None = None
    peers: list[str] | str | None = None
    discovery: bool | None = None
    tailscale: bool | None = None
    sync_brain: bool | None = None
    sync_makeup: bool | None = None
    auto_reload_makeup: bool | None = None
    interval_sec: int | None = Field(default=None, ge=30, le=172800)
    makeup_interval_sec: int | None = Field(default=None, ge=15, le=86400)
    token: str | None = None
    role: str | None = None


class PeerSyncTriggerRequest(BaseModel):
    peer_url: str = ""
    discover: bool = True


class PeerMakeupFileRequest(BaseModel):
    source_node_id: str = ""
    source_hostname: str = ""
    path: str
    sha256: str = ""
    mtime: float = 0.0
    content_b64: str
    force: bool = False
    defer_reload: bool = False


class PeerMakeupCommitRequest(BaseModel):
    source_node_id: str = ""
    source_hostname: str = ""
    pushed_files: list[str] = Field(default_factory=list)


_INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Math Whiz Arena — Millennium Frontier Node</title>
  <style>
    :root {
      --bg: #0b1020;
      --surface: #121933;
      --surface-2: #182142;
      --border: #283566;
      --text: #e6ecff;
      --muted: #9aa7d1;
      --accent: #5eead4;
      --blue: #60a5fa;
      --amber: #fbbf24;
      --green: #34d399;
      --red: #f87171;
      --purple: #c084fc;
      --font-math: "STIX Two Math", "STIX Two Text", "Cambria Math", "Latin Modern Math", "DejaVu Serif", "Times New Roman", Cambria, Georgia, serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: radial-gradient(circle at top, #131c3d 0%, var(--bg) 60%);
      color: var(--text);
      line-height: 1.45;
    }
    .container { max-width: 1160px; margin: 0 auto; padding: 14px; }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 14px;
    }
    .brand h1 {
      margin: 0;
      font-size: 1.32rem;
      letter-spacing: -0.02em;
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .brand p { margin: 4px 0 0; font-size: 0.83rem; color: var(--muted); }
    .auth-box { display: flex; align-items: center; gap: 8px; }
    .auth-box input, .search-bar input, .ft-field input, .ft-field select, .solve-form input {
      padding: 8px 10px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #090e1d;
      color: var(--text);
      font-size: 0.85rem;
    }
    .auth-box input { width: 165px; }

    /* Scoreboard */
    .scoreboard {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    .score-card {
      background: linear-gradient(160deg, var(--surface) 0%, #0f162c 100%);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 11px 12px;
    }
    .score-label {
      font-size: 0.72rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .score-val {
      margin-top: 3px;
      font-size: 1.35rem;
      font-weight: 800;
      color: var(--accent);
    }
    .score-sub { font-size: 0.74rem; color: var(--muted); margin-top: 2px; }

    /* Engine + Parallelism Strip */
    .engine-deck {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 13px 14px;
      margin-bottom: 12px;
    }
    .engine-top {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .sliders {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 14px;
    }
    .slider-item {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 0.83rem;
    }
    .slider-item input[type=range] { width: 100px; accent-color: var(--accent); }
    .live-strip {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 10px;
      margin-top: 10px;
      padding-top: 10px;
      border-top: 1px solid var(--border);
      font-size: 0.8rem;
    }
    .feed-box {
      background: #090e1d;
      border: 1px solid #222e59;
      border-radius: 8px;
      padding: 8px 10px;
      max-height: 92px;
      overflow-y: auto;
    }
    .feed-line { margin: 2px 0; color: #cbd5f5; }
    .feed-line span { color: var(--accent); font-weight: 600; }

    /* Cooldowns & Learning Progress Bar */
    .cooldown-strip {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 8px;
      margin-top: 10px;
      padding-top: 10px;
      border-top: 1px solid var(--border);
    }
    .cd-pill {
      background: #090e1d;
      border: 1px solid #222e59;
      border-radius: 10px;
      padding: 8px 10px;
    }
    .cd-label { font-size: 0.7rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .cd-val { font-size: 0.96rem; font-weight: 700; color: var(--text); margin-top: 2px; }
    .cd-val.ready { color: var(--green); }
    .cd-sub { font-size: 0.72rem; color: var(--muted); margin-top: 1px; }

    .learn-progress-card {
      margin-top: 10px;
      background: linear-gradient(135deg, rgba(109, 40, 217, 0.16), rgba(37, 99, 235, 0.14));
      border: 1px solid rgba(167, 139, 250, 0.42);
      border-radius: 10px;
      padding: 10px 12px;
    }
    .lp-bar-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 6px;
      font-size: 0.82rem;
      margin-bottom: 6px;
    }
    .learn-bar-track {
      width: 100%;
      height: 11px;
      border-radius: 999px;
      background: #070b17;
      border: 1px solid var(--border);
      overflow: hidden;
    }
    .learn-bar-fill {
      height: 100%;
      width: 0%;
      border-radius: 999px;
      background: linear-gradient(90deg, #7c3aed, #2dd4bf, #60a5fa);
      background-size: 200% 100%;
      transition: width 0.35s ease;
      animation: learnPulse 2s linear infinite;
    }
    @keyframes learnPulse {
      0% { background-position: 0% 50%; }
      100% { background-position: 200% 50%; }
    }

    .control-deck {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 13px 14px;
      margin-bottom: 14px;
    }
    .actions { display: flex; flex-wrap: wrap; gap: 8px; }
    .sync-group {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      margin-top: 10px;
      padding-top: 10px;
      border-top: 1px solid var(--border);
    }
    .sync-hint { font-size: 0.77rem; color: var(--muted); }

    button {
      cursor: pointer;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 9px 13px;
      font-weight: 600;
      font-size: 0.84rem;
      background: var(--surface-2);
      color: var(--text);
      transition: transform 0.08s ease, border-color 0.15s ease;
    }
    button:hover { border-color: var(--accent); }
    button:active { transform: scale(0.98); }
    button.primary { background: linear-gradient(135deg, #0d9488, #2563eb); border-color: transparent; }
    button.amber { background: linear-gradient(135deg, #b45309, #d97706); border-color: transparent; }
    button.purple { background: linear-gradient(135deg, #6d28d9, #2563eb); border-color: transparent; }
    button.emerald { background: linear-gradient(135deg, #047857, #0d9488); border-color: transparent; }
    button.danger { background: rgba(248, 113, 113, 0.15); border-color: rgba(248, 113, 113, 0.4); color: var(--red); }
    button.small { padding: 6px 10px; font-size: 0.78rem; }
    button:disabled { opacity: 0.55; cursor: wait; }

    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px;
      margin-bottom: 14px;
    }
    .card h2, .card h3 { margin: 0 0 8px; font-size: 1.02rem; }
    .two-col {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 12px;
      margin-bottom: 14px;
    }
    .learn-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(125px, 1fr));
      gap: 8px;
      margin-top: 10px;
    }
    .learn-pill {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 9px 10px;
    }
    .learn-pill .lp-title { font-size: 0.74rem; color: var(--muted); }
    .learn-pill .lp-num { font-size: 1.05rem; font-weight: 700; margin-top: 2px; }
    .learn-pill .lp-sub { font-size: 0.72rem; color: var(--accent); }

    .ft-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
      gap: 8px;
      margin-top: 10px;
      align-items: end;
    }
    .ft-field label { display: block; font-size: 0.74rem; color: var(--muted); margin-bottom: 4px; }
    .ft-field input, .ft-field select { width: 100%; }

    .tabs { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
    .tab-btn.active { background: var(--blue); color: #071126; border-color: transparent; }
    .panel { display: none; }
    .panel.active { display: block; }

    .eq-code {
      font-family: var(--font-math);
      background: linear-gradient(180deg, rgba(13, 21, 46, 0.94), rgba(9, 14, 29, 0.98));
      border: 1px solid #2b3a70;
      border-left: 3px solid var(--accent);
      border-radius: 9px;
      padding: 9px 13px;
      font-size: 1.03rem;
      line-height: 1.6;
      letter-spacing: 0.01em;
      color: #eef4ff;
      overflow-x: auto;
      font-variant-numeric: lining-nums;
      font-feature-settings: "kern" 1, "liga" 1;
    }
    .eq-code.raw-code {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.84rem;
      line-height: 1.45;
      border-left-color: #3b4f8c;
      color: #cfe0ff;
    }
    .math-pretty {
      font-family: var(--font-math);
      font-size: 1.04rem;
      line-height: 1.62;
      letter-spacing: 0.01em;
      background: linear-gradient(180deg, rgba(13, 21, 46, 0.94), rgba(9, 14, 29, 0.98));
      border: 1px solid #2b3a70;
      border-left: 3px solid var(--accent);
      border-radius: 9px;
      padding: 8px 12px;
      color: #eef4ff;
      overflow-x: auto;
      font-variant-numeric: lining-nums;
      font-feature-settings: "kern" 1, "liga" 1;
    }
    .math-pretty.compact { padding: 6px 10px; font-size: 0.97rem; line-height: 1.5; margin: 5px 0; }
    .math-line + .math-line { margin-top: 3px; padding-top: 3px; border-top: 1px dashed rgba(148, 163, 184, 0.16); }
    .math-inline { font-family: var(--font-math); font-size: 1.03em; color: #e2ecff; }
    .math-pretty .m-var, .math-inline .m-var { font-style: italic; color: #f8fafc; }
    .math-pretty .m-fn, .math-inline .m-fn { font-style: normal; color: #93c5fd; font-weight: 600; }
    .math-pretty .m-op, .math-inline .m-op { color: #7dd3fc; padding: 0 2px; }
    .math-pretty .m-rel, .math-inline .m-rel { color: var(--accent); font-weight: 600; padding: 0 4px; }
    .math-pretty .m-set, .math-inline .m-set { color: #c4b5fd; font-weight: 600; font-style: normal; }
    .math-pretty .m-thm, .math-inline .m-thm { color: #a5b4fc; font-size: 0.84em; font-family: system-ui, -apple-system, sans-serif; margin-right: 6px; }
    .math-pretty sup, .math-pretty sub, .math-inline sup, .math-inline sub { font-size: 0.72em; line-height: 0; color: #bae6fd; }
    .math-pretty .m-frac { display: inline-flex; flex-direction: column; align-items: center; vertical-align: middle; margin: 0 3px; line-height: 1.08; font-size: 0.84em; }
    .math-pretty .m-frac > .m-num { border-bottom: 1px solid #93c5fd; padding: 0 3px 1px; }
    .math-pretty .m-frac > .m-den { padding: 1px 3px 0; }
    .math-pretty .m-sqrt, .math-inline .m-sqrt { color: #7dd3fc; font-weight: 600; }
    .math-pretty .m-rad, .math-inline .m-rad { border-top: 1px solid #7dd3fc; padding: 0 3px 0 2px; margin-left: 1px; }
    .badge {
      display: inline-block;
      font-size: 0.71rem;
      font-weight: 700;
      padding: 2px 8px;
      border-radius: 999px;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }
    .b-verified { background: rgba(52, 211, 153, 0.16); color: var(--green); border: 1px solid rgba(52, 211, 153, 0.35); }
    .b-partial { background: rgba(251, 191, 36, 0.16); color: var(--amber); border: 1px solid rgba(251, 191, 36, 0.35); }
    .b-rejected { background: rgba(248, 113, 113, 0.16); color: var(--red); border: 1px solid rgba(248, 113, 113, 0.35); }
    .b-unsolved { background: rgba(154, 167, 209, 0.16); color: var(--muted); border: 1px solid rgba(154, 167, 209, 0.3); }
    .b-winner { background: rgba(94, 234, 212, 0.18); color: var(--accent); border: 1px solid rgba(94, 234, 212, 0.45); }
    .b-novel { background: rgba(192, 132, 252, 0.2); color: var(--purple); border: 1px solid rgba(192, 132, 252, 0.45); font-size: 0.78rem; }
    .style-pills { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; }
    .sp-pill {
      display: inline-block;
      font-size: 0.69rem;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 999px;
      background: rgba(148, 163, 184, 0.14);
      border: 1px solid rgba(148, 163, 184, 0.28);
      color: var(--text);
    }
    .sp-form { border-color: rgba(52, 211, 153, 0.45); color: var(--green); }
    .sp-creative { border-color: rgba(192, 132, 252, 0.45); color: var(--purple); }
    .sp-moves { border-color: rgba(56, 189, 248, 0.45); color: #7dd3fc; }
    .sp-pace { border-color: rgba(251, 191, 36, 0.45); color: var(--amber); }
    .sp-bold { border-color: rgba(244, 114, 182, 0.5); color: #f472b6; }

    .debate-box {
      background: #0e162e;
      border-left: 3px solid var(--accent);
      border-radius: 8px;
      padding: 10px 12px;
      margin: 10px 0;
      font-size: 0.87rem;
    }
    .debate-box ul { margin: 6px 0 0; padding-left: 18px; }
    .sub-row {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      margin-top: 8px;
    }
    .sub-head {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }
    details { margin-top: 8px; }
    summary { cursor: pointer; color: var(--blue); font-size: 0.84rem; font-weight: 600; }
    .step-item { border-left: 2px solid var(--border); padding-left: 10px; margin: 8px 0; font-size: 0.82rem; }
    .step-meta { color: var(--muted); font-size: 0.77rem; }
    .evidence-line { color: #a7f3d0; font-size: 0.78rem; }
    .mind-debate-box {
      margin: 5px 0;
      padding: 6px 8px;
      border-radius: 8px;
      background: rgba(15, 23, 42, 0.75);
      border: 1px solid #2b3a6d;
      font-size: 0.76rem;
    }
    .mind-line { margin: 2px 0; }
    .mind-self { color: #e0f2fe; font-weight: 600; }
    .mind-what { color: #67e8f9; }
    .mind-whom { color: #fcd34d; }
    .mind-why { color: #c4b5fd; }
    .mind-main { color: #34d399; font-weight: 600; }
    .solve-form, .search-bar { display: flex; flex-wrap: wrap; gap: 8px; }
    .solve-form input, .search-bar input { flex: 1 1 240px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
    th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-size: 0.76rem; text-transform: uppercase; }
    .toast {
      display: none;
      margin-bottom: 12px;
      padding: 10px 14px;
      border-radius: 10px;
      background: #102a38;
      border: 1px solid var(--accent);
      font-size: 0.86rem;
    }
    .toast.show { display: block; }
    @keyframes mwFloat { 0%, 100% { transform: translateY(0px); } 50% { transform: translateY(-4px); } }
    @keyframes mwSpinSlow { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
    @keyframes mwPulse { 0%, 100% { opacity: 0.72; } 50% { opacity: 1; } }
    @keyframes mwShake { 0%, 100% { transform: translateX(0); } 25% { transform: translateX(-4px); } 75% { transform: translateX(4px); } }
    .quiz-grid { display: grid; grid-template-columns: 290px 1fr; gap: 14px; align-items: stretch; }
    @media (max-width: 820px) { .quiz-grid { grid-template-columns: 1fr; } }
    .bot-stage-box {
      border: 1px solid rgba(99, 102, 241, 0.35);
      border-radius: 12px;
      padding: 10px 12px;
      background: radial-gradient(circle at 50% 25%, rgba(56, 189, 248, 0.12), rgba(15, 23, 42, 0.72));
      display: flex;
      flex-direction: column;
      align-items: center;
      text-align: center;
      gap: 6px;
    }
    .bot-svg-wrap { width: 148px; height: 128px; display: flex; align-items: center; justify-content: center; }
    .bot-mood-idle .bot-body { animation: mwFloat 3.4s ease-in-out infinite; }
    .bot-mood-thinking .bot-ring { animation: mwSpinSlow 1.6s linear infinite; transform-origin: 80px 64px; }
    .bot-mood-thinking .bot-core { animation: mwPulse 0.7s ease-in-out infinite; }
    .bot-mood-solved .bot-body { animation: mwFloat 1.1s ease-in-out 2; }
    .bot-mood-stumped .bot-body { animation: mwShake 0.45s ease-in-out 2; }
    .subrung-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 195px), 1fr)); gap: 8px; margin-bottom: 12px; }
    .fleet-stats-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 5px; margin-bottom: 7px; min-width: 0; }
    .fleet-node-card, #fleetNodesGrid > *, #clusterWorkersGrid > *, #fleetControlBox, #proofClusterBox, .engine-deck {
      min-width: 0;
      max-width: 100%;
      box-sizing: border-box;
    }
    .fleet-node-card {
      width: 100%;
      overflow: hidden;
      word-break: break-word;
    }
    .fleet-line-clip {
      display: block;
      max-width: 100%;
      min-width: 0;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .fleet-sliders-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
      font-size: 0.75rem;
      min-width: 0;
    }
    .fleet-sliders-grid label { min-width: 0; }
    .fleet-sliders-grid input[type=range] { width: 100%; min-width: 0; max-width: 100%; box-sizing: border-box; }
    html, body { max-width: 100%; overflow-x: hidden; }
    @media (max-width: 680px) {
      .wrap { padding: 10px 8px 28px; max-width: 100%; overflow-x: hidden; }
      header, .engine-top, .sub-head { flex-direction: column; align-items: stretch; gap: 8px; }
      .sliders { width: 100%; gap: 8px; }
      .slider-item { width: 100%; justify-content: space-between; }
      .slider-item input[type=range] { flex: 1; max-width: 170px; }
      .two-col, .live-strip, #fleetNodesGrid, #clusterWorkersGrid, #msPrizesGrid, #symbiosisBanner {
        grid-template-columns: minmax(0, 1fr) !important;
      }
      .fleet-stats-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .fleet-sliders-grid { grid-template-columns: minmax(0, 1fr); gap: 6px; }
      .fleet-node-card select { width: 100%; max-width: 100%; box-sizing: border-box; }
      #universalKeyInput { min-width: 0 !important; width: 100%; flex: 1 1 100%; }
      .card, .engine-deck, #proofClusterBox, #fleetControlBox { padding: 10px 9px; }
      .scoreboard { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .tabs { gap: 5px; }
      button.small { padding: 6px 8px; font-size: 0.74rem; max-width: 100%; }
      table { display: block; overflow-x: auto; white-space: nowrap; }
    }
  </style>
</head>
<body>
<div class="container">
  <header>
    <div class="brand">
      <h1><span id="brandTitle">Math Whiz Game Node</span> <span class="badge b-winner" id="dayBadge">Today</span></h1>
      <p id="brandSub">Continuous Self-Evolving Math Bot • Priority Interrupts • Novelty Trophy Shelf &amp; Swarm Debate</p>
    </div>
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <button class="small" id="toggleArchiveBtn" style="display:none;" onclick="togglePastStuff(this)">Show Past Stages (1–8)</button>
      <div class="auth-box" id="authBox" style="display:none;">
        <input id="tokenInput" type="password" placeholder="Node Access Token" />
        <button class="small" onclick="saveToken()">Set Token</button>
      </div>
    </div>
  </header>

  <div id="toast" class="toast"></div>

  <!-- Interactive Quiz the Bot Arena + Evolving Bot SVG & Auto-Stumper Feed -->
  <div class="card" id="quizArenaCard" style="margin-bottom:16px;padding:14px 16px;border-color:rgba(56,189,248,0.38);">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
      <div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <h2 style="margin:0;font-size:1.08rem;">Quiz &amp; Stump the Bot Arena</h2>
          <span class="badge b-winner" id="botLevelBadge">Bot Lv --</span>
          <span class="badge b-verified" id="botMoodBadge">IDLE</span>
        </div>
        <div class="step-meta" id="quizArenaSub">Watch your Math Bot visibly evolve across Stages 1–9, quiz it on any problem, or pit bots against fresh SymPy stumpers.</div>
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
        <span class="badge" id="quizScoreBadge">Quizzes 0 • Passed 0 • Stumped 0 • Streak 0</span>
        <button class="small amber" type="button" onclick="triggerStumperDuelUI(this)">Run Stumper Duel Now</button>
      </div>
    </div>
    <div class="quiz-grid">
      <div class="bot-stage-box bot-mood-idle" id="botStageBox">
        <div class="bot-svg-wrap" id="botAvatarSvg"></div>
        <div style="font-weight:700;font-size:0.88rem;" id="botEvolutionTitle">Stage -- • Initializing</div>
        <div class="step-meta" style="font-size:0.74rem;" id="botEvolutionSpec">Waiting for telemetry...</div>
        <div id="autoStumperStrip" style="width:100%;margin-top:4px;padding-top:6px;border-top:1px solid rgba(255,255,255,0.08);text-align:left;font-size:0.74rem;">
          <div class="step-meta">Auto-Stumper Bot Duels run ~every 10 Auto-Pilot cycles.</div>
        </div>
      </div>
      <div style="display:flex;flex-direction:column;gap:8px;">
        <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
          <select id="quizLevelSelect" style="padding:6px 8px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);">
            <option value="auto">Deal: Mixed Level</option>
            <option value="stumper">Deal: Latest Auto-Stumper</option>
            <option value="1">Level 1 • Radicals</option>
            <option value="2">Level 2 • Extraneous Trap</option>
            <option value="3">Level 3 • Coupled System</option>
            <option value="4">Level 4 • AIME Prose</option>
            <option value="5">Level 5 • SymPy Stumper</option>
            <option value="6">Level 6 • Olympiad Word</option>
            <option value="7">Level 7 • Lean 4 AM-GM</option>
            <option value="8">Level 8 • Lean 4 Trig</option>
            <option value="9">Level 9 • Trap Rejection</option>
          </select>
          <button class="small" type="button" onclick="dealQuizProblemUI(this)">Deal Problem</button>
          <select id="quizModeSelect" style="padding:6px 8px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);">
            <option value="equation">Equation / System</option>
            <option value="english">English Word Problem</option>
            <option value="lean">Lean 4 Mathlib Theorem</option>
          </select>
          <input id="quizExpectedInput" placeholder="Expected answer (optional, e.g. 13 or REJECTED)" style="flex:1;min-width:170px;padding:6px 8px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);" />
          <label class="step-meta" style="display:flex;align-items:center;gap:4px;font-size:0.78rem;"><input type="checkbox" id="quizChallengeLlm" /> Race Active LLM</label>
          <button class="emerald" type="button" onclick="runQuizUI(this)">Quiz Bot!</button>
        </div>
        <textarea id="quizPromptInput" rows="3" placeholder="Enter an equation (sqrt(x + 3) + sqrt(2*x - 1) = 9), English competition problem, or Lean 4 theorem (`:= by sorry`)..." style="width:100%;padding:8px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);font-family:ui-monospace,monospace;font-size:0.82rem;">sqrt(x + 3) + sqrt(2*x - 1) = 9</textarea>
        <div id="quizHintMeta" class="step-meta" style="font-size:0.76rem;">Tip: Click <strong>Deal Problem</strong> to sample a level challenge or Auto-Stumper, or try to stump the bot with your own!</div>
        <div id="quizResultBox"></div>
      </div>
    </div>
  </div>

  <!-- Live Symbiosis Telemetry: MathBot Self & ScienceBot Bridge -->
  <div id="symbiosisBanner" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:10px;margin-bottom:14px;"></div>

  <!-- Live Game Scoreboard -->
  <div class="scoreboard" id="statsGrid"></div>

  <!-- 3D Spinning Millennium & Frontier Ascent Spire (Plugged into LocalGravity Hub) -->
  <details id="mathAscentDetails" open style="margin:0 0 14px;padding:9px 12px;border-radius:12px;background:rgba(7,12,26,0.82);border:1px solid rgba(168,85,247,0.42);">
    <summary style="cursor:pointer;font-weight:700;color:#c084fc;font-size:0.86rem;user-select:none;">🌌 3D Millennium Prize &amp; 4-Brain Ascent Spire (Spin · Click Any Target for Cover Dossier)</summary>
    <div id="mathAscent3DMount" style="margin-top:8px;"></div>
  </details>

  <!-- Auto-Pilot & Parallel Processing Controls -->
  <div class="engine-deck">
    <div class="engine-top">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <button id="autopilotBtn" class="emerald" onclick="toggleAutoPilot(this)">Auto-Pilot: ON</button>
        <span class="step-meta" id="engineStatusMeta">Starting coordinator...</span>
      </div>
      <div id="engineFocusBanner" class="step-meta" style="width:100%;margin-top:4px;display:flex;gap:8px;align-items:center;flex-wrap:wrap;"></div>
      <div class="sliders">
        <div class="slider-item">
          <label for="workerSlider">Parallel Workers: <strong id="workerVal">2</strong></label>
          <input id="workerSlider" type="range" min="1" max="8" value="2" oninput="document.getElementById('workerVal').textContent=this.value" onchange="applyEngineConfig()" />
        </div>
        <div class="slider-item">
          <label for="threadSlider">Fine-Tune Threads: <strong id="threadVal">4</strong></label>
          <input id="threadSlider" type="range" min="1" max="12" value="4" oninput="document.getElementById('threadVal').textContent=this.value" onchange="applyEngineConfig()" />
        </div>
      </div>
    </div>
    <div class="cooldown-strip" id="cooldownStrip">
      <div class="cd-pill">
        <div class="cd-label" id="sleepCooldownLabel">Next Stage-5 Test / Auto-Sleep</div>
        <div class="cd-val" id="sleepCooldownVal">--</div>
        <div class="cd-sub" id="sleepCooldownSub">Tests Pure-NN (1.0) + Rotating Unseen + Tiers every 15m</div>
      </div>
      <div class="cd-pill">
        <div class="cd-label" id="sleepTracesLabel">Lessons Until Auto-Sleep</div>
        <div class="cd-val" id="sleepTracesVal">--</div>
        <div class="cd-sub" id="sleepTracesSub">Accumulated unlearned traces</div>
      </div>
      <div class="cd-pill">
        <div class="cd-label">Engine Uptime</div>
        <div class="cd-val" id="engineUptimeVal">--</div>
        <div class="cd-sub" id="lastLearnNoteSub">Continuous Auto-Pilot</div>
      </div>
    </div>
    <div id="learningProgressWrap" style="display:none;"></div>
    <div id="rookieTelemetryStrip" style="display:none;margin-top:8px;"></div>
    <div id="proofClusterBox" style="margin-top:10px;padding:10px 12px;border-radius:10px;border:1px solid rgba(56,189,248,0.35);background:linear-gradient(135deg,rgba(14,165,233,0.09),rgba(139,92,246,0.08));">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <strong style="font-size:0.9rem;">⚡ 4-Worker Cooperative Proof Cluster</strong>
          <span class="badge b-verified" id="clusterModeBadge">CLUSTER: ON</span>
          <span class="step-meta" id="clusterStatsMeta">Proved: 0 • Helper Lemmas Verified: 0</span>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button id="clusterToggleBtn" class="small emerald" type="button" onclick="toggleClusterProverUI(this)">Cluster Mode: ON</button>
          <button id="clusterRunNowBtn" class="small amber" type="button" onclick="runClusterProverNowUI(this)">⚡ Attack Hardest Theorem (4W)</button>
        </div>
      </div>
      <div class="step-meta" id="clusterTargetLine" style="margin-top:6px;font-size:0.79rem;">All 4 lanes team up on ONE hard Lean 4 theorem: W1 Direct Neural • W2 Subgoal A • W3 Subgoal B + Scout • W4 Recombiner.</div>
      <div id="clusterWorkersGrid" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,175px),1fr));gap:6px;margin-top:8px;"></div>
      <div id="clusterRelayFeed" style="margin-top:7px;padding:6px 8px;border-radius:8px;border:1px solid rgba(255,255,255,0.07);background:rgba(9,14,29,0.42);font-size:0.72rem;display:none;"></div>
    </div>
    <div id="fleetControlBox" style="margin-top:10px;padding:10px 12px;border-radius:10px;border:1px solid rgba(52,211,153,0.35);background:linear-gradient(135deg,rgba(16,185,129,0.08),rgba(30,41,59,0.52));">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <strong style="font-size:0.9rem;">🖥️ Multi-PC Fleet Worker Control</strong>
          <span class="badge b-verified" id="fleetSummaryBadge">Scanning PCs...</span>
          <span class="step-meta" id="fleetKeyHintMeta">Universal Key: checking...</span>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;width:100%;max-width:620px;">
          <input id="universalKeyInput" type="password" placeholder="Universal Key for ALL PCs (min 8 chars)" style="padding:5px 8px;border-radius:7px;border:1px solid var(--border);background:var(--surface2);color:var(--text);font-size:0.78rem;flex:1 1 180px;min-width:0;" />
          <button class="small emerald" type="button" onclick="syncUniversalKeyUI(this)">🔑 Sync Key to All PCs</button>
          <button class="small purple" type="button" onclick="enableRivalDivergenceUI(this)" title="Same codebase, but distinct fighting styles + independent PyTorch brains so both PCs genuinely challenge each other in PvP">⚔️ Rival Duel Mode</button>
          <button class="small" type="button" onclick="loadFleetWorkers(true)">Refresh PCs</button>
        </div>
      </div>
      <div id="fleetNodesGrid" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,275px),1fr));gap:8px;">
        <div class="step-meta">Loading local + LAN/Tailscale MathWhiz computers...</div>
      </div>
    </div>
    <div class="live-strip">
      <div class="feed-box" id="activeWorkersBox"><div class="step-meta">Workers idle</div></div>
      <div class="feed-box" id="recentFeedBox"><div class="step-meta">Waiting for live events...</div></div>
    </div>
  </div>

  <!-- Post-Stage-8 Hero: The Struggle to the Millennium Prize (centerpiece once Stage 8 is verified) -->
  <div class="card" id="millenniumStruggleCard" style="display:none;margin-bottom:16px;padding:16px;border-color:rgba(94,234,212,0.45);background:linear-gradient(180deg,rgba(13,148,136,0.10),rgba(15,23,42,0.65));">
    <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
      <div style="max-width:740px;">
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:4px;">
          <h2 style="margin:0;font-size:1.15rem;">The Struggle to the Millennium Prize</h2>
          <span class="badge b-winner" id="msLevel9Badge">LEVEL 9 GRIND</span>
          <span class="badge b-partial" id="msSolvedBadge">0 / 6 MILLENNIUM SOLVED</span>
          <span class="badge b-winner" id="msBridgeBadge">Bridge Packs: -- / --</span>
        </div>
        <div class="step-meta" id="msHeadlineText" style="font-size:0.86rem;color:var(--text);">
          Stages 1–8 build curriculum is complete. Below is the real unsolved frontier across the 6 Millennium problems: what domain lemmas are proved vs. the mathematical barriers still unsolved.
        </div>
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        <button class="small primary" type="button" onclick="loadStage9PackUI(this)">Load Stage 9 + Open Packs</button>
        <button class="small emerald" type="button" onclick="loadCompetitionMixUI(this)">Load Competition Mix</button>
        <button class="small emerald" type="button" onclick="loadGeometryPackUI(this)">Load Geometry v6</button>
        <button class="small emerald" type="button" onclick="loadGeometryV7PackUI(this)">Load Geometry v7</button>
        <button class="small emerald" type="button" onclick="loadDefiPackUI(this)">Load DeFi v1</button>
        <button class="small amber" type="button" onclick="runGeometryBatteryUI(this)">Run Geometry Battery</button>
        <button class="small purple" type="button" onclick="runOlympiadBatteryUI(this)">Run Olympiad Battery</button>
        <button class="small amber" type="button" onclick="runDefiBatteryUI(this)">Run DeFi Bounty Lab</button>
        <button class="small emerald" type="button" onclick="loadStage8PackUI(this)">Load Bridge &amp; Domain Packs</button>
        <button class="small amber" type="button" onclick="runStage8DrillUI(this)">Attack Next Batch</button>
        <button class="small purple" type="button" onclick="runStage8GenerateUI(this)">Generate Conjectures</button>
        <button class="small" type="button" onclick="runLlmBenchmarkUI(this)">Run LLM Benchmark</button>
        <button class="small" type="button" onclick="exportLlmBundle(this)">Export SFT/DPO</button>
        <button class="small" type="button" onclick="openStage8TrackE()">Open Workbench</button>
      </div>
    </div>

    <div style="margin-bottom:12px;">
      <div style="display:flex;justify-content:space-between;font-size:0.81rem;margin-bottom:4px;flex-wrap:wrap;gap:6px;">
        <span id="msProgressLabel"><strong>Bridge &amp; External Domain Problem Sets:</strong> -- / -- proved</span>
        <span id="msSubMeta" style="color:var(--accent);font-weight:600;">--</span>
      </div>
      <div style="height:12px;background:rgba(255,255,255,0.08);border-radius:999px;overflow:hidden;border:1px solid rgba(255,255,255,0.12);">
        <div id="msProgressBarFill" style="height:100%;width:0%;background:linear-gradient(90deg,#0d9488,var(--accent),#60a5fa);transition:width 0.35s;"></div>
      </div>
    </div>

    <div id="msSubLevelsRow" class="subrung-grid"></div>
    <div id="llmBenchmarkStrip" style="margin-bottom:12px;"></div>
    <div id="msHarvestStrip" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px;margin-bottom:12px;"></div>
    <div id="msLevel9Strip" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px;margin-bottom:12px;"></div>

    <div id="msCapabilitiesRow" style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:12px;"></div>

    <div id="msPrizesGrid" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:10px;margin-bottom:14px;"></div>

    <div style="border:1px solid var(--border);border-radius:10px;padding:10px 12px;background:rgba(9,14,29,0.55);">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
        <strong>Active Level 9 &amp; Millennium-Bridge Queue</strong>
        <div style="display:flex;gap:5px;flex-wrap:wrap;">
          <button class="small primary" id="msFiltAll" onclick="setMsFilter('ALL')">All</button>
          <button class="small" id="msFiltQueued" onclick="setMsFilter('QUEUED')">Queued</button>
          <button class="small" id="msFiltGrad_v4" onclick="setMsFilter('GRAD_V4')">Grad v4</button>
          <button class="small" id="msFiltOpen_v5" onclick="setMsFilter('OPEN_V5')">Open Conj v5</button>
          <button class="small" id="msFiltComp9" onclick="setMsFilter('COMP9')">Comp Mix</button>
          <button class="small" id="msFiltGeom_v6" onclick="setMsFilter('GEOM_V6')">Geom v6</button>
          <button class="small" id="msFiltGeom_v7" onclick="setMsFilter('GEOM_V7')">Geom v7</button>
          <button class="small" id="msFiltDefi_v1" onclick="setMsFilter('DEFI_V1')">DeFi v1</button>
          <button class="small" id="msFiltLlm" onclick="setMsFilter('LLM')">Active LLM</button>
          <button class="small" id="msFiltBlind" onclick="setMsFilter('BLIND')">Blind Comp</button>
          <button class="small" id="msFiltDeferred" onclick="setMsFilter('DEFERRED')">Deferred / Errors</button>
          <button class="small" id="msFiltProved" onclick="setMsFilter('PROVED')">✓ Proved</button>
        </div>
      </div>
      <div id="msQueueList"></div>
    </div>
  </div>

  <!-- Two-Way LAN & Tailscale Peer Knowledge Sync -->
  <div class="card" id="peerSyncCard" style="margin-bottom:16px;padding:14px 16px;border-color:rgba(96,165,250,0.42);">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
      <div>
        <h2 style="margin:0;font-size:1.05rem;">LAN &amp; Tailscale Peer Knowledge Sync (24/7 60W Node ↔ Network PC)</h2>
        <div class="step-meta" id="peerSyncMeta">Checking LAN / Tailscale nodes, NAS path, &amp; DB lineage...</div>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="small" onclick="savePeerConfigUI(this)">Save Peer Settings</button>
        <button class="small emerald" onclick="reflectMakeupNowUI(this)">Reflect Makeup + Piping Now</button>
        <button class="small primary" onclick="syncPeersNowUI(this)">Sync Knowledge + Brain Now</button>
      </div>
    </div>
    <div id="peerSyncInfo" style="font-size:0.88rem;margin-bottom:10px;line-height:1.5;"></div>
    <div id="peerMakeupBox" style="font-size:0.85rem;margin-bottom:10px;padding:8px 10px;border-radius:8px;border:1px solid var(--border);background:rgba(255,255,255,0.02);line-height:1.45;"></div>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px;font-size:0.86rem;">
      <label style="display:flex;flex-direction:column;gap:4px;">
        <span style="color:var(--muted);">Peer URLs (comma-separated, optional if Discovery/Tailscale enabled)</span>
        <input id="peerUrlsInput" type="text" placeholder="http://192.168.1.201:8765, http://100.x.x.x:8765" style="padding:6px 8px;border-radius:6px;border:1px solid var(--border);background:var(--surface-2);color:var(--text);" />
      </label>
      <label style="display:flex;flex-direction:column;gap:4px;">
        <span style="color:var(--muted);">Knowledge Sync Interval (seconds, 86400 = once/day)</span>
        <input id="peerIntervalInput" type="number" min="30" max="172800" value="86400" style="padding:6px 8px;border-radius:6px;border:1px solid var(--border);background:var(--surface-2);color:var(--text);" />
      </label>
      <label style="display:flex;flex-direction:column;gap:4px;">
        <span style="color:var(--muted);">Makeup &amp; Piping Sync Interval (seconds)</span>
        <input id="peerMakeupIntervalInput" type="number" min="15" max="86400" value="60" style="padding:6px 8px;border-radius:6px;border:1px solid var(--border);background:var(--surface-2);color:var(--text);" />
      </label>
    </div>
    <div style="display:flex;gap:14px;flex-wrap:wrap;margin-top:8px;font-size:0.86rem;">
      <label><input id="peerEnabledChk" type="checkbox" checked /> Auto Sync Enabled</label>
      <label><input id="peerDiscoveryChk" type="checkbox" checked /> LAN UDP Auto-Discovery</label>
      <label><input id="peerTailscaleChk" type="checkbox" checked /> Tailscale Mesh Discovery</label>
      <label><input id="peerBrainChk" type="checkbox" checked /> Exchange Stronger Neural Brain</label>
      <label><input id="peerMakeupChk" type="checkbox" checked /> Auto-Reflect Code Makeup &amp; Piping</label>
      <label><input id="peerAutoReloadChk" type="checkbox" checked /> Auto-Reload on Code Update</label>
    </div>
  </div>

  <!-- 8-Stage Mathematical Evolution Ladder toward Millennium-Prize Worthiness -->
  <div class="card" id="evolutionCard" data-past="1" style="margin-bottom:16px;padding:14px 16px;">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
      <div>
        <h2 style="margin:0;font-size:1.08rem;">Evolution Toward Millennium-Prize Worthiness</h2>
        <div class="step-meta" id="evolutionSubMeta">Evaluating current mathematical mastery stage...</div>
      </div>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <span class="badge b-winner" id="evolutionStageBadge">Stage -- / 8</span>
        <button class="small purple" onclick="runGradExam(this, 3)">Run Grad Qual (Stage 3)</button>
        <button class="small emerald" onclick="runGradExam(this, 4)">Run Mathlib Qual (Stage 4)</button>
        <button class="small amber" onclick="runGradExam(this, 7)">Run Frontier Qual (Stage 7)</button>
        <button class="small purple" onclick="runStage8ReadinessExamUI(this)">Stage 8 Readiness Exam</button>
        <button class="small" onclick="runExternalBenchmark(this)">Run Held-Out Benchmark</button>
        <button class="small" onclick="exportLlmBundle(this)">Export LLM + LoRA</button>
        <button class="small" onclick="sendInterrupt('finetune', {epochs: 4, require_gatekeeper: true}, this, 'Running Sleep + Stage 5 Check (Pure-NN, Rotating Unseen, Tiers)...')">Run Stage 5 Check (Sleep)</button>
      </div>
    </div>
    <div style="background:rgba(255,255,255,0.08);height:10px;border-radius:999px;overflow:hidden;margin-bottom:10px;">
      <div id="evolutionBarFill" style="height:100%;width:0%;background:linear-gradient(90deg,var(--emerald),var(--accent));transition:width 0.35s;"></div>
    </div>
    <div id="evolutionGrid" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:8px;font-size:0.84rem;"></div>
  </div>

  <!-- Stage 8 Deep Readiness Spread, Data Checklist & Time-to-Pass Telemetry (triggers automatically at Stage >= 7) -->
  <div class="card" id="level8SpreadCard" data-past="1" style="margin-bottom:16px;padding:16px;border-color:rgba(99,102,241,0.5);background:linear-gradient(180deg,rgba(99,102,241,0.08),rgba(15,23,42,0.45));display:none;">
    <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:10px;margin-bottom:10px;">
      <div style="max-width:740px;">
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:4px;">
          <h2 style="margin:0;font-size:1.1rem;">Level 8 Mastery &amp; Breakthrough Spread</h2>
          <span class="badge b-winner" id="l8TriggerBadge">TRIGGERED AT STAGE 7/8</span>
          <span class="badge" id="l8PrepBadge">Prep: --%</span>
          <span class="badge" id="l8GateBadge">External Gate: 0/1</span>
        </div>
        <div class="step-meta" id="l8WhatIsText" style="font-size:0.85rem;color:var(--text);"></div>
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        <button class="small emerald" type="button" onclick="openStage8TrackE()">Open Track E (.lean Queue)</button>
        <button class="small purple" type="button" onclick="runStage8ReadinessExamUI(this)">Run Stage 8 Readiness Exam</button>
        <button class="small amber" type="button" onclick="runStage8GenerateUI(this)">Generate Practice Conjectures</button>
      </div>
    </div>

    <!-- Dual-Stage Progress Bar (0-80% Corpus/Readiness Prep, 80-100% 1/1 External Breakthrough) -->
    <div style="margin-bottom:12px;">
      <div style="display:flex;justify-content:space-between;font-size:0.8rem;margin-bottom:4px;flex-wrap:wrap;gap:6px;">
        <span id="l8ProgressLabel"><strong>Stage 8 Progress:</strong> --% (Prep 0–80% + External Proof 80–100%)</span>
        <span id="l8HeadlineEta" style="color:var(--amber);font-weight:600;">--</span>
      </div>
      <div style="position:relative;height:14px;background:rgba(255,255,255,0.08);border-radius:999px;overflow:hidden;border:1px solid rgba(255,255,255,0.12);">
        <div id="l8PrepBarFill" style="position:absolute;left:0;top:0;height:100%;width:0%;background:linear-gradient(90deg,var(--emerald),var(--accent));transition:width 0.35s;"></div>
        <div id="l8GateBarFill" style="position:absolute;left:80%;top:0;height:100%;width:0%;background:linear-gradient(90deg,var(--amber),var(--emerald));transition:width 0.35s;"></div>
        <div title="80% Prep Readiness Cap — final 20% requires 1/1 External Open .lean Proof" style="position:absolute;left:80%;top:0;bottom:0;width:2px;background:rgba(255,255,255,0.45);"></div>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:0.74rem;color:var(--muted);margin-top:3px;">
        <span>0% Enter Stage 7</span>
        <span>80% Prep &amp; Distill Complete</span>
        <span>100% 1/1 External .lean Verified</span>
      </div>
    </div>

    <!-- 5 Required Pillars & Data Checklist -->
    <div id="l8PillarsGrid" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px;margin-bottom:12px;"></div>

    <!-- Bottom Spread: Live Corpus Stats + Track Bars vs Time-to-Pass & Pace -->
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;">
      <div style="border:1px solid var(--border);border-radius:10px;padding:10px 12px;background:rgba(255,255,255,0.02);">
        <div style="font-weight:700;font-size:0.9rem;margin-bottom:6px;">Training Data &amp; Track Mastery Metrics</div>
        <div id="l8DataStrip" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:6px;margin-bottom:10px;font-size:0.78rem;"></div>
        <div id="l8TrackBars" style="display:flex;flex-direction:column;gap:6px;"></div>
      </div>
      <div style="border:1px solid var(--border);border-radius:10px;padding:10px 12px;background:rgba(255,255,255,0.02);">
        <div style="font-weight:700;font-size:0.9rem;margin-bottom:6px;">How Long Level 8 Takes (Live Pace &amp; Horizons)</div>
        <div id="l8TimingStats" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:6px;margin-bottom:10px;font-size:0.78rem;"></div>
        <div id="l8HorizonsTable" style="font-size:0.79rem;"></div>
      </div>
    </div>
  </div>

  <!-- Lesson Progression & Between-Lesson Steering -->
  <div class="card" id="progressCard" data-past="1" style="margin-bottom:16px;padding:14px 16px;">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
      <h2 style="margin:0;font-size:1.05rem;">Lesson Progression &amp; Mastery Ratchet</h2>
      <span class="step-meta" id="curriculumFocusMeta">Waiting for coordinator telemetry...</span>
    </div>
    <div id="masteryTiersBox" class="step-meta" style="margin-bottom:8px;">Loading unlocked difficulty tiers...</div>
    <div id="betweenLessonBox" class="step-meta" style="margin-bottom:10px;">Loading between-lesson yield...</div>
    <div id="checkpointHistoryBox" class="step-meta">Loading checkpoint trajectory...</div>
  </div>

  <!-- Interrupt Action Deck + Quick Equation Drop -->
  <div class="control-deck">
    <div class="actions">
      <button class="primary" data-past="1" onclick="sendInterrupt('hunt', {count: 5}, this, 'Looking for hard equations...')">Look for Equations</button>
      <button class="emerald" data-past="1" onclick="sendInterrupt('work', {limit: 6, max_cycles: 14}, this, 'Working on queued equations...')">Work on Equations</button>
      <button class="purple" data-past="1" onclick="sendInterrupt('brainstorm', {count: 4, auto_finetune: false}, this, 'Brainstorm Mode running...')">Brainstorm Mode</button>
      <button class="amber" onclick="sendInterrupt('refine', {limit: 2}, this, 'Synthesizing bridge drills from misses...')">Refine Drills</button>
      <button class="primary" data-past="1" onclick="sendInterrupt('physics', {count: 4, auto_finetune: false}, this, 'Solving Physics batch...')">Physics</button>
      <button class="emerald" data-past="1" onclick="sendInterrupt('theorems', {count: 6, auto_finetune: false, export_jsonl: true}, this, 'Running Rung 2 Theorem Prover...')">Theorems (Rung 2)</button>
      <button class="purple" data-past="1" onclick="sendInterrupt('rung3', {count: 6, auto_finetune: false, export_jsonl: true}, this, 'Running Rung 3 + Lean 4...')">Rung 3 + Lean 4</button>
      <button class="emerald" data-past="1" onclick="sendInterrupt('grad', {count: 6, export_jsonl: true}, this, 'Running Stage 3/4 Grad + Mathlib...')">Grad + Mathlib (Stage 4)</button>
      <button class="amber" onclick="sendInterrupt('frontier', {count: 5, export_jsonl: true}, this, 'Running Stage 7 Frontier Reductions (NS, Riemann, YM, P/NP, BSD)...')">Frontier Attack</button>
      <button class="small" onclick="exportTheorems(this)">Export FT JSONL</button>
      <button class="amber" data-past="1" onclick="downloadAllSwarm(this)">Download All</button>
      <button data-past="1" onclick="sendInterrupt('league_round', {challenge_count: 4}, this, 'Running Daily Debate Round...')">Run Daily Debate</button>
      <button class="small" onclick="refreshAll()">Refresh</button>
    </div>
    <div class="sync-group" data-past="1">
      <strong style="font-size:0.83rem;color:var(--accent);">Sync with Swarm:</strong>
      <button class="small" onclick="sendInterrupt('swarm_sync', {mode: 'think'}, this, 'Syncing Swarm Level 1 (Think Only)...')">Level 1: Seeing the Think</button>
      <button class="small purple" onclick="sendInterrupt('swarm_sync', {mode: 'full'}, this, 'Syncing Swarm Level 2 (Think + Answer)...')">Level 2: Think + Answer</button>
      <span class="sync-hint">Think-Only learns how to approach problems; Think + Answer also banks solved receipts.</span>
    </div>
    <div class="solve-form" data-past="1" style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border);">
      <input id="eqInput" value="sqrt(x + 3) + sqrt(2*x - 1) = 7" placeholder="Interrupt bot: drop an equation or system (use ; between equations)..." />
      <button class="primary" onclick="interruptSolve(this)">Interrupt &amp; Solve This</button>
    </div>
    <div class="solve-form" style="margin-top:8px;">
      <input id="engInput" value="The sum of two positive numbers is 12 and their difference is 4. What is their product?" placeholder="English Theorem / Inequality / Conjecture (auto-translated to formal Lean 4 + Mathlib)..." />
      <button class="small" onclick="previewTranslation(this)">Preview Formal</button>
      <button class="emerald" onclick="translateAndSolveUI(this)">Translate &amp; Solve English</button>
    </div>
    <div id="solveResult" style="margin-top:10px;"></div>
  </div>

  <!-- Trophy Shelf: Good Discoveries with Novelty Score + Submit to Competition -->
  <div class="card" id="discoveriesCard" data-past="1">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
      <div>
        <h2 style="margin:0;">Good Discoveries (Novelty Trophy Shelf)</h2>
        <div class="step-meta">Your bot's best verified solves ranked by Novelty Score (0–100). Judge if one is worthy and submit it straight into a live Competition Debate Match!</div>
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        <button class="small" onclick="setDiscoveryFilter('READY')">Ready to Judge</button>
        <button class="small" onclick="setDiscoveryFilter('SUBMITTED')">Submitted</button>
        <button class="small" onclick="setDiscoveryFilter('ALL')">All</button>
        <button class="small primary" id="sortRecentBtn" onclick="setDiscoverySort('recent')">Newest First</button>
        <button class="small" id="sortNoveltyBtn" onclick="setDiscoverySort('novelty')">Top Novelty</button>
      </div>
    </div>
    <div id="discoveriesList"></div>
  </div>

  <!-- Navigation Tabs -->
  <div class="tabs">
    <button class="tab-btn" id="frontierTabBtn" onclick="switchTab('frontier', this)">Level 9 Grind &amp; Frontier</button>
    <button class="tab-btn" id="learningTabBtn" onclick="switchTab('learning', this)">Training Data &amp; Fine-Tune</button>
    <button class="tab-btn active" id="arenaTabBtn" data-past="1" onclick="switchTab('arena', this)">Competition &amp; Debates</button>
    <button class="tab-btn" id="swarmTabBtn" data-past="1" onclick="switchTab('swarm', this)">Swarm Equations Lookup</button>
    <button class="tab-btn" id="queueTabBtn" data-past="1" onclick="switchTab('queue', this)">Working Queue</button>
    <button class="tab-btn" id="leaderboardTabBtn" data-past="1" onclick="switchTab('leaderboard', this)">Bot Elo Standings</button>
    <button class="tab-btn" id="pvpTabBtn" onclick="switchTab('pvp', this);loadPvpArena();">PvP Bot Arena</button>
  </div>

  <section id="tab-arena" class="panel active"></section>

  <section id="tab-learning" class="panel">
    <div class="two-col">
      <div class="card">
        <h2>Things We Have to Learn From</h2>
        <div class="step-meta" id="lessonMeta">Checking unlearned lessons...</div>
        <div class="learn-grid" id="learnGrid"></div>
      </div>
      <div class="card">
        <h2>Fine-Tune My Bot</h2>
        <div class="step-meta">Train your PyTorch MathBrain on unlearned breakthroughs &amp; traps, then gate against the Arena.</div>
        <div class="ft-grid">
          <div class="ft-field">
            <label for="ftEpochs">Epochs</label>
            <input id="ftEpochs" type="number" min="1" max="40" value="8" />
          </div>
          <div class="ft-field">
            <label for="ftLr">Learning Rate</label>
            <select id="ftLr">
              <option value="0.002">0.002 (Fast)</option>
              <option value="0.001" selected>0.001 (Balanced)</option>
              <option value="0.0005">0.0005 (Gentle)</option>
            </select>
          </div>
          <div class="ft-field">
            <label for="ftBlend">Neural Weight</label>
            <select id="ftBlend">
              <option value="">Auto (+0.05)</option>
              <option value="0.55">0.55</option>
              <option value="0.70">0.70</option>
              <option value="0.85">0.85</option>
            </select>
          </div>
          <div class="ft-field">
            <label><input id="ftGatekeeper" type="checkbox" checked /> Require Gatekeeper Pass</label>
            <button class="purple" style="width:100%;margin-top:4px;" onclick="fineTuneBot(this)">Fine-Tune Now</button>
          </div>
        </div>
        <div id="ftProgressBox" style="margin-top:10px;"></div>
        <div id="ftResult" class="step-meta" style="margin-top:8px;"></div>
      </div>
    </div>
  </section>

  <section id="tab-swarm" class="panel">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
        <h2 style="margin:0;">Swarm Equations Lookup</h2>
        <button class="amber small" onclick="downloadAllSwarm(this)">Download All Unseen</button>
      </div>
      <div class="search-bar">
        <input id="swarmSearch" placeholder="Filter by equation, bot name, radical, system..." oninput="loadSwarmLookup()" />
        <button class="small" onclick="loadSwarmLookup()">Search</button>
      </div>
      <div id="swarmList" style="margin-top:10px;"></div>
    </div>
  </section>

  <section id="tab-queue" class="panel"></section>
  <section id="tab-leaderboard" class="panel"></section>
  <section id="tab-pvp" class="panel">
    <div class="card" style="margin-bottom:16px;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:10px;">
        <div>
          <h2 style="margin:0;">Multiplayer PvP Math Bot Arena</h2>
          <div class="step-meta">Pit external AI bots head-to-head against Host SER5 across Algebra Roots (Gate-2 + Critic Bounties), Word Competition, and Lean 4 Mathlib Proofs.</div>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
          <a href="/api/pvp/starter-kit.zip" download="math-whiz-challenger-kit.zip" style="text-decoration:none;"><button class="emerald" type="button">Download Challenger Starter Kit (.zip)</button></a>
          <button class="small amber" onclick="runSer5PvpRoundUI(this)">Enter Host SER5 into Today's PvP</button>
          <button class="small purple" onclick="setPvpStageUI(this)">Mathbot Set Next Stage</button>
          <button class="small primary" onclick="learnPvpMatchesUI(this)">Learn From Competitions</button>
        </div>
      </div>
      <div class="two-col" style="margin-top:8px;">
        <div style="border:1px solid var(--border);border-radius:10px;padding:10px;background:rgba(255,255,255,0.02);">
          <strong>Register External Challenger Bot</strong>
          <div class="step-meta" style="margin-bottom:6px;">Anyone building with the Challenger Starter Kit or custom code can mint a per-bot <code>X-Bot-Key</code>.</div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
            <input id="pvpBotId" placeholder="bot-id (e.g. alpha-net)" style="padding:7px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);" />
            <input id="pvpBotName" placeholder="Display Name" style="padding:7px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);" />
            <input id="pvpBotAuthor" placeholder="Author / Handle" style="padding:7px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);" />
            <input id="pvpBotArch" placeholder="Architecture (e.g. PyTorch+Lean4)" style="padding:7px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);" />
          </div>
          <button class="small purple" style="margin-top:8px;" onclick="registerPvpBotUI(this)">Mint Challenger API Key</button>
          <div id="pvpRegOut" class="step-meta" style="margin-top:6px;"></div>
        </div>
        <div style="border:1px solid var(--border);border-radius:10px;padding:10px;background:rgba(255,255,255,0.02);">
          <strong>What's Inside the Starter Kit (.zip)</strong>
          <ul class="step-meta" style="margin:6px 0 0 18px;padding:0;line-height:1.45;">
            <li><code>bot/neural_net.py</code> + <code>bot/train_from_scratch.py</code> — fresh PyTorch policy/value net trained from zero</li>
            <li><code>bot/verifier_gate.py</code> + <code>bot/lean_solver.py</code> — 50-digit Gate-2 guard &amp; Mathlib starter</li>
            <li><code>ui/local_arena.py</code> + <code>ui/index.html</code> — complete Challenger Web Dashboard (port 8790)</li>
            <li><code>AI_BUILDER_GUIDE.md</code> — full blueprint so their AI coding suite can upgrade from Stage 0 -> 8</li>
          </ul>
        </div>
      </div>
    </div>
    <div class="card" style="margin-bottom:16px;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
        <h2 style="margin:0;">PvP Pairwise Elo Leaderboard</h2>
      </div>
      <div id="pvpLeaderboardBox"></div>
    </div>
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
        <h2 style="margin:0;">Live PvP Challenges &amp; Match Rulings</h2>
        <select id="pvpDivFilter" onchange="loadPvpArena()" style="padding:6px 10px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);">
          <option value="ALL">All Divisions</option>
          <option value="algebra_answers">Division 1: Algebra Roots</option>
          <option value="word_competition">Division 2: Word Competition</option>
          <option value="lean4_proof">Division 3: Lean 4 Mathlib</option>
        </select>
      </div>
      <div id="pvpChallengesBox"></div>
    </div>
  </section>

  <section id="tab-frontier" class="panel">
    <div class="card" id="stage8RoadmapCard" style="margin-bottom:16px;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <h2 style="margin:0;">Layer 8 Curriculum Roadmap &amp; Readiness Gate</h2>
            <span class="badge b-winner" id="s8Level9Tag">LEVEL 9 GRIND ACTIVE</span>
          </div>
          <div class="step-meta" id="s8StatusMeta">Loading Layer 8/9 mastery tracks, open-conjecture backlog, and external LLM status...</div>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button class="small purple" onclick="runStage8ReadinessExamUI(this)">Run Stage 8 Readiness Exam</button>
          <button class="small primary" onclick="loadStage9PackUI(this)">Load Stage 9 + Open Packs</button>
          <button class="small emerald" onclick="loadCompetitionMixUI(this)">Load Competition Mix</button>
          <button class="small emerald" onclick="loadGeometryPackUI(this)">Load Geometry v6</button>
          <button class="small emerald" onclick="loadGeometryV7PackUI(this)">Load Geometry v7</button>
          <button class="small emerald" onclick="loadDefiPackUI(this)">Load DeFi v1</button>
          <button class="small amber" onclick="runGeometryBatteryUI(this)">Run Geometry Battery</button>
          <button class="small purple" onclick="runOlympiadBatteryUI(this)">Run Olympiad Battery</button>
          <button class="small amber" onclick="runDefiBatteryUI(this)">Run DeFi Bounty Lab</button>
          <button class="small emerald" onclick="loadStage8PackUI(this)">Load Millennium-Bridge Pack</button>
          <button class="small" onclick="runStage8GenerateUI(this)">Generate Practice Conjectures</button>
          <button class="small amber" onclick="runStage8DrillUI(this)">Drill Next 2 Queue Targets</button>
        </div>
      </div>
      <div id="s8Level9Strip" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px;margin-bottom:10px;"></div>
      <div id="s8TracksGrid" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px;margin-bottom:10px;"></div>
      <div id="s8ExamResult" style="margin-bottom:10px;"></div>
      <details open style="margin-bottom:10px;">
        <summary style="cursor:pointer;font-weight:600;">Stage 8/9 Autonomous Target Queue &amp; Bulk .lean Enqueue</summary>
        <div style="margin-top:8px;display:flex;flex-direction:column;gap:8px;">
          <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
            <select id="s8EnqueueDomain" style="padding:7px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);">
              <option value="open_research">Other Open Research</option>
              <option value="euclidean_geometry">Euclidean &amp; Coordinate Geometry</option>
              <option value="navier_stokes">Navier-Stokes Smoothness</option>
              <option value="riemann_hypothesis">Riemann Hypothesis</option>
              <option value="yang_mills">Yang-Mills Mass Gap</option>
              <option value="p_vs_np">P vs NP Complexity</option>
              <option value="bsd">Birch &amp; Swinnerton-Dyer</option>
            </select>
            <label class="step-meta"><input id="s8EnqueueOpenFlag" type="checkbox" checked /> External Open (eligible for Stage 8 unlock)</label>
            <button class="small emerald" type="button" onclick="enqueueStage8TargetUI(this)">Queue for Auto-Pilot</button>
          </div>
          <textarea id="s8EnqueueText" rows="4" placeholder="import Mathlib.Tactic&#10;&#10;theorem my_candidate_lemma (a b : ℝ) : ... := by sorry" style="padding:8px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);font-family:ui-monospace,monospace;font-size:0.8rem;"></textarea>
          <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;">
            <span class="step-meta" style="margin-right:4px;">Queue View:</span>
            <button class="small primary" id="s8FiltAll" onclick="setS8Filter('ALL')">All</button>
            <button class="small" id="s8FiltQueued" onclick="setS8Filter('QUEUED')">Queued</button>
            <button class="small" id="s8FiltGrad_v4" onclick="setS8Filter('GRAD_V4')">Grad v4</button>
            <button class="small" id="s8FiltOpen_v5" onclick="setS8Filter('OPEN_V5')">Open Conj v5</button>
            <button class="small" id="s8FiltComp9" onclick="setS8Filter('COMP9')">Comp Mix</button>
            <button class="small" id="s8FiltGeom_v6" onclick="setS8Filter('GEOM_V6')">Geom v6</button>
            <button class="small" id="s8FiltGeom_v7" onclick="setS8Filter('GEOM_V7')">Geom v7</button>
            <button class="small" id="s8FiltDefi_v1" onclick="setS8Filter('DEFI_V1')">DeFi v1</button>
            <button class="small" id="s8FiltLlm" onclick="setS8Filter('LLM')">Active LLM</button>
            <button class="small" id="s8FiltBlind" onclick="setS8Filter('BLIND')">Blind Comp</button>
            <button class="small" id="s8FiltDeferred" onclick="setS8Filter('DEFERRED')">Deferred</button>
            <button class="small" id="s8FiltProved" onclick="setS8Filter('PROVED')">✓ Proved</button>
          </div>
          <div id="s8QueueList"></div>
        </div>
      </details>
    </div>
    <div class="card" id="moneyAlertsCard" style="margin-bottom:16px;border-color:rgba(16,185,129,0.45);background:linear-gradient(180deg,rgba(16,185,129,0.08),rgba(15,23,42,0.72));">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <h2 style="margin:0;">Money-Worthy Alerts &amp; Phone Push</h2>
            <span class="badge b-verified" id="alertsUnreadBadge">0 NEW</span>
            <span class="badge" id="alertsNtfyBadge">Phone Push: --</span>
          </div>
          <div class="step-meta">Alerts ONLY on verified real DeFi Z3 exploits (repos / <code>data/bounty_repos</code> / Scanner) or newly proved Track E Open Conjectures / Stage 9 breakthroughs &mdash; ignoring routine drills.</div>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button class="small emerald" type="button" onclick="scanBountyWatchUI(this)">Scan Bounty Folder</button>
          <button class="small amber" type="button" onclick="sendTestAlertUI(this)">Send Test Alert</button>
          <button class="small" type="button" onclick="enableBrowserNotificationsUI()">Browser Popups</button>
          <button class="small" type="button" onclick="ackAllAlertsUI(this)">Mark All Read</button>
        </div>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:8px;margin-bottom:8px;align-items:end;">
        <div>
          <label class="step-meta" for="alertNtfyTopic" style="display:block;font-size:0.74rem;margin-bottom:2px;">ntfy.sh Phone Topic (install free ntfy app &amp; subscribe)</label>
          <input id="alertNtfyTopic" placeholder="e.g. lamont-mathwhiz-9x7k" oninput="ALERT_CFG_DIRTY=true" style="width:100%;padding:6px 8px;border-radius:7px;border:1px solid var(--border);background:var(--surface2);color:var(--text);" />
        </div>
        <div>
          <label class="step-meta" for="alertWatchDir" style="display:block;font-size:0.74rem;margin-bottom:2px;">Watched Contest Repo Folder</label>
          <input id="alertWatchDir" placeholder="data/bounty_repos" oninput="ALERT_CFG_DIRTY=true" style="width:100%;padding:6px 8px;border-radius:7px;border:1px solid var(--border);background:var(--surface2);color:var(--text);" />
        </div>
        <div>
          <label class="step-meta" for="alertMinSev" style="display:block;font-size:0.74rem;margin-bottom:2px;">Min DeFi Severity</label>
          <select id="alertMinSev" onchange="ALERT_CFG_DIRTY=true" style="width:100%;padding:6px 8px;border-radius:7px;border:1px solid var(--border);background:var(--surface2);color:var(--text);">
            <option value="Medium">Medium + High</option>
            <option value="High">High Only</option>
          </select>
        </div>
        <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;">
          <label class="step-meta" style="display:flex;align-items:center;gap:4px;font-size:0.76rem;"><input type="checkbox" id="alertWinToast" checked /> Win Toast</label>
          <label class="step-meta" style="display:flex;align-items:center;gap:4px;font-size:0.76rem;"><input type="checkbox" id="alertOnDefi" checked /> DeFi Z3</label>
          <label class="step-meta" style="display:flex;align-items:center;gap:4px;font-size:0.76rem;"><input type="checkbox" id="alertOnOpen" checked /> Open Conj</label>
          <label class="step-meta" style="display:flex;align-items:center;gap:4px;font-size:0.76rem;"><input type="checkbox" id="alertFrontierOnly" /> Frontier Only</label>
          <button class="small primary" type="button" onclick="saveAlertConfigUI(this)">Save Alert Settings</button>
        </div>
      </div>
      <div id="moneyAlertsList"><div class="step-meta">No money-worthy breakthroughs alerted yet. Drop a cloned contest repo in <code>data/bounty_repos/</code> or let AutoPilot attack Track E Open Conjectures!</div></div>
    </div>
    <div class="card" id="defiBountyCard" style="margin-bottom:16px;border-color:rgba(251,191,36,0.38);">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <h2 style="margin:0;">DeFi Smart-Contract Z3 Invariant &amp; Bug-Bounty Scanner</h2>
            <span class="badge" id="defiToolsBadge">Forge / Slither: --</span>
            <button class="small" id="bountyFocusBtn" type="button" onclick="toggleBountyFocusUI(this)">Bounty Mode: --</button>
          </div>
          <div class="step-meta">Audits Solidity repos with Z3 SMT + Slither AST + closed-loop Foundry <code>forge test</code> PoC execution across 13 exploit classes (ERC-4626, rounding, AMM, CEI reentrancy, flash-loan callbacks, fee-on-transfer, oracle &amp; init/delegatecall).</div>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button class="small" type="button" onclick="loadDefiSampleUI()">Load Vulnerable Sample</button>
          <button class="small amber" type="button" onclick="runDefiAuditUI(this)">Run Z3 + Math Bounty Audit</button>
          <button class="small emerald" type="button" onclick="runPreAuditUI(this)">Generate Pre-Audit Report</button>
          <button class="small purple" type="button" onclick="runDefiBatteryUI(this)">Run 4-Pillar DeFi Battery</button>
        </div>
      </div>
      <div style="display:grid;grid-template-columns:2fr 1fr auto auto;gap:6px;margin-bottom:8px;align-items:center;">
        <input id="bountyCloneUrl" placeholder="Clone GitHub/Sherlock/Cantina repo URL (e.g. https://github.com/org/contest)" style="padding:7px 8px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);" />
        <input id="bountyCloneScope" placeholder="Optional scope files (comma/space separated)" style="padding:7px 8px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);" />
        <button class="small emerald" type="button" onclick="cloneBountyRepoUI(this)">Clone &amp; Build Repo</button>
        <button class="small amber" type="button" onclick="syncLiveBountiesUI(this)">Auto-Fill Live Bounties</button>
      </div>
      <div id="watchedBountyReposList" class="step-meta" style="margin-bottom:8px;"></div>
      <div style="display:flex;flex-direction:column;gap:8px;">
        <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
          <input id="defiRepoPath" placeholder="Local .sol file or cloned contest repo folder (e.g. data/bounty_repos/contest)" style="flex:1;min-width:240px;padding:8px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);" />
          <label class="step-meta" style="display:flex;align-items:center;gap:4px;font-size:0.78rem;"><input type="checkbox" id="defiUseSlither" checked /> Slither AST</label>
          <label class="step-meta" style="display:flex;align-items:center;gap:4px;font-size:0.78rem;"><input type="checkbox" id="defiUseForge" checked /> Forge PoC Verify</label>
        </div>
        <textarea id="defiSolSource" rows="5" placeholder="// Or paste Solidity contract code directly here...&#10;function deposit(uint256 assets) external returns (uint256 shares) {&#10;    shares = (assets * totalSupply) / totalAssets;&#10;}" style="padding:8px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);font-family:ui-monospace,monospace;font-size:0.8rem;"></textarea>
        <div id="defiAuditResults"></div>
      </div>
    </div>
    <div class="two-col">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
          <div>
            <h2 style="margin:0;">Stage 7 Frontier Reductions &amp; Proof DAGs</h2>
            <div class="step-meta" id="frontierMeta">Loading Millennium-adjacent reductions across NS, Riemann, Yang-Mills, P vs NP &amp; BSD...</div>
          </div>
          <button class="amber small" onclick="sendInterrupt('frontier', {count: 5, export_jsonl: true}, this, 'Launching Stage 7 Frontier Batch...')">Attack 5 Domains</button>
        </div>
        <div id="frontierList"></div>
      </div>
      <div class="card">
        <h2>Stage 8 Open Conjecture Workbench</h2>
        <div class="step-meta" style="margin-bottom:10px;">Strict formal gate: requires non-trivial <code>import Mathlib</code> theorem + tactic proof verified zero-<code>sorry</code> by Lean 4. Synthetic templates &amp; placeholders are automatically rejected.</div>
        <div style="display:flex;flex-direction:column;gap:8px;">
          <input id="f8Title" placeholder="Conjecture Title (e.g., Localized Enstrophy Sub-Estimate)" style="padding:8px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);" />
          <select id="f8Domain" style="padding:8px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);">
            <option value="navier_stokes">Navier-Stokes Smoothness</option>
            <option value="riemann_hypothesis">Riemann Hypothesis</option>
            <option value="yang_mills">Yang-Mills Mass Gap</option>
            <option value="p_vs_np">P vs NP Complexity</option>
            <option value="bsd">Birch &amp; Swinnerton-Dyer</option>
            <option value="hodge">Hodge Conjecture</option>
            <option value="euclidean_geometry">Euclidean &amp; Coordinate Geometry</option>
            <option value="open_research">Other Open Research</option>
          </select>
          <input id="f8Statement" placeholder="Human-readable mathematical theorem statement..." style="padding:8px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);" />
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <button class="small" type="button" onclick="draftStage8FromEnglish(this)">Draft Lean 4 Skeleton from Statement</button>
            <button class="small amber" type="button" onclick="autoProveStage8(this)">Auto-Prove Goal in Lean 4</button>
          </div>
          <textarea id="f8LeanCode" rows="9" placeholder="import Mathlib.Tactic&#10;&#10;theorem my_open_lemma ... := by&#10;  ..." style="padding:8px;border-radius:8px;border:1px solid var(--border);background:var(--surface2);color:var(--text);font-family:ui-monospace,monospace;font-size:0.82rem;"></textarea>
          <button class="emerald" onclick="submitStage8Open(this)">Verify &amp; Submit in Mathlib 4 (Stage 8)</button>
          <div id="f8Result" class="step-meta"></div>
        </div>
      </div>
    </div>
  </section>
</div>

<script>
const AUTH_REQUIRED = __AUTH_REQUIRED__;
const urlTok = new URLSearchParams(window.location.search).get('token');
if (urlTok) {
  localStorage.setItem('mw_token', urlTok.trim());
  history.replaceState(null, '', window.location.pathname);
}
if (AUTH_REQUIRED) {
  document.getElementById('authBox').style.display = 'flex';
  document.getElementById('tokenInput').value = localStorage.getItem('mw_token') || '';
}

let LAST_LESSON_AT = null;
let SLEEP_READY_AT = null;
let ENGINE_STARTED_AT = null;
let LAST_SLEEP_THRESHOLD = 120;
let LAST_UNLEARNED_COUNT = 0;
let IS_LEARNING_ACTIVE = false;
let LAST_LEARNING = null;
let DISCOVERY_FILTER = 'READY';
let DISCOVERY_SORT = 'recent';
let LAST_DISCOVERY_SIG = '';
let CURRENT_AUTOPILOT = true;
let SLIDER_DIRTY = false;
let LAST_EVOLUTION = null;
let LAST_STATUS_DATA = null;
let SHOW_PAST_STUFF = false;
let MS_FILTER = 'ALL';
let S8_FILTER = 'ALL';
let LAST_STAGE8_DATA = null;
let USER_SELECTED_TAB = false;
let LAST_SEEN_ALERT_ID = null;
let ALERT_CFG_DIRTY = false;
const POLL_IN_FLIGHT = Object.create(null);
let POLL_TICK = 0;
let LAST_STATS_SIG = '';
let LAST_PROGRESS_SIG = '';
let LAST_STAGE8_SIG = '';
let LAST_FRONTIER_SIG = '';
let LAST_ALERTS_SIG = '';
let LAST_OBSERVED_STAGE = null;
let LAST_OBSERVED_COMPLETED = null;
let LAST_OBSERVED_LEAN4 = null;
let LAST_OBSERVED_SFT = null;
let QUIZ_SCORE = { total: 0, passed: 0, stumped: 0, streak: 0 };
let BOT_CURRENT_MOOD = 'idle';
let ACTIVE_LLM_BADGE = 'Active LLM';

function formatLlmShortLabel(modelName) {
  const m = String(modelName || '').trim();
  if (!m || m === 'offline' || m === 'unconfigured') return 'Offline LLM';
  if (m.toLowerCase().includes('sciencebot-mk4-8b')) return 'ScienceBot Mk4 8B';
  return m;
}

function updateActiveLlmLabels(llmStack) {
  const raw = (llmStack || {}).primary_model || (llmStack || {}).prover_model || (llmStack || {}).local_model || '';
  if (!raw || raw === 'unconfigured' || raw === 'offline') return;
  const label = formatLlmShortLabel(raw);
  ACTIVE_LLM_BADGE = label;
  const msBtn = document.getElementById('msFiltLlm');
  const s8Btn = document.getElementById('s8FiltLlm');
  if (msBtn) msBtn.textContent = label;
  if (s8Btn) s8Btn.textContent = label;
}

function renderSymbiosisBanner(statusData, evData) {
  const el = document.getElementById('symbiosisBanner');
  if (!el) return;
  const sd = statusData || LAST_STATUS_DATA || {};
  const l9 = evData && evData.level9_grind ? evData.level9_grind : ((evData && evData.millennium_struggle && evData.millennium_struggle.level9) ? evData.millennium_struggle.level9 : {});
  const llm = sd.llm_stack || l9.llm_stack || {};
  updateActiveLlmLabels(llm);

  const ck = sd.active_checkpoint || {};
  const ckMeta = ck.metrics || {};
  const pureTxt = ckMeta.r1_pure_nn_solved != null
    ? `${ckMeta.r1_pure_nn_solved}/${ckMeta.r1_pure_nn_total || ck.total_eval || 16} (${Number(ckMeta.r1_pure_nn_score || ck.arena_score || 0).toFixed(2)})`
    : (ck.solved_count != null ? `${ck.solved_count}/${ck.total_eval || 16} (${Number(ck.arena_score || 0).toFixed(2)})` : '--');
  const stageNum = evData ? (evData.highest_verified_stage ?? (sd.engine ? sd.engine.stage_level : 0)) : (sd.engine ? (sd.engine.stage_level || 0) : 0);
  const subLvl = (stageNum >= 8 && l9.smoothed_level_label) ? l9.smoothed_level_label : `Stage ${stageNum}/8`;
  const eng = sd.engine || {};
  const workersTxt = eng.running ? `${eng.active_worker_count || 0}/${eng.parallel_workers || 2} workers • ${eng.auto_pilot ? 'Auto-Pilot ON' : 'Paused'}` : 'Idle';

  const llmModel = llm.primary_model || 'unconfigured';
  const llmLabel = formatLlmShortLabel(llmModel);
  const llmProv = llm.primary_provider || 'offline';
  const reasonTxt = llm.reasoning_effort || 'none';
  const sb = sd.sciencebot_bridge || {};
  const sbOnline = Boolean(sb.online);
  const sbMission = sbOnline
    ? `MK4 Verified ${sb.mk4_verified ?? 0} / ${sb.mk4_goal ?? 1000} (${sb.mk4_pass_pct ?? 0}% • ${sb.mk4_cycles ?? 0} cycles)`
    : 'ScienceBot HTTP telemetry unavailable (local container check)';
  const sbGateTxt = sbOnline && sb.foundation_checks != null
    ? `Foundation Gate: ${sb.foundation_checks} checks • Brain=${sb.active_brain_loaded ? 'LOADED' : 'standby'}`
    : (llm.prover_configured ? `Model ${llmModel} active via ${llmProv}` : 'Configure LLM in .env');

  el.innerHTML = `
    <div style="border:1px solid rgba(56,189,248,0.34);border-radius:10px;padding:10px 12px;background:rgba(15,23,42,0.72);">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;">
        <strong style="font-size:0.9rem;color:#e0f2fe;">MathBot Self • 4-Mind Pattern Brain</strong>
        <span class="badge ${eng.running ? 'b-verified' : 'b-unsolved'}">${esc(subLvl)}</span>
      </div>
      <div style="font-size:0.79rem;color:var(--text);"><strong>Checkpoint #${esc(ck.id ?? '--')}:</strong> Pure-NN ${esc(pureTxt)} • <strong>${Number(sd.solved_patterns || 0).toLocaleString()}</strong> patterns</div>
      <div class="step-meta" style="font-size:0.75rem;margin-top:3px;">${Number(sd.completed_equations || 0).toLocaleString()} eqs • ${Number(sd.lean4_verified || 0).toLocaleString()} Lean 4 • ${esc(workersTxt)}</div>
    </div>
    <div style="border:1px solid rgba(94,234,212,0.36);border-radius:10px;padding:10px 12px;background:rgba(13,148,136,0.10);">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;">
        <strong style="font-size:0.9rem;color:#ccfbf1;">ScienceBot Bridge • ${esc(llmLabel)}</strong>
        <span class="badge ${sbOnline ? 'b-verified' : (llm.prover_configured ? 'b-winner' : 'b-unsolved')}">${sbOnline ? 'SCIENCEBOT LIVE' : (llm.prover_configured ? 'LLM CONNECTED' : 'OFFLINE')}</span>
      </div>
      <div style="font-size:0.79rem;color:var(--text);"><strong>LLM Engine:</strong> ${esc(llmModel)} (${esc(llmProv)}, effort=${esc(reasonTxt)})</div>
      <div class="step-meta" style="font-size:0.75rem;margin-top:3px;">${esc(sbMission)} • ${esc(sbGateTxt)}</div>
    </div>
  `;
}

async function runSingleFlight(key, fn) {
  if (POLL_IN_FLIGHT[key]) return null;
  POLL_IN_FLIGHT[key] = true;
  try {
    return await fn();
  } finally {
    POLL_IN_FLIGHT[key] = false;
  }
}

function saveToken() {
  localStorage.setItem('mw_token', document.getElementById('tokenInput').value.trim());
  showToast('Access token saved in this browser.');
}

function authHeaders() {
  const h = { 'Content-Type': 'application/json' };
  const inputEl = document.getElementById('tokenInput');
  const typed = inputEl ? inputEl.value.trim() : '';
  const t = typed || localStorage.getItem('mw_token') || '';
  if (typed) localStorage.setItem('mw_token', typed);
  if (t) h['X-Math-Whiz-Token'] = t;
  return h;
}

function esc(v) {
  return String(v ?? '').replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  })[c]);
}

async function fetchJsonWithTimeout(url, timeoutMs = 10000) {
  const ctrl = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const tid = ctrl ? setTimeout(() => ctrl.abort(), timeoutMs) : null;
  try {
    const resp = await fetch(url, {
      cache: 'no-store',
      signal: ctrl ? ctrl.signal : undefined,
    });
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    return await resp.json();
  } finally {
    if (tid) clearTimeout(tid);
  }
}

function verdictBadge(v) {
  const m = { VERIFIED: 'b-verified', PARTIAL: 'b-partial', REJECTED: 'b-rejected', UNSOLVED: 'b-unsolved' };
  return `<span class="badge ${m[v] || 'b-unsolved'}">${esc(v)}</span>`;
}

function normalizeMathText(raw) {
  let s = String(raw ?? '').trim();
  if (!s) return '';
  s = s.replace(/^theorem\s+[A-Za-z_][A-Za-z0-9_.']*\s*/i, '');
  s = s.replace(/\s*:=\s*by\b[\s\S]*$/i, '').replace(/\s*:=\s*sorry\s*$/i, '').trim();
  s = s
    .replaceAll('**', '^')
    .replaceAll('<=', '≤')
    .replaceAll('>=', '≥')
    .replaceAll('!=', '≠')
    .replaceAll('<->', '↔')
    .replaceAll('->', '→')
    .replaceAll('/\\', '∧')
    .replaceAll('\\/', '∨')
    .replace(/\{[A-Za-z_]\s*:\s*Type\*?\}\s*/g, '')
    .replace(/\(([0-9][^():]*?)\s*:\s*(?:ℝ|Real)\)/g, '($1)')
    .replace(/Real\.exp\b/g, 'exp')
    .replace(/Real\.sin\b/g, 'sin')
    .replace(/Real\.cos\b/g, 'cos')
    .replace(/Real\.tan\b/g, 'tan')
    .replace(/Real\.log\b/g, 'ln')
    .replace(/Real\.sqrt\b/g, 'sqrt')
    .replace(/Real\.pi\b|\bpi\b/g, 'π')
    .replace(/\btheta\b/g, 'θ')
    .replace(/\balpha\b/g, 'α')
    .replace(/\bbeta\b/g, 'β')
    .replace(/\bgamma\b/g, 'γ')
    .replace(/\blambda\b/g, 'λ')
    .replace(/\bdelta\b/g, 'δ')
    .replace(/\bsigma\b/g, 'σ')
    .replace(/\bepsilon\b/g, 'ε')
    .replace(/\bforall\b/g, '∀')
    .replace(/\bexists\b/g, '∃')
    .replace(/\b(?:Real|ℝ)\b/g, 'ℝ')
    .replace(/\b(?:Int|ℤ)\b/g, 'ℤ')
    .replace(/\b(?:Nat|ℕ)\b/g, 'ℕ')
    .replace(/\bsqrt\s+\(/g, 'sqrt(');

  // Format Lean binder groups `(a b : ℝ)` or `(u v : E)` -> `(a, b ∈ ℝ)` and top-level `:` goal separator -> `⊢`
  s = s.replace(/\(\s*([A-Za-z_][A-Za-z0-9_'\s]*?)\s*:\s*([ℝℤℕℚℂE]|Bool)\s*\)/g, (_, vs, ty) => {
    const cleanVs = vs.trim().split(/\s+/).join(', ');
    return `(${cleanVs} ∈ ${ty})`;
  });
  let depth = 0;
  let splitIdx = -1;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch === '(' || ch === '[' || ch === '{') depth++;
    else if (ch === ')' || ch === ']' || ch === '}') depth = Math.max(0, depth - 1);
    else if (ch === ':' && depth === 0 && s[i + 1] !== '=') {
      const left = s.slice(0, i).trim();
      if (left.includes('∈') || left.includes('≤') || left.includes('≥') || left.includes('<') || left.includes('>') || left.startsWith('{') || left.startsWith('(')) {
        splitIdx = i;
        break;
      }
    }
  }
  if (splitIdx > 0) {
    s = s.slice(0, splitIdx).trim() + '  ⊢  ' + s.slice(splitIdx + 1).trim();
  }
  return s;
}

function renderMathLeaf(plain) {
  if (!plain) return '';
  const tokRe = /\b(\d+|[A-Za-zπθ])\s*\/\s*(\d+|[A-Za-zπθ])\b|\b(exp|sin|cos|tan|ln|log|max|min|abs|mod|gcd|lcm|det|sup|inf)\b|\b([A-Za-z])_([A-Za-z0-9]{1,3})\b|\b([A-Za-z])\b|([ℝℤℕℚℂ])|([≤≥≠=→↔⊢∈∧∨∀∃%‖])|(\*)|(\s-\s)|([&<>"'])/g;
  return plain.replace(tokRe, (full, fNum, fDen, fnName, subBase, subIdx, singleVar, setSym, relSym, mulOp, subOp, htmlCh) => {
    if (fNum !== undefined) {
      const nHtml = /^[A-Za-z]$/.test(fNum) ? `<span class="m-var">${esc(fNum)}</span>` : esc(fNum);
      const dHtml = /^[A-Za-z]$/.test(fDen) ? `<span class="m-var">${esc(fDen)}</span>` : esc(fDen);
      return `<span class="m-frac"><span class="m-num">${nHtml}</span><span class="m-den">${dHtml}</span></span>`;
    }
    if (fnName !== undefined) return `<span class="m-fn">${esc(fnName)}</span>`;
    if (subBase !== undefined) return `<span class="m-var">${esc(subBase)}</span><sub>${esc(subIdx)}</sub>`;
    if (singleVar !== undefined) return `<span class="m-var">${esc(singleVar)}</span>`;
    if (setSym !== undefined) return `<span class="m-set">${esc(setSym)}</span>`;
    if (relSym !== undefined) return `<span class="m-rel">${esc(relSym)}</span>`;
    if (mulOp !== undefined) return '<span class="m-op">·</span>';
    if (subOp !== undefined) return ' <span class="m-op">−</span> ';
    if (htmlCh !== undefined) return esc(htmlCh);
    return esc(full);
  });
}

function findMatchingParen(str, openIdx) {
  let depth = 0;
  for (let i = openIdx; i < str.length; i++) {
    if (str[i] === '(') depth++;
    else if (str[i] === ')') {
      depth--;
      if (depth === 0) return i;
    }
  }
  return -1;
}

function renderMathNode(text) {
  if (!text) return '';
  // 1. Recursively typeset sqrt(...) with an overbar radical
  const sqM = /\bsqrt\s*\(/.exec(text);
  if (sqM) {
    const openIdx = text.indexOf('(', sqM.index);
    const closeIdx = findMatchingParen(text, openIdx);
    if (closeIdx > openIdx) {
      return renderMathNode(text.slice(0, sqM.index)) +
        '<span class="m-sqrt">√</span><span class="m-rad">' +
        renderMathNode(text.slice(openIdx + 1, closeIdx)) +
        '</span>' +
        renderMathNode(text.slice(closeIdx + 1));
    }
  }
  // 2. Recursively typeset exponents `^(...)` or `^tok`
  const powIdx = text.indexOf('^');
  if (powIdx >= 0) {
    const pre = text.slice(0, powIdx).replace(/\s+$/, '');
    const rest = text.slice(powIdx + 1).replace(/^\s+/, '');
    if (rest.startsWith('(')) {
      const closeIdx = findMatchingParen(rest, 0);
      if (closeIdx > 0) {
        return renderMathNode(pre) + '<sup>' + renderMathNode(rest.slice(1, closeIdx)) + '</sup>' + renderMathNode(rest.slice(closeIdx + 1));
      }
    }
    const tokM = /^(-?\d+|[A-Za-zπθ]+(?:'*)?)/.exec(rest);
    if (tokM) {
      return renderMathNode(pre) + '<sup>' + renderMathLeaf(tokM[1]) + '</sup>' + renderMathNode(rest.slice(tokM[0].length));
    }
  }
  return renderMathLeaf(text);
}

function renderMathExpr(raw) {
  const norm = normalizeMathText(raw);
  if (!norm) return '';
  return renderMathNode(norm);
}

function renderMathBox(items, compact = false) {
  const arr = Array.isArray(items)
    ? items.map(x => String(x ?? '').trim()).filter(Boolean)
    : String(rawListSplit(items)).split(/\s*;\s*/).map(x => x.trim()).filter(Boolean);
  if (!arr.length) return '';
  const cls = compact ? 'math-pretty compact' : 'eq-code';
  return `<div class="${cls}">${arr.map(line => `<div class="math-line">${renderMathExpr(line)}</div>`).join('')}</div>`;
}

function rawListSplit(v) {
  return String(v ?? '').trim();
}

function formatDuration(epochSec) {
  if (!epochSec) return 'Never';
  const diff = Math.max(0, Math.floor(Date.now() / 1000 - epochSec));
  if (diff < 60) return `${diff}s ago`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m ${diff % 60}s ago`;
  const hrs = Math.floor(diff / 3600);
  const mins = Math.floor((diff % 3600) / 60);
  if (hrs < 24) return `${hrs}h ${mins}m ago`;
  return `${Math.floor(hrs / 24)}d ${hrs % 24}h ago`;
}

function formatSpan(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${s % 60}s`;
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return `${h}h ${m}m`;
}

function updateLiveClocks() {
  const nowSec = Date.now() / 1000;
  const lessonEl = document.getElementById('timeSinceLessonVal');
  if (lessonEl) lessonEl.textContent = formatDuration(LAST_LESSON_AT);

  const cdEl = document.getElementById('sleepCooldownVal');
  if (cdEl) {
    if (IS_LEARNING_ACTIVE) {
      cdEl.textContent = 'Learning Now';
      cdEl.className = 'cd-val ready';
    } else if (!SLEEP_READY_AT || nowSec >= SLEEP_READY_AT) {
      cdEl.textContent = 'Ready';
      cdEl.className = 'cd-val ready';
    } else {
      cdEl.textContent = formatSpan(SLEEP_READY_AT - nowSec);
      cdEl.className = 'cd-val';
    }
  }

  const upEl = document.getElementById('engineUptimeVal');
  if (upEl) {
    upEl.textContent = ENGINE_STARTED_AT ? formatSpan(nowSec - ENGINE_STARTED_AT) : '--';
  }

  const lpEl = document.getElementById('learningElapsedVal');
  if (lpEl && LAST_LEARNING && LAST_LEARNING.active && LAST_LEARNING.started_at) {
    lpEl.textContent = formatSpan(nowSec - LAST_LEARNING.started_at);
  }
}

setInterval(updateLiveClocks, 1000);

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  setTimeout(() => el.classList.remove('show'), 6500);
}

function switchTab(name, btn, isAuto = false) {
  if (!isAuto) USER_SELECTED_TAB = true;
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  if (btn) btn.classList.add('active');
}

function togglePastStuff(btn) {
  SHOW_PAST_STUFF = !SHOW_PAST_STUFF;
  if (btn) btn.textContent = SHOW_PAST_STUFF ? 'Hide Past Stages (1–8)' : 'Show Past Stages (1–8)';
  if (LAST_EVOLUTION) {
    renderLevel8Spread(LAST_EVOLUTION);
    renderMillenniumStruggle(LAST_EVOLUTION);
  }
  if (LAST_STATUS_DATA) renderStatsGrid(LAST_STATUS_DATA);
}

function packBadgeHtml(tag, isExt) {
  const t = String(tag || '').toLowerCase();
  if (t === 'grad_v4') return '<span class="badge b-winner">STAGE 9 v4</span>';
  if (t === 'open_v5') return '<span class="badge b-partial">OPEN v5</span>';
  if (t === 'comp9') return '<span class="badge b-winner">COMP MIX</span>';
  if (t === 'geom_v6') return '<span class="badge b-winner">GEOM v6</span>';
  if (t === 'geom_v7') return '<span class="badge b-winner">GEOM v7</span>';
  if (t === 'defi_v1') return '<span class="badge b-winner">DEFI v1</span>';
  if (t === 'llm') return `<span class="badge b-verified">${esc(ACTIVE_LLM_BADGE)}</span>`;
  if (t === 'blind') return '<span class="badge b-winner">BLIND</span>';
  if (t === 'bridge' || isExt) return '<span class="badge b-winner">OPEN</span>';
  return '<span class="badge">DRILL</span>';
}

function filterQueueRows(rows, filterKey) {
  const f = String(filterKey || 'ALL').toUpperCase();
  if (f === 'ALL') return rows;
  if (f === 'QUEUED' || f === 'DEFERRED' || f === 'PROVED') {
    return rows.filter(r => r.status === f);
  }
  if (f === 'GRAD_V4' || f === 'OPEN_V5' || f === 'COMP9' || f === 'GEOM_V6' || f === 'GEOM_V7' || f === 'DEFI_V1' || f === 'LLM' || f === 'BLIND') {
    return rows.filter(r => String(r.pack_tag || '').toLowerCase() === f.toLowerCase());
  }
  return rows;
}

function renderQueueRowsHtml(rows, emptyMsg, maxRows = 24) {
  if (!rows || !rows.length) {
    return `<div class="step-meta">${esc(emptyMsg)}</div>`;
  }
  return rows.slice(0, maxRows).map(it => {
    const isDone = it.status === 'PROVED';
    const isDef = it.status === 'DEFERRED';
    const stCls = isDone ? 'b-verified' : (isDef ? 'b-rejected' : 'b-unsolved');
    const stLbl = isDone ? '✓ PROVED' : it.status;
    const fx = isDone ? 'opacity:0.74;' : '';
    const subTag = it.domain ? `<span class="badge">${esc(it.domain)}</span>` : '';
    const errHtml = (isDef && it.error_summary)
      ? `<div class="step-meta" style="color:var(--red);margin-top:4px;">Compiler hurdle: ${esc(it.error_summary.slice(0, 180))}</div>`
      : '';
    const proofHtml = it.proof_code
      ? `<details style="margin-top:4px;"><summary class="step-meta" style="cursor:pointer;">View Lean 4 Proof (${esc(it.winning_tactic || 'verified')})</summary><pre class="eq-code raw-code" style="margin-top:4px;white-space:pre-wrap;">${esc(it.proof_code)}</pre></details>`
      : '';
    return `<div class="sub-row" style="padding:7px 9px;margin-bottom:6px;${fx}">` +
      `<div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;align-items:center;">` +
      `<span style="${isDone ? 'color:var(--muted);' : ''}">${isDone ? '<span style="color:var(--emerald);font-weight:700;">✓</span> ' : ''}<strong>#${esc(it.id)}</strong> ${esc(it.title)} ${subTag} <span class="step-meta">(D${esc(it.difficulty)} • ${esc(it.track || 'open')})</span></span>` +
      `<span style="display:flex;gap:4px;align-items:center;flex-wrap:wrap;">${packBadgeHtml(it.pack_tag, it.is_external_open)} <span class="badge ${stCls}">${esc(stLbl)}</span></span></div>` +
      `${it.statement ? renderMathBox([it.statement], true) : ''}` +
      `${it.winning_tactic && !it.proof_code ? `<div class="step-meta">Tactic: <code>${esc(it.winning_tactic)}</code></div>` : ''}` +
      `${errHtml}${proofHtml}</div>`;
  }).join('');
}

function renderLevel9StripHtml(l9) {
  if (!l9) return '';
  const packs = Array.isArray(l9.packs) ? l9.packs : [];
  const llm = l9.llm_stack || {};
  const packCards = packs.map(pk => {
    const hasItems = (pk.total || 0) > 0;
    const isComplete = hasItems && pk.proved >= pk.total;
    const barCol = isComplete ? 'var(--emerald)' : (pk.key === 'open_v5' ? 'var(--amber)' : 'var(--accent)');
    return `<div style="border:1px solid rgba(255,255,255,0.10);border-radius:9px;padding:8px 10px;background:rgba(255,255,255,0.025);">` +
      `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:3px;">` +
      `<strong style="font-size:0.84rem;">${esc(pk.label)}</strong>` +
      `<span class="badge ${isComplete ? 'b-verified' : (hasItems ? 'b-winner' : 'b-unsolved')}">${esc(pk.proved)} / ${esc(pk.total)}</span>` +
      `</div>` +
      `<div class="step-meta" style="font-size:0.73rem;margin-bottom:5px;">${esc(pk.subtitle)}</div>` +
      `<div style="height:6px;background:rgba(255,255,255,0.08);border-radius:999px;overflow:hidden;margin-bottom:4px;">` +
      `<div style="height:100%;width:${Math.max(hasItems ? 3 : 0, Math.min(100, pk.pct || 0))}%;background:${barCol};"></div></div>` +
      `<div class="step-meta" style="font-size:0.72rem;">${esc(pk.queued)} queued • ${esc(pk.deferred)} deferred (${esc(pk.pct || 0)}%)</div>` +
      `</div>`;
  }).join('');
  const gl = l9.geometry_learning || {};
  const glCard = `<div style="border:1px solid rgba(52,211,153,0.28);border-radius:9px;padding:8px 10px;background:rgba(16,185,129,0.07);">` +
    `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:3px;">` +
    `<strong style="font-size:0.84rem;">Geometry Learning &amp; Auto-Batteries</strong>` +
    `<span class="badge b-verified">${gl.auto_rotate ? 'AUTO-ROTATE' : 'MANUAL'}</span>` +
    `</div>` +
    `<div style="font-size:0.77rem;color:var(--text);"><strong>Pack + Comp9 Geom:</strong> ${esc(gl.v6_proved ?? 0)}/${esc(gl.v6_total ?? 0)} v6 • ${esc(gl.v7_proved || 0)}/${esc(gl.v7_total || 0)} v7 • ${esc(gl.comp_proved || 0)}/${esc(gl.comp_total || 0)} Comp</div>` +
    `<div style="font-size:0.77rem;color:var(--text);"><strong>Learned Memory:</strong> ${esc(gl.dynamic_proved || 0)} Proved • ${esc(gl.traps_refuted || 0)} Traps • ${esc(gl.bridges_proved || 0)} Bridges</div>` +
    `<div class="step-meta" style="font-size:0.72rem;margin-top:3px;">AutoPilot cycles: Stage8 (track-rotated) → 5-Pillar Geom Lab → Olympiad → DeFi Z3 Lab</div>` +
    `</div>`;
  const ds = l9.defi_security || {};
  const defiCard = `<div style="border:1px solid rgba(251,191,36,0.32);border-radius:9px;padding:8px 10px;background:rgba(245,158,11,0.08);">` +
    `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:3px;">` +
    `<strong style="font-size:0.84rem;">DeFi Z3 Bounty &amp; Invariants</strong>` +
    `<span class="badge b-partial">${esc(ds.inv_proved || 0)}/${esc(ds.inv_total || 0)} INV</span>` +
    `</div>` +
    `<div style="font-size:0.77rem;color:var(--text);"><strong>Z3 Hunter:</strong> ${esc(ds.z3_exploits || 0)} Exploits • ${esc(ds.z3_safe || 0)} UNSAT Safe</div>` +
    `<div style="font-size:0.77rem;color:var(--text);"><strong>Formal Lean 4:</strong> ${esc(ds.lean_proved || 0)} Proved • Foundry PoCs</div>` +
    `<div class="step-meta" style="font-size:0.72rem;margin-top:3px;">SER5 generates SFT/DPO audit traces 24/7 → Runpod LoRA</div>` +
    `</div>`;
  const proverTxt = llm.prover_configured ? `${llm.prover_model} (${llm.prover_provider})` : 'Offline';
  const resTxt = llm.researcher_configured ? `${llm.researcher_model} (${llm.researcher_provider})` : 'Fallback';
  const stackCard = `<div style="border:1px solid rgba(94,234,212,0.28);border-radius:9px;padding:8px 10px;background:rgba(13,148,136,0.08);">` +
    `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:3px;">` +
    `<strong style="font-size:0.84rem;">Level 9 AI &amp; LSP Stack</strong>` +
    `<span class="badge ${l9.anti_spin_locked ? 'b-verified' : 'b-unsolved'}">${l9.anti_spin_locked ? 'ANTI-SPIN ON' : 'UNLOCKING'}</span>` +
    `</div>` +
    `<div style="font-size:0.77rem;color:var(--text);"><strong>Prover:</strong> ${esc(proverTxt)}</div>` +
    `<div style="font-size:0.77rem;color:var(--text);"><strong>Conjecturer:</strong> ${esc(resTxt)}</div>` +
    `<div class="step-meta" style="font-size:0.72rem;margin-top:3px;">Warm Lean LSP: ${llm.warm_lsp_ready ? 'Mathlib v4.36 Active' : 'Unavailable'} • Reasoning: ${esc(llm.reasoning_effort || 'low')}</div>` +
    `</div>`;
  return packCards + glCard + defiCard + stackCard;
}

const L9_FILTER_IDS = [
  ['ALL', 'All'],
  ['QUEUED', 'Queued'],
  ['GRAD_V4', 'Grad_v4'],
  ['OPEN_V5', 'Open_v5'],
  ['COMP9', 'Comp9'],
  ['GEOM_V6', 'Geom_v6'],
  ['GEOM_V7', 'Geom_v7'],
  ['DEFI_V1', 'Defi_v1'],
  ['LLM', 'Llm'],
  ['BLIND', 'Blind'],
  ['DEFERRED', 'Deferred'],
  ['PROVED', 'Proved'],
];

function _syncFilterButtons(prefix, activeKey) {
  L9_FILTER_IDS.forEach(([key, suffix]) => {
    const b = document.getElementById(prefix + suffix);
    if (b) b.className = (key === activeKey ? 'small primary' : 'small');
  });
}

function setMsFilter(f) {
  MS_FILTER = f;
  _syncFilterButtons('msFilt', f);
  if (LAST_EVOLUTION) renderMillenniumStruggle(LAST_EVOLUTION);
}

function setS8Filter(f) {
  S8_FILTER = f;
  _syncFilterButtons('s8Filt', f);
  if (LAST_STAGE8_DATA) renderStage8QueuePanel(LAST_STAGE8_DATA);
}

async function apiPost(url, body, btn) {
  if (btn) btn.disabled = true;
  try {
    const res = await fetch(url, { method: 'POST', headers: authHeaders(), body: JSON.stringify(body || {}) });
    const data = await res.json();
    if (!res.ok) {
      if (res.status === 401 && AUTH_REQUIRED) {
        const inp = document.getElementById('tokenInput');
        inp.focus();
        inp.style.borderColor = 'var(--red)';
        window.scrollTo({ top: 0, behavior: 'smooth' });
      }
      throw new Error(data.detail || 'Request failed');
    }
    return data;
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function pollJob(jobId, onDone) {
  const check = async () => {
    try {
      const res = await fetch('/api/jobs/' + encodeURIComponent(jobId), { cache: 'no-store' });
      if (!res.ok) {
        if (res.status === 404 || res.status >= 500) {
          return;
        }
        setTimeout(check, 1500);
        return;
      }
      const job = await res.json();
      if (job.status === 'DONE') {
        if (onDone) await onDone(job.result);
        await refreshAll();
        return;
      }
      if (job.status === 'ERROR') {
        showToast('Interrupt error: ' + (job.error || 'Unknown error'));
        return;
      }
      setTimeout(check, 1000);
    } catch (e) {
      setTimeout(check, 1500);
    }
  };
  setTimeout(check, 700);
}

async function sendInterrupt(kind, payload, btn, startMsg, onDone) {
  try {
    showToast(startMsg || `Queued priority interrupt: ${kind}`);
    const res = await apiPost('/api/engine/interrupt', { kind, payload }, btn);
    if (kind === 'finetune') {
      setTimeout(() => loadStatus().catch(() => {}), 250);
    }
    pollJob(res.job_id, onDone || ((result) => {
      if (kind === 'hunt') showToast(`Found ${result.hunted_count} fresh hard equation(s)!`);
      else if (kind === 'work') showToast(`Worked ${(result.worked || []).length} equation(s)!`);
      else if (kind === 'brainstorm') showToast(`Brainstormed ${result.invented_count} stumpers -> ${result.verified_count} verified!`);
      else if (kind === 'physics') showToast(`Physics batch: ${result.verified_count}/${result.count} verified!`);
      else if (kind === 'theorems') showToast(`Theorems (Rung 2): ${result.proved_count} proved, ${result.refuted_count} refuted (SFT=${result.export ? result.export.sft_count : 0})!`);
      else if (kind === 'rung3') showToast(`Rung 3 + Lean 4: ${result.proved_count} proved (${result.lean4_verified_count} Lean4 verified), ${result.refuted_count} refuted!`);
      else if (kind === 'geometry_lab') showToast(`Geometry Lab: ${result.total_completed || 0} completed (coord=${result.coord_verified || 0}, lean=${result.lean_proved || 0}, traps=${result.traps_refuted || 0})!`);
      else if (kind === 'olympiad_battery') showToast(`Olympiad Battery: ${result.total_completed || 0} completed (nt=${result.nt_completed || 0}, lean=${result.lean_proved || 0})!`);
      else if (kind === 'league_round') showToast(`Daily Debate complete across ${(result.rulings || []).length} challenge(s)!`);
      else if (kind === 'swarm_sync') showToast(`Swarm Sync (${result.mode}): +${result.ingested_traces} traces, +${result.ingested_patterns} patterns.`);
    }));
  } catch (e) { showToast('Error: ' + e.message); }
}

async function exportTheorems(btn) {
  try {
    const res = await apiPost('/api/theorems/export', {}, btn);
    showToast(`Exported ${res.sft_count} SFT + ${res.pref_count} DPO pairs to ${res.out_dir}`);
    loadStatus().catch(() => {});
  } catch (e) { showToast('Error: ' + e.message); }
}

async function toggleAutoPilot(btn) {
  try {
    const res = await apiPost('/api/engine/config', { auto_pilot: !CURRENT_AUTOPILOT }, btn);
    CURRENT_AUTOPILOT = res.auto_pilot;
    renderEngineState(res);
    showToast(`Auto-Pilot is now ${res.auto_pilot ? 'ON' : 'PAUSED'}.`);
  } catch (e) { showToast('Error: ' + e.message); }
}

async function applyEngineConfig() {
  const pw = parseInt(document.getElementById('workerSlider').value, 10);
  const ft = parseInt(document.getElementById('threadSlider').value, 10);
  try {
    const res = await apiPost('/api/engine/config', { parallel_workers: pw, finetune_threads: ft });
    renderEngineState(res);
    showToast(`Updated: ${res.parallel_workers} parallel workers, ${res.finetune_threads} fine-tune threads.`);
  } catch (e) { showToast('Error: ' + e.message); }
}

function renderLearningCard(lp) {
  if (!lp) return '';
  const pct = Math.max(0, Math.min(100, Number(lp.percent || 0)));
  const nowSec = Date.now() / 1000;
  const elapsed = lp.started_at ? formatSpan(nowSec - lp.started_at) : '0s';
  const modeLabel = lp.mode === 'auto' ? 'Auto-Sleep' : 'Fine-Tune';
  const stageMap = {
    draining: 'Draining Workers',
    preparing: 'Preparing Data',
    baseline_eval: 'Baseline Arena',
    training: 'Training MathBrain',
    pure_nn_eval: 'Stage 5 Pure-NN (1.0) Eval',
    gatekeeper_eval: 'Gatekeeper Arena',
    multi_eval: 'Stage 5 Rotating Unseen + Tiers',
    saving: 'Saving Checkpoint',
    done: 'Completed',
    error: 'Error',
  };
  const stageText = stageMap[lp.stage] || lp.stage || 'Learning';
  const lossPart = lp.loss !== null && lp.loss !== undefined ? ` • loss=${Number(lp.loss).toFixed(4)}` : '';
  return `
    <div class="learn-progress-card">
      <div class="lp-bar-head">
        <div>
          <span class="badge b-partial">${esc(modeLabel)}: ${esc(stageText)}</span>
          <strong style="margin-left:6px;">${esc(lp.label || 'Learning...')}</strong>${esc(lossPart)}
        </div>
        <div style="font-weight:700;color:var(--accent);">
          ${pct.toFixed(0)}% • <span id="learningElapsedVal">${esc(elapsed)}</span>
        </div>
      </div>
      <div class="learn-bar-track">
        <div class="learn-bar-fill" style="width:${pct.toFixed(1)}%;"></div>
      </div>
      ${lp.last_note ? `<div class="step-meta" style="margin-top:4px;">${esc(lp.last_note)}</div>` : ''}
    </div>
  `;
}

function renderEngineState(eng, unlearnedCount) {
  if (!eng) return;
  CURRENT_AUTOPILOT = Boolean(eng.auto_pilot);
  const btn = document.getElementById('autopilotBtn');
  btn.textContent = CURRENT_AUTOPILOT ? 'Auto-Pilot: ON' : 'Auto-Pilot: PAUSED';
  btn.className = CURRENT_AUTOPILOT ? 'emerald' : 'danger';

  const wSlider = document.getElementById('workerSlider');
  const tSlider = document.getElementById('threadSlider');
  if (document.activeElement !== wSlider) {
    wSlider.value = eng.parallel_workers;
    document.getElementById('workerVal').textContent = eng.parallel_workers;
  }
  if (document.activeElement !== tSlider) {
    tSlider.value = eng.finetune_threads;
    document.getElementById('threadVal').textContent = eng.finetune_threads;
  }

  SLEEP_READY_AT = eng.sleep_ready_at || null;
  ENGINE_STARTED_AT = eng.started_at || null;
  if (eng.auto_sleep_threshold) LAST_SLEEP_THRESHOLD = eng.auto_sleep_threshold;
  if (typeof unlearnedCount === 'number') LAST_UNLEARNED_COUNT = unlearnedCount;

  const lp = eng.learning || null;
  LAST_LEARNING = lp;
  IS_LEARNING_ACTIVE = Boolean(lp && lp.active);

  const cdSub = document.getElementById('sleepCooldownSub');
  if (cdSub && (eng.lesson_cadence_reason || eng.auto_sleep_cooldown_sec)) {
    cdSub.textContent = eng.lesson_cadence_reason || `Stage 5 Pure-NN + Unseen check every ${Math.round(eng.auto_sleep_cooldown_sec / 60)}m`;
  }
  const trEl = document.getElementById('sleepTracesVal');
  if (trEl) {
    const met = LAST_UNLEARNED_COUNT >= LAST_SLEEP_THRESHOLD;
    trEl.textContent = `${LAST_UNLEARNED_COUNT} / ${LAST_SLEEP_THRESHOLD}`;
    trEl.className = met ? 'cd-val ready' : 'cd-val';
  }
  const trSub = document.getElementById('sleepTracesSub');
  if (trSub) {
    const rDone = eng.rounds_since_lesson ?? 0;
    const rTgt = eng.target_rounds_per_lesson ?? 6;
    const avgS = Math.round(eng.avg_round_sec ?? 0);
    trSub.textContent = avgS > 0
      ? `${rDone}/${rTgt} rounds since lesson (~${avgS}s/rd)`
      : 'Accumulated unlearned traces';
  }
  const lastNoteEl = document.getElementById('lastLearnNoteSub');
  if (lastNoteEl && lp && lp.last_note) {
    lastNoteEl.textContent = `Last: ${lp.last_note.slice(0, 42)}`;
  }

  const wrapEl = document.getElementById('learningProgressWrap');
  const ftBoxEl = document.getElementById('ftProgressBox');
  const nowSec = Date.now() / 1000;
  const recentlyDone = Boolean(lp && !lp.active && lp.stage === 'done' && lp.updated_at && (nowSec - lp.updated_at) < 20);
  if (lp && (lp.active || recentlyDone)) {
    const html = renderLearningCard(lp);
    if (wrapEl) {
      wrapEl.innerHTML = html;
      wrapEl.style.display = 'block';
    }
    if (ftBoxEl) ftBoxEl.innerHTML = html;
  } else {
    if (wrapEl) {
      wrapEl.style.display = 'none';
      wrapEl.innerHTML = '';
    }
    if (ftBoxEl && lp && lp.stage !== 'idle') {
      ftBoxEl.innerHTML = renderLearningCard(lp);
    }
  }
  updateLiveClocks();

  const metaEl = document.getElementById('engineStatusMeta');
  metaEl.style.color = '';
  metaEl.textContent =
    `Live ${new Date().toLocaleTimeString([], { hour12: false })} • Active: ${eng.active_worker_count}/${eng.parallel_workers} workers • Interrupts queued: ${eng.queued_interrupts} • Session wins: ${eng.session_completed}`;

  const aw = eng.active_workers || [];
  document.getElementById('activeWorkersBox').innerHTML = aw.length
    ? aw.map(w => {
        const age = Math.max(0, Math.floor(nowSec - (w.started_at || nowSec)));
        return `<div class="feed-line"><span>Worker (${age}s):</span> ${esc(w.label)}</div>`;
      }).join('')
    : `<div class="step-meta">${CURRENT_AUTOPILOT ? 'Picking next equation...' : 'Auto-Pilot paused — waiting for your commands'}</div>`;

  const ev = (eng.recent_events || []).slice(0, 8);
  document.getElementById('recentFeedBox').innerHTML = ev.length
    ? ev.map(e => `<div class="feed-line"><span>[${esc(e.kind)}]</span> ${esc(e.message)}</div>`).join('')
    : '<div class="step-meta">No events yet.</div>';
}

function renderHarvestAndPvpHtml(ms, statusData) {
  const h = (ms && ms.harvest) ? ms.harvest : {};
  const corp = (ms && ms.corpus) ? ms.corpus : {};
  const sd = statusData || {};
  const sftNow = Number(sd.theorem_sft_ready ?? h.theorem_sft_ready ?? corp.theorem_sft_ready ?? 0);
  const dpoNow = Number(sd.theorem_pref_pairs ?? h.dpo_pairs ?? corp.dpo_pairs ?? 0);
  const leanNow = Number(sd.lean4_verified ?? h.lean4_verified ?? corp.lean4_verified ?? 0);
  const mathlibNow = Number(sd.mathlib_proved ?? h.mathlib_proved ?? corp.mathlib_proved ?? 0);
  const tracesTot = Number(sd.training_traces ?? h.training_traces ?? 0);
  const tracesPos = Number(sd.positive_traces ?? h.positive_traces ?? 0);
  const l4_1h = Number(sd.lean4_last_1h ?? h.lean4_last_1h ?? 0);
  const l4_24h = Number(sd.lean4_last_24h ?? h.lean4_last_24h ?? 0);
  const thm1h = Number(sd.theorems_last_1h ?? h.theorems_last_1h ?? 0);
  const thm24h = Number(sd.theorems_last_24h ?? h.theorems_last_24h ?? 0);
  const prob24h = Number(sd.problems_last_24h ?? h.problems_last_24h ?? 0);
  const intProved = Number(h.internal_s8_proved ?? 0);
  const intTotal = Number(h.internal_s8_total ?? 0);
  const eqDone = Number(sd.completed_equations ?? h.completed_equations ?? 0);
  const eqTot = Number(sd.total_problems ?? h.total_problems ?? 0);

  const stg = h.staged_distill || null;
  const stgBaseSft = stg ? ((stg.train_count || 0) + (stg.eval_count || 0)) : 0;
  const stgNote = stg
    ? `Staged ${esc(stg.version)}: ${stgBaseSft.toLocaleString()} SFT / ${Number(stg.dpo_count || 0).toLocaleString()} DPO (live DB ahead!)`
    : 'Ready for Friday Pod export via Export SFT/DPO';

  const pvp = sd.pvp_overview || h.pvp_overview || {};
  const stState = pvp.stage_state || {};
  const pBots = Array.isArray(pvp.bots) ? pvp.bots : [];
  const hostBot = pBots.find(b => b.bot_id === 'ser5-math-whiz') || null;
  const rookieBot = pBots.find(b => b.bot_id === 'rookie-1c') || null;
  const pvpLine1 = hostBot
    ? `<strong>Host:</strong> ${Math.round(hostBot.elo)} Elo (${esc(hostBot.wins)}W/${esc(hostBot.submissions)} • ${esc(hostBot.critic_bounties)} B)`
    : 'No Host PvP entries yet today';
  const pvpLine2 = rookieBot
    ? `<strong>Rookie 1c:</strong> ${Math.round(rookieBot.elo)} Elo (${esc(rookieBot.wins)}W/${esc(rookieBot.submissions)})`
    : (pBots.length ? `Top rival: ${esc(pBots[0].display_name)} (${Math.round(pBots[0].elo)})` : 'Waiting for contenders');

  return `
    <div style="border:1px solid rgba(94,234,212,0.34);border-radius:9px;padding:8px 10px;background:rgba(13,148,136,0.08);">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:3px;">
        <strong style="font-size:0.84rem;">Friday LLM Harvest (SFT &amp; DPO)</strong>
        <span class="badge b-verified">${sftNow.toLocaleString()} SFT</span>
      </div>
      <div style="font-size:0.77rem;color:var(--text);"><strong>Corpus:</strong> ${dpoNow.toLocaleString()} DPO • ${tracesTot.toLocaleString()} traces (${tracesPos.toLocaleString()}+)</div>
      <div style="font-size:0.77rem;color:var(--text);"><strong>Formal:</strong> ${leanNow.toLocaleString()} Lean 4 (${mathlibNow.toLocaleString()} Mathlib)</div>
      <div class="step-meta" style="font-size:0.71rem;margin-top:3px;">${stgNote}</div>
    </div>
    <div style="border:1px solid rgba(56,189,248,0.34);border-radius:9px;padding:8px 10px;background:rgba(14,165,233,0.07);">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:3px;">
        <strong style="font-size:0.84rem;">Live Harvest Velocity</strong>
        <span class="badge b-winner">+${l4_1h}/1h L4</span>
      </div>
      <div style="font-size:0.77rem;color:var(--text);"><strong>Lean 4 Proved:</strong> +${l4_1h} last 1h • <strong>+${l4_24h.toLocaleString()}</strong> last 24h</div>
      <div style="font-size:0.77rem;color:var(--text);"><strong>Theorems + Eqs (24h):</strong> +${thm24h.toLocaleString()} SFT (+${thm1h}/1h) • +${prob24h.toLocaleString()} eqs</div>
      <div class="step-meta" style="font-size:0.71rem;margin-top:3px;">Active harvesting continues even while external targets await Lesson v2</div>
    </div>
    <div style="border:1px solid rgba(167,139,250,0.32);border-radius:9px;padding:8px 10px;background:rgba(139,92,246,0.07);">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:3px;">
        <strong style="font-size:0.84rem;">Internal Grind &amp; Equations</strong>
        <span class="badge b-winner">${intProved}/${intTotal || intProved} S8</span>
      </div>
      <div style="font-size:0.77rem;color:var(--text);"><strong>Stage 8 Practice:</strong> ${intProved} proved • LLM-proposed ${esc(corp.llm_proposed_proved || 0)}</div>
      <div style="font-size:0.77rem;color:var(--text);"><strong>Symbolic Solved:</strong> ${eqDone.toLocaleString()} / ${eqTot.toLocaleString()} equations</div>
      <div class="step-meta" style="font-size:0.71rem;margin-top:3px;">External benchmark (${esc(ms ? ms.external_deferred : 0)} deferred) waits for Friday Pod</div>
    </div>
    <div style="border:1px solid rgba(251,191,36,0.34);border-radius:9px;padding:8px 10px;background:rgba(245,158,11,0.08);cursor:pointer;" onclick="switchTab('pvp', document.getElementById('pvpTabBtn'));loadPvpArena();">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:3px;">
        <strong style="font-size:0.84rem;">PvP Arena (Host vs Rookie)</strong>
        <span class="badge b-partial">R${esc(stState.round_num || 1)}/8</span>
      </div>
      <div style="font-size:0.77rem;color:var(--text);">${pvpLine1}</div>
      <div style="font-size:0.77rem;color:var(--text);">${pvpLine2}</div>
      <div class="step-meta" style="font-size:0.71rem;margin-top:3px;">Click to open PvP Leaderboard &amp; Stage Matches</div>
    </div>
  `;
}

function renderStatsGrid(data) {
  if (!data) return;
  const ck = data.active_checkpoint;
  const ms = LAST_EVOLUTION && LAST_EVOLUTION.millennium_struggle ? LAST_EVOLUTION.millennium_struggle : null;
  const inStruggle = Boolean(ms && ms.triggered && !SHOW_PAST_STUFF);
  const gridEl = document.getElementById('statsGrid');
  if (!gridEl) return;
  const corpSig = ms ? (ms.corpus || {}) : {};
  const l9Sig = ms ? (ms.level9 || {}) : {};
  const pvpSig = data.pvp_overview || {};
  const statsSig = JSON.stringify([
    inStruggle,
    data.lean4_verified,
    data.mathlib_proved,
    data.theorem_sft_ready,
    data.theorem_pref_pairs,
    data.theorems_last_1h,
    data.theorems_last_24h,
    data.lean4_last_1h,
    data.lean4_last_24h,
    data.training_traces,
    data.positive_traces,
    data.unlearned_traces,
    pvpSig,
    inStruggle ? [ms.millennium_solved, ms.external_proved, ms.external_total, ms.external_queued, l9Sig.proved_count, l9Sig.total_count, corpSig.llm_model, corpSig.llm_proposed_proved]
      : [data.completed_equations, data.pending_work_count, data.stumpers_verified, data.sympy_stumpers, data.brainstorm_verified, data.physics_verified, data.theorems_proved, data.theorems_refuted, data.traps_caught, data.ready_discoveries, ck ? ck.id : 0, ck ? ck.arena_score : 0],
  ]);
  if (statsSig === LAST_STATS_SIG) return;
  LAST_STATS_SIG = statsSig;

  const rStrip = document.getElementById('rookieTelemetryStrip');
  if (rStrip) {
    const rs = pvpSig.rookie_stats || null;
    if (rs && rs.total_played != null) {
      rStrip.style.display = 'block';
      rStrip.innerHTML = `<div style="display:flex;gap:12px;flex-wrap:wrap;align-items:center;padding:8px 11px;border-radius:10px;border:1px solid rgba(56,189,248,0.3);background:rgba(14,165,233,0.08);font-size:0.8rem;">` +
        `<span class="badge b-winner">ROOKIE PVP SYNC</span>` +
        `<span><strong>vs Host:</strong> ${esc(rs.total_wins || 0)} wins / ${esc(rs.total_played || 0)} matches</span>` +
        `<span><strong>Misses Studied:</strong> ${esc(rs.total_studied || 0)}</span>` +
        `<span><strong>24h Harvest:</strong> +${Number(data.lean4_last_24h || 0).toLocaleString()} Lean 4 • ${Number(data.training_traces || 0).toLocaleString()} traces</span>` +
        `</div>`;
    } else {
      rStrip.style.display = 'none';
    }
  }

  if (inStruggle) {
    const corp = ms.corpus || {};
    const h = ms.harvest || {};
    const l9 = ms.level9 || {};
    const llmStack = l9.llm_stack || {};
    const activeLlm = corp.llm_model || llmStack.primary_model || 'offline';
    const proverSub = corp.prover_provider && corp.prover_provider !== 'unconfigured'
      ? `${corp.prover_provider} • ${corp.llm_proposed_proved || 0} LLM proved`
      : `${corp.llm_proposed_proved || 0} LLM proved • k-NN proof memory`;
    const leanLive = Number(data.lean4_verified ?? corp.lean4_verified ?? 0);
    const mathlibLive = Number(data.mathlib_proved ?? corp.mathlib_proved ?? 0);
    const sftLive = Number(data.theorem_sft_ready ?? corp.theorem_sft_ready ?? 0);
    const dpoLive = Number(data.theorem_pref_pairs ?? corp.dpo_pairs ?? 0);
    const l4_24h = Number(data.lean4_last_24h ?? h.lean4_last_24h ?? 0);
    const thm24h = Number(data.theorems_last_24h ?? h.theorems_last_24h ?? 0);
    const pBots = Array.isArray(pvpSig.bots) ? pvpSig.bots : [];
    const hostPvp = pBots.find(b => b.bot_id === 'ser5-math-whiz');
    const rookiePvp = pBots.find(b => b.bot_id === 'rookie-1c');
    const pvpSub = hostPvp && rookiePvp
      ? `PvP: Host ${Math.round(hostPvp.elo)} (${hostPvp.wins}W) vs Rookie ${Math.round(rookiePvp.elo)} (${rookiePvp.wins}W)`
      : proverSub;
    gridEl.innerHTML = `
      <div class="score-card">
        <div class="score-label">Millennium Prizes Solved</div>
        <div class="score-val" style="color:var(--amber);">${esc(ms.millennium_solved || 0)} / ${esc(ms.millennium_total || 6)}</div>
        <div class="score-sub">External ${esc(ms.external_proved || 0)}/${esc(ms.external_total || 0)} • Int S8 ${esc(h.internal_s8_proved || 0)} proved</div>
      </div>
      <div class="score-card">
        <div class="score-label">Lean 4 / Mathlib Corpus</div>
        <div class="score-val">${leanLive.toLocaleString()}</div>
        <div class="score-sub">+${Number(data.lean4_last_1h || 0)} (1h) • +${l4_24h.toLocaleString()} (24h) • ${mathlibLive.toLocaleString()} Mathlib</div>
      </div>
      <div class="score-card">
        <div class="score-label">Friday SFT &amp; DPO Harvest</div>
        <div class="score-val">${sftLive.toLocaleString()} SFT</div>
        <div class="score-sub">${dpoLive.toLocaleString()} DPO rows • +${thm24h.toLocaleString()} last 24h</div>
      </div>
      <div class="score-card">
        <div class="score-label">Total Experience Traces</div>
        <div class="score-val">${Number(data.training_traces || 0).toLocaleString()}</div>
        <div class="score-sub">${Number(data.positive_traces || 0).toLocaleString()} positive • ${Number(data.completed_equations || 0).toLocaleString()} eqs</div>
      </div>
      <div class="score-card">
        <div class="score-label">Prover &amp; PvP Arena</div>
        <div class="score-val" style="font-size:1.08rem;padding-top:4px;">${esc(activeLlm)}</div>
        <div class="score-sub">${esc(pvpSub)}</div>
      </div>
      <div class="score-card">
        <div class="score-label">Since Last Lesson</div>
        <div class="score-val" id="timeSinceLessonVal">${esc(formatDuration(LAST_LESSON_AT))}</div>
        <div class="score-sub">${esc(data.unlearned_traces || 0)} unlearned traces queued</div>
      </div>
    `;
    return;
  }

  gridEl.innerHTML = `
    <div class="score-card">
      <div class="score-label">Completed Equations</div>
      <div class="score-val">${esc(data.completed_equations)}</div>
      <div class="score-sub">${esc(data.pending_work_count)} waiting • +${Number(data.problems_last_24h || 0)} in 24h</div>
    </div>
    <div class="score-card">
      <div class="score-label">Solved Hard Ones</div>
      <div class="score-val">${esc(data.stumpers_verified)}</div>
      <div class="score-sub">of ${esc(data.sympy_stumpers)} SymPy stumpers</div>
    </div>
    <div class="score-card">
      <div class="score-label">Brainstorm + Physics</div>
      <div class="score-val">${esc((data.brainstorm_verified || 0) + (data.physics_verified || 0))}</div>
      <div class="score-sub">${esc(data.brainstorm_verified || 0)} invented • ${esc(data.physics_verified || 0)} physics</div>
    </div>
    <div class="score-card">
      <div class="score-label">Theorems, Lean 4 &amp; SFT/DPO</div>
      <div class="score-val">${esc((data.theorems_proved || 0) + (data.theorems_refuted || 0))}</div>
      <div class="score-sub">${esc(data.lean4_verified || 0)} Lean4 (+${Number(data.lean4_last_1h || 0)}/1h, +${Number(data.lean4_last_24h || 0)}/24h) • ${esc(data.theorem_sft_ready || 0)} SFT / ${esc(data.theorem_pref_pairs || 0)} DPO</div>
    </div>
    <div class="score-card">
      <div class="score-label">Traps &amp; Experience Traces</div>
      <div class="score-val">${Number(data.training_traces || 0).toLocaleString()}</div>
      <div class="score-sub">${esc(data.traps_caught || 0)} traps • ${Number(data.positive_traces || 0).toLocaleString()} positive • ${esc(data.ready_discoveries || 0)} trophies</div>
    </div>
    <div class="score-card">
      <div class="score-label">Time Since Last Lesson</div>
      <div class="score-val" id="timeSinceLessonVal">${esc(formatDuration(LAST_LESSON_AT))}</div>
      <div class="score-sub">${ck ? 'Arena ' + ck.solved_count + '/' + ck.total_eval + ' (' + Number(ck.arena_score).toFixed(2) + ')' : 'Baseline brain'}</div>
    </div>
  `;
}

async function loadStatus() {
  return runSingleFlight('status', async () => {
    const data = await fetchJsonWithTimeout('/api/status', 15000);
    LAST_STATUS_DATA = data;
    LAST_LESSON_AT = data.last_lesson_at;
    document.getElementById('dayBadge').textContent = data.day_key;
    if (data.engine) renderEngineState(data.engine, data.unlearned_traces);
    renderSymbiosisBanner(data, LAST_EVOLUTION);
    if (LAST_EVOLUTION) renderBotArenaHeader(LAST_EVOLUTION);
    renderStatsGrid(data);
    const hvEl = document.getElementById('msHarvestStrip');
    if (hvEl && LAST_EVOLUTION && LAST_EVOLUTION.millennium_struggle) {
      hvEl.innerHTML = renderHarvestAndPvpHtml(LAST_EVOLUTION.millennium_struggle, data);
    }

    const eng = data.engine || {};
    const curStage = eng.stage_level ?? null;
    const curDone = eng.session_completed ?? null;
    const curL4 = data.lean4_verified ?? null;
    const curSft = data.theorem_sft_ready ?? null;
    const shouldRefreshEvo = (
      LAST_EVOLUTION === null
      || (LAST_OBSERVED_STAGE !== null && curStage !== LAST_OBSERVED_STAGE)
      || (LAST_OBSERVED_COMPLETED !== null && curDone !== LAST_OBSERVED_COMPLETED)
      || (LAST_OBSERVED_LEAN4 !== null && curL4 !== LAST_OBSERVED_LEAN4)
      || (LAST_OBSERVED_SFT !== null && curSft !== LAST_OBSERVED_SFT)
    );
    LAST_OBSERVED_STAGE = curStage;
    LAST_OBSERVED_COMPLETED = curDone;
    LAST_OBSERVED_LEAN4 = curL4;
    LAST_OBSERVED_SFT = curSft;
    if (shouldRefreshEvo) {
      loadProgress().catch(() => {});
      loadStage8Roadmap().catch(() => {});
    }

    const bd = data.learning_breakdown || {};
    const mSelf = bd.self || { positive: 0, negative: 0, unlearned: 0 };
    const mThink = bd.think || { positive: 0, negative: 0, unlearned: 0 };
    const mFull = bd.full || { positive: 0, negative: 0, unlearned: 0 };
    const mTrap = bd.trap || { positive: 0, negative: 0, unlearned: 0 };

    document.getElementById('lessonMeta').textContent =
      `${data.unlearned_traces} unlearned trace(s) ready for fine-tuning • ${data.swarm_challenges_count} swarm challenges.`;

    document.getElementById('learnGrid').innerHTML = `
      <div class="learn-pill"><div class="lp-title">Self Breakthroughs</div><div class="lp-num">${esc(mSelf.positive)}</div><div class="lp-sub">${esc(mSelf.unlearned)} unlearned</div></div>
      <div class="learn-pill"><div class="lp-title">Swarm: Think Only</div><div class="lp-num">${esc(mThink.positive)}</div><div class="lp-sub">${esc(mThink.unlearned)} unlearned</div></div>
      <div class="learn-pill"><div class="lp-title">Swarm: Think + Answer</div><div class="lp-num">${esc(mFull.positive)}</div><div class="lp-sub">${esc(mFull.unlearned)} unlearned</div></div>
      <div class="learn-pill"><div class="lp-title">Caught Traps</div><div class="lp-num">${esc(mTrap.negative)}</div><div class="lp-sub">${esc(mTrap.unlearned)} unlearned</div></div>
    `;
    return data;
  });
}

function setDiscoveryFilter(status) {
  DISCOVERY_FILTER = status;
  LAST_DISCOVERY_SIG = '';
  loadDiscoveries();
}

function setDiscoverySort(sortMode) {
  DISCOVERY_SORT = sortMode;
  LAST_DISCOVERY_SIG = '';
  document.getElementById('sortRecentBtn').className = sortMode === 'recent' ? 'small primary' : 'small';
  document.getElementById('sortNoveltyBtn').className = sortMode === 'novelty' ? 'small primary' : 'small';
  loadDiscoveries();
}

function renderTraceSteps(steps) {
  if (!steps || !steps.length) return '<div class="step-meta">No steps recorded.</div>';
  return steps.map(s => {
    const ev = (s.evidence_reasons || []).map(r => `<div class="evidence-line">• ${esc(r)}</div>`).join('');
    const dNotes = s.debate_notes || [];
    const debateHtml = dNotes.length
      ? `<div class="mind-debate-box">${dNotes.map(line => {
          const cls = line.startsWith('[SELF]')
            ? 'mind-self'
            : (line.startsWith('[WHAT]')
                ? 'mind-what'
                : (line.startsWith('[WHOM]')
                    ? 'mind-whom'
                    : ((line.startsWith('[COMPARE]') || line.startsWith('[MAIN]')) ? 'mind-main' : 'mind-why')));
          return `<div class="mind-line ${cls}">${esc(line)}</div>`;
        }).join('')}</div>`
      : '';
    return `
      <div class="step-item">
        <div><strong>Cycle ${esc(s.cycle)}:</strong> ${esc(s.stage_summary)} <code>[${esc(s.move_type || 'ABSTAIN')}]</code> (AST ${esc(s.complexity_before)} → ${esc(s.complexity_after)})</div>
        <div class="step-meta">${esc(s.probe_note)} | compared=${esc(s.compared_candidates)}</div>
        ${debateHtml}
        ${ev}
        <div class="step-meta">Outcome: ${esc(s.experiment_note)}</div>
      </div>
    `;
  }).join('');
}

async function loadDiscoveries() {
  return runSingleFlight('discoveries', async () => {
    const data = await fetchJsonWithTimeout(
      '/api/discoveries?status=' + encodeURIComponent(DISCOVERY_FILTER) + '&sort=' + encodeURIComponent(DISCOVERY_SORT) + '&limit=18',
      12000
    );
  const sig = DISCOVERY_FILTER + '|' + DISCOVERY_SORT + '|' + (data.discoveries || []).map(d => `${d.id}:${d.status}:${d.submitted_challenge_id || ''}`).join(',');
  if (sig === LAST_DISCOVERY_SIG) return;
  LAST_DISCOVERY_SIG = sig;
  const el = document.getElementById('discoveriesList');
  if (!data.discoveries.length) {
    el.innerHTML = `<div class="step-meta">No discoveries in "${esc(DISCOVERY_FILTER)}" yet. Let Auto-Pilot run or tap Brainstorm / Physics!</div>`;
    return;
  }
  el.innerHTML = data.discoveries.map(d => {
    const bd = d.novelty_breakdown || {};
    const isSub = d.status === 'SUBMITTED';
    return `
      <div class="sub-row">
        <div class="sub-head">
          <div>
            <span class="badge b-novel">Novelty ${Number(d.novelty_score).toFixed(0)}/100</span>
            ${d.sympy_stumper ? '<span class="badge b-partial">SymPy Stumper</span>' : ''}
            ${verdictBadge(d.verdict)}
            <span class="step-meta">${esc(d.source)} • ${esc(d.cycles_used)} cycles</span>
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            ${isSub
              ? `<span class="badge b-winner">Submitted to Challenge #${esc(d.submitted_challenge_id)}</span>`
              : `<button class="small primary" onclick="submitDiscovery(${d.id}, this)">Submit to Competition</button>
                 <button class="small danger" onclick="dismissDiscovery(${d.id}, this)">Dismiss</button>`}
          </div>
        </div>
        ${renderMathBox(d.equations || [])}
        <div class="step-meta" style="margin-top:4px;">
          Novelty Breakdown: Stumper +${esc(bd.stumper_pts || 0)} • Freshness +${esc(bd.freshness_pts || 0)} • Strategy +${esc(bd.strategy_pts || 0)} • Purity +${esc(bd.purity_pts || 0)} • Origin +${esc(bd.origin_pts || 0)}
        </div>
        <div class="step-meta" style="color:var(--green);margin-top:2px;">Verified Answer: <span class="math-inline">${esc(JSON.stringify(d.solutions))}</span></div>
        <details>
          <summary>View Think Trace (${(d.trace_steps || []).length} steps)</summary>
          ${renderTraceSteps(d.trace_steps || [])}
        </details>
      </div>
    `;
  }).join('');
  });
}

async function submitDiscovery(discoveryId, btn) {
  await sendInterrupt(
    'submit_discovery',
    { discovery_id: discoveryId },
    btn,
    `Submitting discovery #${discoveryId} into a live Debate Match against rival bots...`,
    (res) => {
      const winner = res.ruling ? res.ruling.winner_bot_id : 'unknown';
      showToast(`Debate Match Complete! Winner on your discovery: ${winner}. Check Competition & Debates!`);
      switchTab('arena', document.getElementById('arenaTabBtn'));
    }
  );
}

async function dismissDiscovery(discoveryId, btn) {
  try {
    await apiPost('/api/discoveries/' + discoveryId + '/dismiss', {}, btn);
    await loadDiscoveries();
    await loadStatus();
  } catch (e) { showToast('Error: ' + e.message); }
}

async function interruptSolve(btn) {
  const eq = document.getElementById('eqInput').value.trim();
  if (!eq) return;
  await sendInterrupt('solve', { equation: eq }, btn, `Interrupting bot to solve: ${eq}`, (data) => {
    document.getElementById('solveResult').innerHTML = `
      <div class="sub-row">
        <div class="sub-head">
          <div>${verdictBadge(data.verdict)} <span class="step-meta">${esc(data.summary)}</span></div>
        </div>
        <div class="eq-code" style="margin-top:8px;">Solutions: ${esc(JSON.stringify(data.solutions))}</div>
        <div class="step-meta" style="margin-top:6px;">Completeness: ${esc(data.completeness_note)}</div>
        <details open>
          <summary>Investigation Think Trace (${data.steps.length} cycles)</summary>
          ${renderTraceSteps(data.steps)}
        </details>
      </div>
    `;
    showToast(`Solve finished: ${data.verdict}`);
  });
}

async function previewTranslation(btn) {
  const txt = document.getElementById('engInput').value.trim();
  if (!txt) return;
  try {
    const res = await apiPost('/api/translate', { text: txt }, btn);
    const eqTxt = res.equations && res.equations.length ? res.equations.join(' ; ') : (res.lhs_str ? `${res.lhs_str} >= ${res.rhs_str}` : res.problem_kind);
    document.getElementById('solveResult').innerHTML = `
      <div class="sub-row">
        <div><strong>Translated (${esc(res.problem_kind)} via ${esc(res.backend)}):</strong></div>
        <div style="margin-top:5px;">${renderMathBox(eqTxt, true)}</div>
        <div class="step-meta" style="margin-top:6px;">Round-Trip Confirmation: ${esc(res.round_trip_english)}</div>
        ${res.target_quantity ? `<div class="step-meta">Target Query: <span class="math-inline">${renderMathExpr(res.target_quantity)}</span> (${esc(res.target_aggregator || 'exact')})</div>` : ''}
        ${res.lean4_draft ? `<pre class="eq-code raw-code" style="margin-top:6px;white-space:pre-wrap;">${esc(res.lean4_draft)}</pre>` : ''}
      </div>
    `;
  } catch (e) { showToast('Translate error: ' + e.message); }
}

async function translateAndSolveUI(btn) {
  const txt = document.getElementById('engInput').value.trim();
  if (!txt) return;
  try {
    showToast('Translating English -> Formal math & verifying...');
    const res = await apiPost('/api/translate-solve', { text: txt, run_lean4: true, record_memory: false }, btn);
    const l4Badge = res.lean4_verified ? '<span class="badge b-verified">Lean 4 Verified</span>' : '';
    document.getElementById('solveResult').innerHTML = `
      <div class="sub-row">
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          ${verdictBadge(res.status)} ${l4Badge}
          <strong>Answer: ${esc(res.final_answer ?? JSON.stringify(res.solutions))}</strong>
        </div>
        <div class="step-meta" style="margin-top:6px;"><strong>Formalized:</strong></div>
        ${res.plan.equations.length ? renderMathBox(res.plan.equations, true) : `<div class="step-meta">${esc(res.plan.round_trip_english)}</div>`}
        <div class="step-meta" style="margin-top:4px;white-space:pre-line;">${esc(res.round_trip_english)}</div>
        ${res.lean4_code ? `<details><summary>Lean 4 Formal Proof / Receipt</summary><pre class="eq-code raw-code" style="white-space:pre-wrap;">${esc(res.lean4_code)}</pre></details>` : ''}
      </div>
    `;
  } catch (e) { showToast('Solve error: ' + e.message); }
}

async function draftStage8FromEnglish(btn) {
  const stmt = document.getElementById('f8Statement').value.trim();
  if (!stmt) { showToast('Enter a theorem statement first.'); return; }
  try {
    const res = await apiPost('/api/translate', { text: stmt }, btn);
    if (res.lean4_draft) {
      document.getElementById('f8LeanCode').value = res.lean4_draft;
      showToast('Drafted Lean 4 theorem skeleton from English statement!');
    } else {
      showToast('Formalized to: ' + res.round_trip_english);
    }
  } catch (e) { showToast('Draft error: ' + e.message); }
}

async function autoProveStage8(btn) {
  const code = document.getElementById('f8LeanCode').value.trim();
  const outEl = document.getElementById('f8Result');
  if (!code) { showToast('Paste a theorem header ending in `:= by sorry` first.'); return; }
  try {
    outEl.style.color = 'var(--muted)';
    outEl.textContent = 'Running Lean 4 Mathlib iterative tactic search...';
    const res = await apiPost('/api/frontier/auto-prove', { lean_target: code, submit: false }, btn);
    if (res.proved) {
      document.getElementById('f8LeanCode').value = res.full_lean_code;
      outEl.style.color = 'var(--emerald)';
      outEl.textContent = `PROVED (${res.winning_label}, ${res.elapsed_ms} ms) — review and click Verify & Submit!`;
      showToast(`Auto-Proved via '${res.winning_label}'!`);
    } else {
      outEl.style.color = 'var(--amber)';
      outEl.textContent = `Not yet proved (${res.attempts} attempt(s)): ${res.error_summary || 'Try external LLM or custom tactic'}`;
    }
  } catch (e) { showToast('Auto-Prove error: ' + e.message); }
}

async function runExternalBenchmark(btn) {
  try {
    showToast('Running held-out competition word & Lean 4 MiniF2F benchmark...');
    const res = await apiPost('/api/benchmarks/run', { run_lean4: true, include_lean_track: true, record_memory: true }, btn);
    showToast(`Benchmark: Word ${res.word_passed}/${res.word_total} • Lean ${res.lean_passed}/${res.lean_total} (${Math.round(res.overall_rate * 100)}%, ${res.elapsed_sec}s)`);
    await loadProgress();
  } catch (e) { showToast('Benchmark error: ' + e.message); }
}

function renderEvolvingBotSvg(stage, mood, subCode) {
  const lv = Math.max(1, Number(stage || 1));
  const coreCol = lv >= 8 ? '#5eead4' : (lv >= 5 ? '#a78bfa' : (lv >= 3 ? '#34d399' : '#38bdf8'));
  const auraCol = mood === 'stumped' ? '#f59e0b' : (mood === 'solved' ? '#34d399' : (mood === 'shield' ? '#fbbf24' : coreCol));
  const mindDots = lv >= 5
    ? `<circle cx="34" cy="36" r="4.5" fill="#e0f2fe"/><circle cx="126" cy="36" r="4.5" fill="#67e8f9"/><circle cx="34" cy="94" r="4.5" fill="#fcd34d"/><circle cx="126" cy="94" r="4.5" fill="#c4b5fd"/>`
    : (lv >= 3 ? `<circle cx="36" cy="64" r="4" fill="#34d399"/><circle cx="124" cy="64" r="4" fill="#34d399"/>` : '');
  const leanRing = lv >= 3
    ? `<circle class="bot-ring" cx="80" cy="64" r="44" fill="none" stroke="${auraCol}" stroke-width="1.8" stroke-dasharray="6 5" opacity="0.72"/>`
    : '';
  const nexusAura = lv >= 7
    ? `<circle cx="80" cy="64" r="53" fill="none" stroke="#818cf8" stroke-width="1.2" stroke-dasharray="3 6" opacity="0.65"/>`
    : '';
  const eyes = mood === 'stumped'
    ? `<path d="M64 56 L72 64 M72 56 L64 64 M88 56 L96 64 M96 56 L88 64" stroke="#fbbf24" stroke-width="2.6" stroke-linecap="round"/>`
    : (mood === 'solved'
      ? `<path d="M63 61 Q68 54 73 61 M87 61 Q92 54 97 61" fill="none" stroke="#34d399" stroke-width="2.6" stroke-linecap="round"/>`
      : `<circle cx="68" cy="60" r="4.2" fill="${auraCol}"/><circle cx="92" cy="60" r="4.2" fill="${auraCol}"/>`);
  const crest = lv >= 8
    ? `<polygon points="80,10 86,22 74,22" fill="${auraCol}"/>`
    : `<rect x="76" y="16" width="8" height="8" rx="2" fill="${auraCol}"/>`;
  return `<svg viewBox="0 0 160 128" width="146" height="126" xmlns="http://www.w3.org/2000/svg">` +
    `${nexusAura}${leanRing}${mindDots}` +
    `<g class="bot-body">` +
    `<line x1="80" y1="22" x2="80" y2="34" stroke="${auraCol}" stroke-width="2"/>${crest}` +
    `<rect x="50" y="34" width="60" height="48" rx="14" fill="#0f172a" stroke="${auraCol}" stroke-width="2.5"/>` +
    `<rect x="57" y="43" width="46" height="30" rx="8" fill="#1e293b"/>` +
    `<g class="bot-core">${eyes}</g>` +
    `<path d="${mood === 'stumped' ? 'M69 78 Q80 73 91 78' : 'M68 74 Q80 81 92 74'}" fill="none" stroke="${auraCol}" stroke-width="2" stroke-linecap="round"/>` +
    `<rect x="64" y="84" width="32" height="20" rx="6" fill="#0f172a" stroke="${coreCol}" stroke-width="1.8"/>` +
    `<text x="80" y="98" text-anchor="middle" fill="${coreCol}" font-size="9.5" font-weight="700" font-family="monospace">L${esc(subCode || lv)}</text>` +
    `</g></svg>`;
}

function renderBotArenaHeader(ev, moodOverride) {
  const stage = ev ? (ev.highest_verified_stage || 0) : 0;
  const l9 = ev && ev.level9_grind ? ev.level9_grind : {};
  const subCode = stage >= 8 ? (l9.smoothed_level_code || '8.1') : String(stage || 0);
  const mood = moodOverride || BOT_CURRENT_MOOD || 'idle';
  BOT_CURRENT_MOOD = mood;
  const stageEl = document.getElementById('botStageBox');
  const svgEl = document.getElementById('botAvatarSvg');
  const lvlBadge = document.getElementById('botLevelBadge');
  const moodBadge = document.getElementById('botMoodBadge');
  const titleEl = document.getElementById('botEvolutionTitle');
  const specEl = document.getElementById('botEvolutionSpec');
  const stmpEl = document.getElementById('autoStumperStrip');
  if (stageEl) stageEl.className = `bot-stage-box bot-mood-${mood}`;
  if (svgEl) svgEl.innerHTML = renderEvolvingBotSvg(stage, mood, subCode);
  if (lvlBadge) lvlBadge.textContent = stage >= 8 ? `Level ${subCode} • Frontier` : `Stage ${stage}/8`;
  if (moodBadge) {
    const moodMap = {
      idle: ['b-winner', 'READY TO QUIZ'],
      thinking: ['b-partial', 'SOLVING...'],
      solved: ['b-verified', 'VERIFIED PASS'],
      shield: ['b-winner', 'TRAP GUARDED'],
      stumped: ['b-rejected', 'BOT STUMPED!'],
    };
    const mPair = moodMap[mood] || moodMap.idle;
    moodBadge.className = `badge ${mPair[0]}`;
    moodBadge.textContent = mPair[1];
  }
  const evoTitles = [
    'Seed Brain', 'Symbolic Apprentice', 'Theorem & Lean Scholar', 'Graduate Tactician',
    'Mathlib Analyst', 'Pure 4-Mind Autonomy', 'Bridge Synthesizer', 'Frontier Researcher', 'Millennium Nexus',
  ];
  if (titleEl) {
    titleEl.textContent = stage >= 8 && l9.smoothed_level_label
      ? l9.smoothed_level_label
      : `Stage ${stage} • ${evoTitles[Math.min(8, Math.max(0, stage))]}`;
  }
  if (specEl) {
    const fallbackLlm = LAST_STATUS_DATA && LAST_STATUS_DATA.llm_stack ? LAST_STATUS_DATA.llm_stack : {};
    const llmName = formatLlmShortLabel((l9.llm_stack || {}).primary_model || fallbackLlm.primary_model || 'offline');
    const ss = l9.stumper_stats || {};
    specEl.textContent = `Active LLM: ${llmName} • Stumper Duels: ${ss.duels || 0} (SER5 wins ${ss.ser5_wins || 0}, LLM stumped ${ss.llm_stumped || 0})`;
  }
  if (stmpEl) {
    const ss = l9.stumper_stats || {};
    const lat = ss.latest;
    if (lat) {
      const llmNote = lat.llm_challenger && lat.llm_challenger.configured
        ? ` • LLM (${esc(lat.llm_challenger.model)}): ${lat.llm_challenger.stumped ? '<strong style="color:var(--emerald);">STUMPED!</strong>' : 'Solved'}`
        : '';
      stmpEl.innerHTML = `<div><strong>Latest Stumper Duel:</strong> ${esc(lat.title)}</div>` +
        `<div class="eq-code" style="margin:3px 0;font-size:0.72rem;">${esc((lat.equations || []).join(' ; '))}</div>` +
        `<div class="step-meta" style="font-size:0.71rem;">Winner: <strong>${esc(lat.winner_bot_id || 'none')}</strong> • Rivals stumped: ${esc((lat.rivals_stumped || []).length)}${llmNote}</div>`;
    }
  }
}

async function dealQuizProblemUI(btn) {
  try {
    const lvl = document.getElementById('quizLevelSelect').value || 'auto';
    const d = await fetchJsonWithTimeout('/api/quiz/deal?level=' + encodeURIComponent(lvl), 10000);
    document.getElementById('quizModeSelect').value = d.mode || 'equation';
    document.getElementById('quizPromptInput').value = d.prompt || '';
    document.getElementById('quizExpectedInput').value = d.expected || '';
    document.getElementById('quizHintMeta').textContent = `${d.title || 'Challenge'}${d.hint ? ' — ' + d.hint : ''}`;
    renderBotArenaHeader(LAST_EVOLUTION, 'idle');
  } catch (e) { showToast('Deal error: ' + e.message); }
}

async function runQuizUI(btn) {
  const mode = document.getElementById('quizModeSelect').value;
  const prompt = document.getElementById('quizPromptInput').value.trim();
  const expected_answer = document.getElementById('quizExpectedInput').value.trim();
  const challenge_llm = Boolean(document.getElementById('quizChallengeLlm').checked);
  if (!prompt) { showToast('Enter a quiz problem first.'); return; }
  const outEl = document.getElementById('quizResultBox');
  renderBotArenaHeader(LAST_EVOLUTION, 'thinking');
  outEl.innerHTML = '<div class="step-meta">Bot is analyzing steps and running verification gates...</div>';
  try {
    const res = await apiPost('/api/quiz/run', { mode, prompt, expected_answer, challenge_llm, run_lean4: true }, btn);
    QUIZ_SCORE.total += 1;
    if (res.bot_stumped) {
      QUIZ_SCORE.stumped += 1;
      QUIZ_SCORE.streak = 0;
    } else {
      QUIZ_SCORE.passed += 1;
      QUIZ_SCORE.streak += 1;
    }
    document.getElementById('quizScoreBadge').textContent =
      `Quizzes ${QUIZ_SCORE.total} • Passed ${QUIZ_SCORE.passed} • Stumped ${QUIZ_SCORE.stumped} • Streak ${QUIZ_SCORE.streak}`;
    renderBotArenaHeader(LAST_EVOLUTION, res.mood || 'idle');
    const framesHtml = (res.frames || []).map((f, idx) =>
      `<div style="padding:3px 6px;border-left:2px solid ${f.ok === '1' ? 'var(--emerald)' : 'var(--amber)'};margin:3px 0;font-size:0.77rem;">` +
      `<strong>${esc(f.stage)}</strong> [${esc(f.action)}]: ${esc(f.detail)}</div>`
    ).join('');
    let llmHtml = '';
    if (res.llm_side) {
      const ls = res.llm_side;
      if (!ls.configured) {
        llmHtml = `<div class="step-meta" style="margin-top:6px;">LLM Challenger: unconfigured</div>`;
      } else {
        const ltxt = ls.answer || ls.tactic || ls.verdict || (ls.proved ? 'PROVED' : 'No solution');
        llmHtml = `<div style="margin-top:6px;padding:6px 8px;border-radius:8px;border:1px solid rgba(167,139,250,0.35);background:rgba(139,92,246,0.08);font-size:0.78rem;">` +
          `<strong>LLM Race (${esc(ls.model || 'LLM')}):</strong> ${ls.stumped ? '<span style="color:var(--amber);font-weight:700;">STUMPED!</span>' : '<span style="color:var(--emerald);font-weight:700;">MATCHED/SOLVED</span>'} • ${esc(ltxt)}` +
          `</div>`;
      }
    }
    const badgeCls = res.bot_stumped ? 'b-rejected' : 'b-verified';
    const badgeLbl = res.bot_stumped ? 'STUMPED / MISSED' : `${res.status} ✓`;
    outEl.innerHTML = `<div class="sub-row" style="margin-top:4px;">` +
      `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">` +
      `<span><span class="badge ${badgeCls}">${esc(badgeLbl)}</span> <strong>Answer:</strong> ${esc(res.answer)}</span>` +
      `<span class="step-meta">${esc(res.elapsed_ms)} ms</span></div>` +
      `${res.summary ? `<div class="step-meta" style="margin-top:4px;">${esc(res.summary)}</div>` : ''}` +
      `${framesHtml}${llmHtml}` +
      `${res.lean_code ? `<details><summary>Lean 4 Receipt</summary><pre class="eq-code raw-code" style="white-space:pre-wrap;">${esc(res.lean_code)}</pre></details>` : ''}` +
      `</div>`;
  } catch (e) {
    renderBotArenaHeader(LAST_EVOLUTION, 'stumped');
    outEl.innerHTML = `<div class="step-meta" style="color:var(--red);">${esc(e.message)}</div>`;
  }
}

async function triggerStumperDuelUI(btn) {
  try {
    showToast('Forging fresh SymPy stumper traps & launching bot duel...');
    const res = await apiPost('/api/stumper/duel', { challenge_count: 2, include_llm: true }, btn);
    showToast(`Stumper Duel: SER5 ${res.ser5_wins}/${res.duels_fought} wins • Rivals stumped=${res.rivals_stumped} • LLM stumped=${res.llm_stumped_count}`);
    LAST_PROGRESS_SIG = '';
    await loadProgress();
    await loadDailyArena();
    await loadLeaderboard();
  } catch (e) { showToast('Stumper Duel error: ' + e.message); }
}

async function runLlmBenchmarkUI(btn) {
  try {
    showToast('Running Held-Out LLM Benchmark (Word Formalization + Lean 4 Proof + Traps)...');
    const res = await apiPost('/api/benchmarks/llm', { include_lean_track: true, record_memory: true, max_items_per_track: 6 }, btn);
    if (!res.configured) {
      showToast(res.error || 'No LLM configured');
      return;
    }
    showToast(`LLM Bench (${res.model}): ${Math.round((res.overall_rate || 0) * 100)}% (Word ${res.word_passed}/${res.word_total}, Lean ${res.lean_passed}/${res.lean_total}, Traps ${res.trap_passed}/${res.trap_total})`);
    LAST_PROGRESS_SIG = '';
    await loadProgress();
  } catch (e) { showToast('LLM Benchmark error: ' + e.message); }
}

async function exportLlmBundle(btn) {
  try {
    const res = await apiPost('/api/finetune/export-llm', {}, btn);
    showToast(`Exported ${res.sft_count} SFT / ${res.dpo_count} DPO + Modelfile + LoRA trainer script!`);
  } catch (e) { showToast('Export error: ' + e.message); }
}

function renderStage8QueuePanel(data) {
  const qEl = document.getElementById('s8QueueList');
  if (!qEl || !Array.isArray(data.queue_items)) return;
  const rows = filterQueueRows(data.queue_items, S8_FILTER);
  qEl.innerHTML = renderQueueRowsHtml(
    rows,
    `No queue targets match filter "${S8_FILTER}". Click "Load Stage 9 + Open Packs" or "Generate Practice Conjectures".`,
    24,
  );
}

async function loadStage8Roadmap() {
  return runSingleFlight('stage8', async () => {
    try {
      const data = await fetchJsonWithTimeout('/api/stage8/curriculum', 15000);
      LAST_STAGE8_DATA = data;
      const qs = data.queue_stats || {};
      const l9 = data.level9_grind || null;
      const s8Sig = JSON.stringify([
        qs,
        data.readiness_record ? [data.readiness_record.tier, data.readiness_record.last_pass_rate] : null,
        data.prover_model,
        data.researcher_model,
        data.llm_model,
        l9 ? [l9.proved_count, l9.total_count, l9.overall_pct, l9.anti_spin_locked] : null,
        (data.queue_items || []).map(x => `${x.id}:${x.status}:${x.attempts || 0}`),
      ]);
      if (s8Sig === LAST_STAGE8_SIG) return;
      LAST_STAGE8_SIG = s8Sig;
      const rr = data.readiness_record || null;
      const proverTag = data.prover_configured
        ? `<span class="badge b-verified">Prover: ${esc(data.prover_model || 'configured')} (${esc(data.prover_provider || 'API')})</span>`
        : `<span class="badge b-unsolved">No Remote Prover in .env</span>`;
      const resTag = data.researcher_configured
        ? `<span class="badge b-winner">Researcher: ${esc(data.researcher_model)}</span>`
        : '';
      const localTag = data.llm_configured
        ? `<span class="badge">Local Bridge: ${esc(data.llm_model || 'configured')}</span>`
        : `<span class="badge b-unsolved">Local LLM: none</span>`;
      const readyTxt = rr ? ` • Last Readiness Tier ${esc(rr.tier)} (${Math.round(((rr.last_pass_rate ?? rr.pass_rate) || 0) * 100)}%)` : '';
      const meta = document.getElementById('s8StatusMeta');
      if (meta) {
        meta.innerHTML = `${proverTag} ${resTag} ${localTag} Queue: ${esc(qs.proved || 0)} proved / ${esc(qs.queued || 0)} queued / ${esc(qs.deferred || 0)} deferred (open queued=${esc(qs.external_open_queued || 0)})${readyTxt}`;
      }
      const l9Tag = document.getElementById('s8Level9Tag');
      if (l9Tag && l9) {
        l9Tag.textContent = l9.packs_loaded
          ? `LEVEL 9 GRIND: ${l9.proved_count || 0}/${l9.total_count || 0} (${l9.overall_pct || 0}%)`
          : 'LEVEL 9 READY (CLICK LOAD STAGE 9)';
        l9Tag.className = 'badge ' + (l9.packs_loaded ? 'b-verified' : 'b-winner');
      }
      const strip = document.getElementById('s8Level9Strip');
      if (strip && l9) {
        strip.innerHTML = renderLevel9StripHtml(l9);
      }
      const grid = document.getElementById('s8TracksGrid');
      if (grid && Array.isArray(data.tracks)) {
        grid.innerHTML = data.tracks.map(t => `
          <div class="step-item" style="margin:0;">
            <div style="display:flex;justify-content:space-between;gap:6px;align-items:center;">
              <strong>${esc(t.name)}</strong>
              <span class="badge">${esc(t.target_difficulty)}</span>
            </div>
            <div class="step-meta" style="margin-top:4px;">${esc(t.goal)}</div>
          </div>
        `).join('');
      }
      renderStage8QueuePanel(data);
    } catch (_) {}
  });
}

async function runStage8ReadinessExamUI(btn) {
  const outEl = document.getElementById('s8ExamResult');
  try {
    showToast('Running Stage 8 Readiness Exam (Lean 4 freeform + anti-falsehood traps + EN->Formal + LLM audit)...');
    if (outEl) outEl.innerHTML = '<div class="step-meta">Running Stage 8 Readiness Exam (~2-3 min with Lean 4 Mathlib checks)...</div>';
    const res = await apiPost('/api/stage8/readiness-exam?run_lean4=true&record=true', {}, btn);
    const p1 = res.part1_lean || {};
    const p2 = res.part2_english || {};
    const formalTag = res.formal_stack_ready ? '<span class="badge b-verified">FORMAL STACK READY</span>' : '<span class="badge b-rejected">FORMAL GAPS</span>';
    const openTag = res.open_discovery_ready ? '<span class="badge b-winner">OPEN DISCOVERY READY</span>' : '<span class="badge b-unsolved">NEEDS LLM FOR OPEN DISCOVERY</span>';
    const infraHtml = (res.infra_checks || []).map(c =>
      `<span class="badge ${c.passed ? 'b-verified' : 'b-unsolved'}" style="margin:2px;">${c.passed ? 'PASS' : 'GAP'}: ${esc(c.check)} (${esc(c.detail)})</span>`
    ).join('');
    const blockersHtml = (res.blockers || []).length
      ? `<div class="step-meta" style="margin-top:6px;color:var(--amber);">Gaps: ${res.blockers.map(b => esc(b)).join(' • ')}</div>`
      : '';
    if (outEl) {
      outEl.innerHTML = `
        <div class="sub-row">
          <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
            ${formalTag} ${openTag}
            <strong>Formal: ${esc(res.formal_passed)}/${esc(res.formal_total)} (${Math.round((res.formal_rate || 0) * 100)}%)</strong>
            <span class="step-meta">Lean 4+Traps: ${esc(p1.passed)}/${esc(p1.total)} • EN->Formal: ${esc(p2.passed)}/${esc(p2.total)} • ${esc(res.elapsed_sec)}s</span>
          </div>
          <div style="margin-top:6px;">${infraHtml}</div>
          ${blockersHtml}
        </div>
      `;
    }
    showToast(`Stage 8 Readiness: Formal ${res.formal_passed}/${res.formal_total} • OpenReady=${res.open_discovery_ready}`);
    await refreshAll();
  } catch (e) { showToast('Readiness Exam error: ' + e.message); }
}

async function runStage8DrillUI(btn) {
  try {
    showToast('Drilling next 2 Stage 8 queue targets in Lean 4...');
    const res = await apiPost('/api/stage8/drill', { limit: 2, run_lean4: true }, btn);
    showToast(`Stage 8 Drill: ${res.proved}/${res.attempted} proved (${res.elapsed_sec}s)`);
    await refreshAll();
  } catch (e) { showToast('Drill error: ' + e.message); }
}

async function runStage8GenerateUI(btn) {
  try {
    showToast('Synthesizing & counterexample-screening fresh Stage 8 practice conjectures...');
    const res = await apiPost('/api/stage8/generate', { count: 4, use_llm: true }, btn);
    showToast(`Generated +${res.enqueued} Stage 8 practice target(s) (${res.falsified_count} trap(s) filtered, ${res.elapsed_sec}s)`);
    await loadStage8Roadmap();
  } catch (e) { showToast('Generator error: ' + e.message); }
}

async function enqueueStage8TargetUI(btn) {
  const lean_text = (document.getElementById('s8EnqueueText')?.value || '').trim();
  if (!lean_text) { showToast('Paste one or more Lean 4 theorem targets first.'); return; }
  const domain = document.getElementById('s8EnqueueDomain')?.value || 'open_research';
  const is_external_open = Boolean(document.getElementById('s8EnqueueOpenFlag')?.checked);
  try {
    const res = await apiPost('/api/stage8/enqueue', { lean_text, domain, is_external_open }, btn);
    showToast(`Enqueued ${res.queued_count} Stage 8 target(s) (#${res.queued_ids.join(', ')})`);
    await loadStage8Roadmap();
  } catch (e) { showToast('Enqueue error: ' + e.message); }
}

async function loadStage8PackUI(btn) {
  try {
    showToast('Loading Millennium-Bridge & Putnam external Lean 4 problem pack into Stage 8 priority queue...');
    const res = await apiPost('/api/stage8/load-pack', {}, btn);
    if (res.loaded) {
      showToast(`Pack loaded: +${res.newly_inserted} new, ${res.requeued_deferred} deferred retried (${res.queue_stats?.external_open_queued || 0} open queued)!`);
      await refreshAll();
    } else {
      showToast('Pack error: ' + (res.error || 'not found'));
    }
  } catch (e) { showToast('Load pack error: ' + e.message); }
}

async function loadStage9PackUI(btn) {
  try {
    showToast('Loading Stage 9 Graduate v4 + Open Conjectures v5 + Blind Competition packs...');
    const res = await apiPost('/api/stage8/load-stage9', {}, btn);
    if (res.loaded) {
      showToast(`Stage 9 Packs loaded (${res.parsed_count || 0} items): +${res.newly_inserted} new, ${res.requeued_deferred} deferred retried (${res.queue_stats?.external_open_queued || 0} open queued)!`);
      await refreshAll();
    } else {
      showToast('Stage 9 pack error: ' + (res.error || 'failed'));
    }
  } catch (e) { showToast('Load Stage 9 pack error: ' + e.message); }
}

async function loadCompetitionMixUI(btn) {
  try {
    showToast('Loading verified MiniF2F + Compfiles + PutnamBench Competition Mix into priority queue...');
    const res = await apiPost('/api/stage8/load-competitions', {}, btn);
    if (res.loaded) {
      showToast(`Competition Mix loaded (${res.parsed_count || 0} verified): +${res.newly_inserted} new, ${res.requeued_deferred} deferred retried (${res.queue_stats?.external_open_queued || 0} open queued)!`);
      await refreshAll();
    } else {
      showToast('Competition Mix error: ' + (res.error || 'not found'));
    }
  } catch (e) { showToast('Load competition mix error: ' + e.message); }
}

async function loadGeometryPackUI(btn) {
  try {
    showToast('Loading Euclidean, Metric & 2D Coordinate Geometry Curriculum v6 into priority queue...');
    const res = await apiPost('/api/stage8/load-geometry', {}, btn);
    if (res.loaded) {
      showToast(`Geometry Pack v6 loaded (${res.parsed_count || 0} theorems): +${res.newly_inserted} new, ${res.requeued_deferred} deferred retried (${res.queue_stats?.external_open_queued || 0} open queued)!`);
      await refreshAll();
    } else {
      showToast('Geometry Pack v6 error: ' + (res.error || 'not found'));
    }
  } catch (e) { showToast('Load geometry pack error: ' + e.message); }
}

async function loadGeometryV7PackUI(btn) {
  try {
    showToast('Loading Advanced Euclidean Geometry Curriculum v7 (Ptolemy, Inversion, Tangency, Similarity, Nine-Point Circle)...');
    const res = await apiPost('/api/stage8/load-geometry-v7', {}, btn);
    if (res.loaded) {
      showToast(`Geometry Pack v7 loaded (${res.parsed_count || 0} theorems): +${res.newly_inserted} new, ${res.requeued_deferred} deferred retried (${res.queue_stats?.external_open_queued || 0} open queued)!`);
      await refreshAll();
    } else {
      showToast('Geometry Pack v7 error: ' + (res.error || 'not found'));
    }
  } catch (e) { showToast('Load geometry v7 pack error: ' + e.message); }
}

async function runGeometryBatteryUI(btn) {
  try {
    showToast('Running 5-Pillar Geometry Mastery Battery (Coord R1, Inequalities/Traps, Lean 4, Word-Problems, Bridges)...');
    const res = await apiPost('/api/geometry/battery', { count: 3, run_lean4: true }, btn);
    if (res.job_id) {
      pollJob(res.job_id, (r) => {
        showToast(`Geometry Battery complete: ${r.total_completed || 0} solved (coord=${r.coord_verified || 0}, lean=${r.lean_proved || 0}, traps=${r.traps_refuted || 0})!`);
      });
    } else {
      showToast(`Geometry Battery complete: ${res.total_completed || 0} solved (coord=${res.coord_verified || 0}, lean=${res.lean_proved || 0}, traps=${res.traps_refuted || 0})!`);
      await refreshAll();
    }
  } catch (e) { showToast('Geometry battery error: ' + e.message); }
}

async function runOlympiadBatteryUI(btn) {
  try {
    showToast('Running Olympiad Cross-Domain Battery (NT/Pell, Boolean/Combinatorics, Analysis, SFT/DPO Sync)...');
    const res = await apiPost('/api/olympiad/battery', { count: 3, run_lean4: true, export_distill: true }, btn);
    if (res.job_id) {
      pollJob(res.job_id, (r) => {
        showToast(`Olympiad Battery complete: ${r.total_completed || 0} solved (nt=${r.nt_completed || 0}, lean=${r.lean_proved || 0}, SFT=${r.distill_sync?.sft_count || 0})!`);
      });
    } else {
      showToast(`Olympiad Battery complete: ${res.total_completed || 0} solved (nt=${res.nt_completed || 0}, lean=${res.lean_proved || 0}, SFT=${res.distill_sync?.sft_count || 0})!`);
      await refreshAll();
    }
  } catch (e) { showToast('Olympiad battery error: ' + e.message); }
}

async function loadDefiPackUI(btn) {
  try {
    showToast('Loading DeFi Smart-Contract Invariants v1 into Stage 8 priority queue...');
    const res = await apiPost('/api/stage8/load-defi', {}, btn);
    if (res.loaded) {
      showToast(`DeFi Invariants v1 loaded (${res.parsed_count || 0} theorems): +${res.newly_inserted} new!`);
      await refreshAll();
    } else {
      showToast('DeFi pack error: ' + (res.error || 'not found'));
    }
  } catch (e) { showToast('Load DeFi pack error: ' + e.message); }
}

async function runDefiBatteryUI(btn) {
  try {
    showToast('Running 4-Pillar DeFi Z3 & Lean 4 Invariant Lab...');
    const res = await apiPost('/api/defi/battery', { count: 3, run_lean4: true, export_distill: true }, btn);
    if (res.job_id) {
      pollJob(res.job_id, (r) => {
        showToast(`DeFi Lab complete: ${r.exploits_found || 0} Z3 exploits, ${r.patches_verified || 0} UNSAT patches, ${r.lean_proved || 0} Lean invariants!`);
      });
    } else {
      showToast(`DeFi Lab complete: ${res.exploits_found || 0} Z3 exploits, ${res.patches_verified || 0} UNSAT patches, ${res.lean_proved || 0} Lean invariants!`);
      await refreshAll();
    }
  } catch (e) { showToast('DeFi lab error: ' + e.message); }
}

function loadDefiSampleUI() {
  const box = document.getElementById('defiSolSource');
  if (!box) return;
  box.value = `pragma solidity ^0.8.20;\ncontract VaultBountyTarget {\n    uint256 totalAssets;\n    uint256 totalSupply;\n    function deposit(uint256 assets) external view returns (uint256 shares) {\n        shares = (assets * totalSupply) / totalAssets;\n    }\n    function withdraw(uint256 assets) external view returns (uint256 shares) {\n        shares = (assets * totalSupply) / totalAssets;\n    }\n    function swapSpot(uint256 dx, uint256 reserveIn, uint256 reserveOut) external pure returns (uint256 out) {\n        out = (dx * reserveOut) / reserveIn;\n    }\n    function takeFee(uint256 amount) external pure returns (uint256 fee) {\n        fee = (amount * 30) / 10000;\n    }\n}`;
  showToast('Loaded sample Solidity contract — click Run Z3 + Math Bounty Audit!');
}

async function runDefiAuditUI(btn) {
  const repo_path = (document.getElementById('defiRepoPath')?.value || '').trim();
  const source_code = (document.getElementById('defiSolSource')?.value || '').trim();
  const run_slither = Boolean(document.getElementById('defiUseSlither')?.checked);
  const verify_with_forge = Boolean(document.getElementById('defiUseForge')?.checked);
  const out = document.getElementById('defiAuditResults');
  if (!repo_path && !source_code) {
    showToast('Paste Solidity code or enter a local contest repo path first.');
    return;
  }
  try {
    if (out) out.innerHTML = '<div class="step-meta">Running Z3 SMT + Slither AST + Foundry PoC verifier...</div>';
    const res = await apiPost('/api/defi/audit', { source_code, repo_path, run_slither, verify_with_forge }, btn);
    if (!out) return;
    const fnds = res.findings || [];
    const safes = res.safe_checks || [];
    const forgeTag = res.poc_verified_count ? ` • <strong style="color:var(--emerald);">${esc(res.poc_verified_count)} FORGE VERIFIED</strong>` : '';
    const slitherTag = res.slither_findings_count ? ` • Slither=${esc(res.slither_findings_count)}` : '';
    const header = `<div class="step-meta" style="margin-bottom:6px;">Scanned <strong>${esc(res.files_scanned)}</strong> file(s), <strong>${esc(res.functions_scanned)}</strong> function(s) in ${esc(res.elapsed_ms)} ms &rarr; <strong style="color:${fnds.length ? 'var(--amber)' : 'var(--emerald)'};">${esc(res.findings_count)} Finding(s)</strong> (High=${esc(res.high_count)}, Med=${esc(res.medium_count)}, Low=${esc(res.low_count)})${forgeTag}${slitherTag} • Safe Checks=${esc(safes.length)}</div>`;
    const rowsHtml = fnds.map(f => {
      const sevCls = f.severity === 'High' ? 'b-rejected' : (f.severity === 'Medium' ? 'b-partial' : 'b-unsolved');
      const vBadge = f.poc_verified
        ? '<span class="badge b-verified">FORGE VERIFIED ✓</span>'
        : (f.verification_stage === 'slither_static' ? '<span class="badge b-partial">SLITHER AST</span>' : '<span class="badge b-winner">Z3 VERIFIED</span>');
      const traceHtml = f.poc_execution_log
        ? `<details style="margin-top:4px;"><summary>Forge Execution Trace</summary><pre class="eq-code raw-code" style="white-space:pre-wrap;margin-top:4px;">${esc(f.poc_execution_log)}</pre></details>`
        : '';
      return `<div class="sub-row" style="margin-bottom:8px;${f.poc_verified ? 'border-color:rgba(16,185,129,0.55);' : ''}">` +
        `<div class="sub-head"><div><span class="badge ${sevCls}">${esc(f.severity)}</span> <strong>${esc(f.title)}</strong> <span class="step-meta">(${esc(f.file_path)}:${esc(f.line)})</span></div>${vBadge}</div>` +
        `<div class="step-meta" style="margin-top:4px;">${esc(f.summary)}</div>` +
        `<div class="evidence-line" style="margin-top:3px;"><strong>Impact:</strong> ${esc(f.economic_impact)}</div>` +
        `<div class="step-meta" style="margin-top:3px;"><strong>Witness:</strong> <code>${esc(JSON.stringify(f.z3_witness))}</code></div>` +
        `<div class="step-meta" style="margin-top:3px;"><strong>Fix:</strong> ${esc(f.fix_recommendation)}</div>` +
        `<details style="margin-top:5px;"><summary>Foundry PoC &amp; Lean 4 Invariant</summary><pre class="eq-code raw-code" style="white-space:pre-wrap;margin-top:4px;">${esc(f.foundry_poc)}</pre><pre class="eq-code raw-code" style="white-space:pre-wrap;margin-top:4px;">${esc(f.lean4_invariant)}</pre></details>` +
        traceHtml +
        `</div>`;
    }).join('');
    out.innerHTML = header + (rowsHtml || '<div class="step-meta" style="color:var(--emerald);">No vulnerabilities found across checked functions.</div>');
    loadAlerts().catch(() => {});
  } catch (e) {
    if (out) out.innerHTML = `<div class="step-meta" style="color:var(--red);">Audit error: ${esc(e.message)}</div>`;
  }
}

let BOUNTY_FOCUS_ENABLED = false;
async function loadBountyRepos() {
  try {
    const data = await fetchJsonWithTimeout('/api/bounty/repos', 8000);
    const t = data.toolchain || {};
    const tb = document.getElementById('defiToolsBadge');
    if (tb) {
      const fOk = t.ready_for_foundry ? 'Forge ✓' : 'Forge ✗';
      const sOk = t.ready_for_slither ? 'Slither ✓' : 'Slither ✗';
      tb.textContent = `${fOk} • ${sOk}`;
      tb.className = (t.ready_for_foundry && t.ready_for_slither) ? 'badge b-verified' : 'badge b-partial';
    }
    BOUNTY_FOCUS_ENABLED = Boolean(data.bounty_focus);
    const bfBtn = document.getElementById('bountyFocusBtn');
    if (bfBtn) {
      bfBtn.textContent = `Bounty Mode: ${BOUNTY_FOCUS_ENABLED ? 'ON' : 'OFF'}`;
      bfBtn.className = BOUNTY_FOCUS_ENABLED ? 'small emerald' : 'small';
    }
    const rEl = document.getElementById('watchedBountyReposList');
    const repos = data.repos || [];
    if (rEl) {
      if (!repos.length) {
        rEl.innerHTML = '<span>No contest repos in <code>data/bounty_repos/</code> yet — click <strong>Auto-Fill Live Bounties</strong> or paste a GitHub URL above.</span>';
      } else {
        rEl.innerHTML = '<strong>Watched Contest Repos:</strong> ' + repos.map(r => {
          const safePath = String(r.path || '').replace(/\\/g, '\\\\').replace(/'/g, "\\'");
          const meta = r.bounty_meta || {};
          const pot = meta.reward_pot_usd ? ` • $${Math.round(Number(meta.reward_pot_usd) / 1000)}k ${esc(meta.currency || 'USDC')}` : '';
          const subLink = meta.submission_url ? ` <a href="${esc(meta.submission_url)}" target="_blank" rel="noopener" style="color:inherit;text-decoration:underline;">[${esc(meta.platform || 'Bounty')}]</a>` : '';
          return `<span class="badge b-winner" style="margin:2px 4px 2px 0;">${esc(r.name)} (${esc(r.in_scope_files)} files${r.is_foundry ? ' • Foundry' : ''}${pot})${subLink} ` +
            `<a href="#" onclick="auditWatchedRepoUI('${safePath}');return false;" style="color:inherit;text-decoration:underline;margin-left:4px;">Deep Audit</a></span>`;
        }).join('');
      }
    }
  } catch (_) {}
}

function auditWatchedRepoUI(repoPath) {
  const inp = document.getElementById('defiRepoPath');
  if (inp) inp.value = repoPath;
  const sEl = document.getElementById('defiUseSlither');
  const fEl = document.getElementById('defiUseForge');
  if (sEl) sEl.checked = true;
  if (fEl) fEl.checked = true;
  runDefiAuditUI(null);
}

async function cloneBountyRepoUI(btn) {
  const repo_url = (document.getElementById('bountyCloneUrl')?.value || '').trim();
  if (!repo_url) { showToast('Enter a GitHub contest repo URL first.'); return; }
  const rawScope = (document.getElementById('bountyCloneScope')?.value || '').trim();
  const scope_text = rawScope ? rawScope.split(/[\s,]+/).filter(Boolean).join('\n') : '';
  try {
    showToast('Cloning & building contest repo (may take 15-45s)...');
    const res = await apiPost('/api/bounty/clone', { repo_url, scope_text }, btn);
    showToast(`${res.name}: ${res.action} (${res.in_scope_files} in-scope files, build_ok=${res.forge_build_ok})`);
    const inp = document.getElementById('defiRepoPath');
    if (inp && res.path) inp.value = res.path;
    await loadBountyRepos();
  } catch (e) { showToast('Clone error: ' + e.message); }
}

async function toggleBountyFocusUI(btn) {
  try {
    const res = await apiPost('/api/bounty/mode', { enabled: !BOUNTY_FOCUS_ENABLED }, btn);
    BOUNTY_FOCUS_ENABLED = Boolean(res.bounty_focus);
    showToast(`AutoPilot Bounty Focus Mode: ${BOUNTY_FOCUS_ENABLED ? 'ON (prioritizes contest repos + Forge PoC synthesis)' : 'OFF (balanced curriculum)'}`);
    await loadBountyRepos();
  } catch (e) { showToast('Toggle error: ' + e.message); }
}

async function syncLiveBountiesUI(btn) {
  try {
    showToast('Fetching live Cantina/Sherlock bounty repos into data/bounty_repos...');
    const res = await apiPost('/api/bounty/sync-live', { max_repos: 3, min_reward_usd: 10000, max_reward_usd: 500000 }, btn);
    showToast(`Synced ${res.cloned_count || 0} live repo(s) (${res.catalog_count || 0} live programs checked).`);
    await loadBountyRepos();
  } catch (e) { showToast('Live sync error: ' + e.message); }
}

async function runPreAuditUI(btn) {
  const target_path = (document.getElementById('defiRepoPath')?.value || '').trim();
  if (!target_path) {
    showToast('Enter a local repo folder or .sol file path first.');
    return;
  }
  const run_slither = Boolean(document.getElementById('defiUseSlither')?.checked);
  const verify_with_forge = Boolean(document.getElementById('defiUseForge')?.checked);
  try {
    showToast('Generating client Pre-Audit deliverables & Foundry invariant fuzz suite...');
    const res = await apiPost('/api/bounty/pre-audit', {
      target_path,
      run_slither,
      verify_with_forge,
      run_invariant_fuzz: true,
    }, btn);
    const out = document.getElementById('defiAuditResults');
    if (out) {
      out.innerHTML = '';
      const box = document.createElement('div');
      box.className = 'card';
      box.style.marginTop = '8px';
      const title = document.createElement('div');
      title.style.fontWeight = '700';
      const sevs = res.severity_counts || {};
      const fuzzTxt = res.forge_fuzz_passed === true ? 'PASS' : (res.forge_fuzz_passed === false ? 'FAIL' : 'SKIPPED');
      title.textContent = `Pre-Audit Ready: ${res.slug || ''} · Findings ${res.findings_count || 0} (H=${sevs.High || 0}, M=${sevs.Medium || 0}, L=${sevs.Low || 0}) · Forge Verified ${res.poc_verified_count || 0} · Invariant Fuzz: ${fuzzTxt}`;
      box.appendChild(title);
      const links = document.createElement('div');
      links.style.display = 'flex';
      links.style.gap = '10px';
      links.style.flexWrap = 'wrap';
      links.style.marginTop = '6px';
      const slugEnc = encodeURIComponent(res.slug || '');
      for (const [label, fname] of [
        ['Open HTML Report', 'PRE_AUDIT_REPORT.html'],
        ['Markdown Report', 'PRE_AUDIT_REPORT.md'],
        ['InvariantPreAudit.t.sol', 'InvariantPreAudit.t.sol'],
        ['report.json', 'report.json'],
      ]) {
        const a = document.createElement('a');
        a.href = `./api/bounty/pre-audits/${slugEnc}/${fname}`;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        a.textContent = label;
        a.style.color = '#58a6ff';
        links.appendChild(a);
      }
      box.appendChild(links);
      out.appendChild(box);
    }
    showToast(`Pre-Audit package ready: ${res.slug || ''}`);
  } catch (e) { showToast('Pre-Audit error: ' + e.message); }
}

async function enableBrowserNotificationsUI() {
  if (!('Notification' in window)) {
    showToast('This browser does not support desktop notifications.');
    return;
  }
  const perm = await Notification.requestPermission();
  showToast(perm === 'granted' ? 'Browser desktop popups enabled!' : `Notification permission: ${perm}`);
}

function maybeNotifyBrowser(al) {
  try {
    const frontierOnly = Boolean(document.getElementById('alertFrontierOnly')?.checked);
    const cat = String((al && al.category) || '');
    if (frontierOnly && cat !== 'stage9_breakthrough' && cat !== 'open_conjecture_proved' && cat !== 'test_alert') {
      return;
    }
    if ('Notification' in window && Notification.permission === 'granted') {
      new Notification(al.title || 'Math Whiz Alert', { body: (al.summary || '').slice(0, 220) });
    }
  } catch (_) {}
}

async function loadAlerts() {
  return runSingleFlight('alerts', async () => {
    const data = await fetchJsonWithTimeout('/api/alerts?limit=25', 8000);
    const summ = data.summary || {};
    const cfg = data.config || {};
    const rows = data.alerts || [];

    const uBadge = document.getElementById('alertsUnreadBadge');
    if (uBadge) {
      const u = Number(summ.unread || 0);
      uBadge.textContent = `${u} NEW`;
      uBadge.className = u > 0 ? 'badge b-rejected' : 'badge b-verified';
    }
    const nBadge = document.getElementById('alertsNtfyBadge');
    if (nBadge) {
      nBadge.textContent = cfg.ntfy_configured ? `Phone Push: ntfy/${cfg.ntfy_topic}` : 'Phone Push: set ntfy topic';
      nBadge.className = cfg.ntfy_configured ? 'badge b-winner' : 'badge b-partial';
    }

    const topicEl = document.getElementById('alertNtfyTopic');
    const watchEl = document.getElementById('alertWatchDir');
    const sevEl = document.getElementById('alertMinSev');
    const winEl = document.getElementById('alertWinToast');
    const defiEl = document.getElementById('alertOnDefi');
    const openEl = document.getElementById('alertOnOpen');
    const frontierEl = document.getElementById('alertFrontierOnly');
    const editing = [topicEl, watchEl, sevEl].includes(document.activeElement);
    if (!editing && !ALERT_CFG_DIRTY) {
      if (topicEl) topicEl.value = cfg.ntfy_topic || '';
      if (watchEl) watchEl.value = cfg.bounty_watch_dir || 'data/bounty_repos';
      if (sevEl) sevEl.value = cfg.min_defi_severity || 'Medium';
      if (winEl) winEl.checked = Boolean(cfg.windows_toast_enabled);
      if (defiEl) defiEl.checked = Boolean(cfg.notify_on_defi_exploit);
      if (openEl) openEl.checked = Boolean(cfg.notify_on_open_conjecture);
      if (frontierEl) frontierEl.checked = Boolean(cfg.frontier_only);
    }

    if (rows.length) {
      const newestId = Number(rows[0].id || 0);
      if (LAST_SEEN_ALERT_ID === null) {
        LAST_SEEN_ALERT_ID = newestId;
      } else if (newestId > LAST_SEEN_ALERT_ID) {
        LAST_SEEN_ALERT_ID = newestId;
        showToast(`ALERT: ${rows[0].title}`);
        maybeNotifyBrowser(rows[0]);
      }
    } else if (LAST_SEEN_ALERT_ID === null) {
      LAST_SEEN_ALERT_ID = 0;
    }

    const alertsSig = JSON.stringify([summ, rows.slice(0, 12).map(a => `${a.id}:${a.acknowledged ? 1 : 0}`)]);
    if (alertsSig === LAST_ALERTS_SIG) return;
    LAST_ALERTS_SIG = alertsSig;

    const box = document.getElementById('moneyAlertsList');
    if (!box) return;
    if (!rows.length) {
      box.innerHTML = '<div class="step-meta">No money-worthy alerts yet. Real DeFi Z3 exploits and newly proved Track E Open Conjectures / Stage 9 breakthroughs appear here automatically.</div>';
      return;
    }
    box.innerHTML = rows.slice(0, 12).map(al => {
      const sevCls = al.severity === 'High' ? 'b-rejected' : (al.severity === 'Breakthrough' ? 'b-winner' : (al.severity === 'Medium' ? 'b-partial' : 'b-verified'));
      const ch = al.channels || {};
      const ntfyTag = ch.ntfy && ch.ntfy.ok ? '<span class="badge b-verified">ntfy ✓</span>' : '';
      const winTag = ch.windows_toast && ch.windows_toast.ok ? '<span class="badge b-verified">Toast ✓</span>' : '';
      const ackBtn = al.acknowledged ? '<span class="step-meta">Read</span>' : `<button class="small" type="button" onclick="ackAlertOneUI(${esc(al.id)}, this)">Ack</button>`;
      const pocLine = al.poc_path ? `<div class="step-meta" style="margin-top:2px;"><strong>PoC:</strong> <code>${esc(al.poc_path)}</code></div>` : '';
      return `<div class="sub-row" style="margin-bottom:6px;${al.acknowledged ? 'opacity:0.72;' : ''}">` +
        `<div class="sub-head"><div><span class="badge ${sevCls}">${esc(al.severity)}</span> <strong>${esc(al.title)}</strong> <span class="step-meta">${formatDuration(al.created_at)}</span></div>` +
        `<div style="display:flex;gap:5px;align-items:center;">${ntfyTag}${winTag}${ackBtn}</div></div>` +
        `<div class="step-meta" style="margin-top:3px;">${esc(al.summary)}</div>${pocLine}</div>`;
    }).join('');
  });
}

async function saveAlertConfigUI(btn) {
  try {
    const payload = {
      ntfy_topic: (document.getElementById('alertNtfyTopic')?.value || '').trim(),
      bounty_watch_dir: (document.getElementById('alertWatchDir')?.value || 'data/bounty_repos').trim(),
      min_defi_severity: document.getElementById('alertMinSev')?.value || 'Medium',
      windows_toast_enabled: Boolean(document.getElementById('alertWinToast')?.checked),
      notify_on_defi_exploit: Boolean(document.getElementById('alertOnDefi')?.checked),
      notify_on_open_conjecture: Boolean(document.getElementById('alertOnOpen')?.checked),
      frontier_only: Boolean(document.getElementById('alertFrontierOnly')?.checked),
    };
    const res = await apiPost('/api/alerts/config', payload, btn);
    ALERT_CFG_DIRTY = false;
    showToast(res.ntfy_configured ? `Saved! Phone push active on ntfy.sh/${res.ntfy_topic}` : 'Saved local alert & bounty watcher settings.');
    await loadAlerts();
  } catch (e) { showToast('Save alert config error: ' + e.message); }
}

async function sendTestAlertUI(btn) {
  try {
    const res = await apiPost('/api/alerts/test', {}, btn);
    const ch = res.channels || {};
    const parts = [];
    if (ch.ntfy && ch.ntfy.ok) parts.push('ntfy ✓');
    else if (ch.ntfy && ch.ntfy.error) parts.push('ntfy err: ' + ch.ntfy.error);
    if (ch.windows_toast && ch.windows_toast.ok) parts.push('WinToast ✓');
    showToast(`Test alert sent! (${parts.join(' • ') || 'Web Inbox ✓'})`);
    await loadAlerts();
  } catch (e) { showToast('Test alert error: ' + e.message); }
}

async function ackAlertOneUI(alertId, btn) {
  try {
    await apiPost('/api/alerts/ack', { alert_id: alertId }, btn);
    await loadAlerts();
  } catch (e) { showToast('Error: ' + e.message); }
}

async function ackAllAlertsUI(btn) {
  try {
    await apiPost('/api/alerts/ack', {}, btn);
    showToast('Marked all alerts as read.');
    await loadAlerts();
  } catch (e) { showToast('Error: ' + e.message); }
}

async function scanBountyWatchUI(btn) {
  try {
    const watch_dir = (document.getElementById('alertWatchDir')?.value || '').trim();
    const res = await apiPost('/api/bounty/watch-scan', { watch_dir, force_rescan: true, deep_verify: true }, btn);
    showToast(`Scanned ${res.repos_scanned || 0} repo(s) / ${res.files_scanned || 0} file(s): ${res.findings_count || 0} findings, ${res.poc_verified_count || 0} Forge-verified, ${res.alerted_count || 0} alerts!`);
    await loadAlerts();
  } catch (e) { showToast('Bounty scan error: ' + e.message); }
}

async function downloadAllSwarm(btn) {
  try {
    const res = await apiPost('/api/swarm/download-all', {}, btn);
    showToast(`Downloaded ${res.downloaded_count} equation(s) into queue (${res.skipped_existing} already queued).`);
    await refreshAll();
  } catch (e) { showToast('Error: ' + e.message); }
}

async function downloadOneSwarm(challengeId, btn) {
  try {
    const res = await apiPost('/api/swarm/download', { challenge_id: challengeId }, btn);
    showToast(`Downloaded equation into queue (problem #${res.problem_id}).`);
    await refreshAll();
  } catch (e) { showToast('Error: ' + e.message); }
}

async function fineTuneBot(btn) {
  const epochs = parseInt(document.getElementById('ftEpochs').value || '8', 10);
  const lr = parseFloat(document.getElementById('ftLr').value || '0.001');
  const blendVal = document.getElementById('ftBlend').value;
  const requireGatekeeper = document.getElementById('ftGatekeeper').checked;
  const payload = { epochs, lr, require_gatekeeper: requireGatekeeper };
  if (blendVal) payload.neural_blend = parseFloat(blendVal);
  await sendInterrupt('finetune', payload, btn, 'Fine-Tune queued (will run cleanly between worker steps)...', (res) => {
    document.getElementById('ftResult').textContent =
      `Loss=${res.final_loss !== null ? res.final_loss.toFixed(4) : 'n/a'} • Promoted=${res.promoted} • ${res.reason}`;
    showToast(`Fine-tune complete: ${res.reason}`);
  });
}

async function loadDailyArena() {
  const data = await fetch('/api/league/daily').then(r => r.json());
  const container = document.getElementById('tab-arena');
  if (!data.challenges.length) {
    container.innerHTML = `<div class="card">No daily debate challenges yet. Submit a discovery from your Trophy Shelf or tap <strong>Run Daily Debate</strong>!</div>`;
    return;
  }
  container.innerHTML = data.challenges.map(ch => {
    const deb = ch.debate;
    const argsHtml = deb && deb.arguments ? `<ul>${deb.arguments.map(a => `<li>${esc(a)}</li>`).join('')}</ul>` : '';
    const subsHtml = ch.submissions.map(sub => `
      <div class="sub-row">
        <div class="sub-head">
          <div>
            <strong>${esc(sub.display_name)}</strong>
            ${sub.is_winner ? '<span class="badge b-winner">Best of Bunch</span>' : ''}
            ${verdictBadge(sub.verdict)}
            ${sub.critic_downgraded ? '<span class="badge b-partial">Critic Downgraded</span>' : ''}
          </div>
          <div style="font-size:0.83rem;">
            Score: <strong>${Number(sub.score).toFixed(1)}</strong> | Cycles: ${esc(sub.cycles_used)} | Exact: ${esc(sub.exact_symbolic_count)} | Peak AST: ${esc(sub.peak_complexity)}
          </div>
        </div>
        <div class="step-meta" style="margin-top:4px;">Replay: ${sub.replay_ok ? 'PASS' : 'FAIL'} (${esc(sub.replay_note)})${sub.critic_note ? ' • ' + esc(sub.critic_note) : ''}</div>
        <div class="eq-code" style="margin-top:6px;">Solutions: ${esc(JSON.stringify(sub.solutions))}</div>
        <details>
          <summary>View Think Trace (${sub.trace_steps.length} step(s))</summary>
          ${renderTraceSteps(sub.trace_steps)}
        </details>
      </div>
    `).join('');

    return `
      <div class="card">
        <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
          <h2>${esc(ch.title)}</h2>
          <span class="step-meta">${esc(ch.source)}</span>
        </div>
        ${renderMathBox(ch.equations || [])}
        ${deb ? `<div class="debate-box"><strong>Debate Ruling:</strong> ${esc(deb.summary)}${argsHtml}</div>` : ''}
        ${subsHtml}
      </div>
    `;
  }).join('');
}

async function loadSwarmLookup() {
  const q = (document.getElementById('swarmSearch')?.value || '').trim();
  const data = await fetch('/api/swarm/equations?q=' + encodeURIComponent(q)).then(r => r.json());
  const el = document.getElementById('swarmList');
  if (!data.equations.length) {
    el.innerHTML = '<div class="step-meta">No matching swarm equations found yet.</div>';
    return;
  }
  el.innerHTML = data.equations.map(item => `
    <div class="sub-row">
      <div class="sub-head">
        <div>
          <strong>${esc(item.title)}</strong>
          <span class="step-meta">(${esc(item.day_key)} • ${esc(item.source)})</span>
          ${item.winner_bot_id ? `<span class="badge b-winner">Winner: ${esc(item.winner_bot_id)}</span>` : ''}
          ${item.downloaded ? verdictBadge(item.local_verdict || 'UNSOLVED') : ''}
        </div>
        <button class="small ${item.downloaded ? '' : 'amber'}" onclick="downloadOneSwarm(${item.challenge_id}, this)">
          ${item.downloaded ? 'In My Queue' : 'Download This Equation'}
        </button>
      </div>
      <div style="margin-top:6px;">${renderMathBox(item.equations || [])}</div>
    </div>
  `).join('');
}

async function loadLeaderboard() {
  const data = await fetch('/api/league/leaderboard').then(r => r.json());
  const rows = data.bots.map((b, i) => `
    <tr>
      <td>#${i + 1}</td>
      <td><strong>${esc(b.display_name)}</strong><div class="step-meta">${esc(b.specialty)}</div></td>
      <td><strong>${Math.round(b.elo)}</strong></td>
      <td>${esc(b.wins)}</td>
      <td>${esc(b.critic_bounties)}</td>
      <td>${esc(b.submissions)}</td>
    </tr>
  `).join('');
  document.getElementById('tab-leaderboard').innerHTML = `
    <div class="card">
      <h2>League Bot Standings</h2>
      <table>
        <thead><tr><th>Rank</th><th>Bot</th><th>Elo</th><th>Wins</th><th>Critic Bounties</th><th>Entries</th></tr></thead>
        <tbody>${rows || '<tr><td colspan="6">Submit a discovery or run a debate round to populate standings.</td></tr>'}</tbody>
      </table>
    </div>
  `;
}

async function loadPvpArena() {
  try {
    const div = document.getElementById('pvpDivFilter')?.value || 'ALL';
    const [chData, lbData] = await Promise.all([
      fetch('/api/pvp/challenges?division=' + encodeURIComponent(div), { cache: 'no-store' }).then(r => r.json()),
      fetch('/api/pvp/leaderboard', { cache: 'no-store' }).then(r => r.json()),
    ]);
    const lbBox = document.getElementById('pvpLeaderboardBox');
    if (lbBox) {
      const lMap = (lbData.learning_stats && lbData.learning_stats.by_bot) ? lbData.learning_stats.by_bot : {};
      const lRows = Object.values(lMap);
      const learnStrip = lRows.length ? `
        <div class="style-pills" style="margin-bottom:8px;">
          ${lRows.map(ls => `<span class="sp-pill sp-creative">${esc(ls.bot_id)}: ${ls.total_matches_learned || 0} matches • +${ls.total_traces_added || 0} traces • +${ls.total_dpo_pairs_added || 0} DPO • ${ls.total_opp_wins_studied || 0} opp studied</span>`).join('')}
        </div>` : '';
      const bRows = (lbData.bots || []).map((b, idx) => `
        <tr>
          <td>#${idx + 1}</td>
          <td><strong>${esc(b.display_name)}</strong> ${b.is_external ? '<span class="badge b-winner">EXTERNAL</span>' : '<span class="badge">HOST</span>'}<div class="step-meta">${esc(b.architecture || b.specialty)}${b.author ? ' • by ' + esc(b.author) : ''}</div></td>
          <td><strong>${Math.round(b.elo)}</strong></td>
          <td>${esc(b.wins)}</td>
          <td>${esc(b.critic_bounties)}</td>
          <td>${esc(b.submissions)}</td>
        </tr>
      `).join('');
      lbBox.innerHTML = `${learnStrip}<table><thead><tr><th>Rank</th><th>Bot</th><th>Elo</th><th>Wins</th><th>Critic Bounties</th><th>Entries</th></tr></thead><tbody>${bRows || '<tr><td colspan="6">No bots registered yet.</td></tr>'}</tbody></table>`;
    }
    const chBox = document.getElementById('pvpChallengesBox');
    if (chBox) {
      const list = chData.challenges || [];
      if (!list.length) {
        chBox.innerHTML = '<div class="step-meta">No PvP challenges for this division yet.</div>';
        return;
      }
      chBox.innerHTML = list.map(ch => {
        const match = ch.match;
        const subs = (ch.submissions || []).map(s => {
          const sb = (s.answer_payload && s.answer_payload.style_breakdown) ? s.answer_payload.style_breakdown : null;
          const styleHtml = (sb && !sb.gated) ? `
            <div class="style-pills">
              <span class="sp-pill sp-form">Form ${Number(sb.form || 0).toFixed(1)}</span>
              <span class="sp-pill sp-creative">Creative ${Number(sb.creativity || 0).toFixed(1)}</span>
              <span class="sp-pill sp-moves">Moves ${Number(sb.moves || 0).toFixed(1)}</span>
              <span class="sp-pill sp-pace">Pace ${Number(sb.pace || 0).toFixed(1)}</span>
              <span class="sp-pill sp-bold">Bold ${Number(sb.boldness || 0).toFixed(1)}</span>
              <span class="sp-pill">Style +${Number(sb.style_total || 0).toFixed(1)}</span>
            </div>` : '';
          return `
          <div class="sub-row" style="margin-top:6px;">
            <div class="sub-head">
              <div><strong>${esc(s.display_name)}</strong> ${s.is_winner ? '<span class="badge b-winner">WINNER</span>' : ''} <span class="badge ${s.verified_ok ? 'b-verified' : 'b-rejected'}">${esc(s.verdict)}</span></div>
              <div class="step-meta">Score: <strong>${Number(s.score).toFixed(1)}</strong> • ${Math.round(s.elapsed_ms)} ms</div>
            </div>
            ${styleHtml}
            <div class="step-meta">${esc(s.notes)}${s.critic_note ? ' • ' + esc(s.critic_note) : ''}</div>
          </div>`;
        }).join('');
        return `
          <div class="sub-row" style="margin-bottom:10px;">
            <div class="sub-head">
              <div><strong>#${esc(ch.id)} ${esc(ch.title)}</strong> <span class="badge">${esc(ch.division)}</span></div>
              <span class="step-meta">${esc(ch.day_key)}</span>
            </div>
            <pre class="eq-code" style="margin-top:6px;white-space:pre-wrap;">${esc(ch.prompt)}</pre>
            ${match ? `<div class="debate-box" style="margin-top:6px;"><strong>Match Verdict:</strong> ${esc(match.summary)}</div>` : '<div class="step-meta" style="margin-top:4px;">Open — click Enter Host SER5 or submit via external bot!</div>'}
            ${subs}
          </div>
        `;
      }).join('');
    }
  } catch (_) {}
}

async function registerPvpBotUI(btn) {
  const out = document.getElementById('pvpRegOut');
  const bot_id = (document.getElementById('pvpBotId')?.value || '').trim();
  const display_name = (document.getElementById('pvpBotName')?.value || '').trim() || bot_id;
  const author = (document.getElementById('pvpBotAuthor')?.value || '').trim();
  const architecture = (document.getElementById('pvpBotArch')?.value || '').trim() || 'Custom Neural / Symbolic';
  if (!bot_id) { showToast('Enter a bot-id first.'); return; }
  try {
    const res = await fetch('/api/pvp/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ bot_id, display_name, author, architecture }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'HTTP ' + res.status);
    out.style.color = 'var(--emerald)';
    out.innerHTML = `Registered <strong>${esc(data.bot.bot_id)}</strong>! Save your <code>X-Bot-Key</code> (shown once): <code>${esc(data.api_key)}</code>`;
    await loadPvpArena();
  } catch (e) {
    out.style.color = 'var(--amber)';
    out.textContent = 'Registration error: ' + e.message;
  }
}

async function runSer5PvpRoundUI(btn) {
  try {
    showToast('Entering Host SER5 into today\'s 3-division PvP challenges...');
    const res = await apiPost('/api/pvp/run-ser5', {}, btn);
    showToast(`SER5 entered ${res.ser5_entries_added} PvP challenge(s) today!`);
    await loadPvpArena();
  } catch (e) { showToast('PvP error: ' + e.message); }
}

async function setPvpStageUI(btn) {
  try {
    showToast('Mathbot setting the next PvP stage & defending scores...');
    const res = await apiPost('/api/pvp/set-stage?force_new_round=true', {}, btn);
    showToast(`Stage R${res.round_num} set (+${res.seeded_new} new, ${res.ser5_entries_added} Host scores)!`);
    await loadPvpArena();
  } catch (e) { showToast('Stage error: ' + e.message); }
}

async function learnPvpMatchesUI(btn) {
  try {
    showToast('Ingesting winning traces, style upgrades, and DPO pairs from PvP competitions...');
    const res = await apiPost('/api/pvp/learn', {}, btn);
    showToast(`Learned ${res.newly_learned_matches} match(es): +${res.traces_added} traces, +${res.dpo_pairs_added} DPO pairs!`);
    await loadPvpArena();
  } catch (e) { showToast('PvP learn error: ' + e.message); }
}

async function explainProblem(pid) {
  const el = document.getElementById('narrate_' + pid);
  if (!el) return;
  el.style.display = 'block';
  el.textContent = 'Translating proof trace...';
  try {
    const res = await fetch('/api/narrate/problem/' + pid, { cache: 'no-store' }).then(r => r.json());
    el.textContent = res.english || 'No trace recorded yet.';
  } catch (e) {
    el.textContent = 'Translation error: ' + e;
  }
}

async function loadQueue() {
  const data = await fetch('/api/problems').then(r => r.json());
  const cards = data.problems.map(p => `
    <div class="sub-row">
      <div class="sub-head">
        <div>#${esc(p.id)} ${p.sympy_stumper ? '<span class="badge b-partial">SymPy Stumper</span>' : ''} ${verdictBadge(p.verdict)}</div>
        <div style="display:flex;gap:8px;align-items:center;">
          <span class="step-meta">${esc(p.source)} • attempts=${esc(p.attempts)}</span>
          <button class="small" onclick="explainProblem(${p.id})">Explain (EN)</button>
        </div>
      </div>
      <div style="margin-top:6px;">${renderMathBox(p.equations || [])}</div>
      ${p.solutions && p.solutions.length ? `<div class="step-meta" style="margin-top:4px;">Verified: <span class="math-inline">${esc(JSON.stringify(p.solutions))}</span></div>` : ''}
      <pre id="narrate_${esc(p.id)}" class="step-meta" style="display:none;white-space:pre-wrap;margin-top:6px;background:rgba(255,255,255,0.04);padding:8px;border-radius:6px;"></pre>
    </div>
  `).join('');
  document.getElementById('tab-queue').innerHTML = `<div class="card"><h2>My Bot Working Queue</h2>${cards}</div>`;
}

async function runGradExam(btn, stage = 3) {
  try {
    const label = stage === 7
      ? 'Running Stage 7 Frontier Qualifying Exam (12 problems across NS, Riemann, Yang-Mills, P/NP, BSD + traps)...'
      : (stage === 4
          ? 'Running Stage 4 Mathlib Qualifying Exam (28 problems: Hilbert, Sobolev, Bochner, MVT, Lyapunov, Complex)...'
          : 'Running Stage 3 Early-Graduate Qualifying Exam (Descent, Recurrences, Lyapunov, Jensen)...');
    showToast(label);
    const res = await apiPost('/api/evolution/qualify?stage=' + encodeURIComponent(stage), {}, btn);
    if (stage === 7) {
      showToast(`Stage 7 Frontier Exam: ${res.passed}/${res.total} passed (Lean4=${res.lean4_verified}, Domains=${res.domains_proved}/5) • Qualified=${res.qualified}`);
    } else if (stage === 4) {
      showToast(`Stage 4 Mathlib Exam: ${res.passed}/${res.total} passed (Mathlib=${res.mathlib_verified}) • Qualified=${res.qualified}`);
    } else {
      showToast(`Stage 3 Grad Exam: ${res.passed}/${res.total} passed (Lean4=${res.lean4_verified}) • Qualified=${res.qualified}`);
    }
    await loadProgress();
    await loadStatus();
    await loadFrontier();
  } catch (e) { showToast('Error: ' + e.message); }
}

async function loadFrontier() {
  return runSingleFlight('frontier', async () => {
    try {
      const data = await fetchJsonWithTimeout('/api/frontier?limit=24', 12000);
      const sm = data.summary || {};
      const rows = data.conjectures || [];
      const frSig = JSON.stringify([sm, rows.map(c => `${c.id}:${c.status}:${c.lean4_verified ? 1 : 0}`)]);
      if (frSig === LAST_FRONTIER_SIG) return;
      LAST_FRONTIER_SIG = frSig;
      const meta = document.getElementById('frontierMeta');
      if (meta) {
        meta.textContent = `Stage 7 Lean4=${sm.frontier_lean4 || 0}/10 • Domains=${sm.frontier_domains || 0}/5 • Traps=${sm.frontier_refuted || 0} • Stage 8 Open=${sm.open_frontier_proved || 0}`;
      }
      const el = document.getElementById('frontierList');
      if (!el) return;
      if (!rows.length) {
        el.innerHTML = '<div class="step-meta">No Stage 7/8 frontier records yet. Run Frontier Attack or Stage 7 Qual!</div>';
        return;
      }
      el.innerHTML = rows.map(c => {
        const dag = (c.lemma_dag || []).map(n => `<span class="badge" style="margin-right:4px;">${esc(n.id)}: ${esc(n.status)}</span>`).join('');
        const stCls = c.status === 'PROVED' ? 'b-verified' : (c.status === 'REFUTED' ? 'b-rejected' : 'b-unsolved');
        const openTag = c.source_kind === 'stage8_open' ? ' <span class="badge b-winner">STAGE 8 OPEN</span>' : '';
        return `
          <div class="step-item" style="margin-bottom:8px;">
            <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
              <strong>${esc(c.title)}</strong>
              <span><span class="badge">${esc(c.domain)}</span>${openTag} <span class="badge ${stCls}">${esc(c.status)}${c.lean4_verified ? ' • Lean4' : ''}</span></span>
            </div>
            ${renderMathBox([c.statement], true)}
            ${dag ? `<div style="margin:4px 0;">${dag}</div>` : ''}
            <div class="step-meta">${esc(c.proof_certificate || c.error_summary || '')}</div>
          </div>
        `;
      }).join('');
    } catch (_) {}
  });
}

async function submitStage8Open(btn) {
  const outEl = document.getElementById('f8Result');
  try {
    const title = document.getElementById('f8Title').value.trim() || 'Open Conjecture';
    const domain = document.getElementById('f8Domain').value;
    const statement = document.getElementById('f8Statement').value.trim();
    const lean4_code = document.getElementById('f8LeanCode').value;
    outEl.style.color = 'var(--muted)';
    outEl.textContent = 'Typechecking in Lean 4 + Mathlib (anti-triviality & zero-sorry gate)...';
    const res = await apiPost('/api/frontier/submit', { title, domain, statement, lean4_code }, btn);
    if (res.accepted) {
      outEl.style.color = 'var(--emerald)';
      outEl.textContent = `ACCEPTED & VERIFIED! ${res.theorem_name} (${res.elapsed_ms} ms) — Evolution Stage ${res.evolution?.highest_verified_stage || '?'}/8`;
      showToast('Stage 8 Open Conjecture proved cleanly in Lean 4 Mathlib!');
    } else {
      outEl.style.color = 'var(--amber)';
      outEl.textContent = `REJECTED (${res.status}): ${res.error || 'Verification failed'}`;
      showToast('Stage 8 rejected: ' + (res.error || res.status));
    }
    await refreshAll();
  } catch (e) {
    outEl.style.color = 'var(--red)';
    outEl.textContent = 'Error: ' + e.message;
  }
}

function openStage8TrackE() {
  const btn = document.getElementById('frontierTabBtn');
  if (typeof switchTab === 'function' && btn) {
    switchTab('frontier', btn);
  }
  const el = document.getElementById('s8EnqueueText') || document.getElementById('stage8RoadmapCard');
  if (el && el.scrollIntoView) {
    el.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }
}

function renderLevel8Spread(ev) {
  const card = document.getElementById('level8SpreadCard');
  if (!card) return;
  const sp = ev && ev.level8_spread ? ev.level8_spread : null;
  if (!sp || !sp.triggered) {
    card.style.display = 'none';
    return;
  }
  card.style.display = 'block';
  const dm = sp.data_metrics || {};
  const tm = sp.timing || {};

  const trigEl = document.getElementById('l8TriggerBadge');
  const prepB = document.getElementById('l8PrepBadge');
  const gateB = document.getElementById('l8GateBadge');
  const whatEl = document.getElementById('l8WhatIsText');
  const progLbl = document.getElementById('l8ProgressLabel');
  const etaEl = document.getElementById('l8HeadlineEta');
  const prepFill = document.getElementById('l8PrepBarFill');
  const gateFill = document.getElementById('l8GateBarFill');

  if (trigEl) {
    trigEl.textContent = sp.stage8_unlocked ? 'STAGE 8/8 UNLOCKED' : 'TRIGGERED AT STAGE 7/8';
    trigEl.className = 'badge ' + (sp.stage8_unlocked ? 'b-verified' : 'b-winner');
  }
  if (prepB) {
    prepB.textContent = `Prep Readiness: ${sp.prep_readiness_pct || 0}%`;
    prepB.className = 'badge ' + (sp.prep_complete ? 'b-verified' : 'b-unsolved');
  }
  if (gateB) {
    gateB.textContent = `External Gate: ${dm.open_frontier_proved || 0}/1`;
    gateB.className = 'badge ' + (sp.stage8_unlocked ? 'b-verified' : 'b-rejected');
  }
  if (whatEl) whatEl.textContent = sp.what_is_level_8 || '';
  if (progLbl) {
    progLbl.innerHTML = `<strong>Stage 8 Progress:</strong> ${esc(sp.overall_stage8_pct || 0)}% ` +
      `(Prep ${Math.round(0.8 * (sp.prep_readiness_pct || 0))}/80 pts + External Gate ${sp.stage8_unlocked ? 20 : 0}/20 pts)`;
  }
  if (etaEl) {
    etaEl.textContent = tm.headline_eta || '';
    etaEl.style.color = sp.stage8_unlocked ? 'var(--emerald)' : 'var(--amber)';
  }
  if (prepFill) {
    prepFill.style.width = `${Math.max(0, Math.min(80, 0.8 * (sp.prep_readiness_pct || 0)))}%`;
  }
  if (gateFill) {
    gateFill.style.width = sp.stage8_unlocked ? '20%' : '0%';
  }

  const pilEl = document.getElementById('l8PillarsGrid');
  if (pilEl && Array.isArray(sp.pillars)) {
    pilEl.innerHTML = sp.pillars.map(pl => {
      const done = Boolean(pl.met);
      const col = done ? 'var(--emerald)' : (pl.key === 'external_gate' ? 'var(--amber)' : 'var(--accent)');
      const tag = done ? '✓ DONE' : (pl.key === 'external_gate' ? 'AWAITING 1/1' : `${Math.round(pl.pct || 0)}%`);
      const cardStyle = done
        ? 'border:1px solid rgba(148,163,184,0.22);border-radius:8px;padding:8px 10px;background:rgba(255,255,255,0.015);opacity:0.68;'
        : `border:1px solid ${pl.key === 'external_gate' ? 'rgba(245,158,11,0.55)' : 'var(--border)'};border-radius:8px;padding:8px 10px;background:rgba(255,255,255,0.03);`;
      const titleCol = done ? 'var(--muted)' : 'var(--text)';
      const valCol = done ? 'var(--muted)' : 'var(--text)';
      return `<div style="${cardStyle}">` +
        `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;">` +
        `<strong style="font-size:0.82rem;color:${titleCol};">${done ? '<span style="color:var(--emerald);">✓</span> ' : ''}${esc(pl.title)}</strong>` +
        `<span style="color:${col};font-weight:700;font-size:0.75rem;">${tag}</span>` +
        `</div>` +
        `<div style="height:6px;background:rgba(255,255,255,0.08);border-radius:999px;overflow:hidden;margin-bottom:5px;">` +
        `<div style="height:100%;width:${Math.max(0, Math.min(100, pl.pct || 0))}%;background:${col};transition:width 0.3s;"></div>` +
        `</div>` +
        `<div style="font-size:0.79rem;color:${valCol};"><strong>${esc(pl.value_label)}</strong></div>` +
        `<div class="step-meta" style="font-size:0.73rem;">Target: ${esc(pl.target_label)}</div>` +
        `<div class="step-meta" style="font-size:0.72rem;">${esc(pl.detail)}</div>` +
        `</div>`;
    }).join('');
  }

  const dataEl = document.getElementById('l8DataStrip');
  if (dataEl) {
    const pills = [
      ['Lean 4 Verified', dm.lean4_verified ?? 0],
      ['Mathlib Proofs', dm.mathlib_proved ?? 0],
      ['DPO Pairs', dm.dpo_pairs ?? 0],
      ['Stage 8 Drills', `${dm.stage8_proved ?? 0} (${dm.stage8_win_rate_pct ?? 0}%)`],
      ['Traps Caught', Number(dm.traps_caught ?? 0).toLocaleString()],
      ['Sidekick LLM', dm.llm_configured ? (dm.llm_model || 'connected') : 'Offline'],
    ];
    dataEl.innerHTML = pills.map(([k, v]) =>
      `<div style="padding:5px 7px;border-radius:6px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);">` +
      `<div class="step-meta" style="font-size:0.71rem;">${esc(k)}</div>` +
      `<div style="font-weight:700;color:var(--text);word-break:break-word;">${esc(v)}</div></div>`
    ).join('');
  }

  const tbEl = document.getElementById('l8TrackBars');
  if (tbEl && Array.isArray(sp.tracks)) {
    tbEl.innerHTML = sp.tracks.map(t => {
      const tDone = (t.proved || 0) >= (t.target || 8);
      const tStyle = tDone ? 'opacity:0.72;color:var(--muted);' : '';
      return `<div style="${tStyle}">` +
        `<div style="display:flex;justify-content:space-between;font-size:0.76rem;margin-bottom:2px;">` +
        `<span>${tDone ? '<span style="color:var(--emerald);font-weight:700;">✓</span> ' : ''}${esc(t.label)}</span>` +
        `<span><strong>${esc(t.proved)}/${esc(t.target)}</strong> proved (def=${esc(t.deferred)})</span>` +
        `</div>` +
        `<div style="height:6px;background:rgba(255,255,255,0.08);border-radius:999px;overflow:hidden;">` +
        `<div style="height:100%;width:${Math.max(0, Math.min(100, t.pct || 0))}%;background:${tDone ? 'var(--emerald)' : 'var(--accent)'};"></div>` +
        `</div></div>`;
    }).join('');
  }

  const tStatsEl = document.getElementById('l8TimingStats');
  if (tStatsEl) {
    const tCards = [
      ['Elapsed in Stage 7+', tm.elapsed_display || '0m'],
      ['Live Drill Speed', `${tm.drills_per_hour ?? 0}/hr`],
      ['Proved (1h / 24h)', `${tm.proved_last_1h ?? 0} / ${tm.proved_last_24h ?? 0}`],
      ['Avg Attempts/Proof', `${tm.avg_attempts_per_proof ?? 1.0}x`],
    ];
    tStatsEl.innerHTML = tCards.map(([k, v]) =>
      `<div style="padding:5px 7px;border-radius:6px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);">` +
      `<div class="step-meta" style="font-size:0.71rem;">${esc(k)}</div>` +
      `<div style="font-weight:700;color:var(--accent);">${esc(v)}</div></div>`
    ).join('');
  }

  const hTbl = document.getElementById('l8HorizonsTable');
  if (hTbl && Array.isArray(tm.typical_horizons)) {
    hTbl.innerHTML = `<table style="width:100%;border-collapse:collapse;">` +
      tm.typical_horizons.map(row => {
        const w = String(row.window || '');
        const hDone = w.startsWith('Complete') || w.startsWith('UNLOCKED');
        return `<tr style="border-bottom:1px solid rgba(255,255,255,0.06);${hDone ? 'opacity:0.68;' : ''}">` +
          `<td style="padding:3px 4px;color:var(--muted);">${hDone ? '<span style="color:var(--emerald);font-weight:700;">✓</span> ' : ''}${esc(row.scope)}</td>` +
          `<td style="padding:3px 4px;text-align:right;font-weight:600;color:${hDone ? 'var(--muted)' : 'var(--text)'};">${esc(row.window)}</td>` +
          `</tr>`;
      }).join('') +
      `</table>`;
  }
}

function renderMillenniumStruggle(ev) {
  const ms = ev && ev.millennium_struggle ? ev.millennium_struggle : null;
  const card = document.getElementById('millenniumStruggleCard');
  const toggleBtn = document.getElementById('toggleArchiveBtn');
  const isPost8 = Boolean(ms && ms.triggered);

  if (toggleBtn) {
    toggleBtn.style.display = isPost8 ? 'inline-block' : 'none';
  }
  const hidePast = isPost8 && !SHOW_PAST_STUFF;
  document.querySelectorAll('[data-past="1"]').forEach(el => {
    if (el.id === 'level8SpreadCard') {
      if (hidePast) el.style.display = 'none';
      return;
    }
    el.style.display = hidePast ? 'none' : '';
  });

  const brandT = document.getElementById('brandTitle');
  const brandS = document.getElementById('brandSub');
  const cdLbl = document.getElementById('sleepCooldownLabel');
  const trLbl = document.getElementById('sleepTracesLabel');
  const l9 = ms && ms.level9 ? ms.level9 : null;
  const llmStack = l9 && l9.llm_stack ? l9.llm_stack : {};
  if (hidePast) {
    if (brandT) brandT.textContent = l9 && l9.packs_loaded ? 'Math Whiz • Level 9 Frontier Grind' : 'Math Whiz • Millennium Frontier';
    if (brandS) {
      const pTxt = llmStack.prover_configured ? `${llmStack.prover_model} (${llmStack.prover_provider})` : 'Local Prover';
      brandS.textContent = `Level 9 Millennium Machinery & Open Conjectures • ${pTxt} • Lean 4 Mathlib Warm LSP • Anti-Spin Lock`;
    }
    if (cdLbl) cdLbl.textContent = 'Next Training Lesson';
    if (trLbl) trLbl.textContent = 'Rounds & Traces Until Lesson';
    if (!USER_SELECTED_TAB) {
      const fBtn = document.getElementById('frontierTabBtn');
      const fPanel = document.getElementById('tab-frontier');
      if (fPanel && !fPanel.classList.contains('active')) {
        switchTab('frontier', fBtn, true);
      }
    }
  } else {
    if (brandT) brandT.textContent = 'Math Whiz Game Node';
    if (brandS) brandS.textContent = 'Continuous Self-Evolving Math Bot • Priority Interrupts • Novelty Trophy Shelf & Swarm Debate';
    if (cdLbl) cdLbl.textContent = 'Next Stage-5 Test / Auto-Sleep';
    if (trLbl) trLbl.textContent = 'Lessons Until Auto-Sleep';
  }

  if (!card) return;
  if (!isPost8) {
    card.style.display = 'none';
    return;
  }
  card.style.display = 'block';

  const l9b = document.getElementById('msLevel9Badge');
  const sb = document.getElementById('msSolvedBadge');
  const bb = document.getElementById('msBridgeBadge');
  const headlineEl = document.getElementById('msHeadlineText');
  const pl = document.getElementById('msProgressLabel');
  const sm = document.getElementById('msSubMeta');
  const bf = document.getElementById('msProgressBarFill');
  if (l9b) {
    l9b.textContent = l9 && l9.smoothed_level_label
      ? `${l9.smoothed_level_label} (${l9.smoothed_overall_pct || 0}%)`
      : (l9 && l9.packs_loaded ? `LEVEL 9 GRIND: ${l9.proved_count || 0}/${l9.total_count || 0} (${l9.overall_pct || 0}%)` : 'LEVEL 9 READY');
    l9b.className = 'badge ' + (l9 && l9.packs_loaded ? 'b-verified' : 'b-winner');
  }
  if (sb) sb.textContent = `${ms.millennium_solved || 0} / ${ms.millennium_total || 6} MILLENNIUM SOLVED`;
  if (bb) bb.textContent = `All External Packs: ${ms.external_proved || 0} / ${ms.external_total || 0}`;
  if (headlineEl && l9) {
    const pTxt = llmStack.prover_configured ? `${llmStack.prover_model} on ${llmStack.prover_provider}` : 'offline LLM';
    headlineEl.textContent = l9.packs_loaded
      ? `Stages 1–8 mastered — Smoothed Progression (${l9.smoothed_level_label || 'Level 8.1'}) with ${pTxt}, Auto-Stumper Bot Duels & LLM Held-Out Benchmark.`
      : 'Stages 1–8 build curriculum is complete. Load Stage 9 + Open Packs or attack the Millennium frontier backlog below.';
  }
  if (pl) {
    const intProved = Number(((ms.harvest || {}).internal_s8_proved) ?? 0);
    pl.innerHTML = `<strong>Smoothed Level 8 → 9 Progression:</strong> ${esc(l9 && l9.smoothed_overall_pct != null ? l9.smoothed_overall_pct : (ms.bridge_pct || 0))}% • External Proved ${esc(ms.external_proved || 0)} / ${esc(ms.external_total || 0)} • Internal Proved ${intProved.toLocaleString()}`;
  }
  if (sm) {
    const h = ms.harvest || {};
    const extQ = Number(ms.external_queued || 0);
    const extD = Number(ms.external_deferred || 0);
    sm.textContent = extQ === 0 && extD > 0
      ? `External queue complete (${extD} deferred awaiting Friday Lesson v2) • +${Number(h.lean4_last_24h || 0).toLocaleString()} Lean 4 (24h)`
      : `${extQ} queued • ${extD} deferred / struggling`;
  }
  if (bf) bf.style.width = `${Math.max(4, Math.min(100, (l9 && l9.smoothed_overall_pct != null) ? l9.smoothed_overall_pct : (ms.bridge_pct || 0)))}%`;

  const hvEl = document.getElementById('msHarvestStrip');
  if (hvEl) {
    hvEl.innerHTML = renderHarvestAndPvpHtml(ms, LAST_STATUS_DATA);
  }

  const subRow = document.getElementById('msSubLevelsRow');
  if (subRow && l9 && Array.isArray(l9.sub_levels)) {
    subRow.innerHTML = l9.sub_levels.map(sl => {
      const done = Boolean(sl.met);
      const col = done ? 'var(--emerald)' : 'var(--accent)';
      return `<div style="border:1px solid ${done ? 'rgba(52,211,153,0.4)' : 'rgba(99,102,241,0.3)'};border-radius:9px;padding:7px 9px;background:rgba(255,255,255,0.025);">` +
        `<div style="display:flex;justify-content:space-between;align-items:center;gap:4px;">` +
        `<strong style="font-size:0.8rem;">${esc(sl.code)} • ${esc(sl.title)}</strong>` +
        `<span style="font-size:0.74rem;font-weight:700;color:${col};">${done ? '✓' : esc(sl.pct) + '%'}</span></div>` +
        `<div style="height:5px;background:rgba(255,255,255,0.08);border-radius:999px;overflow:hidden;margin:4px 0;">` +
        `<div style="height:100%;width:${Math.max(2, Math.min(100, sl.pct || 0))}%;background:${col};"></div></div>` +
        `<div class="step-meta" style="font-size:0.71rem;">${esc(sl.detail)}</div>` +
        `</div>`;
    }).join('');
  }

  const lbEl = document.getElementById('llmBenchmarkStrip');
  if (lbEl && l9) {
    const lb = l9.llm_benchmark || {};
    const models = Array.isArray(lb.by_model) ? lb.by_model : [];
    if (models.length) {
      lbEl.innerHTML = `<div style="border:1px solid rgba(167,139,250,0.32);border-radius:9px;padding:8px 10px;background:rgba(139,92,246,0.07);">` +
        `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">` +
        `<strong style="font-size:0.82rem;">Held-Out LLM Benchmark Leaderboard (Word→SymPy • Lean 4 Compilation • Trap Spotting)</strong>` +
        `<span class="step-meta" style="font-size:0.73rem;">Compares active local ScienceBot / small vs frontier models honestly</span></div>` +
        `<div style="display:flex;gap:8px;flex-wrap:wrap;">` +
        models.map(m =>
          `<div style="padding:5px 9px;border-radius:7px;background:rgba(15,23,42,0.7);border:1px solid rgba(255,255,255,0.1);font-size:0.76rem;">` +
          `<strong>${esc(m.model)}</strong>: <span style="color:var(--emerald);font-weight:700;">${Math.round((m.overall_rate || 0) * 100)}%</span> ` +
          `<span class="step-meta">(Word ${esc(m.word_passed)}/${esc(m.word_total)}, Lean ${esc(m.lean_passed)}/${esc(m.lean_total)}, Trap ${esc(m.trap_passed)}/${esc(m.trap_total)})</span>` +
          `</div>`
        ).join('') +
        `</div></div>`;
    } else {
      lbEl.innerHTML = `<div class="step-meta" style="font-size:0.76rem;">Held-Out LLM Benchmark not yet run — click <strong>Run LLM Benchmark</strong> to score your active model (${esc((llmStack || {}).primary_model || 'offline')}) on held-out Word, Lean 4, &amp; Trap checks.</div>`;
    }
  }

  const l9Strip = document.getElementById('msLevel9Strip');
  if (l9Strip && l9) {
    l9Strip.innerHTML = renderLevel9StripHtml(l9);
  }

  const capEl = document.getElementById('msCapabilitiesRow');
  if (capEl && Array.isArray(ms.capabilities)) {
    capEl.innerHTML = ms.capabilities.map(c =>
      `<span class="badge ${c.active === false ? 'b-unsolved' : 'b-verified'}">${c.active === false ? '○' : '✓'} ${esc(c.label)}</span>`
    ).join('');
  }

  const pEl = document.getElementById('msPrizesGrid');
  if (pEl && Array.isArray(ms.prizes)) {
    pEl.innerHTML = ms.prizes.map(pr => {
      const hasBridge = (pr.proved_bridges || 0) > 0;
      const bdr = hasBridge ? 'rgba(94,234,212,0.38)' : 'rgba(248,113,113,0.32)';
      const stTag = `<span class="badge b-partial">OPEN • 0/1 PRIZE</span>`;
      const counts = `<span class="step-meta">Bridges: <strong style="color:var(--green);">${esc(pr.proved_bridges)} proved</strong> • ${esc(pr.queued_bridges)} queued • ${esc(pr.deferred_bridges)} def</span>`;
      return `<div style="border:1px solid ${bdr};border-radius:10px;padding:10px 12px;background:rgba(255,255,255,0.025);">` +
        `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:3px;flex-wrap:wrap;">` +
        `<strong>${esc(pr.name)}</strong>${stTag}</div>` +
        `<div style="display:flex;justify-content:space-between;gap:6px;margin-bottom:6px;flex-wrap:wrap;">` +
        `<span class="step-meta">${esc(pr.subtitle)}</span>${counts}</div>` +
        `<div style="font-size:0.78rem;color:#a7f3d0;margin-bottom:4px;"><strong>Proved Scope:</strong> ${esc(pr.proved_scope)}</div>` +
        `<div style="font-size:0.78rem;color:#fcd34d;margin-bottom:4px;"><strong>Unsolved Struggle:</strong> ${esc(pr.open_gap)}</div>` +
        `<div class="step-meta" style="font-size:0.74rem;"><strong>Next Step:</strong> ${esc(pr.next_milestone)}</div>` +
        `</div>`;
    }).join('');
  }

  const qEl = document.getElementById('msQueueList');
  if (qEl) {
    const srcRows = (l9 && Array.isArray(l9.queue_preview) && l9.queue_preview.length)
      ? l9.queue_preview
      : (Array.isArray(ms.queue_preview) ? ms.queue_preview : []);
    const filtered = filterQueueRows(srcRows, MS_FILTER);
    qEl.innerHTML = renderQueueRowsHtml(
      filtered,
      `No targets in filter "${MS_FILTER}". Load Stage 9 + Open Packs or drop a custom .lean conjecture below!`,
      20,
    );
  }
}

async function loadProgress() {
  return runSingleFlight('progress', async () => {
    const p = await fetchJsonWithTimeout('/api/progress', 20000);
    const ev = p.evolution || null;
    const msSigObj = ev && ev.millennium_struggle ? ev.millennium_struggle : null;
    const l9SigObj = ev && ev.level9_grind ? ev.level9_grind : null;
    const progSig = JSON.stringify([
      ev ? [ev.highest_verified_stage, ev.evolution_percent, ev.target_stage, (ev.stages || []).map(s => `${s.stage}:${s.status}:${s.evidence}`)] : null,
      ev && ev.level8_spread ? [ev.level8_spread.prep_readiness_pct, ev.level8_spread.overall_stage8_pct, ev.level8_spread.stage8_unlocked] : null,
      msSigObj ? [msSigObj.triggered, msSigObj.external_proved, msSigObj.external_queued, msSigObj.external_deferred, msSigObj.corpus, msSigObj.harvest, (msSigObj.prizes || []).map(x => `${x.domain}:${x.proved_bridges}:${x.queued_bridges}`)] : null,
      l9SigObj ? [l9SigObj.proved_count, l9SigObj.total_count, l9SigObj.smoothed_overall_pct, l9SigObj.smoothed_level_code, (l9SigObj.stumper_stats || {}).duels, ((l9SigObj.llm_benchmark || {}).latest || {}).recorded_at, l9SigObj.anti_spin_locked, l9SigObj.packs, l9SigObj.geometry_learning, l9SigObj.defi_security, (l9SigObj.queue_preview || []).map(q => `${q.id}:${q.status}:${q.attempts || 0}`)] : null,
      p.curriculum_focus,
      p.curriculum_tiers,
      p.refinements,
      p.between_lesson,
      (p.checkpoints || []).map(c => c.id),
    ]);
    if (progSig === LAST_PROGRESS_SIG) return;
    LAST_PROGRESS_SIG = progSig;

    if (ev) {
      LAST_EVOLUTION = ev;
      const sb = document.getElementById('evolutionStageBadge');
      const sm = document.getElementById('evolutionSubMeta');
      const bar = document.getElementById('evolutionBarFill');
      const grid = document.getElementById('evolutionGrid');
      if (sb) sb.textContent = `Stage ${ev.highest_verified_stage || 0} / 8 (${ev.evolution_percent || 0}%)`;
      if (sm) sm.textContent = `${ev.current_stage_label} • ${ev.target_stage_label}`;
      if (bar) bar.style.width = `${Math.max(4, Math.min(100, ev.evolution_percent || 0))}%`;
      if (grid && Array.isArray(ev.stages)) {
        grid.innerHTML = ev.stages.map(st => {
          const isV = st.status === 'VERIFIED';
          const isA = st.status === 'ACTIVE_TARGET';
          const borderCol = isV ? 'rgba(148,163,184,0.22)' : (isA ? 'var(--accent)' : 'rgba(255,255,255,0.12)');
          const tagCol = isV ? 'var(--emerald)' : (isA ? 'var(--amber)' : 'var(--muted)');
          const tagTxt = isV ? '✓ VERIFIED' : (isA ? 'NEXT TARGET' : 'LOCKED');
          const cardFx = isV ? 'opacity:0.64;background:rgba(255,255,255,0.015);' : (isA ? 'background:rgba(99,102,241,0.06);' : 'background:rgba(255,255,255,0.02);');
          const textCol = isV ? 'var(--muted)' : 'var(--text)';
          return `<div style="border:1px solid ${borderCol};border-radius:8px;padding:8px 10px;${cardFx}">` +
            `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:3px;">` +
            `<strong style="color:${textCol};">${isV ? '<span style="color:var(--emerald);">✓</span> ' : ''}${esc(st.stage)}. ${esc(st.name)}</strong>` +
            `<span style="color:${tagCol};font-weight:700;font-size:0.75rem;">${tagTxt}</span>` +
            `</div>` +
            `<div class="step-meta" style="font-size:0.78rem;margin-bottom:3px;">${esc(st.description)}</div>` +
            `<div style="height:4px;background:rgba(255,255,255,0.08);border-radius:999px;overflow:hidden;margin:3px 0 4px;">` +
            `<div style="height:100%;width:${Math.max(isV ? 100 : 2, Math.min(100, st.progress_pct || (isV ? 100 : 0)))}%;background:${isV ? 'var(--emerald)' : 'var(--accent)'};"></div></div>` +
            `<div style="font-size:0.78rem;color:${textCol};"><strong>Measured:</strong> ${esc(st.evidence)}</div>` +
            `<div class="step-meta" style="font-size:0.74rem;">Gate: ${esc(st.requirement)}</div>` +
            `</div>`;
        }).join('');
      }
      renderBotArenaHeader(ev);
      renderSymbiosisBanner(LAST_STATUS_DATA, ev);
      renderLevel8Spread(ev);
      renderMillenniumStruggle(ev);
      if (LAST_STATUS_DATA) renderStatsGrid(LAST_STATUS_DATA);
    }
  const cf = p.curriculum_focus || {};
  const cfEl = document.getElementById('curriculumFocusMeta');
  if (cfEl) {
    cfEl.textContent = cf.reason || (cf.mode ? ('Focus: ' + cf.mode) : 'Balanced');
  }
  const efEl = document.getElementById('engineFocusBanner');
  if (efEl) {
    const l9 = ev && ev.level9_grind ? ev.level9_grind : null;
    const llmS = l9 && l9.llm_stack ? l9.llm_stack : {};
    const lockTag = l9 && l9.anti_spin_locked
      ? `<span class="badge b-verified">ANTI-SPIN LOCK: ${esc(cf.mode || 'stage8_drill')}</span>`
      : `<span class="badge">${esc(cf.mode || 'balanced')}</span>`;
    const llmTag = llmS.prover_configured
      ? `<span class="badge b-winner">${esc(llmS.prover_model)} (${esc(llmS.prover_provider)})</span>`
      : '';
    const focusTxt = cf.reason || (cf.mode ? ('Focus: ' + cf.mode) : 'Balanced');
    efEl.innerHTML = `${lockTag} ${llmTag} <span>${esc(focusTxt)}</span>`;
  }
  const mt = p.curriculum_tiers || {};
  const rf = p.refinements || {};
  const mtEl = document.getElementById('masteryTiersBox');
  if (mtEl) {
    const t1 = mt.r1 || { tier: 1, last_pass_rate: 0, streak: 0 };
    const t2 = mt.r2 || { tier: 1, last_pass_rate: 0, streak: 0 };
    const t3 = mt.r3 || { tier: 1, last_pass_rate: 0, streak: 0 };
    const fmtT = (x) => `Tier ${esc(x.tier)}/5 (${Math.round((x.last_pass_rate || 0) * 100)}%, streak=${esc(x.streak || 0)}/2)`;
    mtEl.innerHTML =
      `<div style="display:flex;gap:14px;flex-wrap:wrap;font-size:0.90rem;color:var(--accent);">` +
      `<span><strong>Curriculum Rungs:</strong> Rung 1 (Symbolic) ${fmtT(t1)} • Rung 2 (Inequalities) ${fmtT(t2)} • Rung 3 (NT/Lean4) ${fmtT(t3)}</span>` +
      `<span style="color:var(--amber);"><strong>Fail→Refine:</strong> ${esc(rf.queued || 0)} queued • ${esc(rf.drilling || 0)} drilling • ${esc(rf.resolved || 0)} resolved</span>` +
      `</div>`;
  }
  const bl = p.between_lesson || {};
  const blEl = document.getElementById('betweenLessonBox');
  if (blEl) {
    blEl.innerHTML =
      `<div style="display:flex;gap:14px;flex-wrap:wrap;font-size:0.92rem;">` +
      `<span><strong>Since Last Lesson:</strong></span>` +
      `<span>R1 Equations: <strong>${esc(bl.r1_verified || 0)}</strong>V / ${esc(bl.r1_traps || 0)}T</span>` +
      `<span>R2 Theorems: <strong>${esc(bl.r2_proved || 0)}</strong>P / ${esc(bl.r2_refuted || 0)}R</span>` +
      `<span>R3 + Lean 4: <strong>${esc(bl.r3_proved || 0)}</strong>P / ${esc(bl.r3_refuted || 0)}R (Lean4=${esc(bl.lean4_new || 0)})</span>` +
      `<span>Grad / Mathlib: <strong>${esc(bl.grad_proved || 0)}</strong>P / ${esc(bl.grad_refuted || 0)}R (Mathlib=${esc(bl.mathlib_new || 0)})</span>` +
      `<span>Traces: <strong>${esc(bl.traces_pos || 0)}+</strong> / ${esc(bl.traces_neg || 0)}- (alt=${esc(bl.contrast_alt_traces || 0)}, trap=${esc(bl.trap_traces || 0)})</span>` +
      `</div>`;
  }
  const hist = (p.checkpoints || []).slice(-8).reverse();
  const hEl = document.getElementById('checkpointHistoryBox');
  if (hEl) {
    if (!hist.length) {
      hEl.textContent = 'No Sleep checkpoints recorded yet.';
    } else {
      hEl.innerHTML = `<div style="overflow-x:auto;"><table style="width:100%;border-collapse:collapse;font-size:0.86rem;">` +
        `<thead><tr style="text-align:left;border-bottom:1px solid rgba(255,255,255,0.12);color:var(--muted);">` +
        `<th style="padding:4px 8px;">Lesson</th><th style="padding:4px 8px;">Gatekeeper</th>` +
        `<th style="padding:4px 8px;">R1 Blend</th><th style="padding:4px 8px;">Pure-NN (1.0)</th>` +
        `<th style="padding:4px 8px;">Unseen</th><th style="padding:4px 8px;">Tiers</th><th style="padding:4px 8px;">R3 + Lean4</th></tr></thead><tbody>` +
        hist.map(c => {
          const m = c.metrics || {};
          const pureTxt = m.r1_pure_nn_solved != null
            ? `${esc(m.r1_pure_nn_solved)}/${esc(m.r1_pure_nn_total || c.total_eval)} (${Number(m.r1_pure_nn_score || 0).toFixed(2)})`
            : '--';
          const unseenTxt = m.rotating_r1_total
            ? `${esc(m.rotating_r1_acc ?? '--')}/${esc(m.rotating_r1_total)} (P=${esc(m.rotating_r1_pure_acc ?? '--')})`
            : '--';
          const tierTxt = m.tiered_r1_tier
            ? `T${esc(m.tiered_r1_tier)}/${esc(m.tiered_r2_tier)}/${esc(m.tiered_r3_tier)} (${Math.round((m.tiered_combined_rate || 0) * 100)}%)`
            : (m.r2_total ? `R2 ${esc((m.r2_proved || 0) + (m.r2_refuted || 0))}/${esc(m.r2_total)}` : '--');
          const lean1 = m.r3_lean_first_try_rate != null ? ` • 1st=${Math.round(m.r3_lean_first_try_rate * 100)}%` : '';
          const r3Txt = m.r3_total
            ? `${esc((m.r3_proved || 0) + (m.r3_refuted || 0))}/${esc(m.r3_total)} (L4=${esc(m.r3_lean4 || 0)}${lean1})`
            : '--';
          const badge = c.promoted
            ? '<span style="color:var(--emerald);font-weight:600;">PROMOTED</span>'
            : '<span style="color:var(--amber);">REJECTED</span>';
          return `<tr style="border-bottom:1px solid rgba(255,255,255,0.06);">` +
            `<td style="padding:4px 8px;">#${esc(c.id)}</td>` +
            `<td style="padding:4px 8px;">${badge}</td>` +
            `<td style="padding:4px 8px;">${esc(c.solved_count)}/${esc(c.total_eval)} (${Number(c.arena_score).toFixed(2)})</td>` +
            `<td style="padding:4px 8px;">${pureTxt}</td>` +
            `<td style="padding:4px 8px;">${unseenTxt}</td>` +
            `<td style="padding:4px 8px;">${tierTxt}</td>` +
            `<td style="padding:4px 8px;">${r3Txt}</td></tr>`;
        }).join('') +
        `</tbody></table></div>`;
    }
  }
  });
}

async function loadPeerSyncStatus(scan = false) {
  try {
    const data = await fetchJsonWithTimeout('/api/peer/status' + (scan ? '?scan=1' : ''), 10000);
    const cfg = data.config || {};
    const st = data.sync_status || {};
    const ts = data.tailscale || {};
    const metaEl = document.getElementById('peerSyncMeta');
    const infoEl = document.getElementById('peerSyncInfo');
    if (metaEl) {
      const ck = data.active_checkpoint;
      const ckTxt = ck ? `Brain #${ck.id} (${ck.solved_count}/${ck.total_eval} @ ${Number(ck.arena_score || 0).toFixed(2)})` : 'No checkpoint';
      const lastTxt = st.last_sync_at ? `Last sync ${new Date(st.last_sync_at * 1000).toLocaleTimeString()} (+${st.last_pulled_new || 0} pulled, +${st.last_pushed_new || 0} pushed)` : 'Ready for first peer sync';
      metaEl.textContent = `Node ${data.hostname} (${String(data.node_id || '').slice(0, 12)}) • ${ckTxt} • ${lastTxt}`;
    }
    if (infoEl) {
      const lanTxt = (data.lan_urls || []).map(u => `<code>${esc(u)}</code>`).join(' • ') || '--';
      const tsTxt = ts.online
        ? `<span style="color:var(--green);">Online</span> <code>${esc(ts.url || ts.ip)}</code>${ts.dns_name ? ` (<code>${esc(ts.dns_name)}</code>)` : ''}${ts.nas_unc ? ` • NAS: <code>${esc(ts.nas_unc)}</code>` : ''}`
        : '<span style="color:var(--muted);">Offline / Not detected</span>';
      const peers = (data.discovered_peers || []).map(p => `${esc(p.hostname)} (${esc(p.url)})`).join(', ') || 'None discovered yet';
      infoEl.innerHTML =
        `<div><strong>LAN URLs:</strong> ${lanTxt}</div>` +
        `<div><strong>Tailscale:</strong> ${tsTxt}</div>` +
        `<div><strong>Discovered Peers:</strong> ${peers}</div>`;
    }
    const mBox = document.getElementById('peerMakeupBox');
    if (mBox && data.makeup) {
      const mk = data.makeup;
      const ps = mk.pipeline_snapshot || {};
      const sp = ps.solver_piping || {};
      const pv = ps.pvp_piping || {};
      const py = ps.python_piping || {};
      const br = ps.brain_piping || {};
      const ck = br.active_checkpoint || {};
      const peerList = Object.values(mk.peers || {});
      const peerHtml = peerList.length
        ? peerList.map(pr => {
            const badge = pr.in_sync
              ? '<span class="badge b-verified">IN SYNC</span>'
              : '<span class="badge b-partial">SYNCING / DIFF</span>';
            const diffs = (pr.pipeline_diffs || []).length ? ` • Piping diffs: ${esc((pr.pipeline_diffs || []).join('; '))}` : '';
            const chg = (pr.pulled_count || pr.pushed_count) ? ` (+${pr.pulled_count || 0} pulled, +${pr.pushed_count || 0} pushed)` : '';
            return `<div class="step-meta" style="margin-top:4px;">${badge} <strong>${esc(pr.peer_hostname || pr.peer_url)}</strong>: code=<code>${esc(pr.peer_fingerprint || '--')}</code> pipe=<code>${esc(pr.peer_pipeline_fingerprint || '--')}</code> (${pr.peer_file_count || 0} files)${chg}${diffs}</div>`;
          }).join('')
        : '<div class="step-meta" style="margin-top:4px;">No peer makeup snapshot recorded yet — click Reflect Makeup + Piping Now or wait for next check.</div>';
      const reloadBadge = mk.pending_restart
        ? '<span class="badge b-partial">RESTART PENDING TO LOAD NEW CODE</span>'
        : '<span class="badge b-verified">LIVE CODE CURRENT</span>';
      mBox.innerHTML =
        `<div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;align-items:center;">` +
        `<div><strong>MathBot Makeup &amp; Piping Reflection</strong> — Local Code <code>${esc(mk.local_fingerprint || '--')}</code> (${mk.local_file_count || 0} files) • Pipe <code>${esc(mk.pipeline_fingerprint || '--')}</code></div>` +
        `<div>${reloadBadge}</div></div>` +
        `<div class="style-pills" style="margin-top:6px;">` +
        `<span class="sp-pill sp-moves">Moves: ${sp.move_count || 0}</span>` +
        `<span class="sp-pill sp-creative">Translator: ${esc((sp.translator || {}).backend || 'unknown')}</span>` +
        `<span class="sp-pill sp-form">Lean4 Mathlib: ${(sp.lean4 || {}).mathlib_available ? 'Ready' : 'Off'}</span>` +
        `<span class="sp-pill sp-bold">PvP: ${(pv.divisions || []).length} divs / ${(pv.style_axes || []).length} style axes</span>` +
        `<span class="sp-pill sp-pace">Brain: ${ck.id ? '#' + ck.id + ' (' + (ck.solved_count || 0) + ' solved)' : 'Fresh'}</span>` +
        `<span class="sp-pill">Deps: ${py.deps_ok ? 'OK' : 'Missing: ' + esc((py.missing_packages || []).join(', '))}</span>` +
        `</div>` +
        peerHtml;
    }
    const uInp = document.getElementById('peerUrlsInput');
    if (uInp && document.activeElement !== uInp) uInp.value = (cfg.peers || []).join(', ');
    const iInp = document.getElementById('peerIntervalInput');
    if (iInp && document.activeElement !== iInp) iInp.value = Number(cfg.interval_sec || 86400);
    const miInp = document.getElementById('peerMakeupIntervalInput');
    if (miInp && document.activeElement !== miInp) miInp.value = Number(cfg.makeup_interval_sec || 60);
    const eChk = document.getElementById('peerEnabledChk');
    if (eChk) eChk.checked = cfg.enabled !== false;
    const dChk = document.getElementById('peerDiscoveryChk');
    if (dChk) dChk.checked = cfg.discovery !== false;
    const tChk = document.getElementById('peerTailscaleChk');
    if (tChk) tChk.checked = cfg.tailscale !== false;
    const bChk = document.getElementById('peerBrainChk');
    if (bChk) bChk.checked = cfg.sync_brain !== false;
    const mChk = document.getElementById('peerMakeupChk');
    if (mChk) mChk.checked = cfg.sync_makeup !== false;
    const rChk = document.getElementById('peerAutoReloadChk');
    if (rChk) rChk.checked = cfg.auto_reload_makeup !== false;
  } catch (e) {}
}

async function savePeerConfigUI(btn) {
  try {
    const body = {
      peers: (document.getElementById('peerUrlsInput')?.value || '').trim(),
      interval_sec: Number(document.getElementById('peerIntervalInput')?.value || 86400),
      makeup_interval_sec: Number(document.getElementById('peerMakeupIntervalInput')?.value || 60),
      enabled: !!document.getElementById('peerEnabledChk')?.checked,
      discovery: !!document.getElementById('peerDiscoveryChk')?.checked,
      tailscale: !!document.getElementById('peerTailscaleChk')?.checked,
      sync_brain: !!document.getElementById('peerBrainChk')?.checked,
      sync_makeup: !!document.getElementById('peerMakeupChk')?.checked,
      auto_reload_makeup: !!document.getElementById('peerAutoReloadChk')?.checked,
    };
    await apiPost('/api/peer/config', body, btn);
    showToast('Saved LAN, Tailscale, and Makeup Reflection settings.');
    await loadPeerSyncStatus(true);
  } catch (e) { showToast('Save failed: ' + e.message); }
}

async function reflectMakeupNowUI(btn) {
  try {
    const res = await apiPost('/api/peer/makeup/sync', { discover: true }, btn);
    showToast(`Makeup & Piping Sync (${res.synced_ok}/${res.peer_count} ok): +${res.total_pulled} pulled, +${res.total_pushed} pushed.`);
    await loadPeerSyncStatus(true);
  } catch (e) { showToast('Makeup reflection error: ' + e.message); }
}

async function syncPeersNowUI(btn) {
  try {
    const res = await apiPost('/api/peer/sync', { discover: true }, btn);
    showToast(`Peer Sync (${res.synced_ok}/${res.peer_count} ok): +${res.total_pulled} pulled, +${res.total_pushed} pushed.`);
    await Promise.allSettled([loadPeerSyncStatus(true), loadStatus()]);
  } catch (e) { showToast('Peer sync error: ' + e.message); }
}

let CLUSTER_MODE_ENABLED = true;

async function loadClusterProverStatus() {
  return runSingleFlight('cluster_prover', async () => {
    try {
      const st = await fetchJsonWithTimeout('/api/cluster-prover/status', 8000);
      CLUSTER_MODE_ENABLED = Boolean(st.enabled);
      const badge = document.getElementById('clusterModeBadge');
      const btn = document.getElementById('clusterToggleBtn');
      const meta = document.getElementById('clusterStatsMeta');
      const tLine = document.getElementById('clusterTargetLine');
      const grid = document.getElementById('clusterWorkersGrid');
      if (badge) {
        const activeN = Number(st.active_cluster_count || (st.active ? 1 : 0));
        const maxC = Number(st.max_clusters || Math.max(1, Math.floor(Number(st.parallel_workers || 4) / 4)));
        const rTag = st.round ? ` R${st.round}` : '';
        const lTag = st.lifeline_used ? ' + LIFELINE' : '';
        badge.textContent = st.active
          ? `${activeN}×4W RELAY${rTag}${lTag}`
          : (CLUSTER_MODE_ENABLED ? `CLUSTER: ON (${maxC}×4W)` : 'CLUSTER: OFF (SOLO LANES)');
        badge.className = 'badge ' + (st.active ? 'b-winner' : (CLUSTER_MODE_ENABLED ? 'b-verified' : 'b-partial'));
      }
      if (btn) {
        const maxC = Number(st.max_clusters || Math.max(1, Math.floor(Number(st.parallel_workers || 4) / 4)));
        btn.textContent = CLUSTER_MODE_ENABLED ? `Cluster Mode: ON (${maxC}×4W)` : 'Cluster Mode: OFF';
        btn.className = CLUSTER_MODE_ENABLED ? 'small emerald' : 'small';
      }
      if (meta) {
        const cPass = Number(st.critic_passed_total || 0);
        const cRej = Number(st.critic_rejected_total || 0);
        meta.textContent = `Runs: ${st.total_runs || 0} • Proved: ${st.cluster_proved || 0} • Lemmas: ${st.lemmas_verified_total || 0} • Critic: ${cPass}✓ / ${cRej}✗`;
      }
      const activeList = Array.isArray(st.active_clusters) && st.active_clusters.length
        ? st.active_clusters
        : (st.active && st.active_target ? [{ slot: 1, target: st.active_target, round: st.round || 1, lifeline_used: st.lifeline_used, workers: st.workers || {} }] : []);
      if (tLine) {
        if (activeList.length > 1) {
          tLine.innerHTML = activeList.map(c =>
            `<div><strong style="color:var(--accent);">Squad #${esc(c.slot)} (R${esc(c.round || 1)}${c.lifeline_used ? '+LIFE' : ''}):</strong> [${esc((c.target || {}).track || 'open')}] #${esc((c.target || {}).id)} ${esc((c.target || {}).title || '')}</div>`
          ).join('');
        } else if (activeList.length === 1) {
          const t = activeList[0].target || {};
          tLine.innerHTML = `<strong style="color:var(--accent);">Active Target:</strong> [${esc(t.track || 'open')}] #${esc(t.id)} ${esc(t.title || '')} <span style="opacity:0.8;">(Decomposer: ${esc(t.decomposer || 'codebot-3.0-8b')})</span>`;
        } else if (Array.isArray(st.recent_runs) && st.recent_runs.length) {
          const r = st.recent_runs[0];
          const resBadge = r.proved ? `<span class="badge b-verified">PROVED via ${esc(r.winning_worker || 'cluster')}</span>` : `<span class="badge b-partial">UNPROVED</span>`;
          tLine.innerHTML = `Last Cluster Attack: #${esc(r.id)} ${esc(r.title || '')} ${resBadge} • ${esc(r.lemmas_verified || 0)} helper lemmas • ${esc(r.elapsed_s || 0)}s`;
        } else {
          tLine.textContent = 'Each 4-lane squad teams up on ONE hard Lean 4 theorem (8 workers = 2×4W squads in parallel!): W1 Direct • W2 Subgoal A • W3 Subgoal B + Scout • W4 Recombiner.';
        }
      }
      if (grid) {
        const defs = [
          ['W1', 'Direct Neural+Tactic'],
          ['W2', 'Subgoal Lemma A'],
          ['W3', 'Subgoal Lemma B + Scout'],
          ['W4', 'Recombiner Synthesizer'],
        ];
        if (activeList.length > 1) {
          grid.innerHTML = activeList.map(c => {
            const ws = c.workers || {};
            const pills = defs.map(([wid, fb]) => {
              const w = ws[wid] || { role: fb, state: 'IDLE', detail: 'Ready' };
              const stUp = String(w.state || 'IDLE').toUpperCase();
              const bCls = (stUp === 'PROVED' || stUp === 'VERIFIED_LEMMA') ? 'b-verified' : (stUp === 'CRITIC_REJECTED' ? 'b-rejected' : ((stUp === 'PROVING' || stUp === 'SYNTHESIZING' || stUp === 'HELPING' || stUp === 'STARTING') ? 'b-winner' : 'b-partial'));
              return `<div class="fleet-line-clip" style="font-size:0.70rem;margin-top:3px;"><span class="badge ${bCls}" style="font-size:0.61rem;">${wid}:${esc(stUp)}</span> ${esc(w.detail || fb)}</div>`;
            }).join('');
            return `<div style="padding:7px 9px;border-radius:8px;border:1px solid rgba(56,189,248,0.28);background:rgba(9,14,29,0.58);min-width:0;overflow:hidden;">` +
              `<div style="display:flex;justify-content:space-between;align-items:center;gap:4px;"><strong>Squad #${esc(c.slot)} • #${esc((c.target || {}).id)}</strong><span class="badge b-winner" style="font-size:0.63rem;">R${esc(c.round || 1)}${c.lifeline_used ? '+LIFE' : ''}</span></div>` +
              `<div class="step-meta fleet-line-clip" style="font-size:0.71rem;margin-top:2px;">${esc((c.target || {}).title || '')}</div>` +
              pills + `</div>`;
          }).join('');
        } else {
          const ws = (activeList[0] ? activeList[0].workers : st.workers) || {};
          grid.innerHTML = defs.map(([wid, fallbackRole]) => {
            const w = ws[wid] || { role: fallbackRole, state: 'IDLE', detail: 'Ready for next hard theorem' };
            const stUp = String(w.state || 'IDLE').toUpperCase();
            const bCls = (stUp === 'PROVED' || stUp === 'VERIFIED_LEMMA') ? 'b-verified' : (stUp === 'CRITIC_REJECTED' ? 'b-rejected' : ((stUp === 'PROVING' || stUp === 'SYNTHESIZING' || stUp === 'HELPING' || stUp === 'STARTING') ? 'b-winner' : 'b-partial'));
            return `<div style="padding:6px 8px;border-radius:8px;border:1px solid rgba(255,255,255,0.09);background:rgba(9,14,29,0.52);font-size:0.75rem;min-width:0;overflow:hidden;">` +
              `<div style="display:flex;justify-content:space-between;align-items:center;gap:4px;"><strong>${esc(wid)} • ${esc(w.role || fallbackRole)}</strong><span class="badge ${bCls}" style="font-size:0.65rem;">${esc(stUp)}</span></div>` +
              `<div class="step-meta fleet-line-clip" style="margin-top:3px;font-size:0.71rem;" title="${esc(w.detail || '')}">${esc(w.detail || 'Ready')}</div>` +
              `</div>`;
          }).join('');
        }
      }
      const rFeed = document.getElementById('clusterRelayFeed');
      if (rFeed) {
        const msgs = Array.isArray(st.relay_messages) ? st.relay_messages.slice(-6) : [];
        if (msgs.length) {
          rFeed.style.display = 'block';
          rFeed.innerHTML = `<div style="font-weight:700;color:var(--accent);margin-bottom:3px;">🤝 Live Teammate Relay, Help Desk &amp; Critic</div>` +
            msgs.map(m => {
              const col = m.kind === 'critic_reject' ? 'color:var(--amber);' : (m.kind === 'critic_pass' ? 'color:var(--emerald);' : '');
              return `<div class="step-meta" style="font-size:0.71rem;line-height:1.35;${col}"><strong>[R${esc(m.round || 1)} ${esc(m.from)} → ${esc(m.to)}]</strong> ${esc(m.text)}</div>`;
            }).join('');
        } else {
          rFeed.style.display = 'none';
        }
      }
    } catch (_) {}
  });
}

async function toggleClusterProverUI(btn) {
  try {
    const res = await apiPost('/api/cluster-prover/toggle', { enabled: !CLUSTER_MODE_ENABLED }, btn);
    CLUSTER_MODE_ENABLED = Boolean(res.enabled);
    showToast(CLUSTER_MODE_ENABLED ? '4-Worker Cooperative Proof Cluster: ON (all 4 lanes attack 1 hard theorem)' : '4-Worker Cluster: OFF (back to independent solo lanes)');
    await loadClusterProverStatus();
  } catch (e) { showToast('Cluster toggle error: ' + e.message); }
}

async function runClusterProverNowUI(btn) {
  try {
    const res = await apiPost('/api/cluster-prover/run', {}, btn);
    if (!res.started) {
      showToast(res.error || 'Could not launch cluster right now');
    } else {
      showToast(`4-Worker Cluster attacking #${res.target_id}: ${res.title}`);
    }
    await Promise.allSettled([loadClusterProverStatus(), loadStatus()]);
  } catch (e) { showToast('Cluster launch error: ' + e.message); }
}

let FLEET_SLIDER_BUSY = false;
let LAST_FLEET_SIG = '';

async function loadFleetWorkers(force = false) {
  if (FLEET_SLIDER_BUSY && !force) return;
  return runSingleFlight('fleet_workers', async () => {
    try {
      const data = await fetchJsonWithTimeout('/api/fleet/workers', 10000);
      const nodes = Array.isArray(data.nodes) ? data.nodes : [];
      const onlineN = nodes.filter(n => n.online).length;
      const badge = document.getElementById('fleetSummaryBadge');
      if (badge) {
        badge.textContent = `${onlineN}/${nodes.length} PCs ONLINE`;
        badge.className = 'badge ' + (onlineN >= 2 ? 'b-verified' : (onlineN >= 1 ? 'b-winner' : 'b-rejected'));
      }
      const kMeta = document.getElementById('fleetKeyHintMeta');
      if (kMeta) {
        kMeta.textContent = data.universal_key_active
          ? `Universal Key: ACTIVE (${data.universal_key_hint || 'set'})`
          : 'Universal Key: not set';
      }
      const sig = JSON.stringify(nodes.map(n => [
        n.url, n.online, n.auto_pilot, n.parallel_workers, n.finetune_threads,
        n.active_worker_count, n.cluster_enabled, n.cluster_active, n.cluster_target && n.cluster_target.id,
        n.cluster_proved, n.critic_passed_total, n.critic_rejected_total,
        n.stats && n.stats.lean4_verified, n.stats && n.stats.completed_equations, n.stats && n.stats.session_completed,
        n.activity && (n.activity.active_workers || []).map(w => w.label),
        n.activity && (n.activity.recent_events || []).slice(0, 2).map(ev => ev.ts),
        n.activity && n.activity.cluster_workers,
        n.rival_profile && n.rival_profile.style,
        n.rival_profile && n.rival_profile.independent_brain,
      ]));
      if (!force && sig === LAST_FLEET_SIG) return;
      LAST_FLEET_SIG = sig;
      window._LAST_FLEET_NODES = nodes;

      const grid = document.getElementById('fleetNodesGrid');
      if (!grid) return;
      grid.innerHTML = nodes.map((n, idx) => {
        const safeUrl = String(n.url || 'local').replace(/\\/g, '\\\\').replace(/'/g, "\\'");
        const onlineBadge = n.online
          ? `<span class="badge b-verified">${n.is_local ? 'THIS PC • ONLINE' : 'REMOTE PC • ONLINE'}</span>`
          : `<span class="badge b-rejected">OFFLINE</span>`;
        const apCls = n.auto_pilot ? 'small emerald' : 'small';
        const clCls = n.cluster_enabled ? 'small emerald' : 'small';
        const pw = Number(n.parallel_workers || 4);
        const ft = Number(n.finetune_threads || 4);
        const st = n.stats || {};
        const act = n.activity || {};
        const modelShort = formatLlmShortLabel(st.primary_model || '');
        const stageTag = n.online
          ? `<span class="badge b-winner" style="font-size:0.66rem;">Stage ${esc(st.stage_level ?? '--')}/8 • ${esc(modelShort)}</span>`
          : '';
        const upSec = Number(st.uptime_sec || 0);
        const upStr = upSec >= 3600 ? `${Math.floor(upSec / 3600)}h ${Math.floor((upSec % 3600) / 60)}m` : `${Math.floor(upSec / 60)}m`;

        let bodyHtml = '';
        if (!n.online) {
          bodyHtml = `<div class="step-meta" style="font-size:0.75rem;margin-bottom:8px;color:var(--amber);">Unreachable (${esc(n.error || 'offline')})</div>`;
        } else {
          const realProved = Number(st.real_benchmark_proved || 0);
          const m2f = Number(st.minif2f_proved || 0);
          const packs = Number(st.curated_pack_proved || 0);
          const realLbl = realProved ? `${realProved} (${m2f} M2F • ${packs} Pk)` : `${Number(st.stage8_proved || 0).toLocaleString()}P`;
          const statPills = [
            ['Real Proofs', realLbl],
            ['Stage 8 Q', `${Number(st.real_benchmark_queued || 0)} Real / ${Number(st.stage8_queued || 0)}Q`],
            ['Lean 4', `${Number(st.lean4_verified || 0).toLocaleString()}${st.lean4_last_24h ? ` (+${Number(st.lean4_last_24h).toLocaleString()})` : ''}`],
            ['Equations', Number(st.completed_equations || 0).toLocaleString()],
            ['Brain Ckpt', `#${st.checkpoint_id ?? '--'} (${Number(st.checkpoint_score || 0).toFixed(2)})`],
            ['4W / Critic', `${Number(n.cluster_proved || 0)}P • ${Number(n.critic_passed_total || 0)}✓/${Number(n.critic_rejected_total || 0)}✗`],
          ];
          const statsGridHtml = `<div class="fleet-stats-grid">` +
            statPills.map(([k, v]) =>
              `<div style="padding:4px 6px;border-radius:6px;background:rgba(255,255,255,0.035);border:1px solid rgba(255,255,255,0.07);">` +
                `<div class="step-meta" style="font-size:0.65rem;">${esc(k)}</div>` +
                `<div style="font-size:0.74rem;font-weight:700;color:var(--text);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${esc(v)}">${esc(v)}</div>` +
              `</div>`
            ).join('') + `</div>`;

          // Live 4W Cluster banner(s) — supports 1x4W or 2x4W simultaneous squads!
          let clusterLiveHtml = '';
          const cSquads = Array.isArray(act.active_clusters) && act.active_clusters.length
            ? act.active_clusters
            : (n.cluster_active && n.cluster_target ? [{ slot: 1, target: n.cluster_target, round: act.cluster_round || 1, lifeline_used: act.cluster_lifeline, workers: act.cluster_workers || {} }] : []);
          if (cSquads.length) {
            clusterLiveHtml = cSquads.map(sq => {
              const cw = sq.workers || {};
              const wPills = ['W1', 'W2', 'W3', 'W4'].map(wid => {
                const info = cw[wid] || { state: 'IDLE' };
                const sUp = String(info.state || 'IDLE').toUpperCase();
                const cls = (sUp === 'PROVED' || sUp === 'VERIFIED_LEMMA') ? 'b-verified' : (sUp === 'CRITIC_REJECTED' ? 'b-rejected' : ((sUp === 'PROVING' || sUp === 'SYNTHESIZING' || sUp === 'HELPING') ? 'b-winner' : 'b-partial'));
                return `<span class="badge ${cls}" style="font-size:0.62rem;" title="${esc(info.detail || '')}">${wid}:${esc(sUp)}</span>`;
              }).join(' ');
              const rTag = sq.round ? `R${sq.round}` : 'R1';
              const lTag = sq.lifeline_used ? '+LIFELINE' : '';
              const sqLbl = cSquads.length > 1 ? `Squad #${esc(sq.slot)} (${esc(rTag)}${esc(lTag)})` : `4W ${esc(rTag)}${esc(lTag)}`;
              const tgt = sq.target || {};
              return `<div style="padding:5px 7px;border-radius:7px;background:rgba(56,189,248,0.10);border:1px solid rgba(56,189,248,0.28);margin-bottom:6px;font-size:0.73rem;min-width:0;overflow:hidden;">` +
                `<div class="fleet-line-clip" style="margin-bottom:4px;"><strong style="color:var(--accent);">⚡ ${sqLbl}:</strong> #${esc(tgt.id)} ${esc((tgt.title || '').slice(0, 48))}</div>` +
                `<div style="display:flex;gap:4px;flex-wrap:wrap;">${wPills}</div>` +
              `</div>`;
            }).join('');
          }

          // Active worker lanes list
          const awList = Array.isArray(act.active_workers) ? act.active_workers : [];
          const workersListHtml = awList.length
            ? `<div style="margin-bottom:6px;padding:5px 7px;border-radius:7px;background:rgba(15,23,42,0.55);border:1px solid rgba(255,255,255,0.06);min-width:0;overflow:hidden;">` +
                `<div class="step-meta" style="font-size:0.68rem;font-weight:700;color:#93c5fd;margin-bottom:3px;">Active Lanes (${awList.length}/${pw}) • Session +${esc(st.session_completed || 0)} • Uptime ${esc(upStr)}</div>` +
                awList.slice(0, 5).map(w =>
                  `<div class="step-meta fleet-line-clip" style="font-size:0.70rem;" title="${esc(w.label || '')}">• ${esc(w.label || 'working')} <span style="opacity:0.75;">(${esc(w.elapsed_s ?? 0)}s)</span></div>`
                ).join('') +
              `</div>`
            : `<div class="step-meta" style="font-size:0.71rem;margin-bottom:6px;">Active Lanes: 0/${pw} (Idle) • Session +${esc(st.session_completed || 0)} • Uptime ${esc(upStr)}</div>`;

          // Focus + latest events
          const focusTxt = act.focus_reason ? `<div class="step-meta" style="font-size:0.70rem;margin-bottom:4px;overflow-wrap:anywhere;"><strong>Focus:</strong> ${esc(act.focus_reason)}</div>` : '';
          const recEvs = Array.isArray(act.recent_events) ? act.recent_events.slice(0, 3) : [];
          const recHtml = recEvs.length
            ? `<div style="margin-bottom:7px;padding:4px 7px;border-radius:6px;background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.05);min-width:0;overflow:hidden;">` +
                `<div class="step-meta" style="font-size:0.66rem;font-weight:700;margin-bottom:2px;">Latest Activity</div>` +
                recEvs.map(ev => `<div class="step-meta fleet-line-clip" style="font-size:0.68rem;" title="${esc(ev.message || '')}">› ${esc(ev.message || '')}</div>`).join('') +
              `</div>`
            : '';

          bodyHtml = statsGridHtml + focusTxt + clusterLiveHtml + workersListHtml + recHtml;
        }

        const rp = n.rival_profile || {};
        const rpStyle = String(rp.style || 'balanced');
        const rpIndep = Boolean(rp.independent_brain);
        const rpTag = n.online
          ? `<span class="badge ${rpIndep ? 'b-verified' : 'b-partial'}" style="font-size:0.65rem;" title="${esc(rp.short || '')}">${esc(rp.icon || '⚔️')} ${esc(rp.label || rpStyle)} • ${rpIndep ? 'Own Brain' : 'Shared Brain'}</span>`
          : '';
        const styleOpts = [
          ['algebra_tactician', '⚔️ Algebraic Tactician'],
          ['analytic_architect', '🧭 Analytic Architect'],
          ['frontier_explorer', '🔭 Frontier Explorer'],
          ['balanced', '⚖️ Balanced Generalist'],
        ].map(([k, lbl]) => `<option value="${k}" ${rpStyle === k ? 'selected' : ''}>${lbl}</option>`).join('');
        return `<div class="fleet-node-card" style="padding:10px 10px;border-radius:10px;border:1px solid ${n.online ? 'rgba(52,211,153,0.34)' : 'rgba(248,113,113,0.28)'};background:rgba(9,14,29,0.62);">` +
          `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;min-width:0;">` +
            `<div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;min-width:0;max-width:100%;">` +
              `<strong style="font-size:0.88rem;">${esc(n.hostname || n.url)}</strong>` +
              `<span class="step-meta" style="font-size:0.69rem;word-break:break-all;">${esc(n.display_url || n.url)}</span>` +
              stageTag + rpTag +
            `</div>` +
            onlineBadge +
          `</div>` +
          bodyHtml +
          `<div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;margin-bottom:7px;min-width:0;">` +
            `<button class="${apCls}" type="button" ${n.online ? '' : 'disabled'} onclick="fleetControlUI('${safeUrl}', {auto_pilot: ${!n.auto_pilot}}, this)">Auto-Pilot: ${n.auto_pilot ? 'ON' : 'OFF'}</button>` +
            `<button class="${clCls}" type="button" ${n.online ? '' : 'disabled'} onclick="fleetControlUI('${safeUrl}', {cluster_enabled: ${!n.cluster_enabled}}, this)">4W Cluster: ${n.cluster_enabled ? 'ON' : 'OFF'}</button>` +
            `<button class="small amber" type="button" ${n.online ? '' : 'disabled'} onclick="fleetControlUI('${safeUrl}', {run_cluster_now: true}, this)">⚡ Attack 4W</button>` +
            `<button class="${rpIndep ? 'small purple' : 'small'}" type="button" ${n.online ? '' : 'disabled'} onclick="fleetControlUI('${safeUrl}', {independent_brain: ${!rpIndep}}, this)" title="When Separate Brain is ON, this PC keeps its own PyTorch weights while still sharing code, theorems & discoveries">${rpIndep ? '🧠 Separate Brain' : '🧬 Shared Brain'}</button>` +
            `<select ${n.online ? '' : 'disabled'} onchange="fleetControlUI('${safeUrl}', {rival_style: this.value}, null)" style="padding:4px 6px;border-radius:6px;border:1px solid var(--border);background:var(--surface2);color:var(--text);font-size:0.72rem;max-width:100%;">${styleOpts}</select>` +
          `</div>` +
          `<div class="fleet-sliders-grid">` +
            `<label style="display:flex;flex-direction:column;gap:2px;">` +
              `<span>Workers: <strong id="flPwVal_${idx}">${pw}</strong></span>` +
              `<input type="range" min="1" max="8" value="${pw}" ${n.online ? '' : 'disabled'} onmousedown="FLEET_SLIDER_BUSY=true" ontouchstart="FLEET_SLIDER_BUSY=true" oninput="document.getElementById('flPwVal_${idx}').textContent=this.value" onchange="FLEET_SLIDER_BUSY=false;fleetControlUI('${safeUrl}', {parallel_workers: Number(this.value)}, null)" />` +
            `</label>` +
            `<label style="display:flex;flex-direction:column;gap:2px;">` +
              `<span>CPU Threads: <strong id="flFtVal_${idx}">${ft}</strong></span>` +
              `<input type="range" min="1" max="12" value="${ft}" ${n.online ? '' : 'disabled'} onmousedown="FLEET_SLIDER_BUSY=true" ontouchstart="FLEET_SLIDER_BUSY=true" oninput="document.getElementById('flFtVal_${idx}').textContent=this.value" onchange="FLEET_SLIDER_BUSY=false;fleetControlUI('${safeUrl}', {finetune_threads: Number(this.value)}, null)" />` +
            `</label>` +
          `</div>` +
        `</div>`;
      }).join('');
    } catch (_) {}
  });
}

async function fleetControlUI(targetUrl, patch, btn) {
  try {
    const res = await apiPost('/api/fleet/workers/control', { target_url: targetUrl, ...patch }, btn);
    if (res.ok) {
      showToast(`Updated ${targetUrl === 'local' ? 'This PC' : targetUrl} successfully!`);
    } else {
      showToast(`Fleet control warning: ${res.error || 'partial failure'}`);
    }
    LAST_FLEET_SIG = '';
    await Promise.allSettled([loadFleetWorkers(true), loadStatus(), loadClusterProverStatus()]);
  } catch (e) { showToast('Fleet control error: ' + e.message); }
}

async function enableRivalDivergenceUI(btn) {
  try {
    const nodes = (window._LAST_FLEET_NODES || []).filter(n => n.online);
    const styles = ['algebra_tactician', 'analytic_architect', 'frontier_explorer', 'balanced'];
    let updated = 0;
    for (let i = 0; i < nodes.length; i++) {
      await apiPost('/api/fleet/workers/control', {
        target_url: nodes[i].url,
        rival_style: styles[i % styles.length],
        independent_brain: true,
      }, i === 0 ? btn : null);
      updated++;
    }
    showToast(`Rival Duel Mode ON for ${updated} PC(s): same codebase, distinct fighting styles + independent brains!`);
    LAST_FLEET_SIG = '';
    await loadFleetWorkers(true);
  } catch (e) { showToast('Rival Duel Mode error: ' + e.message); }
}

async function syncUniversalKeyUI(btn) {
  const inp = document.getElementById('universalKeyInput');
  const key = (inp && inp.value ? inp.value.trim() : '');
  if (!key || key.length < 8) {
    showToast('Enter a Universal Key of at least 8 characters first.');
    return;
  }
  try {
    const res = await apiPost('/api/fleet/universal-key', { key, sync_peers: true }, btn);
    localStorage.setItem('mw_token', key);
    const tokInp = document.getElementById('tokenInput');
    if (tokInp) tokInp.value = key;
    if (inp) inp.value = '';
    const okN = (res.synced_peers || []).length;
    const failN = (res.failed_peers || []).length;
    showToast(`Universal Key applied & saved! Synced to ${okN} peer PC(s)` + (failN ? ` (${failN} unreachable)` : ' ✓'));
    LAST_FLEET_SIG = '';
    await loadFleetWorkers(true);
  } catch (e) { showToast('Universal Key sync error: ' + e.message); }
}

async function refreshAll() {
  await Promise.allSettled([loadStatus(), loadClusterProverStatus(), loadFleetWorkers(true), loadProgress(), loadStage8Roadmap(), loadPeerSyncStatus()]);
  setTimeout(() => {
    Promise.allSettled([loadAlerts(), loadBountyRepos(), loadDiscoveries(), loadDailyArena(), loadSwarmLookup(), loadLeaderboard(), loadPvpArena(), loadQueue(), loadFrontier()]);
  }, 150);
}

refreshAll();
// Staggered, non-overlapping Auto-Pilot ticker: keeps UI smooth even under heavy backend load
async function pollLoop() {
  POLL_TICK += 1;
  try {
    await loadStatus();
  } catch (e) {
    const metaEl = document.getElementById('engineStatusMeta');
    if (metaEl) {
      metaEl.style.color = 'var(--amber)';
      metaEl.textContent = 'Connection paused / reconnecting to SER5 node...';
    }
  }
  loadClusterProverStatus().catch(() => {});
  if ((POLL_TICK % 3) === 0) {
    loadFleetWorkers(false).catch(() => {});
  }
  loadAlerts().catch(() => {});
  if (LAST_EVOLUTION === null || (POLL_TICK % 3) === 0) {
    loadProgress().catch(() => {});
  }
  if (LAST_STAGE8_DATA === null || (POLL_TICK % 3) === 1) {
    loadStage8Roadmap().catch(() => {});
  }
  if ((POLL_TICK % 4) === 2) {
    loadDiscoveries().catch(() => {});
    loadFrontier().catch(() => {});
    loadBountyRepos().catch(() => {});
    loadPeerSyncStatus().catch(() => {});
  }
  setTimeout(pollLoop, IS_LEARNING_ACTIVE ? 1500 : 3000);
}
setTimeout(pollLoop, 3000);
</script>
<script src="/static/ascent_3d.js?v=2"></script>
<script>
if (window.mountAscent3D && document.getElementById('mathAscent3DMount')) {
  window.mountAscent3D('mathAscent3DMount', {
    apiUrl: '/api/ascent-graph?focus=math',
    defaultFocus: 'all',
    defaultSelected: 'math_minif2f',
    title: 'MathWhiz 3D Millennium Prize Ascent Spire',
  });
}
</script>
</body>
</html>
"""


def create_app(
    *,
    db_path: str | Path = "data/math_whiz.db",
    checkpoints_dir: str | Path = "checkpoints",
    auth_token: str | None = None,
    start_engine: bool = True,
    default_autopilot: bool = True,
    default_parallel_workers: int = 2,
    default_finetune_threads: int = 4,
    http_port: int = 8765,
    enable_peer_discovery: bool | None = None,
    project_root: str | Path | None = None,
) -> FastAPI:
    """Create the FastAPI application backing the remote Game UI, Engine, and League API."""
    resolved_project_root = Path(project_root).resolve() if project_root is not None else None
    resolved_token = auth_token if auth_token is not None else os.environ.get("MATH_WHIZ_TOKEN")
    if resolved_token == "":
        resolved_token = None

    engine = EngineCoordinator(
        db_path=db_path,
        checkpoints_dir=checkpoints_dir,
        auto_pilot=default_autopilot,
        parallel_workers=default_parallel_workers,
        finetune_threads=default_finetune_threads,
        http_port=http_port,
        enable_peer_discovery=enable_peer_discovery,
    )

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if start_engine:
            engine.start()
            _cached_sciencebot_bridge()
        try:
            yield
        finally:
            engine.stop()

    app = FastAPI(title="Math Whiz Arena", version="0.2.0", lifespan=lifespan)
    app.state.engine = engine

    _web_cache_lock = threading.Lock()
    _web_cache: dict[str, tuple[float, Any]] = {}

    @app.middleware("http")
    async def no_cache_api_middleware(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
            if request.method in ("POST", "PUT", "DELETE", "PATCH"):
                with _web_cache_lock:
                    _web_cache.clear()
        return response

    _shared_store = ExperienceStore(db_path)

    def get_store() -> ExperienceStore:
        return _shared_store

    def _get_universal_key(store: ExperienceStore) -> str:
        saved = str(store.get_app_setting("universal_cluster_key", "") or "").strip()
        if saved:
            return saved
        env_u = str(os.environ.get("MATH_WHIZ_UNIVERSAL_KEY", "") or "").strip()
        if env_u:
            return env_u
        return str(resolved_token or "").strip()

    def _get_accepted_tokens(store: ExperienceStore) -> list[str]:
        toks: list[str] = []
        for cand in (
            resolved_token,
            store.get_app_setting("universal_cluster_key", ""),
            os.environ.get("MATH_WHIZ_UNIVERSAL_KEY", ""),
        ):
            s = str(cand or "").strip()
            if s and s not in toks:
                toks.append(s)
        return toks

    def require_auth(
        authorization: str | None = Header(default=None),
        x_math_whiz_token: str | None = Header(default=None),
        token: str | None = Query(default=None),
    ) -> None:
        accepted = _get_accepted_tokens(get_store())
        if not accepted:
            return
        supplied = x_math_whiz_token or token
        if not supplied and authorization and authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        if not supplied or not any(hmac.compare_digest(supplied, tok) for tok in accepted):
            raise HTTPException(status_code=401, detail="Invalid or missing access token")

    def _cached(key: str, ttl_s: float, loader: Any) -> Any:
        now_m = time.monotonic()
        with _web_cache_lock:
            hit = _web_cache.get(key)
            if hit is not None and (now_m - hit[0]) < ttl_s:
                return hit[1]
        val = loader()
        with _web_cache_lock:
            _web_cache[key] = (time.monotonic(), val)
        return val

    def _cached_stats(store: ExperienceStore) -> dict[str, Any]:
        return dict(_cached("stats", 8.0, store.get_stats))

    def _cached_evolution(store: ExperienceStore) -> dict[str, Any]:
        return _cached("evolution", 15.0, lambda: compute_evolution_ladder(store, stats=_cached_stats(store)))

    def _cached_stage8(store: ExperienceStore) -> dict[str, Any]:
        return _cached("stage8", 12.0, lambda: get_stage8_curriculum_status(store))

    def _cached_toolchain() -> dict[str, Any]:
        return _cached("toolchain", 60.0, get_defi_toolchain_status)

    _sb_lock = threading.Lock()
    _sb_state: dict[str, Any] = {"data": {"online": False}, "ts": 0.0, "inflight": False}

    def _fetch_sciencebot_bridge() -> dict[str, Any]:
        raw_base = os.environ.get("MATH_WHIZ_SCIENCEBOT_URL", "").strip().rstrip("/")
        candidates = [raw_base] if raw_base else [
            "http://host.docker.internal:8000",
            "http://127.0.0.1:8000",
        ]
        for base in candidates:
            if not base:
                continue
            try:
                with urllib.request.urlopen(f"{base}/api/science/dual-progress", timeout=12.0) as resp:
                    if resp.status != 200:
                        continue
                    payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
                mk4 = payload.get("mk4_mission") or {}
                mwf = payload.get("mathwhiz_foundation") or {}
                lc = payload.get("live_compute") or {}
                return {
                    "online": True,
                    "url": base,
                    "running": bool(payload.get("running", False)),
                    "model": str(payload.get("model") or lc.get("model") or "sciencebot-mk4-8b"),
                    "mk4_verified": int(mk4.get("successful_sciences", 0) or 0),
                    "mk4_cycles": int(mk4.get("total_cycles", 0) or 0),
                    "mk4_pass_pct": float(mk4.get("pass_pct", 0.0) or 0.0),
                    "mk4_goal": int(mk4.get("goal", 1000) or 1000),
                    "foundation_checks": int(mwf.get("checks_run", 0) or 0),
                    "active_brain_loaded": bool(mwf.get("active_brain_loaded", False)),
                }
            except Exception:
                continue
        return {"online": False}

    def _refresh_sciencebot_bg() -> None:
        try:
            res = _fetch_sciencebot_bridge()
            with _sb_lock:
                _sb_state["data"] = res
                _sb_state["ts"] = time.monotonic()
        finally:
            with _sb_lock:
                _sb_state["inflight"] = False

    def _cached_sciencebot_bridge() -> dict[str, Any]:
        now_m = time.monotonic()
        should_spawn = False
        with _sb_lock:
            snap = dict(_sb_state["data"])
            if start_engine and not _sb_state["inflight"] and (_sb_state["ts"] == 0.0 or (now_m - _sb_state["ts"]) >= 12.0):
                _sb_state["inflight"] = True
                should_spawn = True
        if should_spawn:
            threading.Thread(target=_refresh_sciencebot_bg, name="mw-sb-bridge", daemon=True).start()
        return snap

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html = _INDEX_HTML.replace("__AUTH_REQUIRED__", "true" if resolved_token else "false")
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        """Lock-free, zero-DB liveness probe for the watchdog and load checks."""
        return {
            "ok": True,
            "engine_running": bool(engine._thread is not None and engine._thread.is_alive()),
            "ts": round(time.time(), 2),
        }

    @app.get("/static/ascent_3d.js")
    def api_ascent_3d_js() -> Response:
        for cand in (
            Path(r"C:\AG clone\static\ascent_3d.js"),
            Path(r"C:\dt\hive_mind\dashboard\ascent_3d.js"),
        ):
            if cand.is_file():
                return Response(
                    content=cand.read_text(encoding="utf-8"),
                    media_type="application/javascript",
                    headers={"Cache-Control": "no-cache"},
                )
        raise HTTPException(status_code=404, detail="ascent_3d.js not found")

    @app.get("/api/ascent-graph")
    def api_ascent_graph(focus: str = Query(default="math")) -> Response:
        """Live 3D Ascent Spire telemetry — plugs into LocalGravity (:8420) hub first with local fallback."""
        hub_base = os.getenv("LOCALGRAVITY_HUB_URL", "http://127.0.0.1:8420").rstrip("/")
        try:
            req = urllib.request.Request(f"{hub_base}/api/ascent-graph?focus={focus}")
            with urllib.request.urlopen(req, timeout=3.5) as resp:
                if 200 <= int(resp.status) < 300:
                    payload = resp.read().decode("utf-8")
                    return Response(content=payload, media_type="application/json", headers={"Cache-Control": "no-cache"})
        except Exception:
            pass
        try:
            import sys as _sys
            ag_root = r"C:\AG clone"
            if ag_root not in _sys.path:
                _sys.path.insert(0, ag_root)
            from backend.ascent_graph import build_ascent_graph
            data = build_ascent_graph(focus=focus, hub_name="LocalGravity (:8420 offline)")
            if isinstance(data.get("hub"), dict):
                data["hub"]["connected"] = False
            return Response(
                content=json.dumps(data),
                media_type="application/json",
                headers={"Cache-Control": "no-cache"},
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Ascent graph unavailable: {exc}") from exc

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        store = get_store()
        stats = _cached_stats(store)
        stats["day_key"] = current_day_key()
        stats["lean4"] = _cached("lean4_status", 30.0, get_lean_status)
        stats["engine"] = engine.get_status()
        stats["money_alerts"] = _cached("money_alerts_summary", 4.0, store.get_money_alert_summary)
        stats["llm_stack"] = _resolve_llm_stack_status()
        stats["sciencebot_bridge"] = _cached_sciencebot_bridge()
        return stats

    @app.get("/api/alerts")
    def api_alerts(
        limit: int = Query(default=30, ge=1, le=200),
        unread_only: bool = Query(default=False),
    ) -> dict[str, Any]:
        store = get_store()
        return {
            "summary": store.get_money_alert_summary(),
            "alerts": store.list_money_alerts(limit=limit, unacknowledged_only=unread_only),
            "config": get_public_alert_config(store),
        }

    @app.post("/api/alerts/config", dependencies=[Depends(require_auth)])
    def api_alerts_config(req: AlertConfigRequest) -> dict[str, Any]:
        store = get_store()
        patch = {k: v for k, v in req.model_dump().items() if v is not None}
        return save_alert_config(store, patch)

    @app.post("/api/alerts/test", dependencies=[Depends(require_auth)])
    def api_alerts_test() -> dict[str, Any]:
        store = get_store()
        return send_test_money_alert(store)

    @app.post("/api/alerts/ack", dependencies=[Depends(require_auth)])
    def api_alerts_ack(req: AlertAckRequest | None = None) -> dict[str, Any]:
        store = get_store()
        aid = req.alert_id if req is not None else None
        cnt = store.acknowledge_money_alerts(aid)
        return {"acknowledged": cnt, "summary": store.get_money_alert_summary()}

    @app.post("/api/bounty/watch-scan", dependencies=[Depends(require_auth)])
    def api_bounty_watch_scan(req: BountyWatchScanRequest | None = None) -> dict[str, Any]:
        store = get_store()
        cfg = req or BountyWatchScanRequest()
        return scan_watched_bounty_repos(
            store,
            watch_dir=cfg.watch_dir.strip() or None,
            force_rescan=cfg.force_rescan,
            deep_verify=cfg.deep_verify,
        )

    @app.get("/api/bounty/repos")
    def api_bounty_repos() -> dict[str, Any]:
        store = get_store()
        cfg = get_public_alert_config(store)
        raw_bf = store.get_app_setting("bounty_focus", False)
        bf_on = bool(raw_bf.get("enabled") if isinstance(raw_bf, dict) else raw_bf)
        return {
            "toolchain": _cached_toolchain(),
            "watch_dir": cfg["bounty_watch_dir"],
            "repos": list_watched_bounty_repos(cfg["bounty_watch_dir"]),
            "bounty_focus": bf_on,
        }

    @app.post("/api/bounty/clone", dependencies=[Depends(require_auth)])
    def api_bounty_clone(req: BountyCloneRequest) -> dict[str, Any]:
        store = get_store()
        cfg = get_public_alert_config(store)
        try:
            return clone_bounty_repo(
                req.repo_url,
                watch_dir=cfg["bounty_watch_dir"],
                name=req.name,
                branch=req.branch,
                scope_text=req.scope_text,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/bounty/mode", dependencies=[Depends(require_auth)])
    def api_bounty_mode(req: BountyModeRequest) -> dict[str, Any]:
        store = get_store()
        store.set_app_setting("bounty_focus", {"enabled": bool(req.enabled)})
        return {"bounty_focus": bool(req.enabled)}

    @app.post("/api/bounty/scope", dependencies=[Depends(require_auth)])
    def api_bounty_scope(req: BountyScopeRequest) -> dict[str, Any]:
        try:
            return save_repo_scope(req.repo_path, req.scope_text)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/bounty/catalog")
    def api_bounty_catalog(limit: int = Query(default=30, ge=1, le=80)) -> dict[str, Any]:
        return fetch_live_bounty_catalog(max_items=limit)

    @app.post("/api/bounty/sync-live", dependencies=[Depends(require_auth)])
    def api_bounty_sync_live(req: BountySyncRequest | None = None) -> dict[str, Any]:
        store = get_store()
        cfg = req or BountySyncRequest()
        return auto_fill_bounty_repos(
            store,
            max_repos=cfg.max_repos,
            min_reward_usd=cfg.min_reward_usd,
            max_reward_usd=cfg.max_reward_usd,
            verify_build=cfg.verify_build,
        )

    @app.post("/api/bounty/pre-audit", dependencies=[Depends(require_auth)])
    def api_bounty_pre_audit(req: PreAuditRequest) -> dict[str, Any]:
        target = (req.target_path or "").strip()
        if not target:
            raise HTTPException(status_code=400, detail="target_path is required")
        target_p = Path(target)
        if not target_p.exists():
            raise HTTPException(status_code=404, detail=f"Target path not found: {target}")
        return run_client_pre_audit(
            target_p,
            protocol_name=req.protocol_name,
            client_name=req.client_name,
            run_slither=req.run_slither,
            verify_with_forge=req.verify_with_forge,
            run_invariant_fuzz=req.run_invariant_fuzz,
        )

    @app.get("/api/bounty/pre-audits")
    def api_bounty_pre_audits(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
        packages = list_pre_audit_packages(limit=limit)
        return {"count": len(packages), "packages": packages}

    @app.get("/api/bounty/pre-audits/{slug}/{filename}")
    def api_bounty_pre_audit_file(slug: str, filename: str) -> Response:
        allowed_files = {
            "PRE_AUDIT_REPORT.md",
            "PRE_AUDIT_REPORT.html",
            "InvariantPreAudit.t.sol",
            "report.json",
        }
        if (
            not slug
            or ".." in slug
            or not all(c.isalnum() or c in "._-" for c in slug)
            or filename not in allowed_files
        ):
            raise HTTPException(status_code=400, detail="Invalid pre-audit package or filename")
        base_root = Path(pre_audit_mod.DEFAULT_PRE_AUDITS_DIR).resolve()
        candidate = (base_root / slug / filename).resolve()
        if not candidate.is_relative_to(base_root) or not candidate.is_file():
            raise HTTPException(status_code=404, detail="Pre-audit artifact not found")
        text = candidate.read_text(encoding="utf-8", errors="replace")
        if filename.endswith(".html"):
            return HTMLResponse(content=text)
        if filename.endswith(".json"):
            return Response(content=text, media_type="application/json")
        return PlainTextResponse(content=text)

    @app.get("/api/progress")
    def api_progress() -> dict[str, Any]:
        store = get_store()
        return {
            "checkpoints": store.list_checkpoint_history(limit=12),
            "between_lesson": _cached("between_lesson", 3.0, store.get_between_lesson_summary),
            "curriculum_focus": engine.get_curriculum_focus(),
            "curriculum_tiers": store.get_curriculum_tiers(),
            "refinements": _cached("refinements", 4.0, store.get_refinement_stats),
            "evolution": _cached_evolution(store),
            "lean4": _cached("lean4_status", 30.0, get_lean_status),
        }

    @app.post("/api/evolution/qualify", dependencies=[Depends(require_auth)])
    def api_evolution_qualify(stage: str = Query(default="3")) -> dict[str, Any]:
        store = get_store()
        if str(stage).strip() == "7":
            res = run_stage7_qualifying_exam(store, run_lean4=True, record=True, export_jsonl=True)
            res["evolution"] = compute_evolution_ladder(store)
            return res
        if str(stage).strip() == "4":
            res = run_stage4_qualifying_exam(store, run_lean4=True, record=True, export_jsonl=True)
            res["evolution"] = compute_evolution_ladder(store)
            return res
        brain = load_active_brain(store, checkpoints_dir)
        res = run_grad_qualifying_exam(store, brain=brain, run_lean4=True, record=True)
        res["evolution"] = compute_evolution_ladder(store)
        return res

    @app.get("/api/frontier")
    def api_frontier(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
        store = get_store()
        st = _cached_stats(store)
        return {
            "summary": {
                "frontier_proved": st.get("frontier_proved", 0),
                "frontier_refuted": st.get("frontier_refuted", 0),
                "frontier_lean4": st.get("frontier_lean4", 0),
                "frontier_domains": st.get("frontier_domains", 0),
                "open_frontier_proved": st.get("open_frontier_proved", 0),
            },
            "conjectures": store.list_frontier_conjectures(limit=limit),
        }

    @app.post("/api/frontier/submit", dependencies=[Depends(require_auth)])
    def api_frontier_submit(req: FrontierSubmitRequest) -> dict[str, Any]:
        store = get_store()
        res = submit_stage8_open_conjecture(
            store,
            title=req.title,
            domain=req.domain,
            statement=req.statement,
            lean4_code=req.lean4_code,
            lemma_dag=req.lemma_dag,
        )
        res["evolution"] = compute_evolution_ladder(store)
        return res

    @app.get("/api/engine/status")
    def api_engine_status() -> dict[str, Any]:
        return engine.get_status()

    @app.post("/api/engine/config", dependencies=[Depends(require_auth)])
    def api_engine_config(req: EngineConfigRequest) -> dict[str, Any]:
        return engine.update_config(
            auto_pilot=req.auto_pilot,
            parallel_workers=req.parallel_workers,
            finetune_threads=req.finetune_threads,
        )

    @app.post("/api/engine/interrupt", dependencies=[Depends(require_auth)])
    def api_engine_interrupt(req: InterruptRequest) -> dict[str, Any]:
        if not engine.get_status()["running"]:
            engine.start()
        return engine.submit_interrupt(req.kind, req.payload)

    @app.get("/api/jobs/{job_id}")
    def api_get_job(job_id: str) -> dict[str, Any]:
        job = engine.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown job_id")
        return job

    @app.get("/api/discoveries")
    def api_discoveries(
        status: str = Query(default="READY"),
        limit: int = Query(default=50, ge=1, le=200),
        sort: str = Query(default="novelty"),
    ) -> dict[str, Any]:
        store = get_store()
        return {"discoveries": store.list_discoveries(status=status, limit=limit, sort=sort)}

    @app.post("/api/discoveries/{discovery_id}/submit", dependencies=[Depends(require_auth)])
    def api_submit_discovery(discovery_id: int) -> dict[str, Any]:
        store = get_store()
        try:
            return submit_discovery_to_competition(store, discovery_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/discoveries/{discovery_id}/dismiss", dependencies=[Depends(require_auth)])
    def api_dismiss_discovery(discovery_id: int) -> dict[str, Any]:
        store = get_store()
        if store.get_discovery(discovery_id) is None:
            raise HTTPException(status_code=404, detail="Unknown discovery_id")
        store.update_discovery_status(discovery_id, status="DISMISSED")
        return {"dismissed": discovery_id}

    @app.get("/api/problems")
    def api_problems(limit: int = Query(default=30, ge=1, le=100)) -> dict[str, Any]:
        store = get_store()
        return {"problems": store.list_recent_problems(limit=limit)}

    @app.get("/api/swarm/equations")
    def api_swarm_equations(
        q: str = Query(default=""),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        store = get_store()
        return {"equations": store.list_swarm_equations(search=q, limit=limit)}

    @app.get("/api/league/daily")
    def api_league_daily(day_key: str | None = None) -> dict[str, Any]:
        store = get_store()
        dkey = day_key or current_day_key()

        def _load_daily() -> dict[str, Any]:
            challenges = store.get_daily_challenges(dkey)
            enriched = []
            for ch in challenges:
                enriched.append(
                    {
                        **ch,
                        "equations": list(ch["equations"]),
                        "submissions": store.get_submissions_for_challenge(ch["id"]),
                        "debate": store.get_debate_for_challenge(ch["id"]),
                    }
                )
            return {"day_key": dkey, "challenges": enriched}

        return _cached(f"league_daily:{dkey}", 4.0, _load_daily)

    @app.get("/api/league/leaderboard")
    def api_leaderboard() -> dict[str, Any]:
        store = get_store()
        return {"bots": store.list_bots()}

    # --- Synchronous / Direct Endpoints (backwards-compatible for CLI, tests & direct scripts) ---

    @app.post("/api/solve", dependencies=[Depends(require_auth)])
    def api_solve(req: SolveRequest) -> dict[str, Any]:
        store = get_store()
        brain = load_active_brain(store, checkpoints_dir)
        inv = ScientificInvestigator(store=store, brain=brain)
        report = inv.investigate(
            req.equation,
            max_cycles=req.max_cycles,
            record_memory=req.record_memory,
        )
        steps_out = [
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
            for s in report.steps
        ]
        return {
            "equations": list(report.equations),
            "verdict": report.verdict.value,
            "solutions": [dict(d) for d in report.solutions],
            "summary": report.summary,
            "completeness_note": report.verification.completeness_note,
            "steps": steps_out,
        }

    @app.get("/api/translator")
    def api_translator_status() -> dict[str, Any]:
        return get_translator_status()

    @app.post("/api/translate", dependencies=[Depends(require_auth)])
    def api_translate(req: TranslateRequest) -> dict[str, Any]:
        try:
            plan = translate_english_to_formal(req.text)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "problem_kind": plan.problem_kind,
            "equations": list(plan.equations),
            "domain": dict(plan.domain),
            "strict": plan.strict,
            "lhs_str": plan.lhs_str,
            "rhs_str": plan.rhs_str,
            "rung3_kind": plan.rung3_kind,
            "rung3_params": dict(plan.rung3_params),
            "target_quantity": plan.target_quantity,
            "target_aggregator": plan.target_aggregator,
            "round_trip_english": plan.round_trip_english,
            "consistency_warnings": list(plan.consistency_warnings),
            "backend": plan.backend,
            "lean4_draft": _build_lean4_from_plan(plan) or "",
        }

    @app.post("/api/translate-solve", dependencies=[Depends(require_auth)])
    def api_translate_solve(req: TranslateRequest) -> dict[str, Any]:
        store = get_store()
        try:
            res = translate_and_solve(
                req.text,
                store=store,
                checkpoints_dir=checkpoints_dir,
                run_lean4=req.run_lean4,
                record_memory=req.record_memory,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "status": res.status,
            "solutions": [dict(d) for d in res.solutions],
            "final_answer": res.final_answer,
            "proof_certificate": res.proof_certificate,
            "counterexamples": list(res.counterexamples),
            "lean4_verified": res.lean4_verified,
            "lean4_code": res.lean4_code,
            "round_trip_english": res.round_trip_english,
            "consistency_ok": res.consistency_ok,
            "details": res.details,
            "plan": {
                "problem_kind": res.plan.problem_kind,
                "equations": list(res.plan.equations),
                "domain": dict(res.plan.domain),
                "target_quantity": res.plan.target_quantity,
                "target_aggregator": res.plan.target_aggregator,
                "round_trip_english": res.plan.round_trip_english,
                "consistency_warnings": list(res.plan.consistency_warnings),
                "backend": res.plan.backend,
            },
        }

    @app.post("/api/frontier/auto-prove", dependencies=[Depends(require_auth)])
    def api_frontier_auto_prove(req: AutoProveRequest) -> dict[str, Any]:
        store = get_store()
        res = prove_lean_theorem(req.lean_target, store=store, record_memory=True)
        out: dict[str, Any] = {
            "proved": res.proved,
            "theorem_name": res.theorem_name,
            "winning_label": res.winning_label,
            "full_lean_code": res.full_lean_code,
            "retrieved_lemmas": list(res.retrieved_lemmas),
            "attempts": res.attempts,
            "error_summary": res.error_summary,
            "elapsed_ms": res.elapsed_ms,
        }
        if res.proved and req.submit:
            sub = submit_stage8_open_conjecture(
                store,
                title=req.title,
                domain=req.domain,
                statement=req.statement or f"Auto-proved {res.theorem_name}",
                lean4_code=res.full_lean_code,
            )
            out["submission"] = sub
            out["evolution"] = compute_evolution_ladder(store)
        return out

    @app.get("/api/benchmarks")
    def api_benchmarks_info() -> dict[str, Any]:
        store = get_store()
        tiers = store.get_curriculum_tiers()
        llm_bench = get_llm_benchmark_status(store)
        return {
            "word_suite_size": len(EXTERNAL_COMPETITION_BENCH),
            "lean_suite_size": len(EXTERNAL_LEAN_BENCH),
            "last_recorded": tiers.get("ext_bench"),
            "llm_benchmark": llm_bench,
            "llm_active_model": os.environ.get("MATH_WHIZ_LLM_MODEL", "").strip(),
        }

    @app.post("/api/benchmarks/run", dependencies=[Depends(require_auth)])
    def api_benchmarks_run(req: BenchmarkRequest) -> dict[str, Any]:
        store = get_store()
        return run_competition_benchmark(
            store,
            run_lean4=req.run_lean4,
            include_lean_track=req.include_lean_track,
            record_memory=req.record_memory,
        )

    @app.post("/api/benchmarks/llm", dependencies=[Depends(require_auth)])
    def api_benchmarks_llm(req: LlmBenchmarkRequest | None = None) -> dict[str, Any]:
        store = get_store()
        cfg = req or LlmBenchmarkRequest()
        return run_llm_benchmark(
            store,
            base_url=cfg.base_url,
            model=cfg.model,
            include_lean_track=cfg.include_lean_track,
            record_memory=cfg.record_memory,
            max_items_per_track=cfg.max_items_per_track,
        )

    @app.get("/api/quiz/deal")
    def api_quiz_deal(level: str = Query(default="auto")) -> dict[str, Any]:
        store = get_store()
        return deal_quiz_problem(store, level=level)

    @app.post("/api/quiz/run", dependencies=[Depends(require_auth)])
    def api_quiz_run(req: QuizRunRequest) -> dict[str, Any]:
        store = get_store()
        try:
            return run_quiz_challenge(
                store,
                mode=req.mode,
                prompt=req.prompt,
                expected_answer=req.expected_answer,
                challenge_llm=req.challenge_llm,
                checkpoints_dir=checkpoints_dir,
                run_lean4=req.run_lean4,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/stumper/history")
    def api_stumper_history(limit: int = Query(default=12, ge=1, le=25)) -> dict[str, Any]:
        store = get_store()
        return {"duels": get_auto_stumper_history(store, limit=limit)}

    @app.post("/api/stumper/duel", dependencies=[Depends(require_auth)])
    def api_stumper_duel(req: StumperDuelRequest | None = None) -> dict[str, Any]:
        store = get_store()
        cfg = req or StumperDuelRequest()
        return run_auto_stumper_duel(
            store,
            challenge_count=cfg.challenge_count,
            include_llm=cfg.include_llm,
        )

    @app.post("/api/finetune/export-llm", dependencies=[Depends(require_auth)])
    def api_export_llm_bundle() -> dict[str, Any]:
        store = get_store()
        return export_llm_finetune_bundle(store, out_dir=Path(db_path).parent / "finetune")

    @app.get("/api/stage8/curriculum")
    def api_stage8_curriculum() -> dict[str, Any]:
        store = get_store()
        return _cached_stage8(store)

    @app.post("/api/stage8/readiness-exam", dependencies=[Depends(require_auth)])
    def api_stage8_readiness_exam(
        run_lean4: bool = Query(default=True),
        record: bool = Query(default=True),
    ) -> dict[str, Any]:
        store = get_store()
        res = run_stage8_readiness_exam(store, run_lean4=run_lean4, record=record)
        res["evolution"] = compute_evolution_ladder(store)
        return res

    @app.post("/api/stage8/drill", dependencies=[Depends(require_auth)])
    def api_stage8_drill(req: Stage8DrillRequest | None = None) -> dict[str, Any]:
        store = get_store()
        cfg = req or Stage8DrillRequest()
        return run_stage8_queue_batch(
            store,
            limit=cfg.limit,
            run_lean4=cfg.run_lean4,
            seed_if_empty=True,
            rotate_tracks=cfg.rotate_tracks,
        )

    @app.post("/api/geometry/battery", dependencies=[Depends(require_auth)])
    def api_geometry_battery(req: BatteryRunRequest | None = None) -> dict[str, Any]:
        cfg = req or BatteryRunRequest()
        if app.state.engine is not None and bool(app.state.engine.get_status().get("running")):
            return app.state.engine.submit_interrupt(
                "geometry_lab",
                {"count": cfg.count, "run_lean4": cfg.run_lean4},
            )
        store = get_store()
        return run_geometry_battery_session(
            store,
            count=cfg.count,
            run_lean4=cfg.run_lean4,
            checkpoints_dir=checkpoints_dir,
        )

    @app.post("/api/olympiad/battery", dependencies=[Depends(require_auth)])
    def api_olympiad_battery(req: BatteryRunRequest | None = None) -> dict[str, Any]:
        cfg = req or BatteryRunRequest()
        if app.state.engine is not None and bool(app.state.engine.get_status().get("running")):
            return app.state.engine.submit_interrupt(
                "olympiad_battery",
                {"count": cfg.count, "run_lean4": cfg.run_lean4, "export_distill": cfg.export_distill},
            )
        store = get_store()
        return run_olympiad_battery_session(
            store,
            count=cfg.count,
            run_lean4=cfg.run_lean4,
            checkpoints_dir=checkpoints_dir,
            export_distill=cfg.export_distill,
            finetune_dir=Path(db_path).parent / "finetune",
        )

    @app.post("/api/defi/battery", dependencies=[Depends(require_auth)])
    def api_defi_battery(req: BatteryRunRequest | None = None) -> dict[str, Any]:
        cfg = req or BatteryRunRequest()
        if app.state.engine is not None and bool(app.state.engine.get_status().get("running")):
            return app.state.engine.submit_interrupt(
                "defi_lab",
                {"count": cfg.count, "run_lean4": cfg.run_lean4, "export_distill": cfg.export_distill},
            )
        store = get_store()
        return run_defi_battery_session(
            store,
            count=cfg.count,
            run_lean4=cfg.run_lean4,
            checkpoints_dir=checkpoints_dir,
            export_distill=cfg.export_distill,
            finetune_dir=Path(db_path).parent / "finetune",
        )

    @app.post("/api/defi/audit", dependencies=[Depends(require_auth)])
    def api_defi_audit(req: DeFiAuditRequest) -> dict[str, Any]:
        store = get_store()
        repo_p = (req.repo_path or "").strip()
        src = (req.source_code or "").strip()
        if repo_p:
            try:
                rep = audit_solidity_repo(
                    repo_p,
                    include_tests=req.include_tests,
                    run_slither=req.run_slither,
                    verify_with_forge=req.verify_with_forge,
                    max_forge_targets=req.max_targets,
                )
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        else:
            if not src:
                raise HTTPException(status_code=422, detail="Provide either source_code or repo_path.")
            rep = audit_solidity_source(src, file_path="<web_snippet>")
        out = rep.to_dict()
        if req.notify and rep.findings:
            nres = notify_if_defi_report_money_worthy(store, rep, is_synthetic_drill=False)
            out["alerts_triggered"] = int(nres.get("alerted_count", 0))
        else:
            out["alerts_triggered"] = 0
        return out

    @app.post("/api/stage8/generate", dependencies=[Depends(require_auth)])
    def api_stage8_generate(req: Stage8GenerateRequest | None = None) -> dict[str, Any]:
        store = get_store()
        cfg = req or Stage8GenerateRequest()
        return generate_stage8_practice_batch(
            store,
            count=cfg.count,
            use_llm=cfg.use_llm,
        )

    @app.post("/api/stage8/enqueue", dependencies=[Depends(require_auth)])
    def api_stage8_enqueue(req: Stage8EnqueueRequest) -> dict[str, Any]:
        store = get_store()
        ids = import_lean_targets_from_text(
            store,
            req.lean_text,
            title_prefix=req.title_prefix,
            domain=req.domain,
            track=req.track,
            difficulty=req.difficulty,
            is_external_open=req.is_external_open,
            source="external:web",
        )
        if not ids:
            raise HTTPException(
                status_code=422,
                detail="No valid `theorem <name> ...` declarations parsed from lean_text.",
            )
        return {
            "queued_ids": ids,
            "queued_count": len(ids),
            "queue_stats": store.get_stage8_queue_stats(),
        }

    @app.post("/api/stage8/load-pack", dependencies=[Depends(require_auth)])
    def api_stage8_load_pack() -> dict[str, Any]:
        store = get_store()
        return load_external_problem_pack(store, retry_deferred=True)

    @app.post("/api/stage8/load-stage9", dependencies=[Depends(require_auth)])
    def api_stage8_load_stage9() -> dict[str, Any]:
        store = get_store()
        return load_stage9_research_packs(
            store,
            include_blind_competition=True,
            retry_deferred=True,
        )

    @app.post("/api/stage8/load-competitions", dependencies=[Depends(require_auth)])
    def api_stage8_load_competitions(limit: int = Query(default=0)) -> dict[str, Any]:
        store = get_store()
        return load_competition_mix(
            store,
            limit=limit if limit > 0 else None,
            retry_deferred=True,
        )

    @app.post("/api/stage8/load-geometry", dependencies=[Depends(require_auth)])
    def api_stage8_load_geometry() -> dict[str, Any]:
        store = get_store()
        return load_geometry_pack(store, retry_deferred=True)

    @app.post("/api/stage8/load-geometry-v7", dependencies=[Depends(require_auth)])
    def api_stage8_load_geometry_v7() -> dict[str, Any]:
        store = get_store()
        return load_advanced_geometry_pack(store, retry_deferred=True)

    @app.post("/api/stage8/load-defi", dependencies=[Depends(require_auth)])
    def api_stage8_load_defi() -> dict[str, Any]:
        store = get_store()
        return load_defi_invariants_pack(store, retry_deferred=True)

    @app.post("/api/stage8/load-math-physics", dependencies=[Depends(require_auth)])
    def api_stage8_load_math_physics() -> dict[str, Any]:
        store = get_store()
        return load_math_physics_pack(store, retry_deferred=True)

    @app.post("/api/stage8/enqueue-science-claim", dependencies=[Depends(require_auth)])
    def api_stage8_enqueue_science_claim(req: ScienceClaimEnqueueRequest) -> dict[str, Any]:
        store = get_store()
        return enqueue_science_claim_target(
            store,
            title=req.title,
            domain=req.domain,
            hypothesis=req.hypothesis,
            equation=req.equation,
            lean_target=req.lean_target,
            science_id=req.science_id,
            variables_and_assumptions=req.variables_and_assumptions,
        )

    @app.post("/api/hunt", dependencies=[Depends(require_auth)])
    def api_hunt(req: HuntRequest) -> dict[str, Any]:
        store = get_store()
        hunter = EquationHunter(store=store)
        if store.get_stats()["total_problems"] == 0:
            hunter.seed_curated_corpus()
        hunted = hunter.hunt(target_count=req.count, prefer_stumpers=True)
        brain = load_active_brain(store, checkpoints_dir)
        inv = ScientificInvestigator(store=store, brain=brain)
        investigated = []
        if req.investigate_limit > 0:
            pending = store.fetch_pending_problems(limit=req.investigate_limit)
            for item in pending:
                rep = inv.investigate(
                    item["equations"],
                    max_cycles=14,
                    record_memory=True,
                    problem_id=item["id"],
                )
                investigated.append(
                    {
                        "id": item["id"],
                        "equations": list(item["equations"]),
                        "verdict": rep.verdict.value,
                        "solutions": [dict(d) for d in rep.solutions],
                    }
                )
        return {"hunted_count": len(hunted), "investigated": investigated}

    @app.post("/api/work", dependencies=[Depends(require_auth)])
    def api_work(req: WorkRequest) -> dict[str, Any]:
        store = get_store()
        brain = load_active_brain(store, checkpoints_dir)
        inv = ScientificInvestigator(store=store, brain=brain)
        pending = store.fetch_pending_problems(limit=req.limit)
        worked = []
        for item in pending:
            rep = inv.investigate(
                item["equations"],
                max_cycles=req.max_cycles,
                record_memory=True,
                problem_id=item["id"],
            )
            worked.append(
                {
                    "id": item["id"],
                    "equations": list(item["equations"]),
                    "verdict": rep.verdict.value,
                    "solutions": [dict(d) for d in rep.solutions],
                    "cycles_used": rep.cycles_used,
                }
            )
        return {"worked": worked}

    @app.post("/api/brainstorm", dependencies=[Depends(require_auth)])
    def api_brainstorm(req: BrainstormRequest) -> dict[str, Any]:
        store = get_store()
        return run_brainstorm_session(
            store,
            count=req.count,
            max_cycles=req.max_cycles,
            auto_finetune=req.auto_finetune,
            epochs=req.epochs,
            checkpoints_dir=str(checkpoints_dir),
        )

    @app.post("/api/physics", dependencies=[Depends(require_auth)])
    def api_physics(req: PhysicsRequest) -> dict[str, Any]:
        store = get_store()
        return run_physics_session(
            store,
            count=req.count,
            max_cycles=req.max_cycles,
            auto_finetune=req.auto_finetune,
            epochs=req.epochs,
            checkpoints_dir=str(checkpoints_dir),
        )

    @app.get("/api/theorems")
    def api_list_theorems(
        status: str = Query(default="ALL"),
        limit: int = Query(default=40, ge=1, le=200),
    ) -> dict[str, Any]:
        store = get_store()
        return {"theorems": store.list_theorem_runs(status=status, limit=limit)}

    @app.post("/api/theorems/run", dependencies=[Depends(require_auth)])
    def api_run_theorems(req: TheoremRunRequest) -> dict[str, Any]:
        store = get_store()
        return run_theorem_session(
            store,
            count=req.count,
            max_cycles=req.max_cycles,
            auto_finetune=req.auto_finetune,
            epochs=req.epochs,
            checkpoints_dir=str(checkpoints_dir),
            export_jsonl=req.export_jsonl,
        )

    @app.post("/api/theorems/export", dependencies=[Depends(require_auth)])
    def api_export_theorems() -> dict[str, Any]:
        store = get_store()
        return store.export_theorem_jsonl()

    @app.get("/api/rung3/status")
    def api_rung3_status() -> dict[str, Any]:
        store = get_store()
        stats = store.get_stats()
        return {
            "lean4": get_lean_status(),
            "lean4_verified": stats.get("lean4_verified", 0),
            "rung3_proved": stats.get("rung3_proved", 0),
            "rung3_refuted": stats.get("rung3_refuted", 0),
        }

    @app.get("/api/narrate/problem/{problem_id}")
    def api_narrate_problem(problem_id: int) -> dict[str, Any]:
        store = get_store()
        rec = store.get_problem_record(problem_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Problem not found")
        return narrate_problem_record(rec)

    @app.get("/api/narrate/theorem/{theorem_id}")
    def api_narrate_theorem(theorem_id: int) -> dict[str, Any]:
        store = get_store()
        rec = store.get_theorem_run(theorem_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Theorem run not found")
        return narrate_theorem_record(rec)

    @app.post("/api/rung3/run", dependencies=[Depends(require_auth)])
    def api_run_rung3(req: Rung3RunRequest) -> dict[str, Any]:
        store = get_store()
        return run_rung3_session(
            store,
            count=req.count,
            auto_finetune=req.auto_finetune,
            epochs=req.epochs,
            checkpoints_dir=str(checkpoints_dir),
            export_jsonl=req.export_jsonl,
        )

    @app.post("/api/swarm/sync", dependencies=[Depends(require_auth)])
    def api_swarm_sync(req: SwarmSyncRequest) -> dict[str, Any]:
        store = get_store()
        return ingest_winning_traces_for_sleep(
            store,
            day_key=req.day_key,
            mode=req.mode,
        )

    @app.post("/api/swarm/download", dependencies=[Depends(require_auth)])
    def api_swarm_download(req: SwarmDownloadRequest) -> dict[str, Any]:
        store = get_store()
        try:
            return download_swarm_equation(store, req.challenge_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/swarm/download-all", dependencies=[Depends(require_auth)])
    def api_swarm_download_all() -> dict[str, Any]:
        store = get_store()
        return download_all_swarm_equations(store)

    @app.post("/api/finetune", dependencies=[Depends(require_auth)])
    def api_finetune(req: FineTuneRequest) -> dict[str, Any]:
        store = get_store()
        srep = run_sleep_cycle(
            store,
            checkpoint_dir=checkpoints_dir,
            epochs=req.epochs,
            lr=req.lr,
            neural_blend=req.neural_blend,
            require_gatekeeper=req.require_gatekeeper,
            min_samples=req.min_samples,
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
        }

    @app.post("/api/league/submit", dependencies=[Depends(require_auth)])
    def api_league_submit(req: LeagueSubmitRequest) -> dict[str, Any]:
        store = get_store()
        pkt = SubmissionPacket(
            bot_id=req.bot_id,
            display_name=req.display_name,
            specialty=req.specialty,
            day_key=req.day_key or current_day_key(),
            equations=tuple(req.equations),
            verdict=req.verdict,
            solutions=req.solutions,
            cycles_used=req.cycles_used,
            trace_steps=req.trace_steps,
            challenge_id=req.challenge_id,
            title=req.title,
        )
        res = submit_to_league(store, pkt)
        ruling = judge_challenge_debate(store, res["challenge_id"])
        return {"submission": res, "ruling": ruling}

    @app.post("/api/league/run", dependencies=[Depends(require_auth)])
    def api_league_run(req: LeagueRunRequest) -> dict[str, Any]:
        store = get_store()
        dkey = req.day_key or current_day_key()
        ensure_daily_challenges(store, day_key=dkey, count=req.challenge_count)
        rulings = run_daily_league_round(
            store,
            day_key=dkey,
            challenge_count=req.challenge_count,
            max_cycles=req.max_cycles,
        )
        return {"day_key": dkey, "rulings": rulings}

    @app.post("/api/league/learn-and-sleep", dependencies=[Depends(require_auth)])
    def api_learn_and_sleep(req: FineTuneRequest) -> dict[str, Any]:
        store = get_store()
        ingested = ingest_winning_traces_for_sleep(store, mode="full")
        srep = run_sleep_cycle(
            store,
            checkpoint_dir=checkpoints_dir,
            epochs=req.epochs,
            lr=req.lr,
            neural_blend=req.neural_blend,
            require_gatekeeper=req.require_gatekeeper,
            min_samples=req.min_samples,
        )
        return {
            "ingested": ingested,
            "sleep": {
                "trained": srep.trained,
                "reason": srep.reason,
                "sample_count": srep.sample_count,
                "final_loss": srep.final_loss,
                "promoted": srep.promoted,
                "checkpoint_path": srep.checkpoint_path,
            },
        }

    # --- Multiplayer PvP Arena & Downloadable Challenger Starter Kit ---

    @app.post("/api/pvp/register")
    def api_pvp_register(req: PvpRegisterRequest) -> dict[str, Any]:
        store = get_store()
        try:
            return register_pvp_bot(
                store,
                bot_id=req.bot_id,
                display_name=req.display_name,
                specialty=req.specialty,
                author=req.author,
                architecture=req.architecture,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/pvp/challenges")
    def api_pvp_challenges(
        division: str = Query(default="ALL"),
        day_key: str | None = None,
        limit: int = Query(default=24, ge=1, le=100),
    ) -> dict[str, Any]:
        store = get_store()
        dkey = day_key or current_day_key()
        ensure_pvp_daily_challenges(store, day_key=dkey)
        raw = store.list_pvp_challenges(division=division, day_key=dkey, limit=limit)
        out = []
        for ch in raw:
            cid = int(ch["id"])
            out.append(
                {
                    **public_pvp_challenge(ch),
                    "submissions": store.list_pvp_submissions(cid),
                    "match": store.get_pvp_match(cid),
                }
            )
        return {"day_key": dkey, "challenges": out}

    @app.post("/api/pvp/submit")
    def api_pvp_submit(
        req: PvpSubmitRequest,
        x_bot_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        store = get_store()
        token = x_bot_key
        if not token and authorization and authorization.lower().startswith("bearer "):
            token = authorization[7:].strip()
        bot = authenticate_pvp_bot(store, token)
        if bot is None:
            raise HTTPException(status_code=401, detail="Invalid or missing per-bot X-Bot-Key token.")
        try:
            return submit_pvp_solution(
                store,
                challenge_id=req.challenge_id,
                bot_id=bot["bot_id"],
                verdict=req.verdict,
                solutions=req.solutions,
                final_answer=req.final_answer,
                lean4_code=req.lean4_code,
                notes=req.notes,
                elapsed_ms=req.elapsed_ms,
                run_lean4=True,
                trace_steps=req.trace_steps,
                moves=req.moves,
                cycles_used=req.cycles_used,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/pvp/leaderboard")
    def api_pvp_leaderboard(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        store = get_store()
        return {
            "bots": store.list_pvp_leaderboard(limit=limit),
            "learning_stats": store.get_app_setting("pvp_learning_stats", {}) or {},
        }

    @app.post("/api/pvp/learn", dependencies=[Depends(require_auth)])
    def api_pvp_learn(bot_id: str = Query(default=SER5_PVP_BOT_ID)) -> dict[str, Any]:
        store = get_store()
        return learn_from_pvp_competitions(store, my_bot_id=bot_id)

    @app.post("/api/pvp/run-ser5", dependencies=[Depends(require_auth)])
    def api_pvp_run_ser5(run_lean4: bool = Query(default=True)) -> dict[str, Any]:
        store = get_store()
        return run_ser5_pvp_round(store, checkpoints_dir=str(checkpoints_dir), run_lean4=run_lean4)

    @app.post("/api/pvp/set-stage", dependencies=[Depends(require_auth)])
    def api_pvp_set_stage(
        force_new_round: bool = Query(default=True),
        run_lean4: bool = Query(default=True),
    ) -> dict[str, Any]:
        store = get_store()
        return set_pvp_stage_round(
            store,
            checkpoints_dir=str(checkpoints_dir),
            run_lean4=run_lean4,
            force_new_round=force_new_round,
        )

    @app.get("/api/pvp/starter-kit.zip")
    def api_pvp_starter_kit_zip(request: Request) -> Response:
        srv_url = str(request.base_url).rstrip("/")
        payload = build_challenger_starter_zip(server_url=srv_url)
        return Response(
            content=payload,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="math-whiz-challenger-kit.zip"'},
        )

    # --- Two-Way LAN & Tailscale Peer Knowledge & Neural Checkpoint Sync ---

    @app.get("/api/peer/manifest", dependencies=[Depends(require_auth)])
    def api_peer_manifest() -> dict[str, Any]:
        store = get_store()
        ident = get_node_identity(store)
        manifest = store.build_peer_manifest()
        return {
            **manifest,
            "node_id": ident["node_id"],
            "hostname": ident["hostname"],
            "http_port": http_port,
        }

    @app.get("/api/peer/export", dependencies=[Depends(require_auth)])
    def api_peer_export(
        table: str = Query(...),
        since_ts: float = Query(default=0.0),
        since_id: int = Query(default=0, ge=0),
        limit: int = Query(default=200, ge=1, le=2000),
        for_node_id: str = Query(default=""),
        tail_only: int = Query(default=0),
    ) -> dict[str, Any]:
        store = get_store()
        try:
            return store.export_peer_batch(
                table,
                since_ts=since_ts,
                since_id=since_id,
                limit=limit,
                for_node_id=for_node_id,
                tail_only=bool(tail_only),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/peer/ingest", dependencies=[Depends(require_auth)])
    def api_peer_ingest(req: PeerIngestRequest) -> dict[str, Any]:
        store = get_store()
        try:
            res = store.merge_peer_batch(
                req.table,
                req.items,
                peer_node_id=req.source_node_id or req.source_hostname,
            )
            return {"ok": True, **res}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/peer/brain", dependencies=[Depends(require_auth)])
    def api_peer_brain_get() -> Response:
        store = get_store()
        payload = read_active_brain_payload(store, checkpoints_dir)
        if payload is None:
            raise HTTPException(status_code=404, detail="No active brain checkpoint on this node")
        return Response(
            content=payload["bytes"],
            media_type="application/octet-stream",
            headers={
                "X-Brain-Sha256": str(payload["sha256"]),
                "X-Brain-Meta": json.dumps(payload["meta"], ensure_ascii=False),
            },
        )

    @app.post("/api/peer/brain", dependencies=[Depends(require_auth)])
    async def api_peer_brain_push(request: Request) -> dict[str, Any]:
        store = get_store()
        raw_bytes = await request.body()
        sha_hdr = str(request.headers.get("x-brain-sha256") or "")
        meta_raw = str(request.headers.get("x-brain-meta") or "{}")
        peer_label = str(request.headers.get("x-peer-hostname") or "peer")
        try:
            meta_obj = json.loads(meta_raw) if meta_raw else {}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid X-Brain-Meta JSON: {exc}") from exc
        if checkpoint_rank(meta_obj) <= checkpoint_rank(store.get_active_checkpoint()):
            return {"ok": True, "adopted": False, "reason": "local_checkpoint_equal_or_better"}
        try:
            install_res = validate_and_install_peer_brain(
                store,
                checkpoints_dir,
                raw_bytes,
                meta_obj,
                expected_sha256=sha_hdr,
                peer_label=peer_label,
            )
            return {"ok": True, "adopted": True, **install_res}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/peer/status")
    def api_peer_status(scan: bool = Query(default=False)) -> dict[str, Any]:
        store = get_store()
        ident = get_node_identity(store)
        cfg = get_public_peer_config(store)
        discovered = engine._peer_discovery.list_recent() if engine._peer_discovery is not None else []
        if scan and cfg["discovery"]:
            discovered = discover_lan_peers(
                self_node_id=str(ident["node_id"]),
                self_hostname=str(ident["hostname"]),
                self_port=http_port,
            )
        if scan and cfg.get("tailscale"):
            seen_urls = {str(d.get("url") or "") for d in discovered}
            for td in discover_tailscale_peers(http_port=http_port):
                if td["url"] not in seen_urls:
                    discovered.append(td)
        ts_info = (
            detect_tailscale_info(http_port=http_port)
            if "PYTEST_CURRENT_TEST" not in os.environ
            else {"installed": False, "online": False, "ip": "", "dns_name": "", "url": "", "nas_unc": "", "peers": []}
        )
        return {
            "node_id": ident["node_id"],
            "hostname": ident["hostname"],
            "http_port": http_port,
            "lan_urls": [f"http://{ip}:{http_port}" for ip in detect_local_ipv4s()],
            "tailscale": ts_info,
            "config": cfg,
            "sync_status": store.get_app_setting("peer_sync_status", {}),
            "makeup": get_makeup_reflection_status(
                store,
                checkpoints_dir=checkpoints_dir,
                project_root=resolved_project_root,
            ),
            "discovered_peers": discovered,
            "active_checkpoint": store.get_active_checkpoint(),
        }

    @app.get("/api/peer/makeup", dependencies=[Depends(require_auth)])
    def api_peer_makeup_manifest() -> dict[str, Any]:
        store = get_store()
        ident = get_node_identity(store)
        man = build_makeup_manifest(
            resolved_project_root,
            store=store,
            checkpoints_dir=checkpoints_dir,
        )
        return {
            "node_id": ident["node_id"],
            "hostname": ident["hostname"],
            "http_port": http_port,
            **man,
        }

    @app.get("/api/peer/makeup/file", dependencies=[Depends(require_auth)])
    def api_peer_makeup_file(path: str = Query(..., min_length=1)) -> dict[str, Any]:
        try:
            return read_makeup_file(path, project_root=resolved_project_root)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/peer/makeup", dependencies=[Depends(require_auth)])
    def api_peer_makeup_push(req: PeerMakeupFileRequest) -> dict[str, Any]:
        store = get_store()
        try:
            raw_bytes = base64.b64decode(req.content_b64.encode("ascii"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 payload: {exc}") from exc
        try:
            res = receive_makeup_file(
                rel_path=req.path,
                raw_bytes=raw_bytes,
                expected_sha256=req.sha256,
                incoming_mtime=req.mtime,
                force=bool(req.force),
                project_root=resolved_project_root,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if res.get("applied"):
            man = build_makeup_manifest(resolved_project_root, store=store, checkpoints_dir=checkpoints_dir)
            prev = store.get_app_setting("peer_makeup_status", {})
            st_map = dict(prev) if isinstance(prev, dict) else {}
            prev_files = list(st_map.get("updated_files") or [])
            if res["path"] not in prev_files:
                prev_files.append(res["path"])
            st_map.update({
                "local_fingerprint": man["makeup_fingerprint"],
                "local_pipeline_fingerprint": man["pipeline_fingerprint"],
                "local_file_count": int(man["file_count"] or 0),
                "last_sync_at": round(time.time(), 2),
                "pending_restart": True,
                "updated_files": prev_files[-30:],
            })
            store.set_app_setting("peer_makeup_status", st_map)
            if not req.defer_reload:
                engine.request_reload_if_enabled(store, reason=f"received {res['path']} from {req.source_hostname or 'peer'}")
        return {"ok": True, **res}

    @app.post("/api/peer/makeup/commit", dependencies=[Depends(require_auth)])
    def api_peer_makeup_commit(req: PeerMakeupCommitRequest | None = None) -> dict[str, Any]:
        store = get_store()
        st_map = store.get_app_setting("peer_makeup_status", {})
        pending = isinstance(st_map, dict) and bool(st_map.get("pending_restart"))
        body = req or PeerMakeupCommitRequest()
        triggered = False
        if pending:
            triggered = engine.request_reload_if_enabled(
                store,
                reason=f"batch commit ({len(body.pushed_files)} file(s)) from {body.source_hostname or 'peer'}",
            )
        return {"ok": True, "pending_restart": pending, "reload_triggered": triggered}

    @app.post("/api/peer/makeup/sync", dependencies=[Depends(require_auth)])
    def api_peer_makeup_sync(req: PeerSyncTriggerRequest | None = None) -> dict[str, Any]:
        store = get_store()
        cfg = get_peer_config(store)
        ident = get_node_identity(store)
        body = req or PeerSyncTriggerRequest()
        target = body.peer_url.strip()
        if target:
            try:
                res = sync_makeup_with_peer(
                    store,
                    HttpPeerTransport(target, token=str(cfg["token"])),
                    peer_url=target,
                    local_node_id=str(ident["node_id"]),
                    local_hostname=str(ident["hostname"]),
                    checkpoints_dir=checkpoints_dir,
                    project_root=resolved_project_root,
                )
            except Exception as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            if res.get("restart_needed"):
                engine.request_reload_if_enabled(store, reason="manual makeup reflection")
            return res
        discovered = engine._peer_discovery.list_recent() if engine._peer_discovery is not None else None
        res_all = sync_makeup_all_peers(
            store,
            checkpoints_dir,
            discovered_peers=discovered,
            include_discovery=bool(body.discover),
            self_port=http_port,
            project_root=resolved_project_root,
        )
        if res_all.get("restart_needed"):
            engine.request_reload_if_enabled(store, reason="manual makeup reflection")
        return res_all

    @app.post("/api/peer/config", dependencies=[Depends(require_auth)])
    def api_peer_config(req: PeerConfigRequest) -> dict[str, Any]:
        store = get_store()
        patch = {k: v for k, v in req.model_dump().items() if v is not None}
        saved = save_peer_config(store, patch)
        engine._wake_event.set()
        return saved

    @app.get("/api/cluster-prover/status")
    def api_cluster_prover_status() -> dict[str, Any]:
        store = get_store()
        st = get_proof_cluster_status(store)
        pw = int(engine.config.parallel_workers)
        st["parallel_workers"] = pw
        st["max_clusters"] = max(1, pw // 4)
        return st

    @app.post("/api/cluster-prover/toggle", dependencies=[Depends(require_auth)])
    def api_cluster_prover_toggle(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        store = get_store()
        body = payload or {}
        if "enabled" in body:
            enabled = set_cluster_proof_mode(store, bool(body["enabled"]))
        else:
            enabled = set_cluster_proof_mode(store, not is_cluster_proof_mode_enabled(store))
        engine._wake_event.set()
        return {"ok": True, "enabled": enabled}

    @app.post("/api/cluster-prover/run", dependencies=[Depends(require_auth)])
    def api_cluster_prover_run(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        raw_tid = body.get("target_id")
        tid = int(raw_tid) if raw_tid is not None and str(raw_tid).strip() else None
        return engine.trigger_cluster_proof(target_id=tid)

    # --- Multi-PC Fleet Worker Control & Universal Cluster Key ---

    def _fleet_http_json(
        url: str,
        *,
        method: str = "GET",
        payload: dict[str, Any] | None = None,
        tokens: list[str] | None = None,
        timeout_s: float = 4.5,
    ) -> dict[str, Any]:
        cand_tokens = [t for t in (tokens or []) if str(t or "").strip()] or [""]
        last_exc: Exception | None = None
        for tok in cand_tokens:
            headers = {"Accept": "application/json"}
            if tok:
                headers["X-Math-Whiz-Token"] = tok
            data_b: bytes | None = None
            if payload is not None:
                headers["Content-Type"] = "application/json"
                data_b = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=data_b, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as he:
                last_exc = he
                if he.code == 401 and len(cand_tokens) > 1:
                    continue
                raise
            except Exception as exc:
                last_exc = exc
                raise
        if last_exc is not None:
            raise last_exc
        return {}

    def _collect_peer_urls(store: ExperienceStore) -> list[str]:
        cfg = get_peer_config(store)
        urls: list[str] = []
        seen: set[str] = set()
        for u in list(cfg.get("peers") or []):
            nu = str(u).strip().rstrip("/")
            if nu and nu not in seen:
                seen.add(nu)
                urls.append(nu)
        discovered = engine._peer_discovery.list_recent() if engine._peer_discovery is not None else []
        for d in discovered:
            nu = str(d.get("url") or "").strip().rstrip("/")
            if nu and nu not in seen:
                seen.add(nu)
                urls.append(nu)
        return urls

    def _build_fleet_node_payload(
        *,
        node_id: str,
        hostname: str,
        url: str,
        display_url: str,
        is_local: bool,
        status_obj: dict[str, Any],
        eng_st: dict[str, Any],
        cl_st: dict[str, Any],
        rival_prof: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now_t = time.time()
        cf = eng_st.get("curriculum_focus") if isinstance(eng_st.get("curriculum_focus"), dict) else {}
        s8q = cf.get("stage8_queue") if isinstance(cf.get("stage8_queue"), dict) else {}
        ck = status_obj.get("active_checkpoint") if isinstance(status_obj.get("active_checkpoint"), dict) else {}
        llm = status_obj.get("llm_stack") if isinstance(status_obj.get("llm_stack"), dict) else {}
        aw_out: list[dict[str, Any]] = []
        for w in list(eng_st.get("active_workers") or [])[:8]:
            st_at = float(w.get("started_at") or now_t)
            aw_out.append(
                {
                    "label": str(w.get("label") or "worker")[:84],
                    "kind": str(w.get("kind") or ""),
                    "elapsed_s": max(0, int(round(now_t - st_at))),
                }
            )
        rec_evs = [
            {
                "kind": str(ev.get("kind") or ""),
                "message": str(ev.get("message") or "")[:120],
                "ts": ev.get("ts"),
            }
            for ev in list(eng_st.get("recent_events") or [])[:5]
        ]
        return {
            "node_id": node_id,
            "hostname": hostname,
            "url": url,
            "display_url": display_url,
            "is_local": is_local,
            "online": True,
            "auto_pilot": bool(eng_st.get("auto_pilot")),
            "parallel_workers": int(eng_st.get("parallel_workers") or 2),
            "finetune_threads": int(eng_st.get("finetune_threads") or 4),
            "active_worker_count": len(aw_out),
            "cluster_enabled": bool(cl_st.get("enabled", False)),
            "cluster_active": bool(cl_st.get("active", False)),
            "cluster_target": cl_st.get("active_target"),
            "cluster_proved": int(cl_st.get("cluster_proved") or 0),
            "critic_passed_total": int(cl_st.get("critic_passed_total") or 0),
            "critic_rejected_total": int(cl_st.get("critic_rejected_total") or 0),
            "stats": {
                "completed_equations": int(status_obj.get("completed_equations") or 0),
                "lean4_verified": int(status_obj.get("lean4_verified") or 0),
                "lean4_last_24h": int(status_obj.get("lean4_last_24h") or 0),
                "theorems_proved": int(status_obj.get("theorems_proved") or 0),
                "solved_patterns": int(status_obj.get("solved_patterns") or 0),
                "traps_caught": int(status_obj.get("traps_caught") or 0),
                "stage_level": int(eng_st.get("stage_level") or 0),
                "checkpoint_id": ck.get("id"),
                "checkpoint_score": float(ck.get("arena_score") or 0.0),
                "primary_model": str(llm.get("primary_model") or llm.get("prover_model") or llm.get("local_model") or ""),
                "session_completed": int(eng_st.get("session_completed") or 0),
                "uptime_sec": float(eng_st.get("uptime_sec") or 0.0),
                "stage8_proved": int(s8q.get("proved") or 0),
                "stage8_queued": int(s8q.get("queued") or 0),
                "stage8_deferred": int(s8q.get("deferred") or 0),
                "real_benchmark_proved": int(s8q.get("real_benchmark_proved") or 0),
                "real_benchmark_queued": int(s8q.get("real_benchmark_queued") or 0),
                "minif2f_proved": int(s8q.get("minif2f_proved") or 0),
                "curated_pack_proved": int(s8q.get("curated_pack_proved") or 0),
            },
            "activity": {
                "focus_mode": str(cf.get("mode") or ""),
                "focus_reason": str(cf.get("reason") or "")[:120],
                "active_workers": aw_out,
                "recent_events": rec_evs,
                "cluster_round": int(cl_st.get("round") or 1),
                "cluster_lifeline": bool(cl_st.get("lifeline_used", False)),
                "cluster_workers": dict(cl_st.get("workers") or {}),
                "active_clusters": list(cl_st.get("active_clusters") or []),
            },
            "rival_profile": dict(rival_prof or {}),
        }

    @app.get("/api/rival/profile")
    def api_rival_profile_get() -> dict[str, Any]:
        return get_rival_profile(get_store())

    @app.post("/api/rival/profile", dependencies=[Depends(require_auth)])
    def api_rival_profile_set(payload: dict[str, Any]) -> dict[str, Any]:
        store = get_store()
        try:
            prof = set_rival_profile(
                store,
                style=payload.get("style"),
                independent_brain=payload.get("independent_brain"),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        engine._wake_event.set()
        return {"ok": True, **prof}

    @app.get("/api/fleet/workers")
    def api_fleet_workers() -> dict[str, Any]:
        store = get_store()
        ident = get_node_identity(store)
        eng_st = engine.get_status()
        cl_st = get_proof_cluster_status(store)
        local_rival = get_rival_profile(store)
        local_stats = _cached_stats(store)
        local_stats["llm_stack"] = _resolve_llm_stack_status()
        if not (eng_st.get("curriculum_focus") or {}).get("stage8_queue"):
            s8_q = store.get_stage8_queue_stats()
            cf_copy = dict(eng_st.get("curriculum_focus") or {})
            cf_copy["stage8_queue"] = s8_q
            eng_st = {**eng_st, "curriculum_focus": cf_copy}
        lan_ips = detect_local_ipv4s()
        local_node = _build_fleet_node_payload(
            node_id=str(ident["node_id"]),
            hostname=str(ident["hostname"]),
            url="local",
            display_url=f"http://{lan_ips[0]}:{http_port}" if lan_ips else f"http://127.0.0.1:{http_port}",
            is_local=True,
            status_obj=local_stats,
            eng_st=eng_st,
            cl_st=cl_st,
            rival_prof=local_rival,
        )

        peer_urls = _collect_peer_urls(store)
        ukey = _get_universal_key(store)
        cfg = get_peer_config(store)
        toks = [t for t in (ukey, cfg.get("token"), resolved_token) if t]

        def _probe_peer(purl: str) -> dict[str, Any]:
            try:
                p_status = _fleet_http_json(f"{purl}/api/status", tokens=toks, timeout_s=4.5)
                p_eng = p_status.get("engine") if isinstance(p_status.get("engine"), dict) else {}
                if not p_eng:
                    p_eng = _fleet_http_json(f"{purl}/api/engine/status", tokens=toks, timeout_s=3.5)
                try:
                    p_cl = _fleet_http_json(f"{purl}/api/cluster-prover/status", tokens=toks, timeout_s=3.0)
                except Exception:
                    p_cl = {}
                try:
                    p_peer = _fleet_http_json(f"{purl}/api/peer/status", tokens=toks, timeout_s=3.0)
                except Exception:
                    p_peer = {}
                try:
                    p_rival = _fleet_http_json(f"{purl}/api/rival/profile", tokens=toks, timeout_s=2.5)
                except Exception:
                    p_rival = {"style": "analytic_architect", "label": "Analytic Architect", "icon": "🧭", "independent_brain": not bool((p_peer.get("config") or {}).get("sync_brain", True))}
                return _build_fleet_node_payload(
                    node_id=str(p_peer.get("node_id") or purl),
                    hostname=str(p_peer.get("hostname") or purl),
                    url=purl,
                    display_url=purl,
                    is_local=False,
                    status_obj=p_status,
                    eng_st=p_eng,
                    cl_st=p_cl,
                    rival_prof=p_rival,
                )
            except Exception as exc:
                return {
                    "node_id": purl,
                    "hostname": purl.replace("http://", "").replace("https://", ""),
                    "url": purl,
                    "display_url": purl,
                    "is_local": False,
                    "online": False,
                    "error": str(exc)[:100],
                }

        peer_nodes: list[dict[str, Any]] = []
        if peer_urls:
            with ThreadPoolExecutor(max_workers=min(4, len(peer_urls))) as pool:
                peer_nodes = list(pool.map(_probe_peer, peer_urls))

        hint = (ukey[:4] + "…" + ukey[-4:]) if len(ukey) >= 8 else ("set" if ukey else "")
        return {
            "universal_key_active": bool(ukey),
            "universal_key_hint": hint,
            "nodes": [local_node, *peer_nodes],
        }

    @app.post("/api/fleet/workers/control", dependencies=[Depends(require_auth)])
    def api_fleet_workers_control(
        payload: dict[str, Any],
        x_math_whiz_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        store = get_store()
        target_url = str(payload.get("target_url") or "local").strip().rstrip("/")
        eng_patch: dict[str, Any] = {}
        if "auto_pilot" in payload and payload["auto_pilot"] is not None:
            eng_patch["auto_pilot"] = bool(payload["auto_pilot"])
        if "parallel_workers" in payload and payload["parallel_workers"] is not None:
            eng_patch["parallel_workers"] = max(1, min(8, int(payload["parallel_workers"])))
        if "finetune_threads" in payload and payload["finetune_threads"] is not None:
            eng_patch["finetune_threads"] = max(1, min(12, int(payload["finetune_threads"])))

        def _apply_local() -> dict[str, Any]:
            res: dict[str, Any] = {"target": "local", "ok": True}
            if eng_patch:
                res["engine"] = engine.update_config(**eng_patch)
            if "cluster_enabled" in payload and payload["cluster_enabled"] is not None:
                res["cluster_enabled"] = set_cluster_proof_mode(store, bool(payload["cluster_enabled"]))
                engine._wake_event.set()
            if "rival_style" in payload or "independent_brain" in payload:
                res["rival_profile"] = set_rival_profile(
                    store,
                    style=payload.get("rival_style"),
                    independent_brain=payload.get("independent_brain"),
                )
                engine._wake_event.set()
            if payload.get("run_cluster_now"):
                res["cluster_run"] = engine.trigger_cluster_proof()
            return res

        if target_url in ("", "local"):
            return _apply_local()

        ukey = _get_universal_key(store)
        cfg = get_peer_config(store)
        toks = [t for t in (x_math_whiz_token, ukey, cfg.get("token"), resolved_token) if t]

        def _apply_remote(purl: str) -> dict[str, Any]:
            out_r: dict[str, Any] = {"target": purl, "ok": True}
            try:
                if eng_patch:
                    out_r["engine"] = _fleet_http_json(
                        f"{purl}/api/engine/config", method="POST", payload=eng_patch, tokens=toks, timeout_s=6.0
                    )
                if "cluster_enabled" in payload and payload["cluster_enabled"] is not None:
                    out_r["cluster"] = _fleet_http_json(
                        f"{purl}/api/cluster-prover/toggle",
                        method="POST",
                        payload={"enabled": bool(payload["cluster_enabled"])},
                        tokens=toks,
                        timeout_s=6.0,
                    )
                if "rival_style" in payload or "independent_brain" in payload:
                    rp_body: dict[str, Any] = {}
                    if payload.get("rival_style") is not None:
                        rp_body["style"] = payload.get("rival_style")
                    if payload.get("independent_brain") is not None:
                        rp_body["independent_brain"] = bool(payload.get("independent_brain"))
                    try:
                        out_r["rival_profile"] = _fleet_http_json(
                            f"{purl}/api/rival/profile",
                            method="POST",
                            payload=rp_body,
                            tokens=toks,
                            timeout_s=6.0,
                        )
                    except urllib.error.HTTPError as he:
                        # Fallback if remote PC hasn't pulled rival_profile yet: still update sync_brain!
                        if he.code == 404 and "independent_brain" in rp_body:
                            out_r["peer_config"] = _fleet_http_json(
                                f"{purl}/api/peer/config",
                                method="POST",
                                payload={"sync_brain": not bool(rp_body["independent_brain"])},
                                tokens=toks,
                                timeout_s=6.0,
                            )
                        else:
                            raise
                if payload.get("run_cluster_now"):
                    out_r["cluster_run"] = _fleet_http_json(
                        f"{purl}/api/cluster-prover/run", method="POST", payload={}, tokens=toks, timeout_s=6.0
                    )
            except Exception as exc:
                out_r["ok"] = False
                out_r["error"] = str(exc)[:140]
            return out_r

        if target_url == "all":
            results = [_apply_local()]
            for purl in _collect_peer_urls(store):
                results.append(_apply_remote(purl))
            return {"ok": all(r.get("ok") for r in results), "results": results}

        res_rem = _apply_remote(target_url)
        if not res_rem.get("ok"):
            raise HTTPException(status_code=502, detail=f"Peer control failed for {target_url}: {res_rem.get('error')}")
        return res_rem

    @app.post("/api/fleet/universal-key", dependencies=[Depends(require_auth)])
    def api_fleet_universal_key(
        payload: dict[str, Any],
        x_math_whiz_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        store = get_store()
        new_key = str(payload.get("key") or "").strip()
        if len(new_key) < 8:
            raise HTTPException(status_code=400, detail="Universal key must be at least 8 characters.")
        old_cfg = get_peer_config(store)
        old_tokens = [t for t in (x_math_whiz_token, _get_universal_key(store), old_cfg.get("token"), resolved_token, new_key) if t]

        store.set_app_setting("universal_cluster_key", new_key)
        save_peer_config(store, {"token": new_key})

        synced_peers: list[str] = []
        failed_peers: list[dict[str, str]] = []
        if bool(payload.get("sync_peers", True)):
            for purl in _collect_peer_urls(store):
                try:
                    _fleet_http_json(
                        f"{purl}/api/fleet/universal-key",
                        method="POST",
                        payload={"key": new_key, "sync_peers": False},
                        tokens=old_tokens,
                        timeout_s=5.0,
                    )
                    synced_peers.append(purl)
                except Exception as exc:
                    failed_peers.append({"url": purl, "error": str(exc)[:100]})

        return {
            "ok": True,
            "key_hint": f"{new_key[:4]}…{new_key[-4:]}",
            "synced_peers": synced_peers,
            "failed_peers": failed_peers,
        }

    @app.post("/api/peer/sync", dependencies=[Depends(require_auth)])
    def api_peer_sync(req: PeerSyncTriggerRequest | None = None) -> dict[str, Any]:
        store = get_store()
        cfg = get_peer_config(store)
        body = req or PeerSyncTriggerRequest()
        target = body.peer_url.strip()
        if target:
            try:
                res = sync_with_peer(
                    store,
                    checkpoints_dir,
                    target,
                    token=str(cfg["token"]),
                    sync_brain=bool(cfg["sync_brain"]),
                    project_root=resolved_project_root,
                )
            except Exception as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            if bool((res.get("makeup") or {}).get("restart_needed")):
                engine.request_reload_if_enabled(store, reason="peer sync updated MathBot makeup")
            return res
        discovered = engine._peer_discovery.list_recent() if engine._peer_discovery is not None else None
        res_all = sync_all_configured_peers(
            store,
            checkpoints_dir,
            discovered_peers=discovered,
            include_discovery=bool(body.discover),
            self_port=http_port,
            project_root=resolved_project_root,
        )
        if bool(res_all.get("restart_needed")):
            engine.request_reload_if_enabled(store, reason="peer sync updated MathBot makeup")
        return res_all

    return app
