"""CLI and continuous autonomous daemon for Math Whiz."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from math_whiz.bounty_feed import auto_fill_bounty_repos, fetch_live_bounty_catalog
from math_whiz.bounty_repos import clone_bounty_repo, list_watched_bounty_repos
from math_whiz.competition_loader import build_verified_competition_mix, load_competition_mix
from math_whiz.evolution import compute_evolution_ladder
from math_whiz.geometry_lab import run_geometry_battery_session
from math_whiz.defi_auditor import audit_solidity_repo, audit_solidity_source
from math_whiz.defi_verifier import get_defi_toolchain_status
from math_whiz.defi_lab import run_defi_battery_session
from math_whiz.pre_audit import run_client_pre_audit
from math_whiz.grad_math import run_grad_qualifying_exam
from math_whiz.grad_mathlib import run_grad_session, run_stage4_qualifying_exam
from math_whiz.olympiad_battery import run_olympiad_battery_session
from math_whiz.stage7_frontier import (
    run_frontier_session,
    run_stage7_qualifying_exam,
    submit_stage8_open_conjecture,
)
from math_whiz.stage8_curriculum import (
    get_stage8_curriculum_status,
    import_lean_targets_from_text,
    load_advanced_geometry_pack,
    load_defi_invariants_pack,
    load_geometry_pack,
    load_stage9_research_packs,
    run_stage8_queue_batch,
    run_stage8_readiness_exam,
)
from math_whiz.stage8_researcher import generate_stage8_practice_batch
from math_whiz.pvp_arena import run_ser5_pvp_round
from math_whiz.pvp_starter import export_challenger_starter_kit
from math_whiz.translator import (
    _build_lean4_from_plan,
    translate_and_solve,
    translate_english_to_formal,
)
from math_whiz.lean_prover import prove_lean_theorem
from math_whiz.benchmark import run_competition_benchmark
from math_whiz.discovery_audit import audit_conjecture_novelty, run_discovery_benchmark_audit
from math_whiz.distill import build_distillation_bundle, evaluate_ollama_distill_smoke
from math_whiz.engine import load_saved_engine_config
from math_whiz.llm_export import export_llm_finetune_bundle
from math_whiz.hunter import EquationHunter, run_brainstorm_session
from math_whiz.investigator import ScientificInvestigator
from math_whiz.league import (
    ingest_winning_traces_for_sleep,
    run_daily_league_round,
)
from math_whiz.memory import ExperienceStore
from math_whiz.lean_kernel import get_lean_status, verify_lean_proof
from math_whiz.notifier import (
    get_public_alert_config,
    notify_if_defi_report_money_worthy,
    save_alert_config,
    scan_watched_bounty_repos,
    send_test_money_alert,
)
from math_whiz.physics import run_physics_session
from math_whiz.rung3 import run_rung3_session
from math_whiz.sandbox import shutdown_sandbox_worker
from math_whiz.state import InvestigationReport
from math_whiz.theorems import TheoremChallenge, TheoremInvestigator, run_theorem_session
from math_whiz.trainer import evaluate_brain_on_arena, load_active_brain, run_sleep_cycle
from math_whiz.web import create_app


def _print_report(report: InvestigationReport) -> None:
    print(f"\n=== Investigation: {' ; '.join(report.equations)} ===")
    for s in report.steps:
        hyp = s.hypothesis
        move_str = hyp.chosen.move.move_type if hyp.chosen else "ABSTAIN"
        print(
            f"  [Cycle {s.cycle}] {s.stage_summary} | {s.probe_note} | "
            f"compared={s.compared_candidates} | pick={move_str} | "
            f"C: {s.complexity_before}->{s.complexity_after}"
        )
        if hyp.chosen:
            for reason in hyp.chosen.reasons[:3]:
                print(f"      evidence: {reason}")
        elif hyp.abstain_reason:
            print(f"      abstain:  {hyp.abstain_reason}")
        print(f"      outcome:  {s.experiment_note}")

    print("--- Gate 2 Self-Check Receipt ---")
    print(f"  Verdict:      {report.verdict.value}")
    print(f"  Solutions:    {list(report.solutions)}")
    if report.verification.rejected_candidates:
        for rej in report.verification.rejected_candidates:
            print(f"  Caught trap:  {rej.assignment} -> {rej.rejected_reason}")
    print(f"  Completeness: {report.verification.completeness_note}")


def cmd_solve(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    brain = load_active_brain(store, args.checkpoints)
    inv = ScientificInvestigator(store=store, brain=brain)
    report = inv.investigate(
        args.equation,
        max_cycles=args.max_cycles,
        record_memory=not args.no_record,
    )
    _print_report(report)
    return 0


def cmd_translate(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    if args.preview:
        plan = translate_english_to_formal(args.text)
        print(
            f"\n=== English -> Formal Preview ({plan.problem_kind} via {plan.backend}) ===\n"
            f"  Equations:  {list(plan.equations) or plan.lhs_str + ' >= ' + plan.rhs_str}\n"
            f"  Domain:     {plan.domain}\n"
            f"  Target:     {plan.target_quantity or '-'} ({plan.target_aggregator or 'exact'})\n"
            f"  Round-Trip: {plan.round_trip_english}"
        )
        draft = _build_lean4_from_plan(plan)
        if draft:
            print(f"  Lean Draft:\n{draft}")
        return 0

    res = translate_and_solve(
        args.text,
        store=store,
        checkpoints_dir=args.checkpoints,
        run_lean4=not args.no_lean4,
        record_memory=args.record,
    )
    print(
        f"\n=== Competition English -> Formal Solve ===\n"
        f"  Status:      {res.status} | Lean4={res.lean4_verified} | Consistent={res.consistency_ok}\n"
        f"  Final Ans:   {res.final_answer}\n"
        f"  Solutions:   {list(res.solutions)}\n"
        f"  Round-Trip:  {res.round_trip_english}"
    )
    if res.lean4_code:
        print(f"  Lean 4 Proof:\n{res.lean4_code}")
    return 0


def cmd_hunt(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    hunter = EquationHunter(store=store)
    if args.seed_curated or store.get_stats()["total_problems"] == 0:
        hunter.seed_curated_corpus()

    hunted = hunter.hunt(target_count=args.count, prefer_stumpers=True)
    print(f"Hunted {len(hunted)} fresh challenge(s) (stumpers={sum(1 for h in hunted if h.sympy_stumper)}).")

    brain = load_active_brain(store, args.checkpoints)
    inv = ScientificInvestigator(store=store, brain=brain)
    pending = store.fetch_pending_problems(limit=args.investigate_limit)

    for item in pending:
        report = inv.investigate(
            item["equations"],
            max_cycles=args.max_cycles,
            record_memory=True,
            problem_id=item["id"],
        )
        tag = "STUMPER" if item["sympy_stumper"] else "HARD"
        print(
            f"  [#{item['id']} {tag}] {' ; '.join(item['equations'])} -> "
            f"{report.verdict.value} ({len(report.solutions)} sol(s), {report.cycles_used} cycles)"
        )
    return 0


def cmd_sleep(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    report = run_sleep_cycle(
        store,
        checkpoint_dir=args.checkpoints,
        epochs=args.epochs,
        min_samples=args.min_samples,
    )
    print("\n=== Sleep Self-Tuning Report ===")
    print(f"  Trained:   {report.trained}")
    print(f"  Samples:   {report.sample_count} (pos={report.positive_count}, neg={report.negative_count})")
    if report.final_loss is not None:
        print(f"  Loss:      {report.final_loss:.4f}")
    if report.old_eval and report.new_eval:
        print(
            f"  Old Brain: {report.old_eval.solved_verified}/{report.old_eval.total_problems} verified, "
            f"traps={report.old_eval.rejected_traps_caught}, score={report.old_eval.score:.3f}"
        )
        print(
            f"  New Brain: {report.new_eval.solved_verified}/{report.new_eval.total_problems} verified, "
            f"traps={report.new_eval.rejected_traps_caught}, score={report.new_eval.score:.3f}"
        )
    print(f"  Promoted:  {report.promoted}")
    print(f"  Details:   {report.reason}")
    return 0


def cmd_arena(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    brain = load_active_brain(store, args.checkpoints)
    res = evaluate_brain_on_arena(store, brain)
    print(
        f"Arena Score: {res.score:.3f} | Verified={res.solved_verified}/{res.total_problems} | "
        f"Traps Caught={res.rejected_traps_caught} | Cycles={res.total_cycles}"
    )
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    stats = store.get_stats()
    print("\n=== Math Whiz Status ===")
    print(f"  DB Path:             {Path(args.db).resolve()}")
    print(f"  Total Problems:      {stats['total_problems']} ({stats['problems_by_verdict']})")
    print(f"  SymPy Stumpers:      {stats['sympy_stumpers']} (Verified={stats['stumpers_verified']})")
    print(f"  Solved Patterns:     {stats['solved_patterns']}")
    print(f"  Training Traces:     {stats['training_traces']} (Positive={stats['positive_traces']})")
    print(
        f"  Rung 2/3 Theorems:   Proved={stats.get('theorems_proved', 0)} | "
        f"Refuted={stats.get('theorems_refuted', 0)} | "
        f"Lean4={stats.get('lean4_verified', 0)} | "
        f"FT Pairs={stats.get('theorem_sft_ready', 0)} SFT / {stats.get('theorem_pref_pairs', 0)} DPO"
    )
    lst = get_lean_status()
    print(
        f"  Stage 4 Mathlib:     Mounted={lst.get('mathlib_available', False)} | "
        f"Mathlib Proofs={stats.get('mathlib_proved', 0)} | "
        f"Grad Total={stats.get('grad_proved', 0)}P/{stats.get('grad_refuted', 0)}R"
    )
    print(
        f"  Stage 6–8 Frontier:  Repaired={stats.get('repaired_proved', 0)} | "
        f"Stage7={stats.get('frontier_proved', 0)}P/{stats.get('frontier_refuted', 0)}R "
        f"(Lean4={stats.get('frontier_lean4', 0)}, Domains={stats.get('frontier_domains', 0)}/5) | "
        f"Stage8 Open={stats.get('open_frontier_proved', 0)}"
    )
    print(f"  Lean 4 Kernel:       {lst['version'] if lst['available'] else 'Not installed'}")
    ckpt = stats["active_checkpoint"]
    if ckpt:
        print(
            f"  Active Brain:        {ckpt['path']} | "
            f"Arena={ckpt['solved_count']}/{ckpt['total_eval']} (score={ckpt['arena_score']:.3f})"
        )
    else:
        print("  Active Brain:        Day-1 Evidence Heuristic Scorer (no promoted NN yet)")
    hist = store.list_checkpoint_history(limit=1)
    latest = hist[-1] if hist else None
    m = ((latest or {}).get("metrics") or {}) if latest else ((ckpt or {}).get("metrics") or {})
    if m:
        print(
            f"  Latest Multi-Rung:   #{latest['id'] if latest else ckpt['id']} "
            f"({'PROMOTED' if (latest or ckpt)['promoted'] else 'REJECTED'}) | "
            f"Pure-NN={m.get('r1_pure_nn_solved', '?')}/{m.get('r1_pure_nn_total', 16)} "
            f"(score={m.get('r1_pure_nn_score', 0):.3f}) | "
            f"R2={m.get('r2_proved', 0)}+{m.get('r2_refuted', 0)}/{m.get('r2_total', 0)} | "
            f"R3={m.get('r3_proved', 0)}+{m.get('r3_refuted', 0)}/{m.get('r3_total', 0)} "
            f"(Lean4={m.get('r3_lean4', 0)}, 1st-try={int(100 * float(m.get('r3_lean_first_try_rate', 0)))}%)"
        )
    bl = store.get_between_lesson_summary()
    print(
        f"  Between Lessons:     R1={bl['r1_verified']}V/{bl['r1_traps']}T | "
        f"R2={bl['r2_proved']}P/{bl['r2_refuted']}R | "
        f"R3={bl['r3_proved']}P/{bl['r3_refuted']}R (Lean4={bl['lean4_new']}) | "
        f"Grad={bl.get('grad_proved', 0)}P/{bl.get('grad_refuted', 0)}R (Mathlib={bl.get('mathlib_new', 0)}) | "
        f"Frontier={bl.get('frontier_new', 0)} | "
        f"Traces={bl['traces_pos']}+/{bl['traces_neg']}- (alt={bl['contrast_alt_traces']}, trap={bl['trap_traces']})"
    )
    tiers = store.get_curriculum_tiers()
    refs = store.get_refinement_stats()
    print(
        f"  Mastery Tiers:       R1=T{tiers['r1']['tier']}/5 ({tiers['r1']['last_pass_rate']:.0%}, streak={tiers['r1']['streak']}/2) | "
        f"R2=T{tiers['r2']['tier']}/5 ({tiers['r2']['last_pass_rate']:.0%}, streak={tiers['r2']['streak']}/2) | "
        f"R3=T{tiers['r3']['tier']}/5 ({tiers['r3']['last_pass_rate']:.0%}, streak={tiers['r3']['streak']}/2)"
    )
    print(
        f"  Fail->Refine Drills: Queued={refs['queued']} | Drilling={refs['drilling']} | "
        f"Resolved={refs['resolved']} | Deferred={refs['deferred']}"
    )
    evo = compute_evolution_ladder(store)
    print(
        f"  Evolution Ladder:    {evo['current_stage_label']} ({evo['evolution_percent']}% -> Millennium)"
    )
    print(f"                       {evo['target_stage_label']}")
    return 0


def cmd_daemon(args: argparse.Namespace) -> int:
    stop_flag = {"stop": False}

    def _handle_sig(signum, frame):
        del signum, frame
        stop_flag["stop"] = True

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    store = ExperienceStore(args.db)
    hunter = EquationHunter(store=store)
    hunter.seed_curated_corpus()

    round_num = 0
    print(f"Starting continuous Math Whiz daemon (db={args.db}, sleep every {args.sleep_every} rounds)...")
    while not stop_flag["stop"]:
        round_num += 1
        hunted = hunter.hunt(target_count=args.hunt_batch, prefer_stumpers=True)
        brain = load_active_brain(store, args.checkpoints)
        inv = ScientificInvestigator(store=store, brain=brain)
        pending = store.fetch_pending_problems(limit=args.hunt_batch)

        solved_now = 0
        for item in pending:
            if stop_flag["stop"]:
                break
            rep = inv.investigate(
                item["equations"],
                max_cycles=args.max_cycles,
                record_memory=True,
                problem_id=item["id"],
            )
            if rep.verdict.value == "VERIFIED":
                solved_now += 1

        print(
            f"[Round {round_num}] hunted={len(hunted)} | investigated={len(pending)} | verified={solved_now}"
        )

        if args.with_brainstorm:
            bs = run_brainstorm_session(
                store,
                brain=brain,
                count=max(2, args.hunt_batch // 2),
                max_cycles=args.max_cycles,
                auto_finetune=False,
                checkpoints_dir=args.checkpoints,
            )
            print(
                f"[Round {round_num} BRAINSTORM] invented={bs['invented_count']} | "
                f"verified={bs['verified_count']} | trivial_skipped={bs['rejected_trivial']}"
            )

        if round_num % args.sleep_every == 0:
            if args.with_league:
                run_daily_league_round(store, challenge_count=4, max_cycles=args.max_cycles)
                ingest_winning_traces_for_sleep(store)
            srep = run_sleep_cycle(store, checkpoint_dir=args.checkpoints, epochs=args.epochs)
            print(f"[Round {round_num} SLEEP] {srep.reason}")

        if args.max_rounds > 0 and round_num >= args.max_rounds:
            break
        if not stop_flag["stop"] and args.interval_sec > 0:
            time.sleep(args.interval_sec)

    print("Math Whiz daemon stopped cleanly.")
    return 0


def cmd_league(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    rulings = run_daily_league_round(
        store,
        challenge_count=args.challenges,
        max_cycles=args.max_cycles,
    )
    print("\n=== Daily League Debate Results ===")
    for r in rulings:
        print(f"\nChallenge #{r['challenge_id']}: {r['title']} -> {' ; '.join(r['equations'])}")
        for arg in r["arguments"]:
            print(f"  - {arg}")

    print("\n=== Bot Elo Standings ===")
    for i, b in enumerate(store.list_bots(), start=1):
        print(
            f"  #{i} {b['display_name']} ({b['bot_id']}): "
            f"Elo={b['elo']:.0f} | Wins={b['wins']} | CriticBounties={b['critic_bounties']}"
        )

    if args.learn:
        ing = ingest_winning_traces_for_sleep(store)
        print(
            f"\nIngested {ing['ingested_patterns']} winning pattern(s) & "
            f"{ing['ingested_traces']} trace(s) for Sleep."
        )
        srep = run_sleep_cycle(store, checkpoint_dir=args.checkpoints, epochs=args.epochs)
        print(f"Sleep Gatekeeper: {srep.reason}")
    return 0


def _reload_dotenv_into_environ() -> None:
    """Refresh process env from project `.env` so standalone makeup reloads pick up model/config edits."""
    candidates = [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]
    seen: set[Path] = set()
    for env_path in candidates:
        try:
            resolved = env_path.resolve()
        except Exception:
            resolved = env_path
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        try:
            for raw in resolved.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k:
                    os.environ[k] = v
        except Exception:
            pass
        break


def cmd_web(args: argparse.Namespace) -> int:
    import uvicorn

    _reload_dotenv_into_environ()
    saved = load_saved_engine_config(args.db)
    rookie_mode = str(os.environ.get("MATH_WHIZ_ROOKIE_MODE", "") or "").strip().lower() in ("1", "true", "yes", "on")
    env_threads = str(os.environ.get("MATH_WHIZ_FINETUNE_THREADS", "") or "").strip()
    workers = 1 if rookie_mode else int(saved.get("parallel_workers") or args.workers)
    threads = 1 if rookie_mode else int((env_threads or saved.get("finetune_threads") or 4))
    auto_on = (not args.paused) if args.paused else bool(saved.get("auto_pilot", True))

    app = create_app(
        db_path=args.db,
        checkpoints_dir=args.checkpoints,
        auth_token=args.token,
        start_engine=not args.no_engine,
        default_autopilot=auto_on,
        default_parallel_workers=workers,
        default_finetune_threads=threads,
        http_port=args.port,
    )
    print(
        f"Starting Math Whiz Game Node on http://{args.host}:{args.port} "
        f"(auto_pilot={auto_on}, workers={workers}, threads={threads}) ..."
    )
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="info")
    server = uvicorn.Server(config)

    def _request_reload() -> None:
        server.should_exit = True

    app.state.engine.set_reload_callback(_request_reload)
    server.run()
    if getattr(app.state.engine, "reload_requested", False):
        sys.stdout.flush()
        sys.stderr.flush()
        if os.environ.get("MATH_WHIZ_WATCHDOG_ACTIVE") == "1":
            os._exit(42)
        # Standalone launch (e.g. direct Start_Bots.ps1 without watchdog): spawn detached delayed relaunch.
        argv_tail = list(getattr(sys, "orig_argv", [])[1:] or ["-m", "math_whiz.cli", "web", "--host", args.host, "--port", str(args.port), "--workers", str(args.workers)])
        if argv_tail and argv_tail[0] == "-u":
            pass
        relaunch_code = (
            "import subprocess, sys, time; "
            "time.sleep(1.5); "
            "subprocess.Popen([sys.executable, *sys.argv[1:]], creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'DETACHED_PROCESS',0)|getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0))"
        )
        try:
            cflags = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0)
                | getattr(subprocess, "DETACHED_PROCESS", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            ) if os.name == "nt" else 0
            subprocess.Popen(
                [sys.executable, "-c", relaunch_code, *argv_tail],
                cwd=os.getcwd(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=cflags,
                close_fds=(os.name != "nt"),
            )
        except Exception:
            pass
        os._exit(0)
    return 0


def cmd_peer_sync(args: argparse.Namespace) -> int:
    from math_whiz.peer_sync import (
        detect_tailscale_info,
        discover_lan_peers,
        discover_tailscale_peers,
        get_node_identity,
        get_peer_config,
        save_peer_config,
        sync_all_configured_peers,
    )

    store = ExperienceStore(args.db)
    ident = get_node_identity(store)
    patch: dict[str, Any] = {}
    if args.peer:
        patch["peers"] = list(args.peer)
    if args.token is not None:
        patch["token"] = args.token
    if args.no_brain:
        patch["sync_brain"] = False
    if patch:
        save_peer_config(store, patch)
    cfg = get_peer_config(store)

    if args.show:
        ts_info = detect_tailscale_info(http_port=args.port)
        lan = discover_lan_peers(
            self_node_id=str(ident["node_id"]),
            self_hostname=str(ident["hostname"]),
            self_port=args.port,
            timeout_s=args.timeout,
        )
        ts_peers = (
            discover_tailscale_peers(http_port=args.port)
            if (ts_info.get("online") and cfg.get("tailscale"))
            else []
        )
        print(
            json.dumps(
                {
                    "node_id": ident["node_id"],
                    "hostname": ident["hostname"],
                    "tailscale": ts_info,
                    "config": {k: v for k, v in cfg.items() if k != "token"},
                    "discovered_lan": lan,
                    "discovered_tailscale": ts_peers,
                },
                indent=2,
            )
        )
        return 0

    res = sync_all_configured_peers(
        store,
        args.checkpoints,
        extra_peers=list(args.peer or []),
        include_discovery=not args.no_discovery,
        self_port=args.port,
    )
    print(json.dumps(res, indent=2))
    return 0 if (res["peer_count"] == 0 or res["synced_ok"] > 0) else 1


def cmd_brainstorm(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    res = run_brainstorm_session(
        store,
        count=args.count,
        max_cycles=args.max_cycles,
        auto_finetune=args.auto_finetune,
        epochs=args.epochs,
        checkpoints_dir=args.checkpoints,
    )
    print(
        f"\n=== Brainstorm Session ===\n"
        f"  Drafts tested: {res['drafts_tested']} (discarded {res['rejected_trivial']} easy ones)\n"
        f"  Invented:      {res['invented_count']} hard stumpers\n"
        f"  Results:       {res['verified_count']} VERIFIED | {res['rejected_trap_count']} traps caught | {res['unsolved_count']} parked"
    )
    for it in res["items"]:
        print(f"  [#{it['problem_id']} {it['source']}] {' ; '.join(it['equations'])} -> {it['verdict']} ({it['cycles_used']} cycles)")
    if res["sleep"]:
        print(f"  Auto Fine-Tune: Promoted={res['sleep']['promoted']} | {res['sleep']['reason']}")
    return 0


def cmd_physics(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    res = run_physics_session(
        store,
        count=args.count,
        max_cycles=args.max_cycles,
        auto_finetune=args.auto_finetune,
        epochs=args.epochs,
        checkpoints_dir=args.checkpoints,
    )
    print(
        f"\n=== Physics Session ===\n"
        f"  Solved: {res['verified_count']}/{res['count']} VERIFIED"
    )
    for it in res["items"]:
        print(f"  [{it['topic']}] {it['title']} -> {it['verdict']} ({it['solutions']})")
    if res["sleep"]:
        print(f"  Auto Fine-Tune: Promoted={res['sleep']['promoted']} | {res['sleep']['reason']}")
    return 0


def cmd_theorems(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    res = run_theorem_session(
        store,
        count=args.count,
        max_cycles=args.max_cycles,
        auto_finetune=args.auto_finetune,
        epochs=args.epochs,
        checkpoints_dir=args.checkpoints,
        export_jsonl=True,
        export_dir=args.export_dir,
    )
    print(
        f"\n=== Rung 2 Theorem Session ===\n"
        f"  Results: {res['proved_count']} PROVED | {res['refuted_count']} REFUTED | {res['unproved_count']} UNPROVED"
    )
    for it in res["items"]:
        detail = it["certificate"] or (it["counterexamples"][0] if it["counterexamples"] else "unproved")
        print(f"  [{it['status']:8s}] {it['title']} | {detail}")
    if res.get("export"):
        ex = res["export"]
        print(
            f"  Exported FT JSONL: {ex['sft_count']} SFT -> {ex['sft_path']} | "
            f"{ex['pref_count']} DPO -> {ex['pref_path']}"
        )
    if res.get("sleep"):
        print(f"  Auto Fine-Tune: Promoted={res['sleep']['promoted']} | {res['sleep']['reason']}")
    return 0


def cmd_prove(args: argparse.Namespace) -> int:
    raw = args.inequality.strip()
    strict = False
    if ">=" in raw:
        lhs_s, rhs_s = raw.split(">=", 1)
    elif "<=" in raw:
        rhs_s, lhs_s = raw.split("<=", 1)
    elif ">" in raw:
        lhs_s, rhs_s = raw.split(">", 1)
        strict = True
    elif "<" in raw:
        rhs_s, lhs_s = raw.split("<", 1)
        strict = True
    else:
        raise SystemExit("Please provide an inequality with >=, <=, >, or <.")

    dom: dict[str, str] = {}
    if args.domain:
        for pair in args.domain.split(","):
            if ":" in pair:
                k, v = pair.split(":", 1)
                dom[k.strip()] = v.strip()

    store = ExperienceStore(args.db)
    brain = load_active_brain(store, args.checkpoints)
    inv = TheoremInvestigator(store=store, brain=brain)
    ch = TheoremChallenge("CLI Theorem", "Custom Inequality", lhs_s.strip(), rhs_s.strip(), dom, strict=strict, source="custom:prove")
    rep = inv.investigate(ch, max_cycles=args.max_cycles, record_memory=not args.no_record)
    print(f"\n=== Rung 2 Investigation: {ch.statement} ===")
    for st in rep.steps:
        print(f"  [Cycle {st.cycle}] {st.tactic}: {st.goal_before} -> {st.goal_after}")
        if st.lemma_invented:
            print(f"      lemma: {st.lemma_invented}")
    print(f"Verdict: {rep.status}")
    if rep.proof_certificate:
        print(f"Certificate: {rep.proof_certificate}")
    if rep.counterexamples:
        print(f"Counterexample: {rep.counterexamples[0]}")
    return 0


def cmd_rung3(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    res = run_rung3_session(
        store,
        count=args.count,
        auto_finetune=args.auto_finetune,
        epochs=args.epochs,
        checkpoints_dir=args.checkpoints,
        export_jsonl=True,
        export_dir=args.export_dir,
    )
    print(
        f"\n=== Rung 3 (Number Theory / Induction / Lean 4) Session ===\n"
        f"  Results: {res['proved_count']} PROVED ({res['lean4_verified_count']} Lean4 Verified) "
        f"| {res['refuted_count']} REFUTED | {res['unproved_count']} UNPROVED"
    )
    for it in res["items"]:
        tag = f"{it['status']:8s}|Lean4={'Y' if it['lean4_verified'] else 'N'}"
        detail = it["certificate"] or (it["counterexamples"][0] if it["counterexamples"] else "unproved")
        print(f"  [{tag}] {it['title']} | {detail}")
    if res.get("export"):
        ex = res["export"]
        print(
            f"  Exported FT JSONL: {ex['sft_count']} SFT -> {ex['sft_path']} | "
            f"{ex['pref_count']} DPO -> {ex['pref_path']}"
        )
    if res.get("sleep"):
        print(f"  Auto Fine-Tune: Promoted={res['sleep']['promoted']} | {res['sleep']['reason']}")
    return 0


def cmd_lean_check(args: argparse.Namespace) -> int:
    src = Path(args.code_or_file).read_text(encoding="utf-8") if Path(args.code_or_file).is_file() else args.code_or_file
    res = verify_lean_proof(src)
    print(f"Lean4 Version: {res.lean_version}")
    print(f"Verified:      {res.ok} (sorry_free={res.sorry_free}, elapsed={res.elapsed_ms}ms)")
    if res.error_summary:
        print(f"Diagnostics:   {res.error_summary}")
    return 0 if res.ok else 1


def cmd_grad_exam(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    brain = load_active_brain(store, args.checkpoints)
    stage = str(getattr(args, "stage", "3")).lower()
    exit_code = 0

    if stage in ("3", "all"):
        res3 = run_grad_qualifying_exam(store, brain=brain, run_lean4=not args.no_lean4, record=True)
        print(
            f"\n=== Stage 3 Early-Graduate Qualifying Exam ===\n"
            f"  Passed: {res3['passed']}/{res3['total']} ({res3['pass_rate']:.0%}) | "
            f"Lean4 Proofs: {res3['lean4_verified']} | Qualified: {res3['qualified']}"
        )
        for it in res3["items"]:
            mark = "PASS" if it["passed"] else "FAIL"
            l4 = "Lean4" if it["lean4_verified"] else "Sym"
            print(f"  [{mark}|{l4}] {it['title']} -> {it['status']} (expected {it['expected']})")
        if not res3["qualified"]:
            exit_code = 1

    if stage in ("4", "all"):
        res4 = run_stage4_qualifying_exam(store, run_lean4=not args.no_lean4, record=True)
        print(
            f"\n=== Stage 4 Mathlib Qualifying Exam ===\n"
            f"  Passed: {res4['passed']}/{res4['total']} ({res4['pass_rate']:.0%}) | "
            f"Mathlib Proofs: {res4['mathlib_verified']} | Qualified: {res4['qualified']} | "
            f"Time: {res4['elapsed_sec']}s"
        )
        for it in res4["items"]:
            mark = "PASS" if it["passed"] else "FAIL"
            l4 = "Mathlib" if it["lean4_verified"] else "Sym"
            print(f"  [{mark}|{l4}] {it['title']} -> {it['status']} (expected {it['expected']})")
        if not res4["qualified"]:
            exit_code = 1

    if stage in ("7", "all"):
        res7 = run_stage7_qualifying_exam(store, run_lean4=not args.no_lean4, record=True)
        print(
            f"\n=== Stage 7 Frontier Reductions Qualifying Exam ===\n"
            f"  Passed: {res7['passed']}/{res7['total']} ({res7['pass_rate']:.0%}) | "
            f"Lean4 Proofs: {res7['lean4_verified']} | Domains: {res7['domains_proved']}/5 | "
            f"Qualified: {res7['qualified']} | Time: {res7['elapsed_sec']}s"
        )
        for it in res7["items"]:
            mark = "PASS" if it["passed"] else "FAIL"
            l4 = "Mathlib" if it["lean4_verified"] else "Trap/Sym"
            print(f"  [{mark}|{l4}|{it['domain']}] {it['title']} -> {it['status']} (expected {it['expected']})")
        if not res7["qualified"]:
            exit_code = 1

    evo = compute_evolution_ladder(store)
    print(f"  Evolution Now: {evo['current_stage_label']} ({evo['evolution_percent']}%)")
    return exit_code


def cmd_grad(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    brain = load_active_brain(store, args.checkpoints)
    tiers = store.get_curriculum_tiers()
    tier = max(int(tiers["r2"]["tier"]), int(tiers["r3"]["tier"]))
    res = run_grad_session(
        store,
        count=args.count,
        tier=tier,
        include_stage3=not args.stage4_only,
        run_lean4=not args.no_lean4,
        export_jsonl=True,
        export_dir=args.export_dir,
        brain=brain,
    )
    print(
        f"\n=== Stage 3/4 Graduate Session (Tier {tier}) ===\n"
        f"  Count: {res['count']} | Proved: {res['proved_count']} "
        f"(Mathlib={res['mathlib_verified_count']}, Lean4={res['lean4_verified_count']}) | "
        f"Refuted Traps: {res['refuted_count']} | Time: {res['elapsed_sec']}s"
    )
    for it in res["items"]:
        print(f"  [{it['rung']}|{it['status']}|L4={it['lean4_verified']}] {it['title']}")
    return 0


def cmd_frontier(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    tiers = store.get_curriculum_tiers()
    tier = int(getattr(args, "tier", 0) or max(int(tiers["r2"]["tier"]), int(tiers["r3"]["tier"])))
    res = run_frontier_session(
        store,
        count=args.count,
        tier=tier,
        run_lean4=not args.no_lean4,
        export_jsonl=True,
        export_dir=args.export_dir,
    )
    print(
        f"\n=== Stage 7 Frontier Reductions Session (Tier {tier}) ===\n"
        f"  Total: {res['total']} | Proved: {res['proved']} (Lean4={res['lean4_verified']}) | "
        f"Refuted Traps: {res['refuted']} | Time: {res['elapsed_sec']}s"
    )
    for it in res["items"]:
        print(f"  [{it['domain']}|{it['status']}|L4={it['lean4_verified']}] {it['title']}")
    return 0


def cmd_frontier_check(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    src = Path(args.code_or_file).read_text(encoding="utf-8") if Path(args.code_or_file).is_file() else args.code_or_file
    stmt = (args.statement or "").strip() or f"External Open Conjecture: {args.title}"
    res = submit_stage8_open_conjecture(
        store,
        title=args.title,
        domain=args.domain,
        statement=stmt,
        lean4_code=src,
    )
    print(
        f"\n=== Stage 8 Open Conjecture Workbench ===\n"
        f"  Accepted: {res['accepted']} | Status: {res['status']} | Lean4: {res['lean4_verified']}"
    )
    if res.get("error"):
        print(f"  Error: {res['error']}")
    else:
        print(f"  Theorem: {res.get('theorem_name')} ({res.get('elapsed_ms')} ms)")
    return 0 if res.get("accepted") else 1


def cmd_lean_prove(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    src = Path(args.code_or_file).read_text(encoding="utf-8") if Path(args.code_or_file).is_file() else args.code_or_file
    res = prove_lean_theorem(src, store=store, record_memory=args.record)
    print(
        f"\n=== Lean 4 Iterative Tactic Search ({res.theorem_name}) ===\n"
        f"  Proved: {res.proved} | Winning Tactic: {res.winning_label} | Attempts: {res.attempts} ({res.elapsed_ms} ms)"
    )
    if res.retrieved_lemmas:
        print(f"  Mathlib Hints: {', '.join(res.retrieved_lemmas)}")
    if res.proved:
        print(res.full_lean_code)
    else:
        print(f"  Error: {res.error_summary}")
    return 0 if res.proved else 1


def cmd_benchmark(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    res = run_competition_benchmark(
        store,
        run_lean4=not args.no_lean4,
        include_lean_track=not args.word_only,
        record_memory=args.record,
    )
    print(
        f"\n=== Held-Out External Competition Benchmark ({res['elapsed_sec']}s) ===\n"
        f"  Word Track:    {res['word_passed']}/{res['word_total']} ({res['word_rate']:.0%})\n"
        f"  Lean 4 Track:  {res['lean_passed']}/{res['lean_total']} ({res['lean_rate']:.0%})\n"
        f"  Overall:       {res['overall_passed']}/{res['overall_total']} ({res['overall_rate']:.0%})"
    )
    for w in res["word_items"]:
        mark = "PASS" if w["passed"] else "FAIL"
        print(f"  [{mark}|{w['bench_id']}] {w['category']} -> got={w['got']} (expected {w['expected']})")
    for li in res["lean_items"]:
        mark = "PASS" if li["proved"] else "FAIL"
        print(f"  [{mark}|{li['bench_id']}] {li['category']} -> tactic={li['tactic']} ({li['elapsed_ms']} ms)")
    return 0 if res["overall_passed"] == res["overall_total"] else 1


def cmd_discovery_audit(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    nov = audit_conjecture_novelty(store)
    print(
        f"\n=== Stage 8 Conjecture Novelty & Attribution Audit ===\n"
        f"  Proved Queue:    {nov['total_proved']} total "
        f"(Pass-1 heuristics={nov['pass1_heuristic_wins']}, Pass-2 neural={nov['pass2_neural_wins']} [{nov['pass2_share_pct']}%])\n"
        f"  External Open:   {nov['external_proved']} proved "
        f"(unique families={nov['external_unique_families']}, Pass-1={nov['external_pass1_wins']}, Pass-2={nov['external_pass2_wins']})\n"
        f"  LLM Conjectures: {nov['llm_proved']} proved -> {nov['llm_unique_syntactic_skeletons']} skeletons / "
        f"{nov['llm_distinct_math_families']} distinct families (novelty={nov['llm_novelty_ratio']:.1%}, Pass-2 wins={nov['llm_pass2_wins']})"
    )
    for idx, fam in enumerate(nov.get("top_llm_families") or [], 1):
        print(f"    [{idx}] x{fam['count']:2d} ({fam['winning_tactic']}): {fam['skeleton'][:110]}")

    if args.novelty_only:
        return 0

    print("\n=== Running Blind MiniF2F + PutnamBench Audit (streaming) ===", flush=True)

    def _stream_item(idx: int, total_n: int, it: dict) -> None:
        f_tag = f"PASS({it['full_tactic']})" if it["full_proved"] else "FAIL"
        p_tag = f"PASS({it['pass2_tactic']})" if it["pass2_proved"] else "FAIL"
        print(
            f"  [{idx:2d}/{total_n:2d}] [{it['tier']:12s}] {it['name']:34s} | full={f_tag:26s} | pass2={p_tag}",
            flush=True,
        )

    res = run_discovery_benchmark_audit(
        store,
        include_ablation=not args.no_ablation,
        max_items=args.max_items if args.max_items > 0 else None,
        timeout_s=float(args.timeout),
        on_item=_stream_item,
    )
    print(
        f"\n=== Blind MiniF2F + PutnamBench Summary ({res['elapsed_sec']}s) ===\n"
        f"  Full Stack (Pass1+Pass2): {res['full_passed']}/{res['total']} ({res['full_rate_pct']}%)\n"
        f"  Pass-2 Neural Only:       {res['pass2_only_passed']}/{res['total']} ({res['pass2_only_rate_pct']}%) "
        f"[ablation={'YES' if res['ablation_ran'] else 'SKIPPED'}, model={res['llm_model'] or 'NONE'}]"
    )
    for tier, counts in sorted(res["by_tier"].items()):
        print(f"    Tier {tier:14s}: full={counts['full']}/{counts['total']} | pass2_only={counts['pass2_only']}/{counts['total']}")
    return 0


def cmd_export_llm(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    out = export_llm_finetune_bundle(store, out_dir=args.out_dir)
    print(
        f"\n=== Exported Generative LLM Fine-Tune Bundle ===\n"
        f"  SFT Pairs:     {out['sft_count']} -> {out['sft_path']}\n"
        f"  DPO Pairs:     {out['dpo_count']} -> {out['dpo_path']}\n"
        f"  Ollama File:   {out['modelfile_path']}\n"
        f"  LoRA Script:   {out['lora_script_path']}"
    )
    return 0


def cmd_distill_export(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    base_hf = args.base_hf
    ollama_name = args.ollama_name
    if getattr(args, "preset", "") == "7b":
        if base_hf == "Qwen/Qwen2.5-Coder-1.5B-Instruct":
            base_hf = "Qwen/Qwen2.5-Coder-7B-Instruct"
        if ollama_name == "mathwhiz-distill:1.5b":
            ollama_name = "mathwhiz-distill:7b"
    out = build_distillation_bundle(
        store,
        out_dir=args.out_dir,
        base_hf_model=base_hf,
        ollama_model_name=ollama_name,
        teacher_model=args.teacher_model,
        teacher_paraphrases=args.paraphrases,
        max_tactics=int(getattr(args, "max_tactics", 1500)),
        max_defi=int(getattr(args, "max_defi", 650)),
        dpo_max_pairs=int(getattr(args, "dpo_max_pairs", 4000)),
        max_len=(int(args.max_len) if getattr(args, "max_len", 0) > 0 else None),
    )
    tc = out["task_counts"]
    print(
        f"\n=== Exported 3-Task Distillation Bundle ({out['base_hf_model']} -> {out['ollama_model_name']}) ===\n"
        f"  Tasks:      translator={tc['translator']} | lean_tactic={tc['lean_tactic']} | conjecture={tc['conjecture']} | defi_audit={tc['defi_audit']} | stumper={tc.get('stumper_solve', 0)}\n"
        f"  Split:      train={out['train_count']} | eval={out['eval_count']} | dpo={out['dpo_count']}\n"
        f"  GGUF Target:{out['gguf_filename']}\n"
        f"  Trainer:    {out['files']['train_script']}\n"
        f"  Modelfile:  {out['files']['modelfile']}"
    )
    return 0


def cmd_distill_eval(args: argparse.Namespace) -> int:
    res = evaluate_ollama_distill_smoke(base_url=args.url or None, model=args.model or None)
    print(f"\n=== Distill Live Smoke Eval ({res['model']}) : {res['passed']}/{res['total']} ===")
    for it in res["items"]:
        tag = "PASS" if it["passed"] else "FAIL"
        print(f"  [{tag}] {it['task']}: {it['detail']}")
    return 0 if res["passed"] == res["total"] else 1


def cmd_stage8_roadmap(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    if getattr(args, "load_stage9", False):
        lres = load_stage9_research_packs(store, include_blind_competition=True, retry_deferred=True)
        print(
            f"\n=== Loaded Stage 9 Graduate & Open Packs ===\n"
            f"  Parsed: {lres['parsed_count']} | Newly Queued: {lres['newly_inserted']} | Requeued Deferred: {lres['requeued_deferred']}"
        )
    if getattr(args, "load_geometry", False):
        gres = load_geometry_pack(store, retry_deferred=True)
        print(
            f"\n=== Loaded Geometry Curriculum v6 ===\n"
            f"  Parsed: {gres['parsed_count']} | Newly Queued: {gres['newly_inserted']} | Requeued Deferred: {gres['requeued_deferred']}"
        )
    if getattr(args, "load_geometry_v7", False):
        g7res = load_advanced_geometry_pack(store, retry_deferred=True)
        print(
            f"\n=== Loaded Geometry Advanced Curriculum v7 ===\n"
            f"  Parsed: {g7res['parsed_count']} | Newly Queued: {g7res['newly_inserted']} | Requeued Deferred: {g7res['requeued_deferred']}"
        )
    if getattr(args, "load_defi", False):
        dres = load_defi_invariants_pack(store, retry_deferred=True)
        print(
            f"\n=== Loaded DeFi Invariants v1 ===\n"
            f"  Parsed: {dres['parsed_count']} | Newly Queued: {dres['newly_inserted']} | Requeued Deferred: {dres['requeued_deferred']}"
        )
    if getattr(args, "refresh_competitions", False):
        bres = build_verified_competition_mix(fetch_missing=True, validate_lean=True)
        print(
            f"\n=== Rebuilt Competition Mix (MiniF2F + Compfiles + PutnamBench) ===\n"
            f"  Extracted: {bres.get('extracted', 0)} | Verified v4.36: {bres.get('verified', 0)} | Rejected: {bres.get('rejected_incompatible', 0)}"
        )
    if getattr(args, "load_competitions", False) or getattr(args, "refresh_competitions", False):
        comp_lim = getattr(args, "comp_limit", 0) or None
        cres = load_competition_mix(store, limit=comp_lim, retry_deferred=True)
        if cres.get("loaded"):
            print(
                f"\n=== Loaded Competition Mix ===\n"
                f"  Parsed: {cres['parsed_count']} | Newly Queued: {cres['newly_inserted']} | Requeued Deferred: {cres['requeued_deferred']}\n"
                f"  By Repo: {cres.get('by_repo_inserted') or cres.get('by_repo_available')}"
            )
        else:
            print(f"\n=== Competition Mix Error ===\n  {cres.get('error')}")
    if args.drill > 0:
        dres = run_stage8_queue_batch(
            store,
            limit=args.drill,
            run_lean4=not args.no_lean4,
            seed_if_empty=True,
            rotate_tracks=getattr(args, "rotate_tracks", False),
        )
        print(
            f"\n=== Stage 8 Drill Batch ({dres['elapsed_sec']}s) ===\n"
            f"  Attempted: {dres['attempted']} | Proved: {dres['proved']} | Deferred: {dres['deferred']} | Open Submitted: {dres.get('open_submitted', 0)}"
        )
        for it in dres["items"]:
            print(f"  - [{it['status']}] {it['title']} ({it.get('tactic') or it.get('error') or ''})")

    st = get_stage8_curriculum_status(store)
    qs = st["queue_stats"]
    rr = st.get("readiness_record")
    print(
        f"\n=== Stage 8 Curriculum Roadmap ===\n"
        f"  Queue:         {qs['proved']} proved / {qs['queued']} queued / {qs['deferred']} deferred / {qs['total']} total (open queued={qs['external_open_queued']})\n"
        f"  LLM Bridge:    {'CONNECTED (' + str(st['llm_model']) + ')' if st['llm_configured'] else 'NOT CONFIGURED (set MATH_WHIZ_LLM_URL & MATH_WHIZ_LLM_MODEL)'}"
    )
    if rr:
        rate = float(rr.get("last_pass_rate", rr.get("pass_rate", 0.0)))
        print(f"  Last Readiness: Tier {rr.get('tier')} | Pass {rate:.0%}")
    print("\nTracks:")
    for tr in st["tracks"]:
        print(f"  [{tr['track']}] {tr['name']} ({tr['target_difficulty']}): {tr['goal']}")
    print("\nQueue Snapshot:")
    for item in st["queue_items"][:14]:
        tag = "OPEN" if item["is_external_open"] else "DRILL"
        print(f"  #{item['id']:>3} [{item['status']:<8}|{tag}] D{item['difficulty']} {item['title']}")
    return 0


def cmd_stage8_exam(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    res = run_stage8_readiness_exam(store, run_lean4=not args.no_lean4, record=args.record)
    p1 = res["part1_lean"]
    p2 = res["part2_english"]
    print(
        f"\n=== Stage 8 Readiness Exam ({res['elapsed_sec']}s) ===\n"
        f"  Formal Stack Ready:   {res['formal_stack_ready']} ({res['formal_passed']}/{res['formal_total']}, {res['formal_rate']:.0%})\n"
        f"  Open Discovery Ready: {res['open_discovery_ready']} (LLM connected={res['llm_configured']})\n"
        f"  Part 1 (Lean 4+Traps): {p1['passed']}/{p1['total']}\n"
        f"  Part 2 (EN->Formal):   {p2['passed']}/{p2['total']}"
    )
    for it in p1["items"]:
        mark = "PASS" if it["passed"] else "FAIL"
        kind = "prove" if it["expected_proved"] else "trap"
        print(f"  [{mark}|{it['id']}|{kind}] proved={it['proved']} tactic={it.get('tactic') or '-'}")
    for it in p2["items"]:
        mark = "PASS" if it["passed"] else "FAIL"
        print(f"  [{mark}|{it['id']}] got={it['got']} (expected {it['expected']})")
    print("  Infrastructure Audit:")
    for chk in res["infra_checks"]:
        mark = "PASS" if chk["passed"] else "GAP "
        print(f"    [{mark}] {chk['check']}: {chk['detail']}")
    if res["blockers"]:
        print("  Remaining Gaps for Full Stage 8:")
        for b in res["blockers"]:
            print(f"    - {b}")
    return 0 if res["formal_stack_ready"] else 1


def cmd_stage8_add(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    p = Path(args.code_or_file)
    src = p.read_text(encoding="utf-8") if p.is_file() else args.code_or_file
    ids = import_lean_targets_from_text(
        store,
        src,
        title_prefix=args.title,
        domain=args.domain,
        track=args.track,
        difficulty=args.difficulty,
        is_external_open=not args.curriculum_only,
        source="external:cli",
    )
    print(f"Enqueued {len(ids)} Stage 8 target(s): ids={ids} (is_external_open={not args.curriculum_only})")
    if ids and args.prove_now:
        dres = run_stage8_queue_batch(store, limit=len(ids), run_lean4=True, seed_if_empty=False)
        print(f"Immediate Prove Pass: {dres['proved']}/{dres['attempted']} proved (open_submitted={dres.get('open_submitted', 0)})")
    return 0 if ids else 1


def cmd_stage8_generate(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    res = generate_stage8_practice_batch(
        store,
        count=args.count,
        use_llm=not args.no_llm,
    )
    print(
        f"\n=== Stage 8 Practice Conjecture Generator ({res['elapsed_sec']}s) ===\n"
        f"  Enqueued: {res['enqueued']} | LLM Proposed: {res['llm_proposed']} | Counterexample Filtered: {res['falsified_count']}"
    )
    for title in res["queued_titles"]:
        print(f"  + [QUEUED|PRACTICE] {title}")
    for rej in res["falsified"]:
        print(f"  - [FALSIFIED] {rej['title']}: {rej['reason']}")
    if res["enqueued"] and args.prove_now:
        dres = run_stage8_queue_batch(store, limit=min(res["enqueued"], args.count), run_lean4=True, seed_if_empty=False)
        print(f"  Proved Practice Batch: {dres['proved']}/{dres['attempted']} ({dres['elapsed_sec']}s)")
    return 0


def cmd_pvp_round(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    res = run_ser5_pvp_round(
        store,
        checkpoints_dir=args.checkpoints,
        run_lean4=not args.no_lean4,
    )
    board = store.list_pvp_leaderboard(limit=10)
    print(
        f"\n=== Multiplayer PvP Bot Arena ({res['day_key']}) ===\n"
        f"  Challenges Active: {res['challenges_total']} | SER5 New Entries: {res['ser5_entries_added']}"
    )
    for idx, b in enumerate(board, start=1):
        tag = "EXTERNAL" if b["is_external"] else "HOST"
        print(f"  #{idx} [{tag}] {b['display_name']} | Elo={round(b['elo'])} | Wins={b['wins']} | CriticBounties={b['critic_bounties']}")
    return 0


def cmd_export_starter_kit(args: argparse.Namespace) -> int:
    out_dir = export_challenger_starter_kit(args.out_dir, server_url=args.server_url)
    print(
        f"\n=== Exported Challenger Starter Kit ===\n"
        f"  Folder:     {out_dir}\n"
        f"  Server URL: {args.server_url}\n"
        f"  Next Steps: cd \"{out_dir}\" && python -m bot.train_from_scratch && python -m ui.local_arena"
    )
    return 0


def cmd_geometry_battery(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    res = run_geometry_battery_session(
        store,
        count=args.count,
        run_lean4=not args.no_lean4,
        checkpoints_dir=args.checkpoints,
    )
    print(
        f"\n=== Geometry 5-Pillar Mastery Battery ({res['elapsed_sec']}s) ===\n"
        f"  Coord R1: {res['coord_verified']} | Ineq Proved: {res['ineq_proved']} | Traps Refuted: {res['traps_refuted']} | "
        f"Lean 4: {res['lean_proved']} | Translated: {res['translated_ok']} | Bridges: {res['bridge_proved']}"
    )
    return 0


def cmd_olympiad_battery(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    res = run_olympiad_battery_session(
        store,
        count=args.count,
        run_lean4=not args.no_lean4,
        checkpoints_dir=args.checkpoints,
        export_distill=not args.no_distill,
    )
    print(
        f"\n=== Olympiad Cross-Domain Battery ({res['elapsed_sec']}s) ===\n"
        f"  NT/Rung3: {res['nt_completed']} | Analysis Proved: {res['analysis_proved']} | Traps Refuted: {res['traps_refuted']} | "
        f"Lean 4: {res['lean_proved']} | Distill: {res.get('distill_sync') or {}}"
    )
    return 0


def cmd_defi_battery(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    res = run_defi_battery_session(
        store,
        count=args.count,
        run_lean4=not args.no_lean4,
        checkpoints_dir=args.checkpoints,
        export_distill=not args.no_distill,
    )
    print(
        f"\n=== DeFi Security & Invariant Bounty Battery ({res['elapsed_sec']}s) ===\n"
        f"  Z3 Exploits: {res['exploits_found']} | Safe UNSAT Verified: {res['patches_verified']} | "
        f"Ineq/Traps: {res['ineq_proved']}/{res['traps_refuted']} | Lean 4: {res['lean_proved']} | Distill: {res.get('distill_sync') or {}}"
    )
    return 0


def cmd_defi_audit(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    p = Path(args.target)
    is_real_path = p.exists()
    if is_real_path:
        rep = audit_solidity_repo(
            p,
            include_tests=bool(args.include_tests),
            run_slither=bool(getattr(args, "slither", False)),
            verify_with_forge=bool(getattr(args, "verify_forge", False)),
            max_forge_targets=int(getattr(args, "max_targets", 3) or 3),
        )
    else:
        rep = audit_solidity_source(args.target, file_path="<cli_snippet>")
    d = rep.to_dict()
    print(
        f"\n=== Math Whiz DeFi Z3 SMT Audit ({d['elapsed_ms']} ms) ===\n"
        f"  Target:    {d['target']} (scope={d.get('scope_source') or 'snippet'})\n"
        f"  Scanned:   {d['files_scanned']} file(s), {d['functions_scanned']} function(s), {d['checks_run']} check(s)\n"
        f"  Findings:  {d['findings_count']} (High={d['high_count']}, Medium={d['medium_count']}, Low={d['low_count']}, ForgeVerified={d.get('poc_verified_count', 0)}, Slither={d.get('slither_findings_count', 0)}) | Verified Safe: {d['safe_count']}"
    )
    poc_out_dir = Path(args.poc_dir) if args.poc_dir else None
    if poc_out_dir is not None and rep.findings:
        poc_out_dir.mkdir(parents=True, exist_ok=True)
    for idx, fnd in enumerate(rep.findings, 1):
        vtag = " [FORGE VERIFIED]" if fnd.poc_verified else f" [{fnd.verification_stage}]"
        print(f"\n  [{idx}] [{fnd.severity}{vtag}] {fnd.title} ({fnd.file_path}:{fnd.line})")
        print(f"      Impact: {fnd.economic_impact}")
        print(f"      Z3 Witness: {fnd.z3_witness}")
        print(f"      Fix: {fnd.fix_recommendation}")
        if poc_out_dir is not None:
            poc_file = poc_out_dir / f"{idx:02d}_{fnd.category}_{fnd.function_name}.t.sol"
            poc_file.write_text(fnd.foundry_poc, encoding="utf-8")
            print(f"      PoC Saved: {poc_file}")
    if (is_real_path or getattr(args, "notify", False)) and not getattr(args, "no_notify", False):
        nres = notify_if_defi_report_money_worthy(
            store,
            rep,
            is_synthetic_drill=False,
            poc_dir=poc_out_dir,
        )
        d["alerts_triggered"] = int(nres.get("alerted_count", 0))
        if d["alerts_triggered"] > 0:
            print(f"\n  Money-Worthy Alerts Dispatched: {d['alerts_triggered']}")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(d, indent=2), encoding="utf-8")
    return 0


def cmd_alerts(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    if args.ack_all:
        cnt = store.acknowledge_money_alerts(None)
        print(f"Acknowledged {cnt} alert(s).")
    summ = store.get_money_alert_summary()
    rows = store.list_money_alerts(limit=args.limit, unacknowledged_only=bool(args.unread_only))
    print(
        f"\n=== Math Whiz Money-Worthy Alerts ===\n"
        f"  Total: {summ['total']} | Unread: {summ['unread']} | DeFi Exploits: {summ['defi_exploits']} | Open Breakthroughs: {summ['open_breakthroughs']}"
    )
    for al in rows:
        flag = "READ" if al["acknowledged"] else "NEW "
        print(f"  [{flag}] #{al['id']} [{al['severity']}] {al['title']}")
        print(f"         {al['summary'][:160]}")
        if al["poc_path"]:
            print(f"         PoC: {al['poc_path']}")
    return 0


def cmd_notify_config(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    patch: dict[str, object] = {}
    if args.ntfy_topic is not None:
        patch["ntfy_topic"] = args.ntfy_topic
    if args.ntfy_url is not None:
        patch["ntfy_url"] = args.ntfy_url
    if args.watch_dir is not None:
        patch["bounty_watch_dir"] = args.watch_dir
    if args.min_severity is not None:
        patch["min_defi_severity"] = args.min_severity
    if args.enable_toast:
        patch["windows_toast_enabled"] = True
    if args.disable_toast:
        patch["windows_toast_enabled"] = False
    if args.frontier_only:
        patch["frontier_only"] = True
        patch["notify_on_defi_exploit"] = False
    if args.all_money_alerts:
        patch["frontier_only"] = False
        patch["notify_on_defi_exploit"] = True
    cfg = save_alert_config(store, patch) if patch else get_public_alert_config(store)
    print(
        "\n=== Notification & Bounty Watch Config ===\n"
        f"  ntfy Phone Push: {'ENABLED (' + cfg['ntfy_url'] + '/' + cfg['ntfy_topic'] + ')' if cfg['ntfy_configured'] else 'NOT CONFIGURED (set --ntfy-topic <your-secret-topic>)'}\n"
        f"  Windows Toast:   {cfg['windows_toast_enabled']}\n"
        f"  Watch Folder:    {cfg['bounty_watch_dir']} (PoCs -> {cfg['bounty_poc_dir']})\n"
        f"  Min DeFi Sev:    {cfg['min_defi_severity']}\n"
        f"  Triggers:        frontier_only={cfg.get('frontier_only', False)}, defi_exploit={cfg['notify_on_defi_exploit']}, open_conjecture={cfg['notify_on_open_conjecture']}"
    )
    return 0


def cmd_notify_test(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    res = send_test_money_alert(store)
    ch = res.get("channels") or {}
    print(
        "\n=== Money-Worthy Alert Test Result ===\n"
        f"  Web Inbox:     {ch.get('web_inbox')}\n"
        f"  ntfy Push:     {ch.get('ntfy')}\n"
        f"  Windows Toast: {ch.get('windows_toast')}"
    )
    return 0


def cmd_bounty_scan(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    res = scan_watched_bounty_repos(
        store,
        watch_dir=args.watch_dir or None,
        force_rescan=bool(args.force),
        deep_verify=not bool(getattr(args, "no_deep", False)),
    )
    print(
        "\n=== Watched Bounty Repo Scan ===\n"
        f"  Folder:    {res['watch_dir']} (exists={res['exists']}, deep={res.get('deep_verify')})\n"
        f"  Scanned:   {res.get('repos_scanned', 0)} repo(s), {res['files_scanned']}/{res['files_seen']} file(s)\n"
        f"  Findings:  {res['findings_count']} (ForgeVerified={res.get('poc_verified_count', 0)}) | New Alerts Sent: {res['alerted_count']}"
    )
    return 0


def cmd_defi_tools(args: argparse.Namespace) -> int:
    tools = get_defi_toolchain_status()
    store = ExperienceStore(args.db)
    cfg = get_public_alert_config(store)
    repos = list_watched_bounty_repos(cfg["bounty_watch_dir"])
    b_raw = store.get_app_setting("bounty_focus", False)
    b_on = bool(b_raw.get("enabled") if isinstance(b_raw, dict) else b_raw)
    print("\n=== DeFi Security Toolchain & Watched Repos ===")
    for k in ("forge", "cast", "anvil", "solc", "slither"):
        print(f"  {k:<9}: {tools.get(k) or 'MISSING'}")
    print(f"  Bounty Focus AutoPilot: {'ON' if b_on else 'OFF'}")
    print(f"  Watched Folder ({cfg['bounty_watch_dir']}): {len(repos)} target(s)")
    for r in repos:
        print(f"    - {r['name']} ({r['in_scope_files']} in-scope, foundry={r['is_foundry']}, scope={r['scope_source']})")
    return 0


def cmd_bounty_clone(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    cfg = get_public_alert_config(store)
    scope_txt = ""
    if getattr(args, "scope_file", ""):
        scope_txt = Path(args.scope_file).read_text(encoding="utf-8", errors="ignore")
    res = clone_bounty_repo(
        args.repo_url,
        watch_dir=args.watch_dir or cfg["bounty_watch_dir"],
        name=args.name or "",
        branch=args.branch or "",
        scope_text=scope_txt,
        init_submodules=not bool(args.no_submodules),
        verify_build=not bool(args.no_build),
    )
    print(
        f"\n=== Bounty Repo {res['action'].upper()}: {res['name']} ===\n"
        f"  Path:      {res['path']}\n"
        f"  Scope:     {res['in_scope_files']} file(s) ({res['scope_source']})\n"
        f"  Foundry:   {res['is_foundry']} (build_ok={res['forge_build_ok']})"
    )
    if res.get("forge_build_note"):
        print(f"  Build:     {res['forge_build_note'][:220]}")
    return 0


def cmd_bounty_mode(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    if args.state in ("on", "off"):
        enabled = args.state == "on"
        store.set_app_setting("bounty_focus", {"enabled": enabled})
    cur = store.get_app_setting("bounty_focus", False)
    enabled = bool(cur.get("enabled") if isinstance(cur, dict) else cur)
    print(f"AutoPilot Bounty Focus Mode: {'ON' if enabled else 'OFF'}")
    return 0


def cmd_bounty_catalog(args: argparse.Namespace) -> int:
    cat = fetch_live_bounty_catalog(max_items=int(args.limit))
    print(f"\n=== Live Smart-Contract Bounties & Contests ({cat['count']}) ===")
    for idx, p in enumerate(cat["programs"], 1):
        pot = int(p.get("reward_pot_usd") or 0)
        print(f"  [{idx:02d}] [{p['platform']}/{p['kind']}] {p['name']} — ${pot:,} {p['currency']}")
        print(f"       Repo: {p['primary_repo']}")
        print(f"       Submit: {p['submission_url']}")
    return 0


def cmd_bounty_sync(args: argparse.Namespace) -> int:
    store = ExperienceStore(args.db)
    res = auto_fill_bounty_repos(
        store,
        watch_dir=args.watch_dir or None,
        max_repos=int(args.max_repos),
        min_reward_usd=float(args.min_pot),
        max_reward_usd=float(args.max_pot),
        verify_build=bool(args.verify_build),
    )
    print(
        f"\n=== Synced Live Bounty Repos into {res['watch_dir']} ===\n"
        f"  Catalog:   {res['catalog_count']} | Newly Cloned: {res['cloned_count']} | Existing Skipped: {res['skipped_existing']}"
    )
    for item in res.get("cloned") or []:
        meta = item.get("bounty_meta") or {}
        print(
            f"  + {item['name']} ({item['in_scope_files']} in-scope, foundry={item['is_foundry']}, "
            f"${int(meta.get('reward_pot_usd') or 0):,} {meta.get('currency') or 'USDC'})"
        )
    if res.get("errors"):
        print("  Notes:", "; ".join(str(e) for e in res["errors"][:5]))
    return 0


def cmd_pre_audit(args: argparse.Namespace) -> int:
    """Generate a client-ready DeFi Pre-Audit deliverable and Foundry invariant suite."""
    res = run_client_pre_audit(
        args.target,
        protocol_name=args.protocol,
        client_name=args.client,
        out_dir=args.out_dir or None,
        run_slither=not bool(args.no_slither),
        verify_with_forge=bool(args.verify_forge),
        run_invariant_fuzz=not bool(args.no_fuzz),
    )
    sevs = res.get("severity_counts") or {}
    fuzz_status = (
        "PASSED"
        if res.get("forge_fuzz_passed") is True
        else ("FAILED" if res.get("forge_fuzz_passed") is False else "SKIPPED/UNAVAILABLE")
    )
    print(
        f"\n=== Client Pre-Audit Package Ready: {res['slug']} ===\n"
        f"  Output Dir:   {res['out_dir']}\n"
        f"  HTML Report:  {res['html_path']}\n"
        f"  Markdown:     {res['markdown_path']}\n"
        f"  Foundry Fuzz: {res['invariant_sol_path']} ({fuzz_status})\n"
        f"  Scanned:      {res['files_scanned']} files, {res['functions_scanned']} functions, {res['checks_run']} checks\n"
        f"  Findings:     {res['findings_count']} (H={sevs.get('High', 0)} M={sevs.get('Medium', 0)} L={sevs.get('Low', 0)}) | Forge-Verified: {res['poc_verified_count']}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="math-whiz",
        description="Autonomous math-native investigator with evidence-gated hypotheses & self-tuning",
    )
    parser.add_argument("--db", default="data/math_whiz.db", help="Path to SQLite ExperienceStore")
    parser.add_argument("--checkpoints", default="checkpoints", help="Directory for MathBrain checkpoints")

    sub = parser.add_subparsers(dest="command", required=True)

    p_solve = sub.add_parser("solve", help="Investigate an equation or semicolon-separated system")
    p_solve.add_argument("equation", help="Equation string, e.g. 'sqrt(x+3) + x = 9'")
    p_solve.add_argument("--max-cycles", type=int, default=16)
    p_solve.add_argument("--no-record", action="store_true")
    p_solve.set_defaults(func=cmd_solve)

    p_hunt = sub.add_parser("hunt", help="Hunt hard equations and investigate pending queue")
    p_hunt.add_argument("--count", type=int, default=6, help="Fresh equations to forge/hunt")
    p_hunt.add_argument("--investigate-limit", type=int, default=8, help="Queue items to attempt")
    p_hunt.add_argument("--max-cycles", type=int, default=14)
    p_hunt.add_argument("--seed-curated", action="store_true")
    p_hunt.set_defaults(func=cmd_hunt)

    p_sleep = sub.add_parser("sleep", help="Run Sleep self-tuning + Arena Gatekeeper evaluation")
    p_sleep.add_argument("--epochs", type=int, default=8)
    p_sleep.add_argument("--min-samples", type=int, default=12)
    p_sleep.set_defaults(func=cmd_sleep)

    p_arena = sub.add_parser("arena", help="Evaluate active brain against held-out Arena benchmark")
    p_arena.set_defaults(func=cmd_arena)

    p_status = sub.add_parser("status", help="Show problem queue, verified wins, and active checkpoint")
    p_status.set_defaults(func=cmd_status)

    p_daemon = sub.add_parser("daemon", help="Run continuous hunt -> investigate -> sleep loop")
    p_daemon.add_argument("--hunt-batch", type=int, default=8)
    p_daemon.add_argument("--sleep-every", type=int, default=5)
    p_daemon.add_argument("--epochs", type=int, default=8)
    p_daemon.add_argument("--max-cycles", type=int, default=14)
    p_daemon.add_argument("--interval-sec", type=float, default=1.0)
    p_daemon.add_argument("--max-rounds", type=int, default=0, help="0 = run until Ctrl+C")
    p_daemon.add_argument("--with-league", action="store_true", help="Run daily league sparring & trace ingestion")
    p_daemon.add_argument("--with-brainstorm", action="store_true", help="Invent & attack Brainstorm stumpers each round")
    p_daemon.set_defaults(func=cmd_daemon)

    p_bs = sub.add_parser("brainstorm", help="Brainstorm Mode: invent hard equations and try to solve them")
    p_bs.add_argument("--count", type=int, default=5)
    p_bs.add_argument("--max-cycles", type=int, default=14)
    p_bs.add_argument("--auto-finetune", action="store_true")
    p_bs.add_argument("--epochs", type=int, default=6)
    p_bs.set_defaults(func=cmd_brainstorm)

    p_phys = sub.add_parser("physics", help="Physics Mode: solve physics problems with physical constraints")
    p_phys.add_argument("--count", type=int, default=4)
    p_phys.add_argument("--max-cycles", type=int, default=14)
    p_phys.add_argument("--auto-finetune", action="store_true")
    p_phys.add_argument("--epochs", type=int, default=6)
    p_phys.set_defaults(func=cmd_physics)

    p_thm = sub.add_parser("theorems", help="Rung 2 Theorems: prove inequalities, hunt counterexamples & export SFT/DPO JSONL")
    p_thm.add_argument("--count", type=int, default=8)
    p_thm.add_argument("--max-cycles", type=int, default=8)
    p_thm.add_argument("--export-dir", default="data/finetune")
    p_thm.add_argument("--auto-finetune", action="store_true")
    p_thm.add_argument("--epochs", type=int, default=6)
    p_thm.set_defaults(func=cmd_theorems)

    p_prove = sub.add_parser("prove", help="Prove or refute a universal inequality (e.g. 'a/b + b/a >= 2')")
    p_prove.add_argument("inequality", help="Inequality string with >=, <=, >, or <")
    p_prove.add_argument("--domain", default="", help="Comma-separated domains e.g. 'a:positive,b:positive'")
    p_prove.add_argument("--max-cycles", type=int, default=8)
    p_prove.add_argument("--no-record", action="store_true")
    p_prove.set_defaults(func=cmd_prove)

    p_r3 = sub.add_parser("rung3", help="Rung 3: Number theory, induction, congruences & Lean 4 proof compilation")
    p_r3.add_argument("--count", type=int, default=8)
    p_r3.add_argument("--export-dir", default="data/finetune")
    p_r3.add_argument("--auto-finetune", action="store_true")
    p_r3.add_argument("--epochs", type=int, default=6)
    p_r3.set_defaults(func=cmd_rung3)

    p_lc = sub.add_parser("lean-check", help="Typecheck a Lean 4 theorem snippet or .lean file (no sorry allowed)")
    p_lc.add_argument("code_or_file", help="Lean 4 source code or path to a .lean file")
    p_lc.set_defaults(func=cmd_lean_check)

    p_grad = sub.add_parser("grad-exam", help="Run Stage 3/4/7 Qualifying Exam")
    p_grad.add_argument("--stage", choices=["3", "4", "7", "all"], default="3")
    p_grad.add_argument("--no-lean4", action="store_true")
    p_grad.set_defaults(func=cmd_grad_exam)

    p_gloop = sub.add_parser("grad", help="Run continuous Stage 3/4 Graduate & Mathlib synthesis session")
    p_gloop.add_argument("--count", type=int, default=8)
    p_gloop.add_argument("--export-dir", default="data/finetune")
    p_gloop.add_argument("--stage4-only", action="store_true")
    p_gloop.add_argument("--no-lean4", action="store_true")
    p_gloop.set_defaults(func=cmd_grad)

    p_front = sub.add_parser("frontier", help="Run Stage 7 Millennium-adjacent Frontier reduction session")
    p_front.add_argument("--count", type=int, default=5)
    p_front.add_argument("--tier", type=int, default=2)
    p_front.add_argument("--export-dir", default="data/finetune")
    p_front.add_argument("--no-lean4", action="store_true")
    p_front.set_defaults(func=cmd_frontier)

    p_fchk = sub.add_parser("frontier-check", help="Submit & verify a Stage 8 external Mathlib open theorem")
    p_fchk.add_argument("code_or_file", help="Path to .lean file or inline Lean 4 Mathlib code")
    p_fchk.add_argument("--title", default="Open Frontier Submission")
    p_fchk.add_argument("--domain", default="open_research")
    p_fchk.add_argument("--statement", default="")
    p_fchk.set_defaults(func=cmd_frontier_check)

    p_tr = sub.add_parser("translate", help="Translate an English competition problem to formal math and solve/prove it")
    p_tr.add_argument("text", help="Natural language math problem, inequality, or divisibility statement")
    p_tr.add_argument("--preview", action="store_true", help="Only output formalization & round-trip check")
    p_tr.add_argument("--no-lean4", action="store_true", help="Skip Lean 4 verification pass")
    p_tr.add_argument("--record", action="store_true", help="Persist problem/theorem into memory DB")
    p_tr.set_defaults(func=cmd_translate)

    p_lp = sub.add_parser("lean-prove", help="Autonomously prove a bare Lean 4 theorem target via iterative tactic search")
    p_lp.add_argument("code_or_file", help="Lean 4 theorem declaration or .lean file path")
    p_lp.add_argument("--record", action="store_true")
    p_lp.set_defaults(func=cmd_lean_prove)

    p_bm = sub.add_parser("benchmark", help="Run held-out AMC/AIME word & MiniF2F-style Lean 4 benchmark")
    p_bm.add_argument("--word-only", action="store_true")
    p_bm.add_argument("--no-lean4", action="store_true")
    p_bm.add_argument("--record", action="store_true")
    p_bm.set_defaults(func=cmd_benchmark)

    p_da = sub.add_parser("discovery-audit", help="Run conjecture novelty audit & blind MiniF2F/PutnamBench Pass-1 vs Pass-2 ablation")
    p_da.add_argument("--novelty-only", action="store_true", help="Only run DB novelty & attribution audit without running Lean benchmark")
    p_da.add_argument("--no-ablation", action="store_true", help="Skip Pass-2-only ablation pass")
    p_da.add_argument("--max-items", type=int, default=0, help="Evaluate at most N blind benchmark items (0 = all 16)")
    p_da.add_argument("--timeout", type=float, default=45.0, help="Per-theorem Lean timeout in seconds")
    p_da.set_defaults(func=cmd_discovery_audit)

    p_ex = sub.add_parser("export-llm", help="Export SFT/DPO theorem JSONL, Ollama Modelfile, and LoRA starter script")
    p_ex.add_argument("--out-dir", default="data/finetune")
    p_ex.set_defaults(func=cmd_export_llm)

    p_de = sub.add_parser("distill-export", help="Build 4-task student distillation dataset, GPU LoRA+GGUF trainer, and Ollama Modelfile")
    p_de.add_argument("--out-dir", default="data/finetune/distill")
    p_de.add_argument("--preset", choices=["1.5b", "7b"], default="1.5b", help="Student size preset (`1.5b` CPU daily driver or `7b` deeper Solidity/Lean model)")
    p_de.add_argument("--base-hf", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    p_de.add_argument("--ollama-name", default="mathwhiz-distill:1.5b")
    p_de.add_argument("--max-len", type=int, default=0, help="Override training sequence length (default 1536 for 1.5B, 2048 for 7B)")
    p_de.add_argument("--max-tactics", type=int, default=1500, help="Target Lean tactic SFT cap (Lesson v2 default 1500)")
    p_de.add_argument("--max-defi", type=int, default=650, help="Target DeFi audit SFT cap (Lesson v2 default 650)")
    p_de.add_argument("--dpo-max-pairs", type=int, default=4000, help="Max DPO pairs trained in trainer script (Lesson v2 default 4000)")
    p_de.add_argument("--teacher-model", default="", help="Optional larger local Ollama model to paraphrase prose problems")
    p_de.add_argument("--paraphrases", type=int, default=0, help="Number of teacher paraphrases to synthesize & verify")
    p_de.set_defaults(func=cmd_distill_export)

    p_dv = sub.add_parser("distill-eval", help="Smoke-test an Ollama distilled model on Translator, Lean Tactic & Conjecture JSON")
    p_dv.add_argument("--url", default="", help="Ollama base URL (defaults to MATH_WHIZ_LLM_URL)")
    p_dv.add_argument("--model", default="", help="Ollama model name (defaults to MATH_WHIZ_LLM_MODEL)")
    p_dv.set_defaults(func=cmd_distill_eval)

    p_s8r = sub.add_parser("stage8-roadmap", help="Inspect Layer 8 curriculum tracks & backlog, or drill a batch")
    p_s8r.add_argument("--load-stage9", action="store_true", help="Enqueue Stage 9 graduate Millennium machinery, bounded open Erdős & competition packs")
    p_s8r.add_argument("--load-geometry", action="store_true", help="Enqueue Euclidean, Metric & 2D Coordinate Geometry Curriculum v6")
    p_s8r.add_argument("--load-geometry-v7", action="store_true", help="Enqueue Advanced Euclidean Geometry Curriculum v7 (Ptolemy, Inversion, Tangency, Similarity, Nine-Point Circle)")
    p_s8r.add_argument("--load-defi", action="store_true", help="Enqueue DeFi Smart-Contract Invariants v1 (mulDiv, AMM x*y>=k, Fee/Vault/Health safety)")
    p_s8r.add_argument("--load-competitions", action="store_true", help="Enqueue verified MiniF2F + Compfiles + PutnamBench competition mix")
    p_s8r.add_argument("--refresh-competitions", action="store_true", help="Re-extract & validate MiniF2F + Compfiles + PutnamBench against Mathlib v4.36.0 before loading")
    p_s8r.add_argument("--comp-limit", type=int, default=0, help="Optional max competition problems to enqueue (0 = all)")
    p_s8r.add_argument("--drill", type=int, default=0, help="Run N queued Stage 8 drill targets")
    p_s8r.add_argument("--rotate-tracks", action="store_true", help="Interleave queue tracks round-robin so Geometry runs alongside Comp Mix")
    p_s8r.add_argument("--no-lean4", action="store_true")
    p_s8r.set_defaults(func=cmd_stage8_roadmap)

    p_s8e = sub.add_parser("stage8-exam", help="Run honest Stage 8 Readiness Exam (Lean4, Traps, Translator, LLM audit)")
    p_s8e.add_argument("--no-lean4", action="store_true")
    p_s8e.add_argument("--record", action="store_true", help="Persist readiness tier into curriculum_state")
    p_s8e.set_defaults(func=cmd_stage8_exam)

    p_s8a = sub.add_parser("stage8-add", help="Enqueue external Lean 4 theorem targets or a .lean file into Stage 8 queue")
    p_s8a.add_argument("code_or_file", help="Lean 4 theorem text or path to .lean file")
    p_s8a.add_argument("--title", default="External Open")
    p_s8a.add_argument("--domain", default="open_research")
    p_s8a.add_argument("--track", default="open_conjecture_queue")
    p_s8a.add_argument("--difficulty", type=int, default=4)
    p_s8a.add_argument("--open", action="store_true", help="Mark as external open conjecture (default unless --curriculum-only)")
    p_s8a.add_argument("--curriculum-only", action="store_true", help="Mark as practice drill instead of Stage 8 open conjecture")
    p_s8a.add_argument("--prove-now", action="store_true", help="Immediately attack enqueued target(s) in Lean 4")
    p_s8a.set_defaults(func=cmd_stage8_add)

    p_s8g = sub.add_parser("stage8-generate", help="Synthesize & falsify-screen novel Stage 8 practice conjectures")
    p_s8g.add_argument("--count", type=int, default=4)
    p_s8g.add_argument("--no-llm", action="store_true")
    p_s8g.add_argument("--prove-now", action="store_true")
    p_s8g.set_defaults(func=cmd_stage8_generate)

    p_league = sub.add_parser("league", help="Run daily multi-bot competition & Critic debate")
    p_league.add_argument("--challenges", type=int, default=4)
    p_league.add_argument("--max-cycles", type=int, default=12)
    p_league.add_argument("--learn", action="store_true", help="Ingest winning traces and run Sleep fine-tune")
    p_league.add_argument("--epochs", type=int, default=8)
    p_league.set_defaults(func=cmd_league)

    p_web = sub.add_parser("web", help="Launch mobile-friendly Game UI, Auto-Pilot & League API")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8765)
    p_web.add_argument("--token", default=None, help="Optional access token for remote control routes")
    p_web.add_argument("--workers", type=int, default=2, help="Initial parallel workers (default 2)")
    p_web.add_argument("--paused", action="store_true", help="Start with Auto-Pilot paused")
    p_web.add_argument("--no-engine", action="store_true", help="Serve API/UI without background loop")
    p_web.set_defaults(func=cmd_web)

    p_ps = sub.add_parser("peer-sync", help="Two-way LAN & Tailscale knowledge + neural checkpoint sync with peer PCs")
    p_ps.add_argument("--peer", action="append", default=[], help="Peer URL, e.g. http://192.168.1.208:8765 or http://100.x.x.x:8765")
    p_ps.add_argument("--token", default=None, help="Shared access token (MATH_WHIZ_TOKEN)")
    p_ps.add_argument("--port", type=int, default=8765, help="Discovery HTTP port (default 8765)")
    p_ps.add_argument("--timeout", type=float, default=1.2, help="UDP discovery listen timeout")
    p_ps.add_argument("--no-discovery", action="store_true", help="Only sync explicitly configured peers")
    p_ps.add_argument("--no-brain", action="store_true", help="Sync DB knowledge only without checkpoint transfer")
    p_ps.add_argument("--show", action="store_true", help="Print local node identity, Tailscale status, and discovered peers")
    p_ps.set_defaults(func=cmd_peer_sync)

    p_pvp = sub.add_parser("pvp-round", help="Seed today's 3-division PvP challenges & enter Host SER5 champion")
    p_pvp.add_argument("--no-lean4", action="store_true")
    p_pvp.set_defaults(func=cmd_pvp_round)

    p_kit = sub.add_parser("export-starter-kit", help="Export downloadable Challenger Starter Kit folder")
    p_kit.add_argument("out_dir", nargs="?", default="challenger_starter_kit", help="Destination folder")
    p_kit.add_argument("--server-url", default="http://127.0.0.1:8765")
    p_kit.set_defaults(func=cmd_export_starter_kit)

    p_gb = sub.add_parser("geometry-battery", help="Run 5-pillar Geometry Mastery & Discovery battery")
    p_gb.add_argument("--count", type=int, default=3)
    p_gb.add_argument("--no-lean4", action="store_true")
    p_gb.set_defaults(func=cmd_geometry_battery)

    p_ob = sub.add_parser("olympiad-battery", help="Run Olympiad cross-domain battery & sync SFT/DPO bundles")
    p_ob.add_argument("--count", type=int, default=3)
    p_ob.add_argument("--no-lean4", action="store_true")
    p_ob.add_argument("--no-distill", action="store_true")
    p_ob.set_defaults(func=cmd_olympiad_battery)

    p_dbat = sub.add_parser("defi-battery", help="Run 4-pillar DeFi Z3 Bounty & Formal Invariant training battery")
    p_dbat.add_argument("--count", type=int, default=3)
    p_dbat.add_argument("--no-lean4", action="store_true")
    p_dbat.add_argument("--no-distill", action="store_true")
    p_dbat.set_defaults(func=cmd_defi_battery)

    p_daud = sub.add_parser("defi-audit", help="Scan a Solidity file, repo folder, or code snippet for Z3-verified math bugs & generate Foundry PoCs")
    p_daud.add_argument("target", help="Path to .sol file, contest repo folder, or Solidity snippet")
    p_daud.add_argument("--include-tests", action="store_true")
    p_daud.add_argument("--slither", action="store_true", help="Run Slither AST/dataflow detectors")
    p_daud.add_argument("--verify-forge", action="store_true", help="Synthesize and execute Foundry `forge test` PoCs against repo targets")
    p_daud.add_argument("--max-targets", type=int, default=3, help="Max target contracts to attempt Forge PoC synthesis on")
    p_daud.add_argument("--poc-dir", default="", help="Optional folder to write generated Foundry *.t.sol PoCs")
    p_daud.add_argument("--out-json", default="", help="Optional JSON report path")
    p_daud.add_argument("--notify", action="store_true", help="Force alert dispatch even on inline snippets")
    p_daud.add_argument("--no-notify", action="store_true", help="Suppress alert dispatch for this scan")
    p_daud.set_defaults(func=cmd_defi_audit)

    p_dt = sub.add_parser("defi-tools", help="Show installed Forge/Solc/Slither tools and watched bounty repos")
    p_dt.set_defaults(func=cmd_defi_tools)

    p_bc = sub.add_parser("bounty-clone", help="Clone or update a contest/bounty GitHub repository into data/bounty_repos")
    p_bc.add_argument("repo_url", help="GitHub/Git repository URL or local folder")
    p_bc.add_argument("--name", default="", help="Optional local folder name")
    p_bc.add_argument("--branch", default="", help="Optional git branch/tag")
    p_bc.add_argument("--scope-file", default="", help="Optional path to contest scope file list")
    p_bc.add_argument("--watch-dir", default="", help="Override bounty watch root folder")
    p_bc.add_argument("--no-submodules", action="store_true")
    p_bc.add_argument("--no-build", action="store_true")
    p_bc.set_defaults(func=cmd_bounty_clone)

    p_bm = sub.add_parser("bounty-mode", help="Enable or inspect AutoPilot Bounty Focus Mode")
    p_bm.add_argument("state", nargs="?", choices=["status", "on", "off"], default="status")
    p_bm.set_defaults(func=cmd_bounty_mode)

    p_bcat = sub.add_parser("bounty-catalog", help="List live open Cantina & Sherlock smart-contract bounties/contests")
    p_bcat.add_argument("--limit", type=int, default=20)
    p_bcat.set_defaults(func=cmd_bounty_catalog)

    p_bsync = sub.add_parser("bounty-sync", help="Automatically clone live smart-contract bounty repos into data/bounty_repos")
    p_bsync.add_argument("--max-repos", type=int, default=3)
    p_bsync.add_argument("--min-pot", type=float, default=10000.0)
    p_bsync.add_argument("--max-pot", type=float, default=500000.0)
    p_bsync.add_argument("--watch-dir", default="")
    p_bsync.add_argument("--verify-build", action="store_true")
    p_bsync.set_defaults(func=cmd_bounty_sync)

    p_al = sub.add_parser("alerts", help="Show or acknowledge money-worthy DeFi exploit & Open Conjecture alerts")
    p_al.add_argument("--limit", type=int, default=25)
    p_al.add_argument("--unread-only", action="store_true")
    p_al.add_argument("--ack-all", action="store_true")
    p_al.set_defaults(func=cmd_alerts)

    p_nc = sub.add_parser("notify-config", help="Configure phone push (ntfy.sh), Windows Toast, and watched bounty folder")
    p_nc.add_argument("--ntfy-topic", default=None, help="Secret ntfy.sh topic name for free phone push alerts")
    p_nc.add_argument("--ntfy-url", default=None, help="ntfy base URL (default https://ntfy.sh)")
    p_nc.add_argument("--watch-dir", default=None, help="Local folder of cloned contest repos to auto-scan")
    p_nc.add_argument("--min-severity", choices=["High", "Medium"], default=None)
    p_nc.add_argument("--enable-toast", action="store_true")
    p_nc.add_argument("--disable-toast", action="store_true")
    p_nc.add_argument("--frontier-only", action="store_true", help="Alert only on Frontier/Millennium/Stage 9 math discoveries")
    p_nc.add_argument("--all-money-alerts", action="store_true", help="Re-enable DeFi bounty & competition alerts")
    p_nc.set_defaults(func=cmd_notify_config)

    p_nt = sub.add_parser("notify-test", help="Send a live test notification across Web UI, ntfy phone push, and Windows Toast")
    p_nt.set_defaults(func=cmd_notify_test)

    p_bs = sub.add_parser("bounty-scan", help="Scan new/changed .sol files & repos in the watched bounty directory (Slither + Z3 + Forge)")
    p_bs.add_argument("--watch-dir", default="", help="Override watched bounty repos directory")
    p_bs.add_argument("--force", action="store_true", help="Re-audit unchanged files/repos too")
    p_bs.add_argument("--no-deep", action="store_true", help="Skip Slither/Forge execution verification for quick Z3 pass only")
    p_bs.set_defaults(func=cmd_bounty_scan)

    p_pa = sub.add_parser("pre-audit", help="Generate client-ready Markdown/HTML Pre-Audit report and Foundry InvariantPreAudit.t.sol")
    p_pa.add_argument("target", help="Path to Solidity repository or .sol contract file")
    p_pa.add_argument("--protocol", default="", help="Protocol name shown in the report header")
    p_pa.add_argument("--client", default="", help="Client/team name prepared for")
    p_pa.add_argument("--out-dir", default="", help="Optional output folder (defaults to data/pre_audits/<slug>)")
    p_pa.add_argument("--no-slither", action="store_true", help="Skip Slither subprocess step")
    p_pa.add_argument("--verify-forge", action="store_true", help="Attempt LLM/Forge concrete exploit verification on top targets")
    p_pa.add_argument("--no-fuzz", action="store_true", help="Generate InvariantPreAudit.t.sol without executing forge test")
    p_pa.set_defaults(func=cmd_pre_audit)

    return parser


def _load_cli_dotenv() -> None:
    if "PYTEST_CURRENT_TEST" in os.environ:
        return
    for cand in (Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"):
        if cand.is_file():
            for raw in cand.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            break


def main(argv: list[str] | None = None) -> int:
    _load_cli_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    finally:
        shutdown_sandbox_worker()


if __name__ == "__main__":
    sys.exit(main())
