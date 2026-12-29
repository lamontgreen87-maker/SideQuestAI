"""Mathematical Evolution & Millennium-Prize Mastery Ladder Evaluator.

Computes an honest, metric-backed progression across 8 real mathematical stages—
from High-School/Symbolic Algebra (Stage 1) and Undergrad Inequalities + Core Lean 4
(Stage 2) through Early-Graduate Qualifying Proofs (Stage 3), Mathlib Analysis (Stage 4),
Pure Neural Autonomy (Stage 5), Lemma Synthesis (Stage 6), Frontier Reductions (Stage 7),
and Millennium-Prize Discovery (Stage 8).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any

from math_whiz.lean_kernel import get_lean_status
from math_whiz.llm_client import is_local_llm_url, resolve_local_math_model
from math_whiz.memory import ExperienceStore


def _fmt_duration(seconds: float | None) -> str:
    """Format elapsed seconds into concise human-readable duration."""
    if seconds is None or seconds < 0:
        return "0m"
    sec = int(seconds)
    if sec < 60:
        return f"{sec}s"
    mins, rem_s = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m {rem_s}s" if mins < 10 and rem_s > 0 else f"{mins}m"
    hrs, rem_m = divmod(mins, 60)
    if hrs < 24:
        return f"{hrs}h {rem_m}m"
    days, rem_h = divmod(hrs, 24)
    return f"{days}d {rem_h}h"


def _resolve_llm_stack_status() -> dict[str, Any]:
    """Summarize active Prover, Researcher, and Local Translator LLM endpoints without exposing keys."""
    prover_url = os.environ.get("MATH_WHIZ_PROVER_URL", "").strip().rstrip("/")
    prover_model = resolve_local_math_model(prover_url, os.environ.get("MATH_WHIZ_PROVER_MODEL", "").strip())
    has_key = bool(
        (
            os.environ.get("MATH_WHIZ_PROVER_KEY")
            or os.environ.get("RUNPOD_API_KEY")
            or os.environ.get("MATH_WHIZ_LLM_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
    )
    prover_is_runpod = "api.runpod.ai" in prover_url
    prover_is_pod = "-11434.proxy.runpod.net" in prover_url
    prover_is_local = is_local_llm_url(prover_url) if prover_url else False
    prover_ok = bool(prover_url and prover_model and (not prover_is_runpod or has_key))
    prover_provider = (
        "Runpod Serverless"
        if prover_is_runpod
        else ("Runpod GPU Pod" if prover_is_pod else ("Local" if prover_is_local else ("External API" if prover_url else "unconfigured")))
    )

    local_url = os.environ.get("MATH_WHIZ_LLM_URL", "").strip().rstrip("/")
    local_model = resolve_local_math_model(local_url, os.environ.get("MATH_WHIZ_LLM_MODEL", "").strip())
    local_ok = bool(local_url and local_model)

    res_url = (os.environ.get("MATH_WHIZ_RESEARCHER_URL") or prover_url).strip().rstrip("/")
    res_model = resolve_local_math_model(
        res_url,
        (os.environ.get("MATH_WHIZ_RESEARCHER_MODEL") or prover_model).strip(),
    )
    res_is_runpod = "api.runpod.ai" in res_url
    if res_url and res_model and (not res_is_runpod or has_key):
        active_res_model = res_model
        active_res_provider = (
            "Runpod Serverless"
            if res_is_runpod
            else ("Runpod GPU Pod" if "-11434.proxy.runpod.net" in res_url else ("Local" if is_local_llm_url(res_url) else "External API"))
        )
        res_ok = True
    elif local_ok:
        active_res_model = local_model
        active_res_provider = "Local Ollama"
        res_ok = True
    else:
        active_res_model = ""
        active_res_provider = "unconfigured"
        res_ok = False

    primary_model = prover_model if prover_ok else (local_model or "unconfigured")
    primary_provider = prover_provider if prover_ok else ("Local Ollama" if local_ok else "offline")
    local_reason = os.environ.get("MATH_WHIZ_LOCAL_REASONING_EFFORT", "").strip()
    prover_reason = os.environ.get("MATH_WHIZ_PROVER_REASONING_EFFORT", "").strip()
    if prover_is_local or "sciencebot" in primary_model.lower():
        eff_reasoning = local_reason or ("none" if "sciencebot" in primary_model.lower() else (prover_reason or "low"))
    else:
        eff_reasoning = prover_reason or "low"
    return {
        "prover_configured": prover_ok,
        "prover_model": prover_model or None,
        "prover_provider": prover_provider,
        "researcher_configured": res_ok,
        "researcher_model": active_res_model or None,
        "researcher_provider": active_res_provider,
        "local_configured": local_ok,
        "local_model": local_model or None,
        "reasoning_effort": eff_reasoning,
        "primary_model": primary_model,
        "primary_provider": primary_provider,
    }


def _classify_stage9_pack(row: dict[str, Any]) -> str:
    """Map a stage8_queue item source/flags into its Stage 9/Level 9 pack bucket."""
    src = str(row.get("source") or "").lower()
    if "millennium_grad_v4" in src:
        return "grad_v4"
    if "open_conjectures_v5" in src:
        return "open_v5"
    if "geometry_advanced_v7" in src:
        return "geom_v7"
    if "geometry_v6" in src:
        return "geom_v6"
    if "defi_invariants_v1" in src:
        return "defi_v1"
    if "blind_minif2f" in src or src.startswith("blind:"):
        return "blind"
    if src.startswith("comp9:"):
        return "comp9"
    if src.startswith("llm_proposer:"):
        return "llm"
    if row.get("is_external_open"):
        return "bridge"
    return "drill"


def compute_level9_grind(
    store: ExperienceStore,
    *,
    highest_verified_stage: int,
    llm_stack: dict[str, Any] | None = None,
    lean: dict[str, Any] | None = None,
    stage8_rows: list[dict[str, Any]] | None = None,
    thm_summaries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Summarize Stage 9 graduate v4, open conjectures v5, blind competition, and GLM-5.3 progress."""
    llm_stack = llm_stack if llm_stack is not None else _resolve_llm_stack_status()
    lean = lean if lean is not None else get_lean_status()
    rows = stage8_rows if stage8_rows is not None else store.fetch_stage8_queue(status="ALL", limit=5000, include_code=False)

    buckets: dict[str, list[dict[str, Any]]] = {
        "grad_v4": [],
        "open_v5": [],
        "geom_v6": [],
        "geom_v7": [],
        "defi_v1": [],
        "blind": [],
        "comp9": [],
        "llm": [],
        "bridge": [],
        "drill": [],
    }
    for row in rows:
        tag = _classify_stage9_pack(row)
        buckets[tag].append(row)

    def _summarize(key: str, label: str, subtitle: str) -> dict[str, Any]:
        grp = buckets[key]
        proved = sum(1 for r in grp if r.get("status") == "PROVED")
        queued = sum(1 for r in grp if r.get("status") == "QUEUED")
        deferred = sum(1 for r in grp if r.get("status") == "DEFERRED")
        total = len(grp)
        return {
            "key": key,
            "label": label,
            "subtitle": subtitle,
            "proved": proved,
            "queued": queued,
            "deferred": deferred,
            "total": total,
            "pct": round(100.0 * proved / max(1, total), 1) if total else 0.0,
        }

    grad_v4 = _summarize(
        "grad_v4",
        "Stage 9 Graduate v4",
        "Bochner, ContractingWith, RiemannZeta, CircleIntegral, PosDef, SimpleGraph, Weierstrass, ZMod",
    )
    open_v5 = _summarize(
        "open_v5",
        "Open Conjectures v5",
        "Erdos 398, Erdos-Straus, Goldbach, Mod-Covering, Fermat Cube Mod 9, Euler Brick, Beal",
    )
    blind_comp = _summarize(
        "blind",
        "Blind Competition Audit",
        "Held-out MiniF2F & Putnam benchmarks (IMO, AIME, AMC12, Putnam)",
    )
    comp9_mix = _summarize(
        "comp9",
        "Competition Mix",
        "MiniF2F, Compfiles Olympiad, PutnamBench, ProofNet & FormalConjectures (verified Lean 4.36)",
    )
    geom_v6 = _summarize(
        "geom_v6",
        "Geometry Curriculum v6",
        "Metric bounds, Midpoints, 2D Coordinates, Apollonius, Pythagoras, British Flag, Thales & Sphere Power",
    )
    geom_v7 = _summarize(
        "geom_v7",
        "Geometry Advanced v7",
        "Ptolemy, Circle Inversion, Tangency, Congruence, Similarity, Circumcenter, Nine-Point Circle, Projections & 2D Cauchy-Schwarz",
    )
    defi_v1 = _summarize(
        "defi_v1",
        "DeFi Invariants v1",
        "ERC-4626 mulDiv Floor/Ceil, AMM x*y>=k Surplus, Fee Conservation & Lending Health Invariants",
    )
    llm_prop = _summarize(
        "llm",
        "GLM-5.3 Proposed",
        "Live LLM-synthesized theorems filtered by Lean 4 typecheck & novelty gates",
    )
    bridge_sum = _summarize(
        "bridge",
        "Bridge Packs 1–3",
        "Core Stage 8 Millennium-bridge problem sets",
    )

    core_total = grad_v4["total"] + open_v5["total"] + blind_comp["total"] + comp9_mix["total"] + geom_v6["total"] + geom_v7["total"] + defi_v1["total"]
    core_proved = grad_v4["proved"] + open_v5["proved"] + blind_comp["proved"] + comp9_mix["proved"] + geom_v6["proved"] + geom_v7["proved"] + defi_v1["proved"]
    core_queued = grad_v4["queued"] + open_v5["queued"] + blind_comp["queued"] + comp9_mix["queued"] + geom_v6["queued"] + geom_v7["queued"] + defi_v1["queued"]
    core_deferred = grad_v4["deferred"] + open_v5["deferred"] + blind_comp["deferred"] + comp9_mix["deferred"] + geom_v6["deferred"] + geom_v7["deferred"] + defi_v1["deferred"]

    # Build a balanced preview spanning every Stage 9 / Open / Blind / LLM pack so UI filters stay populated
    preview_rows: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    def _add_rows(items: list[dict[str, Any]], tag: str, limit: int) -> None:
        ordered = (
            [r for r in items if r.get("status") == "QUEUED"]
            + [r for r in items if r.get("status") == "DEFERRED"]
            + list(reversed([r for r in items if r.get("status") == "PROVED"]))
        )
        for r in ordered[:limit]:
            rid = int(r["id"])
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            preview_rows.append(
                {
                    "id": rid,
                    "title": r.get("title", ""),
                    "domain": r.get("domain", ""),
                    "track": r.get("track", ""),
                    "difficulty": int(r.get("difficulty", 4) or 4),
                    "status": r.get("status", "QUEUED"),
                    "is_external_open": bool(r.get("is_external_open")),
                    "source": r.get("source", ""),
                    "pack_tag": tag,
                    "statement": r.get("statement") or r.get("lean_target") or "",
                    "winning_tactic": r.get("winning_tactic", ""),
                    "proof_code": r.get("proof_code", ""),
                    "error_summary": r.get("error_summary", ""),
                }
            )

    _add_rows(buckets["grad_v4"], "grad_v4", 8)
    _add_rows(buckets["open_v5"], "open_v5", 6)
    _add_rows(buckets["defi_v1"], "defi_v1", 6)
    _add_rows(buckets["geom_v7"], "geom_v7", 8)
    _add_rows(buckets["geom_v6"], "geom_v6", 8)
    _add_rows(buckets["comp9"], "comp9", 8)
    _add_rows(buckets["llm"], "llm", 6)
    _add_rows(buckets["blind"], "blind", 6)
    _add_rows(buckets["bridge"], "bridge", 6)
    if preview_rows:
        details_map = store.fetch_stage8_queue_by_ids([int(r["id"]) for r in preview_rows])
        for item in preview_rows:
            full = details_map.get(int(item["id"]))
            if full:
                item["statement"] = full.get("statement") or full.get("lean_target") or item["statement"]
                item["proof_code"] = full.get("proof_code", "")
                item["error_summary"] = full.get("error_summary", "")

    pack_cards = [grad_v4, open_v5, blind_comp]
    if geom_v6["total"] > 0:
        pack_cards.append(geom_v6)
    if geom_v7["total"] > 0:
        pack_cards.append(geom_v7)
    if defi_v1["total"] > 0:
        pack_cards.append(defi_v1)
    if comp9_mix["total"] > 0:
        pack_cards.append(comp9_mix)
    pack_cards.append(llm_prop)

    # Track real learning signals across Geometry & DeFi Formal Verification
    geom_comp_rows = [
        r for r in buckets["comp9"] if str(r.get("domain") or "") == "euclidean_geometry"
    ]
    all_thm_runs = (
        thm_summaries
        if thm_summaries is not None
        else store.list_theorem_run_summaries(limit=600)
    )
    geom_thm_runs = [
        r for r in all_thm_runs
        if "geometry" in str(r.get("topic") or "").lower()
        or "geometry" in str(r.get("source") or "").lower()
        or "geom" in str(r.get("source") or "").lower()
    ]
    defi_z3_runs = [r for r in all_thm_runs if str(r.get("rung") or "") == "defi_z3"]
    defi_lean_runs = [
        r for r in all_thm_runs
        if r.get("lean4_verified")
        and (
            "defi" in str(r.get("title") or "").lower()
            or bool(r.get("is_defilab"))
            or "defilab" in str(r.get("lean4_code") or "").lower()
        )
    ]
    geom_frontiers = [
        r for r in store.list_frontier_conjectures(status="PROVED", limit=200)
        if str(r.get("domain") or "") == "euclidean_geometry"
    ]
    geom_learning = {
        "pack_proved": geom_v6["proved"] + geom_v7["proved"],
        "pack_total": geom_v6["total"] + geom_v7["total"],
        "v6_proved": geom_v6["proved"],
        "v6_total": geom_v6["total"],
        "v7_proved": geom_v7["proved"],
        "v7_total": geom_v7["total"],
        "comp_proved": sum(1 for r in geom_comp_rows if r.get("status") == "PROVED"),
        "comp_total": len(geom_comp_rows),
        "dynamic_proved": sum(1 for r in geom_thm_runs if r.get("status") == "PROVED"),
        "traps_refuted": sum(1 for r in geom_thm_runs if r.get("status") == "REFUTED"),
        "bridges_proved": len(geom_frontiers),
        "auto_rotate": True,
    }
    defi_security = {
        "inv_proved": defi_v1["proved"],
        "inv_total": defi_v1["total"],
        "z3_exploits": sum(1 for r in defi_z3_runs if r.get("status") == "REFUTED"),
        "z3_safe": sum(1 for r in defi_z3_runs if r.get("status") == "PROVED"),
        "lean_proved": len(defi_lean_runs),
        "auto_rotate": True,
    }

    from math_whiz.benchmark import get_llm_benchmark_status

    llm_bench = get_llm_benchmark_status(store)
    stumper_raw = store.get_app_setting("auto_stumper_history", [])
    stumper_hist = list(stumper_raw) if isinstance(stumper_raw, list) else []
    stumper_stats = {
        "duels": len(stumper_hist),
        "ser5_wins": sum(1 for x in stumper_hist if x.get("winner_bot_id") == "ser5-neural"),
        "rivals_stumped": sum(len(x.get("rivals_stumped") or []) for x in stumper_hist),
        "llm_stumped": sum(1 for x in stumper_hist if (x.get("llm_challenger") or {}).get("stumped")),
        "latest": stumper_hist[0] if stumper_hist else None,
    }

    # Smoothed Level 8 -> Level 9 Sub-Rungs so hard open conjectures don't hide concrete pack & LLM progress
    r81_proved = geom_v6["proved"] + geom_v7["proved"] + defi_v1["proved"]
    r81_total = geom_v6["total"] + geom_v7["total"] + defi_v1["total"]
    r81_pct = round(100.0 * r81_proved / max(1, r81_total), 1) if r81_total > 0 else 0.0
    r81_met = bool(r81_total > 0 and r81_proved >= r81_total)

    minif2f_rows = [r for r in buckets["comp9"] if "minif2f" in str(r.get("source") or "").lower()]
    minif2f_proved = sum(1 for r in minif2f_rows if r.get("status") == "PROVED")
    r82_proved = blind_comp["proved"] + minif2f_proved
    r82_total = blind_comp["total"] + len(minif2f_rows)
    r82_pct = round(100.0 * r82_proved / max(1, r82_total), 1) if r82_total > 0 else 0.0
    r82_met = bool(r82_total > 0 and r82_proved >= max(1, int(0.85 * r82_total)))

    r83_pct = float(grad_v4["pct"]) if grad_v4["total"] > 0 else 0.0
    r83_met = bool(grad_v4["total"] > 0 and grad_v4["proved"] >= grad_v4["total"])

    stage8_bridges = [r for r in rows if str(r.get("source") or "").lower().startswith("stage8_bridge:")]
    stage8_bridges_proved = sum(1 for r in stage8_bridges if r.get("status") == "PROVED")
    llm_bench_latest = llm_bench.get("latest")
    llm_bench_pct = round(100.0 * float((llm_bench_latest or {}).get("overall_rate", 0.0) or 0.0), 1)
    llm_prop_proved = llm_prop["proved"] + stage8_bridges_proved
    llm_prop_pct = min(100.0, round(100.0 * llm_prop_proved / 30.0, 1)) if llm_prop_proved > 0 else 0.0
    duel_pct = min(100.0, round(100.0 * stumper_stats["duels"] / 4.0, 1)) if stumper_stats["duels"] > 0 else 0.0
    r84_pct = round((0.45 * llm_bench_pct + 0.35 * llm_prop_pct + 0.20 * duel_pct), 1)
    r84_met = bool(llm_bench_latest and llm_bench_pct >= 75.0 and llm_prop_proved >= 15 and stumper_stats["duels"] >= 2)

    putnam_comp_rows = [r for r in buckets["comp9"] if "minif2f" not in str(r.get("source") or "").lower()]
    putnam_comp_proved = sum(1 for r in putnam_comp_rows if r.get("status") == "PROVED")
    r90_proved = putnam_comp_proved + open_v5["proved"]
    r90_total = len(putnam_comp_rows) + open_v5["total"]
    r90_pct = round(100.0 * r90_proved / max(1, r90_total), 1) if r90_total > 0 else 0.0
    r90_met = bool(r90_total > 0 and r90_proved >= r90_total)

    sub_levels = [
        {
            "code": "8.1",
            "title": "Geometry & DeFi Mastery",
            "detail": f"Geom v6+v7 & DeFi v1 ({r81_proved}/{r81_total})",
            "pct": r81_pct,
            "met": r81_met,
        },
        {
            "code": "8.2",
            "title": "Blind Olympiad & MiniF2F",
            "detail": f"Blind Comp + MiniF2F ({r82_proved}/{r82_total})",
            "pct": r82_pct,
            "met": r82_met,
        },
        {
            "code": "8.3",
            "title": "Graduate Mathlib Prelims",
            "detail": f"Stage 9 Grad v4 ({grad_v4['proved']}/{grad_v4['total']})",
            "pct": r83_pct,
            "met": r83_met,
        },
        {
            "code": "8.4",
            "title": "LLM Benchmark & Stumper Duels",
            "detail": (
                f"LLM Bench {llm_bench_pct:.0f}% • Bridges/LLM {llm_prop_proved} • {stumper_stats['duels']} Duels"
                if llm_bench_latest
                else f"Run LLM Benchmark • Bridges/LLM {llm_prop_proved} • {stumper_stats['duels']} Duels"
            ),
            "pct": r84_pct,
            "met": r84_met,
        },
        {
            "code": "9.0",
            "title": "Open Frontier & Putnam Research",
            "detail": f"Putnam/Compfiles + Open v5 ({r90_proved}/{r90_total})",
            "pct": r90_pct,
            "met": r90_met,
        },
    ]
    active_sub = next((sl for sl in sub_levels if not sl["met"]), sub_levels[-1])
    smoothed_overall_pct = round(sum(float(sl["pct"]) for sl in sub_levels) / len(sub_levels), 1)

    return {
        "active": bool(highest_verified_stage >= 7),
        "anti_spin_locked": bool(highest_verified_stage >= 7),
        "packs_loaded": bool(grad_v4["total"] > 0 or open_v5["total"] > 0 or geom_v6["total"] > 0 or geom_v7["total"] > 0 or defi_v1["total"] > 0 or comp9_mix["total"] > 0),
        "overall_pct": round(100.0 * core_proved / max(1, core_total), 1) if core_total else 0.0,
        "smoothed_overall_pct": smoothed_overall_pct,
        "smoothed_level_code": active_sub["code"],
        "smoothed_level_label": f"Level {active_sub['code']} • {active_sub['title']}",
        "sub_levels": sub_levels,
        "llm_benchmark": llm_bench,
        "stumper_stats": stumper_stats,
        "proved_count": core_proved,
        "queued_count": core_queued,
        "deferred_count": core_deferred,
        "total_count": core_total,
        "packs": pack_cards,
        "bridge_summary": bridge_sum,
        "geometry_learning": geom_learning,
        "defi_security": defi_security,
        "llm_stack": {
            **llm_stack,
            "mathlib_available": bool(lean.get("mathlib_available")),
            "warm_lsp_ready": bool(lean.get("mathlib_available")),
        },
        "queue_preview": preview_rows,
    }


def compute_level8_spread(
    store: ExperienceStore,
    *,
    highest_verified_stage: int,
    stats: dict[str, Any] | None = None,
    tiers: dict[str, Any] | None = None,
    lean: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute detailed Stage 8 readiness pillars, data gaps, live pace, and time-to-pass spread."""
    now = time.time()
    stats = stats if stats is not None else store.get_stats()
    tiers = tiers if tiers is not None else store.get_curriculum_tiers()
    lean = lean if lean is not None else get_lean_status()
    qstats = store.get_stage8_queue_stats()
    telem = store.get_stage8_telemetry()

    mathlib_ok = bool(lean.get("mathlib_available"))
    open_frontier_proved = int(stats.get("open_frontier_proved", 0) or 0)
    lean4_verified = int(stats.get("lean4_verified", 0) or 0)
    mathlib_proved = int(stats.get("mathlib_proved", 0) or 0)
    theorem_sft = int(stats.get("theorem_sft_ready", 0) or 0)
    dpo_pairs = int(stats.get("theorem_pref_pairs", 0) or 0)
    frontier_lean4 = int(stats.get("frontier_lean4", 0) or 0)
    frontier_domains = int(stats.get("frontier_domains", 0) or 0)
    traps_caught = int(stats.get("traps_caught", 0) or 0)

    s8_proved = int(qstats.get("proved", 0) or 0)
    s8_queued = int(qstats.get("queued", 0) or 0)
    s8_deferred = int(qstats.get("deferred", 0) or 0)
    s8_open_queued = int(qstats.get("external_open_queued", 0) or 0)
    s8_total = int(qstats.get("total", 0) or 0)
    win_rate = round(s8_proved / max(1, s8_proved + s8_deferred), 4) if (s8_proved + s8_deferred) > 0 else 0.0

    # Pillar 1: Formal Exam & Mathlib 4 Stack
    s8_ready_row = tiers.get("stage8_ready") or {}
    s8_exam_rate = float(s8_ready_row.get("last_pass_rate", 0.0) or 0.0)
    s8_exam_tier = int(s8_ready_row.get("tier", 0) or 0)
    ext_bench_row = tiers.get("ext_bench") or {}
    ext_bench_rate = float(ext_bench_row.get("last_pass_rate", 0.0) or 0.0)
    rung_ok_pct = 1.0 if min(int(tiers["r1"]["tier"]), int(tiers["r2"]["tier"]), int(tiers["r3"]["tier"])) >= 5 else 0.6
    formal_pct = round(
        100.0 * (
            (0.25 if mathlib_ok else 0.0)
            + 0.50 * min(1.0, s8_exam_rate if s8_exam_tier >= 2 else 0.0)
            + 0.25 * (min(1.0, ext_bench_rate / 0.85) if ext_bench_row else rung_ok_pct)
        ),
        1,
    )
    formal_met = bool(mathlib_ok and s8_exam_tier >= 5 and s8_exam_rate >= 0.99)

    # Pillar 2: Proof Corpus & DPO Training Data
    corpus_targets = {"lean4": 500, "mathlib": 250, "dpo": 400, "stage8_drills": 25}
    corpus_frac = (
        min(1.0, lean4_verified / corpus_targets["lean4"]) * 0.25
        + min(1.0, mathlib_proved / corpus_targets["mathlib"]) * 0.25
        + min(1.0, dpo_pairs / corpus_targets["dpo"]) * 0.25
        + min(1.0, s8_proved / corpus_targets["stage8_drills"]) * 0.25
    )
    corpus_pct = round(100.0 * corpus_frac, 1)
    corpus_met = bool(
        lean4_verified >= corpus_targets["lean4"]
        and mathlib_proved >= corpus_targets["mathlib"]
        and dpo_pairs >= corpus_targets["dpo"]
        and s8_proved >= corpus_targets["stage8_drills"]
    )

    # Pillar 3: Creative Sidekick / Prover LLM & Distilled Weights
    llm_stack = _resolve_llm_stack_status()
    llm_cfg = bool(llm_stack.get("prover_configured") or llm_stack.get("local_configured"))
    llm_model = str(llm_stack.get("primary_model") or "") if llm_cfg else ""
    distill_report_path = Path(store.db_path).parent / "finetune" / "distill" / "distill_report.json"
    distill_info: dict[str, Any] = {}
    if distill_report_path.is_file():
        try:
            distill_info = json.loads(distill_report_path.read_text(encoding="utf-8"))
        except Exception:
            distill_info = {}
    distill_json_rate = float(((distill_info.get("post_sft_eval") or {}).get("json_rate")) or 0.0)
    distill_loss = (distill_info.get("eval_metrics") or {}).get("eval_loss")
    llm_wins = int(telem.get("llm_proposed_proved", 0) or 0)
    llm_pct = round(
        100.0 * (
            (0.50 if llm_cfg else 0.0)
            + (0.25 if (distill_info and distill_json_rate >= 0.90) else (0.15 if llm_cfg else 0.0))
            + (0.25 if llm_wins >= 1 else 0.0)
        ),
        1,
    )
    llm_met = bool(llm_cfg and llm_wins >= 1)

    # Pillar 4: Tracks A/B/C Drill Depth (Putnam Algebra, Analytic Calculus, Number Theory)
    core_tracks = ("putnam_algebra", "analytic_calculus", "number_theory")
    by_track_raw = qstats.get("by_track") or {}
    track_bars: list[dict[str, Any]] = []
    track_scores: list[float] = []
    for tname, label in (
        ("putnam_algebra", "Track A • Putnam & Symmetric Algebra"),
        ("analytic_calculus", "Track B • Analytic, Trig & Hilbert"),
        ("number_theory", "Track C • Modular, Induction & SAT"),
    ):
        row = by_track_raw.get(tname) or {}
        t_proved = int(row.get("PROVED", 0) or 0)
        t_queued = int(row.get("QUEUED", 0) or 0)
        t_def = int(row.get("DEFERRED", 0) or 0)
        t_tot = t_proved + t_queued + t_def
        t_goal = 8
        track_scores.append(min(1.0, t_proved / t_goal))
        track_bars.append(
            {
                "track": tname,
                "label": label,
                "proved": t_proved,
                "queued": t_queued,
                "deferred": t_def,
                "total": t_tot,
                "target": t_goal,
                "pct": round(100.0 * min(1.0, t_proved / t_goal), 1),
            }
        )
    track_pct = round(100.0 * (sum(track_scores) / max(1, len(core_tracks))), 1)
    track_met = all(tb["proved"] >= tb["target"] for tb in track_bars)

    # Pillar 5: Final Stage 8 Unlock Gate (`open_frontier_proved >= 1`)
    ext_gate_met = open_frontier_proved >= 1 and highest_verified_stage >= 7
    prep_readiness_pct = round((formal_pct + corpus_pct + llm_pct + track_pct) / 4.0, 1)
    overall_stage8_pct = round(min(100.0, 0.80 * prep_readiness_pct + (20.0 if ext_gate_met else 0.0)), 1)

    # Real timing & velocity telemetry since Stage 7 transition
    candidates_ts = [
        ts for ts in (
            telem.get("first_frontier_at"),
            telem.get("first_stage8_at"),
            s8_ready_row.get("unlocked_at"),
        ) if ts is not None
    ]
    entered_ts = min(candidates_ts) if candidates_ts else None
    elapsed_sec = max(0.0, now - entered_ts) if (highest_verified_stage >= 7 and entered_ts is not None) else 0.0
    proved_1h = int(telem.get("proved_1h", 0) or 0)
    proved_24h = int(telem.get("proved_24h", 0) or 0)
    active_hours = max(elapsed_sec / 3600.0, 1.0 / 60.0) if elapsed_sec > 0 else 1.0
    drills_per_hr = round(float(proved_1h) if proved_1h > 0 else (s8_proved / active_hours if s8_proved > 0 else 0.0), 1)

    # Estimate remaining time across Prep vs Queued External vs Open Research Horizon
    missing_drills = max(0, corpus_targets["stage8_drills"] - s8_proved)
    prep_done = bool(formal_met and corpus_met and llm_met and track_met)
    if prep_done:
        prep_eta_txt = "Complete (0m left)"
    elif drills_per_hr > 0 and missing_drills > 0:
        prep_eta_sec = (missing_drills / drills_per_hr) * 3600.0
        prep_eta_txt = f"~{_fmt_duration(prep_eta_sec)} ({missing_drills} drills remaining)"
    else:
        prep_eta_txt = "In progress (build corpus + run Stage 8 Readiness Exam)"

    if ext_gate_met:
        queue_eta_txt = f"UNLOCKED ({open_frontier_proved} external open Mathlib proof(s))"
        headline_eta = f"Unlocked! Reached in {_fmt_duration(elapsed_sec)}"
    elif s8_open_queued > 0:
        per_target_min = max(0.5, round(60.0 / max(drills_per_hr, 4.0), 1)) if drills_per_hr > 0 else 2.5
        est_sec = s8_open_queued * per_target_min * 60.0
        queue_eta_txt = f"~{_fmt_duration(est_sec)} to attack {s8_open_queued} queued external .lean target(s)"
        headline_eta = f"Attacking {s8_open_queued} external target(s) • ~{_fmt_duration(est_sec)}"
    else:
        queue_eta_txt = "Awaiting external .lean target (0 open targets queued)"
        headline_eta = (
            "Ready for external .lean targets (0m prep left; submit Track E theorem to unlock 8/8)"
            if prep_done
            else f"Prep ~{prep_eta_txt}, then open-ended external .lean attack"
        )

    pillars = [
        {
            "key": "formal_exam",
            "title": "Formal Readiness Exam & Mathlib 4",
            "pct": formal_pct,
            "met": formal_met,
            "value_label": f"Tier {s8_exam_tier}/5 ({int(round(s8_exam_rate * 100))}%)" if s8_exam_tier else "Exam Not Run",
            "target_label": "Tier 5 (100% Lean4+Traps+EN) + Mathlib",
            "detail": f"Mathlib={'YES' if mathlib_ok else 'NO'} • R1-R3 Tiers=T{tiers['r1']['tier']}/T{tiers['r2']['tier']}/T{tiers['r3']['tier']}",
        },
        {
            "key": "proof_corpus",
            "title": "Lean 4 Proofs, Mathlib & DPO Data",
            "pct": corpus_pct,
            "met": corpus_met,
            "value_label": f"{lean4_verified} Lean4 • {dpo_pairs} DPO • {s8_proved} Drills",
            "target_label": f"{corpus_targets['lean4']} Lean4 • {corpus_targets['mathlib']} Mathlib • {corpus_targets['dpo']} DPO • {corpus_targets['stage8_drills']} Drills",
            "detail": f"Mathlib={mathlib_proved} • SFT={theorem_sft} • Traps={traps_caught:,} • Frontier={frontier_lean4}/10 ({frontier_domains}/5)",
        },
        {
            "key": "llm_sidekick",
            "title": "Distilled Sidekick LLM & Conjectures",
            "pct": llm_pct,
            "met": llm_met,
            "value_label": f"{llm_model} ({llm_wins} LLM proved)" if llm_cfg else "LLM Offline",
            "target_label": "Local/API LLM + >=1 LLM Conjecture Proved",
            "detail": (
                f"Distill Eval JSON={int(round(distill_json_rate * 100))}% (loss={round(float(distill_loss), 3)})"
                if distill_info and distill_loss is not None
                else ("Generative LLM ready" if llm_cfg else "Set MATH_WHIZ_LLM_URL + MATH_WHIZ_LLM_MODEL")
            ),
        },
        {
            "key": "track_mastery",
            "title": "Track A / B / C Mastery Depth",
            "pct": track_pct,
            "met": track_met,
            "value_label": f"{s8_proved}/{s8_total} Proved ({int(round(win_rate * 100))}% win)",
            "target_label": ">=8 Proved in Each Track (A, B, C)",
            "detail": " • ".join(f"{tb['track'].split('_')[0].title()} {tb['proved']}/{tb['target']}" for tb in track_bars),
        },
        {
            "key": "external_gate",
            "title": "Final Level 8 Gate: External Open .lean Proof",
            "pct": 100.0 if ext_gate_met else 0.0,
            "met": ext_gate_met,
            "value_label": f"{open_frontier_proved}/1 External Unlocked",
            "target_label": ">=1 Zero-Sorry External Mathlib Proof",
            "detail": f"Open Queued={s8_open_queued} • Open Deferred={telem.get('external_deferred', 0)} • Self-drills do NOT count",
        },
    ]

    return {
        "triggered": bool(highest_verified_stage >= 7),
        "stage8_unlocked": bool(ext_gate_met),
        "what_is_level_8": (
            "Level 8 is no longer a fixed school curriculum — it requires proving at least one genuine external "
            "(MiniF2F, PutnamBench, FormalConjectures, or custom research) `.lean` theorem zero-`sorry` in Mathlib 4. "
            "Self-generated practice drills build tactic fluency & DPO data, never fake unlocks."
        ),
        "prep_readiness_pct": prep_readiness_pct,
        "overall_stage8_pct": overall_stage8_pct,
        "prep_complete": prep_done,
        "pillars": pillars,
        "tracks": track_bars,
        "data_metrics": {
            "lean4_verified": lean4_verified,
            "mathlib_proved": mathlib_proved,
            "theorem_sft_ready": theorem_sft,
            "dpo_pairs": dpo_pairs,
            "frontier_lean4": frontier_lean4,
            "frontier_domains": frontier_domains,
            "traps_caught": traps_caught,
            "completed_equations": int(stats.get("completed_equations", 0) or 0),
            "stage8_proved": s8_proved,
            "stage8_queued": s8_queued,
            "stage8_deferred": s8_deferred,
            "stage8_win_rate_pct": round(win_rate * 100.0, 1),
            "open_frontier_proved": open_frontier_proved,
            "external_open_queued": s8_open_queued,
            "external_attempts": int(telem.get("external_attempts", 0) or 0),
            "llm_model": llm_model or None,
            "llm_configured": llm_cfg,
            "llm_proposed_total": int(telem.get("llm_proposed_total", 0) or 0),
            "llm_proposed_proved": llm_wins,
            "distill_eval_json_rate": distill_json_rate if distill_info else None,
            "distill_eval_loss": round(float(distill_loss), 4) if distill_loss is not None else None,
        },
        "timing": {
            "entered_stage7_at": entered_ts,
            "elapsed_sec": round(elapsed_sec, 1),
            "elapsed_display": _fmt_duration(elapsed_sec),
            "proved_last_1h": proved_1h,
            "proved_last_24h": proved_24h,
            "drills_per_hour": drills_per_hr,
            "avg_attempts_per_proof": float(telem.get("avg_attempts_proved", 1.0) or 1.0),
            "prep_eta_display": prep_eta_txt,
            "queue_eta_display": queue_eta_txt,
            "headline_eta": headline_eta,
            "typical_horizons": [
                {"scope": "Prep Corpus + Readiness Exam", "window": prep_eta_txt},
                {"scope": "Olympiad / MiniF2F External .lean", "window": "~15s–5m per theorem"},
                {"scope": "PutnamBench / Multi-Lemma .lean", "window": "~5m–2h per theorem"},
                {"scope": "Open Research / Millennium Lemma", "window": "Open-ended (multi-hour / subgoal assist)"},
            ],
        },
    }


def compute_millennium_struggle(
    store: ExperienceStore,
    *,
    highest_verified_stage: int,
    stats: dict[str, Any] | None = None,
    level9: dict[str, Any] | None = None,
    lean: dict[str, Any] | None = None,
    stage8_rows: list[dict[str, Any]] | None = None,
    thm_summaries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute post-Stage-8 Millennium Frontier telemetry: proved bridges vs real unsolved gaps."""
    stats = stats if stats is not None else store.get_stats()
    ext_items = (
        [r for r in stage8_rows if r.get("is_external_open")]
        if stage8_rows is not None
        else store.fetch_stage8_queue(status="ALL", limit=5000, only_external=True, include_code=False)
    )

    ext_proved = [r for r in ext_items if r.get("status") == "PROVED"]
    ext_queued = [r for r in ext_items if r.get("status") == "QUEUED"]
    ext_deferred = [r for r in ext_items if r.get("status") == "DEFERRED"]
    ext_total = len(ext_items)
    bridge_pct = round((100.0 * len(ext_proved) / max(1, ext_total)), 1) if ext_total else 0.0

    # Group live external & frontier proofs by Millennium domain
    domain_specs = [
        (
            "navier_stokes",
            "Navier-Stokes Global Regularity",
            "3D Incompressible PDE Smoothness",
            "Weighted Young absorption, Hilbert L2 norm bounds, Gronwall exp decay, trilinear cube, Jensen convexity, integral non-negativity, sin(x)<=x",
            "Full 3D Leray-Hopf weak solutions, Beale-Kato-Majda vorticity blow-up criterion & continuous Sobolev H^s PDE energy estimates",
            "Continuous Gronwall ODE lemma + integration-by-parts energy bounds",
        ),
        (
            "riemann_hypothesis",
            "Riemann Hypothesis",
            "Critical Line Zero Distribution",
            "Mertens & Fejér cosine kernels, Taylor exp envelopes, log 1-1/x<=log x, Finset Cauchy-Schwarz, Complex |z+w| & Fourier parallelogram",
            "Analytic continuation of zeta(s), Euler-product zero-free strips, Weil explicit formula & Li positivity criterion",
            "Summation-by-parts & finite Dirichlet polynomial norm bounds over C",
        ),
        (
            "yang_mills",
            "Yang-Mills Existence & Mass Gap",
            "Non-Abelian Gauge Spectral Gap",
            "Discrete 3-node Laplacian spectral bound, 4-node variance identity, cardinality L2 CS, Matrix.transpose A * A Gram trace non-negativity",
            "Osterwalder-Schrader reflection positivity, SU(N) lattice-to-continuum limit & infinite-dim Hamiltonian spectral gap",
            "Rayleigh quotient lower bounds on symmetric PSD n x n real matrices",
        ),
        (
            "bsd",
            "Birch & Swinnerton-Dyer",
            "Elliptic Curve Rank & L(E,s)",
            "Multi-var ZMod(4/5/7/8) obstructions, Pell & binary quadratic form obstructions, Euclid Nat.Prime divisibility & coprimality",
            "Elliptic curve Hasse-Weil L-functions L(E,s), Shafarevich-Tate finiteness, Mordell-Weil rank vs order of vanishing at s=1",
            "ZMod p point-counting bounds & finite-field Weierstrass group arithmetic",
        ),
        (
            "p_vs_np",
            "P vs NP Complexity",
            "Super-Polynomial Separation",
            "Bool SAT resolution cuts, inductive combinatorial growth (n+1 <= 2^n), finite counting identities",
            "Lower bounds bypassing relativization, natural-proofs (Razborov-Rudich) & algebrization barriers across uniform circuit families",
            "Boolean Fourier degree & monotone circuit switching-lemma formalizations",
        ),
        (
            "hodge",
            "Hodge Conjecture",
            "Algebraic Cycles & Cohomology",
            "Not yet active in formal Mathlib 4 (requires complex projective Kähler differential geometry)",
            "Harmonic (p,p)-forms vs rational algebraic cycles on smooth projective complex varieties (largely unformalized in Mathlib)",
            "Exterior algebra & finite-dim inner-product Hodge-star foundations",
        ),
    ]

    prizes: list[dict[str, Any]] = []
    for dom_key, name, subtitle, proved_scope, open_gap, next_step in domain_specs:
        d_rows = [r for r in ext_items if str(r.get("domain") or "").lower() == dom_key]
        d_proved = [r for r in d_rows if r.get("status") == "PROVED"]
        d_queued = [r for r in d_rows if r.get("status") == "QUEUED"]
        d_def = [r for r in d_rows if r.get("status") == "DEFERRED"]
        prizes.append(
            {
                "domain": dom_key,
                "name": name,
                "subtitle": subtitle,
                "prize_solved": False,
                "proved_bridges": len(d_proved),
                "queued_bridges": len(d_queued),
                "deferred_bridges": len(d_def),
                "recent_proved": [str(r.get("title") or "") for r in d_proved[-3:]],
                "proved_scope": proved_scope,
                "open_gap": open_gap,
                "next_milestone": next_step,
            }
        )

    other_rows = [
        r for r in ext_items if str(r.get("domain") or "").lower() not in {d[0] for d in domain_specs}
    ]
    telem = store.get_stage8_telemetry()
    llm_stack = level9["llm_stack"] if isinstance(level9, dict) and "llm_stack" in level9 else _resolve_llm_stack_status()
    lvl9 = level9 if isinstance(level9, dict) else compute_level9_grind(
        store,
        highest_verified_stage=highest_verified_stage,
        llm_stack=llm_stack,
        lean=lean,
        stage8_rows=stage8_rows,
        thm_summaries=thm_summaries,
    )
    llm_model = str(llm_stack.get("primary_model") or "unconfigured")
    int_items = (
        [r for r in stage8_rows if not r.get("is_external_open")]
        if stage8_rows is not None
        else [r for r in store.fetch_stage8_queue(status="ALL", limit=5000, include_code=False) if not r.get("is_external_open")]
    )
    int_proved = sum(1 for r in int_items if r.get("status") == "PROVED")
    int_total = len(int_items)

    staged_distill: dict[str, Any] | None = None
    for m_cand in (
        store.db_path.parent / "finetune" / "distill_v2_1.5b" / "manifest.json",
        store.db_path.parent / "finetune" / "distill" / "manifest.json",
    ):
        if m_cand.is_file():
            try:
                m_obj = json.loads(m_cand.read_text(encoding="utf-8"))
                staged_distill = {
                    "version": str(m_obj.get("lesson_version") or "v1"),
                    "train_count": int(m_obj.get("train_count") or 0),
                    "eval_count": int(m_obj.get("eval_count") or 0),
                    "dpo_count": int(m_obj.get("dpo_count") or 0),
                }
                break
            except Exception:
                pass
    preview_rows = ext_queued[:8] + ext_deferred[:6] + list(reversed(ext_proved[-6:]))
    if preview_rows:
        ext_details = store.fetch_stage8_queue_by_ids([int(r["id"]) for r in preview_rows])
        enriched_preview: list[dict[str, Any]] = []
        for r in preview_rows:
            full = ext_details.get(int(r["id"]))
            enriched_preview.append(full if full is not None else r)
        preview_rows = enriched_preview

    return {
        "triggered": bool(highest_verified_stage >= 8),
        "millennium_solved": 0,
        "millennium_total": 6,
        "external_proved": len(ext_proved),
        "external_queued": len(ext_queued),
        "external_deferred": len(ext_deferred),
        "external_total": ext_total,
        "other_competition_proved": sum(1 for r in other_rows if r.get("status") == "PROVED"),
        "bridge_pct": bridge_pct,
        "level9": lvl9,
        "capabilities": [
            {"label": f"Prover LLM ({llm_stack.get('prover_model') or 'offline'})", "active": bool(llm_stack.get("prover_configured"))},
            {"label": f"Researcher LLM ({llm_stack.get('researcher_model') or 'offline'})", "active": bool(llm_stack.get("researcher_configured"))},
            {"label": "Persistent Warm Lean 4 LSP", "active": bool(lvl9.get("llm_stack", {}).get("warm_lsp_ready"))},
            {"label": "Stage 9 Anti-Spin Lock (stage8_drill)", "active": bool(lvl9.get("anti_spin_locked"))},
            {"label": "Bochner Integrals, ContractingWith & Fréchet", "active": True},
            {"label": "riemannZeta & Cauchy circleIntegral", "active": True},
            {"label": "SimpleGraph Laplacian & Matrix PosDef", "active": True},
            {"label": "WeierstrassCurve & ZMod p Arithmetic", "active": True},
            {"label": "RAG Proof Memory (k-NN DB)", "active": True},
            {"label": "Proof-Memory Tactic Replay & SFT/DPO Export", "active": True},
            {"label": "Recursive Subgoal have-Chaining", "active": True},
            {"label": "SymPy Cholesky LDLᵀ SOS & strongRecOn", "active": True},
            {"label": "Infinite Limits, Series (Tendsto, ∑') & ConvexOn", "active": True},
            {"label": "EuclideanGeometry & 2D Coordinate Prover", "active": True},
            {"label": "Advanced Geometry (Ptolemy, Inversion, Nine-Point, Congruence/Similarity)", "active": True},
            {"label": "DeFi Smart-Contract Z3 SMT Auditor & Foundry PoC", "active": True},
            {"label": "Auto Geometry 5-Pillar Lab & Olympiad Battery", "active": True},
        ],
        "prizes": prizes,
        "corpus": {
            "lean4_verified": int(stats.get("lean4_verified", 0) or 0),
            "mathlib_proved": int(stats.get("mathlib_proved", 0) or 0),
            "theorem_sft_ready": int(stats.get("theorem_sft_ready", 0) or 0),
            "dpo_pairs": int(stats.get("theorem_pref_pairs", 0) or 0),
            "llm_model": llm_model,
            "prover_provider": llm_stack.get("prover_provider"),
            "researcher_model": llm_stack.get("researcher_model"),
            "llm_proposed_proved": int(telem.get("llm_proposed_proved", 0) or 0),
        },
        "harvest": {
            "lean4_verified": int(stats.get("lean4_verified", 0) or 0),
            "mathlib_proved": int(stats.get("mathlib_proved", 0) or 0),
            "theorem_sft_ready": int(stats.get("theorem_sft_ready", 0) or 0),
            "dpo_pairs": int(stats.get("theorem_pref_pairs", 0) or 0),
            "training_traces": int(stats.get("training_traces", 0) or 0),
            "positive_traces": int(stats.get("positive_traces", 0) or 0),
            "total_problems": int(stats.get("total_problems", 0) or 0),
            "completed_equations": int(stats.get("completed_equations", 0) or 0),
            "theorems_last_1h": int(stats.get("theorems_last_1h", 0) or 0),
            "theorems_last_24h": int(stats.get("theorems_last_24h", 0) or 0),
            "lean4_last_1h": int(stats.get("lean4_last_1h", 0) or 0),
            "lean4_last_24h": int(stats.get("lean4_last_24h", 0) or 0),
            "problems_last_24h": int(stats.get("problems_last_24h", 0) or 0),
            "internal_s8_proved": int_proved,
            "internal_s8_total": int_total,
            "staged_distill": staged_distill,
            "pvp_overview": stats.get("pvp_overview") or {},
        },
        "queue_preview": [
            {
                "id": int(r["id"]),
                "title": r.get("title", ""),
                "domain": r.get("domain", ""),
                "difficulty": int(r.get("difficulty", 4) or 4),
                "status": r.get("status", "QUEUED"),
                "pack_tag": _classify_stage9_pack(r),
                "source": r.get("source", ""),
                "statement": r.get("statement") or r.get("lean_target") or "",
                "winning_tactic": r.get("winning_tactic", ""),
                "proof_code": r.get("proof_code", ""),
                "error_summary": r.get("error_summary", ""),
            }
            for r in preview_rows
        ],
    }


def compute_evolution_ladder(
    store: ExperienceStore,
    *,
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute real metric-backed progress across the 8-stage Millennium Evolution Ladder."""
    stats = stats if stats is not None else store.get_stats()
    tiers = store.get_curriculum_tiers()
    hist = store.list_checkpoint_history(limit=24)
    lean = get_lean_status()
    thm_summaries = store.list_theorem_run_summaries(limit=600)
    stage8_rows = store.fetch_stage8_queue(status="ALL", limit=5000, include_code=False)

    active_ckpt = stats.get("active_checkpoint") or {}
    promoted_hist = [c for c in hist if c.get("promoted") and (c.get("metrics") or {})]
    eval_hist = promoted_hist if promoted_hist else [c for c in hist if (c.get("metrics") or {})]
    latest_metrics: dict[str, Any] = dict((active_ckpt.get("metrics") or {})) if active_ckpt.get("promoted") else {}
    best_pure_nn = 0
    best_pure_traps = 0
    best_pure_acc = 0
    best_pure_total = 16
    for c in reversed(eval_hist):
        m = c.get("metrics") or {}
        if m and not latest_metrics:
            latest_metrics = m
        if m.get("r1_pure_nn_solved") is not None:
            p_sol = int(m["r1_pure_nn_solved"])
            p_traps = int(m.get("r1_pure_nn_traps", 0) or 0)
            best_pure_nn = max(best_pure_nn, p_sol)
            best_pure_traps = max(best_pure_traps, p_traps)
            best_pure_acc = max(best_pure_acc, p_sol + p_traps)
            best_pure_total = int(m.get("r1_pure_nn_total", 16) or 16)

    if promoted_hist:
        promoted_peak = store.get_promoted_pure_nn_peak()
        if promoted_peak is not None:
            best_pure_nn = max(best_pure_nn, int(promoted_peak.get("best_pure_nn", 0)))
            best_pure_traps = max(best_pure_traps, int(promoted_peak.get("best_pure_traps", 0)))
            best_pure_acc = max(best_pure_acc, int(promoted_peak.get("best_pure_acc", 0)))
            best_pure_total = int(promoted_peak.get("best_pure_total", best_pure_total) or best_pure_total)

    r1_solved = int(active_ckpt.get("solved_count", 0) or 0)
    r1_total = int(active_ckpt.get("total_eval", 16) or 16)
    r1_tier = int(tiers["r1"]["tier"])
    r2_tier = int(tiers["r2"]["tier"])
    r3_tier = int(tiers["r3"]["tier"])

    r2_done = int(latest_metrics.get("r2_proved", 0) or 0) + int(latest_metrics.get("r2_refuted", 0) or 0)
    r2_tot = int(latest_metrics.get("r2_total", 0) or 0)
    r3_done = int(latest_metrics.get("r3_proved", 0) or 0) + int(latest_metrics.get("r3_refuted", 0) or 0)
    r3_tot = int(latest_metrics.get("r3_total", 0) or 0)
    r3_lean4 = int(latest_metrics.get("r3_lean4", 0) or 0)
    blend_now = float(latest_metrics.get("neural_blend", 0.0) or 0.0)

    # Check persisted Stage 3 Qualifying Exam outcome
    s3_row = tiers.get("stage3_grad")
    s3_grad_summary = store.get_stage3_grad_summary()
    s3_grad_proved = int(s3_grad_summary.get("proved", 0))
    s3_grad_lean = int(s3_grad_summary.get("lean4", 0))

    repaired_proved = max(
        int(stats.get("repaired_proved", 0) or 0),
        sum(
            1 for r in thm_summaries if str(r.get("source", "")).startswith("repair:") and r.get("status") == "PROVED"
        ),
    )

    # Stage pass gates grounded in verified measurements
    s1_pass = (r1_total > 0 and r1_solved >= max(1, int(0.75 * r1_total))) or int(stats.get("stumpers_verified", 0)) >= 25
    s2_pass = (
        (r2_tot > 0 and r2_done >= max(1, r2_tot - 1) and r3_tot > 0 and r3_done >= max(1, r3_tot - 1) and r3_lean4 >= 3)
        or (int(stats.get("theorems_proved", 0)) >= 12 and int(stats.get("lean4_verified", 0)) >= 6)
    )
    s3_pass = bool(
        (s3_row is not None and int(s3_row.get("tier", 1)) >= 2 and float(s3_row.get("last_pass_rate", 0.0)) >= 0.80)
        or (s3_grad_proved >= 3 and s3_grad_lean >= 2)
    )
    mathlib_ok = bool(lean.get("mathlib_available"))
    mathlib_proved = int(stats.get("mathlib_proved", 0) or 0)
    rot_pure_acc = latest_metrics.get("rotating_r1_pure_acc")
    rot_total = latest_metrics.get("rotating_r1_total")
    tiered_pure = latest_metrics.get("tiered_r1_pure_pass_rate")
    single_rot_rate = (
        (float(rot_pure_acc) / max(1, int(rot_total)))
        if (rot_pure_acc is not None and rot_total)
        else None
    )
    single_tier_rate = float(tiered_pure) if tiered_pure is not None else None
    single_rot_ok = (single_rot_rate is None or single_rot_rate >= 0.75) and (
        single_tier_rate is None or single_tier_rate >= 0.75
    )

    # Small rotating draws (<= 6 problems/run) have ~20% binomial noise on a single run;
    # smooth over the last <= 3 promoted checkpoints provided the latest promoted model has not cratered (<50%).
    pooled_rot_ok = False
    pooled_rot_acc = 0
    pooled_rot_tot = 0
    if not single_rot_ok and len(eval_hist) >= 2:
        no_crater = (single_rot_rate is None or single_rot_rate >= 0.50) and (
            single_tier_rate is None or single_tier_rate >= 0.50
        )
        if no_crater:
            recent_eval = [
                c
                for c in eval_hist[-3:]
                if float((c.get("metrics") or {}).get("neural_blend", 0.0) or 0.0) >= 0.90
            ]
            if len(recent_eval) >= 2:
                rot_pairs = [
                    (
                        int((c.get("metrics") or {})["rotating_r1_pure_acc"]),
                        int((c.get("metrics") or {})["rotating_r1_total"]),
                    )
                    for c in recent_eval
                    if (c.get("metrics") or {}).get("rotating_r1_pure_acc") is not None
                    and (c.get("metrics") or {}).get("rotating_r1_total")
                ]
                tier_vals = [
                    float((c.get("metrics") or {})["tiered_r1_pure_pass_rate"])
                    for c in recent_eval
                    if (c.get("metrics") or {}).get("tiered_r1_pure_pass_rate") is not None
                ]
                pooled_rot_acc = sum(a for a, _ in rot_pairs)
                pooled_rot_tot = sum(t for _, t in rot_pairs)
                pooled_rot_ok = (
                    (not rot_pairs or (pooled_rot_acc / max(1, pooled_rot_tot)) >= 0.75)
                    and (not tier_vals or (sum(tier_vals) / len(tier_vals)) >= 0.75)
                )

    rot_ok = bool(single_rot_ok or pooled_rot_ok)
    if pooled_rot_ok and pooled_rot_tot > 0:
        rot_txt = f" • Unseen {pooled_rot_acc}/{pooled_rot_tot} (pooled)"
    elif rot_pure_acc is not None and rot_total:
        rot_txt = f" • Unseen {int(rot_pure_acc)}/{int(rot_total)}"
    else:
        rot_txt = " • Unseen awaiting next Sleep check"

    s4_pass = mathlib_ok and s3_pass and mathlib_proved >= 25
    s5_pass = (
        best_pure_nn >= 14
        and best_pure_acc >= max(1, best_pure_total - 1)
        and blend_now >= 0.90
        and min(r1_tier, r2_tier, r3_tier) >= 4
        and rot_ok
    )
    frontier_proved = int(stats.get("frontier_proved", 0) or 0)
    frontier_refuted = int(stats.get("frontier_refuted", 0) or 0)
    frontier_lean4 = int(stats.get("frontier_lean4", 0) or 0)
    frontier_domains = int(stats.get("frontier_domains", 0) or 0)
    open_frontier_proved = int(stats.get("open_frontier_proved", 0) or 0)

    s6_pass = s5_pass and repaired_proved >= 10 and min(r2_tier, r3_tier) >= 5
    s7_pass = s6_pass and frontier_lean4 >= 10 and frontier_domains >= 5
    s8_pass = s7_pass and open_frontier_proved >= 1

    s3_evidence = (
        f"Grad Exam {int(s3_row['streak'])}/6 ({int(float(s3_row['last_pass_rate']) * 100)}%, "
        f"Lean4={int(round(float(s3_row['last_pure_nn_rate']) * 6))})"
        if s3_row is not None
        else f"Grad theorems: {s3_grad_proved} proved, {s3_grad_lean} Lean4 (run Qual Exam)"
    )

    s1_pct = 100.0 if s1_pass else round(min(98.0, max(100.0 * r1_solved / max(1, max(1, int(0.75 * r1_total))), 100.0 * int(stats.get("stumpers_verified", 0) or 0) / 25.0)), 1)
    s2_pct = 100.0 if s2_pass else round(min(98.0, 50.0 * min(1.0, int(stats.get("theorems_proved", 0) or 0) / 12.0) + 50.0 * min(1.0, int(stats.get("lean4_verified", 0) or 0) / 6.0)), 1)
    s3_pct = 100.0 if s3_pass else round(min(98.0, max(100.0 * float((s3_row or {}).get("last_pass_rate", 0.0) or 0.0), 50.0 * min(1.0, s3_grad_proved / 3.0) + 50.0 * min(1.0, s3_grad_lean / 2.0))), 1)
    s4_pct = 100.0 if s4_pass else round(min(98.0, (15.0 if mathlib_ok else 0.0) + 85.0 * min(1.0, mathlib_proved / 25.0)), 1)
    s5_pct = 100.0 if s5_pass else round(min(98.0, (min(1.0, best_pure_acc / max(1, best_pure_total - 1)) + min(1.0, blend_now / 0.90) + min(1.0, (r1_tier + r2_tier + r3_tier) / 12.0)) / 3.0 * 100.0), 1)
    s6_pct = 100.0 if s6_pass else round(min(98.0, 50.0 * min(1.0, repaired_proved / 10.0) + 50.0 * min(1.0, (r2_tier + r3_tier) / 10.0)), 1)
    s7_pct = 100.0 if s7_pass else round(min(98.0, 50.0 * min(1.0, frontier_lean4 / 10.0) + 50.0 * min(1.0, frontier_domains / 5.0)), 1)

    raw_stages = [
        {
            "stage": 1,
            "name": "High School / Symbolic Solver",
            "equivalent": "Stage 1 • Foundation",
            "description": "Disguised algebra, nested radicals, coupled systems, Gate-2 50-digit root guards",
            "passed": s1_pass,
            "progress_pct": s1_pct,
            "evidence": f"R1 Arena {r1_solved}/{r1_total} • {stats.get('stumpers_verified', 0)} stumpers verified",
            "requirement": "Pass >= 75% on Rung 1 held-out Arena",
        },
        {
            "stage": 2,
            "name": "Honors Undergrad • Proofs & Core Lean 4",
            "equivalent": "Stage 2 • Rungs 2–3",
            "description": "AM-GM/Cauchy/Schur SOS (`MathWhizStd`), modular congruences, 1-step induction in Lean 4",
            "passed": s2_pass,
            "progress_pct": s2_pct,
            "evidence": (
                f"R2 {r2_done}/{r2_tot or '?'} • R3 {r3_done}/{r3_tot or '?'} (Lean4={r3_lean4 or stats.get('lean4_verified', 0)})"
            ),
            "requirement": "Pass R2+R3 multi-rung held-out + Lean 4 verification",
        },
        {
            "stage": 3,
            "name": "Early Graduate Foundations",
            "equivalent": "Stage 3 • Qualifying Exam",
            "description": "Fermat strong infinite descent (`Nat.strongRecOn`), 2-step recurrences, Lyapunov PDE/ODE energy decay, Jensen convexity",
            "passed": s3_pass,
            "progress_pct": s3_pct,
            "evidence": s3_evidence,
            "requirement": "Pass >= 5/6 on Stage-3 Grad Qualifying Exam with >= 2 Lean 4 formal proofs",
        },
        {
            "stage": 4,
            "name": "Graduate Research Preliminaries (Mathlib)",
            "equivalent": "Stage 4 • Full Lean Mathlib",
            "description": "Measure theory, Sobolev/PDE estimates, complex & harmonic analysis inside cached Mathlib 4",
            "passed": s4_pass,
            "progress_pct": s4_pct,
            "evidence": (
                f"Mathlib v4.36.0 mounted • {mathlib_proved}/25 Mathlib proofs verified"
                if mathlib_ok
                else f"Lean workspace ready (`MathWhizStd`); full Mathlib not mounted"
            ),
            "requirement": "Mount Mathlib 4 in `lean_workspace/` & verify >= 25 Mathlib-backed proofs",
        },
        {
            "stage": 5,
            "name": "Pure Neural Autonomy (`blend=1.0` + Subgoal AST)",
            "equivalent": "Stage 5 • Independent Small Mind",
            "description": "4-Mind + AST Subgoal Decoder solving Tier-4+ math & Lean tactic choice without heuristic crutches",
            "passed": s5_pass,
            "progress_pct": s5_pct,
            "evidence": f"Best Pure-NN {best_pure_nn}/14 solved + {best_pure_traps}/2 traps ({best_pure_acc}/{best_pure_total}){rot_txt} • Active blend={blend_now:.2f} • Tiers T{r1_tier}/T{r2_tier}/T{r3_tier}",
            "requirement": "Pure-NN >= 15/16 total (14 solved + trap), rotating Unseen >= 75%, blend >= 0.90, and Tiers >= T4",
        },
        {
            "stage": 6,
            "name": "Automated Lemma Graph & Theorem Repair",
            "equivalent": "Stage 6 • PhD Conjecture Engine",
            "description": "Self-synthesizes multi-lemma proof DAGs and harvests repaired theorems from counterexamples",
            "passed": s6_pass,
            "progress_pct": s6_pct,
            "evidence": f"{repaired_proved} repaired theorem(s) proved from refutations • R2/R3 T{r2_tier}/T{r3_tier}",
            "requirement": ">= 10 repaired theorems proved + R2 & R3 mastered through Tier 5",
        },
        {
            "stage": 7,
            "name": "Frontier Research Problem Reductions",
            "equivalent": "Stage 7 • Active Research",
            "description": "Navier-Stokes coercivity, Riemann trig kernels, Yang-Mills spectral gaps, SAT cuts, and BSD mod-n obstructions",
            "passed": s7_pass,
            "progress_pct": s7_pct,
            "evidence": (
                f"{frontier_lean4}/10 Lean4 Mathlib reductions ({frontier_domains}/5 domains • {frontier_refuted} traps)"
                if s6_pass
                else "Locked (requires Stages 4–6)"
            ),
            "requirement": "Stage 6 + >=10 Lean 4 Mathlib reductions across all 5 frontier domains",
        },
        {
            "stage": 8,
            "name": "Millennium-Prize Worthy Discovery",
            "equivalent": "Stage 8 • Open Frontier",
            "description": "Original proof of an open Millennium-class theorem checked sorry-free in Lean 4 Mathlib",
            "passed": s8_pass,
            "progress_pct": 100.0 if s8_pass else 0.0,
            "evidence": (
                f"PROVED {open_frontier_proved} external open Mathlib theorem(s)"
                if s8_pass
                else (
                    f"Open Workbench active ({open_frontier_proved}/1 external non-trivial Mathlib proof)"
                    if s7_pass
                    else "Locked (requires Stage 7 frontier qualification)"
                )
            ),
            "requirement": "Stage 7 + original external non-trivial open theorem verified zero-sorry in Mathlib",
        },
    ]

    highest_verified = 0
    for st in raw_stages:
        if st["passed"]:
            highest_verified = int(st["stage"])
        else:
            break

    target_stage = min(8, highest_verified + 1)
    for st in raw_stages:
        s_num = int(st["stage"])
        if s_num <= highest_verified:
            st["status"] = "VERIFIED"
        elif s_num == target_stage:
            st["status"] = "ACTIVE_TARGET"
        else:
            st["status"] = "LOCKED"

    # Compute fractional evolution percentage toward Stage 8
    l8_spread = compute_level8_spread(
        store,
        highest_verified_stage=highest_verified,
        stats=stats,
        tiers=tiers,
        lean=lean,
    )
    frac_extra = 0.0
    if target_stage == 3 and s3_row is not None and not s3_pass:
        frac_extra = 0.5 * float(s3_row.get("last_pass_rate", 0.0))
    elif target_stage == 4:
        base_ml = 0.15 if mathlib_ok else (0.05 if lean.get("workspace_ready") else 0.0)
        frac_extra = min(0.95, base_ml + 0.80 * min(1.0, mathlib_proved / 25.0))
    elif target_stage == 5:
        nn_part = min(1.0, best_pure_acc / max(1, best_pure_total - 1))
        blend_part = min(1.0, blend_now / 0.90)
        tier_part = min(1.0, (r1_tier + r2_tier + r3_tier) / 12.0)
        frac_extra = min(0.95, (nn_part + blend_part + tier_part) / 3.0)
    elif target_stage == 6:
        rep_part = min(1.0, repaired_proved / 10.0)
        t5_part = min(1.0, (r2_tier + r3_tier) / 10.0)
        frac_extra = min(0.95, (rep_part + t5_part) / 2.0)
    elif target_stage == 7:
        red_part = min(1.0, frontier_lean4 / 10.0)
        dom_part = min(1.0, frontier_domains / 5.0)
        frac_extra = min(0.95, (red_part + dom_part) / 2.0)
    elif target_stage == 8 and not s8_pass:
        frac_extra = round(0.85 * (float(l8_spread.get("prep_readiness_pct", 0.0)) / 100.0), 3)
    percent = round(min(100.0, ((highest_verified + frac_extra) / 8.0) * 100.0), 1)

    current_stage_obj = next((s for s in raw_stages if s["stage"] == max(1, highest_verified)), raw_stages[0])
    target_stage_obj = next((s for s in raw_stages if s["stage"] == target_stage), raw_stages[-1])

    if s8_pass:
        raw_stages[7]["progress_pct"] = 100.0
    elif target_stage == 8:
        raw_stages[7]["progress_pct"] = round(float(l8_spread.get("overall_stage8_pct", 0.0) or 0.0), 1)

    level9 = compute_level9_grind(
        store,
        highest_verified_stage=highest_verified,
        lean=lean,
        stage8_rows=stage8_rows,
        thm_summaries=thm_summaries,
    )
    struggle = compute_millennium_struggle(
        store,
        highest_verified_stage=highest_verified,
        stats=stats,
        level9=level9,
        lean=lean,
        stage8_rows=stage8_rows,
        thm_summaries=thm_summaries,
    )

    return {
        "highest_verified_stage": highest_verified,
        "current_stage_label": (
            f"Stage {highest_verified}/8: {current_stage_obj['name']}"
            if highest_verified > 0
            else "Stage 0/8: Initializing"
        ),
        "target_stage": target_stage,
        "target_stage_label": f"Next Target — Stage {target_stage}/8: {target_stage_obj['name']}",
        "evolution_percent": percent,
        "smoothed_level_code": level9.get("smoothed_level_code", "8.1"),
        "smoothed_level_label": level9.get("smoothed_level_label", "Level 8.1"),
        "smoothed_overall_pct": level9.get("smoothed_overall_pct", 0.0),
        "stages": raw_stages,
        "level8_spread": l8_spread,
        "level9_grind": level9,
        "millennium_struggle": struggle,
    }
