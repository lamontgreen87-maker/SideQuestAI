"""Run ScienceBot Mk5 + CodeBot 2.0 GPU burst against a Runpod Ollama Pod.

Connects local Windows ScienceBot + CodeBot engines to a Runpod GPU Pod serving
Ollama (`sciencebot-mk5-8b` + `codebot-8b`) on port 11434, streaming verified
articles, `self_repair_sft`, `codebot_dpo_pairs`, and Lawrence Rosetta insights
directly into local Windows SQLite/JSONL stores for ScienceBot Mk6 training.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
import time
import requests
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
MEM_DIR = BASE_DIR / "memory"
TRAIN_DIR = MEM_DIR / "training"
SCIENCE_DB = MEM_DIR / "science.db"
CODEBOT_DB = MEM_DIR / "codebot.db"
PROGRESS_FILE = TRAIN_DIR / "runpod_live_progress.json"


def _resolve_pod_urls(pod_id: str, ollama_url: str = "") -> Tuple[str, str, str]:
    """Return `(base_url, chat_url, tags_url)` for a Pod ID or direct URL."""
    raw = (ollama_url or "").strip().rstrip("/")
    if raw:
        base = raw[:-9] if raw.endswith("/api/chat") else raw
        return base, f"{base}/api/chat", f"{base}/api/tags"
    pid = (pod_id or os.getenv("RUNPOD_POD_ID") or "").strip()
    if not pid:
        raise ValueError("Provide --pod-id <POD_ID> or --ollama-url <URL> (or set RUNPOD_POD_ID).")
    base = f"https://{pid}-11434.proxy.runpod.net"
    return base, f"{base}/api/chat", f"{base}/api/tags"


def _resolve_multi_pod_targets(pod_id: str, ollama_url: str = "") -> List[Tuple[str, str, str, str]]:
    """Parse single or comma-separated Pod IDs / URLs into `[(label, base_url, chat_url, tags_url)]`."""
    raw_urls = [u.strip() for u in (ollama_url or "").split(",") if u.strip()]
    if raw_urls:
        out = []
        for idx, u in enumerate(raw_urls, 1):
            base, chat_url, tags_url = _resolve_pod_urls("", u)
            out.append((f"pod{idx}", base, chat_url, tags_url))
        return out
    raw_ids = [p.strip() for p in (pod_id or os.getenv("RUNPOD_POD_ID") or "").split(",") if p.strip()]
    if not raw_ids:
        raise ValueError("Provide --pod-id <POD_ID[,POD_ID2]> or --ollama-url <URL> (or set RUNPOD_POD_ID).")
    return [(pid, *_resolve_pod_urls(pid, "")) for pid in raw_ids]


def _fetch_pod_models(tags_url: str, timeout_s: float = 12.0) -> List[str]:
    """Fetch installed Ollama model names from the target Pod."""
    resp = requests.get(tags_url, timeout=timeout_s)
    resp.raise_for_status()
    data = resp.json()
    return [str(m.get("name") or "") for m in (data.get("models") or []) if m.get("name")]


def _pick_model(available: List[str], preferred: List[str], fallback: str) -> str:
    """Match the first preferred tag against Pod `/api/tags`, normalizing `:latest`."""
    clean_avail = [m.strip() for m in available if m.strip()]
    avail_set = set(clean_avail) | {m[:-7] for m in clean_avail if m.endswith(":latest")}
    for cand in preferred:
        c = (cand or "").strip()
        if c and (c in avail_set or (":" not in c and f"{c}:latest" in avail_set)):
            return c
    if clean_avail:
        return clean_avail[0]
    return fallback


def _configure_pod_env(science_model: str, codebot_model: str, version_name: str) -> None:
    """Set Ollama and CodeBot 2.0 routing env vars before importing/running lanes."""
    env_map = {
        "BRAIN_PROVIDER": "ollama",
        "BRAIN_FALLBACK_PROVIDERS": "ollama",
        "SCIENCEBOT_VERSION_NAME": version_name,
        "HEAVY_MODEL": science_model,
        "LIGHT_MODEL": science_model,
        "NANO_MODEL": science_model,
        "SHATTER_MODEL": science_model,
        "RECOMBINE_MODEL": science_model,
        "CODEBOT_ENABLED": "1",
        "CODEBOT_PROVIDER": "ollama",
        "CODEBOT_MODEL": codebot_model,
        "CODEBOT_FORGE_MODEL": codebot_model,
        "CODEBOT_REPAIR_MODEL": codebot_model,
        "SCIENCE_FAST_REFEREE": os.getenv("SCIENCE_FAST_REFEREE", "1"),
        "SCIENCE_SHARDED_MODE": os.getenv("SCIENCE_SHARDED_MODE", "1"),
        "SCIENCE_REFEREE_MAX_RETRIES": os.getenv("SCIENCE_REFEREE_MAX_RETRIES", "3"),
    }
    for k, v in env_map.items():
        os.environ[k] = v


def _count_jsonl_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        return sum(1 for ln in f if ln.strip())


def _read_db_counts(version_prefix: str = "sciencebot-mk5%") -> Dict[str, int]:
    """Read verified ScienceBot article counts and CodeBot SFT/DPO totals cleanly."""
    counts = {
        "mk5_total": 0,
        "mk5_verified": 0,
        "repair_sft": _count_jsonl_lines(TRAIN_DIR / "self_repair_sft.jsonl"),
        "dpo_live": _count_jsonl_lines(TRAIN_DIR / "codebot_dpo_pairs.jsonl"),
    }
    if SCIENCE_DB.is_file():
        try:
            conn = sqlite3.connect(str(SCIENCE_DB), timeout=10)
            row = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(CASE WHEN verified=1 THEN 1 ELSE 0 END), 0) "
                "FROM articles WHERE sciencebot_version LIKE ?",
                (version_prefix,),
            ).fetchone()
            conn.close()
            if row:
                counts["mk5_total"] = int(row[0] or 0)
                counts["mk5_verified"] = int(row[1] or 0)
        except Exception:
            pass
    return counts


def _write_live_progress(
    *,
    pod_label: str,
    gpu_label: str,
    cost_per_hr: float,
    science_model: str,
    codebot_model: str,
    lanes: int,
    stats: Dict[str, int],
    started_at: float,
    running: bool,
    pod_count: int = 1,
) -> None:
    """Atomically write `runpod_live_progress.json` for `:8000/science` telemetry."""
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    elapsed = max(1.0, time.time() - started_at)
    cycles = int(stats.get("cycles", 0))
    verified = int(stats.get("verified", 0))
    errors = int(stats.get("errors", 0))
    rate = round(cycles * 3600.0 / elapsed, 1) if running and cycles > 0 else 0.0
    ver_rate = round(verified * 3600.0 / elapsed, 1) if running and verified > 0 else 0.0
    pod_tag = f" across {pod_count} Pods" if pod_count > 1 else ""
    state_tag = f"RUNNING ({lanes} lanes{pod_tag})" if running else "STOPPED"
    gpu_disp = f"{pod_count}x {gpu_label}" if pod_count > 1 else gpu_label
    payload: Dict[str, Any] = {
        "pod_id": pod_label,
        "gpu": gpu_disp,
        "datacenter": "Runpod Proxy",
        "cost_per_hr": round(float(cost_per_hr), 2),
        "pod_health": (
            f"{state_tag} · {verified}/{cycles} Verified · "
            f"{science_model} + {codebot_model}"
        ),
        "pod": f"Runpod ({pod_label}) · {verified}/{cycles}",
        "mode": f"Runpod {gpu_disp} ({pod_label} · ${cost_per_hr:.2f}/hr) · {science_model} + {codebot_model}",
        "model": science_model,
        "codebot_model": codebot_model,
        "cycles": cycles,
        "verified": verified,
        "verified_per_hr": ver_rate,
        "errors": errors,
        "elapsed_sec": round(elapsed, 1),
        "duration_sec": int(round(elapsed)) if running else 0,
        "rate_per_hr": rate,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp = PROGRESS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(PROGRESS_FILE)


async def _run_worker_async(args: argparse.Namespace) -> None:
    """Resolve one or more Pod endpoints, patch DroneAgent routing, and drive parallel ScienceBot lanes."""
    raw_targets = _resolve_multi_pod_targets(args.pod_id, args.ollama_url)
    pod_targets: List[Dict[str, Any]] = []
    merged_avail: List[str] = []
    sci_prefs = [args.science_model, "sciencebot-mk5-8b", "sciencebot-mk4-8b", "qwen3:8b", "qwen2.5:14b"]
    cb_prefs = [args.codebot_model, "codebot-8b", "qwen2.5-coder:14b", "qwen2.5-coder:7b"]
    for label, base_url, chat_url, tags_url in raw_targets:
        available = _fetch_pod_models(tags_url)
        for m in available:
            if m not in merged_avail:
                merged_avail.append(m)
        s_mod = _pick_model(available, sci_prefs, args.science_model)
        c_mod = _pick_model(available, cb_prefs, args.codebot_model)
        pod_targets.append(
            {
                "label": label,
                "base_url": base_url,
                "chat_url": chat_url,
                "tags_url": tags_url,
                "available": available,
                "science_model": s_mod,
                "codebot_model": c_mod,
            }
        )
        print(
            f"[mk5-pod-worker] Pod={base_url} available={available} "
            f"-> science={s_mod} codebot={c_mod}",
            flush=True,
        )

    science_model = pod_targets[0]["science_model"]
    codebot_model = pod_targets[0]["codebot_model"]
    print(f"[mk5-pod-worker] Dispatching {args.lanes} parallel lanes across {len(pod_targets)} Pod(s)", flush=True)
    _configure_pod_env(science_model, codebot_model, args.version_name)

    sys.path.insert(0, str(BASE_DIR))
    import drone
    import science_bot

    drone.DroneAgent.OLLAMA_URL = pod_targets[0]["chat_url"]
    drone.DroneAgent.HEAVY_MODEL = science_model
    drone.DroneAgent.LIGHT_MODEL = science_model
    drone.DroneAgent.NANO_MODEL = science_model
    drone.DroneAgent.SHATTER_MODEL = science_model
    drone.DroneAgent.RECOMBINE_MODEL = science_model
    # Resolve CodeBot forge/repair tags against Pod `/api/tags`, not Windows localhost `:11434`.
    drone._list_local_ollama_models = lambda timeout_s=3.0: list(merged_avail)

    science_bot.ScienceBot._save_state = lambda self: None  # Prevent overwriting local :8000 daemon state
    bot = science_bot.ScienceBot()
    bot.enabled = True
    bot.research_phase = args.phase
    bot.mode = args.mode
    bot.arxiv_grounding = True
    bot.sciencebot_version = args.version_name

    stats = {"cycles": 0, "verified": 0, "errors": 0}
    stats_lock = asyncio.Lock()
    started_at = time.time()
    pod_label = "+".join(t["label"] for t in pod_targets)
    total_cost_per_hr = round(float(args.cost_per_hr) * len(pod_targets), 2)
    baseline_counts = _read_db_counts()
    _write_live_progress(
        pod_label=pod_label,
        gpu_label=args.gpu_label,
        cost_per_hr=total_cost_per_hr,
        science_model=science_model,
        codebot_model=codebot_model,
        lanes=args.lanes,
        stats=stats,
        started_at=started_at,
        running=True,
        pod_count=len(pod_targets),
    )

    async def _lane(slot_idx: int) -> None:
        tgt = pod_targets[slot_idx % len(pod_targets)]
        drone._OLLAMA_URL_CTX.set(tgt["chat_url"])
        if slot_idx > 0:
            await asyncio.sleep(min(4.0, slot_idx * 0.9))
        while True:
            drone._OLLAMA_URL_CTX.set(tgt["chat_url"])
            async with stats_lock:
                if args.max_cycles > 0 and stats["cycles"] >= args.max_cycles:
                    return
            entry: Optional[Dict[str, Any]] = None
            err_msg = ""
            try:
                entry = await bot.run_cycle(slot_id=slot_idx, use_run_lock=False)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                err_msg = str(exc)

            async with stats_lock:
                if isinstance(entry, dict):
                    stats["cycles"] += 1
                    if entry.get("verified"):
                        stats["verified"] += 1
                    title = str(entry.get("title") or "untitled")[:72]
                    ver_tag = "VERIFIED" if entry.get("verified") else "REJECTED"
                else:
                    stats["errors"] += 1
                    title = err_msg[:72] or "empty/timeout"
                    ver_tag = "ERROR"

                cur_counts = _read_db_counts()
                delta_sft = cur_counts["repair_sft"] - baseline_counts["repair_sft"]
                delta_dpo = cur_counts["dpo_live"] - baseline_counts["dpo_live"]
                print(
                    f"[lane-{slot_idx} @ {tgt['label']}] {ver_tag} · cycles={stats['cycles']} verified={stats['verified']} "
                    f"errors={stats['errors']} (+repair_sft={delta_sft}, +dpo={delta_dpo}) · {title}",
                    flush=True,
                )
                _write_live_progress(
                    pod_label=pod_label,
                    gpu_label=args.gpu_label,
                    cost_per_hr=total_cost_per_hr,
                    science_model=science_model,
                    codebot_model=codebot_model,
                    lanes=args.lanes,
                    stats=stats,
                    started_at=started_at,
                    running=True,
                    pod_count=len(pod_targets),
                )
                if args.max_cycles > 0 and stats["cycles"] >= args.max_cycles:
                    return

    try:
        await asyncio.gather(*[_lane(i) for i in range(args.lanes)])
    finally:
        _write_live_progress(
            pod_label=pod_label,
            gpu_label=args.gpu_label,
            cost_per_hr=total_cost_per_hr,
            science_model=science_model,
            codebot_model=codebot_model,
            lanes=args.lanes,
            stats=stats,
            started_at=started_at,
            running=False,
            pod_count=len(pod_targets),
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for `run_mk5_pod_worker.py`."""
    p = argparse.ArgumentParser(description="Drive ScienceBot Mk5 + CodeBot 2.0 on one or more Runpod GPU Pods.")
    p.add_argument("--pod-id", default="", help="Runpod Pod ID or comma-separated IDs (uses https://<id>-11434.proxy.runpod.net).")
    p.add_argument("--ollama-url", default="", help="Direct Ollama URL or comma-separated URLs override.")
    p.add_argument("--lanes", type=int, default=3, help="Concurrent ScienceBot research lanes (1..12).")
    p.add_argument("--max-cycles", type=int, default=0, help="Stop after N completed cycles (0 = run forever).")
    p.add_argument("--science-model", default="sciencebot-mk5-8b", help="Preferred ScienceBot model tag on Pod.")
    p.add_argument("--codebot-model", default="codebot-8b", help="Preferred CodeBot 2.0 model tag on Pod.")
    p.add_argument("--version-name", default="sciencebot-mk5-pod", help="Recorded sciencebot_version label.")
    p.add_argument("--gpu-label", default="Runpod GPU Pod", help="Human GPU display name for telemetry.")
    p.add_argument("--cost-per-hr", type=float, default=0.69, help="Informational $/hr shown in progress telemetry.")
    p.add_argument("--phase", choices=("frontier", "foundation"), default="frontier", help="Research phase.")
    p.add_argument("--mode", choices=("full", "eco"), default="full", help="ScienceBot debate/referee mode.")
    p.add_argument("--dry-run", action="store_true", help="Resolve Pod URLs and local DB paths without running.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point for CLI execution."""
    args = build_arg_parser().parse_args(argv)
    args.lanes = max(1, min(12, int(args.lanes)))
    if args.dry_run:
        targets = _resolve_multi_pod_targets(
            args.pod_id if (args.pod_id or args.ollama_url) else (os.getenv("RUNPOD_POD_ID") or "dry-run-pod"),
            args.ollama_url,
        )
        summary = {
            "status": "dry_run_ok",
            "pod_count": len(targets),
            "targets": [{"label": lbl, "base_url": bu, "chat_url": cu, "tags_url": tu} for lbl, bu, cu, tu in targets],
            "base_url": targets[0][1],
            "chat_url": targets[0][2],
            "tags_url": targets[0][3],
            "lanes": args.lanes,
            "science_model_pref": args.science_model,
            "codebot_model_pref": args.codebot_model,
            "version_name": args.version_name,
            "science_db_exists": SCIENCE_DB.is_file(),
            "codebot_db_exists": CODEBOT_DB.is_file(),
            "initial_counts": _read_db_counts(),
        }
        print(json.dumps(summary, indent=2), flush=True)
        return 0

    try:
        asyncio.run(_run_worker_async(args))
    except KeyboardInterrupt:
        print("\n[mk5-pod-worker] Stopped by user.", flush=True)
    except requests.RequestException as exc:
        print(f"[mk5-pod-worker] Cannot reach Pod Ollama: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
