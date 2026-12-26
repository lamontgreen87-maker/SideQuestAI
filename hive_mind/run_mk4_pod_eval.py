"""Run an isolated hit-rate evaluation benchmark for sciencebot-mk4-8b on a Runpod Ollama Pod."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

os.environ["BRAIN_PROVIDER"] = "ollama"
os.environ["BRAIN_FALLBACK_PROVIDERS"] = "ollama"
os.environ["GROQ_API_KEY"] = ""
os.environ["SCIENCE_RESEARCH_PHASE"] = "frontier"
os.environ["SCIENCE_ARXIV_GROUNDING"] = "1"
os.environ["SCIENCE_DRONE_DELAY_S"] = "0.02"
os.environ["SCIENCE_MODE"] = "full"
os.environ["SCIENCE_BOT_MODE"] = "full"
os.environ["SCIENCE_WORKERS_PER_RUN"] = "2"
os.environ["SCIENCE_FAST_REFEREE"] = "1"
os.environ["SCIENCE_SHARDED_MODE"] = "1"
os.environ["OLLAMA_TIMEOUT"] = "240"

sys.path.insert(0, r"c:\dt\hive_mind")
import drone  # noqa: E402
import science_bot  # noqa: E402

DB_FILE = Path(r"c:\dt\hive_mind\memory\science.db")
OUT_JSON = Path(r"c:\dt\hive_mind\memory\training\mk4_8b_eval_stats.json")


def _db_stats(version_name: str, since_iso: str) -> dict:
    with sqlite3.connect(DB_FILE, timeout=15.0) as conn:
        rows = conn.execute(
            """
            SELECT title, domain, verified, experiment_passed, published, confidence, critic_takeaway
            FROM articles
            WHERE sciencebot_version = ? AND created_at >= ?
            ORDER BY rowid ASC
            """,
            (version_name, since_iso),
        ).fetchall()
    total = len(rows)
    verified = sum(1 for r in rows if r[2])
    py_pass = sum(1 for r in rows if r[3])
    published = sum(1 for r in rows if r[4])
    reasons = Counter()
    for r in rows:
        if not r[2]:
            txt = str(r[6] or "unknown")
            reasons[txt.split("|")[0].strip()[:90]] += 1
    return {
        "total": total,
        "verified": verified,
        "hit_rate_pct": round(100.0 * verified / total, 1) if total else 0.0,
        "python_passed": py_pass,
        "python_pass_pct": round(100.0 * py_pass / total, 1) if total else 0.0,
        "published": published,
        "top_rejections": dict(reasons.most_common(6)),
    }


def _write_progress(
    pod_id: str,
    model: str,
    version_name: str,
    lanes: int,
    stats: dict,
    since_iso: str,
    t0: float,
    finished: bool = False,
) -> dict:
    db_summary = _db_stats(version_name, since_iso)
    summary = {
        "pod_id": pod_id,
        "model": model,
        "version_name": version_name,
        "lanes": lanes,
        "elapsed_sec": round(time.time() - t0, 1),
        "session_cycles": stats["cycles"],
        "session_verified": stats["verified"],
        "session_py_pass": stats["py_pass"],
        "errors": stats["errors"],
        "finished": finished,
        **db_summary,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


async def _run_lane(
    lane_id: int,
    pod_id: str,
    model: str,
    version_name: str,
    lanes: int,
    stats: dict,
    since_iso: str,
    t0: float,
    max_cycles: int,
    deadline: float,
) -> None:
    await asyncio.sleep(lane_id * 2.0)
    bot = science_bot.ScienceBot()
    science_bot.set_active_provider("ollama")
    bot.enabled = True
    bot.research_phase = "frontier"
    bot.arxiv_grounding = True
    bot.mode = "full"
    bot.workers_per_run = 2
    bot.inter_call_delay_s = 0.02
    bot.sciencebot_version = version_name
    bot._save_state = lambda: None  # avoid racing/clobbering UI science_feed.json across lanes
    bot._publish_static_site = lambda *a, **k: None  # keep benchmark side-effect free
    bot._submit_to_hub = lambda *a, **k: False

    print(f"[Lane-{lane_id + 1}] Ready at domain cursor={stats['next_cursor']}", flush=True)
    while time.time() < deadline and (stats["cycles"] + stats["in_flight"]) < max_cycles:
        if bot._run_lock.locked():
            await asyncio.sleep(0.5)
            continue
        bot.total_runs = stats["next_cursor"]
        stats["next_cursor"] += 1
        stats["in_flight"] += 1
        t_c = time.time()
        try:
            res = await bot.run_cycle()
            dt_c = time.time() - t_c
            if isinstance(res, dict):
                stats["cycles"] += 1
                is_v = bool(res.get("verified"))
                is_p = bool(res.get("experiment_passed"))
                if is_v:
                    stats["verified"] += 1
                if is_p:
                    stats["py_pass"] += 1
                pct = 100.0 * stats["verified"] / stats["cycles"]
                status = "VERIFIED" if is_v else ("PY_PASS_REJ" if is_p else "REJECTED")
                print(
                    f"[Lane-{lane_id + 1}] #{stats['cycles']} {status} ({dt_c:.1f}s) | "
                    f"Hit: {stats['verified']}/{stats['cycles']} ({pct:.1f}%) | "
                    f"{res.get('domain', '')[:26]} | {str(res.get('title') or '')[:60]}",
                    flush=True,
                )
            else:
                stats["errors"] += 1
                print(
                    f"[Lane-{lane_id + 1}] cycle returned None ({dt_c:.1f}s) err={bot.last_error}",
                    flush=True,
                )
        except Exception as exc:
            stats["errors"] += 1
            print(f"[Lane-{lane_id + 1}] cycle exception: {exc}", flush=True)
        finally:
            stats["in_flight"] = max(0, stats["in_flight"] - 1)
        _write_progress(pod_id, model, version_name, lanes, stats, since_iso, t0, finished=False)
        await asyncio.sleep(0.2)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pod-id", required=True)
    parser.add_argument("--model", default="sciencebot-mk4-8b")
    parser.add_argument("--version-name", default="sciencebot-mk4-8b")
    parser.add_argument("--lanes", type=int, default=2)
    parser.add_argument("--max-cycles", type=int, default=20)
    parser.add_argument("--max-minutes", type=float, default=15.0)
    args = parser.parse_args()

    pod_url = f"https://{args.pod_id}-11434.proxy.runpod.net/api/chat"
    os.environ["LIGHT_MODEL"] = args.model
    os.environ["HEAVY_MODEL"] = args.model
    os.environ["NANO_MODEL"] = args.model
    os.environ["SCIENCEBOT_VERSION_NAME"] = args.version_name
    drone.DroneAgent.OLLAMA_URL = pod_url
    drone.DroneAgent.LIGHT_MODEL = args.model
    drone.DroneAgent.HEAVY_MODEL = args.model
    drone.DroneAgent.NANO_MODEL = args.model
    science_bot.send_phone_alert = lambda *a, **k: None

    # Use independent cursor base cleanly from Mk4-8B count so cycles hit diverse domains
    since_iso = datetime.now(timezone.utc).isoformat()
    start_cursor = int(time.time()) % 100
    stats = {"cycles": 0, "verified": 0, "py_pass": 0, "errors": 0, "in_flight": 0, "next_cursor": start_cursor}
    t0 = time.time()
    deadline = t0 + args.max_minutes * 60.0

    print(
        f"[{args.version_name}] Eval start: {args.lanes} lanes -> {pod_url} "
        f"(model={args.model}, max_cycles={args.max_cycles}, max_minutes={args.max_minutes})",
        flush=True,
    )
    await asyncio.gather(
        *[
            _run_lane(i, args.pod_id, args.model, args.version_name, args.lanes, stats, since_iso, t0, args.max_cycles, deadline)
            for i in range(args.lanes)
        ]
    )
    summary = _write_progress(
        args.pod_id, args.model, args.version_name, args.lanes, stats, since_iso, t0, finished=True
    )
    print("=== EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
