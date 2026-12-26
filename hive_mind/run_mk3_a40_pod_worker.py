import asyncio
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

POD_ID = "mdiph85ep6b8du"
POD_URL = f"https://{POD_ID}-11434.proxy.runpod.net/api/chat"

os.environ["BRAIN_PROVIDER"] = "ollama"
os.environ["BRAIN_FALLBACK_PROVIDERS"] = "ollama"
os.environ["GROQ_API_KEY"] = ""
os.environ["SCIENCE_RESEARCH_PHASE"] = "frontier"
os.environ["SCIENCE_ARXIV_GROUNDING"] = "1"
os.environ["SCIENCE_DRONE_DELAY_S"] = "0.02"
os.environ["SCIENCE_BOT_MODE"] = "full"
os.environ["SCIENCE_WORKERS"] = "3"
os.environ["SCIENCE_FAST_REFEREE"] = "1"
os.environ["SCIENCE_SHARDED_MODE"] = "1"
os.environ["OLLAMA_TIMEOUT"] = "240"
os.environ["LIGHT_MODEL"] = "sciencebot-mk3"
os.environ["HEAVY_MODEL"] = "sciencebot-mk3"
os.environ["NANO_MODEL"] = "sciencebot-mk3"
os.environ["SCIENCEBOT_VERSION_NAME"] = "sciencebot-mk3-a40"

sys.path.insert(0, r"c:\dt\hive_mind")
import drone
import science_bot

drone.DroneAgent.OLLAMA_URL = POD_URL
drone.DroneAgent.LIGHT_MODEL = "sciencebot-mk3"
drone.DroneAgent.HEAVY_MODEL = "sciencebot-mk3"
drone.DroneAgent.NANO_MODEL = "sciencebot-mk3"

DB_FILE = Path(r"c:\dt\hive_mind\memory\science.db")
LIVE_FILE = Path(r"c:\dt\hive_mind\memory\training\runpod_live_progress.json")
STATE_FILE = Path(r"c:\dt\hive_mind\memory\training\compete_sciencebot-mk3-a40.json")

CONCURRENT_LANES = int(os.getenv("MK3_CONCURRENT_LANES", "1"))


def _mk3_db_totals() -> tuple[int, int]:
    try:
        with sqlite3.connect(DB_FILE, timeout=15.0) as conn:
            r = conn.execute(
                "SELECT COUNT(*), SUM(CASE WHEN verified=1 THEN 1 ELSE 0 END) "
                "FROM articles WHERE sciencebot_version LIKE 'sciencebot-mk3%'"
            ).fetchone()
            if r:
                return int(r[0] or 0), int(r[1] or 0)
    except Exception:
        pass
    return 0, 0


def update_live(session_cycles: int, session_verified: int, errors: int, elapsed: float) -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    tot_rows, tot_ver = _mk3_db_totals()
    tot_cycles = max(tot_rows, tot_ver)
    STATE_FILE.write_text(
        json.dumps(
            {
                "tag": "sciencebot-mk3-a40",
                "cycles": tot_cycles,
                "verified": tot_ver,
                "errors": errors,
                "elapsed_sec": round(elapsed, 1),
                "updated_at": now_iso,
            }
        ),
        encoding="utf-8",
    )
    rate = round((session_cycles / elapsed) * 3600.0, 1) if (elapsed > 5 and session_cycles > 0) else 0.0
    ver_rate = round((session_verified / elapsed) * 3600.0, 1) if (elapsed > 5 and session_verified > 0) else 0.0
    LIVE_FILE.write_text(
        json.dumps(
            {
                "pod_id": POD_ID,
                "gpu": "NVIDIA A40 48GB",
                "datacenter": "CA-MTL-1",
                "cost_per_hr": 0.59,
                "pod_health": (
                    f"CUDA Fast-Referee ({CONCURRENT_LANES}x2 Slots) · "
                    f"{tot_ver} Verified / {tot_cycles} Mk3 Runs ({rate}/hr)"
                ),
                "pod": f"Runpod A40 ({POD_ID}) · Mk3: {tot_ver}/{tot_cycles}",
                "mode": f"Runpod NVIDIA A40 48GB ({POD_ID} · $0.59/hr) · ScienceBot Mk3 Fast-Referee",
                "cycles": tot_cycles,
                "verified": tot_ver,
                "verified_per_hr": ver_rate,
                "errors": errors,
                "elapsed_sec": round(elapsed, 1),
                "duration_sec": 0,
                "rate_per_hr": rate,
                "updated_at": now_iso,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


async def _run_lane(lane_id: int, stats: dict, t0: float) -> None:
    await asyncio.sleep(lane_id * 1.5)
    bot = science_bot.ScienceBot()
    bot.research_phase = "frontier"
    bot.arxiv_grounding = True
    bot.mode = "full"
    bot.worker_count = 2
    bot.workers_per_run = 2
    bot.inter_call_delay_s = 0.02
    bot.sciencebot_version = "sciencebot-mk3-a40"
    # Stagger domain & 24-slice catalog cursor across lanes so lanes never collide on the same paper/slice
    bot.total_runs = bot.total_runs + (lane_id * 13)
    print(f"[Lane-{lane_id + 1}] Started at cursor={bot.total_runs}", flush=True)

    while True:
        try:
            res = await bot.run_cycle()
            if isinstance(res, dict):
                stats["cycles"] += 1
                if res.get("verified"):
                    stats["verified"] += 1
                print(
                    f"[Lane-{lane_id + 1}] {'VERIFIED' if res.get('verified') else 'REJECTED'} | "
                    f"{str(res.get('title') or '')[:78]}",
                    flush=True,
                )
            else:
                stats["errors"] += 1
        except Exception as exc:
            stats["errors"] += 1
            print(f"[Lane-{lane_id + 1}] cycle error: {exc}", flush=True)
        update_live(stats["cycles"], stats["verified"], stats["errors"], max(1.0, time.time() - t0))
        await asyncio.sleep(0.15)


async def main() -> None:
    stats = {"cycles": 0, "verified": 0, "errors": 0}
    t0 = time.time()
    update_live(0, 0, 0, 1.0)
    print(f"[sciencebot-mk3-a40] Launching {CONCURRENT_LANES} concurrent Fast-Referee lanes -> {POD_URL}", flush=True)
    await asyncio.gather(*[_run_lane(i, stats, t0) for i in range(CONCURRENT_LANES)])


if __name__ == "__main__":
    asyncio.run(main())
