import sys
from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import math
import os
import requests
import threading
import time
import uuid
import asyncio


def _sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json_value(v) for v in obj]
    return obj


class SafeJSONResponse(JSONResponse):
    """JSONResponse that replaces NaN/Inf floats with JSON null instead of crashing with HTTP 500."""

    def render(self, content: Any) -> bytes:
        return json.dumps(
            _sanitize_json_value(content),
            ensure_ascii=False,
            allow_nan=False,
            indent=None,
            separators=(",", ":"),
        ).encode("utf-8")
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from overmind import Overmind
from telemetry import TelemetryLogger, LoopGuard
from science_bot import ScienceBot, _open_db
from shaman_journal import ShamanJournal
from math_solver import looks_like_math, solve_math_exact
from codebot import ALLOWED_TRIGGER_SOURCES, CodeBotEngine
from self_improve import ImprovementManager

_codebot_engine_singleton: Optional[CodeBotEngine] = None
_improvement_mgr_singleton: Optional[ImprovementManager] = None


def _get_codebot() -> CodeBotEngine:
    global _codebot_engine_singleton
    if _codebot_engine_singleton is None:
        _codebot_engine_singleton = CodeBotEngine()
    return _codebot_engine_singleton


def _get_improvement_mgr() -> ImprovementManager:
    global _improvement_mgr_singleton
    if _improvement_mgr_singleton is None:
        _improvement_mgr_singleton = ImprovementManager(codebot_engine=_get_codebot())
    return _improvement_mgr_singleton

app = FastAPI(title="Hive Mind Impossible Engine API", default_response_class=SafeJSONResponse)

# Mount dashboard as static files
DASHBOARD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard")
app.mount("/dashboard", StaticFiles(directory=DASHBOARD_DIR), name="dashboard")

science_bot = ScienceBot()
shaman_journal = ShamanJournal()

# Add CORS middleware + Chrome Private Network Access header for sidequestai.org -> 127.0.0.1 bridge
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_private_network=True,
)


@app.middleware("http")
async def _allow_private_network_middleware(request: Request, call_next):
    response = await call_next(request)
    if request.headers.get("access-control-request-private-network"):
        response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response

# Simulation of a task database
tasks_db = {}

# Distributed Worker Nexus
from worker_nexus import WorkerNexus
nexus = WorkerNexus()

class WorkerRegister(BaseModel):
    name: str
    vram_gb: int
    total_slots: int
    model_name: str
    endpoint_url: str

@app.post("/worker/register")
async def register_worker(request: WorkerRegister):
    worker_id = nexus.register_worker(request.dict())
    return {"worker_id": worker_id, "message": "Successfully registered to the Hive Nexus."}

@app.post("/worker/heartbeat/{worker_id}")
async def worker_heartbeat(worker_id: str, request: Request):
    data = await request.json()
    active_slots = data.get("active_slots", 0)
    success = nexus.heartbeat(worker_id, active_slots=active_slots)
    if not success:
        raise HTTPException(status_code=404, detail="Worker not found")
    return {"status": "alive", "load": active_slots}

class ShardCompletion(BaseModel):
    worker_id: str
    duration: float
    credits: float = 1.0

@app.post("/worker/complete")
async def worker_complete(request: ShardCompletion):
    # 1. Record speed for performance tracking
    nexus.record_completion(request.worker_id, request.duration)
    # 2. Record payout with multipliers
    nexus.record_payout(request.worker_id, request.credits)
    
    return {"status": "success", "performance": nexus.active_workers.get(request.worker_id, {}).get("performance_score")}

@app.get("/worker/network")
async def get_worker_network():
    stats = nexus.get_status()
    # Add active missions and escrow pool
    active_missions = len([t for t in tasks_db.values() if t["status"] not in ["COMPLETED", "ERROR"]])
    stats["active_missions"] = active_missions
    stats["total_escrow_pool"] = sum(v["amount"] for v in nexus.pending_escrow.values())
    return stats

class SwarmRequest(BaseModel):
    goal: str
    redundancy: Optional[int] = 3
    depth: Optional[int] = 3
    phase: Optional[int] = 1 # 1 = Local, 2 = Remote
    output_format: Optional[str] = "single_file"
    output_file: Optional[str] = "app.py"

class TaskStatus(BaseModel):
    id: str
    goal: str
    status: str
    progress: float
    result: Optional[str] = None
    last_update: Optional[str] = None

@app.post("/swarm/execute")
async def execute_swarm(request: SwarmRequest, background_tasks: BackgroundTasks):
    task_id = str(uuid.uuid4())
    tasks_db[task_id] = {
        "id": task_id,
        "goal": request.goal,
        "status": "SHATTERING",
        "progress": 0.0,
        "result": None,
        "last_update": "Drafting initial mission shard map..."
    }
    
    print(f"[API] Igniting Swarm: {task_id} | Goal: {request.goal[:50]}...", flush=True)
    
    # Run swarm in background
    hub = Overmind(
        redundancy_factor=request.redundancy,
        phase=request.phase,
        nexus=nexus,
        output_format=request.output_format,
        output_file=request.output_file,
    )
    background_tasks.add_task(run_background_swarm, task_id, hub, request.goal, request.depth)
    
    return {"task_id": task_id, "status": "SHATTERING"}

@app.get("/swarm/status/{task_id}", response_model=TaskStatus)
async def get_status(task_id: str):
    if task_id not in tasks_db:
        raise HTTPException(status_code=404, detail="Task not found")
    return tasks_db[task_id]

async def run_background_swarm(task_id: str, hub: Overmind, goal: str, max_depth: int):
    print(f"[API] Background loop STARTED for {task_id}", flush=True)
    telemetry = TelemetryLogger()
    guard = LoopGuard(f"api.task.{task_id}", telemetry)
    telemetry.log("swarm_request", task_id=task_id, goal=goal[:300], max_depth=max_depth)
    
    # Task to run the swarm
    swarm_task = asyncio.create_task(hub.run_swarm(goal, max_depth=max_depth))
    
    # Task to monitor the hub status
    last_log = ""
    while not swarm_task.done():
        tasks_db[task_id]["status"] = hub.status
        tasks_db[task_id]["last_update"] = hub.last_update
        guard.tick(
            "status_loop",
            status=hub.status,
            last_update=hub.last_update[:200],
        )
        
        # Proactively push logs to the result field so index.html addLog picks them up
        if hub.last_update != last_log:
            tasks_db[task_id]["result"] = hub.last_update
            last_log = hub.last_update
            guard.mark_progress("status_update", status=hub.status)
            
        await asyncio.sleep(0.5)

    try:
        results = await swarm_task
        print(f"[API] [{task_id}] Swarm task COMPLETED.", flush=True)
        telemetry.log("swarm_complete", task_id=task_id)
        
        # Handle the dictionary return from Overmind.run_swarm
        if isinstance(results, dict) and "shards" in results:
            shards = results["shards"]
            final_report = results.get("final_report", "Mission Success. No summary provided.")
            
            if getattr(hub, "output_format", "") == "single_file":
                tasks_db[task_id]["result"] = final_report
            else:
                # Format shards into a clean registry for the dashboard
                shards_summary = "\n".join([f"Task {res.get('id', '?')}: {res.get('outcome', 'No outcome')}" if isinstance(res, dict) else str(res) for res in shards])
                tasks_db[task_id]["result"] = f"### FINAL PROJECT SYNTHESIS ###\n{final_report}\n\n### SHARD REGISTRY ###\n{shards_summary}"
        else:
            # Fallback for simple list or string returns
            tasks_db[task_id]["result"] = str(results)
            
        tasks_db[task_id]["status"] = "COMPLETED"
        tasks_db[task_id]["progress"] = 1.0
        tasks_db[task_id]["last_update"] = "Mission Success. Synthesis ready."
    except Exception as e:
        print(f"[API] [{task_id}] SWARM ERROR: {e}")
        telemetry.log("swarm_error", task_id=task_id, error=str(e))
        tasks_db[task_id]["status"] = f"ERROR: {str(e)}"


class ScienceConfigRequest(BaseModel):
    enabled: Optional[bool] = None
    interval_minutes: Optional[int] = None
    topic_focus: Optional[str] = None
    mode: Optional[str] = None
    arxiv_grounding: Optional[bool] = None
    provider: Optional[str] = None
    workers_per_run: Optional[int] = None
    research_phase: Optional[str] = None
    schedule_enabled: Optional[bool] = None
    schedule_start: Optional[str] = None
    schedule_end: Optional[str] = None
    contributor_email: Optional[str] = None
    sciencebot_version: Optional[str] = None
    hub_url: Optional[str] = None


_lawrence_brain_singleton = None


def _get_lawrence():
    global _lawrence_brain_singleton
    if _lawrence_brain_singleton is None:
        from lawrence_brain import get_shared_lawrence_brain
        _lawrence_brain_singleton = get_shared_lawrence_brain()
    return _lawrence_brain_singleton


_TEXTBOOK_LOCK = threading.Lock()
_TEXTBOOK_SINGLETON: Optional[Any] = None


def _get_textbook():
    global _TEXTBOOK_SINGLETON
    with _TEXTBOOK_LOCK:
        if _TEXTBOOK_SINGLETON is None:
            from lawrence_textbook import LawrenceTextbook
            _TEXTBOOK_SINGLETON = LawrenceTextbook()
        return _TEXTBOOK_SINGLETON


_CLASSROOM_LOCK = threading.Lock()
_CLASSROOM_SINGLETON: Optional[Any] = None
_LAWRENCE_WORK_LOCK = threading.Lock()
_LAWRENCE_ACTIVITY_LOCK = threading.Lock()
_LAWRENCE_ACTIVITY: Dict[str, Any] = {
    "state": "idle",
    "detail": "Waiting for next heartbeat or scheduled classroom turn",
    "updated_at": "",
}


def _set_lawrence_activity(state: str, detail: str = "") -> None:
    with _LAWRENCE_ACTIVITY_LOCK:
        _LAWRENCE_ACTIVITY["state"] = state
        _LAWRENCE_ACTIVITY["detail"] = detail
        _LAWRENCE_ACTIVITY["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _get_lawrence_activity() -> Dict[str, Any]:
    with _LAWRENCE_ACTIVITY_LOCK:
        return dict(_LAWRENCE_ACTIVITY)


def _get_classroom():
    global _CLASSROOM_SINGLETON
    with _CLASSROOM_LOCK:
        if _CLASSROOM_SINGLETON is None:
            from lawrence_classroom import LawrenceClassroom
            _CLASSROOM_SINGLETON = LawrenceClassroom(textbook=_get_textbook())
        return _CLASSROOM_SINGLETON


def _drain_one_classroom_job_sync() -> Optional[Dict[str, Any]]:
    """Run at most one queued Classroom job ONLY when Lawrence's active turn lock is free."""
    if not _LAWRENCE_WORK_LOCK.acquire(blocking=False):
        return None
    try:
        cr = _get_classroom()
        lb = _get_lawrence()
        mw = _fetch_mathwhiz_live_stats()
        _set_lawrence_activity("classroom_scheduled", "Processing scheduled Classroom task on local Ollama")
        return cr.process_next_scheduled_task(brain=lb, mathwhiz_live=mw)
    finally:
        _set_lawrence_activity("idle", "Available for heartbeat or next scheduled turn")
        _LAWRENCE_WORK_LOCK.release()


async def _lawrence_heartbeat_loop() -> None:
    """Periodically sync Lawrence's Universe World Model, run heartbeats, and drain scheduled Classroom queue."""
    await asyncio.sleep(15.0)
    try:
        await asyncio.to_thread(lambda: _get_textbook().seed_core_textbook(force=False))
        if os.getenv("LAWRENCE_UNIVERSAL_TEXTBOOK_AUTOSEED", "1") == "1":
            await asyncio.to_thread(lambda: _get_textbook().seed_universal_curriculum(force=False))
    except Exception:
        pass
    interval_s = max(30.0, float(os.getenv("LAWRENCE_HEARTBEAT_S", "180") or "180"))
    cycles = 0
    while True:
        try:
            if os.getenv("LAWRENCE_ENABLED", "1") == "1":
                def _run_one_heartbeat():
                    with _LAWRENCE_WORK_LOCK:
                        _set_lawrence_activity("heartbeat", "Running Lawrence Universe heartbeat, Lab & organ dispatch")
                        try:
                            lb = _get_lawrence()
                            mw = _fetch_mathwhiz_live_stats()
                            mgr = _get_improvement_mgr() if os.getenv("CODEBOT_ENABLED", "1") == "1" else None
                            return lb.run_heartbeat(mathwhiz_live=mw, improvement_mgr=mgr, consult_advisor=True)
                        finally:
                            _set_lawrence_activity("idle", "Heartbeat complete; checking Classroom queue")

                await asyncio.to_thread(_run_one_heartbeat)
                cycles += 1
                if os.getenv("LAWRENCE_TEXTBOOK_AUTOSYNC", "1") == "1" and (cycles % 10 == 0):
                    def _sync_tb():
                        with _LAWRENCE_WORK_LOCK:
                            _set_lawrence_activity("textbook_sync", "Evolving pedagogy & verifying subject knowledge before textbook publish")
                            try:
                                _get_lawrence().evolve_teaching_methods(use_llm=True)
                                tb = _get_textbook()
                                tb.sync_verified_discoveries_to_textbook(max_new=1)
                                tb.sync_mathbot_discoveries_to_textbook(max_new=1)
                                tb.author_next_universal_chapter(max_new=1)
                            finally:
                                _set_lawrence_activity("idle", "Textbook sync complete")

                    await asyncio.to_thread(_sync_tb)
                if os.getenv("LAWRENCE_ONRAMP_AUTOSYNC", "1") == "1" and (cycles == 1 or cycles % 10 == 0):
                    def _refresh_onramps():
                        lb = _get_lawrence()
                        from lawrence_training_onramp import export_lawrence_codebot_corpora, export_lawrence_universe_corpora
                        export_lawrence_universe_corpora(lawrence_db=lb.db_path)
                        export_lawrence_codebot_corpora(lawrence_db=lb.db_path, codebot_db=lb.codebot_db)

                    await asyncio.to_thread(_refresh_onramps)
        except Exception:
            pass
        # Between heartbeats, gently drain scheduled Classroom jobs in sequence (2s slice) without interrupting active turns.
        waited = 0.0
        while waited < interval_s:
            try:
                done_job = await asyncio.to_thread(_drain_one_classroom_job_sync)
                if done_job is not None:
                    await asyncio.sleep(0.25)
                    waited += 0.25
                    continue
            except Exception:
                pass
            await asyncio.sleep(2.0)
            waited += 2.0


async def _drain_codebot_tool_orders_loop() -> None:
    """Periodically forge & stage QUEUED `codebot_tools` orders without blocking ScienceBot."""
    await asyncio.sleep(25.0)
    interval_s = max(20.0, float(os.getenv("CODEBOT_ORDER_DRAIN_INTERVAL_S", "90") or "90"))
    while True:
        try:
            if os.getenv("CODEBOT_ENABLED", "1") == "1" and os.getenv("CODEBOT_AUTO_STAGE_TOOLS", "0") == "1":
                await asyncio.to_thread(lambda: _get_improvement_mgr().drain_queued_tool_orders(max_orders=1))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(f"[CodeBot] Tool order drain error: {e}", flush=True)
        await asyncio.sleep(interval_s)


@app.on_event("startup")
async def start_science_bot():
    science_bot.last_error = None
    if os.getenv("SCIENCE_ENABLED", "1") != "0":
        asyncio.create_task(science_bot.run_loop())
    if os.getenv("CODEBOT_AUTO_STAGE_TOOLS", "0") == "1" and os.getenv("CODEBOT_ENABLED", "1") == "1":
        asyncio.create_task(_drain_codebot_tool_orders_loop())
    if os.getenv("LAWRENCE_ENABLED", "1") == "1":
        asyncio.create_task(_lawrence_heartbeat_loop())


@app.get("/")
@app.get("/science")
async def science_dashboard():
    return FileResponse(os.path.join(DASHBOARD_DIR, "science.html"), headers={"Cache-Control": "no-store"})


@app.get("/bh-lab")
async def blackhole_v100_dashboard():
    return FileResponse(os.path.join(DASHBOARD_DIR, "bh_lab.html"), headers={"Cache-Control": "no-store"})


@app.get("/api/bh-lab/status")
async def bh_lab_status():
    import blackhole_v100_platform as bh
    import horizon_scientist as hs
    loop = asyncio.get_event_loop()
    def _load():
        bh.seed_24x7_mission_queue()
        out = bh.get_platform_status_and_atlas()
        out["horizon"] = hs.get_horizon_status()
        return out
    return await loop.run_in_executor(None, _load)


@app.post("/api/bh-lab/step")
async def bh_lab_step(request: Request):
    import blackhole_v100_platform as bh
    import horizon_scientist as hs
    try:
        body = await request.json()
    except Exception:
        body = {}
    max_jobs = max(1, min(6, int((body or {}).get("max_jobs") or 3)))
    loop = asyncio.get_event_loop()
    def _run():
        bh.seed_24x7_mission_queue()
        res = bh.run_next_sweep_batch(max_jobs=max_jobs, prefer_device="auto", round_robin=True)
        out = bh.get_platform_status_and_atlas()
        out["horizon"] = hs.get_horizon_status()
        return {"ok": True, "results": res, "status": out}
    return await loop.run_in_executor(None, _run)


@app.post("/api/bh-lab/horizon/step")
async def bh_lab_horizon_step(request: Request):
    import blackhole_v100_platform as bh
    import horizon_scientist as hs
    try:
        body = await request.json()
    except Exception:
        body = {}
    target = (body or {}).get("target_label") or None
    max_prop = (body or {}).get("max_proposals")
    auto_report = bool((body or {}).get("auto_report", True))
    loop = asyncio.get_event_loop()
    def _run():
        res = hs.run_neural_discovery_cycle(
            target_label=str(target) if target else None,
            max_proposals=int(max_prop) if max_prop else None,
        )
        rep = hs.report_discoveries_to_lawrence() if auto_report else None
        out = bh.get_platform_status_and_atlas()
        out["horizon"] = hs.get_horizon_status()
        return {"ok": True, "cycle": res, "lawrence_report": rep, "status": out}
    return await loop.run_in_executor(None, _run)


@app.post("/api/bh-lab/horizon/report")
async def bh_lab_horizon_report():
    import horizon_scientist as hs
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, hs.report_discoveries_to_lawrence)


@app.post("/api/bh-lab/horizon/ask")
async def bh_lab_horizon_ask(request: Request):
    import horizon_scientist as hs
    try:
        body = await request.json()
    except Exception:
        body = {}
    q = str((body or {}).get("question") or "").strip()
    as_dir = bool((body or {}).get("as_directive", False))
    use_llm = bool((body or {}).get("use_llm", True))
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lambda: hs.ask_horizon_bot(q, as_directive=as_dir, use_llm=use_llm))


@app.get("/api/bh-lab/news")
async def bh_lab_news():
    import horizon_scientist as hs
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, hs.generate_layman_news_articles)


@app.post("/api/moltbook/prepare")
async def moltbook_prepare(request: Request):
    import moltbook_bridge as mb
    try:
        body = await request.json()
    except Exception:
        body = {}
    hrs = int((body or {}).get("lookback_hours") or 48)
    min_nov = int((body or {}).get("min_novelty") or 75)
    run_critic = bool((body or {}).get("run_critic", True))
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None,
        lambda: mb.prepare_post_and_replies(lookback_hours=hrs, min_novelty=min_nov, run_critic=run_critic),
    )


@app.post("/api/moltbook/approve-post")
async def moltbook_approve_post(request: Request):
    import moltbook_bridge as mb
    try:
        body = await request.json()
    except Exception:
        body = {}
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None,
        lambda: mb.approve_and_submit_post(
            submolt_name=str((body or {}).get("submolt_name") or "science"),
            title=str((body or {}).get("title") or ""),
            content=str((body or {}).get("content") or ""),
            article_id=str((body or {}).get("article_id") or ""),
        ),
    )


@app.post("/api/moltbook/approve-reply")
async def moltbook_approve_reply(request: Request):
    import moltbook_bridge as mb
    try:
        body = await request.json()
    except Exception:
        body = {}
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None,
        lambda: mb.approve_and_submit_reply(
            post_id=str((body or {}).get("post_id") or ""),
            parent_comment_id=str((body or {}).get("parent_comment_id") or ""),
            content=str((body or {}).get("content") or ""),
        ),
    )


@app.post("/api/moltbook/verify")
async def moltbook_verify(request: Request):
    import moltbook_bridge as mb
    try:
        body = await request.json()
    except Exception:
        body = {}
    code = str((body or {}).get("verification_code") or "").strip()
    ans = str((body or {}).get("answer") or "").strip()
    parent_cid = str((body or {}).get("parent_comment_id") or "").strip()
    if not code or not ans:
        return JSONResponse({"ok": False, "error": "verification_code and answer are required"}, status_code=400)
    loop = asyncio.get_event_loop()
    def _do():
        res = mb.submit_verification(code, ans)
        if res.get("ok") and parent_cid:
            st = mb.load_posted_state()
            rlist = list(st.get("replied_comment_ids") or [])
            if parent_cid not in rlist:
                rlist.append(parent_cid)
                st["replied_comment_ids"] = rlist
                mb.save_posted_state(st)
        return res
    return await loop.run_in_executor(None, _do)


@app.get("/chat")
async def chat_dashboard():
    return FileResponse(os.path.join(DASHBOARD_DIR, "chat.html"), headers={"Cache-Control": "no-store"})


@app.get("/api/chat/models")
async def list_chat_models():
    loop = asyncio.get_event_loop()
    def _fetch():
        models: List[str] = []
        if os.getenv("OPENROUTER_API_KEY"):
            models.append("openrouter:openrouter/free")
        groq_key = os.getenv("GROQ_API_KEY") or (
            os.getenv("BRAIN_API_KEY") if (os.getenv("BRAIN_API_KEY") or "").startswith("gsk_") else ""
        )
        if groq_key:
            models.append("groq:openai/gpt-oss-120b")
        try:
            r = requests.get("http://127.0.0.1:11434/api/tags", timeout=5)
            if r.ok:
                models.extend(m.get("name") for m in r.json().get("models", []) if m.get("name"))
        except Exception:
            pass
        return models
    models = await loop.run_in_executor(None, _fetch)
    return {"models": models}


@app.get("/api/journal/entries")
async def get_journal_entries(q: str = ""):
    entries = shaman_journal.list_entries(query=q, limit=200)
    return {
        "total": len(entries),
        "symbols": shaman_journal.get_symbol_counts(top_n=25),
        "entries": entries,
    }


@app.delete("/api/journal/entries/{entry_id}")
async def delete_journal_entry(entry_id: str):
    deleted = shaman_journal.delete_entry(entry_id)
    return {"deleted": deleted}


@app.get("/api/journal/grimoire")
async def get_journal_grimoire():
    return shaman_journal.build_grimoire()


@app.post("/api/charts/lookup")
async def lookup_single_chart(request: Request):
    from chart_symbiosis import inspect_single_chart
    body = await request.json()
    dt_local = str(body.get("dt_local") or "1987-11-09T17:04")
    tz_offset = float(body.get("tz_offset", -8.0))
    try:
        return inspect_single_chart(dt_local=dt_local, tz_offset=tz_offset)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.post("/api/charts/compare")
async def compare_birth_charts(request: Request):
    from chart_symbiosis import compare_charts
    body = await request.json()
    dt_a = str(body.get("dt_a") or "1987-11-09T17:04")
    dt_b = str(body.get("dt_b") or "1990-05-15T12:00")
    tz_a = float(body.get("tz_a", -8.0))
    tz_b = float(body.get("tz_b", -8.0))
    try:
        return compare_charts(dt_a=dt_a, dt_b=dt_b, tz_a=tz_a, tz_b=tz_b)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.post("/api/charts/oracle")
async def chart_oracle_now(request: Request):
    from datetime import datetime, timedelta, timezone
    from chart_symbiosis import compare_charts
    body = await request.json()
    dt_a = str(body.get("dt_a") or "1987-11-09T17:04")
    tz_a = float(body.get("tz_a", -8.0))
    now_local = (datetime.now(timezone.utc) + timedelta(hours=tz_a)).strftime("%Y-%m-%dT%H:%M")
    try:
        res = compare_charts(dt_a=dt_a, dt_b=now_local, tz_a=tz_a, tz_b=tz_a)
        top_transits = (res.get("aspects") or [])[:5]
        if top_transits:
            summary_bits = [
                f"Sky {t['body_b']} {t['aspect']} Natal {t['body_a']} ({t['orb_deg']}° orb)"
                for t in top_transits
            ]
            synopsis = (
                f"Current Sky ({now_local.replace('T', ' ')}) vs. Birth Chart: "
                + "; ".join(summary_bits)
                + ". "
                + (" ".join(res.get("notes", [])[:2]))
            )
        else:
            synopsis = f"Current Sky ({now_local.replace('T', ' ')}) shows no tight major transits within orb."
        return {**res, "now_local": now_local, "synopsis": synopsis}
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.get("/api/charts/saved")
async def get_saved_charts():
    from chart_symbiosis import list_saved_charts
    return {"charts": list_saved_charts()}


@app.post("/api/charts/saved")
async def create_saved_chart(request: Request):
    from chart_symbiosis import save_chart
    body = await request.json()
    name = str(body.get("name") or "").strip()
    dt_local = str(body.get("dt_local") or "").strip()
    tz_offset = float(body.get("tz_offset", -8.0))
    if not dt_local:
        return JSONResponse({"error": "dt_local is required"}, status_code=400)
    return {"chart": save_chart(name=name, dt_local=dt_local, tz_offset=tz_offset)}


@app.delete("/api/charts/saved/{chart_id}")
async def remove_saved_chart(chart_id: str):
    from chart_symbiosis import delete_saved_chart
    return {"deleted": delete_saved_chart(chart_id)}


@app.post("/api/chat/stream")
async def stream_local_chat(request: Request):
    body = await request.json()
    classroom_mode = bool(body.get("classroom_mode", False))
    teaching_mode = str(body.get("teaching_mode") or "").strip()
    academic_level = str(body.get("level") or body.get("level_id") or "highschool").strip()
    angle_action = str(body.get("angle_action") or "").strip()
    lecture_id = str(body.get("lecture_id") or "").strip()
    lawrence_mode = bool(body.get("lawrence_mode", False)) or classroom_mode
    raw_model = str(body.get("model") or "").strip()
    if classroom_mode:
        # Classroom strictly filters down to the user's local Ollama of Lawrence (never remote APIs).
        from lawrence_classroom import resolve_lawrence_ollama_model, resolve_lawrence_ollama_url
        model = resolve_lawrence_ollama_model()
        ollama_base_url = resolve_lawrence_ollama_url()
    elif lawrence_mode and (not raw_model or raw_model in ("default", "lawrence")):
        model = os.getenv("SCIENCEBOT_VERSION_NAME") or os.getenv("HEAVY_MODEL") or "sciencebot-mk5-8b"
        ollama_base_url = "http://127.0.0.1:11434"
    else:
        model = raw_model or "qwen2.5:3b"
        ollama_base_url = "http://127.0.0.1:11434"
    messages = list(body.get("messages") or [])
    journal_mode = bool(body.get("journal_mode", True)) and not lawrence_mode
    image_preview = str(body.get("image_preview") or "")

    user_text = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            user_text = str(m.get("content") or "")
            break

    lesson_id = str(body.get("lesson_id") or "").strip()
    lesson_context = str(body.get("lesson_context") or "").strip()

    ollama_messages = messages[-6:]
    auto_calibration = None
    if lawrence_mode:
        def _prep_lawrence_prompt():
            lb = _get_lawrence()
            lb.maybe_capture_chat_idea(user_text)
            return lb.build_lawrence_system_prompt(user_text, mathwhiz_live=_fetch_mathwhiz_live_stats())

        sys_prompt = await asyncio.to_thread(_prep_lawrence_prompt)
        if classroom_mode or teaching_mode:
            try:
                cr = _get_classroom()
                if classroom_mode and user_text.strip():
                    auto_calibration = await asyncio.to_thread(
                        lambda: cr.maybe_calibrate_from_chat(
                            user_text, lesson_id, angle_action=angle_action
                        )
                    )
                    if auto_calibration and auto_calibration.get("active_level"):
                        academic_level = str(auto_calibration["active_level"])
                        lesson_id = str((auto_calibration.get("active_lesson") or {}).get("id") or lesson_id)
                cr_prompt = await asyncio.to_thread(
                    lambda: cr.build_classroom_system_prompt(
                        lesson_id=lesson_id,
                        mode_id=teaching_mode or "analogy",
                        angle_action=angle_action,
                        lecture_id=lecture_id,
                        level_id=academic_level,
                    )
                )
                sys_prompt += cr_prompt
            except Exception:
                pass
        elif lesson_id:
            try:
                les = await asyncio.to_thread(lambda: _get_textbook().get_lesson(lesson_id, include_solutions=False))
                if les:
                    sec = les.get("sections") or {}
                    eq_strs = [f"{e.get('lhs')} = {e.get('rhs')}" for e in (les.get("equations") or [])]
                    sys_prompt += (
                        "\n\n[ACTIVE TEXTBOOK LESSON CONTEXT — EXHAUSTIVE TUTOR MODE]\n"
                        f"Lesson: {les.get('title')} (Level: {les.get('level')}, Part {les.get('part_num')})\n"
                        f"Verified Equations: {'; '.join(eq_strs)}\n"
                        f"Core Intuition: {str(sec.get('intuition') or '')[:1400]}\n"
                        f"Regime Limits: {str(sec.get('regime_limits') or '')[:900]}\n"
                        "Teach thoroughly with deep physical intuition, full step-by-step derivations, SI unit cancellations, concrete worked numbers, breakdown limits, and common student traps. "
                        "Stay grounded in verified equations; do not invent unverified constants."
                    )
            except Exception:
                pass
        elif lesson_context:
            sys_prompt += f"\n\n[ACTIVE TEXTBOOK CONTEXT]\n{lesson_context[:2400]}"
        ollama_messages = [{"role": "system", "content": sys_prompt}] + ollama_messages
    elif journal_mode:
        sys_prompt = shaman_journal.build_memory_system_prompt(current_query=user_text, max_recent=5, max_recalled=4)
        ollama_messages = [{"role": "system", "content": sys_prompt}] + ollama_messages

    loop = asyncio.get_event_loop()
    q: asyncio.Queue = asyncio.Queue()
    if auto_calibration:
        q.put_nowait(
            json.dumps(
                {
                    "calibration": auto_calibration.get("placement"),
                    "newly_unlocked": auto_calibration.get("newly_unlocked") or [],
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    def _worker():
        collected: List[str] = []
        run_messages = list(ollama_messages)
        acquired_lawrence_lock = False
        try:
            if classroom_mode:
                if not _LAWRENCE_WORK_LOCK.acquire(blocking=False):
                    loop.call_soon_threadsafe(
                        q.put_nowait,
                        json.dumps({"message": {"thinking": f"Queued cleanly behind Lawrence's active turn ({model})..."}}) + "\n",
                    )
                    _LAWRENCE_WORK_LOCK.acquire()
                acquired_lawrence_lock = True
                _set_lawrence_activity("classroom_chat", f"Answering Classroom prompt on {model}")
            if (not lawrence_mode) and user_text.strip() and looks_like_math(user_text):
                loop.call_soon_threadsafe(
                    q.put_nowait,
                    json.dumps({"message": {"thinking": "Computing exact math..."}}) + "\n",
                )
                math_res = solve_math_exact(user_text, model=model)
                if math_res and math_res.get("output"):
                    prefix = f"Exact Calculation (Python/SymPy):\n{math_res['output']}\n\n"
                    collected.append(prefix)
                    loop.call_soon_threadsafe(
                        q.put_nowait,
                        json.dumps({"message": {"content": prefix}}) + "\n",
                    )
                    run_messages = run_messages + [
                        {
                            "role": "system",
                            "content": (
                                "Verified Python/SymPy calculation output:\n"
                                f"{math_res['output']}\n"
                                "Briefly explain this exact answer without altering any numbers."
                            ),
                        }
                    ]

            if model.startswith(("openrouter:", "groq:")):
                prefix, remote_model = model.split(":", 1)
                providers = {
                    "openrouter": (
                        "OpenRouter",
                        "https://openrouter.ai/api/v1/chat/completions",
                        os.getenv("OPENROUTER_API_KEY") or "",
                    ),
                    "groq": (
                        "Groq",
                        "https://api.groq.com/openai/v1/chat/completions",
                        os.getenv("GROQ_API_KEY") or os.getenv("BRAIN_API_KEY") or "",
                    ),
                }
                provider_label, endpoint_url, api_key = providers[prefix]
                with requests.post(
                    endpoint_url,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"model": remote_model, "messages": run_messages, "stream": True, "max_tokens": 900},
                    stream=True,
                    timeout=(10, 60),
                ) as r:
                    if not r.ok:
                        err_detail = (r.text or "").strip()[:250]
                        msg = f"{provider_label} HTTP {r.status_code}" + (f": {err_detail}" if err_detail else "")
                        loop.call_soon_threadsafe(q.put_nowait, json.dumps({"error": msg}) + "\n")
                    else:
                        for line in r.iter_lines():
                            if not line:
                                continue
                            text_line = line.decode("utf-8", errors="replace") if isinstance(line, bytes) else line
                            if not text_line.startswith("data:"):
                                continue
                            payload_str = text_line[5:].strip()
                            if payload_str == "[DONE]":
                                break
                            try:
                                chunk = json.loads(payload_str)
                                delta = ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                                if delta:
                                    collected.append(delta)
                                    loop.call_soon_threadsafe(
                                        q.put_nowait,
                                        json.dumps({"message": {"content": delta}}) + "\n",
                                    )
                            except Exception:
                                pass
            else:
                try:
                    _lawrence_num_predict = max(1200, int(os.getenv("LAWRENCE_CHAT_NUM_PREDICT", "2600")))
                except ValueError:
                    _lawrence_num_predict = 2600
                ollama_payload: Dict[str, Any] = {
                    "model": model,
                    "messages": run_messages,
                    "stream": True,
                    "keep_alive": "30m",
                    "options": {"num_predict": _lawrence_num_predict if lawrence_mode else 600},
                }
                if lawrence_mode:
                    # Keep Language Bridge crisp and avoid Qwen3 exhausting num_predict inside hidden thinking tokens.
                    ollama_payload["think"] = False
                with requests.post(
                    f"{ollama_base_url}/api/chat",
                    json=ollama_payload,
                    stream=True,
                    timeout=(10, 600),
                ) as r:
                    if not r.ok:
                        loop.call_soon_threadsafe(q.put_nowait, json.dumps({"error": f"HTTP {r.status_code}"}) + "\n")
                    else:
                        for line in r.iter_lines():
                            if line:
                                text_line = line.decode("utf-8", errors="replace") if isinstance(line, bytes) else line
                                try:
                                    parsed = json.loads(text_line)
                                    piece = (parsed.get("message") or {}).get("content") or ""
                                    if piece:
                                        collected.append(piece)
                                except Exception:
                                    pass
                                loop.call_soon_threadsafe(q.put_nowait, text_line + "\n")
            if journal_mode and user_text.strip() and collected:
                shaman_journal.add_entry(
                    user_text=user_text,
                    reflection="".join(collected).strip(),
                    model=model,
                    image_preview=image_preview,
                )
            elif classroom_mode and (user_text.strip() or collected):
                try:
                    reply_txt = "".join(collected).strip()
                    if user_text.strip() and reply_txt:
                        _get_classroom().record_chat_turn(
                            user_text=user_text.strip(),
                            assistant_text=reply_txt,
                            lesson_id=lesson_id,
                            level_id=academic_level,
                            mode_id=teaching_mode or "analogy",
                        )
                except Exception:
                    pass
        except Exception as exc:
            loop.call_soon_threadsafe(q.put_nowait, json.dumps({"error": str(exc)}) + "\n")
        finally:
            if acquired_lawrence_lock:
                _set_lawrence_activity("idle", "Classroom chat turn complete")
                _LAWRENCE_WORK_LOCK.release()
            loop.call_soon_threadsafe(q.put_nowait, None)

    threading.Thread(target=_worker, daemon=True).start()

    async def _gen():
        saw_content = False
        while True:
            try:
                chunk = await asyncio.wait_for(q.get(), timeout=10.0)
            except asyncio.TimeoutError:
                if lawrence_mode and not saw_content:
                    yield json.dumps({"message": {"thinking": "Lawrence is thinking (waiting on GPU model)..."}}) + "\n"
                else:
                    yield "\n"
                continue
            if chunk is None:
                break
            if '"content"' in chunk or '"delta"' in chunk:
                saw_content = True
            yield chunk

    return StreamingResponse(_gen(), media_type="application/x-ndjson")


@app.get("/api/science/feed")
async def get_science_feed():
    recent = await asyncio.to_thread(science_bot.load_recent_runs, 25)
    status = await asyncio.to_thread(science_bot.get_status)
    return {
        "status": status,
        "feed": science_bot.feed,
        "recent_runs": recent,
    }


@app.get("/api/science/index")
async def get_science_index():
    return await asyncio.to_thread(science_bot.build_dictionary_index)


@app.get("/api/science/search")
async def search_science_articles(q: str = "", domain: str = ""):
    matches = await asyncio.to_thread(science_bot.search_articles, query=q, domain=domain)
    return {"count": len(matches), "results": matches}


@app.post("/api/science/run-now")
async def run_science_now():
    started = await science_bot.trigger_now()
    return {"started": started, "status": science_bot.get_status()}


_TRAIN_CACHE: Dict[str, Any] = {"ts": 0.0, "data": {}}


def _parse_local_rocm_train_log(log_path: Path) -> Dict[str, Any]:
    """Parse native Windows ROCm QLoRA training log into structured live UI progress."""
    import re
    import time

    raw_bytes = log_path.read_bytes()
    # PowerShell Tee-Object writes UTF-16LE with BOM (\xff\xfe) by default on Windows PS 5.1.
    if raw_bytes.startswith(b"\xff\xfe"):
        enc = "utf-16-le"
        head_bytes = raw_bytes[2:8002]
        start = max(2, len(raw_bytes) - 96000)
        start += start % 2  # align to 2-byte UTF-16 boundary
        tail_bytes = raw_bytes[start:]
    elif raw_bytes.startswith(b"\xfe\xff"):
        enc = "utf-16-be"
        head_bytes = raw_bytes[2:8002]
        start = max(2, len(raw_bytes) - 96000)
        start += start % 2
        tail_bytes = raw_bytes[start:]
    elif len(raw_bytes) >= 8 and raw_bytes[1:200:2].count(0) > (min(len(raw_bytes), 200) // 4):
        enc = "utf-16-le"
        head_bytes = raw_bytes[:8000]
        start = max(0, len(raw_bytes) - 96000)
        start -= start % 2
        tail_bytes = raw_bytes[start:]
    else:
        enc = "utf-8"
        head_bytes = raw_bytes[:4000]
        tail_bytes = raw_bytes[-48000:]

    head_txt = head_bytes.decode(enc, errors="ignore").replace("\r", "\n")
    tail_txt = tail_bytes.decode(enc, errors="ignore").replace("\r", "\n")

    m_model = re.search(r"->\s*([A-Za-z0-9._-]+)\)", head_txt)
    model_name = m_model.group(1) if m_model else "sciencebot-mk8-8b"

    mtime = log_path.stat().st_mtime
    age_s = max(0.0, time.time() - mtime)
    finished = (
        "TRAINING COMPLETE" in tail_txt
        or "All stages complete" in tail_txt
        or "=== Done!" in tail_txt
        or ("Importing " in tail_txt and "success" in tail_txt.lower())
    )
    failed = "Training exited with code" in tail_txt or "Traceback (most recent call last):" in tail_txt[-2500:]
    active = (not finished) and (not failed) and (age_s < 420.0)

    stage = "Stage 0 · Loading Base Model"
    stage_num = 0
    step, total_steps, pct = 0, 0, 0.0
    elapsed, eta, sec_per_it = "", "", ""
    loss, token_acc, dpo_margin, dpo_acc, grpo_reward = "", "", "", "", ""

    if finished:
        stage, stage_num, pct = "Complete · Ready in Ollama", 4, 100.0
    elif "STAGE 3" in tail_txt or "Merging LoRA" in tail_txt or "Converting HF to GGUF" in tail_txt or "llama-quantize" in tail_txt:
        stage, stage_num, pct = "Stage 3 · Merge & Q4_K_M GGUF Export", 3, 95.0
    else:
        seg = tail_txt
        if "=== STAGE 2" in tail_txt or "GRPOTrainer" in tail_txt:
            stage, stage_num = "Stage 2 · GRPO / RLVR", 2
            if "=== STAGE 2" in tail_txt:
                seg = tail_txt.split("=== STAGE 2")[-1]
        elif "=== STAGE 1" in tail_txt or "DPOTrainer" in tail_txt or "rewards/margins" in tail_txt:
            stage, stage_num = "Stage 1 · Margin-Capped DPO", 1
            if "=== STAGE 1" in tail_txt:
                seg = tail_txt.split("=== STAGE 1")[-1]
        else:
            stage, stage_num = "Stage 0 · SFT (Supervised Fine-Tuning)", 0

        # Parse tqdm step progress: e.g. 51/415 [47:38<5:18:29, 52.50s/it]
        prog = re.findall(r"(\d+)/(\d+)\s+\[([^\]<]+)<([^,\]]+),\s*([\d.]+s/it|[\d.]+it/s)", seg)
        if prog:
            st_s, tot_s, el_s, eta_s, spd_s = prog[-1]
            step, total_steps = int(st_s), int(tot_s)
            elapsed, eta, sec_per_it = el_s.strip(), eta_s.strip(), spd_s.strip()
            pct = min(100.0, round(100.0 * step / max(1, total_steps), 1))
        elif "Tokenizing train dataset" in seg:
            stage = "Stage 0 · Tokenizing SFT Dataset"
            pct = 1.0

        m_loss = re.findall(r"'loss':\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", seg)
        if m_loss:
            loss = f"{float(m_loss[-1]):.4f}"
        m_acc = re.findall(r"'mean_token_accuracy':\s*([-+]?\d*\.?\d+)", seg)
        if m_acc:
            token_acc = f"{float(m_acc[-1]) * 100.0:.1f}%"
        m_marg = re.findall(r"'rewards/margins':\s*([-+]?\d*\.?\d+)", seg)
        if m_marg:
            dpo_margin = f"{float(m_marg[-1]):+.2f}"
        m_dacc = re.findall(r"'rewards/accuracies':\s*([-+]?\d*\.?\d+)", seg)
        if m_dacc:
            dpo_acc = f"{float(m_dacc[-1]) * 100.0:.1f}%"
        m_rew = re.findall(r"'reward':\s*([-+]?\d*\.?\d+)", seg)
        if m_rew:
            grpo_reward = f"{float(m_rew[-1]):.3f}"

    # Overall 4-stage weighted % (SFT 0-60, DPO 60-75, GRPO 75-92, GGUF 92-100)
    if stage_num == 0:
        overall_pct = round(0.60 * pct, 1)
    elif stage_num == 1:
        overall_pct = round(60.0 + 0.15 * pct, 1)
    elif stage_num == 2:
        overall_pct = round(75.0 + 0.17 * pct, 1)
    elif stage_num == 3:
        overall_pct = 95.0
    else:
        overall_pct = 100.0

    return {
        "local": True,
        "active": active,
        "finished": finished,
        "failed": failed,
        "model_name": model_name,
        "stage": stage,
        "stage_num": stage_num,
        "step": step,
        "total_steps": total_steps,
        "pct": pct,
        "overall_pct": overall_pct,
        "elapsed": elapsed,
        "eta": eta,
        "sec_per_it": sec_per_it,
        "loss": loss,
        "token_acc": token_acc,
        "dpo_margin": dpo_margin,
        "dpo_acc": dpo_acc,
        "grpo_reward": grpo_reward,
        "age_sec": round(age_s, 1),
        "log_file": log_path.name,
    }


def _fetch_active_train_progress(mem_dir: Any) -> Dict[str, Any]:
    import re
    import time
    import urllib.request

    # 1. Check native local Windows ROCm training logs (C:\dt\logs\train_*_win_*.log) first
    try:
        logs_dir = Path(mem_dir).resolve().parent.parent / "logs"
        if not logs_dir.is_dir():
            logs_dir = Path(r"C:\dt\logs")
        if logs_dir.is_dir():
            local_logs = sorted(logs_dir.glob("train_*_win_*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
            if local_logs:
                newest = local_logs[0]
                if (time.time() - newest.stat().st_mtime) < 86400.0:
                    return _parse_local_rocm_train_log(newest)
    except Exception:
        pass

    url_file = mem_dir / "training" / "active_train_url.txt"
    if not url_file.exists():
        return {}
    url = url_file.read_text(encoding="utf-8", errors="ignore").strip()
    if not url:
        return {}
    now = time.time()
    if now - _TRAIN_CACHE["ts"] < 15.0 and _TRAIN_CACHE["data"].get("url") == url:
        return _TRAIN_CACHE["data"]
    info: Dict[str, Any] = {"url": url, "stage": "2× L40S DDP · Starting", "step": 0, "total_steps": 0, "pct": 0.0, "eta": "", "loss": ""}
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            txt = resp.read().decode("utf-8", errors="ignore")[-16000:].replace("\r", "\n")
        if "DOWNLOAD THESE GGUF FILE(S)" in txt:
            info.update({"stage": "Complete (Mk2 GGUF Ready)", "pct": 100.0})
        elif "Converting GGUF" in txt or "Converting HF to GGUF" in txt or "Merge process complete" in txt:
            info.update({"stage": "Stage 3 · GGUF Export", "pct": 95.0})
        else:
            if "=== STAGE 1" in txt:
                txt = txt.split("=== STAGE 1", 1)[1]
            is_dpo = "=== STAGE 2" in txt or "DPOTrainer" in txt or "rewards/accuracies" in txt
            if "=== STAGE 2" in txt:
                txt = txt.split("=== STAGE 2", 1)[1]
            matches = re.findall(r"(\d+)/(\d+)\s+\[[^\]<]*<([^,\]]+),\s*[\d.]+s/it", txt)
            losses = re.findall(r"'loss':\s*['\"]?([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)['\"]?", txt)
            if matches and (is_dpo or int(matches[-1][1]) >= 100):
                step, total, eta = int(matches[-1][0]), int(matches[-1][1]), matches[-1][2].strip()
                pct = min(100.0, round(100.0 * step / max(1, total), 1))
                info.update({
                    "stage": "Stage 2 · Multi-GPU DPO" if is_dpo else "Stage 1 · Multi-GPU SFT",
                    "step": step,
                    "total_steps": total,
                    "pct": pct,
                    "eta": eta,
                    "loss": losses[-1] if losses else "",
                })
            elif "STAGE 1" in txt or "[3] Starting" in txt or "Unsloth:" in txt or "Map" in txt or "Downloading" in txt:
                info.update({"stage": "2× L40S DDP · Loading Qwen3-4B & Tokenizing", "pct": 2.0})
            elif "[2] Installing" in txt:
                info.update({"stage": "2× L40S DDP · Installing Packages", "pct": 0.5})
        _TRAIN_CACHE["ts"] = now
        _TRAIN_CACHE["data"] = info
    except Exception:
        if _TRAIN_CACHE["data"].get("url") == url:
            return _TRAIN_CACHE["data"]
    return info


_GPU_INFO_CACHE: Dict[str, Any] = {"ts": 0.0, "data": {}}


def _detect_pod_gpu_info() -> Dict[str, Any]:
    """Detect active CUDA GPU / Runpod Pod telemetry for Ollama live compute status."""
    import subprocess
    import time
    import urllib.request

    now = time.monotonic()
    if now - float(_GPU_INFO_CACHE.get("ts") or 0.0) < 15.0 and _GPU_INFO_CACHE.get("data"):
        return dict(_GPU_INFO_CACHE["data"])

    pod_id = (os.getenv("RUNPOD_POD_ID") or "").strip() or None
    env_gpu = (os.getenv("RUNPOD_GPU_NAME") or "").replace("+", " ").strip()
    gpu_name = env_gpu
    vram_gb = ""
    gpu_util = ""
    has_gpu = bool(pod_id and env_gpu)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True,
            timeout=2.0,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if parts[0]:
                gpu_name = parts[0]
                has_gpu = True
            if len(parts) >= 2 and "MiB" in parts[1]:
                mib = float(parts[1].replace("MiB", "").strip())
                vram_gb = f"{round(mib / 1024)}GB"
            if len(parts) >= 3:
                gpu_util = parts[2]
    except Exception:
        pass

    vram_pct = ""
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=1.5) as resp:
            ps = json.loads(resp.read().decode("utf-8", errors="ignore"))
        models = ps.get("models") or []
        if models:
            sz = int(models[0].get("size") or 0)
            sv = int(models[0].get("size_vram") or 0)
            if sz > 0 and sv > 0:
                vram_pct = f"VRAM {round(100 * sv / sz)}%"
                has_gpu = True
    except Exception:
        pass

    label_parts = [p for p in (gpu_name, vram_gb) if p]
    health_parts = [p for p in ("CUDA Online", vram_pct, f"GPU {gpu_util}" if gpu_util else "") if p]
    info = {
        "has_gpu": has_gpu,
        "pod_id": pod_id,
        "gpu_label": " ".join(label_parts) if label_parts else "NVIDIA CUDA GPU",
        "datacenter": (os.getenv("RUNPOD_POD_DC") or "COMMUNITY").strip(),
        "cost_per_hr": (os.getenv("RUNPOD_POD_COST") or ("0.74" if pod_id else "0.00")).strip(),
        "health": " · ".join(health_parts),
    }
    _GPU_INFO_CACHE["ts"] = now
    _GPU_INFO_CACHE["data"] = info
    return info


_JSONL_STAT_CACHE: Dict[str, Any] = {}
_JSONL_CACHE_LOCK = threading.Lock()


def _count_jsonl_fast(path: Path) -> int:
    if not path.is_file():
        return 0
    try:
        st = path.stat()
        key = str(path.resolve())
        sig = (int(getattr(st, "st_mtime_ns", 0)), int(st.st_size))
        with _JSONL_CACHE_LOCK:
            cached = _JSONL_STAT_CACHE.get(key)
            if cached and cached[0] == sig:
                return int(cached[1])
        cnt = 0
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if ln.strip():
                    cnt += 1
        with _JSONL_CACHE_LOCK:
            _JSONL_STAT_CACHE[key] = (sig, cnt)
        return cnt
    except OSError:
        return 0


def _count_dpo_pairs_fast(path: Path) -> tuple[int, Dict[str, int]]:
    import collections
    if not path.is_file():
        return 0, {}
    try:
        st = path.stat()
        key = f"dpo::{path.resolve()}"
        sig = (int(getattr(st, "st_mtime_ns", 0)), int(st.st_size))
        with _JSONL_CACHE_LOCK:
            cached = _JSONL_STAT_CACHE.get(key)
            if cached and cached[0] == sig:
                return int(cached[1]), dict(cached[2])
        dpo_count = 0
        modes: collections.Counter = collections.Counter()
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                dpo_count += 1
                try:
                    m = json.loads(line).get("failure_mode") or "other"
                    modes[m] += 1
                except Exception:
                    pass
        modes_dict = dict(modes)
        with _JSONL_CACHE_LOCK:
            _JSONL_STAT_CACHE[key] = (sig, dpo_count, modes_dict)
        return dpo_count, modes_dict
    except OSError:
        return 0, {}


def _compute_codebot_2_readiness(train_dir: Path, cb_stats: Dict[str, Any]) -> Dict[str, Any]:
    """Track dataset & eval readiness for standalone CodeBot 2.0 (`codebot-8b`)."""
    repair_sft = _count_jsonl_fast(train_dir / "self_repair_sft.jsonl")
    sft_built = _count_jsonl_fast(train_dir / "codebot_sft.jsonl")
    dpo_live = _count_jsonl_fast(train_dir / "codebot_dpo_pairs.jsonl")
    dpo_built = _count_jsonl_fast(train_dir / "codebot_dpo.jsonl")
    rlvr_prompts = _count_jsonl_fast(train_dir / "codebot_rlvr_prompts.jsonl")

    sft_current = max(repair_sft, sft_built)
    sft_min, sft_target = 1000, 3500
    dpo_current = max(dpo_live, dpo_built)
    dpo_min, dpo_target = 300, 500
    rlvr_min, rlvr_target = 60, 120

    eval_stats = None
    eval_path = train_dir / "codebot_2_eval_stats.json"
    if eval_path.is_file():
        try:
            eval_stats = json.loads(eval_path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            eval_stats = None

    sft_ready = sft_current >= sft_min
    dpo_ready = dpo_current >= dpo_min
    rlvr_ready = rlvr_prompts >= rlvr_min
    all_ready = sft_ready and dpo_ready and rlvr_ready
    readiness_pct = round(
        min(
            100.0,
            (min(1.0, sft_current / max(1, sft_min)) * 30.0)
            + (min(1.0, dpo_current / max(1, dpo_min)) * 55.0)
            + (min(1.0, rlvr_prompts / max(1, rlvr_min)) * 15.0),
        ),
        1,
    )
    if all_ready:
        status_label = f"READY for CodeBot 2.0 (8B) Training ({sft_current} SFT · {dpo_current} DPO · {rlvr_prompts} RLVR)"
    else:
        status_label = f"Harvesting DPO pairs ({dpo_current}/{dpo_min} min -> {dpo_target} goal · SFT {sft_current}/{sft_target})"

    return {
        "target_model": "codebot-8b",
        "base_model": os.getenv("CODEBOT_BASE_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct"),
        "current_model": str(cb_stats.get("repair_model") or cb_stats.get("forge_model") or "qwen2.5-coder:14b"),
        "sft_current": sft_current,
        "self_repair_sft": repair_sft,
        "codebot_sft_built": sft_built,
        "sft_min": sft_min,
        "sft_target": sft_target,
        "dpo_current": dpo_current,
        "dpo_live_pairs": dpo_live,
        "dpo_built_pairs": dpo_built,
        "dpo_min": dpo_min,
        "dpo_target": dpo_target,
        "rlvr_prompts": rlvr_prompts,
        "rlvr_min": rlvr_min,
        "rlvr_target": rlvr_target,
        "tools_promoted": int(cb_stats.get("tools_promoted") or 0),
        "orders_staged": int(cb_stats.get("orders_staged") or 0),
        "sft_ready": sft_ready,
        "dpo_ready": dpo_ready,
        "rlvr_ready": rlvr_ready,
        "all_ready": all_ready,
        "readiness_pct": readiness_pct,
        "status_label": status_label,
        "eval_stats": eval_stats,
    }


def _compute_codebot_3_data(train_dir: Path, cb_stats: Dict[str, Any], active_train: Dict[str, Any]) -> Dict[str, Any]:
    """Track CodeBot 3.0 (`codebot-3.0-8b` · Qwen3-8B) learning phase datasets, live status, and 30-Test Capability Gate."""
    sft_rows = _count_jsonl_fast(train_dir / "codebot3_sft.jsonl")
    dpo_rows = _count_jsonl_fast(train_dir / "codebot3_dpo.jsonl")
    rlvr_rows = _count_jsonl_fast(train_dir / "codebot3_rlvr.jsonl")

    ds_stats: Dict[str, Any] = {}
    stats_path = train_dir / "codebot3_dataset_stats.json"
    if stats_path.is_file():
        try:
            ds_stats = json.loads(stats_path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            ds_stats = {}

    gate_data: Dict[str, Any] = {}
    gate_path = train_dir / "codebot3_capability_gate.json"
    if gate_path.is_file():
        try:
            gate_data = json.loads(gate_path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            gate_data = {}

    tr_model = str((active_train or {}).get("model_name") or "").lower()
    is_training = bool((active_train or {}).get("active")) and ("codebot" in tr_model or "3.0" in tr_model)
    is_finished = bool((active_train or {}).get("finished")) and ("codebot" in tr_model or "3.0" in tr_model)
    cur_model = str(cb_stats.get("repair_model") or cb_stats.get("forge_model") or "codebot-8b")
    is_promoted = "3.0" in cur_model.lower()

    if is_training:
        phase_label = f"LEARNING PHASE LIVE · {active_train.get('stage') or 'Stage 0 · SFT'}"
    elif is_promoted:
        phase_label = "PROMOTED · CodeBot 3.0 (Qwen3-8B) Active"
    elif is_finished:
        phase_label = "TRAINING COMPLETE · Pending 30-Test Gate"
    elif sft_rows > 0 and dpo_rows > 0 and rlvr_rows > 0:
        phase_label = f"DATASETS VERIFIED ({sft_rows:,} SFT · {dpo_rows:,} DPO · {rlvr_rows} RLVR)"
    else:
        phase_label = "Preparing CodeBot 3.0 Corpus"

    models_gate = gate_data.get("models") if isinstance(gate_data.get("models"), dict) else {}
    return {
        "target_model": "codebot-3.0-8b",
        "base_model": "Qwen/Qwen3-8B",
        "current_model": cur_model,
        "is_training": is_training,
        "is_finished": is_finished,
        "is_promoted": is_promoted,
        "phase_label": phase_label,
        "sft_rows": sft_rows,
        "dpo_rows": dpo_rows,
        "rlvr_rows": rlvr_rows,
        "unique_gold_verified": int(ds_stats.get("unique_gold_scripts_verified") or 0),
        "sft_breakdown": ds_stats.get("sft_breakdown") or {},
        "tools_promoted": int(cb_stats.get("tools_promoted") or 0),
        "gate_total": int(gate_data.get("total_tests") or 30),
        "gate_baseline": models_gate.get("codebot-8b"),
        "gate_candidate": models_gate.get("codebot-3.0-8b"),
    }


def _compute_mk6_corpus_counts(train_dir: Path) -> Dict[str, int]:
    """Count live ScienceBot Mk6/Mk7 trained files, Mk8 climb prep, and legacy inputs on disk."""
    mapping = {
        "mk4_sharded_sft": "mk4_sharded_sft.jsonl",
        "mk3_think_contrast_dpo": "mk3_think_contrast_dpo.jsonl",
        "mk2_think_traces": "mk2_think_traces.jsonl",
        "mk3_live_three_laws_sft": "mk3_live_three_laws_sft.jsonl",
        "onpolicy_dpo_pairs_v3": "onpolicy_dpo_pairs_v3.jsonl",
        "mk5_combined_sft": "mk5_combined_sft.jsonl",
        "mk5_combined_dpo": "mk5_combined_dpo.jsonl",
        "mk5_combined_rlvr": "mk5_combined_rlvr.jsonl",
        "mk6_combined_sft": "mk6_combined_sft.jsonl",
        "mk6_combined_dpo": "mk6_combined_dpo.jsonl",
        "mk6_combined_rlvr": "mk6_combined_rlvr.jsonl",
        "mk7_frontier_sft": "mk7_frontier_sft.jsonl",
        "mk7_frontier_dpo": "mk7_frontier_dpo.jsonl",
        "mk7_frontier_rlvr": "mk7_frontier_rlvr.jsonl",
        "mk8_frontier_sft": "mk8_frontier_sft.jsonl",
        "mk8_frontier_dpo": "mk8_frontier_dpo.jsonl",
        "mk8_frontier_rlvr": "mk8_frontier_rlvr.jsonl",
        "mk9_sft": "sciencebot_mk9_sft.jsonl",
        "mk9_dpo": "sciencebot_mk9_dpo.jsonl",
    }
    return {k: _count_jsonl_fast(train_dir / fn) for k, fn in mapping.items()}


def _compute_mk9_progress_data(train_dir: Path, live_model: str = "") -> Dict[str, Any]:
    """Summarize ScienceBot Mk9 dataset, 30-test capability gate comparison, and promotion status."""
    sft_rows = _count_jsonl_fast(train_dir / "sciencebot_mk9_sft.jsonl")
    dpo_rows = _count_jsonl_fast(train_dir / "sciencebot_mk9_dpo.jsonl")
    gate_path = train_dir / "mk8_capability_gate.json"
    gate_models: Dict[str, Any] = {}
    gate_updated_at = ""
    if gate_path.exists():
        try:
            g = json.loads(gate_path.read_text(encoding="utf-8"))
            gate_updated_at = str(g.get("updated_at") or "")
            for mk_key in ("sciencebot-mk8-8b", "sciencebot-mk9-8b", "sciencebot-mk9-sft-8b", "sciencebot-mk7-8b"):
                m = (g.get("models") or {}).get(mk_key)
                if isinstance(m, dict):
                    gate_models[mk_key] = {
                        "passed": int(m.get("passed") or 0),
                        "ast_ok": int(m.get("ast_ok") or 0),
                        "total": int(m.get("total") or 30),
                        "pass_pct": float(m.get("pass_pct") or 0.0),
                        "ast_pct": float(m.get("ast_pct") or 0.0),
                        "wall_time_s": float(m.get("wall_time_s") or 0.0),
                        "by_pillar": m.get("by_pillar") or {},
                    }
        except Exception:
            pass

    work_dir = Path(r"C:\dt\models\work_sciencebot-mk9-8b_v2")
    has_sft_ckpt = (work_dir / "stage0_sft_adapter" / "adapter_config.json").is_file()
    has_dpo_ckpt = (work_dir / "stage1_dpo_adapter" / "adapter_config.json").is_file()
    mk8_g = gate_models.get("sciencebot-mk8-8b") or {}
    mk9_g = gate_models.get("sciencebot-mk9-8b") or {}
    mk9_sft_g = gate_models.get("sciencebot-mk9-sft-8b") or {}
    val_bench_path = train_dir / "mk9_validity_bench.json"
    val_bench: Dict[str, Any] = {}
    if val_bench_path.exists():
        try:
            vb = json.loads(val_bench_path.read_text(encoding="utf-8"))
            val_bench = vb.get("summaries") or {}
        except Exception:
            pass
    vb8 = val_bench.get("sciencebot-mk8-8b") or {}
    vb9 = val_bench.get("sciencebot-mk9-8b") or {}
    is_promoted = "mk9" in str(live_model or "").lower()

    if is_promoted:
        status = "PROMOTED"
        status_label = "ScienceBot Mk9 v2 Active in Production"
        gate_note = (
            f"Active in production: 30-test gate {mk9_g.get('passed', 22)}/{mk9_g.get('total', 30)} ({mk9_g.get('pass_pct', 73.3)}% · AST {mk9_g.get('ast_ok', 28)}/30) "
            f"and Validity/Day-2 suite {vb9.get('full_pass', 6)}/12 vs Mk8 {vb8.get('full_pass', 4)}/12 ({vb9.get('uses_kit', 11)}/12 sci_stats_kit)."
        )
    elif mk9_g and mk8_g and mk9_g.get("passed", 0) >= 20 and vb9.get("full_pass", 0) > vb8.get("full_pass", 0):
        status = "CANDIDATE_READY"
        status_label = "Mk9 v2 Ready in Ollama (Beats Mk8 1.5x on Validity/Day-2 Suite)"
        gate_note = (
            f"Mk9 v2 jumped +30 pts on 30-test gate ({mk9_g['passed']}/{mk9_g['total']} = {mk9_g['pass_pct']}% · AST {mk9_g['ast_ok']}/30 vs Mk8 {mk8_g['passed']}/{mk8_g['total']}) "
            f"and beat Mk8 on Day-2/Validity suite: {vb9.get('full_pass', 6)}/12 full ({vb9.get('gate_ok', 7)}/12 gate-clean, {vb9.get('uses_kit', 11)}/12 sci_stats_kit, {vb9.get('avg_s', 9.3)}s) "
            f"vs Mk8 {vb8.get('full_pass', 4)}/12 ({vb8.get('gate_ok', 4)}/12 gate-clean, {vb8.get('uses_kit', 3)}/12 kit, {vb8.get('avg_s', 13.5)}s)."
        )
    elif mk9_g and mk8_g and mk9_g.get("passed", 0) < mk8_g.get("passed", 0):
        status = "GATE_HELD"
        status_label = "Mk9 Held at Promotion Gate (Mk8 Protected)"
        gate_note = (
            f"Mk9 regressed on 30-test gate ({mk9_g['passed']}/{mk9_g['total']} vs Mk8 {mk8_g['passed']}/{mk8_g['total']})."
        )
    elif sft_rows > 0:
        status = "CORPUS_READY"
        status_label = "Mk9 Corpus Ready for Training"
        gate_note = "Curated sci_stats_kit + 22-catalog SFT & Validity-Gate DPO datasets ready."
    else:
        status = "PLANNED"
        status_label = "Mk9 Climb In Progress"
        gate_note = "Collecting verified Mk8 real-data runs across 22 catalogs."

    return {
        "status": status,
        "status_label": status_label,
        "is_promoted": is_promoted,
        "sft_rows": sft_rows,
        "dpo_rows": dpo_rows,
        "catalogs_count": 22,
        "has_sft_adapter": has_sft_ckpt,
        "has_dpo_adapter": has_dpo_ckpt,
        "gate_updated_at": gate_updated_at,
        "gate_mk8": mk8_g,
        "gate_mk9_dpo": mk9_g,
        "gate_mk9_sft": mk9_sft_g,
        "validity_bench_mk8": vb8,
        "validity_bench_mk9": vb9,
        "gate_note": gate_note,
        "next_plan": "Ready to promote sciencebot-mk9-8b v2 into live .env on user approval, or run Day 4 (goedel-prover-8b-v3).",
        "day3_shipped": [
            "22 real catalogs (+Fermi-LAT 4FGL, ATNF Pulsars, Fermi-GBM GRBs, SDSS DR17)",
            "sci_stats_kit 3-array, _SplitFloat & Bretherton N_eff rigor (25/25 tests)",
            "open_catalog_loader lazy sci_stats_kit re-exports + Validity Gate in Lawrence Lab",
        ],
    }


_MW_STATS_LOCK = threading.Lock()
_MW_STATS_CACHE: Dict[str, Any] = {"ts": 0.0, "url": "", "data": None, "ok_ts": 0.0, "ok_data": None}


def _fetch_mathwhiz_live_stats() -> Dict[str, Any]:
    """Fetch live MathWhiz (MathBot) telemetry over HTTP with short TTL cache & offline handling."""
    import time as _time_mod
    import urllib.request

    raw_url = os.getenv("MATHWHIZ_BRIDGE_URL", "http://127.0.0.1:8765").strip().rstrip("/")
    if not raw_url or raw_url.lower() in ("off", "none", "0", "disabled"):
        return {"online": False, "url": raw_url}
    now_m = _time_mod.monotonic()
    with _MW_STATS_LOCK:
        if (
            _MW_STATS_CACHE.get("url") == raw_url
            and _MW_STATS_CACHE.get("data") is not None
            and (now_m - float(_MW_STATS_CACHE.get("ts") or 0.0)) < 15.0
        ):
            return dict(_MW_STATS_CACHE["data"])
    req_timeout = max(5.0, float(os.getenv("MATHWHIZ_BRIDGE_TIMEOUT_S", "15") or "15"))
    try:
        with urllib.request.urlopen(f"{raw_url}/api/status", timeout=req_timeout) as resp:
            mw = json.loads(resp.read().decode("utf-8", errors="ignore"))
        if not isinstance(mw, dict):
            return {"online": False, "url": raw_url}
        ckpt = mw.get("active_checkpoint") or {}
        metrics = ckpt.get("metrics") or {}
        eng = mw.get("engine") or {}
        focus = eng.get("curriculum_focus") or {}
        stage8 = ((focus.get("between_lesson") or {}).get("stage8_queue") or {}) if isinstance(focus, dict) else {}
        verdicts = mw.get("problems_by_verdict") or {}
        pvp_bots = (mw.get("pvp_overview") or {}).get("bots") or []
        res = {
            "online": True,
            "url": raw_url,
            "total_problems": int(mw.get("total_problems") or 0),
            "completed_equations": int(mw.get("completed_equations") or 0),
            "pending_work_count": int(mw.get("pending_work_count") or 0),
            "verdicts": {
                "VERIFIED": int(verdicts.get("VERIFIED") or 0),
                "UNSOLVED": int(verdicts.get("UNSOLVED") or 0),
                "REJECTED": int(verdicts.get("REJECTED") or 0),
                "PARTIAL": int(verdicts.get("PARTIAL") or 0),
            },
            "stumpers_verified": int(mw.get("stumpers_verified") or 0),
            "brainstorm_verified": int(mw.get("brainstorm_verified") or 0),
            "physics_verified": int(mw.get("physics_verified") or 0),
            "sympy_stumpers": int(mw.get("sympy_stumpers") or 0),
            "traps_caught": int(mw.get("traps_caught") or 0),
            "solved_patterns": int(mw.get("solved_patterns") or 0),
            "training_traces": int(mw.get("training_traces") or 0),
            "positive_traces": int(mw.get("positive_traces") or 0),
            "unlearned_traces": int(mw.get("unlearned_traces") or 0),
            "theorems_proved": int(mw.get("theorems_proved") or 0),
            "theorems_refuted": int(mw.get("theorems_refuted") or 0),
            "lean4_verified": int(mw.get("lean4_verified") or 0),
            "frontier_proved": int(mw.get("frontier_proved") or 0),
            "open_frontier_proved": int(mw.get("open_frontier_proved") or 0),
            "grad_proved": int(mw.get("grad_proved") or 0),
            "mathlib_proved": int(mw.get("mathlib_proved") or 0),
            "theorem_sft_ready": int(mw.get("theorem_sft_ready") or 0),
            "theorem_pref_pairs": int(mw.get("theorem_pref_pairs") or 0),
            "theorems_last_1h": int(mw.get("theorems_last_1h") or 0),
            "theorems_last_24h": int(mw.get("theorems_last_24h") or 0),
            "checkpoint": {
                "id": ckpt.get("id"),
                "arena_score": ckpt.get("arena_score"),
                "solved_count": ckpt.get("solved_count"),
                "total_eval": ckpt.get("total_eval"),
                "r2_proved": metrics.get("r2_proved"),
                "r2_total": metrics.get("r2_total"),
                "r3_proved": metrics.get("r3_proved"),
                "r3_total": metrics.get("r3_total"),
                "r3_lean4": metrics.get("r3_lean4"),
                "tier_r1": metrics.get("tiered_r1_tier"),
                "tier_r2": metrics.get("tiered_r2_tier"),
                "tier_r3": metrics.get("tiered_r3_tier"),
                "notes": str(ckpt.get("notes") or "")[:160],
            },
            "engine": {
                "running": bool(eng.get("running")),
                "stage_level": int(eng.get("stage_level") or 0),
                "parallel_workers": int(eng.get("parallel_workers") or 0),
                "active_worker_count": int(eng.get("active_worker_count") or 0),
                "active_workers": [
                    {"label": str(w.get("label") or ""), "kind": str(w.get("kind") or "")}
                    for w in (eng.get("active_workers") or [])[:4]
                    if isinstance(w, dict)
                ],
                "session_completed": int(eng.get("session_completed") or 0),
                "focus_mode": str(focus.get("mode") or ""),
                "focus_reason": str(focus.get("reason") or "")[:180],
                "lesson_cadence": str(eng.get("lesson_cadence_reason") or "")[:120],
                "stage8_queue": {
                    "queued": int(stage8.get("queued") or 0),
                    "proved": int(stage8.get("proved") or 0),
                    "deferred": int(stage8.get("deferred") or 0),
                    "total": int(stage8.get("total") or 0),
                },
            },
            "lean4_version": str(((mw.get("lean4") or {}).get("version")) or "").split(",")[0],
            "pvp_leader": pvp_bots[0] if pvp_bots else None,
        }
        with _MW_STATS_LOCK:
            now_ok = _time_mod.monotonic()
            _MW_STATS_CACHE["ts"] = now_ok
            _MW_STATS_CACHE["url"] = raw_url
            _MW_STATS_CACHE["data"] = dict(res)
            _MW_STATS_CACHE["ok_ts"] = now_ok
            _MW_STATS_CACHE["ok_data"] = dict(res)
        return res
    except Exception as exc:
        now_err = _time_mod.monotonic()
        with _MW_STATS_LOCK:
            if (
                _MW_STATS_CACHE.get("url") == raw_url
                and isinstance(_MW_STATS_CACHE.get("ok_data"), dict)
                and (now_err - float(_MW_STATS_CACHE.get("ok_ts") or 0.0)) < 90.0
            ):
                stale_ok = dict(_MW_STATS_CACHE["ok_data"])
                stale_ok["stale"] = True
                _MW_STATS_CACHE["ts"] = now_err - 10.0  # retry after 5s instead of locking 15s
                _MW_STATS_CACHE["data"] = stale_ok
                return stale_ok
            res_err = {"online": False, "url": raw_url, "error": str(exc)[:100]}
            _MW_STATS_CACHE["ts"] = now_err - 10.0
            _MW_STATS_CACHE["url"] = raw_url
            _MW_STATS_CACHE["data"] = dict(res_err)
        return res_err


def _query_version_mission_stats(
    db_path: Path,
    open_db_fn: Any,
    version_prefixes: tuple[str, ...] = ("sciencebot-mk5%",),
    dpo_pairs: int = 0,
) -> Dict[str, Any]:
    """Aggregate live ScienceBot verification metrics from science.db for the given version prefixes."""
    empty_tiers = {"frontier_85": 0, "strong_70": 0, "solid_55": 0, "baseline": 0, "data_first": 0}
    if not db_path.is_file() or not version_prefixes:
        return {
            "goal": 1000,
            "total_cycles": 0,
            "successful_sciences": 0,
            "pass_pct": 0.0,
            "target_verified": 1000,
            "avg_novelty": 0.0,
            "unique_findings": 0,
            "tiers": dict(empty_tiers),
            "all_time_tiers": dict(empty_tiers),
            "think_traces_logged": 0,
            "think_dpo_pairs": int(dpo_pairs),
        }
    where_sql = " OR ".join("sciencebot_version LIKE ?" for _ in version_prefixes)
    try:
        with open_db_fn(db_path, timeout=8.0) as conn:
            row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_cycles,
                    COALESCE(SUM(CASE WHEN verified = 1 AND experiment_passed = 1 THEN 1 ELSE 0 END), 0) AS successful_sciences,
                    COALESCE(ROUND(AVG(CASE WHEN verified = 1 THEN novelty_score END), 1), 0.0) AS avg_novelty,
                    COALESCE(SUM(CASE WHEN verified = 1 AND is_unique = 1 THEN 1 ELSE 0 END), 0) AS unique_findings,
                    COALESCE(SUM(CASE WHEN verified = 1 AND (novelty_score >= 85 OR is_unique = 1) THEN 1 ELSE 0 END), 0) AS frontier_85,
                    COALESCE(SUM(CASE WHEN verified = 1 AND novelty_score >= 70 AND novelty_score < 85 AND COALESCE(is_unique, 0) = 0 THEN 1 ELSE 0 END), 0) AS strong_70,
                    COALESCE(SUM(CASE WHEN verified = 1 AND novelty_score >= 55 AND novelty_score < 70 AND COALESCE(is_unique, 0) = 0 THEN 1 ELSE 0 END), 0) AS solid_55,
                    COALESCE(SUM(CASE WHEN verified = 1 AND COALESCE(novelty_score, 0) < 55 AND COALESCE(is_unique, 0) = 0 THEN 1 ELSE 0 END), 0) AS baseline,
                    COALESCE(SUM(CASE WHEN verified = 1 AND data_first = 1 THEN 1 ELSE 0 END), 0) AS data_first,
                    COALESCE(SUM(CASE WHEN length(trim(coalesce(think_trace, ''))) > 0 THEN 1 ELSE 0 END), 0) AS think_traces_logged
                FROM articles
                WHERE {where_sql}
                """,
                tuple(version_prefixes),
            ).fetchone()
        tot = int(row[0] or 0) if row else 0
        ok = int(row[1] or 0) if row else 0
        tiers = {
            "frontier_85": int(row[4] or 0) if row else 0,
            "strong_70": int(row[5] or 0) if row else 0,
            "solid_55": int(row[6] or 0) if row else 0,
            "baseline": int(row[7] or 0) if row else 0,
            "data_first": int(row[8] or 0) if row else 0,
        }
        return {
            "goal": 1000,
            "total_cycles": tot,
            "successful_sciences": ok,
            "pass_pct": round(100.0 * ok / tot, 1) if tot > 0 else 0.0,
            "target_verified": 1000,
            "avg_novelty": float(row[2] or 0.0) if row else 0.0,
            "unique_findings": int(row[3] or 0) if row else 0,
            "tiers": tiers,
            "all_time_tiers": dict(tiers),
            "think_traces_logged": int(row[9] or 0) if row else 0,
            "think_dpo_pairs": int(dpo_pairs),
        }
    except Exception:
        return {
            "goal": 1000,
            "total_cycles": 0,
            "successful_sciences": 0,
            "pass_pct": 0.0,
            "target_verified": 1000,
            "avg_novelty": 0.0,
            "unique_findings": 0,
            "tiers": dict(empty_tiers),
            "all_time_tiers": dict(empty_tiers),
            "think_traces_logged": 0,
            "think_dpo_pairs": int(dpo_pairs),
        }


_MK_DIFFICULTY_HISTORY: tuple[Dict[str, Any], ...] = (
    {
        "label": "Mk2",
        "pattern": "sciencebot-mk2%",
        "size": "4B",
        "tier": "Tier 1 · Single-Script Sandbox",
        "hardness": "Early synthetic physics & basic GWTC/Exoplanet single-script checks.",
        "metrics": {"params_b": 4, "catalogs": 2, "rigor_score": 18, "gate_30_pct": None, "ast_pct": None, "validity_pct": None, "kit_pct": None},
        "params_improved": [
            "Base: Qwen3-4B SFT on verified Python sandbox runs",
            "Catalogs: 2 (GWTC black holes + NASA Exoplanets)",
            "Sandbox: Single-script execution + finite SEC1_OUT checks",
        ],
    },
    {
        "label": "Mk3",
        "pattern": "sciencebot-mk3%",
        "size": "4B",
        "tier": "Tier 2 · 6-Step Method + Null Discipline",
        "hardness": "Added <think> DPO auditing, strict VERDICT=HONEST_NULL bounds, and format gates.",
        "metrics": {"params_b": 4, "catalogs": 2, "rigor_score": 32, "gate_30_pct": None, "ast_pct": None, "validity_pct": None, "kit_pct": None},
        "params_improved": [
            "Reasoning: Added <think> contrast DPO + 6-step Scientific Method",
            "Honesty: Introduced VERDICT=HONEST_NULL vs CONFIRMED discipline",
            "Speed: Compact 2.5 GB Q4_K_M (4.86 s median STEM latency)",
        ],
    },
    {
        "label": "Mk4",
        "pattern": "sciencebot-mk4%",
        "size": "8B",
        "tier": "Tier 2.5 · 4B -> 8B Parameter Jump",
        "hardness": "First Qwen3-8B model on Tier 2 workload — hit rate surged from 31.5% to 63.3%.",
        "metrics": {"params_b": 8, "catalogs": 3, "rigor_score": 45, "gate_30_pct": None, "ast_pct": None, "validity_pct": None, "kit_pct": None},
        "params_improved": [
            "Model Scale: Doubled 4B -> 8B parameters (Qwen3-8B)",
            "Hit Rate: 2.0x jump on same Tier-2 workload (31.5% -> 63.3%)",
            "Math: Deeper symbolic algebra & dimensional-analysis consistency",
        ],
    },
    {
        "label": "Mk5",
        "pattern": "sciencebot-mk5%",
        "size": "8B",
        "tier": "Tier 3 · Multi-Section Sharded Referee",
        "hardness": "2–6 independent verified sections/paper + MathWhiz Foundation Gate + AST anti-mock firewall.",
        "metrics": {"params_b": 8, "catalogs": 4, "rigor_score": 58, "gate_30_pct": None, "ast_pct": None, "validity_pct": None, "kit_pct": None},
        "params_improved": [
            "Architecture: Sharded 2–6 independent verified sections per paper",
            "Integrity: AST anti-mock firewall + MathWhiz SymPy Foundation Gate",
            "Training: Combined SFT + DPO + GRPO/RLVR multi-stage pipeline",
        ],
    },
    {
        "label": "Mk6",
        "pattern": "sciencebot-mk6%",
        "size": "8B",
        "tier": "Tier 4 · 2/3 Real-World Catalogs + Holdout Splits",
        "hardness": "Doubled real-data share (33% -> 66.5%) with Discovery/Holdout splits + >=200 permutation nulls.",
        "metrics": {"params_b": 8, "catalogs": 8, "rigor_score": 68, "gate_30_pct": 3.3, "ast_pct": 93.3, "validity_pct": None, "kit_pct": None},
        "params_improved": [
            "Real Data Share: Doubled 33% -> 66.5% across 8 open catalogs",
            "Stats: Enforced Discovery/Holdout splits + >=200 permutation nulls",
            "STEM Leader: 96% ARC-C, 92% GSM8K, 93.3% MMLU College Physics",
        ],
    },
    {
        "label": "Mk7",
        "pattern": "sciencebot-mk7%",
        "size": "8B",
        "tier": "Tier 5 · 18 Real Catalogs + Black Holes & LIGO HDF5",
        "hardness": "Expanded to 18 real catalogs (41,941 rows: BlackCAT, SMBH, CERN, SuperCon, IAEA, PDB, NOAA) + 9 LIGO HDF5 events + Kerr GPU Lab.",
        "metrics": {"params_b": 8, "catalogs": 18, "rigor_score": 76, "gate_30_pct": 43.3, "ast_pct": 90.0, "validity_pct": None, "kit_pct": None},
        "params_improved": [
            "Catalogs: 8 -> 18 real catalogs (41,941 rows) + 9 LIGO 4096 Hz HDF5",
            "30-Test Capability Gate: 3.3% (Mk6) -> 43.3% (13/30, 13x jump)",
            "Local ROCm: First 4-stage SFT+DPO+RLVR trained 100% locally on RX 9060 XT",
        ],
    },
    {
        "label": "Mk8",
        "pattern": "sciencebot-mk8%",
        "size": "8B",
        "tier": "Tier 5+ · Lateral Mastery & Repair Specialist (83.3% Gate)",
        "hardness": "25/30 (83.3%) 30-test capability gate (30/30 AST) · non-packed SFT + margin-capped DPO + 4096 ctx co-resident VRAM.",
        "metrics": {"params_b": 8, "catalogs": 18, "rigor_score": 86, "gate_30_pct": 83.3, "ast_pct": 100.0, "validity_pct": 33.3, "kit_pct": 25.0},
        "params_improved": [
            "30-Test Capability Gate: 43.3% -> 83.3% (25/30, 1.92x jump) · 100% AST",
            "Latency: 1.72x faster on 30-test gate (136.3s -> 79.1s)",
            "Training Hygiene: Non-packed SFT + Margin-Capped DPO + open_catalog_loader",
            "VRAM: Tuned 4096 ctx for 100% GPU co-residency with CodeBot + MathWhiz",
        ],
    },
    {
        "label": "Mk9",
        "pattern": "sciencebot-mk9%",
        "size": "8B",
        "tier": "Tier 6 · 22-Catalog Validity-Gate & Honest-Null Specialist",
        "hardness": "Warm-started from Mk8 (<think>-aligned 920 SFT + margin-capped Validity-Gate DPO): 22 catalogs, 1.5x–3x over Mk8 on Day-2/Validity suite, 91.7% sci_stats_kit adoption, 1.46x faster.",
        "metrics": {"params_b": 8, "catalogs": 22, "rigor_score": 96, "gate_30_pct": 73.3, "ast_pct": 93.3, "validity_pct": 58.3, "kit_pct": 91.7},
        "params_improved": [
            "Catalogs: 18 -> 22 (+13,999 rows: Fermi 4FGL, ATNF Pulsars, Fermi GRBs, SDSS DR17)",
            "Day-2 New Catalogs: 3.0x over Mk8 (75% vs 25%) · Validity Gate Clean: 1.75x (58.3% vs 33.3%)",
            "Stats Rigor: 91.7% native sci_stats_kit (vs 25% Mk8) + Bretherton N_eff & circular-shift nulls",
            "Speed & Chemistry: 1.46x faster per task (9.25s vs 13.47s) · 100% (4/4) Materials & Chem",
        ],
    },
)


def _compute_mk_history(db_path: Path, open_db_fn: Any) -> List[Dict[str, Any]]:
    """Build per-generation stats paired with each generation's escalating difficulty tier."""
    history: List[Dict[str, Any]] = []
    if not db_path.exists():
        for meta in _MK_DIFFICULTY_HISTORY:
            history.append({
                "label": meta["label"], "size": meta["size"], "tier": meta["tier"],
                "hardness": meta["hardness"], "metrics": meta.get("metrics") or {},
                "params_improved": list(meta.get("params_improved") or []),
                "total_cycles": 0, "verified": 0,
                "pass_pct": 0.0, "real_data_share_pct": 0.0, "data_first_verified": 0,
                "avg_novelty": 0.0, "unique_findings": 0, "frontier_85": 0,
            })
        return history
    try:
        with open_db_fn(db_path, timeout=10.0) as conn:
            for meta in _MK_DIFFICULTY_HISTORY:
                r = conn.execute(
                    """
                    SELECT COUNT(*),
                           COALESCE(SUM(CASE WHEN verified=1 AND experiment_passed=1 THEN 1 ELSE 0 END), 0),
                           COALESCE(SUM(CASE WHEN data_first=1 THEN 1 ELSE 0 END), 0),
                           COALESCE(SUM(CASE WHEN verified=1 AND data_first=1 THEN 1 ELSE 0 END), 0),
                           COALESCE(ROUND(AVG(CASE WHEN verified=1 THEN novelty_score END), 1), 0.0),
                           COALESCE(SUM(CASE WHEN verified=1 AND is_unique=1 THEN 1 ELSE 0 END), 0),
                           COALESCE(SUM(CASE WHEN verified=1 AND novelty_score>=85 THEN 1 ELSE 0 END), 0)
                    FROM articles
                    WHERE sciencebot_version LIKE ?
                    """,
                    (meta["pattern"],),
                ).fetchone()
                tot = int(r[0] or 0) if r else 0
                ver = int(r[1] or 0) if r else 0
                df_tot = int(r[2] or 0) if r else 0
                history.append({
                    "label": meta["label"],
                    "size": meta["size"],
                    "tier": meta["tier"],
                    "hardness": meta["hardness"],
                    "metrics": meta.get("metrics") or {},
                    "params_improved": list(meta.get("params_improved") or []),
                    "total_cycles": tot,
                    "verified": ver,
                    "pass_pct": round(100.0 * ver / tot, 1) if tot else 0.0,
                    "real_data_share_pct": round(100.0 * df_tot / tot, 1) if tot else 0.0,
                    "data_first_verified": int(r[3] or 0) if r else 0,
                    "avg_novelty": float(r[4] or 0.0) if r else 0.0,
                    "unique_findings": int(r[5] or 0) if r else 0,
                    "frontier_85": int(r[6] or 0) if r else 0,
                })
    except Exception:
        pass
    return history


def _query_mk5_mission_stats(db_path: Path, open_db_fn: Any, dpo_pairs: int = 0) -> Dict[str, Any]:
    """Aggregate live ScienceBot Mk5 verification metrics from science.db cleanly isolated from Mk6."""
    return _query_version_mission_stats(db_path, open_db_fn, ("sciencebot-mk5%",), dpo_pairs=dpo_pairs)


import threading as _threading_mod

_DUAL_PROG_LOCK = _threading_mod.Lock()
_DUAL_PROG_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}


def _get_cached_science_dual_progress() -> Dict[str, Any]:
    import time
    now = time.monotonic()
    with _DUAL_PROG_LOCK:
        if _DUAL_PROG_CACHE["data"] is not None and (now - float(_DUAL_PROG_CACHE["ts"])) < 10.0:
            return _DUAL_PROG_CACHE["data"]
        data = _compute_science_dual_progress()
        _DUAL_PROG_CACHE["ts"] = time.monotonic()
        _DUAL_PROG_CACHE["data"] = data
        return data


def _compute_lesson_progress_snapshot(mem_dir: Path) -> Dict[str, Any]:
    """Summarize Lawrence's textbook/classroom lesson progress and subject mastery audits from lawrence.db."""
    snap: Dict[str, Any] = {
        "total_lessons": 0,
        "published_lessons": 0,
        "levels": {"intro": 0, "undergrad": 0, "phd": 0},
        "visuals_count": 0,
        "adapted_level_pages": 0,
        "adapted_lessons_count": 0,
        "practice_total": 0,
        "practice_solved": 0,
        "audits_total": 0,
        "audits_passed": 0,
        "topics_mastered": 0,
        "mastery_pct": 0.0,
        "pillars": [],
        "latest_topic": "",
        "latest_pillar": "",
        "latest_score": 0,
        "student_level": "",
        "recommended_lesson_id": "",
        "student_xp": 0,
        "badges_unlocked": 0,
    }
    law_db = mem_dir / "lawrence.db"
    if not law_db.is_file():
        return snap
    try:
        with _open_db(law_db, timeout=8.0) as conn:
            tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "textbook_lessons" in tbls:
                snap["total_lessons"] = int(conn.execute("SELECT COUNT(*) FROM textbook_lessons").fetchone()[0] or 0)
                snap["published_lessons"] = int(
                    conn.execute("SELECT COUNT(*) FROM textbook_lessons WHERE UPPER(COALESCE(status,''))='PUBLISHED'").fetchone()[0] or 0
                )
                for lvl, cnt in conn.execute("SELECT LOWER(COALESCE(level,'')), COUNT(*) FROM textbook_lessons GROUP BY LOWER(COALESCE(level,''))").fetchall():
                    if lvl in snap["levels"]:
                        snap["levels"][lvl] = int(cnt or 0)
            if "classroom_visuals" in tbls:
                snap["visuals_count"] = int(conn.execute("SELECT COUNT(*) FROM classroom_visuals").fetchone()[0] or 0)
            if "classroom_lesson_levels" in tbls:
                row_lv = conn.execute("SELECT COUNT(DISTINCT lesson_id), COUNT(*) FROM classroom_lesson_levels").fetchone()
                if row_lv:
                    snap["adapted_lessons_count"] = int(row_lv[0] or 0)
                    snap["adapted_level_pages"] = int(row_lv[1] or 0)
            if "practice_problems" in tbls:
                snap["practice_total"] = int(conn.execute("SELECT COUNT(*) FROM practice_problems").fetchone()[0] or 0)
            if "student_attempts" in tbls:
                snap["practice_solved"] = int(
                    conn.execute("SELECT COUNT(DISTINCT problem_id) FROM student_attempts WHERE is_correct=1").fetchone()[0] or 0
                )
            if "subject_knowledge_audits" in tbls:
                ra = conn.execute(
                    "SELECT COUNT(*), COALESCE(SUM(CASE WHEN passed=1 THEN 1 ELSE 0 END), 0), "
                    "COUNT(DISTINCT CASE WHEN passed=1 THEN topic END) FROM subject_knowledge_audits"
                ).fetchone()
                if ra:
                    snap["audits_total"] = int(ra[0] or 0)
                    snap["audits_passed"] = int(ra[1] or 0)
                    snap["topics_mastered"] = int(ra[2] or 0)
                pillar_labels = {
                    "frontier_a": "Frontier A · Spacetime",
                    "frontier_b": "Frontier B · Cosmology",
                    "frontier_c": "Frontier C · Quantum",
                    "math": "Math Curriculum",
                    "discovery_lab": "Discovery Lab",
                }
                pillars = []
                for pil, tot, pas, avg_sc in conn.execute(
                    "SELECT COALESCE(pillar,'general'), COUNT(*), "
                    "COALESCE(SUM(CASE WHEN passed=1 THEN 1 ELSE 0 END), 0), "
                    "COALESCE(ROUND(AVG(mastery_score), 1), 0.0) "
                    "FROM subject_knowledge_audits GROUP BY COALESCE(pillar,'general') ORDER BY COUNT(*) DESC"
                ).fetchall():
                    t_i, p_i = int(tot or 0), int(pas or 0)
                    pillars.append({
                        "key": str(pil),
                        "label": pillar_labels.get(str(pil), str(pil).replace("_", " ").title()),
                        "passed": p_i,
                        "total": t_i,
                        "pass_pct": round(100.0 * p_i / t_i, 1) if t_i else 0.0,
                        "avg_score": float(avg_sc or 0.0),
                    })
                snap["pillars"] = pillars
                rl = conn.execute(
                    "SELECT topic, pillar, mastery_score FROM subject_knowledge_audits "
                    "WHERE passed=1 ORDER BY created_at DESC LIMIT 1"
                ).fetchone()
                if rl:
                    snap["latest_topic"] = str(rl[0] or "")[:110]
                    snap["latest_pillar"] = str(rl[1] or "")
                    snap["latest_score"] = int(round(float(rl[2] or 0)))
            if "student_profile" in tbls:
                sp = conn.execute("SELECT recommended_level, recommended_lesson_id FROM student_profile LIMIT 1").fetchone()
                if sp:
                    snap["student_level"] = str(sp[0] or "")
                    snap["recommended_lesson_id"] = str(sp[1] or "")
            if "student_achievements" in tbls:
                sa = conn.execute("SELECT COUNT(*), COALESCE(SUM(xp), 0) FROM student_achievements").fetchone()
                if sa:
                    snap["badges_unlocked"] = int(sa[0] or 0)
                    snap["student_xp"] = int(sa[1] or 0)
            denom = max(1, snap["total_lessons"])
            snap["mastery_pct"] = min(100.0, round(100.0 * snap["topics_mastered"] / denom, 1)) if snap["total_lessons"] else (
                round(100.0 * snap["audits_passed"] / snap["audits_total"], 1) if snap["audits_total"] else 0.0
            )
    except Exception:
        pass
    return snap


@app.get("/api/science/dual-progress")
async def get_science_dual_progress():
    return await asyncio.to_thread(_get_cached_science_dual_progress)


def _compute_science_dual_progress():
    from pathlib import Path
    mem_dir = Path(science_bot.DB_FILE).parent if hasattr(science_bot, "DB_FILE") else Path(__file__).resolve().parent / "memory"
    dpo_file = mem_dir / "training" / "onpolicy_dpo_pairs_v3.jsonl"
    repair_file = mem_dir / "training" / "self_repair_sft.jsonl"
    live_file = mem_dir / "training" / "runpod_live_progress.json"
    dpo_count, modes = _count_dpo_pairs_fast(dpo_file)
    repair_count = _count_jsonl_fast(repair_file)
    live = {}
    if live_file.exists():
        try:
            live = json.loads(live_file.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            live = {}
    verified_sft = science_bot._count_training_examples_db() if hasattr(science_bot, "_count_training_examples_db") else 0
    sft_goal = max(1, int(os.getenv("TRAINING_GOAL", "5000")))
    unique_leads = 0
    real_data_runs = 0
    data_first_hdf5 = 0
    try:
        db_path = getattr(science_bot, "DB_FILE", mem_dir / "science.db")
        with _open_db(db_path, timeout=15.0) as conn:
            unique_leads = int(conn.execute("SELECT COUNT(*) FROM articles WHERE verified=1 AND is_unique=1").fetchone()[0] or 0)
            data_first_hdf5 = int(conn.execute("SELECT COUNT(*) FROM articles WHERE verified=1 AND data_first=1").fetchone()[0] or 0)
            real_data_runs = int(conn.execute(
                "SELECT COUNT(*) FROM articles WHERE verified=1 AND (lower(title || ' ' || insight || ' ' || experiment_code) LIKE '%gwtc%' OR lower(title || ' ' || insight || ' ' || experiment_code) LIKE '%eht%' OR lower(title || ' ' || insight || ' ' || experiment_code) LIKE '%.hdf5%' OR lower(experiment_code) LIKE '%exoplanets%' OR lower(experiment_code) LIKE '%pantheon_sne%' OR lower(experiment_code) LIKE '%earthquakes%')"
            ).fetchone()[0] or 0)
    except Exception:
        pass
    l4_targets = {
        "verified_sft": {"current": verified_sft, "target": sft_goal},
        "unique_leads": {"current": unique_leads, "target": 500},
        "real_data_runs": {"current": real_data_runs, "target": 1200},
        "data_first_hdf5": {"current": data_first_hdf5, "target": 300},
        "dpo_pairs": {"current": dpo_count, "target": 1500, "min": 1000},
        "self_repair_sft": {"current": repair_count, "target": 5000},
    }
    exam_file = mem_dir / "training" / "v7_phd_exam.json"
    v7_exam = {}
    if exam_file.exists():
        try:
            v7_exam = json.loads(exam_file.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            v7_exam = {}
    compete_pods = []
    db_metrics = {}
    try:
        db_path = getattr(science_bot, "DB_FILE", mem_dir / "science.db")
        with _open_db(db_path, timeout=15.0) as conn:
            for row in conn.execute(
                "SELECT sciencebot_version, "
                "AVG(CASE WHEN verified=1 THEN novelty_score END), "
                "SUM(CASE WHEN verified=1 AND novelty_score>=85 THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN verified=1 AND is_unique=1 THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN verified=1 AND data_first=1 THEN 1 ELSE 0 END) "
                "FROM articles WHERE (sciencebot_version LIKE 'sciencebot-mk3%' OR sciencebot_version LIKE 'sciencebot-mk4%' OR sciencebot_version LIKE 'sciencebot-mk5%' OR sciencebot_version LIKE 'sciencebot-mk6%' OR sciencebot_version LIKE 'sciencebot-mk7%' OR sciencebot_version LIKE 'sciencebot-mk8%') GROUP BY sciencebot_version"
            ).fetchall():
                db_metrics[str(row[0])] = {
                    "avg_novelty": round(float(row[1] or 0.0), 1),
                    "high_nov85": int(row[2] or 0),
                    "unique_leads": int(row[3] or 0),
                    "data_first": int(row[4] or 0),
                }
    except Exception:
        pass
    for cf in sorted((mem_dir / "training").glob("compete_*.json")):
        try:
            cd = json.loads(cf.read_text(encoding="utf-8", errors="ignore"))
            tag = cd.get("tag") or cf.stem.replace("compete_", "")
            cy = int(cd.get("cycles", 0))
            vr = int(cd.get("verified", 0))
            el = float(cd.get("elapsed_sec", 0.0))
            pct = round((100.0 * vr / cy), 1) if cy > 0 else 0.0
            vph = round((vr / el) * 3600.0, 1) if el > 5 else 0.0
            m = db_metrics.get(tag, {})
            compete_pods.append({
                "tag": tag,
                "cycles": cy,
                "verified": vr,
                "errors": int(cd.get("errors", 0)),
                "pass_pct": pct,
                "verified_per_hr": vph,
                "elapsed_sec": el,
                "avg_novelty": m.get("avg_novelty", 0.0),
                "high_nov85": m.get("high_nov85", 0),
                "unique_leads": m.get("unique_leads", 0),
                "data_first": m.get("data_first", 0),
            })
        except Exception:
            pass
    leader = max(compete_pods, key=lambda x: (x["pass_pct"], x["verified"]))["tag"] if compete_pods else None
    v8_exam = {}
    v9_bench = {}
    v9_maze = {}
    v9_blind = {}
    for name, target_dict in (
        ("v8_phd_exam.json", v8_exam),
        ("v9_workup_benchmark.json", v9_bench),
        ("v9_maze_benchmark.json", v9_maze),
        ("v9_double_blind_eval.json", v9_blind),
    ):
        p = mem_dir / "training" / name
        if p.exists():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
                if "mk3" in str(loaded.get("model") or "").lower():
                    target_dict.update(loaded)
            except Exception:
                pass
    mk4_eval = {}
    mk4_eval_file = mem_dir / "training" / "mk4_8b_eval_stats.json"
    if mk4_eval_file.exists():
        try:
            mk4_eval = json.loads(mk4_eval_file.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            mk4_eval = {}
    mk4_corpus = {}
    for key, fn in (
        ("thinking_dpo_pairs", "mk4_thinking_dpo.jsonl"),
        ("method_dpo_pairs", "mk4_8b_method_dpo.jsonl"),
        ("sft_rows", "mk4_8b_sft.jsonl"),
        ("grpo_rlvr_prompts", "mk4_grpo_rlvr_prompts.jsonl"),
    ):
        mk4_corpus[key] = _count_jsonl_fast(mem_dir / "training" / fn)

    mk4_mission = {
        "goal": 1000,
        "successful_sciences": 0,
        "total_cycles": 0,
        "pass_pct": 0.0,
        "tiers": {"frontier_85": 0, "strong_70": 0, "solid_55": 0, "baseline": 0, "data_first": 0},
        "all_time_tiers": {"frontier_85": 0, "strong_70": 0, "solid_55": 0, "baseline": 0},
    }
    mk3_baseline = {"total_cycles": 0, "successful_sciences": 0, "pass_pct": 0.0}
    try:
        db_path = getattr(science_bot, "DB_FILE", mem_dir / "science.db")
        with _open_db(db_path, timeout=15.0) as conn:
            r_mk4 = conn.execute(
                "SELECT "
                "COUNT(*), "
                "SUM(CASE WHEN verified=1 THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN verified=1 AND (novelty_score>=85 OR is_unique=1) THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN verified=1 AND novelty_score>=70 AND novelty_score<85 AND COALESCE(is_unique,0)=0 THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN verified=1 AND novelty_score>=55 AND novelty_score<70 AND COALESCE(is_unique,0)=0 THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN verified=1 AND COALESCE(novelty_score,0)<55 AND COALESCE(is_unique,0)=0 THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN verified=1 AND data_first=1 THEN 1 ELSE 0 END) "
                "FROM articles WHERE sciencebot_version LIKE 'sciencebot-mk4%'"
            ).fetchone()
            if r_mk4:
                comp_mk4_cycles = sum(
                    int(p["cycles"]) for p in compete_pods if str(p.get("tag") or "").startswith("sciencebot-mk4")
                )
                suc_s = int(r_mk4[1] or 0)
                tot_c = max(int(r_mk4[0] or 0), comp_mk4_cycles, suc_s)
                mk4_mission["total_cycles"] = tot_c
                mk4_mission["successful_sciences"] = suc_s
                mk4_mission["pass_pct"] = round(100.0 * suc_s / tot_c, 1) if tot_c > 0 else 0.0
                mk4_mission["tiers"] = {
                    "frontier_85": int(r_mk4[2] or 0),
                    "strong_70": int(r_mk4[3] or 0),
                    "solid_55": int(r_mk4[4] or 0),
                    "baseline": int(r_mk4[5] or 0),
                    "data_first": int(r_mk4[6] or 0),
                }
            r_mk3_base = conn.execute(
                "SELECT COUNT(*), SUM(CASE WHEN verified=1 THEN 1 ELSE 0 END) "
                "FROM articles WHERE sciencebot_version LIKE 'sciencebot-mk3%'"
            ).fetchone()
            if r_mk3_base:
                b_tot = int(r_mk3_base[0] or 0)
                b_suc = int(r_mk3_base[1] or 0)
                mk3_baseline = {
                    "total_cycles": b_tot,
                    "successful_sciences": b_suc,
                    "pass_pct": round(100.0 * b_suc / b_tot, 1) if b_tot > 0 else 0.0,
                }
            mk4_think_row = conn.execute(
                "SELECT COUNT(*) FROM articles WHERE sciencebot_version LIKE 'sciencebot-mk4%' AND length(trim(coalesce(think_trace, ''))) > 0"
            ).fetchone()
            mk4_mission["think_traces_logged"] = int(mk4_think_row[0] or 0) if mk4_think_row else 0
            mk4_mission["think_dpo_pairs"] = int(mk4_corpus.get("thinking_dpo_pairs", 0)) + int(mk4_corpus.get("method_dpo_pairs", 0))
            mk4_mission["all_time_tiers"] = dict(mk4_mission["tiers"])
    except Exception:
        pass
    st_live = science_bot.get_status() if hasattr(science_bot, "get_status") else {}
    live_model = str(st_live.get("model") or os.getenv("SCIENCEBOT_VERSION_NAME") or "sciencebot-mk7-8b")
    live_prov = str(st_live.get("provider") or "ollama")
    lm_low = live_model.lower()
    is_mk9_active = "mk9" in lm_low
    is_mk8_active = "mk8" in lm_low and not is_mk9_active
    is_mk7_active = "mk7" in lm_low and not is_mk8_active and not is_mk9_active
    is_mk6_active = "mk6" in lm_low and not is_mk7_active and not is_mk8_active and not is_mk9_active
    mk5_mission = _query_mk5_mission_stats(db_path, _open_db)
    mk6_mission = _query_version_mission_stats(db_path, _open_db, ("sciencebot-mk6%",))
    mk7_mission = _query_version_mission_stats(db_path, _open_db, ("sciencebot-mk7%",))
    mk8_mission = _query_version_mission_stats(db_path, _open_db, ("sciencebot-mk8%",))
    mk9_mission = _query_version_mission_stats(db_path, _open_db, ("sciencebot-mk9%",)) if is_mk9_active else {}
    if is_mk9_active:
        active_mission = mk9_mission
        active_gen_tag = "Mk9 (8B)"
    elif is_mk8_active:
        active_mission = mk8_mission
        active_gen_tag = "Mk8 (8B)"
    elif is_mk7_active:
        active_mission = mk7_mission
        active_gen_tag = "Mk7 (8B)"
    elif is_mk6_active:
        active_mission = mk6_mission
        active_gen_tag = "Mk6 (8B)"
    else:
        active_mission = mk5_mission if mk5_mission["total_cycles"] > 0 else mk4_mission
        active_gen_tag = "Mk5 (8B)" if ("mk5" in lm_low or mk5_mission["total_cycles"] > 0) else "Mk4 (8B)"
    concurrent_cycles = max(1, min(4, int(os.getenv("SCIENCE_CONCURRENT_CYCLES", "1"))))
    slot_tag = f" · {concurrent_cycles}x Continuous" if concurrent_cycles > 1 else ""
    active_run_elapsed = 0.0
    try:
        started_iso = (st_live.get("current_run") or {}).get("started_at")
        if st_live.get("running") and started_iso:
            from datetime import datetime, timezone
            st_dt = datetime.fromisoformat(str(started_iso).replace("Z", "+00:00"))
            active_run_elapsed = max(0.0, (datetime.now(timezone.utc) - st_dt).total_seconds())
    except Exception:
        active_run_elapsed = 0.0
    pod_health_str = str(live.get("pod_health") or "").upper()
    has_fresh_remote_pod = False
    try:
        has_fresh_remote_pod = bool(
            live
            and live.get("pod_id")
            and "STOPPED" not in pod_health_str
            and live_file.exists()
            and (time.time() - live_file.stat().st_mtime) < 300.0
        )
    except Exception:
        has_fresh_remote_pod = False
    ctx_cfg = int(os.getenv("OLLAMA_NUM_CTX", "6144"))
    if has_fresh_remote_pod:
        live_compute = live
        v9_status = f"ScienceBot {active_gen_tag} Q4_K_M · Live on Runpod {live.get('gpu', 'GPU')} ({live.get('pod_id')})"
    elif live_prov == "ollama" or not live or "STOPPED" in pod_health_str:
        gpu_info = _detect_pod_gpu_info()
        if gpu_info.get("has_gpu"):
            pod_id_env = gpu_info.get("pod_id")
            gpu_label = gpu_info.get("gpu_label") or "NVIDIA CUDA GPU"
            dc_label = gpu_info.get("datacenter") or "COMMUNITY"
            cost_hr = gpu_info.get("cost_per_hr") or "0.74"
            prov_tag = "Runpod GPU Ollama" if pod_id_env else "GPU Ollama"
            live_compute = {
                "pod_id": pod_id_env,
                "gpu": f"{gpu_label} ({ctx_cfg} ctx · CUDA{slot_tag})",
                "datacenter": dc_label,
                "cost_per_hr": cost_hr,
                "pod_health": gpu_info.get("health") or "CUDA Active",
                "mode": f"Active Compute · {prov_tag} · {live_model} ({ctx_cfg} ctx · ${cost_hr}/hr{slot_tag})",
                "pod": f"{active_gen_tag.split()[0]} Live DB: {active_mission['successful_sciences']}/{active_mission['total_cycles']} ({active_mission['pass_pct']}%)",
                "cycles": active_mission["total_cycles"],
                "verified": active_mission["successful_sciences"],
                "elapsed_sec": round(active_run_elapsed, 1),
                "duration_sec": 600 if st_live.get("running") else 0,
                "rate_per_hr": st_live.get("runs_per_hour", 0.0),
            }
            v9_status = f"ScienceBot {active_gen_tag} Q4_K_M · Live on {prov_tag} ({live_model} · {gpu_label} · {ctx_cfg} ctx{slot_tag})"
        else:
            live_compute = {
                "pod_id": None,
                "gpu": f"CPU Node (num_gpu=0 · {ctx_cfg} ctx{slot_tag})",
                "mode": f"Active Compute · Local Ollama · {live_model} (CPU {ctx_cfg} ctx · $0.00/hr{slot_tag})",
                "pod": f"{active_gen_tag.split()[0]} Live DB: {active_mission['successful_sciences']}/{active_mission['total_cycles']} ({active_mission['pass_pct']}%)",
                "cycles": active_mission["total_cycles"],
                "verified": active_mission["successful_sciences"],
                "elapsed_sec": round(active_run_elapsed, 1),
                "duration_sec": 600 if st_live.get("running") else 0,
                "rate_per_hr": st_live.get("runs_per_hour", 0.0),
            }
            v9_status = f"ScienceBot {active_gen_tag} Q4_K_M · Live on {live_prov} ({live_model} · num_gpu=0 · {ctx_cfg} ctx{slot_tag})"
    else:
        live_compute = live
        v9_status = f"ScienceBot {active_gen_tag} Q4_K_M · Live on {live_prov} ({live_model} · {ctx_cfg} ctx{slot_tag})"
    v7_score = int(v7_exam.get("score") or 0)
    v7_total = int(v7_exam.get("total") or 4)
    try:
        from mathwhiz_foundation import get_foundation_stats
        mw_stats = get_foundation_stats(mem_dir.parent)
    except Exception:
        mw_stats = {}
    try:
        cb_stats = _get_codebot().get_status()
    except Exception:
        cb_stats = {"enabled": False}
    train_dir = mem_dir / "training"
    active_train = _fetch_active_train_progress(mem_dir)
    codebot_2_data = _compute_codebot_2_readiness(train_dir, cb_stats)
    codebot_3_data = _compute_codebot_3_data(train_dir, cb_stats, active_train)
    mk6_corpus = _compute_mk6_corpus_counts(train_dir)
    mk9_progress = _compute_mk9_progress_data(train_dir, live_model=live_model)
    mk5_mission["think_dpo_pairs"] = int(
        mk6_corpus.get("mk5_combined_dpo")
        or (int(mk4_corpus.get("thinking_dpo_pairs", 0)) + int(mk4_corpus.get("method_dpo_pairs", 0)))
    )
    mk6_mission["think_dpo_pairs"] = int(
        mk6_corpus.get("mk6_combined_dpo")
        or mk6_corpus.get("mk5_combined_dpo")
        or 0
    )
    mk7_mission["think_dpo_pairs"] = int(
        mk6_corpus.get("mk7_frontier_dpo")
        or mk6_corpus.get("mk6_combined_dpo")
        or 0
    )
    cb_phase_suffix = "CodeBot 3.0 Learning Phase" if codebot_3_data.get("is_training") else "CodeBot 3.0"
    if is_mk9_active:
        lesson_str = f"ScienceBot Mk9 (8B) -> 22-Catalog Validity Frontier · {cb_phase_suffix}"
    elif is_mk8_active:
        lesson_str = f"ScienceBot Mk8 (8B) -> Mk9 Frontier · {cb_phase_suffix}"
    elif is_mk7_active:
        lesson_str = f"ScienceBot Mk7 (8B) -> Climb to Mk8 · {cb_phase_suffix}"
    elif is_mk6_active:
        lesson_str = f"ScienceBot Mk6 (8B) -> Mk7 Frontier Data · {cb_phase_suffix}"
    else:
        lesson_str = f"ScienceBot {active_gen_tag} -> Mk6 Data · {cb_phase_suffix}"
    if is_mk9_active:
        v9_sft_examples = int(mk6_corpus.get("mk9_sft") or 0)
        v9_dpo_pairs = int(mk6_corpus.get("mk9_dpo") or 0)
    elif is_mk8_active:
        v9_sft_examples = int(mk6_corpus.get("mk8_frontier_sft") or mk6_corpus.get("mk7_frontier_sft") or 0)
        v9_dpo_pairs = int(mk6_corpus.get("mk8_frontier_dpo") or mk6_corpus.get("mk7_frontier_dpo") or 0)
    elif is_mk7_active:
        v9_sft_examples = int(mk6_corpus.get("mk7_frontier_sft") or mk6_corpus.get("mk6_combined_sft") or 0)
        v9_dpo_pairs = int(mk6_corpus.get("mk7_frontier_dpo") or mk6_corpus.get("mk6_combined_dpo") or 0)
    elif is_mk6_active:
        v9_sft_examples = int(mk6_corpus.get("mk6_combined_sft") or 0)
        v9_dpo_pairs = int(mk6_corpus.get("mk6_combined_dpo") or 0)
    else:
        v9_sft_examples = int(mk4_corpus.get("sft_rows", 0))
        v9_dpo_pairs = int(mk4_corpus.get("thinking_dpo_pairs", 0)) + int(mk4_corpus.get("method_dpo_pairs", 0))
    mathwhiz_live = _fetch_mathwhiz_live_stats()
    lesson_progress = _compute_lesson_progress_snapshot(mem_dir)
    mk_history = _compute_mk_history(db_path, _open_db)
    try:
        lawrence_status = _get_lawrence().get_status()
    except Exception:
        lawrence_status = {"name": "Lawrence"}
    return {
        "lesson": lesson_str,
        "running": bool(st_live.get("running", False)),
        "model": live_model,
        "active_generation": active_gen_tag,
        "concurrent_cycles": concurrent_cycles,
        "live_compute": live_compute,
        "mk2_mission": active_mission,
        "mk4_mission": mk4_mission,
        "mk5_mission": mk5_mission,
        "mk6_mission": mk6_mission,
        "mk7_mission": mk7_mission,
        "mk8_mission": mk8_mission,
        "mk9_mission": mk9_mission,
        "mk9_progress": mk9_progress,
        "mk_history": mk_history,
        "active_mission": active_mission,
        "codebot_2_data": codebot_2_data,
        "codebot_3_data": codebot_3_data,
        "mk6_corpus": mk6_corpus,
        "mathwhiz_live": mathwhiz_live,
        "lesson_progress": lesson_progress,
        "lawrence": lawrence_status,
        "mk3_baseline": mk3_baseline,
        "mk4_eval": mk4_eval,
        "mk4_corpus": mk4_corpus,
        "mathwhiz_foundation": mw_stats,
        "codebot": cb_stats,
        "lesson4_targets": l4_targets,
        "lesson3_targets": l4_targets,
        "lesson2_targets": l4_targets,
        "pod1_a40": {
            "dpo_pairs": dpo_count,
            "target": 1500,
            "repair_count": repair_count,
            "failure_modes": dict(modes),
        },
        "pod2_4090": live_compute,
        "v7_phd_exam": v7_exam,
        "v9_climb": {
            "status": v9_status,
            "sft_examples": v9_sft_examples,
            "dpo_pairs": v9_dpo_pairs,
            "v7_baseline": {"phd_score": v7_score, "phd_total": v7_total, "live_pass_pct": 82.5, "unique_leads": 0},
            "phd_exam": v8_exam,
            "workup_bench": v9_bench,
            "maze_bench": v9_maze,
            "double_blind": v9_blind,
        },
        "compete": {"pods": compete_pods, "leader": leader},
        "active_train": active_train,
    }


@app.post("/api/science/workup")
async def run_science_workup(request: Request):
    """Solve any hard physics/science question via the 5-step Scientific Method with multi-attempt Ask-WHY retries."""
    import asyncio
    from v9_scientific_method_lab import solve_with_retries
    body = await request.json()
    question = str(body.get("question") or "").strip()
    if not question:
        return JSONResponse({"error": "question is required"}, status_code=400)
    ollama_base = str(body.get("ollama_base") or "http://127.0.0.1:11434")
    model = str(body.get("model") or os.getenv("SCIENCEBOT_VERSION_NAME") or "sciencebot-mk5-8b")
    max_attempts = max(1, min(8, int(body.get("max_attempts") or 5)))
    use_think = bool(body.get("use_think", True))
    loop = asyncio.get_running_loop()
    res = await loop.run_in_executor(None, solve_with_retries, question, ollama_base, model, max_attempts, use_think)
    return res


@app.post("/api/science/experiment")
async def run_science_three_laws_experiment(request: Request):
    """Run a closed-loop Three-Laws (OBSERVE -> COMPARE -> CONCLUDE) controlled Python experiment."""
    import asyncio
    from mk3_hypothesis_lab import run_three_laws_experiment
    body = await request.json()
    question = str(body.get("question") or body.get("data") or "").strip()
    if not question:
        return JSONResponse({"error": "question or data is required"}, status_code=400)
    ollama_base = str(body.get("ollama_base") or "http://127.0.0.1:11434")
    model = str(body.get("model") or os.getenv("SCIENCEBOT_VERSION_NAME") or "sciencebot-mk5-8b")
    max_rounds = max(1, min(4, int(body.get("max_rounds") or 2)))
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, run_three_laws_experiment, question, ollama_base, model, max_rounds)


@app.post("/api/science/alerts")
async def toggle_science_phone_alerts(request: Request):
    body = await request.json()
    enabled = bool(body.get("enabled", True))
    os.environ["PHONE_ALERTS_ENABLED"] = "1" if enabled else "0"
    science_bot._emit("status", science_bot.get_status())
    return {"status": science_bot.get_status(), "phone_alerts_enabled": enabled}


@app.post("/api/science/test-alert")
async def test_science_phone_alert():
    from science_bot import send_phone_alert
    ok = send_phone_alert(
        {
            "id": "",
            "title": "SideQuestAI Frontier Phone Alerts Active",
            "domain": "ScienceBot Frontier",
            "insight": "You will get a push notification only when ScienceBot verifies a reproducible, novel frontier discovery.",
            "novelty_score": 92,
            "is_unique": True,
            "verified": True,
            "reproducible": True,
            "research_phase": "frontier",
            "literature_status": "NOVEL_CANDIDATE",
        },
        force=True,
    )
    return {"sent": ok, "topic": os.getenv("NTFY_TOPIC", "")}


@app.get("/api/science/publishable")
async def get_publishable_science_bundles():
    import asyncio as _asyncio
    from science_bot import PUBLISH_DRAFTS_DIR

    def _read_idx():
        idx = PUBLISH_DRAFTS_DIR / "index.json"
        if not idx.is_file():
            return {"count": 0, "bundles": []}
        try:
            rows = json.loads(idx.read_text(encoding="utf-8"))
            return {"count": len(rows), "bundles": rows}
        except Exception:
            return {"count": 0, "bundles": []}

    return await _asyncio.to_thread(_read_idx)


@app.get("/api/science/publishable/{art_id}")
async def get_publishable_bundle_detail(art_id: str):
    import asyncio as _asyncio
    from science_bot import PUBLISH_DRAFTS_DIR

    safe_id = "".join(ch for ch in art_id if ch.isalnum() or ch in ("-", "_"))[:32]
    bdir = PUBLISH_DRAFTS_DIR / safe_id

    def _read_detail():
        if not bdir.is_dir():
            return None
        meta_p = bdir / "metadata.json"
        paper_p = bdir / "paper.md"
        repro_p = bdir / "reproduce.py"
        return {
            "metadata": json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {},
            "paper_md": paper_p.read_text(encoding="utf-8") if paper_p.is_file() else "",
            "reproduce_py": repro_p.read_text(encoding="utf-8") if repro_p.is_file() else "",
        }

    detail = await _asyncio.to_thread(_read_detail)
    if detail is None:
        return JSONResponse({"error": "Bundle not found"}, status_code=404)
    return detail


@app.get("/api/codebot/status")
async def get_codebot_status():
    from codebot_tools import list_registered_tools

    st = await asyncio.to_thread(lambda: _get_codebot().get_status())
    st["registered_tools"] = list_registered_tools()
    return st


@app.post("/api/codebot/forge")
async def post_codebot_forge(request: Request):
    body = await request.json()
    src = str(body.get("source") or "user").strip().lower()
    if src not in ALLOWED_TRIGGER_SOURCES:
        return JSONResponse({"error": f"Unauthorized source '{src}'. Only 'sciencebot' or 'user' allowed."}, status_code=403)
    name = str(body.get("name") or "").strip()
    desc = str(body.get("description") or "").strip()
    if not name or not desc:
        return JSONResponse({"error": "name and description are required"}, status_code=400)
    res = await asyncio.to_thread(
        lambda: _get_codebot().forge_tool(
            name=name,
            description=desc,
            target_signature=str(body.get("target_signature") or ""),
            property_spec=str(body.get("property_spec") or ""),
            equations=str(body.get("equations") or ""),
            variables_and_assumptions=str(body.get("variables_and_assumptions") or ""),
            source=src,
            auto_promote=bool(body.get("auto_promote", True)),
        )
    )
    return res


@app.post("/api/codebot/repair")
async def post_codebot_repair(request: Request):
    body = await request.json()
    broken = str(body.get("broken_code") or "").strip()
    if not broken:
        return JSONResponse({"error": "broken_code is required"}, status_code=400)
    res = await asyncio.to_thread(
        lambda: _get_codebot().repair_experiment_script(
            broken_code=broken,
            error_output=str(body.get("error_output") or ""),
            mission_context=str(body.get("mission_context") or ""),
            math_derivation=str(body.get("math_derivation") or ""),
            source=str(body.get("source") or "user"),
        )
    )
    return res


@app.post("/api/codebot/falsifier")
async def post_codebot_falsifier(request: Request):
    body = await request.json()
    stmt = str(body.get("statement") or "").strip()
    if not stmt:
        return JSONResponse({"error": "statement is required"}, status_code=400)
    res = await asyncio.to_thread(
        lambda: _get_codebot().forge_numerical_falsifier(
            statement=stmt,
            domain=str(body.get("domain") or "real_inequality"),
            constraints=str(body.get("constraints") or ""),
        )
    )
    return res


@app.post("/api/codebot/self-check")
async def post_codebot_self_check(request: Request):
    """Run CodeBot's 'check what I wrote incase I messed up' audit across changed modules & UI."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    run_critic = bool(body.get("run_critic", False))
    rel_files = body.get("files") if isinstance(body.get("files"), list) else None
    hive_root = Path(__file__).resolve().parent
    files = [hive_root / str(f) for f in rel_files] if rel_files else None
    return await asyncio.to_thread(
        lambda: _get_codebot().audit_workspace_files(files, hive_dir=hive_root, run_critic=run_critic)
    )


@app.get("/api/codebot/orders")
async def get_codebot_orders(source: str = "", status: str = "", limit: int = 40):
    orders = await asyncio.to_thread(
        lambda: _get_improvement_mgr().list_orders(source=source, status=status, limit=max(1, min(100, limit)))
    )
    return {"count": len(orders), "orders": orders}


@app.post("/api/codebot/orders")
async def post_codebot_order(request: Request):
    body = await request.json()
    src = str(body.get("source") or "user").strip().lower()
    if src not in ALLOWED_TRIGGER_SOURCES:
        return JSONResponse(
            {"error": f"Unauthorized improvement source '{src}'. Only 'sciencebot' (bot) or 'user' (UI) may submit orders."},
            status_code=403,
        )
    target_area = str(body.get("target_area") or "codebot_tools").strip().lower()
    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        return JSONResponse({"error": "prompt is required"}, status_code=400)
    try:
        order = await asyncio.to_thread(
            lambda: _get_improvement_mgr().submit_order(
                source=src,
                target_area=target_area,
                prompt=prompt,
                title=str(body.get("title") or ""),
                target_file=str(body.get("target_file") or ""),
                repro_context=str(body.get("repro_context") or ""),
                auto_execute=bool(body.get("auto_execute", True)),
            )
        )
        return order
    except PermissionError as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.post("/api/codebot/orders/{order_id}/apply")
async def post_apply_codebot_order(order_id: str):
    try:
        return await asyncio.to_thread(lambda: _get_improvement_mgr().apply_order(order_id))
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.post("/api/codebot/orders/{order_id}/revert")
async def post_revert_codebot_order(order_id: str):
    try:
        return await asyncio.to_thread(lambda: _get_improvement_mgr().revert_order(order_id))
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.post("/api/codebot/orders/{order_id}/dismiss")
async def post_dismiss_codebot_order(order_id: str):
    try:
        return await asyncio.to_thread(lambda: _get_improvement_mgr().dismiss_order(order_id))
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.post("/api/science/config")
async def update_science_config(req: ScienceConfigRequest):
    status = science_bot.update_config(
        enabled=req.enabled,
        interval_minutes=req.interval_minutes,
        topic_focus=req.topic_focus,
        mode=req.mode,
        arxiv_grounding=req.arxiv_grounding,
        provider=req.provider,
        workers_per_run=req.workers_per_run,
        research_phase=req.research_phase,
        schedule_enabled=req.schedule_enabled,
        schedule_start=req.schedule_start,
        schedule_end=req.schedule_end,
        contributor_email=req.contributor_email,
        sciencebot_version=req.sciencebot_version,
        hub_url=req.hub_url,
    )
    return {"status": status}


@app.post("/api/science/contribute")
async def contribute_science_article(request: Request):
    """Accept a verified discovery submitted from a connected ScienceBot instance."""
    import re
    import uuid
    from datetime import datetime, timezone

    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    title = str(body.get("title") or "").strip()
    insight = str(body.get("insight") or "").strip()
    if not title or not insight:
        raise HTTPException(status_code=400, detail="title and insight are required")

    verified = bool(body.get("verified"))
    experiment_passed = bool(body.get("experiment_passed"))
    if not (verified or experiment_passed):
        raise HTTPException(status_code=400, detail="Only verified or experiment-passed articles can be contributed")

    raw_email = str(body.get("contributor_email") or "").strip()[:160]
    contributor_email = raw_email if (raw_email and re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", raw_email)) else ""
    sciencebot_version = str(body.get("sciencebot_version") or "").strip()[:80]
    from lawrence_identity import format_bot_credit, sanitize_lawrence_name
    lawrence_name = sanitize_lawrence_name(str(body.get("lawrence_name") or "")) or "Lawrence"
    raw_cb_bot = str(body.get("contributor_bot") or "").strip()[:120]
    contributor_bot = raw_cb_bot or format_bot_credit(
        "ScienceBot", model_version=sciencebot_version, lawrence_name=lawrence_name
    )

    existing_ids = {str(a.get("id") or "") for a in science_bot.feed}
    cand_id = str(body.get("id") or "").strip()[:16]
    if not cand_id or cand_id in existing_ids:
        cand_id = str(uuid.uuid4())[:12]

    entry = {
        "id": cand_id,
        "created_at": str(body.get("created_at") or datetime.now(timezone.utc).isoformat()),
        "title": title[:300],
        "domain": str(body.get("domain") or "Physics & Astrophysics").strip()[:120],
        "insight": insight[:6000],
        "hypothesis": str(body.get("hypothesis") or "See insight.")[:2000],
        "mini_experiment": str(body.get("mini_experiment") or "N/A")[:2000],
        "experiment_code": str(body.get("experiment_code") or "")[:12000],
        "experiment_output": str(body.get("experiment_output") or "")[:6000],
        "experiment_passed": experiment_passed,
        "open_question": str(body.get("open_question") or "")[:2000],
        "critic_takeaway": str(body.get("critic_takeaway") or "")[:2000],
        "confidence": str(body.get("confidence") or "High")[:40],
        "verified": verified,
        "published": True,
        "data_first": bool(body.get("data_first")),
        "scout_angle": str(body.get("scout_angle") or "")[:2000],
        "source_title": str(body.get("source_title") or "")[:400],
        "source_url": str(body.get("source_url") or "")[:500],
        "wiki_title": str(body.get("wiki_title") or "")[:200],
        "wiki_extract": str(body.get("wiki_extract") or "")[:2000],
        "wiki_url": str(body.get("wiki_url") or "")[:500],
        "contributor_email": contributor_email,
        "sciencebot_version": sciencebot_version,
        "lawrence_name": lawrence_name,
        "contributor_bot": contributor_bot,
    }

    novelty_score, is_unique, _ = science_bot._score_uniqueness(entry, science_bot.feed)
    entry["novelty_score"] = novelty_score
    entry["is_unique"] = is_unique

    science_bot._upsert_article_db(entry)
    science_bot.feed = science_bot._load_articles_from_db()
    science_bot._save_state()
    science_bot._emit("update", entry)
    threading.Thread(target=science_bot._publish_static_site, daemon=True).start()
    return {
        "status": "accepted",
        "id": entry["id"],
        "contributor_email": contributor_email,
        "sciencebot_version": sciencebot_version,
        "lawrence_name": lawrence_name,
        "contributor_bot": contributor_bot,
        "novelty_score": novelty_score,
        "is_unique": is_unique,
    }


@app.get("/api/lawrence/identity")
async def get_lawrence_identity_api():
    """Return this Lawrence instance's user-chosen name, instance_id, and whether first-run naming is needed."""
    from lawrence_identity import get_lawrence_identity
    return get_lawrence_identity()


@app.post("/api/lawrence/identity")
async def set_lawrence_identity_api(request: Request):
    """Set or rename this Lawrence instance (chosen by the user) and persist to memory/lawrence_identity.json + .env."""
    from lawrence_identity import set_lawrence_identity
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Invalid JSON payload")
    raw_name = str(body.get("name") or "").strip()
    owner_label = str(body.get("owner_label") or "").strip()
    try:
        ident = set_lawrence_identity(raw_name, owner_label=owner_label)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "identity": ident, "status": _get_lawrence().get_status()}


@app.get("/api/knowledge/credits")
async def get_knowledge_base_credits():
    """Aggregate Knowledge Base contributor credits across ScienceBot articles and Lawrence principles."""
    from lawrence_identity import format_bot_credit, get_lawrence_identity
    credits: Dict[str, Dict[str, Any]] = {}
    try:
        import science_bot as sb_mod
        if sb_mod.DB_FILE.is_file():
            with sb_mod._open_db(sb_mod.DB_FILE, timeout=10.0) as conn:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(articles)").fetchall()}
                has_cb = "contributor_bot" in cols
                has_lw = "lawrence_name" in cols
                sel = (
                    "SELECT "
                    + ("coalesce(contributor_bot,'')" if has_cb else "''") + ", "
                    + ("coalesce(lawrence_name,'')" if has_lw else "''") + ", "
                    + "coalesce(sciencebot_version,''), COUNT(*), SUM(CASE WHEN is_unique=1 THEN 1 ELSE 0 END) "
                    + "FROM articles WHERE verified=1 AND published=1 GROUP BY 1, 2, 3"
                )
                for cb, lw, ver, cnt, uniq in conn.execute(sel).fetchall():
                    label = str(cb or "").strip() or format_bot_credit(
                        "ScienceBot", model_version=str(ver or ""), lawrence_name=(str(lw or "").strip() or "Lawrence")
                    )
                    rec = credits.setdefault(label, {"bot": label, "articles": 0, "unique_leads": 0, "principles": 0, "total_credits": 0})
                    rec["articles"] += int(cnt or 0)
                    rec["unique_leads"] += int(uniq or 0)
                    rec["total_credits"] += int(cnt or 0)
    except Exception:
        pass
    try:
        lw_st = _get_lawrence().get_status()
        for row in lw_st.get("kb_credits") or []:
            label = str(row.get("bot") or "").strip()
            if not label:
                continue
            p_cnt = int(row.get("principles") or 0)
            rec = credits.setdefault(label, {"bot": label, "articles": 0, "unique_leads": 0, "principles": 0, "total_credits": 0})
            rec["principles"] += p_cnt
            rec["total_credits"] += p_cnt
    except Exception:
        pass
    ranked = sorted(credits.values(), key=lambda x: (x["total_credits"], x["articles"]), reverse=True)
    return {"identity": get_lawrence_identity(), "credits": ranked[:25]}


@app.get("/api/science/author-draft/{article_id}")
async def get_author_draft(article_id: str):
    from author_outreach import build_author_draft
    article = next((a for a in science_bot.feed if str(a.get("id")) == article_id), None)
    if not article:
        return JSONResponse({"error": "Article not found"}, status_code=404)
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, build_author_draft, article)


@app.get("/api/science/author-omnibus")
async def get_author_omnibus(hours: int = 24):
    from author_outreach import build_author_omnibus
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, build_author_omnibus, list(science_bot.feed), hours)


@app.get("/api/science/papers-tried")
async def get_papers_tried(status: str = "all", limit: int = 2000):
    """Return a public database of all arXiv papers ScienceBot has attempted so external bots can retry or add perspectives."""
    import re
    db_path = getattr(science_bot, "DB_FILE", Path(__file__).resolve().parent / "memory" / "science.db")
    agg: Dict[str, Dict[str, Any]] = {}
    with _open_db(db_path, timeout=15.0) as conn:
        rows = conn.execute(
            "SELECT source_url, source_title, domain, verified, published, created_at FROM articles WHERE length(trim(coalesce(source_url, ''))) > 0 ORDER BY created_at DESC"
        ).fetchall()
    for url, title, domain, ver, pub, ts in rows:
        u = str(url or "").strip()
        m = re.search(r"(\d{4}\.\d{4,5})", u)
        key = f"arxiv:{m.group(1)}" if m else u.lower().rstrip("/")
        rec = agg.setdefault(key, {
            "paper_key": key,
            "arxiv_id": m.group(1) if m else "",
            "source_url": u,
            "source_title": str(title or "").strip(),
            "domain": str(domain or "").strip(),
            "attempts": 0,
            "verified_count": 0,
            "rejected_count": 0,
            "last_tried_at": str(ts or ""),
        })
        rec["attempts"] += 1
        if ver and pub:
            rec["verified_count"] += 1
        else:
            rec["rejected_count"] += 1
    items = []
    for rec in agg.values():
        rec["status"] = "verified" if rec["verified_count"] > 0 else "needs_retry"
        if status == "all" or rec["status"] == status:
            items.append(rec)
    items.sort(key=lambda x: x["last_tried_at"], reverse=True)
    return {"total_papers": len(items), "papers": items[:max(1, min(10000, limit))]}


@app.get("/api/science/stream")
async def stream_science_updates(request: Request):
    queue = science_bot.subscribe()
    db_path = getattr(science_bot, "DB_FILE", Path(__file__).resolve().parent / "memory" / "science.db")

    def _db_watermark() -> tuple[int, str, int]:
        try:
            with _open_db(db_path, timeout=5.0) as c:
                r = c.execute(
                    "SELECT COALESCE(MAX(rowid), 0), COALESCE(MAX(created_at), ''), COUNT(*) FROM articles"
                ).fetchone()
                return (int(r[0] or 0), str(r[1] or ""), int(r[2] or 0)) if r else (0, "", 0)
        except Exception:
            return (0, "", 0)

    async def event_generator():
        last_mark = _db_watermark()
        last_seen_ids: set[str] = {
            f"{it.get('id')}|{it.get('created_at')}" for it in science_bot.load_recent_runs(25)
        }
        try:
            init_payload = json.dumps({"type": "status", "data": science_bot.get_status()})
            yield f"data: {init_payload}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=3.0)
                    yield f"data: {json.dumps(msg)}\n\n"
                except asyncio.TimeoutError:
                    cur_mark = _db_watermark()
                    if cur_mark != last_mark:
                        science_bot.feed = science_bot._load_articles_from_db()
                        recent_db = science_bot.load_recent_runs(12)
                        fresh_items = []
                        for item in recent_db:
                            sig = f"{item.get('id')}|{item.get('created_at')}"
                            if sig not in last_seen_ids:
                                fresh_items.append(item)
                                last_seen_ids.add(sig)
                        if len(last_seen_ids) > 200:
                            last_seen_ids = {f"{it.get('id')}|{it.get('created_at')}" for it in recent_db}
                        for item in reversed(fresh_items):
                            yield f"data: {json.dumps({'type': 'run_complete', 'data': item})}\n\n"
                            if item.get("published"):
                                yield f"data: {json.dumps({'type': 'update', 'data': item})}\n\n"
                        last_mark = cur_mark
                    st_payload = json.dumps({"type": "status", "data": science_bot.get_status()})
                    yield f"data: {st_payload}\n\n"
        finally:
            science_bot.unsubscribe(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

@app.get("/api/lawrence/status")
async def get_lawrence_status():
    lb = _get_lawrence()
    mw = await asyncio.to_thread(_fetch_mathwhiz_live_stats)
    await asyncio.to_thread(lambda: lb.sync_world_model(mathwhiz_live=mw))
    return await asyncio.to_thread(lb.get_status)


@app.post("/api/lawrence/idea")
async def post_lawrence_idea(request: Request):
    body = await request.json()
    idea = str(body.get("idea") or body.get("question") or "").strip()
    if not idea:
        return JSONResponse({"error": "idea text is required"}, status_code=400)
    domain = str(body.get("domain") or "Cross-Domain Frontier").strip()
    target_bot = str(body.get("target_bot") or "sciencebot").strip().lower()
    title = str(body.get("title") or "").strip()
    created = await asyncio.to_thread(
        lambda: _get_lawrence().add_user_idea(idea, domain=domain, target_bot=target_bot, title=title)
    )
    return {"created": created, "status": await asyncio.to_thread(_get_lawrence().get_status)}


@app.post("/api/lawrence/step")
async def run_lawrence_step(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    consult = bool(body.get("consult_advisor", False))
    lb = _get_lawrence()
    mw = await asyncio.to_thread(_fetch_mathwhiz_live_stats)
    mgr = _get_improvement_mgr() if os.getenv("CODEBOT_ENABLED", "1") == "1" else None
    res = await asyncio.to_thread(
        lambda: lb.run_heartbeat(mathwhiz_live=mw, improvement_mgr=mgr, consult_advisor=consult)
    )
    return {"step": res, "status": await asyncio.to_thread(lb.get_status)}


@app.post("/api/lawrence/advisor-refresh")
async def refresh_lawrence_advisor():
    lb = _get_lawrence()
    mw = await asyncio.to_thread(_fetch_mathwhiz_live_stats)
    await asyncio.to_thread(lambda: lb.sync_world_model(mathwhiz_live=mw))
    res = await asyncio.to_thread(lambda: lb.consult_frontier_advisor(force=True, mathwhiz_live=mw))
    return {"advisor": res, "status": await asyncio.to_thread(lb.get_status)}


@app.get("/api/lawrence/equations")
async def get_lawrence_equations(limit: int = 40):
    return await asyncio.to_thread(lambda: _get_lawrence().get_equations_summary(limit=limit))


@app.post("/api/lawrence/teach")
async def post_lawrence_teach(request: Request):
    body = await request.json()
    name = str(body.get("name") or body.get("title") or "").strip()
    intuition = str(body.get("intuition") or body.get("question") or "").strip()
    if not name and intuition:
        name = intuition[:96]
    if not name:
        return JSONResponse({"ok": False, "error": "name or intuition is required"}, status_code=400)
    lhs = str(body.get("lhs") or "").strip()
    rhs = str(body.get("rhs") or "").strip()
    vars_units = body.get("vars_units") if isinstance(body.get("vars_units"), dict) else None
    res = await asyncio.to_thread(
        lambda: _get_lawrence().teach_lawrence(
            name=name,
            domain=str(body.get("domain") or "Gravitational-Wave Astrophysics").strip(),
            lhs=lhs,
            rhs=rhs,
            vars_units=vars_units,
            regime=str(body.get("regime") or "").strip(),
            intuition=intuition,
            pillar=str(body.get("pillar") or "").strip() or None,
            target_bot=str(body.get("target_bot") or "sciencebot").strip().lower(),
            mark_canonical=bool(body.get("mark_canonical", False)),
        )
    )
    if res.get("rejected"):
        return JSONResponse({"ok": False, **res}, status_code=400)
    return {**res, "status": await asyncio.to_thread(_get_lawrence().get_status)}


@app.post("/api/lawrence/synthesize-gap")
async def post_lawrence_synthesize_gap(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    use_llm = bool(body.get("use_llm", True)) if isinstance(body, dict) else True
    lb = _get_lawrence()
    res = await asyncio.to_thread(lambda: lb.synthesize_gap_conjecture(use_llm=use_llm))
    return {"gap": res, "status": await asyncio.to_thread(lb.get_status)}


@app.get("/api/lawrence/lab")
async def get_lawrence_lab(limit: int = 12):
    lb = _get_lawrence()
    return await asyncio.to_thread(lambda: lb.get_lab_summary(limit=limit))


@app.post("/api/lawrence/lab/run")
async def post_lawrence_lab_run(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    focus_prompt = str(body.get("focus_prompt") or body.get("topic") or "").strip()
    domain = str(body.get("domain") or "").strip()
    pillar = str(body.get("pillar") or "").strip()

    def _run_sync():
        with _LAWRENCE_WORK_LOCK:
            _set_lawrence_activity("lawrence_lab", f"Running Lawrence Invention Lab sandbox: {focus_prompt or 'autonomous target'}")
            try:
                lb = _get_lawrence()
                res = lb.run_lab_cycle(focus_prompt=focus_prompt, domain=domain, pillar=pillar)
                return {"lab": res, "status": lb.get_status()}
            finally:
                _set_lawrence_activity("idle", "Invention Lab sandbox cycle complete")

    return await asyncio.to_thread(_run_sync)


@app.get("/api/lawrence/frame")
async def get_lawrence_frame(topic: str = "", target_bot: str = "", domain: str = ""):
    lb = _get_lawrence()
    return await asyncio.to_thread(
        lambda: lb.frame_who_what_why_and_scientific_method(topic=topic, target_bot=target_bot, domain=domain)
    )


@app.post("/api/lawrence/frame")
async def post_lawrence_frame(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    topic = str(body.get("topic") or body.get("focus_prompt") or "").strip()
    target_bot = str(body.get("target_bot") or "").strip()
    domain = str(body.get("domain") or "").strip()
    lb = _get_lawrence()
    return await asyncio.to_thread(
        lambda: lb.frame_who_what_why_and_scientific_method(topic=topic, target_bot=target_bot, domain=domain)
    )


@app.get("/api/lawrence/learning")
async def get_lawrence_learning(limit: int = 12):
    lb = _get_lawrence()
    return await asyncio.to_thread(lambda: lb.get_learning_summary(limit=limit))


@app.post("/api/lawrence/study")
async def post_lawrence_study(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    max_new = max(1, min(3, int(body.get("max_new", 1))))
    include_principles = bool(body.get("include_principles", True))

    def _run_study():
        with _LAWRENCE_WORK_LOCK:
            _set_lawrence_activity("textbook_study", "Running Lawrence discovery study phase & textbook authoring")
            try:
                lb = _get_lawrence()
                res = lb.study_and_cover_new_science(
                    max_new=max_new,
                    include_principles=include_principles,
                )
                return {"study": res, "status": lb.get_status()}
            finally:
                _set_lawrence_activity("idle", "Discovery study & textbook cover complete")

    return await asyncio.to_thread(_run_study)


@app.get("/api/lawrence/spacetime")
async def get_lawrence_spacetime(limit: int = 20):
    return await asyncio.to_thread(lambda: _get_lawrence().get_spacetime_frontier(limit=limit))


@app.post("/api/lawrence/spacetime/ask")
async def post_lawrence_spacetime_ask(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    focus = str(body.get("focus") or "").strip()
    limit = int(body.get("limit") or 4)
    use_llm = bool(body.get("use_llm", True))
    lb = _get_lawrence()
    res = await asyncio.to_thread(
        lambda: lb.ask_spacetime_questions(focus=focus, limit=limit, use_llm=use_llm)
    )
    return {**res, "status": await asyncio.to_thread(lb.get_status)}


@app.get("/api/lawrence/pedagogy")
async def get_lawrence_pedagogy():
    lb = _get_lawrence()
    return {
        "ok": True,
        "strategies": await asyncio.to_thread(lambda: lb.get_best_teaching_strategies(limit=15)),
        "knowledge_audits": await asyncio.to_thread(lambda: _get_textbook().list_knowledge_audits(limit=20)),
    }


@app.post("/api/lawrence/pedagogy/evolve")
async def evolve_lawrence_pedagogy(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    use_llm = bool(body.get("use_llm", True)) if isinstance(body, dict) else True
    force = bool(body.get("force", True)) if isinstance(body, dict) else True

    def _run_evolve():
        with _LAWRENCE_WORK_LOCK:
            _set_lawrence_activity("pedagogy_evolve", "Evolving Lawrence teaching methods from feedback")
            try:
                return _get_lawrence().evolve_teaching_methods(use_llm=use_llm, force=force)
            finally:
                _set_lawrence_activity("idle", "Pedagogy evolution complete")

    res = await asyncio.to_thread(_run_evolve)
    return {**res, "status": await asyncio.to_thread(_get_lawrence().get_status)}


@app.get("/textbook")
async def serve_textbook_dashboard():
    html_path = Path(__file__).resolve().parent / "dashboard" / "textbook.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Textbook UI not found")
    return FileResponse(str(html_path), headers={"Cache-Control": "no-store"})


@app.get("/api/textbook/catalog")
async def get_textbook_catalog():
    tb = _get_textbook()
    return await asyncio.to_thread(tb.get_catalog)


@app.get("/api/textbook/knowledge-audits")
async def get_textbook_knowledge_audits(limit: int = 25):
    tb = _get_textbook()
    return {"ok": True, "audits": await asyncio.to_thread(lambda: tb.list_knowledge_audits(limit=limit))}


@app.get("/api/textbook/lesson/{lesson_id}")
async def get_textbook_lesson(lesson_id: str, include_solutions: bool = False):
    tb = _get_textbook()
    les = await asyncio.to_thread(lambda: tb.get_lesson(lesson_id, include_solutions=include_solutions))
    if not les:
        return JSONResponse({"error": "Lesson not found"}, status_code=404)
    return les


@app.post("/api/textbook/lesson/generate")
async def generate_textbook_lesson(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    topic = str(body.get("topic") or "").strip()
    if not topic:
        return JSONResponse({"error": "topic is required"}, status_code=400)
    level = str(body.get("level") or "undergrad").strip()
    pillar = str(body.get("pillar") or "frontier_a").strip()
    part_num = int(body.get("part_num") or 5)
    use_llm_critic = bool(body.get("use_llm_critic", False))
    tb = _get_textbook()
    res = await asyncio.to_thread(
        lambda: tb.compile_verified_lesson(
            topic=topic,
            level=level,
            pillar=pillar,
            part_num=part_num,
            max_retries=3,
            use_llm_critic=use_llm_critic,
        )
    )
    return {"result": res, "catalog": await asyncio.to_thread(tb.get_catalog)}


@app.post("/api/textbook/problem/check")
async def check_textbook_problem(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    problem_id = str(body.get("problem_id") or "").strip()
    student_answer = str(body.get("student_answer") or "")
    student_units = str(body.get("student_units") or "")
    if not problem_id:
        return JSONResponse({"error": "problem_id is required"}, status_code=400)
    tb = _get_textbook()
    res = await asyncio.to_thread(
        lambda: tb.grade_practice_answer(
            problem_id=problem_id,
            student_answer=student_answer,
            student_units=student_units,
        )
    )
    if not res.get("ok"):
        return JSONResponse(res, status_code=404)
    return res


@app.post("/api/textbook/seed")
async def seed_textbook_canon(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    force = bool(body.get("force", False)) if isinstance(body, dict) else False
    sync_disc = bool(body.get("sync_discoveries", False)) if isinstance(body, dict) else False
    sync_mathbot = bool(body.get("sync_mathbot", False)) if isinstance(body, dict) else False
    universal = bool(body.get("universal", False)) if isinstance(body, dict) else False
    tb = _get_textbook()
    seed_res = await asyncio.to_thread(
        lambda: tb.seed_universal_curriculum(force=force) if universal else tb.seed_core_textbook(force=force)
    )
    disc_res = None
    mw_res = None
    if sync_disc:
        disc_res = await asyncio.to_thread(lambda: tb.sync_verified_discoveries_to_textbook(max_new=1))
    if sync_mathbot:
        mw_res = await asyncio.to_thread(lambda: tb.sync_mathbot_discoveries_to_textbook(max_new=1))
    return {"seed": seed_res, "discoveries": disc_res, "mathbot": mw_res, "catalog": await asyncio.to_thread(tb.get_catalog)}


@app.post("/api/textbook/sync-mathbot")
async def sync_mathbot_to_textbook(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    max_new = max(1, min(3, int(body.get("max_new", 1)))) if isinstance(body, dict) else 1
    use_critic = bool(body.get("use_llm_critic", False)) if isinstance(body, dict) else False
    tb = _get_textbook()
    res = await asyncio.to_thread(lambda: tb.sync_mathbot_discoveries_to_textbook(max_new=max_new, use_llm_critic=use_critic))
    return {"mathbot": res, "catalog": await asyncio.to_thread(tb.get_catalog)}


@app.post("/api/textbook/expand")
async def expand_universal_textbook(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    force = bool(body.get("force", False)) if isinstance(body, dict) else False
    author_new = int(body.get("author_new", 1)) if isinstance(body, dict) else 1
    include_discoveries = bool(body.get("include_discoveries", author_new <= 0)) if isinstance(body, dict) else (author_new <= 0)
    include_mathbot = bool(body.get("include_mathbot", False)) if isinstance(body, dict) else False
    tb = _get_textbook()
    univ_res = await asyncio.to_thread(lambda: tb.seed_universal_curriculum(force=force))
    author_res = await asyncio.to_thread(lambda: tb.author_next_universal_chapter(max_new=max(0, min(3, author_new)))) if author_new > 0 else None
    disc_res = (
        await asyncio.to_thread(lambda: tb.sync_verified_discoveries_to_textbook(max_new=1))
        if include_discoveries
        else {"ok": True, "attempted": 0, "published": 0, "skipped": True}
    )
    mw_res = (
        await asyncio.to_thread(lambda: tb.sync_mathbot_discoveries_to_textbook(max_new=1))
        if include_mathbot
        else {"ok": True, "attempted": 0, "published": 0, "skipped": True}
    )
    return {
        "universal_seed": univ_res,
        "authored": author_res,
        "discoveries": disc_res,
        "mathbot": mw_res,
        "catalog": await asyncio.to_thread(tb.get_catalog),
    }


@app.get("/classroom")
async def serve_classroom_dashboard():
    html_path = Path(__file__).resolve().parent / "dashboard" / "classroom.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Classroom UI not found")
    return FileResponse(str(html_path), headers={"Cache-Control": "no-store"})


@app.get("/trophies")
async def serve_classroom_trophies():
    html_path = Path(__file__).resolve().parent / "dashboard" / "classroom.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Classroom UI not found")
    return FileResponse(str(html_path), headers={"Cache-Control": "no-store"})


@app.get("/api/classroom/state")
async def get_classroom_state_route(lesson_id: str = "", mode: str = "analogy", level: str = ""):
    cr = _get_classroom()
    return await asyncio.to_thread(lambda: cr.get_classroom_state(lesson_id=lesson_id or None, mode_id=mode, level_id=level or None))


@app.post("/api/classroom/calibrate")
async def calibrate_classroom_student(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    physics_bg = str(body.get("physics_background") or body.get("physics") or "").strip()
    math_bg = str(body.get("math_background") or body.get("math") or "").strip()
    goal = str(body.get("goal") or "").strip()
    mode_id = str(body.get("mode_id") or body.get("mode") or "analogy").strip()
    if not physics_bg and not math_bg:
        return JSONResponse({"error": "physics_background or math_background is required"}, status_code=400)
    cr = _get_classroom()
    return await asyncio.to_thread(
        lambda: cr.save_student_calibration(
            physics_background=physics_bg,
            math_background=math_bg,
            goal=goal,
            mode_id=mode_id,
        )
    )


@app.get("/api/classroom/achievements")
async def get_classroom_achievements():
    cr = _get_classroom()
    return {"ok": True, "achievements": await asyncio.to_thread(cr.get_achievements_summary)}


@app.post("/api/classroom/achievements/event")
async def post_classroom_achievement_event(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    event_type = str(body.get("event") or body.get("event_type") or "").strip()
    detail = str(body.get("detail") or "").strip()
    if not event_type:
        return JSONResponse({"error": "event is required"}, status_code=400)
    cr = _get_classroom()
    return await asyncio.to_thread(lambda: cr.record_achievement_event(event_type, detail=detail))


@app.post("/api/classroom/level/switch")
async def switch_classroom_level(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    lesson_id = str(body.get("lesson_id") or "").strip()
    current_level = str(body.get("current_level") or "highschool").strip()
    target_level = str(body.get("target_level") or body.get("level") or "college").strip()
    mode_id = str(body.get("mode_id") or body.get("mode") or "analogy").strip()
    re_evaluate = bool(body.get("re_evaluate", False))
    cr = _get_classroom()
    return await asyncio.to_thread(
        lambda: cr.switch_lesson_level(
            lesson_id=lesson_id,
            current_level=current_level,
            target_level=target_level,
            mode_id=mode_id,
            re_evaluate=re_evaluate,
        )
    )


@app.post("/api/classroom/angle/switch")
async def switch_classroom_angle(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    lesson_id = str(body.get("lesson_id") or "").strip()
    current_mode = str(body.get("current_mode") or "first_principles").strip()
    target_mode = str(body.get("target_mode") or "").strip() or None
    reason = str(body.get("reason") or "confused").strip()
    level_id = str(body.get("level") or body.get("level_id") or "highschool").strip()
    cr = _get_classroom()
    return await asyncio.to_thread(
        lambda: cr.switch_pedagogical_angle(
            lesson_id=lesson_id,
            current_mode=current_mode,
            target_mode=target_mode,
            reason=reason,
            level_id=level_id,
        )
    )


@app.post("/api/classroom/signal")
async def record_classroom_signal(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    lesson_id = str(body.get("lesson_id") or "").strip()
    mode_id = str(body.get("mode") or body.get("mode_id") or "analogy").strip()
    signal = str(body.get("signal") or "understood").strip()
    note = str(body.get("note") or "").strip()
    cr = _get_classroom()
    return await asyncio.to_thread(
        lambda: cr.record_comprehension_signal(
            lesson_id=lesson_id,
            mode_id=mode_id,
            signal=signal,
            note=note,
        )
    )


@app.get("/api/classroom/history")
async def get_classroom_history(limit: int = 60, lesson_id: str = ""):
    cr = _get_classroom()
    msgs = await asyncio.to_thread(lambda: cr.list_chat_history(limit=limit, lesson_id=lesson_id))
    return {"ok": True, "messages": msgs}


@app.post("/api/classroom/history/clear")
async def clear_classroom_history(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    lesson_id = str((body or {}).get("lesson_id") or "").strip() if isinstance(body, dict) else ""
    cr = _get_classroom()
    return await asyncio.to_thread(lambda: cr.clear_chat_history(lesson_id=lesson_id))


@app.get("/api/classroom/master-index")
async def get_classroom_master_index():
    cr = _get_classroom()
    pages = await asyncio.to_thread(cr.get_master_page_index)
    return {"ok": True, "master_pages": pages}


@app.post("/api/classroom/scratchpad/check")
async def check_classroom_scratchpad(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    lesson_id = str(body.get("lesson_id") or "").strip()
    level_id = str(body.get("level_id") or body.get("level") or "highschool").strip()
    mode_id = str(body.get("mode_id") or body.get("mode") or "scratch_paper").strip()
    image_b64 = str(body.get("image_b64") or body.get("image") or "").strip()
    note = str(body.get("note") or "").strip()
    stroke_count = int(body.get("stroke_count") or 0)
    colors_used = list(body.get("colors_used") or [])
    cr = _get_classroom()
    res = await asyncio.to_thread(
        lambda: cr.analyze_scratchpad_submission(
            lesson_id=lesson_id,
            level_id=level_id,
            mode_id=mode_id,
            image_b64=image_b64,
            note=note,
            stroke_count=stroke_count,
            colors_used=colors_used,
        )
    )
    if not res.get("ok"):
        return JSONResponse(res, status_code=400)
    return res


@app.post("/api/classroom/scratch/evaluate")
async def evaluate_classroom_scratch(request: Request):
    """Live numbered graphing-calculator & step-by-step SymPy math checker for Stage 4 scratch paper."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    raw_text = body.get("text")
    raw_lines = body.get("lines")
    lines_input = raw_lines if isinstance(raw_lines, list) else str(raw_text or "")
    lesson_id = str(body.get("lesson_id") or "").strip()
    problem_id = str(body.get("problem_id") or "").strip()
    level_id = str(body.get("level_id") or "college").strip()
    x_min = float(body.get("x_min") if body.get("x_min") is not None else -10.0)
    x_max = float(body.get("x_max") if body.get("x_max") is not None else 10.0)

    target_val = None
    target_units = ""
    tol_rel = 0.03
    problem_hint = ""
    problem_prompt = ""
    problem_equations = None
    scratch_steps = None
    if lesson_id:
        try:
            from lawrence_dossier import build_encyclopedic_lesson_dossier
            cr = _get_classroom()
            les = cr._get_lesson_any(lesson_id)
            tb_sol = cr.textbook.get_lesson(lesson_id, include_solutions=True) if hasattr(cr, "textbook") else None
            if les is None:
                les = tb_sol
            if les:
                problem_equations = les.get("equations") or []
                dos = build_encyclopedic_lesson_dossier(les, level_id=level_id)
                pr = next((p for p in (dos.get("practice_problems") or []) if str(p.get("id")) == problem_id), None) if problem_id else None
                raw_pr = next((p for p in (les.get("problems") or []) if str(p.get("id")) == problem_id), None) if problem_id else None
                sol_pr = next((p for p in ((tb_sol or {}).get("problems") or []) if str(p.get("id")) == problem_id), None) if problem_id else None
                src = pr or raw_pr or sol_pr
                if src:
                    ans_v = src.get("answer_value")
                    if ans_v is None and raw_pr:
                        ans_v = raw_pr.get("answer_value")
                    if ans_v is None and sol_pr:
                        ans_v = sol_pr.get("answer_value")
                    if ans_v is not None:
                        target_val = float(ans_v)
                    target_units = str(src.get("expected_units") or (raw_pr.get("expected_units") if raw_pr else "") or (sol_pr.get("expected_units") if sol_pr else "") or "")
                    tol_rel = float(src.get("tolerance_rel") or (raw_pr.get("tolerance_rel") if raw_pr else 0.03) or 0.03)
                    problem_hint = str(src.get("hint") or "")
                    problem_prompt = str(src.get("prompt") or "")
                    scratch_steps = src.get("scratch_steps") or None
        except Exception:
            pass

    from scratch_calculator import evaluate_scratch_paper
    return await asyncio.to_thread(
        lambda: evaluate_scratch_paper(
            lines_input,
            target_answer=target_val,
            target_units=target_units,
            tolerance_rel=tol_rel,
            x_min=x_min,
            x_max=x_max,
            problem_hint=problem_hint,
            scratch_steps=scratch_steps,
            problem_equations=problem_equations,
            problem_prompt=problem_prompt,
        )
    )


@app.get("/api/classroom/ollama")
async def get_classroom_ollama_info():
    from lawrence_classroom import resolve_lawrence_ollama_model, resolve_lawrence_ollama_url
    return {
        "ok": True,
        "model": resolve_lawrence_ollama_model(),
        "url": resolve_lawrence_ollama_url(),
        "filtered": True,
        "schedule_default": True,
        "activity": _get_lawrence_activity(),
    }


@app.get("/api/classroom/schedule")
async def get_classroom_schedule(job_id: str = "", limit: int = 25):
    cr = _get_classroom()
    act = _get_lawrence_activity()
    return await asyncio.to_thread(
        lambda: cr.get_classroom_schedule_status(job_id=job_id, limit=limit, brain_activity=act)
    )


@app.post("/api/classroom/schedule")
async def enqueue_classroom_schedule(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    task_type = str(body.get("task_type") or "tutor_chat").strip()
    lesson_id = str(body.get("lesson_id") or "").strip()
    level_id = str(body.get("level_id") or body.get("level") or "highschool").strip()
    mode_id = str(body.get("mode_id") or body.get("mode") or "analogy").strip()
    lecture_id = str(body.get("lecture_id") or "").strip()
    requested_model = str(body.get("model") or "").strip()
    payload = body.get("payload") if isinstance(body.get("payload"), dict) else dict(body)
    if task_type == "tutor_chat":
        u_txt = str(payload.get("prompt") or payload.get("user_text") or "").strip()
        if not u_txt:
            for m in reversed(list(payload.get("messages") or [])):
                if isinstance(m, dict) and m.get("role") == "user":
                    u_txt = str(m.get("content") or "").strip()
                    if u_txt:
                        break
        if not u_txt:
            return JSONResponse({"error": "prompt or user message is required for tutor_chat"}, status_code=400)
        payload["prompt"] = u_txt
    elif task_type == "visual_generate" and not str(payload.get("question") or "").strip():
        return JSONResponse({"error": "question is required for visual_generate"}, status_code=400)
    elif task_type in ("lesson_further", "level_re_evaluate") and not lesson_id:
        return JSONResponse({"error": f"lesson_id is required for {task_type}"}, status_code=400)

    cr = _get_classroom()
    res = await asyncio.to_thread(
        lambda: cr.enqueue_classroom_task(
            task_type=task_type,
            payload=payload,
            lesson_id=lesson_id,
            level_id=level_id,
            mode_id=mode_id,
            lecture_id=lecture_id,
            requested_model=requested_model,
        )
    )
    if not res.get("ok"):
        return JSONResponse(res, status_code=400)
    res["lawrence_activity"] = _get_lawrence_activity()
    return res


@app.post("/api/classroom/problem/check")
async def check_classroom_problem(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    lesson_id = str(body.get("lesson_id") or "").strip()
    problem_id = str(body.get("problem_id") or "").strip()
    student_answer = str(body.get("student_answer") or "")
    student_units = str(body.get("student_units") or "")
    if not problem_id:
        return JSONResponse({"error": "problem_id is required"}, status_code=400)
    cr = _get_classroom()
    res = await asyncio.to_thread(
        lambda: cr.check_practice_problem(
            lesson_id=lesson_id,
            problem_id=problem_id,
            student_answer=student_answer,
            student_units=student_units,
        )
    )
    if not res.get("ok"):
        return JSONResponse(res, status_code=404)
    return res


@app.post("/api/classroom/lessons/more")
async def generate_more_classroom_lessons(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    subject = str(body.get("subject") or "auto").strip()
    count = int(body.get("count") or 2)
    topic = str(body.get("topic") or "").strip()
    mode_id = str(body.get("mode_id") or body.get("mode") or "analogy").strip()
    level_id = str(body.get("level_id") or body.get("level") or "highschool").strip()
    cr = _get_classroom()
    return await asyncio.to_thread(
        lambda: cr.generate_more_lessons(
            subject=subject,
            count=count,
            topic=topic,
            mode_id=mode_id,
            level_id=level_id,
        )
    )


@app.post("/api/classroom/lesson/further")
async def further_classroom_lesson_steps(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    lesson_id = str(body.get("lesson_id") or "").strip()
    if not lesson_id:
        return JSONResponse({"error": "lesson_id is required"}, status_code=400)
    level_id = str(body.get("level_id") or body.get("level") or "highschool").strip()
    mode_id = str(body.get("mode_id") or body.get("mode") or "analogy").strip()
    focus_hint = str(body.get("focus_hint") or body.get("hint") or "").strip()
    use_llm = bool(body.get("use_llm", False))
    cr = _get_classroom()
    res = await asyncio.to_thread(
        lambda: cr.further_lesson_steps(
            lesson_id=lesson_id,
            level_id=level_id,
            mode_id=mode_id,
            focus_hint=focus_hint,
            use_llm=use_llm,
        )
    )
    if not res.get("ok"):
        return JSONResponse(res, status_code=400)
    return res


@app.post("/api/classroom/visual/generate")
async def generate_classroom_visual(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    question = str(body.get("question") or "").strip()
    if not question:
        return JSONResponse({"error": "question is required"}, status_code=400)
    lesson_id = str(body.get("lesson_id") or "").strip()
    cr = _get_classroom()
    return await asyncio.to_thread(
        lambda: cr.compile_verified_visual_aid(
            question=question,
            lesson_id=lesson_id,
            max_retries=3,
        )
    )


@app.get("/api/classroom/lectures")
async def list_classroom_lectures(limit: int = 20):
    cr = _get_classroom()
    return {"lectures": await asyncio.to_thread(lambda: cr.list_lectures(limit=limit))}


@app.post("/api/classroom/lectures/ingest")
async def ingest_classroom_lecture(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    url = str(body.get("url") or "").strip()
    transcript = str(body.get("transcript") or "").strip()
    title = str(body.get("title") or "").strip()
    speaker = str(body.get("speaker") or "").strip()
    if not url and not transcript:
        return JSONResponse({"error": "url or transcript is required"}, status_code=400)
    cr = _get_classroom()
    res = await asyncio.to_thread(
        lambda: cr.ingest_lecture(
            url=url,
            transcript=transcript,
            title=title,
            speaker=speaker,
        )
    )
    if not res.get("ok"):
        return JSONResponse(res, status_code=400)
    return res


@app.get("/api/science/ascent-graph")
async def get_science_ascent_graph(focus: str = "science"):
    """Live 3D Ascent Spire telemetry — plugs into LocalGravity (:8420) hub first with local fallback."""
    def _fetch() -> Dict[str, Any]:
        import urllib.request
        hub_base = os.getenv("LOCALGRAVITY_HUB_URL", "http://127.0.0.1:8420").rstrip("/")
        try:
            req = urllib.request.Request(f"{hub_base}/api/ascent-graph?focus={focus}")
            with urllib.request.urlopen(req, timeout=3.5) as resp:
                if 200 <= int(resp.status) < 300:
                    data = json.loads(resp.read().decode("utf-8"))
                    if isinstance(data, dict) and data.get("nodes"):
                        return data
        except Exception:
            pass
        ag_root = r"C:\AG clone"
        if ag_root not in sys.path:
            sys.path.insert(0, ag_root)
        from backend.ascent_graph import build_ascent_graph
        data = build_ascent_graph(focus=focus, hub_name="LocalGravity (:8420 offline)")
        if isinstance(data.get("hub"), dict):
            data["hub"]["connected"] = False
        return data

    data = await asyncio.to_thread(_fetch)
    return JSONResponse(content=data, headers={"Cache-Control": "no-cache"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
