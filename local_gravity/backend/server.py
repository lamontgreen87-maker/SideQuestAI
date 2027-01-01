"""FastAPI server for LocalGravity (Antigravity clone + Full PC Control over Tailscale)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import subprocess
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import pc_control
from .agent import AgentRunner, ApprovalManager
from .ascent_graph import build_ascent_graph
from .auth import COOKIE_NAME, SESSION_TTL_SECONDS, AuthManager
from .frontier_alerts import (
    get_frontier_events,
    load_alert_prefs,
    load_workbench_state,
    read_pc_clipboard,
    save_alert_prefs,
    save_workbench_state,
    send_ntfy_alert,
    write_pc_clipboard,
)
from .gamepad import GamepadBridge
from .lawrence_cluster import LAWRENCE_AGENT_ID, get_cluster_status
from .navi_head import NAVI_AGENT_ID
from .config import (
    APP_ROOT,
    DEFAULT_PORT,
    RX_9060_XT_PRESETS,
    SCREENSHOTS_DIR,
    STATIC_DIR,
    UPLOADS_DIR,
    WINDOWS_9060XT_TIPS,
    ensure_data_dirs,
)
from .llm import LLMClient, check_provider_status
from .mcp_client import MCPManager
from .storage import Storage
from .subagents import SubagentManager
from .tailscale import get_lan_ips, get_tailscale_info
from .tasks_sched import AutomationManager, BackgroundTaskManager
from .tools import PathSecurityError, build_file_tree, resolve_workspace_path

PUBLIC_API_PATHS = {
    "/api/health",
    "/api/auth/status",
    "/api/auth/login",
    "/api/auth/logout",
}


class LoginReq(BaseModel):
    passcode: str


class ChangePasscodeReq(BaseModel):
    new_passcode: str = Field(..., min_length=4)


class CreateConversationReq(BaseModel):
    workspace_path: str | None = None
    title: str = "New Conversation"


class UpdateConversationReq(BaseModel):
    title: str | None = None
    workspace_path: str | None = None


class ChatReq(BaseModel):
    message: str = ""
    plan_mode: bool = False
    model: str | None = None
    images: list[dict[str, Any]] = Field(default_factory=list)


class ImageUploadReq(BaseModel):
    filename: str = "photo.jpg"
    data_url: str = Field(..., min_length=16)


class ApprovalReq(BaseModel):
    approved: bool = True
    reason: str = ""
    comment: str = ""
    always_allow: bool = False
    answers: list[dict[str, Any]] | None = None


class MemoryReq(BaseModel):
    key: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    scope: str = "global"
    workspace_path: str = ""


class UpdateArtifactReq(BaseModel):
    content: str
    title: str | None = None


class SaveFileReq(BaseModel):
    workspace: str
    path: str
    content: str


class MkdirReq(BaseModel):
    parent: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)


class KillProcReq(BaseModel):
    pid: int | None = None
    name: str | None = None


class FocusWinReq(BaseModel):
    title: str


class OpenUrlReq(BaseModel):
    url: str = Field(..., min_length=8)


class DesktopActionReq(BaseModel):
    action: str
    x: int | None = None
    y: int | None = None
    dx: int = 0
    dy: int = 0
    text: str | None = None
    key: str | None = None
    target: str | None = None


class DirectCommandReq(BaseModel):
    command: str = Field(..., min_length=1)
    cwd: str | None = None
    timeout_seconds: int = 45


class PowerReq(BaseModel):
    action: str
    confirm: bool = False


class StartTaskReq(BaseModel):
    command: str = Field(..., min_length=1)
    cwd: str | None = None
    title: str | None = None


class TaskInputReq(BaseModel):
    input: str


class CreateAutomationReq(BaseModel):
    name: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    workspace_path: str | None = None
    interval_minutes: int = 15
    one_shot: bool = False


class ToggleAutomationReq(BaseModel):
    enabled: bool


class UpsertMCPReq(BaseModel):
    name: str = Field(..., min_length=1)
    command: str = Field(..., min_length=1)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True


class GamepadStateReq(BaseModel):
    name: str = "Backbone Controller"
    mode: str | None = None
    buttons: int = 0
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    lt: float = 0.0
    rt: float = 0.0


class GamepadModeReq(BaseModel):
    mode: str = "auto"


def create_app(
    storage: Storage | None = None,
    llm_client: LLMClient | None = None,
    auth_manager: AuthManager | None = None,
    mcp_manager: MCPManager | None = None,
    server_port: int = DEFAULT_PORT,
) -> FastAPI:
    store = storage or Storage()
    auth = auth_manager or AuthManager()
    llm = llm_client or LLMClient()
    approvals = ApprovalManager()
    task_mgr = BackgroundTaskManager()
    auto_mgr = AutomationManager(store.db_path)
    mcp_mgr = mcp_manager or MCPManager()
    sub_mgr = SubagentManager(store, llm)
    gamepad_bridge = GamepadBridge()
    runner = AgentRunner(
        store,
        llm_client=llm,
        approvals=approvals,
        task_manager=task_mgr,
        automation_manager=auto_mgr,
        mcp_manager=mcp_mgr,
        subagent_manager=sub_mgr,
    )

    async def _run_scheduled_automation(auto_item: dict[str, Any]) -> str:
        ws = auto_item.get("workspace_path") or str(APP_ROOT)
        conv = store.create_conversation(ws, title=f"[Auto] {auto_item['name']}")
        prev_mode = store.get_settings().get("approval_mode", "ask_commands")
        last_reply = ""
        try:
            async for ev in runner.run_turn(conv["id"], auto_item["prompt"]):
                if ev["type"] == "assistant_end":
                    last_reply = (ev.get("message") or {}).get("content") or last_reply
                elif ev["type"] == "approval_required" and ev["kind"] == "tool":
                    # Automations deny destructive power actions automatically
                    if ev.get("name") == "power_control":
                        approvals.resolve(ev["approval_id"], {"approved": False, "reason": "Blocked in unattended automation"})
                    else:
                        approvals.resolve(ev["approval_id"], {"approved": True})
        finally:
            store.update_settings({"approval_mode": prev_mode})
        return last_reply or "Completed."

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        auto_mgr.start_loop(_run_scheduled_automation)
        try:
            yield
        finally:
            auto_mgr.stop_loop()
            gamepad_bridge.disconnect()
            await mcp_mgr.close_all()

    app = FastAPI(title="LocalGravity", version="0.3.0", lifespan=lifespan)

    app.state.storage = store
    app.state.auth = auth
    app.state.runner = runner
    app.state.approvals = approvals
    app.state.tasks = task_mgr
    app.state.automations = auto_mgr
    app.state.mcp = mcp_mgr
    app.state.subagents = sub_mgr
    app.state.gamepad = gamepad_bridge
    app.state.server_port = server_port

    def _extract_token(request: Request) -> str | None:
        header = request.headers.get("authorization") or ""
        if header.lower().startswith("bearer "):
            return header[7:].strip()
        return request.cookies.get(COOKIE_NAME)

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        path = request.url.path
        needs_auth = (
            (path.startswith("/api/") and path not in PUBLIC_API_PATHS)
            or path.startswith("/science-proxy")
            or path.startswith("/mathbot-proxy")
            or path in {"/sciencebot", "/classroom", "/textbook", "/blackholes", "/bh-lab", "/mathbot"}
        )
        if needs_auth:
            is_local_ascent = (
                path == "/api/ascent-graph"
                and request.client is not None
                and request.client.host in {"127.0.0.1", "::1"}
            )
            settings = store.get_settings()
            if settings.get("auth_enabled", True) and not is_local_ascent:
                token = _extract_token(request)
                if not auth.verify_session_token(token):
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Authentication required. Enter your LocalGravity passcode."},
                    )
        response = await call_next(request)
        if path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        return response

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/manifest.json")
    async def manifest() -> FileResponse:
        return FileResponse(STATIC_DIR / "manifest.json", media_type="application/manifest+json")

    @app.get("/sw.js")
    async def service_worker() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "sw.js",
            media_type="application/javascript",
            headers={
                "Service-Worker-Allowed": "/",
                "Cache-Control": "no-cache, no-store, must-revalidate",
            },
        )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "app": "LocalGravity",
            "version": "0.2.0",
            "default_workspace": str(APP_ROOT),
            "lan_ips": get_lan_ips(),
        }

    # ---- Auth Endpoints ----

    @app.get("/api/auth/status")
    async def auth_status(request: Request) -> dict[str, Any]:
        settings = store.get_settings()
        enabled = bool(settings.get("auth_enabled", True))
        authenticated = (not enabled) or auth.verify_session_token(_extract_token(request))
        return {
            "auth_enabled": enabled,
            "authenticated": authenticated,
        }

    @app.post("/api/auth/login")
    async def auth_login(req: LoginReq, response: Response) -> dict[str, Any]:
        if not auth.verify_passcode(req.passcode):
            raise HTTPException(status_code=401, detail="Invalid passcode")
        token = auth.create_session_token()
        response.set_cookie(
            key=COOKIE_NAME,
            value=token,
            max_age=SESSION_TTL_SECONDS,
            httponly=True,
            samesite="lax",
        )
        return {"authenticated": True}

    @app.post("/api/auth/logout")
    async def auth_logout(response: Response) -> dict[str, Any]:
        response.delete_cookie(COOKIE_NAME)
        return {"authenticated": False}

    @app.get("/api/auth/passcode")
    async def get_passcode_info() -> dict[str, Any]:
        return {"passcode": auth.passcode}

    @app.put("/api/auth/passcode")
    async def update_passcode(req: ChangePasscodeReq, response: Response) -> dict[str, Any]:
        try:
            auth.set_passcode(req.new_passcode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        token = auth.create_session_token()
        response.set_cookie(
            key=COOKIE_NAME,
            value=token,
            max_age=SESSION_TTL_SECONDS,
            httponly=True,
            samesite="lax",
        )
        return {"updated": True, "passcode": auth.passcode}

    # ---- Tailscale & Presets & Settings ----

    @app.get("/api/tailscale")
    async def tailscale_info(request: Request) -> dict[str, Any]:
        port = request.url.port or app.state.server_port
        info = get_tailscale_info(port=port)
        info["passcode"] = auth.passcode
        return info

    @app.get("/api/presets")
    async def presets() -> dict[str, Any]:
        return {
            "gpu_profile": "AMD Radeon RX 9060 XT (16GB VRAM, Windows)",
            "presets": RX_9060_XT_PRESETS,
            "tips": WINDOWS_9060XT_TIPS,
        }

    @app.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        return store.get_settings()

    @app.put("/api/settings")
    async def update_settings(payload: dict[str, Any]) -> dict[str, Any]:
        return store.update_settings(payload)

    @app.get("/api/provider/status")
    async def provider_status() -> dict[str, Any]:
        settings = store.get_settings()
        status = await check_provider_status(settings)
        models = list(status.get("models") or [])
        existing_ids = {m.get("id") if isinstance(m, dict) else str(m) for m in models}
        if LAWRENCE_AGENT_ID not in existing_ids:
            models.insert(0, {"id": LAWRENCE_AGENT_ID, "size_gb": 0, "vision": True})
        if NAVI_AGENT_ID not in existing_ids:
            models.insert(0, {"id": NAVI_AGENT_ID, "size_gb": 1.2, "vision": True})
        status["models"] = models
        return status

    @app.get("/api/cluster/status")
    async def cluster_status() -> dict[str, Any]:
        settings = store.get_settings()
        host = str(settings.get("ollama_host") or "http://127.0.0.1:11434")
        return await get_cluster_status(ollama_host=host)

    @app.get("/api/ascent-graph")
    async def ascent_graph(focus: str = Query(default="all")) -> JSONResponse:
        data = await asyncio.to_thread(build_ascent_graph, focus=focus, hub_name="LocalGravity (:8420)")
        return JSONResponse(
            content=data,
            headers={"Cache-Control": "no-cache", "Access-Control-Allow-Origin": "*"},
        )

    # ---- Frontier Find Alerts, Custom Ringtones & Seamless Calc/Notepad Workbench ----

    @app.get("/api/alerts/frontier")
    async def frontier_alerts(limit: int = Query(default=25, ge=1, le=50)) -> JSONResponse:
        data = await asyncio.to_thread(get_frontier_events, limit=limit)
        return JSONResponse(content=data, headers={"Cache-Control": "no-cache"})

    @app.get("/api/alerts/prefs")
    async def get_alerts_prefs() -> dict[str, Any]:
        return load_alert_prefs()

    @app.put("/api/alerts/prefs")
    async def put_alerts_prefs(payload: dict[str, Any]) -> dict[str, Any]:
        return save_alert_prefs(payload)

    @app.post("/api/alerts/ntfy")
    async def push_alerts_ntfy(payload: dict[str, Any]) -> dict[str, Any]:
        title = str(payload.get("title") or "LocalGravity Frontier Alert")
        message = str(payload.get("message") or "New verified frontier find detected!")
        topic = payload.get("topic")
        tags = str(payload.get("tags") or "sparkles,microscope")
        return await asyncio.to_thread(send_ntfy_alert, title=title, message=message, topic=topic, tags=tags)

    @app.get("/api/workbench/state")
    async def get_workbench_state() -> JSONResponse:
        return JSONResponse(content=load_workbench_state(), headers={"Cache-Control": "no-cache"})

    @app.put("/api/workbench/state")
    async def put_workbench_state(payload: dict[str, Any]) -> dict[str, Any]:
        return save_workbench_state(payload)

    @app.get("/api/workbench/pc-clipboard")
    async def get_workbench_pc_clipboard() -> dict[str, Any]:
        return await asyncio.to_thread(read_pc_clipboard)

    @app.post("/api/workbench/pc-clipboard")
    async def post_workbench_pc_clipboard(payload: dict[str, Any]) -> dict[str, Any]:
        text = str(payload.get("text") or "")
        return await asyncio.to_thread(write_pc_clipboard, text)

    # ---- Conversations ----

    @app.get("/api/conversations")
    async def list_conversations() -> list[dict[str, Any]]:
        return store.list_conversations()

    @app.post("/api/conversations")
    async def create_conversation(req: CreateConversationReq) -> dict[str, Any]:
        ws = Path(req.workspace_path or str(APP_ROOT)).expanduser().resolve()
        if not ws.exists() or not ws.is_dir():
            raise HTTPException(status_code=400, detail=f"Workspace directory does not exist: {ws}")
        return store.create_conversation(str(ws), title=req.title)

    @app.get("/api/conversations/{conv_id}")
    async def get_conversation(conv_id: str) -> dict[str, Any]:
        conv = store.get_conversation(conv_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return {
            "conversation": conv,
            "messages": store.get_messages(conv_id),
            "artifacts": store.list_artifacts(conv_id),
        }

    @app.patch("/api/conversations/{conv_id}")
    async def patch_conversation(conv_id: str, req: UpdateConversationReq) -> dict[str, Any]:
        if req.workspace_path:
            ws = Path(req.workspace_path).expanduser().resolve()
            if not ws.exists() or not ws.is_dir():
                raise HTTPException(status_code=400, detail=f"Workspace directory does not exist: {ws}")
        updated = store.update_conversation(
            conv_id,
            title=req.title,
            workspace_path=req.workspace_path,
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return updated

    @app.delete("/api/conversations/{conv_id}")
    async def delete_conversation(conv_id: str) -> dict[str, Any]:
        runner.cancel(conv_id)
        ok = store.delete_conversation(conv_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return {"deleted": True}

    @app.post("/api/conversations/{conv_id}/chat")
    async def chat_stream(conv_id: str, req: ChatReq) -> StreamingResponse:
        conv = store.get_conversation(conv_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found")
        if not req.message.strip() and not req.images:
            raise HTTPException(status_code=400, detail="Provide a message or attach at least one image.")

        # Validate any referenced uploaded/screenshot image paths stay inside data/uploads or data/screenshots
        safe_images: list[dict[str, Any]] = []
        allowed_roots = [UPLOADS_DIR.resolve(), SCREENSHOTS_DIR.resolve()]
        for img in req.images[:4]:
            url = str(img.get("url") or "")
            fname = Path(str(img.get("filename") or url.rsplit("/", 1)[-1])).name
            candidate: Path | None = None
            if url.startswith("/api/uploads/"):
                candidate = (UPLOADS_DIR / fname).resolve()
            elif url.startswith("/api/screenshots/"):
                candidate = (SCREENSHOTS_DIR / fname).resolve()
            if candidate and candidate.exists() and candidate.parent in allowed_roots:
                safe_images.append(
                    {
                        "url": url,
                        "filename": fname,
                        "file_path": str(candidate),
                    }
                )

        user_text = req.message.strip() or "Please inspect the attached image(s)."

        async def event_gen():
            queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

            async def _produce() -> None:
                try:
                    async for event in runner.run_turn(
                        conv_id,
                        user_text,
                        plan_mode=req.plan_mode,
                        model_override=req.model,
                        images=safe_images or None,
                    ):
                        await queue.put(event)
                finally:
                    await queue.put(None)

            task = asyncio.create_task(_produce())
            try:
                while True:
                    try:
                        ev = await asyncio.wait_for(queue.get(), timeout=5.0)
                    except asyncio.TimeoutError:
                        # Keep Tailscale Serve & mobile browsers alive during model load/prefill
                        yield ": keepalive\n\n"
                        continue
                    if ev is None:
                        break
                    yield f"data: {json.dumps(ev)}\n\n"
            finally:
                if not task.done():
                    runner.cancel(conv_id)
                    task.cancel()

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/conversations/{conv_id}/stop")
    async def stop_conversation(conv_id: str) -> dict[str, Any]:
        runner.cancel(conv_id)
        return {"stopped": True}

    @app.post("/api/approvals/{approval_id}")
    async def resolve_approval(approval_id: str, req: ApprovalReq) -> dict[str, Any]:
        ok = approvals.resolve(
            approval_id,
            {
                "approved": req.approved,
                "reason": req.reason,
                "comment": req.comment,
                "always_allow": req.always_allow,
                "answers": req.answers,
            },
        )
        if not ok:
            raise HTTPException(status_code=404, detail="Approval request not found or already resolved")
        return {"resolved": True}

    @app.post("/api/conversations/{conv_id}/compact")
    async def compact_conversation(conv_id: str) -> dict[str, Any]:
        conv = store.get_conversation(conv_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found")
        msgs = store.get_messages(conv_id)
        if len(msgs) < 2:
            return {"compacted": False, "detail": "Conversation is already short."}

        transcript_lines = []
        for m in msgs[-40:]:
            snippet = (m.get("content") or "").strip().replace("\n", " ")[:400]
            if snippet:
                transcript_lines.append(f"{m['role'].upper()}: {snippet}")
        transcript = "\n".join(transcript_lines)

        settings = store.get_settings()
        summary = ""
        try:
            prompt = [
                {
                    "role": "system",
                    "content": "Summarize this engineering conversation concisely in bullet points: goals, key decisions, modified files, and next steps.",
                },
                {"role": "user", "content": transcript[:12000]},
            ]
            parts: list[str] = []
            async for ch in llm.stream_chat(settings, prompt, []):
                if ch.kind == "content" and ch.text:
                    parts.append(ch.text)
            summary = "".join(parts).strip()
        except Exception:
            pass

        if not summary:
            summary = "\n".join(f"- {ln[:220]}" for ln in transcript_lines[-10:])

        msg = store.compact_messages(conv_id, summary)
        return {"compacted": True, "message": msg, "previous_count": len(msgs)}

    # ---- Persistent Memories ----

    @app.get("/api/memories")
    async def list_memories(workspace: str | None = Query(None), q: str | None = Query(None)) -> list[dict[str, Any]]:
        return store.list_memories(workspace_path=workspace, query=q)

    @app.post("/api/memories")
    async def save_memory(req: MemoryReq) -> dict[str, Any]:
        return store.save_memory(req.key, req.content, scope=req.scope, workspace_path=req.workspace_path)

    @app.delete("/api/memories/{key_or_id}")
    async def delete_memory(key_or_id: str) -> dict[str, Any]:
        ok = store.delete_memory(key_or_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Memory not found")
        return {"deleted": True}

    # ---- Artifacts ----

    @app.get("/api/conversations/{conv_id}/artifacts")
    async def list_artifacts(conv_id: str) -> list[dict[str, Any]]:
        return store.list_artifacts(conv_id)

    @app.get("/api/artifacts/{artifact_id}")
    async def get_artifact(artifact_id: str) -> dict[str, Any]:
        art = store.get_artifact(artifact_id)
        if not art:
            raise HTTPException(status_code=404, detail="Artifact not found")
        return art

    @app.put("/api/artifacts/{artifact_id}")
    async def update_artifact(artifact_id: str, req: UpdateArtifactReq) -> dict[str, Any]:
        existing = store.get_artifact(artifact_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Artifact not found")
        return store.save_artifact(
            existing["conversation_id"],
            existing["filename"],
            req.content,
            title=req.title or existing["title"],
            summary=existing["summary"],
            artifact_type=existing["artifact_type"],
            request_feedback=existing["request_feedback"],
        )

    # ---- Direct PC Remote Control Portal API ----

    @app.get("/api/pc/status")
    async def pc_status() -> dict[str, Any]:
        return pc_control.get_system_status()

    @app.get("/api/pc/processes")
    async def pc_processes(limit: int = Query(20, ge=1, le=100), q: str | None = Query(None)) -> list[dict[str, Any]]:
        return pc_control.list_processes(limit=limit, filter_name=q)

    @app.post("/api/pc/kill")
    async def pc_kill(req: KillProcReq) -> dict[str, Any]:
        return pc_control.kill_process(pid=req.pid, name=req.name)

    @app.get("/api/pc/windows")
    async def pc_windows() -> list[dict[str, Any]]:
        return pc_control.list_windows()

    @app.post("/api/pc/focus")
    async def pc_focus(req: FocusWinReq) -> dict[str, Any]:
        return pc_control.focus_window(req.title)

    @app.post("/api/pc/screenshot")
    async def pc_screenshot() -> dict[str, Any]:
        return pc_control.capture_screen()

    @app.get("/api/pc/screen.jpg")
    async def pc_screen_jpeg(
        w: int = Query(1920, ge=0, le=3840),
        q: int = Query(82, ge=25, le=96),
    ) -> Response:
        frame = await asyncio.to_thread(pc_control.capture_screen_jpeg, max_width=w, quality=q)
        if not frame.get("ok"):
            raise HTTPException(status_code=503, detail=frame.get("error") or "Screen capture unavailable")
        return Response(
            content=frame["bytes"],
            media_type="image/jpeg",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "X-Screen-Width": str(frame["screen_width"]),
                "X-Screen-Height": str(frame["screen_height"]),
                "X-Cursor-X": str(frame["cursor_x"]),
                "X-Cursor-Y": str(frame["cursor_y"]),
                "X-Capture-Backend": str(frame.get("backend", "pil")),
            },
        )

    @app.get("/api/pc/stream.mjpg")
    async def pc_screen_mjpeg(
        request: Request,
        w: int = Query(1920, ge=0, le=3840),
        q: int = Query(76, ge=25, le=95),
        fps: int = Query(30, ge=5, le=60),
    ) -> StreamingResponse:
        """Continuous pipelined MJPEG video stream (eliminates per-frame RTT & JS Blob overhead)."""
        min_frame_time = 1.0 / max(5, min(fps, 60))

        async def _mjpeg_gen():
            while True:
                if await request.is_disconnected():
                    break
                t0 = time.monotonic()
                frame = await asyncio.to_thread(pc_control.capture_screen_jpeg, max_width=w, quality=q)
                if not frame.get("ok"):
                    await asyncio.sleep(0.25)
                    continue
                jpg = frame["bytes"]
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                )
                yield header + jpg + b"\r\n"
                elapsed = time.monotonic() - t0
                sleep_for = min_frame_time - elapsed
                if sleep_for > 0.002:
                    await asyncio.sleep(sleep_for)

        return StreamingResponse(
            _mjpeg_gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/pc/cursor")
    async def pc_cursor() -> dict[str, Any]:
        sw, sh = pc_control.get_screen_size()
        cx, cy = pc_control.get_cursor_pos()
        return {"screen_width": sw, "screen_height": sh, "x": cx, "y": cy}

    @app.get("/api/screenshots/{filename}")
    async def get_screenshot(filename: str) -> FileResponse:
        safe = Path(filename).name
        target = (SCREENSHOTS_DIR / safe).resolve()
        if not target.exists() or target.parent != SCREENSHOTS_DIR.resolve():
            raise HTTPException(status_code=404, detail="Screenshot not found")
        return FileResponse(target, media_type="image/png")

    @app.post("/api/uploads/image")
    async def upload_image(req: ImageUploadReq) -> dict[str, Any]:
        """Accept a base64 data URL from phone camera/gallery or clipboard paste (no python-multipart needed)."""
        ensure_data_dirs()
        raw_url = req.data_url.strip()
        if "," in raw_url:
            _, b64_part = raw_url.split(",", 1)
        else:
            b64_part = raw_url
        try:
            raw_bytes = base64.b64decode(b64_part)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc
        if len(raw_bytes) > 15 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Image too large (max 15 MB).")

        # Normalize & compress with Pillow so phone photos upload cleanly and keep VRAM fast
        out_name = f"img_{int(time.time())}_{uuid.uuid4().hex[:6]}.jpg"
        out_path = UPLOADS_DIR / out_name
        try:
            from PIL import Image, ImageOps

            with Image.open(io.BytesIO(raw_bytes)) as img:
                img = ImageOps.exif_transpose(img)
                if img.mode != "RGB":
                    img = img.convert("RGB")
                if max(img.size) > 1600:
                    scale = 1600 / max(img.size)
                    img = img.resize((max(1, int(img.size[0] * scale)), max(1, int(img.size[1] * scale))))
                img.save(out_path, format="JPEG", quality=85, optimize=True)
                width, height = img.size
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

        return {
            "ok": True,
            "filename": out_name,
            "url": f"/api/uploads/{out_name}",
            "width": width,
            "height": height,
        }

    @app.get("/api/uploads/{filename}")
    async def get_upload(filename: str) -> FileResponse:
        safe = Path(filename).name
        target = (UPLOADS_DIR / safe).resolve()
        if not target.exists() or target.parent != UPLOADS_DIR.resolve():
            raise HTTPException(status_code=404, detail="Uploaded image not found")
        return FileResponse(target, media_type="image/jpeg")

    @app.post("/api/pc/action")
    async def pc_desktop_action(req: DesktopActionReq) -> dict[str, Any]:
        return pc_control.desktop_action(
            req.action,
            x=req.x,
            y=req.y,
            dx=req.dx,
            dy=req.dy,
            text=req.text,
            key=req.key,
            target=req.target,
        )

    @app.post("/api/pc/open-url")
    async def pc_open_url(req: OpenUrlReq) -> dict[str, Any]:
        url = req.url.strip()
        if not url.startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail="Only http:// and https:// URLs are allowed.")
        res = pc_control.desktop_action("open_url", target=url)
        if not res.get("ok"):
            raise HTTPException(status_code=500, detail=res.get("output") or "Failed to open URL on PC.")
        return {"ok": True, "url": url, "output": res.get("output", "")}

    @app.post("/api/pc/command")
    async def pc_direct_command(req: DirectCommandReq) -> dict[str, Any]:
        cwd = str(Path(req.cwd).expanduser().resolve()) if req.cwd else str(APP_ROOT)
        timeout = max(5, min(req.timeout_seconds, 180))
        if os.name == "nt":
            cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command", req.command]
        else:
            cmd = ["bash", "-lc", req.command]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            text = (out or b"").decode("utf-8", errors="replace")[:24_000]
            return {"ok": proc.returncode == 0, "exit_code": proc.returncode, "output": text}
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return {"ok": False, "exit_code": -1, "output": f"Timed out after {timeout}s."}

    @app.post("/api/pc/power")
    async def pc_power(req: PowerReq) -> dict[str, Any]:
        if not req.confirm:
            raise HTTPException(status_code=400, detail="Power actions require confirm=true.")
        return pc_control.power_action(req.action)

    # ---- Backbone / HTML5 Gamepad Passthrough ----

    @app.get("/api/pc/gamepad/status")
    async def pc_gamepad_status() -> dict[str, Any]:
        return gamepad_bridge.status()

    @app.post("/api/pc/gamepad")
    async def pc_gamepad_update(req: GamepadStateReq) -> dict[str, Any]:
        return gamepad_bridge.update(req.model_dump())

    @app.post("/api/pc/gamepad/mode")
    async def pc_gamepad_mode(req: GamepadModeReq) -> dict[str, Any]:
        return gamepad_bridge.set_mode(req.mode)

    @app.post("/api/pc/gamepad/disconnect")
    async def pc_gamepad_disconnect() -> dict[str, Any]:
        return gamepad_bridge.disconnect()

    # ---- Background Tasks, Automations, Subagents & MCP ----

    @app.get("/api/tasks")
    async def list_tasks() -> list[dict[str, Any]]:
        return task_mgr.list_tasks()

    @app.post("/api/tasks/start")
    async def start_bg_task(req: StartTaskReq) -> dict[str, Any]:
        cwd = str(Path(req.cwd).expanduser().resolve()) if req.cwd else str(APP_ROOT)
        return await task_mgr.start_task(req.command, cwd, title=req.title)

    @app.get("/api/tasks/{task_id}")
    async def get_bg_task(task_id: str) -> dict[str, Any]:
        t = task_mgr.get_task(task_id, tail_lines=200)
        if not t:
            raise HTTPException(status_code=404, detail="Task not found")
        return t

    @app.post("/api/tasks/{task_id}/input")
    async def send_bg_task_input(task_id: str, req: TaskInputReq) -> dict[str, Any]:
        return await task_mgr.send_input(task_id, req.input)

    @app.post("/api/tasks/{task_id}/kill")
    async def kill_bg_task(task_id: str) -> dict[str, Any]:
        return await task_mgr.kill_task(task_id)

    @app.get("/api/automations")
    async def list_automations() -> list[dict[str, Any]]:
        return auto_mgr.list_all()

    @app.post("/api/automations")
    async def create_automation(req: CreateAutomationReq) -> dict[str, Any]:
        ws = str(Path(req.workspace_path or str(APP_ROOT)).expanduser().resolve())
        return auto_mgr.create(
            name=req.name,
            prompt=req.prompt,
            workspace_path=ws,
            interval_minutes=req.interval_minutes,
            one_shot=req.one_shot,
        )

    @app.patch("/api/automations/{aid}")
    async def toggle_automation(aid: str, req: ToggleAutomationReq) -> dict[str, Any]:
        item = auto_mgr.set_enabled(aid, req.enabled)
        if not item:
            raise HTTPException(status_code=404, detail="Automation not found")
        return item

    @app.post("/api/automations/{aid}/run")
    async def run_automation_now(aid: str) -> dict[str, Any]:
        return await auto_mgr.run_now(aid)

    @app.delete("/api/automations/{aid}")
    async def delete_automation(aid: str) -> dict[str, Any]:
        ok = auto_mgr.delete(aid)
        if not ok:
            raise HTTPException(status_code=404, detail="Automation not found")
        return {"deleted": True}

    @app.get("/api/subagents")
    async def list_subagents(conversation_id: str | None = Query(None)) -> list[dict[str, Any]]:
        return sub_mgr.list_runs(parent_conversation_id=conversation_id)

    @app.get("/api/mcp/servers")
    async def list_mcp_servers() -> list[dict[str, Any]]:
        return mcp_mgr.list_servers()

    @app.post("/api/mcp/servers")
    async def upsert_mcp_server(req: UpsertMCPReq) -> dict[str, Any]:
        return await mcp_mgr.upsert_server(
            req.name,
            req.command,
            args=req.args,
            env=req.env,
            enabled=req.enabled,
        )

    @app.post("/api/mcp/servers/{name}/connect")
    async def connect_mcp_server(name: str) -> dict[str, Any]:
        return await mcp_mgr.connect_server(name)

    @app.delete("/api/mcp/servers/{name}")
    async def delete_mcp_server(name: str) -> dict[str, Any]:
        ok = await mcp_mgr.delete_server(name)
        if not ok:
            raise HTTPException(status_code=404, detail="MCP server not found")
        return {"deleted": True}

    # ---- Host Folder Browser (for Workspace Picker Modal) ----

    @app.get("/api/fs/browse")
    async def fs_browse(path: str | None = Query(None)) -> dict[str, Any]:
        import psutil

        home = Path.home().resolve()
        target = Path(path).expanduser().resolve() if path else APP_ROOT.resolve()
        if not target.exists() or not target.is_dir():
            target = home

        # Detect Windows drives / mount roots
        drives: list[str] = []
        for part in psutil.disk_partitions(all=False):
            mp = part.mountpoint
            if mp and mp not in drives:
                drives.append(mp)
        if not drives:
            drives = [str(Path(target.anchor or "/"))]

        shortcuts: list[dict[str, str]] = []
        for label, p in [
            ("Home", home),
            ("Desktop", home / "Desktop"),
            ("Documents", home / "Documents"),
            ("Downloads", home / "Downloads"),
            ("LocalGravity", APP_ROOT),
        ]:
            if p.exists() and p.is_dir():
                shortcuts.append({"label": label, "path": str(p.resolve())})

        folders: list[dict[str, Any]] = []
        files_count = 0
        try:
            for child in sorted(target.iterdir(), key=lambda x: x.name.lower()):
                try:
                    if child.is_dir():
                        if child.name in {"$Recycle.Bin", "System Volume Information"}:
                            continue
                        folders.append({"name": child.name, "path": str(child.resolve())})
                    else:
                        files_count += 1
                except OSError:
                    continue
        except OSError as exc:
            raise HTTPException(status_code=403, detail=f"Cannot read directory: {exc}") from exc

        parent = str(target.parent) if target.parent != target else None
        return {
            "path": str(target),
            "parent": parent,
            "drives": drives,
            "shortcuts": shortcuts,
            "folders": folders[:400],
            "files_count": files_count,
        }

    @app.post("/api/fs/mkdir")
    async def fs_mkdir(req: MkdirReq) -> dict[str, Any]:
        parent = Path(req.parent).expanduser().resolve()
        if not parent.exists() or not parent.is_dir():
            raise HTTPException(status_code=400, detail=f"Parent directory not found: {parent}")
        raw_name = req.name.strip()
        if not raw_name or raw_name in {".", ".."} or any(c in raw_name for c in '<>:"/\\|?*'):
            raise HTTPException(status_code=400, detail="Invalid folder name.")
        new_dir = (parent / raw_name).resolve()
        if new_dir.parent != parent:
            raise HTTPException(status_code=400, detail="Invalid folder name.")
        try:
            new_dir.mkdir(parents=False, exist_ok=True)
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"Could not create folder: {exc}") from exc
        return {"created": True, "name": new_dir.name, "path": str(new_dir)}

    # ---- Workspace Files & Git ----

    @app.get("/api/workspace/tree")
    async def workspace_tree(
        workspace: str = Query(...),
        path: str = Query("."),
        max_depth: int = Query(3, ge=1, le=5),
    ) -> dict[str, Any]:
        ws = Path(workspace).expanduser().resolve()
        if not ws.exists() or not ws.is_dir():
            raise HTTPException(status_code=400, detail="Workspace directory not found")
        full = bool(store.get_settings().get("full_control_mode", True))
        try:
            tree = build_file_tree(ws, path, max_depth=max_depth, full_control=full)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return {"workspace": str(ws), "tree": tree}

    @app.get("/api/workspace/file")
    async def workspace_read_file(workspace: str = Query(...), path: str = Query(...)) -> dict[str, Any]:
        full = bool(store.get_settings().get("full_control_mode", True))
        try:
            target = resolve_workspace_path(workspace, path, full_control=full)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        raw = target.read_bytes()
        if b"\x00" in raw[:4096]:
            raise HTTPException(status_code=400, detail="Binary file preview not supported")
        text = raw.decode("utf-8", errors="replace")
        try:
            rel = target.relative_to(Path(workspace).resolve()).as_posix()
        except ValueError:
            rel = str(target)
        return {"path": rel, "content": text, "lines": len(text.splitlines())}

    @app.put("/api/workspace/file")
    async def workspace_save_file(req: SaveFileReq) -> dict[str, Any]:
        full = bool(store.get_settings().get("full_control_mode", True))
        try:
            target = resolve_workspace_path(req.workspace, req.path, full_control=full)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(req.content, encoding="utf-8")
        return {"saved": True, "path": str(target)}

    @app.get("/api/workspace/git")
    async def workspace_git(workspace: str = Query(...)) -> dict[str, Any]:
        ws = Path(workspace).expanduser().resolve()
        if not (ws / ".git").exists():
            return {"is_repo": False, "status": "", "diff_stat": ""}
        try:
            status = subprocess.run(
                ["git", "status", "--short"],
                cwd=str(ws),
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout
            diff_stat = subprocess.run(
                ["git", "diff", "--stat"],
                cwd=str(ws),
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout
            return {"is_repo": True, "status": status.strip(), "diff_stat": diff_stat.strip()}
        except Exception:
            return {"is_repo": True, "status": "", "diff_stat": ""}

    # ---- ScienceBot Live UI Reverse Proxy (Accessible inside LocalGravity on Phone/Tailscale) ----

    _SCIENCE_PROXY_SHIM = (
        "<script>"
        "(function(){"
        "var P='/science-proxy';"
        "function rw(u){if(typeof u==='string'&&u.startsWith('/')&&!u.startsWith('//')&&!u.startsWith(P+'/')){return P+u;}return u;}"
        "var of=window.fetch;"
        "if(of){window.fetch=function(i,init){if(typeof i==='string'){i=rw(i);}else if(i&&typeof i.url==='string'){try{var nu=rw(new URL(i.url,location.href).pathname+new URL(i.url,location.href).search);if(nu!==new URL(i.url,location.href).pathname+new URL(i.url,location.href).search){i=new Request(nu,i);}}catch(e){}}return of.call(this,i,init);};}"
        "var OES=window.EventSource;"
        "if(OES){window.EventSource=function(u,cfg){return new OES(rw(u),cfg);};window.EventSource.prototype=OES.prototype;}"
        "})();"
        "</script>"
    )

    @app.get("/sciencebot")
    async def sciencebot_redirect() -> RedirectResponse:
        return RedirectResponse(url="/science-proxy/science", status_code=307)

    @app.get("/classroom")
    async def classroom_redirect() -> RedirectResponse:
        return RedirectResponse(url="/science-proxy/classroom", status_code=307)

    @app.get("/textbook")
    async def textbook_redirect() -> RedirectResponse:
        return RedirectResponse(url="/science-proxy/textbook", status_code=307)

    @app.get("/blackholes")
    @app.get("/bh-lab")
    async def bh_lab_redirect() -> RedirectResponse:
        return RedirectResponse(url="/science-proxy/bh-lab", status_code=307)

    _MATHBOT_PROXY_SHIM = (
        "<script>"
        "(function(){"
        "var P='/mathbot-proxy';"
        "function rw(u){if(typeof u==='string'&&u.startsWith('/')&&!u.startsWith('//')&&!u.startsWith(P+'/')){return P+u;}return u;}"
        "var of=window.fetch;"
        "if(of){window.fetch=function(i,init){if(typeof i==='string'){i=rw(i);}else if(i&&typeof i.url==='string'){try{var nu=rw(new URL(i.url,location.href).pathname+new URL(i.url,location.href).search);if(nu!==new URL(i.url,location.href).pathname+new URL(i.url,location.href).search){i=new Request(nu,i);}}catch(e){}}return of.call(this,i,init);};}"
        "var OES=window.EventSource;"
        "if(OES){window.EventSource=function(u,cfg){return new OES(rw(u),cfg);};window.EventSource.prototype=OES.prototype;}"
        "})();"
        "</script>"
    )

    @app.get("/mathbot")
    async def mathbot_redirect() -> RedirectResponse:
        return RedirectResponse(url="/mathbot-proxy/", status_code=307)

    @app.api_route("/mathbot-proxy", methods=["GET"])
    @app.api_route("/mathbot-proxy/{subpath:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def mathbot_proxy(request: Request, subpath: str = "") -> Response:
        upstream_base = os.getenv("MATHBOT_UPSTREAM_URL", "http://127.0.0.1:8765").rstrip("/")
        clean_sub = (subpath or "").lstrip("/")
        target_url = f"{upstream_base}/{clean_sub}" if clean_sub else f"{upstream_base}/"
        if request.url.query:
            target_url = f"{target_url}?{request.url.query}"

        fwd_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in {"host", "content-length", "connection", "accept-encoding", "cookie"}
        }
        body_bytes = await request.body()
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=4.0)) as client:
                up = await client.request(
                    request.method,
                    target_url,
                    headers=fwd_headers,
                    content=body_bytes if body_bytes else None,
                    follow_redirects=True,
                )
        except Exception as exc:
            if not clean_sub.startswith("api/"):
                return HTMLResponse(
                    status_code=503,
                    content=(
                        "<!doctype html><html><body style='background:#0b0e14;color:#e2e8f0;font-family:system-ui,sans-serif;"
                        "display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0;padding:24px;text-align:center;'>"
                        "<div style='max-width:420px;background:#131824;border:1px solid #263148;border-radius:14px;padding:22px;'>"
                        "<h2 style='margin:0 0 8px;color:#38bdf8;'>📐 MathBot Arena Offline</h2>"
                        "<p style='color:#94a3b8;font-size:14px;line-height:1.5;'>Could not reach MathWhiz / MathBot on <code>127.0.0.1:8765</code> "
                        "(it may be paused or restarting).</p>"
                        "<button onclick='location.reload()' style='margin-top:10px;background:#2563eb;color:#fff;border:none;"
                        "border-radius:8px;padding:9px 18px;font-weight:600;cursor:pointer;'>Retry</button></div></body></html>"
                    ),
                )
            return JSONResponse(status_code=503, content={"detail": f"MathBot upstream unreachable: {exc}"})

        ctype = up.headers.get("content-type", "application/octet-stream")
        resp_headers = {
            k: v
            for k, v in up.headers.items()
            if k.lower() not in {"content-length", "transfer-encoding", "content-encoding", "connection", "x-frame-options"}
        }
        resp_headers["Cache-Control"] = "no-cache"

        if "text/html" in ctype.lower():
            html = up.text
            html = html.replace('href="/api/', 'href="/mathbot-proxy/api/').replace("href='/api/", "href='/mathbot-proxy/api/")
            html = html.replace('src="/static/', 'src="/mathbot-proxy/static/').replace("src='/static/", "src='/mathbot-proxy/static/")
            if "<head>" in html:
                html = html.replace("<head>", "<head>" + _MATHBOT_PROXY_SHIM, 1)
            elif "<HEAD>" in html:
                html = html.replace("<HEAD>", "<HEAD>" + _MATHBOT_PROXY_SHIM, 1)
            else:
                html = _MATHBOT_PROXY_SHIM + html
            return HTMLResponse(content=html, status_code=up.status_code, headers=resp_headers)

        return Response(content=up.content, status_code=up.status_code, media_type=ctype.split(";")[0], headers=resp_headers)

    @app.get("/api/blackholes/news")
    async def blackholes_news() -> JSONResponse:
        upstream_base = os.getenv("SCIENCEBOT_UPSTREAM_URL", "http://127.0.0.1:8000").rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=2.5)) as client:
                up = await client.get(f"{upstream_base}/api/bh-lab/news")
                if up.status_code == 200:
                    return JSONResponse(content=up.json())
        except Exception:
            pass

        def _fallback() -> dict:
            hive_dir = r"C:\dt\hive_mind"
            if hive_dir not in sys.path:
                sys.path.insert(0, hive_dir)
            import horizon_scientist as hs
            return hs.generate_layman_news_articles()

        try:
            data = await asyncio.to_thread(_fallback)
            return JSONResponse(content=data)
        except Exception as exc:
            return JSONResponse(status_code=503, content={"ok": False, "detail": f"Black Hole newsroom unavailable: {exc}"})

    @app.post("/api/blackholes/run-cycle")
    async def blackholes_run_cycle() -> JSONResponse:
        upstream_base = os.getenv("SCIENCEBOT_UPSTREAM_URL", "http://127.0.0.1:8000").rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(35.0, connect=3.0)) as client:
                step_r = await client.post(f"{upstream_base}/api/bh-lab/horizon/step", json={"auto_report": True})
                news_r = await client.get(f"{upstream_base}/api/bh-lab/news")
                if step_r.status_code == 200 and news_r.status_code == 200:
                    return JSONResponse(content={"ok": True, "cycle": step_r.json().get("cycle"), "news": news_r.json()})
        except Exception:
            pass

        def _fallback_step() -> dict:
            hive_dir = r"C:\dt\hive_mind"
            if hive_dir not in sys.path:
                sys.path.insert(0, hive_dir)
            import horizon_scientist as hs
            cyc = hs.run_neural_discovery_cycle()
            hs.report_discoveries_to_lawrence()
            return {"ok": True, "cycle": cyc, "news": hs.generate_layman_news_articles()}

        try:
            data = await asyncio.to_thread(_fallback_step)
            return JSONResponse(content=data)
        except Exception as exc:
            return JSONResponse(status_code=503, content={"ok": False, "detail": f"Experiment cycle failed: {exc}"})

    @app.api_route("/science-proxy", methods=["GET"])
    @app.api_route("/science-proxy/{subpath:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def sciencebot_proxy(request: Request, subpath: str = "science") -> Response:
        upstream_base = os.getenv("SCIENCEBOT_UPSTREAM_URL", "http://127.0.0.1:8000").rstrip("/")
        clean_sub = (subpath or "science").lstrip("/")
        target_url = f"{upstream_base}/{clean_sub}"
        if request.url.query:
            target_url = f"{target_url}?{request.url.query}"

        fwd_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in {"host", "content-length", "connection", "accept-encoding", "cookie"}
        }
        is_sse = "stream" in clean_sub.lower() or "text/event-stream" in (request.headers.get("accept") or "").lower()

        if is_sse and request.method.upper() in {"GET", "POST"}:
            body_bytes = await request.body() if request.method.upper() == "POST" else None

            async def _sse_gen():
                try:
                    async with httpx.AsyncClient(timeout=None) as client:
                        async with client.stream(
                            request.method,
                            target_url,
                            headers=fwd_headers,
                            content=body_bytes,
                        ) as up:
                            async for chunk in up.aiter_bytes():
                                if chunk:
                                    yield chunk
                except Exception:
                    return

            return StreamingResponse(
                _sse_gen(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        body_bytes = await request.body()
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=4.0)) as client:
                up = await client.request(
                    request.method,
                    target_url,
                    headers=fwd_headers,
                    content=body_bytes if body_bytes else None,
                    follow_redirects=True,
                )
        except Exception as exc:
            if not clean_sub.startswith("api/"):
                return HTMLResponse(
                    status_code=503,
                    content=(
                        "<!doctype html><html><body style='background:#0b0e14;color:#e2e8f0;font-family:system-ui,sans-serif;"
                        "display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0;padding:24px;text-align:center;'>"
                        "<div style='max-width:420px;background:#131824;border:1px solid #263148;border-radius:14px;padding:22px;'>"
                        "<h2 style='margin:0 0 8px;color:#38bdf8;'>🧬 ScienceBot UI Offline</h2>"
                        "<p style='color:#94a3b8;font-size:14px;line-height:1.5;'>Could not reach ScienceBot on <code>127.0.0.1:8000</code> "
                        "(it may be paused for gaming or restarting).</p>"
                        "<button onclick='location.reload()' style='margin-top:10px;background:#2563eb;color:#fff;border:none;"
                        "border-radius:8px;padding:9px 18px;font-weight:600;cursor:pointer;'>Retry</button></div></body></html>"
                    ),
                )
            return JSONResponse(status_code=503, content={"detail": f"ScienceBot upstream unreachable: {exc}"})

        ctype = up.headers.get("content-type", "application/octet-stream")
        resp_headers = {
            k: v
            for k, v in up.headers.items()
            if k.lower() not in {"content-length", "transfer-encoding", "content-encoding", "connection", "x-frame-options"}
        }
        resp_headers["Cache-Control"] = "no-cache"

        if "text/html" in ctype.lower():
            html = up.text
            # Keep internal ScienceBot / Classroom / Textbook / Black Hole Lab navigation links inside the LocalGravity proxy
            for route in ("/science", "/classroom", "/textbook", "/chat", "/bh-lab"):
                html = html.replace(f'href="{route}"', f'href="/science-proxy{route}"')
                html = html.replace(f"href='{route}'", f"href='/science-proxy{route}'")
            html = html.replace('src="/dashboard/', 'src="/science-proxy/dashboard/').replace("src='/dashboard/", "src='/science-proxy/dashboard/")
            if "<head>" in html:
                html = html.replace("<head>", "<head>" + _SCIENCE_PROXY_SHIM, 1)
            elif "<HEAD>" in html:
                html = html.replace("<HEAD>", "<HEAD>" + _SCIENCE_PROXY_SHIM, 1)
            else:
                html = _SCIENCE_PROXY_SHIM + html
            return HTMLResponse(content=html, status_code=up.status_code, headers=resp_headers)

        return Response(content=up.content, status_code=up.status_code, media_type=ctype.split(";")[0], headers=resp_headers)

    return app


app = create_app()
