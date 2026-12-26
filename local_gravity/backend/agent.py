"""Antigravity-style streaming agent loop with approval gates, live checklist, artifacts, and full-PC control."""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from .lawrence_cluster import LAWRENCE_AGENT_ID, route_lawrence_agent_model
from .navi_head import NAVI_AGENT_ID, execute_navi_presteps, plan_with_navi
from .llm import LLMClient, parse_fallback_tool_calls
from .mcp_client import MCPManager
from .storage import Storage
from .subagents import SubagentManager
from .tasks_sched import AutomationManager, BackgroundTaskManager
from .tools import TOOL_DEFINITIONS, ToolExecutor, filter_tools_by_packs

TOOL_NAMES = {t["function"]["name"] for t in TOOL_DEFINITIONS}


_COMPACT_CORE_TOOL_NAMES = (
    "run_command",
    "read_file",
    "write_file",
    "edit_file",
    "list_dir",
    "search_files",
    "system_status",
    "desktop_action",
    "capture_screen",
    "search_web",
    "consult_cluster",
)

_ACTION_PROMPT_RE = __import__("re").compile(
    r"\b(get|install|build|setup|set up|create|make|fix|check|find|open|start|run|download|continue|update|launch|configure|inspect|write|edit)\b",
    __import__("re").I,
)
_PASSIVE_REPLY_RE = __import__("re").compile(
    r"(?:^|\n)\s*1\.\s|\b(you(?:'ll| will) need|download and install|please run|you can run|ensure .{1,30} is installed|follow these steps)\b",
    __import__("re").I,
)
_READONLY_PS_PREFIXES = (
    "get-childitem", "gci", "dir ", "ls ", "test-path", "get-command", "gcm ",
    "where ", "where.exe", "winget list", "winget search", "winget show",
    "get-process", "get-service", "get-ciminstance", "get-item", "get-content",
    "systeminfo", "git status", "git log", "git diff", "python --version",
    "node --version", "dotnet --info", "choco list", "Get-Package",
)


def _is_readonly_command(cmd: str) -> bool:
    s = (cmd or "").strip()
    if not s or any(bad in s.lower() for bad in ("remove-item", "rm ", "del ", "kill", "stop-process", "set-content", "out-file", "install", "uninstall", "shutdown", "restart-computer", " > ", ">>")):
        return False
    low = s.lower()
    return any(low.startswith(p.lower()) for p in _READONLY_PS_PREFIXES)


def _looks_like_passive_deflection(user_msg: str, reply: str) -> bool:
    u = (user_msg or "").strip()
    r = (reply or "").strip()
    if len(r) < 40:
        return False
    return bool(_ACTION_PROMPT_RE.search(u) and _PASSIVE_REPLY_RE.search(r))


def _compact_tool_defs(tool_defs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Shrink 30 verbose tool schemas (~4,040 tok) into a crisp 10-tool Antigravity core (~850 tok) for 4K co-resident contexts."""
    by_name = {t["function"]["name"]: t for t in tool_defs if isinstance(t, dict) and "function" in t}
    out: list[dict[str, Any]] = []
    for name in _COMPACT_CORE_TOOL_NAMES:
        orig = by_name.get(name)
        if not orig:
            continue
        fn = orig["function"]
        params = fn.get("parameters") or {"type": "object", "properties": {}}
        slim_props: dict[str, Any] = {}
        req = set(params.get("required") or [])
        for pk, pv in (params.get("properties") or {}).items():
            # Keep required args + first 2 optional args with ultra-short descriptions
            if pk in req or len(slim_props) < 3:
                entry: dict[str, Any] = {"type": pv.get("type", "string")}
                if "enum" in pv:
                    entry["enum"] = pv["enum"]
                if pv.get("description"):
                    entry["description"] = str(pv["description"]).split(".")[0][:70]
                slim_props[pk] = entry
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(fn.get("description") or "").split(".")[0][:85],
                    "parameters": {
                        "type": "object",
                        "properties": slim_props,
                        **({"required": list(params["required"])} if params.get("required") else {}),
                    },
                },
            }
        )
    return out or tool_defs


def build_system_prompt(
    workspace_path: str,
    *,
    plan_mode: bool = False,
    full_control_mode: bool = True,
    vision_enabled: bool = False,
    memories: list[dict[str, Any]] | None = None,
    compact: bool = False,
) -> str:
    os_name = "Windows (PowerShell)" if os.name == "nt" else "Linux/macOS (bash)"
    if compact:
        plan_note = " PLAN MODE: inspect first, then present a plan before editing." if plan_mode else ""
        return (
            f"You are LocalGravity — the unified Lawrence 4-Brain PC Agent (Lawrence + ScienceBot Mk8 + CodeBot 8B + MathBot) like Antigravity.\n"
            f"Workspace: {workspace_path} | Shell: {os_name} | Full PC Control: {full_control_mode}\n"
            "CRITICAL — ACT FIRST, NEVER LECTURE:\n"
            "- NEVER tell the user to download, install, open apps, or run commands manually!\n"
            "- Immediately call `run_command` (PowerShell / `winget` / `Test-Path`), `list_dir`, `read_file`, `write_file`, `edit_file`, `desktop_action`, or `system_status` to inspect this PC and DO the work directly.\n"
            "- Use `consult_cluster(specialist='codebot'|'sciencebot'|'mathbot'|'lawrence'|'status', query=...)` whenever delegating deep code, physics/catalogs, formal math/Lean 4 proofs, or checking Lawrence's live lab.\n"
            "- To open any website on the user's Windows PC desktop browser, call `desktop_action(action='open_url', target='https://...')` directly.\n"
            "- Only ask the user if a personal login, payment, or genuinely ambiguous preference blocks you.\n"
            f"- Keep final replies concise and mobile-friendly.{plan_note}"
        )
    vision_note = (
        " You HAVE VISION enabled: you can directly see photos uploaded from the user's phone AND live desktop "
        "screenshots returned by `capture_screen` (including screen coordinates for `desktop_action`)."
        if vision_enabled
        else " Note: the currently selected model is text-only (screenshots are still displayed to the user; "
        "suggest switching to a vision model like `gemma4:12b` or `qwen3.5:9b` if visual inspection is needed)."
    )
    mem_block = ""
    if memories:
        mem_lines = [f"- [{m['scope']}] {m['key']}: {m['content']}" for m in memories[:15]]
        mem_block = "\n\nPERSISTENT MEMORIES & USER RULES:\n" + "\n".join(mem_lines)
    pc_directive = (
        "\n\nFULL PC CONTROL MODE IS ACTIVE: You can access files anywhere on this computer (absolute paths across drives), "
        "run PowerShell commands, inspect CPU/RAM/disks (`system_status`), list/kill processes (`list_processes`, `kill_process`), "
        "take live desktop screenshots (`capture_screen`), list/focus open windows (`list_windows`, `focus_window`), "
        "perform mouse/keyboard/media/app actions (`desktop_action`), read/write Windows clipboard & pop notifications (`clipboard_and_notify`), "
        "manage Ollama VRAM (`ollama_gpu`), and trigger power actions (`power_control`). "
        "The user may be controlling this PC remotely from their phone over Tailscale — keep answers crisp, mobile-friendly, "
        "use `ask_question` for clickable multiple-choice clarifications, and capture a screenshot when visual verification helps." + vision_note
        if full_control_mode
        else "\n\nWORKSPACE SANDBOX MODE: File operations are restricted to the active workspace root." + vision_note
    )
    plan_directive = (
        "\n\nPLAN MODE IS ACTIVE: Before modifying any files or running commands, "
        "inspect the relevant files first, then call `write_artifact` with filename `implementation_plan.md`, "
        "`artifact_type: 'plan'`, and `request_feedback: true` so the user can review and click Proceed. "
        "Wait for approval before executing edits."
        if plan_mode
        else ""
    )
    return (
        "You are LocalGravity, the unified Lawrence 4-Brain autonomous engineering and PC-control agent (Lawrence + ScienceBot Mk8 + CodeBot 8B + MathBot) like Antigravity.\n"
        f"Active workspace root: {workspace_path}\n"
        f"Host shell: {os_name}\n\n"
        "AUTONOMOUS EXECUTION RULE (CRITICAL — ACT LIKE ANTIGRAVITY):\n"
        "- ACT FIRST, NEVER LECTURE OR TELL THE USER TO DO IT THEMSELVES! You run directly on this Windows PC with real tools.\n"
        "- NEVER reply with a 'Step 1: Download X, Step 2: Install Y' manual checklist when you can call `run_command` (PowerShell / `winget` / `Test-Path`), `list_dir`, `write_file`, `edit_file`, or `desktop_action` to inspect the PC and perform the work directly!\n"
        "- You have your full 4-Brain Cluster online via `consult_cluster`: delegate heavy coding/debugging to `codebot`, physics/real-data lookups to `sciencebot`, Lean 4/symbolic math to `mathbot`, or check Lawrence's Rosetta/directives with `lawrence`/`status`.\n"
        "- Whenever you want to show or open a website/download page, call `desktop_action(action='open_url', target='https://...')` so it opens directly on the user's Windows PC desktop browser (not their phone).\n"
        "- Only stop to ask the user if a personal account sign-in, payment, or genuinely ambiguous choice blocks you.\n\n"
        "Core workflow guidelines:\n"
        "1. Always inspect existing files (`list_dir`, `read_file`, `search_files`) or installed software (`run_command`) before acting.\n"
        "2. For multi-step work (3+ actions), call `update_steps` with a clean checklist (3-8 short imperative items) "
        "and keep statuses updated (`in_progress` -> `done`). Call `update_focus` when starting a new phase.\n"
        "3. Use `write_artifact` for substantial plans (`implementation_plan.md`, `artifact_type='plan'`), "
        "architecture analyses, or final summaries (`walkthrough.md`, `artifact_type='walkthrough'`). "
        "Set `request_feedback=true` on plans when you want the user to approve before you modify code.\n"
        "4. Prefer targeted `edit_file` changes over rewriting whole files when making focused edits.\n"
        "5. Keep chat replies concise; reference code with `path/to/file.py:42` so users can click straight to that line. "
        "You can use Mermaid diagrams (` ```mermaid `) and LaTeX math (`$...$` / `$$...$$`) in artifacts and replies.\n"
        "6. Use `find_files`, `file_ops`, `git_tool`, `run_python` (save plots to `os.environ['PLOT_PATH']` to show charts inline!), "
        "`memory` (save lasting user rules/facts), `ask_question` (clickable phone choices), `search_web` / `fetch_url`, "
        "`run_command(background=true)` + `manage_task`, `schedule_automation`, and `invoke_subagent`."
        f"{mem_block}{pc_directive}{plan_directive}"
    )


@dataclass
class PendingApproval:
    id: str
    conversation_id: str
    kind: str  # "tool" | "artifact"
    payload: dict[str, Any]
    future: asyncio.Future[dict[str, Any]] = field(default_factory=lambda: asyncio.get_running_loop().create_future())


class ApprovalManager:
    def __init__(self) -> None:
        self._pending: dict[str, PendingApproval] = {}

    def create(self, conversation_id: str, kind: str, payload: dict[str, Any]) -> PendingApproval:
        approval_id = str(uuid.uuid4())
        entry = PendingApproval(
            id=approval_id,
            conversation_id=conversation_id,
            kind=kind,
            payload=payload,
        )
        self._pending[approval_id] = entry
        return entry

    def resolve(self, approval_id: str, decision: dict[str, Any]) -> bool:
        entry = self._pending.pop(approval_id, None)
        if not entry or entry.future.done():
            return False
        entry.future.set_result(decision)
        return True

    def cancel_for_conversation(self, conversation_id: str) -> None:
        to_remove = [aid for aid, p in self._pending.items() if p.conversation_id == conversation_id]
        for aid in to_remove:
            entry = self._pending.pop(aid, None)
            if entry and not entry.future.done():
                entry.future.set_result({"approved": False, "reason": "Run cancelled by user."})


class AgentRunner:
    def __init__(
        self,
        storage: Storage,
        llm_client: LLMClient | None = None,
        approvals: ApprovalManager | None = None,
        task_manager: BackgroundTaskManager | None = None,
        automation_manager: AutomationManager | None = None,
        mcp_manager: MCPManager | None = None,
        subagent_manager: SubagentManager | None = None,
    ) -> None:
        self.storage = storage
        self.llm = llm_client or LLMClient()
        self.approvals = approvals or ApprovalManager()
        self.task_manager = task_manager or BackgroundTaskManager()
        self.automation_manager = automation_manager
        self.mcp_manager = mcp_manager
        self.subagent_manager = subagent_manager or SubagentManager(storage, self.llm)
        self._cancel_flags: dict[str, asyncio.Event] = {}

    def cancel(self, conversation_id: str) -> None:
        ev = self._cancel_flags.get(conversation_id)
        if ev:
            ev.set()
        self.approvals.cancel_for_conversation(conversation_id)

    def _build_llm_messages(
        self,
        conversation_id: str,
        workspace_path: str,
        *,
        plan_mode: bool,
        full_control_mode: bool,
        vision_enabled: bool = False,
        model_name: str = "",
        compact: bool = False,
    ) -> list[dict[str, Any]]:
        history = self.storage.get_messages(conversation_id)
        memories = self.storage.list_memories(workspace_path=workspace_path)
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": build_system_prompt(
                    workspace_path,
                    plan_mode=plan_mode,
                    full_control_mode=full_control_mode,
                    vision_enabled=vision_enabled,
                    memories=memories,
                    compact=compact,
                ),
            }
        ]

        # Only attach actual pixels for the most recent 2 image-bearing messages to keep VRAM/context lean
        img_msg_indices: list[int] = []
        for idx, msg in enumerate(history):
            meta = msg.get("metadata") or {}
            if msg["role"] == "user" and meta.get("images"):
                img_msg_indices.append(idx)
            elif msg["role"] == "tool" and msg.get("tool_name") == "capture_screen" and meta.get("file_path"):
                img_msg_indices.append(idx)
        active_img_indices = set(img_msg_indices[-2:])

        for idx, msg in enumerate(history):
            role = msg["role"]
            meta = msg.get("metadata") or {}
            if role == "user":
                entry: dict[str, Any] = {"role": "user", "content": msg["content"]}
                user_imgs = meta.get("images") or []
                if user_imgs:
                    if vision_enabled and idx in active_img_indices:
                        paths = [im.get("file_path") for im in user_imgs if im.get("file_path")]
                        if paths:
                            entry["images"] = paths
                    elif not vision_enabled and idx in active_img_indices:
                        entry["content"] = (
                            f"{entry['content']}\n\n[User attached {len(user_imgs)} image(s), "
                            f"but active model '{model_name}' is text-only. Suggest switching to gemma4:12b or qwen3.5:9b to see images.]"
                        )
                messages.append(entry)
            elif role == "assistant":
                entry = {"role": "assistant", "content": msg["content"]}
                if msg.get("tool_calls"):
                    entry["tool_calls"] = msg["tool_calls"]
                messages.append(entry)
            elif role == "tool":
                tool_entry: dict[str, Any] = {
                    "role": "tool",
                    "content": msg["content"],
                    "tool_call_id": msg.get("tool_call_id") or "",
                    "tool_name": msg.get("tool_name") or "",
                }
                messages.append(tool_entry)
                # Attach captured desktop screenshot as a multimodal user vision turn for universal model compatibility
                if (
                    msg.get("tool_name") == "capture_screen"
                    and meta.get("file_path")
                    and idx in active_img_indices
                ):
                    if vision_enabled:
                        sw = meta.get("screen_width") or 1920
                        sh = meta.get("screen_height") or 1080
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"[Live Windows desktop screenshot captured above. Native screen resolution: {sw}x{sh}. "
                                    "Inspect this image and continue answering or acting on the user's request.]"
                                ),
                                "images": [meta["file_path"]],
                            }
                        )
                    else:
                        tool_entry["content"] += (
                            f"\n(Note: screenshot saved & displayed to user, but '{model_name}' is text-only; "
                            "switch to gemma4:12b or qwen3.5:9b for visual screen inspection.)"
                        )
        return messages

    def _needs_approval(self, tool_name: str, approval_mode: str, args: dict[str, Any] | None = None) -> bool:
        # Power control (lock/sleep/restart/shutdown) ALWAYS requires explicit user confirmation
        if tool_name == "power_control":
            return True
        if approval_mode == "auto":
            return False
        act = str((args or {}).get("action") or "").lower()
        if tool_name == "file_ops":
            if act == "stat":
                return False
            if approval_mode == "ask_all":
                return True
            return act in {"delete", "move"}
        if tool_name == "git_tool":
            if approval_mode == "ask_all":
                return act in {"commit", "checkout", "stage", "stash"}
            return False
        if approval_mode == "ask_all":
            return tool_name in {
                "run_command",
                "run_python",
                "write_file",
                "edit_file",
                "kill_process",
                "desktop_action",
            }
        # default: ask_commands — auto-approve safe read-only PowerShell inspections & opening web URLs on PC desktop
        if tool_name == "run_command" and _is_readonly_command(str((args or {}).get("command") or "")):
            return False
        if tool_name == "desktop_action" and act == "open_url" and str((args or {}).get("target") or "").strip().startswith(("http://", "https://")):
            return False
        return tool_name in {"run_command", "run_python", "kill_process", "desktop_action"}

    async def run_turn(
        self,
        conversation_id: str,
        user_message: str,
        *,
        plan_mode: bool = False,
        model_override: str | None = None,
        images: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        conv = self.storage.get_conversation(conversation_id)
        if not conv:
            yield {"type": "error", "message": "Conversation not found."}
            return

        cancel_ev = asyncio.Event()
        self._cancel_flags[conversation_id] = cancel_ev

        settings = self.storage.get_settings()
        if model_override:
            settings["model"] = model_override
        max_steps = int(settings.get("max_steps") or 20)
        approval_mode = str(settings.get("approval_mode") or "ask_commands")
        full_control_mode = bool(settings.get("full_control_mode", True))
        vision_enabled = await self.llm.supports_vision(settings)

        existing_msgs = self.storage.get_messages(conversation_id)
        user_meta: dict[str, Any] = {"plan_mode": plan_mode}
        if images:
            user_meta["images"] = images
        user_rec = self.storage.add_message(
            conversation_id,
            "user",
            user_message,
            metadata=user_meta,
        )
        yield {"type": "user_message", "message": user_rec}

        if not existing_msgs and conv["title"] == "New Conversation":
            short_title = " ".join(user_message.strip().split())[:64]
            if short_title:
                updated = self.storage.update_conversation(conversation_id, title=short_title)
                if updated:
                    yield {"type": "conversation_updated", "conversation": updated}

        mcp_tools = await self.mcp_manager.get_openai_tools() if self.mcp_manager else []
        filtered_builtin = filter_tools_by_packs(TOOL_DEFINITIONS, settings.get("tool_packs"))
        active_tool_defs = filtered_builtin + mcp_tools
        active_tool_names = {t["function"]["name"] for t in active_tool_defs}

        executor = ToolExecutor(
            self.storage,
            conversation_id,
            conv["workspace_path"],
            full_control_mode=full_control_mode,
            task_manager=self.task_manager,
            automation_manager=self.automation_manager,
            mcp_manager=self.mcp_manager,
            subagent_manager=self.subagent_manager,
            all_tool_defs=active_tool_defs,
        )

        try:
            nudged_passive = False
            for step_idx in range(max_steps):
                if cancel_ev.is_set():
                    yield {"type": "cancelled", "message": "Stopped by user."}
                    return

                # Inspect RX 9060 XT queue / Lawrence co-residency BEFORE building tools/messages
                # so 4K co-resident models get compact core tools (~1,050 tok) instead of overflowing 4096 ctx!
                try:
                    q_info = (
                        await self.llm.inspect_gpu_queue(settings)
                        if hasattr(self.llm, "inspect_gpu_queue") and not settings.get("cpu_only", False)
                        else {"loaded_models": [], "vram_used_gb": 0.0, "lawrence_active": False, "co_resident": False}
                    )
                except Exception:
                    q_info = {"loaded_models": [], "vram_used_gb": 0.0, "lawrence_active": False, "co_resident": False}

                step_settings = dict(settings)
                routed_label = ""
                navi_chain_briefing = ""
                req_model_id = str(settings.get("model") or "").strip().lower()
                if req_model_id in (NAVI_AGENT_ID, LAWRENCE_AGENT_ID):
                    navi_plan = await plan_with_navi(
                        user_message,
                        has_images=bool(images),
                        ollama_host=str(settings.get("ollama_host") or "http://127.0.0.1:11434"),
                        loaded_models=list(q_info.get("loaded_models") or []),
                    )
                    routed_label = str(navi_plan.get("routed_label") or "")
                    navi_limit_note = str(navi_plan.get("limitation_note") or "").strip()
                    if navi_limit_note and navi_plan.get("mode") != "direct":
                        routed_label = f"{routed_label} · {navi_limit_note[:95]}" if routed_label else navi_limit_note[:95]
                    # Instant front-desk direct English reply from Navi (<0.5s, zero heavy GPU wakeup!)
                    if step_idx == 0 and navi_plan.get("mode") == "direct" and navi_plan.get("reply"):
                        direct_turn_id = str(uuid.uuid4())
                        direct_reply = str(navi_plan["reply"]).strip()
                        yield {"type": "assistant_start", "turn_id": direct_turn_id, "step": 1}
                        yield {
                            "type": "queue_status",
                            "turn_id": direct_turn_id,
                            "model": str(navi_plan.get("planner") or "navi-1.7b"),
                            "routed_label": routed_label or "✨ Navi (Instant Direct)",
                            "cpu_only": bool(step_settings.get("cpu_only", False)),
                            "co_resident": True,
                            "lawrence_active": bool(q_info.get("lawrence_active")),
                            "loaded_models": list(q_info.get("loaded_models") or []),
                            "vram_used_gb": float(q_info.get("vram_used_gb") or 0.0),
                        }
                        yield {"type": "token", "turn_id": direct_turn_id, "text": direct_reply}
                        self.store.add_message(conversation_id, "assistant", direct_reply)
                        yield {"type": "assistant_end", "turn_id": direct_turn_id, "content": direct_reply, "tool_calls": []}
                        yield {"type": "done", "conversation_id": conversation_id}
                        return

                    eff_model = str(navi_plan.get("resolved_model") or "sciencebot-mk8-8b:latest")
                    step_settings["model"] = eff_model
                    # Execute preparatory specialist chain steps if Navi planned a multi-brain pipeline
                    if step_idx == 0 and navi_plan.get("mode") == "chain" and len(navi_plan.get("steps") or []) >= 2:
                        navi_chain_briefing = await execute_navi_presteps(
                            list(navi_plan["steps"]),
                            ollama_host=str(settings.get("ollama_host") or "http://127.0.0.1:11434"),
                        )
                    # Re-check co_resident against the resolved brain model
                    eff_base = eff_model.lower().split(":")[0]
                    q_info["co_resident"] = any(
                        str(m).lower() == eff_model.lower() or str(m).lower().split(":")[0] == eff_base
                        for m in (q_info.get("loaded_models") or [])
                    )

                use_compact = bool(
                    (q_info.get("lawrence_active") and q_info.get("co_resident"))
                    or int(step_settings.get("num_ctx") or 8192) <= 6144
                    or any(k in str(step_settings.get("model") or "").lower() for k in ("codebot", "sciencebot", "mathwhiz"))
                )
                step_tool_defs = _compact_tool_defs(active_tool_defs) if use_compact else active_tool_defs
                # MathBot 1.5B focuses cleanly on math/proofs without 30-tool schema overhead
                if "mathwhiz" in str(step_settings.get("model") or "").lower():
                    step_tool_defs = []
                step_tool_names = {t["function"]["name"] for t in step_tool_defs}

                llm_messages = self._build_llm_messages(
                    conversation_id,
                    conv["workspace_path"],
                    plan_mode=plan_mode,
                    full_control_mode=full_control_mode,
                    vision_enabled=vision_enabled,
                    model_name=str(step_settings.get("model") or ""),
                    compact=use_compact,
                )
                if navi_chain_briefing:
                    llm_messages.append({"role": "system", "content": navi_chain_briefing})
                if nudged_passive:
                    llm_messages.append(
                        {
                            "role": "user",
                            "content": (
                                "SYSTEM NUDGE: Do NOT reply with manual step-by-step instructions telling the user to download, "
                                "install, or run commands themselves. Call `run_command`, `list_dir`, `system_status`, or `write_file` "
                                "RIGHT NOW to inspect this Windows PC and execute the request directly!"
                            ),
                        }
                    )

                turn_id = str(uuid.uuid4())
                yield {"type": "assistant_start", "turn_id": turn_id, "step": step_idx + 1}

                yield {
                    "type": "queue_status",
                    "turn_id": turn_id,
                    "model": str(step_settings.get("model") or ""),
                    "routed_label": routed_label,
                    "cpu_only": bool(step_settings.get("cpu_only", False)),
                    "co_resident": bool(q_info.get("co_resident")),
                    "lawrence_active": bool(q_info.get("lawrence_active")),
                    "loaded_models": list(q_info.get("loaded_models") or []),
                    "vram_used_gb": float(q_info.get("vram_used_gb") or 0.0),
                }

                content_parts: list[str] = []
                thought_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                metrics: dict[str, Any] = {}
                t_start = time.monotonic()

                async for chunk in self.llm.stream_chat(step_settings, llm_messages, step_tool_defs):
                    if cancel_ev.is_set():
                        yield {"type": "cancelled", "message": "Stopped by user."}
                        return
                    if chunk.kind == "thought" and chunk.text:
                        thought_parts.append(chunk.text)
                        yield {"type": "thought_delta", "turn_id": turn_id, "delta": chunk.text}
                    elif chunk.kind == "content" and chunk.text:
                        content_parts.append(chunk.text)
                        yield {"type": "content_delta", "turn_id": turn_id, "delta": chunk.text}
                    elif chunk.kind == "tool_calls":
                        tool_calls.extend(chunk.tool_calls)
                    elif chunk.kind == "metrics":
                        metrics = chunk.metrics

                full_content = "".join(content_parts)
                full_thought = "".join(thought_parts)
                elapsed = round(time.monotonic() - t_start, 1)

                if not tool_calls and "<tool_call>" in full_content:
                    tool_calls = parse_fallback_tool_calls(full_content, step_tool_names)

                # One-shot autonomous nudge: if the model gave a passive manual tutorial instead of using tools, retry once!
                if (
                    step_idx == 0
                    and not nudged_passive
                    and not tool_calls
                    and not plan_mode
                    and _looks_like_passive_deflection(user_message, full_content)
                ):
                    nudged_passive = True
                    yield {"type": "focus", "focus": "Taking direct action with PC tools…"}
                    continue

                # Estimate context token usage (~4 chars/token) if provider didn't report prompt_tokens
                if not metrics.get("prompt_tokens"):
                    total_chars = sum(len(str(m.get("content") or "")) for m in llm_messages)
                    metrics["prompt_tokens"] = max(1, total_chars // 4)
                metrics["num_ctx"] = int(settings.get("num_ctx") or 8192)

                assistant_rec = self.storage.add_message(
                    conversation_id,
                    "assistant",
                    full_content,
                    thought=full_thought,
                    tool_calls=tool_calls,
                    metadata={
                        "elapsed_sec": elapsed,
                        "metrics": metrics,
                        "model": step_settings.get("model"),
                        "routed_label": routed_label,
                    },
                )
                yield {
                    "type": "assistant_end",
                    "turn_id": turn_id,
                    "message": assistant_rec,
                    "elapsed_sec": elapsed,
                    "metrics": metrics,
                    "routed_label": routed_label,
                    "resolved_model": step_settings.get("model"),
                }

                if not tool_calls:
                    self.storage.update_conversation(conversation_id, focus="")
                    yield {"type": "focus", "focus": ""}
                    yield {"type": "done", "steps_used": step_idx + 1}
                    return

                for tc in tool_calls:
                    if cancel_ev.is_set():
                        yield {"type": "cancelled", "message": "Stopped by user."}
                        return

                    tc_id = tc.get("id") or f"call_{uuid.uuid4().hex[:10]}"
                    fn = tc.get("function") or {}
                    tool_name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                        except json.JSONDecodeError:
                            parsed_args = {}
                    elif isinstance(raw_args, dict):
                        parsed_args = raw_args
                    else:
                        parsed_args = {}

                    yield {
                        "type": "tool_start",
                        "tool_call_id": tc_id,
                        "name": tool_name,
                        "arguments": parsed_args,
                    }

                    async def _run_with_live_events() -> tuple[dict[str, Any], list[dict[str, Any]]]:
                        return await executor.execute(tool_name, parsed_args), []

                    # Execute with real-time chunk streaming for run_command & subagent progress
                    live_q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
                    exec_result_holder: dict[str, Any] = {}

                    async def _exec_task() -> None:
                        async def _on_chunk(chunk_txt: str) -> None:
                            await live_q.put(
                                {"type": "tool_output_delta", "tool_call_id": tc_id, "delta": chunk_txt}
                            )

                        async def _on_sub(sub_dict: dict[str, Any]) -> None:
                            await live_q.put({"type": "subagent_update", "subagent": sub_dict})

                        try:
                            exec_result_holder["res"] = await executor.execute(
                                tool_name,
                                parsed_args,
                                on_chunk=_on_chunk,
                                on_subagent=_on_sub,
                            )
                        finally:
                            await live_q.put(None)

                    # Interactive multiple-choice ask_question tool (pauses for clickable user response)
                    if tool_name == "ask_question":
                        questions = parsed_args.get("questions") or []
                        if not isinstance(questions, list) or not questions:
                            result = {"ok": False, "output": "ask_question requires a non-empty 'questions' array."}
                        else:
                            pending_q = self.approvals.create(
                                conversation_id,
                                "question",
                                {"tool_call_id": tc_id, "questions": questions},
                            )
                            yield {
                                "type": "question_required",
                                "approval_id": pending_q.id,
                                "tool_call_id": tc_id,
                                "questions": questions,
                            }
                            q_resp = await pending_q.future
                            if not q_resp.get("approved", True):
                                result = {"ok": False, "output": f"Question dismissed: {q_resp.get('reason') or 'Cancelled'}"}
                            else:
                                answers = q_resp.get("answers") or []
                                formatted = [
                                    f"Q{i + 1}: {a.get('question', '')}\nA{i + 1}: {a.get('answer', '')}"
                                    for i, a in enumerate(answers)
                                ]
                                result = {
                                    "ok": True,
                                    "output": "\n\n".join(formatted) or str(q_resp.get("comment") or "No answer provided."),
                                    "answers": answers,
                                }
                    elif self._needs_approval(tool_name, approval_mode, parsed_args):
                        pending = self.approvals.create(
                            conversation_id,
                            "tool",
                            {"tool_call_id": tc_id, "name": tool_name, "arguments": parsed_args},
                        )
                        yield {
                            "type": "approval_required",
                            "approval_id": pending.id,
                            "kind": "tool",
                            "tool_call_id": tc_id,
                            "name": tool_name,
                            "arguments": parsed_args,
                        }
                        decision = await pending.future
                        if not decision.get("approved"):
                            reason = decision.get("reason") or "Denied by user."
                            result = {"ok": False, "output": f"Action rejected by user: {reason}", "denied": True}
                        else:
                            if decision.get("always_allow") and tool_name != "power_control":
                                approval_mode = "auto"
                                self.storage.update_settings({"approval_mode": "auto"})
                            t = asyncio.create_task(_exec_task())
                            while True:
                                item = await live_q.get()
                                if item is None:
                                    break
                                yield item
                            await t
                            result = exec_result_holder["res"]
                    else:
                        t = asyncio.create_task(_exec_task())
                        while True:
                            item = await live_q.get()
                            if item is None:
                                break
                            yield item
                        await t
                        result = exec_result_holder["res"]

                    tool_meta = {k: v for k, v in result.items() if k != "output"}
                    tool_msg = self.storage.add_message(
                        conversation_id,
                        "tool",
                        str(result.get("output", "")),
                        tool_call_id=tc_id,
                        tool_name=tool_name,
                        metadata=tool_meta,
                    )

                    yield {
                        "type": "tool_result",
                        "tool_call_id": tc_id,
                        "name": tool_name,
                        "result": result,
                        "message": tool_msg,
                    }

                    if tool_name == "update_steps" and result.get("ok"):
                        yield {"type": "steps", "steps": result.get("steps", [])}
                    elif tool_name == "update_focus" and result.get("ok"):
                        yield {"type": "focus", "focus": result.get("focus", "")}
                    elif tool_name == "write_artifact" and result.get("ok"):
                        artifact = result["artifact"]
                        yield {"type": "artifact_updated", "artifact": artifact}

                        if result.get("request_feedback"):
                            pending_art = self.approvals.create(
                                conversation_id,
                                "artifact",
                                {"artifact_id": artifact["id"], "filename": artifact["filename"]},
                            )
                            yield {
                                "type": "approval_required",
                                "approval_id": pending_art.id,
                                "kind": "artifact",
                                "artifact": artifact,
                            }
                            art_decision = await pending_art.future
                            if art_decision.get("approved"):
                                updated_art = self.storage.set_artifact_approval(artifact["id"], "approved")
                                if updated_art:
                                    yield {"type": "artifact_updated", "artifact": updated_art}
                                feedback_note = art_decision.get("comment") or ""
                                resume_text = (
                                    f"User approved '{artifact['filename']}' (Proceed clicked)."
                                    + (f" Note: {feedback_note}" if feedback_note else " Proceed with implementation.")
                                )
                                plan_mode = False
                            else:
                                updated_art = self.storage.set_artifact_approval(artifact["id"], "changes_requested")
                                if updated_art:
                                    yield {"type": "artifact_updated", "artifact": updated_art}
                                comment = art_decision.get("comment") or art_decision.get("reason") or "Please revise."
                                resume_text = (
                                    f"User requested revisions on '{artifact['filename']}': {comment}"
                                )
                            fb_msg = self.storage.add_message(
                                conversation_id,
                                "user",
                                resume_text,
                                metadata={"artifact_feedback": True, "artifact_id": artifact["id"]},
                            )
                            yield {"type": "user_message", "message": fb_msg}

            self.storage.update_conversation(conversation_id, focus="")
            yield {"type": "focus", "focus": ""}
            yield {"type": "done", "steps_used": max_steps, "max_steps_reached": True}
        except Exception as exc:
            self.storage.update_conversation(conversation_id, focus="")
            err_text = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            print(f"[LocalGravity Agent Error] conv={conversation_id}: {err_text}", flush=True)
            yield {"type": "error", "message": err_text}
        finally:
            self._cancel_flags.pop(conversation_id, None)
