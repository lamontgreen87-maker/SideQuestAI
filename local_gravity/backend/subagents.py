"""Subagent delegation & model routing for LocalGravity."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .llm import LLMClient, parse_fallback_tool_calls
from .storage import Storage

READ_ONLY_SUBAGENT_TOOLS = {
    "read_file",
    "list_dir",
    "search_files",
    "search_web",
    "fetch_url",
    "system_status",
    "list_processes",
    "list_windows",
}


@dataclass
class SubagentRun:
    id: str
    parent_conversation_id: str
    role: str
    model: str
    prompt: str
    read_only: bool = True
    status: str = "running"  # running | done | error
    result: str = ""
    steps_used: int = 0
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "parent_conversation_id": self.parent_conversation_id,
            "role": self.role,
            "model": self.model,
            "prompt": self.prompt[:300],
            "read_only": self.read_only,
            "status": self.status,
            "result": self.result[:4000],
            "steps_used": self.steps_used,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
        }


class SubagentManager:
    """Runs focused child agent loops with optional model routing (e.g., smaller/faster model)."""

    def __init__(self, storage: Storage, llm_client: LLMClient) -> None:
        self.storage = storage
        self.llm = llm_client
        self._runs: dict[str, SubagentRun] = {}

    def list_runs(self, parent_conversation_id: str | None = None) -> list[dict[str, Any]]:
        items = list(self._runs.values())
        if parent_conversation_id:
            items = [r for r in items if r.parent_conversation_id == parent_conversation_id]
        items.sort(key=lambda r: r.started_at, reverse=True)
        return [r.to_dict() for r in items[:25]]

    async def invoke(
        self,
        *,
        parent_conversation_id: str,
        workspace_path: str,
        role: str,
        prompt: str,
        executor: Any,
        all_tool_defs: list[dict[str, Any]],
        model_override: str | None = None,
        read_only: bool = True,
        on_update: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        settings = self.storage.get_settings()
        if model_override:
            settings["model"] = model_override

        run_id = f"sub-{uuid.uuid4().hex[:8]}"
        run = SubagentRun(
            id=run_id,
            parent_conversation_id=parent_conversation_id,
            role=role.strip() or "Research Subagent",
            model=str(settings.get("model") or ""),
            prompt=prompt,
            read_only=read_only,
        )
        self._runs[run_id] = run
        if on_update:
            await on_update(run.to_dict())

        allowed_names = (
            READ_ONLY_SUBAGENT_TOOLS
            if read_only
            else (READ_ONLY_SUBAGENT_TOOLS | {"write_file", "edit_file"})
        )
        sub_tools = [t for t in all_tool_defs if t["function"]["name"] in allowed_names]

        sys_prompt = (
            f"You are a focused LocalGravity subagent acting as: {run.role}.\n"
            f"Active workspace: {workspace_path}\n"
            f"Mode: {'READ-ONLY research' if read_only else 'Code & research'}.\n"
            "Complete the delegated task thoroughly using your tools, then return a concise, structured report "
            "with exact file paths, line numbers, or findings for the parent agent."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
        ]

        try:
            final_text = ""
            for step in range(8):
                run.steps_used = step + 1
                content_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []

                async for chunk in self.llm.stream_chat(settings, messages, sub_tools):
                    if chunk.kind == "content" and chunk.text:
                        content_parts.append(chunk.text)
                    elif chunk.kind == "tool_calls":
                        tool_calls.extend(chunk.tool_calls)

                content = "".join(content_parts)
                if not tool_calls and "<tool_call>" in content:
                    tool_calls = parse_fallback_tool_calls(content, allowed_names)

                asst_msg: dict[str, Any] = {"role": "assistant", "content": content}
                if tool_calls:
                    asst_msg["tool_calls"] = tool_calls
                messages.append(asst_msg)

                if not tool_calls:
                    final_text = content
                    break

                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    if tname not in allowed_names:
                        res = {"ok": False, "output": f"Tool '{tname}' is not allowed in this subagent."}
                    else:
                        raw_args = fn.get("arguments", "{}")
                        if isinstance(raw_args, str):
                            try:
                                parsed = json.loads(raw_args) if raw_args.strip() else {}
                            except json.JSONDecodeError:
                                parsed = {}
                        elif isinstance(raw_args, dict):
                            parsed = raw_args
                        else:
                            parsed = {}
                        res = await executor.execute(tname, parsed)
                    messages.append(
                        {
                            "role": "tool",
                            "content": str(res.get("output", "")),
                            "tool_call_id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                            "tool_name": tname,
                        }
                    )
            else:
                final_text = content or "Subagent reached max steps."

            run.status = "done"
            run.result = final_text or "(no output)"
            run.ended_at = time.time()
            if on_update:
                await on_update(run.to_dict())
            return {
                "ok": True,
                "output": f"[Subagent '{run.role}' ({run.model}, {run.steps_used} steps)]\n{run.result}",
                "subagent": run.to_dict(),
            }
        except Exception as exc:
            run.status = "error"
            run.result = str(exc)
            run.ended_at = time.time()
            if on_update:
                await on_update(run.to_dict())
            return {"ok": False, "output": f"Subagent '{run.role}' failed: {exc}", "subagent": run.to_dict()}
