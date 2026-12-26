"""Workspace, full-PC control, terminal, checklist, and artifact tools for LocalGravity."""

from __future__ import annotations

import asyncio
import difflib
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

from . import pc_control, web_tools
from .config import DATA_DIR, SCREENSHOTS_DIR, ensure_data_dirs
from .mcp_client import MCPManager
from .storage import Storage
from .subagents import SubagentManager
from .tasks_sched import AutomationManager, BackgroundTaskManager, run_streaming_command

IGNORED_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".next",
    ".pytest_cache",
    ".mypy_cache",
    "target",
    "$Recycle.Bin",
    "System Volume Information",
}

MAX_FILE_BYTES = 120_000
MAX_READ_LINES = 600
MAX_CMD_OUTPUT = 24_000

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file with 1-indexed line numbers (workspace relative or absolute path in Full PC Control mode).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path or absolute Windows path (e.g. C:\\Users\\...\\file.txt)."},
                    "start_line": {"type": "integer", "description": "Optional 1-indexed first line to read."},
                    "end_line": {"type": "integer", "description": "Optional 1-indexed last line to read (inclusive)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file. Returns a unified diff preview.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative or absolute path to write."},
                    "content": {"type": "string", "description": "Full text content to write to the file."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring in an existing file. Returns a unified diff.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the existing file."},
                    "target": {"type": "string", "description": "Exact existing text to replace (including whitespace)."},
                    "replacement": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and folders in a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative or absolute directory path (default '.')."},
                    "max_depth": {"type": "integer", "description": "Maximum directory depth (1-4, default 2)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search for a text or regex pattern across files in a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Substring or regex pattern to search for."},
                    "path": {"type": "string", "description": "Optional directory path to limit search."},
                    "glob": {"type": "string", "description": "Optional filename glob filter (e.g. '*.py', '*.ts')."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_files",
            "description": "Find files by glob pattern (e.g. '*.py', '*train*', 'config.*') across a directory, with sizes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Filename glob pattern (case-insensitive, e.g. '*.py' or '*loss*')."},
                    "path": {"type": "string", "description": "Optional directory to search (defaults to workspace root)."},
                    "max_results": {"type": "integer", "description": "Maximum matches to return (default 60, max 200)."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_ops",
            "description": "Perform filesystem operations: mkdir, copy, move (rename), delete, or stat (size & timestamps).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["mkdir", "copy", "move", "delete", "stat"]},
                    "source": {"type": "string", "description": "Source file or folder path."},
                    "destination": {"type": "string", "description": "Destination path (required for copy and move)."},
                },
                "required": ["action", "source"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_tool",
            "description": "Run structured Git operations cleanly (status, diff, log, branch, checkout, stage, commit, stash, show).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["status", "diff", "log", "branch", "checkout", "stage", "commit", "stash", "show"],
                    },
                    "cwd": {"type": "string", "description": "Optional repository directory (defaults to workspace root)."},
                    "path": {"type": "string", "description": "Optional file path filter (for diff/stage/log)."},
                    "branch_name": {"type": "string", "description": "Branch name (for checkout or creating a branch)."},
                    "create_branch": {"type": "boolean", "description": "If true with checkout, runs `git checkout -b <branch_name>`."},
                    "message": {"type": "string", "description": "Commit message (required for commit)."},
                    "ref": {"type": "string", "description": "Commit ref or range (for show/diff, e.g. 'HEAD', 'HEAD~1')."},
                    "count": {"type": "integer", "description": "Number of log entries (default 15)."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Execute a Python 3.12 snippet directly for math, data/log analysis, JSON/CSV processing, or plotting "
                "(numpy, scipy, sympy, matplotlib, torch, h5py, PIL available). "
                "To display a chart inline in chat, save it to `os.environ['PLOT_PATH']`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python source code to run."},
                    "cwd": {"type": "string", "description": "Optional working directory (defaults to workspace root)."},
                    "timeout_seconds": {"type": "integer", "description": "Timeout in seconds (default 60, max 300)."},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "Run any Windows PowerShell command on this computer (apps, scripts, git, services, winget, training). "
                "Output streams live. Set background=true for long-running processes (dev servers, training, downloads)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "PowerShell command to execute."},
                    "cwd": {"type": "string", "description": "Optional working directory (defaults to active workspace)."},
                    "timeout_seconds": {"type": "integer", "description": "Timeout in seconds for foreground commands (default 60, max 300)."},
                    "background": {"type": "boolean", "description": "If true, starts in background task manager and returns task_id immediately."},
                    "title": {"type": "string", "description": "Optional short label for a background task."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_task",
            "description": "List, inspect logs, send stdin input to, or kill background tasks started with run_command(background=true).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "status", "send_input", "kill"]},
                    "task_id": {"type": "string", "description": "Task ID (required for status, send_input, kill)."},
                    "input": {"type": "string", "description": "Text to send to stdin (for send_input)."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_automation",
            "description": "Schedule a recurring or one-shot background AI prompt (e.g. check training logs every 10 minutes).",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Short name for the automation."},
                    "prompt": {"type": "string", "description": "Instruction the AI should execute on each trigger."},
                    "interval_minutes": {"type": "integer", "description": "Repeat interval (or delay for one_shot) in minutes (default 15)."},
                    "one_shot": {"type": "boolean", "description": "If true, runs once after interval_minutes then disables."},
                },
                "required": ["name", "prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web (DuckDuckGo, no API key required) for up-to-date docs, errors, or facts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "max_results": {"type": "integer", "description": "Max results (1-10, default 6)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch and extract readable text from an http:// or https:// webpage or documentation URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full URL to fetch."},
                    "max_chars": {"type": "integer", "description": "Max characters to return (default 16000)."},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "invoke_subagent",
            "description": (
                "Delegate a focused research or coding subtask to a child subagent (optionally routed to a faster/different local model) "
                "and get back its concise report."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "role": {"type": "string", "description": "Short job title (e.g. 'Codebase Researcher', 'Log Analyzer')."},
                    "prompt": {"type": "string", "description": "Clear task description and what to return."},
                    "model": {"type": "string", "description": "Optional Ollama model name override (e.g. 'qwen3.5:9b' or 'qwen3:8b')."},
                    "read_only": {"type": "boolean", "description": "If true (default), restricts subagent to read-only inspection & web tools."},
                },
                "required": ["role", "prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "system_status",
            "description": "Get live PC telemetry: CPU %, RAM usage, disk space per drive, screen resolution, and uptime.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_processes",
            "description": "List running Windows processes sorted by memory/CPU usage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filter_name": {"type": "string", "description": "Optional substring to filter process names."},
                    "limit": {"type": "integer", "description": "Max processes to return (default 20)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kill_process",
            "description": "Terminate a running Windows process by PID or process name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pid": {"type": "integer", "description": "Process ID to terminate."},
                    "name": {"type": "string", "description": "Exact process name (e.g. 'notepad.exe' or 'notepad')."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "capture_screen",
            "description": "Capture a live screenshot of the Windows desktop and display it in the user's portal.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_windows",
            "description": "List currently visible open desktop windows and their titles.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "focus_window",
            "description": "Restore and bring an open desktop window to the foreground by title substring.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Substring of the window title to focus."},
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "desktop_action",
            "description": (
                "Control the Windows desktop: click/double_click/right_click/move mouse, scroll, type_text, "
                "press_key (e.g. 'enter', 'ctrl+c', 'alt+f4', 'win', 'media_play_pause', 'volume_up', 'volume_down', 'volume_mute'), "
                "or open_app / open_url."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "move",
                            "click",
                            "double_click",
                            "right_click",
                            "scroll",
                            "type_text",
                            "press_key",
                            "open_app",
                            "open_url",
                        ],
                    },
                    "x": {"type": "integer", "description": "Screen X pixel coordinate for mouse actions."},
                    "y": {"type": "integer", "description": "Screen Y pixel coordinate for mouse actions."},
                    "text": {"type": "string", "description": "Text to type for type_text."},
                    "key": {"type": "string", "description": "Key or combo for press_key (e.g. 'ctrl+s', 'media_play_pause')."},
                    "target": {"type": "string", "description": "App executable, folder path, or URL for open_app/open_url."},
                    "dy": {"type": "integer", "description": "Scroll wheel delta (positive=up, negative=down)."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "power_control",
            "description": "Lock, sleep, restart, or shut down this Windows PC (always asks user approval first).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["lock", "sleep", "restart", "shutdown"]},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_steps",
            "description": "Update the live task checklist shown to the user. Always send the full ordered list.",
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string", "description": "Short imperative step title (2-7 words)."},
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "done", "skipped", "failed"],
                                },
                            },
                            "required": ["title", "status"],
                        },
                    }
                },
                "required": ["steps"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_focus",
            "description": "Update the concise live status text shown to the user (e.g. 'Inspecting processes').",
            "parameters": {
                "type": "object",
                "properties": {
                    "focus": {"type": "string", "description": "Concise present-participle status phrase."},
                },
                "required": ["focus"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_artifact",
            "description": (
                "Create or update a rich Markdown artifact (e.g. implementation_plan.md, walkthrough.md, analysis.md) "
                "displayed in the user's Artifact panel. Set request_feedback=true on implementation plans to pause "
                "and let the user review and click Proceed before executing edits."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "Markdown filename like 'implementation_plan.md' or 'walkthrough.md'."},
                    "title": {"type": "string", "description": "Human-readable title for the artifact."},
                    "summary": {"type": "string", "description": "Short 1-2 sentence summary of the artifact."},
                    "artifact_type": {
                        "type": "string",
                        "enum": ["plan", "walkthrough", "analysis", "document"],
                        "description": "Category of artifact.",
                    },
                    "content": {"type": "string", "description": "Full Markdown content."},
                    "request_feedback": {
                        "type": "boolean",
                        "description": "If true, pauses for user approval (Proceed / Request Changes) before continuing.",
                    },
                },
                "required": ["filename", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_question",
            "description": (
                "Pause and ask the user 1-3 quick multiple-choice questions rendered as clickable buttons in chat "
                "(ideal for phone control when clarifying requirements or choices)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "questions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "question": {"type": "string", "description": "Clear short question."},
                                "options": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "2-5 concise answer options.",
                                },
                                "multi_select": {"type": "boolean", "description": "Allow selecting multiple options."},
                            },
                            "required": ["question", "options"],
                        },
                    }
                },
                "required": ["questions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory",
            "description": (
                "Persist or recall long-term facts, preferences, repo locations, and learned rules across conversations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["save", "list", "search", "delete"]},
                    "key": {"type": "string", "description": "Short unique memory key (for save/delete)."},
                    "content": {"type": "string", "description": "Fact or rule to remember (for save)."},
                    "query": {"type": "string", "description": "Search keyword (for search)."},
                    "scope": {"type": "string", "enum": ["global", "workspace"], "description": "Default 'global'."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clipboard_and_notify",
            "description": "Read or write the Windows PC clipboard, or display a desktop toast notification.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["read_clipboard", "write_clipboard", "notify"]},
                    "text": {"type": "string", "description": "Text to copy to clipboard or notification body."},
                    "title": {"type": "string", "description": "Optional notification title (for notify)."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ollama_gpu",
            "description": (
                "Inspect or manage local Ollama models & RX 9060 XT VRAM: 'status' (loaded models + VRAM), "
                "'list' (installed models), 'unload' (free VRAM immediately before gaming/training), or 'pull' (download a model)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["status", "list", "unload", "pull"]},
                    "model": {"type": "string", "description": "Model name for unload or pull (e.g. 'gemma4:12b')."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "consult_cluster",
            "description": (
                "Collaborate with the Lawrence 4-Brain Cluster on this PC: 'status' (live telemetry for all 4 brains), "
                "'lawrence' (Meta-Brain Rosetta equations & research), 'codebot' (CodeBot 8B coding/debugging/architecture), "
                "'sciencebot' (ScienceBot Mk8 physics/real-data DB), or 'mathbot' (MathWhiz Lean 4 proofs & symbolic math)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "specialist": {
                        "type": "string",
                        "enum": ["status", "lawrence", "codebot", "sciencebot", "mathbot"],
                        "description": "Which brain in the Lawrence cluster to consult.",
                    },
                    "query": {
                        "type": "string",
                        "description": "Specific coding task, physics question, math proof, or search query for that brain.",
                    },
                },
                "required": ["specialist"],
            },
        },
    },
]

TOOL_PACK_MAP: dict[str, set[str]] = {
    "coding": {
        "read_file",
        "write_file",
        "edit_file",
        "list_dir",
        "search_files",
        "find_files",
        "file_ops",
        "git_tool",
        "run_command",
        "run_python",
        "manage_task",
    },
    "pc_control": {
        "system_status",
        "list_processes",
        "kill_process",
        "capture_screen",
        "list_windows",
        "focus_window",
        "desktop_action",
        "power_control",
        "clipboard_and_notify",
    },
    "web_subagents": {
        "search_web",
        "fetch_url",
        "invoke_subagent",
        "schedule_automation",
    },
    "memory_ollama": {
        "memory",
        "ollama_gpu",
    },
}
ALWAYS_ON_TOOLS = {"update_steps", "update_focus", "write_artifact", "ask_question", "consult_cluster"}


def filter_tools_by_packs(tool_defs: list[dict[str, Any]], packs: dict[str, bool] | None) -> list[dict[str, Any]]:
    if not packs:
        return list(tool_defs)
    allowed = set(ALWAYS_ON_TOOLS)
    for pack_name, names in TOOL_PACK_MAP.items():
        if packs.get(pack_name, True):
            allowed.update(names)
    return [t for t in tool_defs if t["function"]["name"] in allowed or t["function"]["name"].startswith("mcp__")]


class PathSecurityError(ValueError):
    """Raised when a tool attempts to access a path outside allowed roots."""


def resolve_workspace_path(
    workspace_root: str | Path,
    raw_path: str,
    *,
    full_control: bool = False,
) -> Path:
    root = Path(workspace_root).resolve()
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    if full_control:
        return resolved
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise PathSecurityError(
            f"Access denied: '{raw_path}' resolves outside workspace '{root}'."
        ) from exc
    return resolved


def display_path(workspace_root: str | Path, target: Path) -> str:
    root = Path(workspace_root).resolve()
    try:
        return target.relative_to(root).as_posix()
    except ValueError:
        return str(target)


def make_unified_diff(rel_path: str, old_text: str, new_text: str) -> str:
    diff_lines = list(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=3,
        )
    )
    diff_str = "".join(diff_lines)
    if len(diff_str) > 16_000:
        diff_str = diff_str[:16_000] + "\n... [diff truncated]\n"
    return diff_str


def build_file_tree(
    workspace_root: str | Path,
    rel_path: str = ".",
    max_depth: int = 3,
    *,
    full_control: bool = False,
) -> list[dict[str, Any]]:
    root = Path(workspace_root).resolve()
    start = resolve_workspace_path(root, rel_path, full_control=full_control)
    if not start.exists() or not start.is_dir():
        return []

    max_depth = max(1, min(max_depth, 5))

    def _walk(current: Path, depth: int) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        try:
            children = sorted(
                current.iterdir(),
                key=lambda p: (not p.is_dir(), p.name.lower()),
            )
        except OSError:
            return entries

        for child in children[:250]:
            if child.name in IGNORED_DIRS:
                continue
            rel = display_path(root, child)
            if child.is_dir():
                entries.append(
                    {
                        "name": child.name,
                        "path": rel,
                        "type": "dir",
                        "children": _walk(child, depth + 1) if depth < max_depth else [],
                    }
                )
            else:
                try:
                    size = child.stat().st_size
                except OSError:
                    size = 0
                entries.append(
                    {
                        "name": child.name,
                        "path": rel,
                        "type": "file",
                        "size": size,
                    }
                )
        return entries

    return _walk(start, 1)


class ToolExecutor:
    def __init__(
        self,
        storage: Storage,
        conversation_id: str,
        workspace_path: str,
        *,
        full_control_mode: bool = True,
        task_manager: BackgroundTaskManager | None = None,
        automation_manager: AutomationManager | None = None,
        mcp_manager: MCPManager | None = None,
        subagent_manager: SubagentManager | None = None,
        all_tool_defs: list[dict[str, Any]] | None = None,
    ) -> None:
        self.storage = storage
        self.conversation_id = conversation_id
        self.workspace_path = str(Path(workspace_path).resolve())
        self.full_control_mode = full_control_mode
        self.task_manager = task_manager
        self.automation_manager = automation_manager
        self.mcp_manager = mcp_manager
        self.subagent_manager = subagent_manager
        self.all_tool_defs = all_tool_defs or TOOL_DEFINITIONS

    async def execute(
        self,
        name: str,
        args: dict[str, Any],
        *,
        on_chunk: Callable[[str], Awaitable[None]] | None = None,
        on_subagent: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Execute a tool and return structured result with `output` + optional metadata."""
        try:
            if name == "read_file":
                return self._read_file(args)
            if name == "write_file":
                return self._write_file(args)
            if name == "edit_file":
                return self._edit_file(args)
            if name == "list_dir":
                return self._list_dir(args)
            if name == "search_files":
                return self._search_files(args)
            if name == "find_files":
                return self._find_files(args)
            if name == "file_ops":
                return self._file_ops(args)
            if name == "git_tool":
                return self._git_tool(args)
            if name == "run_python":
                return await self._run_python(args, on_chunk=on_chunk)
            if name == "run_command":
                return await self._run_command(args, on_chunk=on_chunk)
            if name == "manage_task":
                return await self._manage_task(args)
            if name == "schedule_automation":
                return self._schedule_automation(args)
            if name == "search_web":
                return await web_tools.search_web(
                    str(args.get("query", "")),
                    max_results=int(args.get("max_results") or 6),
                )
            if name == "fetch_url":
                return await web_tools.fetch_url(
                    str(args.get("url", "")),
                    max_chars=int(args.get("max_chars") or 16000),
                )
            if name == "invoke_subagent":
                return await self._invoke_subagent(args, on_subagent=on_subagent)
            if name == "system_status":
                return self._system_status()
            if name == "list_processes":
                return self._list_processes(args)
            if name == "kill_process":
                return self._kill_process(args)
            if name == "capture_screen":
                return pc_control.capture_screen()
            if name == "list_windows":
                return self._list_windows()
            if name == "focus_window":
                return pc_control.focus_window(str(args.get("title", "")))
            if name == "desktop_action":
                return self._desktop_action(args)
            if name == "power_control":
                return pc_control.power_action(str(args.get("action", "")))
            if name == "update_steps":
                return self._update_steps(args)
            if name == "update_focus":
                return self._update_focus(args)
            if name == "write_artifact":
                return self._write_artifact(args)
            if name == "memory":
                return self._memory_tool(args)
            if name == "clipboard_and_notify":
                return self._clipboard_and_notify(args)
            if name == "ollama_gpu":
                return await self._ollama_gpu(args)
            if name == "consult_cluster":
                return await self._consult_cluster(args)
            if self.mcp_manager and self.mcp_manager.has_tool(name):
                return await self.mcp_manager.call_tool(name, args)
            return {"ok": False, "output": f"Unknown tool: {name}"}
        except PathSecurityError as exc:
            return {"ok": False, "output": str(exc)}
        except Exception as exc:
            return {"ok": False, "output": f"Tool '{name}' failed: {type(exc).__name__}: {exc}"}

    def _read_file(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(args.get("path", ""))
        target = resolve_workspace_path(self.workspace_path, raw_path, full_control=self.full_control_mode)
        if not target.exists():
            return {"ok": False, "output": f"File not found: {raw_path}"}
        if target.is_dir():
            return {"ok": False, "output": f"'{raw_path}' is a directory; use list_dir instead."}
        raw_bytes = target.read_bytes()
        if b"\x00" in raw_bytes[:4096]:
            return {"ok": False, "output": f"'{raw_path}' appears to be a binary file ({len(raw_bytes)} bytes)."}
        text = raw_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()
        total = len(lines)
        start = max(1, int(args.get("start_line") or 1))
        end = int(args.get("end_line") or min(total, start + MAX_READ_LINES - 1))
        end = min(total, max(start, end))
        if end - start + 1 > MAX_READ_LINES:
            end = start + MAX_READ_LINES - 1
        numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
        rel = display_path(self.workspace_path, target)
        header = f"File: {rel} (lines {start}-{end} of {total})"
        body = "\n".join(numbered)
        if len(body) > MAX_FILE_BYTES:
            body = body[:MAX_FILE_BYTES] + "\n... [truncated]"
        return {"ok": True, "output": f"{header}\n{body}", "path": rel}

    def _write_file(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(args.get("path", ""))
        content = str(args.get("content", ""))
        target = resolve_workspace_path(self.workspace_path, raw_path, full_control=self.full_control_mode)
        old_text = target.read_text(encoding="utf-8", errors="replace") if target.exists() and target.is_file() else ""
        existed = target.exists()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        rel = display_path(self.workspace_path, target)
        diff = make_unified_diff(rel, old_text, content)
        action = "Updated" if existed else "Created"
        return {
            "ok": True,
            "output": f"{action} {rel} ({len(content.splitlines())} lines).",
            "path": rel,
            "diff": diff,
        }

    def _edit_file(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(args.get("path", ""))
        target_str = str(args.get("target", ""))
        replacement = str(args.get("replacement", ""))
        target = resolve_workspace_path(self.workspace_path, raw_path, full_control=self.full_control_mode)
        if not target.exists() or not target.is_file():
            return {"ok": False, "output": f"File not found: {raw_path}"}
        old_text = target.read_text(encoding="utf-8", errors="replace")
        if not target_str:
            return {"ok": False, "output": "edit_file requires a non-empty 'target' string."}
        count = old_text.count(target_str)
        if count == 0:
            return {
                "ok": False,
                "output": f"Target text not found in {raw_path}. Read the file first and match whitespace exactly.",
            }
        new_text = old_text.replace(target_str, replacement)
        target.write_text(new_text, encoding="utf-8")
        rel = display_path(self.workspace_path, target)
        diff = make_unified_diff(rel, old_text, new_text)
        return {
            "ok": True,
            "output": f"Edited {rel} ({count} occurrence{'s' if count != 1 else ''} replaced).",
            "path": rel,
            "diff": diff,
        }

    def _list_dir(self, args: dict[str, Any]) -> dict[str, Any]:
        rel_path = str(args.get("path") or ".")
        max_depth = int(args.get("max_depth") or 2)
        tree = build_file_tree(
            self.workspace_path,
            rel_path,
            max_depth=max_depth,
            full_control=self.full_control_mode,
        )
        lines: list[str] = []

        def _render(nodes: list[dict[str, Any]], indent: int = 0) -> None:
            for node in nodes:
                prefix = "  " * indent
                suffix = "/" if node["type"] == "dir" else f" ({node.get('size', 0)} B)"
                lines.append(f"{prefix}{node['name']}{suffix}")
                if node["type"] == "dir" and node.get("children"):
                    _render(node["children"], indent + 1)

        _render(tree)
        output = "\n".join(lines) if lines else "(empty directory)"
        return {"ok": True, "output": output}

    def _search_files(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query", ""))
        rel_path = str(args.get("path") or ".")
        glob_pat = args.get("glob")
        if not query:
            return {"ok": False, "output": "search_files requires a non-empty 'query'."}
        start = resolve_workspace_path(self.workspace_path, rel_path, full_control=self.full_control_mode)
        try:
            pattern = re.compile(query, re.IGNORECASE)
        except re.error:
            pattern = re.compile(re.escape(query), re.IGNORECASE)

        matches: list[str] = []
        max_matches = 80
        for dirpath, dirnames, filenames in os.walk(start):
            dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
            for fname in filenames:
                if glob_pat and not fnmatch.fnmatch(fname, str(glob_pat)):
                    continue
                fpath = Path(dirpath) / fname
                try:
                    if fpath.stat().st_size > 512_000:
                        continue
                    text = fpath.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                rel = display_path(self.workspace_path, fpath)
                for idx, line in enumerate(text.splitlines(), start=1):
                    if pattern.search(line):
                        matches.append(f"{rel}:{idx}: {line.strip()[:200]}")
                        if len(matches) >= max_matches:
                            break
                if len(matches) >= max_matches:
                    break
            if len(matches) >= max_matches:
                break

        if not matches:
            return {"ok": True, "output": f"No matches found for '{query}'."}
        note = "\n... [results truncated at 80 matches]" if len(matches) >= max_matches else ""
        return {"ok": True, "output": "\n".join(matches) + note}

    def _find_files(self, args: dict[str, Any]) -> dict[str, Any]:
        pattern = str(args.get("pattern", "")).strip()
        if not pattern:
            return {"ok": False, "output": "find_files requires a non-empty 'pattern' (e.g. '*.py')."}
        rel_path = str(args.get("path") or ".")
        max_results = max(1, min(int(args.get("max_results") or 60), 200))
        start = resolve_workspace_path(self.workspace_path, rel_path, full_control=self.full_control_mode)
        if not start.exists():
            return {"ok": False, "output": f"Directory not found: {rel_path}"}

        pat_low = pattern.lower()
        found: list[str] = []
        for dirpath, dirnames, filenames in os.walk(start):
            dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
            for fname in filenames:
                if fnmatch.fnmatch(fname.lower(), pat_low):
                    fpath = Path(dirpath) / fname
                    try:
                        st = fpath.stat()
                        size_kb = f"{st.st_size / 1024:.1f} KB" if st.st_size >= 1024 else f"{st.st_size} B"
                    except OSError:
                        size_kb = "?"
                    rel = display_path(self.workspace_path, fpath)
                    found.append(f"{rel} ({size_kb})")
                    if len(found) >= max_results:
                        break
            if len(found) >= max_results:
                break

        if not found:
            return {"ok": True, "output": f"No files matched '{pattern}' in {rel_path}."}
        note = f"\n... [truncated at {max_results} files]" if len(found) >= max_results else ""
        return {"ok": True, "output": "\n".join(found) + note, "count": len(found)}

    def _file_ops(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action", "")).strip().lower()
        src_raw = str(args.get("source", "")).strip()
        dst_raw = str(args.get("destination") or "").strip()
        if not src_raw:
            return {"ok": False, "output": "file_ops requires 'source'."}

        src = resolve_workspace_path(self.workspace_path, src_raw, full_control=self.full_control_mode)

        if action == "mkdir":
            src.mkdir(parents=True, exist_ok=True)
            return {"ok": True, "output": f"Created directory: {display_path(self.workspace_path, src)}"}

        if action == "stat":
            if not src.exists():
                return {"ok": False, "output": f"Path not found: {src_raw}"}
            st = src.stat()
            kind = "directory" if src.is_dir() else "file"
            info = {
                "path": display_path(self.workspace_path, src),
                "type": kind,
                "size_bytes": st.st_size,
                "modified_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
            }
            return {"ok": True, "output": json.dumps(info, indent=2), "stat": info}

        if action == "delete":
            if not src.exists():
                return {"ok": False, "output": f"Path not found: {src_raw}"}
            # Guard against deleting drive roots or the entire workspace root itself
            if src == Path(self.workspace_path).resolve() or src == src.anchor or len(src.parts) <= 2:
                return {"ok": False, "output": f"Refusing to delete protected root directory: {src}"}
            if src.is_dir():
                shutil.rmtree(src)
                return {"ok": True, "output": f"Deleted directory: {display_path(self.workspace_path, src)}"}
            src.unlink()
            return {"ok": True, "output": f"Deleted file: {display_path(self.workspace_path, src)}"}

        if action in {"copy", "move"}:
            if not src.exists():
                return {"ok": False, "output": f"Source not found: {src_raw}"}
            if not dst_raw:
                return {"ok": False, "output": f"file_ops '{action}' requires 'destination'."}
            dst = resolve_workspace_path(self.workspace_path, dst_raw, full_control=self.full_control_mode)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if action == "copy":
                if src.is_dir():
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                else:
                    shutil.copy2(src, dst)
                return {
                    "ok": True,
                    "output": f"Copied {display_path(self.workspace_path, src)} -> {display_path(self.workspace_path, dst)}",
                }
            shutil.move(str(src), str(dst))
            return {
                "ok": True,
                "output": f"Moved {display_path(self.workspace_path, src)} -> {display_path(self.workspace_path, dst)}",
            }

        return {"ok": False, "output": f"Unknown file_ops action: '{action}'."}

    def _git_tool(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action", "")).strip().lower()
        raw_cwd = args.get("cwd")
        cwd = (
            str(resolve_workspace_path(self.workspace_path, str(raw_cwd), full_control=self.full_control_mode))
            if raw_cwd
            else self.workspace_path
        )
        fpath = str(args.get("path") or "").strip()
        ref = str(args.get("ref") or "").strip()

        cmd: list[str]
        if action == "status":
            cmd = ["git", "status", "--short", "--branch"]
        elif action == "diff":
            cmd = ["git", "diff"]
            if ref:
                cmd.append(ref)
            if fpath:
                cmd.extend(["--", fpath])
        elif action == "log":
            count = max(1, min(int(args.get("count") or 15), 50))
            cmd = ["git", "log", f"-n{count}", "--oneline", "--decorate"]
            if fpath:
                cmd.extend(["--", fpath])
        elif action == "branch":
            cmd = ["git", "branch", "-vv"]
        elif action == "show":
            cmd = ["git", "show", "--stat", ref or "HEAD"]
        elif action == "stage":
            cmd = ["git", "add", fpath or "-A"]
        elif action == "commit":
            msg = str(args.get("message") or "").strip()
            if not msg:
                return {"ok": False, "output": "git_tool 'commit' requires a non-empty 'message'."}
            cmd = ["git", "commit", "-m", msg]
        elif action == "checkout":
            bname = str(args.get("branch_name") or "").strip()
            if not bname:
                return {"ok": False, "output": "git_tool 'checkout' requires 'branch_name'."}
            cmd = ["git", "checkout", "-b", bname] if args.get("create_branch") else ["git", "checkout", bname]
        elif action == "stash":
            msg = str(args.get("message") or "").strip()
            cmd = ["git", "stash", "push", "-m", msg] if msg else ["git", "stash", "push"]
        else:
            return {"ok": False, "output": f"Unknown git_tool action: '{action}'."}

        try:
            proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=25)
            combined = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
            if len(combined) > MAX_CMD_OUTPUT:
                combined = combined[:MAX_CMD_OUTPUT] + "\n... [output truncated]"
            res: dict[str, Any] = {
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "output": combined or "(no output)",
            }
            if action == "diff" and proc.returncode == 0 and combined:
                res["diff"] = combined[:16_000]
                res["path"] = fpath or "git diff"
            return res
        except Exception as exc:
            return {"ok": False, "output": f"git_tool failed: {exc}"}

    async def _run_python(
        self,
        args: dict[str, Any],
        *,
        on_chunk: Callable[[str], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        code = str(args.get("code", "")).strip()
        if not code:
            return {"ok": False, "output": "run_python requires non-empty 'code'."}

        ensure_data_dirs()
        scratch_dir = DATA_DIR / "scratch"
        scratch_dir.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex[:10]
        script_path = scratch_dir / f"py_{run_id}.py"
        plot_name = f"plot_{int(time.time())}_{run_id[:6]}.png"
        plot_path = SCREENSHOTS_DIR / plot_name
        script_path.write_text(code, encoding="utf-8")

        raw_cwd = args.get("cwd")
        cwd = (
            str(resolve_workspace_path(self.workspace_path, str(raw_cwd), full_control=self.full_control_mode))
            if raw_cwd
            else self.workspace_path
        )
        timeout = max(5, min(int(args.get("timeout_seconds") or 60), 300))

        env = dict(os.environ)
        env["PLOT_PATH"] = str(plot_path)
        env["MPLBACKEND"] = "Agg"

        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-u",
            str(script_path),
            cwd=cwd,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )

        chunks: list[str] = []
        total_chars = 0

        async def _read_stream() -> None:
            nonlocal total_chars
            assert proc.stdout is not None
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                text = raw.decode("utf-8", errors="replace")
                if total_chars < MAX_CMD_OUTPUT:
                    chunks.append(text)
                    total_chars += len(text)
                if on_chunk:
                    await on_chunk(text)

        try:
            await asyncio.wait_for(_read_stream(), timeout=timeout)
            await asyncio.wait_for(proc.wait(), timeout=5)
            body = "".join(chunks).strip()
            result: dict[str, Any] = {
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "output": f"Exit code: {proc.returncode}\n{body or '(no output)'}",
            }
            if plot_path.exists() and plot_path.stat().st_size > 0:
                result["url"] = f"/api/screenshots/{plot_name}"
                result["filename"] = plot_name
                result["file_path"] = str(plot_path)
                result["output"] += f"\n[Saved chart: {plot_name}]"
            return result
        except asyncio.TimeoutError:
            try:
                proc.kill()
                await proc.communicate()
            except Exception:
                pass
            return {"ok": False, "exit_code": -1, "output": f"Python execution timed out after {timeout}s."}
        finally:
            script_path.unlink(missing_ok=True)

    async def _run_command(
        self,
        args: dict[str, Any],
        *,
        on_chunk: Callable[[str], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        command = str(args.get("command", "")).strip()
        if not command:
            return {"ok": False, "output": "run_command requires a non-empty 'command'."}

        raw_cwd = args.get("cwd")
        if raw_cwd:
            cwd_path = resolve_workspace_path(self.workspace_path, str(raw_cwd), full_control=self.full_control_mode)
            cwd = str(cwd_path)
        else:
            cwd = self.workspace_path

        if bool(args.get("background", False)) and self.task_manager:
            task = await self.task_manager.start_task(command, cwd, title=args.get("title"))
            return {
                "ok": True,
                "output": f"Started background task {task['id']}: {task['title']}\nLog: {task['log_path']}",
                "task": task,
            }

        timeout = max(5, min(int(args.get("timeout_seconds") or 60), 300))
        return await run_streaming_command(command, cwd, timeout_seconds=timeout, on_chunk=on_chunk)

    async def _manage_task(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self.task_manager:
            return {"ok": False, "output": "Background task manager is unavailable."}
        action = str(args.get("action", "list")).lower()
        task_id = str(args.get("task_id") or "")
        if action == "list":
            tasks = self.task_manager.list_tasks()
            if not tasks:
                return {"ok": True, "output": "No background tasks running or recorded.", "tasks": []}
            lines = [f"- {t['id']} [{t['status']}] {t['title']} ({t['line_count']} lines)" for t in tasks]
            return {"ok": True, "output": "\n".join(lines), "tasks": tasks}
        if action == "status":
            t = self.task_manager.get_task(task_id)
            if not t:
                return {"ok": False, "output": f"Task '{task_id}' not found."}
            return {
                "ok": True,
                "output": f"Task {t['id']} [{t['status']}] (exit={t['exit_code']})\n{t['tail'] or '(no output yet)'}",
                "task": t,
            }
        if action == "send_input":
            return await self.task_manager.send_input(task_id, str(args.get("input", "")))
        if action == "kill":
            return await self.task_manager.kill_task(task_id)
        return {"ok": False, "output": f"Unknown manage_task action: {action}"}

    def _schedule_automation(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self.automation_manager:
            return {"ok": False, "output": "Automation scheduler is unavailable."}
        auto = self.automation_manager.create(
            name=str(args.get("name") or "Scheduled Task"),
            prompt=str(args.get("prompt") or ""),
            workspace_path=self.workspace_path,
            interval_minutes=int(args.get("interval_minutes") or 15),
            one_shot=bool(args.get("one_shot", False)),
        )
        return {
            "ok": True,
            "output": f"Scheduled automation '{auto['name']}' ({auto['id']}) every {auto['interval_minutes']} min.",
            "automation": auto,
        }

    async def _invoke_subagent(
        self,
        args: dict[str, Any],
        *,
        on_subagent: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        if not self.subagent_manager:
            return {"ok": False, "output": "Subagent manager is unavailable."}
        return await self.subagent_manager.invoke(
            parent_conversation_id=self.conversation_id,
            workspace_path=self.workspace_path,
            role=str(args.get("role") or "Research Subagent"),
            prompt=str(args.get("prompt") or ""),
            executor=self,
            all_tool_defs=self.all_tool_defs,
            model_override=str(args["model"]) if args.get("model") else None,
            read_only=bool(args.get("read_only", True)),
            on_update=on_subagent,
        )

    def _system_status(self) -> dict[str, Any]:
        st = pc_control.get_system_status()
        return {"ok": True, "output": json.dumps(st, indent=2), "status": st}

    def _list_processes(self, args: dict[str, Any]) -> dict[str, Any]:
        limit = int(args.get("limit") or 20)
        filt = args.get("filter_name")
        procs = pc_control.list_processes(limit=limit, filter_name=str(filt) if filt else None)
        lines = [f"{p['pid']:>6}  {p['memory_mb']:>7.1f} MB  {p['name']}" for p in procs]
        return {"ok": True, "output": "\n".join(lines) or "(no matching processes)", "processes": procs}

    def _kill_process(self, args: dict[str, Any]) -> dict[str, Any]:
        pid = int(args["pid"]) if args.get("pid") is not None else None
        name = str(args["name"]) if args.get("name") else None
        return pc_control.kill_process(pid=pid, name=name)

    def _list_windows(self) -> dict[str, Any]:
        wins = pc_control.list_windows()
        lines = [f"- {w['title']}" for w in wins]
        return {"ok": True, "output": "\n".join(lines) or "(no visible desktop windows)", "windows": wins}

    def _desktop_action(self, args: dict[str, Any]) -> dict[str, Any]:
        return pc_control.desktop_action(
            str(args.get("action", "")),
            x=int(args["x"]) if args.get("x") is not None else None,
            y=int(args["y"]) if args.get("y") is not None else None,
            text=str(args["text"]) if args.get("text") is not None else None,
            key=str(args["key"]) if args.get("key") is not None else None,
            target=str(args["target"]) if args.get("target") is not None else None,
            dy=int(args.get("dy") or 0),
        )

    def _update_steps(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_steps = args.get("steps") or []
        valid_statuses = {"pending", "in_progress", "done", "skipped", "failed"}
        cleaned: list[dict[str, str]] = []
        for item in raw_steps[:12]:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            status = str(item.get("status", "pending")).strip()
            if status not in valid_statuses:
                status = "pending"
            if title:
                cleaned.append({"title": title, "status": status})
        self.storage.update_conversation(self.conversation_id, steps=cleaned)
        return {
            "ok": True,
            "output": f"Updated task checklist ({len(cleaned)} steps).",
            "steps": cleaned,
        }

    def _update_focus(self, args: dict[str, Any]) -> dict[str, Any]:
        focus = str(args.get("focus", "")).strip()[:120]
        self.storage.update_conversation(self.conversation_id, focus=focus)
        return {"ok": True, "output": f"Focus updated: {focus}", "focus": focus}

    def _write_artifact(self, args: dict[str, Any]) -> dict[str, Any]:
        filename = str(args.get("filename", "artifact.md")).strip()
        content = str(args.get("content", ""))
        title = args.get("title")
        summary = str(args.get("summary") or "")
        artifact_type = str(args.get("artifact_type") or "document")
        request_feedback = bool(args.get("request_feedback", False))

        artifact = self.storage.save_artifact(
            self.conversation_id,
            filename,
            content,
            title=str(title) if title else None,
            summary=summary,
            artifact_type=artifact_type,
            request_feedback=request_feedback,
        )
        return {
            "ok": True,
            "output": (
                f"Saved artifact '{artifact['filename']}' ({len(content.splitlines())} lines)."
                + (" Awaiting user review/approval." if request_feedback else "")
            ),
            "artifact": artifact,
            "request_feedback": request_feedback,
        }

    def _memory_tool(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action", "list")).strip().lower()
        if action == "save":
            key = str(args.get("key") or "").strip()
            content = str(args.get("content") or "").strip()
            if not key or not content:
                return {"ok": False, "output": "memory 'save' requires non-empty 'key' and 'content'."}
            scope = str(args.get("scope") or "global")
            mem = self.storage.save_memory(key, content, scope=scope, workspace_path=self.workspace_path)
            return {"ok": True, "output": f"Saved {mem['scope']} memory '{mem['key']}'.", "memory": mem}
        if action in {"list", "search"}:
            q = str(args.get("query") or "") if action == "search" else None
            items = self.storage.list_memories(workspace_path=self.workspace_path, query=q)
            if not items:
                return {"ok": True, "output": "No memories found.", "memories": []}
            lines = [f"- [{m['scope']}] {m['key']}: {m['content']}" for m in items[:30]]
            return {"ok": True, "output": "\n".join(lines), "memories": items}
        if action == "delete":
            key = str(args.get("key") or "").strip()
            if not key:
                return {"ok": False, "output": "memory 'delete' requires 'key'."}
            ok = self.storage.delete_memory(key)
            return {"ok": ok, "output": f"Deleted memory '{key}'." if ok else f"Memory '{key}' not found."}
        return {"ok": False, "output": f"Unknown memory action: {action}"}

    def _clipboard_and_notify(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action", "")).strip().lower()
        if os.name != "nt":
            return {"ok": False, "output": "Clipboard & desktop notifications are Windows-only."}
        if action == "read_clipboard":
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            txt = (proc.stdout or "")[:12_000]
            return {"ok": proc.returncode == 0, "output": txt if txt.strip() else "(clipboard is empty)"}
        if action == "write_clipboard":
            text = str(args.get("text") or "")
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
                input=text,
                capture_output=True,
                text=True,
                timeout=5,
            )
            return {
                "ok": proc.returncode == 0,
                "output": f"Copied {len(text)} character(s) to Windows clipboard." if proc.returncode == 0 else proc.stderr,
            }
        if action == "notify":
            title = str(args.get("title") or "LocalGravity").replace("'", "''")[:80]
            body = str(args.get("text") or "Notification from LocalGravity").replace("'", "''")[:240]
            ps = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$n = New-Object System.Windows.Forms.NotifyIcon; "
                "$n.Icon = [System.Drawing.SystemIcons]::Information; "
                "$n.Visible = $true; "
                f"$n.ShowBalloonTip(5000, '{title}', '{body}', [System.Windows.Forms.ToolTipIcon]::Info); "
                "Start-Sleep -Milliseconds 1500; $n.Dispose()"
            )
            subprocess.Popen(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps])
            return {"ok": True, "output": f"Sent Windows notification: {title} — {body}"}
        return {"ok": False, "output": f"Unknown clipboard_and_notify action: {action}"}

    async def _ollama_gpu(self, args: dict[str, Any]) -> dict[str, Any]:
        import httpx

        action = str(args.get("action", "status")).strip().lower()
        settings = self.storage.get_settings()
        host = str(settings.get("ollama_host") or "http://127.0.0.1:11434").rstrip("/")
        model = str(args.get("model") or settings.get("model") or "").strip()

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(connect=3.0, read=15.0, write=5.0, pool=3.0)) as client:
                if action == "status":
                    ps = (await client.get(f"{host}/api/ps")).json().get("models") or []
                    if not ps:
                        return {"ok": True, "output": "No Ollama models currently loaded in VRAM (0 GB used)."}
                    lines = [
                        f"- {m.get('name')} | VRAM: {(m.get('size_vram') or 0) / (1024**3):.2f} GB | ctx: {m.get('context_length')}"
                        for m in ps
                    ]
                    return {"ok": True, "output": "Loaded Ollama models:\n" + "\n".join(lines), "models": ps}
                if action == "list":
                    tags = (await client.get(f"{host}/api/tags")).json().get("models") or []
                    lines = [f"- {m.get('name')} ({(m.get('size') or 0) / (1024**3):.1f} GB)" for m in tags]
                    return {"ok": True, "output": "\n".join(lines) or "(no installed models)", "models": tags}
                if action == "unload":
                    if not model:
                        return {"ok": False, "output": "ollama_gpu 'unload' requires 'model'."}
                    resp = await client.post(f"{host}/api/generate", json={"model": model, "keep_alive": 0})
                    if resp.status_code < 400:
                        return {"ok": True, "output": f"Unloaded '{model}' from GPU VRAM (keep_alive=0)."}
                    return {"ok": False, "output": f"Failed to unload '{model}': {resp.text[:300]}"}
                if action == "pull":
                    if not model:
                        return {"ok": False, "output": "ollama_gpu 'pull' requires 'model' (e.g. 'gemma4:12b')."}
                    if self.task_manager:
                        task = await self.task_manager.start_task(f"ollama pull {model}", self.workspace_path, title=f"Pull {model}")
                        return {"ok": True, "output": f"Started background pull for '{model}' (task {task['id']}).", "task": task}
                    return {"ok": False, "output": "Background task manager unavailable for pull."}
        except Exception as exc:
            return {"ok": False, "output": f"ollama_gpu failed: {exc}"}
        return {"ok": False, "output": f"Unknown ollama_gpu action: {action}"}

    async def _consult_cluster(self, args: dict[str, Any]) -> dict[str, Any]:
        from .lawrence_cluster import consult_cluster

        settings = self.storage.get_settings()
        host = str(settings.get("ollama_host") or "http://127.0.0.1:11434").rstrip("/")
        specialist = str(args.get("specialist") or "status").strip().lower()
        query = str(args.get("query") or "").strip()
        return await consult_cluster(specialist, query, ollama_host=host)
