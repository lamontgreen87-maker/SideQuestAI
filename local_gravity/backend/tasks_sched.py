"""Live streaming command runner, background task manager, and scheduled automations."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from .config import DATA_DIR, ensure_data_dirs

TASKS_LOG_DIR = DATA_DIR / "tasks"
MAX_RING_LINES = 600


async def run_streaming_command(
    command: str,
    cwd: str,
    *,
    timeout_seconds: int = 60,
    on_chunk: Callable[[str], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    """Run a foreground shell command while streaming output chunks live."""
    timeout = max(5, min(int(timeout_seconds or 60), 300))
    if os.name == "nt":
        shell_cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command", command]
    else:
        shell_cmd = ["bash", "-lc", command]

    proc = await asyncio.create_subprocess_exec(
        *shell_cmd,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )

    chunks: list[str] = []
    total_chars = 0
    max_chars = 28_000

    async def _read_stream() -> None:
        nonlocal total_chars
        assert proc.stdout is not None
        while True:
            line_bytes = await proc.stdout.readline()
            if not line_bytes:
                break
            text = line_bytes.decode("utf-8", errors="replace")
            if total_chars < max_chars:
                chunks.append(text)
                total_chars += len(text)
            if on_chunk:
                await on_chunk(text)

    try:
        await asyncio.wait_for(_read_stream(), timeout=timeout)
        await asyncio.wait_for(proc.wait(), timeout=5)
        body = "".join(chunks).strip()
        if total_chars >= max_chars:
            body += "\n... [output truncated]"
        return {
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "output": f"Exit code: {proc.returncode}\n{body or '(no output)'}",
        }
    except asyncio.TimeoutError:
        try:
            proc.kill()
            await proc.communicate()
        except Exception:
            pass
        body = "".join(chunks).strip()
        return {
            "ok": False,
            "exit_code": -1,
            "output": f"Command timed out after {timeout}s.\n{body}",
        }


@dataclass
class ManagedTask:
    id: str
    title: str
    command: str
    cwd: str
    status: str = "running"  # running | done | failed | killed
    exit_code: int | None = None
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    log_path: str = ""
    lines: list[str] = field(default_factory=list)
    _proc: asyncio.subprocess.Process | None = field(default=None, repr=False)
    _reader_task: asyncio.Task[None] | None = field(default=None, repr=False)

    def to_dict(self, include_tail: int = 40) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "command": self.command,
            "cwd": self.cwd,
            "status": self.status,
            "exit_code": self.exit_code,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "log_path": self.log_path,
            "tail": "".join(self.lines[-include_tail:]),
            "line_count": len(self.lines),
        }


class BackgroundTaskManager:
    """Manages long-running background shell tasks (training jobs, dev servers, builds)."""

    def __init__(self, log_dir: Path | None = None) -> None:
        ensure_data_dirs()
        self.log_dir = log_dir or TASKS_LOG_DIR
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._tasks: dict[str, ManagedTask] = {}

    async def start_task(self, command: str, cwd: str, title: str | None = None) -> dict[str, Any]:
        task_id = f"task-{uuid.uuid4().hex[:8]}"
        log_file = self.log_dir / f"{task_id}.log"
        display_title = (title or command.strip())[:70]

        if os.name == "nt":
            shell_cmd = ["powershell", "-NoProfile", "-Command", command]
        else:
            shell_cmd = ["bash", "-lc", command]

        proc = await asyncio.create_subprocess_exec(
            *shell_cmd,
            cwd=cwd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )

        mt = ManagedTask(
            id=task_id,
            title=display_title,
            command=command,
            cwd=cwd,
            log_path=str(log_file),
            _proc=proc,
        )
        self._tasks[task_id] = mt
        mt._reader_task = asyncio.create_task(self._pump_output(mt, log_file))
        return mt.to_dict()

    async def _pump_output(self, mt: ManagedTask, log_file: Path) -> None:
        assert mt._proc is not None and mt._proc.stdout is not None
        try:
            with log_file.open("w", encoding="utf-8", errors="replace") as fh:
                while True:
                    raw = await mt._proc.stdout.readline()
                    if not raw:
                        break
                    line = raw.decode("utf-8", errors="replace")
                    fh.write(line)
                    fh.flush()
                    mt.lines.append(line)
                    if len(mt.lines) > MAX_RING_LINES:
                        mt.lines = mt.lines[-MAX_RING_LINES:]
            rc = await mt._proc.wait()
            mt.exit_code = rc
            if mt.status == "running":
                mt.status = "done" if rc == 0 else "failed"
        except Exception as exc:
            mt.lines.append(f"\n[Task error: {exc}]\n")
            mt.status = "failed"
        finally:
            mt.ended_at = time.time()

    def list_tasks(self) -> list[dict[str, Any]]:
        ordered = sorted(self._tasks.values(), key=lambda t: t.started_at, reverse=True)
        return [t.to_dict(include_tail=30) for t in ordered[:30]]

    def get_task(self, task_id: str, tail_lines: int = 120) -> dict[str, Any] | None:
        mt = self._tasks.get(task_id)
        return mt.to_dict(include_tail=tail_lines) if mt else None

    async def send_input(self, task_id: str, text: str) -> dict[str, Any]:
        mt = self._tasks.get(task_id)
        if not mt or mt.status != "running" or not mt._proc or not mt._proc.stdin:
            return {"ok": False, "output": f"Task '{task_id}' is not running."}
        data = text if text.endswith("\n") else text + "\n"
        mt._proc.stdin.write(data.encode("utf-8"))
        await mt._proc.stdin.drain()
        return {"ok": True, "output": f"Sent input to {task_id}."}

    async def kill_task(self, task_id: str) -> dict[str, Any]:
        mt = self._tasks.get(task_id)
        if not mt:
            return {"ok": False, "output": f"Task '{task_id}' not found."}
        if mt._proc and mt.status == "running":
            mt.status = "killed"
            try:
                mt._proc.kill()
            except Exception:
                pass
        return {"ok": True, "output": f"Killed task {task_id}."}


class AutomationManager:
    """SQLite-persisted recurring/one-shot scheduled AI automations."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._init_table()
        self._loop_task: asyncio.Task[None] | None = None
        self._runner_cb: Callable[[dict[str, Any]], Awaitable[str]] | None = None

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_table(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS automations (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    workspace_path TEXT NOT NULL,
                    interval_minutes INTEGER NOT NULL DEFAULT 15,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    one_shot INTEGER NOT NULL DEFAULT 0,
                    last_run_at REAL,
                    next_run_at REAL NOT NULL,
                    last_status TEXT NOT NULL DEFAULT 'idle',
                    last_output TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def create(
        self,
        *,
        name: str,
        prompt: str,
        workspace_path: str,
        interval_minutes: int = 15,
        one_shot: bool = False,
    ) -> dict[str, Any]:
        aid = f"auto-{uuid.uuid4().hex[:8]}"
        now = time.time()
        interval = max(1, min(int(interval_minutes or 15), 10080))
        next_run = now + interval * 60
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO automations(
                    id, name, prompt, workspace_path, interval_minutes,
                    enabled, one_shot, next_run_at, created_at
                ) VALUES(?, ?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (aid, name.strip(), prompt.strip(), workspace_path, interval, int(one_shot), next_run, now),
            )
            conn.commit()
        return self.get(aid)  # type: ignore[return-value]

    def list_all(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM automations ORDER BY created_at DESC").fetchall()
        return [self._row(r) for r in rows]

    def get(self, aid: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM automations WHERE id = ?", (aid,)).fetchone()
        return self._row(row) if row else None

    def set_enabled(self, aid: str, enabled: bool) -> dict[str, Any] | None:
        now = time.time()
        item = self.get(aid)
        if not item:
            return None
        next_run = now + item["interval_minutes"] * 60 if enabled else item["next_run_at"]
        with self._conn() as conn:
            conn.execute(
                "UPDATE automations SET enabled = ?, next_run_at = ? WHERE id = ?",
                (int(enabled), next_run, aid),
            )
            conn.commit()
        return self.get(aid)

    def delete(self, aid: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM automations WHERE id = ?", (aid,))
            conn.commit()
            return cur.rowcount > 0

    def _record_result(self, aid: str, status: str, output: str, disable: bool = False) -> None:
        now = time.time()
        item = self.get(aid)
        if not item:
            return
        next_run = now + item["interval_minutes"] * 60
        enabled = 0 if disable else item["enabled"]
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE automations
                SET last_run_at = ?, next_run_at = ?, last_status = ?, last_output = ?, enabled = ?
                WHERE id = ?
                """,
                (now, next_run, status, output[:4000], int(enabled), aid),
            )
            conn.commit()

    def _row(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": r["id"],
            "name": r["name"],
            "prompt": r["prompt"],
            "workspace_path": r["workspace_path"],
            "interval_minutes": r["interval_minutes"],
            "enabled": bool(r["enabled"]),
            "one_shot": bool(r["one_shot"]),
            "last_run_at": r["last_run_at"],
            "next_run_at": r["next_run_at"],
            "last_status": r["last_status"],
            "last_output": r["last_output"],
            "created_at": r["created_at"],
        }

    def start_loop(self, runner_cb: Callable[[dict[str, Any]], Awaitable[str]]) -> None:
        self._runner_cb = runner_cb
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._tick_loop())

    def stop_loop(self) -> None:
        if self._loop_task and not self._loop_task.done():
            self._loop_task.cancel()

    async def run_now(self, aid: str) -> dict[str, Any]:
        item = self.get(aid)
        if not item:
            return {"ok": False, "output": "Automation not found."}
        if not self._runner_cb:
            return {"ok": False, "output": "Scheduler runner not initialized."}
        self._record_result(aid, "running", "Running…")
        try:
            summary = await self._runner_cb(item)
            self._record_result(aid, "done", summary, disable=item["one_shot"])
            return {"ok": True, "output": summary, "automation": self.get(aid)}
        except Exception as exc:
            self._record_result(aid, "failed", str(exc))
            return {"ok": False, "output": str(exc), "automation": self.get(aid)}

    async def _tick_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(15)
                now = time.time()
                for item in self.list_all():
                    if item["enabled"] and item["last_status"] != "running" and now >= item["next_run_at"]:
                        asyncio.create_task(self.run_now(item["id"]))
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(15)
