"""SQLite persistence layer for conversations, messages, steps, artifacts, and settings."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .config import ARTIFACTS_DIR, DB_PATH, DEFAULT_SETTINGS, ensure_data_dirs


class Storage:
    def __init__(self, db_path: Path | None = None, artifacts_dir: Path | None = None) -> None:
        ensure_data_dirs()
        self.db_path = db_path or DB_PATH
        self.artifacts_dir = artifacts_dir or ARTIFACTS_DIR
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    workspace_path TEXT NOT NULL,
                    focus TEXT NOT NULL DEFAULT '',
                    steps_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL DEFAULT '',
                    thought TEXT NOT NULL DEFAULT '',
                    tool_calls_json TEXT NOT NULL DEFAULT '[]',
                    tool_call_id TEXT,
                    tool_name TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv
                    ON messages(conversation_id, created_at);

                CREATE TABLE IF NOT EXISTS artifacts (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    artifact_type TEXT NOT NULL DEFAULT 'document',
                    request_feedback INTEGER NOT NULL DEFAULT 0,
                    approval_status TEXT NOT NULL DEFAULT 'none',
                    file_path TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(conversation_id, filename),
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    scope TEXT NOT NULL DEFAULT 'global',
                    workspace_path TEXT NOT NULL DEFAULT '',
                    key TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(scope, workspace_path, key)
                );
                """
            )

    # ---- Settings ----

    def get_settings(self) -> dict[str, Any]:
        merged = dict(DEFAULT_SETTINGS)
        with self._conn() as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
            for row in rows:
                try:
                    merged[row["key"]] = json.loads(row["value"])
                except json.JSONDecodeError:
                    merged[row["key"]] = row["value"]
        return merged

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self._conn() as conn:
            for key, value in updates.items():
                conn.execute(
                    "INSERT INTO settings(key, value) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, json.dumps(value)),
                )
        return self.get_settings()

    # ---- Conversations ----

    def create_conversation(self, workspace_path: str, title: str = "New Conversation") -> dict[str, Any]:
        conv_id = str(uuid.uuid4())
        now = time.time()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO conversations(id, title, workspace_path, focus, steps_json, created_at, updated_at)
                VALUES(?, ?, ?, '', '[]', ?, ?)
                """,
                (conv_id, title, str(Path(workspace_path).resolve()), now, now),
            )
        return self.get_conversation(conv_id)  # type: ignore[return-value]

    def list_conversations(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM conversations ORDER BY updated_at DESC"
            ).fetchall()
        return [self._row_to_conv(r) for r in rows]

    def get_conversation(self, conv_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (conv_id,)
            ).fetchone()
        return self._row_to_conv(row) if row else None

    def update_conversation(
        self,
        conv_id: str,
        *,
        title: str | None = None,
        workspace_path: str | None = None,
        focus: str | None = None,
        steps: list[dict[str, str]] | None = None,
    ) -> dict[str, Any] | None:
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [time.time()]
        if title is not None:
            fields.append("title = ?")
            values.append(title)
        if workspace_path is not None:
            fields.append("workspace_path = ?")
            values.append(str(Path(workspace_path).resolve()))
        if focus is not None:
            fields.append("focus = ?")
            values.append(focus)
        if steps is not None:
            fields.append("steps_json = ?")
            values.append(json.dumps(steps))
        values.append(conv_id)
        with self._conn() as conn:
            conn.execute(
                f"UPDATE conversations SET {', '.join(fields)} WHERE id = ?",
                values,
            )
        return self.get_conversation(conv_id)

    def delete_conversation(self, conv_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            return cur.rowcount > 0

    def _row_to_conv(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "title": row["title"],
            "workspace_path": row["workspace_path"],
            "focus": row["focus"],
            "steps": json.loads(row["steps_json"] or "[]"),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    # ---- Messages ----

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str = "",
        *,
        thought: str = "",
        tool_calls: list[dict[str, Any]] | None = None,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        msg_id = str(uuid.uuid4())
        now = time.time()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO messages(
                    id, conversation_id, role, content, thought,
                    tool_calls_json, tool_call_id, tool_name, metadata_json, created_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    conversation_id,
                    role,
                    content,
                    thought,
                    json.dumps(tool_calls or []),
                    tool_call_id,
                    tool_name,
                    json.dumps(metadata or {}),
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
        return {
            "id": msg_id,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "thought": thought,
            "tool_calls": tool_calls or [],
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
            "metadata": metadata or {},
            "created_at": now,
        }

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "conversation_id": r["conversation_id"],
                "role": r["role"],
                "content": r["content"],
                "thought": r["thought"],
                "tool_calls": json.loads(r["tool_calls_json"] or "[]"),
                "tool_call_id": r["tool_call_id"],
                "tool_name": r["tool_name"],
                "metadata": json.loads(r["metadata_json"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # ---- Artifacts ----

    def save_artifact(
        self,
        conversation_id: str,
        filename: str,
        content: str,
        *,
        title: str | None = None,
        summary: str = "",
        artifact_type: str = "document",
        request_feedback: bool = False,
    ) -> dict[str, Any]:
        safe_name = Path(filename).name
        if not safe_name.endswith(".md"):
            safe_name = f"{safe_name}.md"
        conv_dir = self.artifacts_dir / conversation_id
        conv_dir.mkdir(parents=True, exist_ok=True)
        file_path = conv_dir / safe_name
        file_path.write_text(content, encoding="utf-8")

        display_title = title or safe_name.replace("_", " ").replace(".md", "").title()
        approval_status = "pending" if request_feedback else "none"
        now = time.time()

        with self._conn() as conn:
            existing = conn.execute(
                "SELECT id, created_at FROM artifacts WHERE conversation_id = ? AND filename = ?",
                (conversation_id, safe_name),
            ).fetchone()
            if existing:
                art_id = existing["id"]
                conn.execute(
                    """
                    UPDATE artifacts
                    SET title = ?, summary = ?, artifact_type = ?, request_feedback = ?,
                        approval_status = ?, file_path = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        display_title,
                        summary,
                        artifact_type,
                        int(request_feedback),
                        approval_status,
                        str(file_path),
                        now,
                        art_id,
                    ),
                )
            else:
                art_id = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO artifacts(
                        id, conversation_id, filename, title, summary,
                        artifact_type, request_feedback, approval_status,
                        file_path, created_at, updated_at
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        art_id,
                        conversation_id,
                        safe_name,
                        display_title,
                        summary,
                        artifact_type,
                        int(request_feedback),
                        approval_status,
                        str(file_path),
                        now,
                        now,
                    ),
                )
        return self.get_artifact(art_id)  # type: ignore[return-value]

    def set_artifact_approval(self, artifact_id: str, status: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE artifacts SET approval_status = ?, updated_at = ? WHERE id = ?",
                (status, time.time(), artifact_id),
            )
        return self.get_artifact(artifact_id)

    def list_artifacts(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM artifacts WHERE conversation_id = ? ORDER BY updated_at DESC",
                (conversation_id,),
            ).fetchall()
        return [self._row_to_artifact(r) for r in rows]

    def get_artifact(self, artifact_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM artifacts WHERE id = ?", (artifact_id,)
            ).fetchone()
        return self._row_to_artifact(row) if row else None

    def _row_to_artifact(self, row: sqlite3.Row) -> dict[str, Any]:
        file_path = Path(row["file_path"])
        content = file_path.read_text(encoding="utf-8") if file_path.exists() else ""
        return {
            "id": row["id"],
            "conversation_id": row["conversation_id"],
            "filename": row["filename"],
            "title": row["title"],
            "summary": row["summary"],
            "artifact_type": row["artifact_type"],
            "request_feedback": bool(row["request_feedback"]),
            "approval_status": row["approval_status"],
            "file_path": str(file_path),
            "content": content,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    # ---- Persistent Memories ----

    def save_memory(
        self,
        key: str,
        content: str,
        *,
        scope: str = "global",
        workspace_path: str = "",
    ) -> dict[str, Any]:
        clean_scope = "workspace" if scope == "workspace" else "global"
        ws = str(Path(workspace_path).resolve()) if (clean_scope == "workspace" and workspace_path) else ""
        clean_key = key.strip()[:80]
        now = time.time()
        with self._conn() as conn:
            existing = conn.execute(
                "SELECT id FROM memories WHERE scope = ? AND workspace_path = ? AND key = ?",
                (clean_scope, ws, clean_key),
            ).fetchone()
            if existing:
                mid = existing["id"]
                conn.execute(
                    "UPDATE memories SET content = ?, updated_at = ? WHERE id = ?",
                    (content.strip(), now, mid),
                )
            else:
                mid = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO memories(id, scope, workspace_path, key, content, created_at, updated_at)
                    VALUES(?, ?, ?, ?, ?, ?, ?)
                    """,
                    (mid, clean_scope, ws, clean_key, content.strip(), now, now),
                )
        return self.get_memory(mid)  # type: ignore[return-value]

    def get_memory(self, mem_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
        return dict(row) if row else None

    def list_memories(self, workspace_path: str | None = None, query: str | None = None) -> list[dict[str, Any]]:
        ws = str(Path(workspace_path).resolve()) if workspace_path else ""
        with self._conn() as conn:
            if workspace_path:
                rows = conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE scope = 'global' OR (scope = 'workspace' AND workspace_path = ?)
                    ORDER BY updated_at DESC
                    """,
                    (ws,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM memories ORDER BY updated_at DESC").fetchall()
        items = [dict(r) for r in rows]
        if query:
            q = query.strip().lower()
            items = [m for m in items if q in m["key"].lower() or q in m["content"].lower()]
        return items

    def delete_memory(self, key_or_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM memories WHERE id = ? OR key = ?", (key_or_id, key_or_id))
            return cur.rowcount > 0

    def compact_messages(self, conversation_id: str, summary_text: str) -> dict[str, Any]:
        """Replace older messages in a conversation with a concise compacted handoff summary."""
        now = time.time()
        with self._conn() as conn:
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
        return self.add_message(
            conversation_id,
            "assistant",
            f"### Compacted Session Summary\n\n{summary_text.strip()}",
            metadata={"compacted": True, "compacted_at": now},
        )
