"""Model Context Protocol (MCP) stdio JSON-RPC client manager for external tool servers."""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any

from .config import DATA_DIR, ensure_data_dirs

MCP_CONFIG_FILE = DATA_DIR / "mcp_servers.json"


def _safe_ident(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name.strip())[:40] or "server"


class StdioMCPConnection:
    """Minimal async JSON-RPC 2.0 stdio client for standard MCP servers."""

    def __init__(self, name: str, command: str, args: list[str], env: dict[str, str] | None = None) -> None:
        self.name = name
        self.command = command
        self.args = args
        self.env = env or {}
        self.proc: asyncio.subprocess.Process | None = None
        self.tools: list[dict[str, Any]] = []
        self._req_id = 0
        self._lock = asyncio.Lock()

    async def connect(self) -> list[dict[str, Any]]:
        if self.proc and self.proc.returncode is None:
            return self.tools

        full_env = dict(os.environ)
        full_env.update({str(k): str(v) for k, v in self.env.items()})
        self.proc = await asyncio.create_subprocess_exec(
            self.command,
            *self.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=full_env,
        )

        await self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "LocalGravity", "version": "0.3.0"},
            },
            timeout=12.0,
        )
        await self._notify("notifications/initialized", {})
        resp = await self._request("tools/list", {}, timeout=10.0)
        self.tools = resp.get("tools") or []
        return self.tools

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.proc or self.proc.returncode is not None:
            await self.connect()
        resp = await self._request(
            "tools/call",
            {"name": tool_name, "arguments": arguments},
            timeout=45.0,
        )
        content_blocks = resp.get("content") or []
        texts: list[str] = []
        for blk in content_blocks:
            if isinstance(blk, dict):
                if blk.get("type") == "text":
                    texts.append(str(blk.get("text") or ""))
                else:
                    texts.append(json.dumps(blk))
            else:
                texts.append(str(blk))
        is_err = bool(resp.get("isError"))
        return {"ok": not is_err, "output": "\n".join(texts).strip() or "(empty MCP tool output)"}

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        if not self.proc or not self.proc.stdin:
            return
        msg = json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n"
        self.proc.stdin.write(msg.encode("utf-8"))
        await self.proc.stdin.drain()

    async def _request(self, method: str, params: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
        async with self._lock:
            if not self.proc or not self.proc.stdin or not self.proc.stdout:
                raise RuntimeError(f"MCP server '{self.name}' is not running.")
            self._req_id += 1
            rid = self._req_id
            payload = json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}) + "\n"
            self.proc.stdin.write(payload.encode("utf-8"))
            await self.proc.stdin.drain()

            async def _wait_reply() -> dict[str, Any]:
                assert self.proc is not None and self.proc.stdout is not None
                while True:
                    line = await self.proc.stdout.readline()
                    if not line:
                        err_out = ""
                        if self.proc.stderr:
                            try:
                                err_out = (await asyncio.wait_for(self.proc.stderr.read(2000), timeout=0.5)).decode(
                                    "utf-8", errors="replace"
                                )
                            except Exception:
                                pass
                        raise RuntimeError(f"MCP server '{self.name}' closed connection. {err_out.strip()}")
                    text = line.decode("utf-8", errors="replace").strip()
                    if not text or not text.startswith("{"):
                        continue
                    try:
                        data = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if data.get("id") == rid:
                        if "error" in data and data["error"]:
                            raise RuntimeError(f"MCP error: {data['error']}")
                        return data.get("result") or {}

            return await asyncio.wait_for(_wait_reply(), timeout=timeout)

    async def close(self) -> None:
        if self.proc and self.proc.returncode is None:
            try:
                self.proc.terminate()
                await asyncio.wait_for(self.proc.wait(), timeout=2.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.proc = None


class MCPManager:
    """Manages persisted MCP server definitions, lazy connections, and OpenAI tool bridging."""

    def __init__(self, config_path: Path | None = None) -> None:
        ensure_data_dirs()
        self.config_path = config_path or MCP_CONFIG_FILE
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self._servers: dict[str, dict[str, Any]] = self._load()
        self._conns: dict[str, StdioMCPConnection] = {}
        self._tool_map: dict[str, tuple[str, str]] = {}  # full_name -> (server_name, tool_name)

    def _load(self) -> dict[str, dict[str, Any]]:
        if self.config_path.exists():
            try:
                data = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {}

    def _save(self) -> None:
        self.config_path.write_text(json.dumps(self._servers, indent=2), encoding="utf-8")

    def list_servers(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name, cfg in self._servers.items():
            conn = self._conns.get(name)
            connected = bool(conn and conn.proc and conn.proc.returncode is None)
            out.append(
                {
                    "name": name,
                    "command": cfg.get("command", ""),
                    "args": cfg.get("args") or [],
                    "env": cfg.get("env") or {},
                    "enabled": bool(cfg.get("enabled", True)),
                    "connected": connected,
                    "tools": [t.get("name", "") for t in (conn.tools if conn else [])],
                }
            )
        return out

    async def upsert_server(
        self,
        name: str,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        enabled: bool = True,
    ) -> dict[str, Any]:
        safe = _safe_ident(name)
        if safe in self._conns:
            await self._conns[safe].close()
            del self._conns[safe]
        self._servers[safe] = {
            "command": command.strip(),
            "args": list(args or []),
            "env": dict(env or {}),
            "enabled": bool(enabled),
        }
        self._save()
        return {"name": safe, **self._servers[safe]}

    async def delete_server(self, name: str) -> bool:
        if name in self._conns:
            await self._conns[name].close()
            del self._conns[name]
        removed = self._servers.pop(name, None) is not None
        if removed:
            self._save()
        return removed

    async def connect_server(self, name: str) -> dict[str, Any]:
        cfg = self._servers.get(name)
        if not cfg:
            return {"ok": False, "output": f"MCP server '{name}' not found."}
        if name in self._conns:
            await self._conns[name].close()
        conn = StdioMCPConnection(name, cfg["command"], cfg.get("args") or [], cfg.get("env") or {})
        try:
            tools = await conn.connect()
            self._conns[name] = conn
            self._rebuild_tool_map()
            return {
                "ok": True,
                "name": name,
                "tools": [t.get("name", "") for t in tools],
                "count": len(tools),
            }
        except Exception as exc:
            await conn.close()
            return {"ok": False, "name": name, "output": f"Failed to connect: {exc}"}

    def _rebuild_tool_map(self) -> None:
        self._tool_map.clear()
        for sname, conn in self._conns.items():
            for tool in conn.tools:
                tname = str(tool.get("name") or "")
                if not tname:
                    continue
                full = f"mcp__{_safe_ident(sname)}__{_safe_ident(tname)}"
                self._tool_map[full] = (sname, tname)

    async def get_openai_tools(self) -> list[dict[str, Any]]:
        """Connect any enabled servers lazily and return OpenAI-compatible tool definitions."""
        for name, cfg in list(self._servers.items()):
            if not cfg.get("enabled", True):
                continue
            conn = self._conns.get(name)
            if not conn or not conn.proc or conn.proc.returncode is not None:
                await self.connect_server(name)

        self._rebuild_tool_map()
        defs: list[dict[str, Any]] = []
        for full_name, (sname, tname) in self._tool_map.items():
            conn = self._conns.get(sname)
            if not conn:
                continue
            raw_tool = next((t for t in conn.tools if t.get("name") == tname), None)
            if not raw_tool:
                continue
            schema = raw_tool.get("inputSchema") or {"type": "object", "properties": {}}
            defs.append(
                {
                    "type": "function",
                    "function": {
                        "name": full_name,
                        "description": f"[MCP:{sname}] {raw_tool.get('description') or tname}",
                        "parameters": schema,
                    },
                }
            )
        return defs

    def has_tool(self, full_name: str) -> bool:
        return full_name in self._tool_map

    async def call_tool(self, full_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        target = self._tool_map.get(full_name)
        if not target:
            return {"ok": False, "output": f"MCP tool '{full_name}' is not connected."}
        sname, tname = target
        conn = self._conns.get(sname)
        if not conn:
            return {"ok": False, "output": f"MCP server '{sname}' is disconnected."}
        try:
            return await conn.call_tool(tname, arguments)
        except Exception as exc:
            return {"ok": False, "output": f"MCP tool '{full_name}' error: {exc}"}

    async def close_all(self) -> None:
        for conn in list(self._conns.values()):
            await conn.close()
        self._conns.clear()
        self._tool_map.clear()
