"""End-to-end tests for LocalGravity auth, Tailscale, full-PC control tools, artifacts, and API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from fastapi.testclient import TestClient

from backend.agent import AgentRunner, ApprovalManager
from backend.auth import AuthManager
from backend.llm import LLMClient, StreamChunk, ThinkTagSplitter
from backend.server import create_app
from backend.storage import Storage
from backend.tools import ToolExecutor


class MockLLMClient(LLMClient):
    """Scripted streaming LLM simulating thinking, steps, artifact approval, and file editing."""

    def __init__(self, turns: list[list[StreamChunk]]) -> None:
        super().__init__()
        self._turns = list(turns)
        self.calls = 0

    async def supports_vision(self, settings: dict[str, Any]) -> bool:
        return False

    async def stream_chat(
        self,
        settings: dict[str, Any],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AsyncIterator[StreamChunk]:
        idx = min(self.calls, len(self._turns) - 1)
        self.calls += 1
        for chunk in self._turns[idx]:
            yield chunk


def test_think_tag_splitter() -> None:
    splitter = ThinkTagSplitter()
    chunks = []
    for piece in ["Hello <thi", "nk>internal", " reasoning</th", "ink> world!"]:
        chunks.extend(splitter.feed(piece))
    chunks.extend(splitter.flush())

    content = "".join(t for k, t in chunks if k == "content")
    thought = "".join(t for k, t in chunks if k == "thought")
    assert content == "Hello  world!"
    assert thought == "internal reasoning"


@pytest.mark.asyncio
async def test_workspace_tools_sandbox_vs_full_control(tmp_path: Path) -> None:
    store = Storage(db_path=tmp_path / "test.db", artifacts_dir=tmp_path / "artifacts")
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside-secret\n", encoding="utf-8")

    conv = store.create_conversation(str(ws))

    # Sandbox mode blocks traversal outside workspace
    ex_sandbox = ToolExecutor(store, conv["id"], str(ws), full_control_mode=False)
    res_bad = await ex_sandbox.execute("read_file", {"path": str(outside)})
    assert res_bad["ok"] is False
    assert "outside workspace" in res_bad["output"]

    # Full PC Control mode allows reading/editing anywhere on the computer
    ex_full = ToolExecutor(store, conv["id"], str(ws), full_control_mode=True)
    res_ok = await ex_full.execute("read_file", {"path": str(outside)})
    assert res_ok["ok"] is True
    assert "outside-secret" in res_ok["output"]

    # Write, edit, search
    res_w = await ex_full.execute("write_file", {"path": "hello.py", "content": "print('hi')\n"})
    assert res_w["ok"] is True
    assert "+print('hi')" in res_w["diff"]

    res_e = await ex_full.execute("edit_file", {"path": "hello.py", "target": "hi", "replacement": "hello"})
    assert res_e["ok"] is True
    assert "+print('hello')" in res_e["diff"]

    res_s = await ex_full.execute("search_files", {"query": "hello"})
    assert res_s["ok"] is True
    assert "hello.py:1:" in res_s["output"]

    # PC system telemetry & process listing tools
    res_sys = await ex_full.execute("system_status", {})
    assert res_sys["ok"] is True
    assert "ram_total_gb" in res_sys["status"]

    res_procs = await ex_full.execute("list_processes", {"limit": 5})
    assert res_procs["ok"] is True
    assert len(res_procs["processes"]) >= 1

    # Steps & artifact
    res_steps = await ex_full.execute(
        "update_steps",
        {"steps": [{"title": "Inspect files", "status": "done"}, {"title": "Run tests", "status": "in_progress"}]},
    )
    assert res_steps["ok"] is True
    assert len(store.get_conversation(conv["id"])["steps"]) == 2

    res_art = await ex_full.execute(
        "write_artifact",
        {
            "filename": "implementation_plan.md",
            "title": "Plan",
            "content": "# Plan\n\n> [!NOTE] Ready.\n",
            "artifact_type": "plan",
            "request_feedback": True,
        },
    )
    assert res_art["ok"] is True
    assert res_art["artifact"]["approval_status"] == "pending"


@pytest.mark.asyncio
async def test_agent_loop_with_steps_and_plan_approval(tmp_path: Path) -> None:
    store = Storage(db_path=tmp_path / "agent.db", artifacts_dir=tmp_path / "artifacts")
    ws = tmp_path / "ws"
    ws.mkdir()
    conv = store.create_conversation(str(ws))

    mock_llm = MockLLMClient(
        turns=[
            [
                StreamChunk(kind="thought", text="Planning the feature first."),
                StreamChunk(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "call_steps",
                            "type": "function",
                            "function": {
                                "name": "update_steps",
                                "arguments": json.dumps(
                                    {"steps": [{"title": "Draft plan", "status": "done"}, {"title": "Create file", "status": "pending"}]}
                                ),
                            },
                        },
                        {
                            "id": "call_plan",
                            "type": "function",
                            "function": {
                                "name": "write_artifact",
                                "arguments": json.dumps(
                                    {
                                        "filename": "implementation_plan.md",
                                        "title": "Implementation Plan",
                                        "artifact_type": "plan",
                                        "request_feedback": True,
                                        "content": "# Plan\n\n- Create `app.txt`\n",
                                    }
                                ),
                            },
                        },
                    ],
                ),
            ],
            [
                StreamChunk(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "call_write",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({"path": "app.txt", "content": "approved!\n"}),
                            },
                        }
                    ],
                )
            ],
            [
                StreamChunk(kind="content", text="All done! Created `app.txt`."),
                StreamChunk(kind="metrics", metrics={"prompt_tokens": 120, "completion_tokens": 12, "tokens_per_sec": 55.2}),
            ],
        ]
    )

    approvals = ApprovalManager()
    runner = AgentRunner(store, llm_client=mock_llm, approvals=approvals)
    events: list[dict[str, Any]] = []

    async for ev in runner.run_turn(conv["id"], "Create app.txt", plan_mode=True):
        events.append(ev)
        if ev["type"] == "approval_required" and ev["kind"] == "artifact":
            approvals.resolve(ev["approval_id"], {"approved": True, "comment": "Looks great"})

    event_types = [e["type"] for e in events]
    assert "steps" in event_types
    assert "artifact_updated" in event_types
    assert "approval_required" in event_types
    assert "done" in event_types
    assert (ws / "app.txt").read_text(encoding="utf-8") == "approved!\n"
    assert store.list_artifacts(conv["id"])[0]["approval_status"] == "approved"


def test_auth_and_tailscale_and_pc_remote_api(tmp_path: Path) -> None:
    store = Storage(db_path=tmp_path / "api.db", artifacts_dir=tmp_path / "artifacts")
    auth = AuthManager(auth_file=tmp_path / "auth.json")
    app = create_app(storage=store, auth_manager=auth)
    client = TestClient(app)

    # Public routes work without auth
    assert client.get("/").status_code == 200
    assert client.get("/manifest.json").status_code == 200
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/auth/status").json()["authenticated"] is False

    # Protected routes return 401 before login
    assert client.get("/api/pc/status").status_code == 401
    assert client.get("/api/conversations").status_code == 401

    # Wrong passcode rejected
    assert client.post("/api/auth/login", json={"passcode": "WRONG"}).status_code == 401

    # Correct passcode sets session cookie
    r_login = client.post("/api/auth/login", json={"passcode": auth.passcode})
    assert r_login.status_code == 200
    assert client.get("/api/auth/status").json()["authenticated"] is True

    # Tailscale discovery endpoint
    r_ts = client.get("/api/tailscale")
    assert r_ts.status_code == 200
    assert "https_serve_cmd" in r_ts.json()
    assert r_ts.json()["passcode"] == auth.passcode

    # PC Remote endpoints
    r_pc = client.get("/api/pc/status")
    assert r_pc.status_code == 200
    assert r_pc.json()["ram_total_gb"] > 0

    r_procs = client.get("/api/pc/processes", params={"limit": 5})
    assert r_procs.status_code == 200
    assert len(r_procs.json()) >= 1

    r_wins = client.get("/api/pc/windows")
    assert r_wins.status_code == 200
    assert isinstance(r_wins.json(), list)

    r_cur = client.get("/api/pc/cursor")
    assert r_cur.status_code == 200
    assert r_cur.json()["screen_width"] > 0 and r_cur.json()["screen_height"] > 0

    # Fast JPEG endpoint returns valid JPEG + dimension/cursor headers (or 503 if headless sandbox)
    r_jpg = client.get("/api/pc/screen.jpg", params={"w": 640, "q": 50})
    assert r_jpg.status_code in (200, 503)
    if r_jpg.status_code == 200:
        assert r_jpg.headers["content-type"].startswith("image/jpeg")
        assert int(r_jpg.headers["x-screen-width"]) > 0
        assert r_jpg.content[:2] == b"\xff\xd8"

    # Power control requires confirm=true
    assert client.post("/api/pc/power", json={"action": "lock", "confirm": False}).status_code == 400

    # Backbone / Gamepad passthrough API
    r_gp = client.get("/api/pc/gamepad/status")
    assert r_gp.status_code == 200
    assert "xinput_ready" in r_gp.json()

    r_gpm = client.post("/api/pc/gamepad/mode", json={"mode": "ds4"})
    assert r_gpm.status_code == 200
    assert r_gpm.json()["mode"] == "ds4"

    r_gpm2 = client.post("/api/pc/gamepad/mode", json={"mode": "desktop"})
    assert r_gpm2.status_code == 200
    assert r_gpm2.json()["mode"] == "desktop"

    r_gpu = client.post(
        "/api/pc/gamepad",
        json={"name": "Backbone One", "mode": "desktop", "buttons": 0, "lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "lt": 0.0, "rt": 0.0},
    )
    assert r_gpu.status_code == 200
    assert r_gpu.json()["ok"] is True

    r_gpd = client.post("/api/pc/gamepad/disconnect")
    assert r_gpd.status_code == 200
    assert r_gpd.json()["active"] is False

    # Workspace & conversations
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "demo.txt").write_text("hello", encoding="utf-8")
    r_conv = client.post("/api/conversations", json={"workspace_path": str(ws), "title": "Phone Control"})
    assert r_conv.status_code == 200
    conv_id = r_conv.json()["id"]

    r_tree = client.get("/api/workspace/tree", params={"workspace": str(ws)})
    assert r_tree.status_code == 200
    assert r_tree.json()["tree"][0]["name"] == "demo.txt"

    # Host Folder Explorer endpoints (/api/fs/browse & /api/fs/mkdir)
    r_mk = client.post("/api/fs/mkdir", json={"parent": str(ws), "name": "new_project"})
    assert r_mk.status_code == 200
    assert r_mk.json()["created"] is True
    assert client.post("/api/fs/mkdir", json={"parent": str(ws), "name": "../escape"}).status_code == 400

    r_br = client.get("/api/fs/browse", params={"path": str(ws)})
    assert r_br.status_code == 200
    br = r_br.json()
    assert any(f["name"] == "new_project" for f in br["folders"])
    assert len(br["drives"]) >= 1

    # Change passcode & verify old session stays valid via refreshed cookie
    r_chg = client.put("/api/auth/passcode", json={"new_passcode": "MY-PHONE-9060"})
    assert r_chg.status_code == 200
    assert auth.passcode == "MY-PHONE-9060"
    assert client.get("/api/pc/status").status_code == 200

    # Logout locks portal again
    client.post("/api/auth/logout")
    assert client.get("/api/pc/status").status_code == 401
    # Direct Bearer passcode works for automation/shortcuts
    assert client.delete(f"/api/conversations/{conv_id}", headers={"Authorization": "Bearer MY-PHONE-9060"}).status_code == 200


@pytest.mark.asyncio
async def test_multimodal_phone_upload_and_vision_routing(tmp_path: Path) -> None:
    import base64
    import io
    from PIL import Image
    from backend.llm import encode_image_for_llm

    store = Storage(db_path=tmp_path / "vis.db", artifacts_dir=tmp_path / "artifacts")
    auth = AuthManager(auth_file=tmp_path / "auth.json")
    ws = tmp_path / "ws"
    ws.mkdir()

    # Create a tiny valid PNG as a simulated phone photo
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color=(40, 120, 220)).save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    app = create_app(storage=store, auth_manager=auth)
    client = TestClient(app)
    client.post("/api/auth/login", json={"passcode": auth.passcode})

    # Upload phone photo via JSON base64 endpoint
    r_up = client.post("/api/uploads/image", json={"filename": "phone_cam.png", "data_url": data_url})
    assert r_up.status_code == 200
    up = r_up.json()
    assert up["ok"] is True
    assert up["url"].startswith("/api/uploads/")

    # Uploaded photo is retrievable
    r_get = client.get(up["url"])
    assert r_get.status_code == 200
    assert r_get.headers["content-type"].startswith("image/jpeg")

    # Verify vision-capable model receives image paths while text-only model degrades safely
    captured_msgs: list[list[dict[str, Any]]] = []

    class CapturingMockLLM(MockLLMClient):
        def __init__(self, vision: bool) -> None:
            super().__init__([[StreamChunk(kind="content", text="I see a blue rectangle!")]])
            self._vision = vision

        async def supports_vision(self, settings: dict[str, Any]) -> bool:
            return self._vision

        async def stream_chat(self, settings, messages, tools):
            captured_msgs.append(messages)
            async for ch in super().stream_chat(settings, messages, tools):
                yield ch

    img_file = tmp_path / "sample.png"
    img_file.write_bytes(buf.getvalue())
    encoded = encode_image_for_llm(img_file)
    assert encoded is not None and encoded[0] == "image/jpeg" and len(encoded[1]) > 20

    conv = store.create_conversation(str(ws))
    runner_v = AgentRunner(store, llm_client=CapturingMockLLM(vision=True))
    async for _ in runner_v.run_turn(
        conv["id"],
        "What is in this photo?",
        images=[{"url": up["url"], "filename": up["filename"], "file_path": str(img_file)}],
    ):
        pass
    assert any(m.get("images") == [str(img_file)] for m in captured_msgs[-1])

    # Text-only model must NOT receive raw images (prevents Ollama 400 errors)
    conv2 = store.create_conversation(str(ws))
    runner_t = AgentRunner(store, llm_client=CapturingMockLLM(vision=False))
    async for _ in runner_t.run_turn(
        conv2["id"],
        "What is in this photo?",
        images=[{"url": up["url"], "filename": up["filename"], "file_path": str(img_file)}],
    ):
        pass
    assert not any(m.get("images") for m in captured_msgs[-1])
    assert any("text-only" in (m.get("content") or "") for m in captured_msgs[-1] if m["role"] == "user")


@pytest.mark.asyncio
async def test_streaming_tasks_automations_web_subagents_and_mcp(tmp_path: Path) -> None:
    import asyncio
    import sys
    from backend.mcp_client import MCPManager
    from backend.subagents import SubagentManager
    from backend.tasks_sched import AutomationManager, BackgroundTaskManager, run_streaming_command
    from backend.web_tools import parse_ddg_html

    # 1. Foreground streaming command
    streamed: list[str] = []

    async def _on_chunk(txt: str) -> None:
        streamed.append(txt)

    res_cmd = await run_streaming_command("Write-Output 'stream-ok'", str(tmp_path), on_chunk=_on_chunk)
    assert res_cmd["ok"] is True
    assert "stream-ok" in "".join(streamed)

    # 2. Background Task Manager
    tm = BackgroundTaskManager(log_dir=tmp_path / "task_logs")
    task = await tm.start_task("Write-Output 'bg-hello'; Start-Sleep -Milliseconds 150", str(tmp_path), title="BG Test")
    assert task["id"].startswith("task-")
    for _ in range(25):
        cur = tm.get_task(task["id"])
        if cur and cur["status"] != "running":
            break
        await asyncio.sleep(0.1)
    final_t = tm.get_task(task["id"])
    assert final_t is not None and "bg-hello" in final_t["tail"]

    # 3. Scheduled Automations
    store = Storage(db_path=tmp_path / "auto.db", artifacts_dir=tmp_path / "artifacts")
    am = AutomationManager(store.db_path)
    created = am.create(name="Check GPU", prompt="Check status", workspace_path=str(tmp_path), interval_minutes=10)
    assert created["enabled"] is True

    async def _fake_runner(item: dict[str, Any]) -> str:
        return f"Ran {item['name']}"

    am.start_loop(_fake_runner)
    run_res = await am.run_now(created["id"])
    am.stop_loop()
    assert run_res["ok"] is True
    assert run_res["output"] == "Ran Check GPU"
    assert am.delete(created["id"]) is True

    # 4. DuckDuckGo HTML search parser
    sample_html = (
        '<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs">Example Docs</a>'
        '<a class="result__snippet">Fast local guide.</a>'
    )
    parsed = parse_ddg_html(sample_html)
    assert len(parsed) == 1
    assert parsed[0]["url"] == "https://example.com/docs"
    assert parsed[0]["title"] == "Example Docs"

    # 5. Subagent delegation & model routing
    sub_llm = MockLLMClient([[StreamChunk(kind="content", text="Subagent found 2 files.")]])
    sm = SubagentManager(store, sub_llm)
    conv = store.create_conversation(str(tmp_path))
    ex = ToolExecutor(store, conv["id"], str(tmp_path), subagent_manager=sm)
    sub_res = await ex.execute(
        "invoke_subagent",
        {"role": "Repo Scout", "prompt": "Summarize workspace", "model": "qwen3.5:9b", "read_only": True},
    )
    assert sub_res["ok"] is True
    assert "Subagent found 2 files." in sub_res["output"]
    assert sub_res["subagent"]["model"] == "qwen3.5:9b"

    # 6. Real stdio JSON-RPC 2.0 MCP server round-trip
    mcp_script = tmp_path / "fake_mcp.py"
    mcp_script.write_text(
        """
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "1.0"}}}
        print(json.dumps(resp), flush=True)
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "ping", "description": "Echo ping", "inputSchema": {"type": "object", "properties": {"msg": {"type": "string"}}}}]}}
        print(json.dumps(resp), flush=True)
    elif method == "tools/call":
        args = (msg.get("params") or {}).get("arguments") or {}
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": "pong:" + str(args.get("msg", ""))}]}}
        print(json.dumps(resp), flush=True)
""".strip(),
        encoding="utf-8",
    )
    mcp_mgr = MCPManager(config_path=tmp_path / "mcp.json")
    await mcp_mgr.upsert_server("echo", sys.executable, [str(mcp_script)])
    conn_res = await mcp_mgr.connect_server("echo")
    assert conn_res["ok"] is True
    assert "ping" in conn_res["tools"]
    oai_tools = await mcp_mgr.get_openai_tools()
    assert any(t["function"]["name"] == "mcp__echo__ping" for t in oai_tools)
    call_res = await mcp_mgr.call_tool("mcp__echo__ping", {"msg": "9060xt"})
    assert call_res["ok"] is True
    assert call_res["output"] == "pong:9060xt"
    await mcp_mgr.close_all()


@pytest.mark.asyncio
async def test_git_file_ops_find_files_and_python_scratchpad(tmp_path: Path) -> None:
    import subprocess

    store = Storage(db_path=tmp_path / "tools2.db", artifacts_dir=tmp_path / "artifacts")
    ws = tmp_path / "repo"
    ws.mkdir()
    conv = store.create_conversation(str(ws))
    ex = ToolExecutor(store, conv["id"], str(ws), full_control_mode=False)

    # 1. file_ops: mkdir, write, copy, move, stat, delete, and root-delete guard
    assert (await ex.execute("file_ops", {"action": "mkdir", "source": "src/utils"}))["ok"] is True
    (ws / "src" / "utils" / "math_helper.py").write_text("x = 1\n", encoding="utf-8")

    r_find = await ex.execute("find_files", {"pattern": "*.py"})
    assert r_find["ok"] is True
    assert "src/utils/math_helper.py" in r_find["output"]

    assert (await ex.execute("file_ops", {"action": "copy", "source": "src/utils/math_helper.py", "destination": "src/copy_helper.py"}))["ok"] is True
    assert (await ex.execute("file_ops", {"action": "move", "source": "src/copy_helper.py", "destination": "src/moved_helper.py"}))["ok"] is True
    r_stat = await ex.execute("file_ops", {"action": "stat", "source": "src/moved_helper.py"})
    assert r_stat["ok"] is True and r_stat["stat"]["type"] == "file"
    assert (await ex.execute("file_ops", {"action": "delete", "source": "src/moved_helper.py"}))["ok"] is True
    assert not (ws / "src" / "moved_helper.py").exists()
    # Workspace root deletion must be refused
    assert (await ex.execute("file_ops", {"action": "delete", "source": "."}))["ok"] is False

    # 2. git_tool: init, stage, commit, diff, log, status
    subprocess.run(["git", "init"], cwd=str(ws), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@local.dev"], cwd=str(ws), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "LocalGravity"], cwd=str(ws), check=True, capture_output=True)
    assert (await ex.execute("git_tool", {"action": "stage"}))["ok"] is True
    assert (await ex.execute("git_tool", {"action": "commit", "message": "init"}))["ok"] is True
    (ws / "src" / "utils" / "math_helper.py").write_text("x = 42\n", encoding="utf-8")

    r_diff = await ex.execute("git_tool", {"action": "diff"})
    assert r_diff["ok"] is True
    assert "+x = 42" in r_diff["diff"]
    r_log = await ex.execute("git_tool", {"action": "log", "count": 5})
    assert r_log["ok"] is True and "init" in r_log["output"]

    # 3. run_python: live stdout + inline chart generation to PLOT_PATH
    chunks: list[str] = []

    async def _on_chunk(c: str) -> None:
        chunks.append(c)

    py_code = (
        "import os\n"
        "from PIL import Image\n"
        "print('sum=', sum(range(10)))\n"
        "Image.new('RGB', (64, 48), (10, 180, 120)).save(os.environ['PLOT_PATH'])\n"
    )
    r_py = await ex.execute("run_python", {"code": py_code}, on_chunk=_on_chunk)
    assert r_py["ok"] is True
    assert "sum= 45" in "".join(chunks)
    assert r_py.get("url", "").startswith("/api/screenshots/plot_")
    if r_py.get("file_path"):
        Path(r_py["file_path"]).unlink(missing_ok=True)

    # 4. Approval rules sanity
    runner = AgentRunner(store)
    assert runner._needs_approval("file_ops", "ask_commands", {"action": "delete"}) is True
    assert runner._needs_approval("file_ops", "ask_commands", {"action": "stat"}) is False
    assert runner._needs_approval("git_tool", "ask_commands", {"action": "diff"}) is False
    assert runner._needs_approval("git_tool", "ask_all", {"action": "commit"}) is True
    assert runner._needs_approval("run_python", "ask_commands", {"code": "print(1)"}) is True


@pytest.mark.asyncio
async def test_memory_ask_question_tool_packs_and_compact(tmp_path: Path) -> None:
    from backend.tools import TOOL_DEFINITIONS, filter_tools_by_packs

    store = Storage(db_path=tmp_path / "mem.db", artifacts_dir=tmp_path / "artifacts")
    auth = AuthManager(auth_file=tmp_path / "auth.json")
    ws = tmp_path / "ws"
    ws.mkdir()
    conv = store.create_conversation(str(ws))

    # 1. Tool packs filtering
    lean = filter_tools_by_packs(
        TOOL_DEFINITIONS,
        {"coding": True, "pc_control": False, "web_subagents": False, "memory_ollama": False},
    )
    lean_names = {t["function"]["name"] for t in lean}
    assert "read_file" in lean_names and "ask_question" in lean_names
    assert "desktop_action" not in lean_names and "search_web" not in lean_names

    # 2. Memory tool save/search/delete + system prompt injection
    ex = ToolExecutor(store, conv["id"], str(ws))
    assert (await ex.execute("memory", {"action": "save", "key": "gpu", "content": "RX 9060 XT 16GB"}))["ok"] is True
    r_search = await ex.execute("memory", {"action": "search", "query": "9060"})
    assert r_search["ok"] is True and "RX 9060 XT 16GB" in r_search["output"]

    # 3. Interactive ask_question pause/resume loop
    mock_llm = MockLLMClient(
        turns=[
            [
                StreamChunk(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "call_q",
                            "type": "function",
                            "function": {
                                "name": "ask_question",
                                "arguments": json.dumps(
                                    {"questions": [{"question": "Which model?", "options": ["gemma4:12b", "qwen3:14b"]}]}
                                ),
                            },
                        }
                    ],
                )
            ],
            [StreamChunk(kind="content", text="Great, using gemma4:12b!")],
        ]
    )
    approvals = ApprovalManager()
    runner = AgentRunner(store, llm_client=mock_llm, approvals=approvals)
    seen_q = False
    final_reply = ""
    async for ev in runner.run_turn(conv["id"], "Pick a model for me"):
        if ev["type"] == "question_required":
            seen_q = True
            approvals.resolve(
                ev["approval_id"],
                {"approved": True, "answers": [{"question": "Which model?", "answer": "gemma4:12b"}]},
            )
        elif ev["type"] == "assistant_end":
            final_reply = (ev.get("message") or {}).get("content") or final_reply
    assert seen_q is True
    assert "gemma4:12b" in final_reply

    # 4. API endpoints: /api/memories & /api/conversations/{id}/compact
    app = create_app(
        storage=store,
        auth_manager=auth,
        llm_client=MockLLMClient([[StreamChunk(kind="content", text="- User chose gemma4:12b.")]]),
    )
    client = TestClient(app)
    client.post("/api/auth/login", json={"passcode": auth.passcode})

    assert client.post("/api/memories", json={"key": "phone", "content": "Moto G Stylus"}).status_code == 200
    mems = client.get("/api/memories").json()
    assert any(m["key"] == "phone" for m in mems)

    r_cmp = client.post(f"/api/conversations/{conv['id']}/compact")
    assert r_cmp.status_code == 200
    assert r_cmp.json()["compacted"] is True
    assert len(store.get_messages(conv["id"])) == 1
    assert "Compacted Session Summary" in store.get_messages(conv["id"])[0]["content"]




