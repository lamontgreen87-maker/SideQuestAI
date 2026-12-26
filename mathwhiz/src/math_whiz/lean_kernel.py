"""Real Lean 4 Formal Verification Kernel & Tactic Runner for Math Whiz.

Discovers the installed `lean` binary (`.elan/bin/lean.exe` or PATH), enforces strict
zero-`sorry` / zero-custom-`axiom` hygiene, typechecks candidate Lean 4 proofs via
`lean --stdin`, and evaluates candidate tactic scripts for DPO/SFT fine-tuning traces.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import queue
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import uuid
from typing import Any, Sequence

_FORBIDDEN_RE = re.compile(r"\b(sorry|admit|axiom|opaque|Lean\.ofReduceBool)\b")
_CACHED_STATUS: dict[str, Any] | None = None
_WORKSPACE_LEAN_PATH_LOCK = threading.Lock()
_WORKSPACE_LEAN_PATH_CACHE: dict[str, str] = {}
_MATHLIB_LEAN_LOCK = threading.Lock()
_LSP_WORKERS_LOCK = threading.Lock()
_LSP_POOLS: dict[str, list["_PersistentLeanLsp"]] = {}
_LSP_POOL_RR: dict[str, int] = {}
DEFAULT_LEAN_WORKSPACE = Path(__file__).resolve().parents[2] / "lean_workspace"


def _max_lsp_pool_size() -> int:
    try:
        return max(1, min(6, int(os.environ.get("MATH_WHIZ_LEAN_LSP_POOL", "2") or 2)))
    except Exception:
        return 2


def _acquire_lsp_worker(
    ws_key: str,
    ws_path: Path,
    lean_bin: str,
    cached_env: dict[str, str],
) -> "_PersistentLeanLsp":
    """Acquire an idle warm LSP worker from the workspace pool, expanding lazily on contention."""
    max_pool = _max_lsp_pool_size()
    with _LSP_WORKERS_LOCK:
        pool = _LSP_POOLS.setdefault(ws_key, [])
        for worker in pool:
            if worker._lock.acquire(blocking=False):
                return worker
        if len(pool) < max_pool:
            worker = _PersistentLeanLsp(ws_path, lean_bin, cached_env)
            worker._lock.acquire()
            pool.append(worker)
            return worker
        rr = _LSP_POOL_RR.get(ws_key, 0)
        worker = pool[rr % len(pool)]
        _LSP_POOL_RR[ws_key] = rr + 1
    worker._lock.acquire()
    return worker


def _split_leading_imports(lean_code: str) -> str:
    """Return canonical leading `import ...` block so LSP reuses snapshots for matching imports."""
    imps: list[str] = []
    for ln in (lean_code or "").splitlines():
        st = ln.strip()
        if not st or st.startswith("--"):
            continue
        if st.startswith("import "):
            imps.append(st)
        else:
            break
    return "\n".join(imps)


class _PersistentLeanLsp:
    """Single long-lived `lean --server` keeping Mathlib `.olean` snapshots hot in RAM."""

    def __init__(self, ws_path: Path, lean_bin: str, env: dict[str, str]) -> None:
        self.ws_path = ws_path
        self.lean_bin = lean_bin
        self.env = env
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._open_docs: dict[str, dict[str, Any]] = {}
        self._lru_headers: list[str] = []
        self._next_req_id = 1
        self._max_open_docs = 1

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        self._open_docs.clear()
        self._lru_headers.clear()
        if proc is not None:
            if sys.platform == "win32":
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True,
                        timeout=3.0,
                    )
                except Exception:
                    pass
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass

    def _send(self, obj: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        body = json.dumps(obj).encode("utf-8")
        frame = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
        self._proc.stdin.write(frame)
        self._proc.stdin.flush()

    def _reader_loop(self, proc: subprocess.Popen[bytes], q: queue.Queue[dict[str, Any] | None]) -> None:
        try:
            stdout = proc.stdout
            if stdout is None:
                return
            while True:
                headers: dict[str, str] = {}
                while True:
                    line = stdout.readline()
                    if not line:
                        return
                    s = line.decode("ascii", "replace").strip()
                    if not s:
                        break
                    if ":" in s:
                        k, v = s.split(":", 1)
                        headers[k.strip().lower()] = v.strip()
                length = int(headers.get("content-length") or 0)
                if length <= 0:
                    continue
                payload = stdout.read(length)
                if not payload or len(payload) < length:
                    return
                try:
                    q.put(json.loads(payload.decode("utf-8", "replace")))
                except Exception:
                    continue
        except Exception:
            pass
        finally:
            q.put(None)

    def _ensure_started(self, timeout_s: float) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            return True
        self.close()
        q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._q = q
        proc = subprocess.Popen(
            [self.lean_bin, "--server"],
            cwd=str(self.ws_path),
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._proc = proc
        self._reader_thread = threading.Thread(
            target=self._reader_loop, args=(proc, q), daemon=True
        )
        self._reader_thread.start()
        init_id = self._next_req_id
        self._next_req_id += 1
        self._send(
            {
                "jsonrpc": "2.0",
                "id": init_id,
                "method": "initialize",
                "params": {
                    "processId": os.getpid(),
                    "rootUri": self.ws_path.as_uri(),
                    "capabilities": {},
                },
            }
        )
        deadline = time.perf_counter() + min(15.0, max(5.0, timeout_s))
        while time.perf_counter() < deadline:
            rem = max(0.05, deadline - time.perf_counter())
            try:
                msg = q.get(timeout=min(0.5, rem))
            except queue.Empty:
                continue
            if msg is None:
                self.close()
                return False
            if msg.get("id") == init_id and "result" in msg:
                self._send({"jsonrpc": "2.0", "method": "initialized", "params": {}})
                return True
        self.close()
        return False

    def verify(
        self,
        lean_code: str,
        *,
        lean_ver: str | None,
        timeout_s: float,
        acquire_lock: bool = True,
    ) -> LeanVerifyResult | None:
        """Elaborate `lean_code` via persistent LSP server, returning None only on transport failure."""
        cm = self._lock if acquire_lock else contextlib.nullcontext()
        with cm:
            t0 = time.perf_counter()
            try:
                if not self._ensure_started(timeout_s):
                    return None
                hdr_key = _split_leading_imports(lean_code)
                doc = self._open_docs.get(hdr_key)
                if doc is None:
                    while len(self._lru_headers) >= self._max_open_docs:
                        oldest = self._lru_headers.pop(0)
                        old_doc = self._open_docs.pop(oldest, None)
                        if old_doc is not None:
                            self._send(
                                {
                                    "jsonrpc": "2.0",
                                    "method": "textDocument/didClose",
                                    "params": {"textDocument": {"uri": old_doc["uri"]}},
                                }
                            )
                    uri = (self.ws_path / f".mw_lsp_{uuid.uuid4().hex[:8]}.lean").as_uri()
                    ver = 1
                    self._open_docs[hdr_key] = {"uri": uri, "version": ver}
                    self._lru_headers.append(hdr_key)
                    self._send(
                        {
                            "jsonrpc": "2.0",
                            "method": "textDocument/didOpen",
                            "params": {
                                "textDocument": {
                                    "uri": uri,
                                    "languageId": "lean4",
                                    "version": ver,
                                    "text": lean_code,
                                }
                            },
                        }
                    )
                else:
                    if hdr_key in self._lru_headers:
                        self._lru_headers.remove(hdr_key)
                    self._lru_headers.append(hdr_key)
                    doc["version"] += 1
                    uri = doc["uri"]
                    ver = doc["version"]
                    self._send(
                        {
                            "jsonrpc": "2.0",
                            "method": "textDocument/didChange",
                            "params": {
                                "textDocument": {"uri": uri, "version": ver},
                                "contentChanges": [{"text": lean_code}],
                            },
                        }
                    )

                latest_diags: list[dict[str, Any]] = []
                saw_diag_for_ver = False
                done_progress = False
                timed_out = False
                cold_floor = (
                    100.0
                    if any(ln.strip() == "import Mathlib" for ln in hdr_key.splitlines())
                    else (65.0 if "import Mathlib" in hdr_key else float(timeout_s))
                )
                eff_timeout = max(float(timeout_s), cold_floor) if (doc is None and float(timeout_s) >= 15.0) else float(timeout_s)
                deadline = t0 + max(5.0, eff_timeout)
                while True:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        timed_out = True
                        break
                    wait_chunk = min((0.12 if saw_diag_for_ver else 0.35) if done_progress else 0.5, rem)
                    try:
                        msg = self._q.get(timeout=max(0.01, wait_chunk))
                    except queue.Empty:
                        if done_progress:
                            break
                        continue
                    if msg is None:
                        self.close()
                        return None
                    if msg.get("id") is not None and "method" in msg:
                        self._send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
                        continue
                    meth = msg.get("method")
                    params = msg.get("params") or {}
                    if meth == "textDocument/publishDiagnostics":
                        if params.get("uri") == uri and params.get("version") == ver:
                            latest_diags = list(params.get("diagnostics") or [])
                            saw_diag_for_ver = True
                    elif meth == "$/lean/fileProgress":
                        td = params.get("textDocument") or {}
                        if td.get("uri") == uri and td.get("version", ver) == ver and not params.get("processing"):
                            done_progress = True

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if timed_out:
                    self.close()
                    return LeanVerifyResult(
                        available=True,
                        ok=False,
                        sorry_free=True,
                        lean_version=lean_ver,
                        elapsed_ms=elapsed_ms,
                        stdout="",
                        stderr="Lean LSP verification timed out",
                        error_summary=f"Timed out after {timeout_s:.1f}s",
                    )

                err_lines: list[str] = []
                out_lines: list[str] = []
                uses_sorry = False
                for d in latest_diags:
                    sev = int(d.get("severity") or 1)
                    raw_msg = str(d.get("message") or "").strip()
                    rng = (d.get("range") or {}).get("start") or {}
                    ln_no = int(rng.get("line") or 0) + 1
                    col_no = int(rng.get("character") or 0) + 1
                    low_msg = raw_msg.lower()
                    if "declaration uses" in low_msg and "sorry" in low_msg:
                        uses_sorry = True
                    if sev == 1:
                        err_lines.append(f"<stdin>:{ln_no}:{col_no}: error: {raw_msg}")
                    elif sev == 2:
                        err_lines.append(f"<stdin>:{ln_no}:{col_no}: warning: {raw_msg}")
                    else:
                        out_lines.append(raw_msg)

                ok = (len(err_lines) == 0 or all(": error: " not in ln for ln in err_lines)) and (not uses_sorry)
                stdout = "\n".join(out_lines).strip()
                stderr = "\n".join(err_lines).strip()
                combined = f"{stdout}\n{stderr}".strip()
                summary: str | None = None
                if not ok:
                    if "failed to read file" in combined and ".olean" in combined:
                        self.close()
                        return None
                    cand_errs = [ln for ln in combined.splitlines() if "error:" in ln or "sorry" in ln]
                    summary = cand_errs[0] if cand_errs else (combined.splitlines()[0] if combined else "Lean LSP check failed")
                return LeanVerifyResult(
                    available=True,
                    ok=ok,
                    sorry_free=not uses_sorry,
                    lean_version=lean_ver,
                    elapsed_ms=elapsed_ms,
                    stdout=stdout,
                    stderr=stderr,
                    error_summary=summary,
                )
            except Exception:
                self.close()
                return None


def warmup_lean_kernel(
    workspace_dir: str | Path | None = None,
    *,
    imports: str = "import Mathlib.Tactic\n",
    timeout_s: float = 60.0,
) -> LeanVerifyResult:
    """Pre-warm the persistent Lean 4 LSP worker once before timed proof batches."""
    hdr = imports.strip() or "import Mathlib.Tactic"
    return verify_lean_proof(f"{hdr}\n\ntheorem _mw_warmup_trivial : (1 : Nat) + 1 = 2 := by decide\n", timeout_s=timeout_s, workspace_dir=workspace_dir)


def trim_lean_lsp_pool(*, keep: int = 1) -> int:
    """Close excess idle Lean 4 LSP server processes (keeping `keep` warm) to free commit memory."""
    keep_n = max(0, int(keep))
    to_close: list[_PersistentLeanLsp] = []
    with _LSP_WORKERS_LOCK:
        for ws_key, pool in list(_LSP_POOLS.items()):
            kept: list[_PersistentLeanLsp] = []
            for w in pool:
                if len(kept) < keep_n:
                    kept.append(w)
                    continue
                if w._lock.acquire(blocking=False):
                    try:
                        to_close.append(w)
                    finally:
                        w._lock.release()
                else:
                    kept.append(w)
            _LSP_POOLS[ws_key] = kept
    for w in to_close:
        w.close()
    return len(to_close)


def shutdown_lean_kernel() -> None:
    """Terminate all persistent Lean 4 LSP server processes cleanly on exit."""
    with _LSP_WORKERS_LOCK:
        workers = [w for pool in _LSP_POOLS.values() for w in pool]
        _LSP_POOLS.clear()
        _LSP_POOL_RR.clear()
    for w in workers:
        w.close()


atexit.register(shutdown_lean_kernel)


@dataclass(frozen=True)
class LeanVerifyResult:
    """Formal verification receipt returned by the local Lean 4 typechecker."""

    available: bool
    ok: bool
    sorry_free: bool
    lean_version: str | None
    elapsed_ms: float
    stdout: str
    stderr: str
    error_summary: str | None


def _find_tool(name: str) -> str | None:
    """Locate an installed Lean toolchain executable (e.g. lean, lake) across PATH and ~/.elan/bin."""
    hit = shutil.which(name)
    if hit:
        return hit
    home = Path.home()
    exe = f"{name}.exe" if os.name == "nt" else name
    candidates = [
        home / ".elan" / "bin" / exe,
        home / ".elan" / "bin" / name,
    ]
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "Microsoft" / "WinGet" / "Links" / exe)
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def find_lean_binary() -> str | None:
    """Locate the installed Lean 4 binary across PATH and default ~/.elan/bin locations."""
    return _find_tool("lean")


def find_lake_binary() -> str | None:
    """Locate the installed Lake build tool across PATH and ~/.elan/bin."""
    return _find_tool("lake")


def workspace_info(workspace_dir: str | Path = DEFAULT_LEAN_WORKSPACE) -> dict[str, Any]:
    """Inspect persistent Lake workspace (`MathWhizStd.olean` and optional `Mathlib`)."""
    ws = Path(workspace_dir)
    olean = ws / ".lake" / "build" / "lib" / "lean" / "MathWhizStd.olean"
    mathlib_dir = ws / ".lake" / "packages" / "mathlib"
    return {
        "workspace_dir": str(ws),
        "workspace_exists": ws.is_dir(),
        "workspace_ready": olean.is_file(),
        "mathlib_available": mathlib_dir.is_dir(),
    }


def get_lean_status(*, refresh: bool = False) -> dict[str, Any]:
    """Return cached installation status, version string, and Lake workspace readiness."""
    global _CACHED_STATUS
    if _CACHED_STATUS is not None and not refresh:
        return dict(_CACHED_STATUS)

    lean_bin = find_lean_binary()
    lake_bin = find_lake_binary()
    ws = workspace_info()
    if not lean_bin:
        _CACHED_STATUS = {
            "available": False,
            "path": None,
            "lake_path": lake_bin,
            "lake_available": bool(lake_bin),
            "version": None,
            **ws,
        }
        return dict(_CACHED_STATUS)

    version_str: str | None = None
    try:
        proc = subprocess.run(
            [lean_bin, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15.0,
            check=False,
        )
        if proc.returncode == 0:
            version_str = (proc.stdout or "").strip().splitlines()[0]
    except Exception:
        version_str = None

    status_obj = {
        "available": bool(version_str),
        "path": lean_bin,
        "lake_path": lake_bin,
        "lake_available": bool(lake_bin and ws["workspace_ready"]),
        "version": version_str,
        **ws,
    }
    # Never poison _CACHED_STATUS with available=False on transient cold-load --version timeouts
    if status_obj["available"]:
        _CACHED_STATUS = dict(status_obj)
    return status_obj


def _find_forbidden_construct(lean_code: str) -> str | None:
    """Reject placeholder proofs (`sorry`, `admit`) or custom axioms before invoking Lean."""
    # Ignore comments cleanly when scanning tokens
    stripped_lines = []
    for line in lean_code.splitlines():
        if "--" in line:
            line = line.split("--", 1)[0]
        stripped_lines.append(line)
    cleaned = "\n".join(stripped_lines)
    m = _FORBIDDEN_RE.search(cleaned)
    return m.group(1) if m else None


def _get_workspace_env(ws_path: Path, lake_bin: str) -> dict[str, str] | None:
    """Resolve and cache LEAN_PATH from Lake once per workspace to skip 3s+ lake-env startup overhead."""
    key = str(ws_path.resolve())
    with _WORKSPACE_LEAN_PATH_LOCK:
        cached = _WORKSPACE_LEAN_PATH_CACHE.get(key)
    if cached is not None:
        env = os.environ.copy()
        env["LEAN_PATH"] = cached
        return env
    try:
        proc = subprocess.run(
            [lake_bin, "env", sys.executable, "-c", "import os; print(os.environ.get('LEAN_PATH', ''))"],
            cwd=str(ws_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20.0,
            check=False,
        )
        lean_path = (proc.stdout or "").strip()
        if proc.returncode == 0 and lean_path:
            with _WORKSPACE_LEAN_PATH_LOCK:
                _WORKSPACE_LEAN_PATH_CACHE[key] = lean_path
            env = os.environ.copy()
            env["LEAN_PATH"] = lean_path
            return env
    except Exception:
        pass
    return None


def _run_lean_stdin(
    lean_code: str,
    *,
    lean_bin: str,
    lake_bin: str | None,
    lean_ver: str | None,
    timeout_s: float,
    workspace_dir: str | Path | None,
) -> LeanVerifyResult:
    needs_ws = ("import MathWhizStd" in lean_code) or ("import Mathlib" in lean_code)
    ws_path = Path(workspace_dir) if workspace_dir is not None else DEFAULT_LEAN_WORKSPACE
    use_ws = bool(needs_ws and lake_bin and (ws_path / ".lake" / "build" / "lib" / "lean" / "MathWhizStd.olean").is_file())
    effective_timeout = max(float(timeout_s), 45.0) if "import Mathlib" in lean_code else float(timeout_s)

    cmd: list[str]
    cwd_arg: str | None = None
    env_arg: dict[str, str] | None = None
    if use_ws and lake_bin:
        cached_env = _get_workspace_env(ws_path, lake_bin)
        if cached_env is not None and not os.environ.get("MATH_WHIZ_DISABLE_LEAN_LSP"):
            ws_key = str(ws_path.resolve())
            worker = _acquire_lsp_worker(ws_key, ws_path, lean_bin, cached_env)
            try:
                lsp_res = worker.verify(
                    lean_code,
                    lean_ver=lean_ver,
                    timeout_s=effective_timeout,
                    acquire_lock=False,
                )
            finally:
                worker._lock.release()
            if lsp_res is not None:
                return lsp_res
        if cached_env is not None:
            cmd = [lean_bin, "--stdin"]
            env_arg = cached_env
            cwd_arg = str(ws_path)
        else:
            cmd = [lake_bin, "env", lean_bin, "--stdin"]
            cwd_arg = str(ws_path)
    else:
        cmd = [lean_bin, "--stdin"]

    t0 = time.perf_counter()
    guard = _MATHLIB_LEAN_LOCK if "import Mathlib" in lean_code else contextlib.nullcontext()
    try:
        with guard:
            proc = subprocess.run(
                cmd,
                input=lean_code,
                cwd=cwd_arg,
                env=env_arg,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=effective_timeout,
                check=False,
            )
    except subprocess.TimeoutExpired:
        return LeanVerifyResult(
            available=True,
            ok=False,
            sorry_free=True,
            lean_version=lean_ver,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            stdout="",
            stderr="Lean verification timed out",
            error_summary=f"Timed out after {effective_timeout:.1f}s",
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    combined = f"{out}\n{err}".strip()
    uses_sorry = ("declaration uses" in combined.lower() and "sorry" in combined.lower()) or "uses 'sorry'" in combined
    has_err = proc.returncode != 0 or "error:" in combined
    ok = (not has_err) and (not uses_sorry)

    summary: str | None = None
    if not ok:
        err_lines = [ln for ln in combined.splitlines() if "error:" in ln or "sorry" in ln]
        summary = err_lines[0] if err_lines else (combined.splitlines()[0] if combined else f"Lean exit code {proc.returncode}")

    return LeanVerifyResult(
        available=True,
        ok=ok,
        sorry_free=not uses_sorry,
        lean_version=lean_ver,
        elapsed_ms=elapsed_ms,
        stdout=out,
        stderr=err,
        error_summary=summary,
    )


def verify_lean_proof(
    lean_code: str,
    *,
    timeout_s: float = 10.0,
    workspace_dir: str | Path | None = None,
) -> LeanVerifyResult:
    """Compile and typecheck Lean 4 code (`--stdin` or workspace cached `LEAN_PATH` for `MathWhizStd`/`Mathlib`)."""
    status = get_lean_status()
    lean_bin = status.get("path")
    lake_bin = status.get("lake_path")
    lean_ver = status.get("version")
    if not status.get("available") or not lean_bin:
        return LeanVerifyResult(
            available=False,
            ok=False,
            sorry_free=False,
            lean_version=None,
            elapsed_ms=0.0,
            stdout="",
            stderr="",
            error_summary="Lean 4 binary not found on system",
        )

    bad = _find_forbidden_construct(lean_code)
    if bad is not None:
        return LeanVerifyResult(
            available=True,
            ok=False,
            sorry_free=False,
            lean_version=lean_ver,
            elapsed_ms=0.0,
            stdout="",
            stderr="",
            error_summary=f"Rejected unsafe proof construct: '{bad}'",
        )

    return _run_lean_stdin(
        lean_code,
        lean_bin=lean_bin,
        lake_bin=lake_bin,
        lean_ver=lean_ver,
        timeout_s=timeout_s,
        workspace_dir=workspace_dir,
    )


def _has_real_lean_error(res: LeanVerifyResult) -> bool:
    """Return True when a LeanVerifyResult contains a compiler error rather than just a sorry warning."""
    return ": error: " in (res.stderr or "") or (
        res.error_summary is not None and "error:" in (res.error_summary or "")
    )


def verify_lean_declaration_header(
    lean_code: str,
    *,
    timeout_s: float = 45.0,
    workspace_dir: str | Path | None = None,
) -> LeanVerifyResult:
    """Typecheck a `:= by sorry` conjecture header in Lean 4 without treating `sorry` warning as failure."""
    status = get_lean_status()
    lean_bin = status.get("path")
    lake_bin = status.get("lake_path")
    lean_ver = status.get("version")
    if not status.get("available") or not lean_bin:
        return LeanVerifyResult(
            available=False,
            ok=False,
            sorry_free=False,
            lean_version=None,
            elapsed_ms=0.0,
            stdout="",
            stderr="",
            error_summary="Lean 4 binary not found on system",
        )
    if re.search(r"\b(admit|axiom|opaque|Lean\.ofReduceBool)\b", lean_code or ""):
        return LeanVerifyResult(
            available=True,
            ok=False,
            sorry_free=False,
            lean_version=lean_ver,
            elapsed_ms=0.0,
            stdout="",
            stderr="",
            error_summary="Rejected unsafe declaration construct",
        )
    res = _run_lean_stdin(
        lean_code,
        lean_bin=lean_bin,
        lake_bin=lake_bin,
        lean_ver=lean_ver,
        timeout_s=timeout_s,
        workspace_dir=workspace_dir,
    )
    has_real_error = _has_real_lean_error(res)
    return LeanVerifyResult(
        available=res.available,
        ok=(res.ok or (not res.sorry_free and not has_real_error)),
        sorry_free=res.sorry_free,
        lean_version=res.lean_version,
        elapsed_ms=res.elapsed_ms,
        stdout=res.stdout,
        stderr=res.stderr,
        error_summary=res.error_summary if has_real_error else None,
    )


def verify_lean_proofs_grouped(
    entries: Sequence[tuple[str, Sequence[str], str]],
    *,
    timeout_s: float = 60.0,
    workspace_dir: str | Path | None = None,
    allow_sorry: bool = False,
) -> dict[str, LeanVerifyResult]:
    """Verify multiple isolated Lean 4 snippets sharing common imports inside one Lean pass, falling back on errors.

    Each entry is ``(key, imports, body_without_imports)``. When ``allow_sorry=True``, checks declaration
    typechecking cleanly via ``verify_lean_declaration_header`` semantics and binary-bisects bad entries.
    """
    if not entries:
        return {}
    single_fn = verify_lean_declaration_header if allow_sorry else verify_lean_proof
    if len(entries) == 1:
        k, imps, body = entries[0]
        full = ("\n".join(imps) + "\n\n" if imps else "") + body
        return {k: single_fn(full, timeout_s=timeout_s, workspace_dir=workspace_dir)}

    all_imps: list[str] = []
    seen_imps: set[str] = set()
    bodies: list[tuple[str, Sequence[str], str]] = []
    results: dict[str, LeanVerifyResult] = {}
    for idx, (k, imps, body) in enumerate(entries):
        full_single = ("\n".join(imps) + "\n\n" if imps else "") + body
        bad = (
            re.search(r"\b(admit|axiom|opaque|Lean\.ofReduceBool)\b", full_single)
            if allow_sorry
            else _find_forbidden_construct(full_single)
        )
        if bad is not None:
            results[k] = single_fn(full_single, timeout_s=timeout_s, workspace_dir=workspace_dir)
            continue
        for imp in imps:
            if imp not in seen_imps:
                seen_imps.add(imp)
                all_imps.append(imp)
        bodies.append((k, imps, f"namespace WhizBatch_{idx}\n{body.strip()}\nend WhizBatch_{idx}"))

    if not bodies:
        return results

    combined_src = ("\n".join(all_imps) + "\n\n" if all_imps else "") + "\n\n".join(b for _, _, b in bodies) + "\n"
    batch_res = single_fn(combined_src, timeout_s=timeout_s, workspace_dir=workspace_dir)
    if batch_res.ok:
        per_ms = round(batch_res.elapsed_ms / max(1, len(bodies)), 2)
        for k, _, _ in bodies:
            results[k] = LeanVerifyResult(
                available=batch_res.available,
                ok=True,
                sorry_free=batch_res.sorry_free if allow_sorry else True,
                lean_version=batch_res.lean_version,
                elapsed_ms=per_ms,
                stdout=batch_res.stdout,
                stderr=batch_res.stderr,
                error_summary=None,
            )
        return results

    # Binary bisection isolates failing theorems cleanly in O(log N) Lean runs instead of O(N)
    pending = [(k, imps, body) for k, imps, body in entries if k not in results]
    if len(pending) >= 4:
        mid = len(pending) // 2
        results.update(
            verify_lean_proofs_grouped(
                pending[:mid],
                timeout_s=timeout_s,
                workspace_dir=workspace_dir,
                allow_sorry=allow_sorry,
            )
        )
        results.update(
            verify_lean_proofs_grouped(
                pending[mid:],
                timeout_s=timeout_s,
                workspace_dir=workspace_dir,
                allow_sorry=allow_sorry,
            )
        )
        return results

    for k, imps, body in pending:
        full_single = ("\n".join(imps) + "\n\n" if imps else "") + body
        results[k] = single_fn(full_single, timeout_s=timeout_s, workspace_dir=workspace_dir)
    return results


def try_lean_tactics(
    preamble_and_header: str,
    candidate_tactics: Sequence[tuple[str, str]],
    *,
    timeout_s: float = 8.0,
) -> tuple[bool, str | None, str | None, list[tuple[str, str]], LeanVerifyResult | None]:
    """Try candidate Lean 4 tactic scripts, returning winning script plus failing rejects for DPO."""
    rejected: list[tuple[str, str]] = []
    last_res: LeanVerifyResult | None = None
    for label, tactic_body in candidate_tactics:
        full_src = f"{preamble_and_header.rstrip()}\n{tactic_body}\n"
        res = verify_lean_proof(full_src, timeout_s=timeout_s)
        last_res = res
        if not res.available:
            return False, None, None, rejected, res
        if res.ok:
            return True, label, full_src, rejected, res
        rejected.append((label, res.error_summary or "tactic failed"))
    return False, None, None, rejected, last_res
