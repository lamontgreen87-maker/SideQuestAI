"""Multi-week windowless autonomous watchdog & reboot-persistent runner for Math Whiz.

Enforces singleton execution via a Windows named Mutex, loads `.env`, prepends
`~/.elan/bin` to `PATH`, rotates `data/server.log` above 20 MB, and runs
`python -m math_whiz.cli web` with `CREATE_NO_WINDOW`, restarting automatically
after unexpected exits.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import datetime as dt
import hashlib
import json
import os
import sqlite3
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ERROR_ALREADY_EXISTS = 183
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


def _log(log_path: Path, msg: str) -> None:
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", errors="replace") as fh:
        fh.write(f"[{stamp}] {msg}\n")


def _rotate_if_large(log_path: Path, max_bytes: int = 20 * 1024 * 1024) -> None:
    try:
        if log_path.is_file() and log_path.stat().st_size > max_bytes:
            prev = log_path.with_suffix(log_path.suffix + ".prev")
            if prev.exists():
                prev.unlink()
            log_path.replace(prev)
    except Exception:
        pass


def _is_port_listening(port: int) -> bool:
    for addr in ("127.0.0.1", "localhost"):
        try:
            with socket.create_connection((addr, port), timeout=0.6):
                return True
        except OSError:
            continue
    return False


def _load_dotenv(env_path: Path) -> None:
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ[k.strip()] = v.strip().strip('"').strip("'")


def _ensure_local_ollama(log_path: Path) -> None:
    """Start headless Ollama API server if MATH_WHIZ_LLM_URL points to local 11434 and is down."""
    llm_url = os.environ.get("MATH_WHIZ_LLM_URL", "").lower()
    if "11434" not in llm_url or ("127.0.0.1" not in llm_url and "localhost" not in llm_url):
        return
    if _is_port_listening(11434):
        return
    ol_exe = Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"
    if not ol_exe.is_file():
        return
    ol_log = ROOT_DIR / "data" / "ollama.log"
    ol_log.parent.mkdir(parents=True, exist_ok=True)
    detached = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    with ol_log.open("a", encoding="utf-8", errors="replace") as ofh:
        subprocess.Popen(
            [str(ol_exe), "serve"],
            cwd=str(ROOT_DIR),
            stdout=ofh,
            stderr=subprocess.STDOUT,
            creationflags=(CREATE_NO_WINDOW | detached) if os.name == "nt" else 0,
        )
    for _ in range(12):
        if _is_port_listening(11434):
            _log(log_path, "Started headless local Ollama daemon on 127.0.0.1:11434.")
            return
        time.sleep(0.5)
    _log(log_path, "Warning: started Ollama daemon but port 11434 did not open within 6s.")


def _resolve_console_python() -> str:
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        cand = exe.with_name("python.exe")
        if cand.is_file():
            return str(cand)
    return str(exe)


def _bind_kill_on_close_job(proc: subprocess.Popen[bytes]) -> Any:
    """Attach `proc` to a Windows Job Object so closing the watchdog terminates all descendants."""
    if os.name != "nt":
        return None
    try:
        k32 = ctypes.windll.kernel32
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None

        class _BASIC(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class _IO(ctypes.Structure):
            _fields_ = [(f"f{i}", ctypes.c_uint64) for i in range(6)]

        class _EXTENDED(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BASIC),
                ("IoInfo", _IO),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = _EXTENDED()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok_set = k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        ok_assign = k32.AssignProcessToJobObject(job, int(proc._handle)) if ok_set else 0
        if not (ok_set and ok_assign):
            k32.CloseHandle(job)
            return None
        return job
    except Exception:
        return None


def _kill_process_tree(pid: int) -> None:
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(int(pid))], capture_output=True, timeout=6.0)
            return
        except Exception:
            pass
    try:
        os.kill(int(pid), 9)
    except Exception:
        pass


def _cleanup_orphaned_spawn_zombies(log_path: Path) -> int:
    """Terminate dead-parent `--multiprocessing-fork` Python processes left by past abrupt exits."""
    if os.name != "nt":
        return 0
    try:
        ps = (
            "Get-CimInstance Win32_Process | "
            "Select-Object ProcessId, ParentProcessId, Name, CommandLine | "
            "ConvertTo-Json -Compress"
        )
        raw = subprocess.check_output(
            ["powershell.exe", "-NoProfile", "-InputFormat", "None", "-Command", ps],
            stdin=subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW,
            text=True,
            timeout=10.0,
        )
        procs = json.loads(raw)
        if isinstance(procs, dict):
            procs = [procs]
        alive = {int(p["ProcessId"]) for p in procs if p.get("ProcessId")}
        zombies = [
            int(p["ProcessId"])
            for p in procs
            if str(p.get("Name") or "").lower() == "python.exe"
            and "--multiprocessing-fork" in str(p.get("CommandLine") or "")
            and int(p.get("ParentProcessId") or 0) not in alive
        ]
        for zpid in zombies:
            subprocess.run(["taskkill", "/F", "/PID", str(zpid)], capture_output=True, creationflags=CREATE_NO_WINDOW, timeout=3.0)
        if zombies:
            _log(log_path, f"Cleaned up {len(zombies)} orphaned multiprocessing zombie(s): {zombies}")
        return len(zombies)
    except Exception:
        return 0


def _probe_ui_health(port: int, timeout_s: float = 8.0) -> bool:
    base = f"http://127.0.0.1:{int(port)}"
    for path in ("/api/health", "/api/alerts?limit=1"):
        try:
            with urllib.request.urlopen(f"{base}{path}", timeout=timeout_s) as resp:
                code = int(getattr(resp, "status", 200))
                if 200 <= code < 500 and code != 404:
                    return True
                if code != 404:
                    return False
        except urllib.error.HTTPError as he:
            if he.code == 404 and path == "/api/health":
                continue
            return False
        except Exception:
            return False
    return False


def _collect_recovery_peers(db_path: Path) -> tuple[list[str], str]:
    """Read configured peer URLs and shared token using stdlib only for crash recovery."""
    tok = str(os.environ.get("MATH_WHIZ_PEER_TOKEN") or os.environ.get("MATH_WHIZ_TOKEN") or "").strip()
    peers: list[str] = []
    for raw in str(os.environ.get("MATH_WHIZ_PEER_URL") or "").replace(";", ",").split(","):
        u = raw.strip().rstrip("/")
        if u and u not in peers:
            peers.append(u)
    if db_path.is_file():
        try:
            con = sqlite3.connect(str(db_path), timeout=5.0)
            try:
                for key in ("peer_sync_config", "peer_sync_status", "peer_makeup_status"):
                    row = con.execute("SELECT value_json FROM app_settings WHERE key = ?", (key,)).fetchone()
                    if not row or not row[0]:
                        continue
                    obj = json.loads(row[0])
                    if not isinstance(obj, dict):
                        continue
                    if key == "peer_sync_config" and obj.get("token") and not tok:
                        tok = str(obj["token"]).strip()
                    for cand in list(obj.get("peers") or []) if isinstance(obj.get("peers"), list) else list((obj.get("peers") or {}).keys()):
                        u = str(cand or "").strip().rstrip("/")
                        if u and u not in peers:
                            peers.append(u)
            finally:
                con.close()
        except Exception:
            pass
    return peers, tok


def _recover_makeup_before_boot(log_path: Path, db_path: Path | None = None) -> int:
    """Self-heal missing/partial synced modules from a healthy peer after an unexpected boot crash."""
    peers, tok = _collect_recovery_peers(db_path if db_path is not None else (ROOT_DIR / "data" / "math_whiz.db"))
    if not peers:
        return 0
    hdrs = {"Authorization": f"Bearer {tok}"} if tok else {}
    fixed = 0
    for purl in peers:
        try:
            req = urllib.request.Request(f"{purl}/api/peer/makeup", headers=hdrs)
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                man = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue
        for fmeta in man.get("files") or []:
            rel = str(fmeta.get("path") or "").replace("\\", "/").lstrip("/")
            if not rel or ".." in rel or ":" in rel:
                continue
            if not (rel == "pyproject.toml" or rel.startswith(("src/math_whiz/", "scripts/", "tests/")) and rel.endswith(".py")):
                continue
            dst = ROOT_DIR / rel
            p_sha = str(fmeta.get("sha256") or "")
            p_mtime = float(fmeta.get("mtime") or 0.0)
            need = not dst.is_file()
            if not need and p_sha:
                cur_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
                if cur_sha != p_sha and p_mtime > float(dst.stat().st_mtime) + 1.0:
                    need = True
            if not need:
                continue
            try:
                fq = urllib.parse.quote(rel)
                freq = urllib.request.Request(f"{purl}/api/peer/makeup/file?path={fq}", headers=hdrs)
                with urllib.request.urlopen(freq, timeout=8.0) as fresp:
                    fdata = json.loads(fresp.read().decode("utf-8"))
                raw = base64.b64decode(str(fdata.get("content_b64") or "").encode("ascii"))
                if rel.endswith(".py"):
                    compile(raw.decode("utf-8"), rel, "exec")
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(f".{dst.name}.recover_tmp")
                tmp.write_bytes(raw)
                os.replace(tmp, dst)
                if p_mtime > 0.0:
                    os.utime(dst, (time.time(), p_mtime))
                fixed += 1
            except Exception as exc:
                _log(log_path, f"Recovery skip {rel} from {purl}: {exc}")
        if fixed > 0:
            _log(log_path, f"Self-healed {fixed} missing/newer makeup file(s) from peer {purl} before reboot.")
            return fixed
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Math Whiz autonomous watchdog")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--restart-delay", type=int, default=5)
    parser.add_argument("--db", default="")
    parser.add_argument("--checkpoints", default="")
    args = parser.parse_args()

    os.chdir(ROOT_DIR)
    resolved_db = Path(args.db) if str(args.db or "").strip() else (ROOT_DIR / "data" / "math_whiz.db")
    log_path = resolved_db.parent / "server.log"

    mutex_handle = None
    if os.name == "nt":
        mutex_handle = ctypes.windll.kernel32.CreateMutexW(None, True, "Local\\MathWhizAutonomousRunner")
        if ctypes.windll.kernel32.GetLastError() == ERROR_ALREADY_EXISTS:
            _log(log_path, "Another MathWhizAutonomousRunner instance is already running; exiting duplicate.")
            if mutex_handle:
                ctypes.windll.kernel32.CloseHandle(mutex_handle)
            return 0

    try:
        _load_dotenv(ROOT_DIR / ".env")
        os.environ["PYTHONUTF8"] = "1"
        os.environ["PYTHONIOENCODING"] = "utf-8"
        os.environ["MATH_WHIZ_WATCHDOG_ACTIVE"] = "1"
        elan_bin = Path.home() / ".elan" / "bin"
        if elan_bin.is_dir() and str(elan_bin) not in os.environ.get("PATH", ""):
            os.environ["PATH"] = f"{elan_bin}{os.pathsep}{os.environ.get('PATH', '')}"

        py_exe = _resolve_console_python()
        _log(log_path, f"Watchdog started (Python={py_exe}, Host={args.host}:{args.port}, Workers={args.workers}).")

        while True:
            _rotate_if_large(log_path)
            _cleanup_orphaned_spawn_zombies(log_path)
            _ensure_local_ollama(log_path)
            busy_checks = 0
            while _is_port_listening(args.port) and busy_checks < 3:
                busy_checks += 1
                _log(log_path, f"Port {args.port} already listening (check {busy_checks}/3); waiting 6s...")
                time.sleep(6)
            if _is_port_listening(args.port):
                _log(log_path, f"Port {args.port} remains held by another server; exiting watchdog cleanly.")
                return 0

            _log(log_path, f"Launching Math Whiz Web Arena (workers={args.workers})...")
            cmd = [py_exe, "-u", "-m", "math_whiz.cli"]
            if str(args.db or "").strip():
                cmd.extend(["--db", str(args.db)])
            if str(args.checkpoints or "").strip():
                cmd.extend(["--checkpoints", str(args.checkpoints)])
            cmd.extend([
                "web",
                "--host",
                args.host,
                "--port",
                str(args.port),
                "--workers",
                str(args.workers),
            ])
            job_handle = None
            with log_path.open("a", encoding="utf-8", errors="replace") as lf:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT_DIR),
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                job_handle = _bind_kill_on_close_job(proc)
                launched_at = time.monotonic()
                last_probe_at = launched_at
                fail_streak = 0
                while True:
                    rc = proc.poll()
                    if rc is not None:
                        break
                    now_m = time.monotonic()
                    if (now_m - launched_at) >= 45.0 and (now_m - last_probe_at) >= 30.0:
                        last_probe_at = now_m
                        if _probe_ui_health(args.port, timeout_s=8.0):
                            fail_streak = 0
                        else:
                            fail_streak += 1
                            _log(log_path, f"Health probe failed ({fail_streak}/4) on port {args.port}.")
                            if fail_streak >= 4:
                                _log(log_path, f"Server PID {proc.pid} unresponsive for 4 probes; restarting process tree...")
                                _kill_process_tree(proc.pid)
                                try:
                                    rc = proc.wait(timeout=5.0)
                                except Exception:
                                    rc = -9
                                break
                    time.sleep(5.0)
            if job_handle and os.name == "nt":
                try:
                    ctypes.windll.kernel32.CloseHandle(job_handle)
                except Exception:
                    pass
            if rc == 42:
                _log(log_path, "Server exited with code 42 (makeup code reload); restarting in 1s...")
                time.sleep(1)
            else:
                _log(log_path, f"Server exited with code {rc}; checking peers for recovery before restarting in {args.restart_delay}s...")
                _recover_makeup_before_boot(log_path, resolved_db)
                time.sleep(max(1, args.restart_delay))
    finally:
        if mutex_handle and os.name == "nt":
            try:
                ctypes.windll.kernel32.ReleaseMutex(mutex_handle)
            except Exception:
                pass
            ctypes.windll.kernel32.CloseHandle(mutex_handle)


if __name__ == "__main__":
    raise SystemExit(main())
