"""Multi-week windowless autonomous watchdog & reboot-persistent runner for Math Whiz.

Enforces singleton execution via a Windows named Mutex, loads `.env`, prepends
`~/.elan/bin` to `PATH`, rotates `data/server.log` above 20 MB, and runs
`python -m math_whiz.cli web` with `CREATE_NO_WINDOW`, restarting automatically
after unexpected exits.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import os
import socket
import subprocess
import sys
import time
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
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{int(port)}/api/alerts?limit=1", timeout=timeout_s) as resp:
            return 200 <= int(getattr(resp, "status", 200)) < 500
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Math Whiz autonomous watchdog")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--restart-delay", type=int, default=5)
    args = parser.parse_args()

    os.chdir(ROOT_DIR)
    log_path = ROOT_DIR / "data" / "server.log"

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
            cmd = [
                py_exe,
                "-u",
                "-m",
                "math_whiz.cli",
                "web",
                "--host",
                args.host,
                "--port",
                str(args.port),
                "--workers",
                str(args.workers),
            ]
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
                _log(log_path, f"Server exited with code {rc}; restarting in {args.restart_delay}s...")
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
