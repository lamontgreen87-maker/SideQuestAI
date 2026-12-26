"""Full Windows PC control engine (telemetry, processes, screenshots, windows, input, power)."""

from __future__ import annotations

import ctypes
import io
import os
import platform
import socket
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import psutil

from .config import SCREENSHOTS_DIR, ensure_data_dirs

IS_WINDOWS = os.name == "nt"

# Enable Per-Monitor DPI awareness so ImageGrab, GetCursorPos, and SetCursorPos all use matching physical pixels
if IS_WINDOWS:
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

# Virtual-key codes for common keys & media controls on Windows
VK_MAP: dict[str, int] = {
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "pause": 0x13,
    "capslock": 0x14,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "pageup": 0x21,
    "pagedown": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "printscreen": 0x2C,
    "insert": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
    "win": 0x5B,
    "lwin": 0x5B,
    "volume_mute": 0xAD,
    "mute": 0xAD,
    "volume_down": 0xAE,
    "vol_down": 0xAE,
    "volume_up": 0xAF,
    "vol_up": 0xAF,
    "media_next": 0xB0,
    "next": 0xB0,
    "media_prev": 0xB1,
    "prev": 0xB1,
    "media_stop": 0xB2,
    "media_play_pause": 0xB3,
    "play_pause": 0xB3,
    ";": 0xBA,
    "semicolon": 0xBA,
    "=": 0xBB,
    "equal": 0xBB,
    ",": 0xBC,
    "comma": 0xBC,
    "-": 0xBD,
    "minus": 0xBD,
    ".": 0xBE,
    "period": 0xBE,
    "/": 0xBF,
    "slash": 0xBF,
    "`": 0xC0,
    "grave": 0xC0,
    "[": 0xDB,
    "lbracket": 0xDB,
    "\\": 0xDC,
    "backslash": 0xDC,
    "]": 0xDD,
    "rbracket": 0xDD,
    "'": 0xDE,
    "quote": 0xDE,
}
for _i in range(1, 13):
    VK_MAP[f"f{_i}"] = 0x6F + _i


def get_virtual_screen_bounds() -> tuple[int, int, int, int]:
    """Return (origin_x, origin_y, width, height) of the Windows virtual desktop."""
    if IS_WINDOWS:
        try:
            user32 = ctypes.windll.user32
            vx = int(user32.GetSystemMetrics(76))  # SM_XVIRTUALSCREEN
            vy = int(user32.GetSystemMetrics(77))  # SM_YVIRTUALSCREEN
            vw = int(user32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN
            vh = int(user32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
            if vw > 0 and vh > 0:
                return vx, vy, vw, vh
            return 0, 0, int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
        except Exception:
            pass
    return 0, 0, 1920, 1080


def get_screen_size() -> tuple[int, int]:
    _, _, w, h = get_virtual_screen_bounds()
    return w, h


def _to_virtual_coords(x: int, y: int) -> tuple[int, int]:
    vx, vy, vw, vh = get_virtual_screen_bounds()
    nx = max(vx, min(vx + vw - 1, vx + int(x)))
    ny = max(vy, min(vy + vh - 1, vy + int(y)))
    return nx, ny


def _from_virtual_coords(abs_x: int, abs_y: int) -> tuple[int, int]:
    vx, vy, vw, vh = get_virtual_screen_bounds()
    rx = max(0, min(vw - 1, int(abs_x) - vx))
    ry = max(0, min(vh - 1, int(abs_y) - vy))
    return rx, ry


def get_cursor_pos() -> tuple[int, int]:
    """Return cursor (x, y) normalized relative to the virtual desktop image origin (0..W-1, 0..H-1)."""
    if IS_WINDOWS:
        try:
            class POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

            pt = POINT()
            if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
                return _from_virtual_coords(pt.x, pt.y)
        except Exception:
            pass
    return 0, 0


_FAST_CAP_BACKEND: str | None = None
_DXCAM_CAM: Any = None


def _grab_pil_image() -> tuple[Any, str]:
    """Grab desktop as a PIL RGB Image using fastest available backend: dxcam (DXGI) -> mss -> ImageGrab."""
    global _FAST_CAP_BACKEND, _DXCAM_CAM
    from PIL import Image, ImageGrab

    # 1. DXGI Desktop Duplication (dxcam) — 60+ FPS hardware capture on Windows if installed
    if _FAST_CAP_BACKEND in (None, "dxcam"):
        try:
            import dxcam  # type: ignore

            if _DXCAM_CAM is None:
                _DXCAM_CAM = dxcam.create(output_color="RGB")
            frame = _DXCAM_CAM.grab()
            if frame is not None:
                _FAST_CAP_BACKEND = "dxcam"
                return Image.fromarray(frame), "dxcam"
        except Exception:
            if _FAST_CAP_BACKEND is None:
                _FAST_CAP_BACKEND = "mss"

    # 2. mss — fast native Win32 GDI BGRA capture (~12-18ms) if installed
    if _FAST_CAP_BACKEND in (None, "mss"):
        try:
            import mss  # type: ignore

            with mss.mss() as sct:
                mon = sct.monitors[0]  # All monitors combined
                shot = sct.grab(mon)
                _FAST_CAP_BACKEND = "mss"
                return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX"), "mss"
        except Exception:
            if _FAST_CAP_BACKEND in (None, "mss"):
                _FAST_CAP_BACKEND = "pil"

    # 3. Built-in Pillow ImageGrab fallback
    img = ImageGrab.grab(all_screens=True)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img, "pil"


def capture_screen_jpeg(max_width: int = 1920, quality: int = 82) -> dict[str, Any]:
    """Fast in-memory JPEG capture (zero disk writes) with 4:4:4 crisp text chroma at Ultra quality."""
    try:
        from PIL import Image
    except ImportError as exc:
        return {"ok": False, "error": f"Pillow unavailable: {exc}"}

    try:
        img, backend = _grab_pil_image()
    except Exception as exc:
        return {"ok": False, "error": f"Screen capture failed: {exc}"}

    orig_w, orig_h = img.size
    if max_width > 0 and orig_w > max_width:
        scale = max_width / orig_w
        img = img.resize((max_width, max(1, int(orig_h * scale))), Image.Resampling.BILINEAR)

    q = max(25, min(int(quality), 96))
    buf = io.BytesIO()
    # Use 4:4:4 only at Ultra (q >= 88) to keep HD/Fast frames tiny and super fast over Tailscale
    img.save(buf, format="JPEG", quality=q, subsampling=0 if q >= 88 else 2, optimize=False)
    cx, cy = get_cursor_pos()
    return {
        "ok": True,
        "bytes": buf.getvalue(),
        "screen_width": orig_w,
        "screen_height": orig_h,
        "cursor_x": cx,
        "cursor_y": cy,
        "backend": backend,
    }


def get_system_status() -> dict[str, Any]:
    cpu_pct = psutil.cpu_percent(interval=0.1)
    vm = psutil.virtual_memory()
    uptime_sec = max(0, int(time.time() - psutil.boot_time()))

    disks: list[dict[str, Any]] = []
    seen_mounts: set[str] = set()
    for part in psutil.disk_partitions(all=False):
        if part.mountpoint in seen_mounts:
            continue
        seen_mounts.add(part.mountpoint)
        try:
            usage = psutil.disk_usage(part.mountpoint)
            disks.append(
                {
                    "mount": part.mountpoint,
                    "fstype": part.fstype,
                    "used_gb": round(usage.used / (1024**3), 1),
                    "total_gb": round(usage.total / (1024**3), 1),
                    "percent": round(usage.percent, 1),
                }
            )
        except OSError:
            continue

    screen_w, screen_h = get_screen_size()
    return {
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()}",
        "user": os.environ.get("USERNAME") or os.environ.get("USER") or "",
        "cpu_percent": round(cpu_pct, 1),
        "cpu_cores": psutil.cpu_count(logical=True) or 0,
        "ram_used_gb": round(vm.used / (1024**3), 2),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_percent": round(vm.percent, 1),
        "uptime_hours": round(uptime_sec / 3600, 1),
        "screen": {"width": screen_w, "height": screen_h},
        "disks": disks,
    }


def list_processes(limit: int = 25, filter_name: str | None = None) -> list[dict[str, Any]]:
    limit = max(1, min(limit, 100))
    needle = (filter_name or "").strip().lower()
    procs: list[dict[str, Any]] = []
    for proc in psutil.process_iter(["pid", "name", "memory_info", "cpu_percent", "status"]):
        try:
            info = proc.info
            name = info.get("name") or ""
            if needle and needle not in name.lower():
                continue
            mem_mb = round(((info.get("memory_info").rss if info.get("memory_info") else 0) / (1024**2)), 1)
            procs.append(
                {
                    "pid": info["pid"],
                    "name": name,
                    "memory_mb": mem_mb,
                    "cpu_percent": round(float(info.get("cpu_percent") or 0.0), 1),
                    "status": info.get("status") or "",
                }
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    procs.sort(key=lambda p: (p["memory_mb"], p["cpu_percent"]), reverse=True)
    return procs[:limit]


def kill_process(pid: int | None = None, name: str | None = None) -> dict[str, Any]:
    my_pid = os.getpid()
    killed: list[str] = []
    errors: list[str] = []

    if pid is not None:
        if pid == my_pid:
            return {"ok": False, "output": "Refusing to kill LocalGravity's own server process."}
        try:
            p = psutil.Process(pid)
            pname = p.name()
            p.terminate()
            try:
                p.wait(timeout=3)
            except psutil.TimeoutExpired:
                p.kill()
            killed.append(f"{pname} (PID {pid})")
        except Exception as exc:
            errors.append(f"PID {pid}: {exc}")
    elif name:
        needle = name.strip().lower()
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                if proc.info["pid"] == my_pid:
                    continue
                pname = (proc.info.get("name") or "")
                if needle == pname.lower() or needle == pname.lower().removesuffix(".exe"):
                    proc.terminate()
                    killed.append(f"{pname} (PID {proc.info['pid']})")
            except Exception as exc:
                errors.append(str(exc))
    else:
        return {"ok": False, "output": "Provide either 'pid' or 'name' to kill_process."}

    if not killed and not errors:
        return {"ok": False, "output": f"No matching process found for pid={pid}, name={name}."}
    msg = f"Terminated: {', '.join(killed)}." if killed else ""
    if errors:
        msg = f"{msg} Errors: {'; '.join(errors)}".strip()
    return {"ok": bool(killed), "output": msg, "killed": killed}


def capture_screen(save_dir: Path | None = None, max_width: int = 1920) -> dict[str, Any]:
    ensure_data_dirs()
    out_dir = save_dir or SCREENSHOTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import ImageGrab
    except ImportError as exc:
        return {"ok": False, "output": f"Pillow ImageGrab unavailable: {exc}"}

    try:
        img = ImageGrab.grab(all_screens=True)
    except Exception as exc:
        return {"ok": False, "output": f"Screen capture failed (headless/locked session?): {exc}"}

    orig_w, orig_h = img.size
    if orig_w > max_width:
        scale = max_width / orig_w
        img = img.resize((max_width, max(1, int(orig_h * scale))))

    filename = f"screen_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
    out_path = out_dir / filename
    img.save(out_path, format="PNG", optimize=True)

    # Keep only the most recent 25 screenshots to save disk space
    try:
        existing = sorted(out_dir.glob("screen_*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in existing[25:]:
            old.unlink(missing_ok=True)
    except OSError:
        pass

    return {
        "ok": True,
        "filename": filename,
        "url": f"/api/screenshots/{filename}",
        "file_path": str(out_path),
        "screen_width": orig_w,
        "screen_height": orig_h,
        "image_width": img.size[0],
        "image_height": img.size[1],
        "output": f"Captured desktop screenshot ({orig_w}x{orig_h}) -> {filename}",
    }


def list_windows() -> list[dict[str, Any]]:
    if not IS_WINDOWS:
        return []
    user32 = ctypes.windll.user32
    windows: list[dict[str, Any]] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def enum_cb(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                title = buf.value.strip()
                if title:
                    windows.append({"hwnd": int(hwnd), "title": title})
        return True

    user32.EnumWindows(enum_cb, 0)
    return windows


def focus_window(title_substring: str) -> dict[str, Any]:
    if not IS_WINDOWS:
        return {"ok": False, "output": "Window focusing is only supported on Windows."}
    needle = title_substring.strip().lower()
    if not needle:
        return {"ok": False, "output": "Provide a non-empty window title substring."}
    matches = [w for w in list_windows() if needle in w["title"].lower()]
    if not matches:
        return {"ok": False, "output": f"No visible window matched '{title_substring}'."}
    target = matches[0]
    hwnd = target["hwnd"]
    user32 = ctypes.windll.user32
    SW_RESTORE = 9
    user32.ShowWindow(hwnd, SW_RESTORE)
    user32.SetForegroundWindow(hwnd)
    return {"ok": True, "output": f"Focused window: {target['title']}", "window": target}


def _resolve_vk(key_name: str) -> int | None:
    k = key_name.strip().lower()
    if k in VK_MAP:
        return VK_MAP[k]
    if len(k) == 1:
        ch = k.upper()
        if "A" <= ch <= "Z" or "0" <= ch <= "9":
            return ord(ch)
    return None


def _send_unicode_text(text: str) -> None:
    user32 = ctypes.windll.user32
    KEYEVENTF_UNICODE = 0x0004
    KEYEVENTF_KEYUP = 0x0002
    INPUT_KEYBOARD = 1

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", ctypes.c_ushort),
            ("wScan", ctypes.c_ushort),
            ("dwFlags", ctypes.c_ulong),
            ("time", ctypes.c_ulong),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [("ki", KEYBDINPUT), ("pad", ctypes.c_ubyte * 32)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", ctypes.c_ulong), ("union", _INPUT_UNION)]

    for ch in text:
        if ch == "\n":
            user32.keybd_event(0x0D, 0, 0, 0)
            user32.keybd_event(0x0D, 0, KEYEVENTF_KEYUP, 0)
            continue
        code = ord(ch)
        down = INPUT(type=INPUT_KEYBOARD)
        down.union.ki = KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE, time=0, dwExtraInfo=0)
        up = INPUT(type=INPUT_KEYBOARD)
        up.union.ki = KEYBDINPUT(
            wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, time=0, dwExtraInfo=0
        )
        arr = (INPUT * 2)(down, up)
        user32.SendInput(2, arr, ctypes.sizeof(INPUT))
        time.sleep(0.005)


def desktop_action(
    action: str,
    *,
    x: int | None = None,
    y: int | None = None,
    dx: int = 0,
    dy: int = 0,
    text: str | None = None,
    key: str | None = None,
    target: str | None = None,
) -> dict[str, Any]:
    if not IS_WINDOWS:
        return {"ok": False, "output": "Desktop automation is only supported on Windows."}

    act = action.strip().lower()
    user32 = ctypes.windll.user32
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_RIGHTDOWN = 0x0008
    MOUSEEVENTF_RIGHTUP = 0x0010
    MOUSEEVENTF_WHEEL = 0x0800
    KEYEVENTF_KEYUP = 0x0002

    if act == "move_rel":
        cx, cy = get_cursor_pos()
        sw, sh = get_screen_size()
        rx = max(0, min(sw - 1, cx + int(dx)))
        ry = max(0, min(sh - 1, cy + int(dy)))
        ax, ay = _to_virtual_coords(rx, ry)
        user32.SetCursorPos(ax, ay)
        return {"ok": True, "x": rx, "y": ry, "output": f"Moved cursor to ({rx}, {ry})."}

    if act in {"click_here", "double_click_here", "right_click_here", "mouse_down", "mouse_up"}:
        if x is not None and y is not None:
            ax, ay = _to_virtual_coords(int(x), int(y))
            user32.SetCursorPos(ax, ay)
        if act == "click_here":
            user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
            user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        elif act == "double_click_here":
            for _ in range(2):
                user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
                user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
                time.sleep(0.05)
        elif act == "right_click_here":
            user32.mouse_event(MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
            user32.mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)
        elif act == "mouse_down":
            user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        elif act == "mouse_up":
            user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        cx, cy = get_cursor_pos()
        return {"ok": True, "x": cx, "y": cy, "output": f"Performed {act} at ({cx}, {cy})."}

    if act in {"move", "click", "double_click", "right_click"}:
        if x is None or y is None:
            return {"ok": False, "output": f"Action '{act}' requires integer x and y coordinates."}
        ax, ay = _to_virtual_coords(int(x), int(y))
        user32.SetCursorPos(ax, ay)
        if act == "click":
            user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
            user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        elif act == "double_click":
            for _ in range(2):
                user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
                user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
                time.sleep(0.06)
        elif act == "right_click":
            user32.mouse_event(MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
            user32.mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)
        return {"ok": True, "x": int(x), "y": int(y), "output": f"Performed {act} at ({x}, {y})."}

    if act == "scroll":
        if x is not None and y is not None:
            ax, ay = _to_virtual_coords(int(x), int(y))
            user32.SetCursorPos(ax, ay)
        delta = int(dy or -360)
        user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, delta, 0)
        return {"ok": True, "output": f"Scrolled mouse wheel by {delta}."}

    if act == "type_text":
        if not text:
            return {"ok": False, "output": "Action 'type_text' requires 'text'."}
        _send_unicode_text(text)
        return {"ok": True, "output": f"Typed {len(text)} character(s)."}

    if act in {"key_down", "key_up"}:
        if not key:
            return {"ok": False, "output": f"Action '{act}' requires 'key'."}
        vk = _resolve_vk(key)
        if vk is None:
            return {"ok": False, "output": f"Unsupported key name: '{key}'."}
        ext = 0x0001 if vk in {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B} else 0
        flags = ext | (KEYEVENTF_KEYUP if act == "key_up" else 0)
        user32.keybd_event(vk, 0, flags, 0)
        return {"ok": True, "output": f"{act}: {key}"}

    if act == "ctrl_alt_del":
        # Windows blocks synthetic Ctrl+Alt+Del via keybd_event/SendInput from user-mode apps.
        # Try sas.dll SendSAS(False) first (works if SoftwareSASGeneration is enabled & elevated).
        try:
            sas = ctypes.windll.LoadLibrary("sas.dll")
            sas.SendSAS(False)
            return {"ok": True, "output": "Sent Windows SAS (Ctrl+Alt+Del)."}
        except Exception as exc:
            return {
                "ok": False,
                "output": f"Native Windows Ctrl+Alt+Del (SAS) requires a SYSTEM service ({exc}). Use the Ctrl+Alt+Del menu (Task Manager / Lock / Sign Out / Restart).",
            }

    if act == "task_manager":
        subprocess.Popen(["taskmgr.exe"])
        return {"ok": True, "output": "Launched Windows Task Manager."}

    if act == "press_key":
        if not key:
            return {"ok": False, "output": "Action 'press_key' requires 'key' (e.g. 'enter', 'ctrl+c', 'volume_up')."}
        parts = [p.strip() for p in key.split("+") if p.strip()]
        vks: list[int] = []
        for p in parts:
            vk = _resolve_vk(p)
            if vk is None:
                return {"ok": False, "output": f"Unsupported key name: '{p}'."}
            vks.append(vk)
        ext_vks = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B}
        for vk in vks:
            user32.keybd_event(vk, 0, 0x0001 if vk in ext_vks else 0, 0)
        time.sleep(0.03)
        for vk in reversed(vks):
            user32.keybd_event(vk, 0, (0x0001 if vk in ext_vks else 0) | KEYEVENTF_KEYUP, 0)
        return {"ok": True, "output": f"Pressed key combo: {key}"}

    if act in {"open_app", "open_url"}:
        if not target:
            return {"ok": False, "output": f"Action '{act}' requires 'target' (app name, file path, or URL)."}
        try:
            os.startfile(target)  # type: ignore[attr-defined]
            return {"ok": True, "output": f"Launched: {target}"}
        except OSError:
            subprocess.Popen(["powershell", "-NoProfile", "-Command", f"Start-Process '{target}'"])
            return {"ok": True, "output": f"Started process: {target}"}

    return {"ok": False, "output": f"Unknown desktop_action: '{action}'."}


def power_action(action: str) -> dict[str, Any]:
    if not IS_WINDOWS:
        return {"ok": False, "output": "Power control is only implemented for Windows."}
    act = action.strip().lower()
    if act == "lock":
        ctypes.windll.user32.LockWorkStation()
        return {"ok": True, "output": "Workstation locked."}
    if act == "signout":
        subprocess.Popen(["shutdown", "/l"])
        return {"ok": True, "output": "Sign out triggered."}
    if act == "sleep":
        subprocess.Popen(["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"])
        return {"ok": True, "output": "Sleep command triggered."}
    if act == "restart":
        subprocess.Popen(["shutdown", "/r", "/t", "5"])
        return {"ok": True, "output": "Windows restart scheduled in 5 seconds."}
    if act == "shutdown":
        subprocess.Popen(["shutdown", "/s", "/t", "5"])
        return {"ok": True, "output": "Windows shutdown scheduled in 5 seconds."}
    return {"ok": False, "output": f"Unknown power action '{action}'. Use lock, sleep, restart, or shutdown."}
