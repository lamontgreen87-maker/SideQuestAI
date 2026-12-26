"""Backbone One (Xbox & PlayStation Edition) / HTML5 Gamepad passthrough engine for Windows.

Supports:
1. 'xinput': Genuine virtual Xbox 360 controller via ViGEmBus + `vgamepad.VX360Gamepad`.
2. 'ds4':    Genuine virtual PlayStation DualShock 4 via ViGEmBus + `vgamepad.VDS4Gamepad`
             (native PS prompts in Steam/PlayStation PC titles & emulators).
3. 'desktop' / 'wasd': Zero-driver fallback mapping sticks, triggers, and buttons to Windows mouse + WASD/keys.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import threading
import time
from typing import Any

from . import pc_control

IS_WINDOWS = os.name == "nt"

# Standard HTML5 Gamepad API button indices (Xbox & PlayStation Backbone standard mapping)
BTN_A = 0          # Cross (✕)
BTN_B = 1          # Circle (○)
BTN_X = 2          # Square (□)
BTN_Y = 3          # Triangle (△)
BTN_LB = 4         # L1
BTN_RB = 5         # R1
BTN_LT = 6         # L2
BTN_RT = 7         # R2
BTN_BACK = 8       # Share / Create / View
BTN_START = 9      # Options / Menu
BTN_LS = 10        # L3
BTN_RS = 11        # R3
BTN_DPAD_UP = 12
BTN_DPAD_DOWN = 13
BTN_DPAD_LEFT = 14
BTN_DPAD_RIGHT = 15
BTN_GUIDE = 16     # PS / Xbox / Backbone button
BTN_TOUCHPAD = 17  # DS4 Touchpad click

PS_NAME_HINTS = ("playstation", "ps4", "ps5", "dualshock", "dualsense", "sony", "054c", "wireless controller")


def is_playstation_controller_name(name: str) -> bool:
    low = (name or "").lower()
    return any(h in low for h in PS_NAME_HINTS)


def check_xinput_driver() -> dict[str, Any]:
    driver_installed = IS_WINDOWS and os.path.exists(r"C:\Windows\System32\drivers\ViGEmBus.sys")
    pkg_installed = importlib.util.find_spec("vgamepad") is not None
    bus_ready = False
    bus_error: str | None = None
    if driver_installed and pkg_installed:
        try:
            import vgamepad  # noqa: F401

            bus_ready = True
        except Exception as exc:
            bus_error = str(exc)
    return {
        "driver_installed": driver_installed,
        "vgamepad_installed": pkg_installed,
        "xinput_ready": bool(driver_installed and pkg_installed and bus_ready),
        "bus_error": bus_error,
    }


class GamepadBridge:
    """Receives live phone HTML5 Gamepad state and feeds Windows Xbox 360, PlayStation DS4, or Mouse+KB."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._vg_pad: Any = None
        self._vg_kind: str | None = None  # "xinput" | "ds4"
        self._vg_mod: Any = None
        self._xinput_error: str | None = None
        self._connected_name: str = ""
        self._mode: str = "auto"  # auto | xinput | ds4 | desktop | wasd
        self._last_update: float = 0.0
        self._prev_buttons: int = 0
        self._held_keys: set[str] = set()
        self._mouse_down_left = False
        self._mouse_down_right = False
        self._last_state: dict[str, Any] = {
            "buttons": 0,
            "lx": 0.0,
            "ly": 0.0,
            "rx": 0.0,
            "ry": 0.0,
            "lt": 0.0,
            "rt": 0.0,
        }

    def status(self) -> dict[str, Any]:
        drv = check_xinput_driver()
        active_backend = self._vg_kind if self._vg_pad is not None else self._resolved_mode(drv["xinput_ready"])
        return {
            **drv,
            "mode": self._mode,
            "active_backend": active_backend,
            "connected_name": self._connected_name,
            "is_playstation": is_playstation_controller_name(self._connected_name),
            "active": (time.time() - self._last_update) < 5.0 and bool(self._connected_name),
            "xinput_error": self._xinput_error,
        }

    def _resolved_mode(self, driver_ready: bool) -> str:
        if self._mode == "auto":
            if not driver_ready:
                return "desktop"
            return "ds4" if is_playstation_controller_name(self._connected_name) else "xinput"
        if self._mode in {"xinput", "ds4"} and not driver_ready:
            return "desktop"
        return self._mode

    def _ensure_virtual_pad(self, kind: str) -> bool:
        if self._vg_pad is not None and self._vg_kind == kind:
            return True
        # Switching between Xbox 360 and DualShock 4 -> cleanly drop old virtual pad first
        if self._vg_pad is not None:
            self._reset_virtual_pad()
            self._vg_pad = None
            self._vg_kind = None
        try:
            import vgamepad as vg

            self._vg_mod = vg
            self._vg_pad = vg.VDS4Gamepad() if kind == "ds4" else vg.VX360Gamepad()
            self._vg_kind = kind
            self._xinput_error = None
            return True
        except Exception as exc:
            self._xinput_error = str(exc)
            self._vg_pad = None
            self._vg_kind = None
            return False

    def set_mode(self, mode: str) -> dict[str, Any]:
        cleaned = mode.strip().lower()
        if cleaned not in {"auto", "xinput", "ds4", "desktop", "wasd"}:
            cleaned = "auto"
        with self._lock:
            self._release_fallback_inputs()
            self._mode = cleaned
            if cleaned not in {"auto", "xinput", "ds4"}:
                self._reset_virtual_pad()
                self._vg_pad = None
                self._vg_kind = None
        return self.status()

    def disconnect(self) -> dict[str, Any]:
        with self._lock:
            self._connected_name = ""
            self._prev_buttons = 0
            self._release_fallback_inputs()
            self._reset_virtual_pad()
            self._vg_pad = None
            self._vg_kind = None
        return self.status()

    def update(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            name = str(payload.get("name") or "Backbone Controller")
            self._connected_name = name
            self._last_update = time.time()

            requested_mode = payload.get("mode")
            if requested_mode in {"auto", "xinput", "ds4", "desktop", "wasd"} and requested_mode != self._mode:
                self._release_fallback_inputs()
                self._mode = requested_mode

            buttons = int(payload.get("buttons") or 0)
            lx = max(-1.0, min(1.0, float(payload.get("lx") or 0.0)))
            ly = max(-1.0, min(1.0, float(payload.get("ly") or 0.0)))
            rx = max(-1.0, min(1.0, float(payload.get("rx") or 0.0)))
            ry = max(-1.0, min(1.0, float(payload.get("ry") or 0.0)))
            lt = max(0.0, min(1.0, float(payload.get("lt") or 0.0)))
            rt = max(0.0, min(1.0, float(payload.get("rt") or 0.0)))

            self._last_state = {
                "buttons": buttons,
                "lx": lx,
                "ly": ly,
                "rx": rx,
                "ry": ry,
                "lt": lt,
                "rt": rt,
            }

            drv = check_xinput_driver()
            backend = self._resolved_mode(drv["xinput_ready"])
            if backend in {"xinput", "ds4"} and self._ensure_virtual_pad(backend):
                if backend == "ds4":
                    self._apply_ds4(buttons, lx, ly, rx, ry, lt, rt)
                else:
                    self._apply_xinput(buttons, lx, ly, rx, ry, lt, rt)
                self._prev_buttons = buttons
                return {"ok": True, "backend": backend}

            self._apply_mouse_kb(backend, buttons, lx, ly, rx, ry, lt, rt)
            self._prev_buttons = buttons
            return {"ok": True, "backend": backend}

    def _apply_xinput(
        self,
        buttons: int,
        lx: float,
        ly: float,
        rx: float,
        ry: float,
        lt: float,
        rt: float,
    ) -> None:
        vg = self._vg_mod
        pad = self._vg_pad
        if not vg or not pad:
            return
        xb = vg.XUSB_BUTTON
        btn_map = [
            (BTN_A, xb.XUSB_GAMEPAD_A),
            (BTN_B, xb.XUSB_GAMEPAD_B),
            (BTN_X, xb.XUSB_GAMEPAD_X),
            (BTN_Y, xb.XUSB_GAMEPAD_Y),
            (BTN_LB, xb.XUSB_GAMEPAD_LEFT_SHOULDER),
            (BTN_RB, xb.XUSB_GAMEPAD_RIGHT_SHOULDER),
            (BTN_BACK, xb.XUSB_GAMEPAD_BACK),
            (BTN_START, xb.XUSB_GAMEPAD_START),
            (BTN_LS, xb.XUSB_GAMEPAD_LEFT_THUMB),
            (BTN_RS, xb.XUSB_GAMEPAD_RIGHT_THUMB),
            (BTN_DPAD_UP, xb.XUSB_GAMEPAD_DPAD_UP),
            (BTN_DPAD_DOWN, xb.XUSB_GAMEPAD_DPAD_DOWN),
            (BTN_DPAD_LEFT, xb.XUSB_GAMEPAD_DPAD_LEFT),
            (BTN_DPAD_RIGHT, xb.XUSB_GAMEPAD_DPAD_RIGHT),
            (BTN_GUIDE, xb.XUSB_GAMEPAD_GUIDE),
        ]
        for idx, xbtn in btn_map:
            if buttons & (1 << idx):
                pad.press_button(button=xbtn)
            else:
                pad.release_button(button=xbtn)

        # HTML5 Gamepad Y is -1=up, +1=down; XInput Y is +1=up, -1=down
        pad.left_joystick_float(x_value_float=lx, y_value_float=-ly)
        pad.right_joystick_float(x_value_float=rx, y_value_float=-ry)
        pad.left_trigger_float(value_float=lt)
        pad.right_trigger_float(value_float=rt)
        pad.update()

    def _apply_ds4(
        self,
        buttons: int,
        lx: float,
        ly: float,
        rx: float,
        ry: float,
        lt: float,
        rt: float,
    ) -> None:
        vg = self._vg_mod
        pad = self._vg_pad
        if not vg or not pad:
            return
        db = vg.DS4_BUTTONS
        btn_map = [
            (BTN_A, db.DS4_BUTTON_CROSS),
            (BTN_B, db.DS4_BUTTON_CIRCLE),
            (BTN_X, db.DS4_BUTTON_SQUARE),
            (BTN_Y, db.DS4_BUTTON_TRIANGLE),
            (BTN_LB, db.DS4_BUTTON_SHOULDER_LEFT),
            (BTN_RB, db.DS4_BUTTON_SHOULDER_RIGHT),
            (BTN_LT, db.DS4_BUTTON_TRIGGER_LEFT),
            (BTN_RT, db.DS4_BUTTON_TRIGGER_RIGHT),
            (BTN_BACK, db.DS4_BUTTON_SHARE),
            (BTN_START, db.DS4_BUTTON_OPTIONS),
            (BTN_LS, db.DS4_BUTTON_THUMB_LEFT),
            (BTN_RS, db.DS4_BUTTON_THUMB_RIGHT),
        ]
        for idx, dbtn in btn_map:
            if buttons & (1 << idx):
                pad.press_button(button=dbtn)
            else:
                pad.release_button(button=dbtn)

        # Special PS & Touchpad buttons
        sb = vg.DS4_SPECIAL_BUTTONS
        if buttons & (1 << BTN_GUIDE):
            pad.press_special_button(special_button=sb.DS4_SPECIAL_BUTTON_PS)
        else:
            pad.release_special_button(special_button=sb.DS4_SPECIAL_BUTTON_PS)
        if buttons & (1 << BTN_TOUCHPAD):
            pad.press_special_button(special_button=sb.DS4_SPECIAL_BUTTON_TOUCHPAD)
        else:
            pad.release_special_button(special_button=sb.DS4_SPECIAL_BUTTON_TOUCHPAD)

        # 8-way DS4 D-Pad hat direction
        up = bool(buttons & (1 << BTN_DPAD_UP))
        down = bool(buttons & (1 << BTN_DPAD_DOWN))
        left = bool(buttons & (1 << BTN_DPAD_LEFT))
        right = bool(buttons & (1 << BTN_DPAD_RIGHT))
        dd = vg.DS4_DPAD_DIRECTIONS
        if up and right:
            dpad_dir = dd.DS4_BUTTON_DPAD_NORTHEAST
        elif up and left:
            dpad_dir = dd.DS4_BUTTON_DPAD_NORTHWEST
        elif down and right:
            dpad_dir = dd.DS4_BUTTON_DPAD_SOUTHEAST
        elif down and left:
            dpad_dir = dd.DS4_BUTTON_DPAD_SOUTHWEST
        elif up:
            dpad_dir = dd.DS4_BUTTON_DPAD_NORTH
        elif down:
            dpad_dir = dd.DS4_BUTTON_DPAD_SOUTH
        elif left:
            dpad_dir = dd.DS4_BUTTON_DPAD_WEST
        elif right:
            dpad_dir = dd.DS4_BUTTON_DPAD_EAST
        else:
            dpad_dir = dd.DS4_BUTTON_DPAD_NONE
        pad.directional_pad(direction=dpad_dir)

        # Note: vgamepad DS4 joystick Y axis is -1=up, +1=down (matches HTML5 Gamepad!)
        pad.left_joystick_float(x_value_float=lx, y_value_float=ly)
        pad.right_joystick_float(x_value_float=rx, y_value_float=ry)
        pad.left_trigger_float(value_float=lt)
        pad.right_trigger_float(value_float=rt)
        pad.update()

    def _reset_virtual_pad(self) -> None:
        if self._vg_pad is not None:
            try:
                self._vg_pad.reset()
                self._vg_pad.update()
            except Exception:
                pass

    def _set_key_held(self, key_name: str, should_hold: bool) -> None:
        if should_hold and key_name not in self._held_keys:
            self._held_keys.add(key_name)
            pc_control.desktop_action("key_down", key=key_name)
        elif not should_hold and key_name in self._held_keys:
            self._held_keys.discard(key_name)
            pc_control.desktop_action("key_up", key=key_name)

    def _release_fallback_inputs(self) -> None:
        for k in list(self._held_keys):
            pc_control.desktop_action("key_up", key=k)
        self._held_keys.clear()
        if self._mouse_down_left:
            self._mouse_down_left = False
            pc_control.desktop_action("mouse_up")
        if self._mouse_down_right and IS_WINDOWS:
            self._mouse_down_right = False
            ctypes.windll.user32.mouse_event(0x0010, 0, 0, 0, 0)

    def _apply_mouse_kb(
        self,
        backend: str,
        buttons: int,
        lx: float,
        ly: float,
        rx: float,
        ry: float,
        lt: float,
        rt: float,
    ) -> None:
        if not IS_WINDOWS:
            return
        user32 = ctypes.windll.user32

        if backend == "wasd":
            self._set_key_held("w", ly < -0.35)
            self._set_key_held("s", ly > 0.35)
            self._set_key_held("a", lx < -0.35)
            self._set_key_held("d", lx > 0.35)

            if abs(rx) > 0.08 or abs(ry) > 0.08:
                pc_control.desktop_action("move_rel", dx=int(rx * 28), dy=int(ry * 28))

            self._set_key_held("space", bool(buttons & (1 << BTN_A)))
            self._set_key_held("ctrl", bool(buttons & (1 << BTN_B)))
            self._set_key_held("r", bool(buttons & (1 << BTN_X)))
            self._set_key_held("e", bool(buttons & (1 << BTN_Y)))
            self._set_key_held("q", bool(buttons & (1 << BTN_LB)))
            self._set_key_held("f", bool(buttons & (1 << BTN_RB)))
            self._set_key_held("shift", bool(buttons & (1 << BTN_LS)))
            self._set_key_held("escape", bool(buttons & (1 << BTN_START)))
            self._set_key_held("tab", bool(buttons & (1 << BTN_BACK)))
        else:
            if abs(lx) > 0.08 or abs(ly) > 0.08:
                mx = int((lx * abs(lx)) * 34)
                my = int((ly * abs(ly)) * 34)
                if mx or my:
                    pc_control.desktop_action("move_rel", dx=mx, dy=my)
            if abs(ry) > 0.25:
                pc_control.desktop_action("scroll", dy=int(-ry * 140))

            self._set_key_held("up", bool(buttons & (1 << BTN_DPAD_UP)))
            self._set_key_held("down", bool(buttons & (1 << BTN_DPAD_DOWN)))
            self._set_key_held("left", bool(buttons & (1 << BTN_DPAD_LEFT)))
            self._set_key_held("right", bool(buttons & (1 << BTN_DPAD_RIGHT)))
            self._set_key_held("enter", bool(buttons & (1 << BTN_X)))
            self._set_key_held("backspace", bool(buttons & (1 << BTN_Y)))
            self._set_key_held("escape", bool(buttons & (1 << BTN_START)))
            self._set_key_held("tab", bool(buttons & (1 << BTN_BACK)))
            self._set_key_held("win", bool(buttons & (1 << BTN_GUIDE)))

        want_left = (rt > 0.45) or (backend == "desktop" and bool(buttons & (1 << BTN_A)))
        want_right = (lt > 0.45) or (backend == "desktop" and bool(buttons & (1 << BTN_B)))

        if want_left and not self._mouse_down_left:
            self._mouse_down_left = True
            user32.mouse_event(0x0002, 0, 0, 0, 0)
        elif not want_left and self._mouse_down_left:
            self._mouse_down_left = False
            user32.mouse_event(0x0004, 0, 0, 0, 0)

        if want_right and not self._mouse_down_right:
            self._mouse_down_right = True
            user32.mouse_event(0x0008, 0, 0, 0, 0)
        elif not want_right and self._mouse_down_right:
            self._mouse_down_right = False
            user32.mouse_event(0x0010, 0, 0, 0, 0)
