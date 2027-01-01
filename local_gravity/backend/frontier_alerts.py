"""Frontier Find alert detector, ringtone/notification preferences & Calc/Notepad shared state for LocalGravity."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import APP_ROOT, DATA_DIR

HIVE_DIR = Path(r"C:\dt\hive_mind")
MATH_DIR = Path(r"C:\dt\mathwhiz")
SCIENCE_DB = HIVE_DIR / "memory" / "science.db"
BH_DB = HIVE_DIR / "memory" / "bh_v100_platform.db"
MATH_DB = MATH_DIR / "data" / "math_whiz.db"

ALERT_PREFS_PATH = DATA_DIR / "alert_prefs.json"
WORKBENCH_STATE_PATH = DATA_DIR / "workbench_state.json"

DEFAULT_ALERT_PREFS: dict[str, Any] = {
    "enabled": True,
    "volume": 0.85,
    "tones": {
        "frontier_science": "cosmic_fanfare",
        "math_proof": "theorem_chime",
        "horizon_discovery": "horizon_pulse",
    },
    "custom_tone_url": "",
    "browser_push": True,
    "vibrate": True,
    "toast_banner": True,
    "notify_science_frontier": True,
    "notify_math_proof": True,
    "notify_horizon": True,
    "ntfy_enabled": False,
    "ntfy_topic": os.getenv("NTFY_TOPIC", "sidequestai-lamont-8793"),
    "poll_seconds": 15,
}

DEFAULT_WORKBENCH_STATE: dict[str, Any] = {
    "active_app": "split",
    "notepad_text": "# Smart Scratchpad — math lines auto-evaluate & sync to Calculator!\n# Example:\n# v100_card = 380\n# psu = 120\n# total = v100_card + psu\n",
    "notepad_last_result": None,
    "notepad_last_label": "",
    "notepad_sum": None,
    "notepad_vars": {},
    "calc_expr": "",
    "calc_result": "0",
    "calc_memory": 0.0,
    "calc_history": [],
    "pc_clipboard_last": "",
    "updated_at": 0.0,
}


def _parse_ts(val: Any) -> float:
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return 0.0


def load_alert_prefs() -> dict[str, Any]:
    out = json.loads(json.dumps(DEFAULT_ALERT_PREFS))
    if ALERT_PREFS_PATH.is_file():
        try:
            saved = json.loads(ALERT_PREFS_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for k, v in saved.items():
                    if k == "tones" and isinstance(v, dict):
                        out["tones"].update(v)
                    else:
                        out[k] = v
        except Exception:
            pass
    return out


def save_alert_prefs(patch: dict[str, Any]) -> dict[str, Any]:
    cur = load_alert_prefs()
    if isinstance(patch, dict):
        for k, v in patch.items():
            if k == "tones" and isinstance(v, dict):
                cur["tones"].update(v)
            else:
                cur[k] = v
    ALERT_PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
    ALERT_PREFS_PATH.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    return cur


def load_workbench_state() -> dict[str, Any]:
    out = json.loads(json.dumps(DEFAULT_WORKBENCH_STATE))
    if WORKBENCH_STATE_PATH.is_file():
        try:
            saved = json.loads(WORKBENCH_STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                out.update(saved)
        except Exception:
            pass
    return out


def save_workbench_state(patch: dict[str, Any]) -> dict[str, Any]:
    cur = load_workbench_state()
    if isinstance(patch, dict):
        for k in (
            "active_app",
            "notepad_text",
            "notepad_last_result",
            "notepad_last_label",
            "notepad_sum",
            "notepad_vars",
            "calc_expr",
            "calc_result",
            "calc_memory",
            "calc_history",
            "pc_clipboard_last",
        ):
            if k in patch:
                cur[k] = patch[k]
    cur["updated_at"] = round(time.time(), 3)
    WORKBENCH_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    WORKBENCH_STATE_PATH.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    return cur


def get_frontier_events(limit: int = 25) -> dict[str, Any]:
    """Scan live ScienceBot, MathWhiz & HorizonBot SQLite DBs for recent frontier finds & breakthroughs."""
    events: list[dict[str, Any]] = []

    # 1. ScienceBot Frontier Finds (verified + experiment_passed + (novelty >= 85 or is_unique = 1))
    if SCIENCE_DB.is_file():
        try:
            con = sqlite3.connect(f"file:{SCIENCE_DB}?mode=ro", uri=True, timeout=4.0)
            rows = con.execute(
                """
                SELECT id, title, domain, novelty_score, is_unique, data_first, sciencebot_version, created_at, insight
                FROM articles
                WHERE verified = 1 AND experiment_passed = 1
                  AND (COALESCE(novelty_score, 0) >= 85 OR COALESCE(is_unique, 0) = 1)
                ORDER BY created_at DESC
                LIMIT 15
                """
            ).fetchall()
            con.close()
            for r in rows:
                aid, title, dom, nov, uniq, df, ver, cat, insight = r
                ts = _parse_ts(cat)
                badge = "★ UNIQUE FRONTIER" if uniq else f"FRONTIER ({nov})"
                events.append(
                    {
                        "id": f"sci:{aid}",
                        "kind": "frontier_science",
                        "badge": badge,
                        "brain": str(ver or "ScienceBot Mk9"),
                        "title": str(title or "Verified Frontier Discovery"),
                        "summary": str(insight or dom or "")[:180],
                        "domain": str(dom or "Science"),
                        "score": int(nov or 0),
                        "real_data": bool(df),
                        "ts": ts,
                        "tab": "science",
                    }
                )
        except Exception:
            pass

    # 2. MathWhiz Lean 4.36 External Proofs (MiniF2F, Grad v4, Blind Audit, Putnam, Compfiles, Open v5)
    if MATH_DB.is_file():
        try:
            con = sqlite3.connect(f"file:{MATH_DB}?mode=ro", uri=True, timeout=4.0)
            rows = con.execute(
                """
                SELECT id, source, title, domain, winning_tactic, updated_at
                FROM stage8_queue
                WHERE status = 'PROVED'
                  AND (source LIKE 'comp9:%' OR source LIKE 'pack:%')
                ORDER BY updated_at DESC
                LIMIT 12
                """
            ).fetchall()
            con.close()
            for r in rows:
                qid, src, title, dom, tac, upd = r
                ts = _parse_ts(upd)
                is_grad = "millennium" in str(src or "").lower() or "open_" in str(src or "").lower()
                events.append(
                    {
                        "id": f"math:{qid}",
                        "kind": "math_proof",
                        "badge": "👑 MILLENNIUM BRIDGE" if is_grad else "📐 LEAN 4 PROVED",
                        "brain": "MathWhiz (Lean 4.36)",
                        "title": str(title or f"Theorem #{qid}"),
                        "summary": f"{src} · {str(tac or 'verified')[:90]}",
                        "domain": str(dom or "Formal Math"),
                        "score": 95 if is_grad else 85,
                        "real_data": True,
                        "ts": ts,
                        "tab": "mathbot",
                    }
                )
        except Exception:
            pass

    # 3. HorizonBot Black Hole Discoveries
    if BH_DB.is_file():
        try:
            con = sqlite3.connect(f"file:{BH_DB}?mode=ro", uri=True, timeout=4.0)
            rows = con.execute(
                """
                SELECT id, target_label, a_star, alpha_13, eht_verdict, is_boundary_hit, created_at
                FROM horizon_discoveries
                ORDER BY rowid DESC
                LIMIT 6
                """
            ).fetchall()
            con.close()
            for r in rows:
                hid, tgt, a_s, a13, verd, bhit, cat = r
                ts = _parse_ts(cat)
                events.append(
                    {
                        "id": f"bh:{hid}",
                        "kind": "horizon_discovery",
                        "badge": "🕳️ HORIZON BOUNDARY" if bhit else f"🕳️ {verd}",
                        "brain": "HorizonBot FP64",
                        "title": f"Black Hole {tgt}: a*={a_s:.3f}, α₁₃={a13:.3f}",
                        "summary": f"Verdict: {verd} (FP64 relativistic ray-tracing)",
                        "domain": "Black Hole Physics",
                        "score": 90 if bhit else 80,
                        "real_data": True,
                        "ts": ts,
                        "tab": "blackholes",
                    }
                )
        except Exception:
            pass

    events.sort(key=lambda e: float(e.get("ts") or 0.0), reverse=True)
    events = events[: max(1, min(50, limit))]
    latest_id = events[0]["id"] if events else ""
    latest_ts = events[0]["ts"] if events else 0.0
    return {
        "ok": True,
        "latest_id": latest_id,
        "latest_ts": latest_ts,
        "count": len(events),
        "events": events,
        "prefs": load_alert_prefs(),
    }


def send_ntfy_alert(title: str, message: str, topic: str | None = None, priority: str = "high", tags: str = "sparkles,microscope") -> dict[str, Any]:
    prefs = load_alert_prefs()
    use_topic = (topic or prefs.get("ntfy_topic") or "").strip()
    if not use_topic:
        return {"ok": False, "error": "No ntfy topic configured"}
    url = f"https://ntfy.sh/{use_topic}"
    req = urllib.request.Request(
        url,
        data=message.encode("utf-8"),
        headers={
            "Title": title[:120],
            "Priority": priority,
            "Tags": tags,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            return {"ok": 200 <= int(resp.status) < 300, "status": int(resp.status), "topic": use_topic}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:180]}


def read_pc_clipboard() -> dict[str, Any]:
    """Read Windows clipboard text & extract any trailing/primary numeric result for seamless Calc/Notepad sync."""
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw -ErrorAction SilentlyContinue"],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        text = (proc.stdout or "").replace("\r\n", "\n").strip()
    except Exception as exc:
        return {"ok": False, "text": "", "number": None, "error": str(exc)[:120]}

    # Extract last clean number (e.g. from Windows Calculator or Notepad line `total = 500.75`)
    nums = re.findall(r"(?<![A-Za-z0-9_])-?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?", text)
    last_num = None
    if nums:
        raw_n = nums[-1].replace(",", "")
        try:
            last_num = float(raw_n)
            if last_num.is_integer() and abs(last_num) < 1e15:
                last_num = int(last_num)
        except Exception:
            last_num = None
    return {"ok": True, "text": text[:4000], "number": last_num}


def write_pc_clipboard(text: str) -> dict[str, Any]:
    """Write text/result directly to the Windows clipboard for pasting into any Windows app."""
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", "$input | Set-Clipboard"],
            input=str(text),
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        return {"ok": True, "length": len(str(text))}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:120]}
