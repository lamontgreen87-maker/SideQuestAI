"""Persistent user-chosen Lawrence instance identity and Knowledge Base bot attribution.

Ensures:
  1. Every new Lawrence installation prompts its user to choose a custom name
     (saved in `memory/lawrence_identity.json` and `LAWRENCE_NAME` in `.env`).
  2. Every addition to the Knowledge Base (ScienceBot articles, Lawrence principles/equations,
     CodeBot tools, MathWhiz proofs, and remote hub contributions) carries explicit credit
     for the exact bot instance that produced it.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import uuid
from typing import Any, Dict, Optional

BASE_DIR = Path(__file__).resolve().parent
MEM_DIR = Path(os.getenv("MEM_DIR", str(BASE_DIR / "memory")))
IDENTITY_FILE = Path(os.getenv("LAWRENCE_IDENTITY_FILE", str(MEM_DIR / "lawrence_identity.json")))
ENV_FILE = BASE_DIR / ".env"

_VALID_NAME_RE = re.compile(r"[^A-Za-z0-9 _.\-']")


def sanitize_lawrence_name(raw_name: str) -> str:
    """Clean a user-chosen Lawrence instance name into a safe 2..40 char display name."""
    cleaned = _VALID_NAME_RE.sub("", str(raw_name or "")).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)[:40].strip()
    return cleaned


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (name or "lawrence").lower()).strip("-")
    return (s[:20] or "lawrence")


def _new_instance_id(name: str) -> str:
    return f"{_slugify(name)}-{uuid.uuid4().hex[:6]}"


def _read_env_lawrence_name(env_path: Path = ENV_FILE) -> str:
    env_val = sanitize_lawrence_name(os.getenv("LAWRENCE_NAME", ""))
    if env_val:
        return env_val
    if env_path.is_file():
        try:
            for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or not line.startswith("LAWRENCE_NAME="):
                    continue
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                cleaned = sanitize_lawrence_name(val)
                if cleaned:
                    return cleaned
        except OSError:
            pass
    return ""


def _write_env_lawrence_name(name: str, env_path: Path = ENV_FILE) -> None:
    """Update or append `LAWRENCE_NAME=<name>` in `.env` when `.env` exists (non-fatal)."""
    if not env_path.is_file():
        return
    try:
        lines = env_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        out = []
        replaced = False
        for ln in lines:
            if ln.strip().startswith("LAWRENCE_NAME="):
                out.append(f"LAWRENCE_NAME={name}")
                replaced = True
            else:
                out.append(ln)
        if not replaced:
            out.append(f"LAWRENCE_NAME={name}")
        env_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    except OSError:
        pass


def get_lawrence_identity(
    identity_file: Optional[Path] = None,
    env_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Return the active Lawrence instance identity (`name`, `instance_id`, `needs_naming`, `owner_label`).

    On a brand-new installation where neither `lawrence_identity.json` nor `LAWRENCE_NAME`
    has been configured by the user, `needs_naming` is True so the UI / setup script prompts
    the user to pick a name for their new Lawrence.
    """
    id_path = Path(identity_file or IDENTITY_FILE)
    ep = Path(env_path or ENV_FILE)

    saved: Dict[str, Any] = {}
    if id_path.is_file():
        try:
            obj = json.loads(id_path.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(obj, dict):
                saved = obj
        except Exception:
            saved = {}

    env_name = _read_env_lawrence_name(ep)
    if saved.get("name"):
        name = sanitize_lawrence_name(str(saved["name"])) or "Lawrence"
        named_by_user = bool(saved.get("named_by_user", True))
        instance_id = str(saved.get("instance_id") or _new_instance_id(name))
        owner_label = str(saved.get("owner_label") or "").strip()[:80]
        return {
            "name": name,
            "instance_id": instance_id,
            "named_by_user": named_by_user,
            "needs_naming": not named_by_user,
            "owner_label": owner_label,
            "updated_at": str(saved.get("updated_at") or ""),
        }

    if env_name:
        identity = {
            "name": env_name,
            "instance_id": _new_instance_id(env_name),
            "named_by_user": True,
            "needs_naming": False,
            "owner_label": str(os.getenv("LAWRENCE_OWNER_LABEL", "")).strip()[:80],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            id_path.parent.mkdir(parents=True, exist_ok=True)
            id_path.write_text(json.dumps(identity, indent=2), encoding="utf-8")
        except OSError:
            pass
        return identity

    # Fresh unnamed installation: keep default display label "Lawrence" until user picks their own name
    return {
        "name": "Lawrence",
        "instance_id": _new_instance_id("lawrence"),
        "named_by_user": False,
        "needs_naming": True,
        "owner_label": "",
        "updated_at": "",
    }


def set_lawrence_identity(
    name: str,
    *,
    owner_label: str = "",
    identity_file: Optional[Path] = None,
    env_path: Optional[Path] = None,
    persist_env: bool = True,
) -> Dict[str, Any]:
    """Persist a user-chosen name for this Lawrence instance."""
    cleaned = sanitize_lawrence_name(name)
    if len(cleaned) < 2:
        raise ValueError("Please pick a bot name with at least 2 alphanumeric characters.")
    id_path = Path(identity_file or IDENTITY_FILE)
    ep = Path(env_path or ENV_FILE)
    prev = get_lawrence_identity(identity_file=id_path, env_path=ep)
    prev_id = str(prev.get("instance_id") or "")
    # Keep stable suffix if already assigned so historical credits remain linkable
    suffix = prev_id.rsplit("-", 1)[-1] if "-" in prev_id else uuid.uuid4().hex[:6]
    identity = {
        "name": cleaned,
        "instance_id": f"{_slugify(cleaned)}-{suffix}",
        "named_by_user": True,
        "needs_naming": False,
        "owner_label": sanitize_lawrence_name(owner_label)[:80] if owner_label else str(prev.get("owner_label") or ""),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    id_path.parent.mkdir(parents=True, exist_ok=True)
    id_path.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    os.environ["LAWRENCE_NAME"] = cleaned
    if persist_env:
        _write_env_lawrence_name(cleaned, env_path=ep)
    return identity


def format_bot_credit(
    bot_role: str = "ScienceBot",
    *,
    model_version: str = "",
    lawrence_name: Optional[str] = None,
    identity_file: Optional[Path] = None,
) -> str:
    """Format a canonical attribution badge for any bot adding to the Knowledge Base.

    Examples:
      - `Lawrence · ScienceBot Mk8 (8B)`
      - `Atlas · ScienceBot (sciencebot-mk8-8b)`
      - `Nova · MathWhiz`
      - `Kepler · CodeBot 3.0`
    """
    lname = sanitize_lawrence_name(lawrence_name or "") or get_lawrence_identity(identity_file=identity_file)["name"]
    role = str(bot_role or "ScienceBot").strip()
    ver = str(model_version or "").strip()
    if role.lower() == "sciencebot" and ver:
        v_low = ver.lower()
        m = re.search(r"mk(\d+)", v_low)
        if m:
            role_label = f"ScienceBot Mk{m.group(1)}"
        else:
            role_label = f"ScienceBot ({ver})"
    elif role.lower() == "codebot" and ver:
        role_label = f"CodeBot ({ver})"
    elif role.lower() == "mathwhiz":
        role_label = "MathWhiz"
    elif role.lower() in ("lawrence", "metabrain", "meta-brain"):
        return f"{lname} · Meta-Brain"
    else:
        role_label = f"{role} ({ver})" if ver else role
    return f"{lname} · {role_label}"
