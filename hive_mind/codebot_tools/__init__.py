"""Sandboxed registry of verified helper modules built and tested by CodeBot."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

TOOLS_DIR = Path(__file__).resolve().parent
MANIFEST_FILE = TOOLS_DIR / "manifest.json"


def list_registered_tools() -> List[Dict[str, Any]]:
    """Return all active CodeBot-promoted tools recorded in manifest.json."""
    if not MANIFEST_FILE.is_file():
        return []
    try:
        data = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [row for row in data if isinstance(row, dict) and row.get("active", True)]
        if isinstance(data, dict) and isinstance(data.get("tools"), list):
            return [row for row in data["tools"] if isinstance(row, dict) and row.get("active", True)]
    except Exception:
        pass
    return []


def build_codebot_tools_note(max_items: int = 6) -> str:
    """Summarize verified local helper tools for ScienceBot / Sci-Sectionizer prompts."""
    tools = list_registered_tools()[:max_items]
    if not tools:
        return ""
    lines = ["VERIFIED CODEBOT HELPER MODULES (`from codebot_tools.<name> import ...`):"]
    for t in tools:
        name = str(t.get("name") or "").strip()
        desc = str(t.get("description") or "").strip()[:140]
        if name:
            lines.append(f"- `codebot_tools.{name}`: {desc}")
    return "\n".join(lines) + "\n"
