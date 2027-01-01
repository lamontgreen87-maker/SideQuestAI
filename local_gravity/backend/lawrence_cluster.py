"""Lawrence 4-Brain Cluster bridge for LocalGravity.

Unifies all 4 brains running on this PC inside LocalGravity:
  1. Lawrence Meta-Brain (:8000 /api/lawrence/*)
  2. ScienceBot Mk8 (sciencebot-mk8-8b:latest + science.db)
  3. CodeBot 8B (codebot-8b:latest + :8000 /api/codebot/*)
  4. MathBot / MathWhiz (:8765 + mathwhiz-distill:1.5b)
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import httpx

SCIENCE_BASE_URL = os.environ.get("SCIENCEBOT_UPSTREAM_URL", "http://127.0.0.1:8000").rstrip("/")
MATHBOT_BASE_URL = os.environ.get("MATHWHIZ_UPSTREAM_URL", "http://127.0.0.1:8765").rstrip("/")
SCIENCE_DB_PATH = Path(os.environ.get("SCIENCE_DB_PATH", r"C:\dt\hive_mind\memory\science.db"))

LAWRENCE_AGENT_ID = "lawrence-agent"

_AGENTIC_HINTS_RE = re.compile(
    r"\b(install|download|winget|choco|setup|set up|configure|open|launch|click|screenshot|screen|desktop|"
    r"window|kill|process|restart|folder|directory|workspace|move file|delete file|create file|edit file|"
    r"run command|powershell|terminal|pc|computer|unreal|ue5|visual studio|epic games|git commit|git push|"
    r"deploy|start server|stop server|check my pc|build .* project|make .* app|make .* game|automate|"
    r"schedule|search the web|browse|find on my pc|clipboard|notify|volume|play music|pause)\b",
    re.I,
)
_CODING_HINTS_RE = re.compile(
    r"\b(code|python|c\+\+|cpp|rust|javascript|typescript|html|css|sql|bash|script|function|class|regex|"
    r"algorithm|bug|debug|traceback|syntax|compile|refactor|api|json|yaml|blueprint|shader|codebot|unit test|pytest)\b",
    re.I,
)
_SCIENCE_HINTS_RE = re.compile(
    r"\b(physics|black hole|kerr|ligo|gwosc|gwtc|exoplanet|supernova|pantheon|gaia|cern|dimuon|iaea|nuclide|"
    r"superconductor|protein|pdb|ocean|buoy|climate|hypothesis|experiment|sciencebot|lawrence|rosetta|"
    r"relativity|quantum|astrophysics|cosmology|entropy|spectrum|coherence|frontier|chemistry|biology)\b",
    re.I,
)
_MATH_HINTS_RE = re.compile(
    r"\b(math|mathbot|mathwhiz|proof|prove|theorem|lemma|lean\s*4|mathlib|integral|integrate|derivative|"
    r"differentiate|eigenvalue|eigenvector|matrix|algebra|calculus|geometry|topology|number theory|prime|"
    r"conjecture|equation|solve for|simplify|factor|sympy|manifold|differential equation|polynomial|probability|combinatorics)\b",
    re.I,
)


async def _get_json(url: str, timeout_s: float = 6.0) -> dict[str, Any] | None:
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s)) as client:
            r = await client.get(url)
            if r.status_code == 200:
                data = r.json()
                return data if isinstance(data, dict) else {"items": data}
    except Exception:
        pass
    return None


async def get_cluster_status(ollama_host: str = "http://127.0.0.1:11434") -> dict[str, Any]:
    """Fetch unified live telemetry for Lawrence, ScienceBot Mk8, CodeBot, MathBot, and GPU VRAM."""
    ohost = (ollama_host or "http://127.0.0.1:11434").rstrip("/")
    law_data, sci_data, cb_data, mw_data, ps_data = await asyncio.gather(
        _get_json(f"{SCIENCE_BASE_URL}/api/lawrence/status"),
        _get_json(f"{SCIENCE_BASE_URL}/api/science/dual-progress"),
        _get_json(f"{SCIENCE_BASE_URL}/api/codebot/status"),
        _get_json(f"{MATHBOT_BASE_URL}/api/status"),
        _get_json(f"{ohost}/api/ps"),
    )

    loaded_vram: dict[str, float] = {}
    total_vram_gb = 0.0
    if isinstance(ps_data, dict):
        for m in ps_data.get("models") or []:
            nm = str(m.get("name") or m.get("model") or "")
            gb = round(int(m.get("size_vram") or 0) / (1024 ** 3), 2)
            if nm:
                loaded_vram[nm] = gb
                total_vram_gb += gb

    active_mission = (sci_data or {}).get("active_mission") or {}
    law_brain = (law_data or {}).get("brain") or law_data or {}

    return {
        "vram_used_gb": round(total_vram_gb, 2),
        "vram_total_gb": 16.0,
        "loaded_models": loaded_vram,
        "lawrence": {
            "online": law_data is not None,
            "equations": int(law_brain.get("rosetta_equations") or law_brain.get("equations_count") or 0),
            "directive": str((law_brain.get("active_directive") or {}).get("title") or law_brain.get("focus") or "")[:120],
        },
        "sciencebot": {
            "online": sci_data is not None,
            "model": str((sci_data or {}).get("model") or "sciencebot-mk8-8b"),
            "generation": str((sci_data or {}).get("active_generation") or "Mk8 (8B)"),
            "verified": int(active_mission.get("successful_sciences") or 0),
            "cycles": int(active_mission.get("total_cycles") or 0),
            "pass_pct": float(active_mission.get("pass_pct") or 0.0),
            "unique_leads": int(active_mission.get("unique_findings") or 0),
            "in_vram": any("sciencebot" in k.lower() for k in loaded_vram),
        },
        "codebot": {
            "online": cb_data is not None or any("codebot" in k.lower() for k in loaded_vram),
            "model": "codebot-3.0-8b:latest",
            "in_vram": any("codebot" in k.lower() for k in loaded_vram),
            "repairs_total": int((cb_data or {}).get("repairs_completed") or (cb_data or {}).get("total_repairs") or 0),
        },
        "mathbot": {
            "online": mw_data is not None,
            "equations": int((mw_data or {}).get("completed_equations") or 0),
            "theorems_proved": int((mw_data or {}).get("theorems_proved") or 0),
            "lean4_verified": int((mw_data or {}).get("lean4_verified") or 0),
            "frontier_proved": int((mw_data or {}).get("frontier_proved") or 0),
            "checkpoint": int(((mw_data or {}).get("active_checkpoint") or {}).get("id") or 0),
            "in_vram": any("mathwhiz" in k.lower() for k in loaded_vram),
        },
    }


def route_lawrence_agent_model(
    user_message: str,
    *,
    has_images: bool = False,
    loaded_models: list[str] | None = None,
    available_models: list[str] | None = None,
) -> tuple[str, str]:
    """4-Way Specialist Router for Lawrence Agent:
      1. Agentic PC work / file edits / installs / vision -> gemma4:12b
      2. Code / programming / debugging                   -> codebot-8b:latest
      3. Math / proofs / equations / Lean 4               -> mathwhiz-distill:1.5b
      4. Science / physics / general conversation         -> sciencebot-mk8-8b:latest
    """
    txt = (user_message or "").strip()

    # 1. Agentic PC work or attached images/screenshots -> Gemma 4 12B (full PC control + vision + 30 tools)
    if has_images or bool(_AGENTIC_HINTS_RE.search(txt)):
        return "gemma4:12b", ("Vision + Agentic → Gemma 4 12B" if has_images else "Agentic → Gemma 4 12B")

    # 2. Math / proofs / symbolic equations -> MathBot (mathwhiz-distill:1.5b)
    is_math = bool(_MATH_HINTS_RE.search(txt))
    is_code = bool(_CODING_HINTS_RE.search(txt))
    is_sci = bool(_SCIENCE_HINTS_RE.search(txt))

    if is_math and not is_code and not is_sci:
        return "mathwhiz-distill:1.5b", "Math → MathBot (1.5B)"

    # 3. Coding / programming / debugging -> CodeBot 3.0 8B (co-resident in VRAM)
    if is_code and not is_sci:
        return "codebot-3.0-8b:latest", "Code → CodeBot 3.0 (8B)"

    # 4. Science / research / general conversation -> ScienceBot Mk9 (co-resident in VRAM)
    if is_sci:
        return "sciencebot-mk9-8b:latest", "Science → ScienceBot Mk9"
    if is_math:
        return "mathwhiz-distill:1.5b", "Math → MathBot (1.5B)"
    return "sciencebot-mk9-8b:latest", "Conversation → ScienceBot Mk9"


def _search_science_db(query: str, limit: int = 5) -> list[dict[str, Any]]:
    if not SCIENCE_DB_PATH.is_file():
        return []
    tokens = [t.lower() for t in re.findall(r"[a-zA-Z0-9_]{3,}", query or "") if t.lower() not in {"the", "and", "for", "with", "from", "what", "how"}]
    try:
        con = sqlite3.connect(str(SCIENCE_DB_PATH), timeout=5.0)
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT id, created_at, domain, title, insight, novelty_score, data_first, sciencebot_version "
            "FROM articles WHERE verified=1 ORDER BY novelty_score DESC, created_at DESC LIMIT 120"
        ).fetchall()
        con.close()
    except Exception:
        return []
    scored: list[tuple[int, dict[str, Any]]] = []
    for r in rows:
        d = dict(r)
        blob = f"{d.get('title', '')} {d.get('domain', '')} {d.get('insight', '')}".lower()
        hits = sum(1 for tok in tokens if tok in blob) if tokens else 1
        if hits > 0:
            scored.append((hits * 100 + int(d.get("novelty_score") or 0), d))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            "id": d["id"],
            "title": d["title"],
            "domain": d["domain"],
            "novelty": d["novelty_score"],
            "data_first": bool(d["data_first"]),
            "version": d["sciencebot_version"],
            "insight": str(d["insight"] or "")[:240],
        }
        for _, d in scored[:limit]
    ]


async def _ask_ollama_specialist(
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    ollama_host: str = "http://127.0.0.1:11434",
    num_ctx: int = 3072,
    timeout_s: float = 90.0,
) -> str:
    ohost = (ollama_host or "http://127.0.0.1:11434").rstrip("/")
    payload = {
        "model": model,
        "stream": False,
        "keep_alive": "24h",
        "options": {"num_ctx": num_ctx, "temperature": 0.2, "num_predict": 1024},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=5.0)) as client:
            r = await client.post(f"{ohost}/api/chat", json=payload)
            r.raise_for_status()
            msg = (r.json() or {}).get("message") or {}
            txt = str(msg.get("content") or "").strip()
            if "</think>" in txt:
                txt = txt.split("</think>", 1)[1].strip()
            return txt or "(No response from specialist model)"
    except Exception as exc:
        return f"Specialist `{model}` error: {exc}"


async def consult_cluster(
    specialist: str,
    query: str = "",
    *,
    ollama_host: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """Collaborate directly with Lawrence, CodeBot, ScienceBot, or MathBot."""
    sp = (specialist or "status").strip().lower()
    q = (query or "").strip()

    if sp in {"status", "cluster_status", "all"}:
        st = await get_cluster_status(ollama_host)
        return {"ok": True, "specialist": "cluster_status", "output": json.dumps(st, indent=2)}

    if sp == "lawrence":
        st, eqs = await asyncio.gather(
            _get_json(f"{SCIENCE_BASE_URL}/api/lawrence/status"),
            _get_json(f"{SCIENCE_BASE_URL}/api/lawrence/equations"),
        )
        findings = _search_science_db(q, limit=4) if q else _search_science_db("", limit=4)
        out = {
            "lawrence_status": st or {"online": False},
            "rosetta_equations_sample": ((eqs or {}).get("equations") or (eqs or {}).get("items") or [])[:5],
            "matching_verified_findings": findings,
        }
        return {"ok": True, "specialist": "lawrence", "output": json.dumps(out, indent=2)}

    if sp == "codebot":
        if not q:
            st = await get_cluster_status(ollama_host)
            return {"ok": True, "specialist": "codebot", "output": json.dumps(st["codebot"], indent=2)}
        ans = await _ask_ollama_specialist(
            "codebot-3.0-8b:latest",
            "You are CodeBot 3.0 (8B, Qwen3-8B), the senior coding, debugging, and systems architecture specialist of the Lawrence 4-Brain Cluster. Provide clean, executable, production-ready code or exact PowerShell/C++/Python fixes.",
            q,
            ollama_host=ollama_host,
            num_ctx=3072,
        )
        return {"ok": True, "specialist": "codebot", "output": ans}

    if sp == "sciencebot":
        hits = _search_science_db(q, limit=5)
        ans = ""
        if q:
            ans = await _ask_ollama_specialist(
                "sciencebot-mk8-8b:latest",
                "You are ScienceBot Mk8 (8B), the empirical physics, real-data science, and hypothesis verification specialist of the Lawrence 4-Brain Cluster. Be concise, quantitative, and cite concrete methods or equations.",
                q,
                ollama_host=ollama_host,
                num_ctx=4096,
            )
        out = {"specialist_answer": ans, "verified_db_matches": hits}
        return {"ok": True, "specialist": "sciencebot", "output": json.dumps(out, indent=2)}

    if sp == "mathbot":
        mw_st, mw_fr = await asyncio.gather(
            _get_json(f"{MATHBOT_BASE_URL}/api/status"),
            _get_json(f"{MATHBOT_BASE_URL}/api/frontier?limit=6"),
        )
        ans = ""
        if q:
            ans = await _ask_ollama_specialist(
                "mathwhiz-distill:1.5b",
                "You are MathBot / MathWhiz, the formal mathematics, symbolic derivation, and Lean 4 theorem-proving specialist of the Lawrence 4-Brain Cluster. Give clear step-by-step math or Lean 4 proof sketches.",
                q,
                ollama_host=ollama_host,
                num_ctx=4096,
            )
        out = {
            "mathbot_live": {
                "online": mw_st is not None,
                "equations": (mw_st or {}).get("completed_equations"),
                "theorems_proved": (mw_st or {}).get("theorems_proved"),
                "lean4_verified": (mw_st or {}).get("lean4_verified"),
                "frontier_proved": (mw_st or {}).get("frontier_proved"),
            },
            "recent_frontier": ((mw_fr or {}).get("items") or (mw_fr or {}).get("frontier") or [])[:4],
            "mathbot_answer": ans,
        }
        return {"ok": True, "specialist": "mathbot", "output": json.dumps(out, indent=2)}

    return {
        "ok": False,
        "output": f"Unknown specialist '{specialist}'. Use one of: status, lawrence, codebot, sciencebot, mathbot.",
    }
