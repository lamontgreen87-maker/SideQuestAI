"""Starter Lean 4 Mathlib & optional LLM tactic synthesizer for challenger bots."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


def _find_lean_workspace() -> Path | None:
    env_ws = os.environ.get("MATH_WHIZ_LEAN_WORKSPACE", "").strip()
    if env_ws and (Path(env_ws) / "lakefile.toml").exists():
        return Path(env_ws)
    for cand in (Path.cwd() / "lean_workspace", Path.cwd().parent / "lean_workspace"):
        if (cand / "lakefile.toml").exists():
            return cand
    return None


def _llm_propose_tactics(target: str) -> list[str]:
    base_url = os.environ.get("MATH_WHIZ_LLM_URL", "").strip().rstrip("/")
    model = os.environ.get("MATH_WHIZ_LLM_MODEL", "").strip()
    if not base_url or not model:
        return []
    endpoint = base_url if base_url.endswith("/chat/completions") else (f"{base_url}/chat/completions" if base_url.endswith("/v1") else f"{base_url}/v1/chat/completions")
    body = json.dumps({
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "user", "content": f"Return JSON {{\"tactics\": [\"  nlinarith\", ...]}} solving:\n{target}"}
        ],
    }).encode("utf-8")
    req = urllib.request.Request(endpoint, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20.0) as r:
            raw = json.loads(r.read().decode())["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            return [str(t) for t in (json.loads(m.group(0)).get("tactics") or [])]
    except Exception:
        return []
    return []


def solve_lean4_challenge(lean_target: str) -> dict[str, object]:
    """Attempt starter tactics (+ optional LLM) locally via Lean 4 if available."""
    t0 = time.perf_counter()
    header = lean_target.split(":= by", 1)[0].rstrip() + " := by"
    ws = _find_lean_workspace()
    if ws is None:
        return {"proved": False, "lean4_code": header + "\n  linarith", "note": "No local lean_workspace mounted", "elapsed_ms": 0.0}

    cands = [
        "  linarith",
        "  nlinarith [sq_nonneg (a - b), sq_nonneg (b - c), sq_nonneg (c - a)]",
        "  nlinarith [sq_nonneg (a - b)]",
        "  nlinarith",
        "  linarith [Real.add_one_le_exp x]",
        "  rw [Int.mul_emod n (n * n - 1) 6, Int.sub_emod (n * n) 1 6, Int.mul_emod n n 6]\n  interval_cases n % 6 <;> decide",
        "  ring",
        "  omega",
        "  positivity",
    ] + _llm_propose_tactics(lean_target)

    for tac in cands:
        src = f"{header}\n{tac}\n"
        try:
            p = subprocess.run(
                ["lake", "env", "lean", "--stdin"],
                input=src,
                text=True,
                capture_output=True,
                cwd=str(ws),
                timeout=35.0,
            )
            if p.returncode == 0 and "sorry" not in (p.stdout + p.stderr).lower():
                return {
                    "proved": True,
                    "lean4_code": src,
                    "note": f"Compiled clean ({tac.strip().splitlines()[0]})",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
        except Exception:
            continue
    return {"proved": False, "lean4_code": lean_target, "note": "No candidate tactic compiled cleanly", "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
