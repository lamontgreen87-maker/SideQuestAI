"""Exact math & equation solver using Ollama -> sandboxed Python/SymPy."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from typing import Dict, Optional

import requests

_MATH_KEYWORDS_RE = re.compile(
    r"\b(calculate|compute|solve|equation|integral|integrate|derivative|differentiate|"
    r"factor|simplify|expand|sqrt|log|ln|sin|cos|tan|atan|asin|acos|matrix|determinant|eigenvalue|"
    r"percent|percentage|convert|quadratic|polynomial|factorial|sum of|product of|"
    r"how much is|how many|divided by|multiplied by|"
    r"geometry|triangle|circle|sphere|cone|cylinder|torus|polygon|hexagon|pentagon|octagon|"
    r"tetrahedron|octahedron|dodecahedron|icosahedron|platonic|golden ratio|phi|fibonacci|"
    r"angle|radian|degree|hypotenuse|pythagorean|area|volume|surface area|perimeter|"
    r"circumference|radius|diameter|chord|arc|slope|distance|midpoint|vector|cross product|dot product)\b",
    re.IGNORECASE,
)
_EXPR_RE = re.compile(r"(?:\d\s*[\+\-\*\/\^\%=]\s*\d|\d+\s*%\s*of\s*\d+)", re.IGNORECASE)
_UNSAFE_RE = re.compile(
    r"\b(import\s+(os|sys|subprocess|socket|pathlib|shutil|urllib|requests|http|ctypes)|"
    r"from\s+(os|sys|subprocess|socket|pathlib|shutil|urllib|requests|http|ctypes)\b|"
    r"open\s*\(|exec\s*\(|eval\s*\(|__import__\s*\()",
    re.IGNORECASE,
)
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def looks_like_math(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    return bool(_EXPR_RE.search(t) or _MATH_KEYWORDS_RE.search(t))


def _extract_code(raw: str) -> str:
    m = _CODE_FENCE_RE.search(raw or "")
    if m:
        return m.group(1).strip()
    return (raw or "").strip().strip("`")


def _run_math_python(code: str, timeout_s: int = 6) -> tuple[bool, str]:
    if not code or _UNSAFE_RE.search(code):
        return False, "Blocked or empty math script"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode == 0 and out:
            return True, out[:1500]
        return False, (err or out or f"Exit code {proc.returncode}")[:600]
    except Exception as exc:
        return False, str(exc)


def solve_math_exact(user_text: str, model: str = "qwen2.5:3b") -> Optional[Dict[str, str]]:
    """Ask Ollama to translate the math question into Python/SymPy and execute it."""
    if not looks_like_math(user_text):
        return None

    sys_msg = (
        "You are a Python math & geometry translator. Given a user's math, geometry, or calculation request, "
        "output ONLY a short self-contained Python 3 script (using `sympy`, `sympy.geometry`, `math`, `fractions`, "
        "`decimal`, `numpy`, or `scipy`) that computes the exact answer (including symbolic/exact radical forms and "
        "decimal approximations for geometry/angles/areas/volumes) and `print()`s it clearly. "
        "Do NOT import os/sys/subprocess or open files. Output ONLY Python code."
    )
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_text},
    ]

    for _attempt in range(2):
        try:
            if model.startswith(("openrouter:", "groq:")):
                prefix, remote_model = model.split(":", 1)
                providers = {
                    "openrouter": (
                        "https://openrouter.ai/api/v1/chat/completions",
                        os.getenv("OPENROUTER_API_KEY") or "",
                    ),
                    "groq": (
                        "https://api.groq.com/openai/v1/chat/completions",
                        os.getenv("GROQ_API_KEY") or os.getenv("BRAIN_API_KEY") or "",
                    ),
                }
                endpoint_url, api_key = providers[prefix]
                r = requests.post(
                    endpoint_url,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"model": remote_model, "messages": messages, "temperature": 0.2},
                    timeout=(10, 45),
                )
                if not r.ok:
                    return None
                raw = ((r.json().get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
            else:
                r = requests.post(
                    "http://127.0.0.1:11434/api/chat",
                    json={"model": model, "messages": messages, "stream": False, "keep_alive": "30m"},
                    timeout=(10, 120),
                )
                if not r.ok:
                    return None
                raw = ((r.json().get("message") or {}).get("content") or "").strip()
            code = _extract_code(raw)
            ok, out = _run_math_python(code)
            if ok:
                return {"code": code, "output": out}
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"That Python code failed:\n{out}\nFix it and output ONLY valid Python code."})
        except Exception:
            return None
    return None

