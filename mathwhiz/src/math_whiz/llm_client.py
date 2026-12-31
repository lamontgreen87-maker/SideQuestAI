"""Shared OpenAI-compatible HTTP client with provider URL normalization & rate limiting.

Supports local Ollama (`127.0.0.1`, `host.docker.internal:11434`), Runpod pods/serverless,
and external OpenAI-compatible providers (Google Gemini `/v1beta/openai`, Groq `/openai/v1`,
OpenRouter `/api/v1`, Cerebras, Mistral, Together, OpenAI) without duplicating transport logic.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

_LOCAL_HOST_TOKENS: tuple[str, ...] = (
    "127.0.0.1",
    "localhost",
    "host.docker.internal",
    ":11434",
    "-11434.proxy.runpod.net",
)
_EXPLICIT_VERSIONED_PREFIX_RE = re.compile(r"/(?:v\d+(?:alpha|beta)?(?:/openai)?|openai)$", re.IGNORECASE)

_RATE_LOCK = threading.Lock()
_LAST_REMOTE_CALL_TS = 0.0
_COOLDOWN_UNTIL_TS = 0.0
_REMOTE_DAILY_DAY = ""
_REMOTE_DAILY_COUNT = 0

_OLLAMA_TAGS_LOCK = threading.Lock()
_OLLAMA_TAGS_CACHE: dict[str, tuple[float, tuple[str, ...]]] = {}
_MATH_MODEL_PRIORITY: tuple[str, ...] = (
    "goedel-prover-8b-v2",
    "goedel-prover-8b",
    "codebot-3.0-8b",
    "mathwhiz-distill:1.5b",
    "qwen2.5-coder:14b",
    "qwen2.5-coder:32b",
    "qwen2.5-coder:7b",
    "qwen2.5-math:7b",
    "qwen2.5:14b",
    "qwen2.5:7b",
)


def is_local_llm_url(base_url: str) -> bool:
    """Return True when `base_url` targets a local or tunneled Ollama instance."""
    low = str(base_url or "").strip().lower()
    return bool(low and any(tok in low for tok in _LOCAL_HOST_TOKENS))


def _ollama_origin(base_url: str) -> str:
    clean = str(base_url or "").strip().rstrip("/")
    if not clean:
        return ""
    parsed = urllib.parse.urlsplit(clean if "://" in clean else f"http://{clean}")
    if not parsed.scheme or not parsed.netloc:
        return ""
    return f"{parsed.scheme}://{parsed.netloc}"


def clear_ollama_model_cache() -> None:
    """Clear the cached `/api/tags` probe results (mainly for tests or post-distill reload)."""
    with _OLLAMA_TAGS_LOCK:
        _OLLAMA_TAGS_CACHE.clear()


def list_local_ollama_models(
    base_url: str,
    *,
    ttl_s: float = 20.0,
    timeout_s: float = 0.75,
) -> tuple[str, ...] | None:
    """Query local Ollama `/api/tags` with a short TTL cache; returns None when unreachable."""
    if not is_local_llm_url(base_url):
        return None
    origin = _ollama_origin(base_url)
    if not origin:
        return None
    now = time.monotonic()
    with _OLLAMA_TAGS_LOCK:
        cached = _OLLAMA_TAGS_CACHE.get(origin)
        if cached is not None and (now - cached[0]) < float(ttl_s):
            return cached[1]
    try:
        req = urllib.request.Request(f"{origin}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="ignore"))
        names = tuple(
            str(m.get("name") or "").strip()
            for m in (raw.get("models") or [])
            if isinstance(m, dict) and str(m.get("name") or "").strip()
        )
    except Exception:
        return None
    with _OLLAMA_TAGS_LOCK:
        _OLLAMA_TAGS_CACHE[origin] = (time.monotonic(), names)
    return names


def resolve_local_math_model(
    base_url: str,
    requested_model: str,
    *,
    allow_sciencebot: bool = False,
) -> str:
    """Prefer installed math/code Ollama models (`mathwhiz-distill:1.5b` / `qwen2.5-coder:14b`) over science-only or missing tags."""
    req = str(requested_model or "").strip()
    if not is_local_llm_url(base_url):
        return req
    if os.environ.get("MATH_WHIZ_STRICT_MODEL", "").strip().lower() in {"1", "true", "yes"}:
        return req
    installed = list_local_ollama_models(base_url)
    if not installed:
        return req

    inst_map = {m.lower(): m for m in installed}

    def _match_installed(name: str) -> str | None:
        low = str(name or "").strip().lower()
        if not low:
            return None
        if low in inst_map:
            return inst_map[low]
        if ":" not in low and f"{low}:latest" in inst_map:
            return inst_map[f"{low}:latest"]
        return None

    best_math: str | None = None
    for cand in _MATH_MODEL_PRIORITY:
        hit = _match_installed(cand)
        if hit:
            best_math = hit
            break
    if best_math is None:
        for pref in ("mathwhiz-distill", "qwen2.5-coder", "qwen2.5-math", "deepseek-coder", "deepseek-math", "qwen2.5:"):
            for m in installed:
                if pref in m.lower():
                    best_math = m
                    break
            if best_math is not None:
                break

    if req:
        req_is_sciencebot = "sciencebot" in req.lower()
        req_hit = _match_installed(req)
        if req_hit and (allow_sciencebot or not req_is_sciencebot or best_math is None):
            return req_hit
        if best_math is not None:
            return best_math
        return req
    return best_math or installed[0]


def resolve_chat_completions_url(base_url: str) -> str:
    """Normalize provider base URLs (including Gemini `/v1beta/openai` and `/v1`) to `/chat/completions`."""
    clean = str(base_url or "").strip().rstrip("/")
    if not clean:
        return ""
    if clean.endswith("/chat/completions"):
        return clean
    if _EXPLICIT_VERSIONED_PREFIX_RE.search(clean):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


def _apply_remote_rate_limit(endpoint: str) -> str | None:
    """Enforce optional external-API pacing, cooldown, and daily cap; returns block reason if skipped."""
    global _LAST_REMOTE_CALL_TS, _REMOTE_DAILY_DAY, _REMOTE_DAILY_COUNT
    if is_local_llm_url(endpoint):
        return None
    raw_min = str(os.environ.get("MATH_WHIZ_LLM_MIN_INTERVAL_SEC", "") or "").strip()
    try:
        min_interval = max(0.0, float(raw_min)) if raw_min else 0.0
    except ValueError:
        min_interval = 0.0
    raw_cap = str(os.environ.get("MATH_WHIZ_LLM_DAILY_CAP", "") or "").strip()
    try:
        daily_cap = max(0, int(raw_cap)) if raw_cap else 0
    except ValueError:
        daily_cap = 0

    today = time.strftime("%Y-%m-%d", time.gmtime())
    with _RATE_LOCK:
        if _REMOTE_DAILY_DAY != today:
            _REMOTE_DAILY_DAY = today
            _REMOTE_DAILY_COUNT = 0
        now = time.monotonic()
        if _COOLDOWN_UNTIL_TS > now:
            return f"rate_limit_cooldown_{round(_COOLDOWN_UNTIL_TS - now, 2)}s"
        if daily_cap > 0 and _REMOTE_DAILY_COUNT >= daily_cap:
            return "daily_cap_reached"
        wait_s = (_LAST_REMOTE_CALL_TS + min_interval) - now if (min_interval > 0.0 and _LAST_REMOTE_CALL_TS > 0.0) else 0.0

    if wait_s > 0.0:
        time.sleep(min(wait_s, 15.0))

    today_after = time.strftime("%Y-%m-%d", time.gmtime())
    with _RATE_LOCK:
        if _REMOTE_DAILY_DAY != today_after:
            _REMOTE_DAILY_DAY = today_after
            _REMOTE_DAILY_COUNT = 0
        now_after = time.monotonic()
        if _COOLDOWN_UNTIL_TS > now_after:
            return f"rate_limit_cooldown_{round(_COOLDOWN_UNTIL_TS - now_after, 2)}s"
        if daily_cap > 0 and _REMOTE_DAILY_COUNT >= daily_cap:
            return "daily_cap_reached"
        _LAST_REMOTE_CALL_TS = now_after
        _REMOTE_DAILY_COUNT += 1
    return None


def _note_rate_limit_backoff(retry_after: str | None) -> None:
    """Record a bounded global cooldown after HTTP 429 from an external provider."""
    global _COOLDOWN_UNTIL_TS
    delay = 15.0
    if retry_after:
        try:
            delay = max(2.0, min(60.0, float(retry_after.strip())))
        except ValueError:
            delay = 15.0
    with _RATE_LOCK:
        _COOLDOWN_UNTIL_TS = max(_COOLDOWN_UNTIL_TS, time.monotonic() + delay)


def extract_chat_text(raw_resp: dict[str, Any] | None) -> str:
    """Extract assistant content cleanly, stripping `<think>` blocks."""
    if not isinstance(raw_resp, dict):
        return ""
    msg = (raw_resp.get("choices") or [{}])[0].get("message") or {}
    txt = str(
        msg.get("content")
        or msg.get("reasoning")
        or msg.get("reasoning_content")
        or raw_resp.get("response")
        or ""
    )
    return re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()


def post_chat_completions(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    api_key: str = "",
    temperature: float = 0.2,
    max_tokens: int | None = None,
    json_mode: bool = True,
    reasoning_effort: str = "",
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    """Send an OpenAI-compatible chat request with safe fallback across providers."""
    endpoint = resolve_chat_completions_url(base_url)
    clean_model = str(model or "").strip()
    if not endpoint or not clean_model:
        return {"ok": False, "text": "", "raw": None, "error": "unconfigured"}

    if "api.runpod.ai" in endpoint and not str(api_key or "").strip():
        return {"ok": False, "text": "", "raw": None, "error": "missing_api_key"}

    block_reason = _apply_remote_rate_limit(endpoint)
    if block_reason is not None:
        return {"ok": False, "text": "", "raw": None, "error": block_reason}

    local = is_local_llm_url(endpoint)
    headers = {"Content-Type": "application/json", "User-Agent": "math-whiz/1.0"}
    if str(api_key or "").strip():
        headers["Authorization"] = f"Bearer {str(api_key).strip()}"
    if "openrouter.ai" in endpoint.lower():
        headers.setdefault("HTTP-Referer", "https://github.com/math-whiz/math-whiz")
        headers.setdefault("X-Title", "Math Whiz")

    base_payload: dict[str, Any] = {
        "model": clean_model,
        "temperature": float(temperature),
        "messages": messages,
    }
    if max_tokens is not None and int(max_tokens) > 0:
        base_payload["max_tokens"] = int(max_tokens)

    payload_obj = dict(base_payload)
    used_extras = False
    if local:
        if json_mode:
            payload_obj["format"] = "json"
        eff_local_reason = str(reasoning_effort or os.environ.get("MATH_WHIZ_LOCAL_REASONING_EFFORT", "") or "").strip()
        if eff_local_reason:
            payload_obj["reasoning_effort"] = eff_local_reason
        if max_tokens is not None and int(max_tokens) > 0:
            eff_pred = int(max_tokens)
            if "sciencebot" in clean_model.lower() and eff_local_reason.lower() != "none":
                eff_pred = max(eff_pred, 1200)
            payload_obj["options"] = {"num_predict": eff_pred}
    else:
        if json_mode:
            payload_obj["response_format"] = {"type": "json_object"}
            used_extras = True
        if reasoning_effort:
            payload_obj["reasoning_effort"] = str(reasoning_effort).strip()
            used_extras = True

    raw_resp: dict[str, Any] | None = None
    last_err = ""
    for attempt in range(2):
        body = json.dumps(payload_obj).encode("utf-8")
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as err:
            last_err = f"http_{err.code}"
            if err.code == 429 and not local:
                _note_rate_limit_backoff(err.headers.get("Retry-After") if err.headers else None)
                return {"ok": False, "text": "", "raw": None, "error": last_err}
            if attempt == 0 and used_extras and err.code in (400, 422):
                payload_obj = dict(base_payload)
                used_extras = False
                continue
            return {"ok": False, "text": "", "raw": None, "error": last_err}
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, Exception) as exc:
            return {"ok": False, "text": "", "raw": None, "error": str(exc)}

    text = extract_chat_text(raw_resp)
    return {"ok": bool(isinstance(raw_resp, dict)), "text": text, "raw": raw_resp, "error": ""}
