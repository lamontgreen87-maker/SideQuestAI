"""Streaming multimodal LLM client for Ollama (native /api/chat) and LM Studio / OpenAI-compatible APIs."""

from __future__ import annotations

import base64
import io
import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

VISION_MODEL_HINTS = (
    "gemma4",
    "gemma3",
    "qwen3.5",
    "qwen2.5vl",
    "qwen2.5-vl",
    "qwen3-vl",
    "llava",
    "minicpm-v",
    "pixtral",
    "llama3.2-vision",
    "bakllava",
    "moondream",
)


def encode_image_for_llm(file_path: str | Path, max_dim: int = 1280) -> tuple[str, str] | None:
    """Load an image file, resize for fast 16GB VRAM inference, and return (mime_type, base64_data)."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        return None
    try:
        from PIL import Image

        with Image.open(path) as img:
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            elif img.mode == "L":
                img = img.convert("RGB")
            w, h = img.size
            if max(w, h) > max_dim:
                scale = max_dim / max(w, h)
                img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=82, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return "image/jpeg", b64
    except Exception:
        try:
            raw = path.read_bytes()
            ext = path.suffix.lower().lstrip(".")
            mime = f"image/{'jpeg' if ext in {'jpg', 'jpeg'} else ext or 'png'}"
            return mime, base64.b64encode(raw).decode("ascii")
        except OSError:
            return None


@dataclass
class StreamChunk:
    kind: str  # "content" | "thought" | "tool_calls" | "metrics"
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


class ThinkTagSplitter:
    """Splits inline <think>...</think> tags in streamed content into thought vs content chunks."""

    def __init__(self) -> None:
        self.in_think = False
        self.buffer = ""

    def feed(self, text: str) -> list[tuple[str, str]]:
        self.buffer += text
        out: list[tuple[str, str]] = []
        while self.buffer:
            if not self.in_think:
                idx = self.buffer.find("<think>")
                if idx != -1:
                    if idx > 0:
                        out.append(("content", self.buffer[:idx]))
                    self.buffer = self.buffer[idx + len("<think>") :]
                    self.in_think = True
                    continue
                hold = 0
                for n in range(1, len("<think>")):
                    if self.buffer.endswith("<think>"[:n]):
                        hold = n
                        break
                emit = self.buffer[: len(self.buffer) - hold] if hold else self.buffer
                if emit:
                    out.append(("content", emit))
                self.buffer = self.buffer[len(emit) :]
                break
            else:
                idx = self.buffer.find("</think>")
                if idx != -1:
                    if idx > 0:
                        out.append(("thought", self.buffer[:idx]))
                    self.buffer = self.buffer[idx + len("</think>") :]
                    self.in_think = False
                    continue
                hold = 0
                for n in range(1, len("</think>")):
                    if self.buffer.endswith("</think>"[:n]):
                        hold = n
                        break
                emit = self.buffer[: len(self.buffer) - hold] if hold else self.buffer
                if emit:
                    out.append(("thought", emit))
                self.buffer = self.buffer[len(emit) :]
                break
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self.buffer:
            return []
        kind = "thought" if self.in_think else "content"
        rem = self.buffer
        self.buffer = ""
        return [(kind, rem)]


def parse_fallback_tool_calls(content: str, allowed_names: set[str]) -> list[dict[str, Any]]:
    """Extract fallback tool calls if a local model emits <tool_call>{...}</tool_call> in text."""
    found: list[dict[str, Any]] = []
    for match in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.DOTALL):
        try:
            obj = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        arguments = obj.get("arguments", {})
        if isinstance(name, str) and name in allowed_names:
            found.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:10]}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
                    },
                }
            )
    return found


class LLMClient:
    """Unified streaming multimodal client supporting Ollama native API and OpenAI-compatible endpoints."""

    def __init__(self) -> None:
        self._vision_cache: dict[tuple[str, str], bool] = {}

    async def supports_vision(self, settings: dict[str, Any]) -> bool:
        if not hasattr(self, "_vision_cache"):
            self._vision_cache = {}
        provider = str(settings.get("provider") or "ollama").lower()
        model = str(settings.get("model") or "").strip()
        cache_key = (provider, model.lower())
        if cache_key in self._vision_cache:
            return self._vision_cache[cache_key]

        if provider != "ollama":
            self._vision_cache[cache_key] = True
            return True

        ollama_host = str(settings.get("ollama_host") or "http://127.0.0.1:11434").rstrip("/")
        detected: bool | None = None
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(connect=2.0, read=3.0, write=2.0, pool=2.0)) as client:
                resp = await client.post(f"{ollama_host}/api/show", json={"model": model})
                if resp.status_code == 200:
                    data = resp.json()
                    caps = [str(c).lower() for c in (data.get("capabilities") or [])]
                    if caps:
                        detected = "vision" in caps
                    elif data.get("projector_info"):
                        detected = True
        except Exception:
            pass

        if detected is None:
            low = model.lower()
            detected = any(hint in low for hint in VISION_MODEL_HINTS)

        self._vision_cache[cache_key] = detected
        return detected

    async def inspect_gpu_queue(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Inspect Ollama /api/ps to report Lawrence GPU co-residency and queue state."""
        host = (settings.get("ollama_host") or "http://127.0.0.1:11434").rstrip("/")
        target = str(settings.get("model") or "").strip().lower()
        target_base = target.split(":")[0]
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(1.8)) as client:
                r = await client.get(f"{host}/api/ps")
                r.raise_for_status()
                models = (r.json() or {}).get("models") or []
        except Exception:
            return {
                "loaded_models": [],
                "vram_used_gb": 0.0,
                "lawrence_active": False,
                "co_resident": False,
            }
        loaded_names: list[str] = []
        vram_bytes = 0
        lawrence_active = False
        co_resident = False
        for m in models:
            name = str(m.get("name") or m.get("model") or "").strip()
            if not name:
                continue
            loaded_names.append(name)
            vram_bytes += int(m.get("size_vram") or 0)
            low = name.lower()
            if any(k in low for k in ("sciencebot", "codebot", "mathwhiz")):
                lawrence_active = True
            if low == target or low.split(":")[0] == target_base:
                co_resident = True
        return {
            "loaded_models": loaded_names,
            "vram_used_gb": round(vram_bytes / (1024 ** 3), 2),
            "lawrence_active": lawrence_active,
            "co_resident": co_resident,
        }

    async def stream_chat(
        self,
        settings: dict[str, Any],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AsyncIterator[StreamChunk]:
        provider = str(settings.get("provider") or "ollama").lower()
        if provider == "ollama":
            async for chunk in self._stream_ollama(settings, messages, tools):
                yield chunk
        else:
            async for chunk in self._stream_openai_compat(settings, messages, tools):
                yield chunk

    async def _stream_ollama(
        self,
        settings: dict[str, Any],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AsyncIterator[StreamChunk]:
        ollama_host = str(settings.get("ollama_host") or "http://127.0.0.1:11434").rstrip("/")
        url = f"{ollama_host}/api/chat"

        ollama_messages: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            item: dict[str, Any] = {"role": role, "content": msg.get("content") or ""}
            if msg.get("images"):
                b64_list: list[str] = []
                for img_path in msg["images"]:
                    encoded = encode_image_for_llm(img_path)
                    if encoded:
                        b64_list.append(encoded[1])
                if b64_list:
                    item["images"] = b64_list
            if role == "assistant" and msg.get("tool_calls"):
                tc_list = []
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            raw_args = json.loads(raw_args) if raw_args.strip() else {}
                        except json.JSONDecodeError:
                            raw_args = {}
                    tc_list.append({"function": {"name": fn.get("name", ""), "arguments": raw_args}})
                item["tool_calls"] = tc_list
            if role == "tool" and msg.get("tool_name"):
                item["tool_name"] = msg["tool_name"]
            ollama_messages.append(item)

        cpu_only = bool(settings.get("cpu_only", False))
        target_model = str(settings.get("model", "qwen3:14b"))
        num_ctx = int(settings.get("num_ctx", 8192))

        # Cooperate cleanly with Lawrence / ScienceBot on the RX 9060 XT:
        # match Lawrence's 4096 num_ctx when co-resident so Ollama reuses the exact loaded model
        # without eviction/reloading, and use a short keep_alive when swapping in a heavy model.
        q_info = await self.inspect_gpu_queue(settings) if not cpu_only else {
            "lawrence_active": False, "co_resident": False, "loaded_models": [], "vram_used_gb": 0.0
        }
        lawrence_active = bool(q_info.get("lawrence_active"))
        co_resident = bool(q_info.get("co_resident"))
        if cpu_only:
            eff_ctx = min(num_ctx, 8192)
        elif lawrence_active and co_resident:
            # Match exact Lawrence loaded context (codebot-8b=3072, sciencebot=4096) so Ollama NEVER reloads VRAM!
            eff_ctx = min(num_ctx, 3072 if "codebot" in target_model.lower() else 4096)
        elif lawrence_active:
            # Non-co-resident heavy models (e.g. gemma4:12b) keep 8192 for full tool schemas + short keep_alive
            eff_ctx = min(num_ctx, 8192)
        else:
            eff_ctx = num_ctx

        options: dict[str, Any] = {
            "temperature": float(settings.get("temperature", 0.2)),
            "num_ctx": eff_ctx,
        }
        if cpu_only:
            options["num_gpu"] = 0

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": ollama_messages,
            "stream": True,
            "options": options,
        }
        if tools:
            payload["tools"] = tools
        if not cpu_only and lawrence_active:
            # Co-resident models stay hot with Lawrence; heavy models yield VRAM back quickly
            payload["keep_alive"] = "24h" if co_resident else "90s"
        if settings.get("thinking_enabled") is False:
            payload["think"] = False

        splitter = ThinkTagSplitter()
        collected_calls: list[dict[str, Any]] = []

        timeout = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            for attempt in range(2):
                async with client.stream("POST", url, json=payload) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="replace")
                        if attempt == 0 and resp.status_code == 400 and "does not support tools" in body.lower() and payload.get("tools"):
                            payload = {k: v for k, v in payload.items() if k != "tools"}
                            continue
                        raise RuntimeError(f"Ollama API error ({resp.status_code}): {body[:400]}")

                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if data.get("error"):
                            raise RuntimeError(f"Ollama error: {data['error']}")

                        msg_part = data.get("message") or {}
                        thinking = msg_part.get("thinking")
                        if thinking:
                            yield StreamChunk(kind="thought", text=thinking)

                        content = msg_part.get("content")
                        if content:
                            for kind, piece in splitter.feed(content):
                                yield StreamChunk(kind=kind, text=piece)

                        if msg_part.get("tool_calls"):
                            for tc in msg_part["tool_calls"]:
                                fn = tc.get("function") or {}
                                args_val = fn.get("arguments", {})
                                collected_calls.append(
                                    {
                                        "id": tc.get("id") or f"call_{uuid.uuid4().hex[:10]}",
                                        "type": "function",
                                        "function": {
                                            "name": fn.get("name", ""),
                                            "arguments": args_val
                                            if isinstance(args_val, str)
                                            else json.dumps(args_val),
                                        },
                                    }
                                )

                        if data.get("done"):
                            for kind, piece in splitter.flush():
                                yield StreamChunk(kind=kind, text=piece)
                            eval_count = data.get("eval_count") or 0
                            eval_dur_ns = data.get("eval_duration") or 0
                            prompt_tokens = data.get("prompt_eval_count") or 0
                            tok_per_sec = (
                                round(eval_count / (eval_dur_ns / 1e9), 1)
                                if eval_count and eval_dur_ns
                                else None
                            )
                            yield StreamChunk(
                                kind="metrics",
                                metrics={
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": eval_count,
                                    "tokens_per_sec": tok_per_sec,
                                },
                            )
                    break

        if collected_calls:
            yield StreamChunk(kind="tool_calls", tool_calls=collected_calls)

    async def _stream_openai_compat(
        self,
        settings: dict[str, Any],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AsyncIterator[StreamChunk]:
        base_url = str(settings.get("base_url") or "http://127.0.0.1:1234/v1").rstrip("/")
        url = f"{base_url}/chat/completions"
        api_key = str(settings.get("api_key") or "local")

        oai_messages: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            text_content = msg.get("content") or ""
            imgs = msg.get("images") or []
            if imgs and role == "user":
                parts: list[dict[str, Any]] = []
                if text_content:
                    parts.append({"type": "text", "text": text_content})
                for img_path in imgs:
                    encoded = encode_image_for_llm(img_path)
                    if encoded:
                        mime, b64 = encoded
                        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
                item: dict[str, Any] = {"role": role, "content": parts if parts else text_content}
            else:
                item = {"role": role, "content": text_content}
            if role == "assistant" and msg.get("tool_calls"):
                item["tool_calls"] = msg["tool_calls"]
            if role == "tool" and msg.get("tool_call_id"):
                item["tool_call_id"] = msg["tool_call_id"]
                if msg.get("tool_name"):
                    item["name"] = msg["tool_name"]
            oai_messages.append(item)

        payload: dict[str, Any] = {
            "model": settings.get("model", "local-model"),
            "messages": oai_messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": float(settings.get("temperature", 0.2)),
            "stream": True,
        }

        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        splitter = ThinkTagSplitter()
        tc_acc: dict[int, dict[str, Any]] = {}

        timeout = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", url, json=payload, headers=headers) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise RuntimeError(f"LLM API error ({resp.status_code}): {body[:400]}")

                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = data.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    if reasoning:
                        yield StreamChunk(kind="thought", text=reasoning)

                    content = delta.get("content")
                    if content:
                        for kind, piece in splitter.feed(content):
                            yield StreamChunk(kind=kind, text=piece)

                    for tc_delta in delta.get("tool_calls") or []:
                        idx = int(tc_delta.get("index", 0))
                        entry = tc_acc.setdefault(
                            idx,
                            {
                                "id": tc_delta.get("id") or f"call_{uuid.uuid4().hex[:10]}",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc_delta.get("id"):
                            entry["id"] = tc_delta["id"]
                        fn = tc_delta.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]

                    if data.get("usage"):
                        u = data["usage"]
                        yield StreamChunk(
                            kind="metrics",
                            metrics={
                                "prompt_tokens": u.get("prompt_tokens", 0),
                                "completion_tokens": u.get("completion_tokens", 0),
                                "tokens_per_sec": None,
                            },
                        )

        for kind, piece in splitter.flush():
            yield StreamChunk(kind=kind, text=piece)

        if tc_acc:
            ordered = [tc_acc[i] for i in sorted(tc_acc.keys())]
            yield StreamChunk(kind="tool_calls", tool_calls=ordered)


async def check_provider_status(settings: dict[str, Any]) -> dict[str, Any]:
    """Query Ollama or LM Studio for reachability, available models, and active VRAM usage."""
    provider = str(settings.get("provider") or "ollama").lower()
    timeout = httpx.Timeout(connect=3.0, read=5.0, write=3.0, pool=3.0)
    result: dict[str, Any] = {
        "provider": provider,
        "reachable": False,
        "models": [],
        "running_models": [],
        "vram_used_gb": 0.0,
        "error": None,
    }
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            if provider == "ollama":
                host = str(settings.get("ollama_host") or "http://127.0.0.1:11434").rstrip("/")
                tags_resp = await client.get(f"{host}/api/tags")
                tags_resp.raise_for_status()
                tags_data = tags_resp.json()
                result["reachable"] = True
                result["models"] = [
                    {
                        "id": m.get("name", ""),
                        "size_gb": round((m.get("size") or 0) / (1024**3), 2),
                        "parameter_size": (m.get("details") or {}).get("parameter_size", ""),
                        "quantization": (m.get("details") or {}).get("quantization_level", ""),
                    }
                    for m in tags_data.get("models") or []
                ]
                try:
                    ps_resp = await client.get(f"{host}/api/ps")
                    if ps_resp.status_code == 200:
                        ps_models = ps_resp.json().get("models") or []
                        vram_bytes = 0
                        running = []
                        for pm in ps_models:
                            vb = pm.get("size_vram") or 0
                            vram_bytes += vb
                            running.append(
                                {
                                    "name": pm.get("name", ""),
                                    "vram_gb": round(vb / (1024**3), 2),
                                    "size_gb": round((pm.get("size") or 0) / (1024**3), 2),
                                }
                            )
                        result["running_models"] = running
                        result["vram_used_gb"] = round(vram_bytes / (1024**3), 2)
                except Exception:
                    pass
            else:
                base_url = str(settings.get("base_url") or "http://127.0.0.1:1234/v1").rstrip("/")
                api_key = str(settings.get("api_key") or "local")
                resp = await client.get(
                    f"{base_url}/models",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                resp.raise_for_status()
                data = resp.json()
                result["reachable"] = True
                result["models"] = [
                    {"id": m.get("id", ""), "size_gb": None, "parameter_size": "", "quantization": ""}
                    for m in data.get("data") or []
                ]
    except Exception as exc:
        result["error"] = str(exc)
    return result
