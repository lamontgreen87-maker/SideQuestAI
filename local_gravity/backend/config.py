"""Configuration and RX 9060 XT 16GB presets for LocalGravity."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = APP_ROOT / "data"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
SCREENSHOTS_DIR = DATA_DIR / "screenshots"
UPLOADS_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "localgravity.db"
AUTH_FILE = DATA_DIR / "auth.json"
STATIC_DIR = APP_ROOT / "static"

DEFAULT_HOST = os.environ.get("LOCALGRAVITY_HOST", "0.0.0.0")
DEFAULT_PORT = int(os.environ.get("LOCALGRAVITY_PORT", "8420"))

DEFAULT_SETTINGS: dict[str, Any] = {
    "provider": "ollama",
    "base_url": "http://127.0.0.1:1234/v1",
    "ollama_host": "http://127.0.0.1:11434",
    "api_key": "local",
    "model": "qwen3:14b",
    "temperature": 0.2,
    "num_ctx": 8192,
    "cpu_only": False,
    "thinking_enabled": True,
    "max_steps": 20,
    "approval_mode": "ask_commands",  # ask_commands | auto | ask_all
    "plan_mode_default": False,
    "full_control_mode": True,
    "auth_enabled": True,
    "tool_packs": {
        "coding": True,
        "pc_control": True,
        "web_subagents": True,
        "memory_ollama": True,
    },
}

# Curated presets tuned for AMD Radeon RX 9060 XT 16GB (RDNA 4, Windows ROCm/Vulkan)
RX_9060_XT_PRESETS: list[dict[str, Any]] = [
    {
        "id": "navi-multibrain-head",
        "name": "✨ Navi · Multi-Brain Head (Fast 1.7B Voice + Auto-Chains All 4 Brains)",
        "ollama_tag": "navi-agent",
        "vram_estimate_gb": 1.2,
        "recommended_ctx": 4096,
        "vision": True,
        "strengths": "Fast English front-desk companion at the head of LocalGravity! Replies instantly on casual chat, delegates & chains PC Agent (Gemma 4 12B), CodeBot 3.0, ScienceBot Mk8, and MathWhiz automatically.",
    },
    {
        "id": "lawrence-4brain-agent",
        "name": "⚡ Lawrence 4-Brain Agent (Auto: CodeBot + ScienceBot + MathBot)",
        "ollama_tag": "lawrence-agent",
        "vram_estimate_gb": 5.7,
        "recommended_ctx": 4096,
        "vision": True,
        "strengths": "Unified 4-Brain Agent! Auto-routes across ScienceBot Mk8, CodeBot 8B, MathBot, and Lawrence (0 GB extra VRAM!) + switches to Gemma 4 automatically when you attach screenshots/photos.",
    },
    {
        "id": "sciencebot-mk8-coresident",
        "name": "ScienceBot Mk8 8B (Co-Resident w/ Lawrence · 0 GB Extra)",
        "ollama_tag": "sciencebot-mk8-8b:latest",
        "vram_estimate_gb": 5.7,
        "recommended_ctx": 4096,
        "vision": False,
        "strengths": "Already hot in RX 9060 XT VRAM for Lawrence! Shares parallel GPU slots with ZERO model eviction and native <think> reasoning.",
    },
    {
        "id": "codebot-8b-coresident",
        "name": "CodeBot 8B (Co-Resident w/ Lawrence · 0 GB Extra)",
        "ollama_tag": "codebot-8b:latest",
        "vram_estimate_gb": 4.7,
        "recommended_ctx": 4096,
        "vision": False,
        "strengths": "Already pinned in RX 9060 XT VRAM alongside Lawrence! Instant coding & PC-control replies with zero VRAM swapping.",
    },
    {
        "id": "gemma4-12b",
        "name": "Gemma 4 12B (Vision + PC Control + Coding)",
        "ollama_tag": "gemma4:12b",
        "vram_estimate_gb": 7.6,
        "recommended_ctx": 32768,
        "vision": True,
        "strengths": "Google's multimodal model — sees PC screenshots & phone photos, native tool calling; yields VRAM cleanly after 90s when Lawrence is active.",
    },
    {
        "id": "qwen3.5-9b",
        "name": "Qwen 3.5 9B (Fast Vision + Coding Agent)",
        "ollama_tag": "qwen3.5:9b",
        "vram_estimate_gb": 6.6,
        "recommended_ctx": 32768,
        "vision": True,
        "strengths": "Fast multimodal coding & tool-calling model leaving ~9 GB free for massive context windows.",
    },
    {
        "id": "qwen3-14b",
        "name": "Qwen 3 14B (Balanced Agent + Thinking)",
        "ollama_tag": "qwen3:14b",
        "vram_estimate_gb": 9.3,
        "recommended_ctx": 16384,
        "vision": False,
        "strengths": "Strong reasoning & tool calling, fits comfortably in 16GB with 16K–32K Q8 KV cache (set OLLAMA_NUM_PARALLEL=1).",
    },
    {
        "id": "devstral-small-2",
        "name": "Devstral Small 2 24B (Heavy Coding Specialist)",
        "ollama_tag": "devstral-small-2:24b",
        "vram_estimate_gb": 14.5,
        "recommended_ctx": 8192,
        "vision": False,
        "strengths": "Purpose-built SWE coding agent for multi-file refactors; cap context at 8K on 16GB VRAM.",
    },
    {
        "id": "gpt-oss-20b",
        "name": "GPT-OSS 20B MoE (Fast Reasoning + Tools)",
        "ollama_tag": "gpt-oss:20b",
        "vram_estimate_gb": 14.0,
        "recommended_ctx": 8192,
        "vision": False,
        "strengths": "MoE (~3.6B active params/token) sized for 16GB cards — very fast structured tool calling.",
    },
]

WINDOWS_9060XT_TIPS: list[str] = [
    "Set OLLAMA_FLASH_ATTENTION=1, OLLAMA_KV_CACHE_TYPE=q8_0, and OLLAMA_NUM_PARALLEL=1 to maximize context length inside 16GB VRAM.",
    "Use Gemma 4 (gemma4:12b) or Qwen 3.5 (qwen3.5:9b) for visual PC control — they can inspect capture_screen screenshots and photos sent from your phone.",
    "Toggle 'CPU Safe' in the top bar whenever you are fine-tuning on the 9060 XT so Ollama uses 0 MB VRAM (num_gpu: 0).",
    "Run `tailscale serve --bg 8420` for HTTPS on your phone so you can install LocalGravity as a full-screen PWA.",
]


def ensure_data_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
