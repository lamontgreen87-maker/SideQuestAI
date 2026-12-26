"""Shared brain, credential storage, and brain-lock helpers for the Challenger Bot."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]


def get_brain_dir() -> Path:
    """Return persistent directory holding starter_brain.pt, history, and PvP credentials."""
    raw = os.environ.get("CHALLENGER_BRAIN_DIR", "").strip()
    return Path(raw) if raw else (ROOT_DIR / "checkpoints")


def get_ckpt_path() -> Path:
    return get_brain_dir() / "starter_brain.pt"


def get_hist_path() -> Path:
    return get_brain_dir() / "train_history.json"


def get_config_path() -> Path:
    return get_brain_dir() / "pvp_credentials.json"


def is_brain_locked() -> bool:
    """Return True when CHALLENGER_BRAIN_LOCK freezes existing neural weights against retraining."""
    return os.environ.get("CHALLENGER_BRAIN_LOCK", "").strip().lower() in {"1", "true", "yes", "on", "locked"}


def brain_fingerprint() -> str | None:
    """Return short SHA-256 hex digest of starter_brain.pt so code updates can prove brain invariance."""
    ckpt = get_ckpt_path()
    if not ckpt.is_file():
        return None
    return hashlib.sha256(ckpt.read_bytes()).hexdigest()[:12]
