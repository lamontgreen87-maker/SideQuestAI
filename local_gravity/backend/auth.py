"""Passcode & signed session cookie authentication to protect full-PC remote control."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

from .config import AUTH_FILE, ensure_data_dirs

COOKIE_NAME = "lg_session"
SESSION_TTL_SECONDS = 60 * 60 * 24 * 30  # 30 days for phone convenience


class AuthManager:
    def __init__(self, auth_file: Path | None = None) -> None:
        ensure_data_dirs()
        self.auth_file = auth_file or AUTH_FILE
        self.auth_file.parent.mkdir(parents=True, exist_ok=True)
        self._data = self._load_or_create()

    def _load_or_create(self) -> dict[str, Any]:
        env_pass = os.environ.get("LOCALGRAVITY_PASSCODE", "").strip()
        if self.auth_file.exists():
            try:
                data = json.loads(self.auth_file.read_text(encoding="utf-8"))
                if env_pass:
                    data["passcode"] = env_pass
                    self._save(data)
                if "passcode" in data and "signing_key" in data:
                    return data
            except Exception:
                pass

        # Generate a phone-friendly 8-character alphanumeric passcode (e.g., AG-482910)
        passcode = env_pass or f"LG-{secrets.randbelow(900000) + 100000}"
        data = {
            "passcode": passcode,
            "signing_key": secrets.token_hex(32),
            "created_at": time.time(),
        }
        self._save(data)
        return data

    def _save(self, data: dict[str, Any]) -> None:
        self.auth_file.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @property
    def passcode(self) -> str:
        return str(self._data["passcode"])

    def set_passcode(self, new_passcode: str) -> None:
        cleaned = new_passcode.strip()
        if len(cleaned) < 4:
            raise ValueError("Passcode must be at least 4 characters.")
        self._data["passcode"] = cleaned
        # Rotate signing key so old sessions are invalidated when passcode changes
        self._data["signing_key"] = secrets.token_hex(32)
        self._save(self._data)

    def verify_passcode(self, candidate: str) -> bool:
        return hmac.compare_digest(candidate.strip(), self.passcode)

    def create_session_token(self) -> str:
        exp = int(time.time()) + SESSION_TTL_SECONDS
        nonce = secrets.token_hex(12)
        payload = f"{exp}.{nonce}"
        sig = self._sign(payload)
        return f"{payload}.{sig}"

    def verify_session_token(self, token: str | None) -> bool:
        if not token:
            return False
        # Also allow direct Bearer <passcode> for API/shortcut automation (e.g. iOS Shortcuts)
        if hmac.compare_digest(token.strip(), self.passcode):
            return True
        parts = token.split(".")
        if len(parts) != 3:
            return False
        exp_str, nonce, sig = parts
        try:
            exp = int(exp_str)
        except ValueError:
            return False
        if exp < int(time.time()):
            return False
        expected = self._sign(f"{exp_str}.{nonce}")
        return hmac.compare_digest(sig, expected)

    def _sign(self, payload: str) -> str:
        key = str(self._data["signing_key"]).encode("utf-8")
        return hmac.new(key, payload.encode("utf-8"), hashlib.sha256).hexdigest()
