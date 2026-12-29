"""Two-way LAN peer knowledge & neural checkpoint synchronization for Math Whiz.

Allows an always-on 24/7 low-power host (e.g., 60W Beelink SER5) and another PC on
the local Wi-Fi/LAN to continuously share:
  - Solved equations & caught traps (`problems`)
  - Verified pattern analogies (`solved_patterns`)
  - Trophy Shelf breakthroughs (`discoveries`)
  - Rung 2/3/Stage 4/DeFi theorems & Lean 4 proofs (`theorem_runs`)
  - Stage 7/8 frontier reductions (`frontier_conjectures`)
  - Stage 8/9 queue completions & open targets (`stage8_queue`)
  - Deduplicated training traces (`training_traces`, via `trace_hash`)
  - Superior promoted `FourMindBrain` checkpoints (`checkpoints/active_brain.pt`)
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from math_whiz.memory import ExperienceStore
from math_whiz.model import FourMindBrain

DEFAULT_DISCOVERY_PORT = 8766
_SYNC_LOCK = threading.RLock()
_TS_CACHE_LOCK = threading.Lock()
_TS_CACHE_DATA: dict[str, Any] | None = None
_TS_CACHE_TS: float = 0.0
_TS_CACHE_TTL_SEC = 30.0


def _env_bool(name: str, default: bool) -> bool:
    raw = str(os.environ.get(name, "") or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def detect_local_ipv4s() -> list[str]:
    """Return local LAN IPv4 addresses (preferring RFC1918 Wi-Fi/Ethernet before overlay IPs)."""
    lan_ips: list[str] = []
    other_ips: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.168.1.1", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith(("127.", "169.254.")):
                lan_ips.append(ip)
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip or ip.startswith(("127.", "169.254.")):
                continue
            if ip.startswith(("192.168.", "10.", "172.")):
                if ip not in lan_ips:
                    lan_ips.append(ip)
            elif ip not in other_ips:
                other_ips.append(ip)
    except OSError:
        pass
    return lan_ips + other_ips


def _normalize_peer_url(raw: str) -> str:
    url = str(raw or "").strip().rstrip("/")
    if not url:
        return ""
    if "://" not in url:
        url = f"http://{url}"
    parsed = urllib.parse.urlparse(url)
    if not parsed.netloc:
        return ""
    return f"{parsed.scheme}://{parsed.netloc}"


def parse_peer_urls(raw: str | list[str] | None) -> list[str]:
    """Parse single URL, comma/newline-separated string, or list into deduplicated normalized URLs."""
    if raw is None:
        return []
    parts = raw if isinstance(raw, list) else str(raw).replace(";", ",").replace("\n", ",").split(",")
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        u = _normalize_peer_url(str(p))
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def get_node_identity(store: ExperienceStore) -> dict[str, Any]:
    """Return persistent local node identity, rotating automatically if DB was cloned to a new host/path."""
    host = socket.gethostname() or "mathwhiz-node"
    db_abs = str(store.db_path.resolve())
    saved = store.get_app_setting("peer_identity", None)
    if (
        isinstance(saved, dict)
        and saved.get("node_id")
        and saved.get("hostname") == host
        and saved.get("db_path") == db_abs
    ):
        return dict(saved)

    host_changed = isinstance(saved, dict) and bool(saved.get("hostname")) and saved.get("hostname") != host
    clean_host = "".join(ch.lower() if ch.isalnum() or ch in "-_" else "-" for ch in host).strip("-") or "node"
    ident = {
        "node_id": f"{clean_host[:24]}-{secrets.token_hex(4)}",
        "hostname": host,
        "db_path": db_abs,
        "created_at": time.time(),
    }
    store.set_app_setting("peer_identity", ident)
    if host_changed:
        # Cloned DB moved to a second PC: clear old peer cursors so it syncs cleanly under its new identity.
        store.set_app_setting("peer_sync_cursors", {})
        store.set_app_setting("peer_push_cursors", {})
    return ident


def get_peer_config(store: ExperienceStore) -> dict[str, Any]:
    """Return effective LAN peer sync config combining persisted UI settings and `.env` defaults."""
    saved = store.get_app_setting("peer_sync_config", {})
    if not isinstance(saved, dict):
        saved = {}

    env_peers = parse_peer_urls(os.environ.get("MATH_WHIZ_PEER_URL", ""))
    saved_peers = parse_peer_urls(saved.get("peers")) if "peers" in saved else None
    peers = saved_peers if saved_peers is not None else env_peers

    env_token = str(os.environ.get("MATH_WHIZ_PEER_TOKEN") or os.environ.get("MATH_WHIZ_TOKEN") or "").strip()
    saved_token = str(saved.get("token") or "").strip()
    token = saved_token or env_token

    enabled = bool(saved["enabled"]) if "enabled" in saved else _env_bool("MATH_WHIZ_PEER_SYNC_ENABLED", True)
    discovery = bool(saved["discovery"]) if "discovery" in saved else _env_bool("MATH_WHIZ_PEER_DISCOVERY", True)
    tailscale = bool(saved["tailscale"]) if "tailscale" in saved else _env_bool("MATH_WHIZ_PEER_TAILSCALE", True)
    sync_brain = bool(saved["sync_brain"]) if "sync_brain" in saved else _env_bool("MATH_WHIZ_PEER_SYNC_BRAIN", True)
    sync_makeup = bool(saved["sync_makeup"]) if "sync_makeup" in saved else _env_bool("MATH_WHIZ_PEER_SYNC_MAKEUP", True)
    auto_reload_makeup = (
        bool(saved["auto_reload_makeup"])
        if "auto_reload_makeup" in saved
        else _env_bool("MATH_WHIZ_MAKEUP_AUTO_RESTART", True)
    )
    interval_sec = int(
        saved.get("interval_sec")
        or os.environ.get("MATH_WHIZ_PEER_SYNC_INTERVAL_SEC", "86400")
        or 86400
    )
    interval_sec = max(30, min(172800, interval_sec))
    makeup_interval_sec = int(
        saved.get("makeup_interval_sec")
        or os.environ.get("MATH_WHIZ_MAKEUP_SYNC_INTERVAL_SEC", "60")
        or 60
    )
    makeup_interval_sec = max(15, min(86400, makeup_interval_sec))
    role = str(saved.get("role") or os.environ.get("MATH_WHIZ_POWER_ROLE") or "").strip()

    return {
        "enabled": enabled,
        "peers": peers,
        "discovery": discovery,
        "tailscale": tailscale,
        "sync_brain": sync_brain,
        "sync_makeup": sync_makeup,
        "auto_reload_makeup": auto_reload_makeup,
        "interval_sec": interval_sec,
        "makeup_interval_sec": makeup_interval_sec,
        "role": role,
        "token": token,
        "has_token": bool(token),
    }


def save_peer_config(store: ExperienceStore, patch: dict[str, Any]) -> dict[str, Any]:
    """Persist peer sync configuration updates from Web UI or CLI."""
    cur = store.get_app_setting("peer_sync_config", {})
    if not isinstance(cur, dict):
        cur = {}

    if "enabled" in patch and patch["enabled"] is not None:
        cur["enabled"] = bool(patch["enabled"])
    if "discovery" in patch and patch["discovery"] is not None:
        cur["discovery"] = bool(patch["discovery"])
    if "tailscale" in patch and patch["tailscale"] is not None:
        cur["tailscale"] = bool(patch["tailscale"])
    if "sync_brain" in patch and patch["sync_brain"] is not None:
        cur["sync_brain"] = bool(patch["sync_brain"])
    if "sync_makeup" in patch and patch["sync_makeup"] is not None:
        cur["sync_makeup"] = bool(patch["sync_makeup"])
    if "auto_reload_makeup" in patch and patch["auto_reload_makeup"] is not None:
        cur["auto_reload_makeup"] = bool(patch["auto_reload_makeup"])
    if "interval_sec" in patch and patch["interval_sec"] is not None:
        cur["interval_sec"] = max(30, min(172800, int(patch["interval_sec"])))
    if "makeup_interval_sec" in patch and patch["makeup_interval_sec"] is not None:
        cur["makeup_interval_sec"] = max(15, min(86400, int(patch["makeup_interval_sec"])))
    if "role" in patch and patch["role"] is not None:
        cur["role"] = str(patch["role"]).strip()[:64]
    if "peers" in patch and patch["peers"] is not None:
        cur["peers"] = parse_peer_urls(patch["peers"])
    if "token" in patch and patch["token"] is not None:
        tok = str(patch["token"]).strip()
        if tok:
            cur["token"] = tok
        elif patch.get("clear_token"):
            cur.pop("token", None)

    store.set_app_setting("peer_sync_config", cur)
    return get_public_peer_config(store)


def get_public_peer_config(store: ExperienceStore) -> dict[str, Any]:
    """Return peer sync configuration safe to display in UI / status endpoints (without exposing secrets)."""
    cfg = get_peer_config(store)
    return {
        "enabled": cfg["enabled"],
        "peers": list(cfg["peers"]),
        "discovery": cfg["discovery"],
        "tailscale": cfg["tailscale"],
        "sync_brain": cfg["sync_brain"],
        "sync_makeup": cfg["sync_makeup"],
        "auto_reload_makeup": cfg["auto_reload_makeup"],
        "interval_sec": cfg["interval_sec"],
        "makeup_interval_sec": cfg["makeup_interval_sec"],
        "role": cfg["role"],
        "has_token": cfg["has_token"],
    }


def checkpoint_rank(ckpt: dict[str, Any] | None) -> tuple[int, float, float, float]:
    """Comparable ranking tuple prioritizing solved Arena problems, Arena score, Pure-NN, and Multi-Rung."""
    if not isinstance(ckpt, dict) or not ckpt:
        return (-1, -1.0, -1.0, -1.0)
    metrics = ckpt.get("metrics") or {}
    return (
        int(ckpt.get("solved_count") or 0),
        round(float(ckpt.get("arena_score") or 0.0), 4),
        round(float(metrics.get("r1_pure_nn_score") or 0.0), 4),
        round(float(metrics.get("multi_rung_score") or 0.0), 4),
    )


def validate_and_install_peer_brain(
    store: ExperienceStore,
    checkpoints_dir: str | Path,
    raw_bytes: bytes,
    meta: dict[str, Any] | None = None,
    *,
    expected_sha256: str = "",
    peer_label: str = "peer",
) -> dict[str, Any]:
    """Verify SHA-256 + FourMindBrain loadability, install `active_brain.pt` atomically, and record checkpoint."""
    if not raw_bytes:
        raise ValueError("Empty checkpoint payload")
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 and actual_sha.lower() != expected_sha256.strip().lower():
        raise ValueError(f"Brain SHA-256 mismatch (expected {expected_sha256}, got {actual_sha})")

    ckpt_root = Path(checkpoints_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_root / f".peer_brain.{os.getpid()}.{threading.get_ident()}.pt.tmp"
    try:
        tmp_path.write_bytes(raw_bytes)
        try:
            brain = FourMindBrain.load(tmp_path, device="cpu")
        except Exception as exc:
            raise ValueError(f"Invalid FourMindBrain checkpoint: {exc}") from exc
        if not isinstance(brain, FourMindBrain):
            raise ValueError("Checkpoint did not load as FourMindBrain")

        stamp = int(time.time())
        archive_path = ckpt_root / f"brain_peer_{stamp}.pt"
        archive_path.write_bytes(raw_bytes)
        active_path = ckpt_root / "active_brain.pt"
        os.replace(tmp_path, active_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    m = dict(meta or {})
    notes = f"Peer Sync ({peer_label}): {str(m.get('notes') or 'promoted brain')[:160]}"
    ckpt_id = store.record_checkpoint(
        path=str(active_path),
        arena_score=float(m.get("arena_score") or 0.0),
        solved_count=int(m.get("solved_count") or 0),
        total_eval=int(m.get("total_eval") or 16),
        promoted=True,
        notes=notes,
        metrics=m.get("metrics") if isinstance(m.get("metrics"), dict) else None,
    )
    return {
        "installed": True,
        "checkpoint_id": ckpt_id,
        "path": str(active_path),
        "sha256": actual_sha,
        "rank": list(checkpoint_rank(m)),
    }


def read_active_brain_payload(store: ExperienceStore, checkpoints_dir: str | Path) -> dict[str, Any] | None:
    """Read active `FourMindBrain` bytes, SHA-256, and checkpoint metadata if present on disk."""
    ckpt = store.get_active_checkpoint()
    ckpt_root = Path(checkpoints_dir)
    candidates = [ckpt_root / "active_brain.pt"]
    if ckpt and ckpt.get("path"):
        candidates.append(Path(str(ckpt["path"])))
    target: Path | None = None
    for cand in candidates:
        if cand.is_file():
            target = cand
            break
    if target is None:
        return None
    raw = target.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    meta = dict(ckpt or {})
    if not meta:
        meta = {"arena_score": 0.0, "solved_count": 0, "total_eval": 16, "notes": "active_brain.pt"}
    meta["sha256"] = sha
    meta["size_bytes"] = len(raw)
    return {"bytes": raw, "sha256": sha, "meta": meta, "path": str(target)}


class HttpPeerTransport:
    """Standard-library HTTP transport for speaking with remote Math Whiz LAN nodes."""

    def __init__(self, base_url: str, token: str = "", timeout_s: float = 20.0) -> None:
        self.base_url = _normalize_peer_url(base_url)
        self.token = str(token or "").strip()
        self.timeout_s = float(timeout_s)

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs: dict[str, str] = {"Accept": "application/json"}
        if self.token:
            hdrs["Authorization"] = f"Bearer {self.token}"
            hdrs["X-Math-Whiz-Token"] = self.token
        if extra:
            hdrs.update(extra)
        return hdrs

    def get_json(self, path: str) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            method="GET",
            headers=self._headers(),
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def post_json(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=payload,
            method="POST",
            headers=self._headers({"Content-Type": "application/json"}),
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def get_bytes(self, path: str) -> tuple[bytes, dict[str, str]]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            method="GET",
            headers=self._headers({"Accept": "*/*"}),
        )
        with urllib.request.urlopen(req, timeout=max(self.timeout_s, 45.0)) as resp:
            raw = resp.read()
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return raw, hdrs

    def post_bytes(self, path: str, data: bytes, headers: dict[str, str]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            method="POST",
            headers=self._headers({"Content-Type": "application/octet-stream", **headers}),
        )
        with urllib.request.urlopen(req, timeout=max(self.timeout_s, 45.0)) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))


class PeerDiscoveryService:
    """Lightweight UDP LAN beacon responder + active scanner for Math Whiz peers."""

    def __init__(
        self,
        *,
        node_id: str,
        hostname: str,
        http_port: int = 8765,
        discovery_port: int = DEFAULT_DISCOVERY_PORT,
    ) -> None:
        self.node_id = node_id
        self.hostname = hostname
        self.http_port = int(http_port)
        self.discovery_port = int(discovery_port)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._sock: socket.socket | None = None
        self._known_peers: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        return bool(self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set())

    def start(self) -> bool:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop_event.clear()
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                sock.bind(("0.0.0.0", self.discovery_port))
                sock.settimeout(0.6)
                self._sock = sock
            except OSError:
                return False
            self._thread = threading.Thread(
                target=self._serve_loop,
                name="mw-peer-discovery",
                daemon=True,
            )
            self._thread.start()
            return True

    def stop(self) -> None:
        self._stop_event.set()
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        th = self._thread
        self._thread = None
        if th is not None:
            th.join(timeout=1.5)

    def _serve_loop(self) -> None:
        while not self._stop_event.is_set() and self._sock is not None:
            try:
                data, addr = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                msg = json.loads(data.decode("utf-8", errors="ignore"))
            except Exception:
                continue
            if not isinstance(msg, dict):
                continue
            mtype = msg.get("type")
            sender_id = str(msg.get("node_id") or "")
            if not sender_id or sender_id == self.node_id:
                continue
            if mtype == "mw_peer_discover":
                ips = detect_local_ipv4s()
                primary = ips[0] if ips else "127.0.0.1"
                reply = json.dumps(
                    {
                        "type": "mw_peer_here",
                        "node_id": self.node_id,
                        "hostname": self.hostname,
                        "port": self.http_port,
                        "url": f"http://{primary}:{self.http_port}",
                    }
                ).encode("utf-8")
                try:
                    self._sock.sendto(reply, addr)
                except OSError:
                    pass
                # Also remember the querying peer if it advertised its HTTP port
                s_port = int(msg.get("port") or 0)
                if s_port > 0:
                    self._record_discovered(sender_id, str(msg.get("hostname") or addr[0]), f"http://{addr[0]}:{s_port}")
            elif mtype == "mw_peer_here":
                p_port = int(msg.get("port") or 8765)
                self._record_discovered(sender_id, str(msg.get("hostname") or addr[0]), f"http://{addr[0]}:{p_port}")

    def _record_discovered(self, node_id: str, hostname: str, url: str) -> None:
        with self._lock:
            self._known_peers[node_id] = {
                "node_id": node_id,
                "hostname": hostname,
                "url": _normalize_peer_url(url),
                "last_seen": time.time(),
            }

    def list_recent(self, max_age_sec: float = 900.0) -> list[dict[str, Any]]:
        cutoff = time.time() - max_age_sec
        with self._lock:
            return [
                dict(v)
                for v in self._known_peers.values()
                if float(v.get("last_seen") or 0.0) >= cutoff
            ]


def discover_lan_peers(
    *,
    self_node_id: str,
    self_hostname: str = "",
    self_port: int = 8765,
    discovery_port: int = DEFAULT_DISCOVERY_PORT,
    timeout_s: float = 1.0,
) -> list[dict[str, Any]]:
    """Broadcast a single UDP probe across LAN and collect responding Math Whiz peers."""
    found: dict[str, dict[str, Any]] = {}
    targets: list[str] = ["255.255.255.255"]
    for ip in detect_local_ipv4s():
        parts = ip.split(".")
        if len(parts) == 4:
            bcast = ".".join(parts[:3] + ["255"])
            if bcast not in targets:
                targets.append(bcast)

    probe = json.dumps(
        {
            "type": "mw_peer_discover",
            "node_id": self_node_id,
            "hostname": self_hostname or socket.gethostname(),
            "port": int(self_port),
        }
    ).encode("utf-8")

    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    except OSError:
        return []
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.settimeout(0.25)
        for tgt in targets:
            try:
                sock.sendto(probe, (tgt, int(discovery_port)))
            except OSError:
                continue
        deadline = time.monotonic() + max(0.2, float(timeout_s))
        while time.monotonic() < deadline:
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                msg = json.loads(data.decode("utf-8", errors="ignore"))
            except Exception:
                continue
            if not isinstance(msg, dict) or msg.get("type") != "mw_peer_here":
                continue
            nid = str(msg.get("node_id") or "")
            if not nid or nid == self_node_id:
                continue
            p_port = int(msg.get("port") or 8765)
            url = _normalize_peer_url(f"http://{addr[0]}:{p_port}")
            if url:
                found[nid] = {
                    "node_id": nid,
                    "hostname": str(msg.get("hostname") or addr[0]),
                    "url": url,
                    "last_seen": time.time(),
                }
    finally:
        try:
            sock.close()
        except OSError:
            pass
    return list(found.values())


def _read_tailscale_status_json() -> dict[str, Any] | None:
    global _TS_CACHE_DATA, _TS_CACHE_TS
    use_cache = "PYTEST_CURRENT_TEST" not in os.environ
    if use_cache:
        now_m = time.monotonic()
        with _TS_CACHE_LOCK:
            if _TS_CACHE_TS > 0.0 and (now_m - _TS_CACHE_TS) < _TS_CACHE_TTL_SEC:
                return _TS_CACHE_DATA
    ts_bin = shutil.which("tailscale")
    if not ts_bin:
        cand = Path(r"C:\Program Files\Tailscale\tailscale.exe")
        if cand.is_file():
            ts_bin = str(cand)
    result: dict[str, Any] | None = None
    if ts_bin:
        try:
            proc = subprocess.run(
                [ts_bin, "status", "--json"],
                capture_output=True,
                text=True,
                timeout=2.5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                if isinstance(data, dict):
                    result = data
        except Exception:
            result = None
    if use_cache:
        with _TS_CACHE_LOCK:
            _TS_CACHE_DATA = result
            _TS_CACHE_TS = time.monotonic()
    return result


def detect_tailscale_info(http_port: int = 8765) -> dict[str, Any]:
    """Return local Tailscale mesh status, IPv4, MagicDNS hostname, and peer summary."""
    data = _read_tailscale_status_json()
    if not data:
        return {"installed": False, "online": False, "ip": "", "dns_name": "", "url": "", "nas_unc": "", "peers": []}

    self_node = data.get("Self") or {}
    ips = [str(x) for x in (self_node.get("TailscaleIPs") or []) if "." in str(x)]
    ip = ips[0] if ips else ""
    dns_name = str(self_node.get("DNSName") or "").rstrip(".")
    online = bool(ip) and (str(data.get("BackendState") or "").lower() == "running" or bool(self_node.get("Online")))
    peers_list: list[dict[str, Any]] = []
    for p in (data.get("Peer") or {}).values():
        if not isinstance(p, dict):
            continue
        p_ips = [str(x) for x in (p.get("TailscaleIPs") or []) if "." in str(x)]
        if not p_ips:
            continue
        peers_list.append(
            {
                "hostname": str(p.get("HostName") or p_ips[0]),
                "dns_name": str(p.get("DNSName") or "").rstrip("."),
                "os": str(p.get("OS") or ""),
                "ip": p_ips[0],
                "online": bool(p.get("Online")),
            }
        )
    return {
        "installed": True,
        "online": online,
        "ip": ip,
        "dns_name": dns_name,
        "url": f"http://{ip}:{int(http_port)}" if ip else "",
        "nas_unc": f"\\\\{ip}\\nas" if ip else "",
        "peers": peers_list,
    }


def discover_tailscale_peers(
    *,
    http_port: int = 8765,
    probe_timeout_s: float = 0.4,
) -> list[dict[str, Any]]:
    """Return online desktop/server Tailscale peers currently serving Math Whiz on `http_port`."""
    info = detect_tailscale_info(http_port=http_port)
    if not info.get("online"):
        return []
    found: list[dict[str, Any]] = []
    for p in info.get("peers") or []:
        if not p.get("online"):
            continue
        if str(p.get("os") or "").lower() not in ("windows", "linux", "macos"):
            continue
        ip = str(p.get("ip") or "")
        if not ip:
            continue
        try:
            with socket.create_connection((ip, int(http_port)), timeout=probe_timeout_s):
                pass
        except OSError:
            continue
        found.append(
            {
                "node_id": f"ts:{p['hostname']}",
                "hostname": str(p["hostname"]),
                "url": f"http://{ip}:{int(http_port)}",
                "via": "tailscale",
                "dns_name": str(p.get("dns_name") or ""),
                "last_seen": time.time(),
            }
        )
    return found


def sync_with_peer(
    store: ExperienceStore,
    checkpoints_dir: str | Path,
    peer_url: str,
    *,
    token: str = "",
    sync_brain: bool = True,
    sync_makeup: bool | None = None,
    project_root: str | Path | None = None,
    batch_size: int = 200,
    max_pages_per_table: int = 40,
    transport_factory: Callable[[str, str], Any] | None = None,
) -> dict[str, Any]:
    """Perform a full bidirectional incremental knowledge + brain sync with one peer."""
    norm_url = _normalize_peer_url(peer_url)
    if not norm_url:
        raise ValueError("Peer URL cannot be empty")

    with _SYNC_LOCK:
        ident = get_node_identity(store)
        local_id = str(ident["node_id"])
        local_host = str(ident["hostname"])
        transport = (
            transport_factory(norm_url, token)
            if transport_factory is not None
            else HttpPeerTransport(norm_url, token=token)
        )

        # 1. Handshake & self-sync guard
        manifest = transport.get_json("/api/peer/manifest")
        peer_id = str(manifest.get("node_id") or "")
        peer_host = str(manifest.get("hostname") or norm_url)
        if not peer_id:
            raise RuntimeError("Peer manifest missing node_id")
        if peer_id == local_id:
            return {
                "ok": True,
                "skipped_self": True,
                "peer_url": norm_url,
                "peer_node_id": peer_id,
                "peer_hostname": peer_host,
                "pulled": {},
                "pushed": {},
                "brain_action": "skipped_self",
            }

        pull_cursors_all = store.get_app_setting("peer_sync_cursors", {})
        if not isinstance(pull_cursors_all, dict):
            pull_cursors_all = {}
        push_cursors_all = store.get_app_setting("peer_push_cursors", {})
        if not isinstance(push_cursors_all, dict):
            push_cursors_all = {}

        peer_pull_cur = pull_cursors_all.get(peer_id)
        peer_push_cur = push_cursors_all.get(peer_id)

        # Clone-aware baseline detection on very first contact with this peer
        clone_detected = False
        if not isinstance(peer_pull_cur, dict) or not isinstance(peer_push_cur, dict):
            wm = store.detect_clone_watermarks(manifest)
            if any(float(v.get("ts") or 0.0) > 0.0 for v in wm.values()):
                clone_detected = True
            if not isinstance(peer_pull_cur, dict):
                peer_pull_cur = {tbl: dict(wm.get(tbl) or {"ts": 0.0, "id": 0}) for tbl in store._PEER_TABLES}
            if not isinstance(peer_push_cur, dict):
                peer_push_cur = {tbl: dict(wm.get(tbl) or {"ts": 0.0, "id": 0}) for tbl in store._PEER_TABLES}

        # 2. Pull incremental knowledge from peer -> local DB
        pulled_summary: dict[str, dict[str, int]] = {}
        peer_counts = manifest.get("counts") or {}
        for tbl in store._PEER_TABLES:
            cur = dict(peer_pull_cur.get(tbl) or {"ts": 0.0, "id": 0})
            since_ts = float(cur.get("ts") or 0.0)
            since_id = int(cur.get("id") or 0)
            tot_ins = 0
            tot_upg = 0
            tot_skip = 0

            # Cold-start optimization for huge training_traces DBs when not cloned
            tail_only = (
                tbl == "training_traces"
                and since_ts == 0.0
                and since_id == 0
                and int(peer_counts.get("training_traces") or 0) > 2000
            )
            pages = 0
            while pages < max_pages_per_table:
                pages += 1
                q = urllib.parse.urlencode(
                    {
                        "table": tbl,
                        "since_ts": f"{since_ts:.6f}",
                        "since_id": str(since_id),
                        "limit": str(2000 if tail_only else batch_size),
                        "for_node_id": local_id,
                        "tail_only": "1" if tail_only else "0",
                    }
                )
                batch = transport.get_json(f"/api/peer/export?{q}")
                items = list(batch.get("items") or [])
                if items:
                    mres = store.merge_peer_batch(tbl, items, peer_node_id=peer_id)
                    tot_ins += int(mres["inserted"])
                    tot_upg += int(mres["upgraded"])
                    tot_skip += int(mres["skipped"])
                    since_ts = float(batch.get("next_ts") or since_ts)
                    since_id = int(batch.get("next_id") or since_id)
                tail_only = False
                if not bool(batch.get("has_more")):
                    break

            peer_pull_cur[tbl] = {"ts": since_ts, "id": since_id}
            pulled_summary[tbl] = {"inserted": tot_ins, "upgraded": tot_upg, "skipped": tot_skip}

        # 3. Push local deltas -> peer DB
        pushed_summary: dict[str, dict[str, int]] = {}
        for tbl in store._PEER_TABLES:
            cur = dict(peer_push_cur.get(tbl) or {"ts": 0.0, "id": 0})
            since_ts = float(cur.get("ts") or 0.0)
            since_id = int(cur.get("id") or 0)
            tot_ins = 0
            tot_upg = 0
            tot_skip = 0

            local_cnt = int(store.build_peer_manifest()["counts"].get(tbl) or 0) if (tbl == "training_traces" and since_ts == 0.0 and since_id == 0) else 0
            tail_only = (
                tbl == "training_traces"
                and since_ts == 0.0
                and since_id == 0
                and local_cnt > 2000
            )
            pages = 0
            while pages < max_pages_per_table:
                pages += 1
                batch = store.export_peer_batch(
                    tbl,
                    since_ts=since_ts,
                    since_id=since_id,
                    limit=min(500, 2000 if tail_only else batch_size),
                    for_node_id=peer_id,
                    tail_only=tail_only,
                )
                items = list(batch.get("items") or [])
                if items:
                    ack = transport.post_json(
                        "/api/peer/ingest",
                        {
                            "source_node_id": local_id,
                            "source_hostname": local_host,
                            "table": tbl,
                            "items": items,
                        },
                    )
                    tot_ins += int(ack.get("inserted") or 0)
                    tot_upg += int(ack.get("upgraded") or 0)
                    tot_skip += int(ack.get("skipped") or 0)
                    since_ts = float(batch.get("next_ts") or since_ts)
                    since_id = int(batch.get("next_id") or since_id)
                tail_only = False
                if not bool(batch.get("has_more")):
                    break

            peer_push_cur[tbl] = {"ts": since_ts, "id": since_id}
            pushed_summary[tbl] = {"inserted": tot_ins, "upgraded": tot_upg, "skipped": tot_skip}

        pull_cursors_all[peer_id] = peer_pull_cur
        push_cursors_all[peer_id] = peer_push_cur
        store.set_app_setting("peer_sync_cursors", pull_cursors_all)
        store.set_app_setting("peer_push_cursors", push_cursors_all)

        # 4. Sync Neural Brain (`active_brain.pt`) if one PC has a strictly better promoted checkpoint
        brain_action = "equal"
        if sync_brain:
            local_ckpt = store.get_active_checkpoint()
            peer_ckpt = manifest.get("active_checkpoint")
            l_rank = checkpoint_rank(local_ckpt)
            p_rank = checkpoint_rank(peer_ckpt)
            if p_rank > l_rank:
                try:
                    raw_pt, hdrs = transport.get_bytes("/api/peer/brain")
                    meta_hdr = hdrs.get("x-brain-meta")
                    meta_obj = json.loads(meta_hdr) if meta_hdr else (peer_ckpt or {})
                    sha_hdr = hdrs.get("x-brain-sha256", "")
                    install_res = validate_and_install_peer_brain(
                        store,
                        checkpoints_dir,
                        raw_pt,
                        meta_obj,
                        expected_sha256=sha_hdr,
                        peer_label=peer_host,
                    )
                    brain_action = f"pulled_better_brain (#{install_res['checkpoint_id']})"
                except Exception as exc:
                    brain_action = f"pull_brain_failed: {exc}"
            elif l_rank > p_rank:
                local_payload = read_active_brain_payload(store, checkpoints_dir)
                if local_payload is not None:
                    try:
                        push_res = transport.post_bytes(
                            "/api/peer/brain",
                            local_payload["bytes"],
                            {
                                "X-Brain-Sha256": local_payload["sha256"],
                                "X-Brain-Meta": json.dumps(local_payload["meta"], ensure_ascii=False),
                                "X-Peer-Hostname": local_host,
                            },
                        )
                        if push_res.get("adopted"):
                            brain_action = "pushed_better_brain"
                        else:
                            brain_action = f"push_brain_skipped ({push_res.get('reason', 'not_better')})"
                    except Exception as exc:
                        brain_action = f"push_brain_failed: {exc}"

        # 5. Reflect MathBot code makeup & pipeline configuration if enabled
        makeup_summary: dict[str, Any] | None = None
        do_makeup = bool(get_peer_config(store).get("sync_makeup", True)) if sync_makeup is None else bool(sync_makeup)
        if do_makeup:
            try:
                from math_whiz.makeup_sync import sync_makeup_with_peer

                makeup_summary = sync_makeup_with_peer(
                    store,
                    transport,
                    peer_url=norm_url,
                    local_node_id=local_id,
                    local_hostname=local_host,
                    checkpoints_dir=checkpoints_dir,
                    project_root=project_root,
                )
            except Exception as exc:
                makeup_summary = {"ok": False, "peer_url": norm_url, "error": str(exc), "pulled_count": 0, "pushed_count": 0}

        pulled_new = sum(v["inserted"] + v["upgraded"] for v in pulled_summary.values())
        pushed_new = sum(v["inserted"] + v["upgraded"] for v in pushed_summary.values())
        summary = {
            "ok": True,
            "ts": time.time(),
            "peer_url": norm_url,
            "peer_node_id": peer_id,
            "peer_hostname": peer_host,
            "clone_fast_forward": clone_detected,
            "pulled": pulled_summary,
            "pushed": pushed_summary,
            "pulled_new": pulled_new,
            "pushed_new": pushed_new,
            "brain_action": brain_action,
            "makeup": makeup_summary,
            "error": None,
        }
        _record_sync_history(store, summary)
        return summary


def _record_sync_history(store: ExperienceStore, summary: dict[str, Any]) -> None:
    status = store.get_app_setting("peer_sync_status", {})
    if not isinstance(status, dict):
        status = {}
    peers_map = status.get("peers")
    if not isinstance(peers_map, dict):
        peers_map = {}
    key = str(summary.get("peer_url") or summary.get("peer_node_id") or "peer")
    peers_map[key] = {
        "ok": bool(summary.get("ok")),
        "ts": float(summary.get("ts") or time.time()),
        "peer_url": summary.get("peer_url"),
        "peer_node_id": summary.get("peer_node_id"),
        "peer_hostname": summary.get("peer_hostname"),
        "pulled_new": int(summary.get("pulled_new") or 0),
        "pushed_new": int(summary.get("pushed_new") or 0),
        "brain_action": summary.get("brain_action"),
        "error": summary.get("error"),
    }
    status["last_sync_at"] = float(summary.get("ts") or time.time())
    status["last_peer_url"] = summary.get("peer_url")
    status["last_peer_hostname"] = summary.get("peer_hostname")
    status["last_ok"] = bool(summary.get("ok"))
    status["last_pulled_new"] = int(summary.get("pulled_new") or 0)
    status["last_pushed_new"] = int(summary.get("pushed_new") or 0)
    status["last_brain_action"] = summary.get("brain_action")
    status["last_error"] = summary.get("error")
    status["peers"] = peers_map
    store.set_app_setting("peer_sync_status", status)


def _collect_peer_urls(
    store: ExperienceStore,
    *,
    extra_peers: list[str] | None = None,
    discovered_peers: list[dict[str, Any]] | None = None,
    include_discovery: bool = False,
    self_port: int = 8765,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    cfg = get_peer_config(store)
    ident = get_node_identity(store)
    urls: list[str] = []
    seen: set[str] = set()

    def _add(u: str) -> None:
        nu = _normalize_peer_url(u)
        if nu and nu not in seen:
            seen.add(nu)
            urls.append(nu)

    for u in list(extra_peers or []) + list(cfg["peers"]):
        _add(u)
    for d in list(discovered_peers or []):
        _add(str(d.get("url") or ""))
    if include_discovery and cfg["discovery"]:
        for d in discover_lan_peers(
            self_node_id=str(ident["node_id"]),
            self_hostname=str(ident["hostname"]),
            self_port=self_port,
        ):
            _add(str(d.get("url") or ""))
    if include_discovery and cfg.get("tailscale"):
        for d in discover_tailscale_peers(http_port=self_port):
            _add(str(d.get("url") or ""))
    return cfg, ident, urls


def sync_makeup_all_peers(
    store: ExperienceStore,
    checkpoints_dir: str | Path,
    *,
    extra_peers: list[str] | None = None,
    discovered_peers: list[dict[str, Any]] | None = None,
    include_discovery: bool = False,
    self_port: int = 8765,
    project_root: str | Path | None = None,
    transport_factory: Callable[[str, str], Any] | None = None,
) -> dict[str, Any]:
    """Reflect MathBot code makeup & internal piping snapshot across all peers without DB sync."""
    from math_whiz.makeup_sync import sync_makeup_with_peer

    cfg, ident, urls = _collect_peer_urls(
        store,
        extra_peers=extra_peers,
        discovered_peers=discovered_peers,
        include_discovery=include_discovery,
        self_port=self_port,
    )
    results: list[dict[str, Any]] = []
    total_pulled = 0
    total_pushed = 0
    restart_needed = False

    for u in urls:
        try:
            with _SYNC_LOCK:
                transport = (
                    transport_factory(u, str(cfg["token"]))
                    if transport_factory is not None
                    else HttpPeerTransport(u, token=str(cfg["token"]))
                )
                res = sync_makeup_with_peer(
                    store,
                    transport,
                    peer_url=u,
                    local_node_id=str(ident["node_id"]),
                    local_hostname=str(ident["hostname"]),
                    checkpoints_dir=checkpoints_dir,
                    project_root=project_root,
                )
            total_pulled += int(res.get("pulled_count") or 0)
            total_pushed += int(res.get("pushed_count") or 0)
            restart_needed = restart_needed or bool(res.get("restart_needed"))
            results.append(res)
        except Exception as exc:
            results.append({"ok": False, "peer_url": u, "error": str(exc), "pulled_count": 0, "pushed_count": 0})

    return {
        "node_id": ident["node_id"],
        "hostname": ident["hostname"],
        "peer_count": len(urls),
        "synced_ok": sum(1 for r in results if r.get("ok")),
        "total_pulled": total_pulled,
        "total_pushed": total_pushed,
        "restart_needed": restart_needed,
        "results": results,
    }


def sync_all_configured_peers(
    store: ExperienceStore,
    checkpoints_dir: str | Path,
    *,
    extra_peers: list[str] | None = None,
    discovered_peers: list[dict[str, Any]] | None = None,
    include_discovery: bool = False,
    self_port: int = 8765,
    sync_makeup: bool | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Sync knowledge, brain checkpoints, & makeup across all configured and discovered peers."""
    cfg, ident, urls = _collect_peer_urls(
        store,
        extra_peers=extra_peers,
        discovered_peers=discovered_peers,
        include_discovery=include_discovery,
        self_port=self_port,
    )

    results: list[dict[str, Any]] = []
    for u in urls:
        try:
            res = sync_with_peer(
                store,
                checkpoints_dir,
                u,
                token=str(cfg["token"]),
                sync_brain=bool(cfg["sync_brain"]),
                sync_makeup=sync_makeup,
                project_root=project_root,
            )
            results.append(res)
        except Exception as exc:
            err_sum = {
                "ok": False,
                "ts": time.time(),
                "peer_url": u,
                "peer_node_id": None,
                "peer_hostname": None,
                "pulled_new": 0,
                "pushed_new": 0,
                "brain_action": None,
                "error": str(exc),
            }
            _record_sync_history(store, err_sum)
            results.append(err_sum)

    return {
        "node_id": ident["node_id"],
        "hostname": ident["hostname"],
        "peer_count": len(urls),
        "synced_ok": sum(1 for r in results if r.get("ok")),
        "total_pulled": sum(int(r.get("pulled_new") or 0) for r in results),
        "total_pushed": sum(int(r.get("pushed_new") or 0) for r in results),
        "makeup_pulled": sum(int((r.get("makeup") or {}).get("pulled_count") or 0) for r in results),
        "makeup_pushed": sum(int((r.get("makeup") or {}).get("pushed_count") or 0) for r in results),
        "restart_needed": any(bool((r.get("makeup") or {}).get("restart_needed")) for r in results),
        "results": results,
    }
