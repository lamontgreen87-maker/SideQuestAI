"""Tailscale network discovery for phone remote access."""

from __future__ import annotations

import ipaddress
import json
import shutil
import socket
import subprocess
from pathlib import Path
from typing import Any

import psutil

TAILSCALE_CGNAT = ipaddress.ip_network("100.64.0.0/10")


def find_tailscale_exe() -> str | None:
    found = shutil.which("tailscale")
    if found:
        return found
    for candidate in [
        Path(r"C:\Program Files\Tailscale\tailscale.exe"),
        Path(r"C:\Program Files (x86)\Tailscale\tailscale.exe"),
    ]:
        if candidate.exists():
            return str(candidate)
    return None


def get_lan_ips() -> list[str]:
    ips: list[str] = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127.") and ipaddress.ip_address(ip) not in TAILSCALE_CGNAT:
            ips.append(ip)
    except OSError:
        pass
    return ips


def detect_tailscale_interfaces() -> list[str]:
    found: list[str] = []
    try:
        for _, addrs in psutil.net_if_addrs().items():
            for addr in addrs:
                if addr.family == socket.AF_INET:
                    try:
                        ip = ipaddress.ip_address(addr.address)
                        if ip in TAILSCALE_CGNAT and addr.address not in found:
                            found.append(addr.address)
                    except ValueError:
                        continue
    except Exception:
        pass
    return found


def get_tailscale_info(port: int = 8420) -> dict[str, Any]:
    exe = find_tailscale_exe()
    info: dict[str, Any] = {
        "installed": bool(exe),
        "connected": False,
        "ip": None,
        "dns_name": None,
        "tailscale_url": None,
        "magicdns_url": None,
        "https_serve_cmd": f"tailscale serve --bg {port}",
        "lan_ips": get_lan_ips(),
        "port": port,
        "hostname": socket.gethostname(),
    }

    # First try Tailscale CLI for exact IP + MagicDNS hostname (fast timeout)
    if exe:
        try:
            proc = subprocess.run(
                [exe, "status", "--json"],
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                self_node = data.get("Self") or {}
                ts_ips = self_node.get("TailscaleIPs") or []
                ipv4 = next((ip for ip in ts_ips if "." in ip), None)
                dns_name = (self_node.get("DNSName") or "").rstrip(".")
                backend_state = data.get("BackendState") or ""
                if ipv4:
                    info["ip"] = ipv4
                    info["connected"] = backend_state == "Running" or bool(self_node.get("Online"))
                if dns_name:
                    info["dns_name"] = dns_name
        except Exception:
            pass

    # Fallback to scanning local network interfaces for 100.64.0.0/10
    if not info["ip"]:
        iface_ips = detect_tailscale_interfaces()
        if iface_ips:
            info["ip"] = iface_ips[0]
            info["connected"] = True

    if info["ip"]:
        info["tailscale_url"] = f"http://{info['ip']}:{port}"
    if info["dns_name"]:
        info["magicdns_url"] = f"http://{info['dns_name']}:{port}"

    return info
