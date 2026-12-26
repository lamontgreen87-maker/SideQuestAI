"""Launch LocalGravity self-hosted portal (Localhost + LAN + Tailscale Phone Remote)."""

from __future__ import annotations

import argparse

import uvicorn

from backend.auth import AuthManager
from backend.config import DEFAULT_HOST, DEFAULT_PORT
from backend.tailscale import get_tailscale_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LocalGravity (Antigravity Clone + Full PC Remote)")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()

    auth = AuthManager()
    ts = get_tailscale_info(port=args.port)

    print("\n" + "=" * 66)
    print("  LocalGravity — Self-Hosted Antigravity & Full PC Remote (9060 XT)")
    print("=" * 66)
    print(f"  Local URL     : http://127.0.0.1:{args.port}")
    if ts.get("tailscale_url"):
        print(f"  Tailscale URL : {ts['tailscale_url']}   <-- Open on your phone")
    if ts.get("magicdns_url"):
        print(f"  MagicDNS URL  : {ts['magicdns_url']}")
    for ip in ts.get("lan_ips") or []:
        print(f"  LAN URL       : http://{ip}:{args.port}")
    print(f"  Access Code   : {auth.passcode}")
    print("-" * 66)
    if not ts.get("tailscale_url"):
        print("  Tip: Sign in to Tailscale on Windows to see your 100.x.x.x URL.")
    print(f"  HTTPS PWA Tip : {ts['https_serve_cmd']}")
    print("=" * 66 + "\n")

    uvicorn.run(
        "backend.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
