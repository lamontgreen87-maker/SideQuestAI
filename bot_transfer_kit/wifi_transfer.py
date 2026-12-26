"""Package and serve ScienceBot / Classroom / CodeBot (`hive_mind`) + MathWhiz (`mathwhiz`) + Gaming scripts over local Wi-Fi."""
from __future__ import annotations

import argparse
import functools
import hashlib
import hmac
import os
import secrets
import socket
import sys
import urllib.parse
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


KIT_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = KIT_DIR.parent
DEFAULT_OUT_ZIP = KIT_DIR / "dist" / "BotTransferPackage.zip"

EXCLUDE_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".git",
    ".venv",
    ".venv_train",
    "rocm_train_venv",
    "venv",
    "dist",
    "node_modules",
}

EXCLUDE_FILE_SUFFIXES = (".pyc", ".pyo", ".log", ".tmp")

HEAVY_REGEN_RELPATHS = {
    "mathwhiz/data/finetune",
    "mathwhiz/data/bounty_repos",
    "mathwhiz/lean_workspace",
}


def detect_lan_ips() -> List[str]:
    """Return likely local Wi-Fi / LAN IPv4 addresses on this machine."""
    ips: List[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.168.1.1", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith(("127.", "169.254.")):
                ips.append(ip)
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith(("127.", "169.254.")) and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return ips or ["127.0.0.1"]


def _should_skip_relpath(rel_posix: str, include_heavy: bool) -> bool:
    if not include_heavy:
        for heavy in HEAVY_REGEN_RELPATHS:
            if rel_posix == heavy or rel_posix.startswith(heavy + "/"):
                return True
        if rel_posix.startswith("models/sciencebot-mk5-8b") or rel_posix == "models/Modelfile.sciencebot-mk5-8b":
            return True
    parts = rel_posix.split("/")
    if any(p in EXCLUDE_DIR_NAMES for p in parts):
        return True
    if rel_posix.endswith(EXCLUDE_FILE_SUFFIXES):
        return True
    return False


def collect_project_files(
    root_dir: Path,
    include_heavy: bool = False,
    include_models: bool = False,
) -> List[Tuple[Path, str]]:
    """Collect `(disk_path, zip_arcname)` pairs cleanly, following junctions safely without cycles."""
    collected: List[Tuple[Path, str]] = []
    project_dirs = ["hive_mind", "mathwhiz", "bot_transfer_kit"]
    if include_models:
        project_dirs.append("models")

    for proj in project_dirs:
        base = root_dir / proj
        if not base.exists():
            continue
        visited_real_dirs = set()
        for dirpath, dirnames, filenames in os.walk(base, topdown=True, followlinks=True):
            real_dir = os.path.realpath(dirpath)
            if real_dir in visited_real_dirs:
                dirnames[:] = []
                continue
            visited_real_dirs.add(real_dir)

            rel_dir = Path(dirpath).relative_to(root_dir).as_posix()
            # Prune excluded subdirectories in-place before descending
            kept_dirs: List[str] = []
            for d in sorted(dirnames):
                cand_rel = f"{rel_dir}/{d}" if rel_dir != "." else d
                if not _should_skip_relpath(cand_rel, include_heavy=include_heavy):
                    kept_dirs.append(d)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                cand_rel = f"{rel_dir}/{fname}"
                if _should_skip_relpath(cand_rel, include_heavy=include_heavy):
                    continue
                fp = Path(dirpath) / fname
                if fp.is_file():
                    collected.append((fp, cand_rel))
    return collected


def build_transfer_zip(
    root_dir: Path,
    out_zip: Path,
    include_heavy: bool = False,
    include_models: bool = False,
) -> Dict[str, object]:
    """Create transfer zip package and return file count, raw/zip bytes, and SHA-256."""
    files = collect_project_files(root_dir, include_heavy=include_heavy, include_models=include_models)
    if not files:
        raise FileNotFoundError(f"No project files found under {root_dir}")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(".zip.tmp")
    raw_bytes = 0

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        for src_path, arcname in files:
            try:
                raw_bytes += src_path.stat().st_size
                zf.write(src_path, arcname=arcname)
            except OSError as exc:
                print(f"[WARN] Skipping locked/unreadable file {src_path}: {exc}", flush=True)
    tmp_zip.replace(out_zip)

    h = hashlib.sha256()
    with out_zip.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return {
        "zip_path": str(out_zip),
        "file_count": len(files),
        "raw_mb": round(raw_bytes / (1024 * 1024), 1),
        "zip_mb": round(out_zip.stat().st_size / (1024 * 1024), 1),
        "sha256": h.hexdigest(),
        "include_heavy": include_heavy,
    }


def render_bootstrap_ps1(base_url: str, token: str, sha256_hex: str, default_dest: str = r"C:\dt") -> str:
    """Build the PowerShell one-liner receiver script downloaded by the new Gaming PC."""
    pkg_url = f"{base_url.rstrip('/')}/package.zip?t={token}"
    return f"""$ErrorActionPreference = 'Stop'
$dest = '{default_dest}'
$zipPath = Join-Path $dest 'BotTransferPackage.zip'
New-Item -ItemType Directory -Force -Path $dest | Out-Null
Write-Host "Downloading BotTransferPackage.zip from {base_url}..." -ForegroundColor Cyan
Invoke-WebRequest -Uri '{pkg_url}' -OutFile $zipPath -UseBasicParsing
$gotHash = (Get-FileHash -Path $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($gotHash -ne '{sha256_hex}') {{
    throw "SHA-256 mismatch! Expected {sha256_hex}, got $gotHash"
}}
Write-Host "Verified SHA-256 ($gotHash). Extracting to $dest..." -ForegroundColor Green
Add-Type -AssemblyName System.IO.Compression.FileSystem
$destFull = [System.IO.Path]::GetFullPath($dest).TrimEnd('\\') + '\\'
$archive = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
try {{
    foreach ($entry in $archive.Entries) {{
        if (-not $entry.Name) {{ continue }}
        $rel = $entry.FullName.Replace('/', '\\')
        $target = [System.IO.Path]::GetFullPath((Join-Path $dest $rel))
        if (-not $target.StartsWith($destFull, [System.StringComparison]::OrdinalIgnoreCase)) {{
            throw "Blocked unsafe archive entry: $($entry.FullName)"
        }}
        $parent = Split-Path -Parent $target
        if ($parent) {{ [System.IO.Directory]::CreateDirectory($parent) | Out-Null }}
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target, $true)
    }}
}} finally {{
    $archive.Dispose()
}}
Write-Host "Extracted cleanly to $dest!" -ForegroundColor Green
$setupScript = Join-Path $dest 'bot_transfer_kit\\Setup_New_Gaming_PC.ps1'
if (Test-Path $setupScript) {{
    $ans = Read-Host "Run New Gaming PC setup now (installs Python deps & Desktop shortcuts)? [Y/n]"
    if (-not $ans -or $ans -match '^[Yy]') {{
        & $setupScript -RootDir $dest
    }}
}}
"""


class WifiTransferHandler(BaseHTTPRequestHandler):
    """Token-authenticated read-only HTTP handler serving bootstrap.ps1 and package.zip over LAN."""

    zip_path: Path = DEFAULT_OUT_ZIP
    token: str = ""
    sha256_hex: str = ""
    advertised_host: str = "127.0.0.1"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        print(f"[WiFi-Transfer] {self.address_string()} - {format % args}", flush=True)

    def _authorized(self, query: Dict[str, List[str]]) -> bool:
        got = (query.get("t") or [""])[0]
        return bool(self.token) and hmac.compare_digest(got, self.token)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(parsed.query)
        if not self._authorized(query):
            self.send_response(403)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"Forbidden: missing or invalid transfer token (?t=...).\n")
            return

        if parsed.path == "/bootstrap.ps1":
            host_hdr = self.headers.get("Host") or f"{self.advertised_host}:{self.server.server_port}"
            script = render_bootstrap_ps1(f"http://{host_hdr}", self.token, self.sha256_hex).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(script)))
            self.end_headers()
            self.wfile.write(script)
            return

        if parsed.path == "/package.zip":
            if not self.zip_path.is_file():
                self.send_error(404, "Package zip not found")
                return
            size = self.zip_path.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", f'attachment; filename="{self.zip_path.name}"')
            self.send_header("Content-Length", str(size))
            self.send_header("X-SHA256", self.sha256_hex)
            self.end_headers()
            with self.zip_path.open("rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except BrokenPipeError:
                        break
            return

        self.send_error(404, "Not found")


def create_server(
    zip_path: Path,
    sha256_hex: str,
    token: str,
    host: str = "0.0.0.0",
    port: int = 8787,
    advertised_host: str = "127.0.0.1",
) -> ThreadingHTTPServer:
    handler_cls = type(
        "_BoundWifiTransferHandler",
        (WifiTransferHandler,),
        {
            "zip_path": Path(zip_path),
            "token": token,
            "sha256_hex": sha256_hex,
            "advertised_host": advertised_host,
        },
    )
    return ThreadingHTTPServer((host, port), handler_cls)


def main() -> None:
    parser = argparse.ArgumentParser(description="Package & serve hive_mind + mathwhiz + Gaming Mode scripts over Wi-Fi.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Workspace root containing hive_mind & mathwhiz.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_ZIP, help="Output zip archive path.")
    parser.add_argument("--full", action="store_true", help="Include heavy regenerable caches (finetune, bounty_repos, lean_workspace).")
    parser.add_argument("--include-models", action="store_true", help="Include active custom GGUF models in C:\\dt\\models (sciencebot-mk6-8b, codebot-8b, mathwhiz-distill:1.5b ~10 GB).")
    parser.add_argument("--export-only", action="store_true", help="Build zip archive without starting Wi-Fi HTTP server.")
    parser.add_argument("--reuse-zip", action="store_true", help="Reuse existing zip if present instead of rebuilding.")
    parser.add_argument("--port", type=int, default=8787, help="LAN HTTP port for Wi-Fi transfer.")
    args = parser.parse_args()

    if args.reuse_zip and args.out.is_file():
        h = hashlib.sha256()
        with args.out.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        meta = {
            "zip_path": str(args.out),
            "zip_mb": round(args.out.stat().st_size / (1024 * 1024), 1),
            "sha256": h.hexdigest(),
        }
    else:
        mode_lbl = "FULL (~30 GB incl. caches + all models)" if args.full else "FAST CORE (skips finetune/bounty_repos/lean_workspace)"
        if args.include_models:
            mode_lbl += " + MODELS (C:\\dt\\models: sciencebot-mk6-8b, codebot-8b, mathwhiz-distill)"
        print(f"Building {mode_lbl} bundle at {args.out} ...", flush=True)
        meta = build_transfer_zip(args.root, args.out, include_heavy=args.full, include_models=args.include_models)

    print(f"Ready: {meta['zip_path']} ({meta['zip_mb']} MB, sha256={meta['sha256'][:16]}...)", flush=True)
    if args.export_only:
        return

    token = secrets.token_urlsafe(9)
    lan_ips = detect_lan_ips()
    primary_ip = lan_ips[0]
    srv = create_server(args.out, str(meta["sha256"]), token, host="0.0.0.0", port=args.port, advertised_host=primary_ip)
    print("\n=== WI-FI TRANSFER SERVER LIVE ===", flush=True)
    print("Run this ONE command in PowerShell on your NEW Gaming PC (on the same Wi-Fi):", flush=True)
    for ip in lan_ips:
        print(f'  irm "http://{ip}:{args.port}/bootstrap.ps1?t={token}" | iex', flush=True)
    print("\nNote: If it times out on first try, allow TCP port", args.port, "on Windows Firewall (Private Wi-Fi):", flush=True)
    print(f'  New-NetFirewallRule -DisplayName "BotWifiTransfer" -Direction Inbound -Protocol TCP -LocalPort {args.port} -Action Allow', flush=True)
    print("\nPress Ctrl+C here after the new PC finishes downloading & extracting.", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Wi-Fi transfer server cleanly.")
        srv.server_close()


if __name__ == "__main__":
    main()
