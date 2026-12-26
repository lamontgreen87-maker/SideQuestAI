"""Contest & Bug-Bounty Repository Lifecycle Manager for Math Whiz.

Safely clones, updates, builds, and tracks external Solidity / Foundry audit repositories inside
`data/bounty_repos/` (Sherlock, Cantina, Code4rena, Immunefi, DeFiHackLabs, benchmarks) and parses
their `scope.txt` / `foundry.toml` metadata cleanly.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
from typing import Any

from math_whiz.defi_verifier import (
    _run_subprocess,
    _subprocess_env,
    discover_repo_scope,
    ensure_bounty_repo_dependencies,
    get_defi_toolchain_status,
)

_SAFE_URL_RE = re.compile(r"^(?:https?://[^\s]+|git@[A-Za-z0-9._-]+:[^\s]+)$")


def _sanitize_slug(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", (raw or "").strip()).strip(".-")
    return cleaned or "contest-repo"


def _slug_from_url(repo_url: str) -> str:
    raw = (repo_url or "").strip()
    local_p = Path(raw)
    if local_p.exists():
        return _sanitize_slug(local_p.name)
    tail = raw.replace("\\", "/").rstrip("/").split("/")[-1]
    if tail.endswith(".git"):
        tail = tail[:-4]
    return _sanitize_slug(tail)


def save_repo_scope(repo_dir: str | Path, scope_text: str) -> dict[str, Any]:
    """Write an explicit `scope.txt` inside a watched bounty repo and return resolved in-scope files."""
    root = Path(repo_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {repo_dir}")
    sp = root / "scope.txt"
    sp.write_text((scope_text or "").strip() + "\n", encoding="utf-8")
    scope = discover_repo_scope(root)
    return {
        "repo_dir": str(root),
        "scope_file": str(sp),
        "scope_source": scope["scope_source"],
        "in_scope_count": len(scope["files"]),
        "in_scope_files": [str(p.relative_to(root)).replace("\\", "/") for p in scope["files"][:50]],
    }


def list_watched_bounty_repos(watch_dir: str | Path = "data/bounty_repos") -> list[dict[str, Any]]:
    """Inventory all contest repos & standalone `.sol` targets inside `watch_dir`."""
    root = Path(watch_dir)
    if not root.exists() or not root.is_dir():
        return []

    items: list[dict[str, Any]] = []
    for entry in sorted(root.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            try:
                scope = discover_repo_scope(entry, max_files=250)
            except Exception:
                scope = {"files": [], "scope_source": "error", "is_foundry": False}
            git_commit = ""
            git_branch = ""
            if (entry / ".git").exists():
                rc1, out1, _ = _run_subprocess(["git", "rev-parse", "--short", "HEAD"], cwd=entry, timeout_s=8.0)
                if rc1 == 0:
                    git_commit = out1.strip()
                rc2, out2, _ = _run_subprocess(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=entry, timeout_s=8.0)
                if rc2 == 0:
                    git_branch = out2.strip()
            has_scope_file = any((entry / fn).is_file() for fn in ("scope.txt", "in-scope.txt", "audit-scope.txt", ".scope"))
            froot = Path(scope["foundry_root"]) if scope.get("foundry_root") else entry
            bounty_meta: dict[str, Any] = {}
            meta_file = entry / ".bounty_meta.json"
            if meta_file.is_file():
                try:
                    import json as _json

                    parsed_m = _json.loads(meta_file.read_text(encoding="utf-8", errors="ignore"))
                    if isinstance(parsed_m, dict):
                        bounty_meta = parsed_m
                except Exception:
                    pass
            items.append(
                {
                    "name": entry.name,
                    "path": str(entry.resolve()),
                    "kind": "repo",
                    "is_foundry": bool(scope.get("is_foundry")),
                    "foundry_root": str(scope.get("foundry_root") or ""),
                    "has_scope_file": has_scope_file,
                    "scope_source": str(scope.get("scope_source") or ""),
                    "in_scope_files": len(scope.get("files") or []),
                    "git_branch": git_branch,
                    "git_commit": git_commit,
                    "forge_compiled": (froot / "out").is_dir(),
                    "bounty_meta": bounty_meta,
                }
            )
        elif entry.is_file() and entry.suffix.lower() == ".sol":
            items.append(
                {
                    "name": entry.name,
                    "path": str(entry.resolve()),
                    "kind": "sol_file",
                    "is_foundry": False,
                    "has_scope_file": False,
                    "scope_source": "single_file",
                    "in_scope_files": 1,
                    "git_branch": "",
                    "git_commit": "",
                    "forge_compiled": False,
                }
            )
    return items


def clone_bounty_repo(
    repo_url: str,
    *,
    watch_dir: str | Path = "data/bounty_repos",
    name: str = "",
    branch: str = "",
    scope_text: str = "",
    init_submodules: bool = True,
    verify_build: bool = True,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Clone (or fast-forward pull) a Git contest repo into `watch_dir/<slug>` and probe Foundry build."""
    raw_url = (repo_url or "").strip()
    if not raw_url:
        raise ValueError("Repository URL or path is required.")
    local_cand = Path(raw_url)
    is_local = local_cand.exists() and local_cand.is_dir()
    if not is_local and not _SAFE_URL_RE.match(raw_url):
        raise ValueError("Repository URL must be an https://, http://, git@ URL, or existing local directory.")
    if branch and branch.strip().startswith("-"):
        raise ValueError("Invalid git branch name.")

    base_dir = Path(watch_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    slug = _sanitize_slug(name) if name.strip() else _slug_from_url(raw_url)
    dest = (base_dir / slug).resolve()
    dest.relative_to(base_dir.resolve())

    git_env = _subprocess_env()
    action = "cloned"
    if dest.exists() and (dest / ".git").exists():
        rc, out, err = _run_subprocess(["git", "pull", "--ff-only"], cwd=dest, timeout_s=timeout_s, env=git_env)
        action = "updated" if rc == 0 else "existing"
        git_msg = (out or err).strip()[:400]
    elif dest.exists():
        action = "existing"
        git_msg = "Directory already exists"
    else:
        cmd = ["git", "clone", "--depth", "1"]
        if branch.strip():
            cmd.extend(["--branch", branch.strip()])
        cmd.extend(["--", raw_url, str(dest)])
        rc, out, err = _run_subprocess(cmd, cwd=base_dir, timeout_s=timeout_s, env=git_env)
        if rc != 0:
            raise RuntimeError(f"git clone failed ({rc}): {(err or out).strip()[:400]}")
        git_msg = (out or err).strip()[:400]

    submod_status = "none"
    if init_submodules and (dest / ".gitmodules").is_file():
        rc_s, out_s, err_s = _run_subprocess(
            ["git", "submodule", "update", "--init", "--recursive", "--depth", "1"],
            cwd=dest,
            timeout_s=timeout_s,
            env=git_env,
        )
        submod_status = "ok" if rc_s == 0 else f"warn: {(err_s or out_s).strip()[:200]}"

    if init_submodules:
        try:
            ensure_bounty_repo_dependencies(dest, timeout_s=timeout_s)
        except Exception:
            pass

    if scope_text.strip():
        save_repo_scope(dest, scope_text)

    scope = discover_repo_scope(dest, max_files=250)
    tools = get_defi_toolchain_status()
    build_ok: bool | None = None
    build_note = ""
    if verify_build and scope.get("is_foundry") and tools.get("forge"):
        froot = Path(scope["foundry_root"]) if scope.get("foundry_root") else dest
        env = _subprocess_env(froot)
        rc_b, out_b, err_b = _run_subprocess([str(tools["forge"]), "build"], cwd=froot, timeout_s=90.0, env=env)
        build_ok = rc_b == 0
        build_note = "forge build ok" if build_ok else (err_b or out_b).strip()[-400:]

    return {
        "ok": True,
        "action": action,
        "name": slug,
        "path": str(dest),
        "git_message": git_msg,
        "submodules": submod_status,
        "is_foundry": bool(scope.get("is_foundry")),
        "scope_source": str(scope.get("scope_source") or ""),
        "in_scope_files": len(scope.get("files") or []),
        "forge_build_ok": build_ok,
        "forge_build_note": build_note,
    }
