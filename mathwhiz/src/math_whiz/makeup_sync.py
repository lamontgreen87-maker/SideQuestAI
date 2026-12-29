"""Two-way MathBot makeup (code modules, pipeline config, dependencies) & piping reflection.

Allows changes made to MathWhiz on either networked PC (SER5 or Gaming PC) to mirror
cleanly across LAN / Tailscale peers without manual file copying, while:
  - Enforcing strict path allowlists (`src/math_whiz/**/*.py`, `scripts/*.py`, `tests/*.py`, `pyproject.toml`)
  - Never overwriting machine-local `.env`, databases, or checkpoints
  - Verifying Python syntax (`compile()`) and TOML validity before replacing any file
  - Preventing older timestamps from overwriting newer edits
  - Exposing structured live pipeline ("piping") snapshots so both peers reflect & compare setup
"""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import threading
import time
import tomllib
import urllib.parse
from typing import Any

_MAX_MAKEUP_FILE_BYTES = 2 * 1024 * 1024
_MANIFEST_CACHE_LOCK = threading.Lock()
_MANIFEST_CACHE: dict[tuple[str, str], tuple[tuple[tuple[str, int, int], ...], int | None, float, dict[str, Any]]] = {}
_PIPELINE_CACHE_TTL_SEC = 15.0
_EXCLUDED_DIR_PARTS: frozenset[str] = frozenset({
    "__pycache__",
    ".pytest_cache",
    ".git",
    "data",
    "checkpoints",
    "logs",
})


def resolve_project_root(explicit: str | Path | None = None) -> Path:
    """Resolve the MathWhiz repository/project root cleanly even under Windows junctions."""
    if explicit is not None:
        return Path(explicit).resolve()
    return Path(__file__).resolve().parents[2]


def normalize_makeup_path(raw_path: str) -> str:
    """Normalize and validate an allowlisted relative project file path."""
    cleaned = str(raw_path or "").strip().replace("\\", "/").lstrip("/")
    if not cleaned or ":" in cleaned:
        raise ValueError(f"Invalid makeup path: {raw_path!r}")
    pure = PurePosixPath(cleaned)
    parts = pure.parts
    if not parts or any(p in ("", ".", "..") for p in parts) or any(p in _EXCLUDED_DIR_PARTS for p in parts):
        raise ValueError(f"Disallowed makeup path component: {raw_path!r}")
    rel = "/".join(parts)
    if rel == "pyproject.toml":
        return rel
    if (
        len(parts) >= 3
        and parts[0] == "src"
        and parts[1] == "math_whiz"
        and pure.suffix == ".py"
    ):
        return rel
    if len(parts) == 2 and parts[0] in ("scripts", "tests") and pure.suffix == ".py":
        return rel
    raise ValueError(f"Path outside allowed MathBot makeup scope: {raw_path!r}")


def iter_makeup_files(project_root: str | Path | None = None) -> list[tuple[str, Path]]:
    """Return sorted `(rel_posix_path, abs_path)` pairs for all tracked MathBot makeup files."""
    root = resolve_project_root(project_root)
    found: dict[str, Path] = {}

    src_pkg = root / "src" / "math_whiz"
    if src_pkg.is_dir():
        for pyf in src_pkg.rglob("*.py"):
            if not pyf.is_file() or "__pycache__" in pyf.parts:
                continue
            rel = pyf.relative_to(root).as_posix()
            try:
                found[normalize_makeup_path(rel)] = pyf
            except ValueError:
                continue

    for folder in ("scripts", "tests"):
        fdir = root / folder
        if fdir.is_dir():
            for pyf in fdir.glob("*.py"):
                if not pyf.is_file():
                    continue
                rel = f"{folder}/{pyf.name}"
                try:
                    found[normalize_makeup_path(rel)] = pyf
                except ValueError:
                    continue

    pyproj = root / "pyproject.toml"
    if pyproj.is_file():
        found["pyproject.toml"] = pyproj

    return sorted(found.items(), key=lambda kv: kv[0])


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_makeup_content(rel_path: str, raw_bytes: bytes) -> None:
    """Validate syntax & size limits before writing or pushing any synced makeup file."""
    if len(raw_bytes) > _MAX_MAKEUP_FILE_BYTES:
        raise ValueError(f"Makeup file {rel_path} exceeds {_MAX_MAKEUP_FILE_BYTES} bytes")
    if rel_path.endswith(".py"):
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Non-UTF8 Python file {rel_path}: {exc}") from exc
        try:
            compile(text, rel_path, "exec")
        except SyntaxError as exc:
            raise ValueError(f"Syntax error in {rel_path}:{exc.lineno}: {exc.msg}") from exc
    elif rel_path == "pyproject.toml":
        try:
            tomllib.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid pyproject.toml: {exc}") from exc


def inspect_missing_pip_packages(project_root: str | Path | None = None) -> list[str]:
    """Return declared `pyproject.toml` dependencies missing from the current Python environment."""
    root = resolve_project_root(project_root)
    pyproj = root / "pyproject.toml"
    if not pyproj.is_file():
        return []
    try:
        parsed = tomllib.loads(pyproj.read_text(encoding="utf-8"))
        deps = list((parsed.get("project") or {}).get("dependencies") or [])
    except Exception:
        return []
    missing: list[str] = []
    for raw_dep in deps:
        spec = str(raw_dep).strip()
        if not spec:
            continue
        pkg_name = spec.split("[", 1)[0]
        for sep in (">=", "<=", "==", "!=", "~=", ">", "<", ";"):
            pkg_name = pkg_name.split(sep, 1)[0]
        pkg_name = pkg_name.strip()
        if not pkg_name:
            continue
        try:
            importlib.metadata.version(pkg_name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(spec)
        except Exception:
            continue
    return missing


def build_pipeline_makeup(
    *,
    store: Any | None = None,
    checkpoints_dir: str | Path | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Build a structured live snapshot of MathBot's internal piping & configuration."""
    root = resolve_project_root(project_root)

    try:
        from math_whiz.sandbox import MOVE_TYPES

        move_types = list(MOVE_TYPES)
    except Exception:
        move_types = []

    try:
        from math_whiz.translator import get_translator_status

        tr_status = get_translator_status()
        tr_summary = {
            "backend": str(tr_status.get("active_backend") or tr_status.get("backend") or "DeterministicAutoformalizer"),
            "llm_configured": bool(tr_status.get("llm_configured")),
            "model": str(tr_status.get("model") or ""),
        }
    except Exception:
        tr_summary = {"backend": "unknown", "llm_configured": False, "model": ""}

    try:
        from math_whiz.lean_kernel import get_lean_status

        lean_st = get_lean_status()
        lean_summary = {
            "lean_available": bool(lean_st.get("lean_available")),
            "mathlib_available": bool(lean_st.get("mathlib_available")),
        }
    except Exception:
        lean_summary = {"lean_available": False, "mathlib_available": False}

    try:
        from math_whiz.pvp_arena import PVP_DIVISIONS

        divisions = list(PVP_DIVISIONS)
    except Exception:
        divisions = ["algebra_answers", "word_competition", "lean4_proof"]

    ckpt_summary: dict[str, Any] = {}
    if store is not None:
        try:
            ck = store.get_active_checkpoint()
            if isinstance(ck, dict) and ck:
                ckpt_summary = {
                    "id": ck.get("id"),
                    "arena_score": ck.get("arena_score"),
                    "solved_count": ck.get("solved_count"),
                    "total_eval": ck.get("total_eval"),
                }
        except Exception:
            pass

    missing_pkgs = inspect_missing_pip_packages(root)
    snapshot: dict[str, Any] = {
        "solver_piping": {
            "move_count": len(move_types),
            "move_types": move_types,
            "verifier": "Gate-2 Symbolic + 50-Digit mpmath",
            "translator": tr_summary,
            "lean4": lean_summary,
        },
        "pvp_piping": {
            "divisions": divisions,
            "style_axes": ["form", "creativity", "moves", "pace", "boldness"],
            "competition_learning": True,
            "auto_pvp_stage": str(os.environ.get("MATH_WHIZ_AUTO_PVP_STAGE", "") or ""),
            "pvp_bot_id": str(os.environ.get("MATH_WHIZ_PVP_BOT_ID", "") or ""),
        },
        "brain_piping": {
            "architecture": "FourMindBrain",
            "active_checkpoint": ckpt_summary,
            "checkpoints_dir": str(checkpoints_dir or ""),
        },
        "python_piping": {
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "missing_packages": missing_pkgs,
            "deps_ok": len(missing_pkgs) == 0,
        },
    }
    raw_canon = json.dumps(snapshot, sort_keys=True, ensure_ascii=False)
    snapshot["pipeline_fingerprint"] = hashlib.sha256(raw_canon.encode("utf-8")).hexdigest()[:16]
    return snapshot


def build_makeup_manifest(
    project_root: str | Path | None = None,
    *,
    store: Any | None = None,
    checkpoints_dir: str | Path | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Build manifest of all tracked source/pipeline files, SHA-256 hashes, and piping snapshot."""
    root = resolve_project_root(project_root)
    ckpt_key = str(checkpoints_dir or "")
    entries = iter_makeup_files(root)
    stat_list: list[tuple[str, Path, Any]] = []
    stat_sig_items: list[tuple[str, int, int]] = []
    for rel_path, abs_path in entries:
        try:
            st = abs_path.stat()
        except OSError:
            continue
        stat_list.append((rel_path, abs_path, st))
        stat_sig_items.append((rel_path, int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))), int(st.st_size)))
    stat_sig = tuple(stat_sig_items)

    ck_id: int | None = None
    if store is not None and use_cache:
        try:
            ck = store.get_active_checkpoint()
            if isinstance(ck, dict) and ck.get("id") is not None:
                ck_id = int(ck["id"])
        except Exception:
            ck_id = None

    cache_key = (str(root), ckpt_key)
    now_m = time.monotonic()
    if use_cache:
        with _MANIFEST_CACHE_LOCK:
            hit = _MANIFEST_CACHE.get(cache_key)
            if hit is not None:
                cached_sig, cached_ck_id, cached_at, cached_man = hit
                if (
                    cached_sig == stat_sig
                    and cached_ck_id == ck_id
                    and (now_m - cached_at) < _PIPELINE_CACHE_TTL_SEC
                ):
                    return dict(cached_man)

    files: list[dict[str, Any]] = []
    hash_acc = hashlib.sha256()

    for rel_path, abs_path, st in stat_list:
        try:
            data = abs_path.read_bytes()
        except OSError:
            continue
        f_sha = _sha256_bytes(data)
        files.append({
            "path": rel_path,
            "sha256": f_sha,
            "size": len(data),
            "mtime": round(float(st.st_mtime), 3),
        })
        hash_acc.update(f"{rel_path}:{f_sha}\n".encode("utf-8"))

    pipeline = build_pipeline_makeup(store=store, checkpoints_dir=checkpoints_dir, project_root=root)
    result = {
        "project_root": str(root),
        "makeup_fingerprint": hash_acc.hexdigest()[:16],
        "file_count": len(files),
        "pipeline_fingerprint": pipeline["pipeline_fingerprint"],
        "pipeline_snapshot": pipeline,
        "files": files,
        "generated_at": round(time.time(), 2),
    }
    if use_cache:
        with _MANIFEST_CACHE_LOCK:
            _MANIFEST_CACHE[cache_key] = (stat_sig, ck_id, time.monotonic(), result)
    return dict(result)


def read_makeup_file(rel_path: str, project_root: str | Path | None = None) -> dict[str, Any]:
    """Read an allowlisted makeup file for peer pull transmission."""
    norm = normalize_makeup_path(rel_path)
    root = resolve_project_root(project_root)
    target = (root / norm).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Makeup file not found: {norm}")
    data = target.read_bytes()
    _validate_makeup_content(norm, data)
    st = target.stat()
    return {
        "path": norm,
        "sha256": _sha256_bytes(data),
        "size": len(data),
        "mtime": round(float(st.st_mtime), 3),
        "content_b64": base64.b64encode(data).decode("ascii"),
    }


def _clear_module_pycache(root: Path, rel_path: str) -> None:
    target = root / rel_path
    pycache = target.parent / "__pycache__"
    if not pycache.is_dir():
        return
    stem = target.stem
    for pyc in pycache.glob(f"{stem}.*.pyc"):
        try:
            pyc.unlink()
        except OSError:
            pass


def receive_makeup_file(
    *,
    rel_path: str,
    raw_bytes: bytes,
    expected_sha256: str = "",
    incoming_mtime: float = 0.0,
    force: bool = False,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and atomically write an incoming makeup file when newer or missing locally."""
    norm = normalize_makeup_path(rel_path)
    actual_sha = _sha256_bytes(raw_bytes)
    if expected_sha256 and actual_sha.lower() != expected_sha256.strip().lower():
        raise ValueError(f"SHA-256 mismatch for {norm}")
    _validate_makeup_content(norm, raw_bytes)

    root = resolve_project_root(project_root)
    dst = root / norm
    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.is_file():
        local_bytes = dst.read_bytes()
        local_sha = _sha256_bytes(local_bytes)
        if local_sha == actual_sha:
            return {"applied": False, "path": norm, "reason": "identical", "sha256": actual_sha}
        local_mtime = float(dst.stat().st_mtime)
        if not force and incoming_mtime > 0.0 and incoming_mtime < local_mtime - 0.5:
            return {
                "applied": False,
                "path": norm,
                "reason": "local_file_newer",
                "local_mtime": round(local_mtime, 3),
                "incoming_mtime": round(incoming_mtime, 3),
                "sha256": local_sha,
            }

    tmp = dst.with_name(f".{dst.name}.makeup_{os.getpid()}.tmp")
    try:
        tmp.write_bytes(raw_bytes)
        os.replace(tmp, dst)
        if incoming_mtime > 0.0:
            try:
                os.utime(dst, (time.time(), float(incoming_mtime)))
            except OSError:
                pass
        _clear_module_pycache(root, norm)
        with _MANIFEST_CACHE_LOCK:
            _MANIFEST_CACHE.clear()
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass

    return {"applied": True, "path": norm, "reason": "updated", "sha256": actual_sha, "size": len(raw_bytes)}


def _compute_pipeline_diff(local_pipe: dict[str, Any], peer_pipe: dict[str, Any]) -> list[str]:
    """Summarize visible differences between local and peer internal piping snapshots."""
    if not local_pipe or not peer_pipe:
        return []
    diffs: list[str] = []
    l_sol = local_pipe.get("solver_piping") or {}
    p_sol = peer_pipe.get("solver_piping") or {}
    if l_sol.get("move_types") != p_sol.get("move_types"):
        diffs.append(f"moves: {l_sol.get('move_count')} vs {p_sol.get('move_count')}")
    if (l_sol.get("translator") or {}).get("backend") != (p_sol.get("translator") or {}).get("backend"):
        diffs.append(
            f"translator: {(l_sol.get('translator') or {}).get('backend')} vs {(p_sol.get('translator') or {}).get('backend')}"
        )
    if (l_sol.get("lean4") or {}).get("mathlib_available") != (p_sol.get("lean4") or {}).get("mathlib_available"):
        diffs.append(
            f"lean4: {(l_sol.get('lean4') or {}).get('mathlib_available')} vs {(p_sol.get('lean4') or {}).get('mathlib_available')}"
        )
    l_pvp = local_pipe.get("pvp_piping") or {}
    p_pvp = peer_pipe.get("pvp_piping") or {}
    if l_pvp.get("style_axes") != p_pvp.get("style_axes"):
        diffs.append("pvp_style_axes differ")
    l_ck = ((local_pipe.get("brain_piping") or {}).get("active_checkpoint") or {}).get("id")
    p_ck = ((peer_pipe.get("brain_piping") or {}).get("active_checkpoint") or {}).get("id")
    if l_ck != p_ck:
        diffs.append(f"brain_ckpt: #{l_ck} vs #{p_ck}")
    return diffs


def sync_makeup_with_peer(
    store: Any,
    transport: Any,
    *,
    peer_url: str,
    local_node_id: str,
    local_hostname: str,
    checkpoints_dir: str | Path | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Two-way reflect MathBot source code & pipeline state against one remote peer."""
    root = resolve_project_root(project_root)
    local_man = build_makeup_manifest(root, store=store, checkpoints_dir=checkpoints_dir, use_cache=False)
    peer_man = transport.get_json("/api/peer/makeup")
    peer_id = str(peer_man.get("node_id") or "")
    peer_host = str(peer_man.get("hostname") or peer_url)

    if peer_id and peer_id == local_node_id:
        return {
            "ok": True,
            "skipped_self": True,
            "peer_url": peer_url,
            "peer_hostname": peer_host,
            "in_sync": True,
            "pulled_files": [],
            "pushed_files": [],
            "warnings": [],
        }

    local_map = {f["path"]: f for f in (local_man.get("files") or [])}
    peer_map = {f["path"]: f for f in (peer_man.get("files") or [])}
    all_paths = sorted(set(local_map) | set(peer_map))

    pulled_files: list[str] = []
    pushed_files: list[str] = []
    warnings: list[str] = []

    if local_man.get("makeup_fingerprint") != peer_man.get("makeup_fingerprint"):
        pull_items: list[tuple[str, dict[str, Any], dict[str, Any] | None, float]] = []
        push_items: list[tuple[int, str, dict[str, Any] | None]] = []

        for rel in all_paths:
            try:
                norm = normalize_makeup_path(rel)
            except ValueError:
                continue
            lf = local_map.get(norm)
            pf = peer_map.get(norm)
            if lf is not None and pf is not None and lf["sha256"] == pf["sha256"]:
                continue

            l_mtime = float(lf["mtime"]) if lf is not None else -1.0
            p_mtime = float(pf["mtime"]) if pf is not None else -1.0

            if pf is not None and (lf is None or p_mtime > l_mtime + 1.0):
                pull_items.append((norm, pf, lf, p_mtime))
            elif lf is not None and (pf is None or l_mtime > p_mtime + 1.0):
                # Push brand-new modules first, non-core modules next, and entrypoints last
                if pf is None:
                    prio = 0
                elif norm in ("src/math_whiz/engine.py", "src/math_whiz/web.py", "src/math_whiz/cli.py"):
                    prio = 2
                else:
                    prio = 1
                push_items.append((prio, norm, pf))

        for norm, pf, lf, p_mtime in pull_items:
            try:
                f_data = transport.get_json(f"/api/peer/makeup/file?path={urllib.parse.quote(norm)}")
                raw_b = base64.b64decode(str(f_data.get("content_b64") or "").encode("ascii"))
                res = receive_makeup_file(
                    rel_path=norm,
                    raw_bytes=raw_b,
                    expected_sha256=str(f_data.get("sha256") or pf["sha256"]),
                    incoming_mtime=float(f_data.get("mtime") or p_mtime),
                    force=(lf is None),
                    project_root=root,
                )
                if res.get("applied"):
                    pulled_files.append(norm)
            except Exception as exc:
                warnings.append(f"pull:{norm}:{exc}")

        push_items.sort(key=lambda item: (item[0], item[1]))
        for _prio, norm, pf in push_items:
            try:
                local_payload = read_makeup_file(norm, project_root=root)
                ack = transport.post_json(
                    "/api/peer/makeup",
                    {
                        "source_node_id": local_node_id,
                        "source_hostname": local_hostname,
                        "force": (pf is None),
                        "defer_reload": True,
                        **local_payload,
                    },
                )
                if ack.get("applied"):
                    pushed_files.append(norm)
            except Exception as exc:
                warnings.append(f"push:{norm}:{exc}")

        if pushed_files:
            try:
                transport.post_json(
                    "/api/peer/makeup/commit",
                    {
                        "source_node_id": local_node_id,
                        "source_hostname": local_hostname,
                        "pushed_files": pushed_files,
                    },
                )
            except Exception:
                pass

    # Refresh both manifests when files changed so fingerprints & pipeline snapshots reflect settled state
    final_local = (
        build_makeup_manifest(root, store=store, checkpoints_dir=checkpoints_dir, use_cache=False)
        if pulled_files
        else local_man
    )
    final_peer = peer_man
    if pushed_files or pulled_files:
        try:
            final_peer = transport.get_json("/api/peer/makeup")
        except Exception:
            pass
    in_sync = final_local.get("makeup_fingerprint") == final_peer.get("makeup_fingerprint")

    missing_pkgs = ((final_local.get("pipeline_snapshot") or {}).get("python_piping") or {}).get("missing_packages") or []
    if missing_pkgs and _auto_pip_enabled():
        try:
            _run_auto_pip_install(root)
        except Exception as exc:
            warnings.append(f"pip:{exc}")

    pipe_diffs = _compute_pipeline_diff(
        final_local.get("pipeline_snapshot") or {},
        final_peer.get("pipeline_snapshot") or {},
    )

    prev = store.get_app_setting("peer_makeup_status", {})
    status_map = dict(prev) if isinstance(prev, dict) else {}
    peers_section = dict(status_map.get("peers") or {}) if isinstance(status_map.get("peers"), dict) else {}
    peers_section[peer_url] = {
        "peer_url": peer_url,
        "peer_node_id": peer_id,
        "peer_hostname": peer_host,
        "peer_fingerprint": final_peer.get("makeup_fingerprint"),
        "peer_file_count": int(final_peer.get("file_count") or 0),
        "peer_pipeline_fingerprint": final_peer.get("pipeline_fingerprint"),
        "peer_pipeline_snapshot": final_peer.get("pipeline_snapshot") or {},
        "in_sync": in_sync,
        "pipeline_diffs": pipe_diffs,
        "pulled_count": len(pulled_files),
        "pushed_count": len(pushed_files),
        "pulled_files": pulled_files[:20],
        "pushed_files": pushed_files[:20],
        "warnings": warnings[:10],
        "last_sync_at": round(time.time(), 2),
    }

    prev_pending = bool(status_map.get("pending_restart"))
    prev_files = list(status_map.get("updated_files") or [])
    merged_updated = list(dict.fromkeys(prev_files + pulled_files))[:30]
    status_map.update({
        "local_fingerprint": final_local.get("makeup_fingerprint"),
        "local_pipeline_fingerprint": final_local.get("pipeline_fingerprint"),
        "local_file_count": int(final_local.get("file_count") or 0),
        "last_sync_at": round(time.time(), 2),
        "pending_restart": prev_pending or bool(pulled_files),
        "updated_files": merged_updated if (prev_pending or pulled_files) else [],
        "peers": peers_section,
    })
    store.set_app_setting("peer_makeup_status", status_map)

    return {
        "ok": True,
        "peer_url": peer_url,
        "peer_node_id": peer_id,
        "peer_hostname": peer_host,
        "local_fingerprint": final_local.get("makeup_fingerprint"),
        "peer_fingerprint": final_peer.get("makeup_fingerprint"),
        "in_sync": in_sync,
        "pulled_count": len(pulled_files),
        "pushed_count": len(pushed_files),
        "pulled_files": pulled_files,
        "pushed_files": pushed_files,
        "pipeline_diffs": pipe_diffs,
        "warnings": warnings,
        "restart_needed": bool(pulled_files),
    }


def _auto_pip_enabled() -> bool:
    raw = str(os.environ.get("MATH_WHIZ_AUTO_PIP_SYNC", "0") or "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _run_auto_pip_install(project_root: Path) -> None:
    import subprocess

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-e", str(project_root), "--quiet"],
        cwd=str(project_root),
        check=True,
        timeout=120,
    )


def mark_makeup_restarted(store: Any) -> None:
    """Clear pending code-reload flags right after server startup."""
    prev = store.get_app_setting("peer_makeup_status", {})
    if isinstance(prev, dict) and prev.get("pending_restart"):
        prev = dict(prev)
        prev["pending_restart"] = False
        prev["updated_files"] = []
        store.set_app_setting("peer_makeup_status", prev)


def get_makeup_reflection_status(
    store: Any,
    *,
    checkpoints_dir: str | Path | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Return local MathBot makeup + pipeline snapshot paired with peers' reflected piping status."""
    man = build_makeup_manifest(project_root, store=store, checkpoints_dir=checkpoints_dir)
    saved = store.get_app_setting("peer_makeup_status", {})
    saved_map = dict(saved) if isinstance(saved, dict) else {}
    return {
        "local_fingerprint": man["makeup_fingerprint"],
        "local_file_count": man["file_count"],
        "pipeline_fingerprint": man["pipeline_fingerprint"],
        "pipeline_snapshot": man["pipeline_snapshot"],
        "pending_restart": bool(saved_map.get("pending_restart", False)),
        "updated_files": list(saved_map.get("updated_files") or []),
        "last_sync_at": saved_map.get("last_sync_at"),
        "peers": dict(saved_map.get("peers") or {}),
    }
