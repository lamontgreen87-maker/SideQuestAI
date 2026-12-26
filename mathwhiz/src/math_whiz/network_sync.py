"""Safe, atomic LAN mirror for MathWhiz (MathBot) -> shared /dt network folder (e.g. Z:\\mathwhiz).

Keeps the other PC on the local network updated with:
  - Consistent SQLite snapshot of `data/math_whiz.db` (created via sqlite3 online `.backup()`
    on local SSD first, then streamed once over SMB and atomically swapped).
  - Latest neural brain checkpoints (`checkpoints/active_brain.pt` + recent `brain_*.pt`).
  - Updated Python source modules (`src/math_whiz/*.py`) & finetune bundles (`data/finetune/`).
  - `data/network_sync_status.json` manifest with host, timestamp, and stats.

If the target share is offline, or if the remote PC currently holds an open file lock on
`math_whiz.db`, the sync never crashes MathWhiz and safely writes `math_whiz_latest.db`
alongside `network_sync_status.json`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional

_SYNC_LOCK = threading.Lock()
_LAST_SYNC_AT = 0.0


def resolve_share_dir(explicit: Optional[str | Path] = None) -> Optional[Path]:
    """Return the configured shared /dt/mathwhiz directory if reachable, else None."""
    if explicit:
        return Path(explicit)
    env_val = (os.getenv("MATH_WHIZ_SHARE_DIR") or "").strip()
    candidates: List[Path] = []
    if env_val:
        candidates.append(Path(env_val))
    else:
        candidates.extend([Path(r"Z:\mathwhiz"), Path(r"\\192.168.1.208\dt\mathwhiz")])
    for cand in candidates:
        try:
            if cand.exists() or cand.parent.exists():
                return cand
        except OSError:
            continue
    return None


def _copy_if_changed(src: Path, dst: Path) -> bool:
    """Copy file atomically via `.tmp` only if size or mtime differs."""
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        s_st = src.stat()
        d_st = dst.stat()
        if s_st.st_size == d_st.st_size and abs(s_st.st_mtime - d_st.st_mtime) < 2.0:
            return False
    tmp = dst.with_name(dst.name + ".sync_tmp")
    shutil.copy2(src, tmp)
    try:
        os.replace(tmp, dst)
    except OSError:
        # Fallback if remote Windows PC holds a read lock
        try:
            shutil.copy2(tmp, dst)
            tmp.unlink(missing_ok=True)
        except OSError:
            tmp.unlink(missing_ok=True)
            raise
    return True


def _backup_sqlite_locally(src_db: Path, stage_db: Path) -> None:
    """Create a transactionally consistent local SQLite snapshot via online backup API."""
    stage_db.parent.mkdir(parents=True, exist_ok=True)
    if stage_db.exists():
        stage_db.unlink()
    src_con = sqlite3.connect(str(src_db), timeout=30.0)
    dst_con = sqlite3.connect(str(stage_db))
    try:
        src_con.backup(dst_con, pages=256)
        dst_con.commit()
    finally:
        dst_con.close()
        src_con.close()


def _quick_db_summary(db_path: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not db_path.is_file():
        return out
    con = sqlite3.connect(str(db_path), timeout=10.0)
    try:
        for key, sql in (
            ("problems_total", "SELECT COUNT(*) FROM problems"),
            ("problems_verified", "SELECT COUNT(*) FROM problems WHERE verdict='VERIFIED'"),
            ("training_traces", "SELECT COUNT(*) FROM training_traces"),
            ("latest_checkpoint_id", "SELECT COALESCE(MAX(id), 0) FROM checkpoints"),
        ):
            try:
                out[key] = int(con.execute(sql).fetchone()[0] or 0)
            except Exception:
                pass
    finally:
        con.close()
    return out


def sync_mathwhiz_to_share(
    *,
    local_root: Optional[str | Path] = None,
    share_dir: Optional[str | Path] = None,
    db_path: Optional[str | Path] = None,
    checkpoints_dir: Optional[str | Path] = None,
    keep_recent_checkpoints: int = 12,
    sync_code: bool = True,
    sync_db: bool = True,
) -> Dict[str, Any]:
    """Mirror local MathWhiz state (DB snapshot, checkpoints, code, finetune bundles) to the /dt share."""
    t0 = time.perf_counter()
    if local_root is None:
        # src/math_whiz/network_sync.py -> repo root is 2 parents up
        local_root = Path(__file__).resolve().parents[2]
    local_root = Path(local_root)
    local_db = Path(db_path) if db_path else (local_root / "data" / "math_whiz.db")
    local_ckpts = Path(checkpoints_dir) if checkpoints_dir else (local_root / "checkpoints")

    target = resolve_share_dir(share_dir)
    if target is None:
        return {"ok": False, "skipped": True, "reason": "share_unreachable"}

    try:
        if local_root.resolve() == target.resolve():
            return {"ok": False, "skipped": True, "reason": "source_equals_target"}
    except OSError:
        pass

    # Robust same-directory probe across Windows junctions, mapped drives (Z:), and SMB UNC paths
    try:
        probe_name = f".mathwhiz_same_dir_probe_{os.getpid()}_{time.time_ns()}"
        probe_local = local_root / probe_name
        probe_local.write_text("1", encoding="utf-8")
        try:
            if (target / probe_name).exists():
                return {"ok": False, "skipped": True, "reason": "source_equals_target"}
        finally:
            probe_local.unlink(missing_ok=True)
    except OSError:
        pass

    target.mkdir(parents=True, exist_ok=True)
    copied_files: List[str] = []
    warnings: List[str] = []

    # 1. Sync Python source code (src/math_whiz/*.py), never overwriting newer files with older ones
    if sync_code:
        src_pkg = local_root / "src" / "math_whiz"
        dst_pkg = target / "src" / "math_whiz"
        if src_pkg.is_dir():
            for pyf in sorted(src_pkg.glob("*.py")):
                try:
                    dst_py = dst_pkg / pyf.name
                    if dst_py.is_file() and dst_py.stat().st_mtime > pyf.stat().st_mtime + 2.0:
                        continue
                    if _copy_if_changed(pyf, dst_py):
                        copied_files.append(f"src/math_whiz/{pyf.name}")
                except OSError as exc:
                    warnings.append(f"code:{pyf.name}:{exc}")

    # 2. Sync active_brain.pt + newest N brain_*.pt checkpoints
    if local_ckpts.is_dir():
        dst_ckpts = target / "checkpoints"
        dst_ckpts.mkdir(parents=True, exist_ok=True)
        active = local_ckpts / "active_brain.pt"
        if active.is_file():
            try:
                if _copy_if_changed(active, dst_ckpts / "active_brain.pt"):
                    copied_files.append("checkpoints/active_brain.pt")
            except OSError as exc:
                warnings.append(f"active_brain:{exc}")
        brains = sorted(
            [p for p in local_ckpts.glob("brain_*.pt") if p.is_file()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[: max(1, int(keep_recent_checkpoints))]
        for bf in brains:
            try:
                if _copy_if_changed(bf, dst_ckpts / bf.name):
                    copied_files.append(f"checkpoints/{bf.name}")
            except OSError as exc:
                warnings.append(f"ckpt:{bf.name}:{exc}")

    # 3. Sync finetune JSONL bundles (small text files)
    ft_dir = local_root / "data" / "finetune"
    if ft_dir.is_dir():
        dst_ft = target / "data" / "finetune"
        for f in ft_dir.rglob("*"):
            if f.is_file() and f.suffix.lower() in (".jsonl", ".json", ".txt"):
                rel = f.relative_to(ft_dir)
                try:
                    if _copy_if_changed(f, dst_ft / rel):
                        copied_files.append(f"data/finetune/{rel.as_posix()}")
                except OSError as exc:
                    warnings.append(f"finetune:{rel.as_posix()}:{exc}")

    # 4. Sync consistent SQLite DB snapshot via local SSD backup -> single streaming copy -> atomic swap
    db_synced_as = ""
    db_summary: Dict[str, Any] = {}
    if sync_db and local_db.is_file():
        stage_db = local_db.parent / ".sync_stage" / "math_whiz.db"
        try:
            _backup_sqlite_locally(local_db, stage_db)
            db_summary = _quick_db_summary(stage_db)
            dst_data = target / "data"
            dst_data.mkdir(parents=True, exist_ok=True)
            dst_db = dst_data / "math_whiz.db"
            # Guard against accidentally overwriting an established DB with an empty/test snapshot
            if dst_db.is_file():
                existing_sum = _quick_db_summary(dst_db)
                if int(existing_sum.get("training_traces") or 0) >= 500 and int(db_summary.get("training_traces") or 0) < 100:
                    raise RuntimeError(
                        f"refusing_destructive_downgrade({db_summary.get('training_traces', 0)} < {existing_sum.get('training_traces', 0)})"
                    )
            dst_tmp = dst_data / "math_whiz.db.incoming"
            shutil.copy2(stage_db, dst_tmp)
            try:
                os.replace(dst_tmp, dst_db)
                db_synced_as = str(dst_db)
                copied_files.append("data/math_whiz.db")
            except OSError as lock_exc:
                # Remote PC has math_whiz.db locked open -> publish clean latest snapshot side-by-side
                fallback = dst_data / "math_whiz_latest.db"
                try:
                    os.replace(dst_tmp, fallback)
                    db_synced_as = str(fallback)
                    copied_files.append("data/math_whiz_latest.db")
                    warnings.append(f"remote_db_locked_wrote_latest:{lock_exc}")
                except OSError as exc2:
                    dst_tmp.unlink(missing_ok=True)
                    warnings.append(f"db_swap_failed:{exc2}")
        except Exception as exc:
            warnings.append(f"db_backup_failed:{exc}")
        finally:
            try:
                stage_db.unlink(missing_ok=True)
            except OSError:
                pass

    elapsed_s = round(time.perf_counter() - t0, 2)
    status_payload = {
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "source_host": socket.gethostname(),
        "source_root": str(local_root),
        "target_share": str(target),
        "elapsed_s": elapsed_s,
        "db_synced_as": db_synced_as,
        "db_summary": db_summary,
        "copied_count": len(copied_files),
        "copied_files": copied_files[:40],
        "warnings": warnings,
    }
    try:
        (target / "data").mkdir(parents=True, exist_ok=True)
        (target / "data" / "network_sync_status.json").write_text(
            json.dumps(status_payload, indent=2), encoding="utf-8"
        )
    except OSError as exc:
        warnings.append(f"status_write:{exc}")

    return {"ok": True, **status_payload}


def ingest_latest_snapshot_if_newer(
    store: Any,
    checkpoints_dir: str | Path,
    *,
    snapshot_path: Optional[str | Path] = None,
    log_fn=None,
) -> Dict[str, Any]:
    """Incrementally merge any newer `math_whiz_latest.db` dropped via SMB share into `store`."""
    snap = Path(snapshot_path) if snapshot_path else (store.db_path.parent / "math_whiz_latest.db")
    if not snap.is_file():
        return {"ok": True, "skipped": True, "reason": "no_snapshot"}
    try:
        if snap.resolve() == store.db_path.resolve():
            return {"ok": True, "skipped": True, "reason": "same_file"}
        st = snap.stat()
    except OSError as exc:
        return {"ok": False, "skipped": True, "reason": str(exc)}

    if st.st_size < 4096:
        return {"ok": True, "skipped": True, "reason": "snapshot_too_small"}

    sig = f"{int(st.st_mtime)}:{st.st_size}"
    prev_state = store.get_app_setting("latest_snapshot_ingested", {})
    if not isinstance(prev_state, dict):
        prev_state = {}
    if prev_state.get("sig") == sig:
        return {"ok": True, "skipped": True, "reason": "already_ingested"}

    from math_whiz.memory import ExperienceStore
    from math_whiz.peer_sync import checkpoint_rank, get_node_identity, validate_and_install_peer_brain

    ident = get_node_identity(store)
    local_id = str(ident["node_id"])
    cursors = prev_state.get("cursors")
    if not isinstance(cursors, dict):
        cursors = {}

    src_store = ExperienceStore(snap)
    if not cursors:
        wm = store.detect_clone_watermarks(src_store.build_peer_manifest())
        cursors = {tbl: dict(wm.get(tbl) or {"ts": 0.0, "id": 0}) for tbl in store._PEER_TABLES}

    merged_total = 0
    per_table: Dict[str, Dict[str, int]] = {}
    for tbl in store._PEER_TABLES:
        cur = dict(cursors.get(tbl) or {"ts": 0.0, "id": 0})
        since_ts = float(cur.get("ts") or 0.0)
        since_id = int(cur.get("id") or 0)
        tail_only = (
            tbl == "training_traces"
            and since_ts == 0.0
            and since_id == 0
            and int(src_store.build_peer_manifest()["counts"].get("training_traces") or 0) > 2000
        )
        ins = upg = skp = 0
        pages = 0
        while pages < 40:
            pages += 1
            batch = src_store.export_peer_batch(
                tbl,
                since_ts=since_ts,
                since_id=since_id,
                limit=min(500, 2000 if tail_only else 200),
                for_node_id=local_id,
                tail_only=tail_only,
            )
            items = list(batch.get("items") or [])
            if items:
                mres = store.merge_peer_batch(tbl, items, peer_node_id="smb_latest_snapshot")
                ins += int(mres["inserted"])
                upg += int(mres["upgraded"])
                skp += int(mres["skipped"])
                since_ts = float(batch.get("next_ts") or since_ts)
                since_id = int(batch.get("next_id") or since_id)
            tail_only = False
            if not bool(batch.get("has_more")):
                break
        cursors[tbl] = {"ts": since_ts, "id": since_id}
        per_table[tbl] = {"inserted": ins, "upgraded": upg, "skipped": skp}
        merged_total += ins + upg

    brain_action = "equal"
    snap_ckpt = src_store.get_active_checkpoint()
    local_ckpt = store.get_active_checkpoint()
    if checkpoint_rank(snap_ckpt) > checkpoint_rank(local_ckpt):
        ckpt_dir = Path(checkpoints_dir)
        cands: List[Path] = []
        if snap_ckpt and snap_ckpt.get("created_at"):
            cands.append(ckpt_dir / f"brain_{int(float(snap_ckpt['created_at']))}.pt")
        cands.append(ckpt_dir / "active_brain.pt")
        for cand in cands:
            if cand.is_file():
                try:
                    raw_bytes = cand.read_bytes()
                    install = validate_and_install_peer_brain(
                        store,
                        ckpt_dir,
                        raw_bytes,
                        snap_ckpt,
                        peer_label="smb_latest_snapshot",
                    )
                    brain_action = f"installed_better_brain (#{install['checkpoint_id']})"
                    break
                except Exception:
                    continue

    store.set_app_setting(
        "latest_snapshot_ingested",
        {"sig": sig, "ingested_at": time.time(), "cursors": cursors, "merged_new": merged_total, "brain_action": brain_action},
    )
    if log_fn and (merged_total > 0 or brain_action != "equal"):
        log_fn(f"Merged SMB snapshot ({snap.name}): +{merged_total} record(s), brain={brain_action}")
    return {"ok": True, "skipped": False, "merged_new": merged_total, "per_table": per_table, "brain_action": brain_action}


def trigger_network_sync_async(
    *,
    local_root: Optional[str | Path] = None,
    db_path: Optional[str | Path] = None,
    checkpoints_dir: Optional[str | Path] = None,
    min_interval_sec: float = 0.0,
    log_fn=None,
) -> bool:
    """Spawn a non-blocking background thread to mirror MathWhiz to /dt share if not already running."""
    global _LAST_SYNC_AT
    if "PYTEST_CURRENT_TEST" in os.environ:
        return False
    if os.getenv("MATH_WHIZ_SHARE_SYNC", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    now = time.time()
    if min_interval_sec > 0 and (now - _LAST_SYNC_AT) < min_interval_sec:
        return False
    if not _SYNC_LOCK.acquire(blocking=False):
        return False

    def _worker() -> None:
        global _LAST_SYNC_AT
        try:
            res = sync_mathwhiz_to_share(
                local_root=local_root,
                db_path=db_path,
                checkpoints_dir=checkpoints_dir,
            )
            _LAST_SYNC_AT = time.time()
            if log_fn and res.get("ok"):
                log_fn(
                    f"Synced MathWhiz to {res.get('target_share')} "
                    f"({res.get('copied_count', 0)} files in {res.get('elapsed_s', 0)}s)"
                )
        except Exception as exc:
            if log_fn:
                log_fn(f"Network share sync skipped/error: {exc}")
        finally:
            _SYNC_LOCK.release()

    t = threading.Thread(target=_worker, name="mathwhiz-dt-sync", daemon=True)
    t.start()
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Mirror local MathWhiz state to shared /dt network folder.")
    parser.add_argument("--local-root", default=None)
    parser.add_argument("--share-dir", default=None)
    parser.add_argument("--no-code", action="store_true")
    parser.add_argument("--no-db", action="store_true")
    args = parser.parse_args()
    res = sync_mathwhiz_to_share(
        local_root=args.local_root,
        share_dir=args.share_dir,
        sync_code=not args.no_code,
        sync_db=not args.no_db,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
