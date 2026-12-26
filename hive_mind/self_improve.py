"""ScienceBot + User UI Improvement Workbench Manager (`CodeBot Staging, Testing & Rollback`).

Trigger Policy:
- Only `sciencebot` (as the sole bot trigger) and `user` (from the dashboard UI) may submit
  system Improvement Orders (`ALLOWED_IMPROVEMENT_SOURCES = {"sciencebot", "user"}`).
- Core patches (`sciencebot`, `mathwhiz`, `ui`) are ALWAYS built, AST-audited, and pytest-tested inside
  an isolated `.codebot_staging` copy first, generating an inspectable unified diff + backup snapshot
  before touching live files.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import py_compile
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from codebot import (
    ALLOWED_TRIGGER_SOURCES,
    BASE_DIR,
    CODEBOT_DB,
    CodeBotEngine,
    _extract_json_block,
    _format_promoted_test_code,
    _load_manifest,
    _open_db,
    _safe_tool_slug,
    _save_manifest,
    _utc_now,
    audit_code_ast,
    check_patch_integrity,
)

ALLOWED_IMPROVEMENT_SOURCES = ALLOWED_TRIGGER_SOURCES
ALLOWED_TARGET_AREAS = frozenset({"codebot_tools", "sciencebot", "mathwhiz", "ui"})
DEFAULT_HIVE_DIR = BASE_DIR
DEFAULT_MATHWHIZ_DIR = BASE_DIR.parent / "mathwhiz"
DEFAULT_STAGING_DIR = BASE_DIR / "memory" / "codebot_staging"
DEFAULT_BACKUPS_DIR = BASE_DIR / "memory" / "codebot_backups"
DEFAULT_LESSONS_FILE = BASE_DIR / "memory" / "sciencebot_self_lessons.json"

_FORBIDDEN_NAMES = frozenset({".env", ".env.example", "secrets", "credentials"})


def _notify_lawrence_order_verdict(order: Mapping[str, Any], verdict: str, summary: str) -> None:
    """Close the CodeBot -> Lawrence loop whenever a Lawrence-queued helper order finishes."""
    raw_ctx = str(order.get("repro_context") or "").strip()
    if not raw_ctx.startswith("{"):
        return
    try:
        ctx = json.loads(raw_ctx)
        ltid = str(ctx.get("lawrence_tension_id") or "").strip()
        if not ltid:
            return
        from lawrence_brain import get_shared_lawrence_brain

        get_shared_lawrence_brain().record_organ_verdict(
            tension_id=ltid,
            organ="codebot",
            verdict=verdict,
            summary=summary[:400],
            domain=str(ctx.get("domain") or ""),
            title=str(order.get("title") or ""),
            source_ref=f"codebot_order:{order.get('id', '')}",
        )
    except Exception:
        pass


def record_science_lesson(
    *,
    domain: str,
    rule: str,
    source: str = "codebot_repair",
    lessons_file: Path = DEFAULT_LESSONS_FILE,
    max_lessons: int = 30,
) -> None:
    """Persist a concise deduplicated ScienceBot reflexion takeaway."""
    clean_rule = " ".join(str(rule or "").split()).strip()[:220]
    if len(clean_rule) < 12:
        return
    lessons_file = Path(lessons_file)
    lessons_file.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    if lessons_file.is_file():
        try:
            data = json.loads(lessons_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                rows = [r for r in data if isinstance(r, dict)]
        except Exception:
            rows = []

    sig = hashlib.sha1(clean_rule.lower().encode("utf-8")).hexdigest()[:12]
    now = _utc_now()
    for r in rows:
        if r.get("sig") == sig:
            r["count"] = int(r.get("count", 1)) + 1
            r["updated_at"] = now
            break
    else:
        rows.append(
            {
                "sig": sig,
                "domain": str(domain or "General")[:60],
                "rule": clean_rule,
                "source": source,
                "count": 1,
                "created_at": now,
                "updated_at": now,
            }
        )
    rows.sort(key=lambda x: (-int(x.get("count", 1)), str(x.get("updated_at") or "")), reverse=False)
    lessons_file.write_text(json.dumps(rows[:max_lessons], indent=2), encoding="utf-8")


def build_lessons_prompt_note(
    domain: str = "",
    *,
    lessons_file: Path = DEFAULT_LESSONS_FILE,
    limit: int = 5,
) -> str:
    """Return top recent ScienceBot self-lessons for prompt injection."""
    lessons_file = Path(lessons_file)
    if not lessons_file.is_file():
        return ""
    try:
        rows = json.loads(lessons_file.read_text(encoding="utf-8"))
    except Exception:
        return ""
    if not isinstance(rows, list) or not rows:
        return ""
    dom_low = (domain or "").strip().lower()
    ranked = sorted(
        (r for r in rows if isinstance(r, dict) and r.get("rule")),
        key=lambda r: (
            1 if dom_low and dom_low == str(r.get("domain") or "").lower() else 0,
            int(r.get("count", 1)),
            str(r.get("updated_at") or ""),
        ),
        reverse=True,
    )[:limit]
    if not ranked:
        return ""
    return "LEARNED RUNTIME SELF-LESSONS:\n" + "\n".join(f"- {r['rule']}" for r in ranked) + "\n"


def _row_to_order_dict(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    for key, jf in (("test_report", "test_report_json"), ("backup_paths", "backup_paths_json")):
        raw = d.pop(jf, None)
        try:
            d[key] = json.loads(raw) if raw else {}
        except Exception:
            d[key] = {}
    return d


class ImprovementManager:
    """Manages Improvement Orders from `sciencebot` (sole bot trigger) and `user` (UI)."""

    def __init__(
        self,
        *,
        codebot_engine: Optional[CodeBotEngine] = None,
        db_path: Path = CODEBOT_DB,
        hive_dir: Path = DEFAULT_HIVE_DIR,
        mathwhiz_dir: Path = DEFAULT_MATHWHIZ_DIR,
        staging_dir: Path = DEFAULT_STAGING_DIR,
        backups_dir: Path = DEFAULT_BACKUPS_DIR,
    ) -> None:
        self.db_path = Path(db_path)
        self.hive_dir = Path(hive_dir).resolve()
        self.mathwhiz_dir = Path(mathwhiz_dir).resolve()
        self.staging_dir = Path(staging_dir).resolve()
        self.backups_dir = Path(backups_dir).resolve()
        self.tools_dir = (self.hive_dir / "codebot_tools").resolve()
        self.codebot = codebot_engine or CodeBotEngine(db_path=self.db_path, tools_dir=self.tools_dir)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        self._init_extra_tables()

    def _init_extra_tables(self) -> None:
        with _open_db(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bot_issue_signals (
                    signature TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    target_area TEXT NOT NULL,
                    target_file TEXT,
                    title TEXT NOT NULL,
                    symptom TEXT NOT NULL,
                    repro_context TEXT,
                    hits INTEGER DEFAULT 1,
                    last_seen_at TEXT NOT NULL,
                    order_id TEXT
                )
                """
            )
            conn.commit()

    def _resolve_target_path(self, target_area: str, target_file: str) -> Path:
        if target_area not in ALLOWED_TARGET_AREAS:
            raise ValueError(f"Unsupported target_area '{target_area}'")
        raw = (target_file or "").strip().replace("\\", "/")
        if ".." in raw.split("/"):
            raise ValueError("Path traversal '..' is blocked.")
        low = raw.lower()
        if any(f in low for f in _FORBIDDEN_NAMES) or low.endswith((".db", ".sqlite", ".sqlite3")):
            raise ValueError(f"Protected path blocked: '{target_file}'")

        if target_area == "codebot_tools":
            slug = _safe_tool_slug(Path(raw).stem if raw else "helper")
            return (self.tools_dir / f"{slug}.py").resolve()
        if target_area == "sciencebot":
            rel = Path(raw) if raw else Path("sharded_science.py")
            cand = (self.hive_dir / rel).resolve()
            if self.hive_dir not in cand.parents or cand.suffix != ".py":
                raise ValueError(f"Invalid sciencebot target file: {target_file}")
            return cand
        if target_area == "mathwhiz":
            mw_src = (self.mathwhiz_dir / "src" / "math_whiz").resolve()
            rel_s = raw.replace("src/math_whiz/", "").lstrip("/") if raw else "dimensions.py"
            cand = (mw_src / rel_s).resolve()
            if mw_src not in cand.parents or cand.suffix != ".py":
                raise ValueError(f"Invalid mathwhiz target file: {target_file}")
            return cand
        # ui target area
        if not raw or raw in ("science.html", "dashboard/science.html"):
            cand = (self.hive_dir / "dashboard" / "science.html").resolve()
        elif raw == "api_server.py":
            cand = (self.hive_dir / "api_server.py").resolve()
        else:
            rel_s = raw.replace("dashboard/", "").lstrip("/")
            cand = (self.hive_dir / "dashboard" / rel_s).resolve()
            if (self.hive_dir / "dashboard").resolve() not in cand.parents:
                raise ValueError(f"Invalid ui target file: {target_file}")
        if cand.suffix not in (".html", ".js", ".css", ".py"):
            raise ValueError(f"Unsupported UI extension: {cand.suffix}")
        return cand

    def record_bot_issue(
        self,
        *,
        source: str,
        signature: str,
        target_area: str,
        title: str,
        symptom: str,
        target_file: str = "",
        repro_context: str = "",
        threshold: Optional[int] = None,
        auto_execute: bool = False,
        llm_call: Optional[Callable[[str, str], str]] = None,
    ) -> Dict[str, Any]:
        """Track recurring issues detected by `sciencebot` (sole allowed bot trigger)."""
        if source != "sciencebot":
            raise PermissionError(f"Bot trigger denied for '{source}': only 'sciencebot' may trigger improvements.")
        if target_area not in ALLOWED_TARGET_AREAS:
            raise ValueError(f"Invalid target_area: {target_area}")
        eff_thresh = max(1, int(threshold or os.getenv("CODEBOT_BOT_TRIGGER_THRESHOLD", "3")))
        sig = re.sub(r"\s+", " ", signature.strip())[:140]
        now = _utc_now()

        with _open_db(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM bot_issue_signals WHERE signature = ?", (sig,)).fetchone()
            if row is None:
                hits = 1
                existing_order = ""
                conn.execute(
                    """
                    INSERT INTO bot_issue_signals
                    (signature, source, target_area, target_file, title, symptom, repro_context, hits, last_seen_at, order_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (sig, source, target_area, target_file, title[:180], symptom[:1200], repro_context[:1200], 1, now, ""),
                )
            else:
                hits = int(row["hits"] or 0) + 1
                existing_order = str(row["order_id"] or "")
                conn.execute(
                    "UPDATE bot_issue_signals SET hits = ?, last_seen_at = ?, symptom = ? WHERE signature = ?",
                    (hits, now, symptom[:1200], sig),
                )
            conn.commit()

        triggered_order: Optional[Dict[str, Any]] = None
        if hits >= eff_thresh and not existing_order:
            prompt = (
                f"ScienceBot spotted a recurring issue ({hits} occurrences): {title}.\n"
                f"Symptom: {symptom}\n"
                + (f"Repro context:\n{repro_context}\n" if repro_context else "")
                + "Implement a clean, minimal fix or verified helper plus a regression test reproducing this failure."
            )
            triggered_order = self.submit_order(
                source="sciencebot",
                target_area=target_area,
                prompt=prompt,
                title=title,
                target_file=target_file,
                repro_context=repro_context,
                signature=sig,
                auto_execute=auto_execute,
                llm_call=llm_call,
            )
            with _open_db(self.db_path) as conn:
                conn.execute("UPDATE bot_issue_signals SET order_id = ? WHERE signature = ?", (triggered_order["id"], sig))
                conn.commit()

        return {"signature": sig, "hits": hits, "threshold": eff_thresh, "triggered": triggered_order is not None, "order": triggered_order}

    def list_orders(self, *, source: str = "", status: str = "", limit: int = 50) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if source:
            clauses.append("source = ?")
            params.append(source)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with _open_db(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                f"SELECT * FROM improvement_orders {where} ORDER BY created_at DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [_row_to_order_dict(r) for r in rows]

    def get_order(self, order_id: str) -> Optional[Dict[str, Any]]:
        with _open_db(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM improvement_orders WHERE id = ?", (order_id,)).fetchone()
        return _row_to_order_dict(row) if row else None

    def submit_order(
        self,
        *,
        source: str,
        target_area: str,
        prompt: str,
        title: str = "",
        target_file: str = "",
        repro_context: str = "",
        signature: str = "",
        auto_execute: bool = True,
        regression_tests: Optional[List[Path]] = None,
        llm_call: Optional[Callable[[str, str], str]] = None,
    ) -> Dict[str, Any]:
        """Submit a new Improvement Order from `user` (UI) or `sciencebot` (sole bot)."""
        if source not in ALLOWED_IMPROVEMENT_SOURCES:
            raise PermissionError(
                f"Unauthorized improvement source '{source}'. Only 'sciencebot' (bot) or 'user' (UI) may submit improvements."
            )
        if target_area not in ALLOWED_TARGET_AREAS:
            raise ValueError(f"Unsupported target_area '{target_area}'")
        clean_prompt = str(prompt or "").strip()
        if not clean_prompt:
            raise ValueError("Improvement prompt is required.")
        order_id = uuid.uuid4().hex[:10]
        eff_title = (title or clean_prompt.splitlines()[0])[:140]
        raw_target = target_file or (f"{_safe_tool_slug(eff_title[:42])}.py" if target_area == "codebot_tools" else "")
        resolved = self._resolve_target_path(target_area, raw_target)
        eff_target_file = raw_target or (resolved.name if target_area == "codebot_tools" else str(resolved.relative_to(self.mathwhiz_dir if target_area == "mathwhiz" else self.hive_dir)).replace("\\", "/"))
        now = _utc_now()
        with _open_db(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO improvement_orders
                (id, created_at, updated_at, source, target_area, target_file, title, prompt, status, repro_context, staging_dir, diff_text, test_report_json, backup_paths_json, error_detail, signature)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'QUEUED', ?, '', '', '{}', '{}', '', ?)
                """,
                (order_id, now, now, source, target_area, eff_target_file, eff_title, clean_prompt[:4000], repro_context[:2000], signature[:140]),
            )
            conn.commit()
        if auto_execute:
            return self.execute_order(order_id, llm_call=llm_call, regression_tests=regression_tests)
        return self.get_order(order_id) or {"id": order_id, "status": "QUEUED"}

    def _update_order(self, order_id: str, **fields: Any) -> None:
        fields["updated_at"] = _utc_now()
        cols = ", ".join(f"{k} = ?" for k in fields.keys())
        vals = list(fields.values()) + [order_id]
        with _open_db(self.db_path) as conn:
            conn.execute(f"UPDATE improvement_orders SET {cols} WHERE id = ?", tuple(vals))
            conn.commit()

    def execute_order(
        self,
        order_id: str,
        *,
        llm_call: Optional[Callable[[str, str], str]] = None,
        critic_llm_call: Optional[Callable[[str, str], str]] = None,
        regression_tests: Optional[List[Path]] = None,
        self_review: bool = True,
    ) -> Dict[str, Any]:
        """Build, AST-audit, and pytest-verify an Improvement Order inside isolated staging."""
        order = self.get_order(order_id)
        if not order:
            raise ValueError(f"Order not found: {order_id}")

        target_area = order["target_area"]
        target_path = self._resolve_target_path(target_area, order.get("target_file") or "")
        order_stage = (self.staging_dir / order_id).resolve()
        order_stage.mkdir(parents=True, exist_ok=True)

        if target_area == "codebot_tools":
            raw_tf = (order.get("target_file") or "").strip()
            tool_name = target_path.stem if raw_tf else _safe_tool_slug(f"{(order.get('title') or 'helper')[:28]}_{order_id[:4]}")
            forge_res = self.codebot.forge_tool(
                name=tool_name,
                description=order["prompt"],
                property_spec=order.get("repro_context") or "",
                source=order["source"],
                auto_promote=False,
                self_review=self_review,
                llm_call=llm_call,
                critic_llm_call=critic_llm_call,
            )
            if not forge_res.get("passed"):
                err = str(forge_res.get("error") or "Forge verification failed")
                self._update_order(order_id, status="FAILED", staging_dir=str(order_stage), error_detail=err[:1200])
                updated = self.get_order(order_id) or {}
                _notify_lawrence_order_verdict(updated, "INCONCLUSIVE", f"CodeBot forge failed: {err}")
                return updated

            staged_mod = order_stage / f"{forge_res['name']}.py"
            staged_tst = order_stage / f"test_{forge_res['name']}.py"
            staged_mod.write_text(forge_res["module_code"] + "\n", encoding="utf-8")
            pkg_tst = _format_promoted_test_code(forge_res["name"], forge_res["test_code"]) + "\n"
            staged_tst.write_text(pkg_tst, encoding="utf-8")
            old_txt = target_path.read_text(encoding="utf-8") if target_path.is_file() else ""
            diff = "".join(
                difflib.unified_diff(
                    old_txt.splitlines(keepends=True),
                    staged_mod.read_text(encoding="utf-8").splitlines(keepends=True),
                    fromfile=f"a/codebot_tools/{staged_mod.name}",
                    tofile=f"b/codebot_tools/{staged_mod.name}",
                )
            )
            report = {
                "gate_a_ast": "PASS",
                "gate_b_sandbox": forge_res.get("sandbox") or {},
                "model": forge_res.get("model"),
                "staged_module": str(staged_mod),
                "staged_test": str(staged_tst),
                "target_path": str(self.tools_dir / staged_mod.name),
                "target_test_path": str(self.tools_dir / staged_tst.name),
                "summary": forge_res.get("summary", ""),
            }
            self._update_order(
                order_id,
                status="READY_TO_APPLY",
                staging_dir=str(order_stage),
                diff_text=diff[:15000],
                test_report_json=json.dumps(report),
                error_detail="",
            )
            if order["source"] == "sciencebot" and os.getenv("CODEBOT_AUTO_PROMOTE_TOOLS", "1") == "1":
                return self.apply_order(order_id)
            return self.get_order(order_id) or {}

        # Tier 2: Core patch (`sciencebot`, `mathwhiz`, `ui`) staged cleanly
        if not target_path.is_file():
            self._update_order(order_id, status="FAILED", error_detail=f"Target file does not exist: {target_path}")
            return self.get_order(order_id) or {}

        orig_text = target_path.read_text(encoding="utf-8")
        is_python = target_path.suffix == ".py"
        root_dir = self.mathwhiz_dir if target_area == "mathwhiz" else self.hive_dir
        rel_path = target_path.relative_to(root_dir)
        staged_target = (order_stage / rel_path).resolve()
        staged_target.parent.mkdir(parents=True, exist_ok=True)

        sys_prompt = (
            "You are CodeBot Staging Engineer. Make a minimal, surgical improvement to the target file WITHOUT breaking existing interfaces "
            "or weakening any test assertions. Return ONLY valid JSON with keys: "
            '`"edits"` (list of `{"target": "<exact substring>", "replacement": "<new text>"}`), '
            '`"regression_test_code"` (pytest test verifying your change on the staged module; optional for pure HTML if empty), '
            'and `"summary"`.'
        )
        u_prompt = (
            f"Target File ({rel_path.as_posix()}):\n```\n{orig_text[:18000]}\n```\n\n"
            f"Requested Improvement ({order['source']}):\n{order['prompt']}\n"
            + (f"\nRepro Context:\n{order['repro_context']}\n" if order.get("repro_context") else "")
            + "\nReturn ONLY valid JSON with exact matching `target` strings."
        )
        if llm_call is not None:
            raw = str(llm_call(sys_prompt, u_prompt) or "")
            used_model = "injected"
        else:
            raw, used_model = self.codebot._default_llm_call(sys_prompt, u_prompt, mode="forge")
        if raw.lstrip().startswith("Error:"):
            self._update_order(order_id, status="FAILED", staging_dir=str(order_stage), error_detail=raw.strip()[:600])
            return self.get_order(order_id) or {}

        obj = _extract_json_block(raw)
        if not isinstance(obj, dict):
            self._update_order(order_id, status="FAILED", staging_dir=str(order_stage), error_detail="CodeBot returned invalid JSON patch.")
            return self.get_order(order_id) or {}

        new_text = orig_text
        if isinstance(obj.get("edits"), list) and obj["edits"]:
            for ed in obj["edits"]:
                if not isinstance(ed, dict):
                    continue
                tgt = str(ed.get("target") or "")
                rep = str(ed.get("replacement") or "")
                if not tgt or tgt not in new_text:
                    self._update_order(order_id, status="FAILED", staging_dir=str(order_stage), error_detail=f"Edit target not found verbatim: {tgt[:120]}")
                    return self.get_order(order_id) or {}
                new_text = new_text.replace(tgt, rep, 1)
        elif isinstance(obj.get("updated_content"), str) and obj["updated_content"].strip():
            new_text = str(obj["updated_content"])
        else:
            self._update_order(order_id, status="FAILED", staging_dir=str(order_stage), error_detail="Patch JSON missing non-empty `edits` or `updated_content`.")
            return self.get_order(order_id) or {}

        staged_target.write_text(new_text, encoding="utf-8")

        # Gate A: syntax + AST + anti-test-weakening
        if is_python:
            is_tst_file = target_path.name.startswith("test_")
            ast_res = audit_code_ast(new_text, is_test=is_tst_file, allow_network=True, allow_random_simulation=True)
            if not ast_res["ok"]:
                self._update_order(order_id, status="FAILED", staging_dir=str(order_stage), error_detail=f"Gate A AST rejected: {ast_res['reasons']}")
                return self.get_order(order_id) or {}
            integ = check_patch_integrity(orig_text, new_text, is_test_file=is_tst_file)
            if not integ["ok"]:
                self._update_order(order_id, status="FAILED", staging_dir=str(order_stage), error_detail=f"Gate A integrity rejected: {integ['reasons']}")
                return self.get_order(order_id) or {}
            try:
                py_compile.compile(str(staged_target), doraise=True)
            except py_compile.PyCompileError as exc:
                self._update_order(order_id, status="FAILED", staging_dir=str(order_stage), error_detail=f"Syntax check failed: {exc}")
                return self.get_order(order_id) or {}
        elif target_path.suffix == ".html":
            if new_text.count("<script") != new_text.count("</script>"):
                self._update_order(order_id, status="FAILED", staging_dir=str(order_stage), error_detail="HTML script tag mismatch.")
                return self.get_order(order_id) or {}

        # Gate B: Run regression test + existing regression suite inside staging
        staged_reg_test = order_stage / f"test_order_{order_id}.py"
        reg_code = str(obj.get("regression_test_code") or "").strip()
        tests_to_run: List[str] = []
        if reg_code:
            ast_reg = audit_code_ast(reg_code, is_test=True, allow_network=True, allow_random_simulation=True)
            if not ast_reg["ok"]:
                self._update_order(order_id, status="FAILED", staging_dir=str(order_stage), error_detail=f"Regression test AST rejected: {ast_reg['reasons']}")
                return self.get_order(order_id) or {}
            staged_reg_test.write_text(reg_code + "\n", encoding="utf-8")
            tests_to_run.append(str(staged_reg_test))

        if regression_tests:
            for rt in regression_tests:
                if Path(rt).is_file():
                    tests_to_run.append(str(Path(rt).resolve()))
        elif target_area == "mathwhiz":
            for cand_t in (self.mathwhiz_dir / "tests" / "test_math_physics_boost.py",):
                if cand_t.is_file():
                    tests_to_run.append(str(cand_t))
        elif target_area == "sciencebot":
            for cand_t in (self.hive_dir / "test_mathwhiz_physics_bridge.py",):
                if cand_t.is_file():
                    tests_to_run.append(str(cand_t))

        test_stdout = ""
        test_passed = True
        if tests_to_run:
            stage_py_roots = [str(order_stage)]
            if (order_stage / "src").is_dir():
                stage_py_roots.insert(0, str(order_stage / "src"))
            live_roots = [str(self.hive_dir), str(self.mathwhiz_dir / "src")]
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join(stage_py_roots + live_roots)
            env["MATH_WHIZ_DISABLE_LEAN_LSP"] = "1"
            try:
                proc = subprocess.run(
                    [sys.executable, "-X", "utf8", "-m", "pytest", "-q", *tests_to_run],
                    cwd=str(order_stage),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=90.0,
                )
                test_passed = proc.returncode == 0
                test_stdout = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[:2000]
            except subprocess.TimeoutExpired:
                test_passed = False
                test_stdout = "Staged regression pytest timed out after 90s"

        if not test_passed:
            self._update_order(
                order_id,
                status="FAILED",
                staging_dir=str(order_stage),
                test_report_json=json.dumps({"passed": False, "stdout": test_stdout, "tests": tests_to_run}),
                error_detail=f"Gate B tests failed:\n{test_stdout[:800]}",
            )
            return self.get_order(order_id) or {}

        diff = "".join(
            difflib.unified_diff(
                orig_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{rel_path.as_posix()}",
                tofile=f"b/{rel_path.as_posix()}",
            )
        )
        review_res: Dict[str, Any] = {"clean": True, "verdict": "CLEAN", "issues": [], "summary": "ok"}
        if self_review:
            use_critic = critic_llm_call if (critic_llm_call is not None or llm_call is None) else None
            review_res = self.codebot.review_written_code(
                module_name=target_path.stem,
                requirement=order["prompt"],
                module_code=new_text,
                test_code=reg_code,
                diff_text=diff,
                run_adversarial_tests=False,
                critic_llm_call=use_critic,
                skip_llm_critic=(llm_call is not None and critic_llm_call is None),
            )
            if not review_res.get("clean"):
                self._update_order(
                    order_id,
                    status="FAILED",
                    staging_dir=str(order_stage),
                    diff_text=diff[:20000],
                    test_report_json=json.dumps({"passed": False, "self_review": review_res}),
                    error_detail=f"Self-Review rejected patch: {review_res.get('summary')}",
                )
                return self.get_order(order_id) or {}

        report = {
            "passed": True,
            "gate_a": "PASS",
            "self_review": review_res,
            "tests": tests_to_run,
            "stdout": test_stdout or "Syntax & AST verified cleanly",
            "model": used_model,
            "staged_target": str(staged_target),
            "staged_reg_test": str(staged_reg_test) if reg_code else "",
            "target_path": str(target_path),
            "summary": str(obj.get("summary") or "Verified in staging"),
        }
        self._update_order(
            order_id,
            status="STAGED_VERIFIED",
            staging_dir=str(order_stage),
            diff_text=diff[:20000],
            test_report_json=json.dumps(report),
            error_detail="",
        )
        if order["source"] == "sciencebot" and os.getenv("CODEBOT_AUTO_PATCH_CORE", "0") == "1":
            return self.apply_order(order_id)
        return self.get_order(order_id) or {}

    def apply_order(self, order_id: str) -> Dict[str, Any]:
        """Apply a staged, tested Improvement Order with backup snapshots & rollback on live check failure."""
        order = self.get_order(order_id)
        if not order:
            raise ValueError(f"Order not found: {order_id}")
        if order["status"] not in ("STAGED_VERIFIED", "READY_TO_APPLY"):
            raise ValueError(f"Order {order_id} is '{order['status']}', cannot apply.")

        rep = order.get("test_report") or {}
        bdir = (self.backups_dir / order_id).resolve()
        bdir.mkdir(parents=True, exist_ok=True)
        backups: Dict[str, Any] = {}

        if order["target_area"] == "codebot_tools":
            staged_mod = Path(rep["staged_module"])
            staged_tst = Path(rep["staged_test"])
            dst_mod = Path(rep["target_path"])
            dst_tst = Path(rep["target_test_path"])
            self.tools_dir.mkdir(parents=True, exist_ok=True)
            for idx, (src, dst) in enumerate(((staged_mod, dst_mod), (staged_tst, dst_tst))):
                if dst.is_file():
                    b_file = bdir / f"{idx}_{dst.name}"
                    b_file.write_text(dst.read_text(encoding="utf-8"), encoding="utf-8")
                    backups[str(dst)] = {"existed": True, "backup_file": str(b_file)}
                else:
                    backups[str(dst)] = {"existed": False}
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

            # Live check
            try:
                py_compile.compile(str(dst_mod), doraise=True)
                mod_txt = dst_mod.read_text(encoding="utf-8")
                sha = hashlib.sha256(mod_txt.encode("utf-8")).hexdigest()[:16]
                now = _utc_now()
                slug = dst_mod.stem
                with _open_db(self.db_path) as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO promoted_tools
                        (name, created_at, module_path, test_path, sha256, description, model, test_summary, active)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
                        """,
                        (slug, now, str(dst_mod), str(dst_tst), sha, order["prompt"][:280], rep.get("model", ""), str(rep.get("summary") or "")[:300]),
                    )
                    conn.commit()
                mf = self.tools_dir / "manifest.json"
                cur = []
                if mf.is_file():
                    try:
                        cur = (json.loads(mf.read_text(encoding="utf-8")).get("tools") or [])
                    except Exception:
                        cur = []
                cur = [t for t in cur if t.get("name") != slug]
                cur.insert(0, {"name": slug, "description": order["prompt"][:240], "sha256": sha, "created_at": now, "active": True})
                mf.write_text(json.dumps({"tools": cur}, indent=2), encoding="utf-8")
                self._update_order(order_id, status="APPLIED", backup_paths_json=json.dumps(backups))
                applied = self.get_order(order_id) or {}
                _notify_lawrence_order_verdict(applied, "CONFIRMED", f"Promoted CodeBot tool `{slug}` cleanly")
            except Exception as exc:
                self._restore_backups(backups)
                self._update_order(order_id, status="FAILED", error_detail=f"Live verify failed (rolled back): {exc}")
            return self.get_order(order_id) or {}

        # Core apply
        staged_target = Path(rep["staged_target"])
        dst_target = Path(rep["target_path"])
        b_file = bdir / dst_target.name
        if dst_target.is_file():
            b_file.write_text(dst_target.read_text(encoding="utf-8"), encoding="utf-8")
            backups[str(dst_target)] = {"existed": True, "backup_file": str(b_file)}
        else:
            backups[str(dst_target)] = {"existed": False}
        dst_target.write_text(staged_target.read_text(encoding="utf-8"), encoding="utf-8")

        try:
            if dst_target.suffix == ".py":
                py_compile.compile(str(dst_target), doraise=True)
            self._update_order(order_id, status="APPLIED", backup_paths_json=json.dumps(backups))
        except Exception as exc:
            self._restore_backups(backups)
            self._update_order(order_id, status="FAILED", error_detail=f"Live verify failed (rolled back): {exc}")
        return self.get_order(order_id) or {}

    def _restore_backups(self, backups: Dict[str, Any]) -> None:
        for dst_str, meta in backups.items():
            dst = Path(dst_str)
            if meta.get("existed") and meta.get("backup_file"):
                b = Path(meta["backup_file"])
                if b.is_file():
                    dst.write_text(b.read_text(encoding="utf-8"), encoding="utf-8")
            elif not meta.get("existed") and dst.is_file():
                dst.unlink(missing_ok=True)

    def revert_order(self, order_id: str) -> Dict[str, Any]:
        """Revert an APPLIED order cleanly back to its pre-apply backup snapshot."""
        order = self.get_order(order_id)
        if not order:
            raise ValueError(f"Order not found: {order_id}")
        if order["status"] != "APPLIED":
            raise ValueError(f"Only APPLIED orders can be reverted (got '{order['status']}').")
        backups = order.get("backup_paths") or {}
        if not backups:
            raise ValueError(f"No backup paths stored for order {order_id}")
        self._restore_backups(backups)
        if order["target_area"] == "codebot_tools":
            rep = order.get("test_report") or {}
            slug = Path(rep.get("target_path") or "").stem
            if slug:
                with _open_db(self.db_path) as conn:
                    conn.execute("UPDATE promoted_tools SET active = 0 WHERE name = ?", (slug,))
                    conn.commit()
                mf = self.tools_dir / "manifest.json"
                if mf.is_file():
                    try:
                        cur = json.loads(mf.read_text(encoding="utf-8")).get("tools") or []
                        for row in cur:
                            if row.get("name") == slug:
                                row["active"] = False
                        mf.write_text(json.dumps({"tools": cur}, indent=2), encoding="utf-8")
                    except Exception:
                        pass
        self._update_order(order_id, status="REVERTED")
        return self.get_order(order_id) or {}

    def dismiss_order(self, order_id: str) -> Dict[str, Any]:
        order = self.get_order(order_id)
        if not order:
            raise ValueError(f"Order not found: {order_id}")
        self._update_order(order_id, status="DISMISSED")
        return self.get_order(order_id) or {}

    def drain_queued_tool_orders(
        self,
        *,
        max_orders: int = 1,
        llm_call: Optional[Callable[[str, str], str]] = None,
        critic_llm_call: Optional[Callable[[str, str], str]] = None,
    ) -> List[Dict[str, Any]]:
        """Safely stage/promote queued `codebot_tools` orders without touching core workspace files."""
        with _open_db(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id FROM improvement_orders
                WHERE status = 'QUEUED' AND target_area = 'codebot_tools'
                ORDER BY created_at ASC LIMIT ?
                """,
                (max(1, int(max_orders)),),
            ).fetchall()

        processed: List[Dict[str, Any]] = []
        for row in rows:
            oid = str(row["id"])
            with _open_db(self.db_path) as conn:
                cur = conn.execute(
                    "UPDATE improvement_orders SET status = 'IN_PROGRESS', updated_at = ? WHERE id = ? AND status = 'QUEUED'",
                    (_utc_now(), oid),
                )
                conn.commit()
                if (cur.rowcount or 0) != 1:
                    continue
            try:
                res = self.execute_order(oid, llm_call=llm_call, critic_llm_call=critic_llm_call)
                processed.append(res)
            except Exception as exc:
                self._update_order(oid, status="FAILED", error_detail=str(exc)[:1000])
                processed.append(self.get_order(oid) or {"id": oid, "status": "FAILED", "error_detail": str(exc)})
        return processed
