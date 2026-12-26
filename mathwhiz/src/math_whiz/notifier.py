"""Money-worthy discovery & DeFi bounty exploit alert engine for Math Whiz.

Delivers non-spam alerts when Math Whiz produces high-signal verified results:
  1. Real Solidity DeFi contract Z3 exploit witnesses (High/Medium) via `defi-audit`
     or the autonomous watched bounty repo scanner (`data/bounty_repos/`).
  2. Newly proved Track E External Open Conjectures (`open_conjecture_queue`)
     or Stage 9 / Millennium Bridge formal breakthroughs verified in Lean 4.

Channels:
  - SQLite persistent alert inbox (`money_alerts`) + Web UI Alert Feed / Browser Push
  - Phone push via `ntfy` (`https://ntfy.sh/<topic>` or self-hosted URL)
  - Windows Desktop WinRT Toast popup via PowerShell (`Windows.UI.Notifications`)
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from math_whiz.defi_auditor import DeFiAuditReport, DeFiFinding, audit_solidity_source
from math_whiz.memory import ExperienceStore

DEFAULT_BOUNTY_WATCH_DIR = "data/bounty_repos"
DEFAULT_BOUNTY_POC_DIR = "data/bounty_pocs"
_SKIP_PARTS = {"node_modules", "lib", ".git", "out", "cache", "artifacts", "test", "tests", "script", "scripts", "mock", "mocks"}
_SYNTH_SOURCE_PREFIXES = (
    "generator:stage8_practice",
    "llm_proposer:",
    "curriculum:stage8_seed",
    "defi_lab:",
)


def _normalize_ntfy_target(raw_topic: str, raw_url: str) -> tuple[str, str]:
    """Allow pasting either `my-topic` or `https://ntfy.sh/my-topic` seamlessly."""
    topic = (raw_topic or "").strip().strip("/")
    base = (raw_url or "https://ntfy.sh").strip().rstrip("/") or "https://ntfy.sh"
    if topic.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(topic)
        base = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
        topic = parsed.path.strip("/")
    topic = re.sub(r"[^A-Za-z0-9._-]", "", topic)
    return base, topic


def _ascii_header(value: str, limit: int = 120) -> str:
    cleaned = (value or "").encode("ascii", errors="replace").decode("ascii").replace("\n", " ").replace("\r", " ")
    return " ".join(cleaned.split())[:limit]


def _env_bool_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _default_windows_toast_enabled() -> bool:
    return sys.platform == "win32" and _env_bool_flag("MATH_WHIZ_WINDOWS_TOAST", True)


def get_alert_config(store: ExperienceStore) -> dict[str, Any]:
    """Load persisted alert settings merged with environment defaults."""
    saved = store.get_app_setting("alert_config", {}) or {}
    if not isinstance(saved, dict):
        saved = {}
    env_url = os.environ.get("MATH_WHIZ_NTFY_URL", "https://ntfy.sh")
    env_topic = os.environ.get("MATH_WHIZ_NTFY_TOPIC", "")
    raw_url = str(saved.get("ntfy_url") or env_url or "https://ntfy.sh")
    raw_topic = str(saved.get("ntfy_topic") if "ntfy_topic" in saved else env_topic)
    ntfy_url, ntfy_topic = _normalize_ntfy_target(raw_topic, raw_url)

    token = str(saved.get("ntfy_token") or os.environ.get("MATH_WHIZ_NTFY_TOKEN") or "").strip()
    sev = str(saved.get("min_defi_severity") or "Medium").strip().capitalize()
    if sev not in ("High", "Medium"):
        sev = "Medium"

    watch_dir = str(
        saved.get("bounty_watch_dir")
        or os.environ.get("MATH_WHIZ_BOUNTY_WATCH_DIR")
        or DEFAULT_BOUNTY_WATCH_DIR
    ).strip() or DEFAULT_BOUNTY_WATCH_DIR

    return {
        "ntfy_enabled": bool(saved.get("ntfy_enabled", True)),
        "ntfy_url": ntfy_url,
        "ntfy_topic": ntfy_topic,
        "ntfy_token": token,
        "windows_toast_enabled": bool(
            saved["windows_toast_enabled"]
            if "windows_toast_enabled" in saved
            else _default_windows_toast_enabled()
        ),
        "notify_on_defi_exploit": bool(saved.get("notify_on_defi_exploit", True)),
        "notify_on_open_conjecture": bool(saved.get("notify_on_open_conjecture", True)),
        "frontier_only": bool(
            saved["frontier_only"]
            if "frontier_only" in saved
            else _env_bool_flag("MATH_WHIZ_FRONTIER_ONLY_ALERTS", False)
        ),
        "require_forge_poc": bool(saved.get("require_forge_poc", True)),
        "min_defi_severity": sev,
        "bounty_watch_dir": watch_dir,
        "bounty_poc_dir": str(saved.get("bounty_poc_dir") or DEFAULT_BOUNTY_POC_DIR).strip() or DEFAULT_BOUNTY_POC_DIR,
    }


def get_public_alert_config(store: ExperienceStore) -> dict[str, Any]:
    """Return alert configuration safe for HTTP API responses (omits raw bearer token)."""
    cfg = get_alert_config(store)
    has_token = bool(cfg.pop("ntfy_token", ""))
    cfg["ntfy_token_configured"] = has_token
    cfg["ntfy_configured"] = bool(cfg["ntfy_enabled"] and cfg["ntfy_topic"])
    return cfg


def save_alert_config(store: ExperienceStore, patch: dict[str, Any]) -> dict[str, Any]:
    """Validate and persist updated alert & bounty watcher settings."""
    cur = store.get_app_setting("alert_config", {}) or {}
    if not isinstance(cur, dict):
        cur = {}

    if "ntfy_topic" in patch or "ntfy_url" in patch:
        raw_t = str(patch.get("ntfy_topic", cur.get("ntfy_topic", "")))
        raw_u = str(patch.get("ntfy_url", cur.get("ntfy_url", "https://ntfy.sh")))
        norm_u, norm_t = _normalize_ntfy_target(raw_t, raw_u)
        cur["ntfy_url"] = norm_u
        cur["ntfy_topic"] = norm_t

    for bool_key in (
        "ntfy_enabled",
        "windows_toast_enabled",
        "notify_on_defi_exploit",
        "notify_on_open_conjecture",
        "frontier_only",
        "require_forge_poc",
    ):
        if bool_key in patch and patch[bool_key] is not None:
            cur[bool_key] = bool(patch[bool_key])

    if "min_defi_severity" in patch and patch["min_defi_severity"]:
        sev = str(patch["min_defi_severity"]).strip().capitalize()
        if sev in ("High", "Medium"):
            cur["min_defi_severity"] = sev

    if "bounty_watch_dir" in patch and patch["bounty_watch_dir"] is not None:
        val = str(patch["bounty_watch_dir"]).strip()
        if val:
            cur["bounty_watch_dir"] = val

    if "bounty_poc_dir" in patch and patch["bounty_poc_dir"] is not None:
        val = str(patch["bounty_poc_dir"]).strip()
        if val:
            cur["bounty_poc_dir"] = val

    if "ntfy_token" in patch and patch["ntfy_token"] is not None:
        cur["ntfy_token"] = str(patch["ntfy_token"]).strip()

    store.set_app_setting("alert_config", cur)
    return get_public_alert_config(store)


def send_ntfy_notification(
    title: str,
    message: str,
    *,
    topic: str,
    base_url: str = "https://ntfy.sh",
    token: str = "",
    priority: str = "high",
    tags: str = "moneybag,rotating_light",
    click_url: str = "",
    timeout_s: float = 6.0,
) -> dict[str, Any]:
    """Push a phone/desktop notification to an ntfy server via pure stdlib HTTP."""
    clean_url, clean_topic = _normalize_ntfy_target(topic, base_url)
    if not clean_topic:
        return {"ok": False, "skipped": True, "reason": "no_ntfy_topic"}

    endpoint = f"{clean_url}/{urllib.parse.quote(clean_topic, safe='-_.')}"
    headers: dict[str, str] = {
        "Title": _ascii_header(title, limit=120),
        "Priority": priority if priority in ("min", "low", "default", "high", "urgent") else "high",
        "Tags": _ascii_header(tags, limit=80),
        "Content-Type": "text/plain; charset=utf-8",
    }
    if click_url:
        headers["Click"] = _ascii_header(click_url, limit=240)
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(
        endpoint,
        data=message.encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", 200))
        return {"ok": 200 <= status < 300, "status": status, "topic": clean_topic}
    except urllib.error.HTTPError as exc:
        return {"ok": False, "status": int(exc.code), "error": f"HTTP {exc.code}"}
    except Exception as exc:
        return {"ok": False, "status": 0, "error": str(exc)[:180]}


def _run_powershell_toast(script: str, *, timeout_s: float = 8.0) -> tuple[int, str]:
    """Invoke Windows PowerShell with an encoded WinRT toast script."""
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    proc = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-InputFormat",
            "None",
            "-EncodedCommand",
            encoded,
        ],
        stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    return int(proc.returncode), (proc.stderr or proc.stdout or "").strip()


def send_windows_toast(title: str, message: str) -> dict[str, Any]:
    """Display a native Windows 10/11 desktop Toast popup cleanly without extra dependencies."""
    if sys.platform != "win32":
        return {"ok": False, "skipped": True, "reason": "non_windows"}
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("MATH_WHIZ_ALLOW_TEST_TOAST") != "1":
        return {"ok": False, "skipped": True, "reason": "pytest_suppressed"}

    t_safe = xml_escape((title or "Math Whiz Alert").strip()[:120])
    b_safe = xml_escape(" ".join((message or "").split())[:280])
    ps_script = (
        "$ErrorActionPreference = 'Stop'\n"
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null\n"
        "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null\n"
        f"$xmlText = '<toast><visual><binding template=\"ToastText02\"><text id=\"1\">{t_safe}</text><text id=\"2\">{b_safe}</text></binding></visual></toast>'\n"
        "$doc = New-Object Windows.Data.Xml.Dom.XmlDocument\n"
        "$doc.LoadXml($xmlText)\n"
        "$toast = [Windows.UI.Notifications.ToastNotification]::new($doc)\n"
        "$appId = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe'\n"
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($appId).Show($toast)\n"
    )
    try:
        rc, out = _run_powershell_toast(ps_script)
        if rc == 0:
            return {"ok": True}
        return {"ok": False, "error": out[:180] or f"rc={rc}"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:180]}


def dispatch_money_alert(
    store: ExperienceStore,
    *,
    dedup_key: str,
    category: str,
    severity: str,
    title: str,
    summary: str,
    details: dict[str, Any] | None = None,
    poc_path: str = "",
    ntfy_priority: str = "high",
    ntfy_tags: str = "moneybag,rotating_light",
) -> dict[str, Any]:
    """Persist an alert idempotently and fan out to ntfy phone push + Windows Toast."""
    rec = store.record_money_alert(
        dedup_key=dedup_key,
        category=category,
        severity=severity,
        title=title,
        summary=summary,
        details=details,
        poc_path=poc_path,
        channels={"web_inbox": {"ok": True}},
    )
    if not rec.get("created"):
        return {"alerted": False, "duplicate": True, "alert": rec}

    cfg = get_alert_config(store)
    channels: dict[str, Any] = {"web_inbox": {"ok": True}}

    body_lines = [summary.strip()]
    if poc_path:
        body_lines.append(f"PoC: {poc_path}")
    full_msg = "\n".join(line for line in body_lines if line)

    if cfg["ntfy_enabled"] and cfg["ntfy_topic"]:
        channels["ntfy"] = send_ntfy_notification(
            title,
            full_msg,
            topic=cfg["ntfy_topic"],
            base_url=cfg["ntfy_url"],
            token=cfg.get("ntfy_token", ""),
            priority=ntfy_priority,
            tags=ntfy_tags,
        )
    else:
        channels["ntfy"] = {"ok": False, "skipped": True, "reason": "unconfigured_or_disabled"}

    if cfg["windows_toast_enabled"]:
        channels["windows_toast"] = send_windows_toast(title, summary)
    else:
        channels["windows_toast"] = {"ok": False, "skipped": True, "reason": "disabled"}

    if "id" in rec:
        store.update_money_alert_channels(int(rec["id"]), channels)
        rec["channels"] = channels

    return {"alerted": True, "duplicate": False, "alert": rec, "channels": channels}


def is_money_worthy_stage8_item(item: dict[str, Any]) -> bool:
    """True only for external Open Conjectures (Track E) or Stage 9 D5 external breakthroughs."""
    if not bool(item.get("is_external_open")):
        return False
    source = str(item.get("source") or "").lower()
    if any(source.startswith(pfx) for pfx in _SYNTH_SOURCE_PREFIXES):
        return False
    track = str(item.get("track") or "")
    difficulty = int(item.get("difficulty") or 1)
    return track == "open_conjecture_queue" or difficulty >= 5


def notify_if_stage8_money_worthy(
    store: ExperienceStore,
    item: dict[str, Any],
    *,
    prior_status: str,
    proof_tactic: str,
    open_submitted: bool = False,
) -> dict[str, Any] | None:
    """Trigger a persistent + phone + toast notification when an Open Conjecture / Stage 9 theorem is newly proved."""
    if str(prior_status or "").upper() == "PROVED":
        return None
    if not is_money_worthy_stage8_item(item):
        return None
    cfg = get_alert_config(store)
    if not cfg["notify_on_open_conjecture"]:
        return None

    source = str(item.get("source") or "external")
    src_low = source.lower()
    difficulty = int(item.get("difficulty") or 4)
    is_stage9 = (
        difficulty >= 5
        or "millennium" in src_low
        or "open_conjectures_v5" in src_low
        or "frontier" in src_low
    )
    if cfg.get("frontier_only") and (not is_stage9 or src_low.startswith("comp9:")):
        return None
    category = "stage9_breakthrough" if is_stage9 else "open_conjecture_proved"
    label = "Stage 9 Breakthrough" if is_stage9 else "Open Conjecture Proved"
    title_raw = str(item.get("title") or f"Target #{item.get('id', '?')}")
    sig = str(item.get("signature") or item.get("id") or title_raw)
    stmt = " ".join(str(item.get("statement") or "").split())[:220]
    summary = (
        f"Verified zero-sorry in Lean 4 ({source}) via {proof_tactic or 'tactic_search'}. "
        f"{stmt}"
    ).strip()

    return dispatch_money_alert(
        store,
        dedup_key=f"stage8_proved::{sig}",
        category=category,
        severity="Breakthrough",
        title=f"{label}: {title_raw[:90]}",
        summary=summary,
        details={
            "queue_id": item.get("id"),
            "track": item.get("track"),
            "domain": item.get("domain"),
            "source": source,
            "difficulty": difficulty,
            "winning_tactic": proof_tactic,
            "open_submitted": bool(open_submitted),
            "lean_target_preview": str(item.get("lean_target") or "")[:360],
        },
        ntfy_priority="high",
        ntfy_tags="trophy,heavy_check_mark",
    )


def _write_finding_poc(finding: DeFiFinding, poc_dir: Path) -> str:
    if not (finding.foundry_poc or "").strip():
        return ""
    poc_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9._-]", "_", f"{finding.contract_name}_{finding.function_name}_{finding.category}")[:70]
    digest = hashlib.sha1(f"{finding.file_path}:{finding.line}:{finding.foundry_poc}".encode("utf-8")).hexdigest()[:8]
    out_file = poc_dir / f"{slug}_{digest}.t.sol"
    if not out_file.exists():
        out_file.write_text(finding.foundry_poc, encoding="utf-8")
    return str(out_file)


def _record_teacher_audit_traces(store: ExperienceStore, report_target: str, verification_summary: dict[str, Any] | None) -> int:
    """Persist real-repo `forge_pass` (+ failed DPO contrasts) & `safe_triage` teacher traces into `theorem_runs`."""
    traces = list(((verification_summary or {}).get("forge") or {}).get("teacher_traces") or [])
    if not traces:
        return 0
    saved = 0
    sys_msg = "You are Math Whiz DeFi Auditor. Return strict JSON diagnosing exact Solidity math/rounding vulnerabilities with Z3 witness and Foundry PoC."
    repo_label = Path(report_target).name if report_target else "repo"
    for tr in traces:
        if not isinstance(tr, dict):
            continue
        kind = str(tr.get("kind") or "")
        prompt_txt = str(tr.get("prompt") or "").strip()
        resp_json = str(tr.get("response_json") or "").strip()
        c_name = str(tr.get("contract_name") or "TargetContract")
        fpath = str(tr.get("file_path") or repo_label)
        if not prompt_txt or not resp_json:
            continue
        is_exploit = kind == "forge_pass"
        sig_tag = "DEFI_REAL" if is_exploit else "DEFI_SAFE_TRIAGE"
        sig = f"{sig_tag}::" + hashlib.sha1(f"{fpath}:{c_name}:{kind}:{resp_json[:200]}".encode("utf-8")).hexdigest()[:16]
        c_pairs = [
            {
                "system": sys_msg,
                "prompt": prompt_txt,
                "chosen": resp_json,
                "rejected": str(ra.get("rejected") or ""),
                "error_hint": str(ra.get("error_hint") or ""),
            }
            for ra in (tr.get("rejected_attempts") or [])
            if isinstance(ra, dict) and str(ra.get("rejected") or "").strip()
        ]
        try:
            store.upsert_theorem_run(
                canonical_sig=sig,
                topic=f"Real {'Exploit' if is_exploit else 'Safe Triage'}: {c_name}",
                title=f"[{'Forge Verified' if is_exploit else 'Safe Triage'}] {c_name} ({tr.get('model') or 'teacher'})",
                statement=f"{c_name} in {repo_label}",
                domain_spec="defi_real_exploit" if is_exploit else "defi_real_safe",
                lhs_str=c_name,
                rhs_str="FORGE PASS" if is_exploit else "GUARDED",
                status="PROVED",
                proof_certificate=str(tr.get("forge_trace") or ("forge test passed" if is_exploit else "guarded")),
                lemmas=[kind, str(tr.get("model") or "teacher")],
                counterexamples=[],
                barrier_tags=[kind, "teacher_trace"],
                trace_steps=[{"step": kind, "model": str(tr.get("model") or "teacher")}],
                sft_messages=[
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": prompt_txt},
                    {"role": "assistant", "content": resp_json},
                ],
                contrastive_pairs=c_pairs,
                cycles_used=1,
                rung="defi_z3",
                lean4_verified=False,
                lean4_code="",
                source="defi_lab:real_forge_exploit" if is_exploit else "defi_lab:real_safe_triage",
            )
            saved += 1
        except Exception:
            pass
    return saved


def _record_real_exploit_trace(store: ExperienceStore, fnd: DeFiFinding, report_target: str) -> None:
    """Save verified real-repo exploit PoCs as high-signal training/distill traces."""
    if not fnd.poc_verified or not (fnd.foundry_poc or "").strip():
        return
    try:
        sig = "DEFI_REAL::" + hashlib.sha1(
            f"{fnd.file_path}:{fnd.contract_name}:{fnd.function_name}:{fnd.category}".encode("utf-8")
        ).hexdigest()[:16]
        ans = json.dumps(
            {
                "vulnerable": True,
                "poc_verified": True,
                "category": fnd.category,
                "severity": fnd.severity,
                "title": fnd.title,
                "foundry_poc": fnd.foundry_poc,
            },
            ensure_ascii=False,
        )
        store.upsert_theorem_run(
            canonical_sig=sig,
            topic=f"Real Exploit: {fnd.category}",
            title=f"[Forge Verified] {fnd.title[:100]}",
            statement=f"{fnd.contract_name}.{fnd.function_name} in {Path(report_target).name}",
            domain_spec="defi_real_exploit",
            lhs_str=f"{fnd.contract_name}.{fnd.function_name}",
            rhs_str="FORGE PASS",
            status="PROVED",
            proof_certificate=fnd.poc_execution_log[-500:] or "forge test passed",
            lemmas=[fnd.category, "forge_verified"],
            counterexamples=[{"witness": fnd.z3_witness}],
            barrier_tags=[fnd.category, "forge_verified"],
            trace_steps=[{"step": "forge_test", "detail": "PASS"}],
            sft_messages=[
                {
                    "role": "system",
                    "content": "You are Math Whiz DeFi Auditor. Return strict JSON diagnosing exact Solidity math/rounding vulnerabilities with Z3 witness and Foundry PoC.",
                },
                {
                    "role": "user",
                    "content": f"Audit contract `{fnd.contract_name}` ({Path(fnd.file_path).name}) function `{fnd.function_name}` and provide a runnable Foundry exploit PoC.",
                },
                {"role": "assistant", "content": ans},
            ],
            contrastive_pairs=[],
            cycles_used=1,
            rung="defi_z3",
            lean4_verified=False,
            lean4_code="",
            source="defi_lab:real_forge_exploit",
        )
    except Exception:
        pass


def notify_if_defi_report_money_worthy(
    store: ExperienceStore,
    report: DeFiAuditReport,
    *,
    is_synthetic_drill: bool = False,
    poc_dir: str | Path | None = None,
    max_alerts_per_scan: int = 5,
    require_forge_poc: bool | None = None,
) -> dict[str, Any]:
    """Emit money-worthy alerts for real exploit findings (strictly requiring passing `forge test` PoC by default)."""
    target_str = str(report.target or "")
    if is_synthetic_drill or target_str.startswith("defi_lab:"):
        return {"alerted_count": 0, "skipped": True, "reason": "synthetic_drill"}

    cfg = get_alert_config(store)
    if cfg.get("frontier_only"):
        return {"alerted_count": 0, "skipped": True, "reason": "frontier_only"}
    if not cfg["notify_on_defi_exploit"]:
        return {"alerted_count": 0, "skipped": True, "reason": "disabled"}

    strict_poc = bool(cfg.get("require_forge_poc", True) if require_forge_poc is None else require_forge_poc)
    allowed_sevs = {"High"} if cfg["min_defi_severity"] == "High" else {"High", "Medium"}
    qualifying = [
        f
        for f in report.findings
        if (
            bool(getattr(f, "poc_verified", False))
            or (not strict_poc and f.severity in allowed_sevs and not getattr(f, "access_gated", False))
        )
        and not str(f.file_path).startswith("defi_lab:")
    ]
    if not qualifying:
        return {"alerted_count": 0, "alerts": []}

    poc_root = Path(poc_dir) if poc_dir is not None else Path(cfg["bounty_poc_dir"])
    repo_meta: dict[str, Any] = {}
    t_path = Path(target_str) if target_str else None
    if t_path is not None:
        mfile = (t_path / ".bounty_meta.json") if t_path.is_dir() else (t_path.parent / ".bounty_meta.json")
        if mfile.is_file():
            try:
                parsed_m = json.loads(mfile.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(parsed_m, dict):
                    repo_meta = parsed_m
            except Exception:
                pass
    meta_prefix = ""
    if repo_meta:
        pot_n = float(repo_meta.get("reward_pot_usd") or 0)
        pot_txt = f"${int(pot_n):,} {repo_meta.get('currency') or 'USDC'}" if pot_n > 0 else ""
        meta_prefix = f"[{repo_meta.get('platform') or 'Bounty'} • {repo_meta.get('program_name') or ''} {pot_txt}] ".replace("  ", " ")

    has_rich_traces = bool(((getattr(report, "verification_summary", None) or {}).get("forge") or {}).get("teacher_traces"))
    if has_rich_traces:
        _record_teacher_audit_traces(store, target_str, getattr(report, "verification_summary", None))
    created_alerts: list[dict[str, Any]] = []
    for fnd in qualifying[: max(1, int(max_alerts_per_scan))]:
        if fnd.poc_verified and not has_rich_traces:
            _record_real_exploit_trace(store, fnd, target_str)
        fp_hash = hashlib.sha1(
            f"{fnd.category}:{fnd.contract_name}:{fnd.function_name}:{fnd.line}:{fnd.foundry_poc}".encode("utf-8")
        ).hexdigest()[:14]
        dedup_key = f"defi_exploit::{fnd.category}::{fnd.contract_name}.{fnd.function_name}::{fp_hash}"
        poc_path = _write_finding_poc(fnd, poc_root)
        verify_tag = "FORGE VERIFIED" if fnd.poc_verified else ("Slither" if str(fnd.category).startswith("slither:") else "Z3 SMT")
        summary = (
            f"{meta_prefix}[{fnd.severity} | {verify_tag}] {fnd.contract_name}.{fnd.function_name} ({fnd.file_path}:{fnd.line}) — "
            f"{fnd.summary}"
            + (f" Witness={fnd.z3_witness}" if fnd.z3_witness else "")
            + (f" Submit: {repo_meta['submission_url']}" if repo_meta.get("submission_url") else "")
        )
        alert_title = (
            f"FORGE-VERIFIED Exploit: {fnd.title[:72]}"
            if fnd.poc_verified
            else f"DeFi {fnd.severity} {verify_tag}: {fnd.title[:76]}"
        )
        res = dispatch_money_alert(
            store,
            dedup_key=dedup_key,
            category="defi_exploit",
            severity="High" if fnd.poc_verified else fnd.severity,
            title=alert_title,
            summary=summary,
            details={
                "category": fnd.category,
                "contract": fnd.contract_name,
                "function": fnd.function_name,
                "file_path": fnd.file_path,
                "line": fnd.line,
                "poc_verified": bool(fnd.poc_verified),
                "verification_stage": fnd.verification_stage,
                "z3_witness": fnd.z3_witness,
                "economic_impact": fnd.economic_impact,
                "fix_recommendation": fnd.fix_recommendation,
                "target": report.target,
                "bounty_meta": repo_meta,
            },
            poc_path=poc_path,
            ntfy_priority="urgent" if (fnd.poc_verified or fnd.severity == "High") else "high",
            ntfy_tags="rotating_light,moneybag",
        )
        if res.get("alerted"):
            created_alerts.append(res["alert"])

    return {
        "alerted_count": len(created_alerts),
        "qualifying_findings": len(qualifying),
        "alerts": created_alerts,
    }


def _repo_scope_stamp(repo_dir: Path, files: list[Path]) -> str:
    h = hashlib.sha1()
    for sp_name in ("scope.txt", "in-scope.txt", "audit-scope.txt", ".scope", "foundry.toml"):
        sp = repo_dir / sp_name
        if sp.is_file():
            try:
                st = sp.stat()
                h.update(f"{sp_name}:{st.st_mtime_ns}:{st.st_size};".encode("utf-8"))
            except OSError:
                pass
    for fp in sorted(files):
        try:
            st = fp.stat()
            h.update(f"{fp.name}:{st.st_mtime_ns}:{st.st_size};".encode("utf-8"))
        except OSError:
            pass
    return h.hexdigest()[:20]


def scan_watched_bounty_repos(
    store: ExperienceStore,
    *,
    watch_dir: str | Path | None = None,
    poc_dir: str | Path | None = None,
    force_rescan: bool = False,
    max_files: int = 120,
    max_repos: int = 0,
    deep_verify: bool = False,
    max_forge_targets: int = 3,
    poc_generator: Any = None,
) -> dict[str, Any]:
    """Scan new/changed `.sol` files & contest repos inside `watch_dir`, with optional Slither + `forge test` PoC verification."""
    cfg = get_alert_config(store)
    root = Path(watch_dir) if watch_dir is not None else Path(cfg["bounty_watch_dir"])
    if not root.exists() or not root.is_dir():
        return {
            "watch_dir": str(root),
            "exists": False,
            "files_seen": 0,
            "files_scanned": 0,
            "repos_scanned": 0,
            "findings_count": 0,
            "poc_verified_count": 0,
            "alerted_count": 0,
        }

    from math_whiz.defi_auditor import audit_solidity_repo
    from math_whiz.defi_verifier import discover_repo_scope, ensure_bounty_repo_dependencies, get_defi_toolchain_status

    prev_state = store.get_app_setting("bounty_watch_state", {}) or {}
    if not isinstance(prev_state, dict):
        prev_state = {}
    new_state = dict(prev_state)

    tools = get_defi_toolchain_status() if deep_verify else {}
    use_slither = bool(deep_verify and tools.get("ready_for_slither"))
    use_forge = bool(deep_verify and tools.get("ready_for_foundry"))

    files_seen = 0
    files_scanned = 0
    repos_scanned = 0
    findings_total = 0
    poc_verified_total = 0
    alerted_total = 0
    poc_root = Path(poc_dir) if poc_dir is not None else Path(cfg["bounty_poc_dir"])

    # 1. Scan repository subdirectories cleanly (rotating across repos and advancing unattempted Forge targets)
    repo_dirs = [p for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".") and p.name.lower() not in _SKIP_PARTS]
    cursor = int(prev_state.get("watch_cursor") or 0) if repo_dirs else 0
    ordered_repos = repo_dirs[cursor % len(repo_dirs) :] + repo_dirs[: cursor % len(repo_dirs)] if repo_dirs else []
    for rdir in ordered_repos:
        if max_repos > 0 and repos_scanned >= max_repos:
            break
        deps_key = f"deps_checked::{rdir.resolve()}"
        if use_forge and not prev_state.get(deps_key):
            new_state[deps_key] = 1
            new_state.pop(f"forge_exhausted::{rdir.resolve()}", None)
            new_state.pop(f"repo::{rdir.resolve()}::deep=1", None)
            try:
                ensure_bounty_repo_dependencies(rdir, timeout_s=120.0)
            except Exception:
                pass
        scope_info = discover_repo_scope(rdir, max_files=max_files)
        in_scope: list[Path] = list(scope_info.get("files") or [])
        files_seen += len(in_scope)
        if not in_scope:
            cursor += 1
            continue
        stamp_key = f"repo::{rdir.resolve()}::deep={int(bool(deep_verify))}"
        stamp = _repo_scope_stamp(rdir, in_scope)
        already_stamped = (not force_rescan and prev_state.get(stamp_key) == stamp)
        done_key = f"forge_done::{rdir.resolve()}"
        exhausted_key = f"forge_exhausted::{rdir.resolve()}"
        done_files = list(prev_state.get(done_key) or []) if not force_rescan else []
        if already_stamped:
            if not deep_verify or not use_forge:
                cursor += 1
                continue
            if prev_state.get(exhausted_key) == stamp:
                cursor += 1
                continue
        rep = audit_solidity_repo(
            rdir,
            max_files=max_files,
            run_slither=bool(use_slither and not already_stamped),
            verify_with_forge=use_forge,
            max_forge_targets=max_forge_targets,
            skip_forge_files=done_files,
            poc_generator=poc_generator,
        )
        repos_scanned += 1
        cursor += 1
        files_scanned += rep.files_scanned
        findings_total += rep.findings_count
        poc_verified_total += rep.poc_verified_count
        if rep.verification_summary:
            _record_teacher_audit_traces(store, str(rdir), rep.verification_summary)
            f_sum = rep.verification_summary.get("forge") or {}
            new_attempted = list(f_sum.get("attempted_files") or [])
            if new_attempted:
                merged_done = list(dict.fromkeys([*done_files, *new_attempted]))
                new_state[done_key] = merged_done
            elif use_forge:
                new_state[exhausted_key] = stamp
        if rep.findings:
            nres = notify_if_defi_report_money_worthy(
                store,
                rep,
                is_synthetic_drill=False,
                poc_dir=poc_root,
            )
            alerted_total += int(nres.get("alerted_count", 0))
        new_state[stamp_key] = stamp
        new_state["watch_cursor"] = cursor % max(1, len(repo_dirs))
        store.set_app_setting("bounty_watch_state", new_state)

    # 2. Scan loose top-level `.sol` files directly inside `watch_dir`
    top_sols = [p for p in sorted(root.glob("*.sol")) if p.is_file()][:max_files]
    files_seen += len(top_sols)
    for fpath in top_sols:
        try:
            st = fpath.stat()
            stamp = f"{st.st_mtime_ns}:{st.st_size}"
        except OSError:
            continue
        key = str(fpath.resolve())
        if not force_rescan and prev_state.get(key) == stamp:
            continue
        try:
            src = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rep = audit_solidity_source(src, file_path=str(fpath), target_name=str(root))
        files_scanned += 1
        findings_total += rep.findings_count
        if rep.verification_summary:
            _record_teacher_audit_traces(store, str(rdir), rep.verification_summary)
        if rep.findings:
            nres = notify_if_defi_report_money_worthy(
                store,
                rep,
                is_synthetic_drill=False,
                poc_dir=poc_root,
            )
            alerted_total += int(nres.get("alerted_count", 0))
        new_state[key] = stamp

    if new_state != prev_state:
        store.set_app_setting("bounty_watch_state", new_state)

    return {
        "watch_dir": str(root),
        "exists": True,
        "files_seen": files_seen,
        "files_scanned": files_scanned,
        "repos_scanned": repos_scanned,
        "findings_count": findings_total,
        "poc_verified_count": poc_verified_total,
        "alerted_count": alerted_total,
        "deep_verify": bool(deep_verify),
    }


def send_test_money_alert(store: ExperienceStore) -> dict[str, Any]:
    """Send a test notification across Web UI, Windows Toast, and ntfy phone push."""
    cfg = get_public_alert_config(store)
    ts_ms = int(time.time() * 1000)
    ntfy_desc = f"ntfy:{cfg['ntfy_topic']}" if cfg["ntfy_configured"] else "ntfy:not-configured"
    return dispatch_money_alert(
        store,
        dedup_key=f"test_alert::{ts_ms}",
        category="test_alert",
        severity="Info",
        title="Math Whiz Alert Test",
        summary=(
            f"Money-worthy notification test succeeded ({ntfy_desc}, "
            f"win_toast={cfg['windows_toast_enabled']}). "
            f"Watch folder: {cfg['bounty_watch_dir']}"
        ),
        details={"config": cfg},
        ntfy_priority="default",
        ntfy_tags="white_check_mark,bell",
    )
