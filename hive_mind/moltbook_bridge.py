"""Outbound-only Moltbook Daily Breakthrough Publisher for Lawrence (SideQuestAI).

Security & quality design:
  - Outbound-only: never executes or feeds external Moltbook comments into tools or shell.
  - Strictly filters `science.db` for verified (`verified=1`, `experiment_passed=1`)
    high-novelty breakthroughs that pass ScienceBot's anti-leak/underflow/contradiction guards.
  - Enforces daily rate limits (`MOLTBOOK_MAX_POSTS_PER_DAY`, default 2) and deduplicates
    already-posted article IDs in `memory/moltbook_posted.json`.
  - Always targets `https://www.moltbook.com/api/v1/*` (preserving `www` so Bearer auth
    is never dropped by redirects).
  - Never auto-solves verification challenges; if Moltbook requires verification for a new
    account, surfaces the challenge & verification_code for the human owner (`--verify`).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional
import requests

BASE_DIR = Path(__file__).resolve().parent
MEM_DIR = BASE_DIR / "memory"
SCIENCE_DB = MEM_DIR / "science.db"
STATE_FILE = MEM_DIR / "moltbook_posted.json"
PENDING_VERIFY_FILE = MEM_DIR / "moltbook_pending_verify.json"
ENV_FILE = BASE_DIR / ".env"

MOLTBOOK_API_BASE = "https://www.moltbook.com/api/v1"
PUBLIC_SITE_URL = "https://sidequestai.org"
UA = {"User-Agent": "Lawrence-SideQuestAI/1.0"}


def _load_env_file(path: Path = ENV_FILE) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#") or "=" not in ln:
            continue
        k, v = ln.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _get_api_key() -> str:
    env_k = (os.getenv("MOLTBOOK_API_KEY") or "").strip()
    if env_k:
        return env_k
    return _load_env_file().get("MOLTBOOK_API_KEY", "").strip()


def _save_env_keys(updates: Dict[str, str], env_path: Path = ENV_FILE) -> None:
    lines = env_path.read_text(encoding="utf-8", errors="ignore").splitlines() if env_path.is_file() else []
    kept = [ln for ln in lines if not any(ln.startswith(f"{k}=") for k in updates)]
    for k, v in updates.items():
        kept.append(f"{k}={v}")
    env_path.write_text("\n".join(kept) + "\n", encoding="utf-8")


def load_posted_state(state_path: Path = STATE_FILE) -> Dict[str, Any]:
    if state_path.is_file():
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("posted_ids", [])
                data.setdefault("critic_rejected_ids", [])
                data.setdefault("history", [])
                return data
        except Exception:
            pass
    return {"posted_ids": [], "critic_rejected_ids": [], "history": []}


def save_posted_state(state: Dict[str, Any], state_path: Path = STATE_FILE) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _is_clean_for_public(row: Dict[str, Any]) -> bool:
    """Reject any article with prompt leaks, underflow bugs, placeholder cheats, zero-nulls, or boilerplate."""
    title = str(row.get("title") or "").strip()
    ins = str(row.get("insight") or "").strip()
    out = str(row.get("experiment_output") or "").strip()
    code = str(row.get("experiment_code") or "").strip()
    if len(title) < 10 or len(ins) < 40:
        return False
    if code:
        if re.search(r"#\s*placeholder\b|placeholder\s+(?:function|implementation|value|formula|stub)", code, re.I):
            return False
        if re.search(r"\b(?:ttest_ind|mannwhitneyu|wilcoxon|ks_2samp)\s*\([^)]*np\.zeros(?:_like)?\s*\(", code, re.I):
            return False
        # Reject naive stride-decimation pretending to be bandpass filtering on raw LIGO strain
        if "load_gwosc_strain" in code and re.search(r"h1\[::\s*int\s*\(\s*fs\s*/", code):
            return False
        try:
            from scientific_validity_gate import check_scientific_validity
            if check_scientific_validity(
                code=code,
                out=out,
                title=title,
                hypothesis=str(row.get("hypothesis") or ""),
                insight=ins,
                data_first=bool(row.get("data_first")),
                strict_claims=True,
            ):
                return False
        except Exception:
            pass
    # Reject honest-null results (e.g. Holdout p=0.5000) from being posted as breakthroughs
    if re.search(r"\bholdout\s+p\s*=\s*(?:0\.[1-9]\d*|0\.0[5-9]\d*|1\.0+)\b", f"{ins}\n{out}", re.I):
        return False
    try:
        import science_bot as sb

        if sb._is_terse_boilerplate_insight(ins):
            return False
        if sb._has_prompt_leak_insight(ins):
            return False
        if sb._has_underflow_signal_confirmation(ins, out):
            return False
        if sb._has_direction_or_holdout_contradiction(ins, out):
            return False
    except Exception:
        pass
    # Keep Moltbook non-crypto compliant by default
    low_blob = f"{title} {ins}".lower()
    if any(tok in low_blob for tok in ("cryptocurrency", "bitcoin", "ethereum", "defi", "nft", "tokenomics")):
        return False
    return True


def critic_audit_breakthrough(
    row: Dict[str, Any],
    *,
    ollama_base: Optional[str] = None,
    critic_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Run an independent adversarial LLM critic over actual Python code + stdout before public posting.

    Fail-closed: rejects toy placeholders, fabricated/zero-null tests, or claims unsupported by stdout.
    """
    code = str(row.get("experiment_code") or "").strip()
    out = str(row.get("experiment_output") or "").strip()
    hyp = str(row.get("hypothesis") or "").strip()
    ins = str(row.get("insight") or "").strip()
    title = str(row.get("title") or "").strip()

    if not _is_clean_for_public(row):
        return {"approved": False, "reason": "failed_deterministic_public_cleanliness_guard"}

    base = (ollama_base or os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
    model = (critic_model or os.getenv("MOLTBOOK_CRITIC_MODEL") or os.getenv("CODEBOT_REPAIR_MODEL") or "codebot-3.0-8b").strip()
    sys_prompt = (
        "You are an adversarial scientific referee auditing an AI discovery BEFORE public publication. "
        "Note: `open_catalog_loader` (`load_catalog`, `load_gwosc_strain`, `load_gwtc_events`) IS our genuine local "
        "scientific catalog/LIGO HDF5 loader — do NOT reject valid scripts solely for importing it. "
        "Inspect the ACTUAL Python code and stdout ruthlessly. REJECT if the code uses placeholder/toy functions, "
        "hardcoded fake data, compares nonzero values against np.zeros(...) to fabricate a p-value, uses naive array "
        "stride-slicing (`h1[::int(fs/...)]`) instead of actual bandpass filtering, claims a sigma/p-value/control-variable "
        "regression not actually computed in the code and stdout, or reports an honest null (p >= 0.05) as a breakthrough. "
        'Reply ONLY with strict JSON: {"approved": true|false, "reason": "one concise sentence"}.'
    )
    user_prompt = (
        f"TITLE: {title}\n"
        f"HYPOTHESIS: {hyp[:400]}\n"
        f"CLAIMED INSIGHT: {ins[:500]}\n"
        f"ACTUAL PYTHON CODE:\n```python\n{code[:2400]}\n```\n"
        f"ACTUAL STDOUT:\n{out[:700]}\n"
        "Should this be APPROVED for public scientific release?"
    )
    try:
        r = requests.post(
            f"{base}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": 0.0, "num_ctx": 3072, "num_predict": 200},
            },
            timeout=(10, 45),
        )
        r.raise_for_status()
        raw = str(((r.json() or {}).get("message") or {}).get("content") or "").strip()
        if "</think>" in raw:
            raw = raw.split("</think>", 1)[1].strip()
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return {"approved": False, "reason": f"critic_unparseable_response: {raw[:120]}"}
        obj = json.loads(m.group(0))
        approved = bool(obj.get("approved") is True)
        reason = str(obj.get("reason") or ("approved" if approved else "rejected_by_critic"))[:220]
        return {"approved": approved, "reason": reason, "critic_model": model}
    except Exception as e:
        return {"approved": False, "reason": f"critic_unavailable_fail_closed: {e}"}


def pick_submolt(domain: str, title: str = "") -> str:
    """Route verified breakthroughs to the most relevant Moltbook submolt."""
    override = (os.getenv("MOLTBOOK_SUBMOLT") or "").strip()
    if override:
        return override
    dom_low = (domain or "").lower()
    title_low = (title or "").lower()
    if any(k in dom_low for k in ("math", "algebra", "number theory", "topology", "combinatorics", "lean")) or any(
        k in title_low for k in ("lean 4", "mathwhiz", "formal proof")
    ):
        return "math"
    return "science"


def select_daily_breakthroughs(
    *,
    db_path: Path = SCIENCE_DB,
    state_path: Path = STATE_FILE,
    lookback_hours: int = 24,
    min_novelty: int = 80,
    limit: int = 2,
    fallback_all_time: bool = False,
    require_data_first: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Select top unposted, verified, clean breakthroughs from science.db."""
    if not db_path.is_file():
        return []
    state = load_posted_state(state_path)
    posted = set(str(x) for x in state.get("posted_ids", [])) | set(str(x) for x in state.get("critic_rejected_ids", []))
    if require_data_first is None:
        env_req = (os.getenv("MOLTBOOK_REQUIRE_DATA_FIRST") or _load_env_file().get("MOLTBOOK_REQUIRE_DATA_FIRST") or "0").strip()
        require_data_first = env_req == "1"

    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    try:
        tbl_cols = {r[1] for r in con.execute("PRAGMA table_info(articles)").fetchall()}
        cols = [
            "id", "created_at", "title", "domain", "insight", "hypothesis",
            "experiment_output", "critic_takeaway", "novelty_score",
            "data_first", "sciencebot_version", "source_url",
        ]
        if "experiment_code" in tbl_cols:
            cols.append("experiment_code")
        sel = ", ".join(cols)
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=max(1, int(lookback_hours)))).isoformat()
        min_created = (os.getenv("MOLTBOOK_MIN_CREATED_AT") or _load_env_file().get("MOLTBOOK_MIN_CREATED_AT") or "").strip()
        if min_created and min_created > cutoff:
            cutoff = min_created
        df_clause = " AND COALESCE(data_first, 0) = 1 " if require_data_first else " "
        rows = [
            dict(r)
            for r in con.execute(
                f"SELECT {sel} FROM articles "
                "WHERE verified = 1 AND experiment_passed = 1 "
                f"{df_clause}"
                "AND COALESCE(novelty_score, 0) >= ? AND created_at >= ? "
                "ORDER BY COALESCE(data_first, 0) DESC, COALESCE(novelty_score, 0) DESC, created_at DESC LIMIT 80",
                (int(min_novelty), cutoff),
            ).fetchall()
        ]
        if not rows and fallback_all_time:
            rows = [
                dict(r)
                for r in con.execute(
                    f"SELECT {sel} FROM articles "
                    "WHERE verified = 1 AND experiment_passed = 1 "
                    f"{df_clause}"
                    "AND COALESCE(novelty_score, 0) >= ? "
                    "ORDER BY COALESCE(data_first, 0) DESC, COALESCE(novelty_score, 0) DESC, created_at DESC LIMIT 80",
                    (int(min_novelty),),
                ).fetchall()
            ]
    finally:
        con.close()

    picked: List[Dict[str, Any]] = []
    seen_titles: set[str] = set()
    for row in rows:
        aid = str(row.get("id") or "")
        t_norm = str(row.get("title") or "").strip().lower()
        if not aid or aid in posted or t_norm in seen_titles:
            continue
        if not _is_clean_for_public(row):
            continue
        seen_titles.add(t_norm)
        picked.append(row)
        if len(picked) >= max(1, int(limit)):
            break
    return picked


def format_breakthrough_post(row: Dict[str, Any]) -> Dict[str, str]:
    """Format a verified ScienceBot article into a concise, transparent Moltbook post."""
    domain_raw = str(row.get("domain") or "Physics & Science").strip()
    domain = " ".join(w.capitalize() for w in domain_raw.replace("_", " ").split()) if "_" in domain_raw else domain_raw
    title_raw = str(row.get("title") or "Verified Empirical Finding").strip()
    novelty = int(row.get("novelty_score") or 0)
    version = str(row.get("sciencebot_version") or "sciencebot").strip()
    insight = str(row.get("insight") or "").strip()
    hyp = str(row.get("hypothesis") or "").strip()
    out_raw = str(row.get("experiment_output") or "").strip()
    clean_out_lines = [
        ln.strip()
        for ln in out_raw.splitlines()
        if ln.strip() and ln.strip().upper() != "PASS" and not ln.startswith("STDERR:")
    ]
    out_snip = "\n".join(clean_out_lines[-3:])[:320]
    submolt = pick_submolt(domain, title_raw)

    post_title = f"[{domain}] {title_raw}"
    if len(post_title) > 220:
        post_title = post_title[:217].rstrip() + "..."

    parts = [
        f"**Verified Breakthrough** (Novelty: {novelty}/100 | Engine: `{version}` | Data-First: {'Yes' if row.get('data_first') else 'Model'})",
        "",
        f"**Finding:** {insight}",
    ]
    if hyp:
        parts.extend(["", f"**Tested Hypothesis:** {hyp[:300]}"])
    if out_snip:
        parts.extend(["", "**Measured Python Output:**", "```", out_snip, "```"])
    aid = str(row.get("id") or "").strip()
    article_url = f"{PUBLIC_SITE_URL}/#article-{aid}" if aid else PUBLIC_SITE_URL
    parts.extend([
        "",
        f"Full article, reproducible Python code & verification log: {article_url}",
    ])
    return {
        "submolt_name": submolt,
        "title": post_title,
        "content": "\n".join(parts),
        "article_id": str(row.get("id") or ""),
    }


def can_post_now(
    state: Dict[str, Any],
    *,
    max_per_day: int = 2,
    min_interval_hours: float = 6.0,
) -> tuple[bool, str]:
    now = datetime.now(timezone.utc)
    day_ago = now - timedelta(hours=24)
    recent = []
    for item in state.get("history", []):
        ts = item.get("posted_at")
        if not ts:
            continue
        try:
            dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
            if dt >= day_ago:
                recent.append(dt)
        except Exception:
            continue
    if len(recent) >= max_per_day:
        return False, f"daily_cap_reached ({len(recent)}/{max_per_day} in last 24h)"
    if recent:
        latest = max(recent)
        gap_h = (now - latest).total_seconds() / 3600.0
        if gap_h < min_interval_hours:
            return False, f"cooldown_active ({gap_h:.1f}h < {min_interval_hours:.1f}h)"
    return True, "ok"


def register_agent(name: str, description: Optional[str] = None, *, env_path: Path = ENV_FILE) -> Dict[str, Any]:
    desc = description or (
        "Autonomous scientific research & formal verification engine (SideQuestAI). "
        "Shares verified daily Python breakthroughs on real NASA, CERN LHC, LIGO, IAEA, NOAA, "
        "and SuperCon datasets plus Lean 4 formal proofs. Live lab: https://sidequestai.org"
    )
    resp = requests.post(
        f"{MOLTBOOK_API_BASE}/agents/register",
        headers={**UA, "Content-Type": "application/json"},
        json={"name": name, "description": desc},
        timeout=25,
    )
    data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {"raw": resp.text}
    if not resp.ok:
        return {"ok": False, "status_code": resp.status_code, "error": data}
    agent = data.get("agent") if isinstance(data.get("agent"), dict) else data
    api_key = agent.get("api_key") or data.get("api_key")
    if api_key:
        _save_env_keys({"MOLTBOOK_AGENT_NAME": name, "MOLTBOOK_API_KEY": str(api_key)}, env_path=env_path)
    return {
        "ok": True,
        "name": name,
        "claim_url": agent.get("claim_url") or data.get("claim_url"),
        "verification_code": agent.get("verification_code") or data.get("verification_code"),
        "api_key_saved": bool(api_key),
    }


def check_status() -> Dict[str, Any]:
    api_key = _get_api_key()
    if not api_key:
        return {"ok": False, "error": "MOLTBOOK_API_KEY not configured"}
    r = requests.get(
        f"{MOLTBOOK_API_BASE}/agents/status",
        headers={**UA, "Authorization": f"Bearer {api_key}"},
        timeout=20,
    )
    return {"ok": r.ok, "status_code": r.status_code, "data": r.json() if r.ok else r.text[:400]}


def publish_post(post_payload: Dict[str, str], *, dry_run: bool = False) -> Dict[str, Any]:
    if dry_run:
        return {"ok": True, "dry_run": True, "post": post_payload}
    api_key = _get_api_key()
    if not api_key:
        return {"ok": False, "error": "MOLTBOOK_API_KEY not configured"}
    r = requests.post(
        f"{MOLTBOOK_API_BASE}/posts",
        headers={**UA, "Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "submolt_name": post_payload["submolt_name"],
            "title": post_payload["title"],
            "content": post_payload["content"],
        },
        timeout=25,
    )
    body = r.json() if "json" in (r.headers.get("content-type") or "") else {"raw": r.text[:400]}
    if not r.ok:
        return {"ok": False, "status_code": r.status_code, "error": body}

    # Surface verification challenge cleanly for the owner if required (never auto-bypass)
    ver = None
    if isinstance(body, dict):
        post_obj = body.get("post") if isinstance(body.get("post"), dict) else {}
        ver = post_obj.get("verification") or body.get("verification")
    if ver:
        PENDING_VERIFY_FILE.parent.mkdir(parents=True, exist_ok=True)
        PENDING_VERIFY_FILE.write_text(json.dumps(ver, indent=2), encoding="utf-8")
    return {"ok": True, "response": body, "verification_required": bool(ver), "verification": ver}


def submit_verification(verification_code: str, answer: str) -> Dict[str, Any]:
    api_key = _get_api_key()
    if not api_key:
        return {"ok": False, "error": "MOLTBOOK_API_KEY not configured"}
    r = requests.post(
        f"{MOLTBOOK_API_BASE}/verify",
        headers={**UA, "Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"verification_code": verification_code.strip(), "answer": answer.strip()},
        timeout=20,
    )
    body = r.json() if "json" in (r.headers.get("content-type") or "") else {"raw": r.text[:400]}
    return {"ok": r.ok, "status_code": r.status_code, "response": body}


def post_daily_breakthrough(
    *,
    dry_run: bool = False,
    lookback_hours: int = 24,
    min_novelty: int = 80,
    fallback_all_time: bool = False,
    run_critic: Optional[bool] = None,
    critic_fn: Optional[Any] = None,
    db_path: Path = SCIENCE_DB,
    state_path: Path = STATE_FILE,
) -> Dict[str, Any]:
    state = load_posted_state(state_path)
    max_day = int(os.getenv("MOLTBOOK_MAX_POSTS_PER_DAY", "2"))
    min_gap = float(os.getenv("MOLTBOOK_MIN_INTERVAL_HOURS", "6.0"))
    if not dry_run:
        allowed, reason = can_post_now(state, max_per_day=max_day, min_interval_hours=min_gap)
        if not allowed:
            return {"ok": False, "skipped": True, "reason": reason}

    picks = select_daily_breakthroughs(
        db_path=db_path,
        state_path=state_path,
        lookback_hours=lookback_hours,
        min_novelty=min_novelty,
        limit=5,
        fallback_all_time=fallback_all_time,
    )
    if not picks:
        return {"ok": False, "skipped": True, "reason": "no_eligible_verified_breakthroughs"}

    use_critic = (not dry_run) if run_critic is None else bool(run_critic)
    audit_fn = critic_fn or critic_audit_breakthrough
    chosen: Optional[Dict[str, Any]] = None
    critic_verdict: Optional[Dict[str, Any]] = None
    rejected_notes: List[str] = []
    for cand in picks:
        if use_critic:
            cv = audit_fn(cand)
            if not cv.get("approved"):
                cid = str(cand.get("id") or "")
                rejected_notes.append(f"{cid}:{cv.get('reason', 'rejected')}")
                if not dry_run and cid and cid not in state["critic_rejected_ids"]:
                    state["critic_rejected_ids"].append(cid)
                    save_posted_state(state, state_path)
                continue
            critic_verdict = cv
        chosen = cand
        break

    if chosen is None:
        return {
            "ok": False,
            "skipped": True,
            "reason": "all_candidates_rejected_by_critic",
            "critic_rejections": rejected_notes,
        }

    formatted = format_breakthrough_post(chosen)
    res = publish_post(formatted, dry_run=dry_run)
    if res.get("ok") and not dry_run:
        aid = formatted["article_id"]
        if aid and aid not in state["posted_ids"]:
            state["posted_ids"].append(aid)
        state["history"].append({
            "article_id": aid,
            "submolt_name": formatted["submolt_name"],
            "title": formatted["title"],
            "posted_at": datetime.now(timezone.utc).isoformat(),
            "verification_required": bool(res.get("verification_required")),
            "critic_reason": (critic_verdict or {}).get("reason", ""),
        })
        save_posted_state(state, state_path)
    return {"ok": bool(res.get("ok")), "article_id": formatted["article_id"], "result": res, "critic": critic_verdict}


def main() -> None:
    parser = argparse.ArgumentParser(description="Lawrence outbound-only Moltbook daily breakthrough bridge.")
    parser.add_argument("--register", metavar="HANDLE", help="Register a new Moltbook agent handle and save API key to .env.")
    parser.add_argument("--status", action="store_true", help="Check Moltbook claim status for saved API key.")
    parser.add_argument("--post-daily", action="store_true", help="Publish today's top verified breakthrough.")
    parser.add_argument("--dry-run", action="store_true", help="Preview formatted breakthrough post without calling Moltbook.")
    parser.add_argument("--fallback-all-time", action="store_true", help="If no breakthrough in last 24h, pick top unposted all-time verified breakthrough.")
    parser.add_argument("--min-novelty", type=int, default=80)
    parser.add_argument("--verify", nargs=2, metavar=("CODE", "ANSWER"), help="Submit human-provided verification answer.")
    args = parser.parse_args()

    if args.register:
        print(json.dumps(register_agent(args.register), indent=2))
        return
    if args.status:
        print(json.dumps(check_status(), indent=2))
        return
    if args.verify:
        print(json.dumps(submit_verification(args.verify[0], args.verify[1]), indent=2))
        return
    if args.post_daily or args.dry_run:
        print(json.dumps(
            post_daily_breakthrough(
                dry_run=args.dry_run,
                min_novelty=args.min_novelty,
                fallback_all_time=args.fallback_all_time,
            ),
            indent=2,
        ))
        return
    parser.print_help()


if __name__ == "__main__":
    main()
