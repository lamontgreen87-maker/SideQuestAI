"""4-Worker Cooperative Proof Cluster with Two-Way Mutual Help & Live Lean 4 Lemma Injection.

Instead of scattering 4 worker lanes across 4 separate problems, Cluster Mode focuses
ALL 4 workers simultaneously onto ONE hard Stage 8/9 theorem using a thread-safe
Shared Proof Blackboard with genuine two-way collaboration:

  1. REAL Lean 4 Helper-Lemma Injection:
     Verified helper lemmas proved by W2/W3 are injected directly as `private lemma`
     declarations above the main theorem in the `.lean` file, so BOTH W1 and W4 can
     literally invoke them inside Lean 4 tactics (`linarith [cluster_1_sub_a ...]`),
     AND saved as stepping-stone bridges in SQLite so the 2nd PC inherits them on sync.
  2. Live "Pass the Stuck Subgoal" Help Desk (W1/W4 <-> W2/W3):
     When W1 or W4 hits an unsolved Lean 4 residual goal (`⊢ ...`) or compiler barrier,
     it posts a Help Request to the blackboard. Idle/finished teammates (W2/W3) claim
     the stuck subgoal, prove it in Lean 4, and hand it straight back.
  3. 2-Round Collaborative Relay + Specialist Lifeline:
     - Round 1: Parallel fan-out (W1 Direct, W2 Subgoal A, W3 Subgoal B + Scout, W4 Recombiner).
     - Round 2 (if still unsolved): Calls a Specialist Lifeline (ScienceBot Mk8 for
       mathematical/physics insight + CodeBot 3.0 for Lean 4 error repair), proves new
       bridge lemmas with W2/W3, and re-attacks with W1 & W4 using the full combined
       library of Lean-injected helper lemmas!

The first worker to produce a sorry-free `lake env lean` proof claims victory immediately
and cancels the remaining workers cleanly.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Sequence
import urllib.request

from math_whiz.lean_kernel import get_lean_status, verify_lean_proof
from math_whiz.lean_prover import (
    LeanProveResult,
    _split_imports_and_header,
    prove_lean_theorem,
)
from math_whiz.memory import ExperienceStore
from math_whiz.rival_profile import get_rival_profile


def is_cluster_proof_mode_enabled(store: ExperienceStore | None = None) -> bool:
    env_raw = (os.environ.get("MATH_WHIZ_CLUSTER_MODE") or "").strip().lower()
    if env_raw in ("0", "false", "no", "off"):
        return False
    if store is not None:
        val = store.get_app_setting("cluster_proof_mode", None)
        if val is not None:
            return bool(val)
    return True


def set_cluster_proof_mode(store: ExperienceStore, enabled: bool) -> bool:
    flag = bool(enabled)
    store.set_app_setting("cluster_proof_mode", flag)
    return flag


_ACTIVE_CLUSTER_LOCK = threading.Lock()
_ACTIVE_CLUSTER_LIVE: dict[str, dict[int, dict[str, Any]]] = {}


def get_proof_cluster_status(store: ExperienceStore) -> dict[str, Any]:
    raw = store.get_app_setting("proof_cluster_status", {})
    base = {
        "enabled": is_cluster_proof_mode_enabled(store),
        "active": False,
        "active_target": None,
        "active_clusters": [],
        "active_cluster_count": 0,
        "round": 0,
        "workers": {},
        "relay_messages": [],
        "lifeline_used": False,
        "total_runs": 0,
        "cluster_proved": 0,
        "lemmas_verified_total": 0,
        "critic_passed_total": 0,
        "critic_rejected_total": 0,
        "critic_subgoals_rejected_total": 0,
        "critic_stats": {},
        "recent_runs": [],
        "updated_at": 0.0,
    }
    if isinstance(raw, dict):
        base.update(raw)
    base["enabled"] = is_cluster_proof_mode_enabled(store)
    db_key = str(Path(store.db_path).resolve())
    with _ACTIVE_CLUSTER_LOCK:
        live_map = _ACTIVE_CLUSTER_LIVE.get(db_key)
        if live_map:
            active_clusters: list[dict[str, Any]] = []
            ordered_items = sorted(live_map.values(), key=lambda entry: float(entry.get("started_at") or 0.0))
            for slot_idx, entry in enumerate(ordered_items, start=1):
                board = entry.get("board")
                t_meta = dict(entry.get("active_target") or {})
                c_obj: dict[str, Any] = {
                    "slot": slot_idx,
                    "target": t_meta,
                    "round": 1,
                    "workers": {},
                    "live_lemmas_verified": 0,
                    "relay_messages": [],
                    "lifeline_used": False,
                    "critic_stats": {},
                }
                if isinstance(board, SharedProofBlackboard):
                    with board.lock:
                        c_obj["round"] = int(board.round_num)
                        c_obj["workers"] = {k: dict(v) for k, v in board.worker_states.items()}
                        c_obj["live_lemmas_verified"] = len(board.verified_lemmas)
                        c_obj["relay_messages"] = list(board.relay_messages[-12:])
                        c_obj["lifeline_used"] = bool(board.lifeline_notes)
                        c_obj["critic_stats"] = dict(board.critic_stats)
                active_clusters.append(c_obj)
            base["active"] = True
            base["active_clusters"] = active_clusters
            base["active_cluster_count"] = len(active_clusters)
            primary = active_clusters[0]
            base["active_target"] = primary["target"]
            base["round"] = primary["round"]
            base["workers"] = primary["workers"]
            base["live_lemmas_verified"] = sum(int(c["live_lemmas_verified"]) for c in active_clusters)
            base["relay_messages"] = primary["relay_messages"]
            base["lifeline_used"] = any(c["lifeline_used"] for c in active_clusters)
            base["critic_stats"] = primary["critic_stats"]
        else:
            # Never show stale active=True left in SQLite after a restart
            base["active"] = False
            base["active_target"] = None
            base["active_clusters"] = []
            base["active_cluster_count"] = 0
    return base


def _save_cluster_status(store: ExperienceStore, payload: dict[str, Any]) -> None:
    payload["updated_at"] = round(time.time(), 2)
    try:
        store.set_app_setting("proof_cluster_status", payload)
    except Exception:
        pass


@dataclass
class SharedProofBlackboard:
    """Thread-safe shared workspace coordinating 4 workers with two-way help & live relay."""

    target_id: int
    title: str
    lean_target: str
    stop_event: threading.Event = field(default_factory=threading.Event)
    lemma_event: threading.Event = field(default_factory=threading.Event)
    help_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    round_num: int = 1
    verified_lemmas: list[dict[str, Any]] = field(default_factory=list)
    failed_tactics: list[tuple[str, str]] = field(default_factory=list)
    help_requests: list[dict[str, Any]] = field(default_factory=list)
    relay_messages: list[dict[str, Any]] = field(default_factory=list)
    lifeline_notes: list[str] = field(default_factory=list)
    worker_states: dict[str, dict[str, Any]] = field(default_factory=dict)
    critic_stats: dict[str, int] = field(
        default_factory=lambda: {
            "subgoals_passed": 0,
            "subgoals_rejected": 0,
            "proofs_passed": 0,
            "proofs_rejected": 0,
            "bridges_passed": 0,
            "bridges_rejected": 0,
        }
    )
    falsifier_warning: str = ""
    winning_worker: str = ""
    winning_result: LeanProveResult | None = None

    def bump_critic(self, key: str, delta: int = 1) -> None:
        with self.lock:
            self.critic_stats[key] = int(self.critic_stats.get(key, 0)) + int(delta)

    def log_relay(self, sender: str, recipient: str, kind: str, text: str) -> None:
        with self.lock:
            self.relay_messages.append(
                {
                    "from": sender,
                    "to": recipient,
                    "kind": kind,
                    "text": str(text)[:180],
                    "round": int(self.round_num),
                    "ts": round(time.time(), 2),
                }
            )
            if len(self.relay_messages) > 30:
                self.relay_messages = self.relay_messages[-30:]

    def set_worker(self, wid: str, role: str, state: str, detail: str = "") -> None:
        with self.lock:
            self.worker_states[wid] = {
                "role": role,
                "state": state,
                "detail": str(detail)[:160],
                "ts": round(time.time(), 2),
            }

    def post_verified_lemma(
        self,
        wid: str,
        title: str,
        lean_target: str,
        tactic: str,
        full_code: str,
        *,
        for_worker: str = "ALL",
    ) -> None:
        with self.lock:
            # Avoid duplicate lemma names/code
            norm_code = (full_code or "").strip()
            if any((lm.get("full_code") or "").strip() == norm_code for lm in self.verified_lemmas):
                return
            m_name = re.search(r"\b(?:lemma|theorem)\s+([A-Za-z_][A-Za-z0-9_']*)", norm_code or lean_target)
            lname = m_name.group(1) if m_name else f"cluster_{self.target_id}_lm_{len(self.verified_lemmas) + 1}"
            self.verified_lemmas.append(
                {
                    "worker": wid,
                    "name": lname,
                    "title": title,
                    "lean_target": lean_target,
                    "tactic": tactic,
                    "full_code": norm_code,
                    "round": int(self.round_num),
                }
            )
            self.lemma_event.set()
        self.log_relay(wid, for_worker, "lemma", f"Verified `{lname}` ({title}) via `{tactic}` -> injected into .lean!")

    def post_help_request(
        self,
        wid: str,
        error_summary: str,
        *,
        lean_subgoal: str | None = None,
        title: str = "Residual Subgoal",
    ) -> None:
        err_clean = str(error_summary or "").strip()
        if not err_clean and not lean_subgoal:
            return
        with self.lock:
            # Avoid duplicate requests for identical subgoal/error
            if lean_subgoal and any(hr.get("lean_subgoal") == lean_subgoal for hr in self.help_requests):
                return
            self.help_requests.append(
                {
                    "id": len(self.help_requests) + 1,
                    "from_worker": wid,
                    "title": title[:60],
                    "error": err_clean[:240],
                    "lean_subgoal": lean_subgoal,
                    "claimed_by": None,
                    "resolved": False,
                    "round": int(self.round_num),
                }
            )
            self.help_event.set()
        msg = f"Need help on `{title}`" if lean_subgoal else f"Hit Lean barrier: {_clean_lean_detail(err_clean, 'tactic rejected')[:90]}"
        self.log_relay(wid, "W2/W3", "help_req", msg)

    def claim_next_help_request(self, wid: str) -> dict[str, Any] | None:
        """Claim an unclaimed teammate help request that has an executable Lean subgoal."""
        with self.lock:
            for hr in self.help_requests:
                if hr.get("claimed_by") is None and not hr.get("resolved") and hr.get("lean_subgoal"):
                    hr["claimed_by"] = wid
                    return dict(hr)
        return None

    def resolve_help_request(self, req_id: int, wid: str, ok: bool) -> None:
        with self.lock:
            for hr in self.help_requests:
                if hr.get("id") == req_id:
                    hr["resolved"] = bool(ok)
                    break

    def post_failed_tactics(self, rejected: Sequence[tuple[str, str]], wid: str = "") -> None:
        if not rejected:
            return
        added = 0
        with self.lock:
            seen = {t for t, _ in self.failed_tactics}
            for tac, err in rejected[:6]:
                ts = str(tac or "").strip()
                if ts and ts not in seen:
                    seen.add(ts)
                    self.failed_tactics.append((ts[:120], str(err or "")[:140]))
                    added += 1
        if added and wid:
            self.log_relay(wid, "ALL", "avoid", f"Shared {added} dead-end tactic(s) so teammates skip them")

    def claim_victory(self, wid: str, res: LeanProveResult) -> bool:
        with self.lock:
            if self.winning_result is not None:
                return False
            self.winning_worker = wid
            self.winning_result = res
            self.stop_event.set()
            self.lemma_event.set()
            self.help_event.set()
            return True

    def snapshot_lemmas(self) -> list[dict[str, Any]]:
        with self.lock:
            return list(self.verified_lemmas)

    def snapshot_failed(self) -> list[tuple[str, str]]:
        with self.lock:
            return list(self.failed_tactics[:16])

    def snapshot_help_errors(self) -> list[str]:
        with self.lock:
            return [str(hr.get("error") or "") for hr in self.help_requests if hr.get("error")][:8]


def _get_ollama_base() -> str:
    raw = (os.environ.get("MATH_WHIZ_PROVER_URL") or os.environ.get("MATH_WHIZ_LLM_URL") or "http://127.0.0.1:11434/v1").strip().rstrip("/")
    if raw.endswith("/v1"):
        raw = raw[:-3]
    return raw


def _call_decomposer_llm(model: str, system_prompt: str, user_prompt: str, timeout_s: float = 35.0) -> dict[str, Any] | None:
    base = _get_ollama_base()
    payload = json.dumps(
        {
            "model": model,
            "stream": False,
            "format": "json",
            "think": False,
            "keep_alive": "24h",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": 0.25, "num_predict": 700},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        txt = str(((data.get("message") or {}).get("content")) or "").strip()
        if "</think>" in txt:
            txt = txt.split("</think>", 1)[1].strip()
        m = re.search(r"\{[\s\S]*\}", txt)
        if m:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
    except Exception:
        return None
    return None


def _normalize_subgoal_lean_target(raw_stmt: str, imports: Sequence[str], fallback_name: str) -> str | None:
    s = (raw_stmt or "").strip().strip("`").strip()
    if not s:
        return None
    # Strip any trailing `:= by ...` (including `:= by sorry`) BEFORE checking for forbidden keywords
    s = re.sub(r":=\s*by[\s\S]*$", ":= by", s).strip()
    if "axiom" in s.lower() or "sorry" in s.lower():
        return None
    if not re.search(r"\b(?:theorem|lemma)\s+[A-Za-z_]", s):
        if ":" in s and not s.lower().startswith("import "):
            s = f"lemma {fallback_name} {s}"
        else:
            return None
    if not s.endswith(":= by"):
        if ":=" in s:
            s = s.split(":=", 1)[0].strip() + " := by"
        else:
            s = s + " := by"
    s = re.sub(r"\b(theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)", rf"lemma {fallback_name}", s, count=1)
    imp_lines = [ln for ln in imports if ln.strip()] or ["import Mathlib"]
    if any(ln.strip().startswith("import ") for ln in s.splitlines()):
        return s
    return "\n".join(imp_lines) + "\n\n" + s


def build_enriched_lean_target(base_lean_target: str, verified_lemmas: Sequence[dict[str, Any]]) -> str:
    """Inject verified, sorry-free helper lemmas directly into the `.lean` file above the main theorem.

    Because `lean_prover._split_imports_and_header` preserves declarations before the final
    `theorem`, both W1 and W4 can literally call these helper lemmas inside Lean 4 tactics!
    """
    if not verified_lemmas:
        return base_lean_target

    base_imports, base_header, _ = _split_imports_and_header(base_lean_target)
    merged_imports: list[str] = list(base_imports)
    helper_blocks: list[str] = []
    seen_names: set[str] = set()

    for idx, lm in enumerate(verified_lemmas, start=1):
        code = str(lm.get("full_code") or "").strip()
        if not code or "sorry" in code.lower() or "axiom" in code.lower():
            continue
        body_lines: list[str] = []
        for ln in code.splitlines():
            s = ln.strip()
            if s.startswith("import "):
                if s not in merged_imports:
                    merged_imports.append(s)
            else:
                body_lines.append(ln)
        body = "\n".join(body_lines).strip()
        if not body or not re.search(r"\b(?:lemma|theorem)\s+[A-Za-z_]", body):
            continue
        # Ensure unique `private lemma` name so it never collides with Mathlib or sibling lemmas
        m_n = re.search(r"\b(?:private\s+)?(?:lemma|theorem)\s+([A-Za-z_][A-Za-z0-9_']*)", body)
        lname = m_n.group(1) if m_n else f"cluster_helper_{idx}"
        if lname in seen_names:
            lname = f"{lname}_{idx}"
        seen_names.add(lname)
        body = re.sub(
            r"\b(?:private\s+)?(?:lemma|theorem)\s+([A-Za-z_][A-Za-z0-9_']*)",
            f"private lemma {lname}",
            body,
            count=1,
        )
        helper_blocks.append(body)

    if not helper_blocks:
        return base_lean_target

    helpers_joined = "\n\n".join(helper_blocks)
    # Place self-contained helper lemmas before `section` (if present) or directly before main theorem
    if re.search(r"^\s*section\b", base_header, flags=re.MULTILINE):
        enriched_body = helpers_joined + "\n\n" + base_header
    else:
        enriched_body = helpers_joined + "\n\n" + base_header
    return "\n".join(merged_imports) + "\n\n" + enriched_body


def extract_residual_subgoal_lean(
    base_lean_target: str,
    error_summary: str,
    *,
    target_id: int,
    seq_idx: int = 1,
) -> tuple[str | None, str]:
    """Parse a Lean 4 `unsolved goals` trace (`x y : T ... ⊢ G`) into a standalone helper lemma."""
    err = str(error_summary or "")
    if "⊢" not in err:
        return None, ""
    imports, _hdr, _thm = _split_imports_and_header(base_lean_target)
    # Grab the block right before and after the first `⊢`
    lines = [ln.rstrip() for ln in err.splitlines()]
    turnstile_i = -1
    for i, ln in enumerate(lines):
        if "⊢" in ln:
            turnstile_i = i
            break
    if turnstile_i < 0:
        return None, ""

    goal_expr = lines[turnstile_i].split("⊢", 1)[1].strip()
    if not goal_expr or len(goal_expr) > 220 or "sorry" in goal_expr.lower():
        return None, ""

    binders: list[str] = []
    for ln in lines[max(0, turnstile_i - 8) : turnstile_i]:
        s = ln.strip()
        if not s or s.startswith(("case ", "unsolved", "error", "warning")):
            continue
        # Match simple Lean local context bindings like `a b : ℝ` or `h : 0 < x`
        if ":" in s and not s.startswith(("import ", "--")):
            lhs_b, rhs_b = s.split(":", 1)
            lhs_b = lhs_b.strip()
            rhs_b = rhs_b.strip()
            if lhs_b and rhs_b and re.fullmatch(r"[A-Za-z0-9_'\s]+", lhs_b) and len(rhs_b) <= 80:
                binders.append(f"({lhs_b} : {rhs_b})")

    binder_str = (" " + " ".join(binders)) if binders else ""
    raw_lemma = f"lemma cluster_{target_id}_help_{seq_idx}{binder_str} : {goal_expr} := by"
    norm = _normalize_subgoal_lean_target(raw_lemma, imports, f"cluster_{target_id}_help_{seq_idx}")
    return norm, f"Residual goal: {goal_expr[:50]}"


def decompose_theorem_into_subgoals(
    item: dict[str, Any],
    *,
    llm_fn: Callable[[str, str, str], dict[str, Any] | None] | None = None,
    rival_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ask CodeBot 3.0 (or ScienceBot Mk8 for physics) to split a theorem into 2 helper lemmas + 2 distinct strategies."""
    lean_target = str(item.get("lean_target") or "").strip()
    imports, _header, thm_name = _split_imports_and_header(lean_target)
    track = str(item.get("track") or "").lower()
    is_phys = "phys" in track or "spacetime" in str(item.get("title") or "").lower()
    model = (
        os.environ.get("MATH_WHIZ_RESEARCHER_MODEL", "sciencebot-mk8-8b")
        if is_phys
        else (
            os.environ.get("MATH_WHIZ_AUDIT_MODEL")
            or os.environ.get("MATH_WHIZ_CODEBOT_MODEL")
            or "codebot-3.0-8b"
        )
    ).strip()

    rp = rival_profile or {}
    bias_line = str(rp.get("decomposer_bias") or "").strip()
    sys_prompt = (
        "You are a Lean 4 / Mathlib Proof Architect coordinating a 4-worker proving cluster. "
        "Given a Lean 4 theorem header, decompose it into 2 genuinely useful, self-contained helper Lean 4 `lemma` headers "
        "(using the SAME variable types & hypotheses needed) plus 2 distinct proof strategies (Strategy A: primary approach; "
        "Strategy B: contrasting backup approach). "
        + (f"{bias_line} " if bias_line else "")
        + "Return strict JSON ONLY."
    )
    user_prompt = (
        f"Title: {item.get('title', thm_name)}\n"
        f"Track: {item.get('track', 'open')}\n"
        f"Lean 4 Target:\n{lean_target[:1200]}\n\n"
        'Return JSON ONLY: {"subgoal_a": {"title": "short name", "lean_header": "lemma sub_a ... := by"}, '
        '"subgoal_b": {"title": "short name", "lean_header": "lemma sub_b ... := by"}, '
        '"strategy_a_hints": ["concrete Lean 4 Mathlib tactic/lemma hint 1"], '
        '"strategy_b_hints": ["concrete alternative Lean 4 tactic/lemma hint 2"]}'
    )
    caller = llm_fn or _call_decomposer_llm
    parsed = caller(model, sys_prompt, user_prompt) or {}
    fallback_model = (
        os.environ.get("MATH_WHIZ_AUDIT_MODEL")
        or os.environ.get("MATH_WHIZ_CODEBOT_MODEL")
        or "codebot-3.0-8b"
    ).strip()
    if not parsed and llm_fn is None and fallback_model and fallback_model != model:
        parsed = caller(fallback_model, sys_prompt, user_prompt) or {}
        if parsed:
            model = fallback_model

    tid = int(item.get("id") or 0)
    sub_a_raw = (parsed.get("subgoal_a") or {}) if isinstance(parsed.get("subgoal_a"), dict) else {}
    sub_b_raw = (parsed.get("subgoal_b") or {}) if isinstance(parsed.get("subgoal_b"), dict) else {}

    sub_a_target = _normalize_subgoal_lean_target(
        str(sub_a_raw.get("lean_header") or ""), imports, f"cluster_{tid}_sub_a"
    )
    sub_b_target = _normalize_subgoal_lean_target(
        str(sub_b_raw.get("lean_header") or ""), imports, f"cluster_{tid}_sub_b"
    )

    strat_a = [str(x).strip() for x in (parsed.get("strategy_a_hints") or []) if str(x).strip()][:3]
    strat_b = [str(x).strip() for x in (parsed.get("strategy_b_hints") or []) if str(x).strip()][:3]
    if not strat_a:
        strat_a = [str(rp.get("strategy_a") or "Direct algebraic / inequality search (ring_nf, nlinarith, positivity, field_simp, omega)")]
    if not strat_b:
        strat_b = [str(rp.get("strategy_b") or "Alternative strategy: split cases (by_cases / rcases), rewrite via calc chain, or by_contra + nlinarith")]

    return {
        "decomposer_model": model,
        "subgoal_a": {"title": str(sub_a_raw.get("title") or "Subgoal Lemma A")[:60], "lean_target": sub_a_target},
        "subgoal_b": {"title": str(sub_b_raw.get("title") or "Subgoal Lemma B")[:60], "lean_target": sub_b_target},
        "strategy_a_hints": strat_a,
        "strategy_b_hints": strat_b,
    }


def call_specialist_lifeline(
    item: dict[str, Any],
    board: SharedProofBlackboard,
    *,
    llm_fn: Callable[[str, str, str], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Ask ScienceBot Mk8 (intuition) + CodeBot 3.0 (Lean 4 repair) for Round-2 bridge lemmas & tactic fixes."""
    lean_target = str(item.get("lean_target") or "").strip()
    imports, _hdr, thm_name = _split_imports_and_header(lean_target)
    tid = int(item.get("id") or 0)
    caller = llm_fn or _call_decomposer_llm

    lemmas = board.snapshot_lemmas()
    failed = board.snapshot_failed()
    help_errs = board.snapshot_help_errors()

    lemmas_txt = "\n".join(f"- {lm['name']} ({lm['title']}): {lm['lean_target']}" for lm in lemmas) or "None yet"
    failed_txt = "\n".join(f"- `{t}` -> {e}" for t, e in failed[:8]) or "None"
    errs_txt = "\n".join(f"- {e}" for e in help_errs[:5]) or "General tactic search exhausted"

    # 1. ScienceBot Mk8 mathematical/structural intuition (fast JSON)
    sci_model = os.environ.get("MATH_WHIZ_RESEARCHER_MODEL", "sciencebot-mk8-8b").strip()
    sci_parsed = caller(
        sci_model,
        "You are ScienceBot Mk8 acting as a Mathematical Lifeline for a stuck 4-worker Lean 4 cluster. "
        "Diagnose the mathematical/structural barrier and suggest 1 key algebraic/analytic identity or substitution. Return JSON ONLY.",
        f"Theorem: {item.get('title', thm_name)}\nLean target:\n{lean_target[:900]}\n"
        f"Already proved helper lemmas:\n{lemmas_txt}\n"
        f"Round-1 compiler barriers:\n{errs_txt}\n\n"
        'Return JSON ONLY: {"insight": "1-sentence key mathematical identity/substitution", "hint": "concrete proof plan"}',
    ) or {}
    sci_insight = str(sci_parsed.get("insight") or "").strip()
    sci_hint = str(sci_parsed.get("hint") or "").strip()

    # 2. CodeBot 3.0 Lean 4 compiler repair & Round-2 bridge lemma synthesis
    code_model = (
        os.environ.get("MATH_WHIZ_AUDIT_MODEL")
        or os.environ.get("MATH_WHIZ_CODEBOT_MODEL")
        or "codebot-3.0-8b"
    ).strip()
    code_parsed = caller(
        code_model,
        "You are CodeBot 3.0, an expert Lean 4 / Mathlib repair architect helping a 4-worker proving cluster in Round 2. "
        "Given the exact Round-1 Lean compiler errors and ScienceBot's mathematical insight, output 1-2 concrete missing "
        "helper Lean 4 `lemma` headers plus repaired Round-2 tactic strategies that invoke any existing helper lemmas. Return JSON ONLY.",
        f"Theorem: {item.get('title', thm_name)}\nLean target:\n{lean_target[:1000]}\n"
        f"Existing verified private lemmas already injected in the file:\n{lemmas_txt}\n"
        f"Failed tactics to AVOID:\n{failed_txt}\n"
        f"Lean 4 errors from Round 1:\n{errs_txt}\n"
        f"ScienceBot Mk8 mathematical insight: {sci_insight or 'Find a tighter intermediate bound or rewrite'}\n\n"
        'Return JSON ONLY: {"bridge_a": {"title": "short name", "lean_header": "lemma r2_a ... := by"}, '
        '"bridge_b": {"title": "short name", "lean_header": "lemma r2_b ... := by"}, '
        '"r2_strategy_a": ["repaired tactic plan A referencing injected private lemmas"], '
        '"r2_strategy_b": ["repaired tactic plan B referencing injected private lemmas"]}',
    ) or {}

    ba_raw = (code_parsed.get("bridge_a") or {}) if isinstance(code_parsed.get("bridge_a"), dict) else {}
    bb_raw = (code_parsed.get("bridge_b") or {}) if isinstance(code_parsed.get("bridge_b"), dict) else {}
    ba_t = _normalize_subgoal_lean_target(str(ba_raw.get("lean_header") or ""), imports, f"cluster_{tid}_r2_a")
    bb_t = _normalize_subgoal_lean_target(str(bb_raw.get("lean_header") or ""), imports, f"cluster_{tid}_r2_b")

    r2_a = [str(x).strip() for x in (code_parsed.get("r2_strategy_a") or []) if str(x).strip()][:3]
    r2_b = [str(x).strip() for x in (code_parsed.get("r2_strategy_b") or []) if str(x).strip()][:3]
    if sci_hint:
        r2_a.insert(0, f"ScienceBot Mk8 insight: {sci_hint}")
    if sci_insight:
        r2_b.insert(0, f"ScienceBot Mk8 identity: {sci_insight}")

    return {
        "sci_model": sci_model,
        "code_model": code_model,
        "sci_insight": sci_insight,
        "bridge_a": {"title": str(ba_raw.get("title") or "Lifeline Bridge A")[:60], "lean_target": ba_t},
        "bridge_b": {"title": str(bb_raw.get("title") or "Lifeline Bridge B")[:60], "lean_target": bb_t},
        "r2_strategy_a": r2_a or ["Use injected private helper lemmas with have/linarith/nlinarith/simp"],
        "r2_strategy_b": r2_b or ["Use injected private helper lemmas via calc / rcases / by_contra / field_simp"],
    }


def _persist_verified_lemmas_as_bridges(
    store: ExperienceStore,
    parent_item: dict[str, Any],
    lemmas: Sequence[dict[str, Any]],
    *,
    board: SharedProofBlackboard | None = None,
) -> int:
    """Save Critic-approved helper lemmas as PROVED stepping-stone bridges in SQLite (syncable to 2nd PC)."""
    tid = int(parent_item["id"])
    parent_lean = str(parent_item.get("lean_target") or "")
    track = str(parent_item.get("track") or "open")
    domain = str(parent_item.get("domain") or track)
    saved = 0
    for lm in lemmas:
        verdict = critic_audit_bridge_lemma(parent_lean, lm)
        if not verdict["ok"]:
            if board is not None:
                board.bump_critic("bridges_rejected")
                board.log_relay("Critic", str(lm.get("worker") or "W"), "critic_reject", f"Blocked DB bridge `{lm.get('name', 'lemma')}`: {verdict['reason']}")
            continue
        if board is not None:
            board.bump_critic("bridges_passed")
        code = str(lm.get("full_code") or "").strip()
        sig = "cluster_bridge_" + hashlib.sha256(f"{tid}:{lm.get('name')}:{lm.get('lean_target')}".encode("utf-8")).hexdigest()[:16]
        try:
            bid = store.enqueue_stage8_target(
                signature=sig,
                title=f"Bridge [{lm.get('worker', 'W')}]: {str(lm.get('title') or lm.get('name'))[:48]}",
                track=track,
                domain=domain,
                difficulty=max(1, int(parent_item.get("difficulty") or 2) - 1),
                statement=str(lm.get("lean_target") or "")[:360],
                lean_target=str(lm.get("lean_target") or code),
                is_external_open=False,
                source=f"stage8_bridge:{tid}",
            )
            store.update_stage8_target(
                bid,
                status="PROVED",
                proof_code=code,
                winning_tactic=f"4W-Helper[{lm.get('worker', 'W')}]:{lm.get('tactic', 'tactic')}"[:120],
                error_summary="",
            )
            saved += 1
        except Exception:
            pass
    return saved


_CRITIC_FORBIDDEN_RE = re.compile(
    r"\b(?:sorry|admit|axiom|native_decide|unsafe|implemented_by|opaque)\b|^\s*(?:macro|elab)\s+",
    flags=re.IGNORECASE | re.MULTILINE,
)
_CRITIC_STOPWORDS = frozenset(
    {
        "import", "mathlib", "tactic", "theorem", "lemma", "private", "open", "section", "end",
        "variable", "by", "prop", "type", "real", "nat", "int", "rat", "bool", "set", "finset",
        "show", "have", "from", "where", "with", "let", "in", "fun", "forall", "exists",
    }
)


def _strip_lean_comments(code: str) -> str:
    no_blk = re.sub(r"/-.*?-/", "", code or "", flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_blk)


def _extract_last_decl_header(lean_code: str) -> tuple[str, str]:
    """Return `(decl_name, normalized_header_before_by)` for the final theorem/lemma."""
    clean = _strip_lean_comments(lean_code)
    # Strip leading import lines and normalize common no-space calls identically to lean_prover
    body_lines = [ln for ln in clean.splitlines() if not ln.strip().startswith("import ")]
    body = "\n".join(body_lines)
    body = re.sub(r"\b(abs|Real\.exp|Real\.log|Real\.sin|Real\.cos|Real\.sqrt)\(", r"\1 (", body)
    m_last = None
    for m_cur in re.finditer(r"\b(?:private\s+)?(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)\b", body):
        m_last = m_cur
    if m_last is None:
        return "", ""
    tail = body[m_last.start() :]
    tail = re.sub(r":=\s*by\b.*$", "", tail, flags=re.DOTALL)
    tail = re.sub(r":=\s*sorry\s*$", "", tail)
    tail = re.sub(r":=.*$", "", tail, flags=re.DOTALL)
    tail = re.sub(r"^\s*private\s+", "", tail)
    norm = re.sub(r"\s+", " ", tail).strip()
    return m_last.group(1), norm


def _math_tokens(lean_text: str) -> set[str]:
    clean = _strip_lean_comments(lean_text)
    body = "\n".join(ln for ln in clean.splitlines() if not ln.strip().startswith("import "))
    words = {w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z0-9_.']*", body) if w.lower() not in _CRITIC_STOPWORDS and len(w) >= 1}
    ops = set(re.findall(r"≤|≥|<|>|\^|\+|\*|/|∑|∫|‖|√|\|", body))
    return words | ops


def _split_top_level_op(expr: str, ops: tuple[str, ...]) -> tuple[str, str, str] | None:
    """Split `expr` on the first top-level operator in `ops` (ignoring nested (), [], {})."""
    depth = 0
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0:
            for op in ops:
                if expr.startswith(op, i):
                    # Avoid matching `=` inside `<=`, `>=`, `:=`, `!=`, `≠`, `==`
                    if op == "=" and ((i > 0 and expr[i - 1] in "<>:!=") or (i + 1 < n and expr[i + 1] == "=")):
                        continue
                    return expr[:i].strip(), op, expr[i + len(op) :].strip()
        i += 1
    return None


def _norm_math_expr(s: str) -> str:
    s2 = re.sub(r"\s+", " ", (s or "").strip())
    while s2.startswith("(") and s2.endswith(")"):
        # Strip redundant outer parens only if balanced
        depth = 0
        balanced = True
        for idx, ch in enumerate(s2):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s2) - 1:
                    balanced = False
                    break
        if balanced and depth == 0:
            s2 = s2[1:-1].strip()
        else:
            break
    return s2


def _is_trivial_goal(lean_header: str) -> bool:
    _, norm = _extract_last_decl_header(lean_header)
    if not norm or ":" not in norm:
        return True
    # Find FIRST top-level `:` (depth == 0) separating binders from conclusion
    # (binders like `(n : ℕ)` or `{x : ℝ}` are at depth >= 1; unparenthesized `∑ i : Fin n` comes after!)
    depth = 0
    col_i = -1
    for i, ch in enumerate(norm):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            col_i = i
            break
    if col_i < 0:
        return True
    binders = norm[:col_i].strip()
    conc = _norm_math_expr(norm[col_i + 1 :])
    if not conc or conc in ("True", "0 = 0", "1 = 1", "0 ≤ 0", "0 <= 0", "0 ≥ 0", "0 >= 0"):
        return True

    # 1. Reflexive tautology on ANY expression: `LHS = LHS`, `LHS ≤ LHS`, `LHS ≥ LHS`
    #    (e.g., `∑ i : Fin n, x i = ∑ i : Fin n, x i`)
    sp_rel = _split_top_level_op(conc, ("<=", ">=", "≤", "≥", "="))
    if sp_rel is not None:
        lhs, _op, rhs = sp_rel
        if lhs and _norm_math_expr(lhs) == _norm_math_expr(rhs):
            return True

    # 2. Hypothesis-projection tautology: `A ∧ B ∧ ... → B` or `(h : P) : P`
    sp_imp = _split_top_level_op(conc, ("→", "->"))
    if sp_imp is not None:
        ant, _op, conseq = sp_imp
        conseq_n = _norm_math_expr(conseq)
        # Split antecedent by ∧ / /\
        ant_parts = [_norm_math_expr(p) for p in re.split(r"∧|/\\", ant)]
        if conseq_n and conseq_n in ant_parts:
            return True
        # Also check if conclusion after → is itself reflexive (`A → X = X`)
        sp_c = _split_top_level_op(conseq_n, ("<=", ">=", "≤", "≥", "="))
        if sp_c is not None and sp_c[0] and _norm_math_expr(sp_c[0]) == _norm_math_expr(sp_c[2]):
            return True

    # 3. Direct binder-copy tautology: `(h : P) : P`
    for bm in re.finditer(r"\([^():]+:\s*([^()]+)\)", binders):
        if _norm_math_expr(bm.group(1)) == conc:
            return True

    return False


def critic_audit_subgoal(
    main_lean_target: str,
    subgoal_lean_target: str | None,
    title: str = "Subgoal",
    *,
    run_falsifier: bool = True,
) -> dict[str, Any]:
    """Stage 1 Pre-Flight Critic: catch false, cheat-tainted, trivial, or off-topic subgoals in <0.5s."""
    if not subgoal_lean_target or not subgoal_lean_target.strip():
        return {"ok": False, "reason": "Empty subgoal header", "stage": "pre_flight"}
    clean = _strip_lean_comments(subgoal_lean_target)
    m_forb = _CRITIC_FORBIDDEN_RE.search(clean)
    if m_forb:
        return {"ok": False, "reason": f"Forbidden construct `{m_forb.group(0).strip()}` in subgoal", "stage": "pre_flight"}
    if _is_trivial_goal(subgoal_lean_target):
        return {"ok": False, "reason": f"Trivial/degenerate tautology in `{title}`", "stage": "pre_flight"}

    main_toks = _math_tokens(main_lean_target)
    sub_toks = _math_tokens(subgoal_lean_target)
    if main_toks and not (main_toks & sub_toks):
        return {"ok": False, "reason": f"Off-topic subgoal `{title}` (zero symbol overlap with target)", "stage": "pre_flight"}

    if run_falsifier:
        try:
            from math_whiz.stage8_researcher import passes_numerical_falsifier
            ok_num, reason_num = passes_numerical_falsifier(
                subgoal_lean_target, trials=12, seed=91, allow_lean_typecheck=False
            )
            r_low = str(reason_num or "").lower()
            if not ok_num and any(tok in r_low for tok in ("counterexample", "violated", "indefinite quadratic", "trivial constant")):
                return {"ok": False, "reason": f"Subgoal falsified: {str(reason_num)[:110]}", "stage": "pre_flight"}
        except Exception:
            pass

    return {"ok": True, "reason": "Pre-flight Critic PASS (sound, non-trivial, on-topic)", "stage": "pre_flight"}


def critic_audit_winning_proof(
    original_lean_target: str,
    full_lean_code: str,
    *,
    verify_lean_fn: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Stage 2 Post-Proof Integrity Critic: hard cheat guard + statement-lock + optional clean Lean compile."""
    code = str(full_lean_code or "").strip()
    if not code:
        return {"ok": False, "reason": "Empty winning proof code", "stage": "post_proof"}
    clean = _strip_lean_comments(code)
    m_forb = _CRITIC_FORBIDDEN_RE.search(clean)
    if m_forb:
        return {"ok": False, "reason": f"Cheat detected: `{m_forb.group(0).strip()}` forbidden", "stage": "post_proof"}

    orig_name, orig_hdr = _extract_last_decl_header(original_lean_target)
    got_name, got_hdr = _extract_last_decl_header(code)
    if orig_hdr and got_hdr != orig_hdr:
        return {
            "ok": False,
            "reason": f"Statement drift detected! Expected `{orig_name}` header verbatim, got `{got_name}`",
            "stage": "post_proof",
        }

    # Ensure there is a non-empty tactic proof after the final `:= by`
    parts = re.split(r":=\s*by\b", clean)
    if len(parts) < 2 or not parts[-1].strip():
        return {"ok": False, "reason": "Missing proof tactics after `:= by`", "stage": "post_proof"}

    if verify_lean_fn is not None:
        try:
            vres = verify_lean_fn(code)
            if not (getattr(vres, "ok", False) and getattr(vres, "sorry_free", False)):
                err_s = _clean_lean_detail(getattr(vres, "error_summary", None), "independent Lean check failed")
                return {"ok": False, "reason": f"Independent Lean audit failed: {err_s}", "stage": "post_proof"}
        except Exception as exc:
            return {"ok": False, "reason": f"Independent Lean audit error: {exc}", "stage": "post_proof"}

    return {"ok": True, "reason": "Post-proof Critic PASS (cheat-free & statement-locked)", "stage": "post_proof"}


def critic_audit_bridge_lemma(main_lean_target: str, lemma_dict: dict[str, Any]) -> dict[str, Any]:
    """Stage 3 Bridge-Utility Critic: gate helper lemmas before saving to SQLite / syncing to 2nd PC."""
    code = str(lemma_dict.get("full_code") or "").strip()
    target = str(lemma_dict.get("lean_target") or code)
    if not code:
        return {"ok": False, "reason": "Empty helper lemma code", "stage": "bridge"}
    clean = _strip_lean_comments(code)
    m_forb = _CRITIC_FORBIDDEN_RE.search(clean)
    if m_forb:
        return {"ok": False, "reason": f"Helper lemma contains `{m_forb.group(0).strip()}`", "stage": "bridge"}
    if _is_trivial_goal(target):
        return {"ok": False, "reason": "Helper lemma is a trivial tautology", "stage": "bridge"}
    # Block bare 1-line trivial tactics (`rfl`, `trivial`, `simp_all`, `assumption`, `decide`) from polluting stage8_queue
    tactic_parts = re.split(r":=\s*by\b", clean)
    if len(tactic_parts) >= 2:
        t_lines = [ln.strip() for ln in tactic_parts[-1].splitlines() if ln.strip()]
        if len(t_lines) == 1 and t_lines[0] in ("rfl", "trivial", "assumption", "simp_all", "decide", "tauto", "exact rfl"):
            return {"ok": False, "reason": f"Helper lemma is a 1-line trivial `{t_lines[0]}` step", "stage": "bridge"}
    main_toks = _math_tokens(main_lean_target)
    sub_toks = _math_tokens(target)
    if main_toks and not (main_toks & sub_toks):
        return {"ok": False, "reason": "Helper lemma has no mathematical overlap with parent theorem", "stage": "bridge"}
    return {"ok": True, "reason": "Bridge Critic PASS", "stage": "bridge"}


def _clean_lean_detail(raw: str | None, fallback: str = "Tactic search exhausted") -> str:
    txt = str(raw or "").strip()
    if not txt:
        return fallback
    txt = re.sub(r"<stdin>:\d+:\d+:\s*error:\s*", "", txt, flags=re.IGNORECASE).strip()
    first_ln = txt.splitlines()[0].strip() if txt.splitlines() else txt
    return (first_ln or fallback)[:110]


def run_cooperative_4worker_proof(
    db_path: Path,
    item: dict[str, Any],
    *,
    timeout_s: float = 35.0,
    overall_budget_s: float = 160.0,
    prove_fn: Callable[..., LeanProveResult] | None = None,
    decompose_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    lifeline_fn: Callable[[dict[str, Any], SharedProofBlackboard], dict[str, Any]] | None = None,
    enable_round2_relay: bool = True,
) -> dict[str, Any]:
    """Deploy a 2-round cooperative 4-worker cluster with live lemma injection & teammate help desk."""
    from math_whiz.notifier import notify_if_stage8_money_worthy
    from math_whiz.stage7_frontier import submit_stage8_open_conjecture
    from math_whiz.stage8_curriculum import synthesize_stage8_bridge_lemmas

    t0 = time.perf_counter()
    main_store = ExperienceStore(db_path)
    tid = int(item["id"])
    title = str(item.get("title") or f"Theorem #{tid}")
    track = str(item.get("track") or "open")
    lean_target = str(item.get("lean_target") or "")
    prior_status = str(item.get("status") or "QUEUED")

    if prove_fn is None and not bool(get_lean_status().get("mathlib_available")):
        return {
            "id": tid,
            "title": title,
            "track": track,
            "status": "SKIPPED_NO_LEAN",
            "proved": False,
            "cluster_mode": True,
        }

    # Load prior rejected tactics & already-proved child bridges (including ones from previous runs / 2nd PC!)
    prior_rejected_list: list[tuple[str, str]] = []
    err_prev = str(item.get("error_summary") or "")
    for m_av in re.finditer(r"Avoid `([^`]+)`\s*\(([^)]*)\)", err_prev):
        prior_rejected_list.append((m_av.group(1), m_av.group(2)))

    board = SharedProofBlackboard(target_id=tid, title=title, lean_target=lean_target)
    board.post_failed_tactics(prior_rejected_list)

    base_bridge_hints: list[str] = []
    for br in main_store.list_proved_child_bridges(tid, limit=4):
        b_stmt = str(br.get("statement") or br.get("lean_target") or "").strip()
        b_tac = str(br.get("winning_tactic") or "").strip()
        b_code = str(br.get("proof_code") or "").strip()
        if b_code and "sorry" not in b_code.lower():
            board.post_verified_lemma("DB-Bridge", str(br.get("title") or "saved_bridge"), b_stmt, b_tac or "saved", b_code, for_worker="ALL")
        elif b_stmt:
            base_bridge_hints.append(f"Helper [{br.get('title', 'bridge')}]: {b_stmt} (via {b_tac})")

    # Plan Round-1 decomposition (biased by this PC's Rival Fighting Style) + Stage-1 Pre-Flight Critic!
    rival_prof = get_rival_profile(main_store)
    plan = (
        decompose_fn(item)
        if decompose_fn is not None
        else decompose_theorem_into_subgoals(item, rival_profile=rival_prof)
    )
    for sub_key in ("subgoal_a", "subgoal_b"):
        sub_obj = plan.get(sub_key) or {}
        sub_t = sub_obj.get("lean_target")
        if sub_t:
            c_sub = critic_audit_subgoal(lean_target, sub_t, title=str(sub_obj.get("title") or sub_key))
            if c_sub["ok"]:
                board.bump_critic("subgoals_passed")
                board.log_relay("Critic", "W2/W3", "critic_pass", f"Pre-flight OK for `{sub_obj.get('title', sub_key)}`")
            else:
                board.bump_critic("subgoals_rejected")
                board.log_relay("Critic", "W2/W3", "critic_reject", f"Dropped bad {sub_key}: {c_sub['reason']}")
                sub_obj["lean_target"] = None
                sub_obj["critic_rejected"] = c_sub["reason"]

    board.set_worker("W1", "Direct Neural+Tactic", "STARTING", plan["strategy_a_hints"][0])
    board.set_worker("W2", "Subgoal Lemma A", "STARTING", plan["subgoal_a"]["title"])
    board.set_worker("W3", "Subgoal Lemma B + Scout", "STARTING", plan["subgoal_b"]["title"])
    board.set_worker("W4", "Recombiner Synthesizer", "WAITING_LEMMAS", "Waiting for verified helper lemmas")
    board.log_relay(plan["decomposer_model"], "ALL", "plan", f"Decomposed #{tid} for 4-worker cooperative attack")

    st_snapshot = get_proof_cluster_status(main_store)
    active_target_meta = {"id": tid, "title": title, "track": track, "decomposer": plan["decomposer_model"]}
    st_snapshot["active"] = True
    st_snapshot["active_target"] = active_target_meta
    st_snapshot["round"] = 1
    st_snapshot["workers"] = dict(board.worker_states)
    _save_cluster_status(main_store, st_snapshot)

    db_key = str(Path(db_path).resolve())
    with _ACTIVE_CLUSTER_LOCK:
        _ACTIVE_CLUSTER_LIVE.setdefault(db_key, {})[tid] = {
            "board": board,
            "active_target": active_target_meta,
            "started_at": time.time(),
        }

    prover = prove_fn or prove_lean_theorem
    help_seq = [0]
    independent_verify_fn = (
        (lambda code_s: verify_lean_proof(code_s, timeout_s=min(30.0, float(timeout_s))))
        if prove_fn is None
        else None
    )

    def _critic_verified_victory(wid: str, role_lbl: str, res: LeanProveResult, ok_detail: str) -> bool:
        """Stage-2 Post-Proof Integrity Critic gate before ANY worker is allowed to claim victory."""
        audit = critic_audit_winning_proof(
            lean_target,
            res.full_lean_code,
            verify_lean_fn=independent_verify_fn,
        )
        if not audit["ok"]:
            board.bump_critic("proofs_rejected")
            board.log_relay("Critic", wid, "critic_reject", f"Victory DENIED: {audit['reason']}")
            board.post_failed_tactics([(res.winning_tactic or res.winning_label or "claimed_proof", audit["reason"])], wid="Critic")
            board.set_worker(wid.split(":", 1)[0], role_lbl, "CRITIC_REJECTED", audit["reason"])
            return False
        board.bump_critic("proofs_passed")
        board.log_relay("Critic", wid, "critic_pass", f"Proof AUDITED & LOCKED ({audit['reason']})")
        won = board.claim_victory(wid, res)
        if won:
            board.set_worker(wid.split(":", 1)[0], role_lbl, "PROVED", ok_detail)
        return won

    def _post_barrier_and_help(wid: str, res: LeanProveResult | None) -> None:
        if res is None:
            return
        board.post_failed_tactics(res.rejected_tactics, wid=wid)
        err_s = str(res.error_summary or "")
        if not err_s and res.rejected_tactics:
            err_s = str(res.rejected_tactics[-1][1] or "")
        if err_s:
            help_seq[0] += 1
            sub_lean, sub_title = extract_residual_subgoal_lean(lean_target, err_s, target_id=tid, seq_idx=help_seq[0])
            board.post_help_request(wid, err_s, lean_subgoal=sub_lean, title=sub_title or "Compiler Barrier")

    def _try_help_teammate(wid: str, role_label: str) -> None:
        """If a teammate posted a stuck residual Lean subgoal, grab it, prove it, and hand it back!"""
        if board.stop_event.is_set():
            return
        req = board.claim_next_help_request(wid)
        if req is None or not req.get("lean_subgoal"):
            return
        from_w = str(req.get("from_worker") or "teammate")
        board.set_worker(wid, role_label, "HELPING", f"Solving {from_w}'s stuck subgoal: {req['title']}")
        board.log_relay(wid, from_w, "assist", f"Picked up stuck subgoal `{req['title']}`")
        w_store = ExperienceStore(db_path)
        h_res = prover(
            str(req["lean_subgoal"]),
            store=w_store,
            timeout_s=min(22.0, float(timeout_s)),
            overall_budget_s=min(30.0, overall_budget_s * 0.28),
            record_memory=False,
            _depth=1,
            check_falsifier=False,
        )
        board.resolve_help_request(int(req["id"]), wid, h_res.proved)
        if h_res.proved:
            board.post_verified_lemma(
                wid,
                req["title"],
                str(req["lean_subgoal"]),
                h_res.winning_label or "tactic",
                h_res.full_lean_code,
                for_worker=from_w,
            )
            board.set_worker(wid, role_label, "VERIFIED_LEMMA", f"Solved {from_w}'s subgoal `{req['title']}`!")

    def _make_lemma_hints(lemmas: Sequence[dict[str, Any]]) -> list[str]:
        return [
            f"INJECTED PRIVATE LEMMA `{lm['name']}` ({lm['worker']} · {lm['title']}): already defined right above the theorem! Call `{lm['name']}` directly in tactics (e.g. `linarith [{lm['name']} ...]`, `have h := {lm['name']} ...`). Statement: {lm['lean_target']}"
            for lm in lemmas
        ]

    # --- ROUND 1 WORKERS ---
    def _r1_w1_direct() -> tuple[str, LeanProveResult | None]:
        board.set_worker("W1", "Direct Neural+Tactic", "PROVING", "R1: FourMindBrain + Pass-1/2 direct search")
        w_store = ExperienceStore(db_path)
        init_lemmas = board.snapshot_lemmas()
        target_for_w1 = build_enriched_lean_target(lean_target, init_lemmas)
        res = prover(
            target_for_w1,
            store=w_store,
            timeout_s=float(timeout_s),
            overall_budget_s=max(32.0, overall_budget_s * 0.36),
            record_memory=True,
            prior_rejected=board.snapshot_failed(),
            extra_hints=_make_lemma_hints(init_lemmas) + base_bridge_hints + plan["strategy_a_hints"],
        )
        if res.proved and _critic_verified_victory("W1:DirectNeural", "Direct Neural+Tactic", res, res.winning_label or "tactic_search"):
            pass
        else:
            _post_barrier_and_help("W1", res)
            if not res.proved:
                board.set_worker("W1", "Direct Neural+Tactic", "DONE", f"R1 barrier: {_clean_lean_detail(res.error_summary, 'passed to R2')}")
        return "W1", res

    def _r1_w2_subgoal_a() -> tuple[str, LeanProveResult | None]:
        if board.stop_event.is_set():
            return "W2", None
        sub_t = plan["subgoal_a"]["lean_target"]
        w_store = ExperienceStore(db_path)
        res: LeanProveResult | None = None
        if sub_t:
            board.set_worker("W2", "Subgoal Lemma A", "PROVING", plan["subgoal_a"]["title"])
            res = prover(
                sub_t,
                store=w_store,
                timeout_s=min(22.0, float(timeout_s)),
                overall_budget_s=min(32.0, overall_budget_s * 0.30),
                record_memory=False,
                _depth=1,
                check_falsifier=False,
            )
            if res.proved:
                board.post_verified_lemma("W2", plan["subgoal_a"]["title"], sub_t, res.winning_label or "tactic", res.full_lean_code, for_worker="W1/W4")
                board.set_worker("W2", "Subgoal Lemma A", "VERIFIED_LEMMA", f"Injected `{plan['subgoal_a']['title']}`")
            else:
                board.set_worker("W2", "Subgoal Lemma A", "UNPROVED", f"Subgoal A stalled: {_clean_lean_detail(res.error_summary, 'no tactic')}")
            # Immediately check if W1/W4 posted a stuck residual subgoal we can solve!
            _try_help_teammate("W2", "Subgoal A + HelpDesk")
            return "W2", res

        # No subgoal A header: wait briefly for a teammate help request, else assist directly on main
        board.help_event.wait(timeout=0.15)
        _try_help_teammate("W2", "Algebraic Assist")
        if board.stop_event.is_set():
            return "W2", None
        board.set_worker("W2", "Algebraic Assist", "PROVING", "R1: field_simp / sq_nonneg / nlinarith attack")
        res = prover(
            build_enriched_lean_target(lean_target, board.snapshot_lemmas()),
            store=w_store,
            timeout_s=float(timeout_s),
            overall_budget_s=max(32.0, overall_budget_s * 0.40),
            record_memory=True,
            allow_pass1_heuristics=False,
            check_falsifier=False,
            prior_rejected=board.snapshot_failed(),
            extra_hints=_make_lemma_hints(board.snapshot_lemmas()) + base_bridge_hints + ["Algebraic strategy: field_simp, ring_nf, sq_nonneg, nlinarith, positivity"],
        )
        if res.proved and _critic_verified_victory("W2:AlgebraicAssist", "Algebraic Assist", res, res.winning_label or "algebraic_assist"):
            pass
        else:
            _post_barrier_and_help("W2", res)
            if not res.proved:
                board.set_worker("W2", "Algebraic Assist", "DONE", _clean_lean_detail(res.error_summary, "exhausted"))
        return "W2", res

    def _r1_w3_subgoal_b_and_scout() -> tuple[str, LeanProveResult | None]:
        try:
            from math_whiz.stage8_researcher import passes_numerical_falsifier
            ok_num, reason_num = passes_numerical_falsifier(lean_target, trials=16, seed=77, allow_lean_typecheck=False)
            r_low = str(reason_num or "").lower()
            if not ok_num and any(tok in r_low for tok in ("counterexample", "violated", "indefinite quadratic", "trivial constant")):
                with board.lock:
                    board.falsifier_warning = str(reason_num or "counterexample found")[:160]
                board.log_relay("W3", "ALL", "warning", f"Counterexample scout flag: {board.falsifier_warning[:90]}")
        except Exception:
            pass

        if board.stop_event.is_set():
            return "W3", None
        sub_t = plan["subgoal_b"]["lean_target"]
        w_store = ExperienceStore(db_path)
        if sub_t:
            board.set_worker("W3", "Subgoal Lemma B + Scout", "PROVING", plan["subgoal_b"]["title"])
            res = prover(
                sub_t,
                store=w_store,
                timeout_s=min(22.0, float(timeout_s)),
                overall_budget_s=min(32.0, overall_budget_s * 0.30),
                record_memory=False,
                _depth=1,
                check_falsifier=False,
            )
            if res.proved:
                board.post_verified_lemma("W3", plan["subgoal_b"]["title"], sub_t, res.winning_label or "tactic", res.full_lean_code, for_worker="W1/W4")
                board.set_worker("W3", "Subgoal Lemma B + Scout", "VERIFIED_LEMMA", f"Injected `{plan['subgoal_b']['title']}`")
            else:
                board.set_worker("W3", "Subgoal Lemma B + Scout", "UNPROVED", f"Subgoal B stalled: {_clean_lean_detail(res.error_summary, 'no tactic')}")
            _try_help_teammate("W3", "Subgoal B + HelpDesk")
            return "W3", res

        _try_help_teammate("W3", "Scout + Structural Assist")
        if board.stop_event.is_set():
            return "W3", None
        board.set_worker("W3", "Scout + Structural Assist", "PROVING", "R1: by_contra / calc / induction attack")
        res = prover(
            build_enriched_lean_target(lean_target, board.snapshot_lemmas()),
            store=w_store,
            timeout_s=float(timeout_s),
            overall_budget_s=max(32.0, overall_budget_s * 0.40),
            record_memory=True,
            allow_pass1_heuristics=False,
            check_falsifier=False,
            prior_rejected=board.snapshot_failed(),
            extra_hints=_make_lemma_hints(board.snapshot_lemmas()) + base_bridge_hints + ["Structural strategy: intro, rcases, by_cases, by_contra, induction, omega, aesop"],
        )
        if res.proved and _critic_verified_victory("W3:StructuralAssist", "Scout + Structural Assist", res, res.winning_label or "structural_assist"):
            pass
        else:
            _post_barrier_and_help("W3", res)
            if not res.proved:
                board.set_worker("W3", "Scout + Structural Assist", "DONE", _clean_lean_detail(res.error_summary, "exhausted"))
        return "W3", res

    def _r1_w4_recombiner() -> tuple[str, LeanProveResult | None]:
        has_subgoals = bool(plan["subgoal_a"]["lean_target"] or plan["subgoal_b"]["lean_target"])
        if has_subgoals:
            board.lemma_event.wait(timeout=min(14.0, overall_budget_s * 0.16))
            if not board.stop_event.is_set():
                time.sleep(0.05)
        if board.stop_event.is_set():
            board.set_worker("W4", "Recombiner Synthesizer", "DONE", "Teammate already solved theorem")
            return "W4", None

        lemmas = board.snapshot_lemmas()
        enriched_target = build_enriched_lean_target(lean_target, lemmas)
        board.set_worker(
            "W4",
            "Recombiner Synthesizer",
            "SYNTHESIZING",
            f"R1: Injected {len(lemmas)} Lean lemma(s) + Strategy B",
        )
        w_store = ExperienceStore(db_path)
        res = prover(
            enriched_target,
            store=w_store,
            timeout_s=float(timeout_s),
            overall_budget_s=max(32.0, overall_budget_s * 0.36),
            record_memory=True,
            allow_pass1_heuristics=False,
            check_falsifier=False,
            prior_rejected=board.snapshot_failed(),
            extra_hints=_make_lemma_hints(lemmas) + base_bridge_hints + plan["strategy_b_hints"],
        )
        if res.proved and _critic_verified_victory("W4:RecombinerCluster", "Recombiner Synthesizer", res, f"{res.winning_label or 'recombined'} ({len(lemmas)} lemmas)"):
            pass
        else:
            _post_barrier_and_help("W4", res)
            if not res.proved:
                board.set_worker("W4", "Recombiner Synthesizer", "DONE", f"R1 barrier: {_clean_lean_detail(res.error_summary, 'ready for R2')}")
        return "W4", res

    worker_results: dict[str, LeanProveResult | None] = {}
    lifeline_called = False
    try:
        # === ROUND 1 ===
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix=f"mw-r1-{tid}") as pool:
            futs = [
                pool.submit(_r1_w1_direct),
                pool.submit(_r1_w2_subgoal_a),
                pool.submit(_r1_w3_subgoal_b_and_scout),
                pool.submit(_r1_w4_recombiner),
            ]
            for fut in as_completed(futs):
                try:
                    wid, r = fut.result()
                    worker_results[wid] = r
                except Exception:
                    pass

        # === ROUND 2: TWO-WAY MUTUAL HELP RELAY + SPECIALIST LIFELINE ===
        elapsed_r1 = time.perf_counter() - t0
        remaining_s = overall_budget_s - elapsed_r1
        if (
            enable_round2_relay
            and not board.stop_event.is_set()
            and remaining_s >= 20.0
            and not board.falsifier_warning
        ):
            board.round_num = 2
            lifeline_called = True
            board.log_relay("Cluster", "ScienceBot+CodeBot", "lifeline", "Round 1 stalled -> calling Specialist Lifeline + Round-2 relay!")
            life = (lifeline_fn or call_specialist_lifeline)(item, board)
            for b_key in ("bridge_a", "bridge_b"):
                b_obj = life.get(b_key) or {}
                b_t = b_obj.get("lean_target")
                if b_t:
                    c_b = critic_audit_subgoal(lean_target, b_t, title=str(b_obj.get("title") or b_key))
                    if c_b["ok"]:
                        board.bump_critic("subgoals_passed")
                        board.log_relay("Critic", "W2/W3", "critic_pass", f"R2 Pre-flight OK for `{b_obj.get('title', b_key)}`")
                    else:
                        board.bump_critic("subgoals_rejected")
                        board.log_relay("Critic", "W2/W3", "critic_reject", f"Dropped bad R2 {b_key}: {c_b['reason']}")
                        b_obj["lean_target"] = None
            if life.get("sci_insight"):
                with board.lock:
                    board.lifeline_notes.append(str(life["sci_insight"]))
                board.log_relay("ScienceBot-Mk8", "ALL", "insight", str(life["sci_insight"])[:130])

            # Clear lemma_event so W4 waits briefly for fresh Round-2 bridge / help-desk lemmas
            board.lemma_event.clear()

            def _r2_w2_bridge_or_help() -> tuple[str, LeanProveResult | None]:
                if board.stop_event.is_set():
                    return "W2", None
                # Priority 1: solve any teammate's stuck residual subgoal from Round 1!
                _try_help_teammate("W2", "R2 HelpDesk+Bridge A")
                ba_t = (life.get("bridge_a") or {}).get("lean_target")
                if ba_t and not board.stop_event.is_set():
                    ba_title = str((life.get("bridge_a") or {}).get("title") or "Lifeline Bridge A")
                    board.set_worker("W2", "R2 Lifeline Bridge A", "PROVING", ba_title)
                    w_store = ExperienceStore(db_path)
                    r2 = prover(
                        ba_t,
                        store=w_store,
                        timeout_s=min(20.0, float(timeout_s)),
                        overall_budget_s=min(26.0, remaining_s * 0.45),
                        record_memory=False,
                        _depth=1,
                        check_falsifier=False,
                    )
                    if r2.proved:
                        board.post_verified_lemma("W2", ba_title, ba_t, r2.winning_label or "tactic", r2.full_lean_code, for_worker="W1/W4")
                        board.set_worker("W2", "R2 Lifeline Bridge A", "VERIFIED_LEMMA", f"Injected `{ba_title}`")
                    return "W2", r2
                return "W2", None

            def _r2_w3_bridge_or_help() -> tuple[str, LeanProveResult | None]:
                if board.stop_event.is_set():
                    return "W3", None
                _try_help_teammate("W3", "R2 HelpDesk+Bridge B")
                bb_t = (life.get("bridge_b") or {}).get("lean_target")
                if bb_t and not board.stop_event.is_set():
                    bb_title = str((life.get("bridge_b") or {}).get("title") or "Lifeline Bridge B")
                    board.set_worker("W3", "R2 Lifeline Bridge B", "PROVING", bb_title)
                    w_store = ExperienceStore(db_path)
                    r2 = prover(
                        bb_t,
                        store=w_store,
                        timeout_s=min(20.0, float(timeout_s)),
                        overall_budget_s=min(26.0, remaining_s * 0.45),
                        record_memory=False,
                        _depth=1,
                        check_falsifier=False,
                    )
                    if r2.proved:
                        board.post_verified_lemma("W3", bb_title, bb_t, r2.winning_label or "tactic", r2.full_lean_code, for_worker="W1/W4")
                        board.set_worker("W3", "R2 Lifeline Bridge B", "VERIFIED_LEMMA", f"Injected `{bb_title}`")
                    return "W3", r2
                return "W3", None

            def _r2_w1_reattack_with_lemmas() -> tuple[str, LeanProveResult | None]:
                # Wait briefly if W2/W3 are solving Round-1 HelpDesk / Lifeline bridges
                if (life.get("bridge_a") or {}).get("lean_target") or any(not hr.get("resolved") and hr.get("lean_subgoal") for hr in board.help_requests):
                    board.lemma_event.wait(timeout=min(10.0, remaining_s * 0.25))
                if board.stop_event.is_set():
                    return "W1", None
                lemmas_now = board.snapshot_lemmas()
                enriched = build_enriched_lean_target(lean_target, lemmas_now)
                board.set_worker("W1", "R2 Direct + Injected Lemmas", "PROVING", f"Re-attacking with {len(lemmas_now)} Lean-injected lemma(s)")
                w_store = ExperienceStore(db_path)
                r2 = prover(
                    enriched,
                    store=w_store,
                    timeout_s=float(timeout_s),
                    overall_budget_s=max(20.0, remaining_s * 0.65),
                    record_memory=True,
                    check_falsifier=False,
                    prior_rejected=board.snapshot_failed(),
                    extra_hints=_make_lemma_hints(lemmas_now) + base_bridge_hints + list(life.get("r2_strategy_a") or []),
                )
                if r2.proved and _critic_verified_victory("W1:Round2Assisted", "R2 Direct + Injected Lemmas", r2, f"{r2.winning_label or 'assisted'} ({len(lemmas_now)} lemmas)"):
                    pass
                else:
                    board.post_failed_tactics(r2.rejected_tactics, wid="W1")
                    if not r2.proved:
                        board.set_worker("W1", "R2 Direct + Injected Lemmas", "DONE", _clean_lean_detail(r2.error_summary, "R2 exhausted"))
                return "W1", r2

            def _r2_w4_final_synthesis() -> tuple[str, LeanProveResult | None]:
                board.lemma_event.wait(timeout=min(12.0, remaining_s * 0.30))
                if not board.stop_event.is_set():
                    time.sleep(0.05)
                if board.stop_event.is_set():
                    return "W4", None
                lemmas_now = board.snapshot_lemmas()
                enriched = build_enriched_lean_target(lean_target, lemmas_now)
                board.set_worker("W4", "R2 Final Synthesizer", "SYNTHESIZING", f"Final synthesis with {len(lemmas_now)} Lean-injected lemma(s)")
                w_store = ExperienceStore(db_path)
                r2 = prover(
                    enriched,
                    store=w_store,
                    timeout_s=float(timeout_s),
                    overall_budget_s=max(20.0, remaining_s * 0.65),
                    record_memory=True,
                    allow_pass1_heuristics=False,
                    check_falsifier=False,
                    prior_rejected=board.snapshot_failed(),
                    extra_hints=_make_lemma_hints(lemmas_now) + base_bridge_hints + list(life.get("r2_strategy_b") or []),
                )
                if r2.proved and _critic_verified_victory("W4:Round2Relay", "R2 Final Synthesizer", r2, f"{r2.winning_label or 'relay'} ({len(lemmas_now)} lemmas)"):
                    pass
                else:
                    board.post_failed_tactics(r2.rejected_tactics, wid="W4")
                    if not r2.proved:
                        board.set_worker("W4", "R2 Final Synthesizer", "DONE", _clean_lean_detail(r2.error_summary, "R2 exhausted"))
                return "W4", r2

            with ThreadPoolExecutor(max_workers=4, thread_name_prefix=f"mw-r2-{tid}") as pool2:
                futs2 = [
                    pool2.submit(_r2_w2_bridge_or_help),
                    pool2.submit(_r2_w3_bridge_or_help),
                    pool2.submit(_r2_w1_reattack_with_lemmas),
                    pool2.submit(_r2_w4_final_synthesis),
                ]
                for fut in as_completed(futs2):
                    try:
                        wid, r = fut.result()
                        if r is not None:
                            worker_results[wid] = r
                    except Exception:
                        pass
    finally:
        with _ACTIVE_CLUSTER_LOCK:
            dmap = _ACTIVE_CLUSTER_LIVE.get(db_key)
            if dmap is not None:
                dmap.pop(tid, None)
                if not dmap:
                    _ACTIVE_CLUSTER_LIVE.pop(db_key, None)

    elapsed_s = round(time.perf_counter() - t0, 2)
    lemmas_done = [lm for lm in board.snapshot_lemmas() if lm.get("worker") != "DB-Bridge"]
    # Persist Critic-approved helper lemmas as stepping-stone bridges in SQLite (syncable to 2nd PC!)
    saved_bridges = _persist_verified_lemmas_as_bridges(main_store, item, lemmas_done, board=board) if lemmas_done else 0
    critic_snap = dict(board.critic_stats)

    win_res = board.winning_result
    win_worker = board.winning_worker

    out: dict[str, Any]
    if win_res is not None and win_res.proved:
        win_label = f"4W-Cluster[{win_worker}]:{win_res.winning_label or 'tactic_search'}"
        main_store.update_stage8_target(
            tid,
            status="PROVED",
            proof_code=win_res.full_lean_code,
            winning_tactic=win_label[:120],
            error_summary="",
        )
        open_submitted = False
        if item.get("is_external_open"):
            sub = submit_stage8_open_conjecture(
                main_store,
                title=title,
                domain=str(item.get("domain") or track),
                statement=str(item.get("statement") or lean_target),
                lean4_code=win_res.full_lean_code,
            )
            open_submitted = bool(sub.get("accepted"))
        alert_res = None
        try:
            alert_res = notify_if_stage8_money_worthy(
                main_store,
                item,
                prior_status=prior_status,
                proof_tactic=win_label,
                open_submitted=open_submitted,
            )
        except Exception:
            alert_res = None
        out = {
            "id": tid,
            "title": title,
            "track": track,
            "status": "PROVED",
            "tactic": win_label,
            "winning_worker": win_worker,
            "rounds_used": int(board.round_num),
            "lifeline_used": lifeline_called,
            "verified_lemmas_count": len(lemmas_done),
            "saved_bridges_count": saved_bridges,
            "elapsed_s": elapsed_s,
            "is_external_open": bool(item.get("is_external_open")),
            "proved": True,
            "deferred": False,
            "cluster_mode": True,
            "open_submitted": open_submitted,
            "money_alert": bool(alert_res and alert_res.get("alerted")),
            "workers": dict(board.worker_states),
            "critic_stats": critic_snap,
            "relay_messages": list(board.relay_messages[-12:]),
        }
    else:
        new_attempts = int(item.get("attempts") or 0) + 1
        next_st = "DEFERRED" if new_attempts >= 3 else "QUEUED"
        w1_r = worker_results.get("W1")
        w4_r = worker_results.get("W4")
        err_msg = str((w4_r.error_summary if w4_r else "") or (w1_r.error_summary if w1_r else "") or "4-worker cluster exhausted search")
        failed = board.snapshot_failed()
        if failed:
            last_t, last_e = failed[-1]
            err_msg = f"{err_msg[:160]} | Avoid `{last_t[:80]}` ({last_e[:100]})"
        if lemmas_done:
            err_msg = f"[4W saved {len(lemmas_done)} verified Lean helper lemma(s)] {err_msg}"
        main_store.update_stage8_target(tid, status=next_st, error_summary=err_msg[:360])
        bridges_spawned: list[int] = []
        if next_st == "DEFERRED" and not str(item.get("source") or "").lower().startswith("stage8_bridge:"):
            try:
                bridges_spawned = synthesize_stage8_bridge_lemmas(main_store, item, err_msg, max_bridges=2)
            except Exception:
                bridges_spawned = []
        out = {
            "id": tid,
            "title": title,
            "track": track,
            "status": next_st,
            "error": err_msg[:220],
            "winning_worker": "",
            "rounds_used": int(board.round_num),
            "lifeline_used": lifeline_called,
            "verified_lemmas_count": len(lemmas_done),
            "saved_bridges_count": saved_bridges,
            "elapsed_s": elapsed_s,
            "proved": False,
            "deferred": next_st == "DEFERRED",
            "bridges_spawned": len(bridges_spawned),
            "cluster_mode": True,
            "open_submitted": False,
            "workers": dict(board.worker_states),
            "critic_stats": critic_snap,
            "relay_messages": list(board.relay_messages[-12:]),
        }

    st_final = get_proof_cluster_status(main_store)
    st_final["active"] = False
    st_final["active_target"] = None
    st_final["round"] = int(board.round_num)
    st_final["lifeline_used"] = lifeline_called
    st_final["workers"] = dict(board.worker_states)
    st_final["critic_stats"] = critic_snap
    st_final["relay_messages"] = list(board.relay_messages[-12:])
    st_final["total_runs"] = int(st_final.get("total_runs", 0)) + 1
    if out["proved"]:
        st_final["cluster_proved"] = int(st_final.get("cluster_proved", 0)) + 1
    st_final["lemmas_verified_total"] = int(st_final.get("lemmas_verified_total", 0)) + len(lemmas_done)
    st_final["critic_passed_total"] = int(st_final.get("critic_passed_total", 0)) + int(critic_snap.get("proofs_passed", 0)) + int(critic_snap.get("subgoals_passed", 0))
    st_final["critic_rejected_total"] = int(st_final.get("critic_rejected_total", 0)) + int(critic_snap.get("proofs_rejected", 0)) + int(critic_snap.get("subgoals_rejected", 0)) + int(critic_snap.get("bridges_rejected", 0))
    st_final["critic_subgoals_rejected_total"] = int(st_final.get("critic_subgoals_rejected_total", 0)) + int(critic_snap.get("subgoals_rejected", 0))
    rec = {
        "id": tid,
        "title": title[:60],
        "track": track,
        "proved": out["proved"],
        "winning_worker": win_worker,
        "rounds_used": int(board.round_num),
        "lifeline_used": lifeline_called,
        "lemmas_verified": len(lemmas_done),
        "elapsed_s": elapsed_s,
        "ts": round(time.time(), 2),
    }
    st_final["recent_runs"] = ([rec] + list(st_final.get("recent_runs") or []))[:15]
    _save_cluster_status(main_store, st_final)
    return out
