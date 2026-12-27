"""4-Worker Cooperative Proof Cluster for MathWhiz (Stage 8 / Hard Lean 4 Theorems).

Instead of scattering 4 worker lanes across 4 separate problems, Cluster Mode focuses
ALL 4 workers simultaneously onto ONE hard theorem using a thread-safe Shared Proof
Blackboard:

  - Worker 1 (`Direct Neural + Tactic Prover`):
      Attacks the main theorem directly with FourMindBrain + Lean 4 tactic search + Strategy A.
  - Worker 2 (`Subgoal Lemma Prover A`):
      Compiles & formally verifies Helper Subgoal Lemma #1 in Lean 4 and posts it to the blackboard.
  - Worker 3 (`Subgoal Lemma Prover B + Counterexample Scout`):
      Runs fast numerical falsification check + formally verifies Helper Subgoal Lemma #2 in Lean 4
      and posts it to the blackboard.
  - Worker 4 (`Recombiner & Alternative-Strategy Synthesizer`):
      Collects verified helper lemmas posted by Workers 2 & 3 (plus shared failed tactics so no
      dead-end is retried) and synthesizes the full Lean 4 proof via CodeBot 3.0 / Pass-2 search.

The first worker to produce a sorry-free `lake env lean` proof wins immediately and cancels the
remaining workers cleanly.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Sequence
import urllib.request

from math_whiz.lean_kernel import get_lean_status
from math_whiz.lean_prover import (
    LeanProveResult,
    _split_imports_and_header,
    prove_lean_theorem,
)
from math_whiz.memory import ExperienceStore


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
_ACTIVE_CLUSTER_LIVE: dict[str, dict[str, Any]] = {}


def get_proof_cluster_status(store: ExperienceStore) -> dict[str, Any]:
    raw = store.get_app_setting("proof_cluster_status", {})
    base = {
        "enabled": is_cluster_proof_mode_enabled(store),
        "active": False,
        "active_target": None,
        "workers": {},
        "total_runs": 0,
        "cluster_proved": 0,
        "lemmas_verified_total": 0,
        "recent_runs": [],
        "updated_at": 0.0,
    }
    if isinstance(raw, dict):
        base.update(raw)
    base["enabled"] = is_cluster_proof_mode_enabled(store)
    db_key = str(Path(store.db_path).resolve())
    with _ACTIVE_CLUSTER_LOCK:
        live = _ACTIVE_CLUSTER_LIVE.get(db_key)
        if live is not None:
            board = live.get("board")
            base["active"] = True
            base["active_target"] = dict(live.get("active_target") or {})
            if isinstance(board, SharedProofBlackboard):
                with board.lock:
                    base["workers"] = {k: dict(v) for k, v in board.worker_states.items()}
                    base["live_lemmas_verified"] = len(board.verified_lemmas)
        else:
            # Never show stale active=True left in SQLite after a restart
            base["active"] = False
            base["active_target"] = None
    return base


def _save_cluster_status(store: ExperienceStore, payload: dict[str, Any]) -> None:
    payload["updated_at"] = round(time.time(), 2)
    try:
        store.set_app_setting("proof_cluster_status", payload)
    except Exception:
        pass


@dataclass
class SharedProofBlackboard:
    """Thread-safe shared workspace coordinating 4 workers attacking one theorem."""

    target_id: int
    title: str
    lean_target: str
    stop_event: threading.Event = field(default_factory=threading.Event)
    lemma_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    verified_lemmas: list[dict[str, Any]] = field(default_factory=list)
    failed_tactics: list[tuple[str, str]] = field(default_factory=list)
    worker_states: dict[str, dict[str, Any]] = field(default_factory=dict)
    falsifier_warning: str = ""
    winning_worker: str = ""
    winning_result: LeanProveResult | None = None

    def set_worker(self, wid: str, role: str, state: str, detail: str = "") -> None:
        with self.lock:
            self.worker_states[wid] = {
                "role": role,
                "state": state,
                "detail": str(detail)[:160],
                "ts": round(time.time(), 2),
            }

    def post_verified_lemma(self, wid: str, title: str, lean_target: str, tactic: str, full_code: str) -> None:
        with self.lock:
            self.verified_lemmas.append(
                {
                    "worker": wid,
                    "title": title,
                    "lean_target": lean_target,
                    "tactic": tactic,
                    "full_code": full_code,
                }
            )
            self.lemma_event.set()

    def post_failed_tactics(self, rejected: Sequence[tuple[str, str]]) -> None:
        if not rejected:
            return
        with self.lock:
            seen = {t for t, _ in self.failed_tactics}
            for tac, err in rejected[:6]:
                ts = str(tac or "").strip()
                if ts and ts not in seen:
                    seen.add(ts)
                    self.failed_tactics.append((ts[:120], str(err or "")[:140]))

    def claim_victory(self, wid: str, res: LeanProveResult) -> bool:
        with self.lock:
            if self.winning_result is not None:
                return False
            self.winning_worker = wid
            self.winning_result = res
            self.stop_event.set()
            self.lemma_event.set()
            return True

    def snapshot_lemmas(self) -> list[dict[str, Any]]:
        with self.lock:
            return list(self.verified_lemmas)

    def snapshot_failed(self) -> list[tuple[str, str]]:
        with self.lock:
            return list(self.failed_tactics[:12])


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
            "options": {"temperature": 0.25, "num_predict": 620, "num_ctx": 3072},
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
        # Allow bare binder/type headers like `(a b : ℝ) : 0 ≤ (a - b)^2`
        if ":" in s and not s.lower().startswith("import "):
            s = f"lemma {fallback_name} {s}"
        else:
            return None
    if not s.endswith(":= by"):
        if ":=" in s:
            s = s.split(":=", 1)[0].strip() + " := by"
        else:
            s = s + " := by"
    # Ensure unique safe lemma name
    s = re.sub(r"\b(theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)", rf"lemma {fallback_name}", s, count=1)
    imp_lines = [ln for ln in imports if ln.strip()] or ["import Mathlib"]
    # Don't duplicate imports if already present
    if any(ln.strip().startswith("import ") for ln in s.splitlines()):
        return s
    return "\n".join(imp_lines) + "\n\n" + s


def decompose_theorem_into_subgoals(
    item: dict[str, Any],
    *,
    llm_fn: Callable[[str, str, str], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Ask CodeBot 3.0 (or ScienceBot Mk8 for physics) to split a theorem into 2 helper lemmas + 2 distinct strategies."""
    lean_target = str(item.get("lean_target") or "").strip()
    imports, header, thm_name = _split_imports_and_header(lean_target)
    track = str(item.get("track") or "").lower()
    is_phys = "phys" in track or "spacetime" in str(item.get("title") or "").lower()
    model = (
        os.environ.get("MATH_WHIZ_RESEARCHER_MODEL", "sciencebot-mk8-8b")
        if is_phys
        else os.environ.get("MATH_WHIZ_PROVER_MODEL", "codebot-3.0-8b")
    ).strip()

    sys_prompt = (
        "You are a Lean 4 / Mathlib Proof Architect coordinating a 4-worker proving cluster. "
        "Given a Lean 4 theorem header, decompose it into 2 genuinely useful, self-contained helper Lean 4 `lemma` headers "
        "(using the SAME variable types & hypotheses needed) plus 2 distinct proof strategies (Strategy A: direct/algebraic; "
        "Strategy B: case-split/contradiction/calc/bound). Return strict JSON ONLY."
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
    fallback_model = os.environ.get("MATH_WHIZ_PROVER_MODEL", "codebot-3.0-8b").strip()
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
        strat_a = ["Direct algebraic / inequality search (ring_nf, nlinarith, positivity, field_simp, omega)"]
    if not strat_b:
        strat_b = ["Alternative strategy: split cases (by_cases / rcases), rewrite via calc chain, or by_contra + nlinarith"]

    return {
        "decomposer_model": model,
        "subgoal_a": {"title": str(sub_a_raw.get("title") or "Subgoal Lemma A")[:60], "lean_target": sub_a_target},
        "subgoal_b": {"title": str(sub_b_raw.get("title") or "Subgoal Lemma B")[:60], "lean_target": sub_b_target},
        "strategy_a_hints": strat_a,
        "strategy_b_hints": strat_b,
    }


def run_cooperative_4worker_proof(
    db_path: Path,
    item: dict[str, Any],
    *,
    timeout_s: float = 35.0,
    overall_budget_s: float = 110.0,
    prove_fn: Callable[..., LeanProveResult] | None = None,
    decompose_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deploy a coordinated 4-worker proof cluster onto ONE Stage 8 theorem and persist outcome."""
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

    # Load prior rejected tactics & already-proved child bridges
    prior_rejected_list: list[tuple[str, str]] = []
    err_prev = str(item.get("error_summary") or "")
    for m_av in re.finditer(r"Avoid `([^`]+)`\s*\(([^)]*)\)", err_prev):
        prior_rejected_list.append((m_av.group(1), m_av.group(2)))

    base_bridge_hints: list[str] = []
    for br in main_store.list_proved_child_bridges(tid, limit=4):
        b_stmt = str(br.get("statement") or br.get("lean_target") or "").strip()
        b_tac = str(br.get("winning_tactic") or "").strip()
        if b_stmt:
            base_bridge_hints.append(f"Helper [{br.get('title', 'bridge')}]: {b_stmt} (via {b_tac})")

    board = SharedProofBlackboard(target_id=tid, title=title, lean_target=lean_target)
    board.post_failed_tactics(prior_rejected_list)

    # Plan decomposition before fanning out all 4 cooperative workers
    plan = (decompose_fn or decompose_theorem_into_subgoals)(item)
    board.set_worker("W1", "Direct Neural+Tactic", "STARTING", plan["strategy_a_hints"][0])
    board.set_worker("W2", "Subgoal Lemma A", "STARTING", plan["subgoal_a"]["title"])
    board.set_worker("W3", "Subgoal Lemma B + Scout", "STARTING", plan["subgoal_b"]["title"])
    board.set_worker("W4", "Recombiner Synthesizer", "WAITING_LEMMAS", "Waiting for verified helper lemmas / alt strategy")

    st_snapshot = get_proof_cluster_status(main_store)
    active_target_meta = {"id": tid, "title": title, "track": track, "decomposer": plan["decomposer_model"]}
    st_snapshot["active"] = True
    st_snapshot["active_target"] = active_target_meta
    st_snapshot["workers"] = dict(board.worker_states)
    _save_cluster_status(main_store, st_snapshot)

    db_key = str(Path(db_path).resolve())
    with _ACTIVE_CLUSTER_LOCK:
        _ACTIVE_CLUSTER_LIVE[db_key] = {"board": board, "active_target": active_target_meta}

    prover = prove_fn or prove_lean_theorem

    def _run_w1_direct() -> tuple[str, LeanProveResult | None]:
        board.set_worker("W1", "Direct Neural+Tactic", "PROVING", "FourMindBrain + Pass-1/2 direct search")
        w_store = ExperienceStore(db_path)
        res = prover(
            lean_target,
            store=w_store,
            timeout_s=float(timeout_s),
            overall_budget_s=max(45.0, overall_budget_s * 0.72),
            record_memory=True,
            prior_rejected=board.snapshot_failed(),
            extra_hints=base_bridge_hints + plan["strategy_a_hints"],
        )
        if res.proved:
            board.claim_victory("W1:DirectNeural", res)
            board.set_worker("W1", "Direct Neural+Tactic", "PROVED", res.winning_label or "tactic_search")
        else:
            board.post_failed_tactics(res.rejected_tactics)
            board.set_worker("W1", "Direct Neural+Tactic", "DONE", str(res.error_summary or "no direct proof")[:90])
        return "W1", res

    def _run_w2_subgoal_a() -> tuple[str, LeanProveResult | None]:
        if board.stop_event.is_set():
            board.set_worker("W2", "Subgoal Lemma A", "DONE", "Stopped early")
            return "W2", None
        sub_t = plan["subgoal_a"]["lean_target"]
        w_store = ExperienceStore(db_path)
        if not sub_t:
            # Assist directly on the main theorem using algebraic/bound rewrite hints so W2 never sits idle
            board.set_worker("W2", "Subgoal A / Algebraic Assist", "PROVING", "Algebraic rewrite & sq_nonneg attack on main")
            res = prover(
                lean_target,
                store=w_store,
                timeout_s=float(timeout_s),
                overall_budget_s=max(40.0, overall_budget_s * 0.65),
                record_memory=True,
                allow_pass1_heuristics=False,
                check_falsifier=False,
                prior_rejected=board.snapshot_failed(),
                extra_hints=base_bridge_hints + ["Algebraic strategy: rewrite via field_simp, ring_nf, sq_nonneg, nlinarith, positivity"],
            )
            if res.proved:
                board.claim_victory("W2:AlgebraicAssist", res)
                board.set_worker("W2", "Subgoal A / Algebraic Assist", "PROVED", res.winning_label or "algebraic_assist")
            else:
                board.post_failed_tactics(res.rejected_tactics)
                board.set_worker("W2", "Subgoal A / Algebraic Assist", "DONE", str(res.error_summary or "exhausted")[:85])
            return "W2", res
        board.set_worker("W2", "Subgoal Lemma A", "PROVING", plan["subgoal_a"]["title"])
        res = prover(
            sub_t,
            store=w_store,
            timeout_s=min(25.0, float(timeout_s)),
            overall_budget_s=min(38.0, overall_budget_s * 0.4),
            record_memory=False,
            _depth=1,
            check_falsifier=False,
        )
        if res.proved:
            board.post_verified_lemma("W2", plan["subgoal_a"]["title"], sub_t, res.winning_label or "tactic", res.full_lean_code)
            board.set_worker("W2", "Subgoal Lemma A", "VERIFIED_LEMMA", f"Posted `{plan['subgoal_a']['title']}`")
        else:
            board.set_worker("W2", "Subgoal Lemma A", "UNPROVED", str(res.error_summary or "")[:80])
        return "W2", res

    def _run_w3_subgoal_b_and_scout() -> tuple[str, LeanProveResult | None]:
        # Quick numerical scout first
        try:
            from math_whiz.stage8_researcher import passes_numerical_falsifier
            ok_num, reason_num = passes_numerical_falsifier(lean_target, trials=16, seed=77, allow_lean_typecheck=False)
            if not ok_num:
                with board.lock:
                    board.falsifier_warning = str(reason_num or "numerical check flagged")[:160]
        except Exception:
            pass

        if board.stop_event.is_set():
            board.set_worker("W3", "Subgoal Lemma B + Scout", "DONE", board.falsifier_warning or "Stopped early")
            return "W3", None
        sub_t = plan["subgoal_b"]["lean_target"]
        w_store = ExperienceStore(db_path)
        if not sub_t:
            # Assist directly on main theorem using structural/contradiction tactics so W3 never idles
            board.set_worker("W3", "Scout + Structural Assist", "PROVING", "by_contra / calc / induction attack on main")
            res = prover(
                lean_target,
                store=w_store,
                timeout_s=float(timeout_s),
                overall_budget_s=max(40.0, overall_budget_s * 0.65),
                record_memory=True,
                allow_pass1_heuristics=False,
                check_falsifier=False,
                prior_rejected=board.snapshot_failed(),
                extra_hints=base_bridge_hints + ["Structural strategy: intro, rcases, by_cases, by_contra, induction, omega, aesop"],
            )
            if res.proved:
                board.claim_victory("W3:StructuralAssist", res)
                board.set_worker("W3", "Scout + Structural Assist", "PROVED", res.winning_label or "structural_assist")
            else:
                board.post_failed_tactics(res.rejected_tactics)
                board.set_worker("W3", "Scout + Structural Assist", "DONE", str(res.error_summary or "exhausted")[:85])
            return "W3", res
        board.set_worker("W3", "Subgoal Lemma B + Scout", "PROVING", plan["subgoal_b"]["title"])
        res = prover(
            sub_t,
            store=w_store,
            timeout_s=min(25.0, float(timeout_s)),
            overall_budget_s=min(38.0, overall_budget_s * 0.4),
            record_memory=False,
            _depth=1,
            check_falsifier=False,
        )
        if res.proved:
            board.post_verified_lemma("W3", plan["subgoal_b"]["title"], sub_t, res.winning_label or "tactic", res.full_lean_code)
            board.set_worker("W3", "Subgoal Lemma B + Scout", "VERIFIED_LEMMA", f"Posted `{plan['subgoal_b']['title']}`")
        else:
            board.set_worker("W3", "Subgoal Lemma B + Scout", "UNPROVED", str(res.error_summary or "")[:80])
        return "W3", res

    def _run_w4_recombiner() -> tuple[str, LeanProveResult | None]:
        # Wait briefly for W2 / W3 to post verified helper lemmas (wakes instantly on first lemma or W1 victory!)
        has_subgoals = bool(plan["subgoal_a"]["lean_target"] or plan["subgoal_b"]["lean_target"])
        if has_subgoals:
            board.lemma_event.wait(timeout=min(16.0, overall_budget_s * 0.2))
            if not board.stop_event.is_set():
                # Give second lemma a tiny extra window if only 1 arrived so far
                time.sleep(0.05)
        if board.stop_event.is_set():
            board.set_worker("W4", "Recombiner Synthesizer", "DONE", "W1 already solved main theorem")
            return "W4", None

        lemmas = board.snapshot_lemmas()
        lemma_hints = [
            f"VERIFIED HELPER LEMMA ({lm['worker']} · {lm['title']}): {lm['lean_target']} | proved by `{lm['tactic']}`"
            for lm in lemmas
        ]
        board.set_worker(
            "W4",
            "Recombiner Synthesizer",
            "SYNTHESIZING",
            f"Using {len(lemmas)} verified helper lemma(s) + Strategy B",
        )
        w_store = ExperienceStore(db_path)
        res = prover(
            lean_target,
            store=w_store,
            timeout_s=float(timeout_s),
            overall_budget_s=max(45.0, overall_budget_s * 0.72),
            record_memory=True,
            allow_pass1_heuristics=False,  # Force Pass-2 CodeBot 3.0 / alternative strategy with helper lemmas!
            check_falsifier=False,
            prior_rejected=board.snapshot_failed(),
            extra_hints=lemma_hints + base_bridge_hints + plan["strategy_b_hints"],
        )
        if res.proved:
            board.claim_victory("W4:RecombinerCluster", res)
            board.set_worker("W4", "Recombiner Synthesizer", "PROVED", f"{res.winning_label or 'recombined'} ({len(lemmas)} lemmas)")
        else:
            board.post_failed_tactics(res.rejected_tactics)
            board.set_worker("W4", "Recombiner Synthesizer", "DONE", str(res.error_summary or "exhausted")[:90])
        return "W4", res

    worker_results: dict[str, LeanProveResult | None] = {}
    try:
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix=f"mw-cluster-{tid}") as pool:
            futs = [
                pool.submit(_run_w1_direct),
                pool.submit(_run_w2_subgoal_a),
                pool.submit(_run_w3_subgoal_b_and_scout),
                pool.submit(_run_w4_recombiner),
            ]
            for fut in as_completed(futs):
                try:
                    wid, r = fut.result()
                    worker_results[wid] = r
                except Exception:
                    pass
    finally:
        with _ACTIVE_CLUSTER_LOCK:
            _ACTIVE_CLUSTER_LIVE.pop(db_key, None)

    elapsed_s = round(time.perf_counter() - t0, 2)
    lemmas_done = board.snapshot_lemmas()
    win_res = board.winning_result
    win_worker = board.winning_worker

    # Update DB & persistent cluster telemetry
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
            "verified_lemmas_count": len(lemmas_done),
            "elapsed_s": elapsed_s,
            "is_external_open": bool(item.get("is_external_open")),
            "proved": True,
            "deferred": False,
            "cluster_mode": True,
            "open_submitted": open_submitted,
            "money_alert": bool(alert_res and alert_res.get("alerted")),
            "workers": dict(board.worker_states),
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
            err_msg = f"[4W verified {len(lemmas_done)} helper lemma(s)] {err_msg}"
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
            "verified_lemmas_count": len(lemmas_done),
            "elapsed_s": elapsed_s,
            "proved": False,
            "deferred": next_st == "DEFERRED",
            "bridges_spawned": len(bridges_spawned),
            "cluster_mode": True,
            "open_submitted": False,
            "workers": dict(board.worker_states),
        }

    st_final = get_proof_cluster_status(main_store)
    st_final["active"] = False
    st_final["active_target"] = None
    st_final["workers"] = dict(board.worker_states)
    st_final["total_runs"] = int(st_final.get("total_runs", 0)) + 1
    if out["proved"]:
        st_final["cluster_proved"] = int(st_final.get("cluster_proved", 0)) + 1
    st_final["lemmas_verified_total"] = int(st_final.get("lemmas_verified_total", 0)) + len(lemmas_done)
    rec = {
        "id": tid,
        "title": title[:60],
        "track": track,
        "proved": out["proved"],
        "winning_worker": win_worker,
        "lemmas_verified": len(lemmas_done),
        "elapsed_s": elapsed_s,
        "ts": round(time.time(), 2),
    }
    st_final["recent_runs"] = ([rec] + list(st_final.get("recent_runs") or []))[:15]
    _save_cluster_status(main_store, st_final)
    return out
