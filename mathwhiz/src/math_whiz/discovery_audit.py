"""Honest Math-Discovery Benchmark & Conjecture Novelty Audit.

Evaluates Math Whiz against two strict scientific bars without touching `stage8_queue`:
1. Structural Novelty & Attribution Audit (`audit_conjecture_novelty`):
   Measures how many LLM-proposed (`llm_proposer:%`) and generated proofs are structurally
   distinct modulo numeric renaming, and what fraction of all Stage 8 / external wins came
   from Pass 1 deterministic tactics vs Pass 2 neural/RAG/subgoal synthesis.
2. Blind Held-Out Competition + Ablation Benchmark (`run_discovery_benchmark_audit`):
   Runs untouched external MiniF2F (`mathd`, `amc12`, `aime`, `imo`) and PutnamBench
   theorems under BOTH Full Stack (`allow_pass1_heuristics=True`) and Pass-2 Neural/RAG
   Ablation (`allow_pass1_heuristics=False`).
"""

from __future__ import annotations

import collections
import re
import time
from pathlib import Path
from typing import Any

from math_whiz.lean_kernel import get_lean_status, warmup_lean_kernel
from math_whiz.lean_prover import OpenAICompatTacticProposer, prove_lean_theorem
from math_whiz.memory import ExperienceStore

DEFAULT_BLIND_AUDIT_PACK = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "blind_minif2f_putnam_audit.lean"
)


def _normalize_lean_skeleton(lean_target: str, *, semantic_family: bool = False) -> str:
    """Normalize a Lean 4 theorem declaration into an AST-like skeleton modulo numeral constants."""
    body = "\n".join(
        ln
        for ln in (lean_target or "").splitlines()
        if not ln.strip().startswith(("import ", "--", "set_option", "open "))
    )
    body = re.sub(r"\b(?:theorem|lemma)\s+[A-Za-z0-9_.']+", "THM", body)
    body = re.sub(r":=\s*by\b.*$", "", body, flags=re.DOTALL).strip()
    body = re.sub(r":=\s*sorry\s*$", "", body).strip()
    if semantic_family:
        body = body.replace("ℝ", "Real").replace("<=", "≤").replace(">=", "≥")
        body = re.sub(r"\babs\s*\(([^()]+)\)", r"abs(\1)", body)
        if "def " not in body:
            body = re.sub(r"\|([^|]+)\|", r"abs(\1)", body)
        body = re.sub(r"\babs\s+([A-Za-z_0-9]+)", r"abs(\1)", body)
        body = re.sub(r"\(\s*-\s*\d+\s*:\s*Real\s*\)", "(N:Real)", body)
        body = re.sub(r"\(\s*\d+\s*:\s*Real\s*\)", "(N:Real)", body)
        body = re.sub(r"\s*([+\-*/≤≥=])\s*", r" \1 ", body)
        # Canonicalize binder var names within 4 variables so (a b) vs (x y) collapse
        m_vars = re.search(r"THM\s+\(([^():]+):\s*Real\)", body)
        if m_vars:
            vnames = [tok.strip() for tok in m_vars.group(1).split() if tok.strip().isidentifier()]
            for idx, vn in enumerate(vnames[:4]):
                body = re.sub(rf"\b{re.escape(vn)}\b", f"v{idx}", body)
    body = re.sub(r"\b\d+\b", "N", body)
    return " ".join(body.split())


def _is_pass2_tactic_label(winning_tactic: str | None) -> bool:
    lbl = (winning_tactic or "").lower()
    return lbl.startswith(("llm_", "subgoal_", "rag_"))


def audit_conjecture_novelty(store: ExperienceStore) -> dict[str, Any]:
    """Audit conjecture novelty and Pass-1 vs Pass-2 win attribution across `stage8_queue`."""
    rows = store.fetch_stage8_queue(status="PROVED", limit=10000)

    llm_rows = [r for r in rows if str(r.get("source") or "").startswith("llm_proposer:")]
    gen_rows = [r for r in rows if str(r.get("source") or "").startswith("generator:")]
    ext_rows = [r for r in rows if bool(r.get("is_external_open"))]

    pass1_wins = sum(1 for r in rows if not _is_pass2_tactic_label(r.get("winning_tactic")))
    pass2_wins = sum(1 for r in rows if _is_pass2_tactic_label(r.get("winning_tactic")))
    ext_pass1 = sum(1 for r in ext_rows if not _is_pass2_tactic_label(r.get("winning_tactic")))
    ext_pass2 = sum(1 for r in ext_rows if _is_pass2_tactic_label(r.get("winning_tactic")))

    llm_syntactic = {_normalize_lean_skeleton(r.get("lean_target") or "", semantic_family=False) for r in llm_rows}
    llm_families: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in llm_rows:
        fam = _normalize_lean_skeleton(r.get("lean_target") or "", semantic_family=True)
        llm_families[fam].append(r)

    gen_families = {_normalize_lean_skeleton(r.get("lean_target") or "", semantic_family=True) for r in gen_rows}
    ext_families = {_normalize_lean_skeleton(r.get("lean_target") or "", semantic_family=True) for r in ext_rows}

    top_families = [
        {
            "count": len(items),
            "sample_id": int(items[0]["id"]),
            "sample_title": str(items[0].get("title") or ""),
            "winning_tactic": str(items[0].get("winning_tactic") or ""),
            "skeleton": fam[:180],
        }
        for fam, items in sorted(llm_families.items(), key=lambda kv: -len(kv[1]))[:8]
    ]

    llm_pass2 = sum(1 for r in llm_rows if _is_pass2_tactic_label(r.get("winning_tactic")))
    return {
        "total_proved": len(rows),
        "pass1_heuristic_wins": pass1_wins,
        "pass2_neural_wins": pass2_wins,
        "pass2_share_pct": round(100.0 * pass2_wins / max(1, len(rows)), 1),
        "external_proved": len(ext_rows),
        "external_unique_families": len(ext_families),
        "external_pass1_wins": ext_pass1,
        "external_pass2_wins": ext_pass2,
        "generator_proved": len(gen_rows),
        "generator_unique_families": len(gen_families),
        "llm_proved": len(llm_rows),
        "llm_unique_syntactic_skeletons": len(llm_syntactic),
        "llm_distinct_math_families": len(llm_families),
        "llm_pass2_wins": llm_pass2,
        "llm_novelty_ratio": round(len(llm_families) / max(1, len(llm_rows)), 4),
        "top_llm_families": top_families,
    }


def load_blind_audit_suite(pack_path: str | Path | None = None) -> list[dict[str, str]]:
    """Parse untouched MiniF2F / PutnamBench theorem items from a `.lean` pack without enqueueing."""
    p = Path(pack_path) if pack_path is not None else DEFAULT_BLIND_AUDIT_PACK
    if not p.is_file():
        return []
    raw = p.read_text(encoding="utf-8")
    header_lines: list[str] = []
    body_lines: list[str] = []
    for ln in raw.splitlines():
        st = ln.strip()
        if st.startswith(("import ", "open ", "set_option ")) and not body_lines:
            header_lines.append(st)
        else:
            body_lines.append(ln)
    prefix = "\n".join(header_lines) + "\n\n" if header_lines else "import Mathlib.Tactic\n\n"

    meta_re = re.compile(r"^\s*--\s*tier:\s*([^\s|]+)\s*\|\s*title:\s*(.+)$")
    thm_re = re.compile(r"^\s*theorem\s+([A-Za-z_][A-Za-z0-9_.']*)\b")
    items: list[dict[str, str]] = []
    pending_meta: dict[str, str] = {}
    cur: list[str] | None = None
    cur_meta: dict[str, str] = {}
    for ln in body_lines:
        mm = meta_re.match(ln)
        if mm:
            pending_meta = {"tier": mm.group(1).strip(), "title": mm.group(2).strip()}
            continue
        if thm_re.match(ln):
            if cur:
                items.append({**cur_meta, "lean_target": prefix + "\n".join(cur).strip()})
            cur = [ln]
            cur_meta = dict(pending_meta)
            pending_meta = {}
        elif cur is not None:
            cur.append(ln)
    if cur:
        items.append({**cur_meta, "lean_target": prefix + "\n".join(cur).strip()})

    for it in items:
        m = re.search(r"(?m)^\s*theorem\s+([A-Za-z_][A-Za-z0-9_.']*)\b", it["lean_target"])
        it["name"] = m.group(1) if m else "blind_thm"
        it.setdefault("tier", "minif2f")
        it.setdefault("title", it["name"])
    return items


def run_discovery_benchmark_audit(
    store: ExperienceStore | None = None,
    *,
    pack_path: str | Path | None = None,
    include_ablation: bool = True,
    max_items: int | None = None,
    timeout_s: float = 45.0,
    on_item: Any | None = None,
) -> dict[str, Any]:
    """Run blind MiniF2F + PutnamBench evaluation with Full-Stack vs Pass-2-Only ablation."""
    t0 = time.perf_counter()
    items = load_blind_audit_suite(pack_path)
    if max_items is not None and max_items > 0:
        items = items[:max_items]

    lean_ok = bool(get_lean_status().get("mathlib_available"))
    if lean_ok and items:
        warmup_lean_kernel()
    prop = OpenAICompatTacticProposer()
    llm_ok = bool(getattr(prop, "is_configured", False))

    results: list[dict[str, Any]] = []
    by_tier: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"total": 0, "full": 0, "pass2_only": 0})
    full_passed = 0
    pass2_passed = 0

    for it in items:
        tier = it["tier"]
        by_tier[tier]["total"] += 1
        if not lean_ok:
            results.append(
                {
                    "name": it["name"],
                    "tier": tier,
                    "title": it["title"],
                    "full_proved": False,
                    "full_tactic": None,
                    "pass2_proved": False,
                    "pass2_tactic": None,
                    "error": "Lean 4 / Mathlib not available",
                }
            )
            continue

        r_full = prove_lean_theorem(
            it["lean_target"],
            store=store,
            proposer=prop if llm_ok else None,
            timeout_s=timeout_s,
            record_memory=False,
            allow_pass1_heuristics=True,
        )
        if r_full.proved:
            full_passed += 1
            by_tier[tier]["full"] += 1

        p2_ok = False
        p2_tac: str | None = None
        if include_ablation and llm_ok:
            if _is_pass2_tactic_label(r_full.winning_label):
                p2_ok = bool(r_full.proved)
                p2_tac = r_full.winning_label
            elif r_full.proved:
                r_p2 = prove_lean_theorem(
                    it["lean_target"],
                    store=store,
                    proposer=prop,
                    timeout_s=timeout_s,
                    record_memory=False,
                    allow_pass1_heuristics=False,
                )
                p2_ok = r_p2.proved
                p2_tac = r_p2.winning_label
            if p2_ok:
                pass2_passed += 1
                by_tier[tier]["pass2_only"] += 1

        item_rec = {
            "name": it["name"],
            "tier": tier,
            "title": it["title"],
            "full_proved": r_full.proved,
            "full_tactic": r_full.winning_label,
            "full_ms": r_full.elapsed_ms,
            "pass2_proved": p2_ok,
            "pass2_tactic": p2_tac,
            "error": "" if r_full.proved else (r_full.error_summary or "")[:180],
        }
        results.append(item_rec)
        if on_item is not None:
            on_item(len(results), len(items), item_rec)

    total = len(items)
    return {
        "lean_available": lean_ok,
        "llm_configured": llm_ok,
        "llm_model": prop.model,
        "ablation_ran": bool(include_ablation and llm_ok and lean_ok),
        "total": total,
        "full_passed": full_passed,
        "full_rate_pct": round(100.0 * full_passed / max(1, total), 1),
        "pass2_only_passed": pass2_passed,
        "pass2_only_rate_pct": round(100.0 * pass2_passed / max(1, total), 1),
        "by_tier": dict(by_tier),
        "novelty_audit": audit_conjecture_novelty(store) if store is not None else {},
        "items": results,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
