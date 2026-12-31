"""Build a high-signal Lean 4.36 SFT & DPO dataset for fine-tuning Goedel-Prover-V2-8B.

Curates strictly sorry-free, Lean 4.36 kernel-verified proofs from MathWhiz (`math_whiz.db`):
  1. ALL real benchmark proofs (`comp9:minif2f*`, `pack:*`, `comp9:putnam*`, `comp9:compfiles*`) — upsampled 2x
  2. Non-trivial Stage 8 cooperative helper bridge lemmas (filtering out 1-line rfl/norm_num noise)
  3. Stratified substantive Lean 4.36 `theorem_runs` across geometry, Sobolev/Lyapunov/Bochner analysis,
     mathematical physics, number theory, and algebraic inequalities (capped per source family)
  4. Real Lean 4.36 compiler-error -> repaired-proof trajectories from `contrastive_pairs_json`
     (used for BOTH compiler-feedback SFT and DPO preference pairs)

Formatted in the EXACT prompt/response convention used by `OpenAICompatTacticProposer._is_lean_specialist`
so training matches live `2x4W` inference 100%.
"""
from __future__ import annotations

import json
import os
import random
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
MATHWHIZ_DB = Path(os.getenv("MATHWHIZ_DB", str(BASE_DIR.parent / "mathwhiz" / "data" / "math_whiz.db")))
OUT_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "memory" / "training")))

SFT_OUT = OUT_DIR / "goedel_prover_v2_sft.jsonl"
DPO_OUT = OUT_DIR / "goedel_prover_v2_dpo.jsonl"
EVAL_OUT = OUT_DIR / "goedel_prover_v2_eval_deferred.jsonl"
STATS_OUT = OUT_DIR / "goedel_prover_v2_dataset_stats.json"

SYSTEM_PROMPT = (
    "You are an expert Lean 4 formal theorem prover. "
    "Keep thoughts concise and output the complete Lean 4 proof quickly."
)

_TRIVIAL_ONLY_RE = re.compile(
    r"^\s*(?:rfl|trivial|decide|norm_num|simp|simp_all|ring|omega|linarith|exact\s+\w+)\s*$"
)


def _split_header_and_body(full_code: str) -> Optional[Tuple[str, str]]:
    """Extract (stub_with_by, clean_full_code) anchored at the final top-level theorem/lemma."""
    code = (full_code or "").strip()
    if not code or len(code) < 35:
        return None
    if re.search(r"\b(?:sorry|admit|axiom)\b", code):
        return None
    m_decls = list(re.finditer(r"^\s*(?:private\s+)?(?:theorem|lemma)\b", code, flags=re.MULTILINE))
    if not m_decls:
        return None
    last = m_decls[-1]
    prefix = code[: last.start()]
    tail = code[last.start() :]
    parts = re.split(r":=\s*by\b", tail, maxsplit=1)
    if len(parts) < 2:
        return None
    header = (prefix + parts[0]).rstrip() + " := by"
    body = parts[1].strip("\r\n")
    if not body.strip():
        return None
    # Reject ultra-long proofs that would truncate inside 2048 context
    if len(code) > 3600:
        return None
    return header, code


def _is_trivial_body(body: str) -> bool:
    non_empty = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("--")]
    if not non_empty:
        return True
    if len(non_empty) == 1 and _TRIVIAL_ONLY_RE.match(non_empty[0]):
        return True
    return False


def _make_sft_prompt(header: str, prior_error: str = "") -> str:
    base = f"Complete the following Lean 4 code:\n\n```lean4\n{header}\n  sorry\n```\n\n"
    if prior_error:
        return (
            base
            + "The previous attempt failed with this Lean 4 compiler error. "
            + "Fix the error and output the complete corrected Lean 4 proof (no `sorry`) in a ```lean4 code block:\n"
            + prior_error[:700]
        )
    return base + "Output the complete valid Lean 4 proof (no `sorry`, no `admit`, no `axiom`) inside a ```lean4 code block."


def _make_sft_row(header: str, full_code: str, *, source: str, prior_error: str = "") -> Dict[str, Any]:
    return {
        "source": source,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _make_sft_prompt(header, prior_error=prior_error)},
            {"role": "assistant", "content": f"```lean4\n{full_code.strip()}\n```"},
        ],
    }


def build_dataset(seed: int = 42) -> Dict[str, Any]:
    rng = random.Random(seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(MATHWHIZ_DB))
    cur = con.cursor()

    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    seen_codes: set[str] = set()
    src_counts: Counter[str] = Counter()

    # 1. ALL real benchmark proofs from stage8_queue (MiniF2F, Curated Packs, Putnam, Compfiles) -> 2x weight
    real_rows = cur.execute(
        """
        SELECT id, title, source, proof_code
        FROM stage8_queue
        WHERE status='PROVED'
          AND (source LIKE 'comp9:%' OR source LIKE 'pack:%')
          AND length(trim(coalesce(proof_code, ''))) > 35
        ORDER BY id ASC
        """
    ).fetchall()
    real_kept = 0
    for pid, title, src, code in real_rows:
        parsed = _split_header_and_body(str(code or ""))
        if not parsed:
            continue
        hdr, clean = parsed
        seen_codes.add(clean)
        row = _make_sft_row(hdr, clean, source=f"real_bench:{src}")
        sft_rows.append(row)
        sft_rows.append(row)  # 2x upsample on real benchmark theorems
        src_counts[f"real:{src.split(':')[0]}"] += 1
        real_kept += 1

    # 2. Non-trivial Stage 8 cooperative helper bridge lemmas
    bridge_rows = cur.execute(
        """
        SELECT id, title, source, proof_code
        FROM stage8_queue
        WHERE status='PROVED'
          AND source LIKE 'stage8_bridge:%'
          AND length(trim(coalesce(proof_code, ''))) > 40
        ORDER BY id DESC
        """
    ).fetchall()
    bridge_kept = 0
    for pid, title, src, code in bridge_rows:
        parsed = _split_header_and_body(str(code or ""))
        if not parsed:
            continue
        hdr, clean = parsed
        body = clean.split(":= by", 1)[-1]
        if _is_trivial_body(body) or clean in seen_codes:
            continue
        seen_codes.add(clean)
        sft_rows.append(_make_sft_row(hdr, clean, source="stage8_bridge"))
        src_counts["stage8_bridge"] += 1
        bridge_kept += 1

    # 3. Stratified substantive Lean 4.36 proofs from theorem_runs (diverse families, capped so no template swamps)
    tr_rows = cur.execute(
        """
        SELECT id, title, source, lean4_code, contrastive_pairs_json
        FROM theorem_runs
        WHERE lean4_verified=1
          AND length(trim(coalesce(lean4_code, ''))) > 50
        ORDER BY id DESC
        """
    ).fetchall()

    family_buckets: Dict[str, List[Tuple[str, str, str]]] = {}
    repair_sft_added = 0
    dpo_seen: set[Tuple[str, str]] = set()

    for tid, title, src, code, cp_json in tr_rows:
        src_s = str(src or "other")
        parsed = _split_header_and_body(str(code or ""))
        if parsed:
            hdr, clean = parsed
            body = clean.split(":= by", 1)[-1]
            # Require multi-step or real Mathlib tactics for general theorem_runs
            is_rich = (not _is_trivial_body(body)) and (
                len([ln for ln in body.splitlines() if ln.strip()]) >= 2
                or any(k in body for k in ("have ", "induction ", "field_simp", "nlinarith", "ring_nf", "Real.", "Finset.", "EuclideanGeometry", "abs_dist", "sq_nonneg"))
            )
            if is_rich and clean not in seen_codes:
                fam = src_s.split(":")[0] + ":" + (src_s.split(":")[1] if ":" in src_s else "misc")
                family_buckets.setdefault(fam, []).append((hdr, clean, src_s))

        # Extract compiler-error -> verified-fix SFT & DPO pairs!
        if cp_json and len(str(cp_json)) > 20 and parsed:
            hdr, clean = parsed
            try:
                pairs = json.loads(cp_json)
            except Exception:
                pairs = []
            if isinstance(pairs, list):
                for p in pairs[:2]:
                    if not isinstance(p, dict):
                        continue
                    chosen_t = str(p.get("chosen") or "").strip()
                    rej_t = str(p.get("rejected") or "").strip()
                    err_h = str(p.get("error_hint") or "").strip()
                    if (
                        not chosen_t
                        or not rej_t
                        or not err_h
                        or "REFUTED" in chosen_t
                        or "sorry" in chosen_t
                        or chosen_t == rej_t
                        or "Timed out" in err_h
                    ):
                        continue
                    # Build complete Lean 4 proof for chosen & rejected
                    chosen_full = f"```lean4\n{clean.strip()}\n```"
                    rej_ind = "\n".join("  " + ln.lstrip() for ln in rej_t.splitlines() if ln.strip())
                    rej_full = f"```lean4\n{hdr}\n{rej_ind}\n```"
                    sig = (hdr[:180], rej_t[:80])
                    if sig in dpo_seen:
                        continue
                    dpo_seen.add(sig)
                    prompt_msgs = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": _make_sft_prompt(hdr, prior_error=err_h)},
                    ]
                    dpo_rows.append({
                        "source": f"dpo:{src_s}",
                        "prompt": prompt_msgs,
                        "chosen": [{"role": "assistant", "content": chosen_full}],
                        "rejected": [{"role": "assistant", "content": rej_full}],
                    })
                    if repair_sft_added < 350:
                        sft_rows.append(_make_sft_row(hdr, clean, source=f"repair_sft:{src_s}", prior_error=err_h))
                        src_counts["repair_sft"] += 1
                        repair_sft_added += 1

    # Cap each theorem_runs family so the SFT mix stays sharp & balanced (~1,350 total SFT rows -> ~45 min QLoRA!)
    per_family_cap = {
        "lean_prover:tactic_search": 180,
        "lean_prover:geometry": 150,
    }
    default_cap = 60
    tr_kept = 0
    for fam, items in sorted(family_buckets.items()):
        rng.shuffle(items)
        cap = per_family_cap.get(fam, default_cap)
        for hdr, clean, src_s in items[:cap]:
            if clean in seen_codes:
                continue
            seen_codes.add(clean)
            sft_rows.append(_make_sft_row(hdr, clean, source=f"tr:{fam}"))
            src_counts[f"tr:{fam}"] += 1
            tr_kept += 1

    rng.shuffle(sft_rows)
    # Cap DPO to 500 sharpest compiler-repair pairs
    rng.shuffle(dpo_rows)
    dpo_rows = dpo_rows[:500]

    # 4. Build held-out eval suite of 20 currently DEFERRED real benchmarks (never seen in training!)
    def_rows = cur.execute(
        """
        SELECT id, title, track, source, lean_target
        FROM stage8_queue
        WHERE status='DEFERRED'
          AND (source LIKE 'comp9:minif2f%' OR source LIKE 'pack:%')
          AND length(trim(coalesce(lean_target, ''))) > 35
        ORDER BY id ASC
        """
    ).fetchall()
    rng.shuffle(def_rows)
    eval_rows = [
        {"id": r[0], "title": r[1], "track": r[2], "source": r[3], "lean_target": r[4]}
        for r in def_rows[:20]
    ]
    con.close()

    with SFT_OUT.open("w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with DPO_OUT.open("w", encoding="utf-8") as f:
        for r in dpo_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with EVAL_OUT.open("w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "mathwhiz_db": str(MATHWHIZ_DB),
        "sft_file": str(SFT_OUT),
        "dpo_file": str(DPO_OUT),
        "eval_file": str(EVAL_OUT),
        "sft_total_rows": len(sft_rows),
        "real_benchmarks_included": real_kept,
        "stage8_bridges_included": bridge_kept,
        "theorem_runs_included": tr_kept,
        "repair_sft_included": repair_sft_added,
        "dpo_repair_pairs": len(dpo_rows),
        "heldout_deferred_eval": len(eval_rows),
        "source_breakdown": dict(src_counts.most_common(15)),
    }
    STATS_OUT.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


if __name__ == "__main__":
    info = build_dataset()
    print(json.dumps(info, indent=2))
