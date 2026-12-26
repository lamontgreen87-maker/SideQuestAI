"""Balanced ScienceBot Mk6 Dataset Builder (ScienceBot + MathWhiz Formal Math-Physics & Proofs).

Builds balanced, domain-tagged SFT / DPO / RLVR corpora for `sciencebot-mk6-8b`:
1. Refreshes ScienceBot curated SFT + Method DPO (`build_mk4_8b_dataset.py`) and extended RLVR prompts
   including Buckingham-Pi nondimensional scaling and Lyapunov ODE dissipation (`build_mk4_grpo_rlvr.py`).
2. Harvests verified `sciencebot-mk4%` + `sciencebot-mk5%` runs from `science.db`, prioritizing
   reproducible `publishable_drafts` leads cleanly.
3. Exports MathWhiz verified traces and prioritizes mathematical-physics (`math_physics`), graduate Mathlib
   (`stage4_mathlib`), and Stage 8 competition proofs while balancing ScienceBot vs MathWhiz volume so neither
   side starves the other.
4. Appends real dimensional-violation DPO pairs from `memory/mathwhiz_dimension_failures.jsonl` (if present).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
MEM_DIR = BASE_DIR / "memory"
TRAIN_DIR = MEM_DIR / "training"
DB_FILE = MEM_DIR / "science.db"
PUBLISH_INDEX = MEM_DIR / "publishable_drafts" / "index.json"
DIM_FAIL_FILE = MEM_DIR / "mathwhiz_dimension_failures.jsonl"
MATHWHIZ_DIR = Path(os.getenv("MATHWHIZ_DIR", str(BASE_DIR.parent / "mathwhiz")))
MATHWHIZ_SRC = Path(os.getenv("MATHWHIZ_SRC_DIR", str(MATHWHIZ_DIR / "src")))
MATHWHIZ_DB = Path(os.getenv("MATH_WHIZ_DB", str(MATHWHIZ_DIR / "data" / "math_whiz.db")))

from build_mk4_8b_dataset import WRITER_SYS, build_8b_datasets  # noqa: E402
from build_mk4_grpo_rlvr import build_rlvr_dataset  # noqa: E402
import science_bot as _sb_guard  # noqa: E402


def _is_dirty_training_article(title: str, insight: str, exp_output: str = "") -> Optional[str]:
    """Reject pre-guard prompt-leakage, floating-point underflow, or sign-inversion rows from Mk7 SFT."""
    if _sb_guard._looks_like_prompt_leak_title(title):
        return "prompt_leak_title"
    return (
        _sb_guard._has_prompt_leak_insight(insight)
        or _sb_guard._has_underflow_signal_confirmation(insight, exp_output)
        or _sb_guard._has_direction_or_holdout_contradiction(insight, exp_output)
    )


def _norm_messages(msgs: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    out = []
    for m in msgs:
        if isinstance(m, dict) and m.get("role") and m.get("content") is not None:
            out.append({"role": str(m["role"]), "content": str(m["content"])})
    return out


def _msg_hash(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _load_reproducible_ids() -> set[str]:
    if not PUBLISH_INDEX.is_file():
        return set()
    try:
        items = json.loads(PUBLISH_INDEX.read_text(encoding="utf-8"))
        return {str(it.get("id") or "") for it in items if isinstance(it, dict) and it.get("reproducible")}
    except Exception:
        return set()


def _extract_verified_db_sft(
    db_path: Path,
    seen_hashes: set[str],
    max_per_title: int = 3,
    stats_out: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    if not db_path.is_file():
        return []
    repro_ids = _load_reproducible_ids()
    rows_out: List[Dict[str, Any]] = []
    title_counts: Dict[str, int] = {}
    filtered_dirty = 0
    conn = sqlite3.connect(db_path, timeout=20.0)
    try:
        conn.row_factory = sqlite3.Row
        q = conn.execute(
            """
            SELECT id, title, domain, insight, hypothesis, mini_experiment, experiment_code, experiment_output,
                   open_question, critic_takeaway, confidence, think_trace, scout_angle, source_title,
                   sciencebot_version, novelty_score
            FROM articles
            WHERE (sciencebot_version LIKE 'sciencebot-mk4%' OR sciencebot_version LIKE 'sciencebot-mk5%' OR sciencebot_version LIKE 'sciencebot-mk6%')
              AND verified = 1
              AND experiment_passed = 1
              AND length(trim(coalesce(experiment_code, ''))) > 40
              AND length(trim(coalesce(think_trace, ''))) > 20
            ORDER BY novelty_score DESC, rowid DESC
            """
        ).fetchall()
    finally:
        conn.close()

    # Put reproducible bundle runs first so highest empirical quality survives title-prefix caps
    ordered = sorted(q, key=lambda r: (1 if str(r["id"]) in repro_ids else 0, int(r["novelty_score"] or 0)), reverse=True)
    for r in ordered:
        title = str(r["title"] or "").strip()
        insight_txt = str(r["insight"] or "")
        exp_out_txt = str(r["experiment_output"] or "")
        if _is_dirty_training_article(title, insight_txt, exp_out_txt):
            filtered_dirty += 1
            continue
        tpfx = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()[:42]
        if tpfx and title_counts.get(tpfx, 0) >= max_per_title:
            continue
        think = str(r["think_trace"] or "").strip()
        if "</think>" in think and "<think>" not in think:
            think = "<think>\n" + think
        elif "<think>" not in think:
            think = f"<think>\n{think}\n</think>"
        payload = {
            "title": title,
            "domain": str(r["domain"] or "Physics"),
            "insight": str(r["insight"] or ""),
            "hypothesis": str(r["hypothesis"] or ""),
            "mini_experiment": str(r["mini_experiment"] or ""),
            "experiment_code": str(r["experiment_code"] or ""),
            "open_question": str(r["open_question"] or ""),
            "critic_takeaway": str(r["critic_takeaway"] or ""),
            "confidence": str(r["confidence"] or "High"),
        }
        src_hint = str(r["source_title"] or title).strip()
        scout_hint = str(r["scout_angle"] or "").strip()
        user_msg = f"Domain: {payload['domain']}\nMission / Paper: {src_hint}\n"
        if scout_hint:
            user_msg += f"Scout Brief: {scout_hint[:600]}\n"
        user_msg += "Formulate a falsifiable hypothesis, verify via Python sandbox, check SI dimensions, and output clean JSON."
        rec = {
            "source_bucket": "sciencebot_repro_db" if str(r["id"]) in repro_ids else "sciencebot_db",
            "messages": [
                {"role": "system", "content": WRITER_SYS},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": f"{think}\n\n{json.dumps(payload, ensure_ascii=False)}"},
            ],
        }
        h = _msg_hash(rec["messages"])
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        if tpfx:
            title_counts[tpfx] = title_counts.get(tpfx, 0) + 1
        rows_out.append(rec)
    if stats_out is not None:
        stats_out["filtered_dirty_db_sft"] = filtered_dirty
    return rows_out


def _priority_sort_mathwhiz_sft(row: Dict[str, Any]) -> tuple[int, int]:
    dom = str(row.get("domain") or "").lower()
    rung = str(row.get("rung") or "").lower()
    is_mp = 1 if ("math_physics" in dom or "math_physics" in rung) else 0
    is_grad = 1 if ("stage4" in rung or "stage8" in rung or "frontier" in rung) else 0
    return (is_mp, is_grad)


def _extract_dimensional_dpo_pairs(seen_dpo: set[str]) -> List[Dict[str, Any]]:
    if not DIM_FAIL_FILE.is_file():
        return []
    pairs: List[Dict[str, Any]] = []
    for ln in DIM_FAIL_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        errs = obj.get("errors") or []
        deriv = str(obj.get("math_derivation") or "").strip()
        vars_txt = str(obj.get("variables_and_assumptions") or "").strip()
        if not errs or not deriv:
            continue
        prompt = [
            {"role": "system", "content": WRITER_SYS},
            {"role": "user", "content": f"Variables: {vars_txt[:400]}\nCheck SI dimensional consistency before emitting:\n{deriv[:500]}"},
        ]
        chosen = (
            "<think>\n"
            f"SI dimensional check flagged an error: {errs[0]}. Rewrite every summed/equated term to share identical SI dimensions "
            "and ensure arguments to exp/log/trig are strictly dimensionless.\n"
            "</think>\n"
            '{"status": "DIMENSIONAL_REPAIR_REQUIRED", "fix": "Align SI units across terms before Python execution."}'
        )
        rejected = f"<think>\nEquation looks fine numerically.\n</think>\n{deriv[:700]}"
        h = _msg_hash([prompt, chosen[:200], rejected[:200]])
        if h in seen_dpo:
            continue
        seen_dpo.add(h)
        pairs.append({"family": "mathwhiz_dimensional_gate", "prompt": prompt, "chosen": chosen, "rejected": rejected})
    return pairs


def build_mk6_combined(
    *,
    mathwhiz_sft_ratio: float = 1.05,
    max_mathwhiz_sft: int = 2200,
    max_mathwhiz_dpo: int = 1000,
) -> Dict[str, Any]:
    """Assemble balanced Mk6 SFT/DPO/RLVR files without allowing either bot to dominate the mixture."""
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    mk4_stats = build_8b_datasets()
    rlvr_stats = build_rlvr_dataset()

    sft_rows: List[Dict[str, Any]] = []
    seen_sft: set[str] = set()

    def _load_sft_file(path: Path, bucket: str, cap: int | None = None, sort_key: Any = None) -> int:
        if not path.is_file():
            return 0
        raw_objs: List[Dict[str, Any]] = []
        for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    raw_objs.append(obj)
            except Exception:
                continue
        if sort_key is not None:
            raw_objs.sort(key=sort_key, reverse=True)
        added = 0
        for obj in raw_objs:
            msgs = _norm_messages(obj.get("messages") or [])
            if len(msgs) < 2:
                continue
            if bucket == "sciencebot_base":
                asst_txt = str(msgs[-1].get("content") or "")
                if _sb_guard._has_prompt_leak_insight(asst_txt):
                    filter_stats["filtered_dirty_base_sft"] = filter_stats.get("filtered_dirty_base_sft", 0) + 1
                    continue
            h = _msg_hash(msgs)
            if h in seen_sft:
                continue
            seen_sft.add(h)
            sft_rows.append({"source_bucket": bucket, "messages": msgs})
            added += 1
            if cap is not None and added >= cap:
                break
        return added

    filter_stats: Dict[str, int] = {"filtered_dirty_base_sft": 0, "filtered_dirty_db_sft": 0}
    mk4_sft_added = _load_sft_file(TRAIN_DIR / "mk4_8b_sft.jsonl", "sciencebot_base")
    new_db_sft = _extract_verified_db_sft(DB_FILE, seen_sft, stats_out=filter_stats)
    sft_rows.extend(new_db_sft)

    lawrence_onramp_stats = {"sft_rows": 0, "dpo_rows": 0}
    lawrence_sft_added = 0
    lawrence_db_path = MEM_DIR / "lawrence.db"
    if lawrence_db_path.is_file():
        try:
            from lawrence_training_onramp import export_lawrence_universe_corpora

            lawrence_onramp_stats = export_lawrence_universe_corpora(
                lawrence_db=lawrence_db_path,
                train_dir=TRAIN_DIR,
            )
            lawrence_sft_added = _load_sft_file(
                Path(lawrence_onramp_stats["sft_file"]),
                "lawrence_universe",
            )
        except Exception:
            pass

    sci_sft_total = mk4_sft_added + len(new_db_sft) + lawrence_sft_added
    dyn_mw_cap = min(int(max_mathwhiz_sft), max(600, int(round(sci_sft_total * float(mathwhiz_sft_ratio)))))

    dpo_rows: List[Dict[str, Any]] = []
    seen_dpo: set[str] = set()

    def _load_dpo_file(path: Path, family_default: str, cap: int | None = None) -> int:
        if not path.is_file():
            return 0
        added = 0
        for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            prompt = obj.get("prompt")
            chosen = str(obj.get("chosen") or "").strip()
            rejected = str(obj.get("rejected") or "").strip()
            if not prompt or not chosen or not rejected:
                continue
            h = _msg_hash([prompt, chosen[:300], rejected[:300]])
            if h in seen_dpo:
                continue
            seen_dpo.add(h)
            dpo_rows.append({"family": obj.get("family") or family_default, "prompt": prompt, "chosen": chosen, "rejected": rejected})
            added += 1
            if cap is not None and added >= cap:
                break
        return added

    mk4_method_dpo_added = _load_dpo_file(TRAIN_DIR / "mk4_8b_method_dpo.jsonl", "sciencebot_method")
    mk4_think_dpo_added = _load_dpo_file(TRAIN_DIR / "mk4_thinking_dpo.jsonl", "sciencebot_think", cap=400)
    dim_dpo_rows = _extract_dimensional_dpo_pairs(seen_dpo)
    dpo_rows.extend(dim_dpo_rows)
    lawrence_dpo_added = 0
    if lawrence_onramp_stats.get("dpo_file"):
        lawrence_dpo_added = _load_dpo_file(Path(lawrence_onramp_stats["dpo_file"]), "lawrence_refutation_guard")
    sci_dpo_total = mk4_method_dpo_added + mk4_think_dpo_added + len(dim_dpo_rows) + lawrence_dpo_added
    dyn_mw_dpo_cap = min(int(max_mathwhiz_dpo), max(400, int(round(sci_dpo_total * 1.15))))

    mw_sft_added = 0
    mw_dpo_added = 0
    if MATHWHIZ_DB.is_file() and MATHWHIZ_SRC.is_dir():
        if str(MATHWHIZ_SRC) not in sys.path:
            sys.path.insert(0, str(MATHWHIZ_SRC))
        from math_whiz.llm_export import export_llm_finetune_bundle  # type: ignore
        from math_whiz.memory import ExperienceStore  # type: ignore

        mw_store = ExperienceStore(MATHWHIZ_DB)
        mw_out_dir = MATHWHIZ_DIR / "data" / "finetune"
        mw_rep = export_llm_finetune_bundle(mw_store, out_dir=mw_out_dir)
        mw_sft_added = _load_sft_file(Path(mw_rep["sft_path"]), "mathwhiz_formal", cap=dyn_mw_cap, sort_key=_priority_sort_mathwhiz_sft)
        mw_dpo_added = _load_dpo_file(Path(mw_rep["dpo_path"]), "mathwhiz_formal_dpo", cap=dyn_mw_dpo_cap)

    out_sft = TRAIN_DIR / "mk6_combined_sft.jsonl"
    out_dpo = TRAIN_DIR / "mk6_combined_dpo.jsonl"
    out_rlvr = TRAIN_DIR / "mk6_combined_rlvr.jsonl"
    out_sft.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + ("\n" if sft_rows else ""), encoding="utf-8")
    out_dpo.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows) + ("\n" if dpo_rows else ""), encoding="utf-8")

    rlvr_src = TRAIN_DIR / "mk4_grpo_rlvr_prompts.jsonl"
    rlvr_count = 0
    if rlvr_src.is_file():
        lines = [ln for ln in rlvr_src.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        out_rlvr.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        rlvr_count = len(lines)

    summary = {
        "mk4_base_stats": mk4_stats,
        "rlvr_build_stats": rlvr_stats,
        "sciencebot_sft": sci_sft_total,
        "sciencebot_base_sft": mk4_sft_added,
        "verified_db_sft": len(new_db_sft),
        "filtered_dirty_sft": int(filter_stats.get("filtered_dirty_base_sft", 0)) + int(filter_stats.get("filtered_dirty_db_sft", 0)),
        "filter_stats": filter_stats,
        "lawrence_universe_sft": lawrence_sft_added,
        "lawrence_universe_dpo": lawrence_dpo_added,
        "mathwhiz_sft": mw_sft_added,
        "mathwhiz_sft_cap": dyn_mw_cap,
        "combined_sft": len(sft_rows),
        "sciencebot_dpo": sci_dpo_total,
        "dimensional_dpo": len(dim_dpo_rows),
        "mathwhiz_dpo": mw_dpo_added,
        "mathwhiz_dpo_cap": dyn_mw_dpo_cap,
        "combined_dpo": len(dpo_rows),
        "combined_rlvr": rlvr_count,
        "outputs": {
            "sft": str(out_sft),
            "dpo": str(out_dpo),
            "rlvr": str(out_rlvr),
        },
    }
    (TRAIN_DIR / "mk6_combined_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(build_mk6_combined(), indent=2))
