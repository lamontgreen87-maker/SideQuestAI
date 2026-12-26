"""Combine ScienceBot Mk4 datasets + live verified Mk4 science.db runs + MathWhiz proof/trace bundles for ScienceBot Mk5."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR / "memory" / "training"
DB_FILE = BASE_DIR / "memory" / "science.db"
MATHWHIZ_DIR = Path(os.getenv("MATHWHIZ_DIR", str(BASE_DIR.parent / "mathwhiz")))
MATHWHIZ_SRC = Path(os.getenv("MATHWHIZ_SRC_DIR", str(MATHWHIZ_DIR / "src")))
MATHWHIZ_DB = Path(os.getenv("MATH_WHIZ_DB", str(MATHWHIZ_DIR / "data" / "math_whiz.db")))

from build_mk4_8b_dataset import WRITER_SYS, build_8b_datasets  # noqa: E402


def _norm_messages(msgs: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    out = []
    for m in msgs:
        if isinstance(m, dict) and m.get("role") and m.get("content") is not None:
            out.append({"role": str(m["role"]), "content": str(m["content"])})
    return out


def _msg_hash(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _extract_new_mk4_db_sft(db_path: Path, seen_hashes: set[str], max_per_title: int = 3) -> List[Dict[str, Any]]:
    """Harvest verified Mk4-8B runs with non-empty <think> traces and verified Python code from science.db."""
    if not db_path.is_file():
        return []
    rows_out: List[Dict[str, Any]] = []
    title_counts: Dict[str, int] = {}
    conn = sqlite3.connect(db_path, timeout=20.0)
    try:
        conn.row_factory = sqlite3.Row
        q = conn.execute(
            """
            SELECT title, domain, insight, hypothesis, mini_experiment, experiment_code,
                   open_question, critic_takeaway, confidence, think_trace, scout_angle, source_title
            FROM articles
            WHERE sciencebot_version LIKE 'sciencebot-mk4%'
              AND verified = 1
              AND experiment_passed = 1
              AND length(trim(coalesce(experiment_code, ''))) > 40
              AND length(trim(coalesce(think_trace, ''))) > 20
            ORDER BY novelty_score DESC, rowid DESC
            """
        ).fetchall()
    finally:
        conn.close()

    for r in q:
        title = str(r["title"] or "").strip()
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
        user_msg += "Formulate a falsifiable hypothesis, verify via Python sandbox, and output clean JSON."
        rec = {
            "messages": [
                {"role": "system", "content": WRITER_SYS},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": f"{think}\n\n{json.dumps(payload, ensure_ascii=False)}"},
            ]
        }
        h = _msg_hash(rec["messages"])
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        if tpfx:
            title_counts[tpfx] = title_counts.get(tpfx, 0) + 1
        rows_out.append(rec)
    return rows_out


def build_mk5_combined(max_mathwhiz_sft: int = 2500, max_mathwhiz_dpo: int = 1200) -> Dict[str, Any]:
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Refresh Mk4 base SFT + Method DPO
    mk4_stats = build_8b_datasets()

    # Optional: refresh RLVR prompts if builder exists
    rlvr_builder = BASE_DIR / "build_mk4_grpo_rlvr.py"
    if rlvr_builder.is_file():
        try:
            import build_mk4_grpo_rlvr  # type: ignore
            if hasattr(build_mk4_grpo_rlvr, "main"):
                build_mk4_grpo_rlvr.main()
        except Exception:
            pass

    sft_rows: List[Dict[str, Any]] = []
    seen_sft: set[str] = set()

    def _load_sft_file(path: Path, cap: int | None = None) -> int:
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
            msgs = _norm_messages(obj.get("messages") or [])
            if len(msgs) < 2:
                continue
            h = _msg_hash(msgs)
            if h in seen_sft:
                continue
            seen_sft.add(h)
            sft_rows.append({"messages": msgs})
            added += 1
            if cap is not None and added >= cap:
                break
        return added

    mk4_sft_added = _load_sft_file(TRAIN_DIR / "mk4_8b_sft.jsonl")
    new_db_sft = _extract_new_mk4_db_sft(DB_FILE, seen_sft)
    sft_rows.extend(new_db_sft)

    dpo_rows: List[Dict[str, Any]] = []
    seen_dpo: set[str] = set()

    def _load_dpo_file(path: Path, cap: int | None = None) -> int:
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
            dpo_rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
            added += 1
            if cap is not None and added >= cap:
                break
        return added

    mk4_method_dpo_added = _load_dpo_file(TRAIN_DIR / "mk4_8b_method_dpo.jsonl")
    mk4_think_dpo_added = _load_dpo_file(TRAIN_DIR / "mk4_thinking_dpo.jsonl")

    # 2. Export & combine MathWhiz verified proof/trace corpus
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
        mw_sft_added = _load_sft_file(Path(mw_rep["sft_path"]), cap=max_mathwhiz_sft)
        mw_dpo_added = _load_dpo_file(Path(mw_rep["dpo_path"]), cap=max_mathwhiz_dpo)

    out_sft = TRAIN_DIR / "mk5_combined_sft.jsonl"
    out_dpo = TRAIN_DIR / "mk5_combined_dpo.jsonl"
    out_rlvr = TRAIN_DIR / "mk5_combined_rlvr.jsonl"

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
        "mk4_sft": mk4_sft_added,
        "new_mk4_db_sft": len(new_db_sft),
        "mathwhiz_sft": mw_sft_added,
        "combined_sft": len(sft_rows),
        "mk4_method_dpo": mk4_method_dpo_added,
        "mk4_think_dpo": mk4_think_dpo_added,
        "mathwhiz_dpo": mw_dpo_added,
        "combined_dpo": len(dpo_rows),
        "combined_rlvr": rlvr_count,
        "outputs": {
            "sft": str(out_sft),
            "dpo": str(out_dpo),
            "rlvr": str(out_rlvr),
        },
    }
    (TRAIN_DIR / "mk5_combined_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(build_mk5_combined(), indent=2))
