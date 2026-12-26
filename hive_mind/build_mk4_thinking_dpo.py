"""Harvest & audit the ScienceBot Mk4 Continual <think>-Contrastive DPO dataset.

Run anytime (now or when Mk3 hits 500 / 1,000 Verified Findings on the A40 Pod):
    python c:\\dt\\hive_mind\\build_mk4_thinking_dpo.py
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR / "memory" / "training"

LIVE_CONTRAST_FILE = TRAIN_DIR / "mk3_think_contrast_dpo.jsonl"
TEACHER_REPAIRED_DPO_FILE = TRAIN_DIR / "mk4_teacher_repaired_dpo.jsonl"
TEACHER_SFT_FILE = TRAIN_DIR / "mk4_teacher_sft.jsonl"
ONPOLICY_DPO_FILE = TRAIN_DIR / "mk2_onpolicy_dpo.jsonl"
FAILURE_LOG_FILE = TRAIN_DIR / "mk2_failure_log.jsonl"
TARGETED_FIXES_FILE = TRAIN_DIR / "mk2_targeted_fixes_dpo.jsonl"
MK3_DPO_ANCHOR_FILE = TRAIN_DIR / "mk3_dpo_pairs.jsonl"
MK3_SFT_ANCHOR_FILE = TRAIN_DIR / "mk3_sft_train.jsonl"
LIVE_MK3_SFT_FILE = TRAIN_DIR / "mk3_live_three_laws_sft.jsonl"

OUT_MK4_DPO = TRAIN_DIR / "mk4_thinking_dpo.jsonl"
OUT_MK4_WARMUP_SFT = TRAIN_DIR / "mk4_replay_warmup_sft.jsonl"
OUT_MK4_MANIFEST = TRAIN_DIR / "mk4_dataset_manifest.json"

UNIFIED_WRITER_SYSTEM = (
    "You are ScienceBot Experimental Physicist. Inside <think>, apply the THREE LAWS OF HYPOTHESIS "
    "([OBSERVE] -> [COMPARE] -> [CONCLUDE: Hypothesis]) and check SI units, sign conventions "
    "(e.g. 1/T1 - 1/T2 > 0 for T2 > T1), and invariants. Assert ONLY physical/algebraic invariants "
    "(np.isfinite, positivity—never assert guessed numeric bounds!), then output complete valid JSON."
)


def _extract_think_and_body(raw: str) -> Tuple[str, str]:
    txt = (raw or "").strip()
    m = re.search(r"<think>(.*?)</think>", txt, flags=re.DOTALL | re.IGNORECASE)
    if not m:
        return "", txt
    think = m.group(1).strip()
    body = (txt[: m.start()] + txt[m.end() :]).strip()
    return think, body


def _parse_json_body(body: str) -> Optional[Dict[str, Any]]:
    s = (body or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    start = s.find("{")
    end = s.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(s[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _normalize_prompt(prompt_field: Any) -> List[Dict[str, str]]:
    msgs: List[Dict[str, str]] = []
    if isinstance(prompt_field, list):
        for m in prompt_field:
            if isinstance(m, dict) and m.get("role") and m.get("content") is not None:
                role = str(m["role"]).strip()
                content = str(m["content"]).strip()
                if role == "system" and "ScienceBot Mk2" in content:
                    content = UNIFIED_WRITER_SYSTEM
                msgs.append({"role": role, "content": content})
    elif isinstance(prompt_field, str):
        p = prompt_field.strip()
        if "\n\n" in p and p.startswith("You are "):
            sys_p, usr_p = p.split("\n\n", 1)
            sys_clean = UNIFIED_WRITER_SYSTEM if "ScienceBot Mk2" in sys_p else sys_p.strip()
            msgs = [
                {"role": "system", "content": sys_clean},
                {"role": "user", "content": usr_p.strip()},
            ]
        else:
            msgs = [
                {"role": "system", "content": UNIFIED_WRITER_SYSTEM},
                {"role": "user", "content": p},
            ]
    return msgs


def _format_turn(think: str, body: str) -> str:
    return f"<think>\n{think.strip()}\n</think>\n\n{body.strip()}"


def _synthesize_think_from_json(obj: Dict[str, Any]) -> str:
    v_txt = str(obj.get("variables_and_assumptions") or obj.get("insight") or "")[:180]
    m_txt = str(obj.get("math_derivation") or obj.get("hypothesis") or "")[:200]
    e_txt = str(obj.get("error_and_verdict") or obj.get("mini_experiment") or "")[:160]
    return (
        f"[OBSERVE] {v_txt}\n"
        f"[COMPARE & EQUATIONS] {m_txt}\n"
        f"[INVARIANT CHECK] Verify SI units, signs, and assert only np.isfinite / physical positivity. {e_txt}"
    ).strip()


def _is_clean_chosen(chosen_raw: str) -> Tuple[bool, str]:
    think, body = _extract_think_and_body(chosen_raw)
    if len(think.split()) < 8:
        return False, "missing_or_tiny_think"
    obj = _parse_json_body(body)
    if obj is None:
        return False, "truncated_or_invalid_json"
    code = str(obj.get("experiment_code") or "").strip()
    if len(code) < 15:
        return False, "missing_experiment_code"
    return True, _format_turn(think, json.dumps(obj, ensure_ascii=False))


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def harvest_mk4_datasets(replay_ratio: float = 0.18, seed: int = 42) -> Dict[str, Any]:
    rng = random.Random(seed)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)

    dpo_rows: List[Dict[str, Any]] = []
    skipped = Counter()
    seen_hashes: set[str] = set()

    def _add_pair(family: str, prompt_raw: Any, chosen_raw: str, rejected_raw: str) -> bool:
        msgs = _normalize_prompt(prompt_raw)
        if not msgs or not any(m["role"] == "user" for m in msgs):
            skipped["bad_prompt"] += 1
            return False
        ok_c, norm_chosen = _is_clean_chosen(chosen_raw)
        if not ok_c:
            skipped[norm_chosen] += 1
            return False
        r_think, r_body = _extract_think_and_body(rejected_raw)
        if not r_think:
            r_think = "[OBSERVE] Skipped explicit unit/sign/invariant verification before coding."
        norm_rejected = _format_turn(r_think, r_body if r_body else str(rejected_raw).strip())
        if norm_chosen == norm_rejected:
            skipped["identical_pair"] += 1
            return False
        key = hashlib.sha1(
            (json.dumps(msgs, sort_keys=True) + "||" + norm_chosen[:400] + "||" + norm_rejected[:300]).encode("utf-8")
        ).hexdigest()
        if key in seen_hashes:
            skipped["duplicate"] += 1
            return False
        seen_hashes.add(key)
        dpo_rows.append(
            {
                "family": family,
                "prompt": msgs,
                "chosen": norm_chosen,
                "rejected": norm_rejected,
            }
        )
        return True

    # 1. Live Mk3 <think> contrast pairs from A40 Pod / ScienceBot runs
    for rec in _load_jsonl(LIVE_CONTRAST_FILE):
        fam = f"live_{rec.get('family', 'think_contrast')}"
        _add_pair(fam, rec.get("prompt"), str(rec.get("chosen") or ""), str(rec.get("rejected") or ""))

    # 1b. Qwen3-32B Teacher-Repaired Mk3 Failure DPO pairs (sandbox + referee verified!)
    for rec in _load_jsonl(TEACHER_REPAIRED_DPO_FILE):
        fam = str(rec.get("family") or "teacher_qwen3_32b_vs_mk3_failure")
        _add_pair(fam, rec.get("prompt"), str(rec.get("chosen") or ""), str(rec.get("rejected") or ""))

    # 2. On-policy diagnostic self-repair pairs (reconstructing <think> from failure_log when needed)
    fail_by_q: Dict[str, List[Dict[str, Any]]] = {}
    for frec in _load_jsonl(FAILURE_LOG_FILE):
        q = str(frec.get("question") or "").strip()
        if q:
            fail_by_q.setdefault(q, []).extend(frec.get("failures") or [])

    for rec in _load_jsonl(ONPOLICY_DPO_FILE):
        p_raw = rec.get("prompt")
        c_raw = str(rec.get("chosen") or "")
        r_raw = str(rec.get("rejected") or "")
        c_think, c_body = _extract_think_and_body(c_raw)
        if not c_think:
            c_obj = _parse_json_body(c_body)
            if c_obj:
                c_raw = _format_turn(_synthesize_think_from_json(c_obj), c_body)
        r_think, r_body = _extract_think_and_body(r_raw)
        if not r_think:
            msgs_tmp = _normalize_prompt(p_raw)
            usr_q = next((m["content"] for m in msgs_tmp if m["role"] == "user"), "")
            matched_f = fail_by_q.get(usr_q) or []
            recov_think = str(matched_f[0].get("thinking") or "").strip() if matched_f else ""
            if not recov_think:
                recov_think = "[OBSERVE] Jumped straight to code with an unchecked sign or guessed assert bound."
            r_raw = _format_turn(recov_think, r_body)
        _add_pair("onpolicy_diagnostic_self_repair", p_raw, c_raw, r_raw)

    # 3. Targeted <think> habit sharpener (anti-guessed-assert, chemistry sign checks, Kelvin T^4, Mazes)
    for rec in _load_jsonl(TARGETED_FIXES_FILE):
        _add_pair("targeted_think_habit_fix", rec.get("prompt"), str(rec.get("chosen") or ""), str(rec.get("rejected") or ""))

    core_think_count = len(dpo_rows)

    # 4. Stratified Verified Mk3 Replay Buffer (~18% of final corpus) to anchor physics knowledge
    anchor_pool = _load_jsonl(MK3_DPO_ANCHOR_FILE)
    if anchor_pool and core_think_count > 0:
        target_replay = max(150, int(round(core_think_count * replay_ratio / max(0.05, 1.0 - replay_ratio))))
        by_fam: Dict[str, List[Dict[str, Any]]] = {}
        for r in anchor_pool:
            by_fam.setdefault(str(r.get("family") or "mk3_anchor"), []).append(r)
        per_fam = max(2, target_replay // max(1, len(by_fam)))
        sampled_anchors: List[Dict[str, Any]] = []
        for fam, items in sorted(by_fam.items()):
            picks = rng.sample(items, min(len(items), per_fam))
            sampled_anchors.extend(picks)
        rng.shuffle(sampled_anchors)
        for rec in sampled_anchors[:target_replay]:
            _add_pair(
                f"replay_{rec.get('family', 'mk3_anchor')}",
                rec.get("prompt"),
                str(rec.get("chosen") or ""),
                str(rec.get("rejected") or ""),
            )

    rng.shuffle(dpo_rows)
    with OUT_MK4_DPO.open("w", encoding="utf-8") as f:
        for row in dpo_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 5. Optional lightweight SFT replay warmup (live Mk3 Three-Laws + multi-turn active experiments)
    warmup_sft: List[Dict[str, Any]] = []
    for rec in _load_jsonl(LIVE_MK3_SFT_FILE)[-200:]:
        msgs = rec.get("messages")
        if isinstance(msgs, list) and len(msgs) >= 2:
            warmup_sft.append({"messages": msgs, "source": "live_mk3_verified"})
    sft_anchors = _load_jsonl(MK3_SFT_ANCHOR_FILE)
    if sft_anchors:
        for rec in rng.sample(sft_anchors, min(250, len(sft_anchors))):
            msgs = rec.get("messages")
            if isinstance(msgs, list) and len(msgs) >= 2:
                warmup_sft.append({"messages": msgs, "source": "mk3_sft_replay"})
    rng.shuffle(warmup_sft)
    with OUT_MK4_WARMUP_SFT.open("w", encoding="utf-8") as f:
        for row in warmup_sft:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    fam_counts = Counter(r["family"] for r in dpo_rows)
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "mk4_thinking_dpo_file": str(OUT_MK4_DPO),
        "mk4_thinking_dpo_pairs": len(dpo_rows),
        "core_thinking_adjustment_pairs": core_think_count,
        "mk3_replay_anchor_pairs": len(dpo_rows) - core_think_count,
        "mk4_warmup_sft_rows": len(warmup_sft),
        "family_counts": dict(fam_counts.most_common()),
        "filtered_invalid_or_truncated": dict(skipped),
        "recommended_mk4_continual_dpo_command": (
            "MODEL_NAME=sciencebot-mk4 "
            "BASE_MODEL=lamonster87/sciencebot-4b-gguf "
            "BASE_GGUF_FILE=sciencebot-mk3.Q4_K_M.gguf "
            "TOKENIZER_MODEL=Qwen/Qwen3-4B "
            "SKIP_SFT=1 "
            "DPO_FILE=mk4_thinking_dpo.jsonl "
            "DPO_LR=3e-6 DPO_BETA=0.15 DPO_BATCH=2 DPO_ACCUM=4 DPO_EPOCHS=1 "
            "UPLOAD_MERGED_BF16=1 "
            "python3 -u train_qwen3_4b_ddp.py"
        ),
    }
    OUT_MK4_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    summary = harvest_mk4_datasets()
    print(json.dumps(summary, indent=2))
