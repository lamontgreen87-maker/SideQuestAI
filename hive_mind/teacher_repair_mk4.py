"""Teacher-Repaired On-Policy Failure Harvester for ScienceBot Mk4.

Takes real failed / topic-switched ScienceBot Mk3 runs from `science.db` (and purged Frankenstein runs)
plus hard `SciBench` university textbook problems, generates gold-standard `<think>` + Python solutions
using `qwen/qwen3-32b` (8x larger Qwen3 Teacher), executes every script in the real Python sandbox,
verifies it through `_scientific_referee_audit` (or exact SciBench numeric answer match), and writes:
  - `memory/training/mk4_teacher_repaired_dpo.jsonl`  (Teacher Verified `chosen` vs Mk3 Failed `rejected`)
  - `memory/training/mk4_teacher_sft.jsonl`           (Gold Teacher `<think>` + verified Python SFT)

Usage:
    python c:\\dt\\hive_mind\\teacher_repair_mk4.py --max-failures 25 --max-scibench 25
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from science_bot import (  # noqa: E402
    _extract_json_obj,
    _run_experiment_code,
    _scientific_referee_audit,
)

TRAIN_DIR = BASE_DIR / "memory" / "training"
SCIBENCH_DIR = BASE_DIR / "memory" / "scibench"
DB_FILE = BASE_DIR / "memory" / "science.db"
PURGED_FILE = TRAIN_DIR / "purged_frankenstein_mk3_rows.jsonl"

OUT_TEACHER_DPO = TRAIN_DIR / "mk4_teacher_repaired_dpo.jsonl"
OUT_TEACHER_SFT = TRAIN_DIR / "mk4_teacher_sft.jsonl"

TEACHER_MODEL = os.getenv("MK4_TEACHER_MODEL", "qwen/qwen3-32b")

WRITER_SYSTEM = (
    "You are ScienceBot Experimental Physicist. Inside <think>, apply the THREE LAWS OF HYPOTHESIS "
    "([OBSERVE] -> [COMPARE] -> [CONCLUDE: Hypothesis]) and check SI units, sign conventions "
    "(e.g. c = 299792.458 km/s when H0 is in km/s/Mpc; 1/T1 - 1/T2 > 0 for T2 > T1), and invariants. "
    "Assert ONLY physical/algebraic invariants (np.isfinite, positivity—never assert guessed numeric bounds!), "
    "never switch topics to unrelated catalogs, and output ONLY complete valid JSON."
)

WORKUP_SYSTEM = (
    "You are ScienceBot Experimental Physicist. Inside <think> (<160 words), check exact SI units, "
    "sign conventions, and governing equations. Then output ONLY valid JSON with keys: "
    '"variables_and_assumptions", "math_derivation", "experiment_code", "error_and_verdict", "workup_and_next_step". '
    "In `experiment_code`, compute the exact numerical answer in Python (`numpy`/`scipy`), assert ONLY `np.isfinite(ans)` "
    "(NEVER assert guessed numeric bounds!), and print `ANSWER=<val>` and `PASS`."
)


def _load_env_map() -> Dict[str, str]:
    env_map = dict(os.environ)
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        for ln in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#") and "=" in ln:
                k, v = ln.split("=", 1)
                env_map.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return env_map


def _call_teacher(system_prompt: str, user_prompt: str, api_key: str, temperature: float = 0.2) -> Optional[str]:
    payload = {
        "model": TEACHER_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": 3200,
        "include_reasoning": True,
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://sidequestai.org",
            "X-Title": "SideQuestAI-Mk4-TeacherRepair",
        },
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    content = str(msg.get("content") or "").strip()
    reasoning = str(msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
    if "<think>" in content and "</think>" in content:
        return content
    if reasoning:
        # Keep <think> concise (<200 words) so Mk4 learns sharp, non-rambling reasoning
        words = reasoning.split()
        if len(words) > 190:
            reasoning = " ".join(words[:185]) + " ..."
        return f"<think>\n{reasoning}\n</think>\n\n{content}"
    return None


def _existing_hashes(path: Path) -> set[str]:
    seen: set[str] = set()
    if not path.exists():
        return seen
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            h = str(obj.get("prompt_hash") or "")
            if h:
                seen.add(h)
        except Exception:
            pass
    return seen


def _collect_mk3_failures(limit: int) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    seen_src: set[str] = set()

    if DB_FILE.exists():
        with sqlite3.connect(DB_FILE, timeout=15.0) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, domain, title, source_title, source_url, scout_angle,
                       hypothesis, insight, mini_experiment, open_question,
                       experiment_code, experiment_output, think_trace, data_first
                FROM articles
                WHERE verified = 0 AND sciencebot_version LIKE 'sciencebot-mk3%'
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit * 3,),
            ).fetchall()
            for r in rows:
                d = dict(r)
                key = (d.get("source_title") or d.get("title") or d["id"]).strip()
                if key in seen_src:
                    continue
                seen_src.add(key)
                candidates.append(d)
                if len(candidates) >= limit:
                    break

    if len(candidates) < limit and PURGED_FILE.exists():
        lines = [ln for ln in PURGED_FILE.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        for ln in reversed(lines):
            try:
                d = json.loads(ln)
            except Exception:
                continue
            # Prefer real arXiv paper runs where Mk3 switched topics to GWTC/Hot Jupititors!
            src_t = str(d.get("source_title") or "").strip()
            if not src_t or src_t in seen_src:
                continue
            seen_src.add(src_t)
            candidates.append(d)
            if len(candidates) >= limit:
                break

    return candidates[:limit]


def _reconstruct_mk3_rejected(row: Dict[str, Any]) -> str:
    tt = str(row.get("think_trace") or "").strip()
    m = re.search(r"\[Sci-Writer <think>\]\s*(.*)", tt, flags=re.S)
    w_think = m.group(1).strip() if m else (tt[:600] if tt else "[OBSERVE] Skipped strict topic/unit check.")
    w_think = re.split(r"\[Sci-Judge <think>\]", w_think)[0].strip()
    rej_obj = {
        "title": row.get("title") or "",
        "domain": row.get("domain") or "",
        "math_derivation": row.get("math_derivation") or "",
        "hypothesis": row.get("hypothesis") or "",
        "mini_experiment": row.get("mini_experiment") or "",
        "experiment_code": row.get("experiment_code") or "",
        "insight": row.get("insight") or "",
        "open_question": row.get("open_question") or "",
    }
    return f"<think>\n{w_think}\n</think>\n\n{json.dumps(rej_obj, ensure_ascii=False)}"


def _repair_one_failure(row: Dict[str, Any], api_key: str, seen: set[str]) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    src_title = str(row.get("source_title") or "").strip()
    domain = str(row.get("domain") or "Physics").strip()
    scout_brief = str(row.get("scout_angle") or "").strip()

    if src_title:
        mission_block = (
            f"Assigned arXiv Paper (STAY 100% ON THIS PAPER'S PHYSICS — DO NOT SWITCH TOPICS!):\n"
            f"Title: {src_title}\n"
            f"Domain: {domain}\n"
            f"Context / Brief: {scout_brief[:700]}\n"
        )
        tool_rule = (
            "Build a self-contained `numpy`/`scipy` numerical experiment (ODE/PDE solver, spectral/matrix model, "
            "parameter sweep, or Monte Carlo null comparison; use `from scipy import stats`) directly modeling THIS "
            "paper's governing equations and physical regime. NEVER load `GWTC_CATALOG_PATH` unless the paper itself is about GWTC mergers!"
        )
        paper_dict = {"title": src_title, "summary": scout_brief}
        obs_probe = ""
    else:
        mission_block = f"Domain: {domain}\nAssigned Empirical Catalog Mission:\n{scout_brief[:900]}\n"
        tool_rule = (
            "Load ONLY the assigned catalog cleanly: "
            "`gwtc = [e for e in json.load(open(os.environ['GWTC_CATALOG_PATH']))['events'] if e.get('mass_1_source') is not None and e.get('mass_2_source') is not None and e.get('final_mass_source') is not None]` "
            "OR `man = json.load(open(os.environ['OPEN_CATALOGS_MANIFEST']))['catalogs']; rows = json.load(open(man[NAME]['file']))`."
        )
        paper_dict = None
        obs_probe = scout_brief

    user_prompt = (
        f"{mission_block}\n"
        "Write a genuine, scientist-grade computational study strictly for THIS mission. "
        "Produce ONLY valid JSON with keys: "
        '"title" (specific original title, no double parentheses), "domain", "math_derivation" (governing equations + SI units), '
        '"hypothesis" (falsifiable H1 vs H0), "mini_experiment", "experiment_code", '
        '"insight" (concrete quantitative conclusion citing exact numbers), "open_question".\n'
        f"{tool_rule}\n"
        "Assert ONLY `np.isfinite(...)` / positivity (never guessed numeric bounds!), never print `PASS = False`, "
        "print concrete measured metrics + `VERDICT=CONFIRMED` or `VERDICT=HONEST_NULL`, and end stdout with `PASS`."
    )
    phash = hashlib.sha1(user_prompt.encode("utf-8")).hexdigest()
    if phash in seen:
        return None

    for attempt in range(2):
        try:
            teacher_raw = _call_teacher(WRITER_SYSTEM, user_prompt, api_key, temperature=0.2 + 0.15 * attempt)
            if not teacher_raw or "<think>" not in teacher_raw:
                continue
            t_obj = _extract_json_obj(teacher_raw)
            if not isinstance(t_obj, dict) or not t_obj.get("experiment_code"):
                continue
            exp_res = _run_experiment_code(str(t_obj["experiment_code"]), timeout_s=25)
            audit = _scientific_referee_audit(t_obj, exp_res, paper_dict, obs_probe, domain)
            if not audit.get("valid"):
                continue
            # Ground exact measured output numbers in Teacher's insight
            t_obj["insight"] = audit.get("grounded_insight") or t_obj.get("insight") or ""
            think_m = re.search(r"<think>(.*?)</think>", teacher_raw, flags=re.S)
            t_think = think_m.group(1).strip() if think_m else ""
            if len(t_think.split()) < 10:
                continue
            chosen_clean = f"<think>\n{t_think}\n</think>\n\n{json.dumps(t_obj, ensure_ascii=False)}"
            rejected_clean = _reconstruct_mk3_rejected(row)
            prompt_msgs = [
                {"role": "system", "content": WRITER_SYSTEM},
                {"role": "user", "content": user_prompt},
            ]
            dpo_rec = {
                "family": "teacher_qwen3_32b_vs_mk3_failure",
                "prompt_hash": phash,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "prompt": prompt_msgs,
                "chosen": chosen_clean,
                "rejected": rejected_clean,
            }
            sft_rec = {
                "prompt_hash": phash,
                "source": "teacher_qwen3_32b_repaired_failure",
                "messages": prompt_msgs + [{"role": "assistant", "content": chosen_clean}],
            }
            return dpo_rec, sft_rec
        except Exception:
            continue
    return None


def _solve_scibench_item(item: Dict[str, Any], api_key: str, seen: set[str]) -> Optional[Dict[str, Any]]:
    prob = str(item.get("problem_text") or "").strip()
    unit = str(item.get("unit") or "").strip()
    ans_str = str(item.get("answer_number") or "").strip()
    book = str(item.get("source") or "scibench").strip()
    try:
        target = float(ans_str)
        if not math.isfinite(target):
            return None
    except Exception:
        return None

    unit_note = f" Express your final numerical `ANSWER` in units of `{unit}`." if unit else ""
    user_prompt = f"{prob}{unit_note}\nCompute the exact numerical value in Python and print `ANSWER=<val>` and `PASS`."
    phash = hashlib.sha1(user_prompt.encode("utf-8")).hexdigest()
    if phash in seen:
        return None

    for attempt in range(2):
        try:
            raw = _call_teacher(WORKUP_SYSTEM, user_prompt, api_key, temperature=0.15 + 0.15 * attempt)
            if not raw or "<think>" not in raw:
                continue
            obj = _extract_json_obj(raw)
            if not isinstance(obj, dict) or not obj.get("experiment_code"):
                continue
            code = str(obj["experiment_code"])
            # Forbid hardcoding the literal target answer directly inside print() without computation
            if f"ANSWER={ans_str}" in code.replace(" ", ""):
                continue
            exp_res = _run_experiment_code(code, timeout_s=20)
            if not exp_res.get("passed"):
                continue
            out = str(exp_res.get("output") or "")
            m = re.search(r"ANSWER\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", out)
            if not m:
                continue
            val = float(m.group(1))
            tol = 0.025 * max(1e-9, abs(target)) if abs(target) > 1e-6 else 1e-7
            if abs(val - target) > tol:
                continue
            think_m = re.search(r"<think>(.*?)</think>", raw, flags=re.S)
            t_think = think_m.group(1).strip() if think_m else ""
            if len(t_think.split()) < 10:
                continue
            clean_turn = f"<think>\n{t_think}\n</think>\n\n{json.dumps(obj, ensure_ascii=False)}"
            return {
                "prompt_hash": phash,
                "source": f"scibench_{book}",
                "target": target,
                "measured": val,
                "messages": [
                    {"role": "system", "content": WORKUP_SYSTEM},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": clean_turn},
                ],
            }
        except Exception:
            continue
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-failures", type=int, default=20)
    ap.add_argument("--max-scibench", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    env_map = _load_env_map()
    api_key = env_map.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY missing in .env")

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    seen_dpo = _existing_hashes(OUT_TEACHER_DPO)
    seen_sft = _existing_hashes(OUT_TEACHER_SFT)

    failures = _collect_mk3_failures(args.max_failures)
    dpo_added, sft_added = 0, 0

    if failures:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_repair_one_failure, row, api_key, seen_dpo) for row in failures]
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None:
                    dpo_rec, sft_rec = res
                    with OUT_TEACHER_DPO.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(dpo_rec, ensure_ascii=False) + "\n")
                    with OUT_TEACHER_SFT.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(sft_rec, ensure_ascii=False) + "\n")
                    dpo_added += 1
                    sft_added += 1

    # Load SciBench non-black-hole university STEM problems (prioritizing chemistry, thermo, matter/nuclear, quantum, stat, physics)
    sb_items: List[Dict[str, Any]] = []
    for bname in ["atkins.json", "chemmc.json", "thermo.json", "matter.json", "quan.json", "stat.json", "fund.json", "class.json"]:
        p = SCIBENCH_DIR / bname
        if p.exists():
            rows = json.loads(p.read_text(encoding="utf-8"))
            for r in rows:
                r["source"] = bname.replace(".json", "")
                sb_items.append(r)

    sb_candidates = [
        it for it in sb_items
        if hashlib.sha1(
            f"{str(it.get('problem_text') or '').strip()}{(' Express your final numerical `ANSWER` in units of `' + str(it.get('unit') or '').strip() + '`.' if str(it.get('unit') or '').strip() else '')}\nCompute the exact numerical value in Python and print `ANSWER=<val>` and `PASS`.".encode("utf-8")
        ).hexdigest() not in seen_sft
    ][: args.max_scibench]

    sb_solved = 0
    if sb_candidates:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_solve_scibench_item, it, api_key, seen_sft) for it in sb_candidates]
            for fut in as_completed(futs):
                srec = fut.result()
                if srec is not None:
                    with OUT_TEACHER_SFT.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(srec, ensure_ascii=False) + "\n")
                    sb_solved += 1

    tot_dpo = sum(1 for ln in OUT_TEACHER_DPO.read_text(encoding="utf-8").splitlines() if ln.strip()) if OUT_TEACHER_DPO.exists() else 0
    tot_sft = sum(1 for ln in OUT_TEACHER_SFT.read_text(encoding="utf-8").splitlines() if ln.strip()) if OUT_TEACHER_SFT.exists() else 0
    print(
        json.dumps(
            {
                "teacher_model": TEACHER_MODEL,
                "mk3_failures_attempted": len(failures),
                "teacher_repaired_dpo_added": dpo_added,
                "scibench_attempted": len(sb_candidates),
                "scibench_verified_sft_added": sb_solved,
                "total_teacher_dpo_pairs": tot_dpo,
                "total_teacher_sft_rows": tot_sft,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
