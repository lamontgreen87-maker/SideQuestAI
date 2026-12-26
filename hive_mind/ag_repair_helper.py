"""Helper used by Antigravity parallel repair subagents to verify & emit DPO + SFT pairs.

Every repair MUST execute cleanly in Python AND pass `_scientific_referee_audit` with non-trivial math.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from science_bot import (  # noqa: E402
    _extract_json_obj,
    _run_experiment_code,
    _scientific_referee_audit,
)

TRAIN_DIR = BASE_DIR / "memory" / "training"
QUEUE_FILE = TRAIN_DIR / "mk4_repair_work_queue.jsonl"

WRITER_SYSTEM = (
    "You are ScienceBot Experimental Physicist. Inside <think>, apply the THREE LAWS OF HYPOTHESIS "
    "([OBSERVE] -> [COMPARE] -> [CONCLUDE: Hypothesis]) and check SI units, sign conventions "
    "(e.g. c = 299792.458 km/s when H0 is in km/s/Mpc; 1/T1 - 1/T2 > 0 for T2 > T1), and invariants. "
    "Assert ONLY physical/algebraic invariants (np.isfinite, positivity—never assert guessed numeric bounds!), "
    "never switch topics to unrelated catalogs, and output ONLY complete valid JSON."
)


def load_queue_slice(start: int, end: int) -> List[Dict[str, Any]]:
    rows = [json.loads(ln) for ln in QUEUE_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows[start:end]


def build_mission_prompt(row: Dict[str, Any]) -> tuple[str, Any, str, str]:
    src_title = str(row.get("source_title") or "").strip()
    domain = str(row.get("domain") or "Physics").strip()
    scout_brief = str(row.get("scout_angle") or "").strip()

    if src_title:
        mission_block = (
            f"Assigned arXiv Paper (STAY 100% ON THIS PAPER'S PHYSICS — DO NOT SWITCH TOPICS!):\n"
            f"Title: {src_title}\n"
            f"Context / Brief: {scout_brief[:700]}\n"
        )
        tool_rule = (
            "Build a self-contained `numpy`/`scipy` numerical experiment (ODE/PDE solver, matrix/Hamiltonian model, "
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
    return user_prompt, paper_dict, obs_probe, domain


def reconstruct_mk3_rejected(row: Dict[str, Any]) -> str:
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


def verify_and_append_repair(
    case_id: str,
    think_text: str,
    solution_dict: Dict[str, Any],
    shard_id: int,
) -> Dict[str, Any]:
    queue = {
        json.loads(ln)["id"]: json.loads(ln)
        for ln in QUEUE_FILE.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    if case_id not in queue:
        raise ValueError(f"Unknown case_id={case_id}")
    row = queue[case_id]
    user_prompt, paper_dict, obs_probe, domain = build_mission_prompt(row)

    think_clean = think_text.strip()
    words = len(think_clean.split())
    if words < 18 or words > 210:
        raise ValueError(f"<think> word count {words} outside [18, 210]")

    req_keys = ("title", "domain", "math_derivation", "hypothesis", "mini_experiment", "experiment_code", "insight", "open_question")
    for k in req_keys:
        if not str(solution_dict.get(k) or "").strip():
            raise ValueError(f"Missing required key: {k}")

    code = str(solution_dict["experiment_code"])
    # Block constant-array t-tests like `[1.05e11]*50`
    if re.search(r"\[[^\]]+\]\s*\*\s*\d+", code) and "ttest" in code:
        raise ValueError("Forbidden constant-array t-test")

    exp_res = _run_experiment_code(code, timeout_s=25)
    audit = _scientific_referee_audit(solution_dict, exp_res, paper_dict, obs_probe, domain)
    if not audit.get("valid"):
        raise RuntimeError(f"Referee rejected `{case_id}`: {audit.get('reason')} | out={exp_res.get('output','')[:240]}")

    # Inject exact stdout numbers into insight if needed
    out_clean = " | ".join(
        ln.strip() for ln in str(exp_res.get("output") or "").splitlines()
        if ln.strip() and ln.strip().upper() != "PASS"
    )[:240]
    if not re.search(r"\d+\.\d+", str(solution_dict["insight"])):
        solution_dict["insight"] = f"{str(solution_dict['insight']).rstrip('. ')}. Measured: {out_clean}."

    chosen_clean = f"<think>\n{think_clean}\n</think>\n\n{json.dumps(solution_dict, ensure_ascii=False)}"
    rejected_clean = reconstruct_mk3_rejected(row)
    phash = hashlib.sha1(user_prompt.encode("utf-8")).hexdigest()
    prompt_msgs = [
        {"role": "system", "content": WRITER_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]

    dpo_path = TRAIN_DIR / f"mk4_ag_shard_{shard_id}_dpo.jsonl"
    sft_path = TRAIN_DIR / f"mk4_ag_shard_{shard_id}_sft.jsonl"
    with dpo_path.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "family": "antigravity_teacher_vs_mk3_failure",
                    "case_id": case_id,
                    "prompt_hash": phash,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "prompt": prompt_msgs,
                    "chosen": chosen_clean,
                    "rejected": rejected_clean,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    with sft_path.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "case_id": case_id,
                    "prompt_hash": phash,
                    "source": "antigravity_repaired_failure",
                    "messages": prompt_msgs + [{"role": "assistant", "content": chosen_clean}],
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    return {"case_id": case_id, "passed": True, "output": out_clean}
