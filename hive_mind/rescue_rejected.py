"""Rescue rejected ScienceBot runs (missing/broken experiment_code or strict Critic) via Groq."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from science_bot import (  # noqa: E402
    DB_FILE,
    ScienceBot,
    _extract_json_obj,
    _run_experiment_code,
)


async def _rescue_one(bot: ScienceBot, row: Dict[str, Any], sem: asyncio.Semaphore, stats: Dict[str, int]) -> None:
    async with sem:
        loop = asyncio.get_event_loop()
        exp_code = str(row.get("experiment_code") or "").strip()
        exp_out = str(row.get("experiment_output") or "")
        exp_passed = bool(row.get("experiment_passed"))
        draft_ctx = (
            f"Title: {row.get('title', '')}\n"
            f"Domain: {row.get('domain', '')}\n"
            f"Insight: {row.get('insight', '')}\n"
            f"Hypothesis: {row.get('hypothesis', '')}\n"
            f"Scout Angle: {row.get('scout_angle', '')}\n"
            f"Source: {row.get('source_title', '')} ({row.get('source_url', '')})\n"
        )

        if not exp_passed or not exp_code:
            rag_ctx = bot._build_rag_examples(draft_ctx, limit=2)
            prompt = (
                f"{draft_ctx}{rag_ctx}\n"
                f"Previous code:\n```python\n{exp_code[:1200]}\n```\n"
                f"Previous output/error:\n{exp_out[:600]}\n\n"
                "Write a clean, self-contained Python 3 script (`math`, `cmath`, `numpy`, `scipy`, `sympy`, `h5py`, `json`, `os`) "
                "using real physical constants (`G=6.67430e-11, c=2.99792458e8, hbar=1.054571817e-34, k_B=1.380649e-23, M_sun=1.98847e30`) "
                "that quantitatively tests this hypothesis, prints clear numbers and `PASS` (or `FAIL` only if falsified), and exits 0. "
                'Return ONLY valid JSON with `"experiment_code"` FIRST, plus `"title"`, `"domain"`, `"insight"`, `"hypothesis"`.'
            )
            raw = await bot._call_drone("Rescue-Fix", "writer", "action", prompt, provider_override="groq")
            obj = _extract_json_obj(raw) or {}
            cand_code = str(obj.get("experiment_code") or "").strip()
            if not cand_code:
                stats["failed"] += 1
                return
            res = await loop.run_in_executor(None, _run_experiment_code, cand_code)
            if not res.get("passed"):
                rep_prompt = (
                    f"Fix ONLY the Python bug and return ONLY valid JSON with corrected \"experiment_code\".\n"
                    f"Broken:\n```python\n{res.get('code') or cand_code[:1200]}\n```\n"
                    f"Error:\n{str(res.get('output') or '')[:600]}"
                )
                rep_raw = await bot._call_drone("Rescue-Retry", "writer", "action", rep_prompt, provider_override="groq")
                rep_obj = _extract_json_obj(rep_raw) or {}
                if rep_obj.get("experiment_code"):
                    res = await loop.run_in_executor(None, _run_experiment_code, str(rep_obj["experiment_code"]))
            exp_code = str(res.get("code") or cand_code)
            exp_out = str(res.get("output") or "")
            exp_passed = bool(res.get("passed"))
            if not exp_passed:
                stats["failed"] += 1
                return

        critic_prompt = (
            f"{draft_ctx}\nCode:\n```python\n{exp_code[:2000]}\n```\n"
            f"Experiment Passed: {exp_passed}\nMeasured Output:\n{exp_out}\n\n"
            "Start with 'VERDICT: VALID' if the math, units, and code are physically sound within the stated regime (even if minor scope caveats apply), "
            "or 'VERDICT: FATAL_ERROR' ONLY if there is an actual formula/unit/code error, trivial zero-stub, or the script failed to test the hypothesis."
        )
        critic_out = await bot._call_drone("Rescue-Critic", "critic", "audit", critic_prompt, provider_override="groq")

        # If Critic found a fixable physics/stub flaw, do 1 Critic-guided repair pass
        if "VERDICT: VALID" not in critic_out.upper():
            cfix_prompt = (
                f"{draft_ctx}\nPrevious code:\n```python\n{exp_code[:1500]}\n```\n"
                f"Output:\n{exp_out[:400]}\n"
                f"Critic objection:\n{critic_out[:800]}\n\n"
                "Rewrite `experiment_code` to fix EVERY issue raised by the Critic (no zero stubs, proper units/physics/uncertainty). "
                'Return ONLY valid JSON with `"experiment_code"` FIRST, plus `"title"`, `"domain"`, `"insight"`, `"hypothesis"`.'
            )
            cfix_raw = await bot._call_drone("Rescue-CriticFix", "writer", "action", cfix_prompt, provider_override="groq")
            cfix_obj = _extract_json_obj(cfix_raw) or {}
            if cfix_obj.get("experiment_code"):
                cres = await loop.run_in_executor(None, _run_experiment_code, str(cfix_obj["experiment_code"]))
                if cres.get("passed"):
                    exp_code = str(cres.get("code") or cfix_obj["experiment_code"])
                    exp_out = str(cres.get("output") or "")
                    exp_passed = True
                    critic_out = await bot._call_drone(
                        "Rescue-Critic2",
                        "critic",
                        "audit",
                        (
                            f"{draft_ctx}\nCode:\n```python\n{exp_code[:2000]}\n```\n"
                            f"Experiment Passed: True\nMeasured Output:\n{exp_out}\n\n"
                            "Start with 'VERDICT: VALID' if the math, units, and code are physically sound within the stated regime (even if minor scope caveats apply), "
                            "or 'VERDICT: FATAL_ERROR' ONLY if there is an actual formula/unit/code error or trivial stub."
                        ),
                        provider_override="groq",
                    )

        judge_raw = await bot._call_drone(
            "Rescue-Judge",
            "judge",
            "architecture",
            (
                f"{draft_ctx}\nExperiment (passed={exp_passed}):\n{exp_out}\n\nCritic:\n{critic_out}\n\n"
                'Return ONLY valid JSON with keys: "title", "domain", "insight", "hypothesis", "mini_experiment", '
                '"open_question", "critic_takeaway", "confidence" ("High" if experiment passed and Critic returned VERDICT: VALID, else "Exploratory").'
            ),
            provider_override="groq",
        )
        parsed = _extract_json_obj(judge_raw) or {}
        confidence = parsed.get("confidence") or "Exploratory"
        verified = bool(exp_passed) and confidence == "High"
        published = verified if bot.strict_publish else True

        entry = dict(row)
        entry.update({
            "title": parsed.get("title") or row.get("title") or "",
            "domain": parsed.get("domain") or row.get("domain") or "",
            "insight": parsed.get("insight") or row.get("insight") or "",
            "hypothesis": parsed.get("hypothesis") or row.get("hypothesis") or "",
            "mini_experiment": parsed.get("mini_experiment") or row.get("mini_experiment") or "",
            "experiment_code": exp_code,
            "experiment_output": exp_out,
            "experiment_passed": exp_passed,
            "open_question": parsed.get("open_question") or row.get("open_question") or "",
            "critic_takeaway": parsed.get("critic_takeaway") or critic_out[:1200],
            "confidence": confidence,
            "verified": verified,
            "published": published,
        })
        novelty_score, is_unique, _ = bot._score_uniqueness(entry, bot.feed)
        entry["novelty_score"] = novelty_score
        entry["is_unique"] = is_unique

        bot._upsert_article_db(entry)
        if verified:
            stats["rescued"] += 1
        else:
            stats["failed"] += 1
        done = stats["rescued"] + stats["failed"]
        if done % 15 == 0:
            print(f"[Rescue] Progress: {done}/{stats['total']} (rescued={stats['rescued']}, failed={stats['failed']})", flush=True)


async def main(limit: int = 350) -> None:
    bot = ScienceBot()
    with sqlite3.connect(DB_FILE) as conn:
        conn.row_factory = sqlite3.Row
        rows = [
            dict(r) for r in conn.execute(
                """
                SELECT * FROM articles
                WHERE verified = 0
                  AND experiment_output = 'No experiment code provided.'
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        ]
    stats = {"total": len(rows), "rescued": 0, "failed": 0}
    print(f"[Rescue] Starting on {len(rows)} rejected runs...", flush=True)
    sem = asyncio.Semaphore(6)
    await asyncio.gather(*[_rescue_one(bot, r, sem, stats) for r in rows], return_exceptions=True)
    print(f"[Rescue] DONE: {json.dumps(stats)}", flush=True)


if __name__ == "__main__":
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else 350
    asyncio.run(main(lim))

