"""Adaptive Adversarial Stumper Challenger (`mathwhiz-distill:1.5b` + Multi-Bot Mentor Coaching).

Turns the lightweight local Challenger LLM (`CHALLENGER_LLM_MODEL`, default `mathwhiz-distill:1.5b`)
into an active sparring coach that makes MathWhiz (`FourMindBrain`) genuinely stronger:

  1. Mines MathWhiz's real weakness profile from `math_whiz.db` (recent UNSOLVED/PARTIAL
     problems, high-cycle struggles, and recent duel easy-streaks).
  2. Prompts the little `1.5B` Challenger to invent fresh, non-duplicate, nonlinear /
     domain-trap / coupled-system / physics-inspired stumpers aimed at those weak spots.
  3. Automatically asks a stronger cluster Mentor Bot for coaching advice whenever:
       - MathWhiz beats 2+ stumpers easily (`easy_streak >= 2`), OR
       - The little `1.5B` Challenger fails to produce enough valid non-trivial stumpers.
     Mentor Bots alternate between:
       - `codebot-3.0-8b` (algebraic/Olympiad extraneous-root & hidden-substitution coach)
       - `sciencebot-mk8-8b` (physics/Kerr/thermodynamics/wave-mechanics equation coach)
  4. Validates every candidate through MathWhiz's own symbolic parser (`create_initial_state`
     + `canonical_signature_text`) and anti-triviality/dedup checks so zero broken or
     copy-paste equations ever enter the arena.
  5. Tracks closed-loop sparring telemetry in `app_settings['challenger_stumper_stats']`
     so the Challenger adapts its difficulty automatically after every duel.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from typing import Any, Sequence
import urllib.request

from math_whiz.memory import ExperienceStore
from math_whiz.rival_profile import get_rival_profile
from math_whiz.sandbox import (
    create_initial_state,
    equations_from_strs,
    is_sympy_stumper,
)
from math_whiz.state import Verdict
from math_whiz.tokenizer import canonical_signature_text

_NONTRIVIAL_OPS = ("sqrt", "abs(", "log(", "exp(", "sin(", "cos(", "^", "**", "/")


def _get_ollama_base() -> str:
    raw = (os.environ.get("MATH_WHIZ_LLM_URL") or "http://127.0.0.1:11434/v1").strip().rstrip("/")
    if raw.endswith("/v1"):
        raw = raw[:-3]
    return raw


def _call_local_ollama_json(
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float = 0.65,
    num_predict: int = 520,
    timeout_s: float = 28.0,
) -> tuple[dict[str, Any] | None, str]:
    """Call local Ollama `/api/chat` and parse strict JSON (stripping `<think>` blocks)."""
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
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
                "num_ctx": 3072,
            },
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
    except Exception:
        return None, model

    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    # Extract JSON object from fenced or raw text
    m = re.search(r"\{[\s\S]*\}", txt)
    if not m:
        return None, model
    try:
        parsed = json.loads(m.group(0))
        return (parsed if isinstance(parsed, dict) else None), model
    except Exception:
        return None, model


def get_challenger_stats(store: ExperienceStore) -> dict[str, Any]:
    raw = store.get_app_setting("challenger_stumper_stats", {})
    base = {
        "total_forged": 0,
        "stumped_ser5": 0,
        "made_ser5_sweat": 0,
        "easy_solves": 0,
        "easy_streak": 0,
        "mentor_consultations": 0,
        "last_mentor_bot": "",
        "last_mentor_advice": "",
        "recent_categories": [],
        "updated_at": 0.0,
    }
    if isinstance(raw, dict):
        base.update(raw)
    return base


def _save_challenger_stats(store: ExperienceStore, stats: dict[str, Any]) -> None:
    stats["updated_at"] = round(time.time(), 2)
    store.set_app_setting("challenger_stumper_stats", stats)


def profile_mathwhiz_weaknesses(store: ExperienceStore, *, max_examples: int = 6) -> dict[str, Any]:
    """Mine real unsolved/partial equations & recent duel telemetry from `math_whiz.db`."""
    stats = get_challenger_stats(store)
    weak_examples: list[str] = []
    weak_families: dict[str, int] = {}

    try:
        cur = store.conn.execute(
            """
            SELECT canonical_sig, equations_json, verdict, cycles_used
            FROM problems
            WHERE verdict IN ('UNSOLVED', 'PARTIAL')
            ORDER BY updated_at DESC
            LIMIT 40
            """
        )
        rows = cur.fetchall()
    except Exception:
        rows = []

    for r in rows:
        try:
            eqs = json.loads(r["equations_json"]) if isinstance(r["equations_json"], str) else []
        except Exception:
            eqs = []
        joined = " ; ".join(str(x) for x in eqs if str(x).strip())
        if not joined:
            continue
        low = joined.lower()
        if "sqrt" in low:
            weak_families["nested_radicals"] = weak_families.get("nested_radicals", 0) + 1
        if "log" in low or "exp" in low:
            weak_families["log_exp_domain"] = weak_families.get("log_exp_domain", 0) + 1
        if "abs" in low:
            weak_families["absolute_value"] = weak_families.get("absolute_value", 0) + 1
        if "/" in low:
            weak_families["rational_extraneous_trap"] = weak_families.get("rational_extraneous_trap", 0) + 1
        if "sin" in low or "cos" in low:
            weak_families["trig_identities"] = weak_families.get("trig_identities", 0) + 1
        if len(eqs) >= 2:
            weak_families["coupled_systems"] = weak_families.get("coupled_systems", 0) + 1
        if len(weak_examples) < max_examples and len(joined) <= 140:
            weak_examples.append(joined)

    ranked_families = sorted(weak_families.items(), key=lambda kv: kv[1], reverse=True)
    focus_families = [k for k, _ in ranked_families[:3]] or [
        "nested_radicals",
        "rational_extraneous_trap",
        "log_exp_domain",
    ]
    return {
        "focus_families": focus_families,
        "weak_examples": weak_examples,
        "easy_streak": int(stats.get("easy_streak", 0)),
        "stumped_ser5": int(stats.get("stumped_ser5", 0)),
        "made_ser5_sweat": int(stats.get("made_ser5_sweat", 0)),
        "mentor_consultations": int(stats.get("mentor_consultations", 0)),
    }


def _normalize_eq_list(raw_eqs: Any) -> tuple[str, ...]:
    if isinstance(raw_eqs, str):
        parts = [p.strip() for p in re.split(r";|\n", raw_eqs) if p.strip()]
    elif isinstance(raw_eqs, (list, tuple)):
        parts = [str(p).strip() for p in raw_eqs if str(p).strip()]
    else:
        return ()
    cleaned: list[str] = []
    for p in parts[:2]:
        # Strip leading numbering or markdown backticks
        s = re.sub(r"^\d+[\).\s]+", "", p).strip().strip("`").strip("$").strip()
        if "=" not in s:
            continue
        if len(s) > 160:
            continue
        cleaned.append(s)
    return tuple(cleaned)


_PROMPT_EXAMPLE_EQS = {
    "sqrt(3*x + 10) = x + 2",
    "sqrt(2*x + 5) - sqrt(x - 1) = 2",
    "(x**2 - 16)/(x - 4) + 1/(x - 4) = 9",
}


def validate_candidate_stumper(
    raw_eqs: Any,
    *,
    existing_sigs: set[str],
    store: ExperienceStore | None = None,
) -> dict[str, Any] | None:
    """Validate that a candidate stumper parses cleanly in MathWhiz, is non-trivial, and is non-duplicate."""
    eqs = _normalize_eq_list(raw_eqs)
    if not eqs:
        return None
    if any(e in _PROMPT_EXAMPLE_EQS for e in eqs):
        return None
    joined_low = " ; ".join(eqs).lower()
    # Reject trivial 1-step linear equations without nonlinear/domain/system structure
    has_nontrivial = (len(eqs) >= 2) or any(tok in joined_low for tok in _NONTRIVIAL_OPS)
    if not has_nontrivial:
        return None
    # Must contain at least variable x (or x, y)
    if not re.search(r"\b[xy]\b", joined_low):
        return None
    try:
        st = create_initial_state(eqs)
        parsed = equations_from_strs(st.active_eq_strs)
        if not parsed:
            return None
        csig = canonical_signature_text(parsed)
    except Exception:
        return None
    if not csig or csig in existing_sigs:
        return None
    # Also avoid exact duplicates already verified in problems DB
    if store is not None:
        try:
            row = store.conn.execute(
                "SELECT verdict FROM problems WHERE canonical_sig = ? LIMIT 1", (csig,)
            ).fetchone()
            if row is not None and str(row["verdict"]) in (Verdict.VERIFIED.value, Verdict.REJECTED.value):
                return None
        except Exception:
            pass
    sympy_hard = False
    try:
        sympy_hard = bool(is_sympy_stumper(eqs, timeout_s=0.9))
    except Exception:
        sympy_hard = False
    return {
        "equations": eqs,
        "canonical_sig": csig,
        "is_sympy_stumper": sympy_hard,
    }


def consult_mentor_bot_for_advice(
    weakness_profile: dict[str, Any],
    *,
    mentor_index: int = 0,
    llm_call_fn: Any = None,
) -> dict[str, Any]:
    """Ask a bigger cluster bot (`codebot-3.0-8b` or `sciencebot-mk8-8b`) for stumper-forging advice."""
    codebot_m = (os.environ.get("MATH_WHIZ_CODEBOT_MODEL") or "codebot-3.0-8b").strip()
    science_m = (os.environ.get("MATH_WHIZ_RESEARCHER_MODEL") or "sciencebot-mk8-8b").strip()
    mentors = [
        (
            codebot_m,
            "CodeBot 3.0 (Olympiad & Extraneous-Root Trap Coach)",
            "Suggest 2 clever algebraic/domain-trap strategies and 2 concrete SymPy-valid equations (using x or x, y) "
            "that exploit extraneous radical roots, rational denominator holes, hidden substitutions (u = x + 1/x or u = sqrt(...)), "
            "or nested Abs/log domain traps.",
        ),
        (
            science_m,
            "ScienceBot Mk8 (Physics & Black-Hole Algebra Coach)",
            "Suggest 2 physics-inspired algebraic/transcendental equation structures (e.g., Kerr photon-sphere cubics, "
            "relativistic Lorentz/Doppler radicals, coupled conservation-law systems, exponential decay balances) and 2 concrete "
            "SymPy-valid equations in x (or x, y) that challenge a symbolic equation solver.",
        ),
    ]
    model, role_label, angle = mentors[mentor_index % len(mentors)]
    sys_prompt = (
        f"You are {role_label}, mentoring a small 1.5B math Challenger bot whose job is to create hard-but-fair "
        "equations that make MathWhiz (a 3.7MB PyTorch neural equation solver) stronger. "
        "Return strict JSON ONLY. Use clean SymPy/Python syntax (`sqrt(...)`, `Abs(...)`, `log(...)`, `exp(...)`, `**`, `=`)."
    )
    user_prompt = (
        f"MathWhiz weak families: {', '.join(weakness_profile['focus_families'])}\n"
        f"Recent weak examples: {weakness_profile['weak_examples'][:3]}\n"
        f"Task: {angle}\n"
        "Respond with a JSON object containing real mathematical advice and 2 ORIGINAL concrete equations (do NOT copy placeholder text).\n"
        'Example format: {"advice": "Combine a square root with a linear shift so squaring creates an extraneous negative root.", '
        '"sample_stumpers": [{"title": "Shifted Radical Trap", "category": "radical_trap", "equations": ["sqrt(3*x + 10) = x + 2"]}]}'
    )
    caller = llm_call_fn or _call_local_ollama_json
    parsed, used_model = caller(model, sys_prompt, user_prompt, temperature=0.55, num_predict=560, timeout_s=32.0)
    if not parsed:
        return {"ok": False, "mentor_model": used_model or model, "role": role_label, "advice": "", "sample_stumpers": []}
    return {
        "ok": True,
        "mentor_model": used_model or model,
        "role": role_label,
        "advice": str(parsed.get("advice") or "")[:400],
        "sample_stumpers": list(parsed.get("sample_stumpers") or [])[:4],
    }


def forge_adaptive_llm_stumpers(
    store: ExperienceStore,
    *,
    day_key: str,
    count: int = 2,
    tier: int = 4,
    existing_sigs: set[str] | None = None,
    force_mentor: bool = False,
    seed: int | None = None,
    llm_call_fn: Any = None,
) -> dict[str, Any]:
    """Use the little `1.5B` Challenger LLM (with Mentor Bot coaching when needed) to forge verified stumpers."""
    rng = random.Random(seed if seed is not None else int(time.time() * 1000) % 10_000_000)
    challenger_model = (
        os.environ.get("CHALLENGER_LLM_MODEL")
        or os.environ.get("MATH_WHIZ_LLM_MODEL")
        or "mathwhiz-distill:1.5b"
    ).strip()
    caller = llm_call_fn or _call_local_ollama_json

    sigs = set(existing_sigs or set())
    weakness = profile_mathwhiz_weaknesses(store)
    stats = get_challenger_stats(store)
    need_mentor_upfront = bool(force_mentor or weakness["easy_streak"] >= 2)

    mentor_info: dict[str, Any] | None = None
    if need_mentor_upfront:
        mentor_info = consult_mentor_bot_for_advice(
            weakness,
            mentor_index=int(stats.get("mentor_consultations", 0)),
            llm_call_fn=caller,
        )
        if mentor_info.get("ok"):
            stats["mentor_consultations"] = int(stats.get("mentor_consultations", 0)) + 1
            stats["last_mentor_bot"] = str(mentor_info["mentor_model"])
            stats["last_mentor_advice"] = str(mentor_info["advice"])[:280]

    def _ask_little_challenger(advice_txt: str = "", attempt_idx: int = 0) -> list[dict[str, Any]]:
        rp = get_rival_profile(store)
        rival_spec = str(rp.get("stumper_specialty") or "nested radicals, rational denominator holes, log/exp domain traps")
        sys_prompt = (
            "You are the MathWhiz Adversarial Challenger (a nimble 1.5B sparring bot). "
            "Your mission is to invent hard-but-solvable (or clever domain-trap) equations that make MathWhiz's "
            "neural network genuinely smarter. NEVER output trivial linear equations like 2*x+3=7. "
            "Use clean SymPy syntax (`sqrt(...)`, `Abs(...)`, `log(...)`, `exp(...)`, `**`, `=`, variables `x` or `x, y`). "
            "Return strict JSON ONLY."
        )
        mentor_block = f"\nMENTOR ADVICE ({mentor_info['role']}): {advice_txt}\n" if (advice_txt and mentor_info) else ""
        user_prompt = (
            f"Target difficulty tier: T{tier} | Needed stumpers: {max(3, count + 2)} | Variant seed: {rng.randint(100, 9999)}\n"
            f"This PC's Rival Fighting Style: {rp.get('label', 'Balanced')} — emphasize {rival_spec}\n"
            f"MathWhiz current weak families: {', '.join(weakness['focus_families'])}\n"
            f"Examples MathWhiz struggled with: {weakness['weak_examples'][:3]}\n"
            f"{mentor_block}"
            f"Invent 4 ORIGINAL hard equations using `x` (or 2-equation systems in `x` and `y`) emphasizing {rival_spec}. Use fresh integer coefficients.\n"
            'Example format: {"stumpers": [{"title": "Double Radical Trap", "category": "radical_trap", "equations": ["sqrt(2*x + 5) - sqrt(x - 1) = 2"]}, '
            '{"title": "Rational Extraneous Hole", "category": "rational_hole", "equations": ["(x**2 - 16)/(x - 4) + 1/(x - 4) = 9"]}]}'
        )
        parsed, _ = caller(challenger_model, sys_prompt, user_prompt, temperature=0.72 + 0.08 * attempt_idx, num_predict=540, timeout_s=22.0)
        if not parsed:
            return []
        raw_list = parsed.get("stumpers") or parsed.get("challenges") or parsed.get("sample_stumpers") or []
        return [x for x in raw_list if isinstance(x, dict)]

    accepted: list[dict[str, Any]] = []
    # Attempt 1: Little 1.5B Challenger (with mentor advice if easy_streak/force_mentor triggered)
    raw_cands = _ask_little_challenger(advice_txt=(mentor_info or {}).get("advice", ""), attempt_idx=0)
    if mentor_info and mentor_info.get("ok"):
        raw_cands = list(raw_cands) + list(mentor_info.get("sample_stumpers") or [])
    for item in raw_cands:
        if len(accepted) >= count:
            break
        v = validate_candidate_stumper(item.get("equations"), existing_sigs=sigs, store=store)
        if v is None:
            continue
        sigs.add(v["canonical_sig"])
        cat = re.sub(r"[^a-z0-9_]+", "_", str(item.get("category") or "llm_stumper").lower()).strip("_") or "llm_stumper"
        coached = bool(mentor_info and mentor_info.get("ok"))
        accepted.append({
            **v,
            "title": f"Challenger ({cat}{'+mentor' if coached else ''}): {str(item.get('title') or 'Adversarial Trap')[:48]}",
            "category": cat,
            "source": f"challenger_llm:{challenger_model}:{cat}" + (f":coached_by_{mentor_info['mentor_model']}" if coached else ""),
            "coached_by": (mentor_info["mentor_model"] if coached else ""),
        })

    # If the little 1.5B bot struggled to produce enough valid stumpers, ask a Mentor Bot for help now!
    if len(accepted) < count and mentor_info is None:
        mentor_info = consult_mentor_bot_for_advice(
            weakness,
            mentor_index=int(stats.get("mentor_consultations", 0)),
            llm_call_fn=caller,
        )
        if mentor_info.get("ok"):
            stats["mentor_consultations"] = int(stats.get("mentor_consultations", 0)) + 1
            stats["last_mentor_bot"] = str(mentor_info["mentor_model"])
            stats["last_mentor_advice"] = str(mentor_info["advice"])[:280]
            # Let the little 1.5B Challenger try again using the mentor's advice first!
            retry_cands = _ask_little_challenger(advice_txt=mentor_info.get("advice", ""), attempt_idx=1)
            combined_cands = retry_cands + list(mentor_info.get("sample_stumpers") or [])
            for item in combined_cands:
                if len(accepted) >= count:
                    break
                v = validate_candidate_stumper(item.get("equations"), existing_sigs=sigs, store=store)
                if v is None:
                    continue
                sigs.add(v["canonical_sig"])
                cat = re.sub(r"[^a-z0-9_]+", "_", str(item.get("category") or "mentor_coached").lower()).strip("_") or "mentor_coached"
                accepted.append({
                    **v,
                    "title": f"Challenger ({cat}+mentor): {str(item.get('title') or 'Coached Trap')[:48]}",
                    "category": cat,
                    "source": f"challenger_llm:{challenger_model}:{cat}:coached_by_{mentor_info['mentor_model']}",
                    "coached_by": mentor_info["mentor_model"],
                })

    # Persist accepted stumpers as daily challenges
    challenge_rows: list[dict[str, Any]] = []
    for item in accepted:
        cid = store.upsert_daily_challenge(
            day_key=day_key,
            canonical_sig=item["canonical_sig"],
            equations=item["equations"],
            source=item["source"],
            title=item["title"],
        )
        ch = store.get_challenge_by_id(cid)
        if ch is not None:
            ch["challenger_meta"] = {
                "category": item["category"],
                "is_sympy_stumper": item["is_sympy_stumper"],
                "coached_by": item["coached_by"],
            }
            challenge_rows.append(ch)

    if accepted:
        stats["total_forged"] = int(stats.get("total_forged", 0)) + len(accepted)
        cats = [a["category"] for a in accepted] + list(stats.get("recent_categories") or [])
        stats["recent_categories"] = cats[:12]
    _save_challenger_stats(store, stats)

    return {
        "challenges": challenge_rows,
        "challenger_model": challenger_model,
        "mentor_consulted": bool(mentor_info and mentor_info.get("ok")),
        "mentor_bot": (mentor_info or {}).get("mentor_model", ""),
        "mentor_advice": (mentor_info or {}).get("advice", ""),
        "weakness_focus": weakness["focus_families"],
        "stats": stats,
    }


def record_challenger_duel_outcome(
    store: ExperienceStore,
    *,
    source: str,
    ser5_solved: bool,
    ser5_cycles: int,
    ser5_critic_downgraded: bool = False,
) -> dict[str, Any]:
    """Closed-loop learning update so the little Challenger adapts difficulty after every duel."""
    stats = get_challenger_stats(store)
    if not str(source or "").startswith("challenger_llm:"):
        return stats
    if (not ser5_solved) or ser5_critic_downgraded:
        stats["stumped_ser5"] = int(stats.get("stumped_ser5", 0)) + 1
        stats["easy_streak"] = 0
    elif int(ser5_cycles) >= 4:
        stats["made_ser5_sweat"] = int(stats.get("made_ser5_sweat", 0)) + 1
        stats["easy_streak"] = 0
    else:
        stats["easy_solves"] = int(stats.get("easy_solves", 0)) + 1
        stats["easy_streak"] = int(stats.get("easy_streak", 0)) + 1
    _save_challenger_stats(store, stats)
    return stats
