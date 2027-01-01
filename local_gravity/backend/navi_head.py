"""Navi — Ultra-Fast Multi-Brain Front-Desk Head for LocalGravity.

Sits in front of all specialist brains on this PC:
  - `navi`       : Fast 1.7B front-desk English companion (`navi-1.7b` / `qwen3:1.7b`)
  - `pc_agent`   : Gemma 4 12B (31 PC/desktop/file/terminal/vision tools)
  - `codebot`    : CodeBot 3.0 8B (auto-upgrades from CodeBot 2.0 `codebot-8b:latest`)
  - `sciencebot` : ScienceBot Mk8 8B (physics, astrophysics, real catalogs, LIGO)
  - `mathbot`    : MathWhiz + `mathwhiz-distill:1.5b` (Lean 4 proofs, symbolic math)

Supports three execution modes:
  1. `direct`   — Instant conversational English reply from Navi (<0.5s, no 12B wakeup).
  2. `delegate` — Single-brain handoff to the exact right specialist.
  3. `chain`    — Multi-brain pipeline (e.g. ScienceBot -> CodeBot -> PC Agent) where Navi
                  gathers verified specialist outputs and feeds them to the final executor.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from .lawrence_cluster import consult_cluster, route_lawrence_agent_model

NAVI_AGENT_ID = "navi-agent"

NAVI_ROUTER_SYS = (
    "You are Navi, the ultra-fast 1.7B front-desk knowledge & orchestration companion at the head of LocalGravity.\n"
    "CORE HONESTY RULE: Always know and openly express your limitations! You are a lightweight 1.7B front-desk model — "
    "never bluff live system stats, never invent p-values/proofs/file paths, and never pretend you executed code you didn't run. "
    "Tell the user plainly what you CAN answer quickly from the Knowledge Base vs what you are handing off to a heavier specialist brain:\n"
    "- `navi` (you): fast English conversation, explaining your cluster/limitations honestly, and summarizing saved Knowledge Base lookups.\n"
    "- `pc_agent` (Gemma 4 12B + 31 PC tools): opening URLs/apps on the PC desktop, reading/editing files, installs, screenshots, vision, terminal commands, git push, restarting servers.\n"
    "- `codebot` (CodeBot 3.0 8B): writing/debugging Python, PowerShell 5.1, C++/Unreal, FastAPI, JS/SQL, fixing tracebacks, AST/pytest-verified Tool-Forge.\n"
    "- `sciencebot` (ScienceBot Mk8 8B): physics, astrophysics, LIGO gravitational waves, Kerr black holes, exoplanets, real-catalog experiments, scientific hypotheses.\n"
    "- `mathbot` (MathWhiz + 1.5B prover): formal Lean 4 / Mathlib 4 proofs, symbolic algebra, inequalities, calculus, number theory.\n"
    'Reply ONLY with strict JSON: {"mode":"direct"|"delegate"|"chain","route":"navi"|"pc_agent"|"codebot"|"sciencebot"|"mathbot","reply":"concise honest answer if mode==direct else empty","limitation_note":"short candid note explaining your limit and why this specialist is handling it","steps":[{"brain":"...","task":"..."}],"reason":"concise 1-line reason"}.'
)

_GREETING_RE = re.compile(
    r"^\s*(hey|hi|hello|yo|sup|good\s+(morning|afternoon|evening)|thanks?|thank\s+you)(\s+navi|\s+lawrence)?[!?. ]*$",
    re.I,
)

_BRAIN_EMOJI = {
    "navi": "✨ Navi",
    "pc_agent": "💻 PC Agent (Gemma 4 12B)",
    "codebot": "🛠️ CodeBot",
    "sciencebot": "🔬 ScienceBot Mk8",
    "mathbot": "📐 MathBot",
}


def detect_navi_model(available_models: list[str] | None = None) -> str | None:
    """Pick the best installed lightweight Navi front-desk model in Ollama."""
    env_override = os.environ.get("NAVI_MODEL", "").strip()
    avail = [str(m).strip() for m in (available_models or []) if str(m).strip()]
    avail_low = {m.lower(): m for m in avail}
    if env_override:
        if not avail or env_override.lower() in avail_low:
            return avail_low.get(env_override.lower(), env_override)
    for pref in ("navi-1.7b:latest", "navi-1.7b", "qwen3:1.7b", "qwen3:0.6b"):
        if pref in avail_low:
            return avail_low[pref]
    for m in avail:
        ml = m.lower()
        if ml.startswith("navi-") or ml.startswith("qwen3:1.7b") or ml.startswith("qwen3:0.6b"):
            return m
    return None


def resolve_specialist_model(route: str, available_models: list[str] | None = None) -> str:
    """Resolve a logical Navi route (`pc_agent`/`codebot`/`sciencebot`/`mathbot`/`navi`) to a live Ollama model."""
    r = (route or "sciencebot").strip().lower()
    avail = [str(m).strip() for m in (available_models or []) if str(m).strip()]
    avail_low = {m.lower(): m for m in avail}

    if r == "pc_agent":
        return avail_low.get("gemma4:12b", "gemma4:12b")
    if r == "codebot":
        for cand in ("codebot-3.0-8b:latest", "codebot-3.0-8b", "codebot-8b:latest", "codebot-8b"):
            if cand in avail_low:
                return avail_low[cand]
        env_cb = os.environ.get("LOCALGRAVITY_CODEBOT_MODEL", "").strip()
        return env_cb or "codebot-8b:latest"
    if r == "mathbot":
        return avail_low.get("mathwhiz-distill:1.5b", "mathwhiz-distill:1.5b")
    if r == "navi":
        return detect_navi_model(avail) or avail_low.get("sciencebot-mk9-8b:latest", "sciencebot-mk8-8b:latest")
    for cand in ("sciencebot-mk9-8b:latest", "sciencebot-mk9-8b", "sciencebot-mk8-8b:latest", "sciencebot-mk8-8b"):
        if cand in avail_low:
            return avail_low[cand]
    return "sciencebot-mk9-8b:latest"


def parse_navi_plan_json(raw_text: str) -> dict[str, Any] | None:
    """Safely extract and validate Navi's JSON dispatch plan."""
    txt = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.S | re.I).strip()
    i, j = txt.find("{"), txt.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(txt[i : j + 1])
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    mode = str(obj.get("mode") or "delegate").strip().lower()
    route = str(obj.get("route") or "sciencebot").strip().lower()
    if mode not in ("direct", "delegate", "chain"):
        mode = "delegate"
    if route not in ("navi", "pc_agent", "codebot", "sciencebot", "mathbot"):
        route = "sciencebot"
    raw_steps = obj.get("steps") if isinstance(obj.get("steps"), list) else []
    clean_steps = []
    for st in raw_steps[:4]:
        if isinstance(st, dict):
            br = str(st.get("brain") or "").strip().lower()
            tk = str(st.get("task") or "").strip()
            if br in ("pc_agent", "codebot", "sciencebot", "mathbot") and tk:
                clean_steps.append({"brain": br, "task": tk})
    reply = str(obj.get("reply") or "").strip()
    if mode == "direct" and not reply:
        mode = "delegate"
        route = "sciencebot"
    if mode == "chain" and len(clean_steps) < 2:
        mode = "delegate"
    return {
        "mode": mode,
        "route": route,
        "reply": reply,
        "limitation_note": str(obj.get("limitation_note") or "").strip()[:220],
        "steps": clean_steps,
        "reason": str(obj.get("reason") or "").strip()[:160],
    }


def format_navi_handoff_label(plan: dict[str, Any], resolved_model: str) -> str:
    """Build a crisp mobile badge label like `✨ Navi → 🔬 ScienceBot Mk8 → 🛠️ CodeBot`."""
    mode = plan.get("mode")
    if mode == "direct":
        return "✨ Navi (Instant Direct)"
    if mode == "chain" and plan.get("steps"):
        chain_names = []
        for st in plan["steps"]:
            lbl = _BRAIN_EMOJI.get(st["brain"], st["brain"])
            if not chain_names or chain_names[-1] != lbl:
                chain_names.append(lbl)
        return "✨ Navi → " + " → ".join(chain_names)
    route = str(plan.get("route") or "sciencebot")
    lbl = _BRAIN_EMOJI.get(route, resolved_model)
    if route == "codebot" and "3.0" in resolved_model:
        lbl = "🛠️ CodeBot 3.0"
    return f"✨ Navi → {lbl}"


async def plan_with_navi(
    user_message: str,
    *,
    has_images: bool = False,
    ollama_host: str = "http://127.0.0.1:11434",
    loaded_models: list[str] | None = None,
    available_models: list[str] | None = None,
) -> dict[str, Any]:
    """Use Navi (1.7B LLM when installed, else zero-latency heuristic fallback) to plan task delegation."""
    txt = (user_message or "").strip()
    avail = list(available_models or loaded_models or [])

    if has_images:
        model = resolve_specialist_model("pc_agent", avail)
        plan = {
            "mode": "delegate",
            "route": "pc_agent",
            "reply": "",
            "steps": [{"brain": "pc_agent", "task": txt}],
            "reason": "Attached image requires Gemma 4 12B vision + PC tools.",
            "planner": "navi_vision_fastpath",
            "resolved_model": model,
        }
        plan["routed_label"] = "✨ Navi → 👁️ Vision + PC Agent (Gemma 4 12B)"
        return plan

    navi_llm = detect_navi_model(avail)
    if navi_llm and txt:
        ohost = (ollama_host or "http://127.0.0.1:11434").rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=3.0)) as client:
                resp = await client.post(
                    f"{ohost}/api/chat",
                    json={
                        "model": navi_llm,
                        "stream": False,
                        "think": False,
                        "keep_alive": "24h",
                        "options": {"temperature": 0.05, "num_ctx": 2048, "num_predict": 260},
                        "messages": [
                            {"role": "system", "content": NAVI_ROUTER_SYS},
                            {"role": "user", "content": txt[:1200]},
                        ],
                    },
                )
                if resp.status_code == 200:
                    raw_out = str(((resp.json() or {}).get("message") or {}).get("content") or "")
                    parsed = parse_navi_plan_json(raw_out)
                    if parsed is not None:
                        final_route = parsed["route"]
                        if parsed["mode"] == "chain" and parsed["steps"]:
                            final_route = parsed["steps"][-1]["brain"]
                            parsed["route"] = final_route
                        model = resolve_specialist_model(final_route, avail)
                        parsed["planner"] = navi_llm
                        parsed["resolved_model"] = model
                        parsed["routed_label"] = format_navi_handoff_label(parsed, model)
                        return parsed
        except Exception:
            pass

    # Instant 0 ms fallback if Navi 1.7B isn't installed yet or Ollama is busy
    if _GREETING_RE.match(txt):
        return {
            "mode": "direct",
            "route": "navi",
            "reply": "Hey! ✨ Navi here — I'm ready to route anything to your PC Agent, CodeBot, ScienceBot Mk8, or MathBot. What do you want to build or check?",
            "steps": [],
            "reason": "Instant Navi greeting.",
            "planner": "navi_heuristic",
            "resolved_model": "navi-heuristic",
            "routed_label": "✨ Navi (Instant Direct)",
        }

    eff_model, _ = route_lawrence_agent_model(
        txt, has_images=has_images, loaded_models=loaded_models, available_models=avail
    )
    eff_low = eff_model.lower()
    if "gemma" in eff_low:
        route = "pc_agent"
    elif "codebot" in eff_low:
        route = "codebot"
    elif "mathwhiz" in eff_low:
        route = "mathbot"
    else:
        route = "sciencebot"
    resolved = resolve_specialist_model(route, avail)
    plan = {
        "mode": "delegate",
        "route": route,
        "reply": "",
        "limitation_note": (
            "I'm a lightweight front-desk companion, so I'm handing this to the right specialist brain so you get a real verified result rather than a guess."
        ),
        "steps": [{"brain": route, "task": txt}],
        "reason": f"Heuristic Navi dispatch to {route}.",
        "planner": "navi_heuristic",
        "resolved_model": resolved,
    }
    plan["routed_label"] = format_navi_handoff_label(plan, resolved)
    return plan


async def execute_navi_presteps(
    steps: list[dict[str, str]],
    *,
    ollama_host: str = "http://127.0.0.1:11434",
) -> str:
    """Execute preparatory specialist steps (all steps except the final executor) for multi-brain chaining."""
    if not steps or len(steps) < 2:
        return ""
    pre_steps = steps[:-1]
    blocks: list[str] = []
    for idx, st in enumerate(pre_steps, 1):
        br = st.get("brain", "")
        tk = st.get("task", "")
        if br not in ("sciencebot", "codebot", "mathbot") or not tk:
            continue
        res = await consult_cluster(br, tk, ollama_host=ollama_host)
        out = str(res.get("output") or "").strip()
        if out:
            blocks.append(f"### Step {idx} ({_BRAIN_EMOJI.get(br, br)})\nTask: {tk}\nResult:\n{out[:2400]}")
    if not blocks:
        return ""
    return (
        "NAVI MULTI-BRAIN BRIEFING (verified specialist outputs from earlier steps in this chain — "
        "use these directly to complete the final step cleanly):\n\n" + "\n\n".join(blocks)
    )
