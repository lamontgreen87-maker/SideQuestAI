"""Unit tests for Navi (`navi-agent`) Multi-Brain Head in LocalGravity."""
from __future__ import annotations

import asyncio
import pytest

from backend import navi_head as nh


def test_detect_navi_model_prefers_custom_then_qwen3_1_7b() -> None:
    assert nh.detect_navi_model(["sciencebot-mk8-8b:latest", "qwen3:1.7b", "navi-1.7b:latest"]) == "navi-1.7b:latest"
    assert nh.detect_navi_model(["sciencebot-mk8-8b:latest", "qwen3:1.7b"]) == "qwen3:1.7b"
    assert nh.detect_navi_model(["sciencebot-mk8-8b:latest"]) is None


def test_resolve_specialist_auto_upgrades_to_codebot3() -> None:
    assert nh.resolve_specialist_model("codebot", ["codebot-8b:latest", "codebot-3.0-8b:latest"]) == "codebot-3.0-8b:latest"
    assert nh.resolve_specialist_model("codebot", ["codebot-8b:latest"]) == "codebot-8b:latest"
    assert nh.resolve_specialist_model("pc_agent", ["gemma4:12b"]) == "gemma4:12b"
    assert nh.resolve_specialist_model("mathbot", ["mathwhiz-distill:1.5b"]) == "mathwhiz-distill:1.5b"


def test_parse_navi_plan_json_handles_direct_delegate_and_chain() -> None:
    raw_chain = (
        "<think>User wants physics + code + PC run.</think>\n"
        '{"mode":"chain","route":"pc_agent","reply":"","steps":['
        '{"brain":"sciencebot","task":"Derive Kerr ringdown"},'
        '{"brain":"codebot","task":"Write Python plotter"},'
        '{"brain":"pc_agent","task":"Run script on desktop"}],'
        '"reason":"Multi-brain build"}'
    )
    p = nh.parse_navi_plan_json(raw_chain)
    assert p is not None
    assert p["mode"] == "chain"
    assert len(p["steps"]) == 3
    lbl = nh.format_navi_handoff_label(p, "gemma4:12b")
    assert "Navi" in lbl and "ScienceBot" in lbl and "CodeBot" in lbl and "PC Agent" in lbl


def test_plan_with_navi_instant_greeting_and_routing_fallback() -> None:
    async def _run() -> None:
        # Greeting gets instant direct reply without waking 8B/12B!
        p_hi = await nh.plan_with_navi("hey navi!", available_models=[])
        assert p_hi["mode"] == "direct"
        assert "Navi" in p_hi["reply"]

        # PC action routes to Gemma 4 12B
        p_pc = await nh.plan_with_navi("open https://sidequestai.org on my computer desktop", available_models=["gemma4:12b"])
        assert p_pc["mode"] == "delegate"
        assert p_pc["resolved_model"] == "gemma4:12b"

        # Code task upgrades to CodeBot 3.0 automatically when present
        p_cb = await nh.plan_with_navi(
            "debug this Python traceback in my FastAPI script",
            available_models=["codebot-3.0-8b:latest", "sciencebot-mk8-8b:latest"],
        )
        assert p_cb["resolved_model"] == "codebot-3.0-8b:latest"
        assert "CodeBot 3.0" in p_cb["routed_label"]

        # Math task routes to MathBot
        p_m = await nh.plan_with_navi("prove Schur's inequality in Lean 4", available_models=["mathwhiz-distill:1.5b"])
        assert p_m["resolved_model"] == "mathwhiz-distill:1.5b"

    asyncio.run(_run())
