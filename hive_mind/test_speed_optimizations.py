"""Tests for local Ollama semaphore concurrency, shard token/think recovery, Retry-1 CodeBot escalation, and parallel ScienceBot cycles."""
from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

HIVE_DIR = Path(__file__).resolve().parent
if str(HIVE_DIR) not in sys.path:
    sys.path.insert(0, str(HIVE_DIR))


def test_drone_local_ollama_semaphore_and_think_override(monkeypatch: pytest.MonkeyPatch) -> None:
    import drone

    monkeypatch.setenv("BRAIN_PROVIDER", "ollama")
    monkeypatch.setenv("HEAVY_MODEL", "sciencebot-mk5-8b")
    monkeypatch.setenv("OLLAMA_NUM_PREDICT", "4096")
    monkeypatch.setenv("OLLAMA_STREAM", "0")
    monkeypatch.setenv("OLLAMA_THINK", "1")

    captured_payloads: List[Dict[str, Any]] = []
    state_lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0

    class _FakeResp:
        status_code = 200
        text = ""

        def json(self) -> Dict[str, Any]:
            return {"message": {"content": '{"title":"ok"}', "thinking": ""}}

    def _fake_post(url: str, json: Dict[str, Any], timeout: Any = None, stream: bool = False):  # noqa: A002
        nonlocal in_flight, max_in_flight
        with state_lock:
            in_flight += 1
            if in_flight > max_in_flight:
                max_in_flight = in_flight
            captured_payloads.append(dict(json))
        time.sleep(0.08)
        with state_lock:
            in_flight -= 1
        return _FakeResp()

    monkeypatch.setattr(drone.requests, "post", _fake_post)

    async def _run_three() -> None:
        drones = [
            drone.DroneAgent("Sci-Section-1", "t1", "action", role="writer", provider_override="ollama", think_override=False),
            drone.DroneAgent("Sci-Section-2", "t2", "action", role="writer", provider_override="ollama"),
            drone.DroneAgent("Sci-Section-3", "t3", "action", role="writer", provider_override="ollama"),
        ]
        await asyncio.gather(*(d.generate_ai_response("go", system_prompt="sys") for d in drones))

    monkeypatch.setenv("OLLAMA_LOCAL_CONCURRENCY", "3")
    asyncio.run(_run_three())
    assert max_in_flight >= 2, f"Expected parallel Ollama calls with semaphore=3, got peak={max_in_flight}"
    assert any(p.get("think") is False for p in captured_payloads)
    assert any(p.get("think") is True for p in captured_payloads)
    assert all((p.get("options") or {}).get("num_predict") == 2400 for p in captured_payloads)

    # Confirm concurrency=1 strictly serializes when requested
    in_flight = 0
    max_in_flight = 0
    monkeypatch.setenv("OLLAMA_LOCAL_CONCURRENCY", "1")
    asyncio.run(_run_three())
    assert max_in_flight == 1


def test_sharded_retry1_missing_code_uses_nothink_and_codebot_escalates(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import sharded_science

    monkeypatch.setenv("CODEBOT_ENABLED", "1")
    monkeypatch.setenv("MATHWHIZ_SCIENCE_FOUNDATION_AUDIT", "0")

    calls: List[Dict[str, Any]] = []
    codebot_calls: List[Dict[str, Any]] = []

    class _FakeCodeBotEngine:
        def repair_experiment_script(self, **kwargs: Any) -> Dict[str, Any]:
            codebot_calls.append(dict(kwargs))
            fixed = (
                "import math\n"
                "vals = [2.0 * math.pi * (i + 1) for i in range(8)]\n"
                "val = vals[-1]\n"
                "assert val > 0\n"
                "print(f'SEC2_OUT={val:.6f} | baseline=3.141593')\n"
                "print('PASS')\n"
            )
            return {"passed": True, "experiment_code": fixed, "exec_result": {"passed": True, "code": fixed, "output": "SEC2_OUT=50.265482 | baseline=3.141593\nPASS"}}

    monkeypatch.setattr(sharded_science, "CodeBotEngine", _FakeCodeBotEngine)
    monkeypatch.setattr(sharded_science, "record_science_lesson", None)

    class _FakeBot:
        def _set_stage(self, stage: str) -> None:
            pass

        def _log_run_step(self, msg: str, **updates: Any) -> None:
            pass

        async def _call_drone(
            self,
            drone_id: str,
            role: str,
            task_type: str,
            prompt: str,
            provider_override: Optional[str] = None,
            think_override: Optional[bool] = None,
        ) -> str:
            calls.append({"drone_id": drone_id, "think_override": think_override, "prompt": prompt})
            if drone_id == "Sci-Hypothesis":
                return "HYPOTHESIS: Doubling spring stiffness shifts frequency by sqrt(2).\nGOVERNING_EQUATION: omega = sqrt(k/m) [rad/s]"
            if drone_id == "Sci-Sectionizer":
                return (
                    "SECTION_COUNT: 2\n"
                    "SHARED_CONSTANTS: k = 10.0 N/m, m = 2.0 kg\n"
                    "SECTION_1: Compute reference frequency omega_0 = sqrt(k/m)\n"
                    "SECTION_2: Compare omega ratio for 2*k perturbation across 8 samples\n"
                )
            if drone_id == "Sci-Section-1":
                # Simulate <think> truncation before experiment_code was emitted
                return "<think>\nomega_0 = sqrt(10 / 2) = 2.236 rad/s\n</think>\n{\"title\": \"Partial Sec1\""
            if drone_id == "Sci-Repair-1":
                assert think_override is False
                assert "Partial Derivation/Draft" in prompt
                code1 = (
                    "import math\n"
                    "k = 10.0\nm = 2.0\nomega = math.sqrt(k / m)\n"
                    "assert math.isfinite(omega)\n"
                    "print(f'SEC1_OUT={omega:.6f} | aux=2.000000')\n"
                    "print('PASS')\n"
                )
                return json.dumps({"title": "Sec 1", "experiment_code": code1, "math_derivation": "omega = sqrt(k/m) [rad/s]"})
            if drone_id == "Sci-Section-2":
                # Emit broken Python code -> should escalate immediately to CodeBot on Retry 1 without Sci-Repair-1
                bad_code = "val = undefined_symbol + 1\nprint('SEC2_OUT=' + str(val))\nprint('PASS')\n"
                return json.dumps({"title": "Sec 2", "experiment_code": bad_code, "math_derivation": "ratio = sqrt(2)"})
            if drone_id == "Sci-Recombiner":
                return json.dumps({
                    "title": "Spring Frequency Ratio Verified",
                    "domain": "Physics",
                    "hypothesis": "Doubling stiffness multiplies frequency by sqrt(2).",
                    "insight": "VERDICT=CONFIRMED SEC1_OUT=2.236068 and SEC2_OUT=6.283185.",
                    "mini_experiment": "Two verified sections combined.",
                    "open_question": "What happens with anharmonic damping?",
                })
            raise AssertionError(f"Unexpected drone call: {drone_id}")

    def _run_code(code: str) -> Dict[str, Any]:
        if not code.strip():
            return {"passed": False, "code": "", "output": "No experiment code provided."}
        if "undefined_symbol" in code:
            return {"passed": False, "code": code, "output": "NameError: name 'undefined_symbol' is not defined"}
        return {"passed": True, "code": code, "output": "SEC1_OUT=2.236068 | aux=2.0\nSEC2_OUT=6.283185 | baseline=3.141593\nPASS"}

    repair_sft_calls: List[tuple[str, str, str]] = []

    res = asyncio.run(
        sharded_science.execute_sharded_cycle(
            bot=_FakeBot(),
            domain="Physics",
            paper={"title": "Harmonic Oscillator Scaling", "summary": "Test omega=sqrt(k/m).", "url": "https://arxiv.org/abs/0000.00001"},
            obs_probe="",
            paper_ctx="",
            catalog_tool_note="",
            recent_titles=[],
            hyp_prov=None,
            heavy_prov=None,
            extract_json_fn=lambda s: json.loads(s.split("</think>")[-1]) if "{" in s and "}" in s else None,
            extract_think_fn=lambda s: s.split("<think>")[1].split("</think>")[0] if "<think>" in s and "</think>" in s else "",
            strip_think_fn=lambda s: s.split("</think>")[-1].strip(),
            run_code_fn=_run_code,
            scientific_referee_fn=lambda cand, er, *a, **kw: {"valid": bool(er.get("passed")), "reason": "ok" if er.get("passed") else "fail"},
            retry_hint_fn=lambda r: f"Hint for {r}",
            referee_tokens_fn=lambda txt: set(txt.lower().split()),
            gw_keywords={"ligo", "gwtc"},
            log_dpo_fn=lambda *a, **kw: None,
            base_dir=tmp_path,
            log_repair_sft_fn=lambda b_c, err, fix: repair_sft_calls.append((b_c, err, fix)),
        )
    )

    assert res["verified"] is True
    # Section-1 asked for experiment_code before math_derivation
    sec1_prompt = next(c["prompt"] for c in calls if c["drone_id"] == "Sci-Section-1")
    assert '"title", "experiment_code", "math_derivation"' in sec1_prompt
    # Section-2 escalated to CodeBot directly on Retry 1 -> Sci-Repair was called ONLY once (for Section-1)
    repair_calls = [c for c in calls if c["drone_id"].startswith("Sci-Repair-")]
    assert len(repair_calls) == 1
    assert repair_calls[0]["think_override"] is False
    assert len(codebot_calls) == 1
    assert "undefined_symbol" in codebot_calls[0]["broken_code"]
    # Repair SFT captures Section-2 CodeBot fix and skips empty-code Section-1 truncation
    assert len(repair_sft_calls) == 1
    assert "undefined_symbol" in repair_sft_calls[0][0]
    assert "math.pi" in repair_sft_calls[0][2]


def test_parallel_sciencebot_cycles_allocate_distinct_missions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import science_bot as sb_mod
    import sharded_science

    monkeypatch.setattr(sb_mod, "DB_FILE", tmp_path / "science.db")
    monkeypatch.setattr(sb_mod, "FEED_FILE", tmp_path / "science_feed.json")
    monkeypatch.setattr(sb_mod, "_log_think_telemetry", lambda *a, **kw: None)
    monkeypatch.setattr(sb_mod, "_log_mk3_three_laws_sft", lambda *a, **kw: None)
    monkeypatch.setattr(sb_mod, "send_phone_alert", lambda *a, **kw: False)
    monkeypatch.setenv("SCIENCE_SHARDED_MODE", "1")
    monkeypatch.setenv("SCIENCE_RESEARCH_PHASE", "foundation")
    monkeypatch.setenv("SCIENCE_ARXIV_GROUNDING", "1")
    monkeypatch.setenv("SCIENCE_FAST_REFEREE", "1")
    monkeypatch.setenv("SCIENCEBOT_VERSION_NAME", "sciencebot-mk4-8b")

    bot = sb_mod.ScienceBot()
    monkeypatch.setattr(bot, "_publish_static_site", lambda *a, **kw: None)

    monkeypatch.setattr(
        sb_mod,
        "_fetch_arxiv_papers",
        lambda q, mx: [
            {"title": "Paper Alpha", "url": "https://arxiv.org/abs/1111.0001", "summary": "Alpha physics."},
            {"title": "Paper Beta", "url": "https://arxiv.org/abs/1111.0002", "summary": "Beta physics."},
        ],
    )
    monkeypatch.setattr(sb_mod, "_fetch_wikipedia_summary", lambda q: {"title": q, "url": "https://en.wikipedia.org/wiki/Test", "extract": "Test physics."})

    seen_runs: List[Dict[str, Any]] = []

    async def _fake_sharded(**kwargs: Any) -> Dict[str, Any]:
        slot_bot = kwargs["bot"]
        paper = kwargs.get("paper") or {}
        seen_runs.append({"domain": kwargs["domain"], "url": paper.get("url"), "slot_id": getattr(slot_bot, "slot_id", 0)})
        await asyncio.sleep(0.05)
        slot_bot._log_run_step(f"Finished {paper.get('title')}")
        return {
            "verified": True,
            "parsed": {
                "title": f"Study of {paper.get('title')}",
                "domain": kwargs["domain"],
                "hypothesis": "H1 holds",
                "insight": "VERDICT=CONFIRMED val=1.23",
                "mini_experiment": "Done",
                "open_question": "Next?",
            },
            "exp_res": {"passed": True, "code": "print('PASS')", "output": "val=1.23\nPASS"},
            "best_audit": {"valid": True, "critic_takeaway": "VALID", "clean_title": f"Study of {paper.get('title')}"},
            "combined_think": "",
            "scout_angle": "Angle",
            "writer_think": "",
        }

    monkeypatch.setattr(sharded_science, "execute_sharded_cycle", _fake_sharded)

    asyncio.run(bot.run_parallel_cycles(2))

    assert bot.running is False
    assert bot.total_runs == 2
    assert len(bot.feed) == 2
    assert len(seen_runs) == 2
    assert len({r["url"] for r in seen_runs}) == 2, f"Expected distinct papers across parallel slots, got {seen_runs}"
    assert bot.current_run_details.get("slot_id") == 0
    assert bot._claimed_urls == set()


def test_continuous_parallel_workers_do_not_barrier_wait(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import science_bot as sb_mod

    monkeypatch.setattr(sb_mod, "DB_FILE", tmp_path / "science.db")
    monkeypatch.setattr(sb_mod, "FEED_FILE", tmp_path / "science_feed.json")
    monkeypatch.setenv("RUNPOD_ENDPOINT_ID", "ep-test")
    monkeypatch.setenv("BRAIN_PROVIDER", "ollama")
    monkeypatch.setenv("SCIENCE_CONCURRENT_CYCLES", "2")
    monkeypatch.setenv("SCIENCE_INTERVAL_MINUTES", "0")

    bot = sb_mod.ScienceBot()
    bot.enabled = True
    bot.interval_minutes = 0
    bot.schedule_enabled = False

    slot0_finished_at: List[float] = []
    slot1_finished_at: List[float] = []

    async def _fake_run_cycle(slot_id: int = 0, use_run_lock: bool = True) -> Dict[str, Any]:
        assert use_run_lock is False
        if slot_id == 0:
            await asyncio.sleep(0.02)
            slot0_finished_at.append(time.monotonic())
            if len(slot0_finished_at) >= 3:
                bot.enabled = False
        else:
            await asyncio.sleep(0.5)
            slot1_finished_at.append(time.monotonic())
        return {"id": f"r-{slot_id}"}

    monkeypatch.setattr(bot, "run_cycle", _fake_run_cycle)

    asyncio.run(bot._run_continuous_parallel_workers(2, stagger_s=0.0))

    assert len(slot0_finished_at) >= 3, f"Fast slot should cycle freely while slow slot runs: {slot0_finished_at}"
    assert len(slot1_finished_at) == 1
    assert slot0_finished_at[2] < slot1_finished_at[0], "Slot 0 must complete 3+ cycles before slow Slot 1 finishes once"
    assert bot.running is False

