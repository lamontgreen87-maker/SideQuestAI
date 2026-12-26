"""Regression tests for ScienceBot Mk5 & CodeBot hit-rate and runtime fixes."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

HIVE_DIR = Path(__file__).resolve().parent
if str(HIVE_DIR) not in sys.path:
    sys.path.insert(0, str(HIVE_DIR))


def test_micro_scale_si_outputs_pass_integrity_while_true_zeros_fail() -> None:
    import sharded_science

    # Valid sub-pico physical results (Hawking radiation power, Planck ratios) must NOT be rejected
    assert (
        sharded_science.detect_empirical_integrity_issue(
            "import math\nP = 7.42616e-28\nprint(f'SEC1_OUT={P:.6g} | aux={2*P:.6g}')\nprint('PASS')\n",
            "SEC1_OUT=7.42616e-28 | aux=1.48523e-27\nPASS",
        )
        is None
    )
    assert (
        sharded_science.detect_empirical_integrity_issue(
            "import math\nflux = 5.54933e-38\nprint(f'SEC1_OUT={flux:.6g} | aux=1.05457e-34')\nprint('PASS')\n",
            "SEC1_OUT=5.54933e-38 | aux=1.05457e-34\nPASS",
        )
        is None
    )

    # Literal all-zero stubs MUST still fail
    err = sharded_science.detect_empirical_integrity_issue(
        "print('SEC1_OUT=0 | aux=0.000000')\nprint('PASS')\n",
        "SEC1_OUT=0 | aux=0.000000\nPASS",
    )
    assert err is not None and "degenerate_all_zero_output" in err


def test_short_labeled_result_and_truncated_json_salvage() -> None:
    import science_bot as sb
    import codebot as cb

    assert sb._degenerate_output_reason("Result: 0.0006 PASS") is None
    assert sb._degenerate_output_reason("Metric=1.25 PASS") is None
    assert sb._degenerate_output_reason("ok") is not None

    truncated_raw = (
        '<think>\ncompute gravity ratio\n</think>\n'
        '{"title": "Truncated Loop", "experiment_code": "import math\\nx = math.sqrt(9.0)\\n'
        'print(f\'SEC1_OUT={x:.6g} | aux=1.0\')\\nprint(\'PASS\')\\ncoh = coh[~np.isnan('
    )
    parsed_sb = sb._extract_json_obj(truncated_raw)
    assert parsed_sb is not None
    assert "math.sqrt(9.0)" in parsed_sb["experiment_code"]
    assert "print('PASS')" in parsed_sb["experiment_code"]

    parsed_cb = cb._extract_json_block(truncated_raw)
    assert parsed_cb is not None
    assert "math.sqrt(9.0)" in parsed_cb["experiment_code"]


def test_codebot_mechanical_repair_numpy2_and_assertion_bounds(tmp_path: Path) -> None:
    import codebot as cb

    fixed_np2 = cb._fast_mechanical_repair(
        "import numpy as np\nx = np.linspace(0, 1, 5)\narea = np.trapz(x, x)\nprint(area)\n",
        "AttributeError: module 'numpy' has no attribute 'trapz'",
    )
    assert fixed_np2 is not None and "np.trapezoid" in fixed_np2

    broken_assert = (
        "import math\n"
        "c_obs = 0.42\n"
        "c_null = 0.40\n"
        "assert math.isfinite(c_obs) and c_obs > c_null * 2.5\n"
        "print(f'SEC1_OUT={c_obs:.6f} | baseline={c_null:.6f}')\n"
        "print('PASS')\n"
    )
    fixed_assert = cb._fast_mechanical_repair(
        broken_assert,
        'File "tmp.py", line 4, in <module>\nAssertionError\n',
    )
    assert fixed_assert is not None
    assert "c_obs > c_null * 2.5" not in fixed_assert
    assert "math.isfinite(c_obs)" in fixed_assert

    eng = cb.CodeBotEngine(db_path=tmp_path / "codebot.db", tools_dir=tmp_path / "tools")
    res = eng.repair_experiment_script(
        broken_code=broken_assert,
        error_output='File "tmp.py", line 4, in <module>\nAssertionError\n',
        mission_context="GWTC symmetric mass test",
        run_fn=lambda code: eng.run_sandbox_verification("assert_fix", code),
    )
    assert res["passed"] is True
    assert res["model"] == "deterministic_patcher"

    # Non-catalog arXiv context containing the boilerplate "DO NOT USE GWTC OR UNRELATED CATALOGS" must still allow RNG
    rng_script = "import numpy as np\nx = float(np.mean(np.random.rand(8)))\nprint(f'SEC1_OUT={x:.6f} | baseline=0.5')\nprint('PASS')\n"
    res_arxiv_rng = eng.repair_experiment_script(
        broken_code="bad = undefined_var\n",
        error_output="NameError: name 'undefined_var' is not defined",
        mission_context="Assigned arXiv Paper (STAY 100% ON THIS PAPER'S EQUATIONS & VARIABLES — DO NOT USE GWTC OR UNRELATED CATALOGS!):\nTitle: Quantum Circuit Noise",
        llm_call=lambda s, u: json.dumps({"experiment_code": rng_script}),
        run_fn=lambda code: eng.run_sandbox_verification("arxiv_rng_ok", code),
    )
    assert res_arxiv_rng["passed"] is True


def test_drone_passes_repeat_penalty_on_sciencebot_sections(monkeypatch: pytest.MonkeyPatch) -> None:
    import drone

    monkeypatch.setenv("BRAIN_PROVIDER", "ollama")
    monkeypatch.setenv("HEAVY_MODEL", "sciencebot-mk5-8b")
    monkeypatch.setenv("OLLAMA_STREAM", "0")

    seen: List[Dict[str, Any]] = []

    class _FakeResp:
        status_code = 200
        text = ""

        def json(self) -> Dict[str, Any]:
            return {"message": {"content": '{"experiment_code": "print(1)"}', "thinking": ""}}

    def _fake_post(url: str, json: Dict[str, Any], timeout: Any = None, stream: bool = False):  # noqa: A002
        seen.append(dict(json))
        return _FakeResp()

    monkeypatch.setattr(drone.requests, "post", _fake_post)
    d = drone.DroneAgent("Sci-Section-1", "test", "action", role="writer", provider_override="ollama")
    asyncio.run(d.generate_ai_response("go", system_prompt="sys"))
    assert len(seen) == 1
    assert float((seen[0].get("options") or {}).get("repeat_penalty") or 0.0) >= 1.15

    # Bare model tag (e.g. codebot-8b in .env) must match Ollama's `:latest` tag instead of falling back to 14B
    monkeypatch.setenv("CODEBOT_REPAIR_MODEL", "codebot-8b")
    monkeypatch.setattr(drone, "_list_local_ollama_models", lambda: ["codebot-8b:latest", "qwen2.5-coder:14b"])
    assert drone.resolve_codebot_model("repair") == "codebot-8b"


def test_sharded_missing_code_retry2_escalates_and_records_real_lesson(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sharded_science

    monkeypatch.setenv("CODEBOT_ENABLED", "1")
    monkeypatch.setenv("MATHWHIZ_SCIENCE_FOUNDATION_AUDIT", "0")

    cb_calls: List[Dict[str, Any]] = []
    lessons: List[str] = []

    class _FakeCB:
        def repair_experiment_script(self, **kwargs: Any) -> Dict[str, Any]:
            idx = len(cb_calls) + 1
            cb_calls.append(dict(kwargs))
            val_expr = "math.sqrt(9.0)" if idx == 1 else "math.sqrt(16.0)"
            out_val = "3.000000" if idx == 1 else "4.000000"
            code = f"import math\nval = {val_expr}\nprint(f'SEC{idx}_OUT={{val:.6f}} | aux={idx}.0')\nprint('PASS')\n"
            return {"passed": True, "experiment_code": code, "exec_result": {"passed": True, "code": code, "output": f"SEC{idx}_OUT={out_val} | aux={idx}.0\nPASS"}}

    monkeypatch.setattr(sharded_science, "CodeBotEngine", _FakeCB)
    monkeypatch.setattr(sharded_science, "record_science_lesson", lambda **kw: lessons.append(kw["rule"]))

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
            if drone_id == "Sci-Hypothesis":
                return "HYPOTHESIS: E=m*c^2\nGOVERNING_EQUATION: E = m * c**2 [J]"
            if drone_id == "Sci-Sectionizer":
                return "SECTION_COUNT: 2\nSHARED_CONSTANTS: m=1 kg\nSECTION_1: Compute scale value\nSECTION_2: Compare scale ratio"
            if drone_id == "Sci-Section-1":
                return ""
            if drone_id == "Sci-Repair-1":
                return ""
            if drone_id == "Sci-Section-2":
                return json.dumps({"title": "S2", "experiment_code": "val = bad_var\nprint('SEC2_OUT=1 | aux=1')\nprint('PASS')", "math_derivation": "E=mc^2"})
            if drone_id == "Sci-Recombiner":
                return json.dumps({"title": "Verified", "domain": "Physics", "hypothesis": "H", "insight": "SEC1_OUT=3.0 and SEC2_OUT=4.0", "mini_experiment": "M", "open_question": "Q"})
            raise AssertionError(f"Unexpected call {drone_id}")

    def _run(code: str) -> Dict[str, Any]:
        if not code.strip():
            return {"passed": False, "code": "", "output": "No experiment code provided."}
        if "bad_var" in code:
            return {"passed": False, "code": code, "output": "NameError: name 'bad_var' is not defined"}
        if "SEC2_OUT" in code:
            return {"passed": True, "code": code, "output": "SEC2_OUT=4.000000 | aux=2.0\nPASS"}
        return {"passed": True, "code": code, "output": "SEC1_OUT=3.000000 | aux=1.0\nSEC2_OUT=4.000000 | aux=2.0\nPASS"}

    res = asyncio.run(
        sharded_science.execute_sharded_cycle(
            bot=_FakeBot(),
            domain="Physics",
            paper={"title": "Test", "summary": "E=m*c^2", "url": "https://arxiv.org/abs/0000.00002"},
            obs_probe="",
            paper_ctx="",
            catalog_tool_note="",
            recent_titles=[],
            hyp_prov=None,
            heavy_prov=None,
            extract_json_fn=lambda s: json.loads(s) if s.strip().startswith("{") else None,
            extract_think_fn=lambda s: "",
            strip_think_fn=lambda s: s,
            run_code_fn=_run,
            scientific_referee_fn=lambda cand, er, *a, **kw: {"valid": bool(er.get("passed")), "reason": "ok"},
            retry_hint_fn=lambda r: "CRITICAL FIX: Define variables cleanly.",
            referee_tokens_fn=lambda txt: set(txt.lower().split()),
            gw_keywords={"ligo"},
            log_dpo_fn=lambda *a, **kw: None,
            base_dir=tmp_path,
        )
    )
    assert res["verified"] is True
    assert len(cb_calls) == 2  # Sec-1 empty Retry 2 + Sec-2 broken Retry 1
    assert any("Avoid `" in r and "keep arrays finite" not in r for r in lessons)


def test_frontier_steering_anti_hijack_and_nan_codebot_escalation(tmp_path: Path, monkeypatch) -> None:
    import science_bot
    import sharded_science

    monkeypatch.delenv("SCIENCE_ENABLE_EARTHQUAKES", raising=False)
    assert all("earthquake" not in dom.lower() for dom, _ in science_bot.SCIENCE_DOMAINS)
    for idx in range(75):
        blind = science_bot._build_blind_discovery_probe(idx)
        assert "earthquake" not in blind.lower()
    for ridx in range(75):
        probe = science_bot._run_empirical_observation_probe(ridx)
        assert "earthquake" not in probe.lower()

    directive = {
        "title": "Spacetime Probe: Kerr No-Hair Multipole Bounds in GWTC",
        "domain": "Black Hole Physics",
        "question": "Test Kerr black hole spin residuals in GWTC against horizon predictions.",
    }
    assert science_bot._paper_matches_directive(
        {"title": "Nonlinear Love symmetry of the Kerr black hole", "summary": "Tidal horizon perturbation in Kerr spacetime."},
        directive,
    ) is True
    assert science_bot._paper_matches_directive(
        {"title": "AutoCV-Bench: Can Frontier Models Solve Computer Vision?", "summary": "Image classification and video detection."},
        directive,
    ) is False
    assert science_bot._paper_matches_directive(
        {"title": "NESTS Test for Basketball Shot Pattern Comparison", "summary": "Spatial basketball player shot charts."},
        directive,
    ) is False

    ok_gw, _ = sharded_science.audit_atomic_shard(
        0,
        {"math_derivation": "S = A/4"},
        {"passed": True, "code": "import json, os\nd = json.load(open(os.environ['GWTC_CATALOG_PATH']))\nval = 1.0 * max(1, len(d.get('events', [])))\nprint('SEC1_OUT=2.0 | aux=1.0')\nprint('PASS')", "output": "SEC1_OUT=2.0 | aux=1.0\nPASS"},
        {"title": "Spacetime Topology Survey", "summary": "Theoretical study of metric bounds."},
        "",
        lambda txt: set(txt.lower().split()),
        {"gwtc", "ligo", "gwosc"},
        allow_gw_catalog=True,
    )
    assert ok_gw is True

    # Ensure CodeBot repairs numerical_runtime_warning even when subprocess returned passed=True
    nan_cb_calls: list[str] = []

    class _FakeNanCodeBot:
        def repair_experiment_script(self, broken_code, error_output, **kwargs):
            nan_cb_calls.append(error_output)
            fixed = "import numpy as np\nval = float(np.exp(np.clip(-2.0, -50.0, 50.0)))\nprint('SEC1_OUT=0.1353 | aux=1.0')\nprint('PASS')"
            return {"passed": True, "experiment_code": fixed}

    monkeypatch.setattr(sharded_science, "CodeBotEngine", _FakeNanCodeBot)
    monkeypatch.setattr(sharded_science, "ImprovementManager", None)
    monkeypatch.setenv("CODEBOT_ENABLED", "1")

    class _NanBot:
        def _set_stage(self, *a, **kw):
            pass

        def _log_run_step(self, *a, **kw):
            pass

        async def _call_drone(self, drone_id, role, mode, prompt, **kw):
            if drone_id == "Sci-Hypothesis":
                return "HYPOTHESIS: Finite exponential decay holds.\nGOVERNING_EQUATION: y = exp(-x)"
            if drone_id == "Sci-Sectionizer":
                return "SECTION_COUNT: 2\nSHARED_CONSTANTS: x=2.0\nSECTION_1: Compute finite exp(-x)\nSECTION_2: Compare baseline"
            if drone_id == "Sci-Section-1":
                return json.dumps({"title": "S1", "experiment_code": "import math\nx = 1000.0\nval = 1.0 * x\nprint('SEC1_OUT=nan | aux=1.0')\nprint('PASS')", "math_derivation": "y = exp(-x)"})
            if drone_id == "Sci-Section-2":
                return json.dumps({"title": "S2", "experiment_code": "val = 2.0 * 3.0\nprint('SEC2_OUT=6.0 | aux=1.0')\nprint('PASS')", "math_derivation": "base = 6"})
            if drone_id == "Sci-Recombiner":
                return json.dumps({"title": "Verified Finite", "domain": "Fabric of Spacetime", "hypothesis": "H", "insight": "SEC1_OUT=0.1353 and SEC2_OUT=6.0", "mini_experiment": "M", "open_question": "Q"})
            raise AssertionError(f"Unexpected call {drone_id}")

    def _run_nan(code: str):
        if "SEC1_OUT=nan" in code:
            return {"passed": True, "code": code, "output": "SEC1_OUT=nan | aux=1.0\nPASS"}
        if "0.1353" in code:
            return {"passed": True, "code": code, "output": "SEC1_OUT=0.1353 | aux=1.0\nPASS"}
        return {"passed": True, "code": code, "output": "SEC2_OUT=6.0 | aux=1.0\nPASS"}

    res = asyncio.run(
        sharded_science.execute_sharded_cycle(
            bot=_NanBot(),
            domain="Fabric of Spacetime",
            paper=None,
            obs_probe="",
            paper_ctx="PRIMARY FRONTIER DIRECTIVE: Horizon Scaling\nQuestion: Check finite scaling\n",
            catalog_tool_note="",
            recent_titles=[],
            hyp_prov=None,
            heavy_prov=None,
            extract_json_fn=lambda s: json.loads(s) if s.strip().startswith("{") else None,
            extract_think_fn=lambda s: "",
            strip_think_fn=lambda s: s,
            run_code_fn=_run_nan,
            scientific_referee_fn=lambda cand, er, *a, **kw: {"valid": bool(er.get("passed")), "reason": "ok"},
            retry_hint_fn=lambda r: "Fix NaN",
            referee_tokens_fn=lambda txt: set(txt.lower().split()),
            gw_keywords={"gwtc", "ligo"},
            log_dpo_fn=lambda *a, **kw: None,
            base_dir=tmp_path,
        )
    )
    assert res["verified"] is True
    assert len(nan_cb_calls) == 1 and "nan_or_false_pass_in_output" in nan_cb_calls[0]


def test_send_phone_alert_frontier_only_gate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Phone push alerts must only fire for reproducible, clean, novel frontier discoveries."""
    import science_bot as sb

    posts: List[Dict[str, Any]] = []

    class _OkResp:
        status_code = 200

    monkeypatch.setenv("PHONE_ALERTS_ENABLED", "1")
    monkeypatch.setenv("PHONE_ALERT_FRONTIER_ONLY", "1")
    monkeypatch.setenv("PHONE_ALERT_COOLDOWN_S", "0")
    monkeypatch.setenv("NTFY_TOPIC", "frontier-test-topic")
    monkeypatch.setattr(sb, "_LAST_ALERT_FILE", tmp_path / "last_phone_alert.txt")
    monkeypatch.setattr(sb.requests, "post", lambda url, **kw: (posts.append({"url": url, **kw}) or _OkResp()))

    base_entry: Dict[str, Any] = {
        "id": "f1234567",
        "title": "Holographic Page Curve Slope Transition in Rotating Horizons",
        "domain": "Fabric of Spacetime",
        "insight": "Measured slope inflection under unitary evaporation bounds.",
        "experiment_output": "SEC1_OUT=1.24e-3 | aux=0.5\nPASS",
        "verified": True,
        "is_unique": True,
        "data_first": False,
        "novelty_score": 93,
        "reproducible": True,
        "research_phase": "frontier",
        "literature_status": "NOVEL_CANDIDATE",
    }

    assert sb.send_phone_alert({**base_entry, "research_phase": "foundation"}) is False
    assert sb.send_phone_alert({**base_entry, "reproducible": False}) is False
    assert sb.send_phone_alert({**base_entry, "literature_status": "KNOWN_OR_EXTENDS_LITERATURE"}) is False
    assert sb.send_phone_alert({**base_entry, "title": "GWOSC Blind Multi-Band Strain Scan (GW190814): Load real hdf5"}) is False
    assert len(posts) == 0

    assert sb.send_phone_alert(dict(base_entry)) is True
    assert len(posts) == 1
    assert posts[0]["url"].endswith("/frontier-test-topic")

    science_html = (HIVE_DIR / "dashboard" / "science.html").read_text(encoding="utf-8")
    assert "Science Update:" not in science_html
    assert "isFrontierDiscoveryAlert(msg.data)" in science_html


def test_dual_pod_context_var_isolates_lanes_and_parses_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Async lanes bound via `_OLLAMA_URL_CTX` must route DroneAgent and CodeBotEngine cleanly per Pod."""
    import contextvars
    import drone
    import run_mk5_pod_worker as rpw
    from codebot import CodeBotEngine

    targets = rpw._resolve_multi_pod_targets("podalpha,podbeta", "")
    assert [t[0] for t in targets] == ["podalpha", "podbeta"]
    assert targets[0][2] == "https://podalpha-11434.proxy.runpod.net/api/chat"
    assert targets[1][2] == "https://podbeta-11434.proxy.runpod.net/api/chat"

    seen_urls: Dict[int, List[str]] = {0: [], 1: []}

    async def _fake_gen(self, prompt: str, system_prompt=None) -> str:
        return self.OLLAMA_URL

    monkeypatch.setattr(drone.DroneAgent, "generate_ai_response", _fake_gen)

    async def _run_lane(idx: int, url: str) -> None:
        drone._OLLAMA_URL_CTX.set(url)
        await asyncio.sleep(0.01 * (2 - idx))
        d = drone.DroneAgent("Test", "task", "action", role="worker")
        seen_urls[idx].append(await d.generate_ai_response("hi"))
        loop = asyncio.get_running_loop()
        ctx = contextvars.copy_context()
        out, _ = await loop.run_in_executor(None, lambda: ctx.run(CodeBotEngine._default_llm_call, "sys", "usr", "repair"))
        seen_urls[idx].append(out)

    async def _go() -> None:
        await asyncio.gather(
            _run_lane(0, targets[0][2]),
            _run_lane(1, targets[1][2]),
        )

    asyncio.run(_go())
    assert seen_urls[0] == [targets[0][2], targets[0][2]]
    assert seen_urls[1] == [targets[1][2], targets[1][2]]


def test_referee_blocks_solar_mass_unit_bugs_negative_mass_zero_var_ttest_and_failed_insights() -> None:
    """Hardened physics referee & uniqueness scorer must catch unit omissions, negative masses, fake ttest_ind, and failure insights."""
    import science_bot as sb
    import sharded_science as ss

    # 1. Solar mass omitted when mixing GWTC masses with SI G (30609fac regression)
    err_msun = ss.detect_empirical_integrity_issue(
        "G = 6.67430e-11\nm = e['mass_1_source'] + e['mass_2_source']\nt = G * m / (3e8**3)\nprint(f'SEC1_OUT={t}')\n",
        "SEC1_OUT=1.44e-34\nPASS",
    )
    assert err_msun and "solar_mass_unit_error" in err_msun

    # Properly converted M_sun passes unit check
    ok_msun = ss.detect_empirical_integrity_issue(
        "G = 6.67430e-11\nM_sun = 1.98847e30\nm = (e['mass_1_source'] + e['mass_2_source']) * M_sun\nt = G * m / (3e8**3)\nprint(f'SEC1_OUT={t}')\n",
        "SEC1_OUT=0.00028\nPASS",
    )
    assert ok_msun is None

    # 2. Negative particle mass rejected (f11eab2b regression)
    err_neg = ss.detect_empirical_integrity_issue(
        "neutrino_mass = -0.2\nprint(f'SEC1_OUT={neutrino_mass}')\n",
        "SEC1_OUT=-0.2\nPASS",
    )
    assert err_neg and "negative_physical_mass" in err_neg

    # 3. ttest_ind against zero-variance constant zeros rejected (22d77f0d regression)
    err_tt = ss.detect_empirical_integrity_issue(
        "from scipy.stats import ttest_ind\nt_stat, p_val = ttest_ind(delta_t, [0.0]*len(delta_t))\nprint(f'SEC1_OUT={t_stat}')\n",
        "SEC1_OUT=12.4\nPASS",
    )
    assert err_tt and "zero_variance_ttest_ind" in err_tt

    # 4. Insight admitting failure rejected even if stdout succeeded, and null/violation title not boosted into frontier_85
    bad_ref = sb._scientific_referee_audit(
        {
            "title": "Test Study",
            "insight": "The experiment failed due to a missing catalog file in the environment.",
            "experiment_code": "import numpy as np\nx = np.linspace(1, 10, 10)\nprint(f'SEC1_OUT={x.mean():.4f} | PASS')\n",
        },
        {"passed": True, "code": "import numpy as np\nx = np.linspace(1, 10, 10)\nprint(f'SEC1_OUT={x.mean():.4f} | PASS')\n", "output": "SEC1_OUT=5.5000\nPASS"},
        paper=None,
        obs_probe="",
        domain="Physics",
    )
    assert bad_ref["valid"] is False
    assert "insight_reports_experiment_failure" in bad_ref["reason"]

    bot = sb.ScienceBot()
    null_score, null_unique, _ = bot._score_uniqueness(
        {
            "id": "z1",
            "title": "Lorentz Invariance Violation Dispersion Bounds",
            "domain": "Astrophysics",
            "hypothesis": "Dispersion observed",
            "insight": "The primary signal does not beat the baseline/null; no dispersion is observed.",
            "experiment_code": "gwtc = 'GWTC_CATALOG_PATH'",
            "experiment_output": "SEC1_OUT=1.2 | aux=0.4",
            "verified": True,
            "experiment_passed": True,
        },
        [],
    )
    assert null_unique is False
    assert null_score <= 70


def test_remote_merge_blocks_demoted_ids_and_prompt_leaks(tmp_path, monkeypatch):
    import contextlib
    import json
    import sqlite3
    import types
    import export_site as es
    import science_bot as sb

    db_p = tmp_path / "science.db"
    feed_p = tmp_path / "science_feed.json"
    monkeypatch.setattr(sb, "DB_FILE", db_p)
    monkeypatch.setattr(sb, "FEED_FILE", feed_p)
    monkeypatch.setattr(es.shutil, "which", lambda name: "git" if name == "git" else None)

    bot = sb.ScienceBot()
    # Record a demoted entry (verified=0) in DB
    bot._upsert_article_db({
        "id": "demoted01",
        "title": "Old Bad Entry",
        "domain": "Astrophysics",
        "verified": False,
        "published": False,
        "experiment_code": "x = 1",
        "experiment_output": "SEC1_OUT=1\nPASS",
        "think_trace": "Trace long enough for filter check.",
    })
    bot.feed = bot._load_articles_from_db()
    assert all(a["id"] != "demoted01" for a in bot.feed)

    remote_feed = {
        "feed": [
            {
                "id": "demoted01",
                "title": "Old Bad Entry",
                "domain": "Astrophysics",
                "verified": True,
                "published": True,
                "experiment_code": "x = 1.0 + 2.0",
                "experiment_output": "SEC1_OUT=3.0\nPASS",
                "think_trace": "Trace long enough for filter check.",
            },
            {
                "id": "leak01",
                "title": "GWTC Blind Cross-Variable Scan: Load real events from os.environ['GWTC_CATALOG_PATH']",
                "domain": "GWTC",
                "verified": True,
                "published": True,
                "experiment_code": "x = 1.0 + 2.0",
                "experiment_output": "SEC1_OUT=3.0\nPASS",
                "think_trace": "Trace long enough for filter check.",
            },
            {
                "id": "clean01",
                "title": "Clean Valid GWTC Spin Test",
                "domain": "Gravitational-Wave Astrophysics",
                "verified": True,
                "published": True,
                "sciencebot_version": "sciencebot-mk5-pod",
                "experiment_code": "import numpy as np\nx = np.mean([1.0, 2.0])\nprint(f'SEC1_OUT={x:.3f}')\n",
                "experiment_output": "SEC1_OUT=1.500\nPASS",
                "think_trace": "Trace long enough for clean remote merge.",
            },
        ]
    }

    def _fake_run(cmd, **kw):
        if len(cmd) >= 4 and cmd[3] == "show":
            return types.SimpleNamespace(returncode=0, stdout=json.dumps(remote_feed), stderr="")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(es.subprocess, "run", _fake_run)
    added = es._merge_remote_feed(bot)
    assert added == 1
    with contextlib.closing(sqlite3.connect(db_p)) as conn:
        all_rows = {r[0]: r[1] for r in conn.execute("SELECT id, verified FROM articles").fetchall()}
    assert all_rows.get("clean01") == 1
    assert all_rows.get("demoted01") == 0
    assert "leak01" not in all_rows

    dom = sb._clean_domain_tag("GWTC Blind Cross-Variable Scan: Load real events from GWTC_CATALOG_PATH")
    assert "load real" not in dom.lower()
