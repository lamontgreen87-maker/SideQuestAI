"""Comprehensive tests for CodeBot, ScienceBot + User UI Improvement Workbench, and MathWhiz hooks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

HIVE_DIR = Path(__file__).resolve().parent
MATHWHIZ_SRC = HIVE_DIR.parent / "mathwhiz" / "src"
for p in (str(HIVE_DIR), str(MATHWHIZ_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)


def test_codebot_ast_firewall_and_patch_integrity() -> None:
    """Gate A blocks OS/subprocess/mock/stub/syntax cheats while passing valid code."""
    from codebot import audit_code_ast, check_patch_integrity

    bad_sub = audit_code_ast("import subprocess\ndef run(): return subprocess.run(['ls'])\n")
    assert bad_sub["ok"] is False
    assert any("blocked_import:subprocess" in r for r in bad_sub["reasons"])

    bad_eval = audit_code_ast("def calc(s): return eval(s)\n")
    assert bad_eval["ok"] is False
    assert any("blocked_call:eval" in r for r in bad_eval["reasons"])

    bad_stub = audit_code_ast("def integrate_ode(x):\n    pass\n")
    assert bad_stub["ok"] is False
    assert any("empty_stub_function:integrate_ode" in r for r in bad_stub["reasons"])

    bad_rng = audit_code_ast(
        "import numpy as np\ndef load_catalog():\n    return np.random.normal(0, 1, 10)\n",
        allow_random_simulation=False,
    )
    assert bad_rng["ok"] is False

    bad_test = audit_code_ast("def test_x():\n    assert True\n", is_test=True)
    assert bad_test["ok"] is False
    assert "trivial_assert_true_in_test" in bad_test["reasons"]

    good = audit_code_ast("import math\ndef doppler_z(beta: float) -> float:\n    return (1.0 - 2.0 * beta) ** (-0.5) - 1.0\n")
    assert good["ok"] is True

    # Anti-test-weakening guard catches dropped assertions or added skip markers
    old_t = "def test_a():\n    assert 1 + 1 == 2\n    assert 2 + 2 == 4\n"
    weak_t = "def test_a():\n    assert 1 + 1 == 2\n"
    skip_t = "import pytest\n@pytest.mark.skip\ndef test_a():\n    assert 1 + 1 == 2\n    assert 2 + 2 == 4\n"
    assert check_patch_integrity(old_t, weak_t, is_test_file=True)["ok"] is False
    assert check_patch_integrity(old_t, skip_t, is_test_file=True)["ok"] is False
    assert check_patch_integrity(old_t, old_t + "    assert 3 + 3 == 6\n", is_test_file=True)["ok"] is True


def test_codebot_sandbox_forge_repair_and_falsifier(tmp_path: Path) -> None:
    """Gate B isolates pytest + catches AST/unit errors before retrying and promoting clean code."""
    from codebot import CodeBotEngine

    eng = CodeBotEngine(db_path=tmp_path / "codebot.db", tools_dir=tmp_path / "tools")

    # 1. Dimensional mismatch inside Gate B fails immediately
    dim_fail = eng.run_sandbox_verification(
        "rel_energy",
        "def energy(m, c): return m * c\n",
        equations="E = m * c",
        variables_and_assumptions="E [kg*m^2/s^2], m [kg], c [m/s]",
    )
    assert dim_fail["passed"] is False
    assert "Dimensional mismatch" in dim_fail["stderr"]

    # 2. forge_tool retries past (a) blocked AST subprocess and (b) failing test -> succeeds on attempt 3
    calls = {"n": 0}

    def _forge_llm(sys_p: str, usr_p: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return json.dumps({
                "module_code": "import subprocess\ndef kinetic(m, v): return 0.5 * m * v * v\n",
                "test_code": "def test_k():\n    assert kinetic(2.0, 3.0) == 9.0\n",
                "summary": "bad import",
            })
        if calls["n"] == 2:
            return json.dumps({
                "module_code": "def kinetic(m, v):\n    return m * v * v\n",
                "test_code": "def test_k():\n    assert abs(kinetic(2.0, 3.0) - 9.0) < 1e-9\n",
                "summary": "missing 0.5 factor",
            })
        return json.dumps({
            "module_code": "import math\ndef kinetic(m: float, v: float) -> float:\n    if m < 0:\n        raise ValueError('mass >= 0')\n    return 0.5 * m * (v ** 2)\n",
            "test_code": "import pytest\ndef test_k():\n    assert abs(kinetic(2.0, 3.0) - 9.0) < 1e-9\n    assert kinetic(2.0, 0.0) == 0.0\n    with pytest.raises(ValueError):\n        kinetic(-1.0, 2.0)\n",
            "summary": "Verified kinetic helper",
        })

    forged = eng.forge_tool(
        name="kinetic_helper",
        description="Compute classical kinetic energy 0.5*m*v^2 with non-negative mass validation.",
        source="user",
        auto_promote=True,
        llm_call=_forge_llm,
        max_repairs=3,
    )
    assert forged["passed"] is True
    assert forged["attempts"] == 3
    assert forged["promoted"] is True
    assert (tmp_path / "tools" / "kinetic_helper.py").is_file()
    assert eng.get_status()["tools_promoted"] == 1

    # 3. repair_experiment_script rescues traceback cleanly
    def _repair_llm(sys_p: str, usr_p: str) -> str:
        return json.dumps({
            "experiment_code": "x = 2.0\nval = 10.0 / x\nassert val == 5.0\nprint(f'VAL={val}')\nprint('PASS')\n"
        })

    def _runner(code: str):
        return eng.run_sandbox_verification("repaired_exp", code)

    repaired = eng.repair_experiment_script(
        broken_code="x = 0.0\nval = 10.0 / x\n",
        error_output="ZeroDivisionError: float division by zero",
        mission_context="Compute baseline ratio cleanly.",
        source="sciencebot",
        run_fn=_runner,
        llm_call=_repair_llm,
    )
    assert repaired["passed"] is True
    assert eng.get_status()["repairs_succeeded"] == 1

    # 4. forge_numerical_falsifier detects counterexample cleanly
    fal = eng.forge_numerical_falsifier(
        statement="x^2 + 1 <= x for all real x",
        llm_call=lambda s, u: json.dumps({"probe_code": "x = 2.0\nif not (x**2 + 1 <= x):\n    print(f'COUNTEREXAMPLE=x={x}')\n    raise SystemExit(1)\nprint('FALSIFIER_HOLDS=1')\n"}),
    )
    assert fal["ok"] is True
    assert fal["falsified"] is True


def test_self_improve_sole_bot_trigger_staging_apply_and_revert(tmp_path: Path) -> None:
    """Only `sciencebot` (sole bot) and `user` (UI) can trigger improvements; core patches stage, test, apply & revert safely."""
    from self_improve import ImprovementManager, build_lessons_prompt_note, record_science_lesson

    hive_dir = tmp_path / "hive_mind"
    mw_dir = tmp_path / "mathwhiz"
    (hive_dir / "codebot_tools").mkdir(parents=True)
    (hive_dir / "dashboard").mkdir(parents=True)
    (mw_dir / "src" / "math_whiz").mkdir(parents=True)

    target_mod = hive_dir / "sample_solver.py"
    target_mod.write_text("def compute_ratio(a: float, b: float) -> float:\n    return a / b\n", encoding="utf-8")
    reg_test = hive_dir / "test_sample_solver.py"
    reg_test.write_text(
        "from sample_solver import compute_ratio\n"
        "def test_basic():\n    assert compute_ratio(6.0, 2.0) == 3.0\n",
        encoding="utf-8",
    )

    mgr = ImprovementManager(
        db_path=tmp_path / "cb.db",
        hive_dir=hive_dir,
        mathwhiz_dir=mw_dir,
        staging_dir=tmp_path / "staging",
        backups_dir=tmp_path / "backups",
    )

    # Non-ScienceBot bots MUST NOT trigger improvements
    with pytest.raises(PermissionError):
        mgr.record_bot_issue(source="mathwhiz", signature="s1", target_area="sciencebot", title="nope", symptom="nope")
    with pytest.raises(PermissionError):
        mgr.submit_order(source="codebot", target_area="codebot_tools", prompt="self modify")

    # ScienceBot bot trigger accumulates to threshold=2 then triggers STAGED_VERIFIED core order
    def _patch_llm(sys_p: str, usr_p: str) -> str:
        return json.dumps({
            "edits": [{
                "target": "def compute_ratio(a: float, b: float) -> float:\n    return a / b",
                "replacement": "def compute_ratio(a: float, b: float) -> float:\n    if b == 0:\n        raise ValueError('denominator cannot be zero')\n    return a / b",
            }],
            "regression_test_code": "import pytest\nfrom sample_solver import compute_ratio\ndef test_zero_guard():\n    assert compute_ratio(8.0, 2.0) == 4.0\n    with pytest.raises(ValueError):\n        compute_ratio(8.0, 0.0)\n",
            "summary": "Add explicit zero denominator guard",
        })

    r1 = mgr.record_bot_issue(
        source="sciencebot",
        signature="zero_div_ratio",
        target_area="sciencebot",
        target_file="sample_solver.py",
        title="Guard zero denominator in sample_solver",
        symptom="ZeroDivisionError on b=0",
        threshold=2,
        auto_execute=True,
        llm_call=_patch_llm,
    )
    assert r1["triggered"] is False
    r2 = mgr.record_bot_issue(
        source="sciencebot",
        signature="zero_div_ratio",
        target_area="sciencebot",
        target_file="sample_solver.py",
        title="Guard zero denominator in sample_solver",
        symptom="ZeroDivisionError on b=0",
        threshold=2,
        auto_execute=True,
        llm_call=_patch_llm,
    )
    assert r2["triggered"] is True
    order = r2["order"]
    assert order["status"] == "STAGED_VERIFIED"
    assert "+    if b == 0:" in order["diff_text"]
    # Live file must still be untouched while staged!
    assert "ValueError" not in target_mod.read_text(encoding="utf-8")

    # Apply creates backup & updates live file cleanly; Revert restores exact original text
    applied = mgr.apply_order(order["id"])
    assert applied["status"] == "APPLIED"
    assert "ValueError" in target_mod.read_text(encoding="utf-8")
    reverted = mgr.revert_order(order["id"])
    assert reverted["status"] == "REVERTED"
    assert "ValueError" not in target_mod.read_text(encoding="utf-8")

    # Reflexion lesson deduplication & prompt note
    lfile = tmp_path / "lessons.json"
    record_science_lesson(domain="Physics", rule="Always guard zero denominators before division.", lessons_file=lfile)
    record_science_lesson(domain="Physics", rule="Always guard zero denominators before division.", lessons_file=lfile)
    note = build_lessons_prompt_note("Physics", lessons_file=lfile)
    assert "Always guard zero denominators" in note


def test_drone_routing_api_endpoints_ui_and_rlvr_builder(tmp_path: Path, monkeypatch) -> None:
    """Verify DroneAgent coder routing, FastAPI UI workbench routes, and dataset/MathWhiz hooks."""
    import api_server
    import build_codebot_dataset as bcd
    from drone import DroneAgent
    from math_whiz.lean_prover import OpenAICompatTacticProposer
    from self_improve import ImprovementManager

    # 1. DroneAgent preserves coder model over ScienceBot's HEAVY_MODEL
    monkeypatch.setenv("HEAVY_MODEL", "sciencebot-mk4-8b")
    monkeypatch.setenv("CODEBOT_FORGE_MODEL", "qwen2.5-coder:14b")
    d = DroneAgent("CodeBot-1", "write tool", "action", role="code_writer")
    assert d.model == "qwen2.5-coder:14b"

    # 2. MathWhiz OpenAICompatTacticProposer picks up CODEBOT fallback ONLY when opted in
    monkeypatch.delenv("MATH_WHIZ_PROVER_URL", raising=False)
    monkeypatch.delenv("MATH_WHIZ_LLM_URL", raising=False)
    monkeypatch.setenv("MATH_WHIZ_CODEBOT_ENABLE", "1")
    monkeypatch.setenv("MATH_WHIZ_CODEBOT_MODEL", "qwen2.5-coder:14b")
    prop = OpenAICompatTacticProposer()
    assert prop.is_configured is True
    assert prop.model == "qwen2.5-coder:14b"

    # 3. API endpoints & dashboard UI HTML presence using isolated ImprovementManager
    hive_copy = tmp_path / "hive"
    (hive_copy / "codebot_tools").mkdir(parents=True)
    (hive_copy / "dashboard").mkdir(parents=True)
    iso_mgr = ImprovementManager(
        db_path=tmp_path / "api_cb.db",
        hive_dir=hive_copy,
        mathwhiz_dir=tmp_path / "mw",
        staging_dir=tmp_path / "stg",
        backups_dir=tmp_path / "bkp",
    )
    monkeypatch.setattr(api_server, "_improvement_mgr_singleton", iso_mgr)
    monkeypatch.setattr(api_server, "_codebot_engine_singleton", iso_mgr.codebot)

    with TestClient(api_server.app) as client:
        # Unauthorized bot source blocked with 403
        r_bad = client.post(
            "/api/codebot/orders",
            json={"source": "mathwhiz", "target_area": "codebot_tools", "prompt": "create foo"},
        )
        assert r_bad.status_code == 403

        # User UI order accepted & queued cleanly (auto_execute=False)
        r_ok = client.post(
            "/api/codebot/orders",
            json={
                "source": "user",
                "target_area": "codebot_tools",
                "target_file": "my_integrator.py",
                "prompt": "Build deterministic Simpson integrator.",
                "auto_execute": False,
            },
        )
        assert r_ok.status_code == 200
        ord_id = r_ok.json()["id"]
        assert r_ok.json()["source"] == "user"

        r_list = client.get("/api/codebot/orders")
        assert r_list.status_code == 200
        assert any(o["id"] == ord_id for o in r_list.json()["orders"])

        r_st = client.get("/api/codebot/status")
        assert r_st.status_code == 200
        assert "forge_model" in r_st.json()

        r_dp = client.get("/api/science/dual-progress")
        assert r_dp.status_code == 200
        assert "codebot" in r_dp.json()

        r_ui = client.get("/science")
        assert r_ui.status_code == 200
        assert "CodeBot Improvement Workbench" in r_ui.text
        assert "cbPromptInput" in r_ui.text
        assert "cbSelfCheckBtn" in r_ui.text

        r_sc = client.post("/api/codebot/self-check", json={"run_critic": False})
        assert r_sc.status_code == 200
        assert r_sc.json()["clean"] is True
        assert r_sc.json()["files_checked"] >= 8

    # 4. Dataset builder generates clean RLVR tasks
    ds_out = bcd.build_codebot_datasets(train_dir=tmp_path / "train_out", per_rlvr_family=3)
    assert ds_out["rlvr_count"] == 9
    assert Path(ds_out["rlvr_file"]).is_file()


def test_codebot_adversarial_self_review_and_workspace_audit(tmp_path: Path) -> None:
    """Self-review loop catches subtle bugs missed by first test and triggers repair before promotion."""
    from codebot import CodeBotEngine, static_bug_scan

    # 1. Static scanner catches mutable defaults & raw sqlite3.connect without close
    bad_static = static_bug_scan(
        "import sqlite3\ndef bad(items=[]):\n    conn = sqlite3.connect('x.db')\n    return items\ndef miss_imp():\n    return os.getenv('X')\n",
        filename="bad.py",
    )
    assert any("mutable_default_arg:bad" in x for x in bad_static)
    assert any("sqlite_connect_missing_close:bad" in x for x in bad_static)
    assert any("undefined_name:os" in x for x in bad_static)

    # 2. forge_tool self-review critic detects weak test blind spot via adversarial_test_code -> repairs -> CLEAN
    eng = CodeBotEngine(db_path=tmp_path / "sr.db", tools_dir=tmp_path / "sr_tools")
    forge_calls = {"n": 0}
    critic_calls = {"n": 0}

    def _writer_llm(sys_p: str, usr_p: str) -> str:
        forge_calls["n"] += 1
        if forge_calls["n"] == 1:
            # First attempt forgets abs() for negative inputs, and its own test only checked positives!
            return json.dumps({
                "module_code": "def norm1(xs: list[float]) -> float:\n    return float(sum(xs))\n",
                "test_code": "def test_pos():\n    assert norm1([1.0, 2.0]) == 3.0\n",
                "summary": "L1 norm draft",
            })
        return json.dumps({
            "module_code": "def norm1(xs: list[float]) -> float:\n    return float(sum(abs(x) for x in xs))\n",
            "test_code": "def test_norm1():\n    assert norm1([1.0, -2.0]) == 3.0\n    assert norm1([]) == 0.0\n",
            "summary": "Fixed L1 norm with abs()",
        })

    def _critic_llm(sys_p: str, usr_p: str) -> str:
        critic_calls["n"] += 1
        if critic_calls["n"] == 1:
            return json.dumps({
                "verdict": "FLAW_FOUND",
                "issues": ["norm1 forgets abs(x) on negative elements"],
                "adversarial_test_code": "def test_neg_trap():\n    assert norm1([1.0, -2.0]) == 3.0\n",
            })
        return json.dumps({
            "verdict": "CLEAN",
            "issues": [],
            "adversarial_test_code": "def test_edges():\n    assert norm1([-3.5, 1.5]) == 5.0\n",
        })

    res = eng.forge_tool(
        name="l1_norm_helper",
        description="Compute exact L1 norm sum(|x|) over a list of floats, handling negatives and empty list.",
        source="user",
        auto_promote=True,
        self_review=True,
        llm_call=_writer_llm,
        critic_llm_call=_critic_llm,
        max_repairs=3,
    )
    assert res["passed"] is True
    assert res["attempts"] == 2
    assert critic_calls["n"] == 2
    assert res["self_review"]["clean"] is True
    assert res["self_review"]["adversarial_test_passed"] is True

    # 3. Live workspace parity audit on real C:\dt\hive_mind passes with 0 defects (both static and full-file critic)
    real_audit = eng.audit_workspace_files(hive_dir=HIVE_DIR, run_critic=False)
    assert real_audit["clean"] is True, f"Workspace audit found issues: {real_audit}"
    critic_file_audit = eng.audit_workspace_files(
        [HIVE_DIR / "self_improve.py"],
        hive_dir=HIVE_DIR,
        run_critic=True,
        critic_llm_call=lambda s, u: json.dumps({"verdict": "CLEAN", "issues": []}),
    )
    assert critic_file_audit["clean"] is True, f"Full-file critic audit failed: {critic_file_audit}"


def test_codebot_parser_mechanical_patcher_ast_accounting_and_tool_drainer(tmp_path: Path, monkeypatch) -> None:
    """Verify resilient JSON extraction, zero-LLM mechanical repair, accurate ast_ok/DPO, tool draining, and repair RLVR."""
    import sqlite3
    import build_codebot_dataset as bcd
    import codebot as cb_mod
    from codebot import CodeBotEngine, _extract_json_block
    from self_improve import ImprovementManager

    # 1. Resilient JSON parser handles LaTeX backslashes (\rho) and incomplete outer braces without leaking JSON to AST
    latex_raw = '{"experiment_code": "rho = 1.5  # \\rho kg/m^3\\nprint(f\'RHO={rho:.3f} | aux=1\')\\nprint(\'PASS\')"}'
    parsed_latex = _extract_json_block(latex_raw)
    assert parsed_latex and "rho = 1.5" in parsed_latex["experiment_code"]

    trunc_raw = '{"title": "sec", "experiment_code": "val = 42.0\\nprint(\'VAL=42.0 | aux=1\')\\nprint(\'PASS\')"'
    parsed_trunc = _extract_json_block(trunc_raw)
    assert parsed_trunc and "val = 42.0" in parsed_trunc["experiment_code"]

    # Unextractable brace blob must NOT get sent as code to AST firewall
    eng = CodeBotEngine(db_path=tmp_path / "p1.db", tools_dir=tmp_path / "p1_tools")
    monkeypatch.setattr(cb_mod, "CODEBOT_DPO_FILE", tmp_path / "cb_dpo.jsonl")

    no_code_fail = eng.repair_experiment_script(
        broken_code="x = 1\n",
        error_output="Execution failed",
        run_fn=lambda code: {"passed": False, "output": "fail"},
        llm_call=lambda s, u: '{"wrong_key": "still broken json',
        max_repairs=1,
    )
    assert no_code_fail["passed"] is False
    assert "AST Firewall REJECTED" not in no_code_fail["error"]

    # 2. Zero-LLM deterministic mechanical micro-patcher rescues missing math import without invoking LLM
    def _must_not_call_llm(s: str, u: str) -> str:
        raise AssertionError("LLM should not be called for deterministic mechanical repair")

    mech = eng.repair_experiment_script(
        broken_code="val = math.sqrt(9.0)\nprint(f'ROOT_OUTPUT_VALUE={val:.6f}')\nprint('PASS')\n",
        error_output="NameError: name 'math' is not defined",
        run_fn=lambda code: eng.run_sandbox_verification("mech", code),
        llm_call=_must_not_call_llm,
        max_repairs=2,
    )
    assert mech["passed"] is True
    assert mech["model"] == "deterministic_patcher"
    assert mech["attempts"] == 0

    # 3. Runtime failure after valid AST keeps ast_ok=1, and intermediate runtime failure logs DPO contrast cleanly
    step = {"n": 0}

    def _two_step_llm(s: str, u: str) -> str:
        step["n"] += 1
        if step["n"] == 1:
            return json.dumps({"experiment_code": "x = 1.0\nprint('BAD_OUT=1.0 | metric=bad_run_01')\n"})
        return json.dumps({"experiment_code": "x = 2.0\nprint('GOOD_OUT=2.0 | metric=clean_run_02')\nprint('PASS')\n"})

    dpo_res = eng.repair_experiment_script(
        broken_code="x = 0\nprint(1/x)\n",
        error_output="ZeroDivisionError",
        run_fn=lambda code: {"passed": "GOOD_OUT" in code, "output": "GOOD_OUT=2.0 | metric=clean_run_02\nPASS" if "GOOD_OUT" in code else "Missing PASS"},
        llm_call=_two_step_llm,
        max_repairs=2,
    )
    assert dpo_res["passed"] is True
    dpo_lines = [json.loads(ln) for ln in (tmp_path / "cb_dpo.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any("BAD_OUT" in row["rejected"] and "GOOD_OUT" in row["chosen"] for row in dpo_lines)

    # All-runtime fail keeps ast_ok=1
    rt_fail = eng.repair_experiment_script(
        broken_code="x = 1\n",
        error_output="Output too short",
        run_fn=lambda code: {"passed": False, "output": "AUTO-REJECT: Output too short (<20 chars)"},
        llm_call=lambda s, u: json.dumps({"experiment_code": "x = 1\nprint('PASS')\n"}),
        max_repairs=1,
    )
    assert rt_fail["passed"] is False
    from contextlib import closing
    import sqlite3
    with closing(sqlite3.connect(tmp_path / "p1.db")) as conn:
        last_ast_ok = conn.execute("SELECT ast_ok FROM codebot_runs ORDER BY rowid DESC LIMIT 1").fetchone()[0]
    assert last_ast_ok == 1

    # 4. drain_queued_tool_orders drains ONLY `codebot_tools` into distinct modules while core orders stay QUEUED
    hive_dir = tmp_path / "hive2"
    (hive_dir / "codebot_tools").mkdir(parents=True)
    (hive_dir / "dashboard").mkdir(parents=True)
    mgr = ImprovementManager(
        db_path=tmp_path / "drain.db",
        hive_dir=hive_dir,
        mathwhiz_dir=tmp_path / "mw2",
        staging_dir=tmp_path / "stg2",
        backups_dir=tmp_path / "bkp2",
    )
    monkeypatch.setenv("CODEBOT_AUTO_PROMOTE_TOOLS", "1")
    o_tool1 = mgr.submit_order(source="sciencebot", target_area="codebot_tools", title="Exoplanet Filter Helper", prompt="Filter None exoplanet rows.", auto_execute=False)
    o_tool2 = mgr.submit_order(source="sciencebot", target_area="codebot_tools", title="GW Strain Slide Helper", prompt="Roll array safely.", auto_execute=False)
    o_core = mgr.submit_order(source="sciencebot", target_area="sciencebot", target_file="science_bot.py", title="Core Order", prompt="Should stay queued.", auto_execute=False)

    def _tool_llm(s: str, u: str) -> str:
        return json.dumps({
            "module_code": "def clean_vals(xs: list) -> list[float]:\n    return [float(x) for x in xs if x is not None]\n",
            "test_code": "def test_clean_vals():\n    assert clean_vals([1, None, 2.5]) == [1.0, 2.5]\n",
            "summary": "Safe None filter helper",
        })

    drained = mgr.drain_queued_tool_orders(
        max_orders=5,
        llm_call=_tool_llm,
        critic_llm_call=lambda s, u: json.dumps({"verdict": "CLEAN", "issues": []}),
    )
    assert len(drained) == 2
    assert all(d["status"] == "APPLIED" for d in drained)
    assert len(list((hive_dir / "codebot_tools").glob("*.py"))) >= 4  # 2 modules + 2 tests (no filename collision)
    assert mgr.get_order(o_core["id"])["status"] == "QUEUED"
    assert mgr.get_order(o_tool1["id"])["status"] == "APPLIED"
    assert mgr.get_order(o_tool2["id"])["status"] == "APPLIED"

    # 5. Expanded RLVR builder adds broken-script repair tasks when include_repairs=True
    ds_rep = bcd.build_codebot_datasets(train_dir=tmp_path / "train_rep", per_rlvr_family=2, include_repairs=True)
    assert ds_rep["rlvr_count"] == 12

    # 6. Verify AST-valid self-repair DPO mining from self_repair_sft rows
    sr_dir = tmp_path / "train_sr_dpo"
    sr_dir.mkdir(parents=True, exist_ok=True)
    (sr_dir / "self_repair_sft.jsonl").write_text(
        json.dumps({
            "messages": [
                {"role": "system", "content": "fix"},
                {"role": "user", "content": "Broken code:\n```python\nval = math.sqrt(9.0)\nprint(val)\n```\nError/Output:\nNameError: math"},
                {"role": "assistant", "content": json.dumps({"title": "ok", "experiment_code": "import math\nval = math.sqrt(9.0)\nprint(f'Verification val={val:.4f} ANSWER={val:.4f} PASS')"})},
            ]
        }) + "\n",
        encoding="utf-8",
    )
    ds_sr = bcd.build_codebot_datasets(train_dir=sr_dir, per_rlvr_family=1)
    assert ds_sr["dpo_repair_mined_count"] == 1
    assert ds_sr["dpo_count"] == 1


def test_codebot_sanitizes_indent_unescaped_docstrings_and_missing_pytest_import(tmp_path: Path) -> None:
    """Ensure shebang/uniform indent drift, unescaped quotes in JSON strings, and omitted `import pytest` are handled."""
    from codebot import CodeBotEngine, _extract_json_block, _sanitize_python_code

    raw_indented = "#!/usr/bin/env python3\n    def safe_norm(x: float) -> float:\n        return abs(x)\n"
    cleaned = _sanitize_python_code(raw_indented)
    assert cleaned.startswith("def safe_norm")

    # Malformed raw JSON containing unescaped `"` inside a docstring must still extract cleanly
    malformed_raw = (
        '{"module_code": "def square_positive(x: float) -> float:\\n'
        '    \\"\\"\\"Compute \\"clean\\" square.\\"\\"\\"\\n'
        '    if x < 0:\\n        raise ValueError(\\"negative\\")\\n    return x * x", '
        '"test_code": "def test_sq():\\n    assert square_positive(3.0) == 9.0\\n'
        '    with pytest.raises(ValueError):\\n        square_positive(-1.0)", '
        '"summary": "clean"}'
    )
    # Also verify non-escaped quotes mid-docstring don't chop at line 4
    malformed_unescaped = malformed_raw.replace('\\"clean\\"', '"clean"')
    extracted = _extract_json_block(malformed_unescaped)
    assert isinstance(extracted, dict)
    assert "square_positive(-1.0)" in extracted["test_code"]

    eng = CodeBotEngine(db_path=tmp_path / "cb_san.db", tools_dir=tmp_path / "tools_san")
    res = eng.forge_tool(
        name="san_square",
        description="Compute x^2 with ValueError on negative input",
        source="user",
        auto_promote=False,
        self_review=False,
        llm_call=lambda s, u: malformed_unescaped,
        max_repairs=1,
    )
    assert res["passed"] is True, res


def test_forge_fenced_python_fallback_and_auto_imports(tmp_path: Path) -> None:
    """Forge cleanly rescues multi-fence Python responses and auto-injects missing math/pytest/sci_stats_kit imports."""
    from codebot import CodeBotEngine, _auto_inject_common_imports, _extract_json_block

    fenced_resp = (
        "Here is the module and test suite:\n\n"
        "```python\n"
        "def hyp_len(a: float, b: float) -> float:\n"
        "    return math.hypot(a, b)\n"
        "```\n\n"
        "```python\n"
        "def test_hyp_len():\n"
        "    assert math.isclose(hyp_len(3.0, 4.0), 5.0)\n"
        "    assert pytest.approx(5.0) == hyp_len(3.0, 4.0)\n"
        "```\n"
    )
    obj = _extract_json_block(fenced_resp)
    assert isinstance(obj, dict) and "module_code" in obj and "test_code" in obj
    assert "from sci_stats_kit import partial_ols_test" in _auto_inject_common_imports("r = partial_ols_test(cat, 'y', 'x')")

    eng = CodeBotEngine(db_path=tmp_path / "cb_fence.db", tools_dir=tmp_path / "tools_fence")
    res = eng.forge_tool(
        name="hyp_helper",
        description="Compute Euclidean hypotenuse cleanly",
        source="user",
        auto_promote=False,
        self_review=False,
        llm_call=lambda s, u: fenced_resp,
        max_repairs=1,
    )
    assert res["passed"] is True, res



