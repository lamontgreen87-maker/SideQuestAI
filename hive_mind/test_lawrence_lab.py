from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import api_server
import codebot
import lawrence_lab
from lawrence_brain import LawrenceBrain


def _valid_confirmed_payload() -> Dict[str, Any]:
    return {
        "invention_name": "Mass-Energy Equivalence Scaling Law",
        "domain": "Relativistic Mechanics",
        "pillar": "frontier_a",
        "who_what_why": {
            "who": "Actor=Lawrence Lab; Observer=inertial Lorentz frame rest-mass particle; Serves=Rosetta invariant graph.",
            "what": "E_rest [J], rest mass m [kg], causal limit c [m/s]; candidate E_rest = m * c**2 vs linear null m * c * v0.",
            "why": "Lorentz invariance forces 4-momentum norm P_mu P^mu = (m c)^2; Newtonian limit at v << c yields 0.5*m*v^2.",
        },
        "scientific_method": {
            "observation": "Invariant rest energy scales quadratically with causal speed c rather than linearly.",
            "question": "Does E_rest = m * c**2 eliminate residual drift across relativistic masses while recovering classical control?",
            "hypothesis": "Relativistic mass-energy scaling holds with zero relative error while kinetic v->0 limit vanishes.",
            "null_prediction": "E_null = m * c * v0 yields >50% fractional error across masses.",
            "pre_registered_criterion": "delta_bic > 6.0, rel_err < 1e-10, and limiting kinetic control_passed == True.",
            "control_plan": "Test low-velocity Taylor remainder (gamma - 1)*m*c^2 vs 0.5*m*v^2 as v -> 0 and null velocity v0.",
            "analysis": "Compare exact scaling vs linear null residual across 5 masses plus non-relativistic v->0 limit.",
            "conclusion": "Rest energy invariance holds cleanly across tested masses while recovering Newtonian limit.",
            "next_question": "Test binding-energy defect corrections on multi-body bound horizons.",
        },
        "hypothesis": "Rest energy scales linearly with mass times c**2 against null linear-in-c model.",
        "lhs": "E_rest",
        "rhs": "m * c**2",
        "vars_units": {"E_rest": "J", "m": "kg", "c": "m/s"},
        "null_prediction": "E_null = m * c * v0 gives unbounded fractional residual across masses.",
        "experiment_code": (
            "import json, math\n"
            "c = 2.99792458e8\n"
            "masses = [0.5, 1.0, 2.5, 10.0, 42.0]\n"
            "preds = [m * c * c for m in masses]\n"
            "nulls = [m * c * 1e6 for m in masses]\n"
            "rel_err = max(abs(p - m * (c ** 2)) / p for p, m in zip(preds, masses))\n"
            "null_err = max(abs(n - p) / p for n, p in zip(nulls, preds))\n"
            "beta = 1e-4\n"
            "gamma = 1.0 / math.sqrt(1.0 - beta ** 2)\n"
            "ctrl_err = abs((gamma - 1.0) * (c ** 2) - 0.5 * ((beta * c) ** 2)) / (0.5 * ((beta * c) ** 2))\n"
            "ctrl_ok = bool(ctrl_err < 1e-6)\n"
            "delta_bic = 21.4 if rel_err < 1e-12 and null_err > 0.5 else -5.0\n"
            "verdict = 'CONFIRMED' if (delta_bic > 6.0 and ctrl_ok) else 'REFUTED'\n"
            "print('LAB_JSON:', json.dumps({'delta_bic': delta_bic, 'rmse': rel_err, 'null_metric': null_err, 'control_metric': ctrl_err, 'control_passed': ctrl_ok}))\n"
            "print('LAB_VERDICT:', verdict)\n"
        ),
    }


def test_static_bug_scan_clean() -> None:
    for filename in ("lawrence_lab.py", "lawrence_brain.py", "lawrence_textbook.py", "api_server.py", "universe_canon.py"):
        src = (ROOT / filename).read_text(encoding="utf-8")
        issues = codebot.static_bug_scan(src, filename=filename)
        assert issues == [], f"{filename} reported static_bug_scan issues: {issues}"


def test_sandbox_ast_security_blocks_unsafe_code() -> None:
    unsafe_snippets = [
        "import subprocess\nprint('LAB_VERDICT: CONFIRMED')\n",
        "import socket\nprint('LAB_VERDICT: CONFIRMED')\n",
        "x = eval('1 + 1')\nprint(x)\n",
        "try:\n    x = 1 / 0\nexcept:\n    pass\n",
    ]
    for code in unsafe_snippets:
        res = lawrence_lab.execute_lab_sandbox(code, timeout_s=5.0)
        assert res["ok"] is False
        assert res["verdict"] == "ERROR"


def test_sandbox_executes_pure_python_and_enforces_control_gate() -> None:
    ok_code = (
        "import json, math\n"
        "vals = [math.sin(x) ** 2 + math.cos(x) ** 2 for x in (0.1, 0.7, 1.3, 2.2)]\n"
        "err = max(abs(v - 1.0) for v in vals)\n"
        "print('LAB_JSON:', json.dumps({'r2': 0.998, 'delta_bic': 14.5, 'control_metric': err, 'control_passed': True}))\n"
        "print('LAB_VERDICT: CONFIRMED')\n"
    )
    res = lawrence_lab.execute_lab_sandbox(ok_code, timeout_s=10.0, require_control=True)
    assert res["ok"] is True
    assert res["verdict"] == "CONFIRMED"
    assert res["control_passed"] is True
    assert res["metrics"]["r2"] == pytest.approx(0.998)

    # Missing control when require_control=True -> rejected for repair
    missing_ctrl = (
        "import json\n"
        "print('LAB_JSON:', json.dumps({'r2': 0.99}))\n"
        "print('LAB_VERDICT: CONFIRMED')\n"
    )
    res_missing = lawrence_lab.execute_lab_sandbox(missing_ctrl, timeout_s=10.0, require_control=True)
    assert res_missing["ok"] is False
    assert res_missing["verdict"] == "ERROR"

    # Explicit control failure (control_passed=False) downgrades CONFIRMED -> REFUTED
    failed_ctrl = (
        "import json\n"
        "print('LAB_JSON:', json.dumps({'r2': 0.99, 'control_metric': 0.91, 'control_passed': False}))\n"
        "print('LAB_VERDICT: CONFIRMED')\n"
    )
    res_downgraded = lawrence_lab.execute_lab_sandbox(failed_ctrl, timeout_s=10.0, require_control=True)
    assert res_downgraded["ok"] is True
    assert res_downgraded["control_passed"] is False
    assert res_downgraded["verdict"] == "REFUTED"
    assert "control failed" in res_downgraded["output"].lower()


def _isolate_no_catalogs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(lawrence_lab, "GWTC_CATALOG_FILE", tmp_path / "no_gwtc.json")
    monkeypatch.setattr(lawrence_lab, "GWOSC_STRAIN_MANIFEST", tmp_path / "no_gwosc.json")
    monkeypatch.setattr(lawrence_lab, "OPEN_CATALOGS_MANIFEST", tmp_path / "no_open.json")


def test_lab_enforces_who_what_why_and_scientific_method_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "lawrence_sm.db"
    sft_path = tmp_path / "sm_sft.jsonl"
    monkeypatch.setattr(lawrence_lab, "LAB_SFT_FILE", sft_path)
    _isolate_no_catalogs(monkeypatch, tmp_path)

    brain = LawrenceBrain(db_path=db_path)
    calls: list[str] = []

    def _mock_gen(prompt: str) -> Tuple[Dict[str, Any], str]:
        calls.append(prompt)
        if len(calls) == 1:
            # Missing who_what_why and scientific_method -> must fail pre-sandbox gate!
            return {
                "invention_name": "Incomplete Framing",
                "lhs": "E_rest",
                "rhs": "m * c**2",
                "vars_units": {"E_rest": "J", "m": "kg", "c": "m/s"},
                "experiment_code": "print('LAB_VERDICT: CONFIRMED')\n",
            }, "mock:incomplete"
        return _valid_confirmed_payload(), "mock:complete"

    res = brain.run_lab_cycle(_llm_generator=_mock_gen)

    assert len(calls) == 2
    assert "who/what/why" in calls[1].lower()
    assert "scientific method" in calls[1].lower()
    assert res["attempts"] == 2
    assert res["verdict"] == "CONFIRMED"
    assert res["control_passed"] is True
    assert res["who_what_why"]["who"]
    assert res["who_what_why"]["what"]
    assert res["who_what_why"]["why"]
    assert res["scientific_method"]["stages_complete"] is True


def test_lab_iterative_repair_then_confirm_promotes_knowledge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "lawrence.db"
    sft_path = tmp_path / "lawrence_lab_sft.jsonl"
    monkeypatch.setattr(lawrence_lab, "LAB_SFT_FILE", sft_path)
    _isolate_no_catalogs(monkeypatch, tmp_path)

    brain = LawrenceBrain(db_path=db_path)
    calls: list[str] = []

    def _mock_gen(prompt: str) -> Tuple[Dict[str, Any], str]:
        calls.append(prompt)
        if len(calls) == 1:
            bad = _valid_confirmed_payload()
            bad["rhs"] = "m * c"  # Intentional SI mismatch: J vs kg*m/s
            return bad, "mock:attempt-1"
        return _valid_confirmed_payload(), "mock:attempt-2"

    res = brain.run_lab_cycle(_llm_generator=_mock_gen)

    assert len(calls) == 2
    assert "dimensional check failed" in calls[1].lower()
    assert res["attempts"] == 2
    assert res["verdict"] == "CONFIRMED"
    assert res["dims_checked"] is True
    assert res["control_passed"] is True
    assert res["promoted_eq_id"]
    assert res["promoted_principle_id"]

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        lab_row = conn.execute("SELECT * FROM lab_experiments WHERE id = ?", (res["id"],)).fetchone()
        assert lab_row is not None
        assert lab_row["verdict"] == "CONFIRMED"
        assert lab_row["dims_checked"] == 1
        assert lab_row["control_passed"] == 1
        assert "Lawrence Lab" in lab_row["who_text"]
        assert "Lorentz invariance" in lab_row["why_text"]

        eq_row = conn.execute("SELECT * FROM equations WHERE id = ?", (res["promoted_eq_id"],)).fetchone()
        assert eq_row is not None
        assert eq_row["status"] == "DATA_TESTED"

        prin_row = conn.execute(
            "SELECT * FROM principles WHERE id = ?", (res["promoted_principle_id"],)
        ).fetchone()
        assert prin_row is not None
        assert prin_row["source_bot"] == "lawrence_lab"

        if res["tension_id"]:
            ten_row = conn.execute("SELECT status FROM tensions WHERE id = ?", (res["tension_id"],)).fetchone()
            assert ten_row is not None
            assert ten_row["status"] == "RESOLVED"
            ver_row = conn.execute(
                "SELECT organ, verdict FROM test_verdicts WHERE tension_id = ?", (res["tension_id"],)
            ).fetchone()
            assert ver_row is not None
            assert ver_row["organ"] == "lawrence_lab"
            assert ver_row["verdict"] == "CONFIRMED"

    sft_lines = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(sft_lines) == 1
    assert sft_lines[0]["source"] == "lawrence_lab"
    comp = json.loads(sft_lines[0]["completion"])
    assert "who_what_why" in comp and "scientific_method" in comp


def test_lab_refuted_logs_without_promoting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "lawrence_refute.db"
    sft_path = tmp_path / "refute_sft.jsonl"
    monkeypatch.setattr(lawrence_lab, "LAB_SFT_FILE", sft_path)

    brain = LawrenceBrain(db_path=db_path)

    def _refute_gen(_prompt: str) -> Tuple[Dict[str, Any], str]:
        payload = _valid_confirmed_payload()
        payload["invention_name"] = "Falsified Linear Velocity Ansatz"
        payload["experiment_code"] = (
            "import json\n"
            "print('LAB_JSON:', json.dumps({'delta_bic': -4.2, 'control_metric': 1.35, 'control_passed': True}))\n"
            "print('LAB_VERDICT: REFUTED')\n"
        )
        return payload, "mock:refuter"

    res = brain.run_lab_cycle(focus_prompt="falsify ansatz", _llm_generator=_refute_gen)

    assert res["ok"] is True
    assert res["verdict"] == "REFUTED"
    assert res["promoted_eq_id"] == ""
    assert res["promoted_principle_id"] == ""
    assert not sft_path.exists()

    with sqlite3.connect(db_path) as conn:
        lab_cnt = int(conn.execute("SELECT COUNT(*) FROM lab_experiments WHERE verdict = 'REFUTED'").fetchone()[0])
        prin_cnt = int(conn.execute("SELECT COUNT(*) FROM principles WHERE source_bot = 'lawrence_lab'").fetchone()[0])
        eq_cnt = int(
            conn.execute("SELECT COUNT(*) FROM equations WHERE source_ref LIKE 'lawrence_lab:%'").fetchone()[0]
        )
        assert lab_cnt == 1
        assert prin_cnt == 0
        assert eq_cnt == 0


def test_brain_who_what_why_heartbeat_api_and_ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "lawrence_api.db"
    sft_path = tmp_path / "api_sft.jsonl"
    monkeypatch.setattr(lawrence_lab, "LAB_SFT_FILE", sft_path)
    _isolate_no_catalogs(monkeypatch, tmp_path)
    monkeypatch.setenv("LAWRENCE_PAUSE_ROSETTA_BRIDGES", "1")
    monkeypatch.setenv("LAWRENCE_LAB_IN_HEARTBEAT", "1")

    brain = LawrenceBrain(db_path=db_path)
    dec = brain.select_next_decision(mark_assigned=True)
    assert dec is not None
    assert "who_what_why" in dec
    assert dec["who_what_why"]["who"] and dec["who_what_why"]["what"] and dec["who_what_why"]["why"]

    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT who_what_why_json FROM episodes ORDER BY id DESC LIMIT 1").fetchone()
        assert row is not None
        ep_www = json.loads(row[0])
        assert ep_www["who"] and ep_www["what"] and ep_www["why"]

    monkeypatch.setattr(api_server, "_get_lawrence", lambda: brain)
    monkeypatch.setattr(
        lawrence_lab.LawrenceInventionLab,
        "_ask_lab_llm",
        lambda self, prompt: (_valid_confirmed_payload(), "mock:api-lab"),
    )

    client = TestClient(api_server.app)

    r_frame = client.post("/api/lawrence/frame", json={"topic": "Hawking area-entropy saturation"})
    assert r_frame.status_code == 200
    f_body = r_frame.json()
    assert f_body["who_what_why"]["who"] and f_body["who_what_why"]["what"] and f_body["who_what_why"]["why"]
    assert len(f_body["stages"]) == 6

    r0 = client.get("/api/lawrence/lab")
    assert r0.status_code == 200
    assert r0.json()["total"] == 0

    r_run = client.post("/api/lawrence/lab/run", json={"focus_prompt": "horizon energy invariant"})
    assert r_run.status_code == 200
    body = r_run.json()
    assert body["lab"]["verdict"] == "CONFIRMED"
    assert body["lab"]["control_passed"] is True
    assert body["status"]["lab"]["confirmed"] == 1
    assert body["status"]["lab"]["control_verified"] == 1
    assert body["status"]["brain_framework"]["who_what_why_enabled"] is True
    assert body["status"]["brain_framework"]["scientific_method_enabled"] is True

    r1 = client.get("/api/lawrence/lab")
    assert r1.status_code == 200
    assert r1.json()["total"] == 1
    assert r1.json()["recent"][0]["who_what_why"]["why"]

    sys_prompt = brain.build_lawrence_system_prompt()
    assert "WHO / WHAT / WHY Cognitive Brain Snapshot:" in sys_prompt
    assert "Cognitive Protocol (WHO / WHAT / WHY Brain & 6-Step Scientific Method):" in sys_prompt
    assert "Autonomous Invention Lab:" in sys_prompt
    assert "Mass-Energy Equivalence Scaling Law" in sys_prompt

    hb = brain.run_heartbeat(consult_advisor=False)
    assert "lab" in hb
    assert hb["lab"]["verdict"] == "CONFIRMED"

    r_ui = client.get("/science")
    assert r_ui.status_code == 200
    html = r_ui.text
    for marker in (
        "lawrenceLabBtn",
        "lawrenceLabRunBtn",
        "lawrenceLabGrid",
        "/api/lawrence/lab/run",
        "WHO / WHAT / WHY Brain",
        "Scientific Method (6 Steps)",
        "lawrenceStudyBtn",
        "lawrenceLearnBadge",
        "lawrenceLearnGrid",
        "/api/lawrence/study",
    ):
        assert marker in html


def _valid_study_exam_qa() -> Dict[str, str]:
    return {
        "who_what_why_summary": "Inertial observer measures rest mass m [kg] and invariant rest energy E_rest [J] due to 4-momentum symmetry.",
        "governing_principle": "Lorentz invariance of spacetime intervals requires conserved 4-momentum squared norm across inertial observers.",
        "unknown_isolation": "m = E_rest / c**2",
        "scaling_prediction": "Doubling rest mass m strictly doubles E_rest while relativistic factor gamma increases quadratically with beta^2.",
        "breakdown_regime": "Applies to free massive particles in flat Minkowski spacetime; composite bound systems include negative binding energy.",
        "student_math_pitfall": "Omitting the square on c in m*c^2 causes dimensional failure [kg*m/s] instead of Joules [kg*m^2/s^2].",
        "worked_example_idea": "Calculate rest energy of 2.0e-3 kg rest mass and verify classical kinetic limit at v << c.",
    }


def _valid_textbook_draft() -> Dict[str, Any]:
    return {
        "title": "Relativistic Mass-Energy Invariance (Lab Discovery)",
        "level": "undergrad",
        "source_refs": [],
        "equations": [
            {"lhs": "E_rest", "rhs": "m * c**2", "vars": {"E_rest": "J", "m": "kg", "c": "m/s"}}
        ],
        "intuition": (
            "In special relativity, mass is a Lorentz-invariant form of confined energy calibrated by the square of the speed of light. "
            "Every physical particle carrier transfers rest energy proportionally to m, connecting relativistic kinematics to thermodynamics."
        ),
        "variables": [
            {"symbol": "E_rest", "units": "J", "meaning": "Invariant rest energy of the particle"},
            {"symbol": "m", "units": "kg", "meaning": "Rest mass measured in comoving frame"},
            {"symbol": "c", "units": "m/s", "meaning": "Causal vacuum speed of light"},
        ],
        "regime_limits": "Valid for isolated rest-mass systems in weak curvature; total relativistic energy adds gamma factor when velocity v > 0.",
        "derivation_steps": [
            "Write Lorentz 4-momentum squared norm P_mu P^mu = (E_tot/c)^2 - p^2 = (m*c)^2.",
            "Set spatial momentum p = 0 in the particle's instantaneous rest frame.",
            "Multiply both sides by c^2 and take positive root to yield E_rest = m*c^2.",
        ],
        "universe_anchor": "Confirmed in Lawrence Invention Lab sandbox across mass sweeps and low-velocity kinetic Taylor expansion.",
        "worked_example": {
            "prompt": "Compute E_rest (in J) for m = 2.0e-3 kg with c = 2.99792458e8 m/s.",
            "solution_python": "m = 2.0e-3\nc = 2.99792458e8\nE = m * c * c\nprint(f'ANSWER={E:.6e} UNIT=J')\n",
            "scratch_steps": [
                {"step": 1, "note": "Write invariant rest energy", "latex": r"\color{#38bdf8}{E_{\text{rest}}} = m c^2"},
                {"step": 2, "note": "Multiply mass and c squared", "latex": r"(2.0\times 10^{-3}\ \text{kg}) (2.998\times 10^8\ \text{m/s})^2"},
                {"step": 3, "note": "Boxed energy in Joules", "latex": r"\boxed{\color{#4ade80}{E_{\text{rest}} \approx 1.7975 \times 10^{14}\ \text{J}}}"},
            ],
        },
        "problems": [
            {
                "problem_type": "numeric",
                "prompt": "Find E_rest (in J) for m = 5.0e-4 kg.",
                "hint": "Multiply m by c**2.",
                "common_pitfall": "Forgetting to square c.",
                "explanation": "Rest energy grows linearly with rest mass.",
                "solution_python": "m = 5.0e-4\nc = 2.99792458e8\nE = m * c * c\nprint(f'ANSWER={E:.6e} UNIT=J')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Substitute m", "latex": r"\color{#38bdf8}{E_{\text{rest}}} = (5.0\times 10^{-4}) c^2"},
                    {"step": 2, "note": "Boxed result", "latex": r"\boxed{\color{#4ade80}{E_{\text{rest}} \approx 4.4938 \times 10^{13}\ \text{J}}}"},
                ],
            }
        ],
    }


def test_confirmed_lab_discovery_triggers_learning_and_textbook_chapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "lawrence_learn.db"
    sft_path = tmp_path / "learn_sft.jsonl"
    monkeypatch.setattr(lawrence_lab, "LAB_SFT_FILE", sft_path)

    brain = LawrenceBrain(db_path=db_path)
    seen_contexts: list[str] = []

    def _capture_exam(prompt: str) -> Dict[str, str]:
        seen_contexts.append(prompt)
        return _valid_study_exam_qa()

    res = brain.run_lab_cycle(
        focus_prompt="derive relativistic mass-energy equivalence",
        _llm_generator=lambda _p: (_valid_confirmed_payload(), "mock:discoverer"),
        _study_exam_fn=_capture_exam,
        _draft_generator=lambda _att, _fb: _valid_textbook_draft(),
    )

    assert res["verdict"] == "CONFIRMED"
    assert "learning" in res
    lr = res["learning"]
    assert lr["studied_ok"] is True
    assert lr["published"] is True
    assert lr["lesson_id"]
    assert len(seen_contexts) >= 1
    assert "SymPy Partial Sensitivities" in seen_contexts[0]

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        srow = conn.execute("SELECT * FROM discovery_study_log WHERE study_id = ?", (lr["study_id"],)).fetchone()
        assert srow is not None
        assert srow["status"] == "STUDIED_AND_COVERED"
        assert int(srow["mastery_score"]) >= 80
        assert srow["textbook_lesson_id"] == lr["lesson_id"]

        lrow = conn.execute(
            "SELECT id, status, source_refs_json FROM textbook_lessons WHERE id = ?", (lr["lesson_id"],)
        ).fetchone()
        assert lrow is not None and lrow["status"] == "PUBLISHED"
        assert res["promoted_eq_id"] in json.loads(lrow["source_refs_json"])

    learn_st = brain.get_status()["learning"]
    assert learn_st["total_studied"] >= 1
    assert learn_st["covered_in_textbook"] >= 1
    prompt_txt = brain.build_lawrence_system_prompt()
    assert "Discovery Learning & Textbook Phase:" in prompt_txt
    assert "STUDIED_AND_COVERED" in prompt_txt


def test_new_science_principle_studied_and_covered_via_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lawrence_textbook import LawrenceTextbook

    db_path = tmp_path / "lawrence_prin_learn.db"
    brain = LawrenceBrain(db_path=db_path)
    with sqlite3.connect(db_path) as conn:
        now = "2026-12-22T01:00:00+00:00"
        conn.execute(
            """
            INSERT INTO principles(id, title, domain, source_bot, statement, equation, evidence_ref, confidence, novelty_score, created_at, updated_at)
            VALUES('prin_sci_ent_1', 'Radiative Energy Scaling Principle', 'Relativistic Mechanics', 'sciencebot',
                   'Verified across inertial calibration sweeps that rest energy scales with mass times c**2.', 'E_rest = m * c**2', 'sci_cycle_77', 0.92, 88, ?, ?)
            """,
            (now, now),
        )
        conn.commit()

    monkeypatch.setattr(api_server, "_get_lawrence", lambda: brain)
    monkeypatch.setattr(LawrenceTextbook, "_ask_knowledge_exam_llm", lambda self, p: _valid_study_exam_qa())
    monkeypatch.setattr(LawrenceTextbook, "_propose_lesson_draft_llm", lambda self, t, l, c, f="": _valid_textbook_draft())

    client = TestClient(api_server.app)
    r_before = client.get("/api/lawrence/learning")
    assert r_before.status_code == 200
    assert r_before.json()["pending_study_count"] >= 1

    r_study = client.post("/api/lawrence/study", json={"max_new": 1, "include_principles": True})
    assert r_study.status_code == 200
    sb = r_study.json()
    assert sb["study"]["attempted"] == 1
    assert sb["study"]["studied"] == 1
    assert sb["study"]["published"] == 1
    assert sb["status"]["learning"]["covered_in_textbook"] >= 1

    r_after = client.get("/api/lawrence/learning")
    assert r_after.status_code == 200
    assert r_after.json()["covered_in_textbook"] >= 1


def test_real_data_guard_blocks_synthetic_and_hardcoded_and_passes_real_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Write a real temporary GWTC catalog JSON
    cat_file = tmp_path / "gwtc_catalog.json"
    events = [
        {"event": f"GW_test_{i}", "chi_eff": (0.22 if i % 4 != 0 else -0.15), "mass_1_source": 30.0 + i, "mass_2_source": 20.0 + 0.5 * i}
        for i in range(40)
    ]
    cat_file.write_text(json.dumps({"events": events}), encoding="utf-8")
    monkeypatch.setattr(lawrence_lab, "GWTC_CATALOG_FILE", cat_file)

    assert lawrence_lab.target_requires_real_data({"title": "GWTC spin asymmetry", "domain": "Gravitational-Wave Astrophysics", "context": ""}) is True
    assert lawrence_lab.target_requires_real_data({"title": "Non-negativity of squares", "domain": "Formal Mathematics", "context": ""}) is False

    # 1. Synthetic random data MUST be rejected
    fake_code = (
        "import json, os, numpy as np\n"
        "data = json.load(open(os.environ['GWTC_CATALOG_PATH']))\n"
        "arr = np.random.normal(0.2, 0.1, 40)\n"
        "print('LAB_JSON:', json.dumps({'samples': 40, 'data_source': 'gwtc_catalog.json', 'catalog_rows': 40, 'metric': float(arr.mean()), 'null_metric': 0.0, 'control_metric': 0.0, 'control_passed': True}))\n"
        "print('LAB_VERDICT: CONFIRMED')\n"
    )
    res_fake = lawrence_lab.execute_lab_sandbox(fake_code, timeout_s=10.0, require_control=True, require_real_data=True)
    assert res_fake["ok"] is False
    assert "synthetic random generator" in res_fake["output"].lower()

    # 2. Hardcoded without reading GWTC_CATALOG_PATH MUST be rejected
    hardcoded_code = (
        "import json\n"
        "n_pos, n_neg = 30, 10\n"
        "asym = (n_pos - n_neg) / (n_pos + n_neg)\n"
        "print('LAB_JSON:', json.dumps({'samples': 40, 'data_source': 'gwtc_catalog.json', 'catalog_rows': 40, 'metric': asym, 'null_metric': 0.0, 'control_metric': 0.0, 'control_passed': True}))\n"
        "print('LAB_VERDICT: CONFIRMED')\n"
    )
    res_hc = lawrence_lab.execute_lab_sandbox(hardcoded_code, timeout_s=10.0, require_control=True, require_real_data=True)
    assert res_hc["ok"] is False
    assert "os.environ" in res_hc["output"]

    # 3. Genuine catalog load + permutation negative control MUST succeed
    real_code = (
        "import json, os, random\n"
        "with open(os.environ['GWTC_CATALOG_PATH'], 'r', encoding='utf-8') as f:\n"
        "    rows = json.load(f)['events']\n"
        "vals = [float(r['chi_eff']) for r in rows if r.get('chi_eff') is not None]\n"
        "n_pos = sum(1 for v in vals if v > 0)\n"
        "n_neg = sum(1 for v in vals if v <= 0)\n"
        "asym = (n_pos - n_neg) / len(vals)\n"
        "rng = random.Random(42)\n"
        "shuffled = [1 if v > 0 else -1 for v in vals]\n"
        "rng.shuffle(shuffled)\n"
        "ctrl_mean = sum(shuffled) / len(shuffled)\n"
        "print('LAB_JSON:', json.dumps({'samples': len(vals), 'data_source': 'gwtc_catalog.json', 'catalog_rows': len(rows), 'metric': asym, 'null_metric': 0.0, 'control_metric': ctrl_mean, 'control_passed': True}))\n"
        "print('LAB_VERDICT: CONFIRMED')\n"
    )
    res_real = lawrence_lab.execute_lab_sandbox(real_code, timeout_s=10.0, require_control=True, require_real_data=True)
    assert res_real["ok"] is True
    assert res_real["verdict"] == "CONFIRMED"
    assert res_real["real_data_used"] is True
    assert res_real["data_source"] == "gwtc_catalog.json"


def test_real_data_guard_repairs_and_persists_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cat_file = tmp_path / "gwtc_catalog.json"
    events = [
        {"event": f"GW_rep_{i}", "chi_eff": (0.3 if i % 5 != 0 else -0.1), "mass_1_source": 35.0, "mass_2_source": 25.0}
        for i in range(30)
    ]
    cat_file.write_text(json.dumps({"events": events}), encoding="utf-8")
    monkeypatch.setattr(lawrence_lab, "GWTC_CATALOG_FILE", cat_file)
    sft_path = tmp_path / "rd_sft.jsonl"
    monkeypatch.setattr(lawrence_lab, "LAB_SFT_FILE", sft_path)

    db_path = tmp_path / "lawrence_rd.db"
    brain = LawrenceBrain(db_path=db_path)
    calls: list[str] = []

    def _gen(prompt: str) -> Tuple[Dict[str, Any], str]:
        calls.append(prompt)
        payload = _valid_confirmed_payload()
        payload["invention_name"] = "GWTC Aligned Spin Sign Asymmetry"
        payload["domain"] = "Gravitational-Wave Astrophysics"
        payload["lhs"] = "asym_spin"
        payload["rhs"] = "(n_pos - n_neg) / n_tot"
        payload["vars_units"] = {"asym_spin": "1", "n_pos": "1", "n_neg": "1", "n_tot": "1"}
        if len(calls) == 1:
            payload["experiment_code"] = (
                "import json, random\n"
                "vals = [random.gauss(0.2, 0.1) for _ in range(30)]\n"
                "print('LAB_JSON:', json.dumps({'samples': 30, 'data_source': 'gwtc', 'catalog_rows': 30, 'metric': 0.6, 'null_metric': 0.0, 'control_metric': 0.0, 'control_passed': True}))\n"
                "print('LAB_VERDICT: CONFIRMED')\n"
            )
            return payload, "mock:synthetic-attempt"
        payload["experiment_code"] = (
            "import json, os\n"
            "rows = json.load(open(os.environ['GWTC_CATALOG_PATH'], 'r', encoding='utf-8'))['events']\n"
            "n_pos = sum(1 for r in rows if r['chi_eff'] > 0)\n"
            "n_neg = sum(1 for r in rows if r['chi_eff'] <= 0)\n"
            "asym = (n_pos - n_neg) / len(rows)\n"
            "print('LAB_JSON:', json.dumps({'samples': len(rows), 'data_source': 'gwtc_catalog.json', 'catalog_rows': len(rows), 'metric': asym, 'null_metric': 0.0, 'control_metric': 0.0, 'control_passed': True}))\n"
            "print('LAB_VERDICT: CONFIRMED')\n"
        )
        return payload, "mock:real-attempt"

    res = brain.run_lab_cycle(
        focus_prompt="Test GWTC binary black hole spin asymmetry in catalog",
        domain="Gravitational-Wave Astrophysics",
        _llm_generator=_gen,
    )
    assert len(calls) == 2
    assert "real-data guard" in calls[1].lower()
    assert res["verdict"] == "CONFIRMED"
    assert res["real_data_used"] is True
    assert res["data_source"] == "gwtc_catalog.json"
    summary = brain.get_lab_summary(limit=5)
    assert summary["real_data_verified"] == 1


def test_llm_failover_handles_429_and_switches_to_groq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import urllib.error

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    seen_urls: list[str] = []

    class _FakeResp:
        def __init__(self, body: str):
            self.body = body.encode("utf-8")
            self.status = 200
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return self.body

    def _fake_urlopen(req, timeout=30):
        u = req.full_url
        seen_urls.append(u)
        assert req.get_header("User-agent")
        if "openrouter.ai" in u:
            raise urllib.error.HTTPError(u, 429, "Too Many Requests", {}, io.BytesIO(b"rate limit"))
        if "api.groq.com" in u:
            return _FakeResp(json.dumps({"model": "qwen/qwen3.8-27b", "choices": [{"message": {"content": json.dumps(_valid_confirmed_payload())}}]}))
        raise AssertionError(f"Unexpected URL: {u}")

    monkeypatch.setattr(lawrence_lab.urllib.request, "urlopen", _fake_urlopen)
    parsed, tag = lawrence_lab.call_backup_llm_json("Invent something", allow_pod_fallback=False)
    assert parsed is not None
    assert tag.startswith("groq:")
    # Bailed out after first 429 instead of hammering all 3 OR models
    assert sum(1 for u in seen_urls if "openrouter.ai" in u) == 1
    assert any("api.groq.com" in u for u in seen_urls)


