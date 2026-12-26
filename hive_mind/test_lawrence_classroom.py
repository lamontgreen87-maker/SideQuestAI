"""Verification tests for Lawrence's The Classroom UI, Fact-Checked Visual Aids, Voice I/O, and Multi-Angle Switcher."""
from pathlib import Path
import json
import re
import shutil
import subprocess
import sys
import tempfile

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))

import api_server
from lawrence_brain import LawrenceBrain
from lawrence_textbook import LawrenceTextbook
from lawrence_classroom import (
    ACADEMIC_LEVELS,
    ACHIEVEMENT_CATALOG,
    TEACHING_MODES,
    LawrenceClassroom,
    _foundation_visual_specs,
    _starter_visual_specs,
    execute_visual_python,
    extract_youtube_video_id,
    fact_check_visual_spec,
    normalize_academic_level,
)


def _make_classroom(tmp_path: Path, *, with_brain: bool = False) -> LawrenceClassroom:
    if with_brain:
        LawrenceBrain(
            db_path=tmp_path / "lawrence.db",
            weights_path=tmp_path / "weights.pt",
            science_db=tmp_path / "science.db",
            codebot_db=tmp_path / "codebot.db",
            publish_index=tmp_path / "publish_index.json",
        )
    tb = LawrenceTextbook(db_path=tmp_path / "lawrence.db", science_db=tmp_path / "science.db")
    tb.seed_core_textbook()
    return LawrenceClassroom(db_path=tmp_path / "lawrence.db", science_db=tmp_path / "science.db", textbook=tb)


def test_starter_visuals_pass_sympy_python_and_claim_fact_checks():
    specs = _starter_visual_specs()
    assert len(specs) == 5
    for lid, spec in specs.items():
        rep = fact_check_visual_spec(spec)
        assert rep["valid"] is True, f"{lid} failed: {rep['errors']}"
        assert rep["fact_score"] >= 90
        assert rep["sympy_verified"] is True
        assert rep["python_executed"] is True
        assert len(rep["series"]) >= 1
        assert len(rep["landmarks"]) >= 2
        assert all(c["passed"] for c in rep["claims_verified"])


def test_fact_checker_rejects_broken_units_unsafe_python_and_fabricated_landmarks():
    unsafe = execute_visual_python("import os\nprint('VISUAL_JSON={}')\n")
    assert unsafe["ok"] is False

    bad_unit_spec = {
        "title": "Broken Force Visual",
        "equation_lhs": "E",
        "equation_rhs": "m * v",
        "vars": {"E": "J", "m": "kg", "v": "m/s"},
        "python_code": (
            "import json\n"
            "payload = {'series': [{'name': 'E', 'points': [[1, 1], [2, 2], [3, 3], [4, 4]]}], "
            "'landmarks': [{'x': 2.0, 'y': 2.0, 'series_idx': 0, 'label': 'Pt'}], "
            "'claims': [{'claim': 'rises', 'kind': 'monotonic_inc', 'series_idx': 0}]}\n"
            "print('VISUAL_JSON=' + json.dumps(payload))\n"
        ),
    }
    rep_bad_unit = fact_check_visual_spec(bad_unit_spec)
    assert rep_bad_unit["valid"] is False
    assert any("SymPy equation audit failed" in e for e in rep_bad_unit["errors"])

    fake_landmark_spec = {
        "title": "Hallucinated Landmark",
        "equation_lhs": "F",
        "equation_rhs": "m * a",
        "vars": {"F": "N", "m": "kg", "a": "m/s^2"},
        "x_label": "Acceleration",
        "y_label": "Force",
        "x_unit": "m/s^2",
        "y_unit": "N",
        "python_code": (
            "import json\n"
            "pts = [[float(x), 2.0 * x] for x in range(1, 12)]\n"
            "payload = {'series': [{'name': 'F', 'points': pts}], "
            "'landmarks': [{'x': 3.0, 'y': 999.0, 'series_idx': 0, 'label': 'Fake pin'}], "
            "'claims': [{'claim': 'decreasing curve', 'kind': 'monotonic_dec', 'series_idx': 0}]}\n"
            "print('VISUAL_JSON=' + json.dumps(payload))\n"
        ),
    }
    rep_fake = fact_check_visual_spec(fake_landmark_spec)
    assert rep_fake["valid"] is False
    assert any("Fact-check mismatch on landmark" in e or "Landmark" in e for e in rep_fake["errors"])
    assert any("Fact-check claim failed" in e for e in rep_fake["errors"])
    assert rep_fake["claims_verified"][0]["passed"] is False


def test_visual_fact_check_repair_loop_fixes_bad_draft_in_two_attempts(tmp_path):
    cr = _make_classroom(tmp_path)
    seen_feedback = []

    def _generator(attempt: int, feedback: str):
        seen_feedback.append(feedback)
        if attempt == 1:
            return {
                "title": "Escape Velocity vs Distance",
                "equation_lhs": "v_esc",
                "equation_rhs": "sqrt(2 * G * M / r)",
                "vars": {"v_esc": "m/s", "G": "m^3/(kg*s^2)", "M": "kg", "r": "m"},
                "python_code": (
                    "import json, math\n"
                    "pts = [[float(r), math.sqrt(2.0 * 6.6743e-11 * 5.972e24 / (r * 1e6))] for r in range(6, 20)]\n"
                    "payload = {'series': [{'name': 'v_esc', 'points': pts}], "
                    "'landmarks': [{'x': 10.0, 'y': 999999.0, 'series_idx': 0, 'label': 'Wrong Y'}], "
                    "'claims': [{'claim': 'decreases', 'kind': 'monotonic_dec', 'series_idx': 0}]}\n"
                    "print('VISUAL_JSON=' + json.dumps(payload))\n"
                ),
            }
        return {
            "title": "Earth Escape Speed vs Orbital Radius",
            "equation_lhs": "v_esc",
            "equation_rhs": "sqrt(2 * G * M / r)",
            "vars": {"v_esc": "m/s", "G": "m^3/(kg*s^2)", "M": "kg", "r": "m"},
            "x_label": "Radius",
            "x_unit": "10^6 m",
            "y_label": "v_esc (m/s)",
            "y_unit": "m/s",
            "python_code": (
                "import json, math\n"
                "rs = [6.371 + i for i in range(12)]\n"
                "pts = [[r, math.sqrt(2.0 * 6.6743e-11 * 5.9722e24 / (r * 1e6))] for r in rs]\n"
                "v_surf = pts[0][1]\n"
                "payload = {'series': [{'name': 'v_esc (m/s)', 'points': pts}], "
                "'landmarks': [{'x': 6.371, 'y': v_surf, 'series_idx': 0, 'label': 'Earth surface 11.19 km/s'}], "
                "'claims': [{'claim': 'Escape velocity decays monotonically with radius', 'kind': 'monotonic_dec', 'series_idx': 0}, "
                "{'claim': 'Surface escape speed exceeds 11,000 m/s', 'kind': 'bound', 'series_idx': 0, 'x': 6.371, 'op': 'gt', 'bound': 11000.0}]}\n"
                "print('VISUAL_JSON=' + json.dumps(payload))\n"
            ),
        }

    res = cr.compile_verified_visual_aid(
        question="Plot Earth escape speed vs orbital radius",
        lesson_id="les_bh_horizons_undergrad",
        max_retries=3,
        _draft_generator=_generator,
    )
    assert res["ok"] is True
    assert res["published"] is True
    assert res["attempts"] == 2
    assert res["fact_score"] >= 90
    assert "Fact-check mismatch on landmark" in seen_feedback[1]

    # Always-bad generator cleanly rejects without publishing
    bad_res = cr.compile_verified_visual_aid(
        question="Broken curve test",
        max_retries=3,
        _draft_generator=lambda a, f: {"title": "Empty", "python_code": "print('nope')"},
    )
    assert bad_res["published"] is False
    assert bad_res["attempts"] == 3


def test_pedagogy_angle_switch_signals_and_classroom_system_prompt(tmp_path):
    assert len(TEACHING_MODES) == 7
    cr = _make_classroom(tmp_path)

    st0 = cr.get_classroom_state(lesson_id="les_bh_horizons_undergrad", mode_id="first_principles")
    assert len(st0["teaching_modes"]) == 7
    assert st0["active_lesson"]["id"] == "les_bh_horizons_undergrad"
    assert st0["visual_aid"]["fact_score"] == 100

    sw = cr.switch_pedagogical_angle(
        lesson_id="les_bh_horizons_undergrad",
        current_mode="first_principles",
        reason="confused",
    )
    assert sw["switched_from"] == "first_principles"
    assert sw["next_mode"] != "first_principles"
    assert sw["changed"] is True
    assert "lead" in sw["angle_playbook"]

    sig = cr.record_comprehension_signal(
        lesson_id="les_bh_horizons_undergrad",
        mode_id=sw["next_mode"],
        signal="understood",
        note="analogy clicked",
    )
    assert sig["ok"] is True

    st1 = cr.get_classroom_state(lesson_id="les_bh_horizons_undergrad", mode_id=sw["next_mode"])
    assert st1["mode_stats"][sw["next_mode"]]["understood"] >= 1

    prompt = cr.build_classroom_system_prompt(
        lesson_id="les_bh_horizons_undergrad",
        mode_id="feynman_trap",
        angle_action="switch",
    )
    assert "FEYNMAN & PITFALL HUNT" in prompt
    assert "SWITCH ANGLES" in prompt
    assert "Fact-Checked Visual Aid" in prompt


def test_api_classroom_routes_speech_ui_and_journal_isolation(tmp_path, monkeypatch):
    cr = _make_classroom(tmp_path, with_brain=True)
    monkeypatch.setattr(api_server, "_get_classroom", lambda: cr)
    monkeypatch.setattr(api_server, "_get_textbook", lambda: cr.textbook)

    client = TestClient(api_server.app)

    r_html = client.get("/classroom")
    assert r_html.status_code == 200
    assert "Lawrence · The Classroom" in r_html.text
    assert "SpeechSynthesisUtterance" in r_html.text
    assert "SpeechRecognition" in r_html.text
    assert "katex@0.16.11" in r_html.text
    assert "Still Fuzzy? Switch Angle" in r_html.text
    assert "Show Me Another Angle" in r_html.text
    assert 'id="autoReEvalToggle" type="checkbox" />' in r_html.text
    assert 'id="autoReEvalToggle" type="checkbox" checked' not in r_html.text

    # Nav links present on sibling dashboards
    assert 'href="/classroom"' in client.get("/textbook").text
    assert 'href="/classroom"' in client.get("/science").text

    r_st = client.get("/api/classroom/state?lesson_id=les_gw_chirp_undergrad&mode=visual")
    assert r_st.status_code == 200
    st_json = r_st.json()
    assert st_json["active_mode"] == "visual"
    assert st_json["visual_aid"]["fact_score"] == 100

    r_sw = client.post(
        "/api/classroom/angle/switch",
        json={"lesson_id": "les_gw_chirp_undergrad", "current_mode": "visual", "reason": "confused"},
    )
    assert r_sw.status_code == 200
    assert r_sw.json()["switched_from"] == "visual"
    assert r_sw.json()["active_mode"] != "visual"

    r_sig = client.post(
        "/api/classroom/signal",
        json={"lesson_id": "les_gw_chirp_undergrad", "mode": r_sw.json()["active_mode"], "signal": "understood"},
    )
    assert r_sig.status_code == 200
    assert r_sig.json()["ok"] is True

    # Ensure classroom_mode=True isolates shaman_journal AND injects Socratic angle + visual context
    journal_calls = []
    captured_payloads = []
    monkeypatch.setattr(api_server.shaman_journal, "add_entry", lambda **kw: journal_calls.append(kw))
    monkeypatch.setattr(
        api_server.shaman_journal,
        "build_memory_system_prompt",
        lambda **kw: journal_calls.append({"mem_read": True}),
    )

    class _FakeResp:
        ok = True
        status_code = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def iter_lines(self):
            yield json.dumps({"message": {"content": "Watch the M_c chirp curve rise!"}, "done": True}).encode("utf-8")

    def _fake_post(*args, **kwargs):
        captured_payloads.append(kwargs.get("json") or {})
        return _FakeResp()

    monkeypatch.setattr(api_server.requests, "post", _fake_post)

    r_chat = client.post(
        "/api/chat/stream",
        json={
            "classroom_mode": True,
            "journal_mode": True,
            "lesson_id": "les_gw_chirp_undergrad",
            "teaching_mode": "socratic",
            "angle_action": "switch",
            "messages": [{"role": "user", "content": "Help me read the chirp curve"}],
        },
    )
    assert r_chat.status_code == 200
    assert "chirp curve rise" in r_chat.text
    assert journal_calls == []
    assert captured_payloads
    sys_content = captured_payloads[0]["messages"][0]["content"]
    assert "SOCRATIC COACH" in sys_content
    assert "Fact-Checked Visual Aid" in sys_content
    assert "openStylusBtn" in r_html.text
    assert "touch-action: none" in r_html.text
    assert "palmRejectToggle" in r_html.text
    assert "mathFontSelect" in r_html.text
    assert "STIX Two Text" in r_html.text
    assert "@fontsource/stix-two-math" in r_html.text
    assert "cmu-serif.css" in r_html.text
    assert "Noto Sans Math" in r_html.text
    assert "apiFetch" in r_html.text
    assert "obj.message && obj.message.content" in r_html.text
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", r_html.text, re.S)
    assert len(scripts) == 1
    assert not re.search(r"\};\s*\n\s*[A-Za-z_$][A-Za-z0-9_$]*\s*:", scripts[0])
    if shutil.which("node"):
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tmp_js:
            tmp_js.write(scripts[0])
            tmp_js_path = tmp_js.name
        try:
            chk = subprocess.run(["node", "--check", tmp_js_path], capture_output=True, text=True)
            assert chk.returncode == 0, f"Classroom inline JS syntax error: {chk.stderr}"
        finally:
            Path(tmp_js_path).unlink(missing_ok=True)
    assert 'href="/classroom#scratchpad"' in client.get("/textbook").text
    assert 'href="/classroom#scratchpad"' in client.get("/science").text


def test_lecture_ingestion_opinion_link_and_universe_kb(tmp_path, monkeypatch):
    assert extract_youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=12s") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://youtu.be/x7y8Z9aBcDe?si=123") == "x7y8Z9aBcDe"
    assert extract_youtube_video_id("https://www.youtube.com/shorts/AbCdEf12345") == "AbCdEf12345"
    assert extract_youtube_video_id("https://example.com/not-youtube") == ""

    brain = LawrenceBrain(
        db_path=tmp_path / "lawrence.db",
        weights_path=tmp_path / "weights.pt",
        science_db=tmp_path / "science.db",
        codebot_db=tmp_path / "codebot.db",
        publish_index=tmp_path / "publish_index.json",
    )
    cr = _make_classroom(tmp_path)

    # 1. Ingest a black hole lecture with mocked LLM critic verifying opinion + canon linking
    res = cr.ingest_lecture(
        url="https://youtu.be/BH99TestVid?t=42",
        title="Why Black Holes Lose Mass and Evaporate",
        speaker="Astrophysics Channel",
        transcript=(
            "Imagine escape speed climbing to c at the Schwarzschild radius r_s = 2*G*M/c**2. "
            "Most viewers guess heavier black holes radiate hotter, yet Hawking temperature obeys T_H = hbar*c**3/(8*pi*G*M*k_B) "
            "so T_H drops linearly as mass rises. Note the rough toy scaling P_evap = k_toy / M**2 omits greybody factors."
        ),
        _critic_fn=lambda ctx: {
            "pillar": "frontier_a",
            "lawrence_opinion": (
                "Excellent conceptual flip highlighting why Hawking temperature cools as horizon area grows; "
                "however, the speaker's luminosity scaling drops dimensionless greybody transmission factors."
            ),
            "key_insights": ["Larger Schwarzschild radius cools T_H inversely with mass M."],
            "teaching_moves": [{"move": "misconception", "description": "Confront expectation that hotter=bigger before showing 1/M."}],
            "credibility_score": 89,
            "pedagogy_score": 94,
        },
    )
    assert res["ok"] is True
    lec = res["lecture"]
    assert lec["url"] == "https://www.youtube.com/watch?v=BH99TestVid"
    assert lec["credibility_score"] == 89
    assert lec["pedagogy_score"] == 94
    assert "greybody" in lec["lawrence_opinion"]
    assert any("CONJECTURE_QUEUED" == c["verdict"] or "CANON" in c["verdict"] for c in lec["claims_audit"])

    # 2. Verify Lawrence's master system prompt & Classroom prompt both carry the lecture + link + opinion
    brain_prompt = brain.build_lawrence_system_prompt("What did that lecture miss?")
    assert "Why Black Holes Lose Mass and Evaporate" in brain_prompt
    assert "https://www.youtube.com/watch?v=BH99TestVid" in brain_prompt
    assert "greybody" in brain_prompt

    cr_prompt = cr.build_classroom_system_prompt(
        lesson_id="les_bh_horizons_undergrad",
        mode_id="analogy",
        lecture_id=lec["lecture_id"],
    )
    assert "ACTIVE STUDIED LECTURE REFERENCE" in cr_prompt
    assert "https://www.youtube.com/watch?v=BH99TestVid" in cr_prompt

    # 3. Verify API lecture list + ingest + empty validation + deterministic offline critic fallback
    monkeypatch.setattr(api_server, "_get_classroom", lambda: cr)
    monkeypatch.setattr(api_server, "_get_textbook", lambda: cr.textbook)
    client = TestClient(api_server.app)

    r_bad = client.post("/api/classroom/lectures/ingest", json={})
    assert r_bad.status_code == 400

    monkeypatch.setattr(cr, "_call_json_llm", lambda *a, **kw: None)
    r_ing = client.post(
        "/api/classroom/lectures/ingest",
        json={
            "url": "https://example.org/mit-thermo-lecture",
            "title": "Landauer Erasure & Maxwell Demon",
            "speaker": "MIT Physics",
            "transcript": "Imagine resetting one coin bit at temperature T. Minimum dissipation Q_min = k_B * T * log(2).",
        },
    )
    assert r_ing.status_code == 200
    d_ing = r_ing.json()
    assert d_ing["ok"] is True
    assert d_ing["lecture"]["url"] == "https://example.org/mit-thermo-lecture"
    assert "skip" in d_ing["lecture"]["lawrence_opinion"].lower() or "prefactor" in d_ing["lecture"]["lawrence_opinion"].lower()

    r_list = client.get("/api/classroom/lectures")
    assert r_list.status_code == 200
    assert len(r_list.json()["lectures"]) == 2


def test_start_from_levels_pages_and_ai_re_evaluation(tmp_path, monkeypatch):
    # 1. Alias normalization & ordered 4-page ladder
    assert [lvl["id"] for lvl in ACADEMIC_LEVELS] == ["highschool", "college", "grad", "frontier"]
    assert normalize_academic_level("hs") == "highschool"
    assert normalize_academic_level("collage") == "college"
    assert normalize_academic_level("undergrad") == "college"
    assert normalize_academic_level("phd") == "grad"
    assert normalize_academic_level("research") == "frontier"

    cr = _make_classroom(tmp_path)
    state_hs = cr.get_classroom_state(lesson_id="les_bh_horizons_undergrad", mode_id="analogy")
    assert state_hs["active_level"] == "highschool"
    assert state_hs["level_page"]["page_num"] == 1
    assert state_hs["level_page"]["total_pages"] == 4
    assert len(state_hs["level_pages_summary"]) == 4

    # 2. Switching levels acts like flipping distinct pages for the exact same lesson
    state_col = cr.switch_lesson_level(
        lesson_id="les_bh_horizons_undergrad",
        current_level="highschool",
        target_level="college",
        mode_id="first_principles",
        re_evaluate=False,
    )
    assert state_col["active_level"] == "college"
    assert state_col["switched_from_level"] == "highschool"
    assert state_col["changed_level"] is True
    assert state_col["level_page"]["page_num"] == 2
    assert state_col["level_page"]["summary"] != state_hs["level_page"]["summary"]

    # 3. AI re-evaluation refines the active page while staying grounded in canon equations
    monkeypatch.setattr(
        cr,
        "_call_json_llm",
        lambda *a, **kw: {
            "summary": "Euclidean horizon regularity enforces thermal periodicity beta = 8*pi*G*M/(hbar*c^3) directly on the Schwarzschild metric.",
            "what_changes": "Replaces Newtonian escape argument with Euclidean KMS periodicity.",
            "level_focus": "Conical-singularity removal & greybody factor Gamma(omega).",
            "key_points": ["Surface gravity kappa = c^4/(4GM)", "Hawking temperature follows KMS period"],
            "checkpoint_question": "Why must imaginary time tau have period 4*pi*r_s/c near the horizon?",
        },
    )
    state_grad = cr.switch_lesson_level(
        lesson_id="les_bh_horizons_undergrad",
        current_level="college",
        target_level="grad",
        mode_id="first_principles",
        re_evaluate=True,
    )
    assert state_grad["active_level"] == "grad"
    assert state_grad["re_evaluated"] is True
    assert state_grad["level_page"]["page_num"] == 3
    assert state_grad["level_page"]["ai_evaluated"] is True
    assert "Euclidean" in state_grad["level_page"]["summary"]

    # 4. System prompt carries the active academic page & explicit RE-EVALUATE directive on switch
    prompt_grad = cr.build_classroom_system_prompt(
        lesson_id="les_bh_horizons_undergrad",
        mode_id="first_principles",
        angle_action="level_switch",
        level_id="grad",
    )
    assert "PAGE 3 · GRAD" in prompt_grad
    assert "RE-EVALUATE your explanation" in prompt_grad

    # 5. API routes & UI DOM markers for Start Level selector & Switchable Lesson Pages
    monkeypatch.setattr(api_server, "_get_classroom", lambda: cr)
    monkeypatch.setattr(api_server, "_get_textbook", lambda: cr.textbook)
    client = TestClient(api_server.app)

    r_html = client.get("/classroom")
    assert r_html.status_code == 200
    for marker in ("startLevelSelect", "lessonPagesCard", "levelPageTabs", "reEvalLevelBtn", "prevLevelPageBtn", "nextLevelPageBtn", "autoReEvalToggle"):
        assert marker in r_html.text

    r_st = client.get("/api/classroom/state?lesson_id=les_bh_horizons_undergrad&level=frontier")
    assert r_st.status_code == 200
    assert r_st.json()["active_level"] == "frontier"
    assert r_st.json()["level_page"]["page_num"] == 4

    monkeypatch.setattr(cr, "_call_json_llm", lambda *a, **kw: None)
    r_sw = client.post(
        "/api/classroom/level/switch",
        json={
            "lesson_id": "les_bh_horizons_undergrad",
            "current_level": "frontier",
            "target_level": "collage",
            "mode_id": "analogy",
            "re_evaluate": True,
        },
    )
    assert r_sw.status_code == 200
    d_sw = r_sw.json()
    assert d_sw["active_level"] == "college"
    assert d_sw["level_page"]["page_num"] == 2
    assert d_sw["switched_from_level"] == "frontier"

    captured_stream = []

    class _FakeStreamResp:
        ok = True
        status_code = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def iter_lines(self):
            yield json.dumps({"message": {"role": "assistant", "content": "Grad metric view ready."}, "done": True}).encode("utf-8")

    monkeypatch.setattr(api_server.requests, "post", lambda *a, **kw: (captured_stream.append(kw.get("json") or {}) or _FakeStreamResp()))
    r_chat = client.post(
        "/api/chat/stream",
        json={
            "classroom_mode": True,
            "lesson_id": "les_bh_horizons_undergrad",
            "level": "grad",
            "teaching_mode": "first_principles",
            "angle_action": "level_switch",
            "messages": [{"role": "user", "content": "Re-evaluate this at grad level."}],
        },
    )
    assert r_chat.status_code == 200
    assert "Grad metric view ready" in r_chat.text
    assert "PAGE 3 · GRAD" in captured_stream[0]["messages"][0]["content"]


def test_progressive_foundations_calibration_and_achievements(tmp_path: Path, monkeypatch) -> None:
    # 1. Foundation visuals pass SymPy + Python fact-checking without altering core 5 starter specs
    f_specs = _foundation_visual_specs()
    assert len(f_specs) == 3
    for vid, spec in f_specs.items():
        rep = fact_check_visual_spec(spec)
        assert rep["valid"] is True, f"{vid} failed fact check: {rep}"
        assert rep["fact_score"] >= 90

    # 2. Fresh Classroom starts uncalibrated on Lesson 1 (High School), ordered progression Tier 1 -> Tier 7
    cr = _make_classroom(tmp_path)
    st0 = cr.get_classroom_state()
    assert st0["active_lesson"]["id"] == "les_01_orientation_motion"
    assert st0["active_level"] == "highschool"
    assert not st0["student_profile"]["calibrated"]
    assert len(st0["curriculum_path"]) == 8
    assert st0["curriculum_path"][0]["id"] == "les_01_orientation_motion"
    assert st0["curriculum_path"][0]["difficulty_tier"] == 1
    assert st0["curriculum_path"][-2]["id"] == "les_bh_horizons_undergrad"
    assert st0["curriculum_path"][-1]["id"] == "les_gw_chirp_undergrad"
    assert st0["curriculum_path"][-1]["difficulty_tier"] == 7
    assert st0["achievements"]["unlocked_count"] == 0
    assert st0["achievements"]["total_count"] == len(ACHIEVEMENT_CATALOG) == 10

    # 3. Lesson 1 prompt asks where the student is in Physics & Math before calibration
    prompt0 = cr.build_classroom_system_prompt(lesson_id="les_01_orientation_motion", level_id="highschool")
    assert "[LESSON 1 ONBOARDING" in prompt0
    assert "Physics" in prompt0 and "Math" in prompt0

    # 4. Wire FastAPI client, test calibration endpoint & trophy room /trophies route
    monkeypatch.setattr(api_server, "_get_classroom", lambda: cr)
    monkeypatch.setattr(api_server, "_get_textbook", lambda: cr.textbook)
    monkeypatch.setattr(cr, "_call_json_llm", lambda *a, **kw: None)
    client = TestClient(api_server.app)

    r_tr = client.get("/trophies")
    assert r_tr.status_code == 200
    for marker in (
        "trophyOpenBtn",
        "trophiesModal",
        "trophyGrid",
        "calibrationCard",
        "curriculumTrackStrip",
        "calibPhysicsSelect",
        "calibMathSelect",
    ):
        assert marker in r_tr.text

    r_cal = client.post(
        "/api/classroom/calibrate",
        json={
            "physics_background": "college mechanics and thermodynamics",
            "math_background": "single variable calculus",
            "goal": "build toward black hole thermodynamics",
            "mode_id": "analogy",
        },
    )
    assert r_cal.status_code == 200
    d_cal = r_cal.json()
    assert d_cal["ok"] is True
    assert d_cal["active_level"] == "college"
    assert d_cal["active_lesson"]["id"] == "les_thermo_info_undergrad"
    assert d_cal["student_profile"]["calibrated"] == 1
    assert any(t["id"] == "ach_calibrated" for t in d_cal["newly_unlocked"])
    path_status = {item["id"]: item["track_status"] for item in d_cal["curriculum_path"]}
    assert path_status["les_01_orientation_motion"] == "fast_track"
    assert path_status["les_thermo_info_undergrad"] == "recommended"

    # 5. Earn remaining 9 trophies through real Classroom workflows -> 10/10
    r_sw = client.post(
        "/api/classroom/angle/switch",
        json={"lesson_id": "les_thermo_info_undergrad", "current_mode": "analogy", "reason": "confused", "level": "college"},
    )
    assert r_sw.status_code == 200
    assert any(t["id"] == "ach_angle_shifter" for t in r_sw.json()["newly_unlocked"])

    r_lvl = client.post(
        "/api/classroom/level/switch",
        json={"lesson_id": "les_thermo_info_undergrad", "current_level": "college", "target_level": "grad", "mode_id": "analogy", "re_evaluate": True},
    )
    assert r_lvl.status_code == 200
    lvl_ids = {t["id"] for t in r_lvl.json()["newly_unlocked"]}
    assert {"ach_level_jumper", "ach_grad_climb"} <= lvl_ids

    for lid, mod in (
        ("les_01_orientation_motion", "analogy"),
        ("les_02_gravity_escape", "visual"),
        ("les_thermo_info_undergrad", "scratch_paper"),
    ):
        rs = client.post("/api/classroom/signal", json={"lesson_id": lid, "mode": mod, "signal": "understood"})
        assert rs.status_code == 200

    r_pad = client.post("/api/classroom/achievements/event", json={"event": "stylus_used", "detail": "les_01_orientation_motion"})
    assert r_pad.status_code == 200
    assert any(t["id"] == "ach_stylus_worker" for t in r_pad.json()["newly_unlocked"])

    custom_spec = dict(f_specs["les_01_orientation_motion"])
    custom_spec["visual_id"] = "vis_custom_kinematics_check"
    vis_res = cr.compile_verified_visual_aid(
        question="Plot free-fall v(t) curve",
        lesson_id="les_01_orientation_motion",
        _draft_generator=lambda _att, _fb: custom_spec,
    )
    assert vis_res["published"] is True
    assert any(t["id"] == "ach_visual_scientist" for t in vis_res["newly_unlocked"])

    lec_res = cr.ingest_lecture(
        url="https://www.youtube.com/watch?v=9P83v2hK4tM",
        title="Kinematics and Conservation Laws",
        speaker="Prof. Test",
        transcript="Newton's second law F = m * a connects force to acceleration, while kinetic energy scales as v^2.",
        _critic_fn=lambda ctx: {
            "pillar": "general",
            "lawrence_opinion": "Clear pedagogical framing connecting force directly to quadratic velocity scaling.",
            "key_insights": ["Force drives dv/dt cleanly."],
            "teaching_moves": [{"move": "analogy", "description": "Doubling speed quadruples braking distance."}],
            "credibility_score": 95,
            "pedagogy_score": 92,
        },
    )
    assert lec_res["ok"] is True
    assert any(t["id"] == "ach_lecture_critic" for t in lec_res["newly_unlocked"])

    r_ach = client.get("/api/classroom/achievements")
    assert r_ach.status_code == 200
    summary = r_ach.json()["achievements"]
    expected_xp = sum(a["xp"] for a in ACHIEVEMENT_CATALOG)
    assert summary["unlocked_count"] == 10
    assert summary["total_count"] == 10
    assert summary["pct"] == 100
    assert summary["total_xp"] == expected_xp
    assert summary["rank_title"] == "Grand Unification Scholar"

    # 6. Chat auto-calibration during Lesson 1 stream updates student placement & yields stream calibration header
    cr_chat = _make_classroom(tmp_path / "chat_calib")
    monkeypatch.setattr(api_server, "_get_classroom", lambda: cr_chat)
    monkeypatch.setattr(api_server, "_get_textbook", lambda: cr_chat.textbook)

    class _FakeCalibStreamResp:
        ok = True
        status_code = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def iter_lines(self):
            yield json.dumps({"message": {"role": "assistant", "content": "Calibrated from chat!"}, "done": True}).encode("utf-8")

    monkeypatch.setattr(api_server.requests, "post", lambda *a, **kw: _FakeCalibStreamResp())
    r_cs = client.post(
        "/api/chat/stream",
        json={
            "classroom_mode": True,
            "lesson_id": "les_01_orientation_motion",
            "level": "highschool",
            "teaching_mode": "analogy",
            "messages": [{"role": "user", "content": "I am in high school physics and know algebra and basic geometry."}],
        },
    )
    assert r_cs.status_code == 200
    assert '"calibration"' in r_cs.text
    assert '"ach_calibrated"' in r_cs.text
    assert cr_chat.get_student_profile()["calibrated"] == 1

    # 7. Calibrated student or button prompts (e.g., Ask Checkpoint Question) must NEVER overwrite profile or re-trigger onboarding
    before_prof = cr_chat.get_student_profile()
    r_chk = client.post(
        "/api/chat/stream",
        json={
            "classroom_mode": True,
            "lesson_id": "les_01_orientation_motion",
            "level": "highschool",
            "teaching_mode": "analogy",
            "angle_action": "manual",
            "messages": [
                {
                    "role": "user",
                    "content": 'Walk me through checking my understanding of this High School checkpoint: "If mass is 2 kg and speed doubles..."',
                }
            ],
        },
    )
    assert r_chk.status_code == 200
    assert '"calibration":' not in r_chk.text
    after_prof = cr_chat.get_student_profile()
    assert after_prof["physics_detail"] == before_prof["physics_detail"]
    assert after_prof["math_detail"] == before_prof["math_detail"]

    cr_uncal = _make_classroom(tmp_path / "uncal_manual")
    assert (
        cr_uncal.maybe_calibrate_from_chat(
            'Walk me through checking my understanding of this High School checkpoint: "physics and math..."',
            lesson_id="les_01_orientation_motion",
            angle_action="manual",
        )
        is None
    )
    assert (
        cr_uncal.maybe_calibrate_from_chat(
            'Walk me through checking my understanding of physics and math level.',
            lesson_id="les_01_orientation_motion",
            angle_action="",
        )
        is None
    )
    sys_prompt_cal = cr_chat.build_classroom_system_prompt(
        lesson_id="les_01_orientation_motion",
        mode_id="analogy",
        level_id="highschool",
    )
    assert "STRICT TUTOR IDENTITY: You are LAWRENCE" in sys_prompt_cal
    assert "do NOT ask them again for their Physics or Math level" in sys_prompt_cal
    assert "[LESSON 1 ONBOARDING" not in sys_prompt_cal

    # 8. Classroom conversation persists across reload in lawrence.db (without polluting Shaman Journal) & supports /clear
    hist_after_chk = client.get("/api/classroom/history").json()["messages"]
    assert any(m["role"] == "user" and "checkpoint" in m["content"].lower() for m in hist_after_chk)
    assert any(m["role"] == "assistant" and "Calibrated from chat!" in m["content"] for m in hist_after_chk)
    st_reload = client.get("/api/classroom/state?lesson_id=les_01_orientation_motion").json()
    assert len(st_reload["chat_history"]) == len(hist_after_chk)
    r_clr = client.post("/api/classroom/history/clear", json={})
    assert r_clr.status_code == 200 and r_clr.json()["ok"] is True
    assert client.get("/api/classroom/history").json()["messages"] == []


def test_math_curriculum_master_index_and_scratchpad_processing(tmp_path: Path, monkeypatch) -> None:
    from lawrence_classroom import _math_visual_specs

    # 1. All 4 Math curriculum visuals pass SymPy + isolated Python + quantitative claims
    math_specs = _math_visual_specs()
    assert len(math_specs) == 4
    for lid, spec in math_specs.items():
        rep = fact_check_visual_spec(spec)
        assert rep["valid"] is True, f"{lid} failed: {rep}"
        assert rep["fact_score"] >= 90

    # 2. Master Index / state carries both Science and Math tracks cleanly
    cr = _make_classroom(tmp_path)
    st = cr.get_classroom_state()
    master = st["master_pages"]
    subjects = {m["subject"] for m in master}
    assert {"science", "math"} <= subjects
    assert any(m["id"] == "les_math_03_calculus_rates" for m in master)
    assert len(st["curriculum_path"]) == 8

    # 3. Switching to a Math lesson loads level pages, SymPy-verified visual, AND injects worked scratch paper into system prompt
    st_calc = cr.get_classroom_state(lesson_id="les_math_03_calculus_rates", level_id="college")
    assert st_calc["active_lesson"]["id"] == "les_math_03_calculus_rates"
    assert st_calc["visual_aid"]["report"]["valid"] is True
    assert st_calc["visual_aid"]["fact_score"] >= 90
    assert "Fundamental Theorem" in st_calc["level_page"]["summary"]
    sys_prompt = cr.build_classroom_system_prompt(lesson_id="les_math_03_calculus_rates", level_id="college")
    assert "Worked Scratch-Paper Derivation Visible On Screen" in sys_prompt
    assert "Stylus Scratch Pad Note" in sys_prompt

    # 4. API master index & stylus scratchpad analysis endpoints
    monkeypatch.setattr(api_server, "_get_classroom", lambda: cr)
    monkeypatch.setattr(api_server, "_get_textbook", lambda: cr.textbook)
    client = TestClient(api_server.app)

    r_html = client.get("/classroom")
    assert r_html.status_code == 200
    for marker in ("masterIndexBtn", "masterIndexModal", "padAnalyzeBtn", "padNoteInput", "subjectFilterBar"):
        assert marker in r_html.text

    r_idx = client.get("/api/classroom/master-index")
    assert r_idx.status_code == 200
    assert any(p["subject"] == "math" for p in r_idx.json()["master_pages"])

    # Empty pad rejects cleanly with 400
    r_empty = client.post("/api/classroom/scratchpad/check", json={"lesson_id": "les_math_01_algebra_scaling"})
    assert r_empty.status_code == 400

    # Vision check with mocked VL response persists review into chat history and unlocks ach_stylus_pad
    monkeypatch.setattr(
        cr,
        "_call_vision_scratchpad",
        lambda **kw: ("Read `3x - 5 = 16 -> 3x = 21 -> x = 7`. Step is algebraically exact!", "mock-vl"),
    )
    r_chk = client.post(
        "/api/classroom/scratchpad/check",
        json={
            "lesson_id": "les_math_01_algebra_scaling",
            "level_id": "highschool",
            "mode_id": "scratch_paper",
            "image_b64": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
            "note": "Did I isolate x correctly?",
            "stroke_count": 14,
            "colors_used": ["sky-blue (target unknown)", "coral (cancel)"],
        },
    )
    assert r_chk.status_code == 200
    d_chk = r_chk.json()
    assert d_chk["ok"] is True
    assert d_chk["vision_used"] is True
    assert "x = 7" in d_chk["feedback"]
    assert any(t["id"] == "ach_stylus_worker" for t in d_chk["newly_unlocked"])
    hist = client.get("/api/classroom/history").json()["messages"]
    assert any("x = 7" in m["content"] for m in hist)

    # Graceful honest fallback when vision model is unavailable (no hallucinated OCR)
    monkeypatch.setattr(cr, "_call_vision_scratchpad", lambda **kw: ("", ""))
    r_off = client.post(
        "/api/classroom/scratchpad/check",
        json={
            "lesson_id": "les_math_01_algebra_scaling",
            "stroke_count": 5,
            "colors_used": ["sky-blue (target unknown)"],
        },
    )
    assert r_off.status_code == 200
    assert r_off.json()["vision_used"] is False
    assert "offline" in r_off.json()["feedback"].lower()


def test_more_lessons_generation_and_further_lesson_steps(tmp_path: Path, monkeypatch) -> None:
    from lawrence_classroom import _expansion_visual_specs

    # 1. All 8 Science & Math expansion visual aids pass SymPy SI + Python sandbox + quantitative claims
    exp_specs = _expansion_visual_specs()
    assert len(exp_specs) == 8
    for lid, spec in exp_specs.items():
        rep = fact_check_visual_spec(spec)
        assert rep["valid"] is True, f"{lid} failed expansion fact check: {rep}"
        assert rep["fact_score"] >= 90

    cr = _make_classroom(tmp_path)
    monkeypatch.setattr(api_server, "_get_classroom", lambda: cr)
    monkeypatch.setattr(api_server, "_get_textbook", lambda: cr.textbook)
    client = TestClient(api_server.app)

    # 2. UI exposes More Lessons, Further Steps, and clickable master-card index markers
    r_html = client.get("/classroom")
    assert r_html.status_code == 200
    for marker in ("moreLessonsBtn", "genMoreSciBtn", "genMoreMathBtn", "furtherStepsBtn", "deepenLevelBtn", "master-card", "bindMasterIndexGridDelegation", "varTooltip", "levelVariablesWrap", "annotateMathVariables", "UNIVERSAL_VAR_GLOSSARY", "mathPrimerCard", "mathPrimerGrid", "teachPrimerBtn"):
        assert marker in r_html.text

    # Pre-lesson Math Terms Warm-Up detects lesson/level math terms & injects into system prompt
    st_calc_terms = cr.get_classroom_state(lesson_id="les_math_03_calculus_rates", level_id="college")
    primer_ids = [t["id"] for t in st_calc_terms.get("math_terms_primer") or []]
    assert "derivative_rate" in primer_ids or "integral_area" in primer_ids
    st_grad_terms = cr.get_classroom_state(lesson_id="les_math_04_odes_linalg", level_id="grad")
    grad_primer_ids = [t["id"] for t in st_grad_terms.get("math_terms_primer") or []]
    assert "exponential_decay" in grad_primer_ids or "eigen_linalg" in grad_primer_ids
    calc_prompt = cr.build_classroom_system_prompt(lesson_id="les_math_03_calculus_rates", level_id="college")
    assert "[PRE-LESSON MATH TERMS WARM-UP" in calc_prompt

    # 3. Generate More Math lessons & Science lessons and verify they persist in master_pages
    r_more_math = client.post("/api/classroom/lessons/more", json={"subject": "math", "count": 2})
    assert r_more_math.status_code == 200
    d_mm = r_more_math.json()
    assert d_mm["ok"] is True and d_mm["added_count"] == 2
    assert any(c["id"] == "les_math_05_multivar_grad" for c in d_mm["created_lessons"])
    math_in_master = [m for m in d_mm["master_pages"] if m["subject"] == "math"]
    assert len(math_in_master) >= 6

    r_more_sci = client.post("/api/classroom/lessons/more", json={"subject": "science", "count": 2})
    assert r_more_sci.status_code == 200
    d_ms = r_more_sci.json()
    assert d_ms["ok"] is True and d_ms["added_count"] == 2
    assert any(c["id"] == "les_sci_kepler_orbits" for c in d_ms["created_lessons"])

    # Also test custom topic synthesis
    r_topic = client.post("/api/classroom/lessons/more", json={"subject": "math", "count": 1, "topic": "Asymptotic Perturbation"})
    assert r_topic.status_code == 200 and r_topic.json()["added_count"] == 1
    custom_lid = r_topic.json()["open_lesson_id"]
    r_st_custom = client.get(f"/api/classroom/state?lesson_id={custom_lid}")
    assert r_st_custom.status_code == 200
    assert r_st_custom.json()["visual_aid"]["report"]["valid"] is True

    # 4. Further Lesson Steps appends SymPy-verified continuation steps persistently across rounds & reloads
    base_st = cr.get_classroom_state(lesson_id="les_math_01_algebra_scaling")
    base_len = len(base_st["active_lesson"]["sections"]["worked_example"]["scratch_steps"])

    r_f1 = client.post("/api/classroom/lesson/further", json={"lesson_id": "les_math_01_algebra_scaling", "level_id": "college"})
    assert r_f1.status_code == 200
    d_f1 = r_f1.json()
    assert d_f1["ok"] is True
    assert d_f1["extension_rounds"] == 1
    assert d_f1["total_steps"] == base_len + 2
    assert len(d_f1["added_steps"]) == 2
    assert "x_{val}" in d_f1["added_steps"][0]["latex"]
    assert "2" in d_f1["added_steps"][0]["latex"]
    assert "\\color{#4ade80}{2}" in d_f1["added_steps"][1]["latex"]

    r_f2 = client.post("/api/classroom/lesson/further", json={"lesson_id": "les_math_01_algebra_scaling", "level_id": "college"})
    assert r_f2.status_code == 200
    assert r_f2.json()["extension_rounds"] == 2
    assert r_f2.json()["total_steps"] == base_len + 4

    # Reload confirms extended steps remain persisted & appear in Lawrence's chat prompt
    st_reload = client.get("/api/classroom/state?lesson_id=les_math_01_algebra_scaling&level=college").json()
    assert len(st_reload["active_lesson"]["sections"]["worked_example"]["scratch_steps"]) == base_len + 4
    sys_prompt = cr.build_classroom_system_prompt(lesson_id="les_math_01_algebra_scaling", level_id="college")
    assert f"Step {base_len + 4}:" in sys_prompt


def test_encyclopedic_lesson_dossier_and_abundant_prompt(tmp_path):
    db_file = tmp_path / "lawrence_dossier_test.db"
    tb = LawrenceTextbook(db_path=db_file)
    tb.seed_core_textbook(force=True)
    # Seed a live verified principle so DB Rosetta/principles surfacing is proven end-to-end
    with tb._conn() if hasattr(tb, "_conn") else __import__("sqlite3").connect(db_file) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS principles (id INTEGER PRIMARY KEY AUTOINCREMENT, pillar TEXT, statement TEXT, source_type TEXT, source_id TEXT, confidence REAL, created_at TEXT)"
        )
        conn.execute(
            "INSERT INTO principles(pillar, statement, source_type, source_id, confidence, created_at) VALUES(?, ?, ?, ?, ?, ?)",
            ("frontier_a", "Schwarzschild Hawking temperature scales inversely with horizon radius (T_H ~ 1/r_s).", "verified", "test_p1", 0.99, "2026-12-14T00:00:00Z"),
        )
        conn.commit()

    cr = LawrenceClassroom(db_path=db_file, textbook=tb)
    state = cr.get_classroom_state(lesson_id="les_bh_horizons_undergrad", level_id="college", mode_id="first_principles")
    lp = state["level_page"]
    dossier = lp.get("dossier") or {}

    assert dossier, "Expected level_page to carry rich encyclopedic dossier"
    assert dossier["stats"]["variables"] >= 5
    assert dossier["stats"]["derivation_steps"] >= 4
    assert dossier["stats"]["numerical_regimes"] >= 5
    assert dossier["stats"]["practice_problems"] >= 3

    # Verify SymPy scaling laws & CODATA constants populated without hardcoding output
    eq_names = {e["lhs"]: e for e in dossier["equation_anatomy"]}
    assert eq_names["r_s"]["dim_ok"] is True
    assert eq_names["T_H"]["dim_ok"] is True
    th_laws = {lw["symbol"]: lw["exponent"] for lw in eq_names["T_H"]["scaling_laws"]}
    assert abs(th_laws["M"] - (-1.0)) < 1e-3
    assert abs(th_laws["c"] - 3.0) < 1e-3

    # Live verified principle surfaces inside dossier
    assert any("inverse" in fn["statement"].lower() for fn in dossier["live_universe_findings"])

    # Deterministic check works on auto-generated scaling drill as well as DB textbook problem
    auto_scale = next(p for p in dossier["practice_problems"] if str(p["id"]).endswith("_auto_scale_triple"))
    res_auto = cr.check_practice_problem(
        lesson_id="les_bh_horizons_undergrad",
        problem_id=auto_scale["id"],
        student_answer="3.0",
        student_units="1",
    )
    assert res_auto["ok"] is True and res_auto["is_correct"] is True

    # Prompt uses exhaustive teaching mandate + full dossier, without "Be concise" truncation
    prompt = cr.build_classroom_system_prompt(lesson_id="les_bh_horizons_undergrad", level_id="college", mode_id="first_principles")
    assert "Be concise" not in prompt
    assert "[ENCYCLOPEDIC LESSON DOSSIER" in prompt
    assert "6.67430e-11" in prompt
    assert "M87*" in prompt


def test_classroom_practice_check_api_and_ui_dossier_markers(tmp_path):
    import api_server
    from fastapi.testclient import TestClient

    db_file = tmp_path / "api_dossier.db"
    tb = LawrenceTextbook(db_path=db_file)
    tb.seed_core_textbook(force=True)
    cr = LawrenceClassroom(db_path=db_file, textbook=tb)

    orig_tb, orig_cr = api_server._TEXTBOOK_SINGLETON, api_server._CLASSROOM_SINGLETON
    api_server._TEXTBOOK_SINGLETON = tb
    api_server._CLASSROOM_SINGLETON = cr
    try:
        client = TestClient(api_server.app)
        r_html = client.get("/classroom")
        assert r_html.status_code == 200
        assert "levelDossierBar" in r_html.text
        assert "levelDossierSections" in r_html.text
        assert "renderEncyclopedicDossier" in r_html.text

        # Check auto-scaled practice challenge on math lesson via POST /api/classroom/problem/check
        r_st = client.get("/api/classroom/state?lesson_id=les_math_01_algebra_scaling&level=highschool").json()
        probs = r_st["level_page"]["dossier"]["practice_problems"]
        assert len(probs) >= 3
        auto_p = next(p for p in probs if str(p["id"]).endswith("_auto_scale_triple"))
        # For y = a * x^2, tripling x scales output by 3^2 = 9
        r_chk = client.post(
            "/api/classroom/problem/check",
            json={
                "lesson_id": "les_math_01_algebra_scaling",
                "problem_id": auto_p["id"],
                "student_answer": "9",
                "student_units": "1",
            },
        )
        assert r_chk.status_code == 200
        assert r_chk.json()["is_correct"] is True
    finally:
        api_server._TEXTBOOK_SINGLETON = orig_tb
        api_server._CLASSROOM_SINGLETON = orig_cr


def test_classroom_schedule_filters_to_lawrence_ollama_and_never_interrupts(tmp_path, monkeypatch):
    """Classroom must enforce local Lawrence Ollama and defer queued tasks behind active Lawrence work."""
    cr = _make_classroom(tmp_path, with_brain=False)
    monkeypatch.setenv("LAWRENCE_OLLAMA_MODEL", "sciencebot-mk5-8b")
    monkeypatch.setenv("LAWRENCE_OLLAMA_URL", "http://127.0.0.1:11434")

    enq = cr.enqueue_classroom_task(
        task_type="tutor_chat",
        payload={"prompt": "Explain why escape velocity scales as r^(-1/2)."},
        lesson_id="les_01_orientation_motion",
        level_id="highschool",
        mode_id="analogy",
        requested_model="openrouter:openai/gpt-4o",
    )
    assert enq["ok"] is True
    assert enq["filtered_to_lawrence_ollama"] is True
    assert enq["model_overridden"] is True
    assert enq["ollama_model"] == "sciencebot-mk5-8b"
    job_id = enq["job"]["job_id"]
    assert enq["job"]["status"] == "queued"

    orig_cr = api_server._CLASSROOM_SINGLETON
    api_server._CLASSROOM_SINGLETON = cr
    try:
        # Simulate Lawrence currently mid-heartbeat: scheduler MUST NOT interrupt or grab the lock.
        api_server._LAWRENCE_WORK_LOCK.acquire()
        try:
            deferred = api_server._drain_one_classroom_job_sync()
            assert deferred is None
            st_mid = cr.get_classroom_schedule_status(job_id=job_id)
            assert st_mid["job"]["status"] == "queued"
        finally:
            api_server._LAWRENCE_WORK_LOCK.release()

        # Verify OpenRouter is never called by Classroom JSON LLM when allow_remote_fallback is omitted.
        def _boom_openrouter(*args, **kwargs):
            raise AssertionError("Classroom must not touch remote OpenRouter when filtered to local Ollama")

        monkeypatch.setattr("lawrence_classroom._load_openrouter_key", _boom_openrouter)
        monkeypatch.setattr(
            cr,
            "_call_lawrence_ollama_chat",
            lambda messages, **kwargs: (
                "Escape speed decreases as $1/\\sqrt{r}$ because gravitational potential scales as $-GM/r$.",
                "sciencebot-mk5-8b",
            ),
        )
        done = cr.process_next_scheduled_task(brain=None)
        assert done is not None
        assert done["status"] == "completed"
        assert done["ollama_model"] == "sciencebot-mk5-8b"
        assert "1/\\sqrt{r}" in done["result"]["assistant_text"]

        # Verify API routes + Private Network Access preflight + CORS headers + UI scheduled hooks.
        client = TestClient(api_server.app)
        r_opt = client.options(
            "/api/classroom/schedule",
            headers={
                "Origin": "https://sidequestai.org",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert r_opt.status_code == 200, r_opt.text
        assert r_opt.headers.get("access-control-allow-private-network") == "true"

        r_info = client.get("/api/classroom/ollama")
        assert r_info.status_code == 200
        assert r_info.json()["filtered"] is True
        assert r_info.json()["model"] == "sciencebot-mk5-8b"

        r_sched = client.post(
            "/api/classroom/schedule",
            json={
                "task_type": "tutor_chat",
                "prompt": "Check units on GM/r",
                "lesson_id": "les_01_orientation_motion",
                "model": "groq:llama-3.3-70b-versatile",
            },
            headers={"Access-Control-Request-Private-Network": "true"},
        )
        assert r_sched.status_code == 200
        assert r_sched.headers.get("Access-Control-Allow-Private-Network") == "true"
        assert r_sched.json()["ollama_model"] == "sciencebot-mk5-8b"
        assert r_sched.json()["model_overridden"] is True

        r_ui = client.get("/classroom")
        assert r_ui.status_code == 200
        assert "scheduleModeToggle" in r_ui.text
        assert "ollamaFilterPill" in r_ui.text
        assert "/api/classroom/schedule" in r_ui.text
    finally:
        api_server._CLASSROOM_SINGLETON = orig_cr


def test_easy_to_hard_curriculum_succession_and_per_lesson_math_coverage(tmp_path):
    """Ensure full universal curriculum orders strictly Easy->Hard and covers step-by-step math inside every lesson."""
    from lawrence_classroom import build_lesson_math_guide
    import export_site as es

    tb = LawrenceTextbook(
        db_path=tmp_path / "lawrence_succ.db",
        science_db=tmp_path / "science_succ.db",
        mathwhiz_db=tmp_path / "missing_mw.db",
    )
    tb.seed_universal_curriculum(force=False)
    cr = LawrenceClassroom(db_path=tmp_path / "lawrence_succ.db", science_db=tmp_path / "science_succ.db", textbook=tb)

    st = cr.get_classroom_state(lesson_id="les_02_gravity_escape", level_id="highschool")
    mp = st["master_pages"]
    stages = [int(m["stage_num"]) for m in mp]
    assert stages == sorted(stages), "Master pages must flow monotonically Stage 1 -> Stage 5"

    sci = [m for m in mp if m["subject"] == "science"]
    sci_ids = [m["id"] for m in sci]
    assert sci_ids[0] == "les_01_orientation_motion"
    # Intro Physics 1..10 must precede Black Holes & Open Frontier PhD lessons
    assert sci_ids.index("les_phys_01_motion") < sci_ids.index("les_phys_10_modern")
    assert sci_ids.index("les_phys_10_modern") < sci_ids.index("les_bh_horizons_undergrad")
    assert sci_ids.index("les_bh_horizons_undergrad") < sci_ids.index("les_app_yang_mills_gap")

    mth = [m for m in mp if m["subject"] == "math"]
    mth_ids = [m["id"] for m in mth]
    assert mth_ids[0] == "les_math_01_algebra_scaling"
    # Basic Math & Radicals must precede Calculus -> Linear Algebra -> Riemann PhD Frontier
    assert mth_ids.index("les_math01_algebra_exponentials") < mth_ids.index("les_math_03_calculus_rates")
    assert mth_ids.index("les_mw_nested_radicals") < mth_ids.index("les_math_03_calculus_rates")
    assert mth_ids.index("les_math_03_calculus_rates") < mth_ids.index("les_math_04_odes_linalg")
    assert mth_ids.index("les_math_04_odes_linalg") < mth_ids.index("les_app_riemann_primes")

    # Verify SymPy-backed Math Walkthrough on Science equation v_esc = sqrt(2*G*M/r)
    mg = st["math_guide"]
    assert mg["skills_required"]
    assert mg["equation_guides"]
    eg0 = mg["equation_guides"][0]
    assert eg0["operations_order"]
    assert eg0["watch_out"]
    targets = {rr["target"] for rr in eg0["rearrangements"]}
    assert "M" in targets or "r" in targets

    prompt = cr.build_classroom_system_prompt(lesson_id="les_02_gravity_escape", level_id="highschool")
    assert "[MATH FOR THIS SUBJECT" in prompt

    # Verify static UI & local UI include Easy->Hard stage controls and Math Walkthrough
    orig_cr = api_server._CLASSROOM_SINGLETON
    api_server._CLASSROOM_SINGLETON = cr
    try:
        client = TestClient(api_server.app)
        r_html = client.get("/classroom")
        assert r_html.status_code == 200
        for mk in (
            "lessonMathGuideCard",
            "stageFilterBar",
            "prevTrackStepBtn",
            "nextTrackStepBtn",
            "renderMathGuideSection",
            "chatVarBar",
            "insertVariableIntoChat",
            "chat-input-shell",
            "toggleScheduleDrawerBtn",
            "renderChatVariableButtons",
        ):
            assert mk in r_html.text
    finally:
        api_server._CLASSROOM_SINGLETON = orig_cr

    out_dir = tmp_path / "site_out"
    cr_sum = es._export_classroom_static(output_dir=out_dir, generated_at="2026-12-19T00:00:00Z", textbook=tb, classroom=cr, max_uncached_visuals=2)
    assert cr_sum["classroom_lessons"] >= len(mp)
    cr_html = (out_dir / "classroom.html").read_text(encoding="utf-8")
    for mk in (
        "lessonMathGuideCard",
        "stageTabsRow",
        "prevTrackLessonBtn",
        "nextTrackLessonBtn",
        "scheduleMathWalkBtn",
        "chatVarBar",
        "insertSiteVarIntoChat",
        "chat-input-shell",
        "toggleSiteQueueBtn",
    ):
        assert mk in cr_html
    cr_data = json.loads((out_dir / "classroom_data.json").read_text(encoding="utf-8"))
    assert len(cr_data["stages"]) == 5
    assert cr_data["lessons"]["les_02_gravity_escape"]["math_guide"]["equation_guides"]


