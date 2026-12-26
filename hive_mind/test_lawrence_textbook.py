"""Verification tests for Lawrence's Living Universe Textbook, Gate-1/Gate-2 Critic, and API routes."""
from pathlib import Path
import json
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))

import api_server
from lawrence_brain import LawrenceBrain, _open_lawrence_db
from lawrence_textbook import LawrenceTextbook, execute_solution_python, validate_katex_scratch_steps


def _make_tb(tmp_path: Path, *, with_brain: bool = False) -> LawrenceTextbook:
    if with_brain:
        LawrenceBrain(
            db_path=tmp_path / "lawrence.db",
            weights_path=tmp_path / "weights.pt",
            science_db=tmp_path / "science.db",
            codebot_db=tmp_path / "codebot.db",
            publish_index=tmp_path / "publish_index.json",
        )
    return LawrenceTextbook(
        db_path=tmp_path / "lawrence.db",
        science_db=tmp_path / "science.db",
    )


def test_seed_core_textbook_passes_gate1_and_gate2(tmp_path):
    tb = _make_tb(tmp_path)
    res = tb.seed_core_textbook()
    assert res["ok"] is True
    assert res["published"] == 5

    cat = tb.get_catalog()
    assert cat["total_lessons"] == 5
    assert cat["total_problems"] >= 7
    assert cat["problems_solved"] == 0
    assert cat["mastery_pct"] == 0.0

    les = tb.get_lesson("les_bh_horizons_undergrad", include_solutions=False)
    assert les is not None
    assert les["critic_score"] >= 90
    we_steps = les["sections"]["worked_example"]["scratch_steps"]
    assert len(we_steps) >= 3
    assert any(r"\cancel" in s["latex"] or r"\bcancel" in s["latex"] for s in we_steps)
    assert "solution_python" not in les["problems"][0]

    les_full = tb.get_lesson("les_bh_horizons_undergrad", include_solutions=True)
    assert "solution_python" in les_full["problems"][0]
    assert les_full["problems"][0]["answer_value"] is not None


def test_gate1_rejects_broken_units_unsafe_python_and_conjectures(tmp_path):
    tb = _make_tb(tmp_path, with_brain=True)
    tb.seed_core_textbook()

    with _open_lawrence_db(tb.db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO equations(id, name, domain, pillar, lhs_expr, rhs_expr, vars_json, regime, status, created_at, updated_at)
            VALUES('eq_unproven_gap', 'Speculative Bridge', 'quantum_gravity', 'frontier_a', 'alpha', 'beta', '{}', 'speculative', 'CONJECTURE', '2026-01-01', '2026-01-01')
            """
        )

    valid_py = "m = 2.0\na = 3.0\nprint(f'ANSWER={m*a:.6e} UNIT=N')\n"
    bad_draft = {
        "title": "Hallucinated Force",
        "source_refs": ["eq_unproven_gap"],
        "equations": [{"lhs": "E", "rhs": "m * v", "vars": {"E": "J", "m": "kg", "v": "m/s"}}],
        "worked_example": {
            "prompt": "Compute broken energy.",
            "solution_python": "import os\nprint('ANSWER=1.0 UNIT=J')\n",
            "scratch_steps": [{"step": 1, "note": "Broken brace", "latex": r"\cancel{\text{kg}"}],
        },
        "problems": [
            {
                "problem_type": "numeric",
                "prompt": "Missing stdout answer.",
                "solution_python": "x = 2 + 2\n",
                "scratch_steps": [{"step": 1, "note": "step", "latex": r"x = 4"}],
            }
        ],
    }

    with _open_lawrence_db(tb.db_path) as conn:
        g1 = tb.validate_lesson_gate1(conn, bad_draft, allow_conjectures=False)

    assert g1["valid"] is False
    joined = "\n".join(g1["errors"])
    assert "CONJECTURE" in joined
    assert "Equation #1" in joined
    assert "unsafe token" in joined.lower()
    assert "unclosed" in joined.lower()
    assert "Problem #1 Python failed" in joined

    # Check direct helper guards too
    assert execute_solution_python("print('no answer marker')")["ok"] is False
    assert validate_katex_scratch_steps([]) != []

    # Reject placeholder tokens, tautologies, bare constants, and zero-plug identities
    from lawrence_textbook import _is_placeholder_equation
    assert _is_placeholder_equation("SEC2_OUT", "-0") is True
    assert _is_placeholder_equation("dot_product", "dot_product") is True
    assert _is_placeholder_equation("N_low", "0.25") is True
    assert _is_placeholder_equation("R", "10**-35") is True
    assert _is_placeholder_equation("v", "c_h * sqrt(8.68174 * 0.0 + 1)") is True
    assert _is_placeholder_equation("r_dot_t", "0") is False


def test_gate2_critic_retry_loop_repairs_thin_draft(tmp_path):
    tb = _make_tb(tmp_path)
    tb.seed_core_textbook()
    seen_feedbacks = []

    def _mock_generator(attempt: int, feedback: str):
        seen_feedbacks.append((attempt, feedback))
        if attempt == 1:
            # Valid physics + Python + KaTeX, but too shallow pedadgogy -> Critic should fail (<80)
            return {
                "title": "Newton's Second Law",
                "level": "intro",
                "source_refs": [],
                "equations": [{"lhs": "F", "rhs": "m * a", "vars": {"F": "N", "m": "kg", "a": "m/s^2"}}],
                "intuition": "Force pushes mass.",
                "variables": [{"symbol": "F", "units": "N", "meaning": "Force"}],
                "regime_limits": "Slow speed.",
                "derivation_steps": ["F equals ma."],
                "universe_anchor": "Rocket launch.",
                "worked_example": {
                    "prompt": "Find force for 2 kg at 3 m/s^2.",
                    "solution_python": "F = 2.0 * 3.0\nprint(f'ANSWER={F:.6e} UNIT=N')\n",
                    "scratch_steps": [{"step": 1, "note": "Compute", "latex": r"F = 2 \cdot 3 = 6\ \text{N}"}],
                },
                "problems": [
                    {
                        "problem_type": "numeric",
                        "prompt": "Find F for m=4 kg, a=5 m/s^2.",
                        "solution_python": "F = 4.0 * 5.0\nprint(f'ANSWER={F:.6e} UNIT=N')\n",
                        "scratch_steps": [{"step": 1, "note": "Compute", "latex": r"F = 20\ \text{N}"}],
                    }
                ],
            }
        # Attempt 2 repairs every Critic deficit named in feedback
        return {
            "title": "Newton's Second Law",
            "level": "undergrad",
            "source_refs": [],
            "equations": [{"lhs": "F", "rhs": "m * a", "vars": {"F": "N", "m": "kg", "a": "m/s^2"}}],
            "intuition": "Net force quantifies the rate of change of momentum of a body, meaning heavier masses resist acceleration proportionally while unbalanced forces accelerate motion along the force direction.",
            "variables": [
                {"symbol": "F", "units": "N", "meaning": "Net applied force"},
                {"symbol": "m", "units": "kg", "meaning": "Inertial mass"},
                {"symbol": "a", "units": "m/s^2", "meaning": "Acceleration vector magnitude"},
            ],
            "regime_limits": "Holds cleanly for constant-mass rigid bodies in the non-relativistic regime v << c and macroscopic scales well above hbar; fails near relativistic speeds where dp/dt includes Lorentz gamma.",
            "derivation_steps": [
                "Start from momentum p = m*v in an inertial frame.",
                "Differentiate with respect to time d(m*v)/dt = m*dv/dt + v*dm/dt.",
                "Check classical constant-mass limit dm/dt = 0 -> F = m*a.",
            ],
            "universe_anchor": "Verified by orbital spacecraft thrust maneuvers (measured delta-v accelerometers match 1 N = 1 kg*m/s^2 to parts per million).",
            "worked_example": {
                "prompt": "Find force for a 2 kg payload accelerating at 3 m/s^2.",
                "solution_python": "F = 2.0 * 3.0\nprint(f'ANSWER={F:.6e} UNIT=N')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Isolate F", "latex": r"\color{#38bdf8}{F} = m \, a"},
                    {"step": 2, "note": "Substitute SI quantities and note unit equivalence", "latex": r"\color{#38bdf8}{F} = (2\,\text{kg})(3\,\text{m}/\text{s}^2) = 6\,\frac{\text{kg}\cdot\text{m}}{\text{s}^2}"},
                    {"step": 3, "note": "Boxed Newton answer", "latex": r"\boxed{\color{#4ade80}{F = 6\ \text{N}}}"},
                ],
            },
            "problems": [
                {
                    "problem_type": "numeric",
                    "prompt": "Find F (in N) for m=4 kg, a=5 m/s^2.",
                    "hint": "Multiply mass by acceleration in SI units.",
                    "common_pitfall": "Confusing weight with mass.",
                    "explanation": "Direct SI product yields 20 N.",
                    "solution_python": "F = 4.0 * 5.0\nprint(f'ANSWER={F:.6e} UNIT=N')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Multiply m*a", "latex": r"\color{#38bdf8}{F} = 4 \cdot 5 = 20\ \text{N}"},
                        {"step": 2, "note": "Boxed value", "latex": r"\boxed{\color{#4ade80}{F = 20\ \text{N}}}"},
                    ],
                }
            ],
        }

    res = tb.compile_verified_lesson(
        topic="Newton's Second Law",
        level="undergrad",
        part_num=1,
        max_retries=3,
        use_llm_critic=False,
        _draft_generator=_mock_generator,
    )
    assert res["ok"] is True
    assert res["published"] is True
    assert res["attempts"] == 2
    assert res["critic_score"] >= 80
    assert seen_feedbacks[1][0] == 2
    assert "intuition" in seen_feedbacks[1][1].lower() or "variables" in seen_feedbacks[1][1].lower()


def test_deterministic_grading_and_discovery_sync(tmp_path):
    tb = _make_tb(tmp_path, with_brain=True)
    tb.seed_core_textbook()

    wrong_val = tb.grade_practice_answer(problem_id="prob_bh_hawking_10msun", student_answer="1.0", student_units="K")
    assert wrong_val["ok"] is True
    assert wrong_val["correct"] is False

    wrong_unit = tb.grade_practice_answer(problem_id="prob_bh_hawking_10msun", student_answer="6.1676e-9", student_units="m")
    assert wrong_unit["ok"] is True
    assert wrong_unit["correct"] is False
    assert "unit" in wrong_unit["feedback"].lower()

    right = tb.grade_practice_answer(problem_id="prob_bh_hawking_10msun", student_answer="6.1676e-9", student_units="K")
    assert right["ok"] is True
    assert right["correct"] is True
    assert len(right["scratch_steps"]) >= 3

    cat = tb.get_catalog()
    assert cat["problems_solved"] == 1
    assert cat["mastery_pct"] > 0.0

    # Sync newly promoted DATA_TESTED equation into Part V
    with _open_lawrence_db(tb.db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO equations(id, name, domain, pillar, lhs_expr, rhs_expr, vars_json, regime, status, created_at, updated_at)
            VALUES('eq_test_kepler', 'Kepler Period Scaling', 'gravity', 'frontier_a', 'P', '2*pi*sqrt(a**3/(G*M))', '{"P":"s","a":"m","G":"m^3/(kg*s^2)","M":"kg"}', 'orbital', 'DATA_TESTED', '2026-02-01', '2026-02-01')
            """
        )

    def _disc_gen(attempt: int, feedback: str):
        return {
            "title": "Kepler Third Law (Orbital Timing)",
            "level": "undergrad",
            "source_refs": ["eq_test_kepler"],
            "equations": [{"lhs": "T**2", "rhs": "4*pi**2*a**3/(G*M)", "vars": {"T": "s", "a": "m", "G": "m^3/(kg*s^2)", "M": "kg"}}],
            "intuition": "Orbital period squared scales with the cube of the semi-major axis because stronger central gravity pulls tighter orbits faster.",
            "variables": [
                {"symbol": "T", "units": "s", "meaning": "Orbital period"},
                {"symbol": "a", "units": "m", "meaning": "Semi-major axis"},
                {"symbol": "M", "units": "kg", "meaning": "Central mass"},
            ],
            "regime_limits": "Holds in two-body Newtonian point-mass limit v << c where companion mass m << M; diverges near compact-object inspirals due to GW emission.",
            "derivation_steps": [
                "Equate centripetal acceleration v^2/a = G*M/a^2.",
                "Substitute circular orbital speed v = 2*pi*a/T.",
                "Solve for T^2 = 4*pi^2*a^3/(G*M) and check weak-field M -> large => short period limit.",
            ],
            "universe_anchor": "Measured across exoplanet transits and pulsar binaries (Earth at a=1.496e11 m gives T=3.156e7 s).",
            "worked_example": {
                "prompt": "Compute Earth's orbital period in seconds around 1 M_sun.",
                "solution_python": (
                    "import math\nG = 6.67430e-11\nM = 1.98847e30\na = 1.495978707e11\n"
                    "T = math.sqrt(4*(math.pi**2)*(a**3)/(G*M))\nprint(f'ANSWER={T:.6e} UNIT=s')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Isolate period T", "latex": r"\color{#38bdf8}{T} = \sqrt{\frac{4\pi^2 a^3}{G M}}"},
                    {"step": 2, "note": "Cancel m^3 and kg", "latex": r"\frac{\color{#fb7185}{\cancel{\text{m}^3}}}{\frac{\color{#fb7185}{\cancel{\text{m}^3}}}{\color{#c084fc}{\bcancel{\text{kg}}}\cdot\text{s}^2}\cdot\color{#c084fc}{\bcancel{\text{kg}}}} = \text{s}^2"},
                    {"step": 3, "note": "Boxed orbital year", "latex": r"\boxed{\color{#4ade80}{T \approx 3.1558 \times 10^7\ \text{s}}}"},
                ],
            },
            "problems": [
                {
                    "problem_type": "numeric",
                    "prompt": "Find orbital period T (in s) at a = 2.0e11 m around 1 M_sun.",
                    "hint": "Substitute a into sqrt(4*pi^2*a^3/(G*M)).",
                    "common_pitfall": "Forgetting to take the square root of T^2.",
                    "explanation": "Larger semi-major axis lengthens the orbital year.",
                    "solution_python": (
                        "import math\nG = 6.67430e-11\nM = 1.98847e30\na = 2.0e11\n"
                        "T = math.sqrt(4*(math.pi**2)*(a**3)/(G*M))\nprint(f'ANSWER={T:.6e} UNIT=s')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Plug a=2.0e11 m", "latex": r"\color{#38bdf8}{T} = \sqrt{\frac{4\pi^2(2\times 10^{11})^3}{G M_\odot}}"},
                        {"step": 2, "note": "Boxed answer", "latex": r"\boxed{\color{#4ade80}{T \approx 4.8811 \times 10^7\ \text{s}}}"},
                    ],
                }
            ],
        }

    sync_res = tb.sync_verified_discoveries_to_textbook(max_new=1, _draft_generator=_disc_gen)
    assert sync_res["ok"] is True
    assert sync_res["published"] == 1
    cat2 = tb.get_catalog()
    part5 = [c for c in cat2["chapters"] if c["part_num"] == 5]
    assert len(part5) == 1


def test_api_textbook_routes_and_journal_isolation(tmp_path, monkeypatch):
    tb = _make_tb(tmp_path)
    tb.seed_core_textbook()
    monkeypatch.setattr(api_server, "_get_textbook", lambda: tb)

    client = TestClient(api_server.app)

    r_html = client.get("/textbook")
    assert r_html.status_code == 200
    assert "Lawrence's Living Universe Textbook" in r_html.text
    assert "katex@0.16.11" in r_html.text

    r_cat = client.get("/api/textbook/catalog")
    assert r_cat.status_code == 200
    assert r_cat.json()["total_lessons"] == 5

    r_les = client.get("/api/textbook/lesson/les_bh_horizons_undergrad")
    assert r_les.status_code == 200
    assert r_les.json()["critic_score"] >= 90
    assert "solution_python" not in r_les.json()["problems"][0]

    r_full = client.get("/api/textbook/lesson/les_bh_horizons_undergrad?include_solutions=1")
    assert r_full.status_code == 200
    assert "solution_python" in r_full.json()["problems"][0]

    r_chk = client.post(
        "/api/textbook/problem/check",
        json={"problem_id": "prob_bh_hawking_10msun", "student_answer": "6.1676e-9", "student_units": "K"},
    )
    assert r_chk.status_code == 200
    assert r_chk.json()["correct"] is True

    # Ensure lawrence_mode=True tutor chat does not log into ShamanJournal
    journal_calls = []
    monkeypatch.setattr(api_server.shaman_journal, "add_entry", lambda **kw: journal_calls.append(kw))

    class _FakeResp:
        ok = True
        status_code = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def iter_lines(self):
            yield json.dumps({"message": {"content": "Check kg cancellation."}, "done": True}).encode("utf-8")

    monkeypatch.setattr(api_server.requests, "post", lambda *a, **kw: _FakeResp())
    r_chat = client.post(
        "/api/chat/stream",
        json={
            "lawrence_mode": True,
            "journal_mode": True,
            "lesson_id": "les_bh_horizons_undergrad",
            "messages": [{"role": "user", "content": "Explain r_s unit cancellations"}],
        },
    )
    assert r_chat.status_code == 200
    assert "kg cancellation" in r_chat.text
    assert journal_calls == []


def test_seed_universal_curriculum_and_autonomous_authoring(tmp_path, monkeypatch):
    tb = _make_tb(tmp_path)
    res = tb.seed_universal_curriculum(force=True)
    assert res["ok"] is True, f"Universal seed failures: {res.get('errors')}"
    assert res["core_published"] == 5
    assert res["universal_published"] >= 12
    assert res["errors"] == []

    cat = tb.get_catalog()
    assert cat["total_lessons"] >= 17
    parts_present = {int(c["part_num"]) for c in cat["chapters"]}
    # Verify diverse coverage across Mechanics (7), EM (8), Quantum (9), Astro (10), Bio/Chem (11), Math (12)
    assert {1, 3, 4, 7, 8, 9, 10, 11, 12}.issubset(parts_present)

    # Check EM Coulomb problem grades cleanly via Gate-1 Python execution
    chk = tb.grade_practice_answer(problem_id="prob_univ_coulomb_bohr", student_answer="8.2387e-8", student_units="N")
    assert chk["ok"] is True and chk["correct"] is True

    # Verify autonomous backlog authoring compiles the next unwritten chapter cleanly without duplicates
    def _mock_univ_gen(attempt, feedback):
        return {
            "title": "Universal Virial Cluster Theorem",
            "level": "undergrad",
            "source_refs": [],
            "equations": [
                {"lhs": "v_vir", "rhs": "sqrt(G * M_clus / R_clus)", "vars": {"v_vir": "m/s", "G": "m^3/(kg*s^2)", "M_clus": "kg", "R_clus": "m"}},
            ],
            "intuition": "For a self-gravitating collisionless galaxy cluster in equilibrium, twice kinetic energy balances potential energy so rms speed squared traces total gravitating mass G*M/R.",
            "variables": [
                {"symbol": "v_vir", "units": "m/s", "meaning": "Characteristic virial velocity"},
                {"symbol": "M_clus", "units": "kg", "meaning": "Total dynamical cluster mass"},
                {"symbol": "R_clus", "units": "m", "meaning": "Cluster virial radius"},
            ],
            "regime_limits": "Assumes steady collisionless virialized equilibrium without ongoing major mergers.",
            "derivation_steps": [
                "Apply scalar virial identity 2*K + U = 0 with K = (1/2)*M*v^2 and U ~ -G*M^2/R.",
                "Cancel factor M cleanly and solve v_vir = sqrt(G*M_clus/R_clus).",
            ],
            "universe_anchor": "Fritz Zwicky used this exact relation on the Coma Cluster in 1933 to find the first evidence for dark matter.",
            "worked_example": {
                "prompt": "Compute v_vir for M = 1e45 kg and R = 3e22 m.",
                "solution_python": "import math\nv = math.sqrt(6.67430e-11 * 1.0e45 / 3.0e22)\nprint(f'ANSWER={v:.6e} UNIT=m/s')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Substitute M and R", "latex": r"\color{#38bdf8}{v_{\text{vir}}} = \sqrt{\frac{G M}{R}}"},
                    {"step": 2, "note": "Compute boxed km/s scale", "latex": r"\boxed{\color{#4ade80}{v_{\text{vir}} \approx 1.4915 \times 10^6\ \text{m/s}}}"},
                ],
            },
            "problems": [
                {
                    "id": "prob_mock_virial_scale",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Compute v_vir for M = 4.0e45 kg and R = 3.0e22 m.",
                    "hint": "Notice mass quadrupled so v_vir doubles.",
                    "common_pitfall": "Multiplying by 4 instead of sqrt(4) = 2.",
                    "explanation": "Quadrupling gravitating mass doubles velocity dispersion cleanly.",
                    "solution_python": "import math\nv = math.sqrt(6.67430e-11 * 4.0e45 / 3.0e22)\nprint(f'ANSWER={v:.6e} UNIT=m/s')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Scale by sqrt(4)", "latex": r"\color{#38bdf8}{v_2} = 2 v_1"},
                        {"step": 2, "note": "Boxed answer", "latex": r"\boxed{\color{#4ade80}{v_{\text{vir}} \approx 2.9831 \times 10^6\ \text{m/s}}}"},
                    ],
                }
            ],
        }

    auth = tb.author_next_universal_chapter(max_new=1, _draft_generator=_mock_univ_gen)
    assert auth["ok"] is True and auth["published"] == 1
    first_topic = auth["results"][0]["topic"]

    # Second call advances to the next topic cleanly instead of repeating first_topic
    monkeypatch.setattr(tb, "_propose_lesson_draft_llm", lambda *a, **kw: None)
    auth2 = tb.author_next_universal_chapter(max_new=1)
    assert auth2["attempted"] == 1
    assert auth2["results"][0]["topic"] != first_topic

    # Expand API endpoint works cleanly
    monkeypatch.setattr(api_server, "_get_textbook", lambda: tb)
    client = TestClient(api_server.app)
    r_exp = client.post("/api/textbook/expand", json={"force": False, "author_new": 0})
    assert r_exp.status_code == 200
    assert r_exp.json()["catalog"]["total_lessons"] >= 32
    r_html = client.get("/textbook")
    assert "expandUniversalBtn" in r_html.text
    assert "syncMathbotBtn" in r_html.text


def test_basic_physics_start_to_finish_and_mathbot_live_sync(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3

    mw_db = tmp_path / "math_whiz.db"
    with closing(sqlite3.connect(mw_db)) as mconn, mconn:
        mconn.executescript(
            """
            CREATE TABLE stage8_queue(
                id INTEGER PRIMARY KEY,
                signature TEXT,
                title TEXT,
                track TEXT,
                domain TEXT,
                difficulty INTEGER,
                statement TEXT,
                lean_target TEXT,
                is_external_open INTEGER,
                status TEXT,
                attempts INTEGER,
                proof_code TEXT,
                winning_tactic TEXT,
                error_summary TEXT,
                source TEXT,
                updated_at TEXT
            );
            INSERT INTO stage8_queue(id, title, track, domain, difficulty, statement, lean_target, status, winning_tactic, source)
            VALUES
              (1, 'Quadratic Modular Obstruction (+1 mod 4)', 'number_theory', 'bsd', 3, '((n + 3)^2 + 1) % 4 != 0', 'theorem zmod_obs : ...', 'PROVED', 'mod_4_multivar_zmod_ne', 'generator'),
              (2, '[Bridge #10] Coercive Form 4x^2 + 3y^2 >= -5xy', 'putnam_algebra', 'hilbert', 4, '(-5*x*y) <= 4*x^2 + 3*y^2', 'theorem c1 : ...', 'PROVED', 'cholesky_sos_nlinarith', 'llm'),
              (3, '[Bridge #11] Coercive Form 6x^2 + 5y^2 >= -7xy', 'putnam_algebra', 'hilbert', 4, '(-7*x*y) <= 6*x^2 + 5*y^2', 'theorem c2 : ...', 'PROVED', 'cholesky_sos_nlinarith', 'llm');
            """
        )

    tb = LawrenceTextbook(db_path=tmp_path / "lawrence.db", science_db=tmp_path / "science.db", mathwhiz_db=mw_db)
    seed_res = tb.seed_universal_curriculum(force=True)
    assert seed_res["ok"] is True and seed_res["errors"] == []

    cat = tb.get_catalog()
    part_nums = [int(c["part_num"]) for c in cat["chapters"]]
    assert 0 in part_nums and 13 in part_nums
    # Part 0 Basic Physics appears first before Part I, with all 10 progressive lessons
    assert part_nums[0] == 0
    basic_phys = [c for c in cat["chapters"] if int(c["part_num"]) == 0]
    assert len(basic_phys) == 10
    assert [int(c["order_idx"]) for c in basic_phys] == list(range(1, 11))

    # Grade Basic Physics Ohm's Law & Power practice item cleanly
    chk = tb.grade_practice_answer(problem_id="prob_phys09_resistor_power", student_answer="90", student_units="W")
    assert chk["ok"] is True and chk["correct"] is True

    # Part XII curated MathBot foundation chapters exist and score >= 95
    mw_chaps = [c for c in cat["chapters"] if int(c["part_num"]) == 13]
    assert len(mw_chaps) == 5

    # Mock OpenRouter draft compiler for live sync_mathbot_discoveries_to_textbook + route
    def _mock_mw_draft(attempt, feedback):
        return {
            "title": "MathBot Proof · Coercive Quadratic Form Margin",
            "level": "undergrad",
            "source_refs": [],
            "equations": [
                {"lhs": "q_margin", "rhs": "6*x_1**2 + 7*x_1*y_1 + 5*y_1**2", "vars": {"q_margin": "1", "x_1": "1", "y_1": "1"}},
            ],
            "intuition": "A homogeneous quadratic form stays non-negative everywhere when completing the square produces positive Cholesky diagonal pivots leaving zero negative cross terms.",
            "variables": [
                {"symbol": "q_margin", "units": "1", "meaning": "Coercive quadratic excess value"},
                {"symbol": "x_1", "units": "1", "meaning": "First dimensionless scalar"},
                {"symbol": "y_1", "units": "1", "meaning": "Second dimensionless scalar"},
            ],
            "regime_limits": "Certified across all real scalars (x, y) in R^2 via Lean 4 cholesky_sos_nlinarith.",
            "derivation_steps": [
                "Rewrite 6*x^2 + 7*x*y + 5*y^2 by extracting leading coefficient 6.",
                "Complete square 6*(x + 7/12 y)^2 + (71/24)*y^2 >= 0 cleanly.",
            ],
            "universe_anchor": "Certified directly inside MathBot stage8_queue #3 proving bilinear Hilbert coercivity.",
            "worked_example": {
                "prompt": "Compute q_margin at (x_1, y_1) = (1, -1).",
                "solution_python": "ans = 6.0 - 7.0 + 5.0\nprint(f'ANSWER={ans:.6f} UNIT=1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Substitute x=1, y=-1", "latex": r"\color{#38bdf8}{q} = 6 - \color{#fb7185}{\cancel{7}} + 5 = 4"},
                    {"step": 2, "note": "Box positive margin", "latex": r"\boxed{\color{#4ade80}{q = 4.0}}"},
                ],
            },
            "problems": [
                {
                    "id": "prob_mw_mock_coercive_1",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Evaluate q_margin at (2, 1).",
                    "hint": "Evaluate 6*4 + 7*2 + 5.",
                    "common_pitfall": "Forgetting to square x_1 = 2.",
                    "explanation": "24 + 14 + 5 = 43.",
                    "solution_python": "ans = 6*4 + 7*2 + 5\nprint(f'ANSWER={ans:.6f} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute quadratic sum", "latex": r"\color{#38bdf8}{q} = 24 + 14 + 5"},
                        {"step": 2, "note": "Final boxed result", "latex": r"\boxed{\color{#4ade80}{q = 43.0}}"},
                    ],
                },
                {
                    "id": "prob_mw_mock_coercive_2",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Evaluate q_margin at (0, 2).",
                    "hint": "Only 5 * y_1^2 survives.",
                    "common_pitfall": "Counting x_1 = 0 cross term.",
                    "explanation": "5 * 4 = 20.",
                    "solution_python": "ans = 5 * (2**2)\nprint(f'ANSWER={ans:.6f} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Drop zero x_1 terms", "latex": r"\color{#38bdf8}{q} = 5\,(2)^2"},
                        {"step": 2, "note": "Final boxed result", "latex": r"\boxed{\color{#4ade80}{q = 20.0}}"},
                    ],
                },
            ],
        }

    # Verify parametric Coercive Form #3 compiles while #2 duplicate family is deduplicated afterwards
    sync1 = tb.sync_mathbot_discoveries_to_textbook(max_new=1, _draft_generator=_mock_mw_draft)
    assert sync1["ok"] is True and sync1["published"] == 1
    first_src = sync1["results"][0]["source_key"]

    sync2 = tb.sync_mathbot_discoveries_to_textbook(max_new=1, _draft_generator=lambda a, f: None)
    assert sync2["attempted"] == 1
    assert sync2["results"][0]["source_key"] != first_src
    assert "Coercive Form" not in sync2["results"][0]["title"]  # deduped family #2!

    # API route check (mock LLM to keep unit suite deterministic offline)
    monkeypatch.setattr(api_server, "_get_textbook", lambda: tb)
    monkeypatch.setattr(api_server, "_fetch_mathwhiz_live_stats", lambda: {"online": False})
    monkeypatch.setattr(tb, "_propose_lesson_draft_llm", lambda topic, *a, **kw: {**_mock_mw_draft(1, ""), "title": f"{topic} Verified"})
    client = TestClient(api_server.app)
    r_sync = client.post("/api/textbook/sync-mathbot", json={"max_new": 1})
    assert r_sync.status_code == 200
    assert r_sync.json()["mathbot"]["published"] == 1
    assert r_sync.json()["catalog"]["total_lessons"] >= 34


def test_basic_math_backlog_appendix_and_sync_hygiene(tmp_path):
    from contextlib import closing
    import sqlite3

    tb = _make_tb(tmp_path, with_brain=True)
    seed_res = tb.seed_universal_curriculum(force=True)
    assert seed_res["ok"] is True, f"Errors: {seed_res.get('errors')}"
    assert seed_res["errors"] == []

    adv_res = tb.publish_advanced_mathbot_foundations(force=True)
    assert adv_res["ok"] is True and adv_res["published"] == 2

    cat = tb.get_catalog()
    part_nums = [int(c["part_num"]) for c in cat["chapters"]]
    # Ordering: Part 0 (Basic Physics) -> Part 0B (14, Basic Math) -> Part I (1) -> ... -> Appendix (6)
    idx_p0_last = max(i for i, p in enumerate(part_nums) if p == 0)
    idx_math_first = min(i for i, p in enumerate(part_nums) if p == 14)
    idx_part1_first = min(i for i, p in enumerate(part_nums) if p == 1)
    idx_app_first = min(i for i, p in enumerate(part_nums) if p == 6)
    assert idx_p0_last < idx_math_first < idx_part1_first
    assert idx_app_first == len(part_nums) - len([p for p in part_nums if p == 6])

    math_chaps = [c for c in cat["chapters"] if int(c["part_num"]) == 14]
    assert len(math_chaps) == 8
    app_chaps = [c for c in cat["chapters"] if int(c["part_num"]) == 6]
    assert len(app_chaps) == 4

    # Symbolic SymPy equivalence grading (passes in expanded & equivalent forms, rejects wrong expression)
    sym_ok = tb.grade_practice_answer(problem_id="prob_math03_sym_chain", student_answer="2*cos(x**2)*x")
    assert sym_ok["ok"] is True and sym_ok["correct"] is True
    sym_eq_rhs = tb.grade_practice_answer(problem_id="prob_math03_sym_chain", student_answer="dy/dx = 2*x*cos(x^2)")
    assert sym_eq_rhs["correct"] is True
    sym_bad = tb.grade_practice_answer(problem_id="prob_math03_sym_chain", student_answer="cos(x**2)")
    assert sym_bad["correct"] is False

    # Conceptual grading & numeric backlog problem verification
    gibbs_ok = tb.grade_practice_answer(problem_id="prob_univ_gibbs_teq", student_answer="273.09", student_units="K")
    assert gibbs_ok["correct"] is True

    # Hygiene: cleanup_noisy_synced_chapters drops SEC1_OUT/VERDICT placeholders + DeFi contract stubs, preserving pure math
    with _open_lawrence_db(tb.db_path) as conn:
        conn.execute(
            "INSERT INTO textbook_chapters(id, part_num, part_title, slug, title, pillar, order_idx, summary, updated_at) "
            "VALUES('ch_noise_p5', 5, 'Part V · Verified Cluster Discoveries (Live Lab)', 'noise-p5', 'Scan: SEC1_OUT = 422', 'discovery_lab', 99, 'noise', '2026-01-01')"
        )
        conn.execute(
            "INSERT INTO textbook_lessons(id, chapter_id, title, level, status, sections_json, created_at, updated_at) "
            "VALUES('les_noise_p5', 'ch_noise_p5', 'Noise', 'undergrad', 'PUBLISHED', '{}', '2026-01-01', '2026-01-01')"
        )
        conn.execute(
            "INSERT INTO textbook_chapters(id, part_num, part_title, slug, title, pillar, order_idx, summary, updated_at) "
            "VALUES('ch_noise_defi', 13, 'Part XII · MathBot Frontier Proofs (Live Math Lab)', 'noise-defi', 'MathBot Lean 4 Proof: ERC-4626 Round-Down Deposit-Redeem No Free Money', 'math', 99, 'defi', '2026-01-01')"
        )
        conn.execute(
            "INSERT INTO textbook_lessons(id, chapter_id, title, level, status, sections_json, created_at, updated_at) "
            "VALUES('les_noise_defi', 'ch_noise_defi', 'DeFi', 'undergrad', 'PUBLISHED', '{}', '2026-01-01', '2026-01-01')"
        )
        conn.execute(
            "UPDATE textbook_chapters SET part_title = 'Part II · Old Split Title' WHERE part_num = 2"
        )

    cleaned = tb.cleanup_noisy_synced_chapters()
    assert cleaned["removed_placeholder_p5"] == 1
    assert cleaned["removed_defi_p13"] == 1
    cat_after = tb.get_catalog()
    part2_titles = {c["part_title"] for c in cat_after["chapters"] if int(c["part_num"]) == 2}
    assert len(part2_titles) == 1

    # Verify MathWhiz sync skips DeFi lemmas inside stage8_queue while keeping pure math
    mw_db = tmp_path / "mw_filter.db"
    with closing(sqlite3.connect(mw_db)) as mc, mc:
        mc.executescript(
            """
            CREATE TABLE stage8_queue(id INTEGER PRIMARY KEY, title TEXT, track TEXT, domain TEXT, difficulty INTEGER, statement TEXT, lean_target TEXT, status TEXT, winning_tactic TEXT, source TEXT);
            INSERT INTO stage8_queue(id, title, track, domain, difficulty, statement, lean_target, status, winning_tactic, source) VALUES
              (1, 'ERC-4626 Vault Asset Inflation Protection', 'defi_safety', 'defi', 3, 'shares <= assets', 't1', 'PROVED', 'linarith', 'defi'),
              (2, 'Pure Spectral Bound on Sobolev Operator', 'analysis', 'pde', 4, 'a^2 + b^2 >= 2*a*b', 't2', 'PROVED', 'nlinarith', 'stage7');
            """
        )
    tb_mw = LawrenceTextbook(db_path=tmp_path / "lawrence.db", science_db=tmp_path / "science.db", mathwhiz_db=mw_db)
    s_res = tb_mw.sync_mathbot_discoveries_to_textbook(max_new=2, _draft_generator=lambda a, f: None)
    assert all("ERC-4626" not in r["title"] for r in s_res["results"])


def test_lawrence_unique_badges_watermarks_and_sidequest_export(tmp_path):
    """Verify unique-to-Lawrence provenance tags/watermarks and static SideQuestAI textbook export."""
    import json
    from pathlib import Path
    import export_site as es
    from lawrence_textbook import LawrenceTextbook, classify_textbook_origin

    canon = classify_textbook_origin(part_num=0, pillar="frontier_c", chapter_id="ch_phys_01_motion", lesson_id="les_phys_01_motion", source_refs=[])
    assert canon["is_lawrence_unique"] is False
    assert canon["badge_text"] == ""
    assert canon["watermark_text"] == ""

    disc = classify_textbook_origin(part_num=5, pillar="discovery_lab", chapter_id="ch_d1", lesson_id="les_d1", source_refs=["eq_sci_123"])
    assert disc["is_lawrence_unique"] is True
    assert disc["badge_text"] == "★ UNIQUE TO LAWRENCE"
    assert "UNIQUE TO LAWRENCE" in disc["watermark_text"]

    mb = classify_textbook_origin(part_num=13, pillar="math", chapter_id="ch_mw_test", lesson_id="les_mw_test")
    assert mb["is_lawrence_unique"] is True
    assert mb["origin_tag"] == "MathBot Lean 4 Proof"

    app = classify_textbook_origin(part_num=6, pillar="frontier_a", chapter_id="ch_app_bh_page_curve", lesson_id="les_app_bh_page_curve")
    assert app["is_lawrence_unique"] is True
    assert app["origin_tag"] == "Open Frontier Conjecture"

    tb = LawrenceTextbook(db_path=tmp_path / "lawrence.db", science_db=tmp_path / "science.db", mathwhiz_db=tmp_path / "missing_mw.db")
    tb.seed_universal_curriculum(force=False)
    cat = tb.get_catalog()
    assert cat["unique_lessons"] > 0
    assert any(not c["is_lawrence_unique"] for c in cat["chapters"])
    uniq_les = next(ls for c in cat["chapters"] for ls in c["lessons"] if ls["is_lawrence_unique"])
    les_detail = tb.get_lesson(uniq_les["id"], include_solutions=True)
    assert les_detail["is_lawrence_unique"] is True
    assert les_detail["badge_text"] == "★ UNIQUE TO LAWRENCE"
    assert "UNIQUE TO LAWRENCE" in les_detail["watermark_text"]

    # Local dashboard HTML contains watermark + unique badge & filter hooks
    dash_html = (Path(__file__).resolve().parent / "dashboard" / "textbook.html").read_text(encoding="utf-8")
    assert "badge-lawrence-unique" in dash_html
    assert "lawrence-watermark" in dash_html
    assert "uniqueOnlyFilter" in dash_html

    class _DummyBot:
        DB_FILE = tmp_path / "missing_science.db"

        def _load_articles_from_db(self, limit=5000):
            return []

        def get_status(self):
            return {"running": False, "model": "sciencebot-mk5-8b"}

        def build_dictionary_index(self):
            return {"total_terms": 0, "terms": []}

    out_dir = tmp_path / "site_out"
    res = es.export_site(output_dir=out_dir, bot=_DummyBot(), textbook=tb)
    assert res["textbook_lessons"] == cat["total_lessons"]
    assert res["textbook_unique_lessons"] == cat["unique_lessons"]
    idx_html = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "./textbook.html" in idx_html
    assert "highlightsBox" in idx_html
    assert "renderHighlights" in idx_html
    assert "trainingRoadmapBox" not in idx_html
    assert "liveAiBanner" not in idx_html
    assert "ScienceBot Mk3" not in idx_html
    data_json = json.loads((out_dir / "data.json").read_text(encoding="utf-8"))
    assert "training_stats" not in data_json
    assert "status" not in data_json
    assert "highlights" in data_json
    assert data_json["highlights"]["counts"]["textbook_lessons"] == cat["total_lessons"]
    assert data_json["highlights"]["counts"]["unique_lessons"] == cat["unique_lessons"]
    assert len(data_json["highlights"]["newest_lessons"]) >= 1
    tb_html = (out_dir / "textbook.html").read_text(encoding="utf-8")
    assert "★ UNIQUE TO LAWRENCE" in tb_html
    assert "lawrence-watermark" in tb_html
    tb_json = json.loads((out_dir / "textbook_data.json").read_text(encoding="utf-8"))
    assert tb_json["catalog"]["unique_lessons"] == cat["unique_lessons"]

    # Also verify static Classroom export + unified nav + local Ollama schedule lock on sidequestai.org
    assert "./classroom.html" in idx_html
    assert "./classroom.html" in tb_html
    assert (out_dir / "classroom.html").exists()
    assert (out_dir / "classroom_data.json").exists()
    cr_html = (out_dir / "classroom.html").read_text(encoding="utf-8")
    assert "scheduleModeToggle" in cr_html
    assert "/api/classroom/schedule" in cr_html
    assert "./index.html" in cr_html and "./textbook.html" in cr_html
    cr_json = json.loads((out_dir / "classroom_data.json").read_text(encoding="utf-8"))
    assert cr_json["lawrence_ollama"]["filtered"] is True
    assert cr_json["lawrence_ollama"]["schedule_default"] is True
    assert len(cr_json["lessons"]) >= cat["total_lessons"]


def test_gate3_knowledge_verification_blocks_weak_and_passes_verified(tmp_path, monkeypatch):
    tb = _make_tb(tmp_path, with_brain=True)

    strong_draft = {
        "title": "Orbital Escape Velocity",
        "level": "undergrad",
        "source_refs": [],
        "equations": [
            {
                "lhs": "v_esc",
                "rhs": "sqrt(2*G*M/r)",
                "vars": {"v_esc": "m/s", "G": "m^3/(kg*s^2)", "M": "kg", "r": "m"},
            }
        ],
        "intuition": "Escape speed is the minimum kinetic threshold where total mechanical energy reaches zero at spatial infinity, so a bound object leaves the gravitational well without firing extra thrust.",
        "variables": [
            {"symbol": "v_esc", "units": "m/s", "meaning": "Minimum radial escape speed"},
            {"symbol": "G", "units": "m^3/(kg*s^2)", "meaning": "Newton gravitational constant"},
            {"symbol": "M", "units": "kg", "meaning": "Central spherical gravitating mass"},
            {"symbol": "r", "units": "m", "meaning": "Initial launch radius from center of mass"},
        ],
        "regime_limits": "Valid in weak-field Newtonian gravity v_esc << c outside a spherically symmetric mass with zero atmospheric drag; breaks down near Schwarzschild radius where relativistic metric factor is required.",
        "derivation_steps": [
            "Set total mechanical energy at launch radius r equal to zero at spatial infinity: (1/2) m v_esc^2 - G M m / r = 0.",
            "Cancel test mass m != 0 and multiply both sides by 2: v_esc^2 = 2 G M / r.",
            "Take the positive square root to obtain v_esc = sqrt(2 G M / r).",
        ],
        "universe_anchor": "Measured planetary escape thresholds: Earth (11.19 km/s) and Moon (2.38 km/s) govern Apollo translunar insertion delta-v budgets.",
        "worked_example": {
            "prompt": "Compute the Newtonian escape speed for M=5.972e24 kg at r=6.371e6 m.",
            "solution_python": "G = 6.6743e-11\nM = 5.972e24\nr = 6.371e6\nv = (2.0 * G * M / r) ** 0.5\nprint(f'ANSWER={v:.6e} UNIT=m/s')\n",
            "scratch_steps": [
                {"step": 1, "note": "Isolate v_esc", "latex": r"\color{#38bdf8}{v_{\text{esc}}} = \sqrt{\frac{2 G M}{r}}"},
                {"step": 2, "note": "Substitute SI Earth values", "latex": r"\color{#38bdf8}{v_{\text{esc}}} = \sqrt{\frac{2(6.6743\times 10^{-11})(5.972\times 10^{24})}{6.371\times 10^6}}"},
                {"step": 3, "note": "Evaluate speed in m/s", "latex": r"\boxed{\color{#4ade80}{v_{\text{esc}} = 1.1186\times 10^{4}\ \text{m/s}}}"},
            ],
        },
        "problems": [
            {
                "problem_type": "numeric",
                "prompt": "Compute escape speed for M=1.989e30 kg at r=1.496e11 m (Earth orbit around the Sun).",
                "hint": "Use v_esc = sqrt(2*G*M/r).",
                "common_pitfall": "Forgetting the factor of 2 compared to circular orbital speed.",
                "explanation": "Solar escape speed at 1 AU is sqrt(2) times Earth orbital velocity (~42.1 km/s).",
                "solution_python": "G = 6.6743e-11\nM = 1.989e30\nr = 1.496e11\nv = (2.0 * G * M / r) ** 0.5\nprint(f'ANSWER={v:.6e} UNIT=m/s')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Apply sqrt(2GM/r)", "latex": r"v_{\text{esc}} = \sqrt{2(6.6743\times 10^{-11})(1.989\times 10^{30}) / 1.496\times 10^{11}}"},
                    {"step": 2, "note": "Boxed answer", "latex": r"\boxed{\color{#4ade80}{v_{\text{esc}} = 4.2128\times 10^{4}\ \text{m/s}}}"},
                ],
            }
        ],
    }

    # 1. Fail Case: Lawrence fails closed-book knowledge exam -> publication MUST be blocked and tension logged
    blocked = tb.compile_verified_lesson(
        topic="Orbital Escape Velocity",
        level="undergrad",
        pillar="astrophysics",
        part_num=1,
        max_retries=1,
        use_knowledge_exam=True,
        _knowledge_exam_fn=lambda _p: {"governing_principle": "", "unknown_isolation": "no"},
        _draft_generator=lambda _att, _fb: strong_draft,
    )
    assert blocked["ok"] is False
    assert blocked["published"] is False
    assert blocked["knowledge_score"] < 80
    cat_after_block = tb.get_catalog()
    assert not any("Orbital Escape Velocity" in str(c.get("title") or "") for c in cat_after_block["chapters"])

    audits = tb.list_knowledge_audits(limit=10)
    assert any((a["topic"] == "Orbital Escape Velocity" and a["passed"] is False) for a in audits)
    with _open_lawrence_db(tb.db_path) as conn:
        t_row = conn.execute(
            "SELECT title, source, status FROM tensions WHERE source = 'textbook_knowledge_gate'"
        ).fetchone()
        assert t_row is not None and "Orbital Escape Velocity" in t_row["title"]

        # Also prove tautology v = v is rejected directly by verify_subject_knowledge
        taut_draft = dict(strong_draft)
        taut_draft["equations"] = [{"lhs": "v", "rhs": "v", "vars": {"v": "m/s"}}]
        k_taut = tb.verify_subject_knowledge(conn, taut_draft, topic="Tautology Check", use_ollama_exam=False)
        assert k_taut["passed"] is False

    # 2. Pass Case: Learned teaching strategies feed draft generation & valid Gate-3 exam publishes lesson
    teach_block = tb._get_learned_teaching_block()
    assert "TEACHING METHODS" in teach_block

    ok_res = tb.compile_verified_lesson(
        topic="Orbital Escape Velocity",
        level="undergrad",
        pillar="astrophysics",
        part_num=1,
        max_retries=1,
        use_knowledge_exam=True,
        _knowledge_exam_fn=lambda _p: {
            "governing_principle": "Total mechanical energy K + U equals zero so kinetic energy exactly cancels gravitational binding.",
            "unknown_isolation": "M = v_esc**2 * r / (2 * G)",
            "scaling_prediction": "Doubling central mass M scales escape speed by sqrt(2) ~ 1.414.",
            "breakdown_regime": "Fails in strong relativistic fields near Schwarzschild radius or with atmospheric drag.",
            "student_math_pitfall": "Omitting the factor of 2 or forgetting r is measured from center of mass.",
        },
        _draft_generator=lambda _att, _fb: strong_draft,
    )
    assert ok_res["ok"] is True, f"Expected pass, got errors: {ok_res.get('errors')} gate3={ok_res.get('knowledge_verification')}"
    assert ok_res["published"] is True
    assert ok_res["knowledge_score"] == 100

    les = tb.get_lesson(ok_res["lesson_id"])
    assert les is not None
    assert les["knowledge_verification"]["passed"] is True
    assert les["knowledge_verification"]["mastery_score"] == 100

    audits_after = tb.list_knowledge_audits(limit=10)
    assert audits_after[0]["passed"] is True and audits_after[0]["mastery_score"] == 100

    # Verify API routes expose knowledge audits & pedagogy strategies cleanly
    monkeypatch.setattr(api_server, "_get_textbook", lambda: tb)
    with TestClient(api_server.app) as client:
        r_aud = client.get("/api/textbook/knowledge-audits")
        assert r_aud.status_code == 200
        assert len(r_aud.json()["audits"]) >= 2




