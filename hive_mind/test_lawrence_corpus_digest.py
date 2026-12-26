"""Tests for Lawrence's full ScienceBot corpus ingestion & textbook digestion."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Dict

HIVE_DIR = Path(__file__).resolve().parent
if str(HIVE_DIR) not in sys.path:
    sys.path.insert(0, str(HIVE_DIR))

import lawrence_brain as lb_mod
import lawrence_textbook as lt_mod


def _make_fake_science_db(path: Path) -> None:
    conn = sqlite3.connect(str(path))
    conn.execute(
        """
        CREATE TABLE articles (
            id TEXT PRIMARY KEY, created_at TEXT, title TEXT, domain TEXT,
            insight TEXT, hypothesis TEXT, mini_experiment TEXT,
            experiment_code TEXT, experiment_output TEXT, experiment_passed INTEGER,
            open_question TEXT, critic_takeaway TEXT, confidence REAL, verified INTEGER,
            scout_angle TEXT, source_title TEXT, source_url TEXT, wiki_title TEXT,
            wiki_extract TEXT, wiki_url TEXT, published INTEGER, is_unique INTEGER,
            novelty_score INTEGER, data_first INTEGER, contributor_email TEXT,
            sciencebot_version TEXT, think_trace TEXT
        )
        """
    )
    rows = [
        (
            "exo1", "2026-12-01T00:00:00Z", "Exoplanet M-Dwarf vs G-Dwarf Orbital Periods",
            "Exoplanets & Planetary Astrophysics",
            "VERDICT=CONFIRMED: M-dwarf median orbital period P_orb = 6.23 d vs G-dwarf 11.33 d.",
            "Orbital period scaling follows P_orb = a_orb**(3/2)",
            "Tested real exoplanets catalog.", "x=1", "VERDICT=CONFIRMED PASS", 1,
            "", "ok", 0.9, 1, "", "", "", "", "", "", 1, 1, 86, 1, "", "sciencebot-mk5-pod", ""
        ),
        (
            "gw1", "2026-11-20T00:00:00Z", "Hawking Quantum Entropy Balance Test",
            "Black Holes & Hawking Radiation",
            "Verified Generalized Second Law entropy increment dS_tot = k_B / 3.",
            "dS_tot = k_B / 3",
            "Checked Schwarzschild mass sweep.", "x=1", "PASS", 1,
            "", "ok", 0.9, 1, "", "", "", "", "", "", 1, 1, 86, 0, "", "", ""
        ),
        (
            "bad_demoted", "2026-11-25T00:00:00Z", "Demoted Pre-Guard Stub",
            "Black Holes", "stub", "t_stub = 1.0", "none", "x=1", "PASS", 1,
            "", "Rejected [Demoted: pre-guard stub/synthetic/unit leak]", 0.5, 1, "", "", "", "", "", "", 0, 0, 90, 0, "", "v7", ""
        ),
    ]
    conn.executemany("INSERT INTO articles VALUES(" + ",".join("?" * 27) + ")", rows)
    conn.commit()
    conn.close()


def _mock_draft_generator(attempt: int, feedback: str) -> Dict:
    return {
        "title": "Synthesized Physics Chapter",
        "level": "undergrad",
        "source_refs": [],
        "equations": [{"lhs": "v_esc", "rhs": "(2 * G * M / r)**(1/2)", "vars": {"v_esc": "m/s", "G": "m^3/(kg*s^2)", "M": "kg", "r": "m"}}],
        "intuition": "Escape speed quantifies the kinetic threshold needed to overcome gravitational binding across compact objects and planetary systems empirically tested in real surveys.",
        "variables": [
            {"symbol": "v_esc", "units": "m/s", "meaning": "Escape velocity from surface radius r"},
            {"symbol": "G", "units": "m^3/(kg*s^2)", "meaning": "Newtonian gravitational constant"},
            {"symbol": "M", "units": "kg", "meaning": "Total gravitating body mass"},
            {"symbol": "r", "units": "m", "meaning": "Radial distance from center of mass"},
        ],
        "regime_limits": "Valid in weak-field Newtonian regime (2*G*M/(r*c^2) << 1); breaks down near Schwarzschild event horizons where relativistic frame effects apply.",
        "derivation_steps": [
            "Set total mechanical energy E_tot = (1/2)*m*v_esc**2 - G*M*m/r = 0 at infinity.",
            "Cancel test mass m and isolate v_esc = sqrt(2*G*M/r), checking r -> infinity yields v_esc -> 0.",
        ],
        "universe_anchor": "Verified against NASA Exoplanets planetary radii and GWTC compact binary masses.",
        "worked_example": {
            "prompt": "Compute Earth escape velocity with M=5.972e24 kg and r=6.371e6 m.",
            "solution_python": "import math\nG=6.6743e-11; M=5.972e24; r=6.371e6\nv=(2*G*M/r)**0.5\nprint(f'ANSWER={v:.6e} UNIT=m/s')\n",
            "scratch_steps": [
                {"step": 1, "note": "Write formula", "latex": r"\color{#38bdf8}{v_{\mathrm{esc}}} = \sqrt{\frac{2GM}{r}}"},
                {"step": 2, "note": "Cancel units", "latex": r"\sqrt{\frac{\text{m}^3}{\color{#fb7185}{\cancel{\text{kg}}}\cdot\text{s}^2}\cdot\frac{\color{#fb7185}{\cancel{\text{kg}}}}{\text{m}}} = \text{m/s}"},
                {"step": 3, "note": "Box answer", "latex": r"\boxed{\color{#4ade80}{v_{\mathrm{esc}} \approx 1.1186\times 10^4\text{ m/s}}}"},
            ],
        },
        "problems": [
            {
                "problem_type": "numeric",
                "difficulty": 1,
                "prompt": "Find escape speed for M=1.988e30 kg at r=6.96e8 m.",
                "hint": "Use v_esc = sqrt(2*G*M/r).",
                "common_pitfall": "Forgetting factor of 2 under the square root.",
                "explanation": "Direct substitution yields solar surface escape speed.",
                "solution_python": "G=6.6743e-11; M=1.988e30; r=6.96e8\nv=(2*G*M/r)**0.5\nprint(f'ANSWER={v:.6e} UNIT=m/s')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Compute", "latex": r"v = \sqrt{2 G M / r}"},
                    {"step": 2, "note": "Result", "latex": r"\boxed{v \approx 6.175\times 10^5\text{ m/s}}"},
                ],
            },
            {
                "problem_type": "numeric",
                "difficulty": 2,
                "prompt": "Find escape speed when r quadruples from 6.371e6 m at fixed Earth mass.",
                "hint": "v_esc scales as r**(-1/2).",
                "common_pitfall": "Scaling inversely as r instead of sqrt(r).",
                "explanation": "Quadrupling r halves escape speed.",
                "solution_python": "G=6.6743e-11; M=5.972e24; r=4*6.371e6\nv=(2*G*M/r)**0.5\nprint(f'ANSWER={v:.6e} UNIT=m/s')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Scale", "latex": r"v' = v / \sqrt{4} = v / 2"},
                    {"step": 2, "note": "Result", "latex": r"\boxed{v' \approx 5.593\times 10^3\text{ m/s}}"},
                ],
            },
        ],
    }


def _mock_exam_fn(prompt: str) -> Dict:
    return {
        "governing_principle": "Energy conservation equates kinetic and gravitational potential energies at escape threshold.",
        "unknown_isolation": "v_esc = sqrt(2 * G * M / r)",
        "scaling_prediction": "Doubling mass M increases escape velocity by sqrt(2), while quadrupling radius r halves it.",
        "breakdown_regime": "Breaks down near gravitational radius r ~ 2GM/c^2 where relativistic metric correction is non-negligible.",
        "student_math_pitfall": "Missing factor of 2 in kinetic energy (1/2)mv^2 or failing to take square root.",
        "worked_example_idea": "Compare Earth and Solar surface escape speeds in SI m/s.",
        "_ollama_model": "mock-exam",
    }


def test_full_sciencebot_corpus_ingest_and_textbook_digest(tmp_path: Path) -> None:
    sci_db = tmp_path / "science.db"
    law_db = tmp_path / "lawrence.db"
    w_pt = tmp_path / "lawrence.pt"
    _make_fake_science_db(sci_db)

    brain = lb_mod.LawrenceBrain(
        db_path=law_db,
        weights_path=w_pt,
        science_db=sci_db,
        codebot_db=tmp_path / "cb.db",
        publish_index=tmp_path / "pub.json",
    )
    corpus = brain.ingest_sciencebot_corpus()
    assert corpus["ok"] is True
    # Must scan legacy + mk5 rows, excluding [Demoted:
    assert corpus["total_verified"] == 2
    assert corpus["added_principles"] >= 2
    assert corpus["domain_count"] == 2
    st = brain.get_status()
    assert st["corpus_digest"]["total_verified"] == 2

    tb = lt_mod.LawrenceTextbook(db_path=law_db, science_db=sci_db)
    digest_res = tb.digest_sciencebot_corpus(
        max_domain_chapters=3,
        max_individual_discoveries=0,
        max_mathbot=0,
        max_universal=0,
        _draft_generator=_mock_draft_generator,
        _study_exam_fn=_mock_exam_fn,
    )
    assert digest_res["ok"] is True
    assert digest_res["synthesis"]["published"] == 3
    assert digest_res["growth"]["chapters_added"] >= 3
    assert digest_res["growth"]["lessons_added"] >= 3
    assert digest_res["growth"]["problems_added"] >= 6

    # Re-running without force must be idempotent for already-published synthesis chapters
    digest_res2 = tb.digest_sciencebot_corpus(
        max_domain_chapters=3,
        max_individual_discoveries=0,
        max_mathbot=0,
        max_universal=0,
        _draft_generator=_mock_draft_generator,
        _study_exam_fn=_mock_exam_fn,
    )
    assert digest_res2["synthesis"]["attempted"] == 0


def test_find_unstudied_discoveries_deduplicates_duplicate_titles(tmp_path: Path) -> None:
    """Multiple ScienceBot rows for the same paper title must never spawn duplicate chapters."""
    law_db = tmp_path / "lawrence.db"
    w_pt = tmp_path / "lawrence.pt"
    brain = lb_mod.LawrenceBrain(
        db_path=law_db,
        weights_path=w_pt,
        science_db=tmp_path / "no_sci.db",
        codebot_db=tmp_path / "cb.db",
        publish_index=tmp_path / "pub.json",
    )
    with lb_mod._open_lawrence_db(law_db) as conn:
        for i in range(4):
            brain._upsert_validated_equation(
                conn,
                eq_id=f"eq_dup_{i}",
                name="Quantum-corrected black-hole shadow radius test for Sgr A* using EGB metric",
                domain="Black Holes",
                lhs="r_eff",
                rhs=f"(1 + {i + 1} * alpha) * M_bh",
                status="DATA_TESTED",
                source_ref=f"science.db:art_{i}",
            )
        conn.commit()

    tb = lt_mod.LawrenceTextbook(db_path=law_db, science_db=tmp_path / "no_sci.db")
    with lt_mod._open_lawrence_db(law_db) as conn:
        cands = tb._find_unstudied_discoveries(conn, include_principles=False, limit=10)
    dup_hits = [c for c in cands if "black hole shadow radius" in c["name"].lower() or "black-hole shadow radius" in c["name"].lower()]
    assert len(dup_hits) == 1

