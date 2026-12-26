"""Regression tests for SideQuestAI Subject Hubs, MathBot grouping & subject expansions."""
from __future__ import annotations

import json
from pathlib import Path

import export_site as es
from lawrence_classroom import LawrenceClassroom
from lawrence_subject_expansions import expanded_subject_chapters
from lawrence_textbook import LawrenceTextbook, _open_lawrence_db
from subject_hubs import (
    SUBJECT_HUBS,
    classify_article_hub,
    classify_lesson_hub,
    classify_mathbot_subgroup,
    clean_mathbot_display_title,
)


def test_subject_hubs_classify_disparate_domains_and_mathbot_titles():
    assert len(SUBJECT_HUBS) == 10
    assert classify_article_hub({"domain": "Gravitational Physics"})["id"] == "gravity_relativity"
    assert classify_article_hub({"domain": "Cosmology / Gravitational Wave Astrophysics"})["id"] == "gravity_relativity"
    assert classify_article_hub({"domain": "cosmology"})["id"] == "cosmology_astro"
    assert classify_article_hub({"domain": "robot_imitation_learning"})["id"] == "computing_ai"
    assert classify_article_hub({"domain": "Chemical Physics / Materials Science"})["id"] == "chemistry"
    assert classify_article_hub({"domain": "Protein Structure Prediction"})["id"] == "biology_neuro"
    assert classify_article_hub({"domain": "Nonlinear Dynamics & Geophysical Fluids"})["id"] == "earth_climate"

    assert classify_mathbot_subgroup("MathBot Lean 4 Proof: Circle Inversion Is an Involution") == "Euclidean & Metric Geometry Proofs"
    assert classify_mathbot_subgroup("MathBot Lean 4 Proof: [Bridge #1870] Non-Negativity of Squared Differences") == "Algebraic Identities & Olympiad Inequalities"
    assert classify_mathbot_subgroup("MathBot Lean 4 Proof: MiniF2F mathd_numbertheory_130") == "Number Theory & Modular Arithmetic"

    clean_t, btag = clean_mathbot_display_title("MathBot Lean 4 Proof: [Bridge #1916] Coercive Form")
    assert clean_t == "Coercive Form"
    assert btag == "Bridge #1916"

    hub_p15 = classify_lesson_hub({"id": "les_chem_eq", "part_num": 15, "title": "Chemical Equilibrium"})
    assert hub_p15["id"] == "chemistry"
    hub_p18 = classify_lesson_hub({"id": "les_cs_amdahl", "part_num": 18, "title": "Amdahl Speedup"})
    assert hub_p18["id"] == "computing_ai"


def test_expanded_subjects_and_unified_portal_export(tmp_path):
    specs = expanded_subject_chapters()
    assert len(specs) == 20
    assert {int(s["part_num"]) for s in specs} == {2, 12, 15, 16, 17, 18}

    tb = LawrenceTextbook(
        db_path=tmp_path / "lawrence.db",
        science_db=tmp_path / "missing_sci.db",
        mathwhiz_db=tmp_path / "missing_mw.db",
    )
    tb.seed_universal_curriculum(force=False)
    cat = tb.get_catalog()
    assert cat["total_lessons"] >= 80
    assert len(cat.get("subject_hubs") or []) == 10
    hubs_present = {ch.get("subject_hub") for ch in cat["chapters"]}
    assert {"chemistry", "biology_neuro", "earth_climate", "computing_ai", "cosmology_astro", "mathematics_core"}.issubset(hubs_present)

    # Gate-3 verify one stored expansion lesson directly via get_lesson() nested format
    full_nernst = tb.get_lesson("les_bio_nernst_hodgkin", include_solutions=True)
    with _open_lawrence_db(tb.db_path) as conn:
        k3 = tb.verify_subject_knowledge(conn, full_nernst, topic=full_nernst["title"], level=full_nernst["level"], pillar=full_nernst["pillar"], use_ollama_exam=False)
    assert k3["passed"] is True and k3["mastery_score"] == 100

    cr = LawrenceClassroom(db_path=tb.db_path, science_db=tb.science_db, textbook=tb)

    class _MockBot:
        DB_FILE = tmp_path / "missing_sci.db"

        def _load_articles_from_db(self, limit=5000):
            return [
                {"id": "a1", "title": "GWTC-3 Spin Test", "domain": "Gravitational Physics", "think_trace": "Deriving chirp mass scaling carefully.", "verified": True},
                {"id": "a2", "title": "Chinchilla Loss Bound", "domain": "Machine Learning", "think_trace": "Checking N^-0.34 + D^-0.28 balance.", "verified": True},
                {"id": "a3", "title": "P/S Seismic Waves", "domain": "Geophysics", "think_trace": "Evaluating crust arrival lag.", "verified": True},
            ]

        def get_status(self):
            return {"running": False, "model": "sciencebot-mk5-8b"}

        def build_dictionary_index(self):
            return {"total_terms": 3, "terms": ["chirp", "chinchilla", "seismic"]}

    out = tmp_path / "site_out"
    res = es.export_site(output_dir=out, bot=_MockBot(), textbook=tb, classroom=cr)
    assert res["textbook_lessons"] == cat["total_lessons"]

    data_json = json.loads((out / "data.json").read_text(encoding="utf-8"))
    assert len(data_json["subject_hubs"]) == 10
    portal = data_json["highlights"]["subject_portal"]
    assert len(portal) >= 8
    portal_ids = {p["id"] for p in portal}
    assert {"chemistry", "biology_neuro", "earth_climate", "computing_ai"}.issubset(portal_ids)
    assert all("subject_hub" in a for a in data_json["articles"])

    idx_html = (out / "index.html").read_text(encoding="utf-8")
    assert "subjectPortalBox" in idx_html
    assert "renderSubjectPortal" in idx_html

    tb_html = (out / "textbook.html").read_text(encoding="utf-8")
    assert 'id="hubFilter"' in tb_html
    assert "math_group" in tb_html
    assert "./classroom.html#lesson-" in tb_html

    cr_json = json.loads((out / "classroom_data.json").read_text(encoding="utf-8"))
    assert len(cr_json["subject_hubs"]) == 10
    assert len(cr_json["textbook_lesson_ids"]) == cat["total_lessons"]
    cr_html = (out / "classroom.html").read_text(encoding="utf-8")
    assert 'id="hubFilterSelect"' in cr_html
    assert 'id="openTextbookChapterBtn"' in cr_html
