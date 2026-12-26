"""Tests for Lawrence Brain (world model, CPU PyTorch policy, A/B self-hypotheses, advisor, chat bridge)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
import pytest


def _seed_science_db(db_path: Path, verified_ok: int, failed_n: int, domain: str = "Gravitational-Wave Astrophysics") -> None:
    import science_bot as sb_mod

    orig_db = sb_mod.DB_FILE
    orig_feed = sb_mod.FEED_FILE
    sb_mod.DB_FILE = db_path
    sb_mod.FEED_FILE = db_path.parent / "feed.json"
    try:
        bot = sb_mod.ScienceBot()
        for i in range(verified_ok):
            bot._upsert_article_db({
                "id": f"ok_{i}",
                "created_at": f"2026-12-12T0{i%9}:00:00+00:00",
                "title": f"Verified Test Finding {i}",
                "domain": domain,
                "hypothesis": f"Scaling relation sigma_residual < 0.05 holds for cluster {i}",
                "insight": f"Observed scaling confirmation #{i}",
                "sciencebot_version": "sciencebot-mk5-8b",
                "verified": True,
                "experiment_passed": True,
                "published": True,
                "novelty_score": 72,
                "is_unique": i == 0,
                "experiment_code": "print('ANSWER=1.0 PASS')",
            })
        for i in range(failed_n):
            bot._upsert_article_db({
                "id": f"fail_{i}",
                "created_at": f"2026-12-12T1{i%9}:00:00+00:00",
                "title": f"Failed Run {i}",
                "domain": domain,
                "hypothesis": "Failing stiff ODE solver check",
                "sciencebot_version": "sciencebot-mk5-8b",
                "verified": False,
                "experiment_passed": False,
                "published": False,
                "experiment_code": "",
            })
    finally:
        sb_mod.DB_FILE = orig_db
        sb_mod.FEED_FILE = orig_feed


def test_lawrence_static_clean_and_world_model_ingestion(tmp_path: Path) -> None:
    from codebot import static_bug_scan
    import lawrence_brain as lb_mod

    src = Path(lb_mod.__file__).read_text(encoding="utf-8")
    issues = static_bug_scan(src, filename="lawrence_brain.py")
    assert issues == [], f"Static issues found in lawrence_brain.py: {issues}"

    sci_db = tmp_path / "science.db"
    _seed_science_db(sci_db, verified_ok=3, failed_n=8, domain="Cosmology")

    brain = lb_mod.LawrenceBrain(
        db_path=tmp_path / "lawrence.db",
        weights_path=tmp_path / "lawrence_brain.pt",
        science_db=sci_db,
        codebot_db=tmp_path / "codebot.db",
        publish_index=tmp_path / "missing_index.json",
    )
    sync = brain.sync_world_model(mathwhiz_live={"online": True, "theorems_proved": 19184, "lean4_verified": 15288, "open_frontier_proved": 313})
    assert sync["added_principles"] >= 3
    assert sync["added_tensions"] >= 1
    assert sync["added_meta_hypotheses"] >= 1

    st = brain.get_status()
    assert st["principles_count"] >= 4
    assert any(m["domain"] == "Cosmology" for m in st["meta_hypotheses"])


def test_lawrence_policy_learns_online_and_resolves_self_hypotheses(tmp_path: Path) -> None:
    import lawrence_brain as lb_mod
    from self_improve import ImprovementManager

    sci_db = tmp_path / "science.db"
    _seed_science_db(sci_db, verified_ok=2, failed_n=9, domain="Fluid Dynamics")

    hive_copy = tmp_path / "hive"
    (hive_copy / "codebot_tools").mkdir(parents=True)
    mgr = ImprovementManager(
        db_path=tmp_path / "cb.db",
        hive_dir=hive_copy,
        mathwhiz_dir=tmp_path / "mw",
        staging_dir=tmp_path / "stg",
        backups_dir=tmp_path / "bkp",
    )

    brain = lb_mod.LawrenceBrain(
        db_path=tmp_path / "lawrence.db",
        weights_path=tmp_path / "lawrence_brain.pt",
        science_db=sci_db,
        codebot_db=tmp_path / "cb.db",
        publish_index=tmp_path / "missing_index.json",
    )
    brain.sync_world_model()

    # Select CodeBot bottleneck decision & dispatch safely via source='sciencebot'
    idea = brain.add_user_idea("Test vorticity scaling invariants in 3D Burgers-like systems", domain="Fluid Dynamics", target_bot="sciencebot")
    assert idea["priority"] == 0.96
    directive = brain.get_science_directive()
    assert directive is not None and "vorticity" in directive["question"].lower()

    # Force select remaining CodeBot bottleneck tension and verify safe queue dispatch
    with lb_mod._open_lawrence_db(brain.db_path) as conn:
        conn.execute("UPDATE tensions SET status = 'RESOLVED' WHERE tension_type = 'user_idea'")
    dec = brain.select_next_decision(mark_assigned=True)
    assert dec is not None
    disp = brain.dispatch_to_organs(dec, improvement_mgr=mgr)
    assert disp["dispatched"] is True

    # Simulate 10 additional verified Fluid Dynamics runs raising pass rate -> self-hypothesis becomes CONFIRMED
    import science_bot as sb_mod
    orig_db, orig_feed = sb_mod.DB_FILE, sb_mod.FEED_FILE
    sb_mod.DB_FILE = sci_db
    sb_mod.FEED_FILE = tmp_path / "feed.json"
    try:
        bot = sb_mod.ScienceBot()
        for k in range(12):
            bot._upsert_article_db({
                "id": f"post_ok_{k}",
                "created_at": "2026-12-12T18:00:00+00:00",
                "title": f"Post-Tool Finding {k}",
                "domain": "Fluid Dynamics",
                "sciencebot_version": "sciencebot-mk5-8b",
                "verified": True,
                "experiment_passed": True,
                "published": True,
                "novelty_score": 68,
                "experiment_code": "print('ANSWER=2.0 PASS')",
            })
    finally:
        sb_mod.DB_FILE, sb_mod.FEED_FILE = orig_db, orig_feed

    # Mark open tension resolved so open episode receives outcome and triggers online PyTorch update
    with lb_mod._open_lawrence_db(brain.db_path) as conn:
        conn.execute("UPDATE tensions SET status = 'RESOLVED' WHERE id = ?", (dec["id"],))
        conn.execute("UPDATE meta_hypotheses SET status = 'TESTING' WHERE domain = 'Fluid Dynamics'")
    ev = brain.evaluate_open_episodes_and_hypotheses()
    assert ev["resolved_meta_hypotheses"] >= 1
    assert ev["trained_examples"] >= 1
    assert any(m["status"] == "CONFIRMED" for m in brain.get_status()["meta_hypotheses"])


def test_lawrence_advisor_and_api_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import api_server
    import lawrence_brain as lb_mod

    brain = lb_mod.LawrenceBrain(
        db_path=tmp_path / "lawrence.db",
        weights_path=tmp_path / "lawrence_brain.pt",
        science_db=tmp_path / "sci.db",
        codebot_db=tmp_path / "cb.db",
        publish_index=tmp_path / "pub.json",
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-placeholder")
    monkeypatch.setenv("LAWRENCE_ENABLED", "0")
    monkeypatch.setattr(api_server, "_lawrence_brain_singleton", brain)
    monkeypatch.setattr(api_server, "_fetch_mathwhiz_live_stats", lambda: {"online": False})

    fake_or = json.dumps({
        "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
        "choices": [{
            "message": {
                "content": json.dumps({
                    "universe_synthesis": "Real GWTC spin asymmetry aligns cleanly with modular residual checks.",
                    "new_tensions": [{
                        "title": "Test GWTC high-mass aligned-spin deficit under selection weights",
                        "domain": "Gravitational-Wave Astrophysics",
                        "target_bot": "sciencebot",
                        "tension_type": "empirical_anomaly",
                        "question": "Check whetherchi_eff < -0.2 persists under mass-weighted selection.",
                        "hypothesis": "Mass selection cannot explain the full deficit.",
                        "priority": 0.88,
                    }],
                    "self_improvement_hypothesis": {
                        "title": "GW Selection Weight Helper",
                        "observation": "Recurring HDF5 timeout in GW runs",
                        "hypothesis": "Downsampling PSD estimator saves >40% runtime",
                        "action_bot": "codebot",
                        "domain": "Gravitational-Wave Astrophysics",
                    },
                })
            }
        }],
    }).encode("utf-8")

    class _FakeResp:
        def __init__(self, data: bytes):
            self.data = data
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return self.data

    calls = {"or": 0}
    bad_or = json.dumps({
        "model": "meta/muse-ember-1.1:free",
        "choices": [{"message": {"content": "Not JSON output from fallback router"}}],
    }).encode("utf-8")

    def _fake_urlopen(req, timeout=30):
        u = getattr(req, "full_url", str(req))
        if "openrouter.ai" in u:
            calls["or"] += 1
            return _FakeResp(bad_or if calls["or"] == 1 else fake_or)
        return _FakeResp(b"<rss></rss>")

    with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        adv_res = brain.consult_frontier_advisor(force=True)
    assert calls["or"] == 2
    assert adv_res["ok"] is True
    assert adv_res["inserted_tensions"] == 1

    with TestClient(api_server.app) as client:
        r_st = client.get("/api/lawrence/status")
        assert r_st.status_code == 200
        assert "GWTC" in r_st.json()["universe_synthesis"]

        r_idea = client.post("/api/lawrence/idea", json={"idea": "Investigate Navier-Stokes 2D enstrophy decay rate bounds", "target_bot": "mathwhiz"})
        assert r_idea.status_code == 200
        assert r_idea.json()["created"]["target_bot"] == "mathwhiz"

        captured = brain.maybe_capture_chat_idea("Look into whether Pantheon+ Hubble residual correlates with host galaxy mass")
        assert captured is not None and captured["target_bot"] == "sciencebot"

        prompt = brain.build_lawrence_system_prompt("Brief me")
        assert "Lawrence" in prompt and "GWTC" in prompt


def test_lawrence_rebalances_starved_organs_and_recycles_assigned(tmp_path: Path) -> None:
    import lawrence_brain as lb_mod
    from datetime import datetime, timedelta, timezone

    brain = lb_mod.LawrenceBrain(
        db_path=tmp_path / "lb.db",
        weights_path=tmp_path / "lb.pt",
        science_db=tmp_path / "sci.db",
        codebot_db=tmp_path / "cb.db",
        publish_index=tmp_path / "pub.json",
    )
    with lb_mod._open_lawrence_db(brain.db_path) as conn:
        old_ts = (datetime.now(timezone.utc) - timedelta(hours=6)).isoformat()
        conn.execute(
            "INSERT INTO tensions(id, title, domain, target_bot, tension_type, question, hypothesis, priority, status, attempts, assigned_at, created_at) "
            "VALUES('t_stale_mw', 'Stale Formal Bound', 'math', 'mathwhiz', 'unproven_law', 'Prove bound', 'Holds', 0.85, 'ASSIGNED', 1, ?, ?)",
            (old_ts, old_ts),
        )
        conn.execute(
            "INSERT OR REPLACE INTO equations(id, name, domain, pillar, lhs_expr, rhs_expr, vars_json, regime, status, created_at, updated_at) "
            "VALUES('eq_emp_bridge', 'Empirical Spin Scale', 'gravity', 'frontier_a', 'J_spin', 'G*M**2/c', '{}', 'kerr', 'DATA_TESTED', ?, ?)",
            (old_ts, old_ts),
        )
        # Simulate heavy recent sciencebot monopoly (18/20) alongside OPEN tensions on all 3 bots
        for idx in range(18):
            conn.execute(
                "INSERT INTO episodes(action_type, target_id, domain, features_json, predicted_gain, realized_gain, trained, created_at) "
                "VALUES('dispatch:sciencebot:frontier_conjecture', ?, 'Physics', '[]', 0.5, 0.5, 1, ?)",
                (f"t_ep_{idx}", old_ts),
            )
        conn.execute(
            "INSERT INTO tensions(id, title, domain, target_bot, tension_type, question, hypothesis, priority, status, attempts, created_at) "
            "VALUES('t_open_sb', 'High Pri Science', 'Physics', 'sciencebot', 'empirical_anomaly', 'Test?', 'Yes', 0.89, 'OPEN', 0, ?)",
            (old_ts,),
        )

    sync = brain.sync_world_model()
    assert sync["added_tensions"] >= 1
    with lb_mod._open_lawrence_db(brain.db_path) as conn:
        st_mw = conn.execute("SELECT status FROM tensions WHERE id = 't_stale_mw'").fetchone()["status"]
        assert st_mw == "OPEN"

    dec = brain.select_next_decision(mark_assigned=False)
    assert dec is not None
    assert dec["target_bot"] == "mathwhiz"


def test_lawrence_evolves_teaching_methods_and_serves_pedagogy_routes(tmp_path: Path, monkeypatch) -> None:
    import api_server
    import lawrence_brain as lb_mod
    from lawrence_classroom import LawrenceClassroom
    from lawrence_textbook import LawrenceTextbook

    brain = lb_mod.LawrenceBrain(
        db_path=tmp_path / "lb.db",
        weights_path=tmp_path / "lb.pt",
        science_db=tmp_path / "sci.db",
        codebot_db=tmp_path / "cb.db",
        publish_index=tmp_path / "pub.json",
    )
    tb = LawrenceTextbook(db_path=brain.db_path, science_db=brain.science_db)
    LawrenceClassroom(db_path=brain.db_path, science_db=brain.science_db, textbook=tb)

    base_strats = brain.get_best_teaching_strategies(limit=10)
    assert len(base_strats) >= 5

    # Seed confusion feedback, classroom pedagogical switches, practice misses, and high-pedagogy lecture moves
    with lb_mod._open_lawrence_db(brain.db_path) as conn:
        now = lb_mod._now_iso()
        for i in range(3):
            conn.execute(
                "INSERT INTO pedagogical_switches(lesson_id, from_mode, to_mode, reason, signal, created_at) VALUES('les_miss_demo', 'first_principles', 'analogy', 'confusion_test', 'confused', ?)",
                (now,),
            )
            conn.execute(
                "INSERT INTO student_attempts(problem_id, lesson_id, student_answer, is_correct, rel_error, created_at) VALUES(?, 'les_miss_demo', '0', 0, 1.0, ?)",
                (f"pm_{i}", now),
            )
        conn.execute(
            """
            INSERT INTO universe_lectures(
                lecture_id, url, title, pillar, lawrence_opinion,
                teaching_moves_json, pedagogy_score, created_at, updated_at
            )
            VALUES('lec_1', 'https://example.org/lec1', 'Conservation Under Symmetry', 'physics', 'Clear derivation.', ?, 88, ?, ?)
            """,
            (json.dumps([{"move": "Dimensional Ladder", "description": "Check units on every algebraic step."}]), now, now),
        )

    brain.record_teaching_feedback(mode_tag="analogy", understood=False)
    updated_analogy = [s for s in brain.get_best_teaching_strategies(limit=12) if s["mode_tag"] == "analogy"]
    assert updated_analogy and updated_analogy[0]["confused_losses"] >= 1

    ev = brain.evolve_teaching_methods(
        use_llm=False,
        _llm_generator=lambda _prompt: {
            "title": "Stepwise Algebra Bridge",
            "mode_tag": "scratch_paper",
            "target_audience": "math_anxious",
            "tactic": "Isolate the unknown variable symbolically before plugging any numbers in.",
        },
    )
    assert ev["ok"] is True
    added_titles = [a["title"] for a in ev["added"]]
    assert any("Lecture Move: Dimensional Ladder" == t for t in added_titles)
    assert any("Stepwise Algebra Bridge" == t for t in added_titles)

    with lb_mod._open_lawrence_db(brain.db_path) as conn:
        mh_cnt = conn.execute("SELECT COUNT(*) FROM meta_hypotheses WHERE id LIKE 'mh_ped_%'").fetchone()[0]
        assert mh_cnt >= 1

    prompt = brain.build_lawrence_system_prompt("Teach me orbital velocity")
    assert "Learned Teaching Strategies" in prompt
    assert "Stepwise Algebra Bridge" in prompt

    # Cooldown prevents unnecessary heartbeat Ollama calls once recently synthesized
    monkeypatch.setattr(brain, "_ask_pedagogy_llm", lambda _p: (_ for _ in ()).throw(AssertionError("Ollama cooldown violated")))
    ev_cool = brain.evolve_teaching_methods(use_llm=True, force=False)
    assert ev_cool["ok"] is True

    monkeypatch.setattr(api_server, "_get_lawrence", lambda: brain)
    monkeypatch.setattr(api_server, "_get_textbook", lambda: tb)
    with TestClient(api_server.app) as client:
        r_ped = client.get("/api/lawrence/pedagogy")
        assert r_ped.status_code == 200
        assert any(s["title"] == "Stepwise Algebra Bridge" for s in r_ped.json()["strategies"])

        r_ev = client.post("/api/lawrence/pedagogy/evolve", json={"use_llm": False, "force": False})
        assert r_ev.status_code == 200
        assert r_ev.json()["ok"] is True

        r_aud = client.get("/api/textbook/knowledge-audits")
        assert r_aud.status_code == 200
        assert r_aud.json()["ok"] is True


def test_lawrence_spacetime_questions_routes_and_adaptive_followups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import api_server
    from codebot import static_bug_scan
    import lawrence_brain as lb_mod

    for fname in ("spacetime_frontier.py", "universe_canon.py", "lawrence_brain.py"):
        bugs = static_bug_scan((Path(lb_mod.__file__).parent / fname).read_text(encoding="utf-8"), filename=fname)
        assert bugs == [], f"Static issues in {fname}: {bugs}"

    brain = lb_mod.LawrenceBrain(
        db_path=tmp_path / "lb.db",
        weights_path=tmp_path / "lb.pt",
        science_db=tmp_path / "sci.db",
        codebot_db=tmp_path / "cb.db",
        publish_index=tmp_path / "pub.json",
    )
    st_front = brain.get_spacetime_frontier(limit=25)
    assert st_front["counts"]["OPEN"] >= 8
    assert any("eq_jacobson_clausius" == eq["id"] for eq in st_front["spacetime_equations"])

    # Parallel ScienceBot workers receive distinct spacetime questions cleanly
    d1 = brain.get_science_directive()
    d2 = brain.get_science_directive()
    d3 = brain.get_science_directive()
    assert d1 and d2 and d3
    assert len({d1["id"], d2["id"], d3["id"]}) == 3

    # Answering a spacetime question triggers adaptive follow-up synthesis when queue runs low
    with lb_mod._open_lawrence_db(brain.db_path) as conn:
        conn.execute("UPDATE tensions SET status = 'RESOLVED' WHERE target_bot = 'sciencebot' AND id != ?", (d1["id"],))
    verdict_res = brain.record_organ_verdict(
        tension_id=d1["id"],
        organ="sciencebot",
        verdict="FALSIFIED",
        summary="Stationary PSD null explains phase variance cleanly (HONEST_NULL).",
        empirical_score=42.0,
        verified=False,
        domain="Fabric of Spacetime",
        title=d1["title"],
    )
    assert verdict_res["tension_status"] == "REFUTED"
    after_v = brain.get_spacetime_frontier(limit=30)
    assert after_v["counts"]["OPEN"] >= 1
    assert any("Spacetime Null Refinement" in item["title"] or "Follow-Up" in item["title"] for item in after_v["active_queue"])

    # Custom LLM spacetime generation & FastAPI endpoints
    ask_res = brain.ask_spacetime_questions(
        focus="Causal diamond volume variance",
        limit=2,
        use_llm=True,
        _llm_caller=lambda _p: {
            "questions": [
                {
                    "title": "Spacetime Probe: Discrete Causal Diamond Variance",
                    "domain": "Quantum Gravity & Causal Sets",
                    "target_bot": "sciencebot",
                    "question": "Compare causal-diamond volume variance under boost invariance against Poisson noise.",
                    "hypothesis": "Variance follows exact Lorentz-invariant volume scaling.",
                    "priority": 0.87,
                }
            ]
        },
    )
    assert ask_res["created_count"] >= 1

    monkeypatch.setattr(api_server, "_get_lawrence", lambda: brain)
    with TestClient(api_server.app) as client:
        g_res = client.get("/api/lawrence/spacetime")
        assert g_res.status_code == 200
        assert g_res.json()["ok"] is True

        p_res = client.post(
            "/api/lawrence/spacetime/ask",
            json={"focus": "Horizon entanglement islands", "limit": 2, "use_llm": False},
        )
        assert p_res.status_code == 200
        assert p_res.json()["ok"] is True
        assert p_res.json()["created_count"] >= 1

