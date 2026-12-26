"""Tests for League deterministic trace replay, adversarial Critic debate, and FastAPI Web UI."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from math_whiz.investigator import ScientificInvestigator
from math_whiz.league import (
    SubmissionPacket,
    current_day_key,
    ensure_daily_challenges,
    ingest_winning_traces_for_sleep,
    judge_challenge_debate,
    packet_from_report,
    replay_and_verify_submission,
    run_daily_league_round,
    submit_to_league,
)
from math_whiz.memory import ExperienceStore
from math_whiz.web import create_app


def test_deterministic_replay_accepts_valid_and_rejects_forged_trace(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "replay.db")
    inv = ScientificInvestigator(store=store)
    rep = inv.investigate("(x + 1/x)**2 - 5*(x + 1/x) + 6 = 0", record_memory=False)
    pkt = packet_from_report(
        bot_id="test-bot",
        display_name="Test Bot",
        specialty="All",
        day_key=current_day_key(),
        report=rep,
    )
    replay = replay_and_verify_submission(pkt)
    assert replay.replay_ok
    assert len(replay.verified_solutions) == 3
    assert replay.exact_symbolic_count == 3

    # Tamper with the trace by injecting an illegal substitution
    forged_pkt = SubmissionPacket(
        bot_id="cheater",
        display_name="Cheater",
        specialty="Fake",
        day_key=current_day_key(),
        equations=("(x + 1/x)**2 - 5*(x + 1/x) + 6 = 0",),
        verdict="VERIFIED",
        solutions=[{"x": "999"}],
        cycles_used=1,
        trace_steps=[
            {
                "cycle": 1,
                "branch_id": 0,
                "move_type": "substitute_subtree",
                "move_params": {"subexpr": "sin(99*x)"},
                "move_target": "fake move",
                "experiment_ok": True,
            }
        ],
    )
    bad_replay = replay_and_verify_submission(forged_pkt)
    assert not bad_replay.replay_ok


def test_adversarial_critic_downgrades_partial_submission(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "critic.db")
    dkey = current_day_key()
    ch_id = store.upsert_daily_challenge(
        day_key=dkey,
        canonical_sig="Eq(VAR_0**2 - 1, 0)",
        equations=("x**2 - 1 = 0",),
        source="test",
        title="Two-root check",
    )

    # Bot A claims VERIFIED after finding only x = 1 via a factored single branch
    sub_a = SubmissionPacket(
        bot_id="partial-bot",
        display_name="Partial Bot",
        specialty="Lazy",
        day_key=dkey,
        equations=("x**2 - 1 = 0",),
        verdict="VERIFIED",
        solutions=[{"x": "1"}],
        cycles_used=1,
        trace_steps=[
            {
                "cycle": 1,
                "branch_id": 0,
                "move_type": "factor_split",
                "move_params": {"eq_index": 0},
                "move_target": "factor eq[0]",
                "produced_branch_ids": [1, 2],
                "experiment_ok": True,
            },
            {
                "cycle": 2,
                "branch_id": 1,
                "move_type": "sympy_solve_direct",
                "move_params": {},
                "move_target": "solve only branch 1",
                "experiment_ok": True,
            },
        ],
        challenge_id=ch_id,
    )
    # Bot B solves the full equation and finds BOTH x = 1 and x = -1
    inv = ScientificInvestigator(store=store)
    rep_b = inv.investigate("x**2 - 1 = 0", record_memory=False)
    sub_b = packet_from_report(
        bot_id="complete-bot",
        display_name="Complete Bot",
        specialty="Thorough",
        day_key=dkey,
        report=rep_b,
        challenge_id=ch_id,
    )

    submit_to_league(store, sub_a)
    submit_to_league(store, sub_b)
    ruling = judge_challenge_debate(store, ch_id)

    assert ruling["winner_bot_id"] == "complete-bot"
    subs_by_id = {s["bot_id"]: s for s in ruling["submissions"]}
    assert subs_by_id["partial-bot"]["critic_downgraded"] is True
    assert subs_by_id["partial-bot"]["verdict"] == "PARTIAL"
    assert any("CRITIC CHALLENGE" in arg for arg in ruling["arguments"])


def test_league_round_ingestion_and_web_api_endpoints(tmp_path: Path) -> None:
    db_file = tmp_path / "web_league.db"
    ckpt_dir = tmp_path / "ckpts"
    store = ExperienceStore(db_file)
    dkey = current_day_key()
    ensure_daily_challenges(store, day_key=dkey, count=3, seed=7)

    rulings = run_daily_league_round(store, day_key=dkey, challenge_count=3, max_cycles=10)
    assert len(rulings) == 3

    ing = ingest_winning_traces_for_sleep(store, day_key=dkey)
    assert ing["ingested_patterns"] >= 1
    assert ing["ingested_traces"] >= 1

    app = create_app(
        db_path=db_file,
        checkpoints_dir=ckpt_dir,
        auth_token="secret123",
        start_engine=False,
    )
    client = TestClient(app)

    # Read endpoints and HTML UI render cleanly
    html_res = client.get("/")
    assert html_res.status_code == 200
    assert "Math Whiz Arena" in html_res.text

    daily_res = client.get("/api/league/daily")
    assert daily_res.status_code == 200
    assert len(daily_res.json()["challenges"]) == 3

    lb_res = client.get("/api/league/leaderboard")
    assert lb_res.status_code == 200
    assert len(lb_res.json()["bots"]) == 4

    # Protected POST rejects missing token and accepts valid bearer token
    unauth = client.post("/api/solve", json={"equation": "x**2 - 9 = 0"})
    assert unauth.status_code == 401

    auth = client.post(
        "/api/solve",
        headers={"Authorization": "Bearer secret123"},
        json={"equation": "sqrt(x + 3) + sqrt(2*x - 1) = 7"},
    )
    assert auth.status_code == 200
    assert auth.json()["verdict"] == "VERIFIED"

    headers = {"Authorization": "Bearer secret123"}

    # Look for Equations (hunt without solving yet) -> Work on Equations
    hunt_only = client.post("/api/hunt", headers=headers, json={"count": 2, "investigate_limit": 0})
    assert hunt_only.status_code == 200
    assert hunt_only.json()["hunted_count"] == 2
    assert hunt_only.json()["investigated"] == []

    work_res = client.post("/api/work", headers=headers, json={"limit": 2, "max_cycles": 10})
    assert work_res.status_code == 200
    assert len(work_res.json()["worked"]) >= 1

    # Two-level Swarm Sync: Think Only vs Think + Answer
    sync_think = client.post("/api/swarm/sync", headers=headers, json={"mode": "think"})
    assert sync_think.status_code == 200
    assert sync_think.json()["mode"] == "think"
    assert sync_think.json()["ingested_traces"] >= 1
    assert sync_think.json()["synced_answers"] == 0

    sync_full = client.post("/api/swarm/sync", headers=headers, json={"mode": "full"})
    assert sync_full.status_code == 200
    assert sync_full.json()["mode"] == "full"
    assert sync_full.json()["synced_answers"] >= 1

    # Swarm Equations Lookup & Download This Equation / Download All
    lookup = client.get("/api/swarm/equations?q=Radical")
    assert lookup.status_code == 200
    assert len(lookup.json()["equations"]) >= 1
    cid = lookup.json()["equations"][0]["challenge_id"]

    dl_one = client.post("/api/swarm/download", headers=headers, json={"challenge_id": cid})
    assert dl_one.status_code == 200
    assert dl_one.json()["challenge_id"] == cid

    dl_all = client.post("/api/swarm/download-all", headers=headers, json={})
    assert dl_all.status_code == 200
    assert "downloaded_count" in dl_all.json()

    # Fine-tune endpoint updates last_lesson_at and consumes unlearned traces
    ft = client.post(
        "/api/finetune",
        headers=headers,
        json={"epochs": 2, "lr": 0.001, "require_gatekeeper": False, "min_samples": 4},
    )
    assert ft.status_code == 200
    assert ft.json()["trained"] is True

    st = client.get("/api/status").json()
    assert st["last_lesson_at"] is not None
    assert st["unlearned_traces"] == 0
    assert "learning_breakdown" in st

    # Brainstorm endpoint
    bs = client.post(
        "/api/brainstorm",
        headers=headers,
        json={"count": 2, "max_cycles": 8, "auto_finetune": False},
    )
    assert bs.status_code == 200
    assert bs.json()["invented_count"] == 2
    assert len(bs.json()["items"]) == 2

    # Physics endpoint
    phys = client.post(
        "/api/physics",
        headers=headers,
        json={"count": 3, "max_cycles": 12, "auto_finetune": False},
    )
    assert phys.status_code == 200
    assert phys.json()["count"] == 3
    assert phys.json()["verified_count"] >= 2
