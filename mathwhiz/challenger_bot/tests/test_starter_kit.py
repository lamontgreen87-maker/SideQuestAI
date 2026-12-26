"""End-to-end verification tests for the downloadable Challenger Starter Kit."""

from __future__ import annotations

from fastapi.testclient import TestClient

from bot.agent import ChallengerBotAgent
from bot.train_from_scratch import train_starter_network
from bot.verifier_gate import verify_candidates_strict
from ui.local_arena import create_starter_ui_app


def test_starter_training_gate2_and_local_ui() -> None:
    rep = train_starter_network(epochs=30)
    assert rep["val_accuracy"] >= 0.85

    # Gate 2 rejects impossible negative radical traps
    bad = verify_candidates_strict(["sqrt(x + 3) = -2"], [{"x": "1"}])
    assert bad["verdict"] == "REJECTED"
    assert bad["verified"] == []

    agent = ChallengerBotAgent()
    alg = agent.solve_algebra(["sqrt(x + 3) + sqrt(2*x - 1) = 9"])
    assert alg["verdict"] == "VERIFIED"
    assert alg["solutions"] == [{"x": "13"}]

    word = agent.solve_word("What is the remainder when 7^100 is divided by 5?")
    assert word["final_answer"] == "1"

    with TestClient(create_starter_ui_app()) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/local/status").status_code == 200
