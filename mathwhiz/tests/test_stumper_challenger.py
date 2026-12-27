"""Unit tests for the adaptive little-LLM Stumper Challenger + Mentor Bot coaching."""
from pathlib import Path

from math_whiz.memory import ExperienceStore
from math_whiz.stumper_challenger import (
    forge_adaptive_llm_stumpers,
    get_challenger_stats,
    record_challenger_duel_outcome,
    validate_candidate_stumper,
)


def test_validate_candidate_stumper_filters_trivial_and_accepts_traps():
    # Trivial linear equation must be rejected
    assert validate_candidate_stumper(["2*x + 3 = 7"], existing_sigs=set()) is None
    # Broken syntax must be rejected
    assert validate_candidate_stumper(["sqrt(x + = 5"], existing_sigs=set()) is None
    # Real radical extraneous-root trap must pass
    good = validate_candidate_stumper(["sqrt(x + 6) = x"], existing_sigs=set())
    assert good is not None
    assert good["equations"] == ("sqrt(x + 6) = x",)
    # Exact duplicate canonical signature must be rejected
    assert validate_candidate_stumper(["sqrt(x + 6) = x"], existing_sigs={good["canonical_sig"]}) is None


def test_little_challenger_escalates_to_mentor_bot_on_easy_streak_or_failure(tmp_path: Path):
    store = ExperienceStore(tmp_path / "test_mw.db")
    calls = []

    def fake_llm(model, sys_prompt, user_prompt, **kw):
        calls.append(model)
        if "codebot" in model.lower() or "sciencebot" in model.lower():
            return (
                {
                    "advice": "Use rational denominator holes paired with radical domain constraints.",
                    "sample_stumpers": [
                        {
                            "title": "Rational Hole Quadratic",
                            "category": "rational_hole",
                            "equations": ["(x**2 - 9)/(x - 3) = x + 3"],
                        }
                    ],
                },
                model,
            )
        # First call from 1.5B returns only a trivial linear equation to force mentor escalation!
        if len(calls) == 1:
            return ({"stumpers": [{"title": "Too Easy", "category": "linear", "equations": ["2*x = 10"]}]}, model)
        # Second call from 1.5B (after mentor advice) invents real nonlinear stumpers!
        return (
            {
                "stumpers": [
                    {
                        "title": "Nested Radical Extraneous Trap",
                        "category": "radical_trap",
                        "equations": ["sqrt(2*x + 3) - sqrt(x + 1) = 1"],
                    },
                    {
                        "title": "Coupled Nonlinear System",
                        "category": "coupled_system",
                        "equations": ["x**2 + y**2 = 25", "x*y = 12"],
                    },
                ]
            },
            model,
        )

    res = forge_adaptive_llm_stumpers(
        store,
        day_key="2026-12-27",
        count=2,
        tier=4,
        llm_call_fn=fake_llm,
    )
    assert len(res["challenges"]) == 2
    assert res["mentor_consulted"] is True
    assert any("codebot" in c.lower() or "sciencebot" in c.lower() for c in calls)

    # Record easy solves -> easy_streak climbs to 2
    src = res["challenges"][0]["source"]
    record_challenger_duel_outcome(store, source=src, ser5_solved=True, ser5_cycles=1)
    st = record_challenger_duel_outcome(store, source=src, ser5_solved=True, ser5_cycles=2)
    assert st["easy_streak"] == 2

    # Record a stumper hit -> easy_streak resets to 0 and stumped_ser5 increments
    st2 = record_challenger_duel_outcome(store, source=src, ser5_solved=False, ser5_cycles=8)
    assert st2["easy_streak"] == 0
    assert st2["stumped_ser5"] == 1
    assert get_challenger_stats(store)["total_forged"] == 2
