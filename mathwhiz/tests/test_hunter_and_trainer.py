"""Tests for Equation Hunter, PyTorch MathBrain, and Sleep Gatekeeper self-tuning."""

from __future__ import annotations

from pathlib import Path

from math_whiz.hunter import EquationHunter, run_brainstorm_session
from math_whiz.investigator import ScientificInvestigator
from math_whiz.memory import ExperienceStore
from math_whiz.model import FourMindBrain, MainNet, MathBrain, MathWhizNet, TriMindBrain, WhomNet, WhyNet
from math_whiz.physics import run_physics_session
from math_whiz.sandbox import create_initial_state, equations_from_strs
from math_whiz.state import DEBATE_HISTORY_DIM, EXPERIENCE_FEATURE_DIM, DebateLedger, Verdict
from math_whiz.tokenizer import encode_equations
from math_whiz.trainer import run_sleep_cycle


def test_hunter_forges_and_persists_challenges(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "hunt.db")
    hunter = EquationHunter(store=store, seed=123)
    hunter.seed_curated_corpus()
    forged = hunter.hunt(target_count=4, prefer_stumpers=True, max_attempts=20)
    assert len(forged) == 4
    stats = store.get_stats()
    assert stats["total_problems"] >= 16


def test_math_brain_forward_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    net = MathWhizNet(d_model=64, nhead=4, num_layers=2, dim_feedforward=128)
    brain = MathBrain(net=net)
    eqs = equations_from_strs(create_initial_state("exp(2*x) - 5*exp(x) + 6 = 0").active_eq_strs)
    tokens = encode_equations(eqs)
    scores, val, abstain = brain.score_candidates(
        tokens,
        [0, 6],
        [[0.0] * 14, [0.1] * 14],
    )
    assert len(scores) == 2
    assert 0.0 <= val <= 1.0
    assert 0.0 <= abstain <= 1.0

    ckpt = brain.save(tmp_path / "brain.pt")
    loaded = MathBrain.load(ckpt)
    scores2, val2, _ = loaded.score_candidates(tokens, [0, 6], [[0.0] * 14, [0.1] * 14])
    assert abs(val - val2) < 1e-6
    assert abs(scores[0] - scores2[0]) < 1e-6


def test_sleep_cycle_trains_and_runs_gatekeeper(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "sleep.db")
    inv = ScientificInvestigator(store=store)

    # Seed verified experience + trap lessons
    seed_problems = [
        ("sqrt(x + 3) + sqrt(2*x - 1) = 7",),
        ("sqrt(x + 2) + 4 = 1",),
        ("(x + 1/x)**2 - 5*(x + 1/x) + 6 = 0",),
        ("exp(2*x) - 5*exp(x) + 6 = 0",),
        ("log(x)**2 - 3*log(x) + 2 = 0",),
        ("x + y = 7", "y + z = 9", "x*z - 2*y = 6"),
    ]
    for eqs in seed_problems:
        rep = inv.investigate(eqs, record_memory=True)
        assert rep.verdict in (Verdict.VERIFIED, Verdict.REJECTED)

    small_arena = (
        ("sqrt(x + 3) + sqrt(2*x - 1) = 7",),
        ("(x + 1/x)**2 - 5*(x + 1/x) + 6 = 0",),
        ("exp(2*x) - 5*exp(x) + 6 = 0",),
    )
    progress_events: list[dict[str, object]] = []
    sleep_rep = run_sleep_cycle(
        store,
        checkpoint_dir=tmp_path / "ckpts",
        epochs=4,
        min_samples=4,
        arena_problems=small_arena,
        progress_cb=progress_events.append,
    )
    assert sleep_rep.trained
    assert sleep_rep.positive_count >= 3
    assert sleep_rep.new_eval is not None
    assert sleep_rep.old_eval is not None
    assert sleep_rep.checkpoint_path is not None
    stages = {str(e["stage"]) for e in progress_events}
    assert {"preparing", "baseline_eval", "training", "gatekeeper_eval", "done"} <= stages
    assert progress_events[-1]["percent"] == 100.0
    assert any("4-Mind Debate" in str(e["label"]) for e in progress_events if e["stage"] == "training")
    loaded_four = FourMindBrain.load(sleep_rep.checkpoint_path)
    assert loaded_four.param_count() > 0


def test_tri_mind_debate_roundtrip_and_investigator_transcript(tmp_path: Path) -> None:
    what_net = MathWhizNet(d_model=64, nhead=4, num_layers=2, dim_feedforward=128)
    whom_net = WhomNet(d_whom=32, nhead=4, num_layers=1, dim_feedforward=64)
    why_net = WhyNet(d_what=64, d_whom=32, d_why=48)
    main_net = MainNet(d_what=64, d_whom=32, d_why=48, d_main=48, nhead=4)
    four = FourMindBrain(what_net=what_net, whom_net=whom_net, why_net=why_net, main_net=main_net)

    eqs = equations_from_strs(create_initial_state("exp(2*x) - 5*exp(x) + 6 = 0").active_eq_strs)
    tokens = encode_equations(eqs)
    exp_vec = [0.25] * EXPERIENCE_FEATURE_DIM
    ledger = DebateLedger(rounds=2, mean_triad_conflict=0.31, last_triad_conflict=0.25)
    out = four.debate_candidates(
        tokens,
        [0, 6],
        [[0.0] * 14, [0.1] * 14],
        exp_vec,
        ledger.to_vector(),
    )
    assert len(out.scores) == 2
    assert len(out.self_probs) == 2
    assert len(out.debate_probs) == 2
    assert len(out.what_probs) == 2
    assert len(out.whom_probs) == 2
    assert len(out.why_probs) == 2
    assert len(out.main_probs) == 2
    assert abs(sum(out.trust_weights) - 1.0) < 1e-4
    assert abs(sum(out.dual_weights) - 1.0) < 1e-4

    ckpt = four.save(tmp_path / "four_mind.pt")
    loaded = FourMindBrain.load(ckpt)
    out2 = loaded.debate_candidates(tokens, [0, 6], [[0.0] * 14, [0.1] * 14], exp_vec, ledger.to_vector())
    assert abs(out.scores[0] - out2.scores[0]) < 1e-6
    assert abs(out.self_probs[0] - out2.self_probs[0]) < 1e-6
    assert abs(out.main_probs[0] - out2.main_probs[0]) < 1e-6
    assert abs(out.dual_weights[0] - out2.dual_weights[0]) < 1e-6
    assert abs(out.trust_weights[2] - out2.trust_weights[2]) < 1e-6

    # Legacy single-mind checkpoint upgrades smoothly into FourMindBrain
    legacy = MathBrain(net=what_net)
    legacy_ckpt = legacy.save(tmp_path / "legacy.pt")
    upgraded = FourMindBrain.load(legacy_ckpt)
    assert upgraded.what_net.d_model == 64

    # Live investigation produces [SELF]/[WHAT]/[WHOM]/[WHY]/[COMPARE] transcript, tracks rounds, & saves vectors
    store = ExperienceStore(tmp_path / "four.db")
    inv = ScientificInvestigator(store=store, brain=four)
    rep = inv.investigate("sqrt(x + 3) + sqrt(2*x - 1) = 7", record_memory=True)
    assert rep.verdict == Verdict.VERIFIED
    assert len(rep.steps) >= 2
    notes = rep.steps[0].debate_notes
    assert len(notes) == 5
    assert notes[0].startswith("[SELF]")
    assert notes[1].startswith("[WHAT]")
    assert notes[2].startswith("[WHOM]")
    assert notes[3].startswith("[WHY]")
    assert notes[4].startswith("[COMPARE]")
    assert "(#1," in notes[4]
    assert "(#2," in rep.steps[1].debate_notes[4]
    assert ("Decided " in notes[4]) or ("Heuristic override ->" in notes[4])
    assert isinstance(out.neural_top_idx, int)
    samples = store.load_training_samples(limit=25)
    assert samples
    assert len(samples[0].exp_features) == EXPERIENCE_FEATURE_DIM
    assert len(samples[0].debate_history) == DEBATE_HISTORY_DIM
    assert any(s.step_group_id for s in samples)

    # Stratified sampler never starves negatives even when anchors exceed limit
    anchor_store = ExperienceStore(tmp_path / "anchors.db")
    for idx in range(15):
        anchor_store.add_training_trace(
            tokens=[1, 2, 3],
            move_type="isolate_and_square",
            features=[0.2] * 14,
            label=1.0,
            value_target=1.0,
            is_anchor=True,
        )
    for idx in range(4):
        anchor_store.add_training_trace(
            tokens=[1, 2, 4],
            move_type="clear_denominators",
            features=[0.0] * 14,
            label=0.0,
            value_target=0.0,
            is_anchor=False,
        )
    strat = anchor_store.load_training_samples(limit=10)
    assert any(s.label < 0.5 for s in strat)
    assert any(s.label >= 0.5 for s in strat)


def test_brainstorm_mode_invents_and_attempts_stumpers(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "bs.db")
    res = run_brainstorm_session(
        store,
        count=3,
        max_cycles=10,
        auto_finetune=False,
        seed=99,
    )
    assert res["invented_count"] == 3
    assert res["drafts_tested"] >= 3
    assert len(res["items"]) == 3
    assert store.get_stats()["total_problems"] >= 3


def test_physics_mode_solves_and_filters_unphysical_roots(tmp_path: Path) -> None:
    store = ExperienceStore(tmp_path / "phys.db")
    res = run_physics_session(store, count=4, max_cycles=12, seed=42)
    assert res["count"] == 4
    assert res["verified_count"] >= 3
    for item in res["items"]:
        if item["verdict"] == "VERIFIED":
            for sol in item["solutions"]:
                # Check physical positivity holds on solved numeric/symbolic values
                for val in sol.values():
                    assert float(__import__("sympy").sympify(val).evalf()) > 0


def test_step2_pattern_curriculum_and_subgoal_anchors(tmp_path: Path) -> None:
    import random
    import sympy as sp
    import torch
    from math_whiz.hunter import _forge_hidden_substitution, _forge_radical_chain
    from math_whiz.model import MathWhizNet, SubgoalDecoder
    from math_whiz.trainer import _build_pattern_subgoal_anchors, _load_subgoal_training_pairs
    from math_whiz.tokenizer import PAD_ID, decode_subexpr_tokens

    rng = random.Random(2026)
    for _ in range(15):
        eq_sub = _forge_hidden_substitution(rng, tier=4)
        st = create_initial_state(eq_sub)
        assert st.active_vars
        eq_rad = _forge_radical_chain(rng, tier=4)
        st_rad = create_initial_state(eq_rad)
        assert st_rad.active_vars

    anchors = _build_pattern_subgoal_anchors(limit=16)
    assert len(anchors) >= 8
    store = ExperienceStore(tmp_path / "subgoal.db")
    pairs = _load_subgoal_training_pairs(store, limit=32)
    assert len(pairs) >= 8

    # Check decoded subgoal targets match valid AST expressions
    sample_eqs = equations_from_strs(
        create_initial_state("(x + 2/x)/(x + 1 + 2/x) + sqrt(2*x + 5 + 4/x) - 65/11 = 0").active_eq_strs
    )
    decoded = decode_subexpr_tokens(anchors[0][1], [sp.Eq(sp.Symbol("x") + 2 / sp.Symbol("x"), 0)])
    assert decoded is not None and sample_eqs

    what = MathWhizNet(d_model=64, nhead=4, num_layers=1, dim_feedforward=128)
    sub = SubgoalDecoder(d_what=64, d_hidden=48)
    opt = torch.optim.AdamW(sub.parameters(), lr=5e-3)
    max_s = max(len(s) for s, _ in pairs[:12])
    max_t = max(len(t) for _, t in pairs[:12])
    src_t = torch.tensor([s + [PAD_ID] * (max_s - len(s)) for s, _ in pairs[:12]], dtype=torch.long)
    tgt_t = torch.tensor([t + [PAD_ID] * (max_t - len(t)) for _, t in pairs[:12]], dtype=torch.long)
    losses: list[float] = []
    with torch.no_grad():
        enc = what.encode_state(src_t)
    for _ in range(6):
        opt.zero_grad()
        logits = sub(enc, tgt_t[:, :-1])
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            tgt_t[:, 1:].reshape(-1),
            ignore_index=PAD_ID,
        )
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]


def test_preserves_safety_handles_false_rejected_solvables() -> None:
    from math_whiz.trainer import (
        ARENA_BENCHMARK,
        ARENA_HARD_BENCHMARK,
        ArenaEvaluation,
        _preserves_safety,
    )

    # 13 solved + 3 traps (1 false-rejected solvable) -> 14 solved + 2 true traps must pass
    old_16 = ArenaEvaluation(solved_verified=13, rejected_traps_caught=3, total_problems=16, total_cycles=140, score=14.581)
    new_16 = ArenaEvaluation(solved_verified=14, rejected_traps_caught=2, total_problems=16, total_cycles=135, score=15.083)
    assert _preserves_safety(old_16, new_16, ARENA_BENCHMARK, known_trap_count=2)

    # Dropping a true trap when an inconclusive problem was solved must still fail
    old_inc = ArenaEvaluation(solved_verified=13, rejected_traps_caught=2, total_problems=16, total_cycles=150, score=14.080)
    new_drop = ArenaEvaluation(solved_verified=14, rejected_traps_caught=1, total_problems=16, total_cycles=150, score=14.580)
    assert not _preserves_safety(old_inc, new_drop, ARENA_BENCHMARK, known_trap_count=2)

    # Losing a rejection without solving it must still fail
    new_reg = ArenaEvaluation(solved_verified=13, rejected_traps_caught=2, total_problems=16, total_cycles=150, score=14.080)
    assert not _preserves_safety(old_16, new_reg, ARENA_BENCHMARK, known_trap_count=2)

    # Hard suite (4 solvable + 2 true traps): 3+3 -> 4+2 passes, 3+2 -> 4+1 fails
    hard_old = ArenaEvaluation(solved_verified=3, rejected_traps_caught=3, total_problems=6, total_cycles=40, score=4.55)
    hard_new = ArenaEvaluation(solved_verified=4, rejected_traps_caught=2, total_problems=6, total_cycles=38, score=5.06)
    assert _preserves_safety(hard_old, hard_new, ARENA_HARD_BENCHMARK, known_trap_count=2)
    hard_old_inc = ArenaEvaluation(solved_verified=3, rejected_traps_caught=2, total_problems=6, total_cycles=40, score=4.05)
    hard_drop = ArenaEvaluation(solved_verified=4, rejected_traps_caught=1, total_problems=6, total_cycles=40, score=4.55)
    assert not _preserves_safety(hard_old_inc, hard_drop, ARENA_HARD_BENCHMARK, known_trap_count=2)


def test_gatekeeper_promotes_when_false_rejected_solvable_turns_verified(tmp_path: Path, monkeypatch) -> None:
    import math_whiz.trainer as trainer_mod
    from math_whiz.trainer import (
        ARENA_BENCHMARK,
        ARENA_HARD_BENCHMARK,
        ArenaEvaluation,
        MultiRungEvaluation,
    )

    store = ExperienceStore(tmp_path / "gatekeeper_fix.db")
    inv = ScientificInvestigator(store=store)
    for eqs in (
        ("sqrt(x + 3) + sqrt(2*x - 1) = 7",),
        ("sqrt(x + 2) + 4 = 1",),
        ("exp(2*x) - 5*exp(x) + 6 = 0",),
    ):
        inv.investigate(eqs, record_memory=True)

    dummy_multi = MultiRungEvaluation(
        r2_proved=5,
        r2_refuted=1,
        r2_total=6,
        r2_cycles=12,
        r3_proved=5,
        r3_refuted=1,
        r3_total=6,
        r3_lean4=5,
        r3_lean_attempts=6,
        r3_lean_first_try_rate=1.0,
        r3_neural_winner_rate=1.0,
        combined_score=12.0,
    )
    monkeypatch.setattr(trainer_mod, "evaluate_multi_rung_arena", lambda *a, **kw: dummy_multi)

    def make_seq_eval(seq: list[ArenaEvaluation]):
        idx = {"n": 0}

        def _fake(st, brain, problems=ARENA_BENCHMARK, **kwargs):
            val = seq[idx["n"]]
            idx["n"] += 1
            return val

        return _fake

    # Case 1: old champion 13/16 solved + 3 traps (1 false-rejected solvable) -> 14/16 solved + 2 traps must promote
    monkeypatch.setattr(
        trainer_mod,
        "evaluate_brain_on_arena",
        make_seq_eval([
            ArenaEvaluation(13, 3, 16, 140, 14.581),
            ArenaEvaluation(3, 3, 6, 40, 4.550),
            ArenaEvaluation(14, 2, 16, 138, 15.080),
            ArenaEvaluation(14, 2, 16, 135, 15.083),
            ArenaEvaluation(4, 2, 6, 36, 5.060),
            ArenaEvaluation(4, 2, 6, 36, 5.060),
        ]),
    )
    rep_ok = run_sleep_cycle(
        store,
        checkpoint_dir=tmp_path / "ckpts_ok",
        epochs=1,
        min_samples=2,
        arena_problems=ARENA_BENCHMARK,
        run_lean4=False,
        evaluate_tiers=False,
    )
    assert rep_ok.promoted is True
    assert rep_ok.new_eval is not None and rep_ok.new_eval.solved_verified == 14

    # Case 2: old had 13 solved + 2 traps (1 inconclusive), new drops a true trap (14+1) -> must reject
    monkeypatch.setattr(
        trainer_mod,
        "evaluate_brain_on_arena",
        make_seq_eval([
            ArenaEvaluation(13, 2, 16, 140, 14.080),
            ArenaEvaluation(3, 2, 6, 40, 4.050),
            ArenaEvaluation(14, 1, 16, 138, 14.580),
            ArenaEvaluation(14, 1, 16, 138, 14.580),
            ArenaEvaluation(4, 2, 6, 36, 5.060),
            ArenaEvaluation(4, 2, 6, 36, 5.060),
        ]),
    )
    rep_reject = run_sleep_cycle(
        store,
        checkpoint_dir=tmp_path / "ckpts_reject",
        epochs=1,
        min_samples=2,
        arena_problems=ARENA_BENCHMARK,
        run_lean4=False,
        evaluate_tiers=False,
    )
    assert rep_reject.promoted is False
    assert len(ARENA_HARD_BENCHMARK) == 6
