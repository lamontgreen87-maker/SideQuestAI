"""Sleep Self-Tuning Trainer & Gatekeeper Arena.

Runs periodic fine-tuning exclusively on Gate-2 verified traces, dead-end prunes,
caught extraneous traps, and replay anchors, then evaluates New Brain vs Old Brain
on a held-out math arena before allowing promotion.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import sympy as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_whiz.investigator import (
    BrainScorer,
    EvidenceHeuristicScorer,
    ScientificInvestigator,
)
from math_whiz.memory import ExperienceStore, TrainingSample
from math_whiz.model import (
    FourMindBrain,
    MainNet,
    MathBrain,
    MathWhizNet,
    SubgoalDecoder,
    WhomNet,
    WhyNet,
    build_main_triad_tensor,
    build_why_tension_tensor,
)
from math_whiz.sandbox import MOVE_TYPE_TO_ID, equations_from_strs, find_nontrivial_subexprs
from math_whiz.state import Verdict
from math_whiz.tokenizer import PAD_ID, encode_equations, encode_subexpr_tokens

# Held-out Gatekeeper benchmark suite: never duplicates random hunt output directly
ARENA_BENCHMARK: tuple[tuple[str, ...], ...] = (
    ("sqrt(x + 3) + sqrt(2*x - 1) = 7",),
    ("sqrt(x + sqrt(x + 11)) = 5",),
    ("sqrt(x + 2) + 4 = 1",),  # Trap: no real solution (squaring creates fake root)
    ("(x + 1/x)**2 - 5*(x + 1/x) + 6 = 0",),
    ("x**2 + 1/x**2 - 3*(x + 1/x) + 2 = 0",),
    ("exp(2*x) - 5*exp(x) + 6 = 0",),
    ("log(x)**2 - 3*log(x) + 2 = 0",),
    ("exp(x) + x - 5 = 0",),
    ("cos(x) - x/2 = 0",),
    ("x + y = 7", "y + z = 9", "x*z - 2*y = 6"),
    ("a + b = 5", "b + c = 7", "c + d = 9", "a*d - b = 1"),
    ("(x/(x - 1))**2 - 3*(x/(x - 1)) + 2 = 0",),
    ("Eq(sqrt(exp(x) + 7) + log(exp(x) + 10) - 5, 0)",),
    ("Eq(sqrt(sqrt(2*x + 3) + 4) + log(sqrt(2*x + 3) + 7) - 5, 0)",),
    ("Eq(x - 5*sqrt(x + 3 + 2/(x + 2/x) + 2/x) + 7 + 2/(x + 2/x) + 2/x, 0)",),
    ("sqrt(x + 3) + sqrt(sqrt(x + 3) + 4) + 4 = 0",),  # Hard trap stumping heuristic alone
)

# Tier-6 Hard Frontier suite: deeper multi-hop substitution, 4-var systems, radical-exponential gaps & domain traps
ARENA_HARD_BENCHMARK: tuple[tuple[str, ...], ...] = (
    ("sqrt(x + 2/x + 3) + sqrt(3*(x + 2/x) - 2) = 7",),
    ("log(x + 3/x)**2 - 3*log(x + 3/x) + 2 = 0",),
    ("sqrt(x + 1/x + 1) + sqrt(x + 1/x + 6) = 1",),  # Trap: real domain / positivity obstruction
    ("a + b = 7", "b + c = 9", "c + d = 11", "a*c - b*d = -23"),
    ("3*x + exp(2*sqrt(x + 6)) + 12 = 0",),  # Unsolved depth-4 radical-exp mission requiring inner root sub
    ("log(sqrt(x**2 + 4) + 1) + sqrt(x**2 + 9) - 2 = 0",),  # Trap: strict lower bound > 0
)

# Held-out Rung 2 continuous theorem + counterexample arena (distinct from curated_theorem_bank)
ARENA_RUNG2_SPECS: tuple[tuple[str, str, str, str, dict[str, str]], ...] = (
    ("Weighted Ratio", "Scaled Ratio Sum", "3*x/y + 3*y/x", "6", {"x": "positive", "y": "positive"}),
    ("AM-GM", "Shifted Reciprocal 4", "x + 4/(x - 1)", "5", {"x": "gt1"}),
    ("SOS Discovery", "Obscured Quadratic Gap", "5*x**2 - 4*x*y + y**2 + 2*(y - z)**2", "0", {"x": "real", "y": "real", "z": "real"}),
    ("Analytic Bounds", "Scaled Exp2 Envelope", "exp(2*x)", "1 + 2*x + 2*x**2", {"x": "nonnegative"}),
    ("Analytic Bounds", "Scaled Cos2 Envelope", "cos(2*x)", "1 - 2*x**2", {"x": "nonnegative"}),
    ("Trap Conjecture", "Near-Miss Cubic Trap", "x**3 - 3*x + 1.85", "0", {"x": "positive"}),
)

# Held-out Rung 3 NT/Induction/Diophantine + Lean 4 arena (distinct from curated_rung3_bank)
ARENA_RUNG3_SPECS: tuple[tuple[str, str, str, dict[str, Any]], ...] = (
    ("Modular Arithmetic", "Consecutive Trio Mod 6", "congruence", {"expr": "n*(n + 1)*(n + 2)", "modulus": 6}),
    ("Induction", "Sum of Odd Naturals", "induction_sum", {"term_expr": "2*i + 1", "lhs_factor": 1, "closed_rhs": "(n + 1)**2"}),
    ("Divisibility Induction", "Base-9 Minus 1 Mod 8", "induction_pow_mod", {"base": 9, "const_offset": -1, "modulus": 8}),
    ("Discrete Bounds", "Exponential 3^n >= 2n + 1", "induction_ineq", {"base": 3, "poly_rhs": "2*n + 1", "min_n": 0}),
    ("Diophantine", "Quadratic Sum Mod 3 Obstruction", "diophantine_mod", {"lhs_expr": "3*x**2 + 3*y**2", "rhs_int": 2, "vars": ["x", "y"]}),
    ("Trap Conjecture", "False Base-5 Mod 4 Trap", "induction_pow_mod", {"base": 5, "const_offset": -2, "modulus": 4}),
)


@dataclass(frozen=True)
class ArenaEvaluation:
    """Result of evaluating a BrainScorer across the held-out Arena benchmark."""

    solved_verified: int
    rejected_traps_caught: int
    total_problems: int
    total_cycles: int
    score: float


@dataclass(frozen=True)
class MultiRungEvaluation:
    """Held-out Rung 2 + Rung 3 (+ Lean 4 tactic precision) evaluation summary."""

    r2_proved: int
    r2_refuted: int
    r2_total: int
    r2_cycles: int
    r3_proved: int
    r3_refuted: int
    r3_total: int
    r3_lean4: int
    r3_lean_attempts: int
    r3_lean_first_try_rate: float
    r3_neural_winner_rate: float
    combined_score: float


@dataclass(frozen=True)
class TieredMasteryReport:
    """Held-out Pass/Fail evaluation at each rung's currently unlocked difficulty tier."""

    r1_tier: int
    r2_tier: int
    r3_tier: int
    r1_passed: int
    r1_total: int
    r1_pure_passed: int
    r2_passed: int
    r2_total: int
    r3_passed: int
    r3_total: int
    r1_pass_rate: float
    r1_pure_pass_rate: float
    r2_pass_rate: float
    r3_pass_rate: float
    r3_lean_first_try_rate: float
    combined_rate: float


@dataclass(frozen=True)
class SleepReport:
    """Outcome of one Sleep fine-tuning & Arena Gatekeeper cycle."""

    trained: bool
    reason: str
    sample_count: int
    positive_count: int
    negative_count: int
    epochs: int
    final_loss: float | None
    old_eval: ArenaEvaluation | None
    new_eval: ArenaEvaluation | None
    promoted: bool
    checkpoint_path: str | None
    pure_nn_eval: ArenaEvaluation | None = None
    multi_rung_eval: MultiRungEvaluation | None = None
    tiered_eval: TieredMasteryReport | None = None


def _min_required_traps(
    old_eval: ArenaEvaluation,
    new_eval: ArenaEvaluation,
    problems: Sequence[tuple[str, ...]],
    known_trap_count: int | None = None,
) -> int:
    """Minimum trap rejections to retain without blocking false-rejected solvable gains."""
    old_traps = int(old_eval.rejected_traps_caught)
    if new_eval.solved_verified <= old_eval.solved_verified:
        return old_traps
    remaining_slots = max(0, len(problems) - int(new_eval.solved_verified))
    cap = remaining_slots if known_trap_count is None else min(remaining_slots, max(0, int(known_trap_count)))
    return min(old_traps, cap)


def _preserves_safety(
    old_eval: ArenaEvaluation,
    new_eval: ArenaEvaluation,
    problems: Sequence[tuple[str, ...]],
    known_trap_count: int | None = None,
) -> bool:
    """Check non-regression on verified solves, true traps, and combined accuracy."""
    if new_eval.solved_verified < old_eval.solved_verified:
        return False
    min_traps = _min_required_traps(
        old_eval,
        new_eval,
        problems,
        known_trap_count=known_trap_count,
    )
    old_total = int(old_eval.solved_verified + old_eval.rejected_traps_caught)
    new_total = int(new_eval.solved_verified + new_eval.rejected_traps_caught)
    return new_eval.rejected_traps_caught >= min_traps and new_total >= old_total


def evaluate_brain_on_arena(
    store: ExperienceStore,
    brain: BrainScorer,
    problems: Sequence[tuple[str, ...]] = ARENA_BENCHMARK,
    *,
    max_cycles: int = 12,
    progress_cb: Callable[[int, int], None] | None = None,
) -> ArenaEvaluation:
    """Benchmark a BrainScorer without mutating ExperienceStore."""
    inv = ScientificInvestigator(store=store, brain=brain)
    verified = 0
    traps_caught = 0
    total_cycles = 0

    total_problems = len(problems)
    for idx, eqs in enumerate(problems, start=1):
        report = inv.investigate(eqs, max_cycles=max_cycles, record_memory=False)
        total_cycles += report.cycles_used
        if report.verdict == Verdict.VERIFIED:
            verified += 1
        elif report.verdict == Verdict.REJECTED:
            # Correctly catching an impossible/extraneous equation without bluffing earns credit
            traps_caught += 1
        if progress_cb is not None:
            progress_cb(idx, total_problems)

    # Score prioritizes verified solves, then trap rejection, then cycle efficiency
    efficiency = max(0.0, 1.0 - (total_cycles / max(1, len(problems) * max_cycles)))
    score = float(verified) * 1.0 + float(traps_caught) * 0.5 + 0.1 * efficiency
    return ArenaEvaluation(
        solved_verified=verified,
        rejected_traps_caught=traps_caught,
        total_problems=len(problems),
        total_cycles=total_cycles,
        score=score,
    )


def _as_pure_nn_brain(brain: BrainScorer) -> BrainScorer:
    """Clone brain with neural_blend=1.0 (zero heuristic crutch) when neural weights exist."""
    if isinstance(brain, FourMindBrain):
        return FourMindBrain(
            what_net=brain.what_net,
            whom_net=brain.whom_net,
            why_net=brain.why_net,
            main_net=brain.main_net,
            subgoal_net=brain.subgoal_net,
            neural_blend=1.0,
        )
    if isinstance(brain, MathBrain):
        return MathBrain(net=brain.net, neural_blend=1.0)
    return brain


def evaluate_multi_rung_arena(
    store: ExperienceStore,
    brain: BrainScorer,
    *,
    max_cycles_r2: int = 8,
    run_lean4: bool = True,
    progress_cb: Callable[[int, int], None] | None = None,
) -> MultiRungEvaluation:
    """Benchmark a BrainScorer across held-out Rung 2 & Rung 3 (+ Lean 4) without mutating DB."""
    # Lazy imports prevent circular import with theorems.py / rung3.py
    from math_whiz.rung3 import Rung3Challenge, Rung3Investigator
    from math_whiz.theorems import TheoremChallenge, TheoremInvestigator

    th_inv = TheoremInvestigator(store=store, brain=brain)
    r3_inv = Rung3Investigator(store=store, brain=brain)

    total_items = len(ARENA_RUNG2_SPECS) + len(ARENA_RUNG3_SPECS)
    done = 0

    r2_proved = 0
    r2_refuted = 0
    r2_cycles = 0
    for topic, title, lhs_str, rhs_str, domain in ARENA_RUNG2_SPECS:
        ch = TheoremChallenge(topic=topic, title=title, lhs_str=lhs_str, rhs_str=rhs_str, domain=domain, source="arena:rung2")
        rep = th_inv.investigate(ch, max_cycles=max_cycles_r2, record_memory=False)
        r2_cycles += rep.cycles_used
        if rep.status == "PROVED":
            r2_proved += 1
        elif rep.status == "REFUTED":
            r2_refuted += 1
        done += 1
        if progress_cb is not None:
            progress_cb(done, total_items)

    r3_proved = 0
    r3_refuted = 0
    r3_lean4 = 0
    r3_lean_attempts = 0
    r3_first_try_hits = 0
    r3_neural_winners = 0
    for topic, title, kind, params in ARENA_RUNG3_SPECS:
        ch3 = Rung3Challenge(topic=topic, title=title, kind=kind, params=dict(params), source="arena:rung3")
        rep3 = r3_inv.investigate(ch3, record_memory=False, run_lean4=run_lean4)
        if rep3.status == "PROVED":
            r3_proved += 1
            if rep3.lean4_verified:
                r3_lean4 += 1
                if rep3.lean_attempts == 1:
                    r3_first_try_hits += 1
        elif rep3.status == "REFUTED":
            r3_refuted += 1
        r3_lean_attempts += int(rep3.lean_attempts)
        if rep3.neural_picked_winner:
            r3_neural_winners += 1
        done += 1
        if progress_cb is not None:
            progress_cb(done, total_items)

    first_try_rate = (r3_first_try_hits / max(1, r3_proved)) if r3_proved > 0 else 0.0
    neural_winner_rate = r3_neural_winners / max(1, len(ARENA_RUNG3_SPECS))
    combined = (
        float(r2_proved) * 1.0
        + float(r2_refuted) * 0.5
        + float(r3_proved) * 1.0
        + float(r3_refuted) * 0.5
        + float(r3_lean4) * 0.25
    )
    return MultiRungEvaluation(
        r2_proved=r2_proved,
        r2_refuted=r2_refuted,
        r2_total=len(ARENA_RUNG2_SPECS),
        r2_cycles=r2_cycles,
        r3_proved=r3_proved,
        r3_refuted=r3_refuted,
        r3_total=len(ARENA_RUNG3_SPECS),
        r3_lean4=r3_lean4,
        r3_lean_attempts=r3_lean_attempts,
        r3_lean_first_try_rate=first_try_rate,
        r3_neural_winner_rate=neural_winner_rate,
        combined_score=combined,
    )


def generate_rotating_r1_probe_set(
    eval_seed: int,
    tier: int = 1,
    *,
    per_family: int = 1,
) -> tuple[tuple[str, ...], ...]:
    """Synthesize a fresh unseen Tier-scaled Rung 1 benchmark across all 4 algebraic families."""
    from math_whiz.hunter import (
        _forge_coupled_system,
        _forge_hidden_substitution,
        _forge_radical_chain,
        _forge_transcendental_mix,
    )

    rng = random.Random(eval_seed)
    t_val = max(1, min(5, int(tier)))
    forgers = (
        _forge_radical_chain,
        _forge_hidden_substitution,
        _forge_transcendental_mix,
        _forge_coupled_system,
    )
    problems: list[tuple[str, ...]] = []
    for _ in range(max(1, per_family)):
        for fn in forgers:
            problems.append(fn(rng, t_val))
    return tuple(problems)


def evaluate_tiered_mastery(
    store: ExperienceStore,
    brain: BrainScorer,
    tiers: dict[str, int] | None = None,
    *,
    per_rung: int = 4,
    run_lean4: bool = True,
    eval_seed: int | None = None,
) -> TieredMasteryReport:
    """Evaluate Pass/Fail mastery across rotating unseen Tier-T challenges per rung."""
    from math_whiz.hunter import (
        _forge_coupled_system,
        _forge_hidden_substitution,
        _forge_radical_chain,
        _forge_transcendental_mix,
    )
    from math_whiz.rung3 import Rung3Investigator, forge_rung3_conjecture
    from math_whiz.theorems import TheoremInvestigator, forge_theorem_conjecture

    tier_map = tiers or {k: v["tier"] for k, v in store.get_curriculum_tiers().items()}
    t_r1 = max(1, min(5, int(tier_map.get("r1", 1))))
    t_r2 = max(1, min(5, int(tier_map.get("r2", 1))))
    t_r3 = max(1, min(5, int(tier_map.get("r3", 1))))

    seed_base = int(eval_seed) if eval_seed is not None else int(time.time_ns() % 1_000_000_000)
    rng1 = random.Random(seed_base ^ (1000 * t_r1 + 17))
    r1_forgers = (
        _forge_radical_chain,
        _forge_hidden_substitution,
        _forge_transcendental_mix,
        _forge_coupled_system,
    )
    r1_probs = [r1_forgers[i % len(r1_forgers)](rng1, t_r1) for i in range(per_rung)]
    inv_blend = ScientificInvestigator(store=store, brain=brain)
    inv_pure = ScientificInvestigator(store=store, brain=_as_pure_nn_brain(brain))
    r1_passed = 0
    r1_pure_passed = 0
    for eqs in r1_probs:
        rep_b = inv_blend.investigate(eqs, max_cycles=12, record_memory=False)
        if rep_b.verdict in (Verdict.VERIFIED, Verdict.REJECTED):
            r1_passed += 1
        rep_p = inv_pure.investigate(eqs, max_cycles=12, record_memory=False)
        if rep_p.verdict in (Verdict.VERIFIED, Verdict.REJECTED):
            r1_pure_passed += 1

    rng2 = random.Random(seed_base ^ (2000 * t_r2 + 31))
    th_inv = TheoremInvestigator(store=store, brain=brain)
    r2_passed = 0
    for _ in range(per_rung):
        ch2 = forge_theorem_conjecture(rng2, tier=t_r2)
        rep2 = th_inv.investigate(ch2, max_cycles=6, record_memory=False)
        if rep2.status in ("PROVED", "REFUTED"):
            r2_passed += 1

    rng3 = random.Random(seed_base ^ (3000 * t_r3 + 47))
    r3_inv = Rung3Investigator(store=store, brain=brain)
    r3_passed = 0
    r3_proved = 0
    r3_first_try = 0
    for _ in range(per_rung):
        ch3 = forge_rung3_conjecture(rng3, tier=t_r3)
        rep3 = r3_inv.investigate(ch3, record_memory=False, run_lean4=run_lean4)
        if rep3.status in ("PROVED", "REFUTED"):
            r3_passed += 1
        if rep3.status == "PROVED":
            r3_proved += 1
            if rep3.lean4_verified and rep3.lean_attempts == 1:
                r3_first_try += 1

    r1_rate = r1_passed / max(1, per_rung)
    r1_pure_rate = r1_pure_passed / max(1, per_rung)
    r2_rate = r2_passed / max(1, per_rung)
    r3_rate = r3_passed / max(1, per_rung)
    r3_ft_rate = (r3_first_try / max(1, r3_proved)) if r3_proved > 0 else 0.0
    combined = (r1_rate + r2_rate + r3_rate) / 3.0
    return TieredMasteryReport(
        r1_tier=t_r1,
        r2_tier=t_r2,
        r3_tier=t_r3,
        r1_passed=r1_passed,
        r1_total=per_rung,
        r1_pure_passed=r1_pure_passed,
        r2_passed=r2_passed,
        r2_total=per_rung,
        r3_passed=r3_passed,
        r3_total=per_rung,
        r1_pass_rate=r1_rate,
        r1_pure_pass_rate=r1_pure_rate,
        r2_pass_rate=r2_rate,
        r3_pass_rate=r3_rate,
        r3_lean_first_try_rate=r3_ft_rate,
        combined_rate=combined,
    )


def _advance_curriculum_tiers(
    store: ExperienceStore,
    tiered: TieredMasteryReport,
    *,
    promoted: bool,
    lean_first_try: float,
    lean_checked: bool,
) -> list[str]:
    """Update per-rung difficulty tiers and pass streaks; return unlocked transitions."""
    cur_map = store.get_curriculum_tiers()
    graduations: list[str] = []
    checks = [
        ("r1", tiered.r1_pass_rate, tiered.r1_pure_pass_rate),
        ("r2", tiered.r2_pass_rate, tiered.r2_pass_rate),
        ("r3", tiered.r3_pass_rate, lean_first_try if lean_checked else tiered.r3_pass_rate),
    ]
    for rung, pass_rate, pure_rate in checks:
        state = cur_map[rung]
        cur_tier = int(state["tier"])
        cur_streak = int(state["streak"])
        lean_ok_for_r3 = (rung != "r3") or (not lean_checked) or (lean_first_try >= 0.50)

        qualifies = promoted and pass_rate >= 0.75 and lean_ok_for_r3
        if qualifies:
            new_streak = cur_streak + 1
            should_level_up = (
                cur_tier < store.MAX_CURRICULUM_TIER
                and (new_streak >= 2 or (pass_rate >= 0.99 and lean_ok_for_r3))
            )
            if should_level_up:
                next_tier = cur_tier + 1
                store.update_curriculum_tier(
                    rung,
                    tier=next_tier,
                    streak=0,
                    pass_rate=pass_rate,
                    pure_nn_rate=pure_rate,
                )
                graduations.append(f"{rung.upper()}:T{cur_tier}->T{next_tier}")
            else:
                store.update_curriculum_tier(
                    rung,
                    tier=cur_tier,
                    streak=new_streak,
                    pass_rate=pass_rate,
                    pure_nn_rate=pure_rate,
                )
        else:
            store.update_curriculum_tier(
                rung,
                tier=cur_tier,
                streak=0 if pass_rate < 0.75 else cur_streak,
                pass_rate=pass_rate,
                pure_nn_rate=pure_rate,
            )
    return graduations


def _build_pattern_subgoal_anchors(
    *,
    max_seq_len: int = 512,
    limit: int = 48,
) -> list[tuple[list[int], list[int]]]:
    """Build synthetic canonical (equation -> normalized subexpr) AST training anchors."""
    x = sp.Symbol("x")
    rng = random.Random(20261209)
    specs: list[tuple[sp.Equality, sp.Basic]] = []

    for c in (1, 2, 3):
        u_expr = x + sp.Integer(c) / x
        for m, k, sq_m in ((1, 2, 5), (2, 3, 6), (3, 2, 4)):
            u_val = max(2 * c + 2, 4)
            b = sq_m**2 - k * u_val
            if b <= 0:
                continue
            rhs = sp.Rational(u_val, u_val + m) + sp.Integer(sq_m)
            eq = sp.Eq(u_expr / (u_expr + m) + sp.sqrt(sp.expand(k * u_expr + b)) - rhs, 0)
            specs.append((eq, u_expr))

    for shift in (2, 3, 4, 5):
        for coeff in (1, 2):
            sub_u = sp.sqrt(x + shift) + sp.Integer(1) / sp.sqrt(x + shift)
            rhs = 60 + shift * 3
            eq = sp.Eq(sub_u**2 + sp.exp(sp.expand(coeff * sub_u)) - rhs, 0)
            specs.append((eq, sub_u))

    for a_x in (1, 2):
        for b_x in (1, 3, 5):
            for k_exp in (1, 2):
                sub_u = sp.exp(k_exp * sp.sqrt(a_x * x + b_x))
                eq = sp.Eq(sp.sqrt(sub_u + 4) + sub_u - 13, 0)
                specs.append((eq, sub_u))

    for c in (1, 2, 3):
        sub_u = x + sp.Integer(c) / x
        eq = sp.Eq(sp.expand((sub_u - 3) * (sub_u - 5)), 0)
        specs.append((eq, sub_u))

    rng.shuffle(specs)
    out: list[tuple[list[int], list[int]]] = []
    seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for eq, target_expr in specs:
        src_toks = encode_equations([eq], max_len=max_seq_len)
        tgt_toks = encode_subexpr_tokens(target_expr, [eq], max_len=20)
        if len(tgt_toks) < 3:
            continue
        sig = (tuple(src_toks), tuple(tgt_toks))
        if sig in seen:
            continue
        seen.add(sig)
        out.append((src_toks, tgt_toks))
        if len(out) >= limit:
            break
    return out


def _load_subgoal_training_pairs(
    store: ExperienceStore,
    *,
    max_seq_len: int = 512,
    limit: int = 240,
) -> list[tuple[list[int], list[int]]]:
    """Extract verified + synthetic (state_ast_tokens, substitution_ast_tokens) pairs for SubgoalDecoder."""
    half = max(32, limit // 2)
    with store._connect() as conn:
        sub_rows = conn.execute(
            """
            SELECT equations_json, winning_move_type, winning_target_desc
            FROM solved_patterns
            WHERE winning_move_type = 'substitute_subtree'
            ORDER BY id DESC
            LIMIT ?
            """,
            (half,),
        ).fetchall()
        recent_rows = conn.execute(
            """
            SELECT equations_json, winning_move_type, winning_target_desc
            FROM solved_patterns
            ORDER BY id DESC
            LIMIT ?
            """,
            (half,),
        ).fetchall()

    pairs: list[tuple[list[int], list[int]]] = []
    seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for r in (*sub_rows, *recent_rows):
        try:
            raw_eqs = json.loads(r["equations_json"])
            eqs = equations_from_strs(raw_eqs)
            if not eqs:
                continue
            target_expr: sp.Basic | None = None
            desc = str(r["winning_target_desc"] or "")
            if str(r["winning_move_type"]) == "substitute_subtree" and desc.startswith("u = "):
                expr_part = desc[4:].split(" (", 1)[0].split(" [", 1)[0].strip()
                target_expr = sp.sympify(expr_part)
            else:
                avars = sorted({s.name for eq in eqs for s in eq.free_symbols})
                subs = find_nontrivial_subexprs(eqs, avars)
                if subs:
                    target_expr = subs[0][0]
            if target_expr is None or isinstance(target_expr, sp.Number) or not target_expr.free_symbols:
                continue
            src_toks = encode_equations(eqs, max_len=max_seq_len)
            tgt_toks = encode_subexpr_tokens(target_expr, eqs, max_len=20)
            if len(tgt_toks) < 3:
                continue
            sig = (tuple(src_toks), tuple(tgt_toks))
            if sig not in seen:
                seen.add(sig)
                pairs.append((src_toks, tgt_toks))
        except Exception:
            continue

    anchor_cap = min(48, max(24, limit // 5))
    for src_toks, tgt_toks in _build_pattern_subgoal_anchors(max_seq_len=max_seq_len, limit=anchor_cap):
        sig = (tuple(src_toks), tuple(tgt_toks))
        if sig not in seen and len(pairs) < limit:
            seen.add(sig)
            pairs.append((src_toks, tgt_toks))
    return pairs[:limit]


def _collate_batch(
    samples: Sequence[TrainingSample],
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_len = min(max_len, max(len(s.tokens) for s in samples))
    tok_rows: list[list[int]] = []
    move_ids: list[int] = []
    feats: list[list[float]] = []
    exps: list[list[float]] = []
    hists: list[list[float]] = []
    labels: list[float] = []
    vals: list[float] = []

    for s in samples:
        clipped = s.tokens[:batch_len]
        padded = clipped + [PAD_ID] * (batch_len - len(clipped))
        tok_rows.append(padded)
        move_ids.append(MOVE_TYPE_TO_ID.get(s.move_type, 0))
        feats.append(s.features)
        exps.append(s.exp_features)
        hists.append(s.debate_history)
        labels.append(s.label)
        vals.append(s.value_target)

    return (
        torch.tensor(tok_rows, dtype=torch.long),
        torch.tensor(move_ids, dtype=torch.long),
        torch.tensor(feats, dtype=torch.float32),
        torch.tensor(exps, dtype=torch.float32),
        torch.tensor(hists, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.float32),
        torch.tensor(vals, dtype=torch.float32),
    )


def _gather_point_sets(flat_tensor: torch.Tensor, slot_indices: torch.Tensor) -> torch.Tensor:
    """Gather flattened batch items into [G, S, ...] using B-indexed sentinel for empty slots."""
    bsz = flat_tensor.shape[0]
    safe_idx = torch.where(slot_indices >= 0, slot_indices, torch.full_like(slot_indices, bsz))
    zero_row = torch.zeros((1,) + tuple(flat_tensor.shape[1:]), dtype=flat_tensor.dtype, device=flat_tensor.device)
    padded = torch.cat([flat_tensor, zero_row], dim=0)
    return padded[safe_idx]


def _build_balanced_units(
    samples: Sequence[TrainingSample],
    rng: random.Random,
) -> tuple[list[TrainingSample], list[list[TrainingSample]], list[TrainingSample]]:
    """Keep same-step candidate groups intact while balancing ungrouped positives vs negatives."""
    by_group: dict[str, list[TrainingSample]] = {}
    ungrouped: list[TrainingSample] = []
    for s in samples:
        if s.step_group_id:
            by_group.setdefault(s.step_group_id, []).append(s)
        else:
            ungrouped.append(s)

    real_groups: list[list[TrainingSample]] = []
    for grp in by_group.values():
        if len(grp) >= 2:
            # Keep winner(s) first and cap each step set at 4 competing candidates
            grp_sorted = sorted(grp, key=lambda x: x.label, reverse=True)[:4]
            real_groups.append(grp_sorted)
        else:
            ungrouped.extend(grp)

    pos_single = [s for s in ungrouped if s.label >= 0.5]
    neg_single = [s for s in ungrouped if s.label < 0.5]
    singles: list[TrainingSample] = list(pos_single)
    if neg_single:
        neg_cap = min(len(neg_single), max(len(pos_single) * 2, 16))
        singles.extend(rng.sample(neg_single, neg_cap) if len(neg_single) > neg_cap else neg_single)

    flat_all = [s for g in real_groups for s in g] + singles
    return flat_all, real_groups, singles


def _iter_point_set_batches(
    real_groups: Sequence[list[TrainingSample]],
    singles: Sequence[TrainingSample],
    *,
    batch_size: int,
    rng: random.Random,
    set_size: int = 4,
) -> list[tuple[list[TrainingSample], list[list[int]], list[bool]]]:
    """Pack real same-step groups and singleton chunks into aligned [G, set_size] mini-batches."""
    sets: list[tuple[list[TrainingSample], bool]] = [(list(g), True) for g in real_groups]
    shuffled_singles = list(singles)
    rng.shuffle(shuffled_singles)
    for i in range(0, len(shuffled_singles), set_size):
        sets.append((shuffled_singles[i : i + set_size], False))
    rng.shuffle(sets)

    sets_per_batch = max(1, batch_size // set_size)
    batches: list[tuple[list[TrainingSample], list[list[int]], list[bool]]] = []
    for start in range(0, len(sets), sets_per_batch):
        chunk_sets = sets[start : start + sets_per_batch]
        flat_chunk: list[TrainingSample] = []
        slot_matrix: list[list[int]] = []
        is_real_flags: list[bool] = []
        for s_items, is_real in chunk_sets:
            row_idx: list[int] = []
            for item in s_items[:set_size]:
                row_idx.append(len(flat_chunk))
                flat_chunk.append(item)
            while len(row_idx) < set_size:
                row_idx.append(-1)
            slot_matrix.append(row_idx)
            is_real_flags.append(is_real)
        if flat_chunk:
            batches.append((flat_chunk, slot_matrix, is_real_flags))
    return batches


def load_active_brain(store: ExperienceStore, checkpoint_dir: str | Path = "checkpoints") -> BrainScorer:
    """Load the latest Gatekeeper-promoted FourMindBrain (upgrading legacy checkpoints), else baseline."""
    active = store.get_active_checkpoint()
    if active is not None:
        ckpt_path = Path(active["path"])
        if ckpt_path.exists():
            return FourMindBrain.load(ckpt_path)
    default_path = Path(checkpoint_dir) / "active_brain.pt"
    if default_path.exists():
        return FourMindBrain.load(default_path)
    return EvidenceHeuristicScorer()


def _prune_old_checkpoints(ckpt_root: Path, *, keep_recent: int = 24) -> int:
    """Keep `active_brain.pt` and the newest `keep_recent` timestamped backups to cap disk growth."""
    backups = sorted(
        [p for p in ckpt_root.glob("brain_*.pt") if p.is_file()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    removed = 0
    for stale in backups[max(1, keep_recent) :]:
        try:
            stale.unlink()
            removed += 1
        except Exception:
            pass
    return removed


def run_sleep_cycle(
    store: ExperienceStore,
    *,
    checkpoint_dir: str | Path = "checkpoints",
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 1e-3,
    min_samples: int = 12,
    seed: int = 42,
    arena_problems: Sequence[tuple[str, ...]] = ARENA_BENCHMARK,
    neural_blend: float | None = None,
    require_gatekeeper: bool = True,
    sample_limit: int = 1200,
    run_lean4: bool = True,
    evaluate_tiers: bool = True,
    rotate_eval: bool = True,
    eval_seed: int | None = None,
    export_jsonl_dir: str | Path | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> SleepReport:
    """Fine-tune MathBrain on verified replay traces and promote only if Arena improves."""
    def emit(
        *,
        stage: str,
        label: str,
        percent: float,
        epoch: int = 0,
        loss: float | None = None,
        eval_done: int = 0,
        eval_total: int = 0,
    ) -> None:
        if progress_cb is not None:
            progress_cb(
                {
                    "stage": stage,
                    "label": label,
                    "percent": round(max(0.0, min(100.0, percent)), 1),
                    "epoch": epoch,
                    "total_epochs": epochs,
                    "loss": loss,
                    "eval_done": eval_done,
                    "eval_total": eval_total,
                }
            )

    emit(stage="preparing", label="Loading verified replay traces...", percent=3.0)
    samples = store.load_training_samples(limit=sample_limit)
    pos = [s for s in samples if s.label >= 0.5]
    neg = [s for s in samples if s.label < 0.5]

    if len(samples) < min_samples or not pos:
        emit(stage="done", label="Skipped: insufficient verified traces yet", percent=100.0)
        return SleepReport(
            trained=False,
            reason=(
                f"Insufficient verified training data (total={len(samples)}, pos={len(pos)}, "
                f"need >= {min_samples} samples and >= 1 positive breakthrough)"
            ),
            sample_count=len(samples),
            positive_count=len(pos),
            negative_count=len(neg),
            epochs=0,
            final_loss=None,
            old_eval=None,
            new_eval=None,
            promoted=False,
            checkpoint_path=None,
        )

    # Keep same-step candidate groups intact while balancing ungrouped positives vs negatives
    rng = random.Random(seed)
    balanced, real_groups, singles = _build_balanced_units(samples, rng)

    # Load current champion brain or initialize a fresh MathWhizNet
    current_brain = load_active_brain(store, checkpoint_dir=checkpoint_dir)
    total_arena = len(arena_problems)
    emit(
        stage="baseline_eval",
        label=f"Gatekeeper baseline check (0/{total_arena})",
        percent=5.0,
        eval_done=0,
        eval_total=total_arena,
    )
    old_eval = evaluate_brain_on_arena(
        store,
        current_brain,
        problems=arena_problems,
        progress_cb=lambda done, tot: emit(
            stage="baseline_eval",
            label=f"Gatekeeper baseline check ({done}/{tot})",
            percent=5.0 + 20.0 * (done / max(1, tot)),
            eval_done=done,
            eval_total=tot,
        ),
    )
    use_hard_suite = len(arena_problems) == len(ARENA_BENCHMARK) and tuple(arena_problems) == ARENA_BENCHMARK
    old_hard_eval: ArenaEvaluation | None = (
        evaluate_brain_on_arena(store, current_brain, problems=ARENA_HARD_BENCHMARK, max_cycles=12)
        if use_hard_suite
        else None
    )

    if isinstance(current_brain, FourMindBrain):
        what_net = MathWhizNet(
            d_model=current_brain.what_net.d_model,
            nhead=current_brain.what_net.nhead,
            num_layers=current_brain.what_net.num_layers,
            dim_feedforward=current_brain.what_net.dim_feedforward,
            max_seq_len=current_brain.what_net.max_seq_len,
        )
        what_net.load_state_dict(current_brain.what_net.state_dict())

        whom_net = WhomNet(
            d_whom=current_brain.whom_net.d_whom,
            nhead=current_brain.whom_net.nhead,
            num_layers=current_brain.whom_net.num_layers,
            dim_feedforward=current_brain.whom_net.dim_feedforward,
            max_seq_len=current_brain.whom_net.max_seq_len,
        )
        whom_net.load_state_dict(current_brain.whom_net.state_dict())

        why_net = WhyNet(
            d_what=current_brain.why_net.d_what,
            d_whom=current_brain.why_net.d_whom,
            d_why=current_brain.why_net.d_why,
        )
        why_net.load_state_dict(current_brain.why_net.state_dict())

        main_net = MainNet(
            max_seq_len=current_brain.main_net.max_seq_len,
            d_what=current_brain.main_net.d_what,
            d_whom=current_brain.main_net.d_whom,
            d_why=current_brain.main_net.d_why,
            d_self=current_brain.main_net.d_self,
            d_main=current_brain.main_net.d_main,
            nhead=current_brain.main_net.nhead,
        )
        main_net.load_state_dict(current_brain.main_net.state_dict())
        subgoal_net = SubgoalDecoder(
            d_what=what_net.d_model,
            d_hidden=current_brain.subgoal_net.d_hidden,
        )
        subgoal_net.load_state_dict(current_brain.subgoal_net.state_dict())
        prev_blend = current_brain.neural_blend
    elif isinstance(current_brain, MathBrain):
        what_net = MathWhizNet(
            d_model=current_brain.net.d_model,
            nhead=current_brain.net.nhead,
            num_layers=current_brain.net.num_layers,
            dim_feedforward=current_brain.net.dim_feedforward,
            max_seq_len=current_brain.net.max_seq_len,
        )
        what_net.load_state_dict(current_brain.net.state_dict())
        whom_net = WhomNet(max_seq_len=what_net.max_seq_len)
        why_net = WhyNet(d_what=what_net.d_model, d_whom=whom_net.d_whom)
        main_net = MainNet(
            max_seq_len=what_net.max_seq_len,
            d_what=what_net.d_model,
            d_whom=whom_net.d_whom,
            d_why=why_net.d_why,
        )
        subgoal_net = SubgoalDecoder(d_what=what_net.d_model)
        prev_blend = current_brain.neural_blend
    else:
        what_net = MathWhizNet()
        whom_net = WhomNet(max_seq_len=what_net.max_seq_len)
        why_net = WhyNet(d_what=what_net.d_model, d_whom=whom_net.d_whom)
        main_net = MainNet(
            max_seq_len=what_net.max_seq_len,
            d_what=what_net.d_model,
            d_whom=whom_net.d_whom,
            d_why=why_net.d_why,
        )
        subgoal_net = SubgoalDecoder(d_what=what_net.d_model)
        prev_blend = 0.55

    what_net.train()
    whom_net.train()
    why_net.train()
    main_net.train()
    subgoal_net.train()

    # Use conservative consolidation LR once the baseline 16/16 suite is saturated to prevent forgetting drift
    is_saturated = (old_eval.solved_verified + old_eval.rejected_traps_caught) >= max(1, old_eval.total_problems)
    eff_lr = float(lr) * (0.35 if is_saturated else 1.0)
    opt_what = torch.optim.AdamW(what_net.parameters(), lr=eff_lr, weight_decay=1e-4)
    opt_whom = torch.optim.AdamW(whom_net.parameters(), lr=eff_lr, weight_decay=1e-4)
    opt_why = torch.optim.AdamW(why_net.parameters(), lr=eff_lr, weight_decay=1e-4)
    self_params = [p for n, p in main_net.named_parameters() if n.startswith("self_")]
    cmp_params = [p for n, p in main_net.named_parameters() if not n.startswith("self_")]
    opt_main_self = torch.optim.AdamW(self_params, lr=eff_lr, weight_decay=1e-4)
    opt_main_cmp = torch.optim.AdamW(cmp_params, lr=eff_lr, weight_decay=1e-4)
    opt_subgoal = torch.optim.AdamW(subgoal_net.parameters(), lr=eff_lr, weight_decay=1e-4)
    schedulers = [
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)), eta_min=eff_lr * 0.2)
        for opt in (opt_what, opt_whom, opt_why, opt_main_self, opt_main_cmp, opt_subgoal)
    ]
    subgoal_pairs = _load_subgoal_training_pairs(store, max_seq_len=what_net.max_seq_len, limit=200)

    bce = nn.BCEWithLogitsLoss()
    bce_none = nn.BCEWithLogitsLoss(reduction="none")
    mse = nn.MSELoss()

    final_loss = 0.0
    set_size = 4
    for ep_idx in range(1, epochs + 1):
        epoch_batches = _iter_point_set_batches(
            real_groups,
            singles,
            batch_size=batch_size,
            rng=rng,
            set_size=set_size,
        )
        epoch_loss = 0.0
        what_ep = 0.0
        whom_ep = 0.0
        why_ep = 0.0
        main_ep = 0.0
        batches = 0
        for chunk, slot_matrix, is_real_flags in epoch_batches:
            toks, move_ids, feats, exps, hists, labels, val_targets = _collate_batch(
                chunk,
                what_net.max_seq_len,
            )
            slot_idx_t = torch.tensor(slot_matrix, dtype=torch.long, device=toks.device)
            real_group_t = torch.tensor(is_real_flags, dtype=torch.bool, device=toks.device)
            valid_g = slot_idx_t >= 0
            point_mask_g = ~valid_g
            valid_f = valid_g.float()
            denom_pts = valid_f.sum().clamp(min=1.0)
            abs_targets = (val_targets < 0.2).float() * 0.7
            trap_targets = (labels < 0.5).float()

            labels_g = _gather_point_sets(labels, slot_idx_t)
            contrast_mask = real_group_t & (valid_f.sum(dim=1) >= 2.0) & (
                (labels_g * valid_f).max(dim=1).values
                > torch.where(valid_g, labels_g, torch.full_like(labels_g, 99.0)).min(dim=1).values + 0.2
            )
            winner_slot = labels_g.argmax(dim=1)

            # 1. Main Mind Perspective 1 (Self): forms own independent conclusion before debate
            opt_main_self.zero_grad()
            self_state_repr, self_conf = main_net.forward_self_state(toks)
            self_pt_repr, self_logits = main_net.score_self_candidates(self_state_repr, move_ids, feats)
            loss_self = bce(self_logits, labels) + 0.4 * mse(self_conf, val_targets)
            if contrast_mask.any():
                self_logits_g = _gather_point_sets(self_logits, slot_idx_t)
                masked_self_g = self_logits_g.masked_fill(point_mask_g, -1e4)
                loss_self = loss_self + 0.6 * F.cross_entropy(masked_self_g[contrast_mask], winner_slot[contrast_mask])
            loss_self.backward()
            torch.nn.utils.clip_grad_norm_(self_params, 1.0)
            opt_main_self.step()

            # 2. Mind 1 (WhatNet): tactical move & solvability heads
            opt_what.zero_grad()
            what_repr, val_logit, abs_logit = what_net.forward_state_heads(toks)
            what_logits = what_net.score_batch(what_repr, move_ids, feats)
            loss_what = (
                bce(what_logits, labels)
                + 0.5 * mse(torch.sigmoid(val_logit), val_targets)
                + 0.2 * bce(abs_logit, abs_targets)
            )
            loss_what.backward()
            torch.nn.utils.clip_grad_norm_(what_net.parameters(), 1.0)
            opt_what.step()

            # 3. Mind 2 (WhomNet): felt trajectory safety, struggle, and trap regret
            opt_whom.zero_grad()
            whom_repr, exp_embed, struggle_logit, regret_logit = whom_net.forward_experience(toks, exps)
            safety_logits = whom_net.score_safety_batch(whom_repr, exp_embed, move_ids, feats)
            loss_whom = (
                bce(safety_logits, labels)
                + 0.6 * bce(regret_logit, trap_targets)
                + 0.4 * mse(torch.sigmoid(struggle_logit), 1.0 - val_targets)
            )
            loss_whom.backward()
            torch.nn.utils.clip_grad_norm_(whom_net.parameters(), 1.0)
            opt_whom.step()

            # 4. Mind 3 (WhyNet): pure causal soundness & hidden doubt witness
            with torch.no_grad():
                w_repr_d = what_repr.detach()
                m_repr_d = whom_repr.detach()
                p_what_d = torch.sigmoid(what_logits.detach())
                p_whom_d = torch.sigmoid(safety_logits.detach())
                what_val_d = torch.sigmoid(val_logit.detach())
                regret_d = torch.sigmoid(regret_logit.detach())
                struggle_d = torch.sigmoid(struggle_logit.detach())
                tension = build_why_tension_tensor(
                    p_what_d,
                    p_whom_d,
                    what_val_d,
                    regret_d,
                    feats,
                )
                disagree_w = 1.0 + 2.0 * torch.abs(p_what_d - p_whom_d)

            opt_why.zero_grad()
            why_repr, why_logit, causal_doubt, why_abs_logit = why_net(
                w_repr_d,
                m_repr_d,
                tension,
                feats,
            )
            loss_why_verdict = (bce_none(why_logit, labels) * disagree_w).mean()
            loss_why_doubt = mse(causal_doubt, 1.0 - labels)
            loss_why_abs = bce(why_abs_logit, abs_targets)
            loss_why = loss_why_verdict + 0.35 * loss_why_doubt + 0.2 * loss_why_abs
            loss_why.backward()
            torch.nn.utils.clip_grad_norm_(why_net.parameters(), 1.0)
            opt_why.step()

            # 5. Main Mind Perspective Comparator: watches tracked 3-mind debate & compares vs Self
            with torch.no_grad():
                self_pt_d = self_pt_repr.detach()
                p_self_d = torch.sigmoid(self_logits.detach())
                y_repr_d = why_repr.detach()
                p_why_d = torch.sigmoid(why_logit.detach())
                doubt_d = causal_doubt.detach()
                triad_d = build_main_triad_tensor(
                    p_self_d,
                    p_what_d,
                    p_whom_d,
                    p_why_d,
                    what_val_d,
                    regret_d,
                    struggle_d,
                    doubt_d,
                )
                s_g = _gather_point_sets(self_pt_d, slot_idx_t)
                w_g = _gather_point_sets(w_repr_d, slot_idx_t)
                m_g = _gather_point_sets(m_repr_d, slot_idx_t)
                y_g = _gather_point_sets(y_repr_d, slot_idx_t)
                h_g = _gather_point_sets(hists, slot_idx_t)
                triad_g = _gather_point_sets(triad_d, slot_idx_t)
                feats_g = _gather_point_sets(feats, slot_idx_t)
                ps_g = _gather_point_sets(p_self_d, slot_idx_t)
                pw_g = _gather_point_sets(p_what_d, slot_idx_t)
                pm_g = _gather_point_sets(p_whom_d, slot_idx_t)
                py_g = _gather_point_sets(p_why_d, slot_idx_t)

            opt_main_cmp.zero_grad()
            final_logits_g, trust_g, dual_g, conf_g, urgency_g = main_net.compare_two_perspectives(
                s_g,
                w_g,
                m_g,
                y_g,
                h_g,
                triad_g,
                feats_g,
                point_mask=point_mask_g,
            )
            loss_final_pts = (
                F.binary_cross_entropy_with_logits(final_logits_g, labels_g, reduction="none") * valid_f
            ).sum() / denom_pts
            debate_g = (
                trust_g[:, :, 0] * pw_g
                + trust_g[:, :, 1] * pm_g
                + trust_g[:, :, 2] * py_g
            )
            loss_triad_mix = (
                F.binary_cross_entropy(debate_g.clamp(1e-5, 1.0 - 1e-5), labels_g, reduction="none") * valid_f
            ).sum() / denom_pts
            dual_mix_g = (
                dual_g[:, :, 0] * ps_g + dual_g[:, :, 1] * debate_g
            ).clamp(1e-5, 1.0 - 1e-5)
            loss_dual_mix = (
                F.binary_cross_entropy(dual_mix_g, labels_g, reduction="none") * valid_f
            ).sum() / denom_pts
            err_self_g = torch.abs(ps_g - labels_g)
            err_debate_g = torch.abs(debate_g.detach() - labels_g)
            target_self_g = torch.sigmoid(3.0 * (err_debate_g - err_self_g)).clamp(0.15, 0.85)
            loss_dual_cal = (
                ((dual_g[:, :, 0] - target_self_g) ** 2) * valid_f
            ).sum() / denom_pts
            loss_rank_cmp = torch.tensor(0.0, device=toks.device)
            if contrast_mask.any():
                masked_final_g = final_logits_g.masked_fill(point_mask_g, -1e4)
                loss_rank_cmp = F.cross_entropy(masked_final_g[contrast_mask], winner_slot[contrast_mask])
            set_has_win = (labels_g * valid_f).max(dim=1).values
            set_disagree = torch.maximum(
                (torch.abs(pw_g - pm_g) * valid_f).max(dim=1).values,
                (torch.abs(ps_g - debate_g.detach()) * valid_f).max(dim=1).values,
            )
            loss_cmp = (
                loss_final_pts
                + 0.6 * loss_triad_mix
                + 0.8 * loss_dual_mix
                + 0.45 * loss_dual_cal
                + 0.65 * loss_rank_cmp
                + 0.35 * mse(conf_g, set_has_win)
                + 0.25 * mse(urgency_g, set_disagree)
            )
            loss_cmp.backward()
            torch.nn.utils.clip_grad_norm_(cmp_params, 1.0)
            opt_main_cmp.step()

            lw = float(loss_what.item())
            lm = float(loss_whom.item())
            ly = float(loss_why.item())
            le = float(loss_self.item() + loss_cmp.item()) * 0.5
            what_ep += lw
            whom_ep += lm
            why_ep += ly
            main_ep += le
            epoch_loss += (lw + lm + ly + le) / 4.0
            batches += 1

        if subgoal_pairs:
            shuffled_sub = list(subgoal_pairs)
            rng.shuffle(shuffled_sub)
            sub_bs = min(32, len(shuffled_sub))
            max_sub_steps = min(6, max(1, (len(shuffled_sub) + sub_bs - 1) // sub_bs))
            for step_i in range(max_sub_steps):
                sample_sub = shuffled_sub[step_i * sub_bs : (step_i + 1) * sub_bs]
                if not sample_sub:
                    break
                max_src = min(what_net.max_seq_len, max(len(s) for s, _ in sample_sub))
                max_tgt = max(len(t) for _, t in sample_sub)
                src_rows = [s[:max_src] + [PAD_ID] * max(0, max_src - len(s)) for s, _ in sample_sub]
                tgt_rows = [t[:max_tgt] + [PAD_ID] * max(0, max_tgt - len(t)) for _, t in sample_sub]
                src_t = torch.tensor(src_rows, dtype=torch.long)
                tgt_t = torch.tensor(tgt_rows, dtype=torch.long)
                if tgt_t.shape[1] >= 2:
                    opt_subgoal.zero_grad()
                    with torch.no_grad():
                        enc_state = what_net.encode_state(src_t)
                    sub_logits = subgoal_net(enc_state.detach(), tgt_t[:, :-1])
                    loss_sub = F.cross_entropy(
                        sub_logits.reshape(-1, sub_logits.shape[-1]),
                        tgt_t[:, 1:].reshape(-1),
                        ignore_index=PAD_ID,
                    )
                    loss_sub.backward()
                    torch.nn.utils.clip_grad_norm_(subgoal_net.parameters(), 1.0)
                    opt_subgoal.step()

        denom = max(1, batches)
        final_loss = epoch_loss / denom
        for sch in schedulers:
            sch.step()
        emit(
            stage="training",
            label=(
                f"Training 4-Mind Debate: Epoch {ep_idx}/{epochs} "
                f"(what={what_ep/denom:.3f}, whom={whom_ep/denom:.3f}, "
                f"why={why_ep/denom:.3f}, main={main_ep/denom:.3f})"
            ),
            percent=25.0 + 40.0 * (ep_idx / max(1, epochs)),
            epoch=ep_idx,
            loss=final_loss,
        )

    pure_probe_brain = FourMindBrain(
        what_net=what_net,
        whom_net=whom_net,
        why_net=why_net,
        main_net=main_net,
        subgoal_net=subgoal_net,
        neural_blend=1.0,
    )
    emit(
        stage="pure_nn_eval",
        label=f"Testing Pure-NN autonomy (blend=1.0, 0/{total_arena})",
        percent=65.0,
        epoch=epochs,
        loss=final_loss,
        eval_done=0,
        eval_total=total_arena,
    )
    pure_nn_eval = evaluate_brain_on_arena(
        store,
        pure_probe_brain,
        problems=arena_problems,
        progress_cb=lambda done, tot: emit(
            stage="pure_nn_eval",
            label=f"Testing Pure-NN autonomy (blend=1.0, {done}/{tot})",
            percent=65.0 + 7.0 * (done / max(1, tot)),
            epoch=epochs,
            loss=final_loss,
            eval_done=done,
            eval_total=tot,
        ),
    )

    known_r1_traps = 2 if use_hard_suite else None
    if neural_blend is not None:
        blend = neural_blend
    elif prev_blend < 0.75:
        blend = min(0.75, prev_blend + 0.02)
    elif _preserves_safety(old_eval, pure_nn_eval, arena_problems, known_trap_count=known_r1_traps):
        blend = min(0.95, prev_blend + 0.03)
    elif (
        pure_nn_eval.solved_verified >= max(1, old_eval.solved_verified - 1)
        and pure_nn_eval.rejected_traps_caught
        >= _min_required_traps(old_eval, pure_nn_eval, arena_problems, known_trap_count=known_r1_traps)
        and prev_blend < 0.90
    ):
        blend = min(0.92, prev_blend + 0.015)
    else:
        blend = prev_blend

    candidate_brain = FourMindBrain(
        what_net=what_net,
        whom_net=whom_net,
        why_net=why_net,
        main_net=main_net,
        subgoal_net=subgoal_net,
        neural_blend=max(0.05, min(0.95, blend)),
    )
    emit(
        stage="gatekeeper_eval",
        label=f"Testing new brain on Arena (0/{total_arena}, blend={candidate_brain.neural_blend:.2f})",
        percent=72.0,
        epoch=epochs,
        loss=final_loss,
        eval_done=0,
        eval_total=total_arena,
    )
    new_eval = evaluate_brain_on_arena(
        store,
        candidate_brain,
        problems=arena_problems,
        progress_cb=lambda done, tot: emit(
            stage="gatekeeper_eval",
            label=f"Testing new brain on Arena ({done}/{tot})",
            percent=72.0 + 14.0 * (done / max(1, tot)),
            epoch=epochs,
            loss=final_loss,
            eval_done=done,
            eval_total=tot,
        ),
    )
    new_hard_eval: ArenaEvaluation | None = (
        evaluate_brain_on_arena(store, candidate_brain, problems=ARENA_HARD_BENCHMARK, max_cycles=12)
        if use_hard_suite
        else None
    )
    pure_hard_eval: ArenaEvaluation | None = (
        evaluate_brain_on_arena(store, pure_probe_brain, problems=ARENA_HARD_BENCHMARK, max_cycles=12)
        if use_hard_suite
        else None
    )

    emit(
        stage="multi_eval",
        label="Auditing Rung 2 + Rung 3 + Lean 4 & unlocked Mastery Tiers...",
        percent=86.0,
        epoch=epochs,
        loss=final_loss,
        eval_done=total_arena,
        eval_total=total_arena,
    )
    multi_eval = evaluate_multi_rung_arena(
        store,
        candidate_brain,
        run_lean4=run_lean4,
        progress_cb=lambda done, tot: emit(
            stage="multi_eval",
            label=f"Multi-rung R2+R3+Lean4 audit ({done}/{tot})",
            percent=86.0 + 6.0 * (done / max(1, tot)),
            epoch=epochs,
            loss=final_loss,
            eval_done=done,
            eval_total=tot,
        ),
    )
    cur_tiers_map = store.get_curriculum_tiers()
    rot_seed = (
        int(eval_seed)
        if eval_seed is not None
        else ((len(store.list_checkpoint_history(limit=1000)) + 1) * 7919 + int(time.time() * 1000) % 100000)
    )
    tier_eval_seed = rot_seed if rotate_eval else 0
    tiered_eval: TieredMasteryReport | None = None
    rot_old_eval: ArenaEvaluation | None = None
    rot_new_eval: ArenaEvaluation | None = None
    rot_pure_eval: ArenaEvaluation | None = None
    if evaluate_tiers:
        emit(
            stage="multi_eval",
            label="Evaluating Tiered Mastery (Rungs 1–3 T1–T5)...",
            percent=92.5,
            epoch=epochs,
            loss=final_loss,
            eval_done=total_arena,
            eval_total=total_arena,
        )
        tiered_eval = evaluate_tiered_mastery(
            store,
            candidate_brain,
            {k: int(v["tier"]) for k, v in cur_tiers_map.items()},
            per_rung=4,
            run_lean4=run_lean4,
            eval_seed=tier_eval_seed,
        )
        if rotate_eval:
            emit(
                stage="multi_eval",
                label="Testing Rotating Unseen Probe Set (1/3 champion)...",
                percent=94.0,
                epoch=epochs,
                loss=final_loss,
                eval_done=total_arena,
                eval_total=total_arena,
            )
            rotating_probs = generate_rotating_r1_probe_set(
                rot_seed,
                tier=int(cur_tiers_map["r1"]["tier"]),
                per_family=1,
            )
            rot_old_eval = evaluate_brain_on_arena(store, current_brain, problems=rotating_probs, max_cycles=10)
            emit(
                stage="multi_eval",
                label="Testing Rotating Unseen Probe Set (2/3 candidate)...",
                percent=95.0,
                epoch=epochs,
                loss=final_loss,
                eval_done=total_arena,
                eval_total=total_arena,
            )
            rot_new_eval = evaluate_brain_on_arena(store, candidate_brain, problems=rotating_probs, max_cycles=10)
            emit(
                stage="multi_eval",
                label="Testing Rotating Unseen Probe Set (3/3 Pure-NN)...",
                percent=96.0,
                epoch=epochs,
                loss=final_loss,
                eval_done=total_arena,
                eval_total=total_arena,
            )
            rot_pure_eval = evaluate_brain_on_arena(store, pure_probe_brain, problems=rotating_probs, max_cycles=10)

    between_summary = store.get_between_lesson_summary()
    active_ckpt = store.get_active_checkpoint()
    old_ckpt_metrics = (active_ckpt or {}).get("metrics") or {}
    # If active champion predates metrics_json (e.g. legacy checkpoint), baseline it once
    if active_ckpt is not None and not old_ckpt_metrics:
        old_pure_eval = evaluate_brain_on_arena(
            store,
            _as_pure_nn_brain(current_brain),
            problems=arena_problems,
        )
        old_multi_eval = evaluate_multi_rung_arena(
            store,
            current_brain,
            run_lean4=run_lean4,
        )
        old_tiered_eval = (
            evaluate_tiered_mastery(
                store,
                current_brain,
                {k: int(v["tier"]) for k, v in cur_tiers_map.items()},
                per_rung=4,
                run_lean4=run_lean4,
                eval_seed=tier_eval_seed,
            )
            if evaluate_tiers
            else None
        )
        old_ckpt_metrics = {
            "r1_pure_nn_score": round(old_pure_eval.score, 6),
            "r3_lean_first_try_rate": round(old_multi_eval.r3_lean_first_try_rate, 4),
            "tiered_combined_rate": round(old_tiered_eval.combined_rate, 4) if old_tiered_eval else 0.0,
        }

    emit(
        stage="saving",
        label="Finalizing checkpoint & Gatekeeper verdict...",
        percent=97.0,
        epoch=epochs,
        loss=final_loss,
        eval_done=total_arena,
        eval_total=total_arena,
    )

    # Gatekeeper promotion rule: preserve Arena solves & true traps AND non-regression on rotating unseen R1 problems
    safety_ok = _preserves_safety(
        old_eval,
        new_eval,
        arena_problems,
        known_trap_count=known_r1_traps,
    )
    rotating_ok = True
    if rot_old_eval is not None and rot_new_eval is not None:
        rot_acc_new = rot_new_eval.solved_verified + rot_new_eval.rejected_traps_caught
        rot_acc_old = rot_old_eval.solved_verified + rot_old_eval.rejected_traps_caught
        rotating_ok = rot_acc_new >= rot_acc_old

    score_pass = new_eval.score >= old_eval.score - 1e-6
    blend_stepped = float(getattr(candidate_brain, "neural_blend", 0.0)) > float(prev_blend) + 1e-4
    score_tol = 0.025 if blend_stepped else 0.015
    tiers_ready_to_ratchet = (
        tiered_eval is not None
        and tiered_eval.combined_rate >= 0.90
        and min(tiered_eval.r1_tier, tiered_eval.r2_tier, tiered_eval.r3_tier) < store.MAX_CURRICULUM_TIER
    )
    pure_acc_new = pure_nn_eval.solved_verified + pure_nn_eval.rejected_traps_caught
    old_acc = old_eval.solved_verified + old_eval.rejected_traps_caught
    multi_progress = (
        new_eval.score >= old_eval.score - score_tol
        and (
            blend_stepped
            or tiers_ready_to_ratchet
            or (
                "r1_pure_nn_score" in old_ckpt_metrics
                and pure_nn_eval.score > float(old_ckpt_metrics["r1_pure_nn_score"]) + 0.005
            )
            or (pure_acc_new >= max(15, old_acc) and pure_nn_eval.solved_verified >= old_eval.solved_verified)
            or (
                "r3_lean_first_try_rate" in old_ckpt_metrics
                and multi_eval.r3_lean_first_try_rate > float(old_ckpt_metrics["r3_lean_first_try_rate"]) + 0.05
            )
            or (
                tiered_eval is not None
                and "tiered_combined_rate" in old_ckpt_metrics
                and tiered_eval.combined_rate > float(old_ckpt_metrics["tiered_combined_rate"]) + 0.05
            )
            or (
                new_hard_eval is not None
                and old_hard_eval is not None
                and (
                    new_hard_eval.solved_verified > old_hard_eval.solved_verified
                    or new_hard_eval.score > old_hard_eval.score + 0.005
                )
            )
        )
    )
    hard_ok = (
        new_hard_eval is None
        or old_hard_eval is None
        or _preserves_safety(
            old_hard_eval,
            new_hard_eval,
            ARENA_HARD_BENCHMARK,
            known_trap_count=2,
        )
    )
    gate_pass = bool(safety_ok and rotating_ok and hard_ok and (score_pass or multi_progress))
    promoted = gate_pass if require_gatekeeper else True
    store.mark_traces_learned()

    graduations: list[str] = []
    if tiered_eval is not None:
        graduations = _advance_curriculum_tiers(
            store,
            tiered_eval,
            promoted=promoted,
            lean_first_try=multi_eval.r3_lean_first_try_rate,
            lean_checked=run_lean4 and multi_eval.r3_lean_attempts > 0,
        )

    metrics: dict[str, Any] = {
        "r1_blend_solved": new_eval.solved_verified,
        "r1_blend_traps": new_eval.rejected_traps_caught,
        "r1_blend_total": new_eval.total_problems,
        "r1_blend_cycles": new_eval.total_cycles,
        "r1_blend_score": round(new_eval.score, 6),
        "r1_old_solved": old_eval.solved_verified,
        "r1_old_score": round(old_eval.score, 6),
        "r1_pure_nn_solved": pure_nn_eval.solved_verified,
        "r1_pure_nn_traps": pure_nn_eval.rejected_traps_caught,
        "r1_pure_nn_total": pure_nn_eval.total_problems,
        "r1_pure_nn_cycles": pure_nn_eval.total_cycles,
        "r1_pure_nn_score": round(pure_nn_eval.score, 6),
        "neural_blend": round(float(getattr(candidate_brain, "neural_blend", 0.0)), 4),
        "eval_rotation_seed": rot_seed,
        "rotating_r1_acc": (rot_new_eval.solved_verified + rot_new_eval.rejected_traps_caught) if rot_new_eval else None,
        "rotating_r1_pure_acc": (rot_pure_eval.solved_verified + rot_pure_eval.rejected_traps_caught) if rot_pure_eval else None,
        "rotating_r1_total": rot_new_eval.total_problems if rot_new_eval else None,
        "r2_proved": multi_eval.r2_proved,
        "r2_refuted": multi_eval.r2_refuted,
        "r2_total": multi_eval.r2_total,
        "r2_cycles": multi_eval.r2_cycles,
        "r3_proved": multi_eval.r3_proved,
        "r3_refuted": multi_eval.r3_refuted,
        "r3_total": multi_eval.r3_total,
        "r3_lean4": multi_eval.r3_lean4,
        "r3_lean_attempts": multi_eval.r3_lean_attempts,
        "r3_lean_first_try_rate": round(multi_eval.r3_lean_first_try_rate, 4),
        "r3_neural_winner_rate": round(multi_eval.r3_neural_winner_rate, 4),
        "multi_rung_score": round(multi_eval.combined_score, 6),
        "tiered_r1_tier": tiered_eval.r1_tier if tiered_eval else int(cur_tiers_map["r1"]["tier"]),
        "tiered_r2_tier": tiered_eval.r2_tier if tiered_eval else int(cur_tiers_map["r2"]["tier"]),
        "tiered_r3_tier": tiered_eval.r3_tier if tiered_eval else int(cur_tiers_map["r3"]["tier"]),
        "tiered_r1_pass_rate": round(tiered_eval.r1_pass_rate, 4) if tiered_eval else None,
        "tiered_r1_pure_pass_rate": round(tiered_eval.r1_pure_pass_rate, 4) if tiered_eval else None,
        "tiered_r2_pass_rate": round(tiered_eval.r2_pass_rate, 4) if tiered_eval else None,
        "tiered_r3_pass_rate": round(tiered_eval.r3_pass_rate, 4) if tiered_eval else None,
        "tiered_combined_rate": round(tiered_eval.combined_rate, 4) if tiered_eval else None,
        "tier_graduations": graduations,
        "hard_blend_solved": new_hard_eval.solved_verified if new_hard_eval else None,
        "hard_blend_traps": new_hard_eval.rejected_traps_caught if new_hard_eval else None,
        "hard_blend_total": new_hard_eval.total_problems if new_hard_eval else None,
        "hard_blend_score": round(new_hard_eval.score, 6) if new_hard_eval else None,
        "hard_old_score": round(old_hard_eval.score, 6) if old_hard_eval else None,
        "hard_pure_nn_solved": pure_hard_eval.solved_verified if pure_hard_eval else None,
        "hard_pure_nn_score": round(pure_hard_eval.score, 6) if pure_hard_eval else None,
        "between_lesson": between_summary,
    }

    ckpt_root = Path(checkpoint_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time())
    candidate_path = ckpt_root / f"brain_{stamp}.pt"
    candidate_brain.save(
        candidate_path,
        extra_meta={
            "arena_score": new_eval.score,
            "solved_verified": new_eval.solved_verified,
            "final_loss": final_loss,
            "pure_nn_score": pure_nn_eval.score,
            "multi_rung_score": multi_eval.combined_score,
            "tiered_combined_rate": metrics["tiered_combined_rate"],
        },
    )

    active_path_str = str(candidate_path)
    if promoted:
        active_file = ckpt_root / "active_brain.pt"
        candidate_brain.save(active_file)
        active_path_str = str(active_file)

    grad_suffix = f" [UNLOCKED: {', '.join(graduations)}]" if graduations else ""
    if promoted and gate_pass:
        note = (
            f"Promoted (old={old_eval.solved_verified}/{old_eval.total_problems} score={old_eval.score:.3f} "
            f"-> new={new_eval.solved_verified}/{new_eval.total_problems} score={new_eval.score:.3f}, "
            f"pure_nn={pure_nn_eval.solved_verified}/{pure_nn_eval.total_problems}@{pure_nn_eval.score:.3f}, "
            f"R2={multi_eval.r2_proved}+{multi_eval.r2_refuted}/{multi_eval.r2_total}, "
            f"R3={multi_eval.r3_proved}+{multi_eval.r3_refuted}/{multi_eval.r3_total} Lean4={multi_eval.r3_lean4})"
            f"{grad_suffix}"
        )
    elif promoted:
        note = (
            f"Promoted (manual override; old={old_eval.score:.3f} -> new={new_eval.score:.3f}, "
            f"pure_nn={pure_nn_eval.score:.3f}, multi={multi_eval.combined_score:.2f}){grad_suffix}"
        )
    else:
        note = (
            f"Rejected by Gatekeeper (old={old_eval.score:.3f} vs new={new_eval.score:.3f}, "
            f"pure_nn={pure_nn_eval.score:.3f}, multi={multi_eval.combined_score:.2f})"
        )
    store.record_checkpoint(
        path=active_path_str,
        arena_score=new_eval.score,
        solved_count=new_eval.solved_verified,
        total_eval=new_eval.total_problems,
        promoted=promoted,
        notes=note,
        metrics=metrics,
    )
    if export_jsonl_dir is not None:
        store.export_theorem_jsonl(out_dir=export_jsonl_dir)
    _prune_old_checkpoints(ckpt_root, keep_recent=24)
    store.periodic_maintenance()
    emit(
        stage="done",
        label=note,
        percent=100.0,
        epoch=epochs,
        loss=final_loss,
        eval_done=total_arena,
        eval_total=total_arena,
    )

    return SleepReport(
        trained=True,
        reason=note,
        sample_count=len(balanced),
        positive_count=len(pos),
        negative_count=len(neg),
        epochs=epochs,
        final_loss=final_loss,
        old_eval=old_eval,
        new_eval=new_eval,
        promoted=promoted,
        checkpoint_path=active_path_str,
        pure_nn_eval=pure_nn_eval,
        multi_rung_eval=multi_eval,
        tiered_eval=tiered_eval,
    )
