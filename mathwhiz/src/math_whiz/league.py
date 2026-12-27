"""Competitive Daily League, Deterministic Trace Replayer, and Adversarial Debate Judge.

Allows bots running locally (e.g., on your SER5) or remotely to submit reproducible
Think-Trace Packets for daily challenges, deterministically replays every step,
runs bot-vs-bot Critic completeness challenges, crowns the daily best solve with
a clear argument log, and feeds winning strategies back into Sleep training.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import sympy as sp

from math_whiz.hunter import EquationHunter
from math_whiz.investigator import (
    BrainScorer,
    EvidenceHeuristicScorer,
    ScientificInvestigator,
    build_candidate_features,
    _count_structural_hazards,
)
from math_whiz.memory import ExperienceStore
from math_whiz.sandbox import (
    MOVE_TYPES,
    create_initial_state,
    equations_from_strs,
    execute_move,
    expr_complexity,
    is_sympy_stumper,
    probe_state,
)
from math_whiz.state import CandidateMove, ChalkboardState, InvestigationReport, Verdict
from math_whiz.tokenizer import (
    canonical_signature_text,
    encode_equations,
    extract_structural_signature,
)
from math_whiz.trainer import load_active_brain
from math_whiz.verifier import verify_candidates


def current_day_key() -> str:
    """Return local calendar day key YYYY-MM-DD."""
    return dt.date.today().isoformat()


@dataclass(frozen=True)
class SubmissionPacket:
    """Portable, replayable competition submission containing full Think Trace."""

    bot_id: str
    display_name: str
    specialty: str
    day_key: str
    equations: tuple[str, ...]
    verdict: str
    solutions: list[dict[str, str]]
    cycles_used: int
    trace_steps: list[dict[str, Any]]
    challenge_id: int | None = None
    title: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "bot_id": self.bot_id,
            "display_name": self.display_name,
            "specialty": self.specialty,
            "day_key": self.day_key,
            "equations": list(self.equations),
            "verdict": self.verdict,
            "solutions": self.solutions,
            "cycles_used": self.cycles_used,
            "trace_steps": self.trace_steps,
            "challenge_id": self.challenge_id,
            "title": self.title,
        }


@dataclass(frozen=True)
class ReplayResult:
    """Result of server-side deterministic replay and independent Gate 2 verification."""

    replay_ok: bool
    note: str
    verified_verdict: Verdict
    verified_solutions: list[dict[str, str]]
    exact_symbolic_count: int
    peak_complexity: int
    replay_steps_executed: int


@dataclass
class BiasedCompetitorScorer:
    """Wraps a base BrainScorer with explicit tactical specialization biases."""

    base: BrainScorer
    move_biases: dict[str, float] = field(default_factory=dict)

    def score_candidates(
        self,
        state_tokens: list[int],
        move_type_ids: list[int],
        candidate_features: list[list[float]],
    ) -> tuple[list[float], float, float]:
        scores, val, abstain = self.base.score_candidates(
            state_tokens,
            move_type_ids,
            candidate_features,
        )
        adjusted: list[float] = []
        for mid, sc in zip(move_type_ids, scores):
            mname = MOVE_TYPES[mid] if 0 <= mid < len(MOVE_TYPES) else ""
            adjusted.append(sc + self.move_biases.get(mname, 0.0))
        return adjusted, val, abstain


def packet_from_report(
    *,
    bot_id: str,
    display_name: str,
    specialty: str,
    day_key: str,
    report: InvestigationReport,
    challenge_id: int | None = None,
    title: str = "",
) -> SubmissionPacket:
    """Serialize an InvestigationReport into a replayable SubmissionPacket."""
    trace_steps: list[dict[str, Any]] = []
    for s in report.steps:
        chosen = s.hypothesis.chosen
        trace_steps.append(
            {
                "cycle": s.cycle,
                "branch_id": s.branch_id,
                "produced_branch_ids": list(s.produced_branch_ids),
                "stage_summary": s.stage_summary,
                "probe_note": s.probe_note,
                "compared_candidates": s.compared_candidates,
                "move_type": chosen.move.move_type if chosen else "ABSTAIN",
                "move_params": dict(chosen.move.params) if chosen else {},
                "move_target": chosen.move.target_desc if chosen else "",
                "evidence_reasons": list(chosen.reasons) if chosen else [],
                "debate_notes": list(s.debate_notes),
                "mind_weights": dict(s.mind_weights),
                "abstain_reason": s.hypothesis.abstain_reason,
                "experiment_ok": s.experiment_ok,
                "experiment_note": s.experiment_note,
                "complexity_before": s.complexity_before,
                "complexity_after": s.complexity_after,
            }
        )
    return SubmissionPacket(
        bot_id=bot_id,
        display_name=display_name,
        specialty=specialty,
        day_key=day_key,
        equations=report.equations,
        verdict=report.verdict.value,
        solutions=[dict(d) for d in report.solutions],
        cycles_used=report.cycles_used,
        trace_steps=trace_steps,
        challenge_id=challenge_id,
        title=title,
    )


def _count_exact_symbolic_solutions(solutions: Sequence[dict[str, str]]) -> int:
    """Count solutions expressed purely in exact symbolic form (no decimal float approximation)."""
    exact = 0
    for sol in solutions:
        is_exact = True
        for val_str in sol.values():
            try:
                expr = sp.sympify(val_str)
                if expr.has(sp.Float):
                    is_exact = False
                    break
            except Exception:
                is_exact = False
                break
        if is_exact:
            exact += 1
    return exact


def replay_and_verify_submission(packet: SubmissionPacket) -> ReplayResult:
    """Deterministically replay every algebraic step in a bot's trace and run Gate 2."""
    try:
        init_state = create_initial_state(packet.equations)
    except Exception as exc:
        return ReplayResult(False, f"Invalid equation payload: {exc}", Verdict.REJECTED, [], 0, 0, 0)

    branch_map: dict[int, ChalkboardState] = {0: init_state}
    peak_c = expr_complexity(equations_from_strs(init_state.original_eq_strs))
    solved_branches: list[tuple[ChalkboardState, list[dict[str, str]]]] = []
    executed = 0
    had_rejected = False

    for step in packet.trace_steps:
        move_type = str(step.get("move_type", "ABSTAIN"))
        if move_type == "ABSTAIN" or not step.get("experiment_ok", False):
            continue
        bid = int(step.get("branch_id", 0))
        cur_state = branch_map.get(bid)
        if cur_state is None:
            return ReplayResult(
                False,
                f"Replay failed at cycle {step.get('cycle')}: unknown branch {bid}",
                Verdict.REJECTED,
                [],
                0,
                peak_c,
                executed,
            )

        move = CandidateMove(
            move_type=move_type,
            target_desc=str(step.get("move_target", "")),
            params=dict(step.get("move_params", {})),
        )
        out = execute_move(cur_state, move, dry_run=False)
        if not out.applied:
            return ReplayResult(
                False,
                f"Replay rejected illegal/failed move {move_type} at cycle {step.get('cycle')}: {out.note}",
                Verdict.REJECTED,
                [],
                0,
                peak_c,
                executed,
            )

        executed += 1
        if out.proved_impossible:
            had_rejected = True
        if out.candidate_solutions:
            solved_branches.append((cur_state, list(out.candidate_solutions)))
        elif out.new_states:
            prod_ids = step.get("produced_branch_ids", [])
            if isinstance(prod_ids, list) and len(prod_ids) == len(out.new_states):
                for pid, ns in zip(prod_ids, out.new_states):
                    branch_map[int(pid)] = ns
                    peak_c = max(peak_c, expr_complexity(equations_from_strs(ns.active_eq_strs)))
            else:
                branch_map[bid] = out.new_states[0]
                peak_c = max(peak_c, expr_complexity(equations_from_strs(out.new_states[0].active_eq_strs)))

    # Independently run Gate 2 across replayed branch candidate pools
    verified_pool: list[dict[str, str]] = []
    for br_state, raw_sols in solved_branches:
        rec = verify_candidates(br_state, raw_sols)
        if rec.rejected_candidates:
            had_rejected = True
        for sol in rec.verified_solutions:
            if sol not in verified_pool:
                verified_pool.append(sol)

    if verified_pool:
        final_rec = verify_candidates(init_state, verified_pool)
        ver_sols = [dict(d) for d in final_rec.verified_solutions]
        exact_cnt = _count_exact_symbolic_solutions(ver_sols)
        return ReplayResult(
            True,
            f"Replay confirmed {len(ver_sols)} verified solution(s) in {executed} legal steps",
            final_rec.verdict,
            ver_sols,
            exact_cnt,
            peak_c,
            executed,
        )

    final_verdict = Verdict.REJECTED if had_rejected else Verdict.UNSOLVED
    note = (
        "Replay confirmed all candidates were extraneous/invalid (trap caught)"
        if had_rejected
        else "Replay executed legally with no verified solutions"
    )
    return ReplayResult(True, note, final_verdict, [], 0, peak_c, executed)


def _solution_set_signature(solutions: Sequence[dict[str, str]]) -> set[tuple[tuple[str, str], ...]]:
    """Convert solutions into canonical float/str tuples to compare completeness across bots."""
    sigs: set[tuple[tuple[str, str], ...]] = set()
    for sol in solutions:
        items: list[tuple[str, str]] = []
        for k in sorted(sol.keys()):
            try:
                val = complex(sp.sympify(sol[k]).evalf(25))
                items.append((k, f"{val.real:.10g}"))
            except Exception:
                items.append((k, str(sol[k])))
        sigs.add(tuple(items))
    return sigs


def _score_submission(
    *,
    verdict: str,
    replay_ok: bool,
    solutions_count: int,
    exact_symbolic_count: int,
    cycles_used: int,
    peak_complexity: int,
    is_impossible_problem: bool,
) -> float:
    """Objective 'Best of the Bunch' score rewarding truth, completeness, exactness, and elegance."""
    if not replay_ok:
        return -100.0
    if is_impossible_problem:
        # On impossible equations (0 real solutions anywhere), catching the trap beats false positives
        if verdict == Verdict.REJECTED.value:
            return 85.0 - min(25.0, cycles_used * 1.2)
        if verdict == Verdict.UNSOLVED.value:
            return 25.0
        return -50.0

    base = 0.0
    if verdict == Verdict.VERIFIED.value:
        base = 100.0
    elif verdict == Verdict.PARTIAL.value:
        base = 55.0
    elif verdict == Verdict.REJECTED.value:
        base = 10.0
    else:
        return 0.0

    exact_bonus = 15.0 * (exact_symbolic_count / max(1, solutions_count))
    economy_bonus = max(0.0, 20.0 - cycles_used * 1.5)
    simplicity_bonus = max(0.0, 10.0 - peak_complexity * 0.15)
    return round(base + exact_bonus + economy_bonus + simplicity_bonus, 3)


def submit_to_league(store: ExperienceStore, packet: SubmissionPacket) -> dict[str, Any]:
    """Register bot, replay Think Trace deterministically, and store submission."""
    store.upsert_bot(
        bot_id=packet.bot_id,
        display_name=packet.display_name,
        specialty=packet.specialty,
    )

    if packet.challenge_id is None:
        eqs = equations_from_strs(create_initial_state(packet.equations).original_eq_strs)
        sig = canonical_signature_text(eqs)
        challenge_id = store.upsert_daily_challenge(
            day_key=packet.day_key,
            canonical_sig=sig,
            equations=packet.equations,
            source="community_submission",
            title=packet.title or " ; ".join(packet.equations)[:64],
        )
    else:
        challenge_id = packet.challenge_id

    replay = replay_and_verify_submission(packet)
    init_score = _score_submission(
        verdict=replay.verified_verdict.value,
        replay_ok=replay.replay_ok,
        solutions_count=len(replay.verified_solutions),
        exact_symbolic_count=replay.exact_symbolic_count,
        cycles_used=packet.cycles_used,
        peak_complexity=replay.peak_complexity,
        is_impossible_problem=False,
    )

    sub_id = store.add_league_submission(
        challenge_id=challenge_id,
        bot_id=packet.bot_id,
        day_key=packet.day_key,
        verdict=replay.verified_verdict.value,
        replay_ok=replay.replay_ok,
        replay_note=replay.note,
        solutions=replay.verified_solutions,
        trace_steps=packet.trace_steps,
        cycles_used=packet.cycles_used,
        peak_complexity=replay.peak_complexity,
        exact_symbolic_count=replay.exact_symbolic_count,
        score=init_score,
    )
    return {
        "submission_id": sub_id,
        "challenge_id": challenge_id,
        "replay_ok": replay.replay_ok,
        "verdict": replay.verified_verdict.value,
        "replay_note": replay.note,
        "score": init_score,
    }


def judge_challenge_debate(store: ExperienceStore, challenge_id: int) -> dict[str, Any]:
    """Run adversarial Critic cross-checks across all submissions and crown Best of the Bunch."""
    challenge = store.get_challenge_by_id(challenge_id)
    if challenge is None:
        raise ValueError(f"Unknown challenge_id: {challenge_id}")
    submissions = store.get_submissions_for_challenge(challenge_id)
    if not submissions:
        return {"challenge_id": challenge_id, "winner_bot_id": None, "summary": "No submissions yet", "arguments": []}

    # 1. Union of all independently verified solutions discovered by any bot
    union_sigs: set[tuple[tuple[str, str], ...]] = set()
    bot_sol_sigs: dict[int, set[tuple[tuple[str, str], ...]]] = {}
    discoverers_by_sig: dict[tuple[tuple[str, str], ...], list[str]] = {}

    for sub in submissions:
        if not sub["replay_ok"]:
            bot_sol_sigs[sub["id"]] = set()
            continue
        sigs = _solution_set_signature(sub["solutions"])
        bot_sol_sigs[sub["id"]] = sigs
        for s in sigs:
            union_sigs.add(s)
            discoverers_by_sig.setdefault(s, []).append(sub["bot_id"])

    is_impossible = len(union_sigs) == 0 and any(
        s["replay_ok"] and s["verdict"] == Verdict.REJECTED.value for s in submissions
    )

    arguments: list[str] = []
    critic_bounties: dict[str, int] = {}

    # 2. Adversarial Critic Check: did any bot miss verified roots found by competitors?
    for sub in submissions:
        if not sub["replay_ok"]:
            arguments.append(f"DISQUALIFIED {sub['display_name']}: {sub['replay_note']}")
            sub["score"] = -100.0
            continue

        if not is_impossible and union_sigs:
            missing = union_sigs - bot_sol_sigs[sub["id"]]
            if missing and sub["verdict"] in (Verdict.VERIFIED.value, Verdict.PARTIAL.value):
                sub["verdict"] = Verdict.PARTIAL.value
                sub["critic_downgraded"] = True
                critics = sorted({b for m in missing for b in discoverers_by_sig.get(m, []) if b != sub["bot_id"]})
                critic_str = ", ".join(critics) if critics else "League Critic"
                sub["critic_note"] = (
                    f"Critic challenge by [{critic_str}]: missed {len(missing)} valid root(s) "
                    f"(found {len(bot_sol_sigs[sub['id']])}/{len(union_sigs)})"
                )
                arguments.append(f"CRITIC CHALLENGE against {sub['display_name']}: {sub['critic_note']}")
                for cb in critics:
                    critic_bounties[cb] = critic_bounties.get(cb, 0) + 1

        sub["score"] = _score_submission(
            verdict=sub["verdict"],
            replay_ok=sub["replay_ok"],
            solutions_count=len(sub["solutions"]),
            exact_symbolic_count=sub["exact_symbolic_count"],
            cycles_used=sub["cycles_used"],
            peak_complexity=sub["peak_complexity"],
            is_impossible_problem=is_impossible,
        )

    submissions.sort(key=lambda s: (s["score"], -s["cycles_used"], s["exact_symbolic_count"]), reverse=True)
    winner = submissions[0] if submissions and submissions[0]["score"] > 0 else None

    if winner is not None:
        win_steps = [st.get("move_type") for st in winner["trace_steps"] if st.get("experiment_ok")]
        path_preview = " -> ".join(win_steps[:4]) if win_steps else "direct"
        if is_impossible:
            summary = (
                f"Winner: {winner['display_name']} (score {winner['score']:.1f}) — "
                f"proved no valid solutions exist & rejected extraneous trap via [{path_preview}]"
            )
        else:
            summary = (
                f"Winner: {winner['display_name']} (score {winner['score']:.1f}) — "
                f"verified {len(winner['solutions'])}/{len(union_sigs)} root(s) "
                f"(exact_symbolic={winner['exact_symbolic_count']}) in {winner['cycles_used']} cycle(s), "
                f"peak AST={winner['peak_complexity']} via [{path_preview}]"
            )
        arguments.insert(0, summary)
        if len(submissions) > 1:
            runner = submissions[1]
            arguments.append(
                f"Runner-up: {runner['display_name']} (score {runner['score']:.1f}, "
                f"verdict={runner['verdict']}, exact={runner['exact_symbolic_count']}, "
                f"cycles={runner['cycles_used']}, peak AST={runner['peak_complexity']})"
            )
    else:
        summary = "No bot verified a passing solution on this challenge today."
        arguments.insert(0, summary)

    # 3. Elo adjustments across competing bots
    elo_deltas: dict[str, float] = {s["bot_id"]: 0.0 for s in submissions}
    if winner is not None and len(submissions) > 1:
        for s in submissions:
            bid = s["bot_id"]
            if bid == winner["bot_id"]:
                elo_deltas[bid] += 18.0
            elif s["verdict"] == Verdict.VERIFIED.value:
                elo_deltas[bid] += 4.0
            elif s["critic_downgraded"]:
                elo_deltas[bid] -= 10.0
            else:
                elo_deltas[bid] -= 6.0
        for cb, cnt in critic_bounties.items():
            elo_deltas[cb] = elo_deltas.get(cb, 0.0) + 8.0 * cnt

    store.save_debate_ruling(
        challenge_id=challenge_id,
        day_key=challenge["day_key"],
        winner_submission_id=winner["id"] if winner else None,
        winner_bot_id=winner["bot_id"] if winner else None,
        summary=summary,
        arguments=arguments,
        updated_submissions=submissions,
        elo_deltas=elo_deltas,
        critic_bounties=critic_bounties,
    )
    return {
        "challenge_id": challenge_id,
        "winner_bot_id": winner["bot_id"] if winner else None,
        "summary": summary,
        "arguments": arguments,
        "submissions": submissions,
        "critic_bounties": critic_bounties,
    }


def build_competitor_roster(store: ExperienceStore) -> list[tuple[str, str, str, BrainScorer]]:
    """Build the 4 competing bot styles (your SER5 Neural Brain + 3 distinct specialists)."""
    active_brain = load_active_brain(store)
    heuristic = EvidenceHeuristicScorer()

    return [
        (
            "ser5-neural",
            "SER5 Neural Brain",
            "Adaptive PyTorch policy/value brain trained via Sleep updates",
            active_brain,
        ),
        (
            "sub-hunter",
            "Substitution Hunter",
            "Specializes in algebraic substitutions u=f(x) and factor splitting",
            BiasedCompetitorScorer(
                heuristic,
                {
                    "substitute_subtree": 0.30,
                    "factor_split": 0.25,
                    "numeric_root_refine": -0.15,
                },
            ),
        ),
        (
            "radical-grinder",
            "Radical & Elimination Grinder",
            "Specializes in radical isolation, denominator clearing, and coupled elimination",
            BiasedCompetitorScorer(
                heuristic,
                {
                    "isolate_and_square": 0.28,
                    "clear_denominators": 0.25,
                    "eliminate_variable": 0.30,
                    "log_or_exp_transform": 0.28,
                },
            ),
        ),
        (
            "numeric-scout",
            "Numeric Probe Critic",
            "Specializes in fast numerical bracketing and missed-root Critic sweeps",
            BiasedCompetitorScorer(
                heuristic,
                {
                    "numeric_root_refine": 0.35,
                    "expand_simplify": 0.15,
                },
            ),
        ),
    ]


def ensure_daily_challenges(
    store: ExperienceStore,
    *,
    day_key: str | None = None,
    count: int = 4,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Ensure today's challenge slate exists using curated + freshly forged stumpers."""
    dkey = day_key or current_day_key()
    existing = store.get_daily_challenges(dkey)
    if len(existing) >= count:
        return existing[:count]

    hunter = EquationHunter(store=store, seed=seed)
    rng = random.Random(seed)

    # Mix curated non-trivial problems and newly forged SymPy stumpers
    slate_candidates: list[tuple[str, tuple[str, ...], str]] = [
        ("Daily Radical Trap", ("sqrt(x + 3) + sqrt(2*x - 1) = 7",), "curated:radical_sum"),
        ("Reciprocal Hidden Quadratic", ("(x + 1/x)**2 - 5*(x + 1/x) + 6 = 0",), "curated:reciprocal"),
        ("Impossible Radical Trap", ("sqrt(x + 2) + 4 = 1",), "curated:trap"),
        ("Transcendental Crossing", ("cos(x) - x/2 = 0",), "curated:trig"),
        ("Coupled 4-Var System", ("a + b = 5", "b + c = 7", "c + d = 9", "a*d - b = 1"), "curated:4var"),
    ]
    for title, eqs, src in slate_candidates:
        if len(store.get_daily_challenges(dkey)) >= count:
            break
        eq_objs = equations_from_strs(create_initial_state(eqs).original_eq_strs)
        store.upsert_daily_challenge(
            day_key=dkey,
            canonical_sig=canonical_signature_text(eq_objs),
            equations=eqs,
            source=src,
            title=title,
        )

    needed = max(0, count - len(store.get_daily_challenges(dkey)))
    if needed > 0:
        forged = hunter.hunt(target_count=needed, prefer_stumpers=True, max_attempts=25)
        for idx, h in enumerate(forged):
            store.upsert_daily_challenge(
                day_key=dkey,
                canonical_sig=h.canonical_sig,
                equations=h.equations,
                source=h.source,
                title=f"Forged {h.source.split(':')[-1]} #{rng.randint(100, 999) + idx}",
            )

    return store.get_daily_challenges(dkey)


def run_daily_league_round(
    store: ExperienceStore,
    *,
    day_key: str | None = None,
    challenge_count: int = 4,
    max_cycles: int = 12,
) -> list[dict[str, Any]]:
    """Run all competing bot styles against today's challenges and debate the winners."""
    dkey = day_key or current_day_key()
    challenges = ensure_daily_challenges(store, day_key=dkey, count=challenge_count)
    roster = build_competitor_roster(store)

    rulings: list[dict[str, Any]] = []
    for ch in challenges:
        for bot_id, display_name, specialty, scorer in roster:
            inv = ScientificInvestigator(store=store, brain=scorer)
            report = inv.investigate(
                ch["equations"],
                max_cycles=max_cycles,
                record_memory=(bot_id == "ser5-neural"),
            )
            pkt = packet_from_report(
                bot_id=bot_id,
                display_name=display_name,
                specialty=specialty,
                day_key=dkey,
                report=report,
                challenge_id=ch["id"],
                title=ch["title"],
            )
            submit_to_league(store, pkt)

        ruling = judge_challenge_debate(store, ch["id"])
        rulings.append(
            {
                "challenge_id": ch["id"],
                "title": ch["title"],
                "equations": ch["equations"],
                **ruling,
            }
        )
    return rulings


def _forge_fresh_stumper_challenges(
    store: ExperienceStore,
    *,
    day_key: str,
    count: int = 2,
    tier: int = 3,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Invent fresh SymPy-stumper equations & trap mutations for an Auto-Stumper Duel."""
    from math_whiz.hunter import run_brainstorm_session

    rng = random.Random(seed if seed is not None else int(time.time() * 1000) % 10_000_000)
    existing_sigs = {c["canonical_sig"] for c in store.get_daily_challenges(day_key)}
    forged_rows: list[dict[str, Any]] = []

    # 1. Primary: Adaptive Little-LLM Challenger (`mathwhiz-distill:1.5b` + CodeBot 3.0 / ScienceBot Mk8 mentor coaching)
    if os.environ.get("CHALLENGER_ADAPTIVE_LLM", "1") != "0":
        try:
            from math_whiz.stumper_challenger import forge_adaptive_llm_stumpers

            llm_need = max(1, count)
            llm_res = forge_adaptive_llm_stumpers(
                store,
                day_key=day_key,
                count=llm_need,
                tier=tier,
                existing_sigs=existing_sigs,
                seed=rng.randint(1, 10_000_000),
            )
            for ch in llm_res.get("challenges") or []:
                if len(forged_rows) >= count:
                    break
                existing_sigs.add(ch["canonical_sig"])
                forged_rows.append(ch)
        except Exception:
            pass

    if len(forged_rows) < count:
        bs = run_brainstorm_session(
            store,
            count=max(2, (count - len(forged_rows)) * 2),
            max_cycles=10,
            auto_finetune=False,
            solve_now=False,
            tier=tier,
            seed=rng.randint(1, 10_000_000),
        )
        for item in bs.get("items") or []:
            if len(forged_rows) >= count:
                break
            eqs = tuple(str(x) for x in (item.get("equations") or ()))
            if not eqs:
                continue
            try:
                st = create_initial_state(eqs)
                csig = canonical_signature_text(equations_from_strs(st.active_eq_strs))
            except Exception:
                continue
            if csig in existing_sigs:
                continue
            existing_sigs.add(csig)
            src = str(item.get("source") or "brainstorm:mutation")
            tag = src.split(":")[-1]
            cid = store.upsert_daily_challenge(
                day_key=day_key,
                canonical_sig=csig,
                equations=eqs,
                source=f"auto_stumper:{src}",
                title=f"Auto-Stumper ({tag}) #{rng.randint(100, 999)}",
            )
            ch = store.get_challenge_by_id(cid)
            if ch is not None:
                forged_rows.append(ch)

    if len(forged_rows) < count:
        hunter = EquationHunter(store=None, seed=rng.randint(1, 10_000_000))
        extra = hunter.hunt(target_count=count * 2, prefer_stumpers=True, max_attempts=24, tier=tier)
        for h in extra:
            if len(forged_rows) >= count:
                break
            if h.canonical_sig in existing_sigs:
                continue
            existing_sigs.add(h.canonical_sig)
            cid = store.upsert_daily_challenge(
                day_key=day_key,
                canonical_sig=h.canonical_sig,
                equations=h.equations,
                source=f"auto_stumper:{h.source}",
                title=f"Auto-Stumper ({h.source.split(':')[-1]}) #{rng.randint(100, 999)}",
            )
            ch = store.get_challenge_by_id(cid)
            if ch is not None:
                forged_rows.append(ch)

    return forged_rows or ensure_daily_challenges(store, day_key=day_key, count=count)


def _challenge_llm_on_equations(
    equations: Sequence[str],
    *,
    timeout_s: float = 18.0,
) -> dict[str, Any]:
    """Ask the configured LLM to solve a forged equation/system and Gate-2 verify its roots."""
    from math_whiz.stage8_researcher import _resolve_researcher_llm, call_stage8_researcher_json

    base_url, model, _api_key, _is_local = _resolve_researcher_llm()
    if not base_url or not model:
        return {"configured": False, "model": "", "stumped": False, "verdict": "SKIPPED", "verified_count": 0}

    eq_txt = " ; ".join(str(x) for x in equations)
    sys_prompt = (
        "You are competing in a math bot duel. Solve the equation/system over the real numbers carefully "
        "(guard domains/radicals/denominators). Return strict JSON ONLY."
    )
    user_prompt = (
        f"Equations: {eq_txt}\n"
        'Return JSON ONLY: {"verdict": "VERIFIED" or "REJECTED", '
        '"roots": [{"x": "exact expression or number"}]}'
    )
    parsed, used_model = call_stage8_researcher_json(sys_prompt, user_prompt, temperature=0.1, timeout_s=timeout_s)
    if not parsed:
        return {
            "configured": True,
            "model": used_model or model,
            "verdict": "TIMEOUT_OR_EMPTY",
            "verified_count": 0,
            "bogus_count": 0,
            "stumped": True,
        }

    llm_verdict = str(parsed.get("verdict") or "").upper()
    raw_roots = parsed.get("roots") or parsed.get("solutions") or []
    cand_dicts: list[dict[str, str]] = []
    if isinstance(raw_roots, list):
        for r in raw_roots[:12]:
            if isinstance(r, dict):
                cand_dicts.append({str(k): str(v) for k, v in r.items()})
            elif isinstance(r, (int, float, str)):
                cand_dicts.append({"x": str(r)})

    init_state = create_initial_state(tuple(equations))
    vrec = verify_candidates(init_state, cand_dicts) if cand_dicts else None
    verified_sols = list(vrec.verified_solutions) if vrec else []
    bogus_cnt = len(vrec.rejected_candidates) if vrec else 0
    return {
        "configured": True,
        "model": used_model or model,
        "verdict": llm_verdict or ("VERIFIED" if verified_sols else "REJECTED"),
        "verified_solutions": verified_sols,
        "verified_count": len(verified_sols),
        "bogus_count": bogus_cnt,
        "stumped": bool((len(verified_sols) == 0 and llm_verdict != "REJECTED") or bogus_cnt > 0),
    }


def get_auto_stumper_history(store: ExperienceStore, *, limit: int = 12) -> list[dict[str, Any]]:
    """Return recent Auto-Stumper Bot Duel summaries persisted in app_settings."""
    raw = store.get_app_setting("auto_stumper_history", [])
    if not isinstance(raw, list):
        return []
    return list(raw[: max(1, int(limit))])


def run_auto_stumper_duel(
    store: ExperienceStore,
    *,
    day_key: str | None = None,
    challenge_count: int = 2,
    max_cycles: int = 12,
    tier: int | None = None,
    include_llm: bool = True,
) -> dict[str, Any]:
    """Forge fresh stumpers, pit SER5 vs rival bots (+ optional LLM), award Critic Bounties, and sync traces."""
    dkey = day_key or current_day_key()
    tiers = store.get_curriculum_tiers()
    use_tier = int(tier if tier is not None else ((tiers.get("r1") or {}).get("tier", 3) or 3))
    challenges = _forge_fresh_stumper_challenges(store, day_key=dkey, count=challenge_count, tier=use_tier)
    roster = build_competitor_roster(store)

    rulings: list[dict[str, Any]] = []
    ser5_wins = 0
    rivals_stumped = 0
    llm_stumped_count = 0
    critic_bounties_total = 0
    history_entries: list[dict[str, Any]] = []

    for idx, ch in enumerate(challenges):
        for bot_id, display_name, specialty, scorer in roster:
            inv = ScientificInvestigator(store=store, brain=scorer)
            report = inv.investigate(
                ch["equations"],
                max_cycles=max_cycles,
                record_memory=(bot_id == "ser5-neural"),
            )
            pkt = packet_from_report(
                bot_id=bot_id,
                display_name=display_name,
                specialty=specialty,
                day_key=dkey,
                report=report,
                challenge_id=ch["id"],
                title=ch["title"],
            )
            submit_to_league(store, pkt)

        ruling = judge_challenge_debate(store, ch["id"])
        subs = ruling.get("submissions") or []
        ser5_sub = next((s for s in subs if s.get("bot_id") == "ser5-neural"), None)
        ser5_ok = bool(ser5_sub and ser5_sub.get("verdict") in (Verdict.VERIFIED.value, Verdict.REJECTED.value))
        try:
            from math_whiz.stumper_challenger import record_challenger_duel_outcome
            record_challenger_duel_outcome(
                store,
                source=str(ch.get("source") or ""),
                ser5_solved=ser5_ok,
                ser5_cycles=int((ser5_sub or {}).get("cycles_used") or 1),
                ser5_critic_downgraded=bool((ser5_sub or {}).get("critic_downgraded")),
            )
        except Exception:
            pass
        stumped_names = [
            str(s.get("display_name") or s.get("bot_id"))
            for s in subs
            if s.get("bot_id") != "ser5-neural"
            and (s.get("critic_downgraded") or s.get("verdict") in (Verdict.UNSOLVED.value, Verdict.PARTIAL.value))
        ]
        if ruling.get("winner_bot_id") == "ser5-neural":
            ser5_wins += 1
        rivals_stumped += len(stumped_names)
        cb_map = ruling.get("critic_bounties") or {}
        critic_bounties_total += sum(int(v) for v in cb_map.values())

        llm_duel: dict[str, Any] = {"configured": False}
        if include_llm and idx == 0:
            llm_duel = _challenge_llm_on_equations(ch["equations"])
            if llm_duel.get("configured"):
                union_sols: set[tuple[tuple[str, str], ...]] = set()
                for s in subs:
                    if s.get("replay_ok") and s.get("solutions"):
                        union_sols |= _solution_set_signature(s["solutions"])
                llm_sols = _solution_set_signature(llm_duel.get("verified_solutions") or [])
                if union_sols:
                    missed = len(union_sols - llm_sols)
                    llm_is_stumped = bool(missed > 0 or llm_duel.get("bogus_count", 0) > 0)
                else:
                    # Impossible problem (all candidates rejected)
                    is_impos = any(s.get("verdict") == Verdict.REJECTED.value for s in subs)
                    llm_is_stumped = bool(is_impos and llm_duel.get("verdict") == "VERIFIED")
                llm_duel["stumped"] = llm_is_stumped
                if llm_is_stumped:
                    llm_stumped_count += 1
                    if ser5_ok and ser5_sub is not None:
                        try:
                            eq_txt = " ; ".join(str(x) for x in ch["equations"])
                            chosen_payload = json.dumps(
                                {
                                    "verdict": ser5_sub.get("verdict"),
                                    "roots": ser5_sub.get("solutions") or [],
                                },
                                ensure_ascii=False,
                            )
                            rejected_payload = json.dumps(
                                {
                                    "verdict": llm_duel.get("verdict"),
                                    "roots": llm_duel.get("verified_solutions") or [],
                                },
                                ensure_ascii=False,
                            )
                            llm_mod = str(llm_duel.get("model") or "llm")
                            store.upsert_theorem_run(
                                canonical_sig=f"STUMP_DPO::{ch['canonical_sig']}::{llm_mod[:24]}",
                                title=str(ch.get("title") or "Stumper Duel")[:80],
                                topic="Adversarial Equation Stumper",
                                statement=eq_txt,
                                domain_spec="Gate-2 Verified Equation Solving",
                                lhs_str=eq_txt,
                                rhs_str="0",
                                status="PROVED",
                                proof_certificate=f"SER5 solved stumper that stumped {llm_mod}",
                                lemmas=[],
                                counterexamples=[],
                                barrier_tags=["stumper_duel", "dpo"],
                                trace_steps=[],
                                sft_messages=[
                                    {
                                        "role": "system",
                                        "content": "You are Math Whiz Equation Solver. Verify domain/extraneous traps cleanly and return exact roots JSON.",
                                    },
                                    {"role": "user", "content": f"Solve over the real numbers: {eq_txt}"},
                                    {"role": "assistant", "content": chosen_payload},
                                ],
                                contrastive_pairs=[
                                    {
                                        "prompt": f"Solve over the real numbers: {eq_txt}",
                                        "chosen": chosen_payload,
                                        "rejected": rejected_payload,
                                        "error_hint": f"{llm_mod} missed verified Gate-2 roots or accepted extraneous branches",
                                    }
                                ],
                                source=f"stumper_llm_dpo:{llm_mod}",
                                cycles_used=int(ser5_sub.get("cycles_used") or 1),
                                rung="rung2",
                                lean4_verified=False,
                                lean4_code="",
                            )
                        except Exception:
                            pass

        entry = {
            "challenge_id": ch["id"],
            "title": ch["title"],
            "equations": list(ch["equations"]),
            "winner_bot_id": ruling.get("winner_bot_id"),
            "ser5_solved": ser5_ok,
            "rivals_stumped": stumped_names,
            "critic_bounties": cb_map,
            "llm_challenger": llm_duel,
            "summary": ruling.get("summary", ""),
            "ts": round(time.time(), 2),
        }
        history_entries.append(entry)
        rulings.append({"challenge_id": ch["id"], "title": ch["title"], "equations": ch["equations"], "llm_challenger": llm_duel, **ruling})

    sync_res = ingest_winning_traces_for_sleep(store, day_key=dkey, mode="full")
    prev_hist = get_auto_stumper_history(store, limit=25)
    store.set_app_setting("auto_stumper_history", (history_entries + prev_hist)[:25])

    return {
        "day_key": dkey,
        "duels_fought": len(rulings),
        "ser5_wins": ser5_wins,
        "rivals_stumped": rivals_stumped,
        "llm_stumped_count": llm_stumped_count,
        "critic_bounties_total": critic_bounties_total,
        "synced_traces": int(sync_res.get("ingested_traces", 0)),
        "synced_patterns": int(sync_res.get("ingested_patterns", 0)),
        "latest": history_entries[0] if history_entries else None,
        "rulings": rulings,
    }


def download_swarm_equation(store: ExperienceStore, challenge_id: int) -> dict[str, Any]:
    """Download a single swarm equation into the local bot's working queue."""
    ch = store.get_challenge_by_id(challenge_id)
    if ch is None:
        raise ValueError(f"Unknown swarm challenge_id: {challenge_id}")
    eqs = tuple(ch["equations"])
    stumper = is_sympy_stumper(eqs, timeout_s=1.0)
    pid = store.upsert_problem(
        canonical_sig=ch["canonical_sig"],
        equations=eqs,
        source=f"swarm:{ch['source']}",
        sympy_stumper=stumper,
    )
    return {
        "problem_id": pid,
        "challenge_id": challenge_id,
        "equations": list(eqs),
        "sympy_stumper": stumper,
    }


def download_all_swarm_equations(store: ExperienceStore, *, limit: int = 100) -> dict[str, Any]:
    """Download all unseen swarm equations into the local bot's working queue."""
    swarm_items = store.list_swarm_equations(limit=limit)
    downloaded: list[dict[str, Any]] = []
    skipped = 0
    for item in swarm_items:
        if item["downloaded"]:
            skipped += 1
            continue
        downloaded.append(download_swarm_equation(store, item["challenge_id"]))
    return {
        "downloaded_count": len(downloaded),
        "skipped_existing": skipped,
        "downloaded": downloaded,
    }


def ingest_winning_traces_for_sleep(
    store: ExperienceStore,
    *,
    day_key: str | None = None,
    mode: str = "full",
) -> dict[str, Any]:
    """Sync winning swarm traces into local learning store.

    mode='think': Learn only the winning thinking/move patterns (no final answers imported).
    mode='full':  Learn winning thinking traces, solved patterns, trap lessons, and answer receipts.
    """
    if mode not in ("think", "full"):
        raise ValueError(f"Unsupported sync mode: {mode}")

    if day_key is not None:
        challenges = store.get_daily_challenges(day_key)
    else:
        swarm_rows = store.list_swarm_equations(limit=100)
        challenges = [
            {
                "id": r["challenge_id"],
                "equations": tuple(r["equations"]),
                "source": r["source"],
                "canonical_sig": r["canonical_sig"],
            }
            for r in swarm_rows
        ]

    ingested_patterns = 0
    ingested_traces = 0
    synced_answers = 0

    for ch in challenges:
        subs = store.get_submissions_for_challenge(ch["id"])
        for sub in subs:
            if not sub["replay_ok"]:
                continue
            is_win = sub["is_winner"] and sub["verdict"] == Verdict.VERIFIED.value
            is_critic_trap = sub["critic_downgraded"] or (sub["verdict"] == Verdict.REJECTED.value)
            if not is_win and (mode == "think" or not is_critic_trap):
                continue

            init_state = create_initial_state(ch["equations"])
            branch_map: dict[int, ChalkboardState] = {0: init_state}
            first_move_saved = False

            for step in sub["trace_steps"]:
                mtype = str(step.get("move_type", "ABSTAIN"))
                if mtype == "ABSTAIN" or not step.get("experiment_ok", False):
                    continue
                bid = int(step.get("branch_id", 0))
                cur = branch_map.get(bid)
                if cur is None:
                    continue

                move = CandidateMove(
                    move_type=mtype,
                    target_desc=str(step.get("move_target", "")),
                    params=dict(step.get("move_params", {})),
                )
                out = execute_move(cur, move, dry_run=False)
                if not out.applied:
                    continue

                eqs_b = equations_from_strs(cur.active_eq_strs)
                c_b = expr_complexity(eqs_b)
                hz_b = _count_structural_hazards(eqs_b)
                probe = probe_state(cur)

                if out.new_states:
                    eqs_a = equations_from_strs(out.new_states[0].active_eq_strs)
                    c_a = expr_complexity(eqs_a)
                    hz_a = _count_structural_hazards(eqs_a)
                    v_a = len(out.new_states[0].active_vars)
                    prod_ids = step.get("produced_branch_ids", [])
                    if isinstance(prod_ids, list) and len(prod_ids) == len(out.new_states):
                        for pid, ns in zip(prod_ids, out.new_states):
                            branch_map[int(pid)] = ns
                    else:
                        branch_map[bid] = out.new_states[0]
                else:
                    c_a = c_b
                    hz_a = hz_b
                    v_a = len(cur.active_vars)

                feats = build_candidate_features(
                    move_type=mtype,
                    before_complexity=c_b,
                    after_complexity=c_a,
                    vars_before=len(cur.active_vars),
                    vars_after=v_a,
                    hazards_before=hz_b,
                    hazards_after=hz_a,
                    analogy_score=0.5 if is_win else 0.0,
                    analogy_count=1 if is_win else 0,
                    probe=probe,
                    depth=cur.depth,
                )
                tokens = encode_equations(eqs_b, max_len=512)

                if is_win:
                    store.add_training_trace(
                        tokens=tokens,
                        move_type=mtype,
                        features=feats,
                        label=1.0,
                        value_target=0.80 if mode == "think" else 1.0,
                        is_anchor=(mode == "full"),
                        sync_mode=mode,
                    )
                    ingested_traces += 1
                    if not first_move_saved:
                        orig_eqs = equations_from_strs(init_state.original_eq_strs)
                        store.add_solved_pattern(
                            canonical_sig=canonical_signature_text(orig_eqs),
                            equations=init_state.original_eq_strs,
                            signature_vec=extract_structural_signature(orig_eqs),
                            winning_move_type=mtype,
                            winning_target_desc=move.target_desc,
                            complexity=expr_complexity(orig_eqs),
                        )
                        ingested_patterns += 1
                        first_move_saved = True
                elif mode == "full" and sub["critic_downgraded"]:
                    store.add_training_trace(
                        tokens=tokens,
                        move_type=mtype,
                        features=feats,
                        label=0.0,
                        value_target=0.25,
                        is_anchor=False,
                        sync_mode="trap",
                    )
                    ingested_traces += 1

            # In 'full' mode, also save the verified solution receipt into local problems DB
            if mode == "full" and is_win and sub["solutions"]:
                eqs = tuple(ch["equations"])
                pid = store.upsert_problem(
                    canonical_sig=ch["canonical_sig"],
                    equations=eqs,
                    source=f"swarm_full:{sub['bot_id']}",
                    sympy_stumper=is_sympy_stumper(eqs, timeout_s=1.0),
                )
                store.record_problem_result(
                    pid,
                    verdict=Verdict.VERIFIED.value,
                    solutions=tuple(sub["solutions"]),
                    trace_summary=[{"synced_from": sub["bot_id"], "mode": "full"}],
                )
                synced_answers += 1

    return {
        "mode": mode,
        "ingested_patterns": ingested_patterns,
        "ingested_traces": ingested_traces,
        "synced_answers": synced_answers,
    }


def submit_discovery_to_competition(
    store: ExperienceStore,
    discovery_id: int,
    *,
    day_key: str | None = None,
    max_cycles: int = 12,
) -> dict[str, Any]:
    """Promote a player-chosen discovery to today's League and run a live Debate Match against rivals."""
    disc = store.get_discovery(discovery_id)
    if disc is None:
        raise ValueError(f"Unknown discovery_id: {discovery_id}")

    dkey = day_key or current_day_key()
    eqs = tuple(disc["equations"])
    challenge_id = store.upsert_daily_challenge(
        day_key=dkey,
        canonical_sig=disc["canonical_sig"],
        equations=eqs,
        source=f"player_pick:{disc['source']}",
        title=f"Player Pick (Novelty {disc['novelty_score']:.0f}): {disc['title'][:48]}",
    )

    # Submit player's verified discovery as SER5 Neural Brain's entry
    player_pkt = SubmissionPacket(
        bot_id="ser5-neural",
        display_name="SER5 Neural Brain",
        specialty="Adaptive PyTorch policy/value brain trained via Sleep updates",
        day_key=dkey,
        equations=eqs,
        verdict=disc["verdict"],
        solutions=disc["solutions"],
        cycles_used=disc["cycles_used"],
        trace_steps=disc["trace_steps"],
        challenge_id=challenge_id,
        title=disc["title"],
    )
    submit_to_league(store, player_pkt)

    # Have the 3 specialist rivals attempt and debate the exact same equation immediately
    roster = build_competitor_roster(store)
    for bot_id, display_name, specialty, scorer in roster:
        if bot_id == "ser5-neural":
            continue
        inv = ScientificInvestigator(store=store, brain=scorer)
        rep = inv.investigate(eqs, max_cycles=max_cycles, record_memory=False)
        pkt = packet_from_report(
            bot_id=bot_id,
            display_name=display_name,
            specialty=specialty,
            day_key=dkey,
            report=rep,
            challenge_id=challenge_id,
            title=disc["title"],
        )
        submit_to_league(store, pkt)

    ruling = judge_challenge_debate(store, challenge_id)
    store.update_discovery_status(
        discovery_id,
        status="SUBMITTED",
        submitted_challenge_id=challenge_id,
    )
    return {
        "discovery_id": discovery_id,
        "challenge_id": challenge_id,
        "day_key": dkey,
        "ruling": ruling,
    }


def backfill_discoveries_from_problems(store: ExperienceStore, *, limit: int = 30) -> int:
    """Populate Trophy Shelf for previously verified problems that pre-dated discoveries table."""
    from math_whiz.novelty import compute_novelty_score, count_exact_symbolic
    from math_whiz.sandbox import create_initial_state, equations_from_strs, expr_complexity

    with store._connect() as conn:
        rows = conn.execute(
            """
            SELECT p.* FROM problems p
            WHERE p.verdict = 'VERIFIED'
              AND NOT EXISTS (SELECT 1 FROM discoveries d WHERE d.canonical_sig = p.canonical_sig)
            ORDER BY p.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    added = 0
    inv = ScientificInvestigator(store=store)
    for r in rows:
        eqs = tuple(json.loads(r["equations_json"]))
        rep = inv.investigate(eqs, max_cycles=10, record_memory=False)
        if rep.verdict != Verdict.VERIFIED:
            continue
        score, breakdown = compute_novelty_score(
            store,
            rep,
            source=str(r["source"]),
            sympy_stumper=bool(r["sympy_stumper"]),
        )
        pkt = packet_from_report(
            bot_id="ser5-neural",
            display_name="SER5 Neural Brain",
            specialty="",
            day_key=current_day_key(),
            report=rep,
        )
        init_comp = expr_complexity(equations_from_strs(create_initial_state(eqs).original_eq_strs))
        peak_c = max([init_comp] + [s.complexity_before for s in rep.steps] + [s.complexity_after for s in rep.steps])
        store.upsert_discovery(
            problem_id=int(r["id"]),
            canonical_sig=str(r["canonical_sig"]),
            equations=eqs,
            source=str(r["source"]),
            title=" ; ".join(eqs)[:72],
            verdict=rep.verdict.value,
            solutions=[dict(d) for d in rep.solutions],
            trace_steps=pkt.trace_steps,
            cycles_used=rep.cycles_used,
            peak_complexity=peak_c,
            exact_symbolic_count=count_exact_symbolic(rep.solutions),
            sympy_stumper=bool(r["sympy_stumper"]),
            novelty_score=score,
            novelty_breakdown=breakdown,
        )
        added += 1
    return added
