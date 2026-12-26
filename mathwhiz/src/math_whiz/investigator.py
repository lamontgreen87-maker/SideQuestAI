"""Scientific Investigator: Outer investigation spiral + Gate 1 nested Hypothesis loop.

Outer Loop:
  OBSERVE -> COMPARE -> HYPOTHESIS (Gate 1) -> EXPERIMENT -> ANALYZE -> CONCLUDE (Gate 2)

Inner Hypothesis Loop (Gate 1 - zero blind guessing):
  Inner OBSERVE (structure + probes)
  -> Inner COMPARE MULTIPLE (multi-analogy lookup + multi-lens 1-step dry-run previews)
  -> Inner CONCLUDE (evidence-backed HypothesisCard with falsifier, or abstain)
"""

from __future__ import annotations

import heapq
import math
import time
import uuid
from dataclasses import dataclass
from typing import Protocol, Sequence

import sympy as sp

from math_whiz.memory import ExperienceStore, PatternMatch
from math_whiz.sandbox import (
    MOVE_TYPE_TO_ID,
    create_initial_state,
    equations_from_strs,
    execute_move,
    expr_complexity,
    generate_candidate_moves,
    probe_state,
    prove_system_range_contradiction,
)
from math_whiz.state import (
    CANDIDATE_FEATURE_DIM,
    DEBATE_HISTORY_DIM,
    EXPERIENCE_FEATURE_DIM,
    CandidateMove,
    CandidatePreview,
    ChalkboardState,
    DebateLedger,
    DomainConstraint,
    HypothesisCard,
    InvestigationReport,
    MindDebateOutput,
    ProbeReport,
    SolutionAudit,
    StepLog,
    VerificationReceipt,
    Verdict,
)
from math_whiz.tokenizer import (
    canonical_signature_text,
    decode_subexpr_tokens,
    encode_equations,
    extract_structural_signature,
)
from math_whiz.verifier import verify_candidates


class BrainScorer(Protocol):
    """Interface implemented by both the baseline evidence scorer and PyTorch MathBrain."""

    def score_candidates(
        self,
        state_tokens: list[int],
        move_type_ids: list[int],
        candidate_features: list[list[float]],
    ) -> tuple[list[float], float, float]:
        """Return (per_candidate_scores, state_value, abstain_prob)."""


def _count_structural_hazards(eqs: Sequence[sp.Equality]) -> tuple[int, int, int]:
    """Return (radical_count, denom_count, transcendental_count)."""
    rad = 0
    den = 0
    trans = 0
    for eq in eqs:
        for sub in sp.preorder_traversal(eq):
            if isinstance(sub, sp.Pow):
                _, exp = sub.args
                if isinstance(exp, sp.Rational) and exp.q % 2 == 0:
                    rad += 1
                elif exp.is_number and exp.is_real and float(exp) < 0:
                    den += 1
            elif sub.func in (sp.log, sp.exp, sp.sin, sp.cos, sp.tan):
                trans += 1
    return rad, den, trans


def build_candidate_features(
    *,
    move_type: str,
    before_complexity: int,
    after_complexity: int,
    vars_before: int,
    vars_after: int,
    hazards_before: tuple[int, int, int],
    hazards_after: tuple[int, int, int],
    analogy_score: float,
    analogy_count: int,
    probe: ProbeReport,
    depth: int,
) -> list[float]:
    """Build fixed-width feature vector representing dry-run evidence & clues."""
    rad_b, den_b, tr_b = hazards_before
    rad_a, den_a, tr_a = hazards_after
    c_ratio = min(3.0, after_complexity / max(1, before_complexity))
    c_drop = max(-1.0, min(1.0, (before_complexity - after_complexity) / max(1, before_complexity)))
    v_drop = max(0.0, min(1.0, (vars_before - vars_after) / max(1, vars_before)))
    rad_drop = 1.0 if rad_a < rad_b else 0.0
    den_drop = 1.0 if den_a < den_b else 0.0
    tr_drop = 1.0 if tr_a < tr_b else 0.0
    is_solve = 1.0 if move_type in ("sympy_solve_direct", "numeric_root_refine") else 0.0
    probe_signal = 1.0 if (probe.sign_changes > 0 or len(probe.near_zero_hits) > 0) else 0.0

    feats = [
        MOVE_TYPE_TO_ID.get(move_type, 0) / 10.0,
        c_ratio / 3.0,
        c_drop,
        v_drop,
        rad_drop,
        den_drop,
        tr_drop,
        analogy_score,
        min(1.0, analogy_count / 3.0),
        1.0 if probe.has_radicals else 0.0,
        1.0 if probe.has_denominators else 0.0,
        probe_signal,
        min(1.0, depth / 8.0),
        is_solve,
    ]
    assert len(feats) == CANDIDATE_FEATURE_DIM
    return feats


def build_experience_features(
    *,
    state: ChalkboardState,
    init_complexity: int,
    curr_complexity: int,
    cycles: int,
    failed_attempts: int,
    total_attempts: int,
    best_analogy_sim: float,
    hazards: tuple[int, int, int],
    probe: ProbeReport,
    recent_move: str | None,
    top_candidate_move: str | None,
) -> list[float]:
    """Build 12-D lived-experience feature vector consumed by WhomNet (Mind 2)."""
    feats = [
        min(1.0, state.depth / 8.0),
        min(1.0, cycles / 16.0),
        max(-1.0, min(1.0, (init_complexity - curr_complexity) / max(1, init_complexity))),
        min(1.0, len(state.substitutions) / 4.0),
        min(1.0, len(state.constraints) / 6.0),
        min(1.0, len(state.visited_fingerprints) / 8.0),
        min(1.0, failed_attempts / max(1, total_attempts)),
        max(0.0, min(1.0, best_analogy_sim)),
        min(1.0, (hazards[0] + hazards[1] + hazards[2]) / 8.0),
        min(1.0, probe.sign_changes / 3.0),
        (1.0 / (1.0 + math.log1p(max(0.0, probe.min_residual)))) if probe.min_residual is not None else 0.0,
        1.0 if (recent_move is not None and recent_move == top_candidate_move) else 0.0,
    ]
    assert len(feats) == EXPERIENCE_FEATURE_DIM
    return feats


class EvidenceHeuristicScorer:
    """Transparent Day-1 evidence scorer requiring measurable structural/probe backing."""

    def score_candidates(
        self,
        state_tokens: list[int],
        move_type_ids: list[int],
        candidate_features: list[list[float]],
    ) -> tuple[list[float], float, float]:
        del state_tokens
        numeric_id = MOVE_TYPE_TO_ID["numeric_root_refine"]
        scores: list[float] = []
        best = 0.0
        for mid, f in zip(move_type_ids, candidate_features):
            c_drop = f[2]
            v_drop = f[3]
            rad_drop = f[4]
            den_drop = f[5]
            tr_drop = f[6]
            analogy = f[7]
            probe_sig = f[11]
            depth_norm = f[12]
            is_solve = f[13]

            # Prefer exact symbolic reductions over numeric approximation when available
            if mid == numeric_id:
                solve_bonus = 0.14 + (0.08 if depth_norm > 0.0 else 0.0) + (0.08 * probe_sig)
            elif is_solve > 0.5:
                solve_bonus = 0.35 if (depth_norm > 0.0 or c_drop >= 0.0) else 0.10
            else:
                solve_bonus = 0.0

            score = (
                0.42 * max(-0.4, c_drop)
                + 0.50 * v_drop
                + 0.35 * rad_drop
                + 0.30 * den_drop
                + 0.30 * tr_drop
                + 0.22 * analogy
                + solve_bonus
            )
            scores.append(score)
            best = max(best, score)
        abstain = 1.0 if best < 0.08 else 0.0
        value = max(0.0, min(1.0, 0.25 + 0.5 * best))
        return scores, value, abstain


def _check_preconditions(
    move: CandidateMove,
    probe: ProbeReport,
    before_c: int,
    after_c: int,
    vars_before: int,
    vars_after: int,
    hazards_before: tuple[int, int, int],
    hazards_after: tuple[int, int, int],
    *,
    dry_proved_impossible: bool = False,
) -> tuple[bool, str]:
    """Verify mathematical preconditions and forbid ungrounded blow-ups."""
    if move.move_type == "isolate_and_square" and not probe.has_radicals:
        return False, "No even radicals present"
    if move.move_type == "clear_denominators" and not probe.has_denominators:
        return False, "No variable denominators present"
    if move.move_type == "numeric_root_refine":
        if move.params.get("audit_contradiction") and dry_proved_impossible:
            return True, "Symbolic real-domain range contradiction verified"
        if not (probe.sign_changes > 0 or probe.near_zero_hits):
            return False, "No probe sign change or near-zero evidence for numeric refine"

    if move.move_type in ("sympy_solve_direct", "numeric_root_refine"):
        return True, "Solve preconditions satisfied"

    progress = (
        after_c < before_c
        or vars_after < vars_before
        or hazards_after[0] < hazards_before[0]
        or hazards_after[1] < hazards_before[1]
        or hazards_after[2] < hazards_before[2]
        or move.move_type == "factor_split"
    )
    if after_c > max(before_c * 2 + 12, 60) and not (
        hazards_after[0] < hazards_before[0]
        or hazards_after[1] < hazards_before[1]
        or vars_after < vars_before
    ):
        return False, f"Dry-run blew up complexity ({before_c} -> {after_c}) without structural reduction"
    if move.move_type == "substitute_subtree" and vars_after > vars_before:
        return False, f"Substitution added auxiliary variable without eliminating base variable ({vars_before} -> {vars_after})"
    if not progress and move.move_type == "substitute_subtree":
        return False, "Substitution did not simplify or eliminate terms in dry-run"
    if not progress and move.move_type == "expand_simplify":
        return False, "Expand did not reduce complexity"
    return True, "Dry-run evidence valid"


@dataclass
class _RecordedDecision:
    tokens: list[int]
    move_type: str
    features: list[float]
    exp_features: list[float]
    debate_history: list[float]
    branch_id: int
    was_solve: bool
    alt_candidates: tuple[tuple[str, list[float]], ...] = ()


@dataclass(frozen=True)
class _DebateStepEval:
    probe: ProbeReport
    analogies: list[PatternMatch]
    card: HypothesisCard
    scored_previews: list[tuple[CandidatePreview, list[float]]]
    state_val: float
    exp_features: list[float]
    debate_history: list[float]
    debate: MindDebateOutput | None
    debate_notes: tuple[str, ...]
    mind_weights: dict[str, float]


def _format_debate_notes(
    valid_moves: Sequence[CandidateMove],
    debate: MindDebateOutput,
    *,
    ledger: DebateLedger,
) -> tuple[tuple[str, ...], dict[str, float]]:
    """Format [SELF] / [WHAT] / [WHOM] / [WHY] / [COMPARE] lines for Think Traces."""
    self_move = valid_moves[debate.self_top_idx].move_type
    debate_move = valid_moves[debate.debate_top_idx].move_type
    what_move = valid_moves[debate.what_top_idx].move_type
    whom_move = valid_moves[debate.whom_top_idx].move_type
    why_move = valid_moves[debate.why_top_idx].move_type
    neural_move = valid_moves[debate.neural_top_idx].move_type
    final_move = valid_moves[debate.final_top_idx].move_type
    w_what, w_whom, w_why = debate.trust_weights
    b_self, b_debate = debate.dual_weights

    self_line = (
        f"[SELF] Own conclusion: {self_move} "
        f"(p={debate.self_probs[debate.self_top_idx]:.2f}, conf={debate.conclusion_confidence:.2f})"
    )
    what_line = (
        f"[WHAT] Proposes {what_move} (p={debate.what_probs[debate.what_top_idx]:.2f})"
    )
    whom_line = (
        f"[WHOM] Felt safety on {what_move}={debate.whom_probs[debate.what_top_idx]:.2f}, "
        f"safest={whom_move} ({debate.whom_probs[debate.whom_top_idx]:.2f}) | "
        f"struggle={debate.whom_struggle:.2f}, regret={debate.whom_regret:.2f}"
    )
    why_line = (
        f"[WHY] Soundest={why_move} (p={debate.why_probs[debate.why_top_idx]:.2f}, "
        f"triad_gap={debate.disagreement:.2f})"
    )
    triad_str = f"What={round(w_what * 100)}% Whom={round(w_whom * 100)}% Why={round(w_why * 100)}%"
    dual_str = f"Self {round(b_self * 100)}% vs Debate {round(b_debate * 100)}%"
    round_num = ledger.rounds + 1
    if debate.neural_top_idx == debate.final_top_idx:
        decision_str = f"Decided {neural_move} [{dual_str}]"
    else:
        decision_str = f"Main={neural_move} [{dual_str}] | Heuristic override -> {final_move}"
    compare_line = (
        f"[COMPARE] Tracked debate (#{round_num}, avg_gap={ledger.mean_triad_conflict:.2f}): "
        f"Debate={debate_move} [{triad_str}] vs Self={self_move} (gap={debate.self_vs_debate_gap:.2f}) "
        f"-> {decision_str}"
    )
    weights_dict = {
        "self": round(float(b_self), 4),
        "debate": round(float(b_debate), 4),
        "what": round(float(w_what), 4),
        "whom": round(float(w_whom), 4),
        "why": round(float(w_why), 4),
        "main_conf": round(float(debate.conclusion_confidence), 4),
        "branch_urgency": round(float(debate.branch_urgency), 4),
        "self_vs_debate_gap": round(float(debate.self_vs_debate_gap), 4),
        "disagreement": round(float(debate.disagreement), 4),
        "struggle": round(float(debate.whom_struggle), 4),
        "regret": round(float(debate.whom_regret), 4),
        "neural_overridden": 1.0 if debate.neural_top_idx != debate.final_top_idx else 0.0,
    }
    return (self_line, what_line, whom_line, why_line, compare_line), weights_dict


class ScientificInvestigator:
    """Runs the nested scientific math investigation loop and collects learning traces."""

    def __init__(
        self,
        store: ExperienceStore | None = None,
        brain: BrainScorer | None = None,
        *,
        min_evidence_threshold: float = 0.08,
    ) -> None:
        self.store = store
        self.brain: BrainScorer = brain or EvidenceHeuristicScorer()
        self.min_evidence_threshold = min_evidence_threshold

    def _evaluate_hypothesis_debate(
        self,
        state: ChalkboardState,
        *,
        blocked_moves: set[tuple[str, str]] | None = None,
        init_complexity: int | None = None,
        cycles: int = 0,
        failed_attempts: int = 0,
        total_attempts: int = 1,
        recent_move: str | None = None,
        debate_ledger: DebateLedger | None = None,
    ) -> _DebateStepEval:
        """Execute Gate 1: Inner Observe -> Compare Multiple -> 3-Mind Debate -> Conclude."""
        eqs = equations_from_strs(state.active_eq_strs)
        before_c = expr_complexity(eqs)
        init_c = before_c if init_complexity is None else init_complexity
        hazards_before = _count_structural_hazards(eqs)
        vars_before = len(state.active_vars)

        # 1. Inner OBSERVE
        probe = probe_state(state)

        # 2. Inner COMPARE MULTIPLE
        sig_vec = extract_structural_signature(eqs)
        analogies = self.store.search_similar_patterns(sig_vec, top_k=5, min_similarity=0.3) if self.store is not None else []
        raw_moves = generate_candidate_moves(state, probe)

        # 2b. Ground-up AST Subgoal Proposer: let small PyTorch decoder propose custom substitutions
        propose_fn = getattr(self.brain, "propose_subgoals", None)
        if callable(propose_fn) and eqs and state.active_vars:
            seen_subs = {
                str(m.params.get("subexpr"))
                for m in raw_moves
                if m.move_type == "substitute_subtree"
            }
            try:
                sub_tok_seqs = propose_fn(encode_equations(eqs, max_len=512), top_k=2)
                for stoks in sub_tok_seqs:
                    sub_expr = decode_subexpr_tokens(stoks, eqs)
                    if sub_expr is None or isinstance(sub_expr, sp.Symbol) or not sub_expr.args:
                        continue
                    sub_str = str(sub_expr)
                    if sub_str in seen_subs:
                        continue
                    free_names = {s.name for s in sub_expr.free_symbols}
                    if not free_names or not free_names.issubset(set(state.active_vars)):
                        continue
                    seen_subs.add(sub_str)
                    raw_moves.append(
                        CandidateMove(
                            move_type="substitute_subtree",
                            target_desc=f"u = {sub_str} [Neural-Subgoal]",
                            params={"subexpr": sub_str},
                        )
                    )
            except Exception:
                pass

        blocked = blocked_moves or set()
        valid_candidates: list[tuple[CandidateMove, dict, list[float]]] = []
        rejected_previews: list[CandidatePreview] = []

        for move in raw_moves:
            if (move.move_type, move.target_desc) in blocked:
                continue
            dry = execute_move(state, move, dry_run=True)
            if not dry.applied:
                rejected_previews.append(
                    CandidatePreview(
                        move=move,
                        applicable=False,
                        precondition_ok=False,
                        precondition_note=dry.note,
                        before_complexity=before_c,
                        after_complexity=before_c,
                        complexity_delta=0,
                        vars_before=vars_before,
                        vars_after=vars_before,
                        analogy_score=0.0,
                        analogy_refs=(),
                        evidence_score=-1.0,
                        predicted_gain=0.0,
                        reasons=(dry.note,),
                    )
                )
                continue

            if dry.proved_impossible:
                after_c = 0
                vars_after = vars_before
                hazards_after = hazards_before
            elif dry.new_states:
                branch_eqs_list = [equations_from_strs(ns.active_eq_strs) for ns in dry.new_states]
                branch_comps = [expr_complexity(beqs) for beqs in branch_eqs_list]
                best_idx = min(range(len(branch_comps)), key=lambda i: branch_comps[i])
                after_eqs = branch_eqs_list[best_idx]
                after_c = branch_comps[best_idx]
                vars_after = len(dry.new_states[best_idx].active_vars)
                hazards_after = _count_structural_hazards(after_eqs)
            else:
                after_c = before_c
                vars_after = vars_before
                hazards_after = hazards_before

            pre_ok, pre_note = _check_preconditions(
                move,
                probe,
                before_c,
                after_c,
                vars_before,
                vars_after,
                hazards_before,
                hazards_after,
                dry_proved_impossible=bool(dry.proved_impossible),
            )

            matching_refs = [a for a in analogies if a.winning_move_type == move.move_type]
            analogy_score = max((a.similarity for a in matching_refs), default=0.0)
            analogy_ids = tuple(a.pattern_id for a in matching_refs[:3])

            feats = build_candidate_features(
                move_type=move.move_type,
                before_complexity=before_c,
                after_complexity=after_c,
                vars_before=vars_before,
                vars_after=vars_after,
                hazards_before=hazards_before,
                hazards_after=hazards_after,
                analogy_score=analogy_score,
                analogy_count=len(matching_refs),
                probe=probe,
                depth=state.depth,
            )

            if not pre_ok:
                rejected_previews.append(
                    CandidatePreview(
                        move=move,
                        applicable=True,
                        precondition_ok=False,
                        precondition_note=pre_note,
                        before_complexity=before_c,
                        after_complexity=after_c,
                        complexity_delta=after_c - before_c,
                        vars_before=vars_before,
                        vars_after=vars_after,
                        analogy_score=analogy_score,
                        analogy_refs=analogy_ids,
                        evidence_score=-0.5,
                        predicted_gain=0.0,
                        reasons=(pre_note,),
                    )
                )
                continue

            valid_candidates.append(
                (
                    move,
                    {
                        "pre_note": pre_note,
                        "after_c": after_c,
                        "vars_after": vars_after,
                        "hazards_after": hazards_after,
                        "analogy_score": analogy_score,
                        "analogy_ids": analogy_ids,
                        "child_states": dry.new_states,
                        "proved_impossible": bool(dry.proved_impossible),
                        "imp_note": dry.note if dry.proved_impossible else "",
                    },
                    feats,
                )
            )

        best_analogy_sim = max((a.similarity for a in analogies), default=0.0)
        exp_feats = build_experience_features(
            state=state,
            init_complexity=init_c,
            curr_complexity=before_c,
            cycles=cycles,
            failed_attempts=failed_attempts,
            total_attempts=total_attempts,
            best_analogy_sim=best_analogy_sim,
            hazards=hazards_before,
            probe=probe,
            recent_move=recent_move,
            top_candidate_move=valid_candidates[0][0].move_type if valid_candidates else None,
        )

        active_ledger = debate_ledger if debate_ledger is not None else DebateLedger()
        hist_vec = active_ledger.to_vector()

        if not valid_candidates:
            card = HypothesisCard(
                accepted=False,
                chosen=None,
                compared_count=len(rejected_previews),
                abstain_reason="No candidate passed precondition & dry-run evidence checks",
                predicted_complexity_drop=0,
                falsifier="Abstained before guessing",
                evidence_summary=tuple(p.precondition_note for p in rejected_previews[:3]),
            )
            return _DebateStepEval(
                probe=probe,
                analogies=analogies,
                card=card,
                scored_previews=[],
                state_val=0.0,
                exp_features=exp_feats,
                debate_history=hist_vec,
                debate=None,
                debate_notes=(),
                mind_weights={},
            )

        state_tokens = encode_equations(eqs, max_len=512)
        valid_moves = [m for m, _, _ in valid_candidates]
        move_ids = [MOVE_TYPE_TO_ID[m.move_type] for m in valid_moves]
        feat_batch = [f for _, _, f in valid_candidates]

        debate_out: MindDebateOutput | None = None
        debate_notes: tuple[str, ...] = ()
        mind_weights: dict[str, float] = {}
        debate_fn = getattr(self.brain, "debate_candidates", None)
        if callable(debate_fn):
            try:
                debate_out = debate_fn(state_tokens, move_ids, feat_batch, exp_feats, hist_vec)
            except TypeError:
                debate_out = debate_fn(state_tokens, move_ids, feat_batch, exp_feats)
            scores = debate_out.scores
            state_value = debate_out.value
            abstain_prob = debate_out.abstain_prob
            debate_notes, mind_weights = _format_debate_notes(
                valid_moves,
                debate_out,
                ledger=active_ledger,
            )
        else:
            scores, state_value, abstain_prob = self.brain.score_candidates(
                state_tokens,
                move_ids,
                feat_batch,
            )

        # 2-ply Value-Guided PUCT Lookahead on complex ambiguous steps
        scores_adj = list(scores)
        lookahead_notes: dict[int, str] = {}
        if len(valid_candidates) >= 2 and cycles <= 6 and before_c >= 12:
            ranked_indices = sorted(range(len(scores_adj)), key=lambda i: scores_adj[i], reverse=True)
            total_visits = max(2, cycles + 1)
            for rank_pos, idx_c in enumerate(ranked_indices[:3]):
                move_c, info_c, _ = valid_candidates[idx_c]
                if move_c.move_type == "sympy_solve_direct" or not info_c.get("child_states"):
                    continue
                best_child = min(
                    info_c["child_states"],
                    key=lambda ns: expr_complexity(equations_from_strs(ns.active_eq_strs)),
                )
                child_eqs = equations_from_strs(best_child.active_eq_strs)
                child_comp = max(1, expr_complexity(child_eqs))
                comp_gain = max(-0.5, min(1.0, (before_c - child_comp) / max(1.0, float(before_c))))
                child_val = 0.5
                what_net = getattr(self.brain, "what_net", None)
                if what_net is not None and float(getattr(self.brain, "neural_blend", 0.0)) > 0.05:
                    try:
                        import torch

                        with torch.no_grad():
                            ctoks = encode_equations(child_eqs, max_len=what_net.max_seq_len)
                            ct = torch.tensor([ctoks], dtype=torch.long, device=what_net.token_emb.weight.device)
                            _, v_logit, _ = what_net.forward_state_heads(ct)
                            child_val = float(torch.sigmoid(v_logit).item())
                    except Exception:
                        pass
                q_child = 0.6 * comp_gain + 0.4 * child_val
                p_prior = max(0.05, min(0.95, float(scores_adj[idx_c])))
                puct_bonus = 0.14 * q_child + 0.04 * p_prior * math.sqrt(total_visits) / (1.0 + rank_pos)
                scores_adj[idx_c] = float(scores_adj[idx_c]) + puct_bonus
                lookahead_notes[idx_c] = f"PUCT 2-ply lookahead Q={q_child:.2f} (child_val={child_val:.2f})"

        scored_previews: list[tuple[CandidatePreview, list[float]]] = []
        imp_idx_set: set[int] = set()
        for idx_c, ((move, info, feats), sc) in enumerate(zip(valid_candidates, scores_adj)):
            if info.get("proved_impossible"):
                sc = max(float(sc), 1.15)
                scores_adj[idx_c] = sc
                imp_idx_set.add(idx_c)
            after_c = info["after_c"]
            vars_after = info["vars_after"]
            hz_a = info["hazards_after"]
            reasons: list[str] = [info["pre_note"]]
            if info.get("proved_impossible") and info.get("imp_note"):
                reasons.append(info["imp_note"])
            if idx_c in lookahead_notes:
                reasons.append(lookahead_notes[idx_c])
            if debate_out is not None and debate_out.override_occurred and idx_c == debate_out.final_top_idx:
                reasons.append(
                    f"[WHY OVERRIDE] Observer switched from {valid_moves[debate_out.what_top_idx].move_type} "
                    f"-> {move.move_type} (conflict={debate_out.disagreement:.2f})"
                )
            if after_c < before_c:
                reasons.append(f"Dry-run cuts complexity {before_c} -> {after_c}")
            if vars_after < vars_before:
                reasons.append(f"Eliminates {vars_before - vars_after} variable(s)")
            if hz_a[0] < hazards_before[0]:
                reasons.append("Reduces radical count")
            if hz_a[1] < hazards_before[1]:
                reasons.append("Clears denominators")
            if info["analogy_score"] > 0.0:
                reasons.append(f"Backed by {len(info['analogy_ids'])} memory match(es) (sim={info['analogy_score']:.2f})")
            if move.move_type == "numeric_root_refine" and (probe.sign_changes > 0 or probe.near_zero_hits):
                reasons.append(f"Probe detected {probe.sign_changes} sign change(s)")

            prev = CandidatePreview(
                move=move,
                applicable=True,
                precondition_ok=True,
                precondition_note=info["pre_note"],
                before_complexity=before_c,
                after_complexity=after_c,
                complexity_delta=after_c - before_c,
                vars_before=vars_before,
                vars_after=vars_after,
                analogy_score=info["analogy_score"],
                analogy_refs=info["analogy_ids"],
                evidence_score=float(sc),
                predicted_gain=max(0.0, float(before_c - after_c)),
                reasons=tuple(reasons),
            )
            scored_previews.append((prev, feats))

        scored_previews.sort(key=lambda item: item[0].evidence_score, reverse=True)
        best_prev, _ = scored_previews[0]
        best_is_impossible = bool(best_prev.move.params.get("audit_contradiction") and imp_idx_set)

        total_compared = len(scored_previews) + len(rejected_previews)
        eff_thresh = (
            min(self.min_evidence_threshold, 0.03)
            if debate_out is not None
            else self.min_evidence_threshold
        )
        if not best_is_impossible and (best_prev.evidence_score < eff_thresh or abstain_prob > 0.85):
            card = HypothesisCard(
                accepted=False,
                chosen=None,
                compared_count=total_compared,
                abstain_reason=(
                    f"Best candidate ({best_prev.move.move_type}: {best_prev.evidence_score:.3f}) "
                    f"below evidence threshold ({eff_thresh:.2f}) or abstain_prob={abstain_prob:.2f}"
                ),
                predicted_complexity_drop=0,
                falsifier="Abstained rather than blind-guessing",
                evidence_summary=best_prev.reasons,
            )
            return _DebateStepEval(
                probe=probe,
                analogies=analogies,
                card=card,
                scored_previews=scored_previews,
                state_val=state_value,
                exp_features=exp_feats,
                debate_history=hist_vec,
                debate=debate_out,
                debate_notes=debate_notes,
                mind_weights=mind_weights,
            )

        drop = max(0, best_prev.before_complexity - best_prev.after_complexity)
        falsifier = (
            f"Abort branch if complexity exceeds {max(best_prev.before_complexity * 2 + 15, 70)} "
            "or produces no solvable reduction"
        )
        card = HypothesisCard(
            accepted=True,
            chosen=best_prev,
            compared_count=total_compared,
            abstain_reason=None,
            predicted_complexity_drop=drop,
            falsifier=falsifier,
            evidence_summary=best_prev.reasons,
        )
        return _DebateStepEval(
            probe=probe,
            analogies=analogies,
            card=card,
            scored_previews=scored_previews,
            state_val=state_value,
            exp_features=exp_feats,
            debate_history=hist_vec,
            debate=debate_out,
            debate_notes=debate_notes,
            mind_weights=mind_weights,
        )

    def run_hypothesis_loop(
        self,
        state: ChalkboardState,
        *,
        blocked_moves: set[tuple[str, str]] | None = None,
    ) -> tuple[ProbeReport, list[PatternMatch], HypothesisCard, list[tuple[CandidatePreview, list[float]]], float]:
        """Execute Gate 1: Inner Observe -> Compare Multiple -> Conclude."""
        res = self._evaluate_hypothesis_debate(state, blocked_moves=blocked_moves)
        return res.probe, res.analogies, res.card, res.scored_previews, res.state_val

    def investigate(
        self,
        raw_equations: str | Sequence[str],
        *,
        max_cycles: int = 16,
        max_depth: int = 7,
        max_seconds: float = 15.0,
        record_memory: bool = True,
        problem_id: int | None = None,
        extra_constraints: Sequence[DomainConstraint] = (),
    ) -> InvestigationReport:
        """Run the full outer investigation spiral + Gate 2 final self-check."""
        t_start = time.monotonic()
        init_state = create_initial_state(raw_equations, extra_constraints=extra_constraints)
        init_comp = expr_complexity(equations_from_strs(init_state.original_eq_strs))
        steps: list[StepLog] = []

        # Priority frontier: (-priority_score, counter, branch_id, state, blocked_moves, path_records, is_fallback, ledger)
        frontier: list[tuple[float, int, int, ChalkboardState, set[tuple[str, str]], list[_RecordedDecision], bool, DebateLedger]] = []
        seq_counter = 0
        next_branch_id = 1
        heapq.heappush(frontier, (0.0, seq_counter, 0, init_state, set(), [], False, DebateLedger()))

        # Collect (state_at_solve, raw_candidate_solutions, path_records) across all solved branches
        branch_candidates: list[tuple[ChalkboardState, list[dict[str, str]], list[_RecordedDecision]]] = []
        impossibility_audits: list[tuple[SolutionAudit, list[_RecordedDecision]]] = []
        negative_records: list[_RecordedDecision] = []
        cycles = 0
        solved_direct_step0 = False

        while frontier and cycles < max_cycles and (time.monotonic() - t_start) < max_seconds:
            _, _, branch_id, state, blocked, path_recs, is_fallback, ledger = heapq.heappop(frontier)
            if is_fallback and branch_candidates:
                # Only explore fallback alternatives if current verified solutions are incomplete or empty
                interim_verified: list[dict[str, str]] = []
                for br_s, br_sols, _ in branch_candidates:
                    rec = verify_candidates(br_s, br_sols)
                    for sol in rec.verified_solutions:
                        if sol not in interim_verified:
                            interim_verified.append(sol)
                if interim_verified:
                    global_check = verify_candidates(init_state, interim_verified)
                    if global_check.verdict == Verdict.VERIFIED:
                        break
            if state.depth > max_depth:
                continue

            cycles += 1
            eqs_before = equations_from_strs(state.active_eq_strs)
            comp_before = expr_complexity(eqs_before)

            # OBSERVE + COMPARE + TRACKED DEBATE + DUAL COMPARISON (Gate 1)
            recent_mv = path_recs[-1].move_type if path_recs else None
            eval_res = self._evaluate_hypothesis_debate(
                state,
                blocked_moves=blocked,
                init_complexity=init_comp,
                cycles=cycles,
                failed_attempts=len(negative_records),
                total_attempts=max(1, cycles + len(negative_records)),
                recent_move=recent_mv,
                debate_ledger=ledger,
            )
            probe = eval_res.probe
            analogies = eval_res.analogies
            card = eval_res.card
            scored_previews = eval_res.scored_previews
            state_val = eval_res.state_val
            next_ledger = (
                ledger.advance(
                    triad_conflict=eval_res.debate.disagreement,
                    overrode=eval_res.debate.override_occurred,
                    self_vs_debate_gap=eval_res.debate.self_vs_debate_gap,
                    self_conf=eval_res.debate.conclusion_confidence,
                    struggle=eval_res.debate.whom_struggle,
                )
                if eval_res.debate is not None
                else ledger
            )

            probe_note = (
                f"vars={len(state.active_vars)}, clusters={len(probe.variable_clusters)}, "
                f"sign_changes={probe.sign_changes}, analogies={len(analogies)}"
            )

            if not card.accepted or card.chosen is None:
                steps.append(
                    StepLog(
                        cycle=cycles,
                        stage_summary=f"[Branch {branch_id}] Hypothesis ABSTAINED",
                        probe_note=probe_note,
                        compared_candidates=card.compared_count,
                        hypothesis=card,
                        experiment_ok=False,
                        experiment_note=card.abstain_reason or "Abstained",
                        complexity_before=comp_before,
                        complexity_after=comp_before,
                        branch_id=branch_id,
                        debate_notes=eval_res.debate_notes,
                        mind_weights=eval_res.mind_weights,
                    )
                )
                continue

            chosen_prev = card.chosen
            chosen_move = chosen_prev.move
            tokens_here = encode_equations(eqs_before, max_len=512)
            chosen_feats = next(
                (f for p, f in scored_previews if p.move == chosen_move),
                None,
            )
            if chosen_feats is None:
                chosen_feats = [0.0] * CANDIDATE_FEATURE_DIM

            # EXPERIMENT
            outcome = execute_move(state, chosen_move, dry_run=False)

            # ANALYZE
            if not outcome.applied:
                new_blocked = set(blocked)
                new_blocked.add((chosen_move.move_type, chosen_move.target_desc))
                negative_records.append(
                    _RecordedDecision(
                        tokens_here,
                        chosen_move.move_type,
                        chosen_feats,
                        eval_res.exp_features,
                        eval_res.debate_history,
                        branch_id,
                        False,
                    )
                )
                steps.append(
                    StepLog(
                        cycle=cycles,
                        stage_summary=f"[Branch {branch_id}] Experiment failed: {chosen_move.move_type}",
                        probe_note=probe_note,
                        compared_candidates=card.compared_count,
                        hypothesis=card,
                        experiment_ok=False,
                        experiment_note=outcome.note,
                        complexity_before=comp_before,
                        complexity_after=comp_before,
                        branch_id=branch_id,
                        debate_notes=eval_res.debate_notes,
                        mind_weights=eval_res.mind_weights,
                    )
                )
                if len(new_blocked) < 6:
                    seq_counter += 1
                    heapq.heappush(
                        frontier,
                        (float(comp_before) + 5.0, seq_counter, branch_id, state, new_blocked, path_recs, True, next_ledger),
                    )
                continue

            alt_list: list[tuple[str, list[float]]] = []
            seen_alt_types = {chosen_move.move_type}
            for p, f in scored_previews:
                if p.move == chosen_move:
                    continue
                if p.move.move_type in seen_alt_types and len(scored_previews) > 4:
                    continue
                seen_alt_types.add(p.move.move_type)
                alt_list.append((p.move.move_type, list(f)))
                if len(alt_list) >= 3:
                    break

            dec = _RecordedDecision(
                tokens=tokens_here,
                move_type=chosen_move.move_type,
                features=chosen_feats,
                exp_features=eval_res.exp_features,
                debate_history=eval_res.debate_history,
                branch_id=branch_id,
                was_solve=bool(outcome.candidate_solutions),
                alt_candidates=tuple(alt_list),
            )
            updated_path = path_recs + [dec]

            if outcome.proved_impossible:
                ok_orig, orig_note = (
                    prove_system_range_contradiction(
                        equations_from_strs(init_state.original_eq_strs),
                        init_state.constraints,
                    )
                    if state.substitutions
                    else (True, outcome.note)
                )
                if ok_orig:
                    imp_audit = SolutionAudit(
                        assignment={"__impossibility__": "empty_real_domain"},
                        symbolic_pass=False,
                        numeric_residual=None,
                        domain_pass=True,
                        rejected_reason=orig_note,
                    )
                    impossibility_audits.append((imp_audit, updated_path))
                    steps.append(
                        StepLog(
                            cycle=cycles,
                            stage_summary=f"[Branch {branch_id}] Proved impossibility via {chosen_move.move_type}",
                            probe_note=probe_note,
                            compared_candidates=card.compared_count,
                            hypothesis=card,
                            experiment_ok=True,
                            experiment_note=orig_note,
                            complexity_before=comp_before,
                            complexity_after=0,
                            branch_id=branch_id,
                            debate_notes=eval_res.debate_notes,
                            mind_weights=eval_res.mind_weights,
                        )
                    )
                    break

            if outcome.candidate_solutions:
                if state.depth == 0 and chosen_move.move_type == "sympy_solve_direct":
                    solved_direct_step0 = True
                branch_candidates.append((state, list(outcome.candidate_solutions), updated_path))
                steps.append(
                    StepLog(
                        cycle=cycles,
                        stage_summary=f"[Branch {branch_id}] Solve candidate via {chosen_move.move_type}",
                        probe_note=probe_note,
                        compared_candidates=card.compared_count,
                        hypothesis=card,
                        experiment_ok=True,
                        experiment_note=outcome.note,
                        complexity_before=comp_before,
                        complexity_after=0,
                        branch_id=branch_id,
                        debate_notes=eval_res.debate_notes,
                        mind_weights=eval_res.mind_weights,
                    )
                )
                # Also allow fallback alternatives on the parent state if Gate 2 later rejects these candidates
                if chosen_move.move_type == "sympy_solve_direct":
                    alt_blocked = set(blocked)
                    alt_blocked.add((chosen_move.move_type, chosen_move.target_desc))
                    seq_counter += 1
                    heapq.heappush(
                        frontier,
                        (float(comp_before) + 20.0, seq_counter, branch_id, state, alt_blocked, path_recs, True, next_ledger),
                    )
                continue

            # New transformed branch states get fresh immutable state IDs so parent fallbacks stay intact
            comp_after_best = comp_before
            produced_bids: list[int] = []
            for ns in outcome.new_states:
                ns_eqs = equations_from_strs(ns.active_eq_strs)
                c_after = expr_complexity(ns_eqs)
                comp_after_best = min(comp_after_best, c_after)
                if c_after > max(comp_before * 3 + 25, 120):
                    negative_records.append(dec)
                    continue
                # Priority favors smaller complexity + higher neural state value
                priority = float(c_after) - 8.0 * state_val + float(ns.depth) * 1.5
                seq_counter += 1
                bid = next_branch_id
                next_branch_id += 1
                produced_bids.append(bid)
                heapq.heappush(
                    frontier,
                    (priority, seq_counter, bid, ns, set(), updated_path, False, next_ledger),
                )

            # Allow runner-up move on parent; boost priority when Self vs Debate gap or urgency spikes
            if len(scored_previews) >= 2:
                alt_blocked = set(blocked)
                alt_blocked.add((chosen_move.move_type, chosen_move.target_desc))
                seq_counter += 1
                debate_disagreed = eval_res.debate is not None and (
                    eval_res.debate.disagreement >= 0.30
                    or eval_res.debate.self_vs_debate_gap >= 0.25
                    or eval_res.debate.branch_urgency >= 0.48
                    or eval_res.debate.override_occurred
                )
                alt_penalty = 3.0 if debate_disagreed else 12.0
                heapq.heappush(
                    frontier,
                    (float(comp_before) + alt_penalty + float(state.depth) * 2.0, seq_counter, branch_id, state, alt_blocked, path_recs, True, next_ledger),
                )

            steps.append(
                StepLog(
                    cycle=cycles,
                    stage_summary=f"[Branch {branch_id}] Transformed via {chosen_move.move_type}",
                    probe_note=probe_note,
                    compared_candidates=card.compared_count,
                    hypothesis=card,
                    experiment_ok=True,
                    experiment_note=outcome.note,
                    complexity_before=comp_before,
                    complexity_after=comp_after_best,
                    branch_id=branch_id,
                    produced_branch_ids=tuple(produced_bids),
                    debate_notes=eval_res.debate_notes,
                    mind_weights=eval_res.mind_weights,
                )
            )

        # GATE 2: FINAL CONCLUDE SELF-CHECK ACROSS ALL COLLECTED BRANCH CANDIDATES
        all_verified: list[dict[str, str]] = []
        all_rejected = []
        all_audits = []
        winning_paths: list[list[_RecordedDecision]] = []
        trap_paths: list[list[_RecordedDecision]] = []

        for br_state, br_raw_sols, br_path in branch_candidates:
            br_receipt = verify_candidates(br_state, br_raw_sols)
            all_audits.extend(br_receipt.audits)
            all_rejected.extend(br_receipt.rejected_candidates)
            if br_receipt.verified_solutions:
                for sol in br_receipt.verified_solutions:
                    if sol not in all_verified:
                        all_verified.append(sol)
                winning_paths.append(br_path)
            elif br_receipt.rejected_candidates:
                trap_paths.append(br_path)

        for imp_audit, _imp_path in impossibility_audits:
            all_audits.append(imp_audit)
            all_rejected.append(imp_audit)

        # Combine verified solutions and run global adversarial completeness check on original equations
        if all_verified:
            final_receipt = verify_candidates(init_state, all_verified)
            # Preserve any earlier rejected trap records on the receipt for transparent reporting
            final_receipt = VerificationReceipt(
                verdict=final_receipt.verdict,
                verified_solutions=final_receipt.verified_solutions,
                rejected_candidates=tuple(all_rejected),
                audits=tuple(all_audits),
                completeness_note=final_receipt.completeness_note,
                missed_root_detected=final_receipt.missed_root_detected,
            )
        elif all_rejected:
            imp_note = (
                impossibility_audits[0][0].rejected_reason
                if impossibility_audits and impossibility_audits[0][0].rejected_reason
                else "Gate 2 rejected all candidate solutions (extraneous or domain invalid)"
            )
            final_receipt = VerificationReceipt(
                verdict=Verdict.REJECTED,
                verified_solutions=(),
                rejected_candidates=tuple(all_rejected),
                audits=tuple(all_audits),
                completeness_note=imp_note,
                missed_root_detected=False,
            )
        else:
            final_receipt = VerificationReceipt(
                verdict=Verdict.UNSOLVED,
                verified_solutions=(),
                rejected_candidates=(),
                audits=(),
                completeness_note="Investigation exhausted cycle/evidence budget without verified solution",
                missed_root_detected=False,
            )

        summary = (
            f"Verdict={final_receipt.verdict.value} | "
            f"verified={len(final_receipt.verified_solutions)} | "
            f"rejected={len(final_receipt.rejected_candidates)} | "
            f"cycles={cycles} | {final_receipt.completeness_note}"
        )

        report_obj = InvestigationReport(
            equations=init_state.original_eq_strs,
            verdict=final_receipt.verdict,
            solutions=final_receipt.verified_solutions,
            verification=final_receipt,
            steps=steps,
            cycles_used=cycles,
            solved_by_baseline_sympy=solved_direct_step0,
            summary=summary,
        )

        # Persist to ExperienceStore (only verified breakthroughs + caught traps enter training!)
        if record_memory and self.store is not None:
            orig_eqs = equations_from_strs(init_state.original_eq_strs)
            sig_text = canonical_signature_text(orig_eqs)
            sig_vec = extract_structural_signature(orig_eqs)
            init_comp = expr_complexity(orig_eqs)

            if final_receipt.verdict == Verdict.VERIFIED and winning_paths:
                from math_whiz.novelty import compute_novelty_score, count_exact_symbolic
                from math_whiz.sandbox import is_sympy_stumper

                meta = self.store.get_problem_meta(problem_id) if problem_id is not None else None
                src = str(meta["source"]) if meta else "custom:solve"
                stumper = (
                    bool(meta["sympy_stumper"])
                    if meta is not None
                    else is_sympy_stumper(init_state.original_eq_strs, timeout_s=0.8)
                )
                novelty_score, novelty_breakdown = compute_novelty_score(
                    self.store,
                    report_obj,
                    source=src,
                    sympy_stumper=stumper,
                )
                serialized_steps = [
                    {
                        "cycle": s.cycle,
                        "branch_id": s.branch_id,
                        "produced_branch_ids": list(s.produced_branch_ids),
                        "stage_summary": s.stage_summary,
                        "probe_note": s.probe_note,
                        "compared_candidates": s.compared_candidates,
                        "move_type": s.hypothesis.chosen.move.move_type if s.hypothesis.chosen else "ABSTAIN",
                        "move_params": dict(s.hypothesis.chosen.move.params) if s.hypothesis.chosen else {},
                        "move_target": s.hypothesis.chosen.move.target_desc if s.hypothesis.chosen else "",
                        "evidence_reasons": list(s.hypothesis.chosen.reasons) if s.hypothesis.chosen else [],
                        "debate_notes": list(s.debate_notes),
                        "mind_weights": dict(s.mind_weights),
                        "experiment_ok": s.experiment_ok,
                        "experiment_note": s.experiment_note,
                        "complexity_before": s.complexity_before,
                        "complexity_after": s.complexity_after,
                    }
                    for s in steps
                ]
                peak_c = max([init_comp] + [s.complexity_before for s in steps] + [s.complexity_after for s in steps])
                self.store.upsert_discovery(
                    problem_id=problem_id,
                    canonical_sig=sig_text,
                    equations=init_state.original_eq_strs,
                    source=src,
                    title=" ; ".join(init_state.original_eq_strs)[:72],
                    verdict=final_receipt.verdict.value,
                    solutions=[dict(d) for d in final_receipt.verified_solutions],
                    trace_steps=serialized_steps,
                    cycles_used=cycles,
                    peak_complexity=peak_c,
                    exact_symbolic_count=count_exact_symbolic(final_receipt.verified_solutions),
                    sympy_stumper=stumper,
                    novelty_score=novelty_score,
                    novelty_breakdown=novelty_breakdown,
                )

                first_move = winning_paths[0][0] if winning_paths[0] else None
                if first_move is not None:
                    self.store.add_solved_pattern(
                        canonical_sig=sig_text,
                        equations=init_state.original_eq_strs,
                        signature_vec=sig_vec,
                        winning_move_type=first_move.move_type,
                        winning_target_desc=steps[0].hypothesis.chosen.move.target_desc
                        if steps and steps[0].hypothesis.chosen
                        else first_move.move_type,
                        complexity=init_comp,
                    )
                for path in winning_paths:
                    for idx_d, dec in enumerate(path):
                        gid = uuid.uuid4().hex[:12] if dec.alt_candidates else None
                        self.store.add_training_trace(
                            tokens=dec.tokens,
                            move_type=dec.move_type,
                            features=dec.features,
                            label=1.0,
                            value_target=1.0,
                            is_anchor=(idx_d == 0 and not solved_direct_step0),
                            sync_mode="self",
                            exp_features=dec.exp_features,
                            debate_history=dec.debate_history,
                            step_group_id=gid,
                        )
                        for alt_move, alt_feats in dec.alt_candidates:
                            self.store.add_training_trace(
                                tokens=dec.tokens,
                                move_type=alt_move,
                                features=alt_feats,
                                label=0.15,
                                value_target=0.30,
                                is_anchor=False,
                                sync_mode="self_alt",
                                exp_features=dec.exp_features,
                                debate_history=dec.debate_history,
                                step_group_id=gid,
                            )

            for _imp_a, ipath in impossibility_audits:
                for dec in ipath:
                    self.store.add_training_trace(
                        tokens=dec.tokens,
                        move_type=dec.move_type,
                        features=dec.features,
                        label=1.0,
                        value_target=0.85,
                        is_anchor=False,
                        sync_mode="self",
                        exp_features=dec.exp_features,
                        debate_history=dec.debate_history,
                    )
            for tpath in trap_paths:
                for dec in tpath:
                    self.store.add_training_trace(
                        tokens=dec.tokens,
                        move_type=dec.move_type,
                        features=dec.features,
                        label=0.0,
                        value_target=0.1,
                        is_anchor=False,
                        sync_mode="trap",
                        exp_features=dec.exp_features,
                        debate_history=dec.debate_history,
                    )
            for ndec in negative_records[:6]:
                self.store.add_training_trace(
                    tokens=ndec.tokens,
                    move_type=ndec.move_type,
                    features=ndec.features,
                    label=0.0,
                    value_target=0.0,
                    is_anchor=False,
                    sync_mode="trap",
                    exp_features=ndec.exp_features,
                    debate_history=ndec.debate_history,
                )

            if problem_id is not None:
                trace_summary = [
                    {
                        "cycle": s.cycle,
                        "stage": s.stage_summary,
                        "move": s.hypothesis.chosen.move.move_type if s.hypothesis.chosen else "ABSTAIN",
                        "exp": s.experiment_note,
                        "c_before": s.complexity_before,
                        "c_after": s.complexity_after,
                    }
                    for s in steps
                ]
                self.store.record_problem_result(
                    problem_id,
                    verdict=final_receipt.verdict.value,
                    solutions=final_receipt.verified_solutions,
                    trace_summary=trace_summary,
                )

        return report_obj
