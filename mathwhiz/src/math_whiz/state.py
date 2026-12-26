"""Core data structures for the Math Whiz Chalkboard and investigation lifecycle."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

CANDIDATE_FEATURE_DIM = 14
EXPERIENCE_FEATURE_DIM = 12
DEBATE_HISTORY_DIM = 8


@dataclass(frozen=True)
class DebateLedger:
    """Running memory of the 3-mind debate & Self-vs-Debate history along a reasoning branch."""

    rounds: int = 0
    mean_triad_conflict: float = 0.0
    last_triad_conflict: float = 0.0
    override_count: int = 0
    self_vs_debate_ema: float = 0.0
    last_self_conf: float = 0.5
    cumulative_struggle: float = 0.5
    alignment_trend: float = 0.0

    def to_vector(self) -> list[float]:
        """Serialize running debate tracker into fixed 8-D neural input vector."""
        return [
            min(1.0, self.rounds / 10.0),
            float(self.mean_triad_conflict),
            float(self.last_triad_conflict),
            float(self.override_count / max(1, self.rounds)),
            float(self.self_vs_debate_ema),
            float(self.last_self_conf),
            float(self.cumulative_struggle),
            float(self.alignment_trend),
        ]

    def advance(
        self,
        *,
        triad_conflict: float,
        overrode: bool,
        self_vs_debate_gap: float,
        self_conf: float,
        struggle: float,
    ) -> DebateLedger:
        """Return updated immutable ledger after observing one cycle of debate."""
        n = self.rounds + 1
        alpha = 0.4
        mean_conf = ((self.mean_triad_conflict * self.rounds) + triad_conflict) / n
        trend = max(-1.0, min(1.0, self.last_triad_conflict - triad_conflict))
        return DebateLedger(
            rounds=n,
            mean_triad_conflict=mean_conf,
            last_triad_conflict=triad_conflict,
            override_count=self.override_count + (1 if overrode else 0),
            self_vs_debate_ema=(1.0 - alpha) * self.self_vs_debate_ema + alpha * self_vs_debate_gap,
            last_self_conf=self_conf,
            cumulative_struggle=(1.0 - alpha) * self.cumulative_struggle + alpha * struggle,
            alignment_trend=trend,
        )


@dataclass(frozen=True)
class MindDebateOutput:
    """Output of Main Mind (Self Conclusion) compared against Tracked 3-Mind Debate (What, Whom, Why)."""

    scores: list[float]
    value: float
    abstain_prob: float
    self_probs: list[float]
    debate_probs: list[float]
    what_probs: list[float]
    whom_probs: list[float]
    why_probs: list[float]
    main_probs: list[float]
    trust_weights: tuple[float, float, float]
    dual_weights: tuple[float, float]  # (beta_self, beta_debate)
    self_top_idx: int
    debate_top_idx: int
    what_top_idx: int
    whom_top_idx: int
    why_top_idx: int
    neural_top_idx: int
    final_top_idx: int
    disagreement: float
    self_vs_debate_gap: float
    conflict_alert: float
    whom_struggle: float
    whom_regret: float
    conclusion_confidence: float
    branch_urgency: float
    override_occurred: bool


class Verdict(str, Enum):
    """Strict verification outcome produced by Gate 2 (Final Conclude)."""

    VERIFIED = "VERIFIED"
    PARTIAL = "PARTIAL"
    REJECTED = "REJECTED"
    UNSOLVED = "UNSOLVED"


@dataclass(frozen=True)
class SubstitutionRecord:
    """Tracks a single substitution so solutions can unwind back to original variables."""

    alias: str
    expr_str: str


@dataclass(frozen=True)
class DomainConstraint:
    """Domain legality condition extracted from original or transformed equations."""

    kind: str  # "nonzero", "nonnegative", "positive"
    expr_str: str
    source: str


@dataclass(frozen=True)
class ProbeReport:
    """Fast empirical clues collected during Inner Observe."""

    sampled_points: int
    sign_changes: int
    near_zero_hits: tuple[dict[str, float], ...]
    min_residual: float | None
    has_radicals: bool
    has_denominators: bool
    has_logs: bool
    has_trig: bool
    has_exponentials: bool
    repeated_subexprs: tuple[str, ...]
    variable_clusters: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class CandidateMove:
    """A concrete algebraic/symbolic move generated for Inner Compare Multiple."""

    move_type: str
    target_desc: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidatePreview:
    """Dry-run evidence and multi-analogy comparison for a single candidate move."""

    move: CandidateMove
    applicable: bool
    precondition_ok: bool
    precondition_note: str
    before_complexity: int
    after_complexity: int
    complexity_delta: int
    vars_before: int
    vars_after: int
    analogy_score: float
    analogy_refs: tuple[int, ...]
    evidence_score: float
    predicted_gain: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class HypothesisCard:
    """Formal evidence-backed decision emitted by Gate 1 (Hypothesis Loop)."""

    accepted: bool
    chosen: CandidatePreview | None
    compared_count: int
    abstain_reason: str | None
    predicted_complexity_drop: int
    falsifier: str
    evidence_summary: tuple[str, ...]


@dataclass
class StepLog:
    """Human-readable investigator notebook entry for one outer-loop cycle."""

    cycle: int
    stage_summary: str
    probe_note: str
    compared_candidates: int
    hypothesis: HypothesisCard
    experiment_ok: bool
    experiment_note: str
    complexity_before: int
    complexity_after: int
    branch_id: int = 0
    produced_branch_ids: tuple[int, ...] = ()
    debate_notes: tuple[str, ...] = ()
    mind_weights: dict[str, float] = field(default_factory=dict)


@dataclass
class ChalkboardState:
    """Exact working state held in RAM so the brain never drops variables or constraints."""

    original_eq_strs: tuple[str, ...]
    active_eq_strs: tuple[str, ...]
    original_vars: tuple[str, ...]
    active_vars: tuple[str, ...]
    substitutions: tuple[SubstitutionRecord, ...] = ()
    constraints: tuple[DomainConstraint, ...] = ()
    visited_fingerprints: tuple[str, ...] = ()
    depth: int = 0

    def clone_with(
        self,
        *,
        active_eq_strs: tuple[str, ...] | None = None,
        active_vars: tuple[str, ...] | None = None,
        substitutions: tuple[SubstitutionRecord, ...] | None = None,
        constraints: tuple[DomainConstraint, ...] | None = None,
        visited_fingerprints: tuple[str, ...] | None = None,
        depth: int | None = None,
    ) -> ChalkboardState:
        """Return an updated state copy without mutating the parent branch."""
        return ChalkboardState(
            original_eq_strs=self.original_eq_strs,
            active_eq_strs=active_eq_strs if active_eq_strs is not None else self.active_eq_strs,
            original_vars=self.original_vars,
            active_vars=active_vars if active_vars is not None else self.active_vars,
            substitutions=substitutions if substitutions is not None else self.substitutions,
            constraints=constraints if constraints is not None else self.constraints,
            visited_fingerprints=(
                visited_fingerprints
                if visited_fingerprints is not None
                else self.visited_fingerprints
            ),
            depth=depth if depth is not None else self.depth,
        )


@dataclass(frozen=True)
class SolutionAudit:
    """Detailed verification receipt for one candidate solution vector."""

    assignment: dict[str, str]
    symbolic_pass: bool
    numeric_residual: float | None
    domain_pass: bool
    rejected_reason: str | None


@dataclass(frozen=True)
class VerificationReceipt:
    """Complete Gate 2 audit report before any answer is accepted."""

    verdict: Verdict
    verified_solutions: tuple[dict[str, str], ...]
    rejected_candidates: tuple[SolutionAudit, ...]
    audits: tuple[SolutionAudit, ...]
    completeness_note: str
    missed_root_detected: bool


@dataclass
class InvestigationReport:
    """Full notebook log, verdict, and reusable trace emitted by an investigation."""

    equations: tuple[str, ...]
    verdict: Verdict
    solutions: tuple[dict[str, str], ...]
    verification: VerificationReceipt
    steps: list[StepLog]
    cycles_used: int
    solved_by_baseline_sympy: bool
    summary: str
