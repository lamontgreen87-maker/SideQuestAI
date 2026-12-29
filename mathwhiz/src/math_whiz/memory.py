"""Persistent SQLite store for hunted problems, pattern memory, and self-tuning traces."""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from math_whiz.state import DEBATE_HISTORY_DIM, EXPERIENCE_FEATURE_DIM

_DB_LOCKS_GUARD = threading.Lock()
_DB_LOCKS: dict[Path, threading.RLock] = {}


def _get_db_lock(db_path: Path) -> threading.RLock:
    resolved = db_path.resolve()
    with _DB_LOCKS_GUARD:
        lock = _DB_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _DB_LOCKS[resolved] = lock
        return lock


@dataclass(frozen=True)
class PatternMatch:
    """Historical solved pattern retrieved during Compare / Compare Multiple."""

    pattern_id: int
    similarity: float
    winning_move_type: str
    winning_target_desc: str
    equations_json: str
    complexity: int


@dataclass(frozen=True)
class TrainingSample:
    """Supervised / RL experience tuple used during Sleep self-tuning."""

    sample_id: int
    tokens: list[int]
    move_type: str
    features: list[float]
    label: float  # 1.0 verified win path, 0.0 dead-end / trap
    value_target: float
    is_anchor: bool
    exp_features: list[float] = None  # type: ignore[assignment]
    debate_history: list[float] = None  # type: ignore[assignment]
    step_group_id: str | None = None

    def __post_init__(self) -> None:
        if self.exp_features is None:
            object.__setattr__(self, "exp_features", [0.0] * EXPERIENCE_FEATURE_DIM)
        if self.debate_history is None:
            object.__setattr__(self, "debate_history", [0.0] * DEBATE_HISTORY_DIM)


_PATTERN_WEIGHTS: tuple[float, ...] = (
    0.8, 1.0, 1.0, 0.8, 0.8,
    1.5, 1.8, 2.5, 2.2, 2.2, 2.5, 2.5, 2.5,
    2.5, 2.0, 2.5,
)


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute bounded cosine similarity between equal-length feature vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = sum(a * a for a in vec_a) ** 0.5
    norm_b = sum(b * b for b in vec_b) ** 0.5
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _pattern_analogy_similarity(
    query_vec: list[float],
    stored_vec: list[float],
    winning_move_type: str,
) -> float:
    """Blend raw cosine with structural operator-profile and move-compatibility similarity."""
    raw_sim = _cosine_similarity(query_vec, stored_vec)
    if len(query_vec) != len(stored_vec) or len(query_vec) != len(_PATTERN_WEIGHTS):
        return raw_sim

    dot_w = sum(w * a * b for w, a, b in zip(_PATTERN_WEIGHTS, query_vec, stored_vec))
    norm_qa = sum(w * a * a for w, a in zip(_PATTERN_WEIGHTS, query_vec)) ** 0.5
    norm_sb = sum(w * b * b for w, b in zip(_PATTERN_WEIGHTS, stored_vec)) ** 0.5
    weighted_sim = max(0.0, min(1.0, dot_w / (norm_qa * norm_sb))) if (norm_qa > 0.0 and norm_sb > 0.0) else raw_sim

    sim = 0.60 * weighted_sim + 0.40 * raw_sim
    # Incompatible arity (single-var vs multivariable system)
    if (query_vec[15] > 0.5) != (stored_vec[15] > 0.5):
        sim *= 0.55
    # Operator gating against irrelevant move analogies
    if query_vec[8] <= 0.0 and winning_move_type == "isolate_and_square":
        sim *= 0.40
    if query_vec[9] <= 0.0 and winning_move_type == "clear_denominators":
        sim *= 0.50
    # Boost aligned structural families (repeated scaled sub-patterns or nested surds)
    if query_vec[13] >= 0.16:
        if stored_vec[13] >= 0.16 and winning_move_type == "substitute_subtree":
            sim *= 1.15
        elif winning_move_type == "factor_split" and (query_vec[8] > 0.0 or query_vec[9] > 0.0):
            sim *= 0.85
    if query_vec[8] > 0.0 and query_vec[14] >= 0.55 and stored_vec[8] > 0.0 and stored_vec[14] >= 0.55:
        sim *= 1.08
    return max(0.0, min(1.0, sim))


def _synthesize_exp_features(features: list[float], label: float) -> list[float]:
    """Derive an estimated 12-D trajectory/experience vector for legacy traces lacking exp_features_json."""
    depth_norm = float(features[12]) if len(features) > 12 else 0.0
    c_drop = float(features[2]) if len(features) > 2 else 0.0
    analogy = float(features[7]) if len(features) > 7 else 0.0
    hazards = 0.5 * ((float(features[9]) if len(features) > 9 else 0.0) + (float(features[10]) if len(features) > 10 else 0.0))
    probe_sig = float(features[11]) if len(features) > 11 else 0.0
    return [
        depth_norm,
        depth_norm * 0.6,
        c_drop,
        0.0,
        hazards * 0.5,
        depth_norm * 0.4,
        0.0 if label >= 0.5 else 0.5,
        analogy,
        hazards,
        probe_sig,
        probe_sig * 0.5,
        0.0,
    ]


class ExperienceStore:
    """Thread-safe local SQLite store backing memory, queues, and checkpoint telemetry."""

    def __init__(self, db_path: str | Path = "data/math_whiz.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = _get_db_lock(self.db_path)
        self._pattern_cache_key: int | None = None
        self._pattern_cache_ts: float = 0.0
        self._pattern_pool_cache: list[tuple[int, str, list[float], str, str, int]] = []
        self._init_schema()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            try:
                with conn:
                    yield conn
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;

                CREATE TABLE IF NOT EXISTS problems (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    canonical_sig TEXT UNIQUE NOT NULL,
                    equations_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    sympy_stumper INTEGER NOT NULL DEFAULT 1,
                    verdict TEXT NOT NULL DEFAULT 'UNSOLVED',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    solutions_json TEXT,
                    trace_json TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS solved_patterns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    canonical_sig TEXT NOT NULL,
                    equations_json TEXT NOT NULL,
                    signature_vec_json TEXT NOT NULL,
                    winning_move_type TEXT NOT NULL,
                    winning_target_desc TEXT NOT NULL,
                    complexity INTEGER NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS training_traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tokens_json TEXT NOT NULL,
                    move_type TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    label REAL NOT NULL,
                    value_target REAL NOT NULL,
                    is_anchor INTEGER NOT NULL DEFAULT 0,
                    sync_mode TEXT NOT NULL DEFAULT 'self',
                    consumed_in_sleep INTEGER NOT NULL DEFAULT 0,
                    exp_features_json TEXT,
                    debate_hist_json TEXT,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    path TEXT NOT NULL,
                    arena_score REAL NOT NULL,
                    solved_count INTEGER NOT NULL,
                    total_eval INTEGER NOT NULL,
                    promoted INTEGER NOT NULL,
                    notes TEXT NOT NULL,
                    metrics_json TEXT,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bots (
                    bot_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    specialty TEXT NOT NULL,
                    elo REAL NOT NULL DEFAULT 1000.0,
                    wins INTEGER NOT NULL DEFAULT 0,
                    critic_bounties INTEGER NOT NULL DEFAULT 0,
                    submissions INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS daily_challenges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    day_key TEXT NOT NULL,
                    canonical_sig TEXT NOT NULL,
                    equations_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    UNIQUE(day_key, canonical_sig)
                );

                CREATE TABLE IF NOT EXISTS league_submissions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    challenge_id INTEGER NOT NULL,
                    bot_id TEXT NOT NULL,
                    day_key TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    replay_ok INTEGER NOT NULL,
                    replay_note TEXT NOT NULL,
                    solutions_json TEXT NOT NULL,
                    trace_steps_json TEXT NOT NULL,
                    cycles_used INTEGER NOT NULL,
                    peak_complexity INTEGER NOT NULL,
                    exact_symbolic_count INTEGER NOT NULL,
                    score REAL NOT NULL,
                    critic_downgraded INTEGER NOT NULL DEFAULT 0,
                    critic_note TEXT NOT NULL DEFAULT '',
                    is_winner INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS debate_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    challenge_id INTEGER NOT NULL UNIQUE,
                    day_key TEXT NOT NULL,
                    winner_submission_id INTEGER,
                    winner_bot_id TEXT,
                    summary TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS discoveries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    problem_id INTEGER,
                    canonical_sig TEXT UNIQUE NOT NULL,
                    equations_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    title TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    solutions_json TEXT NOT NULL,
                    trace_steps_json TEXT NOT NULL,
                    cycles_used INTEGER NOT NULL,
                    peak_complexity INTEGER NOT NULL,
                    exact_symbolic_count INTEGER NOT NULL,
                    sympy_stumper INTEGER NOT NULL DEFAULT 0,
                    novelty_score REAL NOT NULL DEFAULT 0.0,
                    novelty_breakdown_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'READY',
                    submitted_challenge_id INTEGER,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS theorem_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    canonical_sig TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    statement TEXT NOT NULL,
                    domain_spec TEXT NOT NULL,
                    lhs_str TEXT NOT NULL,
                    rhs_str TEXT NOT NULL,
                    status TEXT NOT NULL,
                    proof_certificate TEXT,
                    lemmas_json TEXT NOT NULL,
                    counterexamples_json TEXT NOT NULL,
                    barrier_tags_json TEXT NOT NULL,
                    trace_steps_json TEXT NOT NULL,
                    sft_messages_json TEXT NOT NULL,
                    contrastive_pairs_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    cycles_used INTEGER NOT NULL DEFAULT 0,
                    rung TEXT NOT NULL DEFAULT 'rung2',
                    lean4_verified INTEGER NOT NULL DEFAULT 0,
                    lean4_code TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS curriculum_state (
                    rung TEXT PRIMARY KEY,
                    tier INTEGER NOT NULL DEFAULT 1,
                    streak INTEGER NOT NULL DEFAULT 0,
                    last_pass_rate REAL NOT NULL DEFAULT 0.0,
                    last_pure_nn_rate REAL NOT NULL DEFAULT 0.0,
                    unlocked_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS failure_refinements (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    problem_id INTEGER,
                    rung TEXT NOT NULL DEFAULT 'r1',
                    tier INTEGER NOT NULL DEFAULT 1,
                    canonical_sig TEXT UNIQUE NOT NULL,
                    equations_json TEXT NOT NULL,
                    failure_kind TEXT NOT NULL,
                    bridge_problem_ids_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'QUEUED',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS frontier_conjectures (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signature TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    source_kind TEXT NOT NULL DEFAULT 'stage7_reduction',
                    rung TEXT NOT NULL DEFAULT 'stage7_frontier',
                    statement TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'UNPROVED',
                    lemma_dag_json TEXT NOT NULL DEFAULT '[]',
                    lean4_code TEXT NOT NULL DEFAULT '',
                    lean4_verified INTEGER NOT NULL DEFAULT 0,
                    counterexample_json TEXT NOT NULL DEFAULT '[]',
                    proof_certificate TEXT NOT NULL DEFAULT '',
                    error_summary TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS stage8_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signature TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    track TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    difficulty INTEGER NOT NULL DEFAULT 1,
                    statement TEXT NOT NULL,
                    lean_target TEXT NOT NULL,
                    is_external_open INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'QUEUED',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    proof_code TEXT NOT NULL DEFAULT '',
                    winning_tactic TEXT NOT NULL DEFAULT '',
                    error_summary TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'curriculum:stage8',
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pvp_challenges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    division TEXT NOT NULL,
                    day_key TEXT NOT NULL,
                    signature TEXT NOT NULL,
                    title TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    seed INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    created_at REAL NOT NULL,
                    UNIQUE(division, day_key, signature)
                );

                CREATE TABLE IF NOT EXISTS pvp_submissions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    challenge_id INTEGER NOT NULL,
                    bot_id TEXT NOT NULL,
                    division TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    answer_payload_json TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    verified_ok INTEGER NOT NULL,
                    score REAL NOT NULL,
                    elapsed_ms REAL NOT NULL DEFAULT 0.0,
                    critic_downgraded INTEGER NOT NULL DEFAULT 0,
                    critic_note TEXT NOT NULL DEFAULT '',
                    is_winner INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    UNIQUE(challenge_id, bot_id)
                );

                CREATE TABLE IF NOT EXISTS pvp_matches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    challenge_id INTEGER NOT NULL UNIQUE,
                    division TEXT NOT NULL,
                    winner_bot_id TEXT,
                    summary TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    elo_deltas_json TEXT NOT NULL,
                    critic_bounties_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS money_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dedup_key TEXT UNIQUE NOT NULL,
                    category TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    poc_path TEXT NOT NULL DEFAULT '',
                    channels_json TEXT NOT NULL DEFAULT '{}',
                    acknowledged INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            now_ts = time.time()
            for default_rung in ("r1", "r2", "r3"):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO curriculum_state (
                        rung, tier, streak, last_pass_rate, last_pure_nn_rate, unlocked_at, updated_at
                    )
                    VALUES (?, 1, 0, 0.0, 0.0, ?, ?)
                    """,
                    (default_rung, now_ts, now_ts),
                )
            # Safe schema migration for existing DBs
            cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(training_traces)").fetchall()
            }
            if "sync_mode" not in cols:
                conn.execute(
                    "ALTER TABLE training_traces ADD COLUMN sync_mode TEXT NOT NULL DEFAULT 'self'"
                )
            if "consumed_in_sleep" not in cols:
                conn.execute(
                    "ALTER TABLE training_traces ADD COLUMN consumed_in_sleep INTEGER NOT NULL DEFAULT 0"
                )
            if "exp_features_json" not in cols:
                conn.execute(
                    "ALTER TABLE training_traces ADD COLUMN exp_features_json TEXT"
                )
            if "debate_hist_json" not in cols:
                conn.execute(
                    "ALTER TABLE training_traces ADD COLUMN debate_hist_json TEXT"
                )
            if "step_group_id" not in cols:
                conn.execute(
                    "ALTER TABLE training_traces ADD COLUMN step_group_id TEXT"
                )
            thm_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(theorem_runs)").fetchall()
            }
            if "rung" not in thm_cols:
                conn.execute(
                    "ALTER TABLE theorem_runs ADD COLUMN rung TEXT NOT NULL DEFAULT 'rung2'"
                )
            if "lean4_verified" not in thm_cols:
                conn.execute(
                    "ALTER TABLE theorem_runs ADD COLUMN lean4_verified INTEGER NOT NULL DEFAULT 0"
                )
            if "lean4_code" not in thm_cols:
                conn.execute(
                    "ALTER TABLE theorem_runs ADD COLUMN lean4_code TEXT"
                )
            ckpt_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(checkpoints)").fetchall()
            }
            if "metrics_json" not in ckpt_cols:
                conn.execute("ALTER TABLE checkpoints ADD COLUMN metrics_json TEXT")

            bot_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(bots)").fetchall()
            }
            if "api_key_hash" not in bot_cols:
                conn.execute("ALTER TABLE bots ADD COLUMN api_key_hash TEXT")
            if "author" not in bot_cols:
                conn.execute("ALTER TABLE bots ADD COLUMN author TEXT NOT NULL DEFAULT ''")
            if "architecture" not in bot_cols:
                conn.execute("ALTER TABLE bots ADD COLUMN architecture TEXT NOT NULL DEFAULT ''")
            if "is_external" not in bot_cols:
                conn.execute("ALTER TABLE bots ADD COLUMN is_external INTEGER NOT NULL DEFAULT 0")
            pm_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(pvp_matches)").fetchall()
            }
            if "critic_bounties_json" not in pm_cols:
                conn.execute("ALTER TABLE pvp_matches ADD COLUMN critic_bounties_json TEXT NOT NULL DEFAULT '{}'")

            # Indexes keep multi-week (250k+ trace) queries & Sleep sampling fast
            conn.executescript(
                """
                CREATE INDEX IF NOT EXISTS idx_traces_sleep_label_id
                    ON training_traces(consumed_in_sleep, label, id DESC);
                CREATE INDEX IF NOT EXISTS idx_traces_anchor_id
                    ON training_traces(is_anchor, id DESC);
                CREATE INDEX IF NOT EXISTS idx_traces_move_anchor_id
                    ON training_traces(move_type, is_anchor, label, id DESC);
                CREATE INDEX IF NOT EXISTS idx_traces_group_id
                    ON training_traces(step_group_id);
                CREATE INDEX IF NOT EXISTS idx_traces_created
                    ON training_traces(created_at);
                CREATE INDEX IF NOT EXISTS idx_problems_verdict_upd
                    ON problems(verdict, updated_at);
                CREATE INDEX IF NOT EXISTS idx_thm_rung_status_l4
                    ON theorem_runs(rung, status, lean4_verified, updated_at);
                CREATE INDEX IF NOT EXISTS idx_solved_patterns_move_id
                    ON solved_patterns(winning_move_type, id DESC);
                """
            )

            # Peer-sync lineage & deduplication columns + indexes
            for tbl in (
                "problems",
                "solved_patterns",
                "discoveries",
                "theorem_runs",
                "frontier_conjectures",
                "stage8_queue",
            ):
                tcols = {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
                if "origin_node" not in tcols:
                    conn.execute(f"ALTER TABLE {tbl} ADD COLUMN origin_node TEXT NOT NULL DEFAULT ''")
            if "trace_hash" not in cols:
                conn.execute("ALTER TABLE training_traces ADD COLUMN trace_hash TEXT")
            if "origin_node" not in cols:
                conn.execute("ALTER TABLE training_traces ADD COLUMN origin_node TEXT NOT NULL DEFAULT ''")
            conn.executescript(
                """
                CREATE INDEX IF NOT EXISTS idx_traces_hash
                    ON training_traces(trace_hash);
                CREATE INDEX IF NOT EXISTS idx_traces_created_id
                    ON training_traces(created_at, id);
                CREATE INDEX IF NOT EXISTS idx_problems_updated_id
                    ON problems(updated_at, id);
                CREATE INDEX IF NOT EXISTS idx_discoveries_updated_id
                    ON discoveries(updated_at, id);
                CREATE INDEX IF NOT EXISTS idx_thm_updated_id
                    ON theorem_runs(updated_at, id);
                CREATE INDEX IF NOT EXISTS idx_frontier_updated_id
                    ON frontier_conjectures(updated_at, id);
                CREATE INDEX IF NOT EXISTS idx_stage8_updated_id
                    ON stage8_queue(updated_at, id);
                CREATE INDEX IF NOT EXISTS idx_patterns_sig_move
                    ON solved_patterns(canonical_sig, winning_move_type);
                """
            )

    def upsert_problem(
        self,
        *,
        canonical_sig: str,
        equations: tuple[str, ...],
        source: str,
        sympy_stumper: bool,
    ) -> int:
        """Insert a discovered problem if unseen, returning its row id."""
        now = time.time()
        eq_json = json.dumps(list(equations))
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM problems WHERE canonical_sig = ?",
                (canonical_sig,),
            ).fetchone()
            if existing is not None:
                return int(existing["id"])
            cur = conn.execute(
                """
                INSERT INTO problems
                    (canonical_sig, equations_json, source, sympy_stumper, verdict,
                     attempts, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'UNSOLVED', 0, ?, ?)
                """,
                (canonical_sig, eq_json, source, int(sympy_stumper), now, now),
            )
            return int(cur.lastrowid)

    def fetch_pending_problems(self, limit: int = 10) -> list[dict[str, Any]]:
        """Pull queued work prioritizing fresh SymPy stumpers, then fresh items, then frontier misses."""
        rows_by_id: dict[int, sqlite3.Row] = {}
        cols = (
            "SELECT id, canonical_sig, equations_json, source, sympy_stumper, verdict, attempts "
            "FROM problems"
        )
        with self._connect() as conn:
            # 1. Fresh SymPy stumpers newest-first (avoids grinding old stalled problems)
            for r in conn.execute(
                f"{cols} WHERE verdict IN ('UNSOLVED', 'PARTIAL') AND attempts = 0 AND sympy_stumper = 1 "
                "ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall():
                rows_by_id.setdefault(int(r["id"]), r)

            # 2. Other fresh unsolved items
            if len(rows_by_id) < limit:
                for r in conn.execute(
                    f"{cols} WHERE verdict IN ('UNSOLVED', 'PARTIAL') AND attempts = 0 "
                    "ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall():
                    rows_by_id.setdefault(int(r["id"]), r)
                    if len(rows_by_id) >= limit:
                        break

            # 3. Single-attempt frontier misses (retested sparingly as checkpoints improve)
            if len(rows_by_id) < limit:
                for r in conn.execute(
                    f"{cols} WHERE verdict IN ('UNSOLVED', 'PARTIAL') AND attempts <= 1 "
                    "ORDER BY attempts ASC, id DESC LIMIT ?",
                    (limit,),
                ).fetchall():
                    rows_by_id.setdefault(int(r["id"]), r)
                    if len(rows_by_id) >= limit:
                        break

            # 4. Fallback for legacy/rejected retries when queue is otherwise empty
            if len(rows_by_id) < limit:
                for r in conn.execute(
                    f"{cols} WHERE verdict IN ('UNSOLVED', 'PARTIAL', 'REJECTED') "
                    "ORDER BY attempts ASC, id ASC LIMIT ?",
                    (limit,),
                ).fetchall():
                    rows_by_id.setdefault(int(r["id"]), r)
                    if len(rows_by_id) >= limit:
                        break

        return [
            {
                "id": int(r["id"]),
                "canonical_sig": str(r["canonical_sig"]),
                "equations": tuple(json.loads(r["equations_json"])),
                "source": str(r["source"]),
                "sympy_stumper": bool(r["sympy_stumper"]),
                "verdict": str(r["verdict"]),
                "attempts": int(r["attempts"]),
            }
            for r in list(rows_by_id.values())[:limit]
        ]

    def record_problem_result(
        self,
        problem_id: int,
        *,
        verdict: str,
        solutions: tuple[dict[str, str], ...],
        trace_summary: list[dict[str, Any]],
    ) -> None:
        """Persist investigation verdict, solutions, and trace summary."""
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE problems
                SET verdict = ?,
                    attempts = attempts + 1,
                    solutions_json = ?,
                    trace_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    verdict,
                    json.dumps(list(solutions)),
                    json.dumps(trace_summary),
                    now,
                    problem_id,
                ),
            )

    def add_solved_pattern(
        self,
        *,
        canonical_sig: str,
        equations: tuple[str, ...],
        signature_vec: list[float],
        winning_move_type: str,
        winning_target_desc: str,
        complexity: int,
    ) -> int:
        """Record a verified problem-solving pattern for future Compare steps."""
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO solved_patterns
                    (canonical_sig, equations_json, signature_vec_json,
                     winning_move_type, winning_target_desc, complexity, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    canonical_sig,
                    json.dumps(list(equations)),
                    json.dumps(signature_vec),
                    winning_move_type,
                    winning_target_desc,
                    complexity,
                    now,
                ),
            )
            self._pattern_cache_key = None
            return int(cur.lastrowid)

    def search_similar_patterns(
        self,
        signature_vec: list[float],
        *,
        top_k: int = 5,
        min_similarity: float = 0.25,
    ) -> list[PatternMatch]:
        """Return top-K structurally similar verified patterns across stratified move families."""
        now_m = time.monotonic()
        if self._pattern_cache_key is not None and (now_m - self._pattern_cache_ts) < 3.0:
            pool_snapshot = list(self._pattern_pool_cache)
        else:
            with self._connect() as conn:
                stat = conn.execute(
                    "SELECT COALESCE(MAX(id), 0) AS max_id FROM solved_patterns"
                ).fetchone()
                cache_key = int(stat["max_id"]) if stat is not None else 0
                if self._pattern_cache_key != cache_key:
                    seen_ids: set[int] = set()
                    pool: list[tuple[int, str, list[float], str, str, int]] = []
                    queries = (
                        ("SELECT id, equations_json, signature_vec_json, winning_move_type, winning_target_desc, complexity FROM solved_patterns ORDER BY id DESC LIMIT 350", ()),
                        ("SELECT id, equations_json, signature_vec_json, winning_move_type, winning_target_desc, complexity FROM solved_patterns WHERE winning_move_type = ? ORDER BY id DESC LIMIT 250", ("substitute_subtree",)),
                        ("SELECT id, equations_json, signature_vec_json, winning_move_type, winning_target_desc, complexity FROM solved_patterns WHERE winning_move_type = ? ORDER BY id DESC LIMIT 150", ("isolate_and_square",)),
                        ("SELECT id, equations_json, signature_vec_json, winning_move_type, winning_target_desc, complexity FROM solved_patterns WHERE winning_move_type = ? ORDER BY id DESC LIMIT 80", ("numeric_root_refine",)),
                        ("SELECT id, equations_json, signature_vec_json, winning_move_type, winning_target_desc, complexity FROM solved_patterns WHERE winning_move_type = ? ORDER BY id DESC LIMIT 80", ("clear_denominators",)),
                    )
                    for sql, params in queries:
                        for row in conn.execute(sql, params).fetchall():
                            pid = int(row["id"])
                            if pid in seen_ids:
                                continue
                            seen_ids.add(pid)
                            try:
                                stored_vec = [float(v) for v in json.loads(row["signature_vec_json"])]
                            except Exception:
                                continue
                            pool.append(
                                (
                                    pid,
                                    str(row["equations_json"]),
                                    stored_vec,
                                    str(row["winning_move_type"]),
                                    str(row["winning_target_desc"]),
                                    int(row["complexity"]),
                                )
                            )
                    self._pattern_pool_cache = pool
                    self._pattern_cache_key = cache_key
                self._pattern_cache_ts = time.monotonic()
                pool_snapshot = list(self._pattern_pool_cache)

        matches: list[PatternMatch] = []
        for pid, eq_json, stored_vec, win_move, win_desc, comp in pool_snapshot:
            sim = _pattern_analogy_similarity(signature_vec, stored_vec, win_move)
            if sim >= min_similarity:
                matches.append(
                    PatternMatch(
                        pattern_id=pid,
                        similarity=sim,
                        winning_move_type=win_move,
                        winning_target_desc=win_desc,
                        equations_json=eq_json,
                        complexity=comp,
                    )
                )
        matches.sort(key=lambda m: m.similarity, reverse=True)
        return matches[:top_k]

    def add_training_trace(
        self,
        *,
        tokens: list[int],
        move_type: str,
        features: list[float],
        label: float,
        value_target: float,
        is_anchor: bool = False,
        sync_mode: str = "self",
        exp_features: list[float] | None = None,
        debate_history: list[float] | None = None,
        step_group_id: str | None = None,
    ) -> None:
        """Append a verified positive or trap/dead-end training sample."""
        tok_json = json.dumps(tokens)
        feat_json = json.dumps(features)
        lbl_f = float(label)
        val_f = float(value_target)
        exp_json = json.dumps(exp_features) if exp_features is not None else None
        deb_json = json.dumps(debate_history) if debate_history is not None else None
        thash = self.compute_trace_hash(tok_json, move_type, feat_json, lbl_f, val_f)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO training_traces
                    (tokens_json, move_type, features_json, label, value_target,
                     is_anchor, sync_mode, consumed_in_sleep, exp_features_json,
                     debate_hist_json, step_group_id, created_at, trace_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?)
                """,
                (
                    tok_json,
                    move_type,
                    feat_json,
                    lbl_f,
                    val_f,
                    int(is_anchor),
                    sync_mode,
                    exp_json,
                    deb_json,
                    step_group_id,
                    time.time(),
                    thash,
                ),
            )

    def mark_traces_learned(self) -> int:
        """Mark all current training traces as consumed by a fine-tune session."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE training_traces SET consumed_in_sleep = 1 WHERE consumed_in_sleep = 0"
            )
            return int(cur.rowcount)

    def periodic_maintenance(self, *, max_consumed_traces: int = 180000) -> dict[str, Any]:
        """Truncate WAL log and cap stale consumed non-anchor traces for multi-week DB endurance."""
        pruned = 0
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) AS cnt FROM training_traces").fetchone()["cnt"])
            if total > max_consumed_traces:
                excess = total - max_consumed_traces
                cur = conn.execute(
                    """
                    DELETE FROM training_traces
                    WHERE id IN (
                        SELECT id FROM training_traces
                        WHERE consumed_in_sleep = 1 AND is_anchor = 0
                        ORDER BY id ASC
                        LIMIT ?
                    )
                    """,
                    (excess,),
                )
                pruned = int(cur.rowcount)

        # Checkpoint WAL outside active transaction so -wal file cannot grow indefinitely
        wal_ok = False
        with self._lock:
            raw_conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None, check_same_thread=False)
            try:
                raw_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                wal_ok = True
            except Exception:
                wal_ok = False
            finally:
                raw_conn.close()
        return {"pruned_traces": pruned, "wal_checkpoint_ok": wal_ok}

    @staticmethod
    def _row_to_sample(r: sqlite3.Row) -> TrainingSample:
        feats = list(json.loads(r["features_json"]))
        lbl = float(r["label"])
        raw_exp = r["exp_features_json"]
        if raw_exp:
            exp = [float(v) for v in json.loads(raw_exp)][:EXPERIENCE_FEATURE_DIM]
            if len(exp) < EXPERIENCE_FEATURE_DIM:
                exp.extend([0.0] * (EXPERIENCE_FEATURE_DIM - len(exp)))
        else:
            exp = _synthesize_exp_features(feats, lbl)
        raw_deb = r["debate_hist_json"]
        if raw_deb:
            deb = [float(v) for v in json.loads(raw_deb)][:DEBATE_HISTORY_DIM]
            if len(deb) < DEBATE_HISTORY_DIM:
                deb.extend([0.0] * (DEBATE_HISTORY_DIM - len(deb)))
        else:
            deb = [0.0] * DEBATE_HISTORY_DIM
        grp = r["step_group_id"]
        return TrainingSample(
            sample_id=int(r["id"]),
            tokens=list(json.loads(r["tokens_json"])),
            move_type=str(r["move_type"]),
            features=feats,
            label=lbl,
            value_target=float(r["value_target"]),
            is_anchor=bool(r["is_anchor"]),
            exp_features=exp,
            debate_history=deb,
            step_group_id=str(grp) if grp else None,
        )

    def load_training_samples(self, limit: int = 4000) -> list[TrainingSample]:
        """Load stratified unlearned, negative, recent step, and anchor samples with sibling groups."""
        cols_sql = (
            "SELECT id, tokens_json, move_type, features_json, label, value_target, "
            "is_anchor, exp_features_json, debate_hist_json, step_group_id FROM training_traces"
        )
        buckets = (
            ("consumed_in_sleep = 0 AND label >= 0.5", max(1, limit // 5)),
            ("consumed_in_sleep = 0 AND label < 0.5", max(1, limit // 5)),
            ("label < 0.5", max(1, limit // 4)),
            ("label >= 0.5 AND is_anchor = 0", max(1, limit // 5)),
            ("is_anchor = 1", max(1, limit // 4)),
        )
        rows_by_id: dict[int, sqlite3.Row] = {}
        with self._connect() as conn:
            # Guarantee every move_type retains verified positive AND balanced negative replay (prevents prior bias)
            all_moves = [
                str(r["move_type"])
                for r in conn.execute("SELECT DISTINCT move_type FROM training_traces").fetchall()
            ]
            per_move_pos = max(4, limit // 22)
            per_move_neg = max(3, limit // 30)
            for mv in all_moves:
                got_pos = 0
                for r in conn.execute(
                    f"{cols_sql} WHERE move_type = ? AND is_anchor = 1 AND label >= 0.5 ORDER BY id DESC LIMIT ?",
                    (mv, per_move_pos),
                ).fetchall():
                    if int(r["id"]) not in rows_by_id:
                        rows_by_id[int(r["id"])] = r
                        got_pos += 1
                if got_pos < per_move_pos:
                    for r in conn.execute(
                        f"{cols_sql} WHERE move_type = ? AND label >= 0.5 ORDER BY id DESC LIMIT ?",
                        (mv, per_move_pos - got_pos),
                    ).fetchall():
                        rows_by_id.setdefault(int(r["id"]), r)
                for r in conn.execute(
                    f"{cols_sql} WHERE move_type = ? AND label < 0.5 ORDER BY id DESC LIMIT ?",
                    (mv, per_move_neg),
                ).fetchall():
                    rows_by_id.setdefault(int(r["id"]), r)

            for where_sql, b_limit in buckets:
                for r in conn.execute(
                    f"{cols_sql} WHERE {where_sql} ORDER BY id DESC LIMIT ?",
                    (b_limit,),
                ).fetchall():
                    if len(rows_by_id) >= limit:
                        break
                    rows_by_id.setdefault(int(r["id"]), r)

            # Pull complete same-step candidate siblings for any selected grouped rows
            group_ids = sorted(
                {str(r["step_group_id"]) for r in rows_by_id.values() if r["step_group_id"]}
            )
            if group_ids:
                for i in range(0, len(group_ids), 200):
                    chunk = group_ids[i : i + 200]
                    placeholders = ",".join("?" for _ in chunk)
                    for r in conn.execute(
                        f"{cols_sql} WHERE step_group_id IN ({placeholders})",
                        chunk,
                    ).fetchall():
                        if len(rows_by_id) >= limit:
                            break
                        rows_by_id.setdefault(int(r["id"]), r)
                    if len(rows_by_id) >= limit:
                        break

            # Fill any remaining quota with recent traces (ensures small test DBs get all samples)
            if len(rows_by_id) < limit:
                for r in conn.execute(
                    f"{cols_sql} ORDER BY id DESC LIMIT ?",
                    (limit * 2,),
                ).fetchall():
                    rows_by_id.setdefault(int(r["id"]), r)
                    if len(rows_by_id) >= limit:
                        break

        ordered = sorted(rows_by_id.values(), key=lambda r: int(r["id"]), reverse=True)[:limit]
        return [self._row_to_sample(r) for r in ordered]

    def record_checkpoint(
        self,
        *,
        path: str,
        arena_score: float,
        solved_count: int,
        total_eval: int,
        promoted: bool,
        notes: str,
        metrics: dict[str, Any] | None = None,
    ) -> int:
        """Log a Sleep fine-tune evaluation and multi-rung progression metrics."""
        m_json = json.dumps(metrics) if metrics is not None else None
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO checkpoints
                    (path, arena_score, solved_count, total_eval, promoted, notes, metrics_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (path, arena_score, solved_count, total_eval, int(promoted), notes, m_json, time.time()),
            )
            return int(cur.lastrowid)

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        raw_m = d.pop("metrics_json", None)
        d["promoted"] = bool(d.get("promoted", 0))
        d["metrics"] = json.loads(raw_m) if raw_m else None
        return d

    def get_active_checkpoint(self) -> dict[str, Any] | None:
        """Return metadata for the most recently promoted neural brain checkpoint."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, path, arena_score, solved_count, total_eval, promoted, notes, metrics_json, created_at
                FROM checkpoints
                WHERE promoted = 1
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()
        if row is None:
            return None
        return self._row_to_checkpoint(row)

    def list_checkpoint_history(self, limit: int = 12) -> list[dict[str, Any]]:
        """Return chronological recent Sleep evaluations with multi-rung metrics."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, path, arena_score, solved_count, total_eval, promoted, notes, metrics_json, created_at
                FROM checkpoints
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_checkpoint(r) for r in reversed(rows)]

    def get_promoted_pure_nn_peak(self) -> dict[str, int] | None:
        """Scan all promoted checkpoints so verified Stage-5 Pure-NN peaks never age out."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT total_eval, metrics_json
                FROM checkpoints
                WHERE promoted = 1 AND metrics_json IS NOT NULL
                ORDER BY id DESC
                """
            ).fetchall()
        if not rows:
            return None
        best_solved = 0
        best_traps = 0
        best_acc = 0
        best_total = 16
        found = False
        for r in rows:
            try:
                m = json.loads(r["metrics_json"])
            except Exception:
                continue
            if not isinstance(m, dict) or m.get("r1_pure_nn_solved") is None:
                continue
            found = True
            p_sol = int(m["r1_pure_nn_solved"])
            p_traps = int(m.get("r1_pure_nn_traps", 0) or 0)
            p_tot = int(m.get("r1_pure_nn_total", r["total_eval"] or 16) or 16)
            if p_sol > best_solved:
                best_solved = p_sol
            if p_traps > best_traps:
                best_traps = p_traps
            if p_sol + p_traps > best_acc:
                best_acc = p_sol + p_traps
                best_total = p_tot
        if not found:
            return None
        return {
            "best_pure_nn": best_solved,
            "best_pure_traps": best_traps,
            "best_pure_acc": best_acc,
            "best_pure_total": best_total,
        }

    def get_stage3_grad_summary(self) -> dict[str, int]:
        """Return total Stage-3 graduate proved & Lean4-verified counts across all rows."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN status = 'PROVED' THEN 1 ELSE 0 END) AS proved_cnt,
                    SUM(CASE WHEN lean4_verified = 1 THEN 1 ELSE 0 END) AS lean4_cnt
                FROM theorem_runs
                WHERE rung = 'stage3_grad'
                """
            ).fetchone()
        return {
            "proved": int((row["proved_cnt"] if row else 0) or 0),
            "lean4": int((row["lean4_cnt"] if row else 0) or 0),
        }

    def get_between_lesson_summary(self) -> dict[str, Any]:
        """Measure productive reasoning yield collected since the most recent Sleep checkpoint."""
        with self._connect() as conn:
            row_ts = conn.execute("SELECT MAX(created_at) AS ts FROM checkpoints").fetchone()
            since_ts = float(row_ts["ts"]) if (row_ts is not None and row_ts["ts"] is not None) else 0.0

            trace_modes = {
                f"{r['sync_mode']}_{'pos' if float(r['lbl']) >= 0.5 else 'neg'}": int(r["cnt"])
                for r in conn.execute(
                    """
                    SELECT sync_mode, (CASE WHEN label >= 0.5 THEN 1.0 ELSE 0.0 END) AS lbl, COUNT(*) AS cnt
                    FROM training_traces
                    WHERE created_at > ?
                    GROUP BY sync_mode, lbl
                    """,
                    (since_ts,),
                ).fetchall()
            }
            prob_verdicts = {
                str(r["verdict"]): int(r["cnt"])
                for r in conn.execute(
                    "SELECT verdict, COUNT(*) AS cnt FROM problems WHERE updated_at > ? GROUP BY verdict",
                    (since_ts,),
                ).fetchall()
            }
            thm_rows = conn.execute(
                """
                SELECT rung, status, lean4_verified, COUNT(*) AS cnt
                FROM theorem_runs
                WHERE updated_at > ?
                GROUP BY rung, status, lean4_verified
                """,
                (since_ts,),
            ).fetchall()

        r2_proved = 0
        r2_refuted = 0
        r3_proved = 0
        r3_refuted = 0
        grad_proved = 0
        grad_refuted = 0
        frontier_new = 0
        lean4_new = 0
        mathlib_new = 0
        for r in thm_rows:
            cnt = int(r["cnt"])
            rung = str(r["rung"] or "rung2")
            st = str(r["status"])
            if rung.startswith("rung3"):
                if st == "PROVED":
                    r3_proved += cnt
                elif st == "REFUTED":
                    r3_refuted += cnt
            elif rung.startswith("stage7") or rung.startswith("stage8"):
                if st == "PROVED":
                    frontier_new += cnt
            elif rung.startswith("stage3") or rung.startswith("stage4"):
                if st == "PROVED":
                    grad_proved += cnt
                elif st == "REFUTED":
                    grad_refuted += cnt
            else:
                if st == "PROVED":
                    r2_proved += cnt
                elif st == "REFUTED":
                    r2_refuted += cnt
            if int(r["lean4_verified"] or 0) == 1:
                lean4_new += cnt
                if rung.startswith("stage4"):
                    mathlib_new += cnt

        pos_new = sum(v for k, v in trace_modes.items() if k.endswith("_pos"))
        neg_new = sum(v for k, v in trace_modes.items() if k.endswith("_neg"))
        return {
            "since_ts": since_ts,
            "r1_verified": prob_verdicts.get("VERIFIED", 0),
            "r1_traps": prob_verdicts.get("REJECTED", 0),
            "r1_unsolved": prob_verdicts.get("UNSOLVED", 0),
            "r2_proved": r2_proved,
            "r2_refuted": r2_refuted,
            "r3_proved": r3_proved,
            "r3_refuted": r3_refuted,
            "grad_proved": grad_proved,
            "grad_refuted": grad_refuted,
            "frontier_new": frontier_new,
            "lean4_new": lean4_new,
            "mathlib_new": mathlib_new,
            "traces_pos": pos_new,
            "traces_neg": neg_new,
            "contrast_alt_traces": trace_modes.get("self_alt_neg", 0),
            "trap_traces": trace_modes.get("trap_neg", 0),
        }

    def get_stats(self) -> dict[str, Any]:
        """Return summary metrics for CLI status, learning backlog, and remote UI."""
        with self._connect() as conn:
            counts = {
                row["verdict"]: int(row["cnt"])
                for row in conn.execute(
                    "SELECT verdict, COUNT(*) AS cnt FROM problems GROUP BY verdict"
                ).fetchall()
            }
            stumpers = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM problems WHERE sympy_stumper = 1"
                ).fetchone()["cnt"]
            )
            stumpers_verified = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM problems WHERE sympy_stumper = 1 AND verdict = 'VERIFIED'"
                ).fetchone()["cnt"]
            )
            patterns = int(
                conn.execute("SELECT COUNT(*) AS cnt FROM solved_patterns").fetchone()["cnt"]
            )
            by_mode_rows = conn.execute(
                """
                SELECT sync_mode,
                       SUM(CASE WHEN label >= 0.5 THEN 1 ELSE 0 END) AS pos_cnt,
                       SUM(CASE WHEN label < 0.5 THEN 1 ELSE 0 END) AS neg_cnt,
                       SUM(CASE WHEN consumed_in_sleep = 0 THEN 1 ELSE 0 END) AS unlearned_cnt
                FROM training_traces
                GROUP BY sync_mode
                """
            ).fetchall()
            latest_ckpt = conn.execute(
                "SELECT created_at, promoted, arena_score, solved_count, total_eval, notes FROM checkpoints ORDER BY id DESC LIMIT 1"
            ).fetchone()
            swarm_total = int(
                conn.execute("SELECT COUNT(*) AS cnt FROM daily_challenges").fetchone()["cnt"]
            )
            brainstorm_verified = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM problems WHERE source LIKE 'brainstorm%' AND verdict = 'VERIFIED'"
                ).fetchone()["cnt"]
            )
            physics_verified = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM problems WHERE source LIKE 'physics%' AND verdict = 'VERIFIED'"
                ).fetchone()["cnt"]
            )
            disc_counts = {
                str(r["status"]): int(r["cnt"])
                for r in conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM discoveries GROUP BY status"
                ).fetchall()
            }
            thm_counts = {
                str(r["status"]): int(r["cnt"])
                for r in conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM theorem_runs GROUP BY status"
                ).fetchall()
            }
            try:
                pref_total = int(
                    conn.execute(
                        """
                        SELECT COALESCE(SUM(
                            CASE WHEN json_valid(contrastive_pairs_json) AND json_type(contrastive_pairs_json) = 'array'
                                 THEN json_array_length(contrastive_pairs_json)
                                 ELSE 0 END
                        ), 0) AS cnt
                        FROM theorem_runs
                        WHERE status IN ('PROVED', 'REFUTED')
                        """
                    ).fetchone()["cnt"]
                )
            except sqlite3.OperationalError:
                pref_total = 0
                for r in conn.execute(
                    "SELECT contrastive_pairs_json FROM theorem_runs WHERE status IN ('PROVED', 'REFUTED')"
                ).fetchall():
                    try:
                        pref_total += len(json.loads(r["contrastive_pairs_json"]))
                    except Exception:
                        pass
            lean4_total = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM theorem_runs WHERE lean4_verified = 1"
                ).fetchone()["cnt"]
            )
            rung3_proved = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM theorem_runs WHERE rung LIKE 'rung3%' AND status = 'PROVED'"
                ).fetchone()["cnt"]
            )
            rung3_refuted = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM theorem_runs WHERE rung LIKE 'rung3%' AND status = 'REFUTED'"
                ).fetchone()["cnt"]
            )
            grad_proved = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM theorem_runs WHERE (rung LIKE 'stage3%' OR rung LIKE 'stage4%') AND status = 'PROVED'"
                ).fetchone()["cnt"]
            )
            grad_refuted = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM theorem_runs WHERE (rung LIKE 'stage3%' OR rung LIKE 'stage4%') AND status = 'REFUTED'"
                ).fetchone()["cnt"]
            )
            mathlib_proved = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM theorem_runs WHERE status = 'PROVED' AND lean4_verified = 1 AND (rung LIKE 'stage4%' OR lean4_code LIKE '%import Mathlib%')"
                ).fetchone()["cnt"]
            )
            repaired_proved = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM theorem_runs WHERE status = 'PROVED' AND source LIKE 'repair:%'"
                ).fetchone()["cnt"]
            )
            frontier_proved = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM frontier_conjectures WHERE status = 'PROVED' AND source_kind = 'stage7_reduction'"
                ).fetchone()["cnt"]
            )
            frontier_refuted = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM frontier_conjectures WHERE status = 'REFUTED' AND source_kind = 'stage7_reduction'"
                ).fetchone()["cnt"]
            )
            frontier_lean4 = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM frontier_conjectures WHERE status = 'PROVED' AND lean4_verified = 1 AND source_kind = 'stage7_reduction'"
                ).fetchone()["cnt"]
            )
            frontier_domains = int(
                conn.execute(
                    "SELECT COUNT(DISTINCT domain) AS cnt FROM frontier_conjectures WHERE status = 'PROVED' AND lean4_verified = 1 AND source_kind = 'stage7_reduction'"
                ).fetchone()["cnt"]
            )
            open_frontier_proved = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM frontier_conjectures WHERE status = 'PROVED' AND lean4_verified = 1 AND source_kind = 'stage8_open'"
                ).fetchone()["cnt"]
            )
            now_ts = time.time()
            h1_cut = now_ts - 3600.0
            h24_cut = now_ts - 86400.0
            theorems_last_1h = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM theorem_runs WHERE status IN ('PROVED', 'REFUTED') AND created_at >= ?",
                    (h1_cut,),
                ).fetchone()["cnt"]
            )
            theorems_last_24h = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM theorem_runs WHERE status IN ('PROVED', 'REFUTED') AND created_at >= ?",
                    (h24_cut,),
                ).fetchone()["cnt"]
            )
            lean4_last_1h = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM theorem_runs WHERE lean4_verified = 1 AND created_at >= ?",
                    (h1_cut,),
                ).fetchone()["cnt"]
            )
            lean4_last_24h = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM theorem_runs WHERE lean4_verified = 1 AND created_at >= ?",
                    (h24_cut,),
                ).fetchone()["cnt"]
            )
            problems_last_24h = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM problems WHERE verdict IN ('VERIFIED', 'REJECTED') AND updated_at >= ?",
                    (h24_cut,),
                ).fetchone()["cnt"]
            )
            pvp_bots = [
                {
                    "bot_id": str(r["bot_id"]),
                    "display_name": str(r["display_name"]),
                    "elo": float(r["elo"]),
                    "wins": int(r["wins"]),
                    "submissions": int(r["submissions"]),
                    "critic_bounties": int(r["critic_bounties"]),
                    "is_external": bool(r["is_external"]),
                }
                for r in conn.execute(
                    "SELECT bot_id, display_name, elo, wins, submissions, critic_bounties, is_external "
                    "FROM bots WHERE bot_id IN ('ser5-math-whiz', 'rookie-1c', 'starter-challenger-v1') "
                    "OR is_external = 1 ORDER BY elo DESC, wins DESC LIMIT 6"
                ).fetchall()
            ]

        learning_breakdown = {
            str(r["sync_mode"]): {
                "positive": int(r["pos_cnt"] or 0),
                "negative": int(r["neg_cnt"] or 0),
                "unlearned": int(r["unlearned_cnt"] or 0),
            }
            for r in by_mode_rows
        }
        pos_traces = sum(v["positive"] for v in learning_breakdown.values())
        traces = pos_traces + sum(v["negative"] for v in learning_breakdown.values())
        unlearned_total = sum(v["unlearned"] for v in learning_breakdown.values())
        traps_caught = int((learning_breakdown.get("trap") or {}).get("negative", 0))
        last_lesson_at = float(latest_ckpt["created_at"]) if latest_ckpt is not None else None
        pending_work = (
            counts.get("UNSOLVED", 0) + counts.get("PARTIAL", 0) + counts.get("REJECTED", 0)
        )
        return {
            "problems_by_verdict": counts,
            "total_problems": sum(counts.values()),
            "completed_equations": counts.get("VERIFIED", 0),
            "pending_work_count": pending_work,
            "sympy_stumpers": stumpers,
            "stumpers_verified": stumpers_verified,
            "brainstorm_verified": brainstorm_verified,
            "physics_verified": physics_verified,
            "traps_caught": traps_caught,
            "ready_discoveries": disc_counts.get("READY", 0),
            "submitted_discoveries": disc_counts.get("SUBMITTED", 0),
            "solved_patterns": patterns,
            "training_traces": traces,
            "positive_traces": pos_traces,
            "unlearned_traces": unlearned_total,
            "learning_breakdown": learning_breakdown,
            "last_lesson_at": last_lesson_at,
            "last_lesson_promoted": bool(latest_ckpt["promoted"]) if latest_ckpt is not None else None,
            "swarm_challenges_count": swarm_total,
            "theorems_proved": thm_counts.get("PROVED", 0),
            "theorems_refuted": thm_counts.get("REFUTED", 0),
            "theorems_unproved": thm_counts.get("UNPROVED", 0),
            "theorem_sft_ready": thm_counts.get("PROVED", 0) + thm_counts.get("REFUTED", 0),
            "theorem_pref_pairs": pref_total,
            "lean4_verified": lean4_total,
            "rung3_proved": rung3_proved,
            "rung3_refuted": rung3_refuted,
            "grad_proved": grad_proved,
            "grad_refuted": grad_refuted,
            "mathlib_proved": mathlib_proved,
            "repaired_proved": repaired_proved,
            "frontier_proved": frontier_proved,
            "frontier_refuted": frontier_refuted,
            "frontier_lean4": frontier_lean4,
            "frontier_domains": frontier_domains,
            "open_frontier_proved": open_frontier_proved,
            "theorems_last_1h": theorems_last_1h,
            "theorems_last_24h": theorems_last_24h,
            "lean4_last_1h": lean4_last_1h,
            "lean4_last_24h": lean4_last_24h,
            "problems_last_24h": problems_last_24h,
            "pvp_overview": {
                "bots": pvp_bots,
                "stage_state": self.get_app_setting("pvp_stage_state", None),
                "rookie_stats": self.get_app_setting("pvp_rookie_stats", None),
            },
            "active_checkpoint": self.get_active_checkpoint(),
        }

    # --- League Persistence Methods ---

    def upsert_bot(self, *, bot_id: str, display_name: str, specialty: str) -> None:
        """Register or update a competing bot identity."""
        with self._connect() as conn:
            existing = conn.execute("SELECT bot_id FROM bots WHERE bot_id = ?", (bot_id,)).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO bots (bot_id, display_name, specialty, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (bot_id, display_name, specialty, time.time()),
                )
            else:
                conn.execute(
                    "UPDATE bots SET display_name = ?, specialty = ? WHERE bot_id = ?",
                    (display_name, specialty, bot_id),
                )

    def list_bots(self) -> list[dict[str, Any]]:
        """Return all registered bots sorted by Elo rating."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM bots ORDER BY elo DESC, wins DESC, bot_id ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def upsert_daily_challenge(
        self,
        *,
        day_key: str,
        canonical_sig: str,
        equations: tuple[str, ...],
        source: str,
        title: str,
    ) -> int:
        """Insert a daily challenge if absent and return its id."""
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM daily_challenges WHERE day_key = ? AND canonical_sig = ?",
                (day_key, canonical_sig),
            ).fetchone()
            if existing is not None:
                return int(existing["id"])
            cur = conn.execute(
                """
                INSERT INTO daily_challenges (day_key, canonical_sig, equations_json, source, title, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (day_key, canonical_sig, json.dumps(list(equations)), source, title, time.time()),
            )
            return int(cur.lastrowid)

    def get_daily_challenges(self, day_key: str) -> list[dict[str, Any]]:
        """Return challenges registered for a given day_key."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM daily_challenges WHERE day_key = ? ORDER BY id ASC",
                (day_key,),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "day_key": str(r["day_key"]),
                "canonical_sig": str(r["canonical_sig"]),
                "equations": tuple(json.loads(r["equations_json"])),
                "source": str(r["source"]),
                "title": str(r["title"]),
            }
            for r in rows
        ]

    def get_challenge_by_id(self, challenge_id: int) -> dict[str, Any] | None:
        """Return one daily challenge row by id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM daily_challenges WHERE id = ?",
                (challenge_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": int(row["id"]),
            "day_key": str(row["day_key"]),
            "canonical_sig": str(row["canonical_sig"]),
            "equations": tuple(json.loads(row["equations_json"])),
            "source": str(row["source"]),
            "title": str(row["title"]),
        }

    def add_league_submission(
        self,
        *,
        challenge_id: int,
        bot_id: str,
        day_key: str,
        verdict: str,
        replay_ok: bool,
        replay_note: str,
        solutions: list[dict[str, str]],
        trace_steps: list[dict[str, Any]],
        cycles_used: int,
        peak_complexity: int,
        exact_symbolic_count: int,
        score: float,
    ) -> int:
        """Insert or replace a bot's latest submission for a specific challenge."""
        now = time.time()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM league_submissions WHERE challenge_id = ? AND bot_id = ?",
                (challenge_id, bot_id),
            ).fetchone()
            if existing is not None:
                sub_id = int(existing["id"])
                conn.execute(
                    """
                    UPDATE league_submissions
                    SET verdict = ?, replay_ok = ?, replay_note = ?, solutions_json = ?,
                        trace_steps_json = ?, cycles_used = ?, peak_complexity = ?,
                        exact_symbolic_count = ?, score = ?, critic_downgraded = 0,
                        critic_note = '', is_winner = 0, created_at = ?
                    WHERE id = ?
                    """,
                    (
                        verdict,
                        int(replay_ok),
                        replay_note,
                        json.dumps(solutions),
                        json.dumps(trace_steps),
                        cycles_used,
                        peak_complexity,
                        exact_symbolic_count,
                        score,
                        now,
                        sub_id,
                    ),
                )
                return sub_id
            cur = conn.execute(
                """
                INSERT INTO league_submissions
                    (challenge_id, bot_id, day_key, verdict, replay_ok, replay_note,
                     solutions_json, trace_steps_json, cycles_used, peak_complexity,
                     exact_symbolic_count, score, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    challenge_id,
                    bot_id,
                    day_key,
                    verdict,
                    int(replay_ok),
                    replay_note,
                    json.dumps(solutions),
                    json.dumps(trace_steps),
                    cycles_used,
                    peak_complexity,
                    exact_symbolic_count,
                    score,
                    now,
                ),
            )
            conn.execute(
                "UPDATE bots SET submissions = submissions + 1 WHERE bot_id = ?",
                (bot_id,),
            )
            return int(cur.lastrowid)

    def get_submissions_for_challenge(self, challenge_id: int) -> list[dict[str, Any]]:
        """Return all submissions for one challenge ordered by score descending."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.*, b.display_name, b.specialty
                FROM league_submissions s
                LEFT JOIN bots b ON s.bot_id = b.bot_id
                WHERE s.challenge_id = ?
                ORDER BY s.score DESC, s.cycles_used ASC, s.id ASC
                """,
                (challenge_id,),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "challenge_id": int(r["challenge_id"]),
                "bot_id": str(r["bot_id"]),
                "display_name": str(r["display_name"] or r["bot_id"]),
                "specialty": str(r["specialty"] or ""),
                "day_key": str(r["day_key"]),
                "verdict": str(r["verdict"]),
                "replay_ok": bool(r["replay_ok"]),
                "replay_note": str(r["replay_note"]),
                "solutions": json.loads(r["solutions_json"]),
                "trace_steps": json.loads(r["trace_steps_json"]),
                "cycles_used": int(r["cycles_used"]),
                "peak_complexity": int(r["peak_complexity"]),
                "exact_symbolic_count": int(r["exact_symbolic_count"]),
                "score": float(r["score"]),
                "critic_downgraded": bool(r["critic_downgraded"]),
                "critic_note": str(r["critic_note"]),
                "is_winner": bool(r["is_winner"]),
            }
            for r in rows
        ]

    def save_debate_ruling(
        self,
        *,
        challenge_id: int,
        day_key: str,
        winner_submission_id: int | None,
        winner_bot_id: str | None,
        summary: str,
        arguments: list[str],
        updated_submissions: list[dict[str, Any]],
        elo_deltas: dict[str, float],
        critic_bounties: dict[str, int],
    ) -> None:
        """Persist debate ruling, submission verdicts/scores, and bot Elo updates."""
        now = time.time()
        with self._connect() as conn:
            for sub in updated_submissions:
                conn.execute(
                    """
                    UPDATE league_submissions
                    SET verdict = ?, score = ?, critic_downgraded = ?, critic_note = ?, is_winner = ?
                    WHERE id = ?
                    """,
                    (
                        sub["verdict"],
                        sub["score"],
                        int(sub["critic_downgraded"]),
                        sub["critic_note"],
                        int(sub["id"] == winner_submission_id),
                        sub["id"],
                    ),
                )
            for bid, delta in elo_deltas.items():
                is_win = 1 if bid == winner_bot_id else 0
                bounty = critic_bounties.get(bid, 0)
                conn.execute(
                    """
                    UPDATE bots
                    SET elo = MAX(400.0, elo + ?),
                        wins = wins + ?,
                        critic_bounties = critic_bounties + ?
                    WHERE bot_id = ?
                    """,
                    (delta, is_win, bounty, bid),
                )
            conn.execute(
                """
                INSERT INTO debate_logs
                    (challenge_id, day_key, winner_submission_id, winner_bot_id, summary, arguments_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(challenge_id) DO UPDATE SET
                    winner_submission_id = excluded.winner_submission_id,
                    winner_bot_id = excluded.winner_bot_id,
                    summary = excluded.summary,
                    arguments_json = excluded.arguments_json,
                    created_at = excluded.created_at
                """,
                (
                    challenge_id,
                    day_key,
                    winner_submission_id,
                    winner_bot_id,
                    summary,
                    json.dumps(arguments),
                    now,
                ),
            )

    def get_debate_for_challenge(self, challenge_id: int) -> dict[str, Any] | None:
        """Fetch stored debate ruling for a challenge."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM debate_logs WHERE challenge_id = ?",
                (challenge_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": int(row["id"]),
            "challenge_id": int(row["challenge_id"]),
            "day_key": str(row["day_key"]),
            "winner_submission_id": row["winner_submission_id"],
            "winner_bot_id": row["winner_bot_id"],
            "summary": str(row["summary"]),
            "arguments": json.loads(row["arguments_json"]),
            "created_at": float(row["created_at"]),
        }

    def list_recent_problems(self, limit: int = 30) -> list[dict[str, Any]]:
        """List recent hunted/solved problems for remote UI inspection."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, equations_json, source, sympy_stumper, verdict, attempts, solutions_json, updated_at
                FROM problems
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "equations": tuple(json.loads(r["equations_json"])),
                "source": str(r["source"]),
                "sympy_stumper": bool(r["sympy_stumper"]),
                "verdict": str(r["verdict"]),
                "attempts": int(r["attempts"]),
                "solutions": json.loads(r["solutions_json"]) if r["solutions_json"] else [],
                "updated_at": float(r["updated_at"]),
            }
            for r in rows
        ]

    def list_swarm_equations(self, *, search: str = "", limit: int = 50) -> list[dict[str, Any]]:
        """List swarm equations across bots/days with download status and debate winner."""
        query = search.strip().lower()
        with self._connect() as conn:
            local_sigs = {
                str(r["canonical_sig"]): str(r["verdict"])
                for r in conn.execute("SELECT canonical_sig, verdict FROM problems").fetchall()
            }
            rows = conn.execute(
                """
                SELECT c.*, d.winner_bot_id, d.summary AS debate_summary,
                       (SELECT COUNT(*) FROM league_submissions s WHERE s.challenge_id = c.id) AS sub_count,
                       (SELECT COUNT(*) FROM league_submissions s WHERE s.challenge_id = c.id AND s.verdict = 'VERIFIED') AS verified_count
                FROM daily_challenges c
                LEFT JOIN debate_logs d ON d.challenge_id = c.id
                ORDER BY c.id DESC
                LIMIT ?
                """,
                (limit * 2,),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for r in rows:
            eqs = tuple(json.loads(r["equations_json"]))
            title = str(r["title"])
            source = str(r["source"])
            winner = str(r["winner_bot_id"]) if r["winner_bot_id"] else None
            haystack = f"{title} {source} {' ; '.join(eqs)} {winner or ''}".lower()
            if query and query not in haystack:
                continue
            sig = str(r["canonical_sig"])
            results.append(
                {
                    "challenge_id": int(r["id"]),
                    "day_key": str(r["day_key"]),
                    "canonical_sig": sig,
                    "title": title,
                    "equations": list(eqs),
                    "source": source,
                    "winner_bot_id": winner,
                    "debate_summary": str(r["debate_summary"]) if r["debate_summary"] else "",
                    "submission_count": int(r["sub_count"] or 0),
                    "verified_count": int(r["verified_count"] or 0),
                    "downloaded": sig in local_sigs,
                    "local_verdict": local_sigs.get(sig),
                }
            )
            if len(results) >= limit:
                break
        return results

    # --- Trophy Shelf / Discoveries Methods ---

    def upsert_discovery(
        self,
        *,
        problem_id: int | None,
        canonical_sig: str,
        equations: tuple[str, ...],
        source: str,
        title: str,
        verdict: str,
        solutions: list[dict[str, str]],
        trace_steps: list[dict[str, Any]],
        cycles_used: int,
        peak_complexity: int,
        exact_symbolic_count: int,
        sympy_stumper: bool,
        novelty_score: float,
        novelty_breakdown: dict[str, Any],
    ) -> int:
        """Save or update a verified breakthrough on the Trophy Shelf."""
        now = time.time()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, status, novelty_score FROM discoveries WHERE canonical_sig = ?",
                (canonical_sig,),
            ).fetchone()
            if existing is not None:
                did = int(existing["id"])
                if novelty_score >= float(existing["novelty_score"]):
                    conn.execute(
                        """
                        UPDATE discoveries
                        SET problem_id = COALESCE(?, problem_id),
                            solutions_json = ?,
                            trace_steps_json = ?,
                            cycles_used = ?,
                            peak_complexity = ?,
                            exact_symbolic_count = ?,
                            sympy_stumper = ?,
                            novelty_score = ?,
                            novelty_breakdown_json = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            problem_id,
                            json.dumps(solutions),
                            json.dumps(trace_steps),
                            cycles_used,
                            peak_complexity,
                            exact_symbolic_count,
                            int(sympy_stumper),
                            novelty_score,
                            json.dumps(novelty_breakdown),
                            now,
                            did,
                        ),
                    )
                return did
            cur = conn.execute(
                """
                INSERT INTO discoveries
                    (problem_id, canonical_sig, equations_json, source, title, verdict,
                     solutions_json, trace_steps_json, cycles_used, peak_complexity,
                     exact_symbolic_count, sympy_stumper, novelty_score, novelty_breakdown_json,
                     status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'READY', ?, ?)
                """,
                (
                    problem_id,
                    canonical_sig,
                    json.dumps(list(equations)),
                    source,
                    title,
                    verdict,
                    json.dumps(solutions),
                    json.dumps(trace_steps),
                    cycles_used,
                    peak_complexity,
                    exact_symbolic_count,
                    int(sympy_stumper),
                    novelty_score,
                    json.dumps(novelty_breakdown),
                    now,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def _row_to_discovery(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(r["id"]),
            "problem_id": r["problem_id"],
            "canonical_sig": str(r["canonical_sig"]),
            "equations": json.loads(r["equations_json"]),
            "source": str(r["source"]),
            "title": str(r["title"]),
            "verdict": str(r["verdict"]),
            "solutions": json.loads(r["solutions_json"]),
            "trace_steps": json.loads(r["trace_steps_json"]),
            "cycles_used": int(r["cycles_used"]),
            "peak_complexity": int(r["peak_complexity"]),
            "exact_symbolic_count": int(r["exact_symbolic_count"]),
            "sympy_stumper": bool(r["sympy_stumper"]),
            "novelty_score": float(r["novelty_score"]),
            "novelty_breakdown": json.loads(r["novelty_breakdown_json"]),
            "status": str(r["status"]),
            "submitted_challenge_id": r["submitted_challenge_id"],
            "created_at": float(r["created_at"]),
            "updated_at": float(r["updated_at"]),
        }

    def list_discoveries(
        self,
        *,
        status: str | None = None,
        limit: int = 50,
        sort: str = "novelty",
    ) -> list[dict[str, Any]]:
        """List discovered breakthroughs sorted by highest Novelty Score or newest first."""
        order_clause = "id DESC" if sort == "recent" else "novelty_score DESC, id DESC"
        with self._connect() as conn:
            if status and status != "ALL":
                rows = conn.execute(
                    f"SELECT * FROM discoveries WHERE status = ? ORDER BY {order_clause} LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT * FROM discoveries WHERE status != 'DISMISSED' ORDER BY {order_clause} LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_discovery(r) for r in rows]

    def get_discovery(self, discovery_id: int) -> dict[str, Any] | None:
        """Fetch one discovery record by id."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM discoveries WHERE id = ?", (discovery_id,)).fetchone()
        return self._row_to_discovery(row) if row is not None else None

    def update_discovery_status(
        self,
        discovery_id: int,
        *,
        status: str,
        submitted_challenge_id: int | None = None,
    ) -> None:
        """Update discovery status (READY, SUBMITTED, DISMISSED) and linked challenge id."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE discoveries
                SET status = ?,
                    submitted_challenge_id = COALESCE(?, submitted_challenge_id),
                    updated_at = ?
                WHERE id = ?
                """,
                (status, submitted_challenge_id, time.time(), discovery_id),
            )

    def get_problem_meta(self, problem_id: int) -> dict[str, Any] | None:
        """Return source & stumper flag for a problem row."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, source, sympy_stumper FROM problems WHERE id = ?",
                (problem_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    # --- Rung 2 Theorem / Inequality Fine-Tuning Store ---

    def upsert_theorem_run(
        self,
        *,
        canonical_sig: str,
        title: str,
        topic: str,
        statement: str,
        domain_spec: str,
        lhs_str: str,
        rhs_str: str,
        status: str,
        proof_certificate: str | None,
        lemmas: list[str],
        counterexamples: list[dict[str, Any]],
        barrier_tags: list[str],
        trace_steps: list[dict[str, Any]],
        sft_messages: list[dict[str, str]],
        contrastive_pairs: list[dict[str, Any]],
        source: str,
        cycles_used: int,
        rung: str = "rung2",
        lean4_verified: bool = False,
        lean4_code: str | None = None,
    ) -> int:
        """Persist a proved, refuted, or unsolved conjecture plus structured fine-tuning data."""
        now = time.time()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, status FROM theorem_runs WHERE canonical_sig = ?",
                (canonical_sig,),
            ).fetchone()
            params = (
                title,
                topic,
                statement,
                domain_spec,
                lhs_str,
                rhs_str,
                status,
                proof_certificate,
                json.dumps(lemmas),
                json.dumps(counterexamples),
                json.dumps(barrier_tags),
                json.dumps(trace_steps),
                json.dumps(sft_messages),
                json.dumps(contrastive_pairs),
                source,
                int(cycles_used),
                str(rung),
                int(bool(lean4_verified)),
                lean4_code,
            )
            if existing is not None:
                # Never overwrite a PROVED/REFUTED theorem with a weaker UNPROVED attempt
                if str(existing["status"]) in ("PROVED", "REFUTED") and status == "UNPROVED":
                    return int(existing["id"])
                conn.execute(
                    """
                    UPDATE theorem_runs
                    SET title = ?, topic = ?, statement = ?, domain_spec = ?,
                        lhs_str = ?, rhs_str = ?, status = ?, proof_certificate = ?,
                        lemmas_json = ?, counterexamples_json = ?, barrier_tags_json = ?,
                        trace_steps_json = ?, sft_messages_json = ?, contrastive_pairs_json = ?,
                        source = ?, cycles_used = ?, rung = ?, lean4_verified = ?,
                        lean4_code = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (*params, now, int(existing["id"])),
                )
                return int(existing["id"])
            cur = conn.execute(
                """
                INSERT INTO theorem_runs
                    (canonical_sig, title, topic, statement, domain_spec, lhs_str, rhs_str,
                     status, proof_certificate, lemmas_json, counterexamples_json, barrier_tags_json,
                     trace_steps_json, sft_messages_json, contrastive_pairs_json, source,
                     cycles_used, rung, lean4_verified, lean4_code, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (canonical_sig, *params, now, now),
            )
            return int(cur.lastrowid)

    @staticmethod
    def _row_to_theorem(r: sqlite3.Row) -> dict[str, Any]:
        keys = set(r.keys())
        return {
            "id": int(r["id"]),
            "canonical_sig": str(r["canonical_sig"]),
            "title": str(r["title"]),
            "topic": str(r["topic"]),
            "statement": str(r["statement"]),
            "domain_spec": str(r["domain_spec"]),
            "lhs": str(r["lhs_str"]),
            "rhs": str(r["rhs_str"]),
            "status": str(r["status"]),
            "proof_certificate": r["proof_certificate"],
            "lemmas": json.loads(r["lemmas_json"]),
            "counterexamples": json.loads(r["counterexamples_json"]),
            "barrier_tags": json.loads(r["barrier_tags_json"]),
            "trace_steps": json.loads(r["trace_steps_json"]),
            "sft_messages": json.loads(r["sft_messages_json"]),
            "contrastive_pairs": json.loads(r["contrastive_pairs_json"]),
            "source": str(r["source"]),
            "cycles_used": int(r["cycles_used"]),
            "rung": str(r["rung"]) if "rung" in keys and r["rung"] else "rung2",
            "lean4_verified": bool(r["lean4_verified"]) if "lean4_verified" in keys else False,
            "lean4_code": r["lean4_code"] if "lean4_code" in keys else None,
            "created_at": float(r["created_at"]),
            "updated_at": float(r["updated_at"]),
        }

    def list_theorem_runs(
        self,
        *,
        status: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Return persisted theorem/inequality investigations ordered newest-first."""
        with self._connect() as conn:
            if status and status != "ALL":
                rows = conn.execute(
                    "SELECT * FROM theorem_runs WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM theorem_runs ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_theorem(r) for r in rows]

    def list_theorem_run_summaries(self, *, limit: int = 600) -> list[dict[str, Any]]:
        """Return lightweight theorem metadata rows without large JSON/Lean payloads."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, rung, topic, title, source, status, lean4_verified,
                       CASE WHEN instr(lower(coalesce(lean4_code, '')), 'defilab') > 0 THEN 1 ELSE 0 END AS is_defilab
                FROM theorem_runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "rung": str(r["rung"] or "rung2"),
                "topic": str(r["topic"] or ""),
                "title": str(r["title"] or ""),
                "source": str(r["source"] or ""),
                "status": str(r["status"] or ""),
                "lean4_verified": bool(r["lean4_verified"]),
                "is_defilab": bool(r["is_defilab"]),
            }
            for r in rows
        ]

    def export_theorem_jsonl(self, out_dir: str | Path = "data/finetune") -> dict[str, Any]:
        """Export Gate-verified PROVED/REFUTED theorem runs to SFT & DPO preference JSONL files."""
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        runs = self.list_theorem_runs(status="ALL", limit=50000)
        verified_runs = [r for r in runs if r["status"] in ("PROVED", "REFUTED")]

        sft_path = target_dir / "theorem_sft.jsonl"
        pref_path = target_dir / "theorem_preferences.jsonl"
        sft_count = 0
        pref_count = 0
        proved_count = 0
        refuted_count = 0

        with sft_path.open("w", encoding="utf-8") as fsft, pref_path.open("w", encoding="utf-8") as fpref:
            for r in verified_runs:
                if r["status"] == "PROVED":
                    proved_count += 1
                else:
                    refuted_count += 1
                sft_obj = {
                    "id": r["id"],
                    "rung": r.get("rung", "rung2"),
                    "source": r["source"],
                    "topic": r["topic"],
                    "statement": r["statement"],
                    "domain": r["domain_spec"],
                    "status": r["status"],
                    "lean4_verified": bool(r.get("lean4_verified", False)),
                    "lean4_code": r.get("lean4_code"),
                    "lemmas": r["lemmas"],
                    "certificate": r["proof_certificate"],
                    "counterexamples": r["counterexamples"],
                    "barrier_tags": r["barrier_tags"],
                    "messages": r["sft_messages"],
                }
                fsft.write(json.dumps(sft_obj, ensure_ascii=False) + "\n")
                sft_count += 1

                for pair in r["contrastive_pairs"]:
                    fpref.write(json.dumps(pair, ensure_ascii=False) + "\n")
                    pref_count += 1

        return {
            "out_dir": str(target_dir),
            "sft_path": str(sft_path),
            "pref_path": str(pref_path),
            "sft_count": sft_count,
            "pref_count": pref_count,
            "proved_count": proved_count,
            "refuted_count": refuted_count,
        }

    MAX_CURRICULUM_TIER: int = 5

    def get_curriculum_tiers(self) -> dict[str, dict[str, Any]]:
        """Return unlocked difficulty tiers and pass-rate streaks per rung ('r1', 'r2', 'r3')."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT rung, tier, streak, last_pass_rate, last_pure_nn_rate, unlocked_at, updated_at
                FROM curriculum_state
                ORDER BY rung ASC
                """
            ).fetchall()
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            out[str(r["rung"])] = {
                "rung": str(r["rung"]),
                "tier": int(r["tier"]),
                "streak": int(r["streak"]),
                "last_pass_rate": float(r["last_pass_rate"]),
                "last_pure_nn_rate": float(r["last_pure_nn_rate"]),
                "unlocked_at": float(r["unlocked_at"]),
                "updated_at": float(r["updated_at"]),
            }
        for key in ("r1", "r2", "r3"):
            if key not in out:
                out[key] = {
                    "rung": key,
                    "tier": 1,
                    "streak": 0,
                    "last_pass_rate": 0.0,
                    "last_pure_nn_rate": 0.0,
                    "unlocked_at": 0.0,
                    "updated_at": 0.0,
                }
        return out

    def update_curriculum_tier(
        self,
        rung: str,
        *,
        tier: int,
        streak: int,
        pass_rate: float,
        pure_nn_rate: float = 0.0,
    ) -> dict[str, Any]:
        """Persist updated curriculum difficulty tier & pass streak for one rung."""
        clamped_tier = max(1, min(self.MAX_CURRICULUM_TIER, int(tier)))
        now = time.time()
        with self._connect() as conn:
            prev = conn.execute(
                "SELECT tier, unlocked_at FROM curriculum_state WHERE rung = ?",
                (rung,),
            ).fetchone()
            prev_tier = int(prev["tier"]) if prev is not None else 1
            unlocked_at = now if (prev is None or clamped_tier != prev_tier) else float(prev["unlocked_at"])
            conn.execute(
                """
                INSERT INTO curriculum_state (
                    rung, tier, streak, last_pass_rate, last_pure_nn_rate, unlocked_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rung) DO UPDATE SET
                    tier = excluded.tier,
                    streak = excluded.streak,
                    last_pass_rate = excluded.last_pass_rate,
                    last_pure_nn_rate = excluded.last_pure_nn_rate,
                    unlocked_at = ?,
                    updated_at = excluded.updated_at
                """,
                (
                    rung,
                    clamped_tier,
                    max(0, int(streak)),
                    float(pass_rate),
                    float(pure_nn_rate),
                    unlocked_at,
                    now,
                    unlocked_at,
                ),
            )
        return self.get_curriculum_tiers()[rung]

    def record_failure_refinement(
        self,
        problem_id: int | None,
        *,
        rung: str = "r1",
        tier: int = 1,
        canonical_sig: str,
        equations: Sequence[str],
        failure_kind: str,
    ) -> int:
        """Log a missed frontier challenge for failure-to-bridge refinement drilling."""
        now = time.time()
        eq_json = json.dumps(list(equations))
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, status, attempts FROM failure_refinements WHERE canonical_sig = ?",
                (canonical_sig,),
            ).fetchone()
            if existing is not None:
                ref_id = int(existing["id"])
                if str(existing["status"]) not in ("DRILLING", "RESOLVED") and int(existing["attempts"]) < 3:
                    conn.execute(
                        """
                        UPDATE failure_refinements
                        SET problem_id = COALESCE(?, problem_id),
                            rung = ?,
                            tier = ?,
                            failure_kind = ?,
                            status = 'QUEUED',
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (problem_id, rung, max(1, int(tier)), failure_kind, now, ref_id),
                    )
                return ref_id
            cur = conn.execute(
                """
                INSERT INTO failure_refinements (
                    problem_id, rung, tier, canonical_sig, equations_json,
                    failure_kind, bridge_problem_ids_json, status, attempts, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, '[]', 'QUEUED', 0, ?, ?)
                """,
                (problem_id, rung, max(1, int(tier)), canonical_sig, eq_json, failure_kind, now, now),
            )
            return int(cur.lastrowid)

    def list_pending_refinements(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return queued or drilling failure records ready for bridge synthesis / re-test."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM failure_refinements
                WHERE status IN ('QUEUED', 'DRILLING') AND attempts < 3
                ORDER BY CASE WHEN status = 'QUEUED' THEN 0 ELSE 1 END, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "problem_id": int(r["problem_id"]) if r["problem_id"] is not None else None,
                "rung": str(r["rung"]),
                "tier": int(r["tier"]),
                "canonical_sig": str(r["canonical_sig"]),
                "equations": tuple(json.loads(r["equations_json"])),
                "failure_kind": str(r["failure_kind"]),
                "bridge_problem_ids": json.loads(r["bridge_problem_ids_json"]),
                "status": str(r["status"]),
                "attempts": int(r["attempts"]),
                "updated_at": float(r["updated_at"]),
            }
            for r in rows
        ]

    def update_refinement_status(
        self,
        refinement_id: int,
        *,
        status: str,
        bridge_problem_ids: Sequence[int] | None = None,
        bump_attempts: bool = False,
    ) -> None:
        """Advance failure refinement lifecycle ('QUEUED' -> 'DRILLING' -> 'RESOLVED'|'DEFERRED')."""
        now = time.time()
        with self._connect() as conn:
            if bridge_problem_ids is not None:
                conn.execute(
                    """
                    UPDATE failure_refinements
                    SET status = ?,
                        bridge_problem_ids_json = ?,
                        attempts = attempts + ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (status, json.dumps([int(x) for x in bridge_problem_ids]), 1 if bump_attempts else 0, now, refinement_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE failure_refinements
                    SET status = ?,
                        attempts = attempts + ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (status, 1 if bump_attempts else 0, now, refinement_id),
                )

    def mark_refinement_resolved_by_problem(self, problem_id: int) -> None:
        """Mark failure refinements resolved once the blocked problem becomes VERIFIED."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE failure_refinements
                SET status = 'RESOLVED', updated_at = ?
                WHERE problem_id = ? AND status != 'RESOLVED'
                """,
                (time.time(), problem_id),
            )

    def mark_refinement_resolved_by_sig(self, canonical_sig: str) -> None:
        """Mark failure refinements resolved by canonical signature (for Rung 2/3 proofs)."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE failure_refinements
                SET status = 'RESOLVED', updated_at = ?
                WHERE canonical_sig = ? AND status != 'RESOLVED'
                """,
                (time.time(), canonical_sig),
            )

    def get_refinement_stats(self) -> dict[str, int]:
        """Count failure refinements by lifecycle status."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM failure_refinements GROUP BY status"
            ).fetchall()
        by_st = {str(r["status"]): int(r["cnt"]) for r in rows}
        return {
            "queued": by_st.get("QUEUED", 0),
            "drilling": by_st.get("DRILLING", 0),
            "resolved": by_st.get("RESOLVED", 0),
            "deferred": by_st.get("DEFERRED", 0),
            "total": sum(by_st.values()),
        }

    def get_problem_record(self, problem_id: int) -> dict[str, Any] | None:
        """Fetch a single problem row including verified solution list and trace steps."""
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM problems WHERE id = ?", (problem_id,)).fetchone()
        if r is None:
            return None
        return {
            "id": int(r["id"]),
            "canonical_sig": str(r["canonical_sig"]),
            "equations": tuple(json.loads(r["equations_json"])),
            "source": str(r["source"]),
            "sympy_stumper": bool(r["sympy_stumper"]),
            "verdict": str(r["verdict"]),
            "attempts": int(r["attempts"]),
            "solutions": json.loads(r["solutions_json"]) if r["solutions_json"] else [],
            "trace": json.loads(r["trace_json"]) if r["trace_json"] else [],
            "updated_at": float(r["updated_at"]),
        }

    def get_theorem_run(self, theorem_id: int) -> dict[str, Any] | None:
        """Fetch a single Rung 2/3 theorem row by primary key."""
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM theorem_runs WHERE id = ?", (theorem_id,)).fetchone()
        if r is None:
            return None
        return self._row_to_theorem(r)

    # --- Stage 7 / Stage 8 Frontier Conjectures ---

    def upsert_frontier_conjecture(
        self,
        *,
        signature: str,
        title: str,
        domain: str,
        statement: str,
        status: str,
        source_kind: str = "stage7_reduction",
        rung: str = "stage7_frontier",
        lemma_dag: Sequence[dict[str, Any]] | None = None,
        lean4_code: str = "",
        lean4_verified: bool = False,
        counterexamples: Sequence[Any] | None = None,
        proof_certificate: str = "",
        error_summary: str = "",
    ) -> int:
        """Persist or upgrade a Stage 7/8 frontier conjecture & its multi-lemma proof DAG."""
        now = time.time()
        dag_json = json.dumps(list(lemma_dag or []))
        cx_json = json.dumps(list(counterexamples or []))
        verified_int = 1 if lean4_verified else 0
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, status, lean4_verified FROM frontier_conjectures WHERE signature = ?",
                (signature,),
            ).fetchone()
            if existing is not None:
                prev_status = str(existing["status"])
                prev_lean = bool(existing["lean4_verified"])
                # Never downgrade a formal PROVED/REFUTED record
                if prev_status in ("PROVED", "REFUTED") and status == "UNPROVED":
                    return int(existing["id"])
                if prev_status == "PROVED" and prev_lean and not lean4_verified:
                    return int(existing["id"])
                conn.execute(
                    """
                    UPDATE frontier_conjectures
                    SET title = ?, domain = ?, source_kind = ?, rung = ?, statement = ?,
                        status = ?, lemma_dag_json = ?, lean4_code = ?, lean4_verified = ?,
                        counterexample_json = ?, proof_certificate = ?, error_summary = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        title,
                        domain,
                        source_kind,
                        rung,
                        statement,
                        status,
                        dag_json,
                        lean4_code,
                        verified_int,
                        cx_json,
                        proof_certificate,
                        error_summary,
                        now,
                        int(existing["id"]),
                    ),
                )
                return int(existing["id"])
            cur = conn.execute(
                """
                INSERT INTO frontier_conjectures
                    (signature, title, domain, source_kind, rung, statement, status,
                     lemma_dag_json, lean4_code, lean4_verified, counterexample_json,
                     proof_certificate, error_summary, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signature,
                    title,
                    domain,
                    source_kind,
                    rung,
                    statement,
                    status,
                    dag_json,
                    lean4_code,
                    verified_int,
                    cx_json,
                    proof_certificate,
                    error_summary,
                    now,
                ),
            )
            return int(cur.lastrowid)

    @staticmethod
    def _row_to_frontier(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(r["id"]),
            "signature": str(r["signature"]),
            "title": str(r["title"]),
            "domain": str(r["domain"]),
            "source_kind": str(r["source_kind"]),
            "rung": str(r["rung"]),
            "statement": str(r["statement"]),
            "status": str(r["status"]),
            "lemma_dag": json.loads(r["lemma_dag_json"]) if r["lemma_dag_json"] else [],
            "lean4_code": str(r["lean4_code"] or ""),
            "lean4_verified": bool(r["lean4_verified"]),
            "counterexamples": json.loads(r["counterexample_json"]) if r["counterexample_json"] else [],
            "proof_certificate": str(r["proof_certificate"] or ""),
            "error_summary": str(r["error_summary"] or ""),
            "updated_at": float(r["updated_at"]),
        }

    def list_frontier_conjectures(
        self,
        *,
        source_kind: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List persisted Stage 7/8 frontier conjectures ordered newest-first."""
        clauses: list[str] = []
        params: list[Any] = []
        if source_kind:
            clauses.append("source_kind = ?")
            params.append(source_kind)
        if status and status != "ALL":
            clauses.append("status = ?")
            params.append(status)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM frontier_conjectures {where} ORDER BY updated_at DESC, id DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [self._row_to_frontier(r) for r in rows]

    # --- Stage 8 Curriculum & External Open-Problem Queue ---

    def enqueue_stage8_target(
        self,
        *,
        signature: str,
        title: str,
        track: str,
        domain: str,
        difficulty: int = 1,
        statement: str,
        lean_target: str,
        is_external_open: bool = False,
        source: str = "curriculum:stage8",
    ) -> int:
        """Insert a progressive Stage 8 curriculum or external open Lean target if unseen."""
        now = time.time()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM stage8_queue WHERE signature = ?",
                (signature,),
            ).fetchone()
            if existing is not None:
                return int(existing["id"])
            cur = conn.execute(
                """
                INSERT INTO stage8_queue
                    (signature, title, track, domain, difficulty, statement, lean_target,
                     is_external_open, status, attempts, source, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'QUEUED', 0, ?, ?)
                """,
                (
                    signature,
                    title,
                    track,
                    domain,
                    max(1, min(5, int(difficulty))),
                    statement,
                    lean_target,
                    1 if is_external_open else 0,
                    source,
                    now,
                ),
            )
            return int(cur.lastrowid)

    @staticmethod
    def _row_to_stage8_queue(r: sqlite3.Row) -> dict[str, Any]:
        keys = set(r.keys())
        return {
            "id": int(r["id"]),
            "signature": str(r["signature"]),
            "title": str(r["title"]),
            "track": str(r["track"]),
            "domain": str(r["domain"]),
            "difficulty": int(r["difficulty"]),
            "statement": str(r["statement"]) if "statement" in keys else "",
            "lean_target": str(r["lean_target"]) if "lean_target" in keys else "",
            "is_external_open": bool(r["is_external_open"]),
            "status": str(r["status"]),
            "attempts": int(r["attempts"]),
            "proof_code": str(r["proof_code"] or "") if "proof_code" in keys else "",
            "winning_tactic": str(r["winning_tactic"] or "") if "winning_tactic" in keys else "",
            "error_summary": str(r["error_summary"] or "") if "error_summary" in keys else "",
            "source": str(r["source"] or ""),
            "updated_at": float(r["updated_at"]),
        }

    def fetch_stage8_queue(
        self,
        *,
        status: str | None = "QUEUED",
        limit: int = 20,
        only_external: bool = False,
        include_code: bool = True,
    ) -> list[dict[str, Any]]:
        """Fetch Stage 8 backlog items ordered by difficulty ascending (easy -> hard) then newest."""
        cols = (
            "*"
            if include_code
            else "id, signature, title, track, domain, difficulty, is_external_open, status, attempts, winning_tactic, source, updated_at"
        )
        ext_and = " AND is_external_open = 1" if only_external else ""
        ext_where = " WHERE is_external_open = 1" if only_external else ""
        with self._connect() as conn:
            if status and status != "ALL":
                rows = conn.execute(
                    f"SELECT {cols} FROM stage8_queue WHERE status = ?{ext_and} ORDER BY is_external_open DESC, difficulty ASC, id ASC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT {cols} FROM stage8_queue{ext_where} ORDER BY updated_at DESC, id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_stage8_queue(r) for r in rows]

    def fetch_stage8_queue_by_ids(self, target_ids: Sequence[int]) -> dict[int, dict[str, Any]]:
        """Fetch full Stage 8 queue records for a small set of IDs."""
        ids = [int(x) for x in target_ids if int(x) > 0]
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM stage8_queue WHERE id IN ({placeholders})",
                ids,
            ).fetchall()
        return {int(r["id"]): self._row_to_stage8_queue(r) for r in rows}

    def get_stage8_target(self, target_id: int) -> dict[str, Any] | None:
        """Fetch a single stage8_queue item by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM stage8_queue WHERE id = ?",
                (int(target_id),),
            ).fetchone()
        return self._row_to_stage8_queue(row) if row is not None else None

    def list_proved_child_bridges(self, parent_id: int, *, limit: int = 8) -> list[dict[str, Any]]:
        """Return PROVED stepping-stone bridge lemmas spawned for `parent_id`."""
        tag = f"stage8_bridge:{int(parent_id)}"
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM stage8_queue WHERE source = ? AND status = 'PROVED' ORDER BY id ASC LIMIT ?",
                (tag, limit),
            ).fetchall()
        return [self._row_to_stage8_queue(r) for r in rows]

    def update_stage8_target(
        self,
        target_id: int,
        *,
        status: str,
        proof_code: str = "",
        winning_tactic: str = "",
        error_summary: str = "",
        bump_attempts: bool = True,
    ) -> None:
        """Update execution outcome and attempt count for one Stage 8 queue item."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE stage8_queue
                SET status = ?,
                    attempts = attempts + ?,
                    proof_code = CASE WHEN ? != '' THEN ? ELSE proof_code END,
                    winning_tactic = CASE WHEN ? != '' THEN ? ELSE winning_tactic END,
                    error_summary = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    1 if bump_attempts else 0,
                    proof_code,
                    proof_code,
                    winning_tactic,
                    winning_tactic,
                    error_summary,
                    time.time(),
                    target_id,
                ),
            )

    def requeue_deferred_stage8_targets(self, *, only_external: bool = True) -> int:
        """Reset DEFERRED Stage 8 targets back to QUEUED with zero attempts so upgraded tactics can retry them."""
        with self._connect() as conn:
            if only_external:
                cur = conn.execute(
                    """
                    UPDATE stage8_queue
                    SET status = 'QUEUED', attempts = 0, error_summary = '', updated_at = ?
                    WHERE status = 'DEFERRED' AND is_external_open = 1
                    """,
                    (time.time(),),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE stage8_queue
                    SET status = 'QUEUED', attempts = 0, error_summary = '', updated_at = ?
                    WHERE status = 'DEFERRED'
                    """,
                    (time.time(),),
                )
            return int(cur.rowcount or 0)

    def get_stage8_queue_stats(self) -> dict[str, Any]:
        """Return counts across statuses and tracks for the Stage 8 curriculum queue."""
        with self._connect() as conn:
            st_rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM stage8_queue GROUP BY status"
            ).fetchall()
            tr_rows = conn.execute(
                "SELECT track, status, COUNT(*) AS cnt FROM stage8_queue GROUP BY track, status"
            ).fetchall()
            open_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM stage8_queue WHERE status = 'QUEUED' AND is_external_open = 1"
            ).fetchone()
            bench_row = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN status = 'PROVED' AND (source LIKE 'comp9:%' OR source LIKE 'pack:%' OR source LIKE 'blind:%') THEN 1 ELSE 0 END) AS real_proved,
                    SUM(CASE WHEN status = 'QUEUED' AND (source LIKE 'comp9:%' OR source LIKE 'pack:%' OR source LIKE 'blind:%') THEN 1 ELSE 0 END) AS real_queued,
                    SUM(CASE WHEN status = 'PROVED' AND source = 'comp9:minif2f' THEN 1 ELSE 0 END) AS minif2f_proved,
                    SUM(CASE WHEN status = 'PROVED' AND source LIKE 'pack:%' THEN 1 ELSE 0 END) AS pack_proved,
                    SUM(CASE WHEN status = 'PROVED' AND source = 'comp9:putnambench' THEN 1 ELSE 0 END) AS putnam_proved,
                    SUM(CASE WHEN status = 'PROVED' AND source = 'comp9:compfiles' THEN 1 ELSE 0 END) AS compfiles_proved
                FROM stage8_queue
                """
            ).fetchone()
        by_status = {str(r["status"]): int(r["cnt"]) for r in st_rows}
        by_track: dict[str, dict[str, int]] = {}
        for r in tr_rows:
            t = str(r["track"])
            by_track.setdefault(t, {"QUEUED": 0, "PROVED": 0, "DEFERRED": 0})
            by_track[t][str(r["status"])] = int(r["cnt"])
        return {
            "queued": by_status.get("QUEUED", 0),
            "proved": by_status.get("PROVED", 0),
            "deferred": by_status.get("DEFERRED", 0),
            "external_open_queued": int(open_row["cnt"] if open_row is not None else 0),
            "real_benchmark_proved": int((bench_row["real_proved"] or 0) if bench_row is not None else 0),
            "real_benchmark_queued": int((bench_row["real_queued"] or 0) if bench_row is not None else 0),
            "minif2f_proved": int((bench_row["minif2f_proved"] or 0) if bench_row is not None else 0),
            "curated_pack_proved": int((bench_row["pack_proved"] or 0) if bench_row is not None else 0),
            "putnam_proved": int((bench_row["putnam_proved"] or 0) if bench_row is not None else 0),
            "compfiles_proved": int((bench_row["compfiles_proved"] or 0) if bench_row is not None else 0),
            "total": sum(by_status.values()),
            "by_track": by_track,
        }

    def get_stage8_telemetry(self) -> dict[str, Any]:
        """Return timing, velocity, external-gate, and LLM-generator metrics for Level 8 UI telemetry."""
        now = time.time()
        with self._connect() as conn:
            front_row = conn.execute(
                """
                SELECT MIN(updated_at) AS first_at, MAX(updated_at) AS last_at
                FROM frontier_conjectures
                WHERE status = 'PROVED' AND source_kind = 'stage7_reduction'
                """
            ).fetchone()
            s8_agg = conn.execute(
                """
                SELECT MIN(updated_at) AS first_at,
                       MAX(updated_at) AS last_at,
                       SUM(CASE WHEN status = 'PROVED' THEN 1 ELSE 0 END) AS proved_cnt,
                       SUM(CASE WHEN status = 'PROVED' AND updated_at >= ? THEN 1 ELSE 0 END) AS proved_1h,
                       SUM(CASE WHEN status = 'PROVED' AND updated_at >= ? THEN 1 ELSE 0 END) AS proved_24h,
                       AVG(CASE WHEN status = 'PROVED' AND attempts > 0 THEN attempts ELSE NULL END) AS avg_attempts,
                       SUM(CASE WHEN is_external_open = 1 AND status = 'PROVED' THEN 1 ELSE 0 END) AS ext_proved,
                       SUM(CASE WHEN is_external_open = 1 AND status = 'QUEUED' THEN 1 ELSE 0 END) AS ext_queued,
                       SUM(CASE WHEN is_external_open = 1 AND status = 'DEFERRED' THEN 1 ELSE 0 END) AS ext_deferred,
                       SUM(CASE WHEN is_external_open = 1 THEN attempts ELSE 0 END) AS ext_attempts,
                       SUM(CASE WHEN source LIKE 'llm_proposer:%' THEN 1 ELSE 0 END) AS llm_total,
                       SUM(CASE WHEN source LIKE 'llm_proposer:%' AND status = 'PROVED' THEN 1 ELSE 0 END) AS llm_proved
                FROM stage8_queue
                """,
                (now - 3600.0, now - 86400.0),
            ).fetchone()
        return {
            "first_frontier_at": float(front_row["first_at"]) if front_row and front_row["first_at"] is not None else None,
            "last_frontier_at": float(front_row["last_at"]) if front_row and front_row["last_at"] is not None else None,
            "first_stage8_at": float(s8_agg["first_at"]) if s8_agg and s8_agg["first_at"] is not None else None,
            "last_stage8_at": float(s8_agg["last_at"]) if s8_agg and s8_agg["last_at"] is not None else None,
            "proved_1h": int((s8_agg["proved_1h"] if s8_agg else 0) or 0),
            "proved_24h": int((s8_agg["proved_24h"] if s8_agg else 0) or 0),
            "avg_attempts_proved": round(float((s8_agg["avg_attempts"] if s8_agg else 0.0) or 1.0), 2),
            "external_proved": int((s8_agg["ext_proved"] if s8_agg else 0) or 0),
            "external_queued": int((s8_agg["ext_queued"] if s8_agg else 0) or 0),
            "external_deferred": int((s8_agg["ext_deferred"] if s8_agg else 0) or 0),
            "external_attempts": int((s8_agg["ext_attempts"] if s8_agg else 0) or 0),
            "llm_proposed_total": int((s8_agg["llm_total"] if s8_agg else 0) or 0),
            "llm_proposed_proved": int((s8_agg["llm_proved"] if s8_agg else 0) or 0),
        }

    # --- Multiplayer PvP Bot Arena Persistence ---

    def register_pvp_bot(
        self,
        *,
        bot_id: str,
        display_name: str,
        specialty: str,
        author: str = "",
        architecture: str = "",
        is_external: bool = True,
        api_key_hash: str | None = None,
    ) -> dict[str, Any]:
        """Register or update a PvP challenger bot with optional hashed API key."""
        now = time.time()
        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM bots WHERE bot_id = ?", (bot_id,)).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO bots (
                        bot_id, display_name, specialty, api_key_hash, author, architecture, is_external, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        bot_id,
                        display_name,
                        specialty,
                        api_key_hash,
                        author,
                        architecture,
                        1 if is_external else 0,
                        now,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE bots
                    SET display_name = ?,
                        specialty = ?,
                        author = CASE WHEN ? != '' THEN ? ELSE author END,
                        architecture = CASE WHEN ? != '' THEN ? ELSE architecture END,
                        is_external = CASE WHEN ? = 1 THEN 1 ELSE is_external END,
                        api_key_hash = COALESCE(?, api_key_hash)
                    WHERE bot_id = ?
                    """,
                    (
                        display_name,
                        specialty,
                        author,
                        author,
                        architecture,
                        architecture,
                        1 if is_external else 0,
                        api_key_hash,
                        bot_id,
                    ),
                )
            row = conn.execute("SELECT * FROM bots WHERE bot_id = ?", (bot_id,)).fetchone()
        return self._sanitize_bot_row(row)

    @staticmethod
    def _sanitize_bot_row(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "bot_id": str(r["bot_id"]),
            "display_name": str(r["display_name"]),
            "specialty": str(r["specialty"]),
            "elo": float(r["elo"]),
            "wins": int(r["wins"]),
            "critic_bounties": int(r["critic_bounties"]),
            "submissions": int(r["submissions"]),
            "author": str(r["author"] or "") if "author" in r.keys() else "",
            "architecture": str(r["architecture"] or "") if "architecture" in r.keys() else "",
            "is_external": bool(r["is_external"]) if "is_external" in r.keys() else False,
            "created_at": float(r["created_at"]),
        }

    def get_bot_by_api_key_hash(self, key_hash: str) -> dict[str, Any] | None:
        """Look up a PvP bot cleanly by SHA-256 hash of its bearer/X-Bot-Key token."""
        if not key_hash:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM bots WHERE api_key_hash = ?", (key_hash,)).fetchone()
        return self._sanitize_bot_row(row) if row is not None else None

    def upsert_pvp_challenge(
        self,
        *,
        division: str,
        day_key: str,
        signature: str,
        title: str,
        prompt: str,
        payload: dict[str, Any],
        seed: int = 0,
    ) -> int:
        now = time.time()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM pvp_challenges WHERE division = ? AND day_key = ? AND signature = ?",
                (division, day_key, signature),
            ).fetchone()
            if existing is not None:
                return int(existing["id"])
            cur = conn.execute(
                """
                INSERT INTO pvp_challenges (division, day_key, signature, title, prompt, payload_json, seed, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'OPEN', ?)
                """,
                (division, day_key, signature, title, prompt, json.dumps(payload), int(seed), now),
            )
            return int(cur.lastrowid)

    def _row_to_pvp_challenge(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(r["id"]),
            "division": str(r["division"]),
            "day_key": str(r["day_key"]),
            "signature": str(r["signature"]),
            "title": str(r["title"]),
            "prompt": str(r["prompt"]),
            "payload": json.loads(r["payload_json"]),
            "seed": int(r["seed"]),
            "status": str(r["status"]),
            "created_at": float(r["created_at"]),
        }

    def list_pvp_challenges(
        self,
        *,
        division: str | None = None,
        day_key: str | None = None,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if division and division != "ALL":
            clauses.append("division = ?")
            params.append(division)
        if day_key:
            clauses.append("day_key = ?")
            params.append(day_key)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM pvp_challenges {where_sql} ORDER BY day_key DESC, id DESC LIMIT ?",
                (*params, limit),
            ).fetchall()
        return [self._row_to_pvp_challenge(r) for r in rows]

    def get_pvp_challenge(self, challenge_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM pvp_challenges WHERE id = ?", (challenge_id,)).fetchone()
        return self._row_to_pvp_challenge(row) if row is not None else None

    def upsert_pvp_submission(
        self,
        *,
        challenge_id: int,
        bot_id: str,
        division: str,
        verdict: str,
        answer_payload: dict[str, Any],
        notes: str,
        verified_ok: bool,
        score: float,
        elapsed_ms: float,
    ) -> int:
        now = time.time()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM pvp_submissions WHERE challenge_id = ? AND bot_id = ?",
                (challenge_id, bot_id),
            ).fetchone()
            if existing is None:
                cur = conn.execute(
                    """
                    INSERT INTO pvp_submissions (
                        challenge_id, bot_id, division, verdict, answer_payload_json,
                        notes, verified_ok, score, elapsed_ms, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        challenge_id,
                        bot_id,
                        division,
                        verdict,
                        json.dumps(answer_payload),
                        notes,
                        1 if verified_ok else 0,
                        float(score),
                        float(elapsed_ms),
                        now,
                    ),
                )
                conn.execute(
                    "UPDATE bots SET submissions = submissions + 1 WHERE bot_id = ?",
                    (bot_id,),
                )
                return int(cur.lastrowid)
            conn.execute(
                """
                UPDATE pvp_submissions
                SET verdict = ?, answer_payload_json = ?, notes = ?, verified_ok = ?,
                    score = ?, elapsed_ms = ?, critic_downgraded = 0, critic_note = '', is_winner = 0
                WHERE id = ?
                """,
                (
                    verdict,
                    json.dumps(answer_payload),
                    notes,
                    1 if verified_ok else 0,
                    float(score),
                    float(elapsed_ms),
                    int(existing["id"]),
                ),
            )
            return int(existing["id"])

    def list_pvp_submissions(self, challenge_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.*, COALESCE(b.display_name, s.bot_id) AS display_name,
                       COALESCE(b.author, '') AS author,
                       COALESCE(b.architecture, '') AS architecture,
                       COALESCE(b.elo, 1000.0) AS bot_elo
                FROM pvp_submissions s
                LEFT JOIN bots b ON b.bot_id = s.bot_id
                WHERE s.challenge_id = ?
                ORDER BY s.score DESC, s.elapsed_ms ASC, s.id ASC
                """,
                (challenge_id,),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "challenge_id": int(r["challenge_id"]),
                "bot_id": str(r["bot_id"]),
                "display_name": str(r["display_name"]),
                "author": str(r["author"]),
                "architecture": str(r["architecture"]),
                "bot_elo": float(r["bot_elo"]),
                "division": str(r["division"]),
                "verdict": str(r["verdict"]),
                "answer_payload": json.loads(r["answer_payload_json"]),
                "notes": str(r["notes"]),
                "verified_ok": bool(r["verified_ok"]),
                "score": float(r["score"]),
                "elapsed_ms": float(r["elapsed_ms"]),
                "critic_downgraded": bool(r["critic_downgraded"]),
                "critic_note": str(r["critic_note"]),
                "is_winner": bool(r["is_winner"]),
                "created_at": float(r["created_at"]),
            }
            for r in rows
        ]

    def save_pvp_match(
        self,
        *,
        challenge_id: int,
        division: str,
        winner_bot_id: str | None,
        summary: str,
        arguments: list[str],
        updated_submissions: list[dict[str, Any]],
        elo_deltas: dict[str, float],
        critic_bounties: dict[str, int],
    ) -> None:
        """Persist match verdict + incremental pairwise Elo updates idempotently per challenge."""
        now = time.time()
        with self._connect() as conn:
            prev = conn.execute(
                "SELECT winner_bot_id, elo_deltas_json, critic_bounties_json FROM pvp_matches WHERE challenge_id = ?",
                (challenge_id,),
            ).fetchone()
            prev_deltas: dict[str, float] = json.loads(prev["elo_deltas_json"]) if prev is not None else {}
            prev_bounties: dict[str, int] = json.loads(prev["critic_bounties_json"] or "{}") if prev is not None else {}
            prev_winner = prev["winner_bot_id"] if prev is not None else None

            for sub in updated_submissions:
                conn.execute(
                    """
                    UPDATE pvp_submissions
                    SET verdict = ?, score = ?, critic_downgraded = ?, critic_note = ?, is_winner = ?
                    WHERE id = ?
                    """,
                    (
                        sub["verdict"],
                        float(sub["score"]),
                        int(bool(sub["critic_downgraded"])),
                        str(sub["critic_note"]),
                        1 if sub["bot_id"] == winner_bot_id else 0,
                        int(sub["id"]),
                    ),
                )

            # Revert previous match Elo delta / win credit cleanly if re-judged when a late challenger joins
            if prev_winner and prev_winner != winner_bot_id:
                conn.execute(
                    "UPDATE bots SET wins = MAX(0, wins - 1) WHERE bot_id = ?",
                    (prev_winner,),
                )
            all_bids = set(prev_deltas.keys()) | set(elo_deltas.keys()) | set(prev_bounties.keys()) | set(critic_bounties.keys())
            for bid in all_bids:
                old_d = float(prev_deltas.get(bid, 0.0))
                new_d = float(elo_deltas.get(bid, 0.0))
                net_d = new_d - old_d
                add_win = 1 if (bid == winner_bot_id and prev_winner != winner_bot_id) else 0
                net_bounty = int(critic_bounties.get(bid, 0)) - int(prev_bounties.get(bid, 0))
                conn.execute(
                    """
                    UPDATE bots
                    SET elo = MAX(400.0, elo + ?),
                        wins = MAX(0, wins + ?),
                        critic_bounties = MAX(0, critic_bounties + ?)
                    WHERE bot_id = ?
                    """,
                    (net_d, add_win, net_bounty, bid),
                )

            conn.execute(
                """
                INSERT INTO pvp_matches (
                    challenge_id, division, winner_bot_id, summary, arguments_json,
                    elo_deltas_json, critic_bounties_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(challenge_id) DO UPDATE SET
                    winner_bot_id = excluded.winner_bot_id,
                    summary = excluded.summary,
                    arguments_json = excluded.arguments_json,
                    elo_deltas_json = excluded.elo_deltas_json,
                    critic_bounties_json = excluded.critic_bounties_json,
                    created_at = excluded.created_at
                """,
                (
                    challenge_id,
                    division,
                    winner_bot_id,
                    summary,
                    json.dumps(arguments),
                    json.dumps(elo_deltas),
                    json.dumps(critic_bounties),
                    now,
                ),
            )

    def get_pvp_match(self, challenge_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM pvp_matches WHERE challenge_id = ?", (challenge_id,)).fetchone()
        if row is None:
            return None
        return {
            "challenge_id": int(row["challenge_id"]),
            "division": str(row["division"]),
            "winner_bot_id": row["winner_bot_id"],
            "summary": str(row["summary"]),
            "arguments": json.loads(row["arguments_json"]),
            "elo_deltas": json.loads(row["elo_deltas_json"]),
            "created_at": float(row["created_at"]),
        }

    def list_pvp_leaderboard(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM bots ORDER BY elo DESC, wins DESC, submissions DESC, bot_id ASC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._sanitize_bot_row(r) for r in rows]

    def get_app_setting(self, key: str, default: Any = None) -> Any:
        """Read a JSON-encoded persistent application setting from SQLite."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM app_settings WHERE key = ?",
                (str(key),),
            ).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value_json"])
        except Exception:
            return default

    def set_app_setting(self, key: str, value: Any) -> None:
        """Persist a JSON-serializable application setting atomically."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (str(key), json.dumps(value, ensure_ascii=False), time.time()),
            )

    @staticmethod
    def _row_to_money_alert(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(r["id"]),
            "dedup_key": str(r["dedup_key"]),
            "category": str(r["category"]),
            "severity": str(r["severity"]),
            "title": str(r["title"]),
            "summary": str(r["summary"]),
            "details": json.loads(r["details_json"] or "{}"),
            "poc_path": str(r["poc_path"] or ""),
            "channels": json.loads(r["channels_json"] or "{}"),
            "acknowledged": bool(r["acknowledged"]),
            "created_at": float(r["created_at"]),
        }

    def record_money_alert(
        self,
        *,
        dedup_key: str,
        category: str,
        severity: str,
        title: str,
        summary: str,
        details: dict[str, Any] | None = None,
        poc_path: str = "",
        channels: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Insert a money-worthy alert idempotently by `dedup_key`."""
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO money_alerts (
                    dedup_key, category, severity, title, summary,
                    details_json, poc_path, channels_json, acknowledged, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    str(dedup_key)[:300],
                    str(category),
                    str(severity),
                    str(title)[:240],
                    str(summary)[:1200],
                    json.dumps(details or {}, ensure_ascii=False),
                    str(poc_path or ""),
                    json.dumps(channels or {}, ensure_ascii=False),
                    now,
                ),
            )
            created = int(cur.rowcount or 0) > 0
            row = conn.execute(
                "SELECT * FROM money_alerts WHERE dedup_key = ?",
                (str(dedup_key)[:300],),
            ).fetchone()
        out = self._row_to_money_alert(row) if row is not None else {"dedup_key": dedup_key}
        out["created"] = created
        return out

    def update_money_alert_channels(self, alert_id: int, channels: dict[str, Any]) -> None:
        """Update delivery channel receipts for an alert after dispatch."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE money_alerts SET channels_json = ? WHERE id = ?",
                (json.dumps(channels or {}, ensure_ascii=False), int(alert_id)),
            )

    def list_money_alerts(
        self,
        *,
        limit: int = 40,
        unacknowledged_only: bool = False,
    ) -> list[dict[str, Any]]:
        """List recent money-worthy alerts ordered newest first."""
        where = "WHERE acknowledged = 0 " if unacknowledged_only else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM money_alerts {where}ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._row_to_money_alert(r) for r in rows]

    def get_money_alert_summary(self) -> dict[str, Any]:
        """Return compact counts for live UI badges and /api/status."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN acknowledged = 0 THEN 1 ELSE 0 END) AS unread,
                    SUM(CASE WHEN category = 'defi_exploit' THEN 1 ELSE 0 END) AS defi_exploits,
                    SUM(CASE WHEN category IN ('open_conjecture_proved', 'stage9_breakthrough') THEN 1 ELSE 0 END) AS open_breakthroughs,
                    MAX(created_at) AS latest_at
                FROM money_alerts
                """
            ).fetchone()
        return {
            "total": int(row["total"] or 0),
            "unread": int(row["unread"] or 0),
            "defi_exploits": int(row["defi_exploits"] or 0),
            "open_breakthroughs": int(row["open_breakthroughs"] or 0),
            "latest_at": float(row["latest_at"]) if row["latest_at"] is not None else None,
        }

    def acknowledge_money_alerts(self, alert_id: int | None = None) -> int:
        """Mark one or all alerts as acknowledged."""
        with self._connect() as conn:
            if alert_id is not None:
                cur = conn.execute(
                    "UPDATE money_alerts SET acknowledged = 1 WHERE id = ? AND acknowledged = 0",
                    (int(alert_id),),
                )
            else:
                cur = conn.execute("UPDATE money_alerts SET acknowledged = 1 WHERE acknowledged = 0")
            return int(cur.rowcount or 0)

    # --- Incremental Two-Way Peer Knowledge Sync Helpers ---

    _PEER_TABLES: tuple[str, ...] = (
        "problems",
        "solved_patterns",
        "discoveries",
        "theorem_runs",
        "frontier_conjectures",
        "stage8_queue",
        "training_traces",
    )

    @staticmethod
    def compute_trace_hash(
        tokens_json: str,
        move_type: str,
        features_json: str,
        label: float,
        value_target: float,
    ) -> str:
        """Deterministic SHA-256 fingerprint for deduplicating training_traces across nodes."""
        raw = f"{tokens_json}|{move_type}|{features_json}|{round(float(label), 6)}|{round(float(value_target), 6)}"
        return hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()

    def build_peer_manifest(self) -> dict[str, Any]:
        """Return compact table counts and timestamped lineage milestones for clone-aware delta sync."""
        counts: dict[str, int] = {}
        milestones: dict[str, list[dict[str, Any]]] = {}

        def _sample_ids(max_id: int, total: int) -> list[int]:
            if max_id <= 0 or total <= 0:
                return []
            pts: set[int] = {max_id, max(1, max_id - 10), max(1, max_id - 100), max(1, max_id - 1000)}
            for frac in (0.1, 0.25, 0.5, 0.75, 0.9, 0.98):
                pts.add(max(1, min(max_id, int(max_id * frac))))
            pts.add(1)
            return sorted(pts, reverse=True)

        with self._connect() as conn:
            table_specs = {
                "problems": ("updated_at", "canonical_sig", "verdict"),
                "solved_patterns": ("created_at", "canonical_sig", "winning_move_type"),
                "discoveries": ("updated_at", "canonical_sig", "verdict"),
                "theorem_runs": ("updated_at", "canonical_sig", "status"),
                "frontier_conjectures": ("updated_at", "signature", "status"),
                "stage8_queue": ("updated_at", "signature", "status"),
            }
            for tbl, (ts_col, sig_col, st_col) in table_specs.items():
                row_meta = conn.execute(
                    f"SELECT COUNT(*) AS cnt, COALESCE(MAX(id), 0) AS max_id FROM {tbl}"
                ).fetchone()
                cnt = int(row_meta["cnt"] or 0)
                max_id = int(row_meta["max_id"] or 0)
                counts[tbl] = cnt
                ms_list: list[dict[str, Any]] = []
                for sid in _sample_ids(max_id, cnt):
                    r = conn.execute(
                        f"SELECT id, {ts_col} AS ts, {sig_col} AS sig, {st_col} AS st FROM {tbl} WHERE id <= ? ORDER BY id DESC LIMIT 1",
                        (sid,),
                    ).fetchone()
                    if r is not None:
                        ms_list.append({"id": int(r["id"]), "ts": float(r["ts"]), "sig": str(r["sig"]), "st": str(r["st"])})
                milestones[tbl] = ms_list

            tr_meta = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(MAX(id), 0) AS max_id FROM training_traces"
            ).fetchone()
            tr_cnt = int(tr_meta["cnt"] or 0)
            tr_max = int(tr_meta["max_id"] or 0)
            counts["training_traces"] = tr_cnt
            tr_ms: list[dict[str, Any]] = []
            for sid in _sample_ids(tr_max, tr_cnt):
                r = conn.execute(
                    "SELECT id, created_at, tokens_json, move_type, features_json, label, value_target, trace_hash "
                    "FROM training_traces WHERE id <= ? ORDER BY id DESC LIMIT 1",
                    (sid,),
                ).fetchone()
                if r is not None:
                    th = r["trace_hash"] or self.compute_trace_hash(
                        str(r["tokens_json"]),
                        str(r["move_type"]),
                        str(r["features_json"]),
                        float(r["label"]),
                        float(r["value_target"]),
                    )
                    tr_ms.append({"id": int(r["id"]), "ts": float(r["created_at"]), "sig": th})
            milestones["training_traces"] = tr_ms

        return {
            "server_now": time.time(),
            "counts": counts,
            "milestones": milestones,
            "active_checkpoint": self.get_active_checkpoint(),
        }

    def detect_clone_watermarks(self, peer_manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Detect shared historical milestones when two PCs cloned the same DB so initial sync starts at delta."""
        milestones = peer_manifest.get("milestones") or {}
        cursors: dict[str, dict[str, Any]] = {}
        table_specs = {
            "problems": ("updated_at", "canonical_sig", "verdict"),
            "solved_patterns": ("created_at", "canonical_sig", "winning_move_type"),
            "discoveries": ("updated_at", "canonical_sig", "verdict"),
            "theorem_runs": ("updated_at", "canonical_sig", "status"),
            "frontier_conjectures": ("updated_at", "signature", "status"),
            "stage8_queue": ("updated_at", "signature", "status"),
        }
        with self._connect() as conn:
            for tbl, (ts_col, sig_col, st_col) in table_specs.items():
                matched_ts = 0.0
                matched_id = 0
                for m in sorted(milestones.get(tbl) or [], key=lambda x: float(x.get("ts") or 0.0), reverse=True):
                    ts_val = float(m.get("ts") or 0.0)
                    sig_val = str(m.get("sig") or "")
                    st_val = str(m.get("st") or "")
                    if not sig_val or ts_val <= 0.0:
                        continue
                    hit = conn.execute(
                        f"SELECT 1 FROM {tbl} WHERE {sig_col} = ? AND {st_col} = ? AND ABS({ts_col} - ?) <= 1e-5 LIMIT 1",
                        (sig_val, st_val, ts_val),
                    ).fetchone()
                    if hit is not None:
                        matched_ts = ts_val
                        matched_id = int(m.get("id") or 0)
                        break
                cursors[tbl] = {"ts": matched_ts, "id": matched_id}

            tr_ts = 0.0
            tr_id = 0
            for m in sorted(milestones.get("training_traces") or [], key=lambda x: float(x.get("ts") or 0.0), reverse=True):
                ts_val = float(m.get("ts") or 0.0)
                sig_val = str(m.get("sig") or "")
                if not sig_val or ts_val <= 0.0:
                    continue
                candidates = conn.execute(
                    "SELECT tokens_json, move_type, features_json, label, value_target, trace_hash "
                    "FROM training_traces WHERE created_at BETWEEN ? AND ? LIMIT 8",
                    (ts_val - 1e-5, ts_val + 1e-5),
                ).fetchall()
                found = False
                for c in candidates:
                    ch = c["trace_hash"] or self.compute_trace_hash(
                        str(c["tokens_json"]),
                        str(c["move_type"]),
                        str(c["features_json"]),
                        float(c["label"]),
                        float(c["value_target"]),
                    )
                    if ch == sig_val:
                        found = True
                        break
                if found:
                    tr_ts = ts_val
                    tr_id = int(m.get("id") or 0)
                    break
            cursors["training_traces"] = {"ts": tr_ts, "id": tr_id}
        return cursors

    def export_peer_batch(
        self,
        table: str,
        *,
        since_ts: float = 0.0,
        since_id: int = 0,
        limit: int = 200,
        for_node_id: str = "",
        tail_only: bool = False,
    ) -> dict[str, Any]:
        """Export an ordered batch of knowledge records newer than `(since_ts, since_id)`."""
        if table not in self._PEER_TABLES:
            raise ValueError(f"Unsupported peer table: {table}")
        lim = max(1, min(2000, int(limit)))
        ts_col = "created_at" if table in ("solved_patterns", "training_traces") else "updated_at"

        with self._connect() as conn:
            if tail_only and float(since_ts) == 0.0 and int(since_id) == 0:
                rows = conn.execute(
                    f"SELECT * FROM {table} ORDER BY {ts_col} DESC, id DESC LIMIT ?",
                    (lim,),
                ).fetchall()
                page = list(reversed(rows))
                has_more = False
            else:
                rows = conn.execute(
                    f"""
                    SELECT * FROM {table}
                    WHERE ({ts_col} > ? OR (ABS({ts_col} - ?) <= 1e-9 AND id > ?))
                    ORDER BY {ts_col} ASC, id ASC
                    LIMIT ?
                    """,
                    (float(since_ts), float(since_ts), int(since_id), lim + 1),
                ).fetchall()
                has_more = len(rows) > lim
                page = rows[:lim]

        next_ts = float(since_ts)
        next_id = int(since_id)
        items: list[dict[str, Any]] = []
        for r in page:
            d = dict(r)
            next_ts = float(d.get(ts_col) or next_ts)
            next_id = int(d.get("id") or next_id)
            if for_node_id and str(d.get("origin_node") or "") == for_node_id:
                continue
            if table == "training_traces" and not d.get("trace_hash"):
                d["trace_hash"] = self.compute_trace_hash(
                    str(d.get("tokens_json") or "[]"),
                    str(d.get("move_type") or ""),
                    str(d.get("features_json") or "[]"),
                    float(d.get("label") or 0.0),
                    float(d.get("value_target") or 0.0),
                )
            items.append(d)

        return {
            "table": table,
            "items": items,
            "next_ts": next_ts,
            "next_id": next_id,
            "has_more": has_more,
        }

    def merge_peer_batch(
        self,
        table: str,
        items: list[dict[str, Any]],
        *,
        peer_node_id: str = "",
    ) -> dict[str, int]:
        """Idempotently merge peer records, upgrading weaker items and never downgrading verified wins."""
        if table not in self._PEER_TABLES:
            raise ValueError(f"Unsupported peer table: {table}")
        inserted = 0
        upgraded = 0
        skipped = 0
        if not items:
            return {"inserted": 0, "upgraded": 0, "skipped": 0}

        verdict_rank = {"UNSOLVED": 0, "PARTIAL": 1, "REJECTED": 1, "VERIFIED": 2}
        stage8_rank = {"QUEUED": 0, "DEFERRED": 1, "PARTIAL": 1, "REFUTED": 2, "PROVED": 3}

        def _thm_rank(status: str, lean4: Any, cert: Any) -> tuple[int, int, int]:
            st = str(status or "UNPROVED").upper()
            return (2 if st == "PROVED" else (1 if st == "REFUTED" else 0), 1 if bool(lean4) else 0, 1 if cert else 0)

        with self._connect() as conn:
            for raw in items:
                if not isinstance(raw, dict):
                    skipped += 1
                    continue
                origin = str(raw.get("origin_node") or peer_node_id or "")

                if table == "problems":
                    sig = str(raw.get("canonical_sig") or "")
                    if not sig:
                        skipped += 1
                        continue
                    ex = conn.execute(
                        "SELECT id, verdict, solutions_json, attempts FROM problems WHERE canonical_sig = ?",
                        (sig,),
                    ).fetchone()
                    in_v = str(raw.get("verdict") or "UNSOLVED")
                    in_rank = (verdict_rank.get(in_v, 0), 1 if raw.get("solutions_json") else 0)
                    now = float(raw.get("updated_at") or time.time())
                    if ex is None:
                        conn.execute(
                            """
                            INSERT INTO problems
                                (canonical_sig, equations_json, source, sympy_stumper, verdict,
                                 attempts, solutions_json, trace_json, created_at, updated_at, origin_node)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                sig,
                                str(raw.get("equations_json") or "[]"),
                                str(raw.get("source") or "peer"),
                                int(bool(raw.get("sympy_stumper", 1))),
                                in_v,
                                int(raw.get("attempts") or 0),
                                raw.get("solutions_json"),
                                raw.get("trace_json"),
                                float(raw.get("created_at") or now),
                                now,
                                origin,
                            ),
                        )
                        inserted += 1
                    else:
                        ex_rank = (verdict_rank.get(str(ex["verdict"]), 0), 1 if ex["solutions_json"] else 0)
                        if in_rank > ex_rank:
                            conn.execute(
                                """
                                UPDATE problems
                                SET verdict = ?, attempts = MAX(attempts, ?),
                                    solutions_json = COALESCE(?, solutions_json),
                                    trace_json = COALESCE(?, trace_json),
                                    updated_at = ?, origin_node = ?
                                WHERE id = ?
                                """,
                                (
                                    in_v,
                                    int(raw.get("attempts") or 0),
                                    raw.get("solutions_json"),
                                    raw.get("trace_json"),
                                    now,
                                    origin,
                                    int(ex["id"]),
                                ),
                            )
                            upgraded += 1
                        else:
                            skipped += 1

                elif table == "solved_patterns":
                    sig = str(raw.get("canonical_sig") or "")
                    mv = str(raw.get("winning_move_type") or "")
                    td = str(raw.get("winning_target_desc") or "")
                    if not sig or not mv:
                        skipped += 1
                        continue
                    hit = conn.execute(
                        "SELECT id FROM solved_patterns WHERE canonical_sig = ? AND winning_move_type = ? AND winning_target_desc = ? LIMIT 1",
                        (sig, mv, td),
                    ).fetchone()
                    if hit is None:
                        conn.execute(
                            """
                            INSERT INTO solved_patterns
                                (canonical_sig, equations_json, signature_vec_json,
                                 winning_move_type, winning_target_desc, complexity, created_at, origin_node)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                sig,
                                str(raw.get("equations_json") or "[]"),
                                str(raw.get("signature_vec_json") or "[]"),
                                mv,
                                td,
                                int(raw.get("complexity") or 1),
                                float(raw.get("created_at") or time.time()),
                                origin,
                            ),
                        )
                        self._pattern_cache_key = None
                        inserted += 1
                    else:
                        skipped += 1

                elif table == "discoveries":
                    sig = str(raw.get("canonical_sig") or "")
                    if not sig:
                        skipped += 1
                        continue
                    ex = conn.execute(
                        "SELECT id, verdict, novelty_score FROM discoveries WHERE canonical_sig = ?",
                        (sig,),
                    ).fetchone()
                    nov = float(raw.get("novelty_score") or 0.0)
                    now = float(raw.get("updated_at") or time.time())
                    prob_row = conn.execute("SELECT id FROM problems WHERE canonical_sig = ?", (sig,)).fetchone()
                    local_pid = int(prob_row["id"]) if prob_row is not None else None
                    if ex is None:
                        conn.execute(
                            """
                            INSERT INTO discoveries
                                (problem_id, canonical_sig, equations_json, source, title, verdict,
                                 solutions_json, trace_steps_json, cycles_used, peak_complexity,
                                 exact_symbolic_count, sympy_stumper, novelty_score, novelty_breakdown_json,
                                 status, submitted_challenge_id, created_at, updated_at, origin_node)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                local_pid,
                                sig,
                                str(raw.get("equations_json") or "[]"),
                                str(raw.get("source") or "peer"),
                                str(raw.get("title") or sig[:40]),
                                str(raw.get("verdict") or "VERIFIED"),
                                str(raw.get("solutions_json") or "[]"),
                                str(raw.get("trace_steps_json") or "[]"),
                                int(raw.get("cycles_used") or 1),
                                int(raw.get("peak_complexity") or 1),
                                int(raw.get("exact_symbolic_count") or 0),
                                int(bool(raw.get("sympy_stumper", 0))),
                                nov,
                                str(raw.get("novelty_breakdown_json") or "{}"),
                                str(raw.get("status") or "READY"),
                                raw.get("submitted_challenge_id"),
                                float(raw.get("created_at") or now),
                                now,
                                origin,
                            ),
                        )
                        inserted += 1
                    elif nov > float(ex["novelty_score"] or 0.0) or (
                        str(raw.get("verdict") or "") == "VERIFIED" and str(ex["verdict"] or "") != "VERIFIED"
                    ):
                        conn.execute(
                            """
                            UPDATE discoveries
                            SET problem_id = COALESCE(problem_id, ?),
                                verdict = ?, solutions_json = ?, trace_steps_json = ?,
                                novelty_score = ?, novelty_breakdown_json = ?,
                                updated_at = ?, origin_node = ?
                            WHERE id = ?
                            """,
                            (
                                local_pid,
                                str(raw.get("verdict") or ex["verdict"]),
                                str(raw.get("solutions_json") or "[]"),
                                str(raw.get("trace_steps_json") or "[]"),
                                max(nov, float(ex["novelty_score"] or 0.0)),
                                str(raw.get("novelty_breakdown_json") or "{}"),
                                now,
                                origin,
                                int(ex["id"]),
                            ),
                        )
                        upgraded += 1
                    else:
                        skipped += 1

                elif table == "theorem_runs":
                    sig = str(raw.get("canonical_sig") or "")
                    if not sig:
                        skipped += 1
                        continue
                    ex = conn.execute(
                        "SELECT id, status, lean4_verified, proof_certificate FROM theorem_runs WHERE canonical_sig = ?",
                        (sig,),
                    ).fetchone()
                    in_st = str(raw.get("status") or "UNPROVED")
                    in_l4 = int(bool(raw.get("lean4_verified", 0)))
                    in_cert = raw.get("proof_certificate")
                    now = float(raw.get("updated_at") or time.time())
                    if ex is None:
                        conn.execute(
                            """
                            INSERT INTO theorem_runs
                                (canonical_sig, title, topic, statement, domain_spec, lhs_str, rhs_str,
                                 status, proof_certificate, lemmas_json, counterexamples_json, barrier_tags_json,
                                 trace_steps_json, sft_messages_json, contrastive_pairs_json, source,
                                 cycles_used, rung, lean4_verified, lean4_code, created_at, updated_at, origin_node)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                sig,
                                str(raw.get("title") or sig[:40]),
                                str(raw.get("topic") or "general"),
                                str(raw.get("statement") or ""),
                                str(raw.get("domain_spec") or "{}"),
                                str(raw.get("lhs_str") or ""),
                                str(raw.get("rhs_str") or ""),
                                in_st,
                                in_cert,
                                str(raw.get("lemmas_json") or "[]"),
                                str(raw.get("counterexamples_json") or "[]"),
                                str(raw.get("barrier_tags_json") or "[]"),
                                str(raw.get("trace_steps_json") or "[]"),
                                str(raw.get("sft_messages_json") or "[]"),
                                str(raw.get("contrastive_pairs_json") or "[]"),
                                str(raw.get("source") or "peer"),
                                int(raw.get("cycles_used") or 0),
                                str(raw.get("rung") or "rung2"),
                                in_l4,
                                raw.get("lean4_code"),
                                float(raw.get("created_at") or now),
                                now,
                                origin,
                            ),
                        )
                        inserted += 1
                    elif _thm_rank(in_st, in_l4, in_cert) > _thm_rank(ex["status"], ex["lean4_verified"], ex["proof_certificate"]):
                        conn.execute(
                            """
                            UPDATE theorem_runs
                            SET status = ?, proof_certificate = COALESCE(?, proof_certificate),
                                lemmas_json = ?, counterexamples_json = ?, barrier_tags_json = ?,
                                trace_steps_json = ?, sft_messages_json = ?, contrastive_pairs_json = ?,
                                lean4_verified = ?, lean4_code = COALESCE(?, lean4_code),
                                source = ?, rung = ?, updated_at = ?, origin_node = ?
                            WHERE id = ?
                            """,
                            (
                                in_st,
                                in_cert,
                                str(raw.get("lemmas_json") or "[]"),
                                str(raw.get("counterexamples_json") or "[]"),
                                str(raw.get("barrier_tags_json") or "[]"),
                                str(raw.get("trace_steps_json") or "[]"),
                                str(raw.get("sft_messages_json") or "[]"),
                                str(raw.get("contrastive_pairs_json") or "[]"),
                                in_l4,
                                raw.get("lean4_code"),
                                str(raw.get("source") or "peer"),
                                str(raw.get("rung") or "rung2"),
                                now,
                                origin,
                                int(ex["id"]),
                            ),
                        )
                        upgraded += 1
                    else:
                        skipped += 1

                elif table == "frontier_conjectures":
                    sig = str(raw.get("signature") or "")
                    if not sig:
                        skipped += 1
                        continue
                    ex = conn.execute(
                        "SELECT id, status, lean4_verified, proof_certificate FROM frontier_conjectures WHERE signature = ?",
                        (sig,),
                    ).fetchone()
                    in_st = str(raw.get("status") or "UNPROVED")
                    in_l4 = int(bool(raw.get("lean4_verified", 0)))
                    in_cert = str(raw.get("proof_certificate") or "")
                    now = float(raw.get("updated_at") or time.time())
                    if ex is None:
                        conn.execute(
                            """
                            INSERT INTO frontier_conjectures
                                (signature, title, domain, source_kind, rung, statement, status,
                                 lemma_dag_json, lean4_code, lean4_verified, counterexample_json,
                                 proof_certificate, error_summary, updated_at, origin_node)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                sig,
                                str(raw.get("title") or sig[:40]),
                                str(raw.get("domain") or "open_research"),
                                str(raw.get("source_kind") or "stage7_reduction"),
                                str(raw.get("rung") or "stage7_frontier"),
                                str(raw.get("statement") or ""),
                                in_st,
                                str(raw.get("lemma_dag_json") or "[]"),
                                str(raw.get("lean4_code") or ""),
                                in_l4,
                                str(raw.get("counterexample_json") or "[]"),
                                in_cert,
                                str(raw.get("error_summary") or ""),
                                now,
                                origin,
                            ),
                        )
                        inserted += 1
                    elif _thm_rank(in_st, in_l4, in_cert) > _thm_rank(ex["status"], ex["lean4_verified"], ex["proof_certificate"]):
                        conn.execute(
                            """
                            UPDATE frontier_conjectures
                            SET status = ?, lemma_dag_json = ?, lean4_code = ?, lean4_verified = ?,
                                counterexample_json = ?, proof_certificate = ?, error_summary = ?,
                                updated_at = ?, origin_node = ?
                            WHERE id = ?
                            """,
                            (
                                in_st,
                                str(raw.get("lemma_dag_json") or "[]"),
                                str(raw.get("lean4_code") or ""),
                                in_l4,
                                str(raw.get("counterexample_json") or "[]"),
                                in_cert,
                                str(raw.get("error_summary") or ""),
                                now,
                                origin,
                                int(ex["id"]),
                            ),
                        )
                        upgraded += 1
                    else:
                        skipped += 1

                elif table == "stage8_queue":
                    sig = str(raw.get("signature") or "")
                    if not sig:
                        skipped += 1
                        continue
                    ex = conn.execute(
                        "SELECT id, status, proof_code FROM stage8_queue WHERE signature = ?",
                        (sig,),
                    ).fetchone()
                    in_st = str(raw.get("status") or "QUEUED")
                    in_pc = str(raw.get("proof_code") or "")
                    in_rk = (stage8_rank.get(in_st.upper(), 0), 1 if in_pc else 0)
                    now = float(raw.get("updated_at") or time.time())
                    if ex is None:
                        conn.execute(
                            """
                            INSERT INTO stage8_queue
                                (signature, title, track, domain, difficulty, statement, lean_target,
                                 is_external_open, status, attempts, proof_code, winning_tactic,
                                 error_summary, source, updated_at, origin_node)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                sig,
                                str(raw.get("title") or sig[:40]),
                                str(raw.get("track") or "open_conjecture_queue"),
                                str(raw.get("domain") or "open_research"),
                                max(1, min(5, int(raw.get("difficulty") or 1))),
                                str(raw.get("statement") or ""),
                                str(raw.get("lean_target") or ""),
                                int(bool(raw.get("is_external_open", 0))),
                                in_st,
                                int(raw.get("attempts") or 0),
                                in_pc,
                                str(raw.get("winning_tactic") or ""),
                                str(raw.get("error_summary") or ""),
                                str(raw.get("source") or "peer"),
                                now,
                                origin,
                            ),
                        )
                        inserted += 1
                    else:
                        ex_rk = (stage8_rank.get(str(ex["status"] or "").upper(), 0), 1 if ex["proof_code"] else 0)
                        if in_rk > ex_rk:
                            conn.execute(
                                """
                                UPDATE stage8_queue
                                SET status = ?, attempts = MAX(attempts, ?),
                                    proof_code = ?, winning_tactic = ?, error_summary = ?,
                                    updated_at = ?, origin_node = ?
                                WHERE id = ?
                                """,
                                (
                                    in_st,
                                    int(raw.get("attempts") or 0),
                                    in_pc,
                                    str(raw.get("winning_tactic") or ""),
                                    str(raw.get("error_summary") or ""),
                                    now,
                                    origin,
                                    int(ex["id"]),
                                ),
                            )
                            upgraded += 1
                        else:
                            skipped += 1

                elif table == "training_traces":
                    tok_json = str(raw.get("tokens_json") or "[]")
                    mv = str(raw.get("move_type") or "")
                    feat_json = str(raw.get("features_json") or "[]")
                    lbl_f = float(raw.get("label") or 0.0)
                    val_f = float(raw.get("value_target") or 0.0)
                    th = str(raw.get("trace_hash") or self.compute_trace_hash(tok_json, mv, feat_json, lbl_f, val_f))
                    c_at = float(raw.get("created_at") or time.time())
                    hit = conn.execute(
                        "SELECT 1 FROM training_traces WHERE trace_hash = ? LIMIT 1",
                        (th,),
                    ).fetchone()
                    if hit is None:
                        near = conn.execute(
                            "SELECT tokens_json, move_type, features_json, label, value_target FROM training_traces WHERE created_at BETWEEN ? AND ? LIMIT 8",
                            (c_at - 1e-5, c_at + 1e-5),
                        ).fetchall()
                        for n in near:
                            if self.compute_trace_hash(
                                str(n["tokens_json"]),
                                str(n["move_type"]),
                                str(n["features_json"]),
                                float(n["label"]),
                                float(n["value_target"]),
                            ) == th:
                                hit = n
                                break
                    if hit is not None:
                        skipped += 1
                        continue
                    conn.execute(
                        """
                        INSERT INTO training_traces
                            (tokens_json, move_type, features_json, label, value_target,
                             is_anchor, sync_mode, consumed_in_sleep, exp_features_json,
                             debate_hist_json, step_group_id, created_at, trace_hash, origin_node)
                        VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            tok_json,
                            mv,
                            feat_json,
                            lbl_f,
                            val_f,
                            int(bool(raw.get("is_anchor", 0))),
                            str(raw.get("sync_mode") or "peer"),
                            raw.get("exp_features_json"),
                            raw.get("debate_hist_json"),
                            raw.get("step_group_id"),
                            c_at,
                            th,
                            origin,
                        ),
                    )
                    inserted += 1

        return {"inserted": inserted, "upgraded": upgraded, "skipped": skipped}

