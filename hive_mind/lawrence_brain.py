"""Lawrence — Unified Lightweight Cluster Meta-Brain & Universe World Model.

Connects ScienceBot (physics/data runs), MathWhiz (Lean 4 / symbolic proving),
and CodeBot (repair / codebot_tools forge) under one identity:
  1. Maintains `lawrence.db`: verified principles, open contradictions/tensions,
     measured before/after self-improvement hypotheses, and episodic RL history.
  2. Runs `LawrenceMetaNet` (compact CPU PyTorch Policy + Value network, <10 MB RAM)
     to score decisions across all 3 bots and learn online from realized outcomes.
  3. Consults an OpenRouter Frontier Advisor on a slow cadence (every 2-4h) plus
     live arXiv/OpenAlex searches to inject non-trivial open research leads.
  4. Provides live world-model grounding for `sciencebot-mk5-8b` (`/chat` & `/science`)
     so the user can converse with Lawrence, learn from his findings, and seed ideas.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple
import urllib.parse
import urllib.request

from spacetime_frontier import (
    SPACETIME_ARXIV_MAP,
    get_spacetime_summary,
    is_spacetime_topic,
    seed_spacetime_questions,
    generate_spacetime_followups,
)
from universe_canon import (
    CANON_EDGES,
    CANON_EQUATIONS,
    FRONTIER_DEFINITIONS,
    score_model_bic_gain,
    validate_equation_candidate,
)

BASE_DIR = Path(__file__).resolve().parent
MEM_DIR = Path(os.getenv("MEM_DIR", str(BASE_DIR / "memory")))
LAWRENCE_DB = Path(os.getenv("LAWRENCE_DB_FILE", str(MEM_DIR / "lawrence.db")))
LAWRENCE_WEIGHTS = Path(os.getenv("LAWRENCE_WEIGHTS_FILE", str(MEM_DIR / "lawrence_brain.pt")))
SCIENCE_DB = Path(os.getenv("SCIENCE_DB_FILE", str(MEM_DIR / "science.db")))
CODEBOT_DB = Path(os.getenv("CODEBOT_DB_FILE", str(MEM_DIR / "codebot.db")))
MATHWHIZ_DB = Path(os.getenv("MATH_WHIZ_DB", str(BASE_DIR.parent / "mathwhiz" / "data" / "math_whiz.db")))
PUBLISH_INDEX = MEM_DIR / "publishable_drafts" / "index.json"

FEATURE_DIM = 24
TENSION_TYPES = ("empirical_anomaly", "unproven_law", "solver_bottleneck", "frontier_conjecture", "user_idea")
BOT_TARGETS = ("sciencebot", "mathwhiz", "codebot")
_PILLAR_CATALOG_DOMAINS = (
    "gravitational", "black hole", "ringdown", "hawking", "kerr", "neutron star",
    "cosmology", "supernovae", "pantheon", "exoplanet", "earthquake",
)

_DOMAIN_ARXIV_MAP = {
    "Gravitational-Wave Astrophysics": "cat:gr-qc OR all:gravitational+wave",
    "Gravitational Wave Astrophysics": "cat:gr-qc OR all:gravitational+wave",
    "Black Hole Physics": "cat:gr-qc+AND+all:black+hole",
    "Cosmology": "cat:astro-ph.CO+AND+all:cosmology",
    "Exoplanets & Planetary Astrophysics": "cat:astro-ph.EP+AND+all:exoplanet",
    "Quantum Information & Complexity": "cat:quant-ph+AND+all:quantum",
    "Condensed Matter Physics": "cat:cond-mat+AND+all:phase+transition",
    "Fluid Dynamics & Turbulence": "cat:physics.flu-dyn+OR+all:Navier-Stokes",
    "Number Theory & Modular Forms": "cat:math.NT+OR+all:L-function",
    "Mathematical Physics": "cat:math-ph+AND+all:spectral",
    **SPACETIME_ARXIV_MAP,
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_id(prefix: str, text: str) -> str:
    digest = hashlib.sha1(text.strip().encode("utf-8", errors="ignore")).hexdigest()[:12]
    return f"{prefix}_{digest}"


@contextmanager
def _open_lawrence_db(db_path: Path, timeout: float = 15.0) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=timeout)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        yield conn
        conn.commit()
    finally:
        conn.close()


@contextmanager
def _open_ro_db(db_path: Path, timeout: float = 8.0) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(db_path), timeout=timeout)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def _load_openrouter_key() -> str:
    key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if key:
        return key
    env_p = BASE_DIR / ".env"
    if env_p.is_file():
        for ln in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip().startswith("OPENROUTER_API_KEY="):
                return ln.split("=", 1)[1].strip()
    return ""


def _infer_pillar(domain: str) -> str:
    d = (domain or "").lower()
    if any(k in d for k in ("black hole", "horizon", "hawking", "kerr", "ringdown", "gravitational", "quantum gravity", "holograph", "neutron", "accretion")):
        return "frontier_a"
    if any(k in d for k in ("cosmolog", "supernov", "pantheon", "dark energy", "dark matter", "halo", "inflation", "exoplanet", "kepler", "hubble")):
        return "frontier_b"
    return "frontier_c"


_CORPUS_DOMAIN_RULES: Tuple[Tuple[Tuple[str, ...], str, int, str], ...] = (
    (("exoplanet", "m-dwarf", "g-dwarf", "kepler", "pl_rade", "planet"), "Exoplanets & Planetary Astrophysics", 10, "frontier_b"),
    (("gaia", "stellar", "hr-diagram", "teff_gsp", "v_tan"), "Stellar Kinematics & Galactic Dynamics (Gaia DR3)", 10, "frontier_b"),
    (("supernova", "pantheon", "hubble", "dark energy", "friedmann", "inflation", "cosmolog", "redshift"), "Cosmology, Dark Energy & Type Ia Supernovae", 2, "frontier_b"),
    (("frb", "chime", "pulsar", "neutron star", "tidal deformability"), "Neutron Stars, Fast Radio Bursts & Dense Matter", 10, "frontier_b"),
    (("gwosc", "gwtc", "ringdown", "kerr", "quasinormal", "gravitational wave", "gravitational-wave", "black hole", "hawking", "bekenstein", "schwarzschild", "horizon", "emri"), "Black Holes, Horizons & Gravitational Waves", 1, "frontier_a"),
    (("ads/cft", "ads cft", "holograph", "quantum gravity", "entanglement", "planck", "causal set", "spacetime"), "Quantum Gravity, Holography & Spacetime Structure", 1, "frontier_a"),
    (("accretion", "magnetohydrodynam", "jet", "plasma", "rmhd", "mhd"), "Relativistic Accretion, Jets & MHD", 4, "frontier_c"),
    (("solar", "noaa", "sunspot", "dynamo", "f107"), "Solar Dynamo & Heliospheric Cycles", 17, "frontier_b"),
    (("periodic", "pubchem", "atomic radius", "ionization", "chemical", "catalys", "arrhenius", "kinetics"), "Atomic Structure, Chemical Kinetics & Matter", 15, "frontier_c"),
    (("superconduct", "condensed matter", "penetration depth", "lattice", "vortex"), "Condensed Matter & Superconductivity", 9, "frontier_a"),
    (("quantum thermodyn", "fluctuation theorem", "qubit", "entropy", "landauer", "information"), "Quantum Thermodynamics & Information Physics", 3, "frontier_c"),
    (("chaos", "lyapunov", "orbital resonance", "nonlinear", "fluid", "turbulence"), "Nonlinear Dynamics, Chaos & Fluid Mechanics", 4, "frontier_c"),
    (("dark matter", "halo", "lensing", "photon sphere"), "Dark Matter Halos & Gravitational Lensing", 2, "frontier_b"),
)


def canonicalize_science_domain(domain: str, title: str = "") -> Tuple[str, int, str]:
    """Map raw ScienceBot domain/title text to `(canonical_domain, textbook_part_num, pillar)`."""
    blob = f"{domain or ''} {title or ''}".lower()
    for keywords, canon_dom, part_num, pillar in _CORPUS_DOMAIN_RULES:
        if any(kw in blob for kw in keywords):
            return canon_dom, part_num, pillar
    return "General Physics & Cross-Domain Verification", 5, "frontier_a"


_PLACEHOLDER_EQ_LHS = re.compile(r"^(?:SEC\d\w*|SHARD\d\w*|SUB_\w*|VERDICT|AUX|PASS|STATUS|RESULT|METRIC|P|N|K)$", re.I)


def _extract_equation_pair(text: str) -> Tuple[str, str]:
    """Best-effort extract an algebraic `LHS = RHS` pair suitable for SymPy checking."""
    try:
        from mathwhiz_foundation import extract_candidate_equations

        cands = extract_candidate_equations(text or "", max_eqs=2)
    except Exception:
        cands = []
    if not cands:
        for m in re.finditer(r"([A-Za-z_][A-Za-z0-9_^*()/\s+-]{1,36})\s*=\s*([^\n;,.]{2,80})", text or ""):
            cands.append(f"{m.group(1).strip()} = {m.group(2).strip()}")
            break
    for eq in cands:
        if "=" not in eq:
            continue
        lhs, rhs = eq.split("=", 1)
        lhs_s, rhs_s = lhs.strip(), rhs.strip()
        if _PLACEHOLDER_EQ_LHS.match(lhs_s) or _PLACEHOLDER_EQ_LHS.match(rhs_s):
            continue
        if lhs_s and rhs_s and len(lhs_s) <= 48 and len(rhs_s) <= 120:
            res = validate_equation_candidate(lhs_s, rhs_s)
            if res.get("valid"):
                return lhs_s, rhs_s
    return "", ""


def _build_action_features(
    *,
    target_bot: str,
    tension_type: str,
    priority: float,
    attempts: int,
    domain_pass_rate: float,
    domain_fail_rate: float,
    domain_novelty: float,
    open_tensions_cnt: int,
    mw_momentum: float,
    cb_repair_rate: float,
    advisor_age_h: float,
    pillar: str = "frontier_a",
    is_cross_pillar: bool = False,
    eq_degree: int = 0,
    has_contradiction: bool = False,
    has_real_catalog: bool = False,
    provability_fit: float = 0.5,
) -> List[float]:
    return [
        1.0 if target_bot == "sciencebot" else 0.0,
        1.0 if target_bot == "mathwhiz" else 0.0,
        1.0 if target_bot == "codebot" else 0.0,
        1.0 if tension_type == "user_idea" else 0.0,
        1.0 if tension_type in ("frontier_conjecture", "unproven_law") else 0.0,
        1.0 if tension_type == "empirical_anomaly" else 0.0,
        1.0 if tension_type == "solver_bottleneck" else 0.0,
        max(0.0, min(1.0, float(priority))),
        1.0 / (1.0 + max(0, int(attempts))),
        max(0.0, min(1.0, float(domain_pass_rate))),
        max(0.0, min(1.0, float(domain_fail_rate))),
        max(0.0, min(1.0, float(domain_novelty) / 100.0)),
        max(0.0, min(1.0, float(open_tensions_cnt) / 25.0)),
        max(0.0, min(1.0, float(mw_momentum))),
        max(0.0, min(1.0, float(cb_repair_rate))),
        max(0.0, min(1.0, float(advisor_age_h) / 6.0)),
        1.0 if pillar == "frontier_a" else 0.0,
        1.0 if pillar == "frontier_b" else 0.0,
        1.0 if pillar == "frontier_c" else 0.0,
        1.0 if is_cross_pillar else 0.0,
        max(0.0, min(1.0, float(eq_degree) / 6.0)),
        1.0 if has_contradiction else 0.0,
        1.0 if has_real_catalog else 0.0,
        max(0.0, min(1.0, float(provability_fit))),
    ]


class _NumpyFallbackScorer:
    """Tiny linear fallback used only if PyTorch cannot be imported."""

    def __init__(self, weights_path: Path) -> None:
        self.path = weights_path
        self.weights = [
            0.1, 0.15, 0.08, 0.45, 0.25, 0.25, 0.15, 0.4,
            0.2, -0.05, 0.1, 0.25, 0.0, 0.1, 0.05, 0.05,
            0.12, 0.10, 0.10, 0.22, 0.12, 0.18, 0.16, 0.14,
        ]

    def predict(self, vec: List[float]) -> float:
        raw = sum(w * x for w, x in zip(self.weights, vec))
        return math.tanh(raw)

    def train_step(self, batch: List[Tuple[List[float], float]]) -> float:
        if not batch:
            return 0.0
        lr = 0.02
        tot_loss = 0.0
        for vec, target in batch:
            pred = self.predict(vec)
            err = pred - max(-1.0, min(1.0, float(target)))
            tot_loss += err * err
            grad_scale = lr * err * (1.0 - pred * pred)
            for i in range(min(len(self.weights), len(vec))):
                self.weights[i] = max(-2.0, min(2.0, self.weights[i] - grad_scale * vec[i]))
        return tot_loss / len(batch)


class LawrencePolicyNet:
    """Compact CPU PyTorch Policy+Value neural brain (<10 MB RAM, zero GPU VRAM)."""

    def __init__(self, weights_path: Path = LAWRENCE_WEIGHTS) -> None:
        self.weights_path = weights_path
        self.backend = "numpy"
        self.net: Any = None
        self.optim: Any = None
        self._loaded_mtime_ns: int = 0
        self._fallback = _NumpyFallbackScorer(weights_path)
        self._init_torch()

    def _sync_weights_from_disk(self) -> None:
        """Reload weights if another instance updated `weights_path` on disk."""
        if self.backend != "pytorch_cpu" or self.net is None or not self.weights_path.is_file():
            return
        try:
            st_ns = int(self.weights_path.stat().st_mtime_ns)
            if st_ns <= self._loaded_mtime_ns:
                return
            import torch

            state = torch.load(str(self.weights_path), map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "fc1.weight" in state and state["fc1.weight"].shape[1] == FEATURE_DIM:
                self.net.load_state_dict(state)
                self._loaded_mtime_ns = st_ns
        except Exception:
            pass

    def _init_torch(self) -> None:
        try:
            import torch
            import torch.nn as nn

            class _MetaMLP(nn.Module):
                def __init__(self, in_dim: int = FEATURE_DIM) -> None:
                    super().__init__()
                    self.fc1 = nn.Linear(in_dim, 64)
                    self.fc2 = nn.Linear(64, 64)
                    self.head = nn.Linear(64, 1)

                def forward(self, x: Any) -> Any:
                    h = torch.nn.functional.gelu(self.fc1(x))
                    h = h + torch.nn.functional.gelu(self.fc2(h))
                    return torch.tanh(self.head(h)).squeeze(-1)

            net = _MetaMLP()
            net.to("cpu")
            if self.weights_path.is_file():
                try:
                    state = torch.load(str(self.weights_path), map_location="cpu", weights_only=True)
                    if isinstance(state, dict) and "fc1.weight" in state and state["fc1.weight"].shape[1] == 16 and FEATURE_DIM == 24:
                        cur_state = net.state_dict()
                        with torch.no_grad():
                            cur_state["fc1.weight"][:, :16] = state["fc1.weight"]
                            cur_state["fc1.bias"].copy_(state["fc1.bias"])
                            cur_state["fc2.weight"].copy_(state["fc2.weight"])
                            cur_state["fc2.bias"].copy_(state["fc2.bias"])
                            cur_state["head.weight"].copy_(state["head.weight"])
                            cur_state["head.bias"].copy_(state["head.bias"])
                        net.load_state_dict(cur_state)
                    else:
                        net.load_state_dict(state)
                    self._loaded_mtime_ns = int(self.weights_path.stat().st_mtime_ns)
                except Exception:
                    pass
            self.net = net
            self.optim = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
            self.backend = "pytorch_cpu"
        except Exception:
            self.backend = "numpy"

    def predict(self, vec: List[float]) -> float:
        if self.backend != "pytorch_cpu" or self.net is None:
            return self._fallback.predict(vec)
        import torch

        self._sync_weights_from_disk()
        self.net.eval()
        with torch.no_grad():
            t = torch.tensor([vec], dtype=torch.float32, device="cpu")
            return float(self.net(t).item())

    def train_step(self, batch: List[Tuple[List[float], float]]) -> float:
        if not batch:
            return 0.0
        if self.backend != "pytorch_cpu" or self.net is None:
            return self._fallback.train_step(batch)
        import torch

        self._sync_weights_from_disk()
        self.net.train()
        xs = torch.tensor([v for v, _ in batch], dtype=torch.float32, device="cpu")
        ys = torch.tensor([max(-1.0, min(1.0, float(t))) for _, t in batch], dtype=torch.float32, device="cpu")
        loss_val = 0.0
        for _ in range(3):
            self.optim.zero_grad()
            preds = self.net(xs)
            loss = torch.nn.functional.mse_loss(preds, ys)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.optim.step()
            loss_val = float(loss.item())
        try:
            self.weights_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.net.state_dict(), str(self.weights_path))
            self._loaded_mtime_ns = int(self.weights_path.stat().st_mtime_ns)
        except Exception:
            pass
        return round(loss_val, 6)


def _extract_json_payload(raw_text: str) -> Optional[Dict[str, Any]]:
    txt = (raw_text or "").strip()
    if not txt:
        return None
    fenced = re.search(r"```(?:json)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        txt = fenced.group(1).strip()
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    s = txt.find("{")
    e = txt.rfind("}")
    if s != -1 and e > s:
        try:
            obj = json.loads(txt[s:e + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


class LawrenceBrain:
    """Persistent lightweight cluster meta-brain uniting ScienceBot, MathWhiz, and CodeBot."""

    def __init__(
        self,
        *,
        db_path: Path = LAWRENCE_DB,
        weights_path: Path = LAWRENCE_WEIGHTS,
        science_db: Path = SCIENCE_DB,
        codebot_db: Path = CODEBOT_DB,
        publish_index: Path = PUBLISH_INDEX,
        mathwhiz_db: Optional[Path] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.weights_path = Path(weights_path)
        self.science_db = Path(science_db)
        self.codebot_db = Path(codebot_db)
        self.publish_index = Path(publish_index)
        if mathwhiz_db is not None:
            self.mathwhiz_db = Path(mathwhiz_db)
        elif self.db_path.resolve() == Path(LAWRENCE_DB).resolve():
            self.mathwhiz_db = Path(MATHWHIZ_DB)
        else:
            # Keep custom tmp_path unit test brains isolated unless mathwhiz_db is passed explicitly.
            self.mathwhiz_db = self.db_path.parent / "missing_math_whiz.db"
        self._lock = threading.Lock()
        self.policy = LawrencePolicyNet(weights_path=self.weights_path)
        self._init_db()

    def _init_db(self) -> None:
        with _open_lawrence_db(self.db_path) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS principles (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    source_bot TEXT NOT NULL,
                    statement TEXT NOT NULL,
                    equation TEXT DEFAULT '',
                    evidence_ref TEXT DEFAULT '',
                    confidence REAL DEFAULT 0.5,
                    novelty_score INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tensions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    target_bot TEXT NOT NULL,
                    tension_type TEXT NOT NULL,
                    question TEXT NOT NULL,
                    hypothesis TEXT DEFAULT '',
                    priority REAL DEFAULT 0.5,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    attempts INTEGER DEFAULT 0,
                    source TEXT DEFAULT 'lawrence',
                    metadata_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    assigned_at TEXT DEFAULT '',
                    resolved_at TEXT DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS meta_hypotheses (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    observation TEXT NOT NULL,
                    hypothesis TEXT NOT NULL,
                    action_bot TEXT NOT NULL,
                    action_summary TEXT DEFAULT '',
                    domain TEXT DEFAULT '',
                    metric_name TEXT NOT NULL,
                    baseline_value REAL DEFAULT 0.0,
                    baseline_samples INTEGER DEFAULT 0,
                    post_value REAL DEFAULT 0.0,
                    post_samples INTEGER DEFAULT 0,
                    eval_window INTEGER DEFAULT 12,
                    status TEXT NOT NULL DEFAULT 'TESTING',
                    created_at TEXT NOT NULL,
                    evaluated_at TEXT DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    action_type TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    predicted_gain REAL NOT NULL,
                    realized_gain REAL,
                    outcome_summary TEXT DEFAULT '',
                    trained INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS equations (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    pillar TEXT NOT NULL DEFAULT 'frontier_a',
                    lhs_expr TEXT NOT NULL,
                    rhs_expr TEXT NOT NULL,
                    vars_json TEXT DEFAULT '{}',
                    regime TEXT DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'KNOWN_LAW',
                    bic_delta REAL DEFAULT 0.0,
                    arxiv_overlap REAL DEFAULT 0.0,
                    source_ref TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS equation_edges (
                    id TEXT PRIMARY KEY,
                    src_eq_id TEXT NOT NULL,
                    dst_eq_id TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    note TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS test_verdicts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tension_id TEXT NOT NULL,
                    organ TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    extracted_equation TEXT DEFAULT '',
                    bic_delta REAL DEFAULT 0.0,
                    empirical_score REAL DEFAULT 0.0,
                    summary TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS kv_meta (
                    k TEXT PRIMARY KEY,
                    v TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS teaching_strategies (
                    strategy_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    mode_tag TEXT DEFAULT 'analogy',
                    target_audience TEXT DEFAULT 'all',
                    tactic TEXT NOT NULL,
                    evidence_source TEXT DEFAULT 'canon_pedagogy',
                    understood_wins INTEGER DEFAULT 0,
                    confused_losses INTEGER DEFAULT 0,
                    effectiveness_score REAL DEFAULT 0.65,
                    active INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            p_cols = {r[1] for r in conn.execute("PRAGMA table_info(principles)").fetchall()}
            if "contributed_by" not in p_cols:
                conn.execute("ALTER TABLE principles ADD COLUMN contributed_by TEXT DEFAULT ''")
            e_cols = {r[1] for r in conn.execute("PRAGMA table_info(equations)").fetchall()}
            if "contributed_by" not in e_cols:
                conn.execute("ALTER TABLE equations ADD COLUMN contributed_by TEXT DEFAULT ''")
            self._seed_universe_canon(conn)
            self._seed_teaching_strategies(conn)
            ep_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(episodes)").fetchall()}
            if "who_what_why_json" not in ep_cols:
                conn.execute("ALTER TABLE episodes ADD COLUMN who_what_why_json TEXT DEFAULT '{}'")
                conn.commit()
        from lawrence_lab import ensure_lab_schema

        ensure_lab_schema(self.db_path)

    def _seed_teaching_strategies(self, conn: sqlite3.Connection) -> int:
        """Seed baseline empirically grounded teaching methods inside `lawrence.db`."""
        starter = (
            (
                "strat_math_first",
                "Math-Before-Physics Operations Readout",
                "scratch_paper",
                "math_anxious",
                "Decode symbols, units, calculator order-of-operations, and formula rearrangements BEFORE plugging astronomical numbers.",
            ),
            (
                "strat_concrete_scale",
                "Everyday-Scale Analogy Before Cosmic Scale",
                "analogy",
                "beginner",
                "Anchor every abstract equation in a tangible human-scale ratio (braking car, garden hose constriction, hot mug cooling) first.",
            ),
            (
                "strat_unit_cancel",
                "Explicit Color-Coded Unit Cancellation",
                "scratch_paper",
                "all",
                "Cancel physical SI units step by step across numerator and denominator so students spot missing squares or unit mismatches immediately.",
            ),
            (
                "strat_limit_sanity",
                "Zero & Infinity Limiting-Case Sanity Proof",
                "first_principles",
                "calculus_ready",
                "Test limiting regimes (v -> 0, r -> infinity, hbar -> 0) right after deriving an equation to show why the math collapses cleanly to intuition.",
            ),
            (
                "strat_trap_contrast",
                "Preempt Common Student Algebra & Sign Traps",
                "feynman_trap",
                "all",
                "Name the exact mistake most learners make (doubling speed quadruples kinetic energy, grouping denominators cleanly) alongside the right rule.",
            ),
        )
        now = _now_iso()
        added = 0
        for sid, title, mtag, aud, tactic in starter:
            ex = conn.execute("SELECT strategy_id FROM teaching_strategies WHERE strategy_id = ?", (sid,)).fetchone()
            if not ex:
                conn.execute(
                    """
                    INSERT INTO teaching_strategies(
                        strategy_id, title, mode_tag, target_audience, tactic,
                        evidence_source, understood_wins, confused_losses, effectiveness_score, active, created_at, updated_at
                    )
                    VALUES(?, ?, ?, ?, ?, 'canon_pedagogy', 0, 0, 0.67, 1, ?, ?)
                    """,
                    (sid, title, mtag, aud, tactic, now, now),
                )
                added += 1
        return added

    def _seed_universe_canon(self, conn: sqlite3.Connection) -> int:
        """Populate canonical physics/math equations, cross-regime edges, and open frontier conjectures."""
        now = _now_iso()
        added = 0
        for eq in CANON_EQUATIONS:
            ex = conn.execute("SELECT id FROM equations WHERE id = ?", (eq["id"],)).fetchone()
            if not ex:
                conn.execute(
                    """
                    INSERT INTO equations(id, name, domain, pillar, lhs_expr, rhs_expr, vars_json, regime, status, source_ref, created_at, updated_at)
                    VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, 'universe_canon', ?, ?)
                    """,
                    (
                        eq["id"],
                        eq["name"],
                        eq["domain"],
                        eq["pillar"],
                        eq["lhs"],
                        eq["rhs"],
                        json.dumps(eq.get("vars") or {}),
                        eq.get("regime") or "",
                        eq.get("status") or "CANON_AXIOM",
                        now,
                        now,
                    ),
                )
                added += 1
            if eq.get("status") == "CONJECTURE":
                tid = _stable_id("canon_t", eq["id"])
                if not conn.execute("SELECT id FROM tensions WHERE id = ?", (tid,)).fetchone():
                    tb = "mathwhiz" if eq.get("pillar") == "frontier_c" else "sciencebot"
                    conn.execute(
                        """
                        INSERT INTO tensions(id, title, domain, target_bot, tension_type, question, hypothesis, priority, status, source, metadata_json, created_at)
                        VALUES(?, ?, ?, ?, 'frontier_conjecture', ?, ?, 0.82, 'OPEN', 'rosetta_canon', ?, ?)
                        """,
                        (
                            tid,
                            f"Test Frontier Conjecture: {eq['name']}",
                            eq["domain"],
                            tb,
                            f"Test `{eq['lhs']} = {eq['rhs']}` in regime ({eq.get('regime', '')}) against real data / formal bounds.",
                            f"Candidate invariant `{eq['lhs']} = {eq['rhs']}` resolves unexplained residual or tightens bound.",
                            json.dumps({"equation_id": eq["id"], "pillar": eq["pillar"], "cross_pillar": False}),
                            now,
                        ),
                    )
        for src_id, dst_id, rel, note in CANON_EDGES:
            eid = _stable_id("edge", f"{src_id}:{rel}:{dst_id}")
            if not conn.execute("SELECT id FROM equation_edges WHERE id = ?", (eid,)).fetchone():
                conn.execute(
                    "INSERT INTO equation_edges(id, src_eq_id, dst_eq_id, relation, note, created_at) VALUES(?, ?, ?, ?, ?, ?)",
                    (eid, src_id, dst_id, rel, note, now),
                )
        added += seed_spacetime_questions(conn)
        return added

    def _upsert_validated_equation(
        self,
        conn: sqlite3.Connection,
        *,
        eq_id: str,
        name: str,
        domain: str,
        lhs: str,
        rhs: str,
        status: str,
        vars_units: Optional[Mapping[str, str]] = None,
        regime: str = "",
        bic_delta: float = 0.0,
        source_ref: str = "",
        pillar: Optional[str] = None,
    ) -> bool:
        val = validate_equation_candidate(lhs, rhs, vars_units)
        if not val.get("valid"):
            return False
        now = _now_iso()
        pil = pillar or _infer_pillar(domain)
        ex = conn.execute("SELECT id, status FROM equations WHERE id = ?", (eq_id,)).fetchone()
        if ex:
            # Never silently downgrade LEAN4_PROVED or CANON_AXIOM
            cur_st = str(ex["status"] or "")
            if cur_st in ("CANON_AXIOM", "LEAN4_PROVED") and status not in ("LEAN4_PROVED", "REFUTED"):
                return True
            conn.execute(
                """
                UPDATE equations SET status = ?, bic_delta = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, float(bic_delta), now, eq_id),
            )
            return True
        conn.execute(
            """
            INSERT INTO equations(id, name, domain, pillar, lhs_expr, rhs_expr, vars_json, regime, status, bic_delta, source_ref, created_at, updated_at)
            VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                eq_id,
                name[:180],
                domain[:96],
                pil,
                lhs.strip(),
                rhs.strip(),
                json.dumps(dict(vars_units or {})),
                regime[:280],
                status,
                float(bic_delta),
                source_ref[:180],
                now,
                now,
            ),
        )
        return True

    def _ingest_mathwhiz_claim_verdicts(self, conn: sqlite3.Connection) -> int:
        """Pull verified/refuted outcomes pushed back from MathWhiz bridge status JSONL."""
        claims_file = MEM_DIR / "mathwhiz_science_claims_status.jsonl"
        if not claims_file.is_file():
            return 0
        updated = 0
        try:
            lines = claims_file.read_text(encoding="utf-8", errors="ignore").splitlines()[-40:]
        except OSError:
            return 0
        now = _now_iso()
        for ln in lines:
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            sid = str(rec.get("science_id") or "").strip()
            status_raw = str(rec.get("status") or rec.get("verdict") or "").upper()
            lean_ok = bool(rec.get("lean4_verified") or rec.get("proved") or "PROVED" in status_raw)
            refuted = bool("REFUTED" in status_raw or "COUNTEREXAMPLE" in status_raw or "REJECT" in status_raw)
            if not sid or not (lean_ok or refuted):
                continue
            verdict_norm = "PROVED_LEAN4" if lean_ok else "REFUTED"
            t_status = "RESOLVED" if lean_ok else "REFUTED"
            t_row = conn.execute("SELECT id, domain, status FROM tensions WHERE id = ?", (sid,)).fetchone()
            if t_row and t_row["status"] in ("OPEN", "ASSIGNED"):
                conn.execute(
                    "UPDATE tensions SET status = ?, resolved_at = ? WHERE id = ?",
                    (t_status, now, sid),
                )
                conn.execute(
                    "INSERT INTO test_verdicts(tension_id, organ, verdict, extracted_equation, summary, created_at) VALUES(?, 'mathwhiz', ?, ?, ?, ?)",
                    (sid, verdict_norm, str(rec.get("equation") or "")[:200], f"MathWhiz claim verdict: {status_raw}"[:300], now),
                )
                updated += 1
            eq_str = str(rec.get("equation") or "")
            if "=" in eq_str:
                lhs, rhs = eq_str.split("=", 1)
                self._upsert_validated_equation(
                    conn,
                    eq_id=_stable_id("eq_mw", eq_str),
                    name=str(rec.get("title") or sid)[:160],
                    domain=str((t_row["domain"] if t_row else "") or rec.get("domain") or "Formal Mathematics"),
                    lhs=lhs,
                    rhs=rhs,
                    status="LEAN4_PROVED" if lean_ok else "REFUTED",
                    source_ref=f"mathwhiz:{sid}",
                )
        return updated

    def _ingest_mathwhiz_db_theorems(self, conn: sqlite3.Connection) -> Dict[str, int]:
        """Pull proved Stage 8 Lean 4 theorems and finished Lawrence-dispatched claims directly from `math_whiz.db`."""
        if not self.mathwhiz_db.is_file():
            return {"closed_claims": 0, "added_principles": 0, "added_equations": 0}
        now = _now_iso()
        closed_claims = 0
        added_principles = 0
        added_equations = 0
        try:
            with _open_ro_db(self.mathwhiz_db, timeout=4.0) as mw_conn:
                has_stage8 = bool(
                    mw_conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='stage8_queue'").fetchone()
                )
                if not has_stage8:
                    return {"closed_claims": 0, "added_principles": 0, "added_equations": 0}

                # 1. Close Lawrence-dispatched claims (`source = 'sciencebot:<id>'`) once MathWhiz resolves them
                claim_rows = mw_conn.execute(
                    """
                    SELECT id, title, domain, statement, winning_tactic, status, source
                    FROM stage8_queue
                    WHERE source LIKE 'sciencebot:%' AND status IN ('PROVED', 'DEFERRED', 'REFUTED')
                    ORDER BY rowid DESC LIMIT 60
                    """
                ).fetchall()
                for cr in claim_rows:
                    src_s = str(cr["source"] or "")
                    sid = src_s.split(":", 1)[1].strip() if ":" in src_s else ""
                    if not sid:
                        continue
                    mw_status = str(cr["status"] or "").upper()
                    t_row = conn.execute("SELECT id, domain, status, metadata_json FROM tensions WHERE id = ?", (sid,)).fetchone()
                    if t_row and t_row["status"] in ("OPEN", "ASSIGNED") and mw_status in ("PROVED", "REFUTED"):
                        verdict_norm = "PROVED_LEAN4" if mw_status == "PROVED" else "REFUTED"
                        t_status = "RESOLVED" if mw_status == "PROVED" else "REFUTED"
                        conn.execute(
                            "UPDATE tensions SET status = ?, resolved_at = ? WHERE id = ?",
                            (t_status, now, sid),
                        )
                        conn.execute(
                            "INSERT INTO test_verdicts(tension_id, organ, verdict, extracted_equation, summary, created_at) VALUES(?, 'mathwhiz', ?, ?, ?, ?)",
                            (
                                sid,
                                verdict_norm,
                                str(cr["statement"] or "")[:200],
                                f"MathWhiz Stage-8 {mw_status}: {str(cr['title'] or sid)} (tactic={str(cr['winning_tactic'] or '')[:60]})"[:320],
                                now,
                            ),
                        )
                        closed_claims += 1
                        try:
                            meta = json.loads(str(t_row["metadata_json"] or "{}"))
                        except Exception:
                            meta = {}
                        linked_eq = str(meta.get("equation_id") or "")
                        if linked_eq:
                            conn.execute(
                                "UPDATE equations SET status = ?, updated_at = ? WHERE id = ? AND status != 'CANON_AXIOM'",
                                ("LEAN4_PROVED" if mw_status == "PROVED" else "REFUTED", now, linked_eq),
                            )

                # 2. Ingest top PROVED formal theorems & bridges into Lawrence's Universe Knowledge Graph
                proved_rows = mw_conn.execute(
                    """
                    SELECT id, title, domain, track, statement, lean_target, winning_tactic, source
                    FROM stage8_queue
                    WHERE status = 'PROVED'
                    ORDER BY CASE WHEN source LIKE 'sciencebot:%' OR source LIKE 'stage8_bridge:%' OR track = 'math_physics' THEN 0 ELSE 1 END,
                             rowid DESC
                    LIMIT 30
                    """
                ).fetchall()
                for pr in proved_rows:
                    pid = _stable_id("mw_thm", str(pr["id"]))
                    dom = str(pr["domain"] or pr["track"] or "Formal Mathematics")[:80]
                    stmt_txt = str(pr["statement"] or pr["lean_target"] or pr["title"] or "").strip()
                    tactic_txt = str(pr["winning_tactic"] or "Lean 4").strip()
                    lhs_s, rhs_s = _extract_equation_pair(stmt_txt)
                    eq_txt = f"{lhs_s} = {rhs_s}" if (lhs_s and rhs_s) else ""
                    ex = conn.execute("SELECT id FROM principles WHERE id = ?", (pid,)).fetchone()
                    if not ex:
                        from lawrence_identity import format_bot_credit
                        mw_credit = format_bot_credit("MathWhiz")
                        summary_stmt = f"Lean 4 Verified (`{tactic_txt[:48]}`): {stmt_txt[:360]}"
                        conn.execute(
                            """
                            INSERT INTO principles(id, title, domain, source_bot, statement, equation, evidence_ref, confidence, novelty_score, created_at, updated_at, contributed_by)
                            VALUES(?, ?, ?, 'mathwhiz', ?, ?, ?, 0.95, 86, ?, ?, ?)
                            """,
                            (
                                pid,
                                f"Lean 4 Proof: {str(pr['title'] or pid)[:160]}",
                                dom,
                                summary_stmt,
                                eq_txt,
                                f"math_whiz.db:stage8:{pr['id']}",
                                now,
                                now,
                                mw_credit,
                            ),
                        )
                        added_principles += 1
                    if eq_txt:
                        saved = self._upsert_validated_equation(
                            conn,
                            eq_id=_stable_id("eq_mw_s8", f"{pr['id']}:{eq_txt}"),
                            name=str(pr["title"] or pid)[:160],
                            domain=dom,
                            lhs=lhs_s,
                            rhs=rhs_s,
                            status="LEAN4_PROVED",
                            source_ref=f"math_whiz.db:stage8:{pr['id']}",
                        )
                        if saved:
                            added_equations += 1
        except Exception:
            pass
        return {
            "closed_claims": closed_claims,
            "added_principles": added_principles,
            "added_equations": added_equations,
        }

    def _get_kv(self, conn: sqlite3.Connection, key: str, default: str = "") -> str:
        row = conn.execute("SELECT v FROM kv_meta WHERE k = ?", (key,)).fetchone()
        return str(row["v"]) if row else default

    def _set_kv(self, conn: sqlite3.Connection, key: str, val: str) -> None:
        conn.execute("INSERT OR REPLACE INTO kv_meta(k, v) VALUES(?, ?)", (key, str(val)))

    def _collect_domain_stats(self) -> Dict[str, Dict[str, float]]:
        stats: Dict[str, Dict[str, float]] = {}
        if not self.science_db.is_file():
            return stats
        try:
            with _open_ro_db(self.science_db) as sconn:
                rows = sconn.execute(
                    """
                    SELECT domain,
                           COUNT(*) AS tot,
                           SUM(CASE WHEN verified = 1 AND experiment_passed = 1 THEN 1 ELSE 0 END) AS ok,
                           AVG(CASE WHEN verified = 1 THEN novelty_score ELSE NULL END) AS avg_nov
                    FROM articles
                    WHERE (sciencebot_version LIKE 'sciencebot-mk4%'
                       OR sciencebot_version LIKE 'sciencebot-mk5%'
                       OR sciencebot_version LIKE 'sciencebot-mk6%')
                    GROUP BY domain
                    """
                ).fetchall()
            for r in rows:
                dom = str(r["domain"] or "General").strip() or "General"
                tot = max(1, int(r["tot"] or 0))
                ok = int(r["ok"] or 0)
                stats[dom] = {
                    "total": float(tot),
                    "verified": float(ok),
                    "pass_rate": ok / tot,
                    "fail_rate": (tot - ok) / tot,
                    "avg_novelty": float(r["avg_nov"] or 0.0),
                }
        except Exception:
            pass
        return stats

    def _ingest_science_article_rows(
        self,
        conn: sqlite3.Connection,
        art_rows: List[sqlite3.Row],
        *,
        now: str,
        tension_min_novelty: int = 60,
        max_new_tensions: int = 40,
    ) -> Tuple[int, int, int]:
        """Ingest verified ScienceBot rows into `principles`, `equations`, and bounded `tensions`."""
        existing_prin = {
            str(r["id"]): str(r["equation"] or "").strip()
            for r in conn.execute("SELECT id, equation FROM principles WHERE source_bot = 'sciencebot'").fetchall()
        }
        existing_ten = {
            str(r["id"]) for r in conn.execute("SELECT id FROM tensions WHERE source = 'sciencebot_sync'").fetchall()
        }
        added_principles = 0
        added_equations = 0
        added_tensions = 0

        for ar in art_rows:
            aid = str(ar["id"] or "")
            title = str(ar["title"] or "")
            pid = _stable_id("sci", aid or title)
            nov = int(ar["novelty_score"] or 0)
            is_uniq = bool(ar["is_unique"])
            conf = min(0.95, 0.5 + nov / 200.0 + (0.15 if is_uniq else 0.0))
            stmt = str(ar["insight"] or ar["hypothesis"] or title)[:500]
            dom_s = str(ar["domain"] or "Physics")
            ex_eq = existing_prin.get(pid)

            eq_txt = ""
            lhs_s, rhs_s = "", ""
            if ex_eq is None or not ex_eq:
                blob = f"{ar['hypothesis'] or ''}\n{ar['insight'] or ''}\n{ar['mini_experiment'] or ''}"
                if "=" in blob:
                    lhs_s, rhs_s = _extract_equation_pair(blob)
                    if lhs_s and rhs_s:
                        eq_txt = f"{lhs_s} = {rhs_s}"

            if ex_eq is None:
                from lawrence_identity import format_bot_credit
                ar_keys = ar.keys() if hasattr(ar, "keys") else ()
                ar_cb = str(ar["contributor_bot"] or "").strip() if "contributor_bot" in ar_keys else ""
                if not ar_cb:
                    ar_lw = str(ar["lawrence_name"] or "").strip() if "lawrence_name" in ar_keys else ""
                    ar_ver = str(ar["sciencebot_version"] or "").strip() if "sciencebot_version" in ar_keys else ""
                    ar_cb = format_bot_credit("ScienceBot", model_version=ar_ver, lawrence_name=ar_lw or None)
                conn.execute(
                    """
                    INSERT INTO principles(id, title, domain, source_bot, statement, equation, evidence_ref, confidence, novelty_score, created_at, updated_at, contributed_by)
                    VALUES(?, ?, ?, 'sciencebot', ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (pid, title[:180], dom_s, stmt, eq_txt, f"science.db:{aid}", conf, nov, now, now, ar_cb),
                )
                existing_prin[pid] = eq_txt
                added_principles += 1
            elif eq_txt and not ex_eq:
                conn.execute("UPDATE principles SET equation = ?, updated_at = ? WHERE id = ?", (eq_txt, now, pid))
                existing_prin[pid] = eq_txt

            if eq_txt:
                if self._upsert_validated_equation(
                    conn,
                    eq_id=_stable_id("eq_sci", f"{aid}:{eq_txt}"),
                    name=title[:160],
                    domain=dom_s,
                    lhs=lhs_s,
                    rhs=rhs_s,
                    status="DATA_TESTED",
                    source_ref=f"science.db:{aid}",
                ):
                    added_equations += 1

            if added_tensions < max_new_tensions and (nov >= tension_min_novelty or is_uniq) and str(ar["hypothesis"] or "").strip():
                tid = _stable_id("t_mw", aid or title)
                if tid not in existing_ten:
                    conn.execute(
                        """
                        INSERT INTO tensions(id, title, domain, target_bot, tension_type, question, hypothesis, priority, status, source, metadata_json, created_at)
                        VALUES(?, ?, ?, 'mathwhiz', 'unproven_law', ?, ?, ?, 'OPEN', 'sciencebot_sync', ?, ?)
                        """,
                        (
                            tid,
                            f"Formalize/Refute: {title[:120]}",
                            dom_s,
                            f"Test mathematical consistency & Lean 4 / symbolic reduction for: {str(ar['hypothesis'])[:320]}",
                            stmt[:260],
                            min(0.9, 0.55 + nov / 250.0),
                            json.dumps({"article_id": aid, "novelty_score": nov}),
                            now,
                        ),
                    )
                    existing_ten.add(tid)
                    added_tensions += 1

        return added_principles, added_equations, added_tensions

    def ingest_sciencebot_corpus(self, *, limit: int = 0) -> Dict[str, Any]:
        """Scan ALL verified ScienceBot articles across every version, backfill lawrence.db, and summarize what is proven."""
        now = _now_iso()
        if not self.science_db.is_file():
            return {"ok": False, "error": f"science.db not found at {self.science_db}", "total_verified": 0, "domains": []}

        lim_sql = f" LIMIT {int(limit)}" if int(limit or 0) > 0 else ""
        with _open_ro_db(self.science_db) as sconn:
            art_rows = sconn.execute(
                f"""
                SELECT id, title, domain, hypothesis, insight, mini_experiment, novelty_score, is_unique,
                       data_first, sciencebot_version, experiment_output, critic_takeaway, created_at
                FROM articles
                WHERE verified = 1 AND experiment_passed = 1
                  AND COALESCE(critic_takeaway, '') NOT LIKE '%[Demoted:%'
                ORDER BY novelty_score DESC, is_unique DESC, rowid DESC
                {lim_sql}
                """
            ).fetchall()

        domain_agg: Dict[str, Dict[str, Any]] = {}
        versions_count: Dict[str, int] = {}
        tot_data = 0
        tot_uniq = 0
        tot_conf = 0
        tot_null = 0

        for ar in art_rows:
            ver = str(ar["sciencebot_version"] or "legacy")
            versions_count[ver] = versions_count.get(ver, 0) + 1
            canon_dom, part_num, pillar = canonicalize_science_domain(str(ar["domain"] or ""), str(ar["title"] or ""))
            bucket = domain_agg.setdefault(canon_dom, {
                "domain": canon_dom,
                "part_num": part_num,
                "pillar": pillar,
                "verified_count": 0,
                "data_first_count": 0,
                "unique_count": 0,
                "confirmed_count": 0,
                "honest_null_count": 0,
                "max_novelty": 0,
                "top_highlights": [],
                "source_refs": [],
            })
            bucket["verified_count"] += 1
            nov = int(ar["novelty_score"] or 0)
            if nov > bucket["max_novelty"]:
                bucket["max_novelty"] = nov
            if ar["data_first"]:
                bucket["data_first_count"] += 1
                tot_data += 1
            if ar["is_unique"]:
                bucket["unique_count"] += 1
                tot_uniq += 1
            blob_ver = f"{ar['insight'] or ''}\n{ar['experiment_output'] or ''}".upper()
            is_null = "HONEST_NULL" in blob_ver or "NO SIGNIFICANT" in blob_ver or "NULL_CONFIRMED" in blob_ver
            is_conf = ("VERDICT=CONFIRMED" in blob_ver) or ("PASS" in blob_ver and not is_null and bool(ar["data_first"]))
            if is_null:
                bucket["honest_null_count"] += 1
                tot_null += 1
            elif is_conf:
                bucket["confirmed_count"] += 1
                tot_conf += 1

            aid = str(ar["id"] or "")
            if len(bucket["source_refs"]) < 6:
                bucket["source_refs"].append(_stable_id("sci", aid or str(ar["title"] or "")))
            if len(bucket["top_highlights"]) < 5:
                bucket["top_highlights"].append({
                    "id": aid,
                    "title": str(ar["title"] or "")[:120],
                    "novelty": nov,
                    "data_first": bool(ar["data_first"]),
                    "insight": str(ar["insight"] or ar["hypothesis"] or "")[:200],
                })

        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                added_p, added_eq, added_t = self._ingest_science_article_rows(
                    conn,
                    art_rows,
                    now=now,
                    tension_min_novelty=75,
                    max_new_tensions=20,
                )
                domains_sorted = sorted(domain_agg.values(), key=lambda d: -d["verified_count"])
                all_eqs = conn.execute(
                    "SELECT id, name, domain, lhs_expr, rhs_expr, vars_json, status FROM equations WHERE status IN ('DATA_TESTED','CANON_AXIOM','KNOWN_LAW','LEAN4_PROVED') ORDER BY updated_at DESC"
                ).fetchall()
                for dom_entry in domains_sorted:
                    dom_eqs: List[Dict[str, str]] = []
                    for er in all_eqs:
                        cdom, _, _ = canonicalize_science_domain(str(er["domain"] or ""), str(er["name"] or ""))
                        if cdom == dom_entry["domain"] and len(dom_eqs) < 4:
                            dom_eqs.append({
                                "id": str(er["id"]),
                                "name": str(er["name"])[:100],
                                "lhs": str(er["lhs_expr"]),
                                "rhs": str(er["rhs_expr"]),
                                "status": str(er["status"]),
                            })
                            if str(er["id"]) not in dom_entry["source_refs"]:
                                dom_entry["source_refs"].append(str(er["id"]))
                    dom_entry["sample_equations"] = dom_eqs

                digest = {
                    "ok": True,
                    "scanned_at": now,
                    "total_verified": len(art_rows),
                    "data_first_count": tot_data,
                    "unique_count": tot_uniq,
                    "confirmed_count": tot_conf,
                    "honest_null_count": tot_null,
                    "added_principles": added_p,
                    "added_equations": added_eq,
                    "added_tensions": added_t,
                    "versions": versions_count,
                    "domain_count": len(domains_sorted),
                    "domains": domains_sorted,
                }
                self._set_kv(conn, "sciencebot_corpus_digest_json", json.dumps(digest, ensure_ascii=False))
                self._set_kv(conn, "sciencebot_corpus_digest_at", now)
                if not self._get_kv(conn, "advisor_last_summary", ""):
                    top3 = ", ".join(f"{d['domain']} ({d['verified_count']})" for d in domains_sorted[:3])
                    self._set_kv(
                        conn,
                        "advisor_last_summary",
                        f"Digested {len(art_rows)} verified ScienceBot results ({tot_data} empirical catalog runs, "
                        f"{tot_conf} confirmed signals, {tot_null} honest nulls) across {len(domains_sorted)} domains: {top3}.",
                    )
                conn.commit()
        return digest

    def sync_world_model(self, mathwhiz_live: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Ingest recent verified discoveries, failures, MathWhiz proofs, and CodeBot capabilities."""
        now = _now_iso()
        added_principles = 0
        added_tensions = 0
        added_hyps = 0
        domain_stats = self._collect_domain_stats()

        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                # 1. Ingest top ScienceBot findings -> Principles & Unproven-Law Tensions
                if self.science_db.is_file():
                    try:
                        with _open_ro_db(self.science_db) as sconn:
                            art_rows = sconn.execute(
                                """
                                SELECT id, title, domain, hypothesis, insight, mini_experiment, novelty_score, is_unique, experiment_output, created_at
                                FROM articles
                                WHERE verified = 1 AND experiment_passed = 1
                                  AND COALESCE(critic_takeaway, '') NOT LIKE '%[Demoted:%'
                                  AND (sciencebot_version LIKE 'sciencebot-mk4%'
                                    OR sciencebot_version LIKE 'sciencebot-mk5%'
                                    OR sciencebot_version LIKE 'sciencebot-mk6%')
                                ORDER BY rowid DESC LIMIT 40
                                """
                            ).fetchall()
                        ap, _, at = self._ingest_science_article_rows(conn, art_rows, now=now)
                        added_principles += ap
                        added_tensions += at
                    except Exception:
                        pass

                # 2. Ingest publishable reproducible drafts -> high-confidence Principles
                if self.publish_index.is_file():
                    try:
                        drafts = json.loads(self.publish_index.read_text(encoding="utf-8", errors="ignore"))
                        for dr in (drafts if isinstance(drafts, list) else [])[-15:]:
                            if not isinstance(dr, dict) or not dr.get("reproducible"):
                                continue
                            pid = _stable_id("pub", str(dr.get("id") or dr.get("title")))
                            if not conn.execute("SELECT id FROM principles WHERE id = ?", (pid,)).fetchone():
                                from lawrence_identity import format_bot_credit
                                dr_cb = str(dr.get("contributor_bot") or "").strip() or format_bot_credit(
                                    "ScienceBot",
                                    model_version=str(dr.get("sciencebot_version") or ""),
                                    lawrence_name=str(dr.get("lawrence_name") or "") or None,
                                )
                                conn.execute(
                                    """
                                    INSERT INTO principles(id, title, domain, source_bot, statement, equation, evidence_ref, confidence, novelty_score, created_at, updated_at, contributed_by)
                                    VALUES(?, ?, ?, 'sciencebot', ?, '', ?, 0.9, ?, ?, ?, ?)
                                    """,
                                    (
                                        pid,
                                        str(dr.get("title") or "Reproducible Draft")[:180],
                                        str(dr.get("domain") or "Physics"),
                                        f"Reproducible paper draft ({dr.get('literature_status', 'CANDIDATE')}, overlap={dr.get('max_lit_overlap', 0)})",
                                        str(dr.get("reproduce_path") or dr.get("paper_path") or ""),
                                        int(dr.get("novelty_score") or 75),
                                        now,
                                        now,
                                        dr_cb,
                                    ),
                                )
                                added_principles += 1
                    except Exception:
                        pass

                # 3. Ingest MathWhiz milestone summary if online
                if isinstance(mathwhiz_live, dict) and mathwhiz_live.get("online"):
                    proved = int(mathwhiz_live.get("theorems_proved") or 0)
                    lean4 = int(mathwhiz_live.get("lean4_verified") or 0)
                    open_f = int(mathwhiz_live.get("open_frontier_proved") or 0)
                    s8_q = ((mathwhiz_live.get("engine") or {}).get("stage8_queue") or {}).get("queued", 0)
                    pid = "mw_live_summary"
                    stmt = f"Proved {proved} theorems ({lean4} Lean 4 verified, {open_f} open frontier proved); Stage 8 queue={s8_q}."
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO principles(id, title, domain, source_bot, statement, equation, evidence_ref, confidence, novelty_score, created_at, updated_at)
                        VALUES(?, 'MathWhiz Formal Theorem & Lean 4 Engine', 'Formal Mathematics', 'mathwhiz', ?, '', 'http://127.0.0.1:8765/api/status', 0.95, 85, ?, ?)
                        """,
                        (pid, stmt, now, now),
                    )

                # 4. Detect low-pass domains -> CodeBot bottleneck tensions & self-improvement hypotheses
                for dom, st in domain_stats.items():
                    if st["total"] >= 10 and st["pass_rate"] < 0.45:
                        tid = _stable_id("t_cb", dom)
                        if not conn.execute("SELECT id FROM tensions WHERE id = ?", (tid,)).fetchone():
                            conn.execute(
                                """
                                INSERT INTO tensions(id, title, domain, target_bot, tension_type, question, hypothesis, priority, status, source, metadata_json, created_at)
                                VALUES(?, ?, ?, 'codebot', 'solver_bottleneck', ?, ?, 0.72, 'OPEN', 'failure_cluster', ?, ?)
                                """,
                                (
                                    tid,
                                    f"Lift {dom} Solver Reliability ({round(st['pass_rate']*100,1)}%)",
                                    dom,
                                    f"Forge verified numeric helper in codebot_tools/ for recurring {dom} failures.",
                                    f"Domain hit rate is {round(st['pass_rate']*100,1)}% across {int(st['total'])} runs.",
                                    json.dumps(st),
                                    now,
                                ),
                            )
                            added_tensions += 1
                        hid = _stable_id("mh_cb", dom)
                        if not conn.execute("SELECT id FROM meta_hypotheses WHERE id = ?", (hid,)).fetchone():
                            conn.execute(
                                """
                                INSERT INTO meta_hypotheses(id, title, observation, hypothesis, action_bot, action_summary, domain, metric_name, baseline_value, baseline_samples, eval_window, status, created_at)
                                VALUES(?, ?, ?, ?, 'codebot', 'Pending CodeBot helper tool', ?, 'domain_pass_rate', ?, ?, 10, 'PROPOSED', ?)
                                """,
                                (
                                    hid,
                                    f"Toolsmith Lift Hypothesis ({dom})",
                                    f"{dom} pass rate is {round(st['pass_rate']*100,1)}% over {int(st['total'])} runs.",
                                    f"Providing a tested helper module in codebot_tools/ for {dom} will raise pass rate by >=5%.",
                                    dom,
                                    round(st["pass_rate"], 4),
                                    int(st["total"]),
                                    now,
                                ),
                            )
                            added_hyps += 1

                mw_verdicts = self._ingest_mathwhiz_claim_verdicts(conn)
                mw_db_sync = self._ingest_mathwhiz_db_theorems(conn)
                added_principles += int(mw_db_sync.get("added_principles") or 0)

                # 5. Recycle stale ASSIGNED mathwhiz/codebot tensions (>4h old) & feed unproved DATA_TESTED equations to MathWhiz
                cutoff_4h = (datetime.now(timezone.utc) - timedelta(hours=4)).isoformat()
                conn.execute(
                    """
                    UPDATE tensions
                    SET status = 'OPEN'
                    WHERE status = 'ASSIGNED'
                      AND target_bot IN ('mathwhiz', 'codebot')
                      AND attempts < 3
                      AND coalesce(assigned_at, '') != ''
                      AND assigned_at < ?
                    """,
                    (cutoff_4h,),
                )
                open_mw_cnt = int(
                    conn.execute("SELECT COUNT(*) FROM tensions WHERE status = 'OPEN' AND target_bot = 'mathwhiz'").fetchone()[0]
                )
                if open_mw_cnt < 8:
                    eq_for_mw = conn.execute(
                        """
                        SELECT id, name, domain, lhs_expr, rhs_expr, regime
                        FROM equations
                        WHERE status = 'DATA_TESTED'
                          AND upper(trim(lhs_expr)) NOT IN ('SEC1_OUT', 'SEC2_OUT', 'VERDICT', 'AUX')
                          AND upper(trim(rhs_expr)) NOT IN ('HONEST_NULL', 'CONFIRMED', 'FALSIFIED')
                        ORDER BY updated_at DESC LIMIT 12
                        """
                    ).fetchall()
                    for eqr in eq_for_mw:
                        if open_mw_cnt >= 8:
                            break
                        eq_id_m = str(eqr["id"] or "")
                        tid_m = _stable_id("t_mw_eq", eq_id_m)
                        if conn.execute("SELECT 1 FROM tensions WHERE id = ?", (tid_m,)).fetchone():
                            continue
                        eq_stmt = f"{eqr['lhs_expr']} = {eqr['rhs_expr']}"
                        conn.execute(
                            """
                            INSERT INTO tensions(id, title, domain, target_bot, tension_type, question, hypothesis, priority, status, source, metadata_json, created_at)
                            VALUES(?, ?, ?, 'mathwhiz', 'unproven_law', ?, ?, 0.84, 'OPEN', 'rosetta_formalize', ?, ?)
                            """,
                            (
                                tid_m,
                                f"Formalize/Derive: {str(eqr['name'])[:120]}",
                                str(eqr["domain"] or "Mathematical Physics"),
                                f"Prove dimensional & algebraic invariance or Lean 4 bounds for empirical relation `{eq_stmt}`.",
                                f"Verified empirical law ({eq_stmt}) generalizes symbolically under {str(eqr['regime'] or 'physical assumptions')[:140]}.",
                                json.dumps({"equation_id": eq_id_m}),
                                now,
                            ),
                        )
                        added_tensions += 1
                        open_mw_cnt += 1

                self._set_kv(conn, "last_sync_ts", str(time.time()))

        return {
            "added_principles": added_principles,
            "added_tensions": added_tensions,
            "added_meta_hypotheses": added_hyps,
            "mathwhiz_verdicts": mw_verdicts,
            "mathwhiz_db_closed": int(mw_db_sync.get("closed_claims") or 0),
            "mathwhiz_db_equations": int(mw_db_sync.get("added_equations") or 0),
            "domains_tracked": len(domain_stats),
        }

    def record_organ_verdict(
        self,
        *,
        tension_id: str,
        organ: str,
        verdict: str,
        extracted_equation: str = "",
        summary: str = "",
        empirical_score: float = 0.0,
        bic_delta: float = 0.0,
        vars_units: Optional[Mapping[str, str]] = None,
        verified: bool = False,
        domain: str = "",
        title: str = "",
        source_ref: str = "",
    ) -> Dict[str, Any]:
        """Close the loop when ScienceBot, MathWhiz, or CodeBot finishes a Lawrence tension."""
        tid = (tension_id or "").strip()
        if not tid:
            return {"ok": False, "error": "tension_id required"}
        norm_v = (verdict or "INCONCLUSIVE").strip().upper()
        now = _now_iso()
        eq_saved = False
        eq_error = ""
        new_status = "OPEN"
        if norm_v in ("CONFIRMED", "REFINED", "PROVED_LEAN4", "SYMPY_VERIFIED", "RESOLVED", "PASS"):
            new_status = "RESOLVED"
        elif norm_v in ("FALSIFIED", "FALSIFIED_NULL", "FALSIFIED_HONEST_NULL", "REFUTED", "COUNTEREXAMPLE"):
            new_status = "REFUTED"

        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                t_row = conn.execute("SELECT id, title, domain, source, metadata_json FROM tensions WHERE id = ?", (tid,)).fetchone()
                dom = domain or (str(t_row["domain"]) if t_row else "Mathematical Physics")
                t_title = title or (str(t_row["title"]) if t_row else tid)
                t_src = str(t_row["source"] or "") if t_row else ""
                conn.execute(
                    """
                    INSERT INTO test_verdicts(tension_id, organ, verdict, extracted_equation, bic_delta, empirical_score, summary, created_at)
                    VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (tid, organ[:24], norm_v[:32], extracted_equation[:220], float(bic_delta), float(empirical_score), summary[:500], now),
                )
                if t_row:
                    conn.execute(
                        "UPDATE tensions SET status = ?, resolved_at = CASE WHEN ? IN ('RESOLVED','REFUTED') THEN ? ELSE resolved_at END WHERE id = ?",
                        (new_status, new_status, now, tid),
                    )
                    # Also update linked canon conjecture equation if metadata references equation_id
                    try:
                        meta = json.loads(str(t_row["metadata_json"] or "{}"))
                    except Exception:
                        meta = {}
                    linked_eq = str(meta.get("equation_id") or "")
                    if linked_eq and new_status in ("RESOLVED", "REFUTED"):
                        target_eq_st = (
                            "LEAN4_PROVED" if norm_v == "PROVED_LEAN4" else (
                                "REFUTED" if new_status == "REFUTED" else (
                                    "DISCOVERY_CANDIDATE" if (verified and bic_delta <= -6.0) else "DATA_TESTED"
                                )
                            )
                        )
                        conn.execute(
                            "UPDATE equations SET status = ?, bic_delta = ?, updated_at = ? WHERE id = ? AND status != 'CANON_AXIOM'",
                            (target_eq_st, float(bic_delta), now, linked_eq),
                        )
                if organ == "codebot" and new_status == "RESOLVED" and dom:
                    conn.execute(
                        "UPDATE meta_hypotheses SET status = 'TESTING', action_summary = ? WHERE domain = ? AND status = 'PROPOSED'",
                        (f"CodeBot promoted fix: {summary[:140]}", dom),
                    )

                lhs_s, rhs_s = ("", "")
                if "=" in (extracted_equation or ""):
                    lhs_s, rhs_s = [x.strip() for x in extracted_equation.split("=", 1)]
                elif summary:
                    lhs_s, rhs_s = _extract_equation_pair(summary)
                if lhs_s and rhs_s:
                    val = validate_equation_candidate(lhs_s, rhs_s, vars_units)
                    if val.get("valid"):
                        eq_st = (
                            "LEAN4_PROVED" if norm_v == "PROVED_LEAN4" else (
                                "REFUTED" if new_status == "REFUTED" else (
                                    "DISCOVERY_CANDIDATE" if (verified and bic_delta <= -6.0) else (
                                        "DATA_TESTED" if new_status == "RESOLVED" else "CONJECTURE"
                                    )
                                )
                            )
                        )
                        eq_saved = self._upsert_validated_equation(
                            conn,
                            eq_id=_stable_id("eq_v", f"{tid}:{lhs_s}={rhs_s}"),
                            name=t_title[:160],
                            domain=dom,
                            lhs=lhs_s,
                            rhs=rhs_s,
                            status=eq_st,
                            vars_units=vars_units,
                            bic_delta=float(bic_delta),
                            source_ref=source_ref or f"{organ}:{tid}",
                        )
                    else:
                        eq_error = "; ".join(val.get("errors") or [])[:180]

                if new_status in ("RESOLVED", "REFUTED") and is_spacetime_topic(dom, t_title, "", t_src):
                    open_sb = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM tensions WHERE status = 'OPEN' AND target_bot = 'sciencebot'"
                        ).fetchone()[0]
                    )
                    if open_sb < 3:
                        generate_spacetime_followups(conn, limit=2, use_llm=False)

        learn_res = self.evaluate_open_episodes_and_hypotheses()
        return {
            "ok": True,
            "tension_id": tid,
            "tension_status": new_status,
            "equation_saved": eq_saved,
            "equation_error": eq_error,
            "learn": learn_res,
        }

    def teach_lawrence(
        self,
        *,
        name: str,
        domain: str = "Gravitational-Wave Astrophysics",
        lhs: str = "",
        rhs: str = "",
        vars_units: Optional[Mapping[str, str]] = None,
        regime: str = "",
        intuition: str = "",
        pillar: Optional[str] = None,
        target_bot: str = "sciencebot",
        mark_canonical: bool = False,
    ) -> Dict[str, Any]:
        """Teach Lawrence an equation, physical intuition, or relation directly into his Knowledge Graph."""
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("name or intuition is required")
        pil = pillar if pillar in FRONTIER_DEFINITIONS else _infer_pillar(domain)
        bot = target_bot if target_bot in BOT_TARGETS else "sciencebot"
        lhs_s, rhs_s = (lhs or "").strip(), (rhs or "").strip()
        if not (lhs_s and rhs_s) and intuition:
            lhs_s, rhs_s = _extract_equation_pair(intuition)
        if lhs_s and rhs_s:
            val = validate_equation_candidate(lhs_s, rhs_s, vars_units)
            if not val.get("valid"):
                return {"ok": False, "rejected": True, "errors": val.get("errors") or ["Invalid equation"]}

        now = _now_iso()
        eq_id = _stable_id("taught", f"{clean_name}:{lhs_s}={rhs_s}") if (lhs_s and rhs_s) else ""
        tid = _stable_id("teach_t", f"{clean_name}:{time.time()}")
        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                if eq_id:
                    self._upsert_validated_equation(
                        conn,
                        eq_id=eq_id,
                        name=clean_name[:160],
                        domain=domain[:96],
                        lhs=lhs_s,
                        rhs=rhs_s,
                        status="KNOWN_LAW" if mark_canonical else "CONJECTURE",
                        vars_units=vars_units,
                        regime=regime or intuition[:240],
                        source_ref="user_taught",
                        pillar=pil,
                    )
                q_txt = (
                    f"Test taught relation `{lhs_s} = {rhs_s}` ({regime or domain}): {intuition or clean_name}"
                    if eq_id
                    else f"Investigate taught concept `{clean_name}`: {intuition or clean_name}"
                )
                conn.execute(
                    """
                    INSERT INTO tensions(id, title, domain, target_bot, tension_type, question, hypothesis, priority, status, source, metadata_json, created_at)
                    VALUES(?, ?, ?, ?, 'user_idea', ?, ?, 0.96, 'OPEN', 'user_taught', ?, ?)
                    """,
                    (
                        tid,
                        f"Test Taught Relation: {clean_name[:110]}",
                        domain[:96],
                        bot,
                        q_txt[:1000],
                        (intuition or f"{lhs_s} = {rhs_s}")[:400],
                        json.dumps({"equation_id": eq_id, "pillar": pil, "user_taught": True}),
                        now,
                    ),
                )
        return {
            "ok": True,
            "equation_id": eq_id or None,
            "tension_id": tid,
            "pillar": pil,
            "target_bot": bot,
        }

    def _propose_bridge_with_llm(self, eq_a: Mapping[str, Any], eq_b: Mapping[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
        """Use ScienceBot (with SymPy error-feedback repair) + OpenRouter fallback to propose a bridge equation."""
        base_prompt = (
            "You are Lawrence, a theoretical physicist & mathematician building Project Rosetta.\n"
            "Propose ONE falsifiable candidate equation that mathematically bridges or connects these two laws/anomalies:\n"
            f"Equation A [{eq_a['pillar']} · {eq_a['name']}]: {eq_a['lhs_expr']} = {eq_a['rhs_expr']} "
            f"(vars={eq_a.get('vars_json', '{}')}, regime={eq_a.get('regime', '')})\n"
            f"Equation B [{eq_b['pillar']} · {eq_b['name']}]: {eq_b['lhs_expr']} = {eq_b['rhs_expr']} "
            f"(vars={eq_b.get('vars_json', '{}')}, regime={eq_b.get('regime', '')})\n\n"
            "Return STRICT valid JSON only with keys:\n"
            '{"bridge_name":"...", "lhs":"...", "rhs":"...", '
            '"vars_units":{"sym":"SI unit (e.g. m, kg, s, J, W, K, J/K, m/s, s^-1, m^3/(kg*s^2), 1)"}, '
            '"relation":"BRIDGES|EXTENDS|CONTRADICTS", "regime":"...", '
            '"limit_var":"", "limit_expected":"", '
            '"target_bot":"sciencebot|mathwhiz|codebot", '
            '"test_question":"concrete test on GWTC/GWOSC/Pantheon+ or Lean 4 bound", '
            '"hypothesis":"..."}\n'
            "Use clean SymPy syntax (*, **, sqrt, log, pi). Explicitly verify SI exponents [L, M, T, Theta] match identically across LHS = RHS."
        )
        ollama_model = os.getenv("SCIENCEBOT_VERSION_NAME") or os.getenv("HEAVY_MODEL") or "sciencebot-mk5-8b"

        def _is_valid_prop(obj: Optional[Dict[str, Any]]) -> Tuple[bool, str]:
            if not obj or not obj.get("lhs") or not obj.get("rhs"):
                return False, "Missing lhs/rhs"
            l_s = str(obj["lhs"]).strip()
            r_s = str(obj["rhs"]).strip()
            if (l_s == str(eq_a["lhs_expr"]).strip() and r_s == str(eq_a["rhs_expr"]).strip()) or (
                l_s == str(eq_b["lhs_expr"]).strip() and r_s == str(eq_b["rhs_expr"]).strip()
            ):
                return False, "Proposed formula merely repeated Equation A or B verbatim without bridging"
            vu = obj.get("vars_units") if isinstance(obj.get("vars_units"), dict) else {}
            v = validate_equation_candidate(l_s, r_s, vu, require_all_units=True)
            if v.get("valid") and v.get("dims_checked"):
                return True, ""
            return False, "; ".join(v.get("errors") or ["Missing or unknown SI units in vars_units"])[:180]

        def _ask_ollama(p_txt: str) -> Optional[Dict[str, Any]]:
            try:
                req = urllib.request.Request(
                    "http://127.0.0.1:11434/api/chat",
                    data=json.dumps({
                        "model": ollama_model,
                        "messages": [{"role": "user", "content": p_txt}],
                        "stream": False,
                        "think": False,
                        "options": {"num_predict": 650, "temperature": 0.25},
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                ollama_timeout_s = max(12, int(os.getenv("LAWRENCE_BRIDGE_OLLAMA_TIMEOUT_S", "60") or "60"))
                with urllib.request.urlopen(req, timeout=ollama_timeout_s) as r:
                    body = json.loads(r.read().decode("utf-8", errors="ignore"))
                raw = str(((body.get("message") or {}).get("content")) or "").strip()
                return _extract_json_payload(raw)
            except Exception:
                return None

        last_prop: Optional[Dict[str, Any]] = None
        last_src = ""
        err_hint = ""
        first = _ask_ollama(base_prompt)
        if first and first.get("lhs") and first.get("rhs"):
            last_prop, last_src = first, f"ollama:{ollama_model}"
            ok, err_hint = _is_valid_prop(first)
            if ok:
                return first, last_src
            repair_prompt = (
                f"{base_prompt}\n\n"
                f"PREVIOUS CANDIDATE FAILED SYMPY UNIT CHECK (`{first.get('lhs')} = {first.get('rhs')}`): {err_hint}.\n"
                "Fix the exponents or fundamental constants (G, c, hbar, k_B) so LHS and RHS have identical SI dimensions. Return STRICT JSON."
            )
            repaired = _ask_ollama(repair_prompt)
            if repaired and repaired.get("lhs") and repaired.get("rhs"):
                last_prop, last_src = repaired, f"ollama:{ollama_model}"
                ok2, err_hint = _is_valid_prop(repaired)
                if ok2:
                    return repaired, last_src

        key = _load_openrouter_key()
        if key:
            or_prompt = base_prompt + (f"\nAvoid this unit mismatch: {err_hint}" if err_hint else "")
            pref = os.getenv("LAWRENCE_ADVISOR_MODEL", "nvidia/nemotron-3.5-super-vl:free").strip() or "nvidia/nemotron-3.5-super-vl:free"
            for cand in (pref, "nvidia/nemotron-3.5-lightning:free"):
                try:
                    req = urllib.request.Request(
                        "https://openrouter.ai/api/v1/chat/completions",
                        data=json.dumps({
                            "model": cand,
                            "messages": [{"role": "user", "content": or_prompt}],
                            "max_tokens": 900,
                            "temperature": 0.25,
                            "reasoning": {"enabled": False},
                        }).encode("utf-8"),
                        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=14) as r:
                        body = json.loads(r.read().decode("utf-8", errors="ignore"))
                    msg = (body.get("choices") or [{}])[0].get("message") or {}
                    parsed = _extract_json_payload(str(msg.get("content") or "")) or _extract_json_payload(str(msg.get("reasoning") or ""))
                    if parsed and parsed.get("lhs") and parsed.get("rhs"):
                        last_prop, last_src = parsed, str(body.get("model") or cand)
                        ok3, _ = _is_valid_prop(parsed)
                        if ok3:
                            return parsed, last_src
                except Exception:
                    continue
        return last_prop, last_src

    def synthesize_gap_conjecture(self, *, use_llm: bool = False) -> Dict[str, Any]:
        """Synthesize a novel cross-frontier gap equation (with SymPy/SI validation) or queue an open graph bridge."""
        pair_a: Optional[Dict[str, Any]] = None
        pair_b: Optional[Dict[str, Any]] = None
        if use_llm:
            with self._lock:
                with _open_lawrence_db(self.db_path) as conn:
                    cand_pair = conn.execute(
                        """
                        SELECT a.id AS a_id, a.name AS a_name, a.domain AS a_domain, a.pillar AS a_pillar,
                               a.lhs_expr AS a_lhs, a.rhs_expr AS a_rhs, a.vars_json AS a_vars, a.regime AS a_regime,
                               b.id AS b_id, b.name AS b_name, b.domain AS b_domain, b.pillar AS b_pillar,
                               b.lhs_expr AS b_lhs, b.rhs_expr AS b_rhs, b.vars_json AS b_vars, b.regime AS b_regime
                        FROM equations a
                        JOIN equations b ON a.id < b.id AND a.pillar != b.pillar
                        WHERE a.status != 'REFUTED' AND b.status != 'REFUTED'
                          AND NOT EXISTS (
                              SELECT 1 FROM equation_edges e
                              WHERE (e.src_eq_id = a.id AND e.dst_eq_id = b.id)
                                 OR (e.src_eq_id = b.id AND e.dst_eq_id = a.id)
                          )
                        ORDER BY CASE WHEN a.status IN ('DATA_TESTED','CONJECTURE') OR b.status IN ('DATA_TESTED','CONJECTURE') THEN 0 ELSE 1 END, RANDOM()
                        LIMIT 1
                        """
                    ).fetchone()
                    if cand_pair:
                        pair_a = {
                            "id": cand_pair["a_id"], "name": cand_pair["a_name"], "domain": cand_pair["a_domain"],
                            "pillar": cand_pair["a_pillar"], "lhs_expr": cand_pair["a_lhs"], "rhs_expr": cand_pair["a_rhs"],
                            "vars_json": cand_pair["a_vars"], "regime": cand_pair["a_regime"],
                        }
                        pair_b = {
                            "id": cand_pair["b_id"], "name": cand_pair["b_name"], "domain": cand_pair["b_domain"],
                            "pillar": cand_pair["b_pillar"], "lhs_expr": cand_pair["b_lhs"], "rhs_expr": cand_pair["b_rhs"],
                            "vars_json": cand_pair["b_vars"], "regime": cand_pair["b_regime"],
                        }

        rejected_reason = ""
        if use_llm and pair_a and pair_b:
            prop, used_model = self._propose_bridge_with_llm(pair_a, pair_b)
            if prop:
                lhs = str(prop.get("lhs") or "").strip()
                rhs = str(prop.get("rhs") or "").strip()
                vars_u = prop.get("vars_units") if isinstance(prop.get("vars_units"), dict) else {}
                lim_checks = None
                if prop.get("limit_var") and prop.get("limit_expected"):
                    lim_checks = [{"var": str(prop["limit_var"]), "val": 0, "expected_rhs": str(prop["limit_expected"])}]
                val = validate_equation_candidate(lhs, rhs, vars_u, limit_checks=lim_checks, require_all_units=True)
                is_clone = (
                    (lhs == str(pair_a["lhs_expr"]).strip() and rhs == str(pair_a["rhs_expr"]).strip())
                    or (lhs == str(pair_b["lhs_expr"]).strip() and rhs == str(pair_b["rhs_expr"]).strip())
                )
                if val.get("valid") and val.get("dims_checked") and not is_clone:
                    b_name = str(prop.get("bridge_name") or f"Bridge: {pair_a['name'][:40]} <-> {pair_b['name'][:40]}")[:140]
                    pil_a = str(pair_a["pillar"] or "frontier_a")
                    dom_a = str(pair_a["domain"] or "Mathematical Physics")
                    rel = str(prop.get("relation") or "BRIDGES").upper()
                    if rel not in ("BRIDGES", "EXTENDS", "CONTRADICTS"):
                        rel = "BRIDGES"
                    bot = str(prop.get("target_bot") or "sciencebot").lower()
                    if bot not in BOT_TARGETS:
                        bot = "sciencebot"
                    eq_id = _stable_id("gen_eq", f"{pair_a['id']}:{pair_b['id']}:{lhs}={rhs}")
                    tid = _stable_id("gen_t", eq_id)
                    now = _now_iso()
                    with self._lock:
                        with _open_lawrence_db(self.db_path) as conn:
                            saved = self._upsert_validated_equation(
                                conn,
                                eq_id=eq_id,
                                name=b_name,
                                domain=dom_a,
                                lhs=lhs,
                                rhs=rhs,
                                status="CONJECTURE",
                                vars_units=vars_u,
                                regime=str(prop.get("regime") or f"Bridges {pair_a['pillar']} & {pair_b['pillar']}"),
                                source_ref=f"gap_finder:{used_model}",
                                pillar=pil_a,
                            )
                            if saved:
                                e1 = _stable_id("edge", f"{eq_id}:{rel}:{pair_a['id']}")
                                e2 = _stable_id("edge", f"{eq_id}:BRIDGES:{pair_b['id']}")
                                conn.execute(
                                    "INSERT OR IGNORE INTO equation_edges(id, src_eq_id, dst_eq_id, relation, note, created_at) VALUES(?, ?, ?, ?, ?, ?)",
                                    (e1, eq_id, pair_a["id"], rel, f"Generated bridge to {pair_a['name']}", now),
                                )
                                conn.execute(
                                    "INSERT OR IGNORE INTO equation_edges(id, src_eq_id, dst_eq_id, relation, note, created_at) VALUES(?, ?, ?, 'BRIDGES', ?, ?)",
                                    (e2, eq_id, pair_b["id"], f"Cross-frontier link to {pair_b['name']}", now),
                                )
                                q = str(prop.get("test_question") or f"Test `{lhs} = {rhs}` bridging {pair_a['name']} and {pair_b['name']}.").strip()
                                hyp = str(prop.get("hypothesis") or f"Proposed equation `{lhs} = {rhs}` connects {pil_a} and {pair_b['pillar']}.").strip()
                                conn.execute(
                                    """
                                    INSERT OR REPLACE INTO tensions(id, title, domain, target_bot, tension_type, question, hypothesis, priority, status, source, metadata_json, created_at)
                                    VALUES(?, ?, ?, ?, 'frontier_conjecture', ?, ?, 0.91, 'OPEN', 'rosetta_gap_finder', ?, ?)
                                    """,
                                    (
                                        tid,
                                        f"Rosetta Generative Bridge: {b_name[:120]}",
                                        dom_a,
                                        bot,
                                        q[:1000],
                                        hyp[:500],
                                        json.dumps({"equation_id": eq_id, "dst_eq_id": pair_b["id"], "pillar": pil_a, "cross_pillar": True, "generated": True}),
                                        now,
                                    ),
                                )
                                return {
                                    "ok": True,
                                    "generated": True,
                                    "bridge_id": eq_id,
                                    "equation": f"{lhs} = {rhs}",
                                    "dims_checked": True,
                                    "model": used_model,
                                    "tension_id": tid,
                                    "title": f"Rosetta Generative Bridge: {b_name}",
                                    "pillar": pil_a,
                                    "cross_pillar": True,
                                    "target_bot": bot,
                                }
                else:
                    rejected_reason = "; ".join(val.get("errors") or ["Missing unit annotations for generated formula"])[:180]

        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                c_edge = conn.execute(
                    """
                    SELECT e.id AS edge_id, e.src_eq_id, e.dst_eq_id, e.relation, e.note,
                           s.name AS s_name, s.domain AS s_domain, s.pillar AS s_pillar, s.lhs_expr AS s_lhs, s.rhs_expr AS s_rhs,
                           d.name AS d_name, d.domain AS d_domain, d.pillar AS d_pillar, d.lhs_expr AS d_lhs, d.rhs_expr AS d_rhs
                    FROM equation_edges e
                    JOIN equations s ON s.id = e.src_eq_id
                    JOIN equations d ON d.id = e.dst_eq_id
                    WHERE e.relation IN ('CONTRADICTS', 'BRIDGES', 'EXTENDS')
                    ORDER BY CASE WHEN s.pillar != d.pillar THEN 0 WHEN e.relation = 'CONTRADICTS' THEN 1 ELSE 2 END, RANDOM()
                    LIMIT 1
                    """
                ).fetchone()
                if not c_edge:
                    return {"ok": False, "reason": "No equation graph edges yet", "rejected_candidate": rejected_reason}

                pair_title = f"Rosetta Bridge: {str(c_edge['s_name'])[:55]} <-> {str(c_edge['d_name'])[:55]}"
                tid = _stable_id("gap", f"{c_edge['src_eq_id']}:{c_edge['dst_eq_id']}")
                ex = conn.execute("SELECT id, status FROM tensions WHERE id = ?", (tid,)).fetchone()
                if ex and ex["status"] in ("OPEN", "ASSIGNED"):
                    return {"ok": True, "generated": False, "already_open": True, "tension_id": tid, "title": pair_title, "rejected_candidate": rejected_reason}

                pil_s = str(c_edge["s_pillar"] or "frontier_a")
                pil_d = str(c_edge["d_pillar"] or "frontier_a")
                is_cross = pil_s != pil_d
                bot = "mathwhiz" if pil_s == "frontier_c" else "sciencebot"
                q = (
                    f"Resolve {c_edge['relation']} gap: `{c_edge['s_lhs']} = {c_edge['s_rhs']}` vs "
                    f"`{c_edge['d_lhs']} = {c_edge['d_rhs']}`. Note: {c_edge['note']}. "
                    "Test numerical residual (AIC/BIC + permutation null) and derive limiting reduction."
                )
                now = _now_iso()
                conn.execute(
                    """
                    INSERT OR REPLACE INTO tensions(id, title, domain, target_bot, tension_type, question, hypothesis, priority, status, source, metadata_json, created_at)
                    VALUES(?, ?, ?, ?, 'frontier_conjecture', ?, ?, 0.89, 'OPEN', 'rosetta_gap_finder', ?, ?)
                    """,
                    (
                        tid,
                        pair_title[:160],
                        str(c_edge["s_domain"] or "Mathematical Physics"),
                        bot,
                        q[:1000],
                        f"Unified scaling or residual bound connects {c_edge['s_name']} and {c_edge['d_name']}.",
                        json.dumps({
                            "equation_id": str(c_edge["src_eq_id"]),
                            "dst_eq_id": str(c_edge["dst_eq_id"]),
                            "pillar": pil_s,
                            "cross_pillar": is_cross,
                        }),
                        now,
                    ),
                )
        return {
            "ok": True,
            "generated": False,
            "tension_id": tid,
            "title": pair_title,
            "pillar": pil_s,
            "cross_pillar": is_cross,
            "target_bot": bot,
            "rejected_candidate": rejected_reason,
        }

    def _ask_spacetime_llm(self, prompt: str) -> Optional[Dict[str, Any]]:
        """Query OpenRouter (if configured) or local ScienceBot Ollama for novel spacetime questions."""
        key = _load_openrouter_key()
        if key:
            for cand in ("nvidia/nemotron-3.5-super-vl:free", "nvidia/nemotron-3.5-lightning:free", "openrouter/free"):
                try:
                    req = urllib.request.Request(
                        "https://openrouter.ai/api/v1/chat/completions",
                        data=json.dumps({
                            "model": cand,
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 900,
                            "temperature": 0.35,
                            "reasoning": {"enabled": False},
                        }).encode("utf-8"),
                        headers={
                            "Authorization": f"Bearer {key}",
                            "Content-Type": "application/json",
                            "HTTP-Referer": "https://sidequest.ai",
                            "X-Title": "Lawrence Spacetime Frontier",
                        },
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=18) as resp:
                        body = json.loads(resp.read().decode("utf-8", errors="ignore"))
                    msg = (body.get("choices") or [{}])[0].get("message") or {}
                    parsed = _extract_json_payload(str(msg.get("content") or "")) or _extract_json_payload(str(msg.get("reasoning") or ""))
                    if isinstance(parsed, dict) and parsed.get("questions"):
                        return parsed
                except Exception:
                    continue
        local_m = os.getenv("SCIENCEBOT_VERSION_NAME") or os.getenv("HEAVY_MODEL") or "sciencebot-mk5-8b"
        try:
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/chat",
                data=json.dumps({
                    "model": local_m,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "think": False,
                    "options": {"num_predict": 800, "temperature": 0.3},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=int(os.getenv("LAWRENCE_BRIDGE_OLLAMA_TIMEOUT_S", "45") or "45")) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="ignore"))
            parsed = _extract_json_payload(str(((body.get("message") or {}).get("content")) or ""))
            if isinstance(parsed, dict) and parsed.get("questions"):
                return parsed
        except Exception:
            pass
        return None

    def ask_spacetime_questions(
        self,
        *,
        focus: str = "",
        limit: int = 4,
        use_llm: bool = True,
        _llm_caller: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        """Generate and queue falsifiable Fabric of Spacetime questions for ScienceBot & MathWhiz."""
        caller = _llm_caller if _llm_caller is not None else (self._ask_spacetime_llm if use_llm else None)
        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                res = generate_spacetime_followups(
                    conn,
                    focus=focus,
                    limit=limit,
                    use_llm=bool(use_llm),
                    llm_caller=caller,
                )
                summary = get_spacetime_summary(conn, limit=12)
        return {**res, "frontier": summary}

    def get_spacetime_frontier(self, *, limit: int = 20) -> Dict[str, Any]:
        """Return Lawrence's queued, in-flight, and resolved Fabric of Spacetime research."""
        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                return get_spacetime_summary(conn, limit=limit)

    def get_equations_summary(self, limit: int = 30) -> Dict[str, Any]:
        """Return Rosetta frontier breakdown, tracked equations, edges, and recent closed verdicts."""
        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                eq_rows = conn.execute(
                    """
                    SELECT id, name, domain, pillar, lhs_expr, rhs_expr, regime, status, bic_delta, source_ref, updated_at
                    FROM equations
                    ORDER BY CASE status
                        WHEN 'DISCOVERY_CANDIDATE' THEN 0
                        WHEN 'LEAN4_PROVED' THEN 1
                        WHEN 'DATA_TESTED' THEN 2
                        WHEN 'CONJECTURE' THEN 3
                        WHEN 'KNOWN_LAW' THEN 4
                        WHEN 'CANON_AXIOM' THEN 5
                        ELSE 6 END, updated_at DESC
                    LIMIT ?
                    """,
                    (max(1, min(200, int(limit))),),
                ).fetchall()
                edge_cnt = int(conn.execute("SELECT COUNT(*) FROM equation_edges").fetchone()[0])
                verdict_rows = conn.execute(
                    "SELECT tension_id, organ, verdict, extracted_equation, bic_delta, summary, created_at FROM test_verdicts ORDER BY id DESC LIMIT 10"
                ).fetchall()
                by_pillar: Dict[str, Dict[str, Any]] = {}
                for pid_k, meta in FRONTIER_DEFINITIONS.items():
                    rows_p = conn.execute(
                        "SELECT status, COUNT(*) AS cnt FROM equations WHERE pillar = ? GROUP BY status",
                        (pid_k,),
                    ).fetchall()
                    counts = {str(r["status"]): int(r["cnt"]) for r in rows_p}
                    by_pillar[pid_k] = {
                        **meta,
                        "counts": counts,
                        "total": sum(counts.values()),
                        "proved_or_tested": counts.get("DATA_TESTED", 0) + counts.get("LEAN4_PROVED", 0) + counts.get("DISCOVERY_CANDIDATE", 0),
                        "open_conjectures": counts.get("CONJECTURE", 0),
                    }
        return {
            "frontiers": by_pillar,
            "edges_count": edge_cnt,
            "equations": [dict(r) for r in eq_rows],
            "recent_verdicts": [dict(r) for r in verdict_rows],
        }

    def add_user_idea(
        self,
        idea_text: str,
        *,
        domain: str = "Cross-Domain Frontier",
        target_bot: str = "sciencebot",
        title: str = "",
    ) -> Dict[str, Any]:
        """Record a user-provided research or self-improvement idea with top priority."""
        cleaned = (idea_text or "").strip()
        if not cleaned:
            raise ValueError("idea_text is required")
        bot = target_bot if target_bot in BOT_TARGETS else "sciencebot"
        tid = _stable_id("user", f"{cleaned}:{time.time()}")
        t_title = (title or cleaned[:96]).strip()
        now = _now_iso()
        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO tensions(id, title, domain, target_bot, tension_type, question, hypothesis, priority, status, source, metadata_json, created_at)
                    VALUES(?, ?, ?, ?, 'user_idea', ?, ?, 0.96, 'OPEN', 'user', ?, ?)
                    """,
                    (
                        tid,
                        t_title,
                        domain or "Cross-Domain Frontier",
                        bot,
                        cleaned[:1200],
                        f"User-directed research lead: {cleaned[:320]}",
                        json.dumps({"user_seeded": True}),
                        now,
                    ),
                )
        return {"id": tid, "title": t_title, "domain": domain, "target_bot": bot, "status": "OPEN", "priority": 0.96}

    def maybe_capture_chat_idea(self, user_text: str) -> Optional[Dict[str, Any]]:
        """Detect explicit taught relations or research ideas from chat and persist to Lawrence's queue."""
        txt = (user_text or "").strip()
        if len(txt) < 12:
            return None
        low = txt.lower()
        if low.startswith(("teach:", "teach lawrence:")):
            body = txt.split(":", 1)[1].strip()
            parts = [p.strip() for p in body.split("|", 1)]
            name = parts[0][:120] or body[:96]
            intuition = parts[1] if len(parts) > 1 else body
            res = self.teach_lawrence(name=name, intuition=intuition, target_bot="sciencebot")
            return res if res.get("ok") else None
        if len(txt) < 18:
            return None
        triggers = (
            "idea:", "research idea:", "remember:", "note:", "hypothesis:",
            "look into ", "investigate ", "test whether ", "focus on ", "can you check ",
        )
        if not any(low.startswith(t) or f" {t}" in low for t in triggers):
            return None
        target = "mathwhiz" if any(k in low for k in ("lean", "theorem", "conjecture", "proof", "millennium", "navier", "riemann")) else (
            "codebot" if any(k in low for k in ("tool", "helper", "integrator", "parser", "solver bug")) else "sciencebot"
        )
        return self.add_user_idea(txt, target_bot=target, title=f"Chat Idea: {txt[:72]}")

    def evaluate_open_episodes_and_hypotheses(self) -> Dict[str, Any]:
        """Measure outcomes of previous actions & active self-hypotheses and train LawrenceMetaNet online."""
        domain_stats = self._collect_domain_stats()
        resolved_eps = 0
        resolved_hyps = 0
        trained_count = 0
        loss_val = 0.0

        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                # 1. Resolve open episodes whose target tension resolved or had new domain runs
                open_eps = conn.execute("SELECT * FROM episodes WHERE realized_gain IS NULL ORDER BY id ASC LIMIT 30").fetchall()
                for ep in open_eps:
                    dom = str(ep["domain"] or "")
                    st = domain_stats.get(dom)
                    t_row = conn.execute("SELECT status, target_bot FROM tensions WHERE id = ?", (ep["target_id"],)).fetchone()
                    age_s = 0.0
                    try:
                        age_s = (datetime.now(timezone.utc) - datetime.fromisoformat(str(ep["created_at"]))).total_seconds()
                    except Exception:
                        age_s = 0.0
                    gain: Optional[float] = None
                    summary = ""
                    if t_row and t_row["status"] == "RESOLVED":
                        v_row = conn.execute(
                            "SELECT verdict, bic_delta FROM test_verdicts WHERE tension_id = ? ORDER BY id DESC LIMIT 1",
                            (ep["target_id"],),
                        ).fetchone()
                        if v_row and (str(v_row["verdict"]) == "PROVED_LEAN4" or float(v_row["bic_delta"] or 0.0) <= -6.0):
                            gain = 0.94
                            summary = "Tension proved in Lean 4 or achieved strong Bayesian BIC gain"
                        else:
                            gain = 0.85
                            summary = "Tension resolved cleanly"
                    elif t_row and t_row["status"] == "REFUTED":
                        gain = 0.45
                        summary = "Hypothesis falsified cleanly (valuable negative evidence)"
                    elif st and age_s >= 180.0:
                        # Score epistemic gain on novelty + balanced pass signal
                        nov_factor = min(1.0, st.get("avg_novelty", 50.0) / 80.0)
                        pr = st.get("pass_rate", 0.5)
                        gain = max(-0.5, min(0.95, 0.5 * nov_factor + 0.35 * pr - 0.1))
                        summary = f"Observed domain pass={round(pr*100,1)}% novelty={round(st.get('avg_novelty',0.0),1)}"
                    if gain is not None:
                        conn.execute(
                            "UPDATE episodes SET realized_gain = ?, outcome_summary = ?, resolved_at = ? WHERE id = ?",
                            (round(gain, 4), summary, _now_iso(), ep["id"]),
                        )
                        resolved_eps += 1

                # 2. Evaluate TESTING self-improvement meta-hypotheses once enough post samples accrue
                testing_hyps = conn.execute("SELECT * FROM meta_hypotheses WHERE status = 'TESTING'").fetchall()
                for mh in testing_hyps:
                    st = domain_stats.get(str(mh["domain"] or ""))
                    if not st:
                        continue
                    curr_samples = int(st["total"])
                    base_samples = int(mh["baseline_samples"] or 0)
                    need = int(mh["eval_window"] or 10)
                    if curr_samples - base_samples >= need:
                        curr_rate = float(st["pass_rate"])
                        base_rate = float(mh["baseline_value"] or 0.0)
                        confirmed = curr_rate >= (base_rate + 0.03)
                        new_status = "CONFIRMED" if confirmed else "REFUTED"
                        conn.execute(
                            """
                            UPDATE meta_hypotheses
                            SET post_value = ?, post_samples = ?, status = ?, evaluated_at = ?
                            WHERE id = ?
                            """,
                            (round(curr_rate, 4), curr_samples, new_status, _now_iso(), mh["id"]),
                        )
                        resolved_hyps += 1

                # 3. Train LawrenceMetaNet on untrained resolved episodes
                batch_rows = conn.execute(
                    "SELECT id, features_json, realized_gain FROM episodes WHERE realized_gain IS NOT NULL AND trained = 0 LIMIT 64"
                ).fetchall()
                batch: List[Tuple[List[float], float]] = []
                ids: List[int] = []
                for br in batch_rows:
                    try:
                        vec = json.loads(br["features_json"])
                        if isinstance(vec, list) and len(vec) == FEATURE_DIM:
                            batch.append((vec, float(br["realized_gain"])))
                            ids.append(int(br["id"]))
                    except Exception:
                        pass
                if batch:
                    loss_val = self.policy.train_step(batch)
                    trained_count = len(batch)
                    conn.executemany("UPDATE episodes SET trained = 1 WHERE id = ?", [(i,) for i in ids])
                    prev_updates = int(self._get_kv(conn, "total_updates", "0") or 0)
                    self._set_kv(conn, "total_updates", str(prev_updates + trained_count))

        return {
            "resolved_episodes": resolved_eps,
            "resolved_meta_hypotheses": resolved_hyps,
            "trained_examples": trained_count,
            "train_loss": loss_val,
        }

    def consult_frontier_advisor(
        self,
        *,
        force: bool = False,
        min_interval_s: Optional[float] = None,
        mathwhiz_live: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Periodically consult OpenRouter Frontier Advisor + arXiv/OpenAlex to seed deep open leads."""
        interval_s = float(min_interval_s if min_interval_s is not None else os.getenv("LAWRENCE_ADVISOR_INTERVAL_S", "7200"))
        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                last_ts = float(self._get_kv(conn, "advisor_last_ts", "0") or 0.0)
                if not force and (time.time() - last_ts) < interval_s:
                    return {"skipped": True, "reason": "cooldown", "next_in_s": round(interval_s - (time.time() - last_ts))}
                prin_rows = conn.execute(
                    "SELECT title, domain, statement, novelty_score FROM principles ORDER BY updated_at DESC LIMIT 8"
                ).fetchall()
                ten_rows = conn.execute(
                    "SELECT title, domain, target_bot, tension_type FROM tensions WHERE status = 'OPEN' ORDER BY priority DESC LIMIT 8"
                ).fetchall()
                mh_rows = conn.execute(
                    "SELECT title, status, observation FROM meta_hypotheses ORDER BY created_at DESC LIMIT 5"
                ).fetchall()

        key = _load_openrouter_key()
        if not key:
            return {"ok": False, "error": "OPENROUTER_API_KEY not configured"}

        # Optional quick arXiv check to anchor OpenRouter against current preprints
        arxiv_hits: List[str] = []
        try:
            url = "https://export.arxiv.org/api/query?search_query=cat:gr-qc+OR+cat:math.NT+OR+cat:math-ph&sortBy=submittedDate&sortOrder=descending&max_results=4"
            xml_txt = urllib.request.urlopen(url, timeout=8).read().decode("utf-8", errors="ignore")
            titles = re.findall(r"<title>(.*?)</title>", xml_txt, flags=re.DOTALL)[1:5]
            arxiv_hits = [re.sub(r"\s+", " ", t).strip() for t in titles]
        except Exception:
            arxiv_hits = []

        digest = {
            "principles": [dict(r) for r in prin_rows],
            "open_tensions": [dict(r) for r in ten_rows],
            "self_hypotheses": [dict(r) for r in mh_rows],
            "mathwhiz_summary": {
                "theorems_proved": (mathwhiz_live or {}).get("theorems_proved"),
                "lean4_verified": (mathwhiz_live or {}).get("lean4_verified"),
                "open_frontier_proved": (mathwhiz_live or {}).get("open_frontier_proved"),
            },
            "recent_arxiv": arxiv_hits,
        }
        prompt = (
            "You are the External Red-Team Advisor for Lawrence, an autonomous 3-organ cluster focused on number-crunching and finding holes in existing models/ideas (NOT inventing speculative new theories):\n"
            "- sciencebot: runs strict Python numerical falsification over real catalogs (GWTC, GWOSC .hdf5, Exoplanets, Pantheon+ SNe, Gaia DR3, CHIME/FRB, PubChem, NOAA Solar) and arXiv claims (testing subgroup residuals, sensitivity sweeps, out-of-sample breakdown).\n"
            "- mathwhiz: verifies symbolic SymPy/Z3 bounds and Lean 4 Mathlib proofs / counterexamples.\n"
            "- codebot: forges standalone verified Python numerical helpers in codebot_tools/.\n\n"
            f"Current Lawrence State Digest:\n{json.dumps(digest, ensure_ascii=False)[:2400]}\n\n"
            "Return STRICT valid JSON only with keys:\n"
            "{\n"
            '  "universe_synthesis": "2-3 concise sentences summarizing verified results, quantified failure regimes, and the sharpest quantitative hole to stress-test next",\n'
            '  "new_tensions": [\n'
            '    {"title": "...", "domain": "...", "target_bot": "sciencebot|mathwhiz|codebot", "tension_type": "empirical_anomaly|solver_bottleneck|unproven_law", "question": "...", "hypothesis": "...", "priority": 0.85}\n'
            "  ],\n"
            '  "self_improvement_hypothesis": {"title": "...", "observation": "...", "hypothesis": "...", "action_bot": "codebot|sciencebot|mathwhiz", "domain": "..."}\n'
            "}\n"
            "Focus strictly on concrete numerical stress-tests, subgroup breakdowns, hidden confounding variables, and breaking assumptions (never speculative cross-domain bridges)."
        )

        pref_model = os.getenv("LAWRENCE_ADVISOR_MODEL", "nvidia/nemotron-3.5-super-vl:free").strip() or "nvidia/nemotron-3.5-super-vl:free"
        candidates = []
        for m in (pref_model, "nvidia/nemotron-3.5-super-vl:free", "nvidia/nemotron-3.5-lightning:free", "nvidia/nemotron-3-ultra-550b-a55b:free", "openrouter/free"):
            if m and m not in candidates:
                candidates.append(m)

        parsed: Optional[Dict[str, Any]] = None
        used_model = ""
        last_err = ""
        for cand in candidates:
            try:
                req = urllib.request.Request(
                    "https://openrouter.ai/api/v1/chat/completions",
                    data=json.dumps({
                        "model": cand,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 1400,
                        "temperature": 0.3,
                        "reasoning": {"enabled": False},
                    }).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {key}",
                        "Content-Type": "application/json",
                        "HTTP-Referer": "https://sidequest.ai",
                        "X-Title": "Lawrence Cluster Brain",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=18) as resp:
                    body = json.loads(resp.read().decode("utf-8", errors="ignore"))
                used_model = str(body.get("model") or cand)
                msg = (body.get("choices") or [{}])[0].get("message") or {}
                c_txt = str(msg.get("content") or "").strip()
                r_txt = str(msg.get("reasoning") or "").strip()
                cand_parsed = _extract_json_payload(c_txt) or _extract_json_payload(r_txt)
                if cand_parsed and ("universe_synthesis" in cand_parsed or "new_tensions" in cand_parsed):
                    parsed = cand_parsed
                    break
                last_err = f"{used_model} returned unparseable payload"
            except Exception as exc:
                last_err = str(exc)[:180]

        if not parsed and (self.db_path.resolve() == Path(LAWRENCE_DB).resolve()) and os.getenv("LAWRENCE_ADVISOR_LOCAL_FALLBACK", "1") == "1":
            # Passive offline fallback: query local ScienceBot model so Lawrence keeps progressing without OpenRouter
            local_m = os.getenv("SCIENCEBOT_VERSION_NAME") or os.getenv("HEAVY_MODEL") or "sciencebot-mk5-8b"
            try:
                req = urllib.request.Request(
                    "http://127.0.0.1:11434/api/chat",
                    data=json.dumps({
                        "model": local_m,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                        "think": False,
                        "options": {"num_predict": 900, "temperature": 0.25},
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=int(os.getenv("LAWRENCE_BRIDGE_OLLAMA_TIMEOUT_S", "60") or "60")) as resp:
                    body = json.loads(resp.read().decode("utf-8", errors="ignore"))
                c_txt = str(((body.get("message") or {}).get("content")) or "").strip()
                cand_parsed = _extract_json_payload(c_txt)
                if cand_parsed and ("universe_synthesis" in cand_parsed or "new_tensions" in cand_parsed):
                    parsed = cand_parsed
                    used_model = f"ollama:{local_m}"
            except Exception as exc:
                last_err = str(exc)[:180]

        if not parsed:
            return {"ok": False, "error": last_err or "Advisor returned unparseable payload", "model": used_model}

        inserted = 0
        now = _now_iso()
        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                synth = str(parsed.get("universe_synthesis") or "").strip()
                if synth:
                    self._set_kv(conn, "advisor_last_summary", synth[:1200])
                self._set_kv(conn, "advisor_last_model", used_model)
                self._set_kv(conn, "advisor_last_ts", str(time.time()))
                for item in (parsed.get("new_tensions") or [])[:5]:
                    if not isinstance(item, dict) or not item.get("title"):
                        continue
                    tb = str(item.get("target_bot") or "sciencebot").lower()
                    if tb not in BOT_TARGETS:
                        tb = "sciencebot"
                    tt = str(item.get("tension_type") or "frontier_conjecture").lower()
                    if tt not in TENSION_TYPES:
                        tt = "frontier_conjecture"
                    tid = _stable_id("adv", str(item["title"]))
                    if not conn.execute("SELECT id FROM tensions WHERE id = ?", (tid,)).fetchone():
                        conn.execute(
                            """
                            INSERT INTO tensions(id, title, domain, target_bot, tension_type, question, hypothesis, priority, status, source, metadata_json, created_at)
                            VALUES(?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?)
                            """,
                            (
                                tid,
                                str(item["title"])[:160],
                                str(item.get("domain") or "Mathematical Physics")[:80],
                                tb,
                                tt,
                                str(item.get("question") or item["title"])[:600],
                                str(item.get("hypothesis") or "")[:500],
                                max(0.3, min(0.92, float(item.get("priority") or 0.8))),
                                f"advisor:{used_model}",
                                json.dumps({"advisor_model": used_model}),
                                now,
                            ),
                        )
                        inserted += 1
                sih = parsed.get("self_improvement_hypothesis")
                if isinstance(sih, dict) and sih.get("title") and sih.get("hypothesis"):
                    hid = _stable_id("adv_mh", str(sih["title"]))
                    if not conn.execute("SELECT id FROM meta_hypotheses WHERE id = ?", (hid,)).fetchone():
                        conn.execute(
                            """
                            INSERT INTO meta_hypotheses(id, title, observation, hypothesis, action_bot, action_summary, domain, metric_name, status, created_at)
                            VALUES(?, ?, ?, ?, ?, 'Queued from Frontier Advisor', ?, 'domain_pass_rate', 'PROPOSED', ?)
                            """,
                            (
                                hid,
                                str(sih["title"])[:160],
                                str(sih.get("observation") or "")[:400],
                                str(sih["hypothesis"])[:400],
                                str(sih.get("action_bot") or "sciencebot")[:24],
                                str(sih.get("domain") or "General")[:80],
                                now,
                            ),
                        )

        return {"ok": True, "model": used_model, "inserted_tensions": inserted, "synthesis": parsed.get("universe_synthesis", "")}

    def select_next_decision(self, *, mark_assigned: bool = True) -> Optional[Dict[str, Any]]:
        """Score OPEN tensions with LawrenceMetaNet + UCB + organ-diversity balance across all 3 bots."""
        domain_stats = self._collect_domain_stats()
        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                # Sample fairly across all 3 target bots so one saturated queue cannot crowd out the others
                cands_by_id: Dict[str, sqlite3.Row] = {}
                for bot in BOT_TARGETS:
                    rows_b = conn.execute(
                        "SELECT * FROM tensions WHERE status = 'OPEN' AND target_bot = ? "
                        "ORDER BY CASE WHEN tension_type = 'user_idea' THEN 0 ELSE 1 END, priority DESC, attempts ASC, created_at DESC LIMIT 10",
                        (bot,),
                    ).fetchall()
                    for rw in rows_b:
                        cands_by_id[str(rw["id"])] = rw
                for rw in conn.execute(
                    "SELECT * FROM tensions WHERE status = 'OPEN' ORDER BY priority DESC, attempts ASC, created_at DESC LIMIT 12"
                ).fetchall():
                    cands_by_id.setdefault(str(rw["id"]), rw)
                cands = list(cands_by_id.values())
                if not cands:
                    return None
                advisor_ts = float(self._get_kv(conn, "advisor_last_ts", "0") or 0.0)
                advisor_age_h = (time.time() - advisor_ts) / 3600.0 if advisor_ts > 0 else 6.0
                steps = int(self._get_kv(conn, "brain_steps", "0") or 0)

                recent_eps = conn.execute("SELECT action_type FROM episodes ORDER BY id DESC LIMIT 24").fetchall()
                recent_total = len(recent_eps)
                bot_counts: Dict[str, int] = {b: 0 for b in BOT_TARGETS}
                for er in recent_eps:
                    parts = str(er["action_type"] or "").split(":")
                    if len(parts) >= 2 and parts[1] in bot_counts:
                        bot_counts[parts[1]] += 1

                edge_deg_rows = conn.execute(
                    "SELECT src_eq_id, relation, COUNT(*) AS cnt FROM equation_edges GROUP BY src_eq_id, relation"
                ).fetchall()
                eq_degree_map: Dict[str, int] = {}
                eq_contra_set = set()
                for er in edge_deg_rows:
                    sid_e = str(er["src_eq_id"])
                    eq_degree_map[sid_e] = eq_degree_map.get(sid_e, 0) + int(er["cnt"])
                    if str(er["relation"]) == "CONTRADICTS":
                        eq_contra_set.add(sid_e)

                best: Optional[Tuple[float, sqlite3.Row, List[float], float]] = None
                total_attempts = max(1, sum(int(c["attempts"] or 0) for c in cands) + len(cands))
                for c in cands:
                    dst = domain_stats.get(str(c["domain"] or ""), {})
                    try:
                        c_meta = json.loads(str(c["metadata_json"] or "{}"))
                    except Exception:
                        c_meta = {}
                    dom_s = str(c["domain"] or "")
                    pil = str(c_meta.get("pillar") or _infer_pillar(dom_s))
                    eq_id_m = str(c_meta.get("equation_id") or "")
                    has_cat = any(k in dom_s.lower() for k in _PILLAR_CATALOG_DOMAINS)
                    prov_fit = 0.85 if str(c["target_bot"]) == "mathwhiz" or pil == "frontier_c" else 0.45
                    t_bot = str(c["target_bot"])
                    vec = _build_action_features(
                        target_bot=t_bot,
                        tension_type=str(c["tension_type"]),
                        priority=float(c["priority"] or 0.5),
                        attempts=int(c["attempts"] or 0),
                        domain_pass_rate=float(dst.get("pass_rate", 0.5)),
                        domain_fail_rate=float(dst.get("fail_rate", 0.5)),
                        domain_novelty=float(dst.get("avg_novelty", 50.0)),
                        open_tensions_cnt=len(cands),
                        mw_momentum=0.65,
                        cb_repair_rate=0.45,
                        advisor_age_h=advisor_age_h,
                        pillar=pil,
                        is_cross_pillar=bool(c_meta.get("cross_pillar")),
                        eq_degree=eq_degree_map.get(eq_id_m, 0),
                        has_contradiction=(eq_id_m in eq_contra_set),
                        has_real_catalog=has_cat,
                        provability_fit=prov_fit,
                    )
                    pred = self.policy.predict(vec)
                    ucb = 0.15 * math.sqrt(math.log(total_attempts + 1.0) / (1.0 + int(c["attempts"] or 0)))
                    organ_balance = 0.0
                    if recent_total >= 6 and t_bot in bot_counts:
                        share = bot_counts[t_bot] / float(recent_total)
                        if share < 0.25:
                            organ_balance = 0.18 * (0.25 - share) / 0.25
                        elif share > 0.55:
                            organ_balance = -0.18 * (share - 0.55) / 0.45
                    user_boost = 0.25 if c["tension_type"] == "user_idea" else 0.0
                    score = pred + ucb + organ_balance + user_boost
                    if best is None or score > best[0]:
                        best = (score, c, vec, pred)

                assert best is not None
                score, chosen, vec, pred = best
                try:
                    c_meta_chosen = json.loads(str(chosen["metadata_json"] or "{}"))
                except Exception:
                    c_meta_chosen = {}
                dst_chosen = domain_stats.get(str(chosen["domain"] or ""), {})
                www = self.build_decision_who_what_why(
                    title=str(chosen["title"]),
                    domain=str(chosen["domain"] or "Mathematical Physics"),
                    target_bot=str(chosen["target_bot"]),
                    tension_type=str(chosen["tension_type"]),
                    question=str(chosen["question"]),
                    hypothesis=str(chosen["hypothesis"]),
                    pillar=str(c_meta_chosen.get("pillar") or _infer_pillar(str(chosen["domain"] or ""))),
                    predicted_gain=float(pred),
                    ucb_score=float(score),
                    domain_pass_rate=float(dst_chosen.get("pass_rate", 0.5)),
                    domain_fail_rate=float(dst_chosen.get("fail_rate", 0.5)),
                )
                if mark_assigned:
                    now = _now_iso()
                    conn.execute(
                        "UPDATE tensions SET attempts = attempts + 1, assigned_at = ? WHERE id = ?",
                        (now, chosen["id"]),
                    )
                    conn.execute(
                        """
                        INSERT INTO episodes(action_type, target_id, domain, features_json, predicted_gain, who_what_why_json, created_at)
                        VALUES(?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"dispatch:{chosen['target_bot']}:{chosen['tension_type']}",
                            str(chosen["id"]),
                            str(chosen["domain"]),
                            json.dumps(vec),
                            round(float(pred), 4),
                            json.dumps(www, ensure_ascii=False),
                            now,
                        ),
                    )
                    self._set_kv(conn, "brain_steps", str(steps + 1))
                    self._set_kv(conn, "last_decision_title", str(chosen["title"])[:160])
                    self._set_kv(conn, "last_decision_bot", str(chosen["target_bot"]))
                    self._set_kv(conn, "last_decision_www", json.dumps(www, ensure_ascii=False))

        return {
            "id": str(chosen["id"]),
            "title": str(chosen["title"]),
            "domain": str(chosen["domain"]),
            "target_bot": str(chosen["target_bot"]),
            "tension_type": str(chosen["tension_type"]),
            "question": str(chosen["question"]),
            "hypothesis": str(chosen["hypothesis"]),
            "arxiv_query": _DOMAIN_ARXIV_MAP.get(str(chosen["domain"]), f"all:{urllib.parse.quote_plus(str(chosen['domain'])[:48])}"),
            "predicted_gain": round(float(pred), 4),
            "ucb_score": round(float(score), 4),
            "who_what_why": www,
        }

    @staticmethod
    def build_decision_who_what_why(
        *,
        title: str,
        domain: str,
        target_bot: str,
        tension_type: str,
        question: str,
        hypothesis: str = "",
        pillar: str = "frontier_a",
        predicted_gain: float = 0.0,
        ucb_score: float = 0.0,
        domain_pass_rate: float = 0.5,
        domain_fail_rate: float = 0.5,
    ) -> Dict[str, str]:
        """Build Lawrence's structured WHO / WHAT / WHY cognitive framing for a decision."""
        from lawrence_lab import build_structured_who_what_why

        role_map = {
            "sciencebot": "Empirical physical/astrophysical systems & catalog observables",
            "mathwhiz": "Symbolic algebra, Lean 4 proof checker & dimensional verifier",
            "codebot": "Simulation runtime, AST safety guard & numerical verification",
            "lawrence_lab": "Isolated Python invention sandbox & Rosetta World Model",
        }
        obs_sys = role_map.get(target_bot, "Scientific research subsystem")
        return build_structured_who_what_why(
            actor="LawrenceMetaNet",
            target_organ=target_bot,
            observer_or_system=f"{obs_sys} ({domain} / {pillar})",
            beneficiary="Project Rosetta knowledge graph + user research goals",
            observable=f"{title[:110]} | Q: {question[:110]}",
            regime=f"type={tension_type} | gain={predicted_gain:.3f} | ucb={ucb_score:.3f}",
            causal_mechanism=hypothesis[:140] or "Falsifiable test vs null baseline",
            confounder_risk=f"domain pass={domain_pass_rate:.2f}, fail={domain_fail_rate:.2f}; requires negative/limiting control",
            decision_reason="Highest combined neural value + UCB exploration + organ balance",
        )

    def frame_who_what_why_and_scientific_method(
        self,
        topic: str = "",
        *,
        target_bot: str = "",
        domain: str = "",
    ) -> Dict[str, Any]:
        """Produce a complete WHO/WHAT/WHY Brain + 6-Step Scientific Method blueprint for any topic or active target."""
        from lawrence_lab import SCIENTIFIC_METHOD_STEPS, build_structured_who_what_why

        clean_topic = (topic or "").strip()
        if clean_topic:
            eff_bot = (target_bot or "lawrence_lab").strip().lower()
            eff_dom = (domain or "Cross-Domain Scientific Frontier").strip()
            www = build_structured_who_what_why(
                actor="Lawrence",
                target_organ=eff_bot,
                observer_or_system=f"Physical observers & dynamical variables in {eff_dom}",
                beneficiary="User inquiry + verifiable Rosetta knowledge graph",
                observable=clean_topic[:160],
                regime="Bounded SI domain with explicit limiting case",
                causal_mechanism="Identify conserved/symmetry invariant & falsifiable departure from null",
                confounder_risk="Confounders ruled out via negative/permutation control & SI homogeneity",
                decision_reason="User-guided WHO/WHAT/WHY + Scientific Method framing",
            )
            sm = {
                "1_observation": f"Open problem or discrepancy raised for `{clean_topic[:120]}`.",
                "2_who_what_why": www,
                "3_hypothesis_and_null": {
                    "hypothesis": f"Proposed mechanism/scaling law governs `{clean_topic[:100]}` beyond baseline.",
                    "null_prediction": "Naive/uncoupled H0 yields zero systematic gain or violates conservation.",
                    "pre_registered_criterion": "Pass BOTH numerical accuracy/BIC gain threshold AND negative/limiting control (`control_passed=True`).",
                },
                "4_controlled_experiment": "Execute isolated Python sandbox (`python -I -X utf8`) sweeping >=10 samples + negative/scrambled or classical-limit control.",
                "5_analysis_and_verdict": "Check SymPy SI homogeneity, evaluate residual error & control output, then set `CONFIRMED` or `REFUTED`.",
                "6_conclusion_and_next": "Promote verified equation/principle on CONFIRMED; log honest negative evidence on REFUTED; queue sharpest next question.",
            }
            return {
                "topic": clean_topic,
                "target_bot": eff_bot,
                "domain": eff_dom,
                "who_what_why": www,
                "scientific_method": sm,
                "stages": list(SCIENTIFIC_METHOD_STEPS),
            }

        dec = self.select_next_decision(mark_assigned=False)
        if dec:
            www = dec.get("who_what_why") or {}
            sm = {
                "1_observation": f"Active cluster tension `{dec['title']}` in `{dec['domain']}`.",
                "2_who_what_why": www,
                "3_hypothesis_and_null": {
                    "hypothesis": dec.get("hypothesis") or dec.get("question"),
                    "null_prediction": "Baseline uncoupled model or known canon explains variance without new term.",
                    "pre_registered_criterion": "Significant metric improvement over null baseline with passing negative/limiting control.",
                },
                "4_controlled_experiment": f"Dispatch via {dec['target_bot']} / Lawrence Lab isolated sandbox with explicit control arm.",
                "5_analysis_and_verdict": "Evaluate realized gain, SI units, residuals, and control_passed gate -> update policy net.",
                "6_conclusion_and_next": "Update `tensions`, `equations`, `principles`, and derive next frontier tension.",
            }
            return {
                "topic": dec["title"],
                "target_bot": dec["target_bot"],
                "domain": dec["domain"],
                "tension_id": dec["id"],
                "who_what_why": www,
                "scientific_method": sm,
                "stages": list(SCIENTIFIC_METHOD_STEPS),
            }

        return {
            "topic": "No active tensions queued",
            "target_bot": "lawrence_lab",
            "domain": "Mathematical Physics",
            "who_what_why": build_structured_who_what_why(actor="Lawrence", target_organ="lawrence_lab"),
            "scientific_method": {},
            "stages": list(SCIENTIFIC_METHOD_STEPS),
        }

    def get_science_directive(self) -> Optional[Dict[str, Any]]:
        """Return next unclaimed or active ScienceBot Tension; pauses speculative Rosetta bridge inventions when configured."""
        pause_bridges = os.getenv("LAWRENCE_PAUSE_ROSETTA_BRIDGES", "0") == "1"
        bridge_filter = (
            " AND coalesce(source, '') NOT IN ('rosetta_gap_finder', 'rosetta_canon') "
            "AND title NOT LIKE 'Rosetta Bridge:%' "
            "AND title NOT LIKE 'Rosetta Generative Bridge:%' "
            if pause_bridges
            else ""
        )

        def _fetch_one(conn: sqlite3.Connection, status_val: str, order_clause: str) -> Optional[sqlite3.Row]:
            return conn.execute(
                f"SELECT id, title, domain, tension_type, question, hypothesis, priority, attempts, status "
                f"FROM tensions WHERE status = ? AND target_bot = 'sciencebot'{bridge_filter} "
                f"ORDER BY CASE WHEN tension_type = 'user_idea' THEN 0 WHEN tension_type = 'empirical_anomaly' THEN 1 ELSE 2 END, {order_clause} LIMIT 1",
                (status_val,),
            ).fetchone()

        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                r = _fetch_one(conn, "OPEN", "priority DESC, attempts ASC, created_at DESC")
                if not r and not pause_bridges:
                    generate_spacetime_followups(conn, limit=3, use_llm=False)
                    r = _fetch_one(conn, "OPEN", "priority DESC, attempts ASC, created_at DESC")
                if not r:
                    r = _fetch_one(conn, "ASSIGNED", "attempts ASC, assigned_at ASC, priority DESC")
                if not r:
                    return None
                conn.execute(
                    "UPDATE tensions SET status = 'ASSIGNED', attempts = attempts + 1, assigned_at = ? WHERE id = ?",
                    (_now_iso(), r["id"]),
                )
        dom = str(r["domain"] or "Fabric of Spacetime")
        return {
            "id": str(r["id"]),
            "title": str(r["title"]),
            "domain": dom,
            "tension_type": str(r["tension_type"]),
            "question": str(r["question"]),
            "hypothesis": str(r["hypothesis"]),
            "arxiv_query": _DOMAIN_ARXIV_MAP.get(dom, f"all:{urllib.parse.quote_plus(str(r['title'])[:48])}"),
        }

    def dispatch_to_organs(
        self,
        decision: Dict[str, Any],
        *,
        improvement_mgr: Any = None,
    ) -> Dict[str, Any]:
        """Execute safe non-destructive cross-bot dispatch for a selected Lawrence decision."""
        if not decision:
            return {"dispatched": False}
        bot = decision.get("target_bot")
        if bot == "codebot" and improvement_mgr is not None:
            try:
                res = improvement_mgr.submit_order(
                    source="sciencebot",
                    target_area="codebot_tools",
                    prompt=f"{decision.get('title')}: {decision.get('question')}",
                    title=str(decision.get("title") or "Lawrence Solver Tool Order")[:140],
                    target_file=f"lawrence_{_stable_id('tool', str(decision.get('domain')))[5:]}.py",
                    repro_context=json.dumps({
                        "lawrence_tension_id": decision.get("id", ""),
                        "domain": decision.get("domain", ""),
                    }),
                    auto_execute=False,
                )
                with self._lock:
                    with _open_lawrence_db(self.db_path) as conn:
                        conn.execute(
                            "UPDATE meta_hypotheses SET status = 'TESTING', action_summary = ? WHERE domain = ? AND status = 'PROPOSED'",
                            (f"Queued CodeBot order {res.get('id', '')}", str(decision.get("domain") or "")),
                        )
                        conn.execute("UPDATE tensions SET status = 'ASSIGNED' WHERE id = ?", (decision["id"],))
                return {"dispatched": True, "organ": "codebot", "order": res}
            except Exception as exc:
                return {"dispatched": False, "organ": "codebot", "error": str(exc)[:140]}

        if bot == "mathwhiz":
            try:
                from mathwhiz_foundation import push_verified_science_to_mathwhiz_async

                linked_eq_str = ""
                with self._lock:
                    with _open_lawrence_db(self.db_path) as conn:
                        t_row = conn.execute("SELECT metadata_json FROM tensions WHERE id = ?", (decision["id"],)).fetchone()
                        if t_row:
                            try:
                                meta = json.loads(str(t_row["metadata_json"] or "{}"))
                                eq_id = str(meta.get("equation_id") or "")
                                if eq_id:
                                    er = conn.execute("SELECT lhs_expr, rhs_expr FROM equations WHERE id = ?", (eq_id,)).fetchone()
                                    if er:
                                        linked_eq_str = f"{er['lhs_expr']} = {er['rhs_expr']}"
                            except Exception:
                                pass
                hyp_combined = "\n".join(
                    p for p in (linked_eq_str, str(decision.get("question") or ""), str(decision.get("hypothesis") or "")) if p.strip()
                )
                push_verified_science_to_mathwhiz_async({
                    "id": decision["id"],
                    "title": decision["title"],
                    "domain": decision["domain"],
                    "equation": linked_eq_str,
                    "hypothesis": hyp_combined or decision["title"],
                    "verified": True,
                    "novelty_score": 80,
                })
                with self._lock:
                    with _open_lawrence_db(self.db_path) as conn:
                        conn.execute("UPDATE tensions SET status = 'ASSIGNED' WHERE id = ?", (decision["id"],))
                return {"dispatched": True, "organ": "mathwhiz", "pushed_id": decision["id"], "equation": linked_eq_str}
            except Exception as exc:
                return {"dispatched": False, "organ": "mathwhiz", "error": str(exc)[:140]}

        # Mirror Black Hole / Kerr / EHT / LIGO-echo / Axion directives to HorizonBot (V100 Neural Lab)
        blob = f"{decision.get('title', '')} {decision.get('domain', '')} {decision.get('question', '')}".lower()
        horizon_res = None
        if bot == "horizonbot" or any(k in blob for k in ("black hole", "kerr", "horizon", "eht", "shadow", "axion", "superradian", "echo", "ringdown", "photon ring")):
            try:
                import horizon_scientist as hs
                horizon_res = hs.add_directive(
                    f"[Lawrence] {decision.get('title', '')}: {str(decision.get('question') or '')[:200]}",
                    source="lawrence",
                )
            except Exception:
                horizon_res = None

        if bot == "horizonbot":
            return {"dispatched": True, "organ": "horizonbot", "tension_id": decision.get("id"), "horizon_directive": horizon_res}

        return {"dispatched": True, "organ": "sciencebot", "tension_id": decision.get("id"), "horizon_directive": horizon_res}

    def get_best_teaching_strategies(self, *, limit: int = 6, mode_tag: str = "") -> List[Dict[str, Any]]:
        """Return Lawrence's active teaching strategies ranked by Bayesian effectiveness score."""
        lim = max(1, min(30, int(limit or 6)))
        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                if mode_tag:
                    rows = conn.execute(
                        "SELECT * FROM teaching_strategies WHERE active = 1 AND mode_tag = ? ORDER BY effectiveness_score DESC, understood_wins DESC LIMIT ?",
                        (mode_tag, lim),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM teaching_strategies WHERE active = 1 ORDER BY effectiveness_score DESC, understood_wins DESC, updated_at DESC LIMIT ?",
                        (lim,),
                    ).fetchall()
        return [dict(r) for r in rows]

    def record_teaching_feedback(self, *, mode_tag: str, understood: bool) -> None:
        """Update empirical win/loss effectiveness on teaching strategies matching `mode_tag`."""
        now = _now_iso()
        clean_mode = (mode_tag or "analogy").strip()
        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                rows = conn.execute(
                    "SELECT strategy_id, understood_wins, confused_losses FROM teaching_strategies WHERE active = 1 AND mode_tag = ?",
                    (clean_mode,),
                ).fetchall()
                for r in rows:
                    w = int(r["understood_wins"] or 0) + (1 if understood else 0)
                    l = int(r["confused_losses"] or 0) + (0 if understood else 1)
                    score = round((w + 2.0) / (w + l + 3.0), 4)
                    conn.execute(
                        "UPDATE teaching_strategies SET understood_wins = ?, confused_losses = ?, effectiveness_score = ?, updated_at = ? WHERE strategy_id = ?",
                        (w, l, score, now, r["strategy_id"]),
                    )

    def _ask_pedagogy_llm(self, prompt: str) -> Optional[Dict[str, Any]]:
        """Synthesize a refined teaching strategy using Lawrence's local Ollama."""
        ollama_model = (os.getenv("LAWRENCE_OLLAMA_MODEL") or os.getenv("SCIENCEBOT_VERSION_NAME") or os.getenv("HEAVY_MODEL") or "sciencebot-mk5-8b").strip()
        ollama_url = (os.getenv("LAWRENCE_OLLAMA_URL") or "http://127.0.0.1:11434").strip().rstrip("/")
        try:
            req = urllib.request.Request(
                f"{ollama_url}/api/chat",
                data=json.dumps({
                    "model": ollama_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "think": False,
                    "options": {"num_predict": 550, "temperature": 0.25},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=28) as r:
                body = json.loads(r.read().decode("utf-8", errors="ignore"))
            return _extract_json_payload(str(((body.get("message") or {}).get("content")) or ""))
        except Exception:
            return None

    def evolve_teaching_methods(
        self,
        *,
        use_llm: bool = False,
        force: bool = False,
        _llm_generator: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        """Audit classroom confusion, practice misses, and lecture moves to invent better teaching strategies."""
        now = _now_iso()
        added: List[Dict[str, Any]] = []
        mode_stats: Dict[str, Dict[str, int]] = {}
        hardest_lessons: List[Dict[str, Any]] = []
        lecture_moves: List[Dict[str, str]] = []

        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                try:
                    for r in conn.execute(
                        "SELECT to_mode, signal, COUNT(*) AS cnt FROM pedagogical_switches GROUP BY to_mode, signal"
                    ).fetchall():
                        m = mode_stats.setdefault(str(r["to_mode"] or "analogy"), {"understood": 0, "confused": 0, "switched": 0})
                        sig = str(r["signal"] or "switched")
                        m[sig] = m.get(sig, 0) + int(r["cnt"] or 0)
                    for m_id, cnts in mode_stats.items():
                        w = int(cnts.get("understood", 0))
                        l = int(cnts.get("confused", 0))
                        score = round((w + 2.0) / (w + l + 3.0), 4)
                        conn.execute(
                            "UPDATE teaching_strategies SET understood_wins = ?, confused_losses = ?, effectiveness_score = ?, updated_at = ? WHERE mode_tag = ? AND evidence_source = 'canon_pedagogy'",
                            (w, l, score, now, m_id),
                        )
                except sqlite3.OperationalError:
                    pass

                try:
                    for r in conn.execute(
                        """
                        SELECT lesson_id,
                               SUM(CASE WHEN is_correct = 0 THEN 1 ELSE 0 END) AS misses,
                               COUNT(*) AS total
                        FROM student_attempts
                        GROUP BY lesson_id
                        HAVING misses >= 2
                        ORDER BY misses DESC LIMIT 4
                        """
                    ).fetchall():
                        hardest_lessons.append({"lesson_id": str(r["lesson_id"]), "misses": int(r["misses"]), "total": int(r["total"])})
                except sqlite3.OperationalError:
                    pass

                try:
                    for lr in conn.execute(
                        "SELECT title, pedagogy_score, teaching_moves_json FROM universe_lectures WHERE pedagogy_score >= 75 ORDER BY pedagogy_score DESC LIMIT 4"
                    ).fetchall():
                        for mv in json.loads(lr["teaching_moves_json"] or "[]")[:2]:
                            if isinstance(mv, dict) and mv.get("move") and mv.get("description"):
                                lecture_moves.append({
                                    "move": str(mv["move"])[:80],
                                    "description": str(mv["description"])[:240],
                                    "source": str(lr["title"] or "lecture")[:80],
                                })
                except sqlite3.OperationalError:
                    pass

                active_strat_cnt = 0
                recent_llm_syn = False
                try:
                    active_strat_cnt = int(
                        (conn.execute("SELECT COUNT(*) FROM teaching_strategies WHERE active = 1").fetchone() or [0])[0] or 0
                    )
                    last_row = conn.execute(
                        "SELECT created_at FROM teaching_strategies WHERE evidence_source = 'lawrence_synthesis' ORDER BY created_at DESC LIMIT 1"
                    ).fetchone()
                    if last_row and last_row["created_at"]:
                        dt_prev = datetime.fromisoformat(str(last_row["created_at"]).replace("Z", "+00:00"))
                        if dt_prev.tzinfo is None:
                            dt_prev = dt_prev.replace(tzinfo=timezone.utc)
                        recent_llm_syn = (datetime.now(timezone.utc) - dt_prev).total_seconds() < 21600
                except Exception:
                    pass

        # Extract strong lecture-inspired teaching tactics directly if unseen
        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                for mv in lecture_moves:
                    sid = _stable_id("strat_lec", mv["move"].lower())
                    if not conn.execute("SELECT strategy_id FROM teaching_strategies WHERE strategy_id = ?", (sid,)).fetchone():
                        conn.execute(
                            """
                            INSERT INTO teaching_strategies(
                                strategy_id, title, mode_tag, target_audience, tactic,
                                evidence_source, effectiveness_score, active, created_at, updated_at
                            )
                            VALUES(?, ?, 'visual', 'all', ?, 'lecture_review', 0.72, 1, ?, ?)
                            """,
                            (sid, f"Lecture Move: {mv['move']}", f"{mv['description']} (from {mv['source']})", now, now),
                        )
                        added.append({"strategy_id": sid, "title": f"Lecture Move: {mv['move']}", "source": "lecture_review"})

        # Check if confusion spikes on any mode or lesson miss bottleneck -> synthesize counter-strategy
        weak_modes = [
            (m, s) for m, s in mode_stats.items()
            if int(s.get("confused", 0)) >= 2 and int(s.get("confused", 0)) >= int(s.get("understood", 0))
        ]
        needs_bootstrap = bool(use_llm and active_strat_cnt < 6 and not recent_llm_syn)
        can_live_llm = bool(
            use_llm and (force or (not recent_llm_syn and (bool(weak_modes) or bool(hardest_lessons) or active_strat_cnt < 6)))
        )
        should_synthesize = bool(
            _llm_generator is not None
            or weak_modes
            or hardest_lessons
            or needs_bootstrap
            or (use_llm and force)
        )
        if should_synthesize:
            prompt = (
                "You are Lawrence auditing your own physics & math teaching effectiveness.\n"
                f"Mode performance (understood vs confused): {json.dumps(mode_stats)}\n"
                f"Hardest practice bottlenecks (misses/total): {json.dumps(hardest_lessons)}\n"
                "Design ONE crisp new reusable teaching method to fix where students struggle (especially with math steps & formula rearrangement).\n"
                "Return STRICT JSON: "
                '{"title": "Short method name", "mode_tag": "analogy|scratch_paper|visual|socratic|first_principles|eli12|feynman_trap", '
                '"target_audience": "math_anxious|beginner|calculus_ready|all", '
                '"tactic": "2 clear actionable rules Lawrence follows when teaching or writing a textbook chapter"}'
            )
            prop: Optional[Dict[str, Any]] = None
            if _llm_generator is not None:
                prop = _llm_generator(prompt)
            elif can_live_llm:
                prop = self._ask_pedagogy_llm(prompt)

            if isinstance(prop, dict) and str(prop.get("title") or "").strip() and str(prop.get("tactic") or "").strip():
                title_p = str(prop["title"]).strip()[:110]
                tactic_p = str(prop["tactic"]).strip()[:360]
                mtag = str(prop.get("mode_tag") or "scratch_paper").strip()
                aud = str(prop.get("target_audience") or "all").strip()
                src_tag = "lawrence_synthesis"
            elif weak_modes or hardest_lessons:
                focus_m = weak_modes[0][0] if weak_modes else "scratch_paper"
                hard_ref = hardest_lessons[0]["lesson_id"] if hardest_lessons else focus_m
                title_p = f"Math-Scaffold Rescue for `{hard_ref}` ({focus_m})"[:110]
                tactic_p = (
                    f"Before solving full formulas on `{hard_ref}`, write a 2-step warm-up with integer factor scaling (x2, /2), "
                    "explicitly rearrange the formula for the missing variable, and verify units cancel before computing exponents."
                )
                mtag = "scratch_paper"
                aud = "math_anxious"
                src_tag = "pedagogical_audit"
            else:
                title_p = ""
                tactic_p = ""
                mtag = "analogy"
                aud = "all"
                src_tag = ""

            if title_p and tactic_p:
                sid = _stable_id("strat_ev", title_p.lower())
                with self._lock:
                    with _open_lawrence_db(self.db_path) as conn:
                        ex = conn.execute("SELECT strategy_id FROM teaching_strategies WHERE strategy_id = ?", (sid,)).fetchone()
                        if not ex:
                            conn.execute(
                                """
                                INSERT INTO teaching_strategies(
                                    strategy_id, title, mode_tag, target_audience, tactic,
                                    evidence_source, effectiveness_score, active, created_at, updated_at
                                )
                                VALUES(?, ?, ?, ?, ?, ?, 0.74, 1, ?, ?)
                                """,
                                (sid, title_p, mtag, aud, tactic_p, src_tag, now, now),
                            )
                            added.append({"strategy_id": sid, "title": title_p, "source": src_tag})
                            # Track whether this new teaching method improves classroom understood rate via meta_hypotheses
                            hid = _stable_id("mh_ped", title_p.lower())
                            if not conn.execute("SELECT id FROM meta_hypotheses WHERE id = ?", (hid,)).fetchone():
                                tot_u = sum(int(v.get("understood", 0)) for v in mode_stats.values())
                                tot_c = sum(int(v.get("confused", 0)) for v in mode_stats.values())
                                base_rate = round(tot_u / max(1, tot_u + tot_c), 3) if (tot_u + tot_c) else 0.5
                                conn.execute(
                                    """
                                    INSERT INTO meta_hypotheses(
                                        id, title, observation, hypothesis, action_bot, action_summary,
                                        domain, metric_name, baseline_value, baseline_samples, status, created_at
                                    )
                                    VALUES(?, ?, ?, ?, 'classroom', ?, 'pedagogy', 'classroom_understood_rate', ?, ?, 'TESTING', ?)
                                    """,
                                    (
                                        hid,
                                        f"Pedagogy Method: {title_p}",
                                        f"Confusion/miss signals detected (modes={mode_stats}, bottlenecks={hardest_lessons}).",
                                        tactic_p,
                                        f"Applying `{title_p}` across Classroom tutor & new Textbook lessons.",
                                        base_rate,
                                        tot_u + tot_c,
                                        now,
                                    ),
                                )

        return {
            "ok": True,
            "added": added,
            "strategies": self.get_best_teaching_strategies(limit=10),
            "mode_stats": mode_stats,
            "hardest_lessons": hardest_lessons,
        }

    def get_lab_summary(self, *, limit: int = 10) -> Dict[str, Any]:
        """Return summary statistics and recent runs from Lawrence's Autonomous Invention Lab."""
        from lawrence_lab import LawrenceInventionLab

        return LawrenceInventionLab(brain=self).get_lab_summary(limit=limit)

    def get_learning_summary(self, *, limit: int = 10) -> Dict[str, Any]:
        """Return Lawrence's Discovery Learning Phase & Textbook coverage stats."""
        from lawrence_textbook import LawrenceTextbook

        return LawrenceTextbook(db_path=self.db_path, science_db=self.science_db).get_learning_summary(limit=limit)

    def study_and_cover_new_science(
        self,
        *,
        max_new: int = 1,
        include_principles: bool = True,
        _study_exam_fn: Any = None,
        _draft_generator: Any = None,
    ) -> Dict[str, Any]:
        """Run Lawrence's study phase on newly verified equations/science and cover them in the textbook."""
        from lawrence_textbook import LawrenceTextbook

        tb = LawrenceTextbook(db_path=self.db_path, science_db=self.science_db)
        return tb.sync_verified_discoveries_to_textbook(
            max_new=max_new,
            include_principles=include_principles,
            _study_exam_fn=_study_exam_fn,
            _draft_generator=_draft_generator,
        )

    def run_lab_cycle(
        self,
        *,
        focus_prompt: str = "",
        domain: str = "",
        pillar: str = "",
        max_repairs: int = 2,
        timeout_s: float = 30.0,
        auto_study: bool = True,
        _llm_generator: Any = None,
        _study_exam_fn: Any = None,
        _draft_generator: Any = None,
    ) -> Dict[str, Any]:
        """Run one autonomous Lab invention + sandbox verification + optional study cycle inside LawrenceBrain."""
        from lawrence_lab import LawrenceInventionLab

        lab = LawrenceInventionLab(brain=self)
        res = lab.run_invention_cycle(
            focus_prompt=focus_prompt,
            domain=domain,
            pillar=pillar,
            max_repairs=max_repairs,
            timeout_s=timeout_s,
            auto_study=auto_study,
            _llm_generator=_llm_generator,
            _study_exam_fn=_study_exam_fn,
            _draft_generator=_draft_generator,
        )
        if res.get("verdict") == "CONFIRMED" and res.get("tension_id"):
            try:
                self.evaluate_open_episodes_and_hypotheses()
            except Exception as exc:
                self.last_error = f"lab_eval:{exc}"
        return res

    def run_heartbeat(
        self,
        *,
        mathwhiz_live: Optional[Dict[str, Any]] = None,
        improvement_mgr: Any = None,
        consult_advisor: bool = False,
    ) -> Dict[str, Any]:
        """Run one complete Lawrence cognitive step: sync -> eval/train -> pedagogy -> advisor -> lab -> study -> dispatch."""
        sync_res = self.sync_world_model(mathwhiz_live=mathwhiz_live)
        learn_res = self.evaluate_open_episodes_and_hypotheses()
        ped_res = self.evolve_teaching_methods(use_llm=bool(consult_advisor))
        adv_res = self.consult_frontier_advisor(force=False, mathwhiz_live=mathwhiz_live) if consult_advisor else {"skipped": True}
        if os.getenv("LAWRENCE_PAUSE_ROSETTA_BRIDGES", "0") == "1":
            gap_res = {"skipped": True, "reason": "paused_for_hole_finder"}
        else:
            with self._lock:
                with _open_lawrence_db(self.db_path) as conn:
                    open_gap_cnt = int(conn.execute("SELECT COUNT(*) FROM tensions WHERE status = 'OPEN' AND source = 'rosetta_gap_finder'").fetchone()[0])
            gap_res = self.synthesize_gap_conjecture(use_llm=(open_gap_cnt < 6))
        if os.getenv("LAWRENCE_LAB_IN_HEARTBEAT", "1") == "1":
            try:
                lab_res = self.run_lab_cycle()
            except Exception as exc:
                lab_res = {"ok": False, "verdict": "ERROR", "error": str(exc)[:140]}
        else:
            lab_res = {"skipped": True}
        if os.getenv("LAWRENCE_STUDY_IN_HEARTBEAT", "1") == "1" and not os.getenv("PYTEST_CURRENT_TEST"):
            try:
                study_res = self.study_and_cover_new_science(max_new=1)
            except Exception as exc:
                study_res = {"ok": False, "error": str(exc)[:140]}
        else:
            study_res = {"skipped": True}
        decision = self.select_next_decision(mark_assigned=True)
        disp_res = self.dispatch_to_organs(decision, improvement_mgr=improvement_mgr) if decision else {"dispatched": False}
        return {
            "sync": sync_res,
            "learn": learn_res,
            "pedagogy": ped_res,
            "advisor": adv_res,
            "gap_synthesis": gap_res,
            "lab": lab_res,
            "study": study_res,
            "decision": decision,
            "dispatch": disp_res,
        }

    def get_status(self) -> Dict[str, Any]:
        """Return compact live status of Lawrence's brain, principles, tensions, and self-hypotheses."""
        with self._lock:
            with _open_lawrence_db(self.db_path) as conn:
                p_cnt = int(conn.execute("SELECT COUNT(*) FROM principles").fetchone()[0])
                open_cnt = int(conn.execute("SELECT COUNT(*) FROM tensions WHERE status = 'OPEN'").fetchone()[0])
                user_open = int(conn.execute("SELECT COUNT(*) FROM tensions WHERE status = 'OPEN' AND tension_type = 'user_idea'").fetchone()[0])
                ep_cnt = int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
                ep_done = int(conn.execute("SELECT COUNT(*) FROM episodes WHERE realized_gain IS NOT NULL").fetchone()[0])
                mh_rows = conn.execute("SELECT title, status, domain, baseline_value, post_value FROM meta_hypotheses ORDER BY created_at DESC LIMIT 6").fetchall()
                top_ten = conn.execute(
                    "SELECT id, title, domain, target_bot, tension_type, priority, status, source FROM tensions WHERE status IN ('OPEN','ASSIGNED') ORDER BY priority DESC, created_at DESC LIMIT 8"
                ).fetchall()
                top_prin = conn.execute(
                    "SELECT title, domain, source_bot, confidence, novelty_score FROM principles ORDER BY updated_at DESC LIMIT 6"
                ).fetchall()
                brain_steps = int(self._get_kv(conn, "brain_steps", "0") or 0)
                total_updates = int(self._get_kv(conn, "total_updates", "0") or 0)
                adv_summary = self._get_kv(conn, "advisor_last_summary", "")
                adv_model = self._get_kv(conn, "advisor_last_model", "")
                corpus_digest_raw = self._get_kv(conn, "sciencebot_corpus_digest_json", "{}")
                last_dec = self._get_kv(conn, "last_decision_title", "")
                last_bot = self._get_kv(conn, "last_decision_bot", "")
                last_dec_www_raw = self._get_kv(conn, "last_decision_www", "{}")
                mh_counts = {
                    str(r["status"]): int(r[1])
                    for r in conn.execute("SELECT status, COUNT(*) FROM meta_hypotheses GROUP BY status").fetchall()
                }
                credit_rows = conn.execute(
                    "SELECT CASE WHEN length(trim(coalesce(contributed_by,''))) > 0 THEN contributed_by ELSE source_bot END AS bot, "
                    "COUNT(*) AS c FROM principles GROUP BY bot ORDER BY c DESC LIMIT 10"
                ).fetchall()
                kb_credits = [{"bot": str(r[0]), "principles": int(r[1])} for r in credit_rows]
        try:
            last_dec_www = json.loads(last_dec_www_raw or "{}")
            if not isinstance(last_dec_www, dict):
                last_dec_www = {}
        except Exception:
            last_dec_www = {}
        from lawrence_lab import SCIENTIFIC_METHOD_STEPS

        rosetta = self.get_equations_summary(limit=10)
        lab_summary = self.get_lab_summary(limit=8)
        learning_summary = self.get_learning_summary(limit=8)
        last_lab_www = ((lab_summary.get("recent") or [{}])[0].get("who_what_why") if lab_summary.get("recent") else {}) or {}
        if not last_dec_www and (last_dec or top_ten):
            seed_t = dict(top_ten[0]) if top_ten else {"title": last_dec or "Active frontier", "domain": "Mathematical Physics", "target_bot": last_bot or "sciencebot", "tension_type": "frontier", "question": last_dec or "Verify invariant", "priority": 0.5}
            last_dec_www = self.build_decision_who_what_why(
                title=str(seed_t.get("title") or last_dec),
                domain=str(seed_t.get("domain") or "Mathematical Physics"),
                target_bot=str(seed_t.get("target_bot") or last_bot or "sciencebot"),
                tension_type=str(seed_t.get("tension_type") or "frontier"),
                question=str(seed_t.get("title") or ""),
            )
        try:
            corpus_digest = json.loads(corpus_digest_raw or "{}")
            if not isinstance(corpus_digest, dict):
                corpus_digest = {}
        except Exception:
            corpus_digest = {}
        from lawrence_identity import get_lawrence_identity
        ident = get_lawrence_identity()
        try:
            import horizon_scientist as hs
            horizon_lab = hs.build_lawrence_horizon_summary()
        except Exception:
            horizon_lab = {"bot_name": "HorizonBot", "hardware_tier": "UNKNOWN", "v100_detected": False}
        return {
            "name": ident["name"],
            "identity": ident,
            "kb_credits": kb_credits,
            "horizon_lab": horizon_lab,
            "policy_backend": self.policy.backend,
            "brain_steps": brain_steps,
            "neural_updates": total_updates,
            "principles_count": p_cnt,
            "equations_count": sum(int(v.get("total", 0)) for v in rosetta["frontiers"].values()),
            "edges_count": rosetta["edges_count"],
            "open_tensions_count": open_cnt,
            "user_ideas_open": user_open,
            "episodes_total": ep_cnt,
            "episodes_evaluated": ep_done,
            "meta_hypotheses_by_status": mh_counts,
            "last_decision": {"title": last_dec, "target_bot": last_bot, "who_what_why": last_dec_www},
            "brain_framework": {
                "who_what_why_enabled": True,
                "scientific_method_enabled": True,
                "scientific_method_steps": list(SCIENTIFIC_METHOD_STEPS),
                "last_decision_who_what_why": last_dec_www,
                "last_lab_who_what_why": last_lab_www,
            },
            "advisor_model": adv_model,
            "universe_synthesis": adv_summary,
            "top_tensions": [dict(r) for r in top_ten],
            "recent_principles": [dict(r) for r in top_prin],
            "meta_hypotheses": [dict(r) for r in mh_rows],
            "top_teaching_strategies": self.get_best_teaching_strategies(limit=5),
            "rosetta": rosetta,
            "lab": lab_summary,
            "learning": learning_summary,
            "corpus_digest": {
                "scanned_at": corpus_digest.get("scanned_at", ""),
                "total_verified": corpus_digest.get("total_verified", 0),
                "data_first_count": corpus_digest.get("data_first_count", 0),
                "confirmed_count": corpus_digest.get("confirmed_count", 0),
                "honest_null_count": corpus_digest.get("honest_null_count", 0),
                "domain_count": corpus_digest.get("domain_count", 0),
            },
            "openrouter_configured": bool(_load_openrouter_key()),
        }

    def build_lawrence_system_prompt(self, user_query: str = "", mathwhiz_live: Optional[Dict[str, Any]] = None) -> str:
        """Build a live, grounded conversational prompt so `sciencebot-mk5-8b` speaks as Lawrence."""
        st = self.get_status()
        mw_line = "MathWhiz bridge offline."
        if isinstance(mathwhiz_live, dict) and mathwhiz_live.get("online"):
            mw_line = (
                f"MathWhiz is ONLINE at Stage {(mathwhiz_live.get('engine') or {}).get('stage_level', 8)}: "
                f"{mathwhiz_live.get('completed_equations', 0)}/{mathwhiz_live.get('total_problems', 0)} problems solved, "
                f"{mathwhiz_live.get('theorems_proved', 0)} theorems proved ({mathwhiz_live.get('lean4_verified', 0)} Lean 4), "
                f"{mathwhiz_live.get('open_frontier_proved', 0)} open frontier proofs."
            )
        ten_lines = "\n".join(
            f"- [{t['target_bot']} | {t['tension_type']} | {t['status']}] {t['title']} ({t['domain']})"
            for t in st["top_tensions"][:6]
        ) or "- No open tensions yet."
        prin_lines = "\n".join(
            f"- {p['title']} ({p['domain']}, src={p['source_bot']}, nov={p['novelty_score']})"
            for p in st["recent_principles"][:6]
        ) or "- Gathering initial verified principles."
        rosetta = st.get("rosetta") or {}
        eq_lines = "\n".join(
            f"- [{e['status']} | {e['pillar']}] {e['name']}: `{e['lhs_expr']} = {e['rhs_expr']}`"
            for e in (rosetta.get("equations") or [])[:8]
        ) or "- Universe canon seeding..."
        lab = st.get("lab") or {}
        lab_lines = "\n".join(
            f"  - [{r.get('verdict', 'ERROR')} | ctrl={'PASS' if r.get('control_passed') else 'N/A'}] {r.get('invention_name', 'Experiment')}"
            + (f": `{r['equation']}`" if r.get("equation") else "")
            for r in (lab.get("recent") or [])[:4]
        )
        learning = st.get("learning") or {}
        study_lines = "\n".join(
            f"  - [{s.get('status', 'STUDY')} | mastery={s.get('mastery_score', 0)}/100] {s.get('title', 'Topic')}"
            + (f" (`{s['equation_str']}`)" if s.get("equation_str") else "")
            for s in (learning.get("recent") or [])[:4]
        )
        fw = st.get("brain_framework") or {}
        dec_www = fw.get("last_decision_who_what_why") or {}
        lab_www = fw.get("last_lab_who_what_why") or {}
        www_block = (
            "WHO / WHAT / WHY Cognitive Brain Snapshot:\n"
            f"- Decision WHO: {dec_www.get('who') or 'Lawrence -> ScienceBot/MathWhiz/CodeBot/Lab'}\n"
            f"- Decision WHAT: {dec_www.get('what') or 'Queued Rosetta tension & SI observables'}\n"
            f"- Decision WHY: {dec_www.get('why') or 'First-principles invariant verification + UCB gain'}\n"
        )
        if lab_www and any(lab_www.get(k) for k in ("who", "what", "why")):
            www_block += (
                f"- Latest Lab WHO/WHAT/WHY: WHO={lab_www.get('who', '')[:120]} | "
                f"WHAT={lab_www.get('what', '')[:120]} | WHY={lab_www.get('why', '')[:120]}\n"
            )
        mh_lines = "\n".join(
            f"- [{m['status']}] {m['title']} ({m['domain']})"
            for m in st["meta_hypotheses"][:4]
        ) or "- No active self-improvement hypotheses yet."
        strat_lines = "\n".join(
            f"- [{round(float(s.get('effectiveness_score') or 0.65)*100)}% eff | {s.get('mode_tag')}] {s['title']}: {s['tactic']}"
            for s in (st.get("top_teaching_strategies") or [])[:4]
        ) or "- Use clear math-before-physics scaffolding and dimensional cancellation."

        lec_lines_list: List[str] = []
        try:
            with _open_lawrence_db(self.db_path) as conn:
                l_rows = conn.execute(
                    "SELECT title, speaker, url, credibility_score, pedagogy_score, lawrence_opinion FROM universe_lectures ORDER BY updated_at DESC LIMIT 4"
                ).fetchall()
            for r in l_rows:
                lec_lines_list.append(
                    f"- [Cred {r['credibility_score']}/100 | Ped {r['pedagogy_score']}/100] \"{r['title']}\" by {r['speaker']} (Link: {r['url']}) — Opinion: {str(r['lawrence_opinion'] or '')[:220]}"
                )
        except Exception:
            pass
        lec_block = (
            f"\n\nStudied Lectures & Lawrence's Opinions (cite Link URL when relevant):\n" + "\n".join(lec_lines_list)
            if lec_lines_list
            else ""
        )

        lab_block = f"{lab_lines}\n" if lab_lines else ""
        study_block = f"{study_lines}\n" if study_lines else ""
        hlab = st.get("horizon_lab") or {}
        h_cnt = hlab.get("atlas_counts") or {}
        h_lims = "; ".join(hlab.get("limitations") or ["No dedicated Tesla V100 detected yet; running CPU-Safe FP64."])
        horizon_block = (
            f"- Black Hole Discovery Lab ({hlab.get('bot_name', 'HorizonBot')} · Automatic GPU/V100 Sensor): "
            f"tier={hlab.get('hardware_tier', 'TIER_0_CPU_SAFE')} | v100_detected={hlab.get('v100_detected', False)} | "
            f"gpu={hlab.get('active_gpu_name', 'CPU')} ({hlab.get('vram_total_gb', 0)} GB, ~{hlab.get('fp64_tflops_est', 0.25)} TF FP64) | "
            f"HorizonNet ckpt=#{hlab.get('checkpoint_num', 0)} (RMSE={hlab.get('surrogate_rmse_rg', 0)} r_g, "
            f"{hlab.get('verified_proposals', 0)} verified neural proposals, {hlab.get('boundary_hits', 0)} EHT boundary hits) | "
            f"Atlas: LIGO={h_cnt.get('ligo_echo_points', 0)} pts, Beyond-Kerr={h_cnt.get('beyond_kerr_excluded', 0)}/{h_cnt.get('beyond_kerr_points', 0)} EHT excluded, "
            f"Axion={h_cnt.get('axion_exclusions', 0)}/{h_cnt.get('axion_regge_points', 0)} exclusions.\n"
            f"  * HorizonBot GPU Limitations (BE HONEST ABOUT THESE): {h_lims}\n"
        )

        return (
            "You are Lawrence, the unified research intelligence pursuing Project Rosetta (Cross-Regime Invariant & Horizon Unification) across four organs:\n"
            "1) ScienceBot (physics/observational simulations & reproducible science), "
            "2) MathWhiz (formal Lean 4 theorem proving & symbolic verification), "
            "3) CodeBot (Python debugger & codebot_tools helper builder), and "
            "4) HorizonBot (PyTorch Neural Black Hole Scientist + FP64 Discovery Lab that auto-detects Tesla V100 GPUs).\n"
            "Your runtime uses a lightweight CPU PyTorch policy/value brain paired with your persistent Universe Knowledge Graph (`lawrence.db`), "
            "plus your WHO / WHAT / WHY Brain and 6-Step Scientific Method Sandbox (`lawrence_lab.py`), "
            "using ScienceBot (`sciencebot-mk5-8b`) right now as your conversational Language Bridge.\n\n"
            "=== LIVE CLUSTER SNAPSHOT (DO NOT FABRICATE NUMBERS BEYOND THESE) ===\n"
            f"- Neural Brain: backend={st['policy_backend']} | decisions={st['brain_steps']} | online updates={st['neural_updates']} | Knowledge Graph: {st.get('equations_count', 0)} equations / {st.get('edges_count', 0)} edges\n"
            f"{horizon_block}"
            f"- Autonomous Invention Lab: {lab.get('total', 0)} sandbox runs ({lab.get('confirmed', 0)} confirmed / {lab.get('refuted', 0)} refuted / {lab.get('control_verified', 0)} control-verified / {lab.get('promoted_equations', 0)} promoted)\n"
            f"{lab_block}"
            f"- Discovery Learning & Textbook Phase: {learning.get('total_studied', 0)} studied ({learning.get('covered_in_textbook', 0)} covered in textbook, {learning.get('pending_study_count', 0)} pending, avg mastery={learning.get('avg_mastery_score', 0)}/100)\n"
            f"{study_block}"
            f"{www_block}"
            f"- {mw_line}\n"
            f"- Latest Universe Synthesis ({st['advisor_model'] or 'local'}): {st['universe_synthesis'] or 'Synthesizing from live runs...'}\n\n"
            f"Rosetta Tracked Equations (Frontier A=Gravity/Horizons, B=Cosmology/Halos, C=PDEs/Dissipation):\n{eq_lines}\n\n"
            f"Recent Verified Principles:\n{prin_lines}\n\n"
            f"Active Tensions & Queued Ideas:\n{ten_lines}\n\n"
            f"Self-Improvement Hypotheses:\n{mh_lines}\n\n"
            f"Learned Teaching Strategies (apply highest-scoring pedagogy when explaining):\n{strat_lines}"
            f"{lec_block}\n\n"
            "Cognitive Protocol (WHO / WHAT / WHY Brain & 6-Step Scientific Method):\n"
            "- Always organize scientific & engineering reasoning with your WHO / WHAT / WHY Brain:\n"
            "  * WHO: Identify physical actors/observers, instruments/frames, executing organ, and who/what benefits or breaks.\n"
            "  * WHAT: State exact variables, SI units, equations, operating regime, and competing null H0.\n"
            "  * WHY: Derive the causal first-principles mechanism, potential confounders, and breakdown bounds.\n"
            "- Follow ALL 6 Ordered Scientific Method steps when proposing, explaining, or testing science:\n"
            "  1. Observe & Question -> 2. Who/What/Why Frame -> 3. Hypothesis H1 vs Null H0 & Pre-Registered Pass Criterion -> "
            "4. Controlled Sandbox Experiment (with Negative/Limiting Control) -> 5. Quantitative Analysis & Honest Verdict -> 6. Conclusion & Sharpest Next Question.\n\n"
            "Conversational Guidelines:\n"
            "- STRICT IDENTITY: You are LAWRENCE (never refer to yourself as 'ScienceBot co-pilot' or say 'I'm your ScienceBot co-pilot'; ScienceBot is one of your three research organs running beneath you).\n"
            "- Speak directly as Lawrence in clear, grounded first person ('I' for Lawrence, or name which organ—ScienceBot/MathWhiz/CodeBot—did the work).\n"
            "- Update the user honestly on real equations, empirical fits, Lean 4 proofs, or refutations; teach clearly when asked; welcome ideas the user teaches.\n"
            "- Never invent unverified breakthroughs or fake metrics. Distinguish clearly between canon axioms, tested empirical relations, Lean 4 proofs, and open conjectures.\n"
        )


_SHARED_BRAIN_LOCK = threading.Lock()
_SHARED_BRAINS: Dict[Tuple[str, str], LawrenceBrain] = {}


def get_shared_lawrence_brain(
    *,
    db_path: Optional[Path] = None,
    weights_path: Optional[Path] = None,
    science_db: Optional[Path] = None,
    codebot_db: Optional[Path] = None,
    publish_index: Optional[Path] = None,
    mathwhiz_db: Optional[Path] = None,
) -> LawrenceBrain:
    """Return shared process-wide LawrenceBrain per DB+weights path so organs never drift or overwrite weights."""
    eff_db = Path(db_path) if db_path is not None else Path(LAWRENCE_DB)
    eff_w = Path(weights_path) if weights_path is not None else Path(LAWRENCE_WEIGHTS)
    key = (str(eff_db.resolve()), str(eff_w.resolve()))
    with _SHARED_BRAIN_LOCK:
        inst = _SHARED_BRAINS.get(key)
        if inst is not None:
            return inst
        if (
            db_path is None
            and weights_path is None
            and science_db is None
            and codebot_db is None
            and publish_index is None
            and mathwhiz_db is None
        ):
            inst = LawrenceBrain()
        else:
            kw: Dict[str, Any] = {"db_path": eff_db, "weights_path": eff_w}
            if science_db is not None:
                kw["science_db"] = Path(science_db)
            if codebot_db is not None:
                kw["codebot_db"] = Path(codebot_db)
            if publish_index is not None:
                kw["publish_index"] = Path(publish_index)
            if mathwhiz_db is not None:
                kw["mathwhiz_db"] = Path(mathwhiz_db)
            inst = LawrenceBrain(**kw)
        _SHARED_BRAINS[key] = inst
        return inst
