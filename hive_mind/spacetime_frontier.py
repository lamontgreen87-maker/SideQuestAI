"""Fabric of Spacetime Question Engine for Lawrence.

Provides falsifiable, testable research questions spanning quantum spacetime,
holographic bounds, causal sets, black-hole horizon thermodynamics, gravitational-wave
metric probes, and formal Lean 4 bounds, plus adaptive follow-up generation driven by
confirmed or falsified ScienceBot/MathWhiz verdicts.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import sqlite3
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SPACETIME_ARXIV_MAP: Dict[str, str] = {
    "Fabric of Spacetime": "cat:gr-qc+OR+cat:hep-th",
    "Quantum Gravity & Causal Sets": "cat:gr-qc+AND+(all:causal+set+OR+all:Regge+OR+all:quantum+spacetime)",
    "Holography & Quantum Spacetime": "cat:hep-th+AND+(all:holographic+OR+all:entanglement+OR+all:spacetime)",
    "General Relativity & Spacetime Geometry": "cat:gr-qc+AND+(all:Kerr+OR+all:horizon+OR+all:metric)",
}

SPACETIME_KEYWORDS: Tuple[str, ...] = (
    "spacetime",
    "causal set",
    "causal-set",
    "holographic",
    "bousso",
    "jacobson",
    "wormhole",
    "er=epr",
    "page curve",
    "lorentz invariance",
    "generalized uncertainty",
    "unruh",
    "adm mass",
    "lense-thirring",
    "quantum focusing",
    "spin network",
    "kerr",
)

SPACETIME_SEED_QUESTIONS: List[Dict[str, Any]] = [
    {
        "key": "st_holographic_foam_gwosc",
        "title": "Spacetime Probe: Holographic Foam vs Stationary Noise on GWOSC LIGO Strain",
        "domain": "Gravitational-Wave Astrophysics",
        "target_bot": "sciencebot",
        "tension_type": "frontier_conjecture",
        "priority": 0.84,
        "pillar": "frontier_a",
        "cross_pillar": True,
        "question": (
            "Using real 4096 Hz LIGO `.hdf5` strain segments in `GWOSC_STRAIN_MANIFEST`, test whether "
            "whitened high-frequency phase variance grows with holographic scaling f^1 vs random-walk f^2 "
            "vs a stationary Gaussian PSD null across nearby vs high-redshift mergers."
        ),
        "hypothesis": "Holographic metric foam phase excess scales slower than f^2 or yields an upper bound consistent with GR null.",
    },
    {
        "key": "st_kerr_no_hair_gwtc",
        "title": "Spacetime Probe: Kerr No-Hair Multipole & Spin-Asymmetry Bounds in GWTC",
        "domain": "Black Hole Physics",
        "target_bot": "sciencebot",
        "tension_type": "frontier_conjecture",
        "priority": 0.84,
        "pillar": "frontier_a",
        "cross_pillar": False,
        "question": (
            "Test the 282-event GWTC catalog (`GWTC_CATALOG_PATH`) for residual deviations in final-spin / chirp-mass "
            "remnant scaling against pure GR Kerr predictions after stratified permutation control for SNR and total_mass."
        ),
        "hypothesis": "GR Kerr no-hair remnant mapping fits high-mass and asymmetric-spin mergers without extra scalar-hair parameters (BIC <= 0).",
    },
    {
        "key": "st_bousso_pantheon_eos",
        "title": "Spacetime Probe: Bousso Covariant Horizon Entropy vs Pantheon+ w(z) Dark Energy",
        "domain": "Cosmology",
        "target_bot": "sciencebot",
        "tension_type": "frontier_conjecture",
        "priority": 0.83,
        "pillar": "frontier_b",
        "cross_pillar": True,
        "question": (
            "Compare apparent cosmic horizon Bousso light-sheet entropy S_sheet = k_B*c^3*(A_init-A_final)/(4*G*hbar) "
            "on real `pantheon_sne` (`OPEN_CATALOGS_MANIFEST`) under flat LCDM vs CPL (w_0, w_a) dynamical dark energy via BIC."
        ),
        "hypothesis": "Apparent-horizon covariant entropy monotonicity favors LCDM over extra-parameter w_a drift unless BIC delta < -6.",
    },
    {
        "key": "st_causal_set_curvature",
        "title": "Spacetime Probe: Causal-Set Myrheim-Meyer Dimension & Curvature Convergence",
        "domain": "Quantum Gravity & Causal Sets",
        "target_bot": "sciencebot",
        "tension_type": "frontier_conjecture",
        "priority": 0.83,
        "pillar": "frontier_a",
        "cross_pillar": True,
        "question": (
            "Simulate Poisson causal-set sprinklings in 1+1D and 2+1D Minkowski vs curved de Sitter causal diamonds "
            "and test convergence rate of the Myrheim-Meyer dimension estimator and discrete d'Alembertian curvature R as density rho increases."
        ),
        "hypothesis": "Estimator variance shrinks as O(N^(-1/2)) while discrete curvature tracks continuum R > 0 across causal intervals.",
    },
    {
        "key": "st_jacobson_clausius_gw",
        "title": "Spacetime Probe: Jacobson Horizon Clausius Entropy & Radiated GW Flux",
        "domain": "Fabric of Spacetime",
        "target_bot": "sciencebot",
        "tension_type": "frontier_conjecture",
        "priority": 0.83,
        "pillar": "frontier_a",
        "cross_pillar": True,
        "question": (
            "Using initial component masses/spins vs final remnant parameters in `GWTC_CATALOG_PATH`, compute the generalized "
            "horizon entropy step Delta S_BH = S_remnant - (S_1 + S_2) vs radiated energy dQ/T_H across equal vs unequal mass-ratio binaries."
        ),
        "hypothesis": "Every binary coalescence satisfies Delta S_BH > 0 consistent with Hawking area theorem and Jacobson local Clausius balance.",
    },
    {
        "key": "st_erepr_traversability_window",
        "title": "Spacetime Probe: ER=EPR Double-Trace Wormhole Coupling vs Chaos Scrambling",
        "domain": "Holography & Quantum Spacetime",
        "target_bot": "sciencebot",
        "tension_type": "frontier_conjecture",
        "priority": 0.82,
        "pillar": "frontier_a",
        "cross_pillar": True,
        "question": (
            "Model two coupled Schwarzian / boundary modes under double-trace coupling g to quantify when negative "
            "Averaged Null Energy int T_vv dv < 0 maximizes causal probe transmission before Lyapunov scrambling exp(2*pi*T*t/hbar) closes the throat."
        ),
        "hypothesis": "Peak wormhole transmission occurs at an optimal coupling window g* bounded above by backreaction collapse.",
    },
    {
        "key": "st_liv_dispersion_lag",
        "title": "Spacetime Probe: Multi-Messenger Lorentz-Invariance Violation Dispersion Bounds",
        "domain": "Fabric of Spacetime",
        "target_bot": "sciencebot",
        "tension_type": "frontier_conjecture",
        "priority": 0.82,
        "pillar": "frontier_a",
        "cross_pillar": False,
        "question": (
            "Test linear (E/M_P) vs quadratic (E^2/M_P^2) modified gravitational-wave dispersion arrival lags across "
            "chirp frequencies and luminosity distances D_L in GWTC against exact Lorentz invariance (Delta c / c = 0) using AIC/BIC and bootstrap CIs."
        ),
        "hypothesis": "Observed arrival coherence constrains sub-luminal/super-luminal Planck dispersion scale below LIV anomaly significance.",
    },
    {
        "key": "st_page_curve_island",
        "title": "Spacetime Probe: Finite-N Page Curve Island Entropy vs Thermal Mixed Null",
        "domain": "Holography & Quantum Spacetime",
        "target_bot": "sciencebot",
        "tension_type": "frontier_conjecture",
        "priority": 0.81,
        "pillar": "frontier_a",
        "cross_pillar": False,
        "question": (
            "Compare random unitary Haar Page-curve entanglement entropy fluctuations and QES island transition sharpness "
            "against thermal Hawking monotonic growth across subsystem dimension ratios and scrambling depths."
        ),
        "hypothesis": "Unitary evaporation bends radiation entropy strictly below thermal linear growth immediately past Page time with O(1/d_B) gap sharpness.",
    },
    {
        "key": "st_lean_kerr_subextremal",
        "title": "Formalize Spacetime Bound: Kerr Sub-Extremality & Horizon Positivity",
        "domain": "General Relativity & Spacetime Geometry",
        "target_bot": "mathwhiz",
        "tension_type": "unproven_law",
        "priority": 0.82,
        "pillar": "frontier_c",
        "cross_pillar": True,
        "question": (
            "Prove formally for all real M > 0 and spin-charge parameters a, Q satisfying a^2 + Q^2 <= M^2 that outer horizon "
            "M + sqrt(M^2 - a^2 - Q^2) >= M and remains strictly bounded below 2*M when a^2 + Q^2 > 0."
        ),
        "hypothesis": "Spin and charge compress the outer Kerr-Newman event horizon relative to the Schwarzschild limit r_s = 2*M.",
    },
    {
        "key": "st_lean_gup_min_length",
        "title": "Formalize Spacetime Bound: GUP Minimal Length via AM-GM Inequality",
        "domain": "Quantum Gravity & Causal Sets",
        "target_bot": "mathwhiz",
        "tension_type": "unproven_law",
        "priority": 0.82,
        "pillar": "frontier_c",
        "cross_pillar": True,
        "question": (
            "Prove formally for all real dp > 0, hbar > 0, beta > 0, l_P > 0 that "
            "hbar/(2*dp) + beta * l_P^2 * dp / hbar >= sqrt(2 * beta) * l_P."
        ),
        "hypothesis": "Quadratic momentum uncertainty implies a strict non-zero Planck minimal length lower bound.",
    },
    {
        "key": "bh_hawking_area_qnm_gwtc",
        "title": "Black Hole Frontier: Hawking Area Theorem & Kerr QNM Ringdown Across GWTC + GWOSC",
        "domain": "Black Hole Physics",
        "target_bot": "sciencebot",
        "tension_type": "frontier_conjecture",
        "priority": 0.86,
        "pillar": "frontier_a",
        "cross_pillar": True,
        "question": (
            "Using `GWTC_CATALOG_PATH` and `kerr_gpu_lab` (`check_hawking_area_theorem`, `kerr_qnm_mode`), "
            "test Hawking's Area Theorem (A_final >= A_1 + A_2) and predicted (2,2,0)/(2,2,1) Kerr ringdown "
            "frequencies across all real binary black hole mergers (including high-SNR GW250114_082203) vs permutation nulls."
        ),
        "hypothesis": "All confident BBH mergers satisfy Delta A / A_init > 0 with radiated energy fraction rising with symmetric mass ratio and aligned spin.",
    },
    {
        "key": "bh_kerr_photon_ring_gpu",
        "title": "Black Hole Frontier: Kerr Photon-Ring Lyapunov Demagnification & Shadow Asymmetry",
        "domain": "Black Hole Physics",
        "target_bot": "sciencebot",
        "tension_type": "frontier_conjecture",
        "priority": 0.85,
        "pillar": "frontier_a",
        "cross_pillar": False,
        "question": (
            "Using `kerr_gpu_lab` (`trace_kerr_photons_gpu`, `kerr_shadow_curve`, `kerr_lyapunov_exponent`), "
            "sweep Kerr spin a_* in [0, 0.99] and verify whether numerically ray-traced critical capture impact parameters "
            "and shadow centroid shift match analytical Bardeen curves and EHT M87*/Sgr A* bounds within <1%."
        ),
        "hypothesis": "Kerr spin shifts shadow centroid monotonically while shrinking prograde Lyapunov demagnification below Schwarzschild exp(-pi).",
    },
    {
        "key": "bh_smbh_msigma_eddington_bridge",
        "title": "Black Hole Frontier: SMBH M_BH-sigma Fundamental Plane vs Quasar Eddington Downsizing",
        "domain": "Black Hole Physics",
        "target_bot": "sciencebot",
        "tension_type": "frontier_conjecture",
        "priority": 0.85,
        "pillar": "frontier_b",
        "cross_pillar": True,
        "question": (
            "Using real `smbh_msigma` (van den Bosch 2016) and `smbh_quasars` (Shen+ DR7, N=5,000) via `OPEN_CATALOGS_MANIFEST`, "
            "test whether host effective radius `log_re_kpc` adds significant residual variance to M_BH-sigma and whether "
            "quasar Eddington ratios scale cleanly with redshift controlling for `log_lbol` across Discovery vs Holdout splits."
        ),
        "hypothesis": "Velocity dispersion dominates local SMBH mass scaling while high-z luminous quasars exhibit elevated Eddington ratios.",
    },
]

_FOLLOWUP_REGIMES: List[Dict[str, Any]] = [
    {
        "key": "unruh_horizon_spectrum",
        "title": "Spacetime Follow-Up: Unruh Acceleration Temperature vs Vacuum Dispersion Tail",
        "domain": "Holography & Quantum Spacetime",
        "target_bot": "sciencebot",
        "question": "Test whether finite-duration Rindler detector response deviates from thermal Planckian Unruh temperature T_U = hbar*a/(2*pi*c*k_B) under non-adiabatic switching.",
        "hypothesis": "Non-adiabatic switching produces high-frequency non-thermal power-law tails that vanish in the long-time limit.",
    },
    {
        "key": "adm_energy_radiation_balance",
        "title": "Spacetime Follow-Up: ADM Mass-Energy Budget Across GWTC Merger Remnants",
        "domain": "Fabric of Spacetime",
        "target_bot": "sciencebot",
        "question": "Evaluate total radiated gravitational-wave energy fractional efficiency (M_1 + M_2 - M_final)/(M_1 + M_2) across GWTC spin-orbit orientations vs EOB/NR fitting formulas.",
        "hypothesis": "Aligned-spin prograde mergers radiate significantly higher ADM mass fraction than anti-aligned mergers at fixed symmetric mass ratio eta.",
    },
    {
        "key": "lense_thirring_spin_precession",
        "title": "Spacetime Follow-Up: Frame-Dragging Precession (chi_p) Selection in Binary Mergers",
        "domain": "General Relativity & Spacetime Geometry",
        "target_bot": "sciencebot",
        "question": "Test in `GWTC_CATALOG_PATH` whether in-plane spin-orbit frame dragging chi_p correlates with total binary mass or mass ratio q beyond isotropic spin priors.",
        "hypothesis": "Elevated chi_p prefers unequal-mass mergers where spin-orbit precession couples strongly to the spacetime metric.",
    },
    {
        "key": "entanglement_first_law_curvature",
        "title": "Spacetime Follow-Up: Entanglement First Law dS_A = dK vs Linearized Einstein Constraints",
        "domain": "Holography & Quantum Spacetime",
        "target_bot": "sciencebot",
        "question": "Simulate modular Hamiltonian perturbation d<K_A> on ball-shaped causal diamonds in perturbed CFT/lattice states to measure quadratic second-law relative entropy positivity S(rho||sigma) >= 0.",
        "hypothesis": "Relative entropy curvature remains strictly positive and reproduces second-order gravitational energy positivity in the bulk.",
    },
    {
        "key": "qfc_quantum_focusing_expansion",
        "title": "Spacetime Follow-Up: Quantum Focusing Conjecture Generalized Expansion Monotonicity",
        "domain": "Fabric of Spacetime",
        "target_bot": "sciencebot",
        "question": "Check discrete null-geodesic bundle focusing dTheta_gen/dlambda <= 0 when classical Raychaudhuri energy condition fails in squeezed coherent states.",
        "hypothesis": "The quantum entanglement entropy second derivative compensates classical NEC violations to preserve generalized focusing monotonicity.",
    },
    {
        "key": "causal_diamond_volume_fluctuation",
        "title": "Spacetime Follow-Up: Poisson Causal-Diamond Volume Fluctuations vs Holographic N^(1/2)",
        "domain": "Quantum Gravity & Causal Sets",
        "target_bot": "sciencebot",
        "question": "Test whether discrete causal-set spacetime volume fluctuations follow standard Poisson sqrt(V) scaling vs holographic area-suppressed variance under finite Lorentz boosts.",
        "hypothesis": "Lorentz-invariant causal-set sprinklings exhibit variance scaling strictly anchored to invariant diamond 4-volume.",
    },
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_st_id(prefix: str, text: str) -> str:
    digest = hashlib.sha1((text or "").encode("utf-8", errors="ignore")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def is_spacetime_topic(domain: str = "", title: str = "", question: str = "", source: str = "") -> bool:
    """Return True when a tension belongs to Lawrence's Fabric of Spacetime program."""
    if str(source or "").startswith("spacetime"):
        return True
    blob = f"{domain} {title} {question}".lower()
    return any(kw in blob for kw in SPACETIME_KEYWORDS)


def seed_spacetime_questions(conn: sqlite3.Connection) -> int:
    """Idempotently seed Lawrence's core Fabric of Spacetime questions without overriding resolved work."""
    now = _now_iso()
    added = 0
    for item in SPACETIME_SEED_QUESTIONS:
        tid = _stable_st_id("t_st", item["key"])
        if conn.execute("SELECT id FROM tensions WHERE id = ?", (tid,)).fetchone():
            continue
        conn.execute(
            """
            INSERT INTO tensions(
                id, title, domain, target_bot, tension_type, question, hypothesis,
                priority, status, attempts, source, metadata_json, created_at
            )
            VALUES(?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', 0, 'spacetime_frontier', ?, ?)
            """,
            (
                tid,
                item["title"][:160],
                item["domain"][:80],
                item["target_bot"],
                item["tension_type"],
                item["question"][:900],
                item["hypothesis"][:500],
                float(item["priority"]),
                json.dumps({
                    "spacetime_key": item["key"],
                    "pillar": item.get("pillar", "frontier_a"),
                    "cross_pillar": bool(item.get("cross_pillar", False)),
                }),
                now,
            ),
        )
        added += 1
    return added


def _insert_question_if_novel(
    conn: sqlite3.Connection,
    *,
    title: str,
    domain: str,
    target_bot: str,
    question: str,
    hypothesis: str,
    priority: float,
    source: str,
    meta: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    clean_title = " ".join((title or "").split())[:160]
    if not clean_title or not (question or "").strip():
        return None
    norm_low = clean_title.lower()
    existing = conn.execute("SELECT id FROM tensions WHERE lower(title) = ?", (norm_low,)).fetchone()
    if existing:
        return None
    tid = _stable_st_id("t_st_q", f"{target_bot}:{norm_low}")
    if conn.execute("SELECT id FROM tensions WHERE id = ?", (tid,)).fetchone():
        return None
    bot = target_bot if target_bot in ("sciencebot", "mathwhiz") else "sciencebot"
    tt = "unproven_law" if bot == "mathwhiz" else "frontier_conjecture"
    conn.execute(
        """
        INSERT INTO tensions(
            id, title, domain, target_bot, tension_type, question, hypothesis,
            priority, status, attempts, source, metadata_json, created_at
        )
        VALUES(?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', 0, ?, ?, ?)
        """,
        (
            tid,
            clean_title,
            (domain or "Fabric of Spacetime")[:80],
            bot,
            tt,
            (question or clean_title)[:900],
            (hypothesis or "")[:500],
            max(0.70, min(0.90, float(priority))),
            source[:64],
            json.dumps(meta or {"spacetime_followup": True}),
            _now_iso(),
        ),
    )
    return tid


def generate_spacetime_followups(
    conn: sqlite3.Connection,
    *,
    focus: str = "",
    limit: int = 3,
    use_llm: bool = False,
    llm_caller: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Synthesize next-step Fabric of Spacetime questions grounded in Lawrence's verdicts & uncovered regimes."""
    target_n = max(1, min(8, int(limit)))
    created: List[Dict[str, Any]] = []

    recent_rows = conn.execute(
        """
        SELECT t.id, t.title, t.domain, t.status, t.question, t.hypothesis,
               tv.verdict, tv.summary AS verdict_summary, tv.extracted_equation
        FROM tensions t
        LEFT JOIN test_verdicts tv ON tv.id = (
            SELECT MAX(id) FROM test_verdicts WHERE tension_id = t.id
        )
        WHERE t.status IN ('RESOLVED', 'REFUTED')
        ORDER BY COALESCE(t.resolved_at, t.created_at) DESC
        LIMIT 12
        """
    ).fetchall()
    st_history = [
        dict(r)
        for r in recent_rows
        if is_spacetime_topic(str(r["domain"] or ""), str(r["title"] or ""), str(r["question"] or ""))
    ]

    eq_rows = conn.execute(
        "SELECT name, lhs_expr, rhs_expr, status FROM equations "
        "WHERE pillar IN ('frontier_a', 'frontier_b') AND status != 'REFUTED' "
        "ORDER BY updated_at DESC LIMIT 8"
    ).fetchall()
    open_titles = [
        str(r["title"])
        for r in conn.execute(
            "SELECT title FROM tensions WHERE status IN ('OPEN', 'ASSIGNED') ORDER BY created_at DESC LIMIT 20"
        ).fetchall()
    ]

    if use_llm and llm_caller is not None:
        digest = {
            "focus": focus or "Fabric of Spacetime (quantum geometry, causal structure, horizons, dispersion)",
            "recent_spacetime_verdicts": [
                {
                    "title": r["title"],
                    "status": r["status"],
                    "verdict": r.get("verdict"),
                    "summary": (r.get("verdict_summary") or "")[:200],
                    "equation": r.get("extracted_equation") or "",
                }
                for r in st_history[:5]
            ],
            "rosetta_equations": [f"{e['name']}: {e['lhs_expr']} = {e['rhs_expr']} [{e['status']}]" for e in eq_rows],
            "already_queued": open_titles[:10],
        }
        prompt = (
            "You are Lawrence's Spacetime Frontier Synthesizer. Based on these resolved spacetime results "
            "(both CONFIRMED findings and HONEST_NULL/REFUTED boundaries) and Rosetta equations, propose "
            f"{target_n} genuinely NEW, falsifiable follow-up questions about the fabric of spacetime.\n"
            "Available datasets/tools: real 282-event LIGO/Virgo/KAGRA GWTC catalog, real 4096 Hz LIGO .hdf5 strain files, "
            "Pantheon+SH0ES supernovae, Python/SymPy numerical causal-set/quantum simulations, and Lean 4 formal proofs (`mathwhiz`).\n\n"
            f"State Digest:\n{json.dumps(digest, ensure_ascii=False)[:2400]}\n\n"
            "Return STRICT valid JSON only:\n"
            '{"questions": [{"title": "...", "domain": "Fabric of Spacetime|Gravitational-Wave Astrophysics|Black Hole Physics|Cosmology|Quantum Gravity & Causal Sets|Holography & Quantum Spacetime", '
            '"target_bot": "sciencebot|mathwhiz", "question": "...", "hypothesis": "...", "priority": 0.84}]}'
        )
        try:
            payload = llm_caller(prompt)
        except Exception:
            payload = None
        if isinstance(payload, dict):
            for qitem in (payload.get("questions") or [])[:target_n]:
                if not isinstance(qitem, dict):
                    continue
                tid = _insert_question_if_novel(
                    conn,
                    title=str(qitem.get("title") or ""),
                    domain=str(qitem.get("domain") or "Fabric of Spacetime"),
                    target_bot=str(qitem.get("target_bot") or "sciencebot").lower(),
                    question=str(qitem.get("question") or ""),
                    hypothesis=str(qitem.get("hypothesis") or ""),
                    priority=float(qitem.get("priority") or 0.84),
                    source="spacetime_llm",
                    meta={"spacetime_llm": True, "focus": focus},
                )
                if tid:
                    created.append({"id": tid, "title": str(qitem.get("title")), "source": "spacetime_llm"})

    # Evidence-driven escalation from resolved/refuted verdicts when LLM is off or below target_n
    for hist in st_history:
        if len(created) >= target_n:
            break
        base_title = str(hist.get("title") or "Spacetime Law").strip()
        is_refuted = str(hist.get("status") or "") == "REFUTED" or "NULL" in str(hist.get("verdict") or "").upper()
        if is_refuted:
            f_title = f"Spacetime Null Refinement: Sub-Regime & Exclusion Limit for {base_title[:85]}"
            f_q = (
                f"Previous test on `{base_title}` returned `{hist.get('verdict') or 'REFUTED'}` "
                f"({(hist.get('verdict_summary') or '')[:160]}). Slice by redshift/mass/frequency regime and compute "
                "95% exclusion upper bounds or check whether nonlinear sub-leading terms survive permutation nulls."
            )
            f_h = "Tighter stratified upper-bound exclusion either closes the anomaly cleanly or isolates a high-SNR boundary regime."
        else:
            f_title = f"Spacetime Stress-Test: Extremal Breakdown & Cross-Catalog Check for {base_title[:78]}"
            f_q = (
                f"Following confirmation of `{base_title}` ({(hist.get('verdict_summary') or '')[:160]}), "
                "test asymptotic high-spin/high-redshift breakdown limits and run out-of-sample permutation validation across independent catalogs."
            )
            f_h = "Out-of-sample and extremal-limit checks separate fundamental spacetime curvature scaling from finite-sample bias."
        tid = _insert_question_if_novel(
            conn,
            title=f_title,
            domain=str(hist.get("domain") or "Fabric of Spacetime"),
            target_bot="sciencebot",
            question=f_q,
            hypothesis=f_h,
            priority=0.83,
            source="spacetime_followup",
            meta={"parent_tension_id": hist["id"], "spacetime_followup": True},
        )
        if tid:
            created.append({"id": tid, "title": f_title, "source": "spacetime_followup"})

    # Custom user focus fallback if specified and not yet covered
    if len(created) < target_n and (focus or "").strip():
        cf = " ".join(focus.split())[:100]
        f_title = f"Spacetime Focus Investigation: {cf}"
        tid = _insert_question_if_novel(
            conn,
            title=f_title,
            domain="Fabric of Spacetime",
            target_bot="sciencebot",
            question=(
                f"Formulate a quantitative hypothesis and comparative Python test investigating `{cf}` "
                "against real LIGO/GWTC/Pantheon+ catalogs or discrete/quantum spacetime simulations with strict null controls."
            ),
            hypothesis=f"Quantitative metric, entropy, or dispersion signature in `{cf}` discriminates competing spacetime models.",
            priority=0.86,
            source="spacetime_focus",
            meta={"focus": cf, "spacetime_followup": True},
        )
        if tid:
            created.append({"id": tid, "title": f_title, "source": "spacetime_focus"})

    # Deterministic rotation through deeper uncovered spacetime regimes (zero repeats)
    seed_spaced = seed_spacetime_questions(conn)
    for reg in _FOLLOWUP_REGIMES:
        if len(created) >= target_n:
            break
        tid = _insert_question_if_novel(
            conn,
            title=reg["title"],
            domain=reg["domain"],
            target_bot=reg["target_bot"],
            question=reg["question"],
            hypothesis=reg["hypothesis"],
            priority=0.82,
            source="spacetime_regime",
            meta={"regime_key": reg["key"], "spacetime_followup": True},
        )
        if tid:
            created.append({"id": tid, "title": reg["title"], "source": "spacetime_regime"})

    return {
        "ok": True,
        "seeded_core": seed_spaced,
        "created_count": len(created),
        "created": created,
    }


def get_spacetime_summary(conn: sqlite3.Connection, *, limit: int = 20) -> Dict[str, Any]:
    """Return Lawrence's active, queued, and resolved Fabric of Spacetime research state."""
    rows = conn.execute(
        """
        SELECT t.id, t.title, t.domain, t.target_bot, t.tension_type, t.question, t.hypothesis,
               t.priority, t.status, t.attempts, t.source, t.created_at, t.assigned_at, t.resolved_at,
               tv.verdict, tv.summary AS verdict_summary, tv.extracted_equation
        FROM tensions t
        LEFT JOIN test_verdicts tv ON tv.id = (
            SELECT MAX(id) FROM test_verdicts WHERE tension_id = t.id
        )
        ORDER BY t.created_at DESC
        LIMIT 250
        """
    ).fetchall()
    st_rows = [
        dict(r)
        for r in rows
        if is_spacetime_topic(str(r["domain"] or ""), str(r["title"] or ""), str(r["question"] or ""), str(r["source"] or ""))
    ]
    counts: Dict[str, int] = {"OPEN": 0, "ASSIGNED": 0, "RESOLVED": 0, "REFUTED": 0}
    for r in st_rows:
        st = str(r.get("status") or "OPEN").upper()
        counts[st] = counts.get(st, 0) + 1

    eq_rows = conn.execute(
        "SELECT id, name, domain, pillar, lhs_expr, rhs_expr, status, regime "
        "FROM equations WHERE domain LIKE '%Spacetime%' OR domain LIKE '%Black Hole%' "
        "OR domain LIKE '%Causal%' OR domain LIKE '%Holograph%' "
        "OR id IN ('eq_jacobson_clausius', 'eq_bousso_covariant', 'eq_gup_min_length', "
        "'eq_holographic_foam_phase', 'eq_bekenstein_hawking_entropy', 'eq_planck_length', "
        "'eq_kerr_horizon_area', 'eq_hawking_temp') "
        "ORDER BY updated_at DESC LIMIT ?",
        (max(5, int(limit)),),
    ).fetchall()
    return {
        "ok": True,
        "counts": counts,
        "active_queue": [r for r in st_rows if r.get("status") in ("OPEN", "ASSIGNED")][:limit],
        "recent_outcomes": [r for r in st_rows if r.get("status") in ("RESOLVED", "REFUTED")][:limit],
        "spacetime_equations": [dict(r) for r in eq_rows],
    }
