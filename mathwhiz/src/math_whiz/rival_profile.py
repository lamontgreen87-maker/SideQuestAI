"""Per-Node Rival Fighting Styles & Independent Brain Divergence for Multi-PC MathWhiz Clusters.

Keeps every MathWhiz node "made the same" (same engine, 4-Worker Cooperative Proof Cluster,
3-Stage Critic, Stumper Challenger via `sync_makeup`) while giving each computer its own:
  1. Distinct Fighting Style (track specialization, Lean 4 strategy bias, decomposer angle,
     and stumper trap specialty) so PvP duels are genuinely asymmetric & challenging.
  2. Independent PyTorch Brain option (`independent_brain=True` disables `sync_brain` weight
     cloning while keeping discoveries, proved theorems, bridges, and code synced).
  3. Node-unique Stage 8 queue ordering (specialty tracks first + per-node deterministic hash)
     so two PCs conquer different slices of the frontier instead of duplicating work.
"""
from __future__ import annotations

import hashlib
from typing import Any, Sequence

from math_whiz.memory import ExperienceStore
from math_whiz.peer_sync import get_node_identity, get_peer_config, save_peer_config

RIVAL_PROFILES: dict[str, dict[str, Any]] = {
    "algebra_tactician": {
        "style": "algebra_tactician",
        "label": "Algebraic Tactician",
        "icon": "⚔️",
        "short": "Algebra • NT • SOS",
        "specialty_tracks": ["putnam_algebra", "number_theory", "defi_invariants", "open_conjecture_queue"],
        "strategy_a": "Algebraic Tactician: ring_nf, nlinarith [sq_nonneg ...], positivity, field_simp, omega, norm_num",
        "strategy_b": "SOS / Factoring / Modular cuts: factor, zify, mod_cases, calc, linarith",
        "decomposer_bias": (
            "RIVAL STYLE = ALGEBRAIC TACTICIAN: Favor sharp algebraic, sum-of-squares, factoring, "
            "or modular-arithmetic helper lemmas."
        ),
        "stumper_specialty": (
            "nested radicals, extraneous-root rational traps, symmetric Olympiad inequalities, "
            "and hidden polynomial substitutions"
        ),
    },
    "analytic_architect": {
        "style": "analytic_architect",
        "label": "Analytic Architect",
        "icon": "🧭",
        "short": "Analysis • Physics • Geometry",
        "specialty_tracks": ["analytic_calculus", "math_physics", "geometry", "open_conjecture_queue"],
        "strategy_a": "Analytic & Structural Architect: by_cases, by_contra, calc, induction, simp, aesop, linarith",
        "strategy_b": "Calculus / Transcendental / Norm bounds: Real.exp/log/cos bounds, deriv, norm_add_sq, continuity",
        "decomposer_bias": (
            "RIVAL STYLE = ANALYTIC & STRUCTURAL ARCHITECT: Favor case-split, monotonicity, "
            "transcendental/trig/exp bounds, norm identities, or induction helper lemmas."
        ),
        "stumper_specialty": (
            "coupled transcendental log/exp/trig equations, absolute-value branch splits, "
            "and physics-inspired nonlinear constraints"
        ),
    },
    "frontier_explorer": {
        "style": "frontier_explorer",
        "label": "Frontier Explorer",
        "icon": "🔭",
        "short": "Open Conjectures • Physics",
        "specialty_tracks": ["open_conjecture_queue", "math_physics", "geometry", "putnam_algebra"],
        "strategy_a": "Frontier Explorer: by_contra, rcases, obtain, calc chains, Mathlib lemma retrieval + aesop",
        "strategy_b": "Counterexample-guided decomposition: isolate tight boundary cases + nlinarith/field_simp",
        "decomposer_bias": (
            "RIVAL STYLE = FRONTIER EXPLORER: Decompose hard open conjectures into tight boundary-case "
            "or reduction bridge lemmas."
        ),
        "stumper_specialty": (
            "boundary-case traps, near-singular coupled systems, and deceptive non-real/extraneous edge cases"
        ),
    },
    "balanced": {
        "style": "balanced",
        "label": "Balanced Generalist",
        "icon": "⚖️",
        "short": "All Tracks Equal",
        "specialty_tracks": ["putnam_algebra", "analytic_calculus", "number_theory", "math_physics", "geometry", "open_conjecture_queue"],
        "strategy_a": "Direct algebraic / inequality search (ring_nf, nlinarith, positivity, field_simp, omega)",
        "strategy_b": "Alternative strategy: split cases (by_cases / rcases), rewrite via calc chain, or by_contra + nlinarith",
        "decomposer_bias": "RIVAL STYLE = BALANCED: Choose whichever 2 helper lemmas maximize proof progress.",
        "stumper_specialty": "mixed nonlinear radicals, coupled systems, and domain-restriction traps",
    },
}


def _default_style_for_node(node_id: str, hostname: str) -> str:
    h_low = (hostname or "").lower()
    if any(tok in h_low for tok in ("ncghome", "gaming")):
        return "algebra_tactician"
    if any(tok in h_low for tok in ("desktop-gpm", "ser5", "beelink")):
        return "analytic_architect"
    digest = hashlib.sha256((node_id or hostname or "default").encode("utf-8")).digest()[0]
    return "algebra_tactician" if (digest % 2 == 0) else "analytic_architect"


def get_rival_profile(store: ExperienceStore) -> dict[str, Any]:
    """Return this PC's active rival fighting style + brain independence status."""
    ident = get_node_identity(store)
    saved = store.get_app_setting("rival_profile", {})
    saved_style = str(saved.get("style") or "").strip().lower() if isinstance(saved, dict) else ""
    if saved_style not in RIVAL_PROFILES:
        saved_style = _default_style_for_node(str(ident.get("node_id") or ""), str(ident.get("hostname") or ""))
    prof = dict(RIVAL_PROFILES[saved_style])
    peer_cfg = get_peer_config(store)
    prof["node_id"] = str(ident.get("node_id") or "")
    prof["hostname"] = str(ident.get("hostname") or "")
    prof["independent_brain"] = not bool(peer_cfg.get("sync_brain", True))
    prof["available_styles"] = [
        {"style": k, "label": f"{v['icon']} {v['label']}", "short": v["short"]}
        for k, v in RIVAL_PROFILES.items()
    ]
    return prof


def set_rival_profile(
    store: ExperienceStore,
    *,
    style: str | None = None,
    independent_brain: bool | None = None,
) -> dict[str, Any]:
    """Update this PC's rival fighting style and/or independent-brain setting."""
    cur = store.get_app_setting("rival_profile", {})
    data = dict(cur) if isinstance(cur, dict) else {}
    if style is not None:
        clean = str(style).strip().lower()
        if clean not in RIVAL_PROFILES:
            raise ValueError(f"Unknown rival style '{style}'. Valid: {sorted(RIVAL_PROFILES)}")
        data["style"] = clean
        store.set_app_setting("rival_profile", data)
    if independent_brain is not None:
        save_peer_config(store, {"sync_brain": not bool(independent_brain)})
    return get_rival_profile(store)


def order_stage8_for_rival(store: ExperienceStore, candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order Stage 8 targets by this PC's specialty tracks first + node-unique tie-breaker hash.

    Ensures two MathWhiz computers naturally attack different theorems in parallel
    instead of duplicating effort on the exact same queue head.
    """
    prof = get_rival_profile(store)
    tracks = list(prof.get("specialty_tracks") or [])
    node_id = str(prof.get("node_id") or "local")

    def _sort_key(row: dict[str, Any]) -> tuple[int, int, int, int, str]:
        trk = str(row.get("track") or "").lower()
        # Higher track_pref = earlier in this rival's specialty list
        track_pref = 0
        for idx, pref_t in enumerate(tracks):
            if pref_t in trk or trk in pref_t:
                track_pref = len(tracks) - idx
                break
        is_open = 1 if row.get("is_external_open") else 0
        is_hard = 1 if int(row.get("difficulty") or 1) >= 2 else 0
        attempts = int(row.get("attempts") or 0)
        # Node-specific deterministic tie-breaker so each PC picks a distinct slice
        qid = int(row.get("id") or 0)
        h_tie = hashlib.sha256(f"{node_id}:{qid}".encode("utf-8")).hexdigest()[:8]
        return (track_pref, is_open, is_hard, attempts, h_tie)

    return sorted(list(candidates), key=_sort_key, reverse=True)
