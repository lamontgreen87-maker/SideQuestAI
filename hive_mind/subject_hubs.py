"""Canonical Subject Hub taxonomy & clean grouping helpers for SideQuestAI.

Maps disparate raw dispatch domains (`400+` variants), Living Universe Textbook
parts (`Part 0` through `Part XVI + Appendix`), Rosetta equations, and Classroom
master pages into 10 consistent Subject Hubs plus clean MathBot sub-groups.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Tuple

SUBJECT_HUBS: List[Dict[str, str]] = [
    {
        "id": "physics_foundations",
        "icon": "⚙️",
        "label": "Core Physics & Mechanics",
        "short": "Core Physics",
        "description": "Kinematics, Newton's laws, energy, orbits, thermodynamics, fluids, waves & classical electromagnetism.",
    },
    {
        "id": "gravity_relativity",
        "icon": "🕳️",
        "label": "Gravity, Black Holes & GWTC",
        "short": "Gravity & GWTC",
        "description": "General relativity, Kerr horizons, Hawking radiation, gravitational-wave strain & LIGO/Virgo/KAGRA data.",
    },
    {
        "id": "cosmology_astro",
        "icon": "🔭",
        "label": "Cosmology, Stars & Exoplanets",
        "short": "Cosmology & Stars",
        "description": "Cosmic expansion, CMB/BBN, dark matter halos, stellar evolution, neutron stars & exoplanetary systems.",
    },
    {
        "id": "quantum_matter",
        "icon": "⚛️",
        "label": "Quantum, Atomic & Condensed Matter",
        "short": "Quantum & Matter",
        "description": "Wave mechanics, QFT, nuclear physics, semiconductors, superconductivity, topology & optical lasers.",
    },
    {
        "id": "mathematics_core",
        "icon": "📐",
        "label": "Core & Applied Mathematics",
        "short": "Core Math",
        "description": "Algebra, calculus, linear algebra, ODEs, probability, information entropy, complex analysis & discrete math.",
    },
    {
        "id": "frontier_math",
        "icon": "🧮",
        "label": "Lean 4 Proofs & Open Conjectures",
        "short": "Lean 4 & Frontiers",
        "description": "Formal MathBot Lean 4 theorems, Olympiad inequalities, geometry & Millennium Prize open conjectures.",
    },
    {
        "id": "chemistry",
        "icon": "⚗️",
        "label": "Chemistry & Materials",
        "short": "Chemistry",
        "description": "Atomic orbitals, chemical thermodynamics (Gibbs), reaction kinetics, equilibrium, acids/bases & electrochemistry.",
    },
    {
        "id": "biology_neuro",
        "icon": "🧬",
        "label": "Biology, Neuroscience & Medicine",
        "short": "Bio & Neuro",
        "description": "Enzyme catalysis, neural action potentials, population dynamics, genetics, metabolic scaling & evolution.",
    },
    {
        "id": "earth_climate",
        "icon": "🌍",
        "label": "Earth, Geophysics & Climate",
        "short": "Earth & Climate",
        "description": "Radiative balance, greenhouse forcing, seismic wave propagation, ocean-atmosphere fluids & planetary cycles.",
    },
    {
        "id": "computing_ai",
        "icon": "💻",
        "label": "Computing, AI & Control",
        "short": "Computing & AI",
        "description": "Algorithmic complexity, neural scaling laws, information coding, reinforcement learning & feedback control.",
    },
]

_HUB_BY_ID: Dict[str, Dict[str, str]] = {h["id"]: h for h in SUBJECT_HUBS}

_PART_DEFAULT_HUB: Dict[int, str] = {
    0: "physics_foundations",
    1: "gravity_relativity",
    2: "cosmology_astro",
    3: "physics_foundations",
    4: "physics_foundations",
    5: "gravity_relativity",
    6: "frontier_math",
    7: "physics_foundations",
    8: "quantum_matter",
    9: "quantum_matter",
    10: "cosmology_astro",
    11: "biology_neuro",
    12: "mathematics_core",
    13: "frontier_math",
    14: "mathematics_core",
    15: "chemistry",
    16: "biology_neuro",
    17: "earth_climate",
    18: "computing_ai",
}

_KEYWORD_HUB_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("computing_ai", (
        "machine learning", "artificial intelligence", "deep learning", "llm", "nlp",
        "reinforcement learning", "robot", "control theory", "computer science",
        "software engineering", "queueing", "algorithm", "computing", "neural scaling",
        "chinchilla", "pid control", "lqr", "gradient descent", "transformer",
        "error-correcting", "hamming code", "computational complexity", "big-o",
    )),
    ("biology_neuro", (
        "biology", "biolog", "biochemistry", "protein", "enzyme", "michaelis",
        "kleiber", "neuroscience", "cognitive", "hodgkin", "huxley", "medicine",
        "genom", "dna", "genetics", "hardy-weinberg", "lotka-volterra",
        "predator-prey", "ecology", "metabolic", "eigen", "evolutionary",
        "agriculture",
    )),
    ("chemistry", (
        "chemistry", "astrochemistry", "computational chemistry", "chemical physics",
        "materials science", "arrhenius", "gibbs", "nernst", "electrochem",
        "stoichiometry", "acid-base", "ph buffer", "equilibrium constant",
        "le chatelier", "orbital", "cataly", "bond energy", "molecular reaction",
        "nanoparticle",
    )),
    ("earth_climate", (
        "geophys", "earthquake", "seismolog", "seismic", "climate", "earth observation",
        "greenhouse", "radiative balance", "carbon-silicate", "atmosphere", "atmospheric",
        "thermohaline", "plate tectonic", "rossby", "hazard", "planet earth", "ocean",
    )),
    ("gravity_relativity", (
        "gravitational", "gwtc", "gwosc", "ligo", "virgo",
        "kagra", "black hole", "black-hole", "kerr", "schwarzschild", "hawking",
        "ringdown", "qnm", "chirp mass", "inspiral", "merger", "general relativity",
        "special relativity", "lorentz", "redshift", "frame-dragging", "isco",
        "horizon", "birefringent photon", "gw170817", "gw190521", "gw190814",
        "eht", "sgr a*", "christodoulou", "page curve", "bekenstein",
    )),
    ("quantum_matter", (
        "quantum", "condensed matter", "superconduct", "bcs ", "berry phase",
        "hall conductance", "semiconductor", "band gap", "photoelectric", "laser",
        "nuclear", "atom", "bohr", "rydberg", "compton", "de broglie", "heisenberg",
        "qft", "cft", "chromodynamics", "qcd", "holograph", "string theory", "axion",
        "high-energy physics", "twisted bilayer", "spin", "magnetism", "lattice",
        "optics", "photon", "maxwell", "coulomb", "faraday", "rc circuit",
        "electromagnetism", "cyclotron", "bragg",
    )),
    ("cosmology_astro", (
        "cosmolog", "astrophys", "astronomy", "exoplanet", "supernova", "hubble",
        "lcdm", "dark matter", "dark-matter", "galaxy", "galaxies", "stellar",
        "star", "chandrasekhar", "buchdahl", "neutron star", "pulsar", "eddington",
        "jeans instability", "agn", "quasar", "nucleosynthesis", "cmb", "baryon",
        "inflation", "solar", "planetary", "roman", "lisa",
    )),
    ("frontier_math", (
        "lean 4", "lean4", "mathbot", "minif2f", "bridge #", "conjecture",
        "millennium", "riemann hypothesis", "yang-mills", "navier-stokes 3d",
        "sphere_power", "british_flag", "coercive form", "nesbitt", "titu",
    )),
    ("mathematics_core", (
        "mathematics", "math", "algebra", "trigonometry", "calculus", "integral",
        "derivative", "eigenvalue", "matrix", "matrices", "differential equation",
        "ode", "probability", "bayes", "statistics", "statistical", "fourier",
        "shannon entropy", "noether", "logistic growth", "gaussian curvature",
        "complex analysis", "discrete math", "graph theory", "numerical method",
        "optimization", "geometry", "inequality", "number theory",
    )),
    ("physics_foundations", (
        "mechanics", "kinematics", "newton", "friction", "kinetic energy",
        "momentum", "impulse", "torque", "circular motion", "kepler", "harmonic",
        "virial", "lagrange", "fluid", "bernoulli", "reynolds", "kolmogorov",
        "diffusion", "brownian", "thermodynamic", "carnot", "ideal gas", "calorimetry",
        "boltzmann", "stefan-boltzmann", "wien", "sound", "acoustic", "stokes flow",
        "doppler", "physics",
    )),
]


def get_hub_meta(hub_id: str) -> Dict[str, str]:
    """Return canonical display dictionary for a subject hub ID."""
    return dict(_HUB_BY_ID.get(hub_id, _HUB_BY_ID["physics_foundations"]))


def classify_text_to_hub(text: str, *, default_hub: str = "physics_foundations") -> str:
    """Classify free-form domain/title/topic text into one of `SUBJECT_HUBS`."""
    blob = f" {(text or '').lower()} "
    if not blob.strip():
        return default_hub
    for hub_id, kws in _KEYWORD_HUB_RULES:
        if any(kw in blob for kw in kws):
            return hub_id
    return default_hub


def classify_article_hub(article: Mapping[str, Any]) -> Dict[str, str]:
    """Classify a ScienceBot dispatch article into a clean Subject Hub."""
    dom = str(article.get("domain") or "").strip()
    title = str(article.get("title") or "").strip()
    # Try domain first cleanly so domain signal wins when unambiguous; fallback to domain + title.
    hub_id = classify_text_to_hub(dom, default_hub="")
    if not hub_id:
        hub_id = classify_text_to_hub(f"{dom} {title}", default_hub="cosmology_astro" if "gw" in dom.lower() else "physics_foundations")
    return get_hub_meta(hub_id)


def classify_mathbot_subgroup(title: str) -> str:
    """Assign each Part XII MathBot Lean 4 proof to a clean readable chapter group."""
    t = (title or "").lower()
    if any(k in t for k in (
        "geom", "euclid", "triangle", "sphere", "circumcenter", "projection",
        "orthogonal", "thales", "british_flag", "british flag", "cosines", "midpoint",
        "tangent", "pythagorean", "similarity", "angle sum", "affine",
        "circle inversion", "ptolemy", "apollonius", "polarization identity",
        "metric perimeter", "betweenness", "convex segment", "quadrilateral", "rectangle",
    )):
        return "Euclidean & Metric Geometry Proofs"
    if any(k in t for k in (
        "numbertheory", "mathd_numbertheory", "modular", "zmod", "prime",
        "gcd", "divisib", "congruence", "mod 4",
    )):
        return "Number Theory & Modular Arithmetic"
    if any(k in t for k in (
        "am-gm", "nesbitt", "titu", "cauchy", "coercive", "inequality",
        "sum of squares", "sum-of-squares", "sos", "quadratic", "non-negative",
        "non-negativity", "positivity", "algebra", "mathd_algebra", "radical",
        "squared differences", "yang-mills",
    )):
        return "Algebraic Identities & Olympiad Inequalities"
    if any(k in t for k in (
        "logtan", "trig", "calculus", "limit", "series", "integral",
        "derivative", "grad8_", "transcendental", "riemann",
    )):
        return "Calculus, Analysis & Transcendental Sums"
    return "Formal Bridges & Proof Synthesis"


def clean_mathbot_display_title(title: str) -> Tuple[str, str]:
    """Return (clean_title, bridge_tag) stripping noisy MathBot hash prefixes for UI clarity."""
    raw = str(title or "").strip()
    tags: List[str] = []
    for m in re.finditer(r"\[Bridge\s*#?(\d+)\]", raw, re.I):
        tags.append(f"Bridge #{m.group(1)}")
    s = re.sub(r"^MathBot\s+(?:Lean\s*4\s+)?Proof\s*:\s*", "", raw, flags=re.I)
    s = re.sub(r"\[Bridge\s*#?\d+\]\s*", "", s, flags=re.I).strip()
    s = re.sub(r"^grad8_logtan_([0-9a-f]{4,}).*$", lambda m: f"Trigonometric-Log Inequality Family ({m.group(1)})", s, flags=re.I)
    s = re.sub(r"^Geometry:\s*geom6_euclid_([a-z0-9_]+)$", lambda m: f"Euclidean Geometry: {m.group(1).replace('_', ' ').title()}", s, flags=re.I)
    return (s or raw), (", ".join(tags[:2]) if tags else "")


def classify_lesson_hub(item: Mapping[str, Any]) -> Dict[str, str]:
    """Classify a Textbook lesson/chapter or Classroom master page into a Subject Hub."""
    lid = str(item.get("id") or item.get("lesson_id") or "").lower()
    cid = str(item.get("chapter_id") or "").lower()
    title = str(item.get("title") or item.get("chapter_title") or "")
    part_raw = item.get("part_num")
    part_num = int(part_raw) if part_raw is not None and str(part_raw).strip() != "" else -1
    pillar = str(item.get("pillar") or "").lower()

    hub_id = ""
    if part_num == 13 or lid.startswith("les_mw_") or cid.startswith("ch_mw_") or "mathbot" in title.lower() or part_num == 6:
        hub_id = "frontier_math"
    elif part_num in (15, 16, 17, 18):
        hub_id = _PART_DEFAULT_HUB[part_num]
    elif part_num == 11:
        # Split legacy Part X (Chemistry + Biology + Earth) cleanly per topic
        hub_id = classify_text_to_hub(f"{lid} {title}", default_hub="chemistry")
    elif part_num in (8, 9):
        # Classical optics/circuits in Part VII (photon/semiconductor/laser -> quantum_matter; RC/Faraday/EM1 -> physics_foundations or quantum_matter)
        if part_num == 8 and any(k in f"{lid} {title}".lower() for k in ("coulomb", "lorentz", "faraday", "rc circuit", "bragg")):
            hub_id = "physics_foundations"
        else:
            hub_id = "quantum_matter"
    elif part_num == 12:
        if any(k in f"{lid} {title}".lower() for k in ("hamming", "error-correcting")):
            hub_id = "computing_ai"
        else:
            hub_id = "mathematics_core"
    elif part_num == 14 or pillar == "math" or lid.startswith("les_math"):
        hub_id = "mathematics_core"
    elif part_num in _PART_DEFAULT_HUB:
        hub_id = _PART_DEFAULT_HUB[part_num]
    else:
        hub_id = classify_text_to_hub(f"{lid} {cid} {title}", default_hub="physics_foundations")

    meta = get_hub_meta(hub_id)
    if part_num == 13 or hub_id == "frontier_math":
        clean_t, btag = clean_mathbot_display_title(title)
        meta["math_group"] = classify_mathbot_subgroup(title) if part_num == 13 else "Millennium & Open Frontier Conjectures"
        meta["display_title"] = clean_t
        meta["bridge_tag"] = btag
    else:
        meta["math_group"] = ""
        meta["display_title"] = title
        meta["bridge_tag"] = ""
    return meta
