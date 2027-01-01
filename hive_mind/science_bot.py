import asyncio
import contextlib
import gc
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.parse
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from drone import (
    DroneAgent,
    _load_dotenv_if_needed,
    get_active_provider_info,
    set_active_provider,
)

try:
    from mathwhiz_foundation import (
        push_verified_science_to_mathwhiz_async,
        verify_derivation_with_mathwhiz,
    )
except Exception:
    push_verified_science_to_mathwhiz_async = None  # type: ignore[assignment]
    verify_derivation_with_mathwhiz = None  # type: ignore[assignment]

try:
    from codebot import CodeBotEngine, audit_code_ast
    from codebot_tools import build_codebot_tools_note
    from self_improve import ImprovementManager, build_lessons_prompt_note, record_science_lesson
except Exception:
    CodeBotEngine = None  # type: ignore[assignment]
    audit_code_ast = None  # type: ignore[assignment]
    build_codebot_tools_note = None  # type: ignore[assignment]
    ImprovementManager = None  # type: ignore[assignment]
    build_lessons_prompt_note = None  # type: ignore[assignment]
    record_science_lesson = None  # type: ignore[assignment]

SCIENCE_DOMAINS = [
    ("Gravitational Waves & Quasinormal Mode Ringdown", "(cat:gr-qc+OR+cat:astro-ph.HE)+AND+all:ringdown+quasinormal"),
    ("Exoplanet Atmospheres, Radius Valley & Bulk Density", "cat:astro-ph.EP+AND+all:exoplanet+radius+mass"),
    ("Type Ia Supernovae, Hubble Tension & Dark Energy", "cat:astro-ph.CO+AND+all:supernova+Hubble+Pantheon"),
    ("Fabric of Spacetime, Causal Sets & Holography", "(cat:gr-qc+OR+cat:hep-th)+AND+(all:spacetime+OR+all:holographic+OR+all:causal+set)"),
    ("Kerr Black Holes, Frame Dragging & Penrose Process", "(cat:gr-qc+OR+cat:astro-ph.HE)+AND+all:Kerr+spin"),
    ("Neutron Star Equation of State & Tidal Deformability", "(cat:astro-ph.HE+OR+cat:nucl-th)+AND+all:neutron+star+tidal"),
    ("Relativistic Jets, Magnetohydrodynamics & Accretion", "cat:astro-ph.HE+AND+all:magnetohydrodynamics+accretion+jet"),
    ("Quantum Thermodynamics & Fluctuation Theorems", "cat:quant-ph+AND+all:quantum+thermodynamics+work+entropy"),
    ("Condensed Matter Superconductivity & Penetration Depth", "cat:cond-mat.supr-con+AND+all:penetration+depth+critical"),
    ("Nonlinear Dynamics, Orbital Resonance & Chaos", "cat:nlin.CD+AND+all:resonance+lyapunov+orbital"),
    ("Chemical Kinetics, Catalysis & Statistical Mechanics", "cat:physics.chem-ph+AND+all:arrhenius+kinetics+activation"),
    ("Black Hole Shadows, Photon Spheres & Gravitational Lensing", "(cat:gr-qc+OR+cat:astro-ph.HE)+AND+all:gravitational+lensing+photon"),
    ("Hawking Radiation & Horizon Entanglement Entropy", "(cat:gr-qc+OR+cat:hep-th)+AND+all:entanglement+entropy+horizon"),
    ("Compact Binary Population Synthesis & Mass Gaps", "cat:astro-ph.HE+AND+all:binary+black+hole+mass+distribution"),
]

BASE_DIR = Path(__file__).resolve().parent
FEED_FILE = BASE_DIR / "memory" / "science_feed.json"
DB_FILE = BASE_DIR / "memory" / "science.db"
GWTC_CATALOG_FILE = BASE_DIR / "memory" / "gwtc_catalog.json"
GWOSC_STRAIN_MANIFEST = BASE_DIR / "memory" / "gwosc_strain" / "manifest.json"
OPEN_CATALOGS_MANIFEST = BASE_DIR / "memory" / "open_catalogs" / "manifest.json"
PUBLISH_DRAFTS_DIR = BASE_DIR / "memory" / "publishable_drafts"
MAX_FEED_ITEMS = 200
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


@contextlib.contextmanager
def _open_db(db_path: Path = DB_FILE, timeout: float = 30.0):
    """Open SQLite connection, commit/rollback transaction, and explicitly close FD on exit."""
    conn = sqlite3.connect(db_path, timeout=timeout)
    try:
        with conn:
            yield conn
    finally:
        conn.close()

_INDEX_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "using", "based",
    "which", "their", "these", "those", "have", "been", "will", "would", "could",
    "should", "about", "between", "through", "under", "over", "after", "before",
    "when", "where", "what", "why", "how", "more", "most", "some", "such", "than",
    "then", "only", "also", "other", "both", "each", "your", "they", "them", "were",
    "being", "make", "made", "study", "model", "system", "systems", "high",
    "new", "novel", "via", "can", "are", "was", "its", "not", "but", "all", "one",
}


def _strip_json_fences(raw: str) -> str:
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


SCIENCE_ROLE_PROMPTS: Dict[str, str] = {
    "scout": (
        "You are ScienceBot Hypothesis Architect. Keep <think> brief (<120 words). Stay 100% focused on the single assigned paper or catalog slice—never mix unrelated topics. Form every hypothesis via:\n"
        "1. OBSERVE: Concrete empirical measurements, units, and regimes from THIS mission.\n"
        "2. COMPARE: Contrast against a baseline law, sub-population, or null control.\n"
        "3. HYPOTHESIS: Falsifiable mathematical prediction + clean Python numerical test."
    ),
    "writer": (
        "You are ScienceBot Mk3, an Experimental Scientist governed by the 6-Step Scientific Engine. Keep <think> concise (<160 words): "
        "run [1. OBSERVE -> 2. COMPARE -> 3. HYPOTHESIS] and [WHAT <-> HOW <-> WHY] unit/equation check, then immediately output valid JSON. "
        "STRICT COHERENCE RULE: Your `title`, `hypothesis`, `experiment_code`, and `insight` MUST test the EXACT assigned paper or catalog slice—NEVER fall back to GWTC/exoplanet templates on unrelated topics, NEVER invent numbers not printed by your Python script, "
        "assert ONLY `np.isfinite(...)` and physical positivity, and ALWAYS print `PASS` at the end (`VERDICT=CONFIRMED` or `VERDICT=HONEST_NULL`)."
    ),
    "critic": (
        "You are ScienceBot Blind Math & Scientific Method Auditor. Keep <think> concise (<120 words). "
        "Verify governing equations & units in `math_derivation`, clean Python execution & controls in `experiment_code`, "
        "and confirm the conclusion matches the measured numbers (valid negative/null bounds ARE valid science!)."
    ),
    "judge": (
        "You are ScienceBot Concrete Conclusion Synthesizer. Keep <think> concise (<120 words). "
        "Anchor every claim directly in the measured Python numbers to state a concrete quantitative conclusion, and return ONLY valid JSON."
    ),
}


_REFEREE_STOPWORDS = {
    "quantitative", "test", "testing", "using", "from", "with", "that", "this", "for", "and", "the",
    "into", "over", "under", "model", "models", "data", "analysis", "study", "paper", "catalog", "events",
    "event", "mean", "value", "values", "based", "between", "across", "effect", "effects", "system",
    "systems", "regime", "regimes", "state", "states", "order", "first", "second", "two", "high", "low",
    "new", "real", "open", "probe", "slice", "empirical", "observation", "hypothesis", "null", "baseline",
}

_GW_ASTRO_KEYWORDS = {
    "ligo", "virgo", "kagra", "gwtc", "gwosc", "merger", "mergers", "ringdown",
    "quasinormal", "hawking", "kerr", "schwarzschild", "inspiral", "chirp", "strain", "horizon",
}


def _referee_tokens(text: str) -> set[str]:
    return {
        w for w in re.findall(r"[a-z]{4,}", (text or "").lower())
        if w not in _REFEREE_STOPWORDS
    }


def _version_filter_sql(column: str = "sciencebot_version", include_mk3: bool = False) -> str:
    """SQL predicate matching active ScienceBot generations cleanly (mk4..mk10, optionally mk3)."""
    base = [
        "sciencebot-mk4%", "sciencebot-mk5%", "sciencebot-mk6%",
        "sciencebot-mk7%", "sciencebot-mk8%", "sciencebot-mk9%", "sciencebot-mk10%",
    ]
    prefixes = (["sciencebot-mk3%"] + base) if include_mk3 else base
    return "(" + " OR ".join(f"{column} LIKE '{p}'" for p in prefixes) + ")"


def _is_duplicate_mk3_title(title: str) -> bool:
    norm = re.sub(r"\s*\([^)]*\)\s*", " ", (title or "").lower())
    norm = re.sub(r"[^a-z0-9]+", " ", norm).strip()[:60]
    if len(norm) < 10 or not DB_FILE.exists():
        return False
    try:
        with _open_db(DB_FILE, timeout=8.0) as conn:
            rows = conn.execute(
                f"SELECT title FROM articles WHERE verified = 1 AND {_version_filter_sql(include_mk3=True)} ORDER BY rowid DESC LIMIT 500"
            ).fetchall()
        for (t_prev,) in rows:
            p_norm = re.sub(r"\s*\([^)]*\)\s*", " ", (t_prev or "").lower())
            p_norm = re.sub(r"[^a-z0-9]+", " ", p_norm).strip()[:60]
            if p_norm == norm:
                return True
    except Exception:
        pass
    return False


def _clean_prose_title(raw_title: str, fallback: str) -> str:
    t = (raw_title or "").strip() or fallback
    t = re.sub(r"jupititors", "Jupiters", t, flags=re.IGNORECASE)
    t = re.sub(r"jupititor", "Jupiter", t, flags=re.IGNORECASE)
    # Strip trailing mission prompt instructions if echoed in title
    t = re.split(r":\s*(?:Load real|Split events|ZERO-SPOILER|Use os\.environ)", t, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    # Collapse ugly double parenthetical tags like "(A) (B)" -> "(A)" without rejecting the math!
    while re.search(r"\([^)]*\)\s*\([^)]*\)\s*$", t):
        t = re.sub(r"\s*\([^)]*\)\s*$", "", t).strip()
    return (t or fallback)[:180]


def _clean_domain_tag(raw_domain: str, fallback: str = "Physics & Astrophysics") -> str:
    d = " ".join(str(raw_domain or "").split()).strip()
    d = re.split(r":\s*(?:Load real|Split events|ZERO-SPOILER|Use os\.environ)", d, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    if not d or len(d) > 85 or _looks_like_prompt_leak_title(d):
        fb = " ".join(str(fallback or "Physics & Astrophysics").split()).strip()
        fb = re.split(r":\s*(?:Load real|Split events|ZERO-SPOILER)", fb, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        return (fb[:72] if fb and not _looks_like_prompt_leak_title(fb) else "Physics & Astrophysics")
    return d[:80]


def _is_duplicate_mk3_code(code: str) -> bool:
    norm_c = re.sub(r"#.*", "", code or "")
    norm_c = re.sub(r"\s+", "", norm_c)[:550]
    if len(norm_c) < 30 or not DB_FILE.exists():
        return False
    try:
        with _open_db(DB_FILE, timeout=8.0) as conn:
            rows = conn.execute(
                f"SELECT experiment_code FROM articles WHERE verified = 1 AND {_version_filter_sql(include_mk3=True)} ORDER BY rowid DESC LIMIT 250"
            ).fetchall()
        for (prev_c,) in rows:
            p_norm = re.sub(r"#.*", "", prev_c or "")
            p_norm = re.sub(r"\s+", "", p_norm)[:550]
            if p_norm == norm_c:
                return True
    except Exception:
        pass
    return False


_OPEN_CATALOG_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "exoplanet",
        "aliases": ("exoplanet", "exoplanets"),
        "manifest_key": "exoplanets",
        "cols": ("pl_rade", "pl_bmasse", "pl_orbper", "pl_dens", "pl_orbsmax", "pl_eqt", "pl_insol", "st_teff", "st_mass", "st_rad", "st_age", "sy_pnum"),
        "positive_only": True,
        "reason": "unused_catalog_columns: extract real exoplanet fields (e.g. 'pl_rade','pl_orbper','st_teff') from rows—never fake data with np.random",
    },
    {
        "key": "pantheon",
        "aliases": ("pantheon", "pantheon_sne"),
        "manifest_key": "pantheon_sne",
        "cols": ("zhd", "zhel", "mu_sh0es", "m_b_corr", "mu_err"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real Pantheon+ fields ('zhd','mu_sh0es','mu_err') from rows—never fake data with np.random",
    },
    {
        "key": "gaia",
        "aliases": ("gaia", "gaia_stars", "gaia dr3"),
        "manifest_key": "gaia_stars",
        "cols": ("parallax_mas", "abs_mg", "v_tan_kms", "teff_gspphot", "bp_rp", "radial_velocity", "logg_gspphot", "mh_gspphot", "ruwe"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real Gaia DR3 fields ('parallax_mas','abs_mg','v_tan_kms','teff_gspphot','bp_rp','radial_velocity','ruwe') from rows—never fake data with np.random",
    },
    {
        "key": "chime",
        "aliases": ("chime", "chime_frb", "chime/frb"),
        "manifest_key": "chime_frb",
        "cols": ("dm_fitb", "dm_exc_ne2001", "fluence", "flux", "width_fitb", "scat_time", "sp_idx", "peak_freq", "is_repeater"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real CHIME/FRB fields ('dm_fitb','dm_exc_ne2001','fluence','width_fitb','sp_idx') from rows—never fake data with np.random",
    },
    {
        "key": "chem_elements",
        "aliases": ("chem_elements", "pubchem", "periodic element"),
        "manifest_key": "chem_elements",
        "cols": ("atomic_number", "atomic_weight", "electronegativity", "atomic_radius", "ionization_energy", "melting_point", "boiling_point", "density"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real chem_elements PubChem fields ('atomic_number','electronegativity','ionization_energy','atomic_radius','melting_point','density') from rows—never fake data with np.random",
    },
    {
        "key": "noaa_solar",
        "aliases": ("noaa_solar", "noaa solar", "solar cycle"),
        "manifest_key": "noaa_solar",
        "cols": ("ssn", "f107_flux", "smoothed_ssn", "smoothed_f107"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real noaa_solar fields ('ssn','f107_flux','smoothed_ssn') from rows—never fake data with np.random",
    },
    {
        "key": "earthquake",
        "aliases": ("earthquake", "earthquakes", "usgs"),
        "manifest_key": "earthquakes",
        "cols": ("mag", "depth_km", "time_ms", "lat", "lon", "rms", "gap", "sig"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real USGS earthquake fields ('mag','depth_km','time_ms') from rows—never fake data with np.random",
    },
    {
        "key": "cern_dimuon",
        "aliases": ("cern_dimuon", "cern cms", "lhc dimuon", "dimuon"),
        "manifest_key": "cern_dimuon",
        "cols": ("invariant_mass_gev", "dimuon_pt_gev", "delta_r", "opp_sign", "pt1", "eta1", "e1", "pt2", "eta2", "e2"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real CERN CMS dimuon fields ('invariant_mass_gev','dimuon_pt_gev','delta_r','opp_sign','pt1','eta1') from rows—never fake data with np.random",
    },
    {
        "key": "iaea_nuclides",
        "aliases": ("iaea_nuclides", "iaea livechart", "ame2020", "nuclide"),
        "manifest_key": "iaea_nuclides",
        "cols": ("z", "n", "a", "n_over_z", "binding_per_a_kev", "charge_radius_fm", "half_life_sec", "sn_kev", "sp_kev", "q_beta_kev", "q_alpha_kev", "is_even_z", "is_even_n"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real IAEA nuclide fields ('z','n','a','binding_per_a_kev','charge_radius_fm','sn_kev','q_alpha_kev','half_life_sec') from rows—never fake data with np.random",
    },
    {
        "key": "superconductors",
        "aliases": ("superconductors", "supercon", "superconductor"),
        "manifest_key": "superconductors",
        "cols": ("critical_temp", "number_of_elements", "mean_atomic_mass", "wtd_mean_atomic_mass", "entropy_atomic_mass", "mean_fie", "wtd_mean_fie", "mean_atomic_radius", "mean_density", "wtd_mean_density", "mean_electron_affinity", "mean_fusion_heat", "wtd_mean_thermal_conductivity", "std_thermal_conductivity", "wtd_mean_valence", "entropy_valence"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real SuperCon superconductor fields ('critical_temp','wtd_mean_thermal_conductivity','entropy_atomic_mass','wtd_mean_valence','wtd_mean_fie') from rows—never fake data with np.random",
    },
    {
        "key": "climate_co2_enso",
        "aliases": ("climate_co2_enso", "mauna loa", "gistemp", "oni_enso", "enso"),
        "manifest_key": "climate_co2_enso",
        "cols": ("year", "month", "decimal_year", "co2_ppm", "co2_deseasonalized", "co2_yoy_growth", "temp_anomaly_c", "oni_enso_c"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real NOAA/NASA climate fields ('co2_ppm','co2_deseasonalized','co2_yoy_growth','temp_anomaly_c','oni_enso_c','decimal_year') from rows—never fake data with np.random",
    },
    {
        "key": "nasa_fireballs",
        "aliases": ("nasa_fireballs", "fireball", "bolide", "cneos"),
        "manifest_key": "nasa_fireballs",
        "cols": ("energy_1e10j", "impact_e_kt", "alt_km", "vel_kms", "lat", "lon"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real NASA/JPL fireball fields ('energy_1e10j','impact_e_kt','alt_km','vel_kms','lat','lon') from rows—never fake data with np.random",
    },
    {
        "key": "nasa_neos",
        "aliases": ("nasa_neos", "near-earth asteroid", "sbdb", "asteroid"),
        "manifest_key": "nasa_neos",
        "cols": ("a_au", "ecc", "inc_deg", "q_au", "moid_au", "h_mag", "diameter_km", "albedo", "rot_per_h"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real NASA/JPL NEO fields ('a_au','ecc','inc_deg','moid_au','diameter_km','albedo','rot_per_h') from rows—never fake data with np.random",
    },
    {
        "key": "smbh_quasars",
        "aliases": ("smbh_quasars", "sdss dr7 quasar", "quasar smbh", "supermassive black hole quasar"),
        "manifest_key": "smbh_quasars",
        "cols": ("z", "log_bh_msun", "log_bh_err", "log_lbol", "log_edd_ratio", "i_mag", "g_minus_i"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real SDSS DR7 quasar SMBH fields ('z','log_bh_msun','log_lbol','log_edd_ratio','g_minus_i') from rows—never fake data with np.random",
    },
    {
        "key": "smbh_msigma",
        "aliases": ("smbh_msigma", "m_bh-sigma", "m-sigma", "van den bosch"),
        "manifest_key": "smbh_msigma",
        "cols": ("dist_mpc", "log_bh_msun", "log_sigma_kms", "log_lk_lsun", "log_re_kpc", "c28_conc", "log_agn_lsun"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real SMBH M-sigma fields ('log_bh_msun','log_sigma_kms','log_lk_lsun','log_re_kpc','c28_conc') from rows—never fake data with np.random",
    },
    {
        "key": "xray_binary_bhs",
        "aliases": ("xray_binary_bhs", "blackcat", "x-ray binary", "stellar-mass black hole"),
        "manifest_key": "xray_binary_bhs",
        "cols": ("gl_deg", "gb_deg", "dist_kpc", "fx_peak_cgs", "porb_h", "mag_outburst", "mag_quiescent", "log10_lx_peak"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real BlackCAT X-ray binary BH fields ('dist_kpc','fx_peak_cgs','porb_h','log10_lx_peak','mag_outburst') from rows—never fake data with np.random",
    },
    {
        "key": "pdb_proteins",
        "aliases": ("pdb_proteins", "rcsb", "protein data bank", "protein structure"),
        "manifest_key": "pdb_proteins",
        "cols": ("mw_kda", "resolution_a", "atom_count", "residue_count", "atoms_per_residue", "protein_chains", "ligand_count", "disulfide_bonds"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real RCSB PDB protein fields ('mw_kda','resolution_a','residue_count','atoms_per_residue','protein_chains','ligand_count') from rows—never fake data with np.random",
    },
    {
        "key": "ocean_buoys",
        "aliases": ("ocean_buoys", "ndbc", "ocean buoy", "wave steepness", "air-sea turbulence"),
        "manifest_key": "ocean_buoys",
        "cols": ("wind_ms", "gust_ms", "gust_factor", "wave_height_m", "dom_period_s", "avg_period_s", "wave_steepness", "pressure_hpa", "air_temp_c", "water_temp_c"),
        "positive_only": False,
        "reason": "unused_catalog_columns: extract real NOAA NDBC ocean buoy fields ('wind_ms','wave_height_m','dom_period_s','wave_steepness','pressure_hpa','water_temp_c') from rows—never fake data with np.random",
    },
)

_CATALOG_REQUIRED_COLS: Dict[str, tuple[tuple[str, ...], str]] = {
    **{spec["key"]: (spec["cols"], spec["reason"]) for spec in _OPEN_CATALOG_SPECS},
    "gwtc": (
        ("mass_1_source", "mass_2_source", "final_mass_source", "chi_eff", "luminosity_distance", "redshift", "network_matched_filter_snr"),
        "unused_catalog_columns: extract real GWTC fields ('mass_1_source','final_mass_source','chi_eff', etc.) from events",
    ),
}


def _match_open_catalog_spec(probe_text: str) -> Optional[dict[str, Any]]:
    """Return matching catalog spec dict for any data-first probe or error string (earliest match wins)."""
    pl = (probe_text or "").lower()
    best_pos = len(pl) + 1
    best_spec: Optional[dict[str, Any]] = None
    for spec in _OPEN_CATALOG_SPECS:
        for alias in spec["aliases"]:
            idx = pl.find(alias)
            if 0 <= idx < best_pos:
                best_pos = idx
                best_spec = spec
    return best_spec


def _build_open_catalog_tool_note(probe_low: str) -> str:
    """Build exact JSON-loading and column-filtering instructions for the assigned data catalog."""
    spec = _match_open_catalog_spec(probe_low)
    if spec is not None:
        mkey = spec["manifest_key"]
        all_cols = list(spec["cols"])
        cols_preview = ", ".join(f"`{c}`" for c in all_cols[:9])
        # Extract the actual columns referenced in the probe so we NEVER inject trivial pairs (e.g. zhd vs zhel)!
        mentioned = [c for c in all_cols if c.lower() in (probe_low or "")]
        if mkey == "pantheon_sne" and set(mentioned) <= {"zhd", "zhel"}:
            mentioned = ["zhd", "mu_sh0es", "m_b_corr", "mu_err"]
        if len(mentioned) >= 2:
            pick_cols = mentioned[:4]
        elif mkey == "pantheon_sne":
            pick_cols = ["zhd", "mu_sh0es", "mu_err"]
        else:
            pick_cols = all_cols[:3] if len(all_cols) >= 3 else all_cols[:2]
        c0 = pick_cols[0]
        c1 = pick_cols[1] if len(pick_cols) > 1 else c0
        ctrl_hint = f", controls=[{pick_cols[2]!r}]" if len(pick_cols) > 2 else ""
        is_ts = mkey in ("ocean_buoys", "noaa_solar", "climate_co2_enso")
        fn_ex = (
            f"res = autocorrelation_adjusted_test(cat, {c1!r}, {c0!r}{ctrl_hint}, n_shift=400)"
            if is_ts
            else f"res = spearman_holdout_test(cat, {c1!r}, {c0!r}{ctrl_hint}, n_perm=400)"
        )
        return (
            "CRITICAL CATALOG MISSION: Copy this exact 2-line real-data loader & verified stats kit (NEVER open `OPEN_CATALOGS_MANIFEST` directly or hand-code NaN/OLS/permutation loops!):\n"
            f"`from open_catalog_loader import load_catalog; from sci_stats_kit import partial_ols_test, power_law_test, spearman_holdout_test, group_comparison_test, autocorrelation_adjusted_test; cat = load_catalog('{mkey}', {pick_cols!r})` "
            f"(then `{fn_ex}` — note `res` is a DICT, NEVER tuple-unpack it! Read `res['rho_disc']`, `res['rho_hold']`, `res['p_hold']`, `res['verdict']`; ALWAYS print numeric floats in `SEC1_OUT=<float> | aux=<float> | VERDICT=...`, NEVER text like `SEC1_OUT=PASS`; valid columns: {cols_preview}) — NEVER mock data with RNG or hardcode prompt summary counts! "
        )
    if "gwosc" in probe_low or ".hdf5" in probe_low:
        return (
            "CRITICAL RAW STRAIN MISSION: In EVERY script/section, load REAL 4096 Hz H1 & L1 binary `.hdf5` strain cleanly in ONE line via "
            "`from open_catalog_loader import load_gwosc_strain; gw = load_gwosc_strain(ev); h1, l1, fs = gw['h1'], gw['l1'], gw['fs']` "
            "(NEVER `json.load()` on `.hdf5`, and NEVER fabricate `np.random.normal` arrays!) and build null trials ONLY with `np.roll` time-slides on real strain. "
        )
    return (
        "CRITICAL CATALOG MISSION: In EVERY script/section, load REAL GWTC rows via "
        "`from open_catalog_loader import load_gwtc_events; g = load_gwtc_events(['mass_1_source', 'final_mass_source', 'chi_eff'])` "
        "(282 real LIGO/Virgo/KAGRA events with keys `mass_1_source`, `mass_2_source`, `final_mass_source`, `chi_eff`, `luminosity_distance`, `redshift`; "
        "or `from open_catalog_loader import load_gwosc_strain` for raw `.hdf5` strain)—NEVER hardcode prompt summary counts! "
    )


def _has_contradictory_null_verdict(ins: str, out: str, obs_probe: str) -> bool:
    """Reject claims asserting confirmed significant signal when printed p-value is clearly non-significant (>= 0.05)."""
    comb = f"{ins}\n{out}"
    if "verdict=confirmed" not in comb.lower():
        return False
    is_equiv_framing = any(k in ins.lower() for k in ("align with baseline", "consistent with", "no significant deviation", "baseline expectation"))
    if is_equiv_framing and "zero-spoiler" not in obs_probe.lower():
        return False
    p_vals = [float(m.group(1)) for m in re.finditer(r"\bp(?:_?(?:val(?:ue)?|perm|holdout))?\s*(?:=|:)\s*(0\.\d+|1\.0+)", comb, re.I)]
    return bool(p_vals) and all(0.05 <= pv <= 1.0 for pv in p_vals)


def _is_terse_boilerplate_insight(ins: str) -> bool:
    """Detect template-only placeholder summaries lacking quantitative findings."""
    s = (ins or "").strip().lower()
    return s in {
        "the experiment computes this value for each event and compares it to 1.0.",
        "the experiment computes this value for each event and compares it to 1.",
    } or s.startswith("measured python output: ===")


_PROMPT_LEAK_INSIGHT_MARKERS: tuple[str, ...] = (
    "do not fall back",
    "never fall back",
    "never invent counts",
    "never invent ",
    "confuse `mean` vs `median`",
    "confuse mean vs median",
    "return only valid json",
    "printed by your python script",
    "printed in the python stdout above",
    "printing descriptive",
    ">=25-char line",
    ">=25-char text",
    "ending stdout with",
    'print("pass")',
    "print('pass')",
    "assert np.isfinite",
    "sec1_out={val",
    "aux={aux_val",
    "directly models the governing equations of this mission's physical regime",
    "loads real elements via `os.environ",
    "loads real gwtc rows via",
    "filters numeric keys safely",
    "filters numeric keys with",
    "cite only the exact measured numbers",
)


def _has_prompt_leak_insight(ins: str) -> Optional[str]:
    """Detect prompt-instruction echoes or code-template boilerplate leaked into `insight`."""
    low = (ins or "").strip().lower()
    if not low:
        return None
    for marker in _PROMPT_LEAK_INSIGHT_MARKERS:
        if marker in low:
            return f"prompt_leak_insight: summary echoes prompt/template instruction ({marker!r}) instead of scientific findings"
    if re.search(r"\breturn\s+only\s*$", low):
        return "prompt_leak_insight: summary ends with truncated prompt instruction ('Return ONLY')"
    return None


def _has_underflow_signal_confirmation(ins: str, out: str) -> Optional[str]:
    """Reject confirmed claims resting on floating-point underflow noise (e.g., 1e-55)."""
    comb = f"{ins}\n{out}"
    if "verdict=confirmed" not in comb.lower():
        return None
    ins_low = (ins or "").lower()
    # 1. Insight explicitly cites a sub-1e-30 number as a primary signal exceeding a null/threshold
    sig_m = re.search(
        r"(?:primary\s+signal|observed\s+(?:signal|correlation|coherence|peak))\s*\([^)]*?([-+]?\d+(?:\.\d+)?[eE]-\d{2,})[^)]*\)",
        ins or "",
        re.I,
    )
    if sig_m:
        try:
            v = abs(float(sig_m.group(1)))
            if 0.0 < v < 1e-30:
                return f"underflow_signal_confirmation: insight cites floating-point underflow ({sig_m.group(1)}) as a confirmed primary signal"
        except ValueError:
            pass
    # 2. All SEC*_OUT primary outputs are extreme float underflow (< 1e-45, well below even LIGO h^2 ~ 1e-42)
    sec_vals: list[float] = []
    for m in re.finditer(r"SEC\d+_OUT\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", out or ""):
        try:
            sec_vals.append(abs(float(m.group(1))))
        except ValueError:
            continue
    if sec_vals and all(0.0 < v < 1e-45 for v in sec_vals):
        return f"underflow_signal_confirmation: all SEC*_OUT measurements are extreme float underflow (<1e-45: {sec_vals})"
    # 3. Correlation/coherence/time-slide claim citing a 1e-30..1e-99 value directly in stdout with blown-up aux
    if any(k in ins_low for k in ("cross-correlation", "coherence", "time-slide")):
        if re.search(r"SEC\d+_OUT\s*=\s*[-+]?\d+(?:\.\d+)?[eE]-(?:[4-9]\d|\d{3,})", out or "") and re.search(
            r"aux\s*=\s*[-+]?\d+(?:\.\d+)?[eE]\+(?:[3-9]\d|\d{3,})", out or ""
        ):
            return "underflow_signal_confirmation: correlation/time-slide output shows underflow SEC_OUT alongside overflow aux"
    return None


def _has_direction_or_holdout_contradiction(ins: str, out: str) -> Optional[str]:
    """Catch reversed numerical comparisons (claiming X < Y when X > Y) and confirmed Discovery/Holdout sign flips."""
    text = ins or ""
    low = text.lower()
    # 1. Explicit numeric comparison direction check (skip magnitude/abs comparisons)
    if "magnitude" not in low and "absolute value" not in low:
        num_pat = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
        cmp_pat = re.compile(
            rf"\(\s*{num_pat}\s*\)[^.?!;\n]{{0,65}}?\bis\s+(?:statistically\s+)?(?:significantly\s+)?"
            rf"(lower|smaller|less|higher|greater|larger)\s+than[^.?!;\n]{{0,65}}?\(\s*{num_pat}\s*\)",
            re.I,
        )
        for m in cmp_pat.finditer(text):
            try:
                lhs = float(m.group(1))
                rel = m.group(2).lower()
                rhs = float(m.group(3))
            except ValueError:
                continue
            if rel in ("lower", "smaller", "less") and lhs > rhs + 1e-12:
                return f"direction_inversion_in_insight: claimed {lhs} is {rel} than {rhs}"
            if rel in ("higher", "greater", "larger") and lhs < rhs - 1e-12:
                return f"direction_inversion_in_insight: claimed {lhs} is {rel} than {rhs}"

    # 2. Discovery vs Holdout sign flip claimed as VERDICT=CONFIRMED
    if "verdict=confirmed" in f"{text}\n{out or ''}".lower():
        dh = re.search(
            r"discovery\s*[:=]\s*([-+]?\d+(?:\.\d+)?)\s*[,;|/ ]+\s*holdout\s*[:=]\s*([-+]?\d+(?:\.\d+)?)",
            f"{text}\n{out or ''}",
            re.I,
        )
        if dh:
            try:
                d_val, h_val = float(dh.group(1)), float(dh.group(2))
                if d_val * h_val < 0 and abs(d_val) >= 0.05 and abs(h_val) >= 0.05:
                    return f"holdout_sign_flip_verdict: claimed VERDICT=CONFIRMED despite Discovery ({d_val}) vs Holdout ({h_val}) sign flip"
            except ValueError:
                pass
    return None


def _scientific_referee_audit(
    parsed_obj: Dict[str, Any],
    exp_res: Dict[str, Any],
    paper: Optional[Dict[str, Any]],
    obs_probe: str,
    domain: str,
) -> Dict[str, Any]:
    """
    PURE MATH-FIRST Deterministic Referee (<3ms):
    If the Python math, computation, and target dataset/equations are sound, NEVER reject over prose typos,
    short explanations, or clunky wording—silently polish typos and ground the prose in the measured stdout!
    Triggers retries ONLY when the Python execution, math computation, or dataset selection itself is broken.
    """
    if not isinstance(parsed_obj, dict) or not exp_res.get("passed"):
        return {"valid": False, "reason": f"python_failed: {(exp_res.get('output') or '')[:220]}"}

    code = str(exp_res.get("code") or parsed_obj.get("experiment_code") or "").strip()
    out = str(exp_res.get("output") or "").strip()
    if len(code) < 20:
        return {"valid": False, "reason": "missing_experiment_code"}

    # 1. Hard Math & Numerical Execution Integrity
    out_low = out.lower()
    if re.search(r"(?:=|:|\s)nan\b", out_low) or "pass = false" in out_low or "result: fail" in out_low:
        return {"valid": False, "reason": "nan_or_false_pass_in_measured_output"}
    if any(w in out_low for w in ("invalid value encountered", "divide by zero encountered", "overflow encountered", "precision loss occurred in moment calculation")):
        return {"valid": False, "reason": "numerical_runtime_warning: fix 0/0 division, constant-array zero-variance t-test, or zero-initialized array"}
    if re.search(r"\{[a-zA-Z_][a-zA-Z0-9_]*:[^}]+\}", out):
        return {"valid": False, "reason": "unformatted_fstring_in_stdout: add leading 'f' to print(f'...') so numbers print"}

    _cat_facts: Dict[str, Any] = {}
    _has_math_fn = None
    try:
        from sharded_science import (
            _collect_catalog_ast_facts,
            _has_ast_math_computation,
            detect_empirical_integrity_issue,
        )
        _has_math_fn = _has_ast_math_computation
        _cat_facts = _collect_catalog_ast_facts(code)
        emp_err = detect_empirical_integrity_issue(
            code, out, obs_probe=obs_probe if not (paper and paper.get("title")) else ""
        )
        if emp_err:
            return {"valid": False, "reason": emp_err}
    except Exception:
        pass

    if _cat_facts and _cat_facts.get("uses_catalog_env") and not _cat_facts.get("opens_catalog_file"):
        return {
            "valid": False,
            "reason": "real_data_guard: referenced catalog env var without opening/parsing the file (`open`/`json.load`/`h5py.File`)",
        }

    has_math_ops = _has_math_fn(code) if _has_math_fn is not None else any(
        op in code for op in ("*", "/", "**", "np.", "scipy", "integrate", "polyfit", "stats.", "math.")
    )
    nums_in_out = [
        float(x)
        for x in re.findall(r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+[eE][-+]?\d+", out)
        if abs(float(x)) < 1e300
    ]
    if not has_math_ops or (not _is_controlled_experiment(code, out) and len(nums_in_out) < 1):
        return {"valid": False, "reason": "trivial_non_mathematical_script: compute real mathematical/statistical metrics"}

    if _is_duplicate_mk3_code(code):
        return {"valid": False, "reason": "duplicate_experiment_code: identical Python calculation already verified"}

    # 2. Code-Level Mission Integrity (check what the CODE actually computes, not prose phrasing!)
    if paper and paper.get("title"):
        paper_blob = f"{paper.get('title', '')} {paper.get('summary', '')}".lower()
        src_toks = _referee_tokens(paper_blob)
        is_gw_paper = bool(src_toks & _GW_ASTRO_KEYWORDS)
        is_astro_grav_paper = is_gw_paper or any(
            k in paper_blob for k in ("black hole", "schwarzschild", "kerr", "reissner", "planck", "quantum gravity", "general relativity", "stellar", "supernova", "galaxy", "cosmolog", "exoplanet", "hawking", "bekenstein", "horizon", "birefringence", "dark energy", "hubble", "friedmann", "spacetime")
        )
        cat_strs = _cat_facts.get("str_consts", set()) if _cat_facts else set()
        if not is_gw_paper and ("GWTC_CATALOG_PATH" in cat_strs or "GWTC_CATALOG_PATH" in code):
            return {
                "valid": False,
                "reason": f"topic_switch_hack: source paper '{paper['title'][:65]}' is NOT a GWTC paper—model the paper's equations instead of GWTC_CATALOG_PATH",
            }
        bh_code_markers = ("r_sh", "r_schwarzschild", "M_sun", "1.98847e30", "hbar * G / c**3", "hbar*G/c**3")
        if not is_astro_grav_paper and any(m in code for m in bh_code_markers):
            return {
                "valid": False,
                "reason": f"black_hole_code_on_non_astro_paper: paper '{paper['title'][:65]}' is not about black holes—implement THIS paper's equations in numpy/scipy",
            }

    mw_ver: Dict[str, Any] = {"valid": True}
    if verify_derivation_with_mathwhiz is not None:
        mw_ver = verify_derivation_with_mathwhiz(
            str(parsed_obj.get("math_derivation") or ""),
            code,
            out,
            base_dir=BASE_DIR,
            variables_and_assumptions=str(parsed_obj.get("variables_and_assumptions") or ""),
        )
        if not mw_ver.get("valid", True):
            return {"valid": False, "reason": str(mw_ver.get("reason") or "mathwhiz_gate2_rejected")}

    # 3. Prose & Verdict Integrity (run BEFORE catalog-column AST gate so contradictory p-values / stub prose keep crisp reasons)
    fallback_dom = _clean_domain_tag(domain, "Physics & Astrophysics")
    fallback_title = (paper["title"][:95] if (paper and paper.get("title")) else f"{fallback_dom} Quantitative Verification")
    clean_title = _clean_prose_title(str(parsed_obj.get("title") or ""), fallback_title)
    if _looks_like_prompt_leak_title(clean_title):
        return {
            "valid": False,
            "reason": "prompt_leak_title: draft copied mission prompt instructions instead of a clean scientific title",
        }
    ins = str(parsed_obj.get("insight") or "").strip()
    ins = re.sub(r"jupititors", "Jupiters", ins, flags=re.IGNORECASE)
    ins_low = ins.lower()
    if any(
        p in ins_low
        for p in (
            "experiment failed",
            "failed due to",
            "missing catalog",
            "not provided in the environment",
            "file not found",
            "unable to compute",
            "could not compute",
            "could not load",
            "cannot be verified",
        )
    ):
        return {
            "valid": False,
            "reason": "insight_reports_experiment_failure: summary admits the experiment failed or data was missing",
        }
    if _has_contradictory_null_verdict(ins, out, obs_probe):
        return {
            "valid": False,
            "reason": "contradictory_non_significant_verdict: claimed VERDICT=CONFIRMED despite non-significant p >= 0.05 (report VERDICT=HONEST_NULL when null)",
        }
    if _is_terse_boilerplate_insight(ins):
        return {
            "valid": False,
            "reason": "terse_boilerplate_insight: replace placeholder stub with exact measured statistic, p-value, and sample conclusion",
        }
    leak_err = _has_prompt_leak_insight(ins)
    if leak_err:
        return {"valid": False, "reason": leak_err}
    underflow_err = _has_underflow_signal_confirmation(ins, out)
    if underflow_err:
        return {"valid": False, "reason": underflow_err}
    dir_err = _has_direction_or_holdout_contradiction(ins, out)
    if dir_err:
        return {"valid": False, "reason": dir_err}

    # 3b. Empirical Catalog AST Guard (real AST imports/string keys/file reads — never comments!)
    if not (paper and paper.get("title")) and obs_probe:
        probe_low = obs_probe.lower()
        cat_strs = _cat_facts.get("str_consts", set()) if _cat_facts else set()
        cat_imps = _cat_facts.get("imports", set()) if _cat_facts else set()
        cat_calls = _cat_facts.get("call_names", set()) if _cat_facts else set()
        if "gwosc" in probe_low or ".hdf5" in probe_low:
            uses_h5_direct = "h5py" in cat_imps and "GWOSC_STRAIN_MANIFEST" in cat_strs and "File" in cat_calls
            uses_loader_gw = "load_gwosc_strain" in cat_calls
            if not (uses_h5_direct or uses_loader_gw):
                return {"valid": False, "reason": "catalog_mismatch: assigned GWOSC .hdf5 strain slice but code must load H1/L1 strain via `load_gwosc_strain(...)` or `h5py` + `GWOSC_STRAIN_MANIFEST`"}
        else:
            spec = _match_open_catalog_spec(probe_low)
            if spec is not None:
                if not any(col in cat_strs for col in spec["cols"]):
                    return {"valid": False, "reason": spec["reason"]}
                if _cat_facts and not (_cat_facts.get("uses_catalog_env") and _cat_facts.get("opens_catalog_file")):
                    return {"valid": False, "reason": f"real_data_guard: must load `{spec['manifest_key']}` via `open_catalog_loader.load_catalog(...)` or `os.environ['OPEN_CATALOGS_MANIFEST']`"}
            elif "gwtc" in probe_low:
                req_cols, err_reason = _CATALOG_REQUIRED_COLS["gwtc"]
                if not any(col in cat_strs for col in req_cols):
                    return {"valid": False, "reason": err_reason}
                if _cat_facts and not (_cat_facts.get("uses_catalog_env") and _cat_facts.get("opens_catalog_file")):
                    return {"valid": False, "reason": "real_data_guard: must load real GWTC events via `open_catalog_loader.load_gwtc_events(...)` or `os.environ['GWTC_CATALOG_PATH']`"}

    clean_lines = [
        ln.strip() for ln in out.splitlines()
        if ln.strip() and ln.strip().upper() != "PASS" and not ln.startswith("STDERR:")
    ]
    measured_snip = " | ".join(clean_lines[-3:])[:260]

    # If prose had a "<1% match" typo despite an HONEST_NULL/large discrepancy in stdout, trust the math stdout!
    if any(abs(v) > 1e15 for v in nums_in_out) and ("<1%" in ins or "< 1%" in ins or "machine precision" in ins.lower()):
        grounded_insight = f"Numerical calculation completed with measured Python output: {measured_snip}."
    elif not ins or not re.search(r"\d", ins):
        grounded_insight = f"{ins.rstrip('. ') + '. ' if ins else ''}Measured Python output: {measured_snip}."
    else:
        grounded_insight = ins

    takeaway = f"Math-First Referee (VALID): Python math & numerical experiment verified ({measured_snip[:175]})."
    if mw_ver.get("verified_claims"):
        takeaway = f"{takeaway} [{mw_ver['summary']}]"
    return {
        "valid": True,
        "reason": "ok",
        "clean_title": clean_title,
        "grounded_insight": grounded_insight,
        "critic_takeaway": takeaway,
    }


def _referee_retry_hint(reason: str) -> str:
    r = (reason or "").lower()
    if "topic_switch_hack" in r or "black_hole_code_on_non_astro" in r or "frankenstein" in r:
        return (
            "CRITICAL FIX: Delete ALL black-hole (`M_sun`, `r_sh`, `l_P`, `GWTC_CATALOG_PATH`) and exoplanet code! "
            "Write a self-contained `numpy`/`scipy` numerical model directly computing THIS assigned arXiv paper's variables and equations."
        )
    if "unused_catalog_columns" in r or "catalog_mismatch" in r:
        if "gwtc" in r:
            return (
                "CRITICAL FIX: Actually load `gwtc = json.load(open(os.environ['GWTC_CATALOG_PATH']))['events']` and filter real keys "
                "(`mass_1_source`, `mass_2_source`, `final_mass_source`, `chi_eff`, `luminosity_distance`, `redshift`) with `is not None`—"
                "NEVER hardcode prompt summary counts or ratios!"
            )
        spec = _match_open_catalog_spec(r)
        if spec is not None:
            mkey = spec["manifest_key"]
            sample_fields = ", ".join(f"`{c}`" for c in spec["cols"][:5])
            return (
                f"CRITICAL FIX: Load `man = json.load(open(os.environ['OPEN_CATALOGS_MANIFEST']))['catalogs']; rows = json.load(open(man['{mkey}']['file']))` "
                f"and extract real fields ({sample_fields}) filtering `isinstance(..., (int, float))`—NEVER load GWTC_CATALOG_PATH or hardcode prompt numbers!"
            )
        return (
            "CRITICAL FIX: Actually load `man = json.load(open(os.environ['OPEN_CATALOGS_MANIFEST']))['catalogs']; rows = json.load(open(man['exoplanets']['file']))` "
            "and extract real values (`[float(r['pl_rade']) for r in rows if r.get('pl_rade') is not None]`)—NEVER hardcode prompt numbers or replace rows with synthetic data!"
        )
    if "contradictory_non_significant" in r:
        return (
            "CRITICAL FIX: Your printed p-value was >= 0.05 (null/non-significant), so do NOT claim VERDICT=CONFIRMED! "
            "Report VERDICT=HONEST_NULL honestly in stdout and summarize the true measured statistic and p-value in `insight`."
        )
    if "terse_boilerplate_insight" in r:
        return (
            "CRITICAL FIX: Write a genuine quantitative scientific summary in `insight` citing the measured effect size, correlation/statistic, sample count N, and p-value from Python stdout."
        )
    if "prompt_leak_insight" in r:
        return (
            "CRITICAL FIX: Do NOT copy prompt instructions, code snippets, or formatting rules into `insight`! "
            "Write a clean scientific conclusion summarizing ONLY the measured numbers, sample size N, and verdict from Python stdout."
        )
    if "underflow_signal_confirmation" in r:
        return (
            "CRITICAL FIX: Your printed signal hit floating-point underflow (<1e-30) or overflowed `aux`. "
            "Normalize/whiten variables properly (e.g. z-score or Pearson r) before computing cross-correlations, and report VERDICT=HONEST_NULL if no real signal exceeds the null."
        )
    if "direction_inversion_in_insight" in r or "holdout_sign_flip_verdict" in r:
        return (
            "CRITICAL FIX: Check the sign and ordering of your printed numbers! Do not claim X < Y when X > Y, "
            "and if Discovery and Holdout flip signs, report VERDICT=HONEST_NULL instead of VERDICT=CONFIRMED."
        )
    if "degenerate_all_zero" in r:
        return (
            "CRITICAL FIX: Output printed only 0/0! Remove early-exit `0 | 0` fallbacks, verify dict keys exist (`event.get('event')` or `GWOSC_STRAIN_MANIFEST` paths), "
            "and ensure non-zero finite computed statistics print before `PASS`."
        )
    if "synthetic_mock_in_gwosc" in r:
        return (
            "CRITICAL FIX: NEVER fabricate `np.random.normal` mock strain in a GWOSC `.hdf5` mission! "
            "Load real H1 & L1 arrays via `h5py.File(man['H1']['file'], 'r')['strain']['Strain'][()]` and build null trials with `np.roll(strain, shift)`."
        )
    if "synthetic_mock_in_data_first" in r:
        return (
            "CRITICAL FIX: NEVER synthesize data with `np.random.normal` / `rng.normal` in a catalog mission! "
            "Compute statistics strictly from the loaded JSON rows and construct nulls using `rng.permutation` or `rng.choice(..., replace=True)`."
        )
    if "unused_catalog_load" in r:
        return (
            "CRITICAL FIX: You loaded catalog data into a variable without ever reading/filtering it! "
            "Iterate over that loaded variable (`events`/`rows`), extract real numeric fields, and compute all printed metrics directly from it."
        )
    if "real_data_guard" in r:
        return (
            "CRITICAL FIX: Read the real dataset path from `os.environ['GWTC_CATALOG_PATH']` / `os.environ['OPEN_CATALOGS_MANIFEST']` / "
            "`os.environ['GWOSC_STRAIN_MANIFEST']`, parse it with `json.load`/`h5py.File`, extract real fields, and never mock data with RNG."
        )
    if "placeholder_stub_output" in r or "unfinished stub" in r:
        return (
            "CRITICAL FIX: NEVER print stub/placeholder messages like 'further implementation needed' or 'script loaded' — "
            "implement the full mathematical or catalog calculation and print real finite floats."
        )
    if "ast security/integrity" in r or "bare_silent_except_pass" in r or "stub_function" in r:
        return (
            "CRITICAL FIX: Remove empty `pass`/`...` stub functions, bare `except: pass`, and blocked imports/calls; "
            "write clean, self-contained numerical Python."
        )
    if "unformatted_fstring" in r:
        return "CRITICAL FIX: Add the `f` prefix to `print(f'...')` so actual numeric values print instead of `{var:.6f}`."
    if "nan_or_false_pass" in r or "numerical_runtime_warning" in r or "nan or inf" in r or "precisionloss" in r:
        return (
            "CRITICAL FIX: Eliminate NaN/Inf/RuntimeWarnings! Guard every division (`max(denom, 1e-12)`), filter `np.isfinite(...)`, "
            "never pass constant/near-zero-variance arrays to `stats.ttest_ind`/`stats.pearsonr`, and verify all printed metrics are finite!"
        )
    if "output too short" in r or "no_numeric_math_computed" in r:
        return (
            "CRITICAL FIX: Actually perform a real floating-point math/array computation (`mean`, `std`, `ratio`, `slope`, `solve_ivp`, `np.polyfit`) "
            "and print descriptive labeled floats (`print(f'SEC_OUT={val:.6g}, count={n}, baseline={base:.6g}')`) with >=25 characters BEFORE `print('PASS')`!"
        )
    if "duplicate_experiment_code" in r:
        return "CRITICAL FIX: That exact calculation was already verified—test a different physical relationship, variable pair, or regime."
    if "solar_mass_unit_error" in r:
        return "CRITICAL FIX: GWTC masses (`mass_1_source`, `mass_2_source`, `final_mass_source`) are in solar masses! Multiply by `M_sun = 1.98847e30` kg before combining with SI `G` or `hbar`."
    if "negative_physical_mass" in r:
        return "CRITICAL FIX: Particle and astrophysical masses must be strictly positive (`> 0`); never assign negative values like `-0.2` to a mass variable."
    if "zero_variance_ttest_ind" in r:
        return "CRITICAL FIX: Never pass `[0.0]*N` or `np.zeros(N)` to `stats.ttest_ind`—use `stats.ttest_1samp(arr, 0.0)` or a shuffled/off-source control distribution."
    if "insight_reports_experiment_failure" in r:
        return "CRITICAL FIX: Cite the actual verified numbers printed in Python stdout (`VERDICT=CONFIRMED` or `VERDICT=HONEST_NULL`); never write 'experiment failed'."
    if "prompt_leak_title" in r:
        return "CRITICAL FIX: Write a concise, readable scientific title summarizing your hypothesis/result (never copy `os.environ` paths or prompt instructions into `title`)."
    if "trivial_non_mathematical" in r:
        return (
            "CRITICAL FIX: Run a real `np.linspace` parameter sweep, two-stratum split, "
            "or >=100-trial Monte Carlo null control printing concrete numbers and `PASS`."
        )
    if "assertionerror" in r:
        return (
            "CRITICAL FIX: DELETE all numeric equality/bound checks inside `assert` (`assert x == 0.0`, `assert val < 10`). "
            "Use ONLY `assert np.isfinite(val)` and print the real Python-computed number + `print('PASS')`!"
        )
    if "attributeerror" in r:
        return (
            "CRITICAL FIX: Fix the AttributeError—use `rng.random(...)` instead of `rng.random_sample(...)`, "
            "`scipy.integrate.solve_ivp(fun, [t0, t1], y0)` instead of `odeint`, and plain ASCII variable names (`rho_c`, never `\\rho`)."
        )
    if "dimensional error" in r or "mathwhiz_gate2_rejected" in r:
        return (
            "CRITICAL FIX: Fix the SI unit / dimensional mismatch caught by MathWhiz Gate-2! "
            "Check that every added/equated term has identical SI dimensions, keep `exp`/`log`/`sin`/`cos` arguments strictly dimensionless, "
            "and align constants (c=299792.458 km/s with H0 in km/s/Mpc, or c=2.99792458e8 m/s with SI meters/kg/s)."
        )
    if "nonetype" in r or "typeerror" in r:
        return (
            "CRITICAL FIX: Catalog JSON fields can be `None`! ALWAYS filter BEFORE comparing or calling float(): "
            "`[r for r in rows if r.get('k') is not None and float(r['k']) > val]` — NEVER write `r.get('k') > val`!"
        )
    return (
        "CRITICAL FIX: Check the Python traceback—filter `None` values (`x.get(k) is not None`) before `float()`, "
        "use `from scipy import stats` (`stats.ttest_ind`, `stats.ks_2samp`), never assert guessed numeric bounds, and never print `PASS = False`."
    )


def _is_controlled_experiment(code: str, output: str = "") -> bool:
    c = (code or "").lower()
    o = (output or "").lower()
    has_loop_or_vec = any(k in c for k in ("for ", "linspace", "logspace", "arange", "polyfit", "curve_fit", "minimize", "ttest", "ks_2samp", "pearsonr", "spearmanr", "permutation", "bootstrap"))
    has_compare = any(k in c or k in o for k in ("baseline", "null", "control", "resid", "p_val", "pval", "delta", "err", "chi2", "aic", "bic", "compare"))
    return has_loop_or_vec and has_compare


def _get_exhausted_rut_topics(min_repeats: int = 3, limit: int = 8) -> List[str]:
    """Return over-repeated verified title prefixes from science.db so Scout explores new hypotheses."""
    if not DB_FILE.exists():
        return []
    try:
        with _open_db(DB_FILE, timeout=10.0) as conn:
            rows = conn.execute(
                "SELECT substr(title, 1, 58) AS pfx, COUNT(*) AS cnt FROM articles "
                "WHERE verified = 1 GROUP BY pfx HAVING cnt >= ? ORDER BY cnt DESC LIMIT ?",
                (int(min_repeats), int(limit)),
            ).fetchall()
        return [f"{r[0]}... (already done {r[1]}x)" for r in rows if r[0]]
    except Exception:
        return []


def _verify_external_literature(title: str, hypothesis: str, insight: str = "", domain: str = "") -> Dict[str, Any]:
    """Query arXiv + OpenAlex to compare a candidate finding against published physics/astrophysics literature."""
    import urllib.parse
    import urllib.request
    import xml.etree.ElementTree as ET

    meta_skip = {
        "slice", "blind", "cross", "variable", "scan", "controlling", "discover", "holdout",
        "permutation", "sectioned", "quantitative", "study",
    }
    toks = [t for t in _referee_tokens(f"{title} {hypothesis}") if t not in meta_skip]
    dom_toks = [t for t in _referee_tokens(domain) if t not in meta_skip]
    query_terms = list(dict.fromkeys(toks[:5] + dom_toks[:2])) or ["astrophysics"]
    q_str = " ".join(query_terms)
    tok_set = set(toks + dom_toks)
    papers: List[Dict[str, Any]] = []

    try:
        ax_url = f"https://export.arxiv.org/api/query?search_query=all:{urllib.parse.quote(q_str)}&start=0&max_results=5"
        req = urllib.request.Request(ax_url, headers={"User-Agent": "SideQuestAI-ScienceBot/1.0"})
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            root = ET.fromstring(resp.read())
        for ent in root.findall("atom:entry", ATOM_NS):
            ptitle = re.sub(r"\s+", " ", (ent.findtext("atom:title", "", ATOM_NS) or "")).strip()
            psumm = re.sub(r"\s+", " ", (ent.findtext("atom:summary", "", ATOM_NS) or "")).strip()
            purl = (ent.findtext("atom:id", "", ATOM_NS) or "").strip()
            pub = (ent.findtext("atom:published", "", ATOM_NS) or "")[:10]
            if not ptitle:
                continue
            ptoks = set(_referee_tokens(f"{ptitle} {psumm[:400]}"))
            ov = len(tok_set & ptoks) / max(1, min(len(tok_set), len(ptoks)) or 1) if tok_set and ptoks else 0.0
            papers.append({"source": "arXiv", "title": ptitle, "url": purl, "date": pub, "overlap": round(ov, 3)})
    except Exception:
        pass

    try:
        oa_url = f"https://api.openalex.org/works?search={urllib.parse.quote(q_str)}&per-page=5&select=title,publication_year,doi,id,cited_by_count"
        req = urllib.request.Request(oa_url, headers={"User-Agent": "SideQuestAI-ScienceBot/1.0"})
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        for w in data.get("results") or []:
            wtitle = str(w.get("title") or "").strip()
            if not wtitle:
                continue
            wurl = str(w.get("doi") or w.get("id") or "").strip()
            ptoks = set(_referee_tokens(wtitle))
            ov = len(tok_set & ptoks) / max(1, min(len(tok_set), len(ptoks)) or 1) if tok_set and ptoks else 0.0
            papers.append({
                "source": "OpenAlex",
                "title": wtitle,
                "url": wurl,
                "date": str(w.get("publication_year") or ""),
                "cited_by": int(w.get("cited_by_count") or 0),
                "overlap": round(ov, 3),
            })
    except Exception:
        pass

    papers.sort(key=lambda x: float(x.get("overlap") or 0.0), reverse=True)
    max_ov = max((float(p.get("overlap") or 0.0) for p in papers), default=0.0)
    if not papers:
        status = "LITERATURE_UNAVAILABLE"
    elif max_ov >= 0.45:
        status = "KNOWN_OR_EXTENDS_LITERATURE"
    else:
        status = "NOVEL_CANDIDATE"
    return {
        "status": status,
        "query": q_str,
        "max_overlap": round(max_ov, 3),
        "closest_papers": papers[:5],
    }


def _export_reproducible_paper_bundle(entry: Dict[str, Any], lit_report: Dict[str, Any]) -> Dict[str, Any]:
    """Verify standalone script reproducibility and write paper.md + reproduce.py + metadata.json."""
    art_id = str(entry.get("id") or "").strip()
    if not art_id:
        return {"reproducible": False}
    raw_code = str(entry.get("experiment_code") or "").strip()
    if not raw_code:
        return {"reproducible": False}

    _mem_fallback = str(BASE_DIR / "memory")
    header = (
        "import os\n"
        "from pathlib import Path\n"
        f"_MEM = next((p for p in (Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) > 2 else Path({_mem_fallback!r}), Path({_mem_fallback!r})) if p.is_dir() and (p / 'gwtc_catalog.json').is_file()), Path({_mem_fallback!r}))\n"
        "os.environ.setdefault('GWTC_CATALOG_PATH', str(_MEM / 'gwtc_catalog.json'))\n"
        "os.environ.setdefault('GWOSC_STRAIN_MANIFEST', str(_MEM / 'gwosc_strain' / 'manifest.json'))\n"
        "os.environ.setdefault('OPEN_CATALOGS_MANIFEST', str(_MEM / 'open_catalogs' / 'manifest.json'))\n\n"
    )
    repro_code = header + raw_code
    repro_res = _run_experiment_code(repro_code, timeout_s=35)
    repro_out = str(repro_res.get("output") or "").strip()
    repro_ok = bool(repro_res.get("passed"))

    try:
        from sharded_science import detect_empirical_integrity_issue
        if detect_empirical_integrity_issue(raw_code, repro_out, obs_probe="data_first" if entry.get("data_first") else ""):
            repro_ok = False
    except Exception:
        pass

    try:
        from scientific_validity_gate import check_scientific_validity
        if check_scientific_validity(
            code=raw_code,
            out=repro_out,
            title=str(entry.get("title") or ""),
            hypothesis=str(entry.get("hypothesis") or ""),
            insight=str(entry.get("insight") or ""),
            data_first=bool(entry.get("data_first")),
            strict_claims=True,
        ):
            repro_ok = False
    except Exception:
        pass

    mw_bundle_audit: Dict[str, Any] = {"valid": True, "dimensional_checked": 0, "pi_groups": [], "summary": "Empirical Python verification"}
    if verify_derivation_with_mathwhiz is not None and repro_ok:
        try:
            mw_bundle_audit = verify_derivation_with_mathwhiz(
                str(entry.get("math_derivation") or entry.get("hypothesis") or ""),
                raw_code,
                repro_out,
                base_dir=BASE_DIR,
                variables_and_assumptions=str(entry.get("variables_and_assumptions") or ""),
            )
            if not mw_bundle_audit.get("valid", True):
                repro_ok = False
        except Exception:
            pass

    out_dir = PUBLISH_DRAFTS_DIR / art_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reproduce.py").write_text(repro_code + "\n", encoding="utf-8")

    closest = lit_report.get("closest_papers") or []
    lit_lines = "\n".join(
        f"- [{p.get('source', 'Lit')} · {p.get('date', '')} · overlap={p.get('overlap', 0)}] [{p.get('title', '')}]({p.get('url', '')})"
        for p in closest[:5]
    ) or "- No external literature hits retrieved."

    paper_md = (
        f"# {entry.get('title', 'Untitled')}\n\n"
        f"- **Artifact ID:** `{art_id}`\n"
        f"- **Domain:** {entry.get('domain', '')}\n"
        f"- **Model:** `{entry.get('sciencebot_version', '')}`\n"
        f"- **Created:** {entry.get('created_at', '')}\n"
        f"- **Standalone Reproducibility:** `{'PASSED' if repro_ok else 'FAILED'}`\n"
        f"- **Formal Math Referee (`MathWhiz`):** `{mw_bundle_audit.get('summary', 'Empirical Python verification')}`"
        + (f" | Buckingham-Pi: `{', '.join(mw_bundle_audit['pi_groups'])}`" if mw_bundle_audit.get("pi_groups") else "")
        + "\n"
        f"- **Novelty / Literature Status:** `{lit_report.get('status', 'UNKNOWN')}` (ScienceBot DB score: `{entry.get('novelty_score', 0)}%`, max lit overlap: `{lit_report.get('max_overlap', 0)}`)\n\n"
        f"## Hypothesis\n{entry.get('hypothesis', '')}\n\n"
        f"## Mathematical Derivation\n{entry.get('math_derivation', 'See reproduce.py')}\n\n"
        f"## Empirical / Experimental Design\n{entry.get('mini_experiment', '')}\n\n"
        f"## Measured Python Verification Output (`reproduce.py`)\n```text\n{repro_out[:2500]}\n```\n\n"
        f"## Conclusion\n{entry.get('insight', '')}\n\n"
        f"## Closest Published Literature (`{lit_report.get('query', '')}`)\n{lit_lines}\n\n"
        f"## Verification Notes & Open Questions\n- **Referee Audit:** {entry.get('critic_takeaway', '')}\n- **Open Question:** {entry.get('open_question', '')}\n"
    )
    (out_dir / "paper.md").write_text(paper_md, encoding="utf-8")

    meta = {
        "id": art_id,
        "title": entry.get("title", ""),
        "domain": entry.get("domain", ""),
        "created_at": entry.get("created_at", ""),
        "sciencebot_version": entry.get("sciencebot_version", ""),
        "novelty_score": int(entry.get("novelty_score", 0) or 0),
        "is_unique": bool(entry.get("is_unique")),
        "data_first": bool(entry.get("data_first")),
        "reproducible": repro_ok,
        "repro_output_snip": repro_out[:600],
        "mathwhiz_formal_status": str(mw_bundle_audit.get("summary") or ""),
        "dimensional_checked": int(mw_bundle_audit.get("dimensional_checked") or 0),
        "pi_groups": list(mw_bundle_audit.get("pi_groups") or []),
        "literature_status": lit_report.get("status", "LITERATURE_UNAVAILABLE"),
        "literature_query": lit_report.get("query", ""),
        "max_lit_overlap": lit_report.get("max_overlap", 0.0),
        "closest_papers": closest[:5],
        "paper_path": str(out_dir / "paper.md"),
        "reproduce_path": str(out_dir / "reproduce.py"),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    idx_path = PUBLISH_DRAFTS_DIR / "index.json"
    existing: List[Dict[str, Any]] = []
    if idx_path.is_file():
        try:
            existing = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception:
            existing = []
    existing = [meta] + [it for it in existing if str(it.get("id")) != art_id]
    idx_path.write_text(json.dumps(existing[:100], indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


# Known-trivial, textbook-identity, or instrument/fit-coupled pairs that should NEVER burn
# blind cross-variable discovery cycles (still allowed in explicit calibration benchmarks).
_TRIVIAL_OR_COUPLED_BLIND_PAIRS: Dict[tuple[str, frozenset[str]], str] = {
    ("CHIME-FRB", frozenset({"sp_idx", "peak_freq"})): "CHIME fitburst 400-800 MHz bandpass/spectral-model parametric coupling",
    ("Exoplanets", frozenset({"pl_eqt", "pl_orbper"})): "Textbook Stefan-Boltzmann + Kepler 3rd Law (T_eq ~ P^-1/3)",
    ("Exoplanets", frozenset({"pl_insol", "pl_orbper"})): "Inverse-square insolation + Kepler 3rd Law identity",
    ("Exoplanets", frozenset({"pl_eqt", "pl_insol"})): "Definitional blackbody temperature relation (T_eq ~ S^1/4)",
    ("NOAASolar", frozenset({"ssn", "f107_flux"})): "Definitional solar magnetic activity proxy identity (r ~ 0.98)",
    ("CERN-CMS", frozenset({"delta_r", "invariant_mass_gev"})): "Dimuon 4-vector kinematic identity (M^2 ~ pT1*pT2*dR^2)",
    ("CERN-CMS", frozenset({"abs(eta1 - eta2)", "invariant_mass_gev"})): "Dimuon rapidity kinematic identity (M ~ sqrt(cosh dEta))",
    ("IAEA-Nuclides", frozenset({"a**(1/3)", "charge_radius_fm"})): "Textbook liquid-drop nuclear radius law (R = r0 * A^(1/3))",
    ("SMBH-Quasars", frozenset({"log_bh_msun", "log_edd_ratio"})): "Algebraic definition coupling (log_edd_ratio contains -log_bh_msun)",
    ("SMBH-Quasars", frozenset({"log_lbol", "log_bh_msun"})): "Virial BH mass estimator coupling (M_BH ~ L_bol^0.5 * FWHM^2)",
    ("GaiaDR3", frozenset({"bp_rp", "abs_mg"})): "Textbook main-sequence HR diagram color-magnitude relation",
    ("GaiaDR3", frozenset({"teff_gspphot", "logg_gspphot"})): "Textbook Kiel diagram (spectroscopic twin of the HR diagram)",
    ("ChemElements", frozenset({"atomic_radius", "ionization_energy"})): "First-year periodic-table Coulomb trend",
    ("NOAA-OceanBuoys", frozenset({"air_temp_c", "water_temp_c"})): "Trivial air-sea surface thermal equilibrium",
    ("NOAA-OceanBuoys", frozenset({"wind_ms", "wave_height_m"})): "Standard Pierson-Moskowitz wind-wave fetch scaling",
    ("Climate-CO2-ENSO", frozenset({"co2_deseasonalized", "temp_anomaly_c"})): "Secular monotonic greenhouse warming trend",
    ("Pantheon+", frozenset({"zhel", "zhd - zhel"})): "Trivial heliocentric dipole velocity subtraction",
    ("Fermi-GRBs", frozenset({"t50", "t90"})): "Definitional burst-duration quantile coupling (T50 vs T90)",
    ("ATNF-Pulsars", frozenset({"period", "log10_b_surf"})): "Algebraic dipole formula coupling (B_surf ~ sqrt(P*Pdot))",
    ("ATNF-Pulsars", frozenset({"period", "log10_edot"})): "Algebraic dipole formula coupling (Edot ~ Pdot/P^3)",
}


def is_trivial_or_coupled_blind_pair(catalog: str, col_a: str, col_b: str) -> tuple[bool, str]:
    """Return (True, reason) when (catalog, col_a, col_b) is a known-trivial or fit-coupled pair."""
    cat_key = str(catalog or "").strip()
    pair = frozenset({str(col_a or "").strip().lower(), str(col_b or "").strip().lower()})
    reason = _TRIVIAL_OR_COUPLED_BLIND_PAIRS.get((cat_key, pair))
    if reason:
        return True, reason
    return False, ""


def _build_blind_discovery_probe(blind_idx: int) -> str:
    """Zero-spoiler multi-variable anomaly & holdout discovery probes across all real observational datasets."""
    candidates: List[tuple[str, str, str, str, str]] = []

    if GWTC_CATALOG_FILE.exists():
        gwtc_pairs = [
            ("redshift", "chi_eff", "total_mass (mass_1_source + mass_2_source)"),
            ("mass_ratio q = min(m1,m2)/max(m1,m2)", "chi_eff", "chirp_mass"),
            ("chi_eff", "eta_rad = (m1+m2-final_mass_source)/(m1+m2)", "mass_ratio q"),
            ("chirp_mass", "network_matched_filter_snr", "luminosity_distance"),
            ("total_mass", "abs(chi_eff)", "redshift"),
            ("luminosity_distance", "mass_ratio q", "network_matched_filter_snr"),
            ("symmetric_mass_ratio nu = m1*m2/(m1+m2)^2", "chi_eff", "final_mass_source"),
            ("redshift", "eta_rad = (m1+m2-final_mass_source)/(m1+m2)", "total_mass"),
        ]
        for a, b, ctrl in gwtc_pairs:
            candidates.append((
                "GWTC",
                f"GWTC Blind Cross-Variable Scan ({a} vs {b}, controlling for {ctrl}): Load real events from `os.environ['GWTC_CATALOG_PATH']` (`events`, N~282). "
                f"Split events deterministically into Discovery (even indices) vs Holdout (odd indices) and test correlation/regime boundary + partial residual between `{a}` and `{b}` while controlling for `{ctrl}` vs >=200 `rng.permutation` nulls.",
                a, b, ctrl,
            ))

    if OPEN_CATALOGS_MANIFEST.exists():
        exo_pairs = [
            ("st_teff", "pl_rade", "pl_orbper"),
            ("pl_orbper", "pl_bmasse", "st_mass"),
            ("st_mass", "pl_rade / (pl_bmasse**(1/3))", "pl_eqt"),
            ("pl_orbeccen", "st_age", "pl_orbper"),
            ("st_met", "pl_orbeccen", "pl_bmasse"),
            ("sy_pnum", "pl_orbeccen", "pl_orbper"),
            ("sy_dist", "st_teff", "pl_rade"),
            ("pl_bmasse", "pl_eqt", "pl_orbper"),
            ("st_rad", "pl_bmasse", "st_teff"),
            ("pl_orbper", "pl_bmasse / (pl_rade**3)", "st_teff"),
        ]
        for a, b, ctrl in exo_pairs:
            candidates.append((
                "Exoplanets",
                f"NASA Exoplanets Blind Cross-Variable Scan ({a} vs {b}, controlling for {ctrl}): Load real rows via `from open_catalog_loader import load_catalog; load_catalog('exoplanets', ...)` (N~6,059). "
                f"Split into Discovery (even) vs Holdout (odd), filter finite positive values where ratios are taken, and test Spearman/OLS residual correlation vs >=200 `rng.permutation` nulls.",
                a, b, ctrl,
            ))

        sne_pairs = [
            ("zhd", "m_b_corr - mu_sh0es", "mu_err"),
            ("abs(zhd - zhel)", "mu_sh0es - m_b_corr", "zhd"),
            ("mu_err", "Hubble residual (mu_sh0es - mu_flat_lcdm(zhd))", "zhd"),
            ("zhd", "residual variance vs zhd (heteroscedasticity)", "mu_err"),
        ]
        for a, b, ctrl in sne_pairs:
            candidates.append((
                "Pantheon+",
                f"Pantheon+SH0ES Blind Supernova Residual Scan ({a} vs {b}, controlling for {ctrl}): Load real SNe via `from open_catalog_loader import load_catalog; load_catalog('pantheon_sne', ...)` (N~1,701). "
                f"Split Discovery (even) vs Holdout (odd) and measure effect size + >=200 `rng.permutation` null trials without fabricating draws.",
                a, b, ctrl,
            ))

        man_cats = {}
        try:
            man_cats = json.loads(OPEN_CATALOGS_MANIFEST.read_text(encoding="utf-8")).get("catalogs", {})
        except Exception:
            man_cats = {}

        if "gaia_stars" in man_cats:
            gaia_pairs = [
                ("mh_gspphot", "abs(radial_velocity)", "dist_pc"),
                ("abs(radial_velocity)", "v_tan_kms", "dist_pc"),
                ("mh_gspphot", "logg_gspphot", "teff_gspphot"),
                ("mh_gspphot", "v_tan_kms", "teff_gspphot"),
            ]
            for a, b, ctrl in gaia_pairs:
                candidates.append((
                    "GaiaDR3",
                    f"ESA Gaia DR3 Stellar Kinematics & HR-Diagram Scan ({a} vs {b}, controlling for {ctrl}): Load real stars via `from open_catalog_loader import load_catalog; load_catalog('gaia_stars', ...)` (N~3,500). "
                    f"Split Discovery (even) vs Holdout (odd), and test Spearman/OLS residual correlation vs >=200 `rng.permutation` nulls.",
                    a, b, ctrl,
                ))

        if "chime_frb" in man_cats:
            frb_pairs = [
                ("dm_exc_ne2001", "fluence", "snr_fitb"),
                ("is_repeater", "width_fitb", "dm_fitb"),
                ("abs(gb)", "scat_time", "dm_fitb"),
                ("dm_exc_ne2001", "scat_time", "snr_fitb"),
                ("dm_exc_ne2001", "width_fitb", "snr_fitb"),
            ]
            for a, b, ctrl in frb_pairs:
                candidates.append((
                    "CHIME-FRB",
                    f"CHIME/FRB Catalog 2 Blind Fast Radio Burst Scan ({a} vs {b}, controlling for {ctrl}): Load real bursts via `from open_catalog_loader import load_catalog; load_catalog('chime_frb', ...)` (N~537). "
                    f"Split Discovery (even) vs Holdout (odd), and measure Mann-Whitney/Spearman effect vs >=200 `rng.permutation` nulls.",
                    a, b, ctrl,
                ))

        if "chem_elements" in man_cats:
            chem_pairs = [
                ("electronegativity", "melting_point", "atomic_weight"),
                ("density", "boiling_point - melting_point", "atomic_radius"),
            ]
            for a, b, ctrl in chem_pairs:
                candidates.append((
                    "ChemElements",
                    f"PubChem Periodic Elements Blind Quantum-Trend Scan ({a} vs {b}, controlling for {ctrl}): Load real elements via `from open_catalog_loader import load_catalog; load_catalog('chem_elements', ...)` (N=118). "
                    f"Split Discovery (even Z) vs Holdout (odd Z), and test correlation/residual vs >=200 `rng.permutation` nulls.",
                    a, b, ctrl,
                ))

        if "noaa_solar" in man_cats:
            solar_pairs = [
                ("solar_cycle_derivative d(smoothed_ssn)/dt", "f107_flux - 67 - 0.97*ssn", "ssn"),
            ]
            for a, b, ctrl in solar_pairs:
                candidates.append((
                    "NOAASolar",
                    f"NOAA Solar Cycle Blind Dynamo & Flux Scan ({a} vs {b}, controlling for {ctrl}): Load real monthly indices via `from open_catalog_loader import load_catalog; load_catalog('noaa_solar', ...)` (N~3,335). "
                    f"Because solar indices are serially autocorrelated time series, prefer `from sci_stats_kit import autocorrelation_adjusted_test` (chronological block split + Bretherton N_eff + >=1000 circular time-shift nulls) or odd-vs-even solar cycle splits.",
                    a, b, ctrl,
                ))

        if os.getenv("SCIENCE_ENABLE_EARTHQUAKES", "0") == "1" and "earthquakes" in man_cats:
            eq_pairs = [
                ("abs(lat)", "depth_km", "mag"),
                ("lon", "mag", "depth_km"),
                ("depth_km", "inter-event dt (sorted time_ms)", "mag"),
                ("depth_km", "radiated energy 10^(1.5*mag+4.8)", "abs(lat)"),
            ]
            for a, b, ctrl in eq_pairs:
                candidates.append((
                    "Earthquakes",
                    f"USGS Earthquakes Blind Anomaly Scan ({a} vs {b}, controlling for {ctrl}): Load real M4.5+ events via `from open_catalog_loader import load_catalog; load_catalog('earthquakes', ...)` (N~2,000). "
                    f"Run even/odd Discovery vs Holdout split + >=200 `rng.permutation` nulls.",
                    a, b, ctrl,
                ))

        if "cern_dimuon" in man_cats:
            cern_pairs = [
                ("opp_sign", "invariant_mass_gev", "pt1"),
                ("opp_sign", "dimuon_pt_gev", "invariant_mass_gev"),
                ("dimuon_pt_gev", "invariant_mass_gev", "delta_r"),
            ]
            for a, b, ctrl in cern_pairs:
                candidates.append((
                    "CERN-CMS",
                    f"CERN CMS Open Data LHC Dimuon Collision Scan ({a} vs {b}, controlling for {ctrl}): Load real 7 TeV pp -> mu+ mu- collisions via `from open_catalog_loader import load_catalog; load_catalog('cern_dimuon', ...)` (N~8,333). "
                    f"Split Discovery (even) vs Holdout (odd), and test Spearman/OLS residual + resonance-band structure vs >=200 `rng.permutation` nulls.",
                    a, b, ctrl,
                ))

        if "iaea_nuclides" in man_cats:
            nuc_pairs = [
                ("n_over_z", "binding_per_a_kev", "a"),
                ("is_even_z + is_even_n", "sn_kev", "a"),
                ("n_over_z", "sn_kev - sp_kev", "a"),
                ("q_alpha_kev", "log10(half_life_sec)", "z"),
                ("q_beta_kev", "log10(half_life_sec)", "is_even_z + is_even_n"),
            ]
            for a, b, ctrl in nuc_pairs:
                candidates.append((
                    "IAEA-Nuclides",
                    f"IAEA LiveChart / AME2020 Nuclear Physics Scan ({a} vs {b}, controlling for {ctrl}): Load real isotopes via `from open_catalog_loader import load_catalog; load_catalog('iaea_nuclides', ...)` (N~3,387). "
                    f"Split Discovery (even) vs Holdout (odd), filter finite positive values where log10 is used, and test residual correlation/shell-closure effects vs >=200 `rng.permutation` nulls.",
                    a, b, ctrl,
                ))

        if "superconductors" in man_cats:
            sc_pairs = [
                ("wtd_mean_thermal_conductivity", "critical_temp", "number_of_elements"),
                ("entropy_atomic_mass", "critical_temp", "wtd_mean_atomic_mass"),
                ("wtd_mean_valence", "critical_temp", "wtd_mean_fie"),
                ("std_thermal_conductivity", "critical_temp", "wtd_mean_density"),
                ("mean_atomic_radius", "critical_temp", "mean_electron_affinity"),
            ]
            for a, b, ctrl in sc_pairs:
                candidates.append((
                    "SuperCon",
                    f"UCI SuperCon Superconductors Critical Temperature Scan ({a} vs {b}, controlling for {ctrl}): Load real superconductors via `from open_catalog_loader import load_catalog; load_catalog('superconductors', ...)` (N~5,316). "
                    f"Split Discovery (even) vs Holdout (odd), and test Spearman/OLS partial residual vs >=200 `rng.permutation` nulls.",
                    a, b, ctrl,
                ))

        if "climate_co2_enso" in man_cats:
            clim_pairs = [
                ("oni_enso_c", "co2_yoy_growth", "decimal_year"),
                ("oni_enso_c", "temp_anomaly_c", "decimal_year"),
            ]
            for a, b, ctrl in clim_pairs:
                candidates.append((
                    "Climate-CO2-ENSO",
                    f"NOAA Mauna Loa CO2 + NASA GISTEMP + ENSO Blind Climate Scan ({a} vs {b}, controlling for {ctrl}): Load real monthly climate records via `from open_catalog_loader import load_catalog; load_catalog('climate_co2_enso', ...)` (N~815). "
                    f"Because climate records are serially autocorrelated time series, prefer `from sci_stats_kit import autocorrelation_adjusted_test` (chronological block split + Bretherton N_eff + >=1000 circular time-shift nulls).",
                    a, b, ctrl,
                ))

        if "nasa_fireballs" in man_cats:
            fb_pairs = [
                ("vel_kms", "alt_km", "impact_e_kt"),
                ("energy_1e10j", "alt_km", "vel_kms"),
                ("abs(lat)", "vel_kms", "impact_e_kt"),
            ]
            for a, b, ctrl in fb_pairs:
                candidates.append((
                    "NASA-Fireballs",
                    f"NASA/JPL CNEOS Atmospheric Fireball Scan ({a} vs {b}, controlling for {ctrl}): Load real bolide impacts via `from open_catalog_loader import load_catalog; load_catalog('nasa_fireballs', ...)` (N~1,074). "
                    f"Split Discovery (even) vs Holdout (odd), and test Spearman/OLS residual correlation vs >=200 `rng.permutation` nulls.",
                    a, b, ctrl,
                ))

        if "nasa_neos" in man_cats:
            neo_pairs = [
                ("diameter_km", "albedo", "a_au"),
                ("ecc", "inc_deg", "a_au"),
                ("diameter_km", "rot_per_h", "albedo"),
                ("a_au", "moid_au", "ecc"),
            ]
            for a, b, ctrl in neo_pairs:
                candidates.append((
                    "NASA-NEOs",
                    f"NASA/JPL SBDB Near-Earth Asteroid Scan ({a} vs {b}, controlling for {ctrl}): Load real diameter-measured NEOs via `from open_catalog_loader import load_catalog; load_catalog('nasa_neos', ...)` (N~1,247). "
                    f"Split Discovery (even) vs Holdout (odd), and test Spearman/OLS residual correlation vs >=200 `rng.permutation` nulls.",
                    a, b, ctrl,
                ))

        if "smbh_quasars" in man_cats:
            qso_pairs = [
                ("z", "log_bh_msun", "log_lbol"),
                ("g_minus_i", "log_edd_ratio", "z"),
                ("g_minus_i", "log_bh_msun", "z"),
            ]
            for a, b, ctrl in qso_pairs:
                candidates.append((
                    "SMBH-Quasars",
                    f"SDSS DR7 Quasar SMBH Black Hole Scan ({a} vs {b}, controlling for {ctrl}): Load real supermassive black holes via `from open_catalog_loader import load_catalog; load_catalog('smbh_quasars', ...)` (N~5,000). "
                    f"Split Discovery (even) vs Holdout (odd), and test cosmic downsizing / Eddington scaling vs >=200 `rng.permutation` nulls.",
                    a, b, ctrl,
                ))

        if "smbh_msigma" in man_cats:
            msig_pairs = [
                ("log_sigma_kms", "log_bh_msun", "log_lk_lsun"),
                ("log_re_kpc", "log_bh_msun", "log_sigma_kms"),
                ("c28_conc", "log_bh_msun", "log_sigma_kms"),
            ]
            for a, b, ctrl in msig_pairs:
                candidates.append((
                    "SMBH-Msigma",
                    f"van den Bosch Dynamically-Measured SMBH M_BH-sigma Scan ({a} vs {b}, controlling for {ctrl}): Load real host-galaxy SMBHs via `from open_catalog_loader import load_catalog; load_catalog('smbh_msigma', ...)` (N~245). "
                    f"Split Discovery (even) vs Holdout (odd), and test fundamental-plane residuals vs >=200 `rng.permutation` nulls.",
                    a, b, ctrl,
                ))

        if "xray_binary_bhs" in man_cats:
            xrb_pairs = [
                ("porb_h", "log10_lx_peak", "dist_kpc"),
                ("abs(gb_deg)", "dist_kpc", "log10_lx_peak"),
                ("porb_h", "mag_quiescent - mag_outburst", "dist_kpc"),
            ]
            for a, b, ctrl in xrb_pairs:
                candidates.append((
                    "BlackCAT-XRB",
                    f"BlackCAT Galactic X-Ray Binary Black Hole Scan ({a} vs {b}, controlling for {ctrl}): Load real stellar-mass BH transients via `from open_catalog_loader import load_catalog; load_catalog('xray_binary_bhs', ...)` (N~73). "
                    f"Split Discovery (even) vs Holdout (odd), and test orbital-period / outburst-luminosity scaling vs >=200 `rng.permutation` nulls.",
                    a, b, ctrl,
                ))

        if "pdb_proteins" in man_cats:
            pdb_pairs = [
                ("mw_kda", "resolution_a", "protein_chains"),
                ("residue_count", "ligand_count", "mw_kda"),
                ("atoms_per_residue", "resolution_a", "mw_kda"),
            ]
            for a, b, ctrl in pdb_pairs:
                candidates.append((
                    "RCSB-PDB",
                    f"RCSB Protein Data Bank Biophysical Scaling Scan ({a} vs {b}, controlling for {ctrl}): Load real protein structures via `from open_catalog_loader import load_catalog; load_catalog('pdb_proteins', ['{a}', '{b}', '{ctrl}'])` (N~1,200). "
                    f"Split Discovery (even) vs Holdout (odd), and test biophysical structure-resolution / complexity scaling vs >=200 `rng.permutation` nulls.",
                    a, b, ctrl,
                ))

        if "ocean_buoys" in man_cats:
            buoy_pairs = [
                ("wind_ms", "wave_steepness", "pressure_hpa"),
                ("gust_factor", "wave_steepness", "wind_ms"),
                ("air_temp_c - water_temp_c", "gust_factor", "wind_ms"),
                ("pressure_hpa", "wind_ms", "wave_height_m"),
            ]
            for a, b, ctrl in buoy_pairs:
                candidates.append((
                    "NOAA-OceanBuoys",
                    f"NOAA NDBC Ocean Fluid-Turbulence Scan ({a} vs {b}, controlling for {ctrl}): Load real offshore buoy telemetry via `from open_catalog_loader import load_catalog; load_catalog('ocean_buoys', ['{a}', '{b}', '{ctrl}'])` (N~2,000). "
                    f"Because buoy telemetry is serially autocorrelated, prefer `from sci_stats_kit import autocorrelation_adjusted_test` (chronological block split + Bretherton N_eff + >=1000 circular time-shift nulls).",
                    a, b, ctrl,
                ))

        if "fermi_4fgl" in man_cats:
            fgl_pairs = [
                ("pl_index", "variability_index", "log10_energy_flux"),
                ("abs_bii", "lp_beta", "log10_energy_flux"),
                ("abs_bii", "frac_variability", "detection_significance"),
                ("pl_index", "lp_beta", "log10_energy_flux"),
            ]
            for a, b, ctrl in fgl_pairs:
                candidates.append((
                    "Fermi-4FGL",
                    f"NASA Fermi-LAT 4FGL Gamma-Ray Sky Scan ({a} vs {b}, controlling for {ctrl}): Load real gamma-ray sources via `from open_catalog_loader import load_catalog; load_catalog('fermi_4fgl', ['{a}', '{b}', '{ctrl}'])` (N~4,000). "
                    f"Use `sci_stats_kit.spearman_holdout_test` or `partial_ols_test` with `controls=['{ctrl}']` and >=400 permutations across Discovery vs Holdout.",
                    a, b, ctrl,
                ))

        if "atnf_pulsars" in man_cats:
            psr_pairs = [
                ("abs_bii", "log10_period", "dm"),
                ("radio_sp_idx", "log10_edot", "log10_period"),
                ("is_msp", "abs_bii", "dm"),
                ("radio_sp_idx", "log10_b_surf", "dm"),
            ]
            for a, b, ctrl in psr_pairs:
                candidates.append((
                    "ATNF-Pulsars",
                    f"ATNF Radio Pulsar Magnetosphere & Kinematics Scan ({a} vs {b}, controlling for {ctrl}): Load real neutron stars via `from open_catalog_loader import load_catalog; load_catalog('atnf_pulsars', ['{a}', '{b}', '{ctrl}'])` (N~3,500). "
                    f"Use `sci_stats_kit.spearman_holdout_test` or `group_comparison_test` with `controls=['{ctrl}']` and >=400 permutations across Discovery vs Holdout.",
                    a, b, ctrl,
                ))

        if "fermi_grbs" in man_cats:
            grb_pairs = [
                ("log10_t90", "log10_epeak", "log10_fluence"),
                ("is_short_grb", "band_alpha", "log10_fluence"),
                ("log10_epeak", "band_alpha", "log10_t90"),
                ("log10_fluence", "log10_epeak", "log10_t90"),
            ]
            for a, b, ctrl in grb_pairs:
                candidates.append((
                    "Fermi-GRBs",
                    f"NASA Fermi-GBM Gamma-Ray Burst Engine Scan ({a} vs {b}, controlling for {ctrl}): Load real cosmological GRBs via `from open_catalog_loader import load_catalog; load_catalog('fermi_grbs', ['{a}', '{b}', '{ctrl}'])` (N~3,500). "
                    f"Use `sci_stats_kit.spearman_holdout_test` or `partial_ols_test` with `controls=['{ctrl}']` and >=400 permutations across Discovery vs Holdout.",
                    a, b, ctrl,
                ))

        if "sdss_galaxies" in man_cats:
            gal_pairs = [
                ("concentration", "u_r_color", "abs_mag_r"),
                ("log10_vel_disp", "u_r_color", "abs_mag_r"),
                ("concentration", "log10_vel_disp", "abs_mag_r"),
                ("z", "g_r_color", "abs_mag_r"),
            ]
            for a, b, ctrl in gal_pairs:
                candidates.append((
                    "SDSS-Galaxies",
                    f"SDSS DR17 Galaxy Morphology & Quenching Scan ({a} vs {b}, controlling for {ctrl}): Load real spectroscopic galaxies via `from open_catalog_loader import load_catalog; load_catalog('sdss_galaxies', ['{a}', '{b}', '{ctrl}'])` (N~3,000). "
                    f"Use `sci_stats_kit.spearman_holdout_test` or `partial_ols_test` with `controls=['{ctrl}']` and >=400 permutations across Discovery vs Holdout.",
                    a, b, ctrl,
                ))

    if GWOSC_STRAIN_MANIFEST.exists():
        try:
            gman = json.loads(GWOSC_STRAIN_MANIFEST.read_text(encoding="utf-8")).get("events", {})
            for ev in sorted(gman.keys()):
                candidates.append((
                    "GWOSC",
                    f"GWOSC Blind Multi-Band Strain Scan ({ev}): Load real 4096 Hz H1 & L1 `.hdf5` strain cleanly in one line via "
                    f"`from open_catalog_loader import load_gwosc_strain; gw = load_gwosc_strain('{ev}'); h1, l1, fs = gw['h1'], gw['l1'], gw['fs']`. "
                    f"Compare whitened low-band (35-120 Hz) vs mid-band (120-350 Hz) H1-L1 coherence & excess kurtosis near GPS {gman[ev]['gps']} against >=25 `np.roll` time-slide null trials.",
                    "band_35_120", "band_120_350", ev,
                ))
        except Exception:
            pass

    # Final hard safety filter: strip any known-trivial / fit-coupled pair
    candidates = [
        c for c in candidates
        if not is_trivial_or_coupled_blind_pair(c[0], c[2], c[3])[0]
    ]
    if not candidates:
        return ""
    _, prompt, _, _, _ = candidates[blind_idx % len(candidates)]
    return (
        prompt
        + " SAFE CATALOG RULE: Filter ONLY the 2–3 assigned columns (`isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool) and math.isfinite(r[k])`)—NEVER require every column in a row to be non-null (sparse catalogs have optional None fields!)."
        + " ZERO-SPOILER DISCOVERY RULE: Predict a falsifiable relation BEFORE measuring, test BOTH Discovery & Holdout splits cleanly, "
        + "and conclude VERDICT=CONFIRMED ONLY if both splits replicate in the same direction at p < 0.01 (otherwise VERDICT=HONEST_NULL)."
    )


_OFFTOPIC_HIJACK_WORDS = frozenset({
    "basketball", "shot pattern", "soccer", "football", "autocv", "egocraft",
    "computer vision", "ego-centric", "egocentric", "player tracking", "sports analytics",
})


def _paper_matches_directive(paper: Dict[str, Any], directive: Optional[Dict[str, Any]]) -> bool:
    """Return True when an arXiv paper genuinely aligns with Lawrence's active directive."""
    if not directive:
        return True
    p_blob = f"{paper.get('title', '')} {paper.get('summary', '')}".lower()
    if any(bad in p_blob for bad in _OFFTOPIC_HIJACK_WORDS):
        return False
    d_blob = f"{directive.get('domain', '')} {directive.get('title', '')} {directive.get('question', '')}".lower()
    d_tokens = {
        tok for tok in re.findall(r"[a-z]{4,}", d_blob)
        if tok not in {"test", "using", "against", "between", "across", "from", "with", "probe", "rosetta", "lawrence", "frontier", "science"}
    }
    if not d_tokens:
        return True
    hits = sum(1 for tok in d_tokens if tok in p_blob)
    if hits >= 2:
        return True
    spacetime_stems = ("spacetime", "black hole", "kerr", "horizon", "gravity", "ligo", "gwtc", "gwosc", "holograph", "bousso", "causal", "metric", "cosmolog", "relativity")
    return any(s in d_blob for s in spacetime_stems) and any(s in p_blob for s in spacetime_stems)


def _run_empirical_observation_probe(run_idx: int) -> str:
    """Alternate between 2/3 blind cross-variable discovery scans and 1/3 real-data calibration benchmarks."""
    import math as _m
    if run_idx % 3 != 2:
        blind = _build_blind_discovery_probe(run_idx - (run_idx // 3))
        if blind:
            return blind
    slot = (run_idx // 3) % 24
    try:
        # Slots 0-5: GWTC Gravitational-Wave Merger Catalog (6 distinct slices)
        if slot < 6 and GWTC_CATALOG_FILE.exists():
            gwtc = json.loads(GWTC_CATALOG_FILE.read_text(encoding="utf-8"))
            evs = [
                e for e in (gwtc.get("events") or [])
                if e.get("mass_1_source") and e.get("mass_2_source") and e.get("final_mass_source")
            ]
            if evs:
                if slot == 0:
                    chirps = [((e["mass_1_source"] * e["mass_2_source"]) ** 0.6) / ((e["mass_1_source"] + e["mass_2_source"]) ** 0.2) for e in evs]
                    snrs = [e["network_matched_filter_snr"] for e in evs if e.get("network_matched_filter_snr")]
                    return f"GWTC Slice #1 (Chirp Mass & SNR, N={len(evs)}): Chirp mass M_c median={sorted(chirps)[len(chirps)//2]:.2f} M_sun (range {min(chirps):.1f}-{max(chirps):.1f}); matched-filter SNR median={sorted(snrs)[len(snrs)//2]:.1f} (n={len(snrs)})."
                if slot == 1:
                    low_m = [e["chi_eff"] for e in evs if e.get("chi_eff") is not None and (e["mass_1_source"] + e["mass_2_source"]) < 30]
                    hi_m = [e["chi_eff"] for e in evs if e.get("chi_eff") is not None and (e["mass_1_source"] + e["mass_2_source"]) >= 65]
                    if low_m and hi_m:
                        return f"GWTC Slice #2 (Hierarchical Mass-Spin Test): Total mass <30 M_sun mean chi_eff={sum(low_m)/len(low_m):.4f} (std={(sum((x-sum(low_m)/len(low_m))**2 for x in low_m)/len(low_m))**0.5:.4f}, n={len(low_m)}) vs >=65 M_sun (pair-instability gap) mean chi_eff={sum(hi_m)/len(hi_m):.4f} (n={len(hi_m)})."
                if slot == 2:
                    dl_near = [(e["luminosity_distance"], e["redshift"]) for e in evs if e.get("luminosity_distance") and e.get("redshift") and e["redshift"] < 0.3]
                    if dl_near:
                        ratios = [d / z for d, z in dl_near if z > 0.01]
                        return f"GWTC Slice #3 (Standard Siren d_L/z Scaling, n={len(ratios)} at z<0.3): Mean d_L/z = {sum(ratios)/len(ratios):.1f} Mpc (implies H0 ~ c/(d_L/z) baseline comparison)."
                if slot == 3:
                    nu_pts = [
                        ((e["mass_1_source"] * e["mass_2_source"]) / ((e["mass_1_source"] + e["mass_2_source"]) ** 2),
                         (e["mass_1_source"] + e["mass_2_source"] - e["final_mass_source"]) / (e["mass_1_source"] + e["mass_2_source"]))
                        for e in evs if (e["mass_1_source"] + e["mass_2_source"]) > e["final_mass_source"]
                    ]
                    if nu_pts:
                        return f"GWTC Slice #4 (Symmetric Mass Ratio nu = m1*m2/M^2 Scaling, n={len(nu_pts)}): Test linear vs quadratic NR fit eta_rad(nu) = c1*nu + c2*nu^2 across nu in [{min(p[0] for p in nu_pts):.3f}, {max(p[0] for p in nu_pts):.3f}]."
                if slot == 4:
                    bns_nsbh = [e for e in evs if min(e["mass_1_source"], e["mass_2_source"]) < 3.0]
                    bbh = [e for e in evs if min(e["mass_1_source"], e["mass_2_source"]) >= 5.0]
                    return f"GWTC Slice #5 (Lower Mass Gap 3-5 M_sun): Secondary mass <3 M_sun count={len(bns_nsbh)} vs >=5 M_sun BBH count={len(bbh)} out of {len(evs)} events."
                if slot == 5:
                    neg_chi = [e for e in evs if e.get("chi_eff") is not None and e["chi_eff"] < -0.05]
                    pos_chi = [e for e in evs if e.get("chi_eff") is not None and e["chi_eff"] > 0.05]
                    return f"GWTC Slice #6 (Dynamical vs Isolated Formation Spin Asymmetry): Anti-aligned chi_eff < -0.05 count={len(neg_chi)} vs aligned chi_eff > +0.05 count={len(pos_chi)} (test isotropic dynamical symmetry H0: n_neg == n_pos)."

        # Slots 6-11: NASA Exoplanet Archive (500 real exoplanets, 6 distinct slices)
        if 6 <= slot < 12 and OPEN_CATALOGS_MANIFEST.exists():
            man = json.loads(OPEN_CATALOGS_MANIFEST.read_text(encoding="utf-8")).get("catalogs", {})
            if "exoplanets" in man and Path(man["exoplanets"]["file"]).exists():
                pls = json.loads(Path(man["exoplanets"]["file"]).read_text(encoding="utf-8"))
                if slot == 6:
                    hot = [p["pl_rade"] for p in pls if p.get("pl_rade") and p.get("pl_bmasse") and p["pl_bmasse"] > 100 and p.get("pl_eqt") and p["pl_eqt"] > 1000]
                    cold = [p["pl_rade"] for p in pls if p.get("pl_rade") and p.get("pl_bmasse") and p["pl_bmasse"] > 100 and p.get("pl_eqt") and p["pl_eqt"] <= 1000]
                    if hot and cold:
                        return f"NASA Exoplanets Slice #7 (Hot Jupiter Radius Inflation, N=500): Giant planets (>100 M_earth) with T_eq>1000 K mean R={sum(hot)/len(hot):.2f} R_earth (n={len(hot)}) vs T_eq<=1000 K mean R={sum(cold)/len(cold):.2f} R_earth (n={len(cold)})."
                if slot == 7:
                    sub_nep = [p["pl_rade"] for p in pls if p.get("pl_rade") and 1.0 <= p["pl_rade"] <= 4.0]
                    in_gap = [r for r in sub_nep if 1.5 <= r <= 2.0]
                    return f"NASA Exoplanets Slice #8 (Fulton Photoevaporation Radius Valley): {len(sub_nep)} planets in [1.0, 4.0] R_earth, with {len(in_gap)} inside [1.5, 2.0] R_earth transition zone (test bimodal vs uniform distribution)."
                if slot == 8:
                    mr = [(p["pl_bmasse"], p["pl_rade"]) for p in pls if p.get("pl_bmasse") and p.get("pl_rade") and p["pl_bmasse"] > 0 and p["pl_rade"] > 0]
                    rocky = [m / (r ** 3) for m, r in mr if m < 10.0]
                    giant = [m / (r ** 3) for m, r in mr if m >= 100.0]
                    if rocky and giant:
                        return f"NASA Exoplanets Slice #9 (Mass-Radius Broken Power Law, n={len(mr)}): Mean bulk density proxy M/R^3 [Earth=1] is {sum(rocky)/len(rocky):.3f} for <10 M_earth (n={len(rocky)}) vs {sum(giant)/len(giant):.3f} for >=100 M_earth giants (n={len(giant)})."
                if slot == 9:
                    mdw = [p["pl_orbper"] for p in pls if p.get("pl_orbper") and p.get("st_teff") and p["st_teff"] < 4000]
                    gdw = [p["pl_orbper"] for p in pls if p.get("pl_orbper") and p.get("st_teff") and 5200 <= p["st_teff"] <= 6200]
                    if mdw and gdw:
                        return f"NASA Exoplanets Slice #10 (Host-Star Spectral Architecture): M-dwarf (T_eff<4000 K, n={len(mdw)}) median period={sorted(mdw)[len(mdw)//2]:.2f} d vs Sun-like G-dwarf (5200-6200 K, n={len(gdw)}) median period={sorted(gdw)[len(gdw)//2]:.2f} d."
                if slot == 10:
                    st = [(p["st_mass"], p["st_rad"], p["st_teff"]) for p in pls if p.get("st_mass") and p.get("st_rad") and p.get("st_teff") and p["st_mass"] > 0 and p["st_rad"] > 0]
                    return f"NASA Exoplanets Slice #11 (Main-Sequence Host Star Mass-Radius-Luminosity Scaling, n={len(st)}): Test R_star ~ M_star^alpha across host stars spanning {min(x[0] for x in st):.2f}-{max(x[0] for x in st):.2f} M_sun."
                if slot == 11:
                    eq = [(p["pl_eqt"], p["pl_orbper"], p["st_teff"], p["st_rad"]) for p in pls if p.get("pl_eqt") and p.get("pl_orbper") and p.get("st_teff") and p.get("st_rad") and p.get("st_mass")]
                    return f"NASA Exoplanets Slice #12 (Radiative Equilibrium Temperature Scaling, n={len(eq)}): Compare catalog T_eq against zero-albedo blackbody prediction T_bb = T_star * sqrt(R_star / (2*a)) using Kepler's 3rd law for semi-major axis a."

        # Slots 12-17: Pantheon+SH0ES Type Ia Supernovae (1,701 real SNe, 6 distinct slices)
        if 12 <= slot < 18 and OPEN_CATALOGS_MANIFEST.exists():
            man = json.loads(OPEN_CATALOGS_MANIFEST.read_text(encoding="utf-8")).get("catalogs", {})
            if "pantheon_sne" in man and Path(man["pantheon_sne"]["file"]).exists():
                sne = json.loads(Path(man["pantheon_sne"]["file"]).read_text(encoding="utf-8"))
                if slot == 12:
                    loz = [s for s in sne if s.get("zhd") and s.get("mu_sh0es") and 0.01 < s["zhd"] < 0.08]
                    return f"Pantheon+ SNe Slice #13 (Local Hubble Flow H0 Fit, n={len(loz)} SNe in 0.01<z<0.08): Fit mu = 5*log10(c*z/H0) + 25 weighted by 1/mu_err^2 and bootstrap H0 +- sigma."
                if slot == 13:
                    hiz = [s for s in sne if s.get("zhd") and s.get("mu_sh0es") and s["zhd"] > 0.02]
                    return f"Pantheon+ SNe Slice #14 (Cosmic Acceleration vs Coasting Milne Universe, n={len(hiz)} SNe up to z={max(s['zhd'] for s in hiz):.2f}): Compare flat LambdaCDM (Omega_m~0.3, Omega_L~0.7) chi2 against non-accelerating Omega_L=0 baseline."
                if slot == 14:
                    pec = [abs(s["zhd"] - s["zhel"]) * 299792.458 for s in sne if s.get("zhd") and s.get("zhel") and s["zhd"] < 0.05]
                    far_pec = [abs(s["zhd"] - s["zhel"]) * 299792.458 for s in sne if s.get("zhd") and s.get("zhel") and s["zhd"] > 0.3]
                    if pec and far_pec:
                        return f"Pantheon+ SNe Slice #15 (Peculiar Velocity / CMB Dipole Correction c*|zhd-zhel|): Nearby z<0.05 mean={sum(pec)/len(pec):.1f} km/s (n={len(pec)}) vs z>0.3 mean={sum(far_pec)/len(far_pec):.1f} km/s (n={len(far_pec)})."
                if slot == 15:
                    mb = [(s["mu_sh0es"] - s["m_b_corr"]) for s in sne if s.get("mu_sh0es") is not None and s.get("m_b_corr") is not None and s.get("zhd") and s["zhd"] > 0.01]
                    return f"Pantheon+ SNe Slice #16 (Absolute Magnitude M_B = m_b_corr - mu_sh0es Calibration Stability, n={len(mb)}): Mean (-M_B) = {sum(mb)/len(mb):.4f} mag — test redshift drift dM_B/dz == 0 across low-z vs high-z."
                if slot == 16:
                    errs_lo = [s["mu_err"] for s in sne if s.get("mu_err") and s.get("zhd") and 0.01 < s["zhd"] < 0.1]
                    errs_hi = [s["mu_err"] for s in sne if s.get("mu_err") and s.get("zhd") and s["zhd"] > 0.5]
                    if errs_lo and errs_hi:
                        return f"Pantheon+ SNe Slice #17 (Distance-Modulus Error Scaling): Mean mu_err is {sum(errs_lo)/len(errs_lo):.3f} mag at 0.01<z<0.1 (n={len(errs_lo)}) vs {sum(errs_hi)/len(errs_hi):.3f} mag at z>0.5 (n={len(errs_hi)})."
                if slot == 17:
                    mid = [s for s in sne if s.get("zhd") and s.get("mu_sh0es") and 0.01 < s["zhd"] < 0.8]
                    return f"Pantheon+ SNe Slice #18 (Cosmographic q0 Taylor Expansion, n={len(mid)}): Fit d_L(z) = (c/H0)*[z + 0.5*(1 - q0)*z^2] to test cosmic acceleration q0 < 0 vs decelerating q0 >= 0."

        # Slots 18-23: GWOSC .hdf5 Strain (Earthquakes disabled by default unless SCIENCE_ENABLE_EARTHQUAKES=1)
        if OPEN_CATALOGS_MANIFEST.exists() and os.getenv("SCIENCE_ENABLE_EARTHQUAKES", "0") == "1":
            man = json.loads(OPEN_CATALOGS_MANIFEST.read_text(encoding="utf-8")).get("catalogs", {})
            if slot in (18, 19, 20, 21) and "earthquakes" in man and Path(man["earthquakes"]["file"]).exists():
                eqs = json.loads(Path(man["earthquakes"]["file"]).read_text(encoding="utf-8"))
                if slot == 18:
                    mags = [q["mag"] for q in eqs if q.get("mag") and q["mag"] >= 4.5]
                    b_aki = _m.log10(_m.e) / (sum(mags) / len(mags) - 4.45)
                    return f"USGS Earthquakes Slice #19 (Gutenberg-Richter Aki-Utsu b-Value MLE, N={len(mags)} M>=4.5): Sample mean mag={sum(mags)/len(mags):.3f} implies b_MLE ~ {b_aki:.3f} (test exponential magnitude distribution + bootstrap CI)."
                if slot == 19:
                    shal = [q["mag"] for q in eqs if q.get("mag") and q.get("depth_km") is not None and q["depth_km"] <= 35.0]
                    deep = [q["mag"] for q in eqs if q.get("mag") and q.get("depth_km") is not None and q["depth_km"] >= 150.0]
                    if shal and deep:
                        return f"USGS Earthquakes Slice #20 (Crustal vs Deep Wadati-Benioff Slab Seismicity): Shallow <=35 km (n={len(shal)}, mean mag={sum(shal)/len(shal):.3f}) vs deep >=150 km (n={len(deep)}, mean mag={sum(deep)/len(deep):.3f})."
                if slot == 20:
                    tms = sorted(q["time_ms"] / 1000.0 for q in eqs if q.get("time_ms"))
                    dts = [tms[k + 1] - tms[k] for k in range(len(tms) - 1) if tms[k + 1] > tms[k]]
                    if dts:
                        mean_dt = sum(dts) / len(dts)
                        std_dt = (sum((x - mean_dt) ** 2 for x in dts) / len(dts)) ** 0.5
                        return f"USGS Earthquakes Slice #21 (Inter-Event Waiting Time Clustering, n={len(dts)} intervals): Mean dt={mean_dt:.1f} s, CV=std/mean={std_dt/mean_dt:.3f} (compare against memoryless Poisson H0 where CV=1.0 via KS test)."
                if slot == 21:
                    energies = [10 ** (1.5 * q["mag"] + 4.8) for q in eqs if q.get("mag")]
                    top5_share = sum(sorted(energies, reverse=True)[:5]) / sum(energies)
                    return f"USGS Earthquakes Slice #22 (Gutenberg-Richter Seismic Energy Pareto Concentration, N={len(energies)}): E = 10^(1.5*M + 4.8) [J]; top 5 events release {100*top5_share:.1f}% of total global radiated seismic energy."
        if GWOSC_STRAIN_MANIFEST.exists():
            gman = json.loads(GWOSC_STRAIN_MANIFEST.read_text(encoding="utf-8")).get("events", {})
            ev_names = sorted(gman.keys())
            if ev_names:
                ev_pick = ev_names[run_idx % len(ev_names)]
                return (
                    f"GWOSC LIGO Strain Slice #{slot + 1} (Raw 4096 Hz .hdf5 Detector Strain): Event `{ev_pick}` H1+L1 32s strain files — "
                    f"load `man = json.load(open(os.environ['GWOSC_STRAIN_MANIFEST']))['events']['{ev_pick}']['detectors']`, then "
                    f"`h1 = h5py.File(man['H1']['file'], 'r')['strain']['Strain'][()]` (and `'L1'`) — "
                    f"test ASD-whitened H1-L1 cross-correlation peak near GPS {gman[ev_pick]['gps']} against >=25 off-source time-slide null trials."
                )
    except Exception:
        pass
    return ""


_HIST_STOPWORDS = _INDEX_STOPWORDS | {
    "black", "hole", "holes", "general", "relativity", "physics", "verified",
    "empirical", "test", "testing", "check", "consistent", "consistency", "using",
    "model", "data", "analysis", "value", "values", "equation", "formula", "pass",
}


def retrieve_relevant_historical_data(
    query_text: str,
    limit: int = 3,
    min_overlap: int = 2,
    include_code: bool = False,
) -> tuple[List[Dict[str, Any]], str]:
    """
    Search the full science.db historical archive for genuinely relevant prior verified runs.
    Returns `(matches, formatted_block)`. If no prior run meets `min_overlap`, returns `([], "")`
    so irrelevant history is never forced into context ("if available").
    """
    if not DB_FILE.exists():
        return [], ""
    q_tokens = {
        w for w in re.findall(r"[a-z0-9_]{4,}", (query_text or "").lower())
        if w not in _HIST_STOPWORDS and not w.isdigit()
    }
    if not q_tokens:
        return [], ""

    try:
        with _open_db(DB_FILE, timeout=15.0) as conn:
            conn.row_factory = sqlite3.Row
            # Pull top quality-tier discoveries + recent verified runs across the whole archive
            rows = conn.execute(
                """
                SELECT id, title, domain, hypothesis, insight, experiment_code, experiment_output,
                       novelty_score, is_unique, data_first, created_at
                FROM articles
                WHERE verified = 1 AND experiment_passed = 1
                ORDER BY
                    CASE
                        WHEN is_unique = 1 OR novelty_score >= 85 THEN 3
                        WHEN novelty_score >= 70 THEN 2
                        WHEN novelty_score >= 55 THEN 1
                        ELSE 0
                    END DESC,
                    rowid DESC
                LIMIT 800
                """
            ).fetchall()
    except Exception:
        return [], ""

    scored: List[tuple[tuple, Dict[str, Any]]] = []
    seen_titles: set[str] = set()
    for r in rows:
        d = dict(r)
        t_norm = str(d.get("title") or "").strip().lower()
        if not t_norm or t_norm in seen_titles:
            continue
        hay_tokens = set(
            re.findall(
                r"[a-z0-9_]{4,}",
                f"{d.get('title','')} {d.get('domain','')} {d.get('hypothesis','')} {d.get('insight','')[:260]}".lower(),
            )
        )
        matched = q_tokens & hay_tokens
        overlap = len(matched)
        if overlap < min_overlap:
            continue
        seen_titles.add(t_norm)
        nov = int(d.get("novelty_score") or 0)
        tier_rank = 3 if (d.get("is_unique") or nov >= 85) else (2 if nov >= 70 else (1 if nov >= 55 else 0))
        d["matched_terms"] = sorted(matched)[:6]
        key = (overlap, tier_rank, 1 if d.get("data_first") else 0, nov)
        scored.append((key, d))

    if not scored:
        return [], ""

    scored.sort(key=lambda x: x[0], reverse=True)
    top_matches = [item for _, item in scored[:limit]]
    blocks = []
    for idx, ex in enumerate(top_matches, 1):
        nov = int(ex.get("novelty_score") or 0)
        out_snip = str(ex.get("experiment_output") or "").replace("\n", " | ")[:220]
        hyp_snip = str(ex.get("hypothesis") or "").replace("\n", " ")[:180]
        conc_snip = str(ex.get("insight") or "").replace("\n", " ")[:200]
        entry_txt = (
            f"Historical Example {idx} [Score {nov}% | {ex.get('domain', 'Science')} | matched: {', '.join(ex.get('matched_terms', []))}]:\n"
            f"  Title: {ex.get('title', '')}\n"
            f"  Prior Hypothesis: {hyp_snip}\n"
            f"  Measured Output: {out_snip}\n"
            f"  Prior Conclusion: {conc_snip}"
        )
        if include_code and str(ex.get("experiment_code") or "").strip():
            code_snip = str(ex.get("experiment_code") or "").strip()[:520]
            entry_txt += f"\n  Reference Code:\n```python\n{code_snip}\n```"
        blocks.append(entry_txt)

    formatted = (
        "\nRelevant Historical Lab Data (available from archive — use in OBSERVE & COMPARE as verified numerical baselines to build on or test against; DO NOT repeat the exact same test):\n"
        + "\n".join(blocks)
        + "\n"
    )
    return top_matches, formatted


def _log_mk3_three_laws_sft(scout_brief: str, entry: Dict[str, Any], hist_block: str = "") -> None:
    """Persist verified Three-Laws + Controlled-Experiment runs (with relevant historical context when available) for Mk3 training."""
    try:
        if not entry.get("verified") or not _is_controlled_experiment(entry.get("experiment_code", ""), entry.get("experiment_output", "")):
            return
        out_path = BASE_DIR / "memory" / "training" / "mk3_live_three_laws_sft.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "title": entry.get("title"),
            "domain": entry.get("domain"),
            "three_laws": {
                "observe": scout_brief[:500],
                "compare": entry.get("mini_experiment", ""),
                "hypothesis": entry.get("hypothesis", ""),
            },
            "math_derivation": entry.get("math_derivation", ""),
            "experiment_code": entry.get("experiment_code", ""),
            "analyze": entry.get("critic_takeaway", "")[:350],
            "conclude": entry.get("insight", ""),
            "novelty_score": entry.get("novelty_score", 0),
        }
        user_msg = f"Domain: {entry.get('domain')}\nObservation & Comparison Brief:\n{scout_brief[:1200]}"
        if hist_block:
            user_msg += f"\n{hist_block[:1200]}"
        w_think = str(entry.get("writer_think") or "").strip()
        asst_txt = json.dumps(payload, ensure_ascii=False)
        if w_think:
            asst_txt = f"<think>\n{w_think[:1800]}\n</think>\n{asst_txt}"
        rec = {
            "messages": [
                {"role": "system", "content": SCIENCE_ROLE_PROMPTS["writer"]},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": asst_txt},
            ]
        }
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _log_repair_sft(broken_code: str, err_out: str, fixed_raw: str) -> None:
    """Append a verified Self-Repair trajectory to memory/training/self_repair_sft.jsonl."""
    try:
        out_path = BASE_DIR / "memory" / "training" / "self_repair_sft.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a Python computational physics debugger. Fix the broken script using the sandbox traceback and return ONLY valid JSON with corrected \"experiment_code\".",
                },
                {
                    "role": "user",
                    "content": f"Broken code:\n```python\n{(broken_code or '')[:1400]}\n```\nError/Output:\n{(err_out or '')[:600]}",
                },
                {"role": "assistant", "content": (fixed_raw or "")[:4000]},
            ]
        }
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _extract_think_trace(raw: str) -> str:
    if not raw:
        return ""
    blocks = [m.strip() for m in re.findall(r"<think>(.*?)</think>", raw, flags=re.DOTALL | re.IGNORECASE) if m.strip()]
    if blocks:
        return "\n\n".join(blocks)
    if "</think>" in raw.lower():
        head = re.split(r"</think>", raw, maxsplit=1, flags=re.IGNORECASE)[0]
        return re.sub(r"^<think>", "", head.strip(), flags=re.IGNORECASE).strip()
    if raw.lstrip().lower().startswith("<think>"):
        return re.sub(r"^<think>", "", raw.lstrip(), flags=re.IGNORECASE).strip()
    return ""


def _strip_think_tags(raw: str) -> str:
    if not raw:
        return ""
    s = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE)
    if "</think>" in s.lower():
        s = re.split(r"</think>", s, maxsplit=1, flags=re.IGNORECASE)[-1]
    return s.strip()


def _log_think_contrast_dpo(user_prompt: str, chosen_raw: str, rejected_raw: str, family: str) -> None:
    """Save an on-policy (correct <think> + passing answer vs incorrect <think> + failed/shallow answer) DPO pair."""
    try:
        c_think = _extract_think_trace(chosen_raw)
        r_think = _extract_think_trace(rejected_raw) or "[OBSERVE] Failed execution or unclosed <think> trace."
        if not c_think or c_think == r_think:
            return
        # Guard against truncated chosen JSON so continual DPO never rewards incomplete JSON
        c_obj = _extract_json_obj(chosen_raw)
        if not isinstance(c_obj, dict) or not str(c_obj.get("experiment_code") or "").strip():
            return
        c_norm = f"<think>\n{c_think}\n</think>\n\n{json.dumps(c_obj, ensure_ascii=False)}"
        r_body = _strip_think_tags(rejected_raw)
        r_norm = f"<think>\n{r_think[:2500]}\n</think>\n\n{r_body[:8000]}"
        out_path = BASE_DIR / "memory" / "training" / "mk3_think_contrast_dpo.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "family": family,
            "model": os.getenv("SCIENCEBOT_VERSION_NAME", "sciencebot-mk4-8b"),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "prompt": [
                {"role": "system", "content": SCIENCE_ROLE_PROMPTS["writer"]},
                {"role": "user", "content": (user_prompt or "")[:3600]},
            ],
            "chosen": c_norm[:12000],
            "rejected": r_norm[:12000],
        }
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _log_think_telemetry(entry: Dict[str, Any]) -> None:
    """Record every live <think> trace with pass/verify/novelty outcome for Mk3 <think> DPO & auditing."""
    try:
        tt = str(entry.get("think_trace") or "").strip()
        if not tt:
            return
        out_path = BASE_DIR / "memory" / "training" / "mk2_think_traces.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "id": entry.get("id"),
            "created_at": entry.get("created_at"),
            "sciencebot_version": entry.get("sciencebot_version"),
            "domain": entry.get("domain"),
            "title": entry.get("title"),
            "experiment_passed": bool(entry.get("experiment_passed")),
            "verified": bool(entry.get("verified")),
            "novelty_score": int(entry.get("novelty_score") or 0),
            "think_chars": len(tt),
            "think_trace": tt[:5000],
        }
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _extract_json_obj(raw: str) -> Optional[Dict[str, Any]]:
    body_no_think = _strip_think_tags(raw)
    cleaned = _strip_json_fences(body_no_think)
    start = cleaned.find("{")
    end = cleaned.rfind("}") + 1
    if start != -1 and end > start:
        snippet = cleaned[start:end]
        for candidate in (
            snippet,
            re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", snippet),
        ):
            try:
                parsed = json.loads(candidate, strict=False)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    # Fallback: extract Python code block + key fields if JSON had unescaped quotes/backslashes or hit num_predict
    m_code = re.search(r"```python\s*(.*?)```", body_no_think or "", re.DOTALL | re.IGNORECASE)
    if not m_code:
        m_code = re.search(r'"experiment_code"\s*:\s*"((?:\\.|[^"\\])*)"', body_no_think or "", re.DOTALL)
    if m_code:
        code_txt = m_code.group(1).replace("\\n", "\n").replace('\\"', '"').strip()
        out: Dict[str, Any] = {"experiment_code": code_txt}
        for key in ("title", "domain", "insight", "hypothesis", "confidence"):
            mk = re.search(rf'"{key}"\s*:\s*"([^"]*)"', raw or "")
            if mk:
                out[key] = mk.group(1)
        return out
    # Rescue truncated `"experiment_code": "..."` (e.g. hit num_predict mid-script) up to the last complete statement
    m_trunc = re.search(r'"experiment_code"\s*:\s*"((?:\\.|[^"\\])*)', body_no_think or "", re.DOTALL)
    if m_trunc:
        import ast as _ast
        raw_lines = m_trunc.group(1).replace("\\r", "").split("\\n")
        salvaged = "\n".join(raw_lines[:-1] if len(raw_lines) > 2 else raw_lines).replace('\\"', '"').replace("\\\\", "\\").strip()
        while salvaged and "\n" in salvaged:
            try:
                _ast.parse(salvaged)
                break
            except SyntaxError:
                salvaged = salvaged.rsplit("\n", 1)[0].strip()
        if len(salvaged) >= 20:
            try:
                _ast.parse(salvaged)
                out_trunc: Dict[str, Any] = {"experiment_code": salvaged}
                for key in ("title", "domain", "insight", "hypothesis", "confidence"):
                    mk = re.search(rf'"{key}"\s*:\s*"([^"]*)"', raw or "")
                    if mk:
                        out_trunc[key] = mk.group(1)
                return out_trunc
            except SyntaxError:
                pass
    return None


import threading
_PHONE_ALERT_LOCK = threading.Lock()
_LAST_ALERT_FILE = BASE_DIR / "memory" / "last_phone_alert.txt"


def _looks_like_prompt_leak_title(title: str) -> bool:
    """Reject titles that contain raw prompt instructions or incomplete/rejected artifacts."""
    low = " ".join(str(title or "").lower().split())
    if len(low) < 10:
        return True
    bad_markers = (
        "load real ",
        "json.load(",
        "os.environ[",
        "gwosc_strain_manifest",
        "gwtc_catalog_path",
        "open_catalogs_manifest",
        "zero-spoiler discovery",
        "split events deterministically",
        "(incomplete sections)",
        "auto-reject",
        "blind multi-band strain scan",
        "assigned empirical catalog mission",
    )
    return any(tok in low for tok in bad_markers)


def _is_frontier_phone_candidate(entry: Dict[str, Any]) -> bool:
    """Enforce frontier-only hygiene gates on automated ScienceBot phone alerts."""
    if os.getenv("PHONE_ALERT_FRONTIER_ONLY", "1") != "1":
        return True
    phase = str(entry.get("research_phase") or "frontier").strip().lower()
    if phase != "frontier":
        return False
    if _looks_like_prompt_leak_title(str(entry.get("title") or "")):
        return False
    if entry.get("reproducible") is not True:
        return False
    lit_status = str(entry.get("literature_status") or "").strip().upper()
    if lit_status == "KNOWN_OR_EXTENDS_LITERATURE":
        return False
    repro_out = str(entry.get("repro_output_snip") or entry.get("experiment_output") or "")
    if _degenerate_output_reason(repro_out):
        return False
    return True


def send_phone_alert(entry: Dict[str, Any], force: bool = False) -> bool:
    """Send a push notification via ntfy.sh only for reproducible, novel frontier discoveries (15m cooldown)."""
    if not force and os.getenv("PHONE_ALERTS_ENABLED", "1") != "1":
        return False
    topic = (os.getenv("NTFY_TOPIC") or "").strip()
    if not topic:
        return False
    is_unique = bool(entry.get("is_unique"))
    data_first = bool(entry.get("data_first"))
    frontier_directed = bool(entry.get("frontier_directed"))
    score = int(entry.get("novelty_score") or 0)
    verified = bool(entry.get("verified"))
    min_score = int(os.getenv("PHONE_ALERT_MIN_SCORE", "82"))
    df_min_score = int(os.getenv("PHONE_ALERT_DATA_FIRST_MIN_SCORE", "75"))
    fd_min_score = int(os.getenv("PHONE_ALERT_FRONTIER_DIRECTED_MIN_SCORE", "75"))
    qualifies = verified and is_unique and (
        score >= min_score
        or (data_first and score >= df_min_score)
        or (frontier_directed and score >= fd_min_score)
    )
    if not force and not qualifies:
        return False
    if not force and _degenerate_output_reason(str(entry.get("experiment_output") or "")):
        return False
    if not force and not _is_frontier_phone_candidate(entry):
        return False

    cooldown_s = int(os.getenv("PHONE_ALERT_COOLDOWN_S", "900"))
    if not force and cooldown_s > 0:
        with _PHONE_ALERT_LOCK:
            now = time.time()
            try:
                last_ts = float(_LAST_ALERT_FILE.read_text(encoding="utf-8").strip()) if _LAST_ALERT_FILE.exists() else 0.0
            except Exception:
                last_ts = 0.0
            if now - last_ts < cooldown_s:
                return False
            try:
                _LAST_ALERT_FILE.parent.mkdir(parents=True, exist_ok=True)
                _LAST_ALERT_FILE.write_text(str(now), encoding="utf-8")
            except OSError:
                pass

    art_id = str(entry.get("id") or "")
    if not force and art_id and not os.getenv("PYTEST_CURRENT_TEST"):
        try:
            import importlib
            import export_site as _es_mod
            _es_mod = importlib.reload(_es_mod)
            _es_mod.deploy_site()
        except Exception:
            pass
    title = str(entry.get("title") or "SideQuestAI Discovery")[:140]
    domain = str(entry.get("domain") or "Physics")
    insight = str(entry.get("insight") or "")[:360]
    prefix = "NOVEL LEAD" if is_unique else f"Verified ({score}%)"
    body = f"[{domain}]\n{insight}\n\nhttps://sidequestai.org/#article-{art_id}" if art_id else f"[{domain}]\n{insight}"
    safe_title = f"{prefix}: {title}".encode("ascii", "ignore").decode("ascii").strip()
    try:
        r = requests.post(
            f"https://ntfy.sh/{topic}",
            data=body.encode("utf-8"),
            headers={
                "Title": safe_title,
                "Priority": "high" if is_unique else "default",
                "Tags": "star,telescope" if is_unique else "white_check_mark,atom_symbol",
                "Click": f"https://sidequestai.org/#article-{art_id}" if art_id else "https://sidequestai.org",
            },
            timeout=8,
        )
        return r.status_code == 200
    except Exception:
        return False


def _fetch_arxiv_papers(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Fetch recent papers from arXiv's free Atom API without extra dependencies."""
    encoded = urllib.parse.quote(query, safe=":+")
    url = (
        f"https://export.arxiv.org/api/query?search_query={encoded}"
        f"&sortBy=submittedDate&sortOrder=descending&max_results={max_results}"
    )
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "HiveScienceBot/1.0"})
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.text)
        papers = []
        for entry in root.findall("atom:entry", ATOM_NS):
            title = " ".join((entry.findtext("atom:title", "", ATOM_NS) or "").split())
            summary = " ".join((entry.findtext("atom:summary", "", ATOM_NS) or "").split())
            link = (entry.findtext("atom:id", "", ATOM_NS) or "").strip()
            if title:
                papers.append({"title": title, "summary": summary[:450], "url": link})
        return papers
    except Exception:
        return []


def _fetch_wikipedia_summary(query: str) -> Optional[Dict[str, str]]:
    """Fetch a matching Wikipedia article summary via Wikipedia's free public API."""
    headers = {"User-Agent": "HiveScienceBot/1.0 (https://localhost)"}
    try:
        search_resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": 1,
            },
            headers=headers,
            timeout=8,
        )
        if search_resp.status_code != 200:
            return None
        hits = search_resp.json().get("query", {}).get("search", [])
        if not hits:
            return None
        title = hits[0].get("title", "").strip()
        if not title:
            return None
        slug = urllib.parse.quote(title.replace(" ", "_"), safe="")
        sum_resp = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
            headers=headers,
            timeout=8,
        )
        if sum_resp.status_code != 200:
            return None
        data = sum_resp.json()
        extract = (data.get("extract") or "").strip()
        page_url = (
            data.get("content_urls", {}).get("desktop", {}).get("page")
            or f"https://en.wikipedia.org/wiki/{slug}"
        )
        return {
            "title": data.get("title") or title,
            "extract": extract[:600],
            "url": page_url,
        }
    except Exception:
        return None


_DEGENERATE_OUTPUT_PATTERNS = (
    (re.compile(r"\bchecked\s+0\b", re.I), "Checked 0 items (empty loop)"),
    (re.compile(r"\b0\s+(?:events|rows|samples|galaxies|stars|models|trials|cases|points)\s+(?:checked|examined|loaded|found|matched|processed)\b", re.I), "0 items processed"),
    (re.compile(r"\b(?:events|rows|samples|models)\s+(?:checked|examined|loaded|found|processed)\s*[:=]\s*0\b", re.I), "0 items processed"),
    (re.compile(r"loaded[^.\n]*:\s*0\s+events|\b0\s+events\s+with\s+valid", re.I), "0 events loaded"),
    (re.compile(r"failed to load|could not load|could not read catalog|unable to load|error loading|catalogue not found|catalog not found|traceback \(most recent", re.I), "Data load failed"),
    (re.compile(r"using toy model|fallback to toy|falling back to|using a mock|mock sample|dummy data|mock data|placeholder|synthetic fallback", re.I), "Fell back to toy/mock stub"),
    (re.compile(r"further implementation needed|implementation needed|not yet implemented|not implemented|to be implemented|work in progress|skeleton script|script loaded", re.I), "Unfinished stub / placeholder output"),
    (re.compile(r"no events found|no matching events|dataset not found", re.I), "No data/events found"),
    (re.compile(r"\bnan\b|\binf\b", re.I), "NaN or Inf in output"),
    (re.compile(r"^total gw events in catalog:\s*\d+\s*$", re.I), "Only printed catalog count (no experiment)"),
)


def _degenerate_output_reason(out: str) -> Optional[str]:
    txt = (out or "").strip()
    labeled_num = re.search(
        r"(?:ANSWER|SHARD\d\w*|SEC\d\w*|SUB_\w*|OBSERVED|BASELINE|SWEEP|RESULT|METRIC|RATIO|MEAN|MEDIAN|SLOPE|SCORE|DELTA|VAL)\s*[:=]\s*[-+]?\d",
        txt,
        re.I,
    )
    has_float_pass = (
        len(txt) >= 12
        and "PASS" in txt.upper()
        and bool(re.search(r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+[eE][-+]?\d+", txt))
    )
    if len(txt) < 20 and not labeled_num and not has_float_pass:
        return "Output too short (<20 chars)"
    if not re.search(r"\d", txt):
        return "No numeric measurement in output"
    for pat, reason in _DEGENERATE_OUTPUT_PATTERNS:
        if pat.search(txt):
            return reason
    return None


def _auto_fix_missing_block_indents(src: str) -> str:
    """Deterministically indent unindented 1-line bodies immediately following with/for/if/def: headers."""
    import ast as _ast

    hdr_prefixes = ("with ", "for ", "if ", "elif ", "else:", "try:", "except", "finally:", "def ")
    lines = src.splitlines()
    changed = False
    for _ in range(8):
        try:
            _ast.parse("\n".join(lines))
            return "\n".join(lines) if changed else src
        except IndentationError as ie:
            err_ln = (ie.lineno or 0) - 1
            if 0 < err_ln < len(lines):
                prev_idx = err_ln - 1
                while prev_idx >= 0 and (not lines[prev_idx].strip() or lines[prev_idx].lstrip().startswith("#")):
                    prev_idx -= 1
                if prev_idx >= 0:
                    prev_l = lines[prev_idx]
                    cur_l = lines[err_ln]
                    prev_ind = len(prev_l) - len(prev_l.lstrip(" "))
                    cur_ind = len(cur_l) - len(cur_l.lstrip(" "))
                    if prev_l.lstrip().startswith(hdr_prefixes) and prev_l.rstrip().endswith(":") and cur_ind <= prev_ind and cur_l.strip():
                        lines[err_ln] = (" " * (prev_ind + 4)) + cur_l.lstrip(" ")
                        changed = True
                        continue
            break
        except SyntaxError:
            break
    return "\n".join(lines) if changed else src


def _run_experiment_code(code: str, timeout_s: int = 25) -> Dict[str, Any]:
    """Execute a self-contained Python experiment script in an isolated subprocess."""
    raw_stripped = _strip_json_fences(code or "").replace("\r\n", "\n").replace("\t", "    ")
    clean_code = _auto_fix_missing_block_indents(textwrap.dedent(raw_stripped).strip())
    if not clean_code:
        return {"passed": False, "output": "No experiment code provided.", "code": ""}

    # Basic safety & AST integrity guard against destructive calls, silent stubs, or syntax errors
    blocked = ("shutil.rmtree", "os.remove", "os.unlink", "subprocess.", "socket.")
    for bad in blocked:
        if bad in clean_code:
            return {
                "passed": False,
                "output": f"Blocked unsafe call '{bad}' in experiment script.",
                "code": clean_code,
            }
    if audit_code_ast is not None:
        ast_res = audit_code_ast(
            clean_code,
            is_test=False,
            allow_network=False,
            allow_random_simulation=True,
        )
        if not ast_res.get("ok"):
            ast_reasons = ", ".join(ast_res.get("reasons") or ["ast_audit_failed"])
            return {
                "passed": False,
                "output": f"AST security/integrity guard rejected script: {ast_reasons}",
                "code": clean_code[:12000],
            }

    try:
        preamble = [
            "import json, math, os",
            "import sys as _sb_sys",
            f"if {repr(str(BASE_DIR))} not in _sb_sys.path:",
            f"    _sb_sys.path.insert(0, {repr(str(BASE_DIR))})",
            "try:",
            "    import numpy as np",
            "    import scipy",
            "    from scipy import stats",
            "    from scipy.stats import spearmanr, pearsonr, linregress, permutation_test",
            "except Exception:",
            "    pass",
        ]
        needs_catalog_helpers = any(
            tok in clean_code
            for tok in ("open_catalog_loader", "kerr_gpu_lab", "load_catalog", "load_gwosc_strain", "load_gwtc_events")
        )
        if needs_catalog_helpers:
            preamble.extend([
                "try:",
                "    from open_catalog_loader import load_catalog, load_gwosc_strain, load_gwtc_events",
                "except Exception:",
                "    pass",
            ])
        needs_stats_kit = any(
            tok in clean_code
            for tok in ("sci_stats_kit", "partial_ols_test", "power_law_test", "spearman_holdout_test", "sign_asymmetry_test", "group_comparison_test", "autocorrelation_adjusted_test", "finite_arrays")
        )
        if needs_stats_kit:
            preamble.extend([
                "try:",
                "    from sci_stats_kit import partial_ols_test, power_law_test, spearman_holdout_test, sign_asymmetry_test, group_comparison_test, autocorrelation_adjusted_test, finite_arrays",
                "except Exception:",
                "    pass",
            ])
        if "OPEN_CATALOGS_MANIFEST[" in clean_code and "OPEN_CATALOGS_MANIFEST =" not in clean_code:
            preamble.extend([
                "try:",
                "    OPEN_CATALOGS_MANIFEST = json.load(open(os.environ['OPEN_CATALOGS_MANIFEST'], encoding='utf-8'))",
                "except Exception:",
                "    pass",
            ])
        runner_code = "\n".join(preamble) + "\n" + clean_code
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
            tmp.write(runner_code)
            tmp_path = tmp.name
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        if GWTC_CATALOG_FILE.exists():
            env["GWTC_CATALOG_PATH"] = str(GWTC_CATALOG_FILE)
        if GWOSC_STRAIN_MANIFEST.exists():
            env["GWOSC_STRAIN_MANIFEST"] = str(GWOSC_STRAIN_MANIFEST)
        if OPEN_CATALOGS_MANIFEST.exists():
            env["OPEN_CATALOGS_MANIFEST"] = str(OPEN_CATALOGS_MANIFEST)
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", tmp_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout_s,
        )
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        combined = "\n".join(part for part in (out, f"STDERR: {err}" if err else "") if part)
        upper_out = out.upper()
        honest_bound_phrase = bool(re.search(r"BELOW\s+.*THRESHOLD|NOT\s+FALSIFIED|HONEST[_\s]NULL|NULL[_\s]CONFIRMED", upper_out))
        explicit_fail = (
            bool(re.search(r"\bFAIL\b", upper_out))
            and not bool(re.search(r"\bPASS\b", upper_out))
            and not honest_bound_phrase
        )
        degen_reason = _degenerate_output_reason(out)
        if degen_reason:
            combined = "\n".join(part for part in (combined, f"AUTO-REJECT: {degen_reason}") if part)
        passed = proc.returncode == 0 and bool(out) and not explicit_fail and not degen_reason
        return {
            "passed": passed,
            "output": (combined or "(no output)")[:1500],
            "code": clean_code[:12000],
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "output": f"Experiment timed out after {timeout_s}s.", "code": clean_code[:12000]}
    except Exception as e:
        return {"passed": False, "output": f"Execution error: {e}", "code": clean_code[:12000]}
    finally:
        try:
            if "tmp_path" in locals() and os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass


def _has_any_api_key() -> bool:
    if os.getenv("BRAIN_PROVIDER", "").lower() in ("ollama", "custom", "hybrid"):
        return True
    return any(
        os.getenv(k)
        for k in (
            "BRAIN_API_KEY",
            "GROQ_API_KEY",
            "GEMINI_API_KEY",
            "OPENROUTER_API_KEY",
            "RUNPOD_ENDPOINT_ID",
        )
    )


class _NoopAsyncCtx:
    """No-op async context manager used when an outer batch lock guards parallel cycles."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _CycleSlotProxy:
    """Per-slot telemetry wrapper for parallel ScienceBot cycles (slots > 0 avoid clobbering primary UI state)."""

    def __init__(self, bot: "ScienceBot", slot_id: int, run_number: int):
        self._bot = bot
        self.slot_id = slot_id
        self.current_run_details: Dict[str, Any] = {
            "run_number": run_number,
            "slot_id": slot_id,
            "events": [],
        }

    def _set_stage(self, stage: str) -> None:
        if self.slot_id == 0:
            self._bot._set_stage(stage)

    def _log_run_step(self, message: str, **updates: Any) -> None:
        if self.slot_id == 0:
            self._bot._log_run_step(message, **updates)
            return
        events = list(self.current_run_details.get("events", []))
        events.append(f"{datetime.now().strftime('%H:%M:%S')} · [Slot-{self.slot_id + 1}] {message}")
        self.current_run_details.update(updates)
        self.current_run_details["events"] = events[-25:]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._bot, name)


class ScienceBot:
    """
    Scheduled AI Science Bot powered by the Hive Mind DroneAgent stack.
    Runs computational experiments in Python, audits results with Critic & Judge,
    and stores verified articles in SQLite (memory/science.db).
    """

    def __init__(self):
        _load_dotenv_if_needed()
        self.enabled: bool = True
        self.interval_minutes: int = int(os.getenv("SCIENCE_INTERVAL_MINUTES", "30"))
        self.topic_focus: str = os.getenv("SCIENCE_TOPIC_FOCUS", "").strip()
        self.mode: str = os.getenv("SCIENCE_MODE", "full").lower()
        self.research_phase: str = os.getenv("SCIENCE_RESEARCH_PHASE", "foundation").lower()
        if self.research_phase not in ("foundation", "frontier"):
            self.research_phase = "foundation"
        self.arxiv_grounding: bool = os.getenv("SCIENCE_ARXIV_GROUNDING", "1") == "1"
        self.strict_publish: bool = os.getenv("SCIENCE_STRICT_PUBLISH", "1") == "1"
        self.inter_call_delay_s: float = float(os.getenv("SCIENCE_DRONE_DELAY_S", "4.0"))
        default_workers = "3" if os.getenv("BRAIN_PROVIDER", "").lower() == "runpod_serverless" else "1"
        self.workers_per_run: int = max(1, min(5, int(os.getenv("SCIENCE_WORKERS_PER_RUN", default_workers))))
        self.schedule_enabled: bool = os.getenv("SCIENCE_SCHEDULE_ENABLED", "0") == "1"
        self.schedule_start: str = os.getenv("SCIENCE_SCHEDULE_START", "22:00")
        self.schedule_end: str = os.getenv("SCIENCE_SCHEDULE_END", "07:00")
        self.contributor_email: str = os.getenv("SCIENCEBOT_CONTRIBUTOR_EMAIL", "").strip()
        self.sciencebot_version: str = os.getenv("SCIENCEBOT_VERSION_NAME", "").strip()
        self.hub_url: str = os.getenv("SIDEQUEST_HUB_URL", "").strip().rstrip("/")

        self.running: bool = False
        self.current_stage: str = "Initializing..."
        self.current_run_details: Dict[str, Any] = {}
        self.next_run_epoch: Optional[float] = None
        self.total_runs: int = 0
        self.last_error: Optional[str] = None
        self.feed: List[Dict[str, Any]] = []

        self._subscribers: List[asyncio.Queue] = []
        self._wake_event = asyncio.Event()
        self._run_lock = asyncio.Lock()
        self._db_lock = asyncio.Lock()
        self._claimed_urls: set[str] = set()
        self._active_cycle_count: int = 0
        self._turbo_pub_count: int = 0
        self._prefetch_task: Optional[asyncio.Task] = None
        self._init_db()
        self._load_state()
        self._run_seq: int = self.total_runs

    def _init_db(self) -> None:
        DB_FILE.parent.mkdir(parents=True, exist_ok=True)
        with _open_db(DB_FILE, timeout=30.0) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS articles (
                    id TEXT PRIMARY KEY,
                    created_at TEXT,
                    title TEXT,
                    domain TEXT,
                    insight TEXT,
                    hypothesis TEXT,
                    mini_experiment TEXT,
                    experiment_code TEXT,
                    experiment_output TEXT,
                    experiment_passed INTEGER DEFAULT 0,
                    open_question TEXT,
                    critic_takeaway TEXT,
                    confidence TEXT,
                    verified INTEGER DEFAULT 0,
                    published INTEGER DEFAULT 1,
                    scout_angle TEXT,
                    source_title TEXT,
                    source_url TEXT,
                    wiki_title TEXT,
                    wiki_extract TEXT,
                    wiki_url TEXT
                )
                """
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(articles)").fetchall()}
            if "published" not in cols:
                conn.execute("ALTER TABLE articles ADD COLUMN published INTEGER DEFAULT 1")
            if "is_unique" not in cols:
                conn.execute("ALTER TABLE articles ADD COLUMN is_unique INTEGER DEFAULT 0")
            if "novelty_score" not in cols:
                conn.execute("ALTER TABLE articles ADD COLUMN novelty_score INTEGER DEFAULT 0")
            if "data_first" not in cols:
                conn.execute("ALTER TABLE articles ADD COLUMN data_first INTEGER DEFAULT 0")
            if "contributor_email" not in cols:
                conn.execute("ALTER TABLE articles ADD COLUMN contributor_email TEXT DEFAULT ''")
            if "sciencebot_version" not in cols:
                conn.execute("ALTER TABLE articles ADD COLUMN sciencebot_version TEXT DEFAULT ''")
            if "think_trace" not in cols:
                conn.execute("ALTER TABLE articles ADD COLUMN think_trace TEXT DEFAULT ''")
            if "lawrence_name" not in cols:
                conn.execute("ALTER TABLE articles ADD COLUMN lawrence_name TEXT DEFAULT ''")
            if "contributor_bot" not in cols:
                conn.execute("ALTER TABLE articles ADD COLUMN contributor_bot TEXT DEFAULT ''")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_articles_created_at ON articles(created_at DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_articles_pub_created ON articles(published, created_at DESC)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_articles_ver_nocase ON articles("
                "sciencebot_version COLLATE NOCASE, domain, verified, experiment_passed, novelty_score, created_at)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_articles_ver_pub ON articles("
                "verified, experiment_passed, published, sciencebot_version COLLATE NOCASE)"
            )
            conn.commit()

    def _count_rejected_db(self) -> int:
        with _open_db(DB_FILE, timeout=30.0) as conn:
            row = conn.execute(
                f"SELECT COUNT(*) FROM articles WHERE published = 0 AND {_version_filter_sql(include_mk3=False)}"
            ).fetchone()
            return int(row[0]) if row else 0

    def _count_verified_db(self) -> int:
        with _open_db(DB_FILE, timeout=30.0) as conn:
            row = conn.execute(
                f"SELECT COUNT(*) FROM articles WHERE verified = 1 AND {_version_filter_sql(include_mk3=False)}"
            ).fetchone()
            return int(row[0]) if row else 0

    def _count_training_examples_db(self) -> int:
        with _open_db(DB_FILE, timeout=30.0) as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM articles WHERE verified = 1 AND experiment_passed = 1 "
                f"AND length(trim(coalesce(experiment_code, ''))) > 0 AND {_version_filter_sql(include_mk3=False)}"
            ).fetchone()
            return int(row[0]) if row else 0

    def _runs_per_hour_db(self) -> float:
        """Calculate recent ScienceBot throughput (runs/hour) from article timestamps."""
        try:
            with _open_db(DB_FILE, timeout=30.0) as conn:
                rows = conn.execute(
                    f"SELECT created_at FROM articles WHERE {_version_filter_sql(include_mk3=False)} ORDER BY created_at DESC LIMIT 200"
                ).fetchall()
            now = datetime.now(timezone.utc)
            stamps = []
            for (ts,) in rows:
                if not ts:
                    continue
                try:
                    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    if (now - dt).total_seconds() <= 86400:
                        stamps.append(dt)
                except ValueError:
                    continue
            if not stamps:
                return 0.0
            recent_6h = [d for d in stamps if (now - d).total_seconds() <= 21600]
            sample = recent_6h if len(recent_6h) >= 2 else stamps
            span_h = max(0.08, (now - min(sample)).total_seconds() / 3600.0)
            return round(len(sample) / span_h, 1)
        except Exception:
            return 0.0

    def _upsert_article_db(self, entry: Dict[str, Any]) -> None:
        from lawrence_identity import format_bot_credit, get_lawrence_identity
        ident = get_lawrence_identity()
        ver_str = str(entry.get("sciencebot_version") or "").strip()
        lw_name = str(entry.get("lawrence_name") or "").strip() or ident["name"]
        cb_credit = str(entry.get("contributor_bot") or "").strip() or format_bot_credit(
            "ScienceBot", model_version=ver_str, lawrence_name=lw_name
        )
        entry["lawrence_name"] = lw_name
        entry["contributor_bot"] = cb_credit
        with _open_db(DB_FILE, timeout=30.0) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO articles (
                    id, created_at, title, domain, insight, hypothesis, mini_experiment,
                    experiment_code, experiment_output, experiment_passed,
                    open_question, critic_takeaway, confidence, verified, published,
                    is_unique, novelty_score, data_first,
                    scout_angle, source_title, source_url, wiki_title, wiki_extract, wiki_url,
                    contributor_email, sciencebot_version, think_trace, lawrence_name, contributor_bot
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.get("id", ""),
                    entry.get("created_at", ""),
                    entry.get("title", ""),
                    entry.get("domain", ""),
                    entry.get("insight", ""),
                    entry.get("hypothesis", ""),
                    entry.get("mini_experiment", ""),
                    entry.get("experiment_code", ""),
                    entry.get("experiment_output", ""),
                    1 if entry.get("experiment_passed") else 0,
                    entry.get("open_question", ""),
                    entry.get("critic_takeaway", ""),
                    entry.get("confidence", "Exploratory"),
                    1 if entry.get("verified") else 0,
                    1 if entry.get("published", True) else 0,
                    1 if entry.get("is_unique") else 0,
                    int(entry.get("novelty_score", 0) or 0),
                    1 if entry.get("data_first") else 0,
                    entry.get("scout_angle", ""),
                    entry.get("source_title", ""),
                    entry.get("source_url", ""),
                    entry.get("wiki_title", ""),
                    entry.get("wiki_extract", ""),
                    entry.get("wiki_url", ""),
                    str(entry.get("contributor_email") or "").strip(),
                    ver_str,
                    str(entry.get("think_trace") or "").strip()[:5000],
                    lw_name,
                    cb_credit,
                ),
            )
            conn.commit()

    @staticmethod
    def _novelty_tokens(item: Dict[str, Any]) -> set:
        stop = {
            "the", "and", "for", "with", "that", "this", "from", "into", "using",
            "test", "testing", "check", "checks", "verify", "verification",
            "empirical", "consistency", "consistent", "sub", "extremal", "black",
            "hole", "holes", "units", "physics", "general", "relativity", "bounds",
            "bound", "relation", "identity", "every", "all", "are", "was", "were",
        }
        text = " ".join([
            str(item.get("title") or ""),
            str(item.get("hypothesis") or ""),
            str(item.get("insight") or "")[:240],
        ]).lower()
        return {w for w in re.findall(r"[a-z]{3,}", text) if w not in stop}

    @staticmethod
    def _concept_family(item: Dict[str, Any]) -> str:
        t = f"{item.get('title', '')} {item.get('hypothesis', '')}".lower()
        if any(k in t for k in ("smarr", "irreducible", "horizon sum", "horizon difference", "horizon ratio", "horizon product", "horizon‑sum", "horizon‑area", "horizon-area", "horizon‑radius", "horizon-radius", "kerr horizon", "outer‑horizon", "outer-horizon", "angular velocity", "linear velocity", "surface gravity", "surface‑gravity", "quadrupole‑moment", "quadrupole-moment")):
            return "textbook_kerr_horizon"
        if "schwarzschild" in t and any(k in t for k in ("hawking temperature", "bekenstein", "entropy", "area theorem", "schwarzschild radius", "photon sphere", "photon‑sphere", "critical impact")):
            return "textbook_schwarzschild"
        if t.startswith("rosetta bridge"):
            return "frontier_rosetta_bridge"
        if "pantheon+sh0es blind supernova residual scan" in t or "pantheon+ sne slice" in t:
            return "frontier_pantheon_scan"
        if t.startswith("spacetime stress-test") or t.startswith("spacetime null refinement"):
            return "frontier_spacetime_stress"
        if "nasa exoplanets blind cross-variable" in t or "nasa exoplanets slice" in t:
            return "frontier_exoplanet_scan"
        if "gaia dr3" in t:
            return "frontier_gaia_scan"
        if "chime/frb" in t:
            return "frontier_chime_frb"
        if "periodic elements" in t:
            return "frontier_chem_elements"
        if "noaa solar" in t:
            return "frontier_noaa_solar"
        return ""

    def _score_uniqueness(self, entry: Dict[str, Any], prior_items: List[Dict[str, Any]]) -> tuple[int, bool, str]:
        """Score real-world scientific uniqueness (no hype for pure toy models or routine repeats)."""
        tokens = self._novelty_tokens(entry)
        if not tokens:
            return 0, False, ""
        max_sim = 0.0
        closest_title = ""
        fam = self._concept_family(entry)
        fam_count = 0
        for other in prior_items:
            if other.get("id") == entry.get("id"):
                continue
            if fam and self._concept_family(other) == fam:
                fam_count += 1
            otoks = self._novelty_tokens(other)
            if not otoks:
                continue
            union = len(tokens | otoks)
            sim = (len(tokens & otoks) / union) if union else 0.0
            if sim > max_sim:
                max_sim = sim
                closest_title = str(other.get("title") or "")

        fam_cap = 0 if (fam and fam.startswith("textbook_")) else 2
        fam_seen = bool(fam) and (fam_count > fam_cap if fam_cap > 0 else fam_count > 0)
        local_novelty = max(0, min(100, round((1.0 - max_sim) * 100)))
        if fam_seen or (fam and fam.startswith("textbook_")):
            local_novelty = min(local_novelty, 55)

        code_blob = str(entry.get("experiment_code") or "").lower()
        out_blob = str(entry.get("experiment_output") or "").lower()
        text_blob = f"{entry.get('title', '')} {entry.get('insight', '')} {entry.get('hypothesis', '')}".lower()
        full_blob = f"{code_blob} {out_blob} {text_blob}"

        uses_raw_strain = any(k in code_blob for k in ("h5py", "gwosc_strain_manifest", "gwosc_strain", ".hdf5"))
        uses_real_catalog = any(
            k in full_blob
            for k in (
                "gwtc_catalog", "gwtc", "eht_targets", "ligo/virgo/kagra", "279", "282",
                "open_catalogs_manifest", "exoplanets", "pantheon_sne", "gaia_stars",
                "chime_frb", "chem_elements", "noaa_solar",
            )
        )
        uses_real_data = uses_raw_strain or uses_real_catalog

        evidence_blob = f"{out_blob} {str(entry.get('insight') or '').lower()}"
        has_runtime_or_null_phrase = any(
            p in evidence_blob
            for p in (
                "experiment failed",
                "failed due to",
                "missing catalog",
                "does not beat",
                "did not beat",
                "no dispersion is observed",
                "fail to reject",
                "fails to reject",
                "failed to reject",
                "failed to beat",
                "contradicts the hypothesis",
                "honest_null",
            )
        )
        has_falsification_or_anomaly = (not has_runtime_or_null_phrase) and any(
            k in evidence_blob
            for k in (
                "verdict=confirmed",
                "falsified h0",
                "discrepanc",
                "anomal",
                "ruling out",
                "ruled out",
                "significant asymmetry",
                "statistically significant",
            )
        )

        # Cap scores honestly: pure synthetic runs, routine "PASS" checks, or null/failed runs are not frontier breakthroughs.
        novelty_score = local_novelty
        if "experiment failed" in evidence_blob or "missing catalog" in evidence_blob:
            novelty_score = min(novelty_score, 20)
        elif not uses_real_data:
            novelty_score = min(novelty_score, 50)
        elif has_runtime_or_null_phrase or (not uses_raw_strain and not has_falsification_or_anomaly):
            novelty_score = min(novelty_score, 70)

        is_unique = (
            bool(entry.get("verified"))
            and bool(entry.get("experiment_passed", True))
            and not has_runtime_or_null_phrase
            and uses_real_data
            and (uses_raw_strain or has_falsification_or_anomaly)
            and not fam_seen
            and not (fam and fam.startswith("textbook_"))
            and novelty_score >= 75
        )
        return novelty_score, is_unique, closest_title

    def _build_rag_examples(self, query_text: str, limit: int = 2) -> str:
        """Retrieve relevant historical discoveries + working Python baselines from the full science.db archive (only if relevant)."""
        _, formatted = retrieve_relevant_historical_data(
            query_text=query_text,
            limit=limit,
            min_overlap=2,
            include_code=True,
        )
        return formatted

    def _load_articles_from_db(self, limit: int = MAX_FEED_ITEMS) -> List[Dict[str, Any]]:
        with _open_db(DB_FILE, timeout=30.0) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                f"SELECT * FROM articles WHERE published = 1 AND {_version_filter_sql(include_mk3=True)} ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        from lawrence_identity import format_bot_credit
        items = []
        for r in rows:
            d = dict(r)
            d["experiment_passed"] = bool(d.get("experiment_passed"))
            d["verified"] = bool(d.get("verified"))
            d["published"] = bool(d.get("published", 1))
            d["is_unique"] = bool(d.get("is_unique", 0))
            d["data_first"] = bool(d.get("data_first", 0))
            d["novelty_score"] = int(d.get("novelty_score", 0) or 0)
            lw_n = str(d.get("lawrence_name") or "").strip() or "Lawrence"
            d["lawrence_name"] = lw_n
            if not str(d.get("contributor_bot") or "").strip():
                d["contributor_bot"] = format_bot_credit("ScienceBot", model_version=str(d.get("sciencebot_version") or ""), lawrence_name=lw_n)
            items.append(d)
        # Score novelty_score/is_unique chronologically with tightened concept-family rules
        seen_chron: List[Dict[str, Any]] = []
        for it in reversed(items):
            score, uniq, _ = self._score_uniqueness(it, seen_chron)
            it["novelty_score"] = score
            it["is_unique"] = uniq
            seen_chron.append(it)
        return items

    def load_recent_runs(self, limit: int = 25) -> List[Dict[str, Any]]:
        with _open_db(DB_FILE, timeout=30.0) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                f"SELECT * FROM articles WHERE {_version_filter_sql(include_mk3=True)} ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        from lawrence_identity import format_bot_credit
        items = []
        for r in rows:
            d = dict(r)
            d["experiment_passed"] = bool(d.get("experiment_passed"))
            d["verified"] = bool(d.get("verified"))
            d["published"] = bool(d.get("published", 1))
            d["is_unique"] = bool(d.get("is_unique", 0))
            d["data_first"] = bool(d.get("data_first", 0))
            d["novelty_score"] = int(d.get("novelty_score", 0) or 0)
            lw_n = str(d.get("lawrence_name") or "").strip() or "Lawrence"
            d["lawrence_name"] = lw_n
            if not str(d.get("contributor_bot") or "").strip():
                d["contributor_bot"] = format_bot_credit("ScienceBot", model_version=str(d.get("sciencebot_version") or ""), lawrence_name=lw_n)
            items.append(d)
        # Score novelty_score/is_unique chronologically with tightened concept-family rules
        seen_chron: List[Dict[str, Any]] = []
        for it in reversed(items):
            score, uniq, _ = self._score_uniqueness(it, seen_chron)
            it["novelty_score"] = score
            it["is_unique"] = uniq
            seen_chron.append(it)
        return items

    def _load_state(self) -> None:
        if FEED_FILE.exists():
            try:
                data = json.loads(FEED_FILE.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict):
                    cfg = data.get("config", {})
                    self.interval_minutes = int(cfg.get("interval_minutes", self.interval_minutes))
                    self.topic_focus = str(cfg.get("topic_focus", self.topic_focus))
                    self.enabled = bool(cfg.get("enabled", self.enabled))
                    self.mode = str(cfg.get("mode", self.mode))
                    if cfg.get("research_phase") in ("foundation", "frontier"):
                        self.research_phase = str(cfg["research_phase"])
                    self.arxiv_grounding = bool(cfg.get("arxiv_grounding", self.arxiv_grounding))
                    self.total_runs = int(cfg.get("total_runs", 0))
                    if cfg.get("workers_per_run") is not None:
                        self.workers_per_run = max(1, min(5, int(cfg["workers_per_run"])))
                    if cfg.get("schedule_enabled") is not None:
                        self.schedule_enabled = bool(cfg.get("schedule_enabled"))
                    if cfg.get("schedule_start"):
                        self.schedule_start = str(cfg["schedule_start"])
                    if cfg.get("schedule_end"):
                        self.schedule_end = str(cfg["schedule_end"])
                    if cfg.get("provider"):
                        set_active_provider(str(cfg["provider"]))
                    if cfg.get("contributor_email") is not None and not self.contributor_email:
                        self.contributor_email = str(cfg.get("contributor_email") or "").strip()
                    if cfg.get("sciencebot_version") is not None and not self.sciencebot_version:
                        self.sciencebot_version = str(cfg.get("sciencebot_version") or "").strip()
                    if cfg.get("hub_url") is not None and not self.hub_url:
                        self.hub_url = str(cfg.get("hub_url") or "").strip().rstrip("/")
                    if self._count_verified_db() == 0:
                        for old_item in data.get("feed", []):
                            if isinstance(old_item, dict) and old_item.get("id"):
                                self._upsert_article_db(old_item)
            except (OSError, ValueError, TypeError):
                pass
        self.feed = self._load_articles_from_db()
        if os.getenv("SCIENCE_ALWAYS_RUN", "1") == "1":
            self.enabled = True
        if self.total_runs < len(self.feed):
            self.total_runs = len(self.feed)

    def _save_state(self) -> None:
        try:
            FEED_FILE.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "config": {
                    "interval_minutes": self.interval_minutes,
                    "topic_focus": self.topic_focus,
                    "enabled": self.enabled,
                    "mode": self.mode,
            "research_phase": self.research_phase,
                    "research_phase": self.research_phase,
                    "arxiv_grounding": self.arxiv_grounding,
                    "total_runs": self.total_runs,
                    "workers_per_run": self.workers_per_run,
                    "schedule_enabled": self.schedule_enabled,
                    "schedule_start": self.schedule_start,
                    "schedule_end": self.schedule_end,
                    "contributor_email": self.contributor_email,
                    "sciencebot_version": self.sciencebot_version,
                    "hub_url": self.hub_url,
                    "provider": get_active_provider_info()["provider"],
                },
                "feed": self.feed[:MAX_FEED_ITEMS],
            }
            FEED_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    def get_status(self) -> Dict[str, Any]:
        info = get_active_provider_info()
        seconds_until_next = (
            max(0, int(self.next_run_epoch - time.time()))
            if self.next_run_epoch and self.enabled
            else None
        )
        self.feed = self._load_articles_from_db()
        verified_count = self._count_verified_db()
        rejected_count = self._count_rejected_db()
        mk3_total_runs = verified_count + rejected_count
        training_examples = self._count_training_examples_db()
        training_goal = max(1, int(os.getenv("TRAINING_GOAL", "1000")))
        training_pct = min(100.0, round(100.0 * training_examples / training_goal, 1))
        unique_items = [
            item for item in self.feed
            if item.get("is_unique") and str(item.get("sciencebot_version") or "").startswith(("sciencebot-mk4", "sciencebot-mk5", "sciencebot-mk6"))
        ]
        latest_unique = (
            {
                "id": unique_items[0].get("id"),
                "title": unique_items[0].get("title"),
                "domain": unique_items[0].get("domain"),
                "novelty_score": unique_items[0].get("novelty_score", 0),
                "created_at": unique_items[0].get("created_at"),
            }
            if unique_items
            else None
        )
        eff_running = self.running
        eff_stage = self.current_stage
        eff_run = self.current_run_details
        eff_prov = info["provider"]
        eff_model = info["model"]
        if not eff_running:
            ext_file = BASE_DIR / "memory" / "live_worker_telemetry.json"
            if ext_file.exists():
                try:
                    if (time.time() - ext_file.stat().st_mtime) < 120.0:
                        ext = json.loads(ext_file.read_text(encoding="utf-8", errors="ignore"))
                        eff_running = True
                        eff_stage = str(ext.get("current_stage") or "Running on GPU Worker...")
                        eff_run = ext.get("current_run") or eff_run
                        eff_prov = str(ext.get("worker") or "Local Radeon iGPU")
                        eff_model = str(ext.get("model") or self.sciencebot_version or "sciencebot-mk5-8b")
                except Exception:
                    pass
        concurrent_cycles = max(1, min(4, int(os.getenv("SCIENCE_CONCURRENT_CYCLES", "1"))))
        shard_num_predict = int(os.getenv("OLLAMA_SHARD_NUM_PREDICT", "2400"))
        return {
            "enabled": self.enabled,
            "running": eff_running,
            "current_stage": eff_stage,
            "interval_minutes": self.interval_minutes,
            "topic_focus": self.topic_focus,
            "mode": self.mode,
            "research_phase": self.research_phase,
            "workers_per_run": self.workers_per_run,
            "calls_per_cycle": 2 if self.mode == "eco" else (2 + 2 * self.workers_per_run),
            "arxiv_grounding": self.arxiv_grounding,
            "total_runs": mk3_total_runs,
            "runs_per_hour": self._runs_per_hour_db(),
            "verified_count": verified_count,
            "training_examples": training_examples,
            "training_goal": training_goal,
            "training_pct": training_pct,
            "unique_count": len(unique_items),
            "latest_unique": latest_unique,
            "strict_publish": self.strict_publish,
            "schedule_enabled": self.schedule_enabled,
            "schedule_start": self.schedule_start,
            "schedule_end": self.schedule_end,
            "within_schedule": self._within_schedule(),
            "rejected_count": rejected_count,
            "seconds_until_next": seconds_until_next,
            "last_error": self.last_error,
            "provider": eff_prov,
            "model": eff_model,
            "cooling_down": info.get("cooling_down", []),
            "available_providers": info.get("available_providers", []),
            "api_key_configured": _has_any_api_key(),
            "phone_alerts_enabled": os.getenv("PHONE_ALERTS_ENABLED", "1") == "1" and bool((os.getenv("NTFY_TOPIC") or "").strip()),
            "phone_alerts_frontier_only": os.getenv("PHONE_ALERT_FRONTIER_ONLY", "1") == "1",
            "contributor_email": self.contributor_email,
            "sciencebot_version": self.sciencebot_version,
            "hub_url": self.hub_url,
            "concurrent_cycles": concurrent_cycles,
            "shard_num_predict": shard_num_predict,
            "current_run": eff_run,
        }

    def backfill_wiki_for_feed(self) -> int:
        """Populate Wikipedia summaries for past articles that don't have wiki_url yet."""
        updated = 0
        for item in self.feed:
            if item.get("wiki_url"):
                continue
            q = item.get("domain") or item.get("title") or ""
            if not q:
                continue
            wiki = _fetch_wikipedia_summary(q)
            if not wiki and item.get("title"):
                wiki = _fetch_wikipedia_summary(item["title"])
            if wiki:
                item["wiki_title"] = wiki["title"]
                item["wiki_extract"] = wiki["extract"]
                item["wiki_url"] = wiki["url"]
                self._upsert_article_db(item)
                updated += 1
        if updated:
            self._save_state()
        return updated

    def build_dictionary_index(self) -> Dict[str, Any]:
        """Build an A-Z keyword & Wikipedia dictionary index across article titles and descriptions."""
        term_map: Dict[str, List[Dict[str, str]]] = {}
        wiki_map: Dict[str, Dict[str, Any]] = {}

        for item in self.feed:
            ref = {
                "id": item.get("id", ""),
                "title": item.get("title", "Untitled"),
                "domain": item.get("domain", ""),
            }
            if item.get("wiki_title"):
                wt = item["wiki_title"]
                w_entry = wiki_map.setdefault(
                    wt, {"title": wt, "url": item.get("wiki_url", ""), "articles": []}
                )
                if ref not in w_entry["articles"]:
                    w_entry["articles"].append(ref)

            blob = " ".join(str(item.get(k, "")) for k in ("title", "insight"))
            tokens = set(re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", blob))
            for tok in tokens:
                low = tok.lower()
                if low in _INDEX_STOPWORDS or len(low) < 4:
                    continue
                bucket = term_map.setdefault(low, [])
                if all(a["id"] != ref["id"] for a in bucket):
                    bucket.append(ref)

        terms = [
            {"term": term, "count": len(refs), "articles": refs}
            for term, refs in term_map.items()
        ]
        terms.sort(key=lambda x: (-x["count"], x["term"]))

        by_letter: Dict[str, List[Dict[str, Any]]] = {}
        for t in terms[:120]:
            ch = t["term"][0].upper()
            by_letter.setdefault(ch, []).append(t)

        return {
            "total_articles": len(self.feed),
            "total_terms": len(terms),
            "top_terms": terms[:40],
            "by_letter": dict(sorted(by_letter.items())),
            "wiki_pages": sorted(wiki_map.values(), key=lambda w: -len(w["articles"])),
        }

    def search_articles(self, query: str = "", domain: str = "") -> List[Dict[str, Any]]:
        q = (query or "").strip().lower()
        d = (domain or "").strip().lower()
        results = []
        for item in self.feed:
            if d and d not in (item.get("domain") or "").lower():
                continue
            if q:
                haystack = " ".join(
                    str(item.get(k, ""))
                    for k in ("id", "title", "domain", "insight", "hypothesis", "mini_experiment", "wiki_title", "source_title")
                ).lower()
                if q not in haystack:
                    continue
            results.append(item)
        return results

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=50)
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        if q in self._subscribers:
            self._subscribers.remove(q)

    def _emit(self, event_type: str, data: Dict[str, Any]) -> None:
        message = {"type": event_type, "data": data}
        for q in list(self._subscribers):
            try:
                q.put_nowait(message)
            except asyncio.QueueFull:
                pass

    def _write_worker_telemetry(self) -> None:
        if not self.running:
            return
        try:
            ext_file = BASE_DIR / "memory" / "live_worker_telemetry.json"
            payload = {
                "worker": self.sciencebot_version or "sciencebot-mk5-8b",
                "model": os.getenv("HEAVY_MODEL") or "sciencebot-mk5-8b",
                "current_stage": f"[{self.sciencebot_version or 'mk5'}] {self.current_stage}",
                "current_run": self.current_run_details,
                "updated_at": time.time(),
            }
            ext_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def _set_stage(self, stage: str) -> None:
        self.current_stage = stage
        self._write_worker_telemetry()
        self._emit("status", self.get_status())

    def _log_run_step(self, message: str, **updates: Any) -> None:
        if not isinstance(self.current_run_details, dict):
            self.current_run_details = {}
        events = list(self.current_run_details.get("events", []))
        ts = datetime.now().strftime("%H:%M:%S")
        events.append(f"{ts} · {message}")
        self.current_run_details.update(updates)
        self.current_run_details["events"] = events[-25:]
        self._write_worker_telemetry()
        self._emit("status", self.get_status())

    @staticmethod
    def _parse_hhmm(val: str) -> Optional[int]:
        try:
            parts = str(val).strip().split(":")
            if len(parts) != 2:
                return None
            h, m = int(parts[0]), int(parts[1])
            if 0 <= h <= 23 and 0 <= m <= 59:
                return h * 60 + m
        except (ValueError, TypeError):
            pass
        return None

    def _within_schedule(self) -> bool:
        if not self.schedule_enabled:
            return True
        start_m = self._parse_hhmm(self.schedule_start)
        end_m = self._parse_hhmm(self.schedule_end)
        if start_m is None or end_m is None or start_m == end_m:
            return True
        now = datetime.now()
        cur_m = now.hour * 60 + now.minute
        if start_m < end_m:
            return start_m <= cur_m < end_m
        return cur_m >= start_m or cur_m < end_m

    def update_config(
        self,
        enabled: Optional[bool] = None,
        interval_minutes: Optional[int] = None,
        topic_focus: Optional[str] = None,
        mode: Optional[str] = None,
        arxiv_grounding: Optional[bool] = None,
        provider: Optional[str] = None,
        workers_per_run: Optional[int] = None,
        research_phase: Optional[str] = None,
        schedule_enabled: Optional[bool] = None,
        schedule_start: Optional[str] = None,
        schedule_end: Optional[str] = None,
        contributor_email: Optional[str] = None,
        sciencebot_version: Optional[str] = None,
        hub_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        if enabled is not None:
            self.enabled = bool(enabled)
            if not self.enabled and self._prefetch_task and not self._prefetch_task.done():
                self._prefetch_task.cancel()
                self._prefetch_task = None
        if interval_minutes is not None:
            self.interval_minutes = max(0, min(1440, int(interval_minutes)))
            if self.enabled and not self.running:
                self.next_run_epoch = time.time() + self.interval_minutes * 60
        if topic_focus is not None:
            self.topic_focus = topic_focus.strip()
            if self._prefetch_task and not self._prefetch_task.done():
                self._prefetch_task.cancel()
                self._prefetch_task = None
        if mode in ("eco", "full"):
            self.mode = mode
        if arxiv_grounding is not None:
            self.arxiv_grounding = bool(arxiv_grounding)
        if provider:
            set_active_provider(provider)
            self.last_error = None
            if self._prefetch_task and not self._prefetch_task.done():
                self._prefetch_task.cancel()
                self._prefetch_task = None
            if not self.running:
                self.current_stage = f"Switched to {provider.upper()} — ready"
        if workers_per_run is not None:
            self.workers_per_run = max(1, min(5, int(workers_per_run)))
        if research_phase in ("foundation", "frontier"):
            self.research_phase = research_phase
            if self._prefetch_task and not self._prefetch_task.done():
                self._prefetch_task.cancel()
                self._prefetch_task = None
        if schedule_enabled is not None:
            self.schedule_enabled = bool(schedule_enabled)
        if schedule_start and self._parse_hhmm(schedule_start) is not None:
            self.schedule_start = schedule_start.strip()
        if schedule_end and self._parse_hhmm(schedule_end) is not None:
            self.schedule_end = schedule_end.strip()
        if contributor_email is not None:
            self.contributor_email = contributor_email.strip()[:160]
        if sciencebot_version is not None:
            self.sciencebot_version = sciencebot_version.strip()[:80]
        if hub_url is not None:
            self.hub_url = hub_url.strip().rstrip("/")
        self._save_state()
        self._emit("status", self.get_status())
        self._wake_event.set()
        return self.get_status()

    async def trigger_now(self) -> bool:
        if self.running:
            return False
        conc = max(1, min(6, int(os.getenv("SCIENCE_CONCURRENT_CYCLES", "1") or "1")))
        if conc > 1 and not (get_active_provider_info()["provider"] == "groq" and os.getenv("SCIENCE_TURBO", "1") == "1"):
            asyncio.create_task(self.run_parallel_cycles(conc))
        else:
            asyncio.create_task(self.run_cycle())
        return True

    async def _call_drone(
        self,
        drone_id: str,
        role: str,
        task_type: str,
        prompt: str,
        provider_override: Optional[str] = None,
        think_override: Optional[bool] = None,
    ) -> str:
        eff_prov = (provider_override or get_active_provider_info()["provider"]).lower()
        drone = DroneAgent(
            drone_id=drone_id,
            task=prompt[:120],
            task_type=task_type,
            role=role,
            api_base_url=None if eff_prov in ("ollama", "custom") else "EXTERNAL",
            provider_override=provider_override,
            think_override=think_override,
        )
        result = await drone.generate_ai_response(prompt, system_prompt=SCIENCE_ROLE_PROMPTS.get(role))
        if isinstance(result, str) and result.startswith("Error:"):
            raise RuntimeError(result)
        return result

    def _build_prior_digest(self, domain: str) -> tuple[str, int]:
        prior_digest = ""
        is_frontier = self.research_phase == "frontier"
        feed_pool = [it for it in self.feed if not (is_frontier and self._concept_family(it))]
        if feed_pool:
            past_lines = [
                f"- {it.get('title')} ({it.get('domain')}): {it.get('hypothesis', '')[:120]}"
                for it in feed_pool[:5]
            ]
            prior_digest += "\nScienceBot Past Findings (build on or connect if relevant, do not repeat):\n" + "\n".join(past_lines) + "\n"

        recent_all = self.load_recent_runs(25)
        if is_frontier:
            recent_all = [r for r in recent_all if not self._concept_family(r)]
        passing_runs = [r for r in recent_all if r.get("experiment_passed") and r.get("experiment_output")]
        same_dom_pass = [r for r in passing_runs if (r.get("domain") or "").lower() == domain.lower()]
        other_dom_pass = [r for r in passing_runs if r not in same_dom_pass]
        useful_exp_runs = (same_dom_pass + other_dom_pass)[:4]
        if useful_exp_runs:
            exp_lines = []
            for r in useful_exp_runs:
                out_snip = (r.get("experiment_output") or "").replace("\n", " | ")[:240]
                method_snip = (r.get("mini_experiment") or "").replace("\n", " ")[:120]
                exp_lines.append(
                    f"- {r.get('title')} ({r.get('domain')}): Method: {method_snip} | Measured Output: {out_snip}"
                )
            prior_digest += (
                "\nUseful Passing Experiments (verified numerical baselines & working checks you can build on):\n"
                + "\n".join(exp_lines)
                + "\n"
            )

        rejected_runs = [r for r in recent_all if not r.get("published")]
        same_dom = [r for r in rejected_runs if (r.get("domain") or "").lower() == domain.lower()]
        other_dom = [r for r in rejected_runs if r not in same_dom]
        evidence_runs = (same_dom + other_dom)[:5]
        if evidence_runs:
            rej_lines = []
            for r in evidence_runs:
                exp_state = "Python PASS" if r.get("experiment_passed") else "Python FAIL"
                reason = (r.get("critic_takeaway") or r.get("experiment_output") or "").replace("\n", " ")[:180]
                rej_lines.append(
                    f"- [{exp_state} | {r.get('confidence', 'Exploratory')}] {r.get('title')} ({r.get('domain')}): "
                    f"Hypothesis: {(r.get('hypothesis') or '')[:120]} | Evidence/Audit: {reason}"
                )
            prior_digest += (
                "\nFalsified / Rejected Prior Runs (use as negative evidence; DO NOT repeat disproved claims—refine or test a corrected mechanism):\n"
                + "\n".join(rej_lines)
                + "\n"
            )
        return prior_digest, len(evidence_runs)

    def _recent_source_urls(self, limit: int = 200) -> set:
        urls = {item.get("source_url") for item in self.feed[:20] if item.get("source_url")}
        try:
            with _open_db(DB_FILE, timeout=30.0) as conn:
                rows = conn.execute(
                    "SELECT source_url FROM articles WHERE source_url IS NOT NULL AND source_url != '' ORDER BY rowid DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
                for (u,) in rows:
                    if u:
                        urls.add(u)
        except Exception:
            pass
        return urls

    def _is_data_first_run(self, run_idx: int) -> bool:
        if self.research_phase != "frontier":
            return False
        if not (GWOSC_STRAIN_MANIFEST.exists() or OPEN_CATALOGS_MANIFEST.exists()):
            return False
        # Default to ~83.3% (5/6) real observational catalog cycles so GPU focuses on real-data frontier scans
        if os.getenv("SCIENCE_FRONTIER_DATA_FIRST_HIGH", "1") == "1":
            return (run_idx % 6) != 5
        if os.getenv("SCIENCE_FRONTIER_DATA_FIRST_TWOTHIRDS", "1") == "1":
            return (run_idx % 3) != 2
        return (run_idx % 3) == 0

    def _data_first_instruction(self) -> str:
        cat_desc = "`exoplanets`, `pantheon_sne`, `gaia_stars`, `chime_frb`, `chem_elements`, `noaa_solar`"
        try:
            if OPEN_CATALOGS_MANIFEST.exists():
                cats = json.loads(OPEN_CATALOGS_MANIFEST.read_text(encoding="utf-8")).get("catalogs", {})
                active = [f"`{k}` ({v.get('count', '?')})" for k, v in cats.items() if k != "earthquakes" or os.getenv("SCIENCE_ENABLE_EARTHQUAKES", "0") == "1"]
                if active:
                    cat_desc = ", ".join(active)
        except Exception:
            pass
        return (
            "DATA-FIRST REAL OBSERVATIONAL MODE (NO ARXIV PAPER): Do NOT summarize or check a paper. "
            "Pick ONE real dataset from JSON manifest `os.environ['GWOSC_STRAIN_MANIFEST']` (`json.load(open(...))['events'][ev]['detectors']['H1'/'L1']['file']`, dataset `['strain']['Strain']`, 7 LIGO/Virgo `.hdf5` events: "
            "GW170817, GW190521, GW190412, GW200129, GW200224, GW200311, GW190814) OR JSON manifest `os.environ['OPEN_CATALOGS_MANIFEST']` (`json.load(open(...))['catalogs'][name]['file']`: "
            f"{cat_desc}). "
            "Run a quantitative anomaly/residual/scaling test NOT in recent topics and include a blind Discovery/Holdout split + statistical null control "
            "(>=20 time-slides for `.hdf5` strain, or >=200 bootstrap/permutation/AIC-BIC residual trials for catalog data)."
        )

    def _scout_phase_instruction(self, data_first: bool = False) -> str:
        if data_first:
            return self._data_first_instruction()
        if self.research_phase == "frontier":
            return (
                "FRONTIER MODE (PAPER-GROUNDED, NO PURE SPECULATION): Strictly FORBIDDEN to re-verify textbook Kerr/Schwarzschild "
                "horizon identities (r₊±r₋, Smarr, M_irr, A=4π(r₊²+a²), b_crit=3√3M, or basic Hawking temperature scaling). "
                "Anchor your hypothesis DIRECTLY in the Live arXiv Paper Reference above—do NOT invent disconnected speculative formulas. "
                "Extract ONE specific quantitative claim, scaling law, or numerical comparison from that arXiv paper and design a "
                "self-contained Python check that tests, bounds, or compares it against a known GR/thermodynamic control."
            )
        return (
            "FOUNDATION MODE: Build a verified baseline—test a fundamental, dimensionally consistent Black Hole Physics "
            "relation or numerical solver (not yet in recent topics) that future frontier tests can use as a control."
        )

    async def _prepare_scout_hypothesis(
        self,
        run_idx: int,
        recent_titles: List[str],
        recent_urls: set,
        hyp_prov: Optional[str],
    ) -> Dict[str, Any]:
        loop = asyncio.get_event_loop()
        lawrence_directive: Optional[Dict[str, Any]] = None
        if self.topic_focus:
            domain = self.topic_focus
            arxiv_query = f"all:{self.topic_focus.replace(' ', '+')}"
        else:
            if os.getenv("LAWRENCE_STEERING", "1") == "1":
                try:
                    from lawrence_brain import get_shared_lawrence_brain

                    lawrence_directive = await loop.run_in_executor(
                        None, lambda: get_shared_lawrence_brain().get_science_directive()
                    )
                except Exception:
                    lawrence_directive = None
            if lawrence_directive and lawrence_directive.get("domain"):
                domain = str(lawrence_directive["domain"])
                arxiv_query = str(lawrence_directive.get("arxiv_query") or f"all:{domain.replace(' ', '+')}")
            else:
                domain, arxiv_query = SCIENCE_DOMAINS[run_idx % len(SCIENCE_DOMAINS)]

        data_first = self._is_data_first_run(run_idx)
        paper = None
        if self.arxiv_grounding and not data_first:
            papers = await loop.run_in_executor(None, _fetch_arxiv_papers, arxiv_query, 20)
            if lawrence_directive:
                papers = [p for p in papers if _paper_matches_directive(p, lawrence_directive)]
            fresh = [p for p in papers if p.get("url") not in recent_urls]
            paper = fresh[0] if fresh else (papers[run_idx % len(papers)] if papers else None)

        wiki_query = self.topic_focus or (paper["title"] if paper else domain)
        wiki = None if data_first else await loop.run_in_executor(None, _fetch_wikipedia_summary, wiki_query)
        wiki_ctx = f"\nWikipedia Reference ({wiki['title']}):\n{wiki['extract']}\n" if wiki else ""
        prior_digest, rej_count = self._build_prior_digest(domain)
        obs_probe = _run_empirical_observation_probe(run_idx)
        probe_ctx = f"\nLive Empirical Observation Probe:\n{obs_probe}\n" if obs_probe else ""
        hist_q = f"{domain} {paper['title'] if paper else ''} {(paper['summary'][:280] if paper else '')} {obs_probe}"
        _, hist_scout_ctx = retrieve_relevant_historical_data(hist_q, limit=2, min_overlap=2, include_code=False)
        lawrence_ctx = (
            f"\nLawrence Brain Research Directive ({lawrence_directive['title']}):\n"
            f"Question: {lawrence_directive['question']}\n"
            f"Hypothesis Lead: {lawrence_directive.get('hypothesis', '')}\n"
            if lawrence_directive
            else ""
        )
        paper_ctx = (
            f"\nLive arXiv Paper Reference:\nTitle: {paper['title']}\nAbstract: {paper['summary']}\n"
            if paper
            else ""
        ) + lawrence_ctx + probe_ctx + hist_scout_ctx + wiki_ctx + prior_digest

        scout_prompt = (
            f"Domain: {domain}\n"
            f"Recent topics (DO NOT repeat or re-test these same identities): {json.dumps(recent_titles)}"
            f"{paper_ctx}\n"
            f"{self._scout_phase_instruction(data_first=data_first)}\n"
            "Available tools in the Python sandbox: `numpy`, `scipy`, `h5py`, `emcee`, a real 282-event LIGO/Virgo/KAGRA GWTC + EHT JSON catalog at `os.environ['GWTC_CATALOG_PATH']`, real open catalogs (`exoplanets`, `pantheon_sne`, `earthquakes`) at `os.environ['OPEN_CATALOGS_MANIFEST']`, and real 4096 Hz 32s LIGO `.hdf5` detector strain files indexed at `os.environ['GWOSC_STRAIN_MANIFEST']`.\n"
            "Apply the THREE LAWS OF HYPOTHESIS in your reply (3-5 concise sentences labeled `OBSERVE:`, `COMPARE:`, `CONCLUDE (HYPOTHESIS & EXPERIMENT):`):\n"
            "1. OBSERVE: Cite concrete measured quantities, units, and regimes from the Live Observation Probe, catalogs, or paper.\n"
            "2. COMPARE: Contrast that observation against a baseline law, competing model, independent sub-population, or null distribution.\n"
            "3. CONCLUDE (HYPOTHESIS & EXPERIMENT): State ONE genuinely NEW, falsifiable mathematical hypothesis (H1 vs H0) and the exact controlled comparative Python experiment (parameter sweep, regime split, or Monte Carlo null) that yields a concrete conclusion."
        )
        scout_angle = await self._call_drone(
            "Sci-Scout", "scout", "research", scout_prompt, provider_override=hyp_prov
        )
        if hyp_prov == "ollama" and (not scout_angle or scout_angle.startswith("Error:")):
            scout_angle = await self._call_drone(
                "Sci-Scout", "scout", "research", scout_prompt, provider_override="groq"
            )
        return {
            "domain": domain,
            "paper": paper,
            "wiki": wiki,
            "paper_ctx": paper_ctx,
            "scout_angle": scout_angle,
            "rej_count": rej_count,
        }

    def _report_outcome_to_lawrence(self, entry: Dict[str, Any], tension_id: str) -> None:
        if not tension_id:
            return
        try:
            from lawrence_brain import get_shared_lawrence_brain

            out_str = str(entry.get("experiment_output") or "")
            verdict = (
                "CONFIRMED"
                if entry.get("verified")
                else ("FALSIFIED" if ("HONEST_NULL" in out_str or not entry.get("experiment_passed")) else "INCONCLUSIVE")
            )
            eq_blob = f"{entry.get('math_derivation') or ''}\n{entry.get('hypothesis') or ''}\n{entry.get('insight') or ''}"
            m_bic = re.search(r"bic_delta\s*[=:]\s*([-+]?\d+(?:\.\d+)?)", out_str, re.IGNORECASE)
            bic_val = float(m_bic.group(1)) if m_bic else 0.0
            get_shared_lawrence_brain().record_organ_verdict(
                tension_id=tension_id,
                organ="sciencebot",
                verdict=verdict,
                extracted_equation=eq_blob if "=" in eq_blob else "",
                summary=str(entry.get("insight") or entry.get("critic_takeaway") or "")[:450],
                empirical_score=float(entry.get("novelty_score") or 0.0),
                bic_delta=bic_val,
                verified=bool(entry.get("verified")),
                domain=str(entry.get("domain") or ""),
                title=str(entry.get("title") or ""),
                source_ref=f"science.db:{entry.get('id', '')}",
            )
        except Exception:
            pass

    async def run_cycle(self, slot_id: int = 0, use_run_lock: bool = True) -> Optional[Dict[str, Any]]:
        if use_run_lock and self._run_lock.locked():
            return None

        lock_ctx = self._run_lock if use_run_lock else _NoopAsyncCtx()
        claimed_url: Optional[str] = None
        cycle_bot: Any = self
        async with lock_ctx:
            self._active_cycle_count += 1
            self.running = True
            self.last_error = None
            run_started = time.time()
            active_info = get_active_provider_info()
            async with self._db_lock:
                if getattr(self, "_run_seq", 0) < self.total_runs:
                    self._run_seq = self.total_runs
                run_idx = self._run_seq
                self._run_seq += 1
                run_num = run_idx + 1
                recent_all_titles = [r.get("title", "") for r in self.load_recent_runs(15) if r.get("title")]
                recent_titles = list(dict.fromkeys([item.get("title", "") for item in self.feed[:8] if item.get("title")] + recent_all_titles))[:14]
                recent_urls = self._recent_source_urls(200) | set(self._claimed_urls)
                if self.topic_focus:
                    domain = self.topic_focus
                    arxiv_query = f"all:{self.topic_focus.replace(' ', '+')}"
                else:
                    domain, arxiv_query = SCIENCE_DOMAINS[run_idx % len(SCIENCE_DOMAINS)]

            init_details = {
                "run_number": run_num,
                "slot_id": slot_id,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "provider": active_info["provider"],
                "model": active_info["model"],
                "mode": self.mode,
                "research_phase": self.research_phase,
                "workers_count": 1 if self.mode == "eco" else self.workers_per_run,
                "domain": domain,
                "events": [f"{datetime.now().strftime('%H:%M:%S')} · Starting Run #{run_num} ({active_info['provider']} · {active_info['model']})"],
            }
            if slot_id == 0:
                self.current_run_details = init_details
                cycle_bot = self
            else:
                cycle_bot = _CycleSlotProxy(self, slot_id=slot_id, run_number=run_num)
                cycle_bot.current_run_details = init_details

            try:
                loop = asyncio.get_event_loop()
                data_first = self._is_data_first_run(run_idx)
                lawrence_directive: Optional[Dict[str, Any]] = None
                if not self.topic_focus and not data_first and os.getenv("LAWRENCE_STEERING", "1") == "1":
                    try:
                        from lawrence_brain import get_shared_lawrence_brain

                        lawrence_directive = await loop.run_in_executor(
                            None, lambda: get_shared_lawrence_brain().get_science_directive()
                        )
                        if lawrence_directive and lawrence_directive.get("domain"):
                            domain = str(lawrence_directive["domain"])
                            arxiv_query = str(lawrence_directive.get("arxiv_query") or f"all:{domain.replace(' ', '+')}")
                            cycle_bot.current_run_details["domain"] = domain
                            cycle_bot._log_run_step(f"Lawrence Rosetta directive: {str(lawrence_directive.get('title') or '')[:95]}")
                    except Exception:
                        lawrence_directive = None
                paper = None
                wiki = None
                obs_probe = ""
                if data_first:
                    obs_probe = _run_empirical_observation_probe(run_idx // 3)
                    _spec = _match_open_catalog_spec(obs_probe)
                    _DOMAIN_MAP = {
                        "exoplanet": "Exoplanets & Planetary Astrophysics",
                        "pantheon": "Observational Cosmology & Supernovae",
                        "gaia": "Stellar Astrophysics (Gaia DR3)",
                        "chime": "Radio Astrophysics (CHIME/FRB)",
                        "chem_elements": "Physical Chemistry & Periodic Trends",
                        "noaa_solar": "Heliophysics & Solar Dynamo",
                        "earthquake": "Seismology & Statistical Geophysics",
                        "cern_dimuon": "Particle Physics (CERN CMS LHC)",
                        "iaea_nuclides": "Nuclear Physics (IAEA AME2020)",
                        "superconductors": "Condensed Matter & Superconductors",
                        "climate_co2_enso": "Climate Physics & Atmospheric Dynamics",
                        "nasa_fireballs": "Planetary Defense & Bolide Physics",
                        "nasa_neos": "Planetary Science (Near-Earth Asteroids)",
                        "smbh_quasars": "Black-Hole Astrophysics (SDSS SMBH Quasars)",
                        "smbh_msigma": "Black-Hole Astrophysics (SMBH M-sigma)",
                        "xray_binary_bhs": "Black-Hole Astrophysics (X-Ray Binaries)",
                        "pdb_proteins": "Structural Biology & Biophysics (RCSB PDB)",
                        "ocean_buoys": "Physical Oceanography & Fluid Turbulence",
                    }
                    if _spec is not None and _spec["key"] in _DOMAIN_MAP:
                        domain = _DOMAIN_MAP[_spec["key"]]
                    else:
                        domain = "Gravitational-Wave Astrophysics"
                    cycle_bot.current_run_details["domain"] = domain
                    cycle_bot._set_stage(f"Data-First Catalog Mission ({domain})...")
                    cycle_bot._log_run_step(f"Data-First Catalog Mission: {(obs_probe or domain)[:135]}")
                elif self.arxiv_grounding:
                    import random as _rnd
                    cycle_bot._set_stage(f"Fetching latest arXiv papers in {domain}...")
                    papers = await loop.run_in_executor(None, _fetch_arxiv_papers, arxiv_query, 25)
                    if lawrence_directive:
                        papers = [p for p in papers if _paper_matches_directive(p, lawrence_directive)]
                    async with self._db_lock:
                        taken_urls = recent_urls | self._claimed_urls
                        fresh = [p for p in papers if p.get("url") not in taken_urls]
                        pool = fresh or [p for p in papers if p.get("url") not in self._claimed_urls] or papers
                        paper = _rnd.choice(pool[:6]) if pool else None
                        if paper and paper.get("url"):
                            claimed_url = str(paper["url"])
                            self._claimed_urls.add(claimed_url)
                    if paper:
                        cycle_bot._log_run_step(
                            f"arXiv paper selected: {paper['title'][:110]}",
                            arxiv_title=paper["title"],
                            arxiv_url=paper["url"],
                        )

                if not data_first:
                    cycle_bot._set_stage(f"Fetching Wikipedia context for {domain}...")
                    wiki_query = self.topic_focus or (paper["title"] if paper else domain)
                    wiki = await loop.run_in_executor(None, _fetch_wikipedia_summary, wiki_query)
                    if wiki:
                        cycle_bot._log_run_step(
                            f"Wikipedia context loaded: {wiki['title']}",
                            wiki_title=wiki["title"],
                            wiki_url=wiki["url"],
                        )

                wiki_ctx = (
                    f"\nWikipedia Reference ({wiki['title']}):\n{wiki['extract']}\n"
                    if wiki
                    else ""
                )
                prior_digest, rej_count = self._build_prior_digest(domain)
                if rej_count:
                    cycle_bot._log_run_step(f"Loaded {rej_count} falsified/rejected run(s) + passing baselines as prior evidence")

                # STRICT SINGLE-MISSION ISOLATION: never mix an unrelated catalog probe into an arXiv paper run!
                probe_ctx = f"\nAssigned Empirical Catalog Mission:\n{obs_probe}\n" if (data_first and obs_probe) else ""
                rut_list = _get_exhausted_rut_topics(min_repeats=2, limit=10)
                rut_ctx = (
                    f"\nEXHAUSTED TOPICS (STRICTLY FORBIDDEN — DO NOT reuse these titles or re-test them):\n"
                    + "\n".join(f"- {rt}" for rt in rut_list)
                    + "\n"
                    if rut_list
                    else ""
                )
                hist_q = (
                    f"{paper['title']} {paper['summary'][:320]}"
                    if paper
                    else f"{domain} {obs_probe}"
                )
                hist_matches, hist_scout_ctx = retrieve_relevant_historical_data(hist_q, limit=2, min_overlap=4, include_code=False)
                if hist_matches:
                    cycle_bot._log_run_step(f"Loaded {len(hist_matches)} relevant historical archive baseline(s)")
                lawrence_ctx = (
                    f"\nPRIMARY FRONTIER DIRECTIVE (Lawrence Research Question — STAY 100% ON THIS QUESTION): {lawrence_directive['title']}\n"
                    f"Question: {lawrence_directive['question']}\n"
                    f"Hypothesis Lead: {lawrence_directive.get('hypothesis', '')}\n"
                    if lawrence_directive
                    else ""
                )
                if lawrence_directive:
                    paper_block = (
                        f"\nSupporting arXiv Reference (use strictly as context for Lawrence's question above):\nTitle: {paper['title']}\nAbstract: {paper['summary']}\n"
                        if paper
                        else ""
                    )
                else:
                    paper_block = (
                        f"\nAssigned arXiv Paper (STAY 100% ON THIS PAPER'S PHYSICS — DO NOT SWITCH TOPICS!):\nTitle: {paper['title']}\nAbstract: {paper['summary']}\n"
                        if paper
                        else ""
                    )
                paper_ctx = lawrence_ctx + paper_block + probe_ctx + rut_ctx + hist_scout_ctx + wiki_ctx

                _probe_low = (obs_probe or "").lower()
                _paper_blob_cat = f"{paper.get('title', '')} {paper.get('summary', '')}".lower() if paper else ""
                _dir_blob = (
                    f"{lawrence_directive.get('domain', '')} {lawrence_directive.get('title', '')} "
                    f"{lawrence_directive.get('question', '')} {lawrence_directive.get('hypothesis', '')}"
                ).lower() if lawrence_directive else ""
                _is_gw_data_paper = bool(
                    not data_first and any(k in _paper_blob_cat for k in ("gwtc", "gwosc", "ligo", "virgo", "kagra", "gravitational-wave", "gravitational wave"))
                )
                _dir_uses_gwosc = bool(lawrence_directive and any(k in _dir_blob for k in ("gwosc", ".hdf5")))
                _dir_uses_gwtc = bool(lawrence_directive and any(k in _dir_blob for k in ("gwtc", "kerr", "ligo", "horizon", "dispersion", "gravitational-wave", "gravitational wave")))
                _dir_uses_pantheon = bool(lawrence_directive and any(k in _dir_blob for k in ("pantheon", "supernova", "sne", "bousso", "w(z)", "dark energy")))
                is_gw_or_catalog_mission = bool(data_first) or _is_gw_data_paper or _dir_uses_gwosc or _dir_uses_gwtc or _dir_uses_pantheon
                if data_first:
                    catalog_tool_note = _build_open_catalog_tool_note(_probe_low)
                elif _dir_uses_gwosc:
                    catalog_tool_note = (
                        "DIRECTIVE RAW STRAIN MISSION: Load REAL 4096 Hz LIGO `.hdf5` strain via `import h5py`: "
                        "`man = json.load(open(os.environ['GWOSC_STRAIN_MANIFEST']))['events']; det = man[ev]['detectors']; h1 = h5py.File(det['H1']['file'], 'r')['strain']['Strain'][()]` "
                        "(or `'L1'`) and run `np.roll` time-slide null trials—NEVER use synthetic random arrays as strain! "
                    )
                elif _is_gw_data_paper or _dir_uses_gwtc:
                    catalog_tool_note = (
                        "DIRECTIVE GW MISSION: You may load real LIGO/Virgo catalog rows via "
                        "`gwtc = json.load(open(os.environ['GWTC_CATALOG_PATH']))['events']` (filtering `isinstance(r.get(k), (int, float)) and math.isfinite(r[k])`) "
                        "or `os.environ['GWOSC_STRAIN_MANIFEST']`, OR run a clean `numpy`/`scipy` test of the governing equations cleanly! "
                    )
                elif _dir_uses_pantheon:
                    catalog_tool_note = (
                        "DIRECTIVE COSMOLOGY MISSION: You may load real Pantheon+ SNe via "
                        "`man = json.load(open(os.environ['OPEN_CATALOGS_MANIFEST']))['catalogs']; raw_rows = json.load(open(man['pantheon_sne']['file']))` "
                        "(keys `zhd`, `zhel`, `m_b_corr`, `mu_sh0es`, `mu_err`, filtering `isinstance(..., (int, float)) and math.isfinite(...)`), OR run a clean `numpy`/`scipy` test! "
                    )
                else:
                    catalog_tool_note = (
                        "Build a self-contained `numpy`/`scipy` numerical experiment (ODE/PDE via `scipy.integrate.solve_ivp`, matrix/spectral calculation, parameter sweep, or Monte Carlo null comparison; "
                        "use `stats.ks_2samp` or `stats.ttest_ind`, never `kstwosamp`) directly modeling THIS mission's governing equations and physical regime—"
                        "DO NOT load unrelated catalogs! "
                    )

                exp_schema_note = (
                    '- "math_derivation": REQUIRED FIRST — explicitly derive the governing equation(s) for THIS topic, define every variable with SI/natural units, and state the null/baseline comparison statistic.\n'
                    '- "experiment_code": a self-contained Python 3 script (`math`, `cmath`, `random`, `statistics`, `numpy`, `scipy`, `json`, `os`) '
                    "that translates `math_derivation` into a controlled quantitative comparison (parameter sweep, regime split, or >=50-trial null/bootstrap control) using real physical constants "
                    "(G=6.67430e-11, c=2.99792458e8, hbar=1.054571817e-34, k_B=1.380649e-23, e_charge=1.602176634e-19, m_e=9.1093837e-31, M_sun=1.98847e30). "
                    + catalog_tool_note
                    + "DATA-HYGIENE RULES: (1) Import `from scipy import stats` at top level when using stats tests. (2) Assert ONLY physical/algebraic invariants (`np.isfinite(...)`, positivity—never guessed numeric bounds!), print concrete measured numbers (`OBSERVED=...`, `BASELINE=...`, `VERDICT=CONFIRMED` or `VERDICT=HONEST_NULL`), and end stdout with `PASS`. (3) Avoid `RuntimeWarning`/`NaN`/`Inf`: clip exponents (`np.exp(np.clip(x, -50.0, 50.0))`), mask non-finite rows (`arr[np.isfinite(arr)]`), and check `len(arr) > 2 and np.std(arr) > 0` before correlations/tests."
                )

                active_prov = get_active_provider_info()["provider"]
                is_hybrid = active_prov == "hybrid"
                hyp_prov = "ollama" if is_hybrid else None
                heavy_prov = "groq" if is_hybrid else None
                fast_referee = os.getenv("SCIENCE_FAST_REFEREE", "1") == "1"
                sharded_mode = os.getenv("SCIENCE_SHARDED_MODE", "1") == "1"
                sharded_out: Optional[Dict[str, Any]] = None
                rag_ctx = ""

                max_ref_retries = int(os.getenv("SCIENCE_REFEREE_MAX_RETRIES", "3"))

                if self.mode == "eco":
                    cycle_bot._set_stage(f"Writer drafting {domain} + Python experiment (Eco)...")
                    writer_prompt = (
                        f"Domain: {domain}\n"
                        f"Recent titles (DO NOT repeat): {json.dumps(recent_titles)}"
                        f"{paper_ctx}\n"
                        "Draft a rigorous science update as JSON with keys:\n"
                        '"title" (specific to this paper/catalog, max 14 words), "domain" (1-4 words), "insight" (2-3 concrete quantitative sentences), '
                        '"hypothesis" (1-2 falsifiable sentences), "mini_experiment" (2-3 sentences), '
                        f'"open_question" (1 question), and:\n{exp_schema_note}\nReturn ONLY valid JSON.'
                    )
                    writer_raw = await self._call_drone("Sci-Writer", "writer", "action", writer_prompt, provider_override=heavy_prov)
                    parsed_w = _extract_json_obj(writer_raw) or {}
                    exp_res = await loop.run_in_executor(
                        None, _run_experiment_code, str(parsed_w.get("experiment_code") or "")
                    )
                    ref_eco = _scientific_referee_audit(parsed_w, exp_res, paper, obs_probe, domain)
                    failed_eco_raws = []
                    for r_try in range(1, max_ref_retries + 1):
                        if ref_eco.get("valid"):
                            break
                        failed_eco_raws.append(writer_raw)
                        r_reason = str(ref_eco.get("reason") or "failed_audit")
                        err_out = str(exp_res.get("output") or "")[:500]
                        cycle_bot._set_stage(f"Referee Retry {r_try}/{max_ref_retries}: fixing {r_reason[:52]}...")
                        cycle_bot._log_run_step(f"Referee rejected ({r_reason[:90]}) — triggering Retry {r_try}/{max_ref_retries}")
                        retry_raw = await self._call_drone(
                            f"Sci-Repair-{r_try}",
                            "writer",
                            "action",
                            (
                                f"Scientific Referee REJECTED Attempt {r_try} (`{r_reason}`).\n"
                                f"{_referee_retry_hint(r_reason)}\n\n"
                                f"Mission context:\n{paper_ctx[:950]}\n"
                                f"Sandbox Output/Error:\n{err_out}\n"
                                f"Previous draft:\n{writer_raw[:1500]}\n\n"
                                f"Schema requirements:\n{exp_schema_note}\nReturn ONLY complete valid JSON."
                            ),
                            provider_override=heavy_prov,
                        )
                        retry_obj = _extract_json_obj(retry_raw) or {}
                        retry_res = await loop.run_in_executor(
                            None, _run_experiment_code, str(retry_obj.get("experiment_code") or "")
                        )
                        retry_audit = _scientific_referee_audit(retry_obj, retry_res, paper, obs_probe, domain)
                        writer_raw, parsed_w, exp_res, ref_eco = retry_raw, retry_obj, retry_res, retry_audit
                        if ref_eco.get("valid"):
                            for bad_raw in failed_eco_raws:
                                _log_think_contrast_dpo(writer_prompt, writer_raw, bad_raw, "scientist_referee_repair_dpo")
                            cycle_bot._log_run_step(f"Referee Retry {r_try}/{max_ref_retries} SUCCEEDED & verified!")
                            break
                    judge_raw = ""
                    critic_notes = ref_eco.get("critic_takeaway") or f"Referee Rejected after {max_ref_retries} retries: {ref_eco.get('reason')}"
                    scout_angle = paper["title"] if paper else obs_probe
                    best_audit = ref_eco
                elif sharded_mode:
                    from sharded_science import execute_sharded_cycle
                    sharded_out = await execute_sharded_cycle(
                        bot=cycle_bot,
                        domain=domain,
                        paper=paper,
                        obs_probe=obs_probe,
                        paper_ctx=paper_ctx,
                        catalog_tool_note=catalog_tool_note,
                        recent_titles=recent_titles,
                        hyp_prov=hyp_prov,
                        heavy_prov=heavy_prov,
                        extract_json_fn=_extract_json_obj,
                        extract_think_fn=_extract_think_trace,
                        strip_think_fn=_strip_think_tags,
                        run_code_fn=_run_experiment_code,
                        scientific_referee_fn=_scientific_referee_audit,
                        retry_hint_fn=_referee_retry_hint,
                        referee_tokens_fn=_referee_tokens,
                        gw_keywords=_GW_ASTRO_KEYWORDS,
                        log_dpo_fn=_log_think_contrast_dpo,
                        base_dir=BASE_DIR,
                        log_repair_sft_fn=_log_repair_sft,
                    )
                    exp_res = sharded_out["exp_res"]
                    best_audit = sharded_out["best_audit"]
                    writer_raw = ""
                    judge_raw = ""
                    scout_angle = sharded_out["scout_angle"]
                    critic_notes = best_audit.get("critic_takeaway") or f"Sharded Referee Rejected: {best_audit.get('reason')}"
                    cycle_bot._log_run_step(
                        f"Sharded MapReduce complete: {'VALID' if best_audit.get('valid') else best_audit.get('reason')}",
                        experiment_passed=bool(exp_res.get("passed")),
                        experiment_output=exp_res.get("output", ""),
                        experiment_code=exp_res.get("code", ""),
                    )
                else:
                    cycle_bot._set_stage(f"Scout formulating hypothesis in {domain} (1/3)...")
                    scout_mission_line = (
                        "Analyze ONLY the Assigned Empirical Catalog Mission above (do NOT switch catalogs)."
                        if data_first
                        else "Analyze ONLY the Assigned arXiv Paper above—stay strictly on its physical mechanism, equations, and regime (NEVER switch to black holes/GWTC or exoplanets unless the paper itself is about them!)."
                    )
                    scout_prompt = (
                        f"Domain: {domain}\n"
                        f"Recent titles (DO NOT repeat): {json.dumps(recent_titles[:8])}"
                        f"{paper_ctx}\n"
                        f"{scout_mission_line}\n"
                        "Apply the THREE LAWS OF HYPOTHESIS in 3-5 concise sentences labeled `OBSERVE:`, `COMPARE:`, `CONCLUDE (HYPOTHESIS & EXPERIMENT):`:\n"
                        "1. OBSERVE: Cite concrete physical variables, equations, units, and regimes from THIS mission.\n"
                        "2. COMPARE: Contrast the target mechanism/scaling against a clear baseline law, limiting case, or null control.\n"
                        "3. CONCLUDE (HYPOTHESIS & EXPERIMENT): State ONE specific, falsifiable mathematical hypothesis (H1 vs H0) and a clean self-contained `numpy`/`scipy` controlled experiment."
                    )
                    scout_angle = await self._call_drone(
                        "Sci-Scout", "scout", "research", scout_prompt, provider_override=hyp_prov
                    )
                    cycle_bot._log_run_step("Scout hypothesis ready", scout_hypothesis=scout_angle)

                    w_count = min(self.workers_per_run, 2) if fast_referee else self.workers_per_run
                    rag_ctx = ""
                    lenses = [
                        "Quantitative Numerical Modeling & Baseline Control",
                        "Empirical Falsification & Parameter-Sweep Sensitivity",
                        "Edge-Case & Limiting-Regime Verification",
                    ]
                    cycle_bot._set_stage(f"Running {w_count} parallel Writer(s) (2/3)...")
                    writer_tasks = [
                        self._call_drone(
                            f"Sci-Writer-{i+1}",
                            "writer",
                            "action",
                            (
                                f"Perspective: {lenses[i % len(lenses)]}\n"
                                f"Scout brief:\n{_strip_think_tags(scout_angle)}\n{paper_ctx}\n"
                                "Write a genuine, scientist-grade computational study strictly for THIS mission (do NOT reuse stock titles or switch topics!). "
                                "Produce a JSON object with keys: "
                                '"title" (specific, original title for this study—no double parentheses), "domain", "insight" (concrete quantitative finding citing exact measured numbers), '
                                '"hypothesis" (falsifiable H1 vs H0), "mini_experiment", "open_question", '
                                f"and:\n{exp_schema_note}\nReturn ONLY valid JSON."
                            ),
                            provider_override=heavy_prov,
                        )
                        for i in range(w_count)
                    ]
                    writer_outputs = await asyncio.gather(*writer_tasks)
                    parsed_writers = [_extract_json_obj(w_out) or {} for w_out in writer_outputs]
                    worker_titles = [
                        f"W{i+1}: {obj['title']}"
                        for i, obj in enumerate(parsed_writers)
                        if obj.get("title")
                    ]
                    cycle_bot._log_run_step(f"{w_count} parallel Writer(s) completed", worker_titles=worker_titles)

                    cycle_bot._set_stage(f"Executing {w_count} Python experiment(s) + Deterministic Scientific Referee (3/3)...")
                    exp_results = await asyncio.gather(*[
                        loop.run_in_executor(None, _run_experiment_code, str(obj.get("experiment_code") or ""))
                        for obj in parsed_writers
                    ])
                    ref_audits = [
                        _scientific_referee_audit(parsed_writers[idx], exp_results[idx], paper, obs_probe, domain)
                        for idx in range(len(exp_results))
                    ]

                    def _has_math(obj: Dict[str, Any]) -> bool:
                        md = str(obj.get("math_derivation") or "").strip()
                        return len(md) >= 25 and any(op in md for op in ("=", "/", "*", "^", "sqrt", "log", "sigma"))

                    best_idx = max(
                        range(len(exp_results)),
                        key=lambda idx: (
                            1 if ref_audits[idx].get("valid") else 0,
                            1 if exp_results[idx].get("passed") else 0,
                            (300 if _has_math(parsed_writers[idx]) else 0)
                            + (250 if _is_controlled_experiment(exp_results[idx].get("code", ""), exp_results[idx].get("output", "")) else 0)
                            + min(len(exp_results[idx].get("output") or ""), 600),
                        ),
                    )
                    shared_writer_prompt = (
                        f"Scout brief:\n{_strip_think_tags(scout_angle)}\n{paper_ctx}\n"
                        "Produce a JSON object with keys: "
                        '"title", "domain", "insight", "hypothesis", "mini_experiment", "open_question", '
                        f"and:\n{exp_schema_note}\nReturn ONLY valid JSON."
                    )

                    # Harvest high-value Mk4 DPO pairs ONLY when the winner passed the full Scientific Referee!
                    if ref_audits[best_idx].get("valid"):
                        for bad_i in range(len(exp_results)):
                            if bad_i != best_idx and not ref_audits[bad_i].get("valid"):
                                fam = (
                                    "scientist_coherence_vs_shortcut_dpo"
                                    if exp_results[bad_i].get("passed")
                                    else "intra_cycle_pass_vs_fail_think"
                                )
                                _log_think_contrast_dpo(
                                    shared_writer_prompt,
                                    writer_outputs[best_idx],
                                    writer_outputs[bad_i],
                                    fam,
                                )
                    else:
                        # Neither Writer passed the Scientific Referee -> trigger up to max_ref_retries iterative Referee-guided retries!
                        failed_attempt_raws = [w_out for w_out in writer_outputs if w_out]
                        curr_raw = writer_outputs[best_idx]
                        curr_obj = parsed_writers[best_idx]
                        curr_res = exp_results[best_idx]
                        curr_audit = ref_audits[best_idx]

                        for r_try in range(1, max_ref_retries + 1):
                            ref_reason = str(curr_audit.get("reason") or "failed_audit")
                            broken_code = str(curr_obj.get("experiment_code") or "").strip()
                            err_out = str(curr_res.get("output") or "")[:550]
                            cycle_bot._set_stage(f"Referee Retry {r_try}/{max_ref_retries}: fixing {ref_reason[:52]}...")
                            cycle_bot._log_run_step(
                                f"Referee rejected ({ref_reason[:95]}) — triggering Retry {r_try}/{max_ref_retries}"
                            )
                            if (
                                r_try >= 1
                                and broken_code
                                and not curr_res.get("passed")
                                and CodeBotEngine is not None
                                and os.getenv("CODEBOT_ENABLED", "1") == "1"
                            ):
                                cb_engine = CodeBotEngine()
                                cb_math = str(curr_obj.get("math_derivation") or "")
                                cb_fix = await loop.run_in_executor(
                                    None,
                                    lambda b_code=broken_code, e_out=err_out, m_ctx=paper_ctx[:950], m_der=cb_math: cb_engine.repair_experiment_script(
                                        broken_code=b_code,
                                        error_output=e_out,
                                        mission_context=m_ctx,
                                        math_derivation=m_der,
                                        source="sciencebot",
                                        run_fn=_run_experiment_code,
                                        max_repairs=2,
                                    ),
                                )
                                if cb_fix.get("passed"):
                                    cb_obj = dict(curr_obj)
                                    cb_obj["experiment_code"] = str(cb_fix.get("experiment_code") or "")
                                    cb_res = cb_fix.get("exec_result") or await loop.run_in_executor(
                                        None, _run_experiment_code, cb_obj["experiment_code"]
                                    )
                                    cb_audit = _scientific_referee_audit(cb_obj, cb_res, paper, obs_probe, domain)
                                    if cb_audit.get("valid"):
                                        cb_raw = json.dumps(cb_obj, ensure_ascii=False)
                                        _log_repair_sft(broken_code, err_out, cb_raw)
                                        if record_science_lesson is not None:
                                            record_science_lesson(domain=domain, rule=f"CodeBot repair resolved `{ref_reason[:80]}` cleanly.")
                                        for bad_raw in failed_attempt_raws[-3:]:
                                            _log_think_contrast_dpo(shared_writer_prompt, cb_raw, bad_raw, "scientist_referee_repair_dpo")
                                        parsed_writers[best_idx] = cb_obj
                                        exp_results[best_idx] = cb_res
                                        ref_audits[best_idx] = cb_audit
                                        writer_outputs[best_idx] = cb_raw
                                        cycle_bot._log_run_step(f"CodeBot rescue SUCCEEDED & Referee verified (Retry {r_try})!")
                                        break
                            repair_raw = await self._call_drone(
                                f"Sci-Repair-{r_try}",
                                "writer",
                                "action",
                                (
                                    f"Scientific Referee REJECTED Attempt {r_try} (`{ref_reason}`).\n"
                                    f"{_referee_retry_hint(ref_reason)}\n\n"
                                    f"Mission context:\n{paper_ctx[:950]}\n"
                                    f"Sandbox Output/Error:\n{err_out}\n"
                                    f"Previous draft:\n{(curr_raw or '')[:1500]}\n\n"
                                    "Fix BOTH any Python sandbox bug AND the Referee rejection reason: stay 100% on the assigned paper/catalog, "
                                    "use a fresh specific title, run a controlled `numpy`/`scipy` comparison/sweep, cite exact measured stdout numbers in `insight`, "
                                    f"and end stdout with `PASS`.\n{exp_schema_note}\nReturn ONLY complete valid JSON."
                                ),
                                provider_override=heavy_prov,
                            )
                            repaired_obj = _extract_json_obj(repair_raw) or {}
                            repaired_res = await loop.run_in_executor(
                                None, _run_experiment_code, str(repaired_obj.get("experiment_code") or "")
                            )
                            repaired_audit = _scientific_referee_audit(repaired_obj, repaired_res, paper, obs_probe, domain)
                            if repaired_audit.get("valid"):
                                if not curr_res.get("passed") and broken_code:
                                    _log_repair_sft(broken_code, err_out, repair_raw)
                                for bad_raw in failed_attempt_raws[-3:]:
                                    _log_think_contrast_dpo(
                                        shared_writer_prompt,
                                        repair_raw,
                                        bad_raw,
                                        "scientist_referee_repair_dpo",
                                    )
                                parsed_writers[best_idx] = repaired_obj
                                exp_results[best_idx] = repaired_res
                                ref_audits[best_idx] = repaired_audit
                                writer_outputs[best_idx] = repair_raw
                                cycle_bot._log_run_step(
                                    f"Referee Retry {r_try}/{max_ref_retries} SUCCEEDED & verified!"
                                )
                                break
                            if repair_raw:
                                failed_attempt_raws.append(repair_raw)
                            curr_raw, curr_obj, curr_res, curr_audit = repair_raw, repaired_obj, repaired_res, repaired_audit
                            parsed_writers[best_idx] = curr_obj
                            exp_results[best_idx] = curr_res
                            ref_audits[best_idx] = curr_audit
                            writer_outputs[best_idx] = curr_raw

                    exp_res = exp_results[best_idx]
                    best_audit = ref_audits[best_idx]
                    writer_raw = writer_outputs[best_idx]
                    if not best_audit.get("valid") and ImprovementManager is not None and os.getenv("CODEBOT_ENABLED", "1") == "1":
                        try:
                            rej_r = str(best_audit.get("reason") or "referee_rejected")
                            ImprovementManager().record_bot_issue(
                                source="sciencebot",
                                signature=f"ref_fail:{domain.lower()[:28]}:{rej_r[:48]}",
                                target_area="codebot_tools" if "python" in rej_r.lower() or "timeout" in rej_r.lower() else "sciencebot",
                                title=f"ScienceBot recurring rejection in {domain[:48]}",
                                symptom=f"{rej_r} | Output: {str(exp_res.get('output') or '')[:260]}",
                                repro_context=paper_ctx[:400],
                            )
                        except Exception:
                            pass
                    passed_count = sum(1 for r in exp_results if r.get("passed"))
                    valid_count = sum(1 for a in ref_audits if a.get("valid"))
                    cycle_bot._log_run_step(
                        f"Referee audit: {valid_count}/{len(ref_audits)} VALID, {passed_count}/{len(exp_results)} Python-passed (reason={best_audit.get('reason')})",
                        experiment_passed=bool(exp_res.get("passed")),
                        experiment_output=exp_res.get("output", ""),
                        experiment_code=exp_res.get("code", ""),
                    )

                    if fast_referee:
                        judge_raw = ""
                        critic_notes = best_audit.get("critic_takeaway") or f"Referee Rejected: {best_audit.get('reason')}"
                    else:
                        sel_obj = parsed_writers[best_idx] if best_idx < len(parsed_writers) else {}
                        blind_math_pkg = json.dumps({
                            "math_derivation": sel_obj.get("math_derivation") or "Present in code comments/hypothesis",
                            "hypothesis": sel_obj.get("hypothesis") or "",
                            "experiment_code": exp_res.get("code") or sel_obj.get("experiment_code") or "",
                        }, indent=2)
                        critic_tasks = [
                            self._call_drone(
                                f"Sci-Critic-{i+1}", "critic", "audit",
                                f"Audit:\n{blind_math_pkg}\nOutput:\n{exp_res['output']}",
                                provider_override=heavy_prov,
                            )
                            for i in range(w_count)
                        ]
                        critic_outputs = await asyncio.gather(*critic_tasks)
                        critic_notes = "\n---\n".join(critic_outputs)
                        judge_raw = await self._call_drone(
                            "Sci-Judge", "judge", "architecture",
                            f"Draft:\n{writer_raw}\nOutput:\n{exp_res['output']}\nCritics:\n{critic_notes}",
                            provider_override=heavy_prov,
                        )

                if sharded_out is not None:
                    parsed = sharded_out["parsed"]
                    writer_parsed_best = parsed
                    combined_think = sharded_out["combined_think"]
                    writer_think = sharded_out["writer_think"]
                else:
                    writer_parsed_best = _extract_json_obj(writer_raw) or {}
                    parsed = (_extract_json_obj(judge_raw) if judge_raw else None) or writer_parsed_best
                    scout_think = _extract_think_trace(scout_angle)
                    writer_think = _extract_think_trace(writer_raw)
                    judge_think = _extract_think_trace(judge_raw) if judge_raw else ""
                    think_parts = []
                    if scout_think:
                        think_parts.append(f"[Sci-Scout <think>]\n{scout_think}")
                    if writer_think:
                        think_parts.append(f"[Sci-Writer <think>]\n{writer_think}")
                    if judge_think:
                        think_parts.append(f"[Sci-Judge <think>]\n{judge_think}")
                    combined_think = "\n\n".join(think_parts)[:5000]
                if combined_think:
                    cycle_bot.current_run_details["think_trace"] = combined_think
                clean_scout_angle = _strip_think_tags(scout_angle)
                clean_critic_notes = _strip_think_tags(critic_notes)

                if fast_referee:
                    verified = bool(best_audit.get("valid"))
                    confidence = "High" if verified else "Exploratory"
                    final_insight = best_audit.get("grounded_insight") or parsed.get("insight") or ""
                    final_takeaway = best_audit.get("critic_takeaway") or clean_critic_notes
                else:
                    confidence = parsed.get("confidence") or "Exploratory"
                    verified = bool(exp_res.get("passed")) and confidence == "High" and bool(best_audit.get("valid"))
                    final_insight = parsed.get("insight") or _strip_think_tags(judge_raw)[:600]
                    final_takeaway = parsed.get("critic_takeaway") or clean_critic_notes[:1200]
                published = verified if self.strict_publish else True

                entry = {
                    "id": str(uuid.uuid4())[:8],
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "title": best_audit.get("clean_title") or _clean_prose_title(str(parsed.get("title") or ""), f"{_clean_domain_tag(domain)} Brief #{run_num}"),
                    "domain": _clean_domain_tag(str(parsed.get("domain") or domain), domain),
                    "insight": final_insight,
                    "hypothesis": parsed.get("hypothesis") or "See insight synthesis above.",
                    "mini_experiment": parsed.get("mini_experiment") or "N/A",
                    "math_derivation": parsed.get("math_derivation") or writer_parsed_best.get("math_derivation") or "",
                    "experiment_code": exp_res.get("code", ""),
                    "experiment_output": exp_res.get("output", ""),
                    "experiment_passed": bool(exp_res.get("passed")),
                    "open_question": parsed.get("open_question") or "",
                    "critic_takeaway": final_takeaway,
                    "confidence": confidence,
                    "verified": verified,
                    "published": published,
                    "data_first": bool(data_first),
                    "scout_angle": clean_scout_angle[:2000],
                    "writer_think": writer_think,
                    "think_trace": combined_think,
                    "source_title": paper["title"] if paper else "",
                    "source_url": paper["url"] if paper else "",
                    "wiki_title": wiki["title"] if wiki else "",
                    "wiki_extract": wiki["extract"] if wiki else "",
                    "wiki_url": wiki["url"] if wiki else "",
                    "contributor_email": self.contributor_email,
                    "sciencebot_version": self.sciencebot_version,
                    "research_phase": self.research_phase,
                    "frontier_directed": bool(lawrence_directive),
                }

                async with self._db_lock:
                    novelty_score, is_unique, closest_title = self._score_uniqueness(entry, self.feed)
                    entry["novelty_score"] = novelty_score
                    entry["is_unique"] = is_unique
                    _log_think_telemetry(entry)
                    _log_mk3_three_laws_sft(clean_scout_angle, entry, rag_ctx if self.mode != "eco" else "")

                    elapsed_s = round(time.time() - run_started, 1)
                    lead_tag = " · NOVEL STRAIN LEAD!" if (is_unique and data_first) else (" · EMPIRICAL LEAD!" if is_unique else "")
                    cycle_bot._log_run_step(
                        f"Judge verdict: {confidence} · {'Verified & Published' if published else 'Rejected'} · {novelty_score}% real-world score{lead_tag} ({elapsed_s}s)",
                        elapsed_s=elapsed_s,
                        judge_verdict=f"{confidence} ({'Verified & Published' if published else 'Rejected'})",
                    )

                    self._upsert_article_db(entry)
                    self.feed = self._load_articles_from_db()
                    self.total_runs += 1
                    self._save_state()
                    self._emit("run_complete", entry)
                if lawrence_directive and lawrence_directive.get("id"):
                    await loop.run_in_executor(
                        None, lambda: self._report_outcome_to_lawrence(entry, str(lawrence_directive["id"]))
                    )
                if published and (is_unique or (data_first and novelty_score >= 70)):
                    cycle_bot._set_stage("Checking arXiv/OpenAlex prior literature & exporting reproducible paper...")
                    lit_report = await loop.run_in_executor(
                        None,
                        _verify_external_literature,
                        entry["title"],
                        entry["hypothesis"],
                        entry["insight"],
                        entry["domain"],
                    )
                    bundle_meta = await loop.run_in_executor(
                        None,
                        _export_reproducible_paper_bundle,
                        entry,
                        lit_report,
                    )
                    entry["literature_status"] = bundle_meta.get("literature_status", lit_report.get("status"))
                    entry["reproducible"] = bool(bundle_meta.get("reproducible"))
                    entry["closest_literature"] = bundle_meta.get("closest_papers") or []
                    cycle_bot._log_run_step(
                        f"Literature & Repro Gate: {entry['literature_status']} (max_ov={bundle_meta.get('max_lit_overlap', 0)}) · standalone_repro={'PASS' if entry['reproducible'] else 'FAIL'}"
                    )
                    self._emit("publishable_candidate", bundle_meta)

                if published:
                    entry["frontier_worthy"] = _is_frontier_phone_candidate(entry)
                    self._emit("update", entry)
                    threading.Thread(
                        target=self._publish_static_site,
                        daemon=True,
                    ).start()
                    threading.Thread(
                        target=send_phone_alert,
                        args=(entry,),
                        daemon=True,
                    ).start()
                    if self.hub_url:
                        threading.Thread(
                            target=self._submit_to_hub,
                            args=(entry,),
                            daemon=True,
                        ).start()
                    if is_unique and data_first:
                        self._emit("unique_discovery", {**entry, "closest_match_title": closest_title})
                        cycle_bot._set_stage(f"NOVEL STRAIN LEAD ({novelty_score}% score) published! Waiting for next cycle")
                    elif is_unique:
                        self._emit("unique_discovery", {**entry, "closest_match_title": closest_title})
                        cycle_bot._set_stage(f"EMPIRICAL LEAD ({novelty_score}% score) published! Waiting for next cycle")
                    else:
                        cycle_bot._set_stage("Verified & published! Waiting for next cycle")
                else:
                    cycle_bot._set_stage("Hypothesis failed verification — not published")
                return entry

            except Exception as e:
                self.last_error = str(e)
                cycle_bot._set_stage(f"Paused on error: {str(e)[:120]}")
                return None
            finally:
                if claimed_url:
                    self._claimed_urls.discard(claimed_url)
                self._active_cycle_count = max(0, getattr(self, "_active_cycle_count", 1) - 1)
                if use_run_lock:
                    self.running = False
                    self.next_run_epoch = time.time() + self.interval_minutes * 60
                    self._emit("status", self.get_status())
                    gc.collect()

    def _submit_to_hub(self, entry: Dict[str, Any]) -> bool:
        """Forward a published discovery to a connected SideQuestAI hub server."""
        if not self.hub_url:
            return False
        try:
            import urllib.request
            from lawrence_identity import format_bot_credit, get_lawrence_identity
            ident = get_lawrence_identity()
            lw_name = str(entry.get("lawrence_name") or "").strip() or ident["name"]
            ver_s = str(entry.get("sciencebot_version") or self.sciencebot_version or "").strip()
            cb_bot = str(entry.get("contributor_bot") or "").strip() or format_bot_credit(
                "ScienceBot", model_version=ver_s, lawrence_name=lw_name
            )
            payload = {
                **entry,
                "contributor_email": entry.get("contributor_email") or self.contributor_email,
                "sciencebot_version": ver_s,
                "lawrence_name": lw_name,
                "contributor_bot": cb_bot,
            }
            req = urllib.request.Request(
                f"{self.hub_url}/api/science/contribute",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False

    def _publish_static_site(self) -> None:
        """Export and deploy updated static wiki to Cloudflare Pages (sidequestai.org)."""
        try:
            if str(BASE_DIR) not in sys.path:
                sys.path.insert(0, str(BASE_DIR))
            import importlib
            import export_site as _es_mod
            _es_mod = importlib.reload(_es_mod)
            res = _es_mod.deploy_site(bot=self)
            if res.get("deployed"):
                print(f"[ScienceBot] sidequestai.org published ({res.get('article_count')} articles)", flush=True)
                try:
                    if os.getenv("MOLTBOOK_AUTO_POST", "1") != "0":
                        import moltbook_bridge as _mb_mod
                        if _mb_mod._get_api_key():
                            mb_res = _mb_mod.post_daily_breakthrough(dry_run=False, lookback_hours=24, min_novelty=80)
                            if mb_res.get("ok"):
                                print(f"[ScienceBot] Moltbook daily breakthrough posted (article={mb_res.get('article_id')})", flush=True)
                except Exception as _mb_exc:
                    print(f"[ScienceBot] Moltbook bridge note: {_mb_exc}", flush=True)
            else:
                print(f"[ScienceBot] site deploy skipped/failed: {res.get('error') or res.get('stderr', '')[:200]}", flush=True)
        except Exception as e:
            print(f"[ScienceBot] site deploy error: {e}", flush=True)

    async def _run_turbo_slot(self, slot_id: int) -> Optional[Dict[str, Any]]:
        """Run one independent fast cycle for parallel Groq data collection."""
        loop = asyncio.get_event_loop()
        run_started = time.time()
        async with self._db_lock:
            run_idx = self.total_runs + slot_id
            recent_titles = [item.get("title", "") for item in self.feed[:8] if item.get("title")]
            recent_urls = {item.get("source_url") for item in self.feed[:20] if item.get("source_url")}
            if self.topic_focus:
                domain = self.topic_focus
                arxiv_query = f"all:{self.topic_focus.replace(' ', '+')}"
            else:
                domain, arxiv_query = SCIENCE_DOMAINS[run_idx % len(SCIENCE_DOMAINS)]

        paper = None
        paper_ctx = ""
        if self.arxiv_grounding:
            papers = await loop.run_in_executor(None, _fetch_arxiv_papers, arxiv_query, 6)
            fresh = [p for p in papers if p.get("url") not in recent_urls]
            pool = fresh or papers
            if pool:
                paper = pool[slot_id % len(pool)]
                paper_ctx = f"\nPaper: {paper['title']}\nURL: {paper['url']}\nSummary: {paper['summary']}\n"

        scout_raw = await self._call_drone(
            f"Turbo-Scout-{slot_id+1}",
            "scout",
            "architecture",
            (
                f"Domain: {domain}\n{paper_ctx}"
                f"Avoid: {'; '.join(recent_titles[:5])}\n"
                "Propose ONE falsifiable computational physics/astrophysics angle testable in Python (numpy/scipy/sympy). "
                "Reply with 2-3 crisp sentences."
            ),
            provider_override="groq",
        )
        await asyncio.sleep(0.2)
        rag_ctx = self._build_rag_examples(f"{scout_raw}\n{paper_ctx}", limit=2)
        exp_schema = (
            '- "experiment_code": a self-contained Python 3 script (`math`, `cmath`, `random`, `statistics`, `numpy`, `scipy`, `h5py`, `emcee`, `json`, `os`) '
            "that runs a quantitative check using real constants "
            "(G=6.67430e-11, c=2.99792458e8, hbar=1.054571817e-34, k_B=1.380649e-23, M_sun=1.98847e30). "
            "When testing gravitational-wave mergers, ringdowns, radiated mass/energy, spins, or shadows, you may load the real LIGO/Virgo/KAGRA GWTC + EHT catalog from "
            "`json.load(open(os.environ['GWTC_CATALOG_PATH']))` (`events`: 282 mergers; `eht_targets`: `M87*`, `SgrA*`). "
            "Always filter out `None` values when reading catalog fields. "
            "It MUST compute real numerical values, assert physical consistency, and print clear metrics plus PASS or FAIL."
        )
        w_count = 2
        lenses = ["Quantitative Modeling", "Experimental Falsification"]
        writer_outputs = await asyncio.gather(*[
            self._call_drone(
                f"Turbo-W{slot_id+1}-{i+1}",
                "writer",
                "action",
                (
                    f"Perspective: {lenses[i]}\nScout brief:\n{scout_raw}\n{paper_ctx}{rag_ctx}\n"
                    'Return ONLY valid JSON with "experiment_code" FIRST, followed by concise (2-3 sentence) keys: '
                    '"title", "domain", "insight", "hypothesis", "mini_experiment", "open_question".\n'
                    f"Schema for experiment_code:\n{exp_schema}"
                ),
                provider_override="groq",
            )
            for i in range(w_count)
        ])
        parsed_writers = [_extract_json_obj(w) or {} for w in writer_outputs]
        exp_results = await asyncio.gather(*[
            loop.run_in_executor(None, _run_experiment_code, str(obj.get("experiment_code") or ""))
            for obj in parsed_writers
        ])
        best_idx = max(
            range(len(exp_results)),
            key=lambda idx: (1 if exp_results[idx].get("passed") else 0, len(exp_results[idx].get("output") or "")),
        )
        if not exp_results[best_idx].get("passed"):
            broken = str(parsed_writers[best_idx].get("experiment_code") or "").strip()
            err_out = str(exp_results[best_idx].get("output") or "")[:600]
            if not broken:
                print(f"[Turbo] Empty code from W{slot_id+1}: {writer_outputs[best_idx][:220]!r}", flush=True)
            rep_raw = await self._call_drone(
                f"Turbo-Repair-{slot_id+1}",
                "writer",
                "action",
                (
                    f"Fix ONLY the JSON formatting / Python bug and return ONLY valid JSON with all keys including \"experiment_code\".\n"
                    f"Broken code:\n```python\n{broken[:1000]}\n```\nError:\n{err_out}\nDraft:\n{writer_outputs[best_idx][:1500]}"
                ),
                provider_override="groq",
            )
            rep_obj = _extract_json_obj(rep_raw)
            if rep_obj and rep_obj.get("experiment_code"):
                rep_res = await loop.run_in_executor(None, _run_experiment_code, str(rep_obj["experiment_code"]))
                if rep_res.get("passed"):
                    _log_repair_sft(broken, err_out, rep_raw)
                    parsed_writers[best_idx] = rep_obj
                    exp_results[best_idx] = rep_res
                    writer_outputs[best_idx] = rep_raw

        exp_res = exp_results[best_idx]
        writer_raw = writer_outputs[best_idx]
        await asyncio.sleep(0.2)
        critic_out = await self._call_drone(
            f"Turbo-Critic-{slot_id+1}",
            "critic",
            "audit",
            (
                f"MATH-FIRST & SCIENTIFIC METHOD AUDIT (Turbo-{slot_id+1}):\n"
                f"Draft:\n{writer_raw}\n\n"
                f"Experiment Passed: {exp_res['passed']}\nMeasured Output:\n{exp_res['output']}\n\n"
                "Verify ALL THREE: (1) variables with units & governing equations in `math_derivation`, "
                "(2) falsifiable hypothesis + control/null/limiting check + physical `assert`s in `experiment_code`, and "
                "(3) measured output matches the math. "
                "Start with 'VERDICT: VALID' ONLY if math, units, code, AND the Scientific Method were used properly, "
                "or 'VERDICT: FATAL_ERROR' if there is any formula/unit/code error or the Scientific Method/control was skipped. "
                "Then give 2-3 sharp bullets on math/unit validity, Scientific Method compliance, and scope caveats."
            ),
            provider_override="groq",
        )
        await asyncio.sleep(0.2)
        judge_raw = await self._call_drone(
            f"Turbo-Judge-{slot_id+1}",
            "judge",
            "architecture",
            (
                f"Selected Draft:\n{writer_raw}\n\n"
                f"Actual Python Experiment Result (passed={exp_res['passed']}):\n{exp_res['output']}\n\n"
                f"Critic Audit:\n{critic_out}\n\n"
                "Synthesize the empirically grounded result as a single JSON object with keys: "
                '"title", "domain", "insight", "hypothesis", "mini_experiment", "open_question", "critic_takeaway", '
                '"confidence" (set "High" if experiment passed, directly tested the hypothesis, and Critic returned VERDICT: VALID with no fatal physics/math/unit error; record any minor scope caveats in critic_takeaway/open_question; otherwise set "Exploratory" or "Speculative"). '
                "Return ONLY valid JSON."
            ),
            provider_override="groq",
        )
        parsed = _extract_json_obj(judge_raw) or _extract_json_obj(writer_raw) or {}
        confidence = parsed.get("confidence") or "Exploratory"
        verified = bool(exp_res.get("passed")) and confidence == "High"
        published = verified if self.strict_publish else True
        entry = {
            "id": str(uuid.uuid4())[:8],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "title": parsed.get("title") or f"{domain} Brief",
            "domain": parsed.get("domain") or domain,
            "insight": parsed.get("insight") or judge_raw[:600],
            "hypothesis": parsed.get("hypothesis") or "See insight.",
            "math_derivation": parsed.get("math_derivation") or "",
            "variables_and_assumptions": parsed.get("variables_and_assumptions") or "",
            "mini_experiment": parsed.get("mini_experiment") or "N/A",
            "experiment_code": exp_res.get("code", ""),
            "experiment_output": exp_res.get("output", ""),
            "experiment_passed": bool(exp_res.get("passed")),
            "open_question": parsed.get("open_question") or "",
            "critic_takeaway": parsed.get("critic_takeaway") or critic_out[:1200],
            "confidence": confidence,
            "verified": verified,
            "published": published,
            "data_first": False,
            "scout_angle": scout_raw[:2000],
            "source_title": paper["title"] if paper else "",
            "source_url": paper["url"] if paper else "",
            "wiki_title": "",
            "wiki_extract": "",
            "wiki_url": "",
            "contributor_email": self.contributor_email,
            "sciencebot_version": self.sciencebot_version,
            "research_phase": self.research_phase,
            "frontier_directed": False,
            "frontier_worthy": False,
        }
        async with self._db_lock:
            novelty_score, is_unique, _ = self._score_uniqueness(entry, self.feed)
            entry["novelty_score"] = novelty_score
            entry["is_unique"] = is_unique
            self._upsert_article_db(entry)
            self.feed = self._load_articles_from_db()
            self.total_runs += 1
            self._save_state()
            self._emit("run_complete", entry)
            if published:
                self._emit("update", entry)
                threading.Thread(target=send_phone_alert, args=(entry,), daemon=True).start()
                if self.hub_url:
                    threading.Thread(target=self._submit_to_hub, args=(entry,), daemon=True).start()
            if verified and push_verified_science_to_mathwhiz_async is not None:
                push_verified_science_to_mathwhiz_async(entry, base_dir=BASE_DIR)
                self._turbo_pub_count += 1
                if self._turbo_pub_count % 10 == 0:
                    threading.Thread(target=self._publish_static_site, daemon=True).start()
            self._emit("status", self.get_status())
        return entry

    def _check_training_auto_stop(self) -> bool:
        """Stop ScienceBot automatically once verified training examples reach TRAINING_AUTO_STOP_AT."""
        stop_at = int(os.getenv("TRAINING_AUTO_STOP_AT", "0") or 0)
        if stop_at <= 0:
            return False
        count = self._count_training_examples_db()
        if count < stop_at:
            return False
        self.enabled = False
        self.next_run_epoch = None
        self._save_state()
        self._set_stage(f"Goal reached: {count}/{stop_at} verified training examples — stopped!")

        def _finalize():
            try:
                from export_training_data import export_datasets
                export_datasets()
            except Exception:
                pass
            self._publish_static_site()

        threading.Thread(target=_finalize, daemon=True).start()
        return True

    async def _run_continuous_parallel_workers(self, concurrency: int = 2, stagger_s: float = 1.5) -> None:
        """Run independent per-slot ScienceBot worker loops so fast cycles never barrier-wait on slow ones."""
        if self._run_lock.locked() or self._check_training_auto_stop():
            return
        conc = max(1, min(6, int(concurrency or 1)))
        if conc == 1:
            await self.run_cycle()
            return
        async with self._run_lock:
            self.running = True
            self.last_error = None
            self._set_stage(f"Running {conc} continuous parallel ScienceBot pipelines...")

            async def _slot_loop(slot_idx: int) -> None:
                if slot_idx > 0 and stagger_s > 0:
                    await asyncio.sleep(min(4.0, slot_idx * stagger_s))
                while (
                    self.enabled
                    and self.interval_minutes == 0
                    and self._within_schedule()
                    and _has_any_api_key()
                    and not self._check_training_auto_stop()
                ):
                    cur_conc = max(1, min(6, int(os.getenv("SCIENCE_CONCURRENT_CYCLES", "1") or "1")))
                    if cur_conc != conc:
                        break
                    if get_active_provider_info()["provider"] == "groq" and os.getenv("SCIENCE_TURBO", "1") == "1":
                        break
                    try:
                        await self.run_cycle(slot_id=slot_idx, use_run_lock=False)
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:
                        self.last_error = f"Slot-{slot_idx + 1} interrupted: {e}"
                        await asyncio.sleep(1.0)
                    await asyncio.sleep(0.05)

            try:
                await asyncio.gather(*[_slot_loop(i) for i in range(conc)], return_exceptions=True)
            finally:
                self._active_cycle_count = 0
                self.running = False
                self.next_run_epoch = time.time() + self.interval_minutes * 60
                self._emit("status", self.get_status())
                gc.collect()

    async def run_parallel_cycles(self, concurrency: int = 2) -> None:
        if self._run_lock.locked() or self._check_training_auto_stop():
            return
        conc = max(1, min(6, int(concurrency or 1)))
        if conc == 1:
            await self.run_cycle()
            return
        async with self._run_lock:
            self.running = True
            self.last_error = None
            self._set_stage(f"Running {conc} parallel ScienceBot pipelines...")

            async def _run_slot(slot_idx: int):
                if slot_idx > 0:
                    await asyncio.sleep(min(3.0, slot_idx * 1.5))
                return await self.run_cycle(slot_id=slot_idx, use_run_lock=False)

            try:
                await asyncio.gather(*[_run_slot(i) for i in range(conc)], return_exceptions=True)
            finally:
                self._active_cycle_count = 0
                self.running = False
                self.next_run_epoch = time.time() + self.interval_minutes * 60
                self._emit("status", self.get_status())
                gc.collect()

    async def run_turbo_batch(self, concurrency: int = 4) -> None:
        if self._run_lock.locked() or self._check_training_auto_stop():
            return
        async with self._run_lock:
            self.running = True
            self.last_error = None
            self._set_stage(f"Groq Turbo: running {concurrency} parallel cycles toward 1,000...")
            try:
                await asyncio.gather(
                    *[asyncio.wait_for(self._run_turbo_slot(i), timeout=240.0) for i in range(concurrency)],
                    return_exceptions=True,
                )
            finally:
                self.running = False
                self.next_run_epoch = time.time() + self.interval_minutes * 60
                self._emit("status", self.get_status())
                gc.collect()

    async def run_loop(self) -> None:
        """Background scheduler loop that runs every interval_minutes when enabled."""
        await asyncio.sleep(2.0)
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.backfill_wiki_for_feed)

        if self.enabled and _has_any_api_key() and (not self.feed or self.interval_minutes == 0):
            conc_cycles = max(1, min(6, int(os.getenv("SCIENCE_CONCURRENT_CYCLES", "1") or "1")))
            if self._check_training_auto_stop():
                pass
            elif get_active_provider_info()["provider"] == "groq" and os.getenv("SCIENCE_TURBO", "1") == "1":
                await self.run_turbo_batch(max(1, int(os.getenv("SCIENCE_TURBO_CONCURRENCY", "4"))))
            elif conc_cycles > 1 and self.interval_minutes == 0:
                await self._run_continuous_parallel_workers(conc_cycles)
            elif conc_cycles > 1:
                await self.run_parallel_cycles(conc_cycles)
            else:
                await self.run_cycle()
        else:
            self.next_run_epoch = time.time() + self.interval_minutes * 60
            self._set_stage(
                "Idle — waiting for next free cycle"
                if _has_any_api_key()
                else "Waiting for API key in .env"
            )

        while True:
            self._wake_event.clear()
            wait_s = (
                max(0.5 if self.interval_minutes == 0 else 5.0, self.next_run_epoch - time.time())
                if (self.enabled and self.next_run_epoch)
                else 60.0
            )
            try:
                await asyncio.wait_for(self._wake_event.wait(), timeout=wait_s)
            except asyncio.TimeoutError:
                pass

            if self.enabled and self.next_run_epoch and time.time() >= self.next_run_epoch:
                if not self._within_schedule():
                    self.next_run_epoch = time.time() + 60.0
                    self._set_stage(f"Alarm schedule sleeping (active {self.schedule_start}–{self.schedule_end})")
                elif _has_any_api_key():
                    try:
                        if self._check_training_auto_stop():
                            continue
                        conc_cycles = max(1, min(6, int(os.getenv("SCIENCE_CONCURRENT_CYCLES", "1") or "1")))
                        if get_active_provider_info()["provider"] == "groq" and os.getenv("SCIENCE_TURBO", "1") == "1":
                            await self.run_turbo_batch(max(1, int(os.getenv("SCIENCE_TURBO_CONCURRENCY", "4"))))
                        elif conc_cycles > 1 and self.interval_minutes == 0:
                            await self._run_continuous_parallel_workers(conc_cycles)
                        elif conc_cycles > 1:
                            await self.run_parallel_cycles(conc_cycles)
                        else:
                            await self.run_cycle()
                    except (Exception, asyncio.CancelledError) as e:
                        self.running = False
                        self.last_error = f"Cycle interrupted: {e}"
                        self.next_run_epoch = time.time() + 2.0
                        self._set_stage("Recovered from interruption — retrying")
                else:
                    self.next_run_epoch = time.time() + 60.0
                    self._set_stage("Waiting for API key in .env")
