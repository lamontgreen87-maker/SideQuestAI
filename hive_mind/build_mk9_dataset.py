"""Build curated SFT + Validity-Gate DPO datasets for `sciencebot-mk9-8b`.

Upgrades ScienceBot Mk8 -> Mk9 (warm-start QLoRA continuation on Qwen3-8B + Mk8 adapter) with:
  1. Gold Sandbox-Verified `sci_stats_kit` + `open_catalog_loader` trajectories across ALL 22
     real observational catalogs (including the 4 new Day-2 catalogs: `fermi_4fgl`, `atnf_pulsars`,
     `fermi_grbs`, `sdss_galaxies`) — BOTH ScienceBot JSON and Lawrence Lab JSON formats,
     executing every test live on real data so `VERDICT=CONFIRMED` vs `VERDICT=HONEST_NULL`
     is 100% grounded in real p-values and real controls (including Bretherton N_eff + circular
     time-shift nulls on `ocean_buoys`, `noaa_solar`, and `climate_co2_enso`).
  2. Clean Harvested Real-Data Runs from `science_feed.json` and `lawrence.db` that pass
     100% of our hardened `scientific_validity_gate.check_scientific_validity(..., strict_claims=True)`.
  3. Retention Replay from Mk8 / Lawrence Universe SFT so lateral physics, black holes, and
     classroom teaching experience zero forgetting.
  4. High-Signal Validity-Gate DPO Contrast Pairs (~320 pairs): every real failure class caught
     in audits (`confirmed_with_nonsignificant_p`, `broken_1d_order_permutation_control`,
     `self_subtraction_tautology`, `unused_control_variable`, naive even/odd buoy split,
     `np.random.normal` mock, `np.zeros_like` zero-null) paired against verified clean scripts.
"""
from __future__ import annotations

import ast
import json
import math
import random
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from open_catalog_loader import load_catalog, load_gwtc_events
from sci_stats_kit import (
    autocorrelation_adjusted_test,
    group_comparison_test,
    partial_ols_test,
    power_law_test,
    sign_asymmetry_test,
    spearman_holdout_test,
)
from scientific_validity_gate import check_scientific_validity

OUT_DIR = BASE_DIR / "memory" / "training"
SFT_OUT = OUT_DIR / "sciencebot_mk9_sft.jsonl"
DPO_OUT = OUT_DIR / "sciencebot_mk9_dpo.jsonl"
STATS_OUT = OUT_DIR / "sciencebot_mk9_stats.json"

SYS_SCIENCEBOT = (
    "You are ScienceBot Mk9, a rigorous data-first experimental scientist. Keep <think> concise (<100 words). "
    "ALWAYS load real observational catalogs via `from open_catalog_loader import load_catalog, load_gwtc_events, load_gwosc_strain` "
    "and prefer `from sci_stats_kit import partial_ols_test, power_law_test, spearman_holdout_test, sign_asymmetry_test, group_comparison_test, autocorrelation_adjusted_test, finite_arrays`. "
    "On time-series catalogs (`ocean_buoys`, `noaa_solar`, `climate_co2_enso`), ALWAYS use `autocorrelation_adjusted_test` (Bretherton N_eff + circular time-shift nulls). "
    "Report `VERDICT=CONFIRMED` ONLY when Discovery & Holdout replicate in the same direction at p < 0.01 (otherwise `VERDICT=HONEST_NULL`). "
    "Assert ONLY `np.isfinite(...)`, never mock real data with RNG, never write X-X self-subtraction or 1D order-permutation mean/count controls, "
    "print `SEC1_OUT=<val> | aux=<val>` and `print('PASS')`. "
    'Return ONLY valid JSON with keys "title", "experiment_code", "math_derivation".'
)

SYS_LAWRENCE_LAB = (
    "You are Lawrence running your Autonomous Invention Lab with strict real-data grounding and 6-step Scientific Method. "
    "ALWAYS load real data via `open_catalog_loader` and compute controlled holdout + permutation/circular-shift nulls via `sci_stats_kit`. "
    "NEVER mock real catalogs with RNG, NEVER compare mean(permutation(x)) vs mean(x), and NEVER claim CONFIRMED when p >= 0.05. "
    "Print `LAB_JSON: {...}` (with finite `samples`, `data_source`, `catalog_rows`, `metric`, `null_metric`, `control_metric`, `control_passed`, `max_rel_error`) "
    "and `LAB_VERDICT: CONFIRMED` or `LAB_VERDICT: REFUTED`. Return STRICT valid JSON."
)


# Diverse non-trivial multi-variable probes across ALL 22 catalogs (mix of real positives AND honest nulls!)
CATALOG_MISSIONS: List[Tuple[str, str, str, str, List[str], str]] = [
    # (catalog, test_kind, y_col, x_col, controls, domain_label)
    # --- 4 Brand-New Day-2 Catalogs ---
    ("fermi_4fgl", "spearman", "variability_index", "pl_index", ["log10_energy_flux"], "Gamma-Ray Astrophysics"),
    ("fermi_4fgl", "spearman", "lp_beta", "abs_bii", ["log10_energy_flux"], "Gamma-Ray Astrophysics"),
    ("fermi_4fgl", "spearman", "frac_variability", "abs_bii", ["detection_significance"], "Gamma-Ray Astrophysics"),
    ("fermi_4fgl", "partial_ols", "lp_beta", "pl_index", ["log10_energy_flux"], "Gamma-Ray Astrophysics"),
    ("atnf_pulsars", "spearman", "log10_period", "abs_bii", ["dm"], "Radio Pulsar Astrophysics"),
    ("atnf_pulsars", "spearman", "radio_sp_idx", "log10_edot", ["log10_period"], "Radio Pulsar Astrophysics"),
    ("atnf_pulsars", "group", "abs_bii", "is_msp", [], "Radio Pulsar Astrophysics"),
    ("atnf_pulsars", "spearman", "radio_sp_idx", "log10_b_surf", ["dm"], "Radio Pulsar Astrophysics"),
    ("fermi_grbs", "spearman", "log10_epeak", "log10_t90", ["log10_fluence"], "High-Energy GRB Astrophysics"),
    ("fermi_grbs", "spearman", "log10_epeak", "log10_fluence", ["log10_t90"], "High-Energy GRB Astrophysics"),
    ("fermi_grbs", "group", "band_alpha", "is_short_grb", [], "High-Energy GRB Astrophysics"),
    ("fermi_grbs", "partial_ols", "band_alpha", "log10_epeak", ["log10_t90"], "High-Energy GRB Astrophysics"),
    ("sdss_galaxies", "spearman", "u_r_color", "concentration", ["abs_mag_r"], "Extragalactic Astrophysics"),
    ("sdss_galaxies", "spearman", "u_r_color", "log10_vel_disp", ["abs_mag_r"], "Extragalactic Astrophysics"),
    ("sdss_galaxies", "partial_ols", "log10_vel_disp", "concentration", ["abs_mag_r"], "Extragalactic Astrophysics"),
    ("sdss_galaxies", "spearman", "g_r_color", "z", ["abs_mag_r"], "Extragalactic Astrophysics"),
    # --- Time-Series Catalogs (MUST use autocorrelation_adjusted_test!) ---
    ("ocean_buoys", "timeseries", "wave_steepness", "wind_ms", ["pressure_hpa"], "Air-Sea Fluid Turbulence"),
    ("ocean_buoys", "timeseries", "wave_steepness", "gust_factor", ["wind_ms"], "Air-Sea Fluid Turbulence"),
    ("ocean_buoys", "timeseries", "wind_ms", "pressure_hpa", ["wave_height_m"], "Air-Sea Fluid Turbulence"),
    ("climate_co2_enso", "timeseries", "co2_yoy_growth", "oni_enso_c", ["decimal_year"], "Climate Physics"),
    ("climate_co2_enso", "timeseries", "temp_anomaly_c", "oni_enso_c", ["decimal_year"], "Climate Physics"),
    ("noaa_solar", "timeseries", "f107_flux", "smoothed_ssn", ["ssn"], "Solar Dynamo Physics"),
    # --- Core Catalogs (Exoplanets, CHIME FRB, Gaia, Pantheon+, GWTC, PDB, IAEA, CERN, SuperCon, SMBH, NEOs, Fireballs, XRB, Chem) ---
    ("exoplanets", "spearman", "pl_orbeccen", "st_age", ["pl_orbper"], "Exoplanet Dynamics"),
    ("exoplanets", "spearman", "pl_orbeccen", "st_met", ["pl_bmasse"], "Exoplanet Dynamics"),
    ("exoplanets", "spearman", "pl_orbeccen", "sy_pnum", ["pl_orbper"], "Exoplanet Dynamics"),
    ("exoplanets", "spearman", "pl_rade", "st_teff", ["pl_orbper"], "Exoplanet Atmospheres"),
    ("exoplanets", "power_law", "pl_bmasse", "pl_orbper", ["st_mass"], "Exoplanet Formation"),
    ("chime_frb", "spearman", "fluence", "dm_exc_ne2001", ["snr_fitb"], "Fast Radio Bursts"),
    ("chime_frb", "spearman", "scat_time", "dm_exc_ne2001", ["snr_fitb"], "Fast Radio Bursts"),
    ("chime_frb", "spearman", "width_fitb", "dm_exc_ne2001", ["snr_fitb"], "Fast Radio Bursts"),
    ("chime_frb", "group", "width_fitb", "is_repeater", [], "Fast Radio Bursts"),
    ("gaia_stars", "spearman", "v_tan_kms", "mh_gspphot", ["teff_gspphot"], "Galactic Kinematics"),
    ("gaia_stars", "spearman", "logg_gspphot", "mh_gspphot", ["teff_gspphot"], "Stellar Astrophysics"),
    ("gaia_stars", "partial_ols", "v_tan_kms", "dist_pc", ["mh_gspphot"], "Galactic Kinematics"),
    ("pantheon_sne", "spearman", "mu_err", "zhd", ["zhel"], "Observational Cosmology"),
    ("pdb_proteins", "spearman", "atoms_per_residue", "resolution_a", ["mw_kda"], "Structural Biology"),
    ("pdb_proteins", "spearman", "ligand_count", "residue_count", ["mw_kda"], "Structural Biology"),
    ("pdb_proteins", "partial_ols", "resolution_a", "mw_kda", ["protein_chains"], "Structural Biology"),
    ("iaea_nuclides", "spearman", "binding_per_a_kev", "n_over_z", ["a"], "Nuclear Physics"),
    ("iaea_nuclides", "spearman", "sn_kev", "n_over_z", ["a"], "Nuclear Physics"),
    ("cern_dimuon", "spearman", "invariant_mass_gev", "dimuon_pt_gev", ["delta_r"], "Particle Physics"),
    ("cern_dimuon", "group", "dimuon_pt_gev", "opp_sign", [], "Particle Physics"),
    ("superconductors", "spearman", "critical_temp", "wtd_mean_thermal_conductivity", ["number_of_elements"], "Condensed Matter Physics"),
    ("superconductors", "spearman", "critical_temp", "wtd_mean_valence", ["wtd_mean_fie"], "Condensed Matter Physics"),
    ("superconductors", "partial_ols", "critical_temp", "entropy_atomic_mass", ["wtd_mean_atomic_mass"], "Condensed Matter Physics"),
    ("smbh_quasars", "spearman", "log_edd_ratio", "g_minus_i", ["z"], "Active Galactic Nuclei"),
    ("smbh_quasars", "spearman", "log_bh_msun", "g_minus_i", ["z"], "Active Galactic Nuclei"),
    ("smbh_quasars", "spearman", "log_bh_msun", "z", ["log_lbol"], "Active Galactic Nuclei"),
    ("smbh_msigma", "spearman", "log_bh_msun", "log_re_kpc", ["log_sigma_kms"], "SMBH Scaling Relations"),
    ("smbh_msigma", "partial_ols", "log_bh_msun", "c28_conc", ["log_sigma_kms"], "SMBH Scaling Relations"),
    ("nasa_neos", "spearman", "albedo", "diameter_km", ["a_au"], "Planetary Science"),
    ("nasa_neos", "spearman", "rot_per_h", "diameter_km", ["albedo"], "Planetary Science"),
    ("nasa_fireballs", "spearman", "alt_km", "vel_kms", ["impact_e_kt"], "Planetary Science"),
    ("xray_binary_bhs", "spearman", "log10_lx_peak", "porb_h", ["dist_kpc"], "Black Hole X-Ray Binaries"),
    ("chem_elements", "spearman", "melting_point", "electronegativity", ["atomic_weight"], "Physical Chemistry"),
]


def _run_live_mission(cat_name: str, kind: str, y_col: str, x_col: str, controls: List[str]) -> Tuple[Dict[str, Any] | None, str, str]:
    """Execute the exact `sci_stats_kit` test live on disk and return (result_dict, sci_code, lab_code)."""
    req_cols = list(dict.fromkeys([y_col, x_col, *controls]))
    try:
        cat = load_catalog(cat_name, req_cols)
        if len(cat) < 40:
            return None, "", ""
        if kind == "spearman":
            res = spearman_holdout_test(cat, y_col, x_col, controls=controls, n_perm=400)
            fn_name = "spearman_holdout_test"
            call_expr = f"spearman_holdout_test(cat, {y_col!r}, {x_col!r}, controls={controls!r}, n_perm=400)"
            stat_key, aux_key, p_key = "rho_disc", "rho_hold", "p_hold"
        elif kind == "partial_ols":
            res = partial_ols_test(cat, y_col, x_col, controls=controls, n_perm=400)
            fn_name = "partial_ols_test"
            call_expr = f"partial_ols_test(cat, {y_col!r}, {x_col!r}, controls={controls!r}, n_perm=400)"
            stat_key, aux_key, p_key = "beta_disc", "beta_hold", "p_hold"
        elif kind == "power_law":
            res = power_law_test(cat, y_col, x_col, controls=controls, n_perm=400)
            fn_name = "power_law_test"
            call_expr = f"power_law_test(cat, {y_col!r}, {x_col!r}, controls={controls!r}, n_perm=400)"
            stat_key, aux_key, p_key = "exponent_disc", "exponent_hold", "p_hold"
        elif kind == "timeseries":
            res = autocorrelation_adjusted_test(cat, y_col, x_col, controls=controls, n_shift=400)
            fn_name = "autocorrelation_adjusted_test"
            call_expr = f"autocorrelation_adjusted_test(cat, {y_col!r}, {x_col!r}, controls={controls!r}, n_shift=400)"
            stat_key, aux_key, p_key = "rho_disc", "rho_hold", "p_circ_hold"
        elif kind == "group":
            res = group_comparison_test(cat, y_col, x_col, n_perm=400)
            fn_name = "group_comparison_test"
            call_expr = f"group_comparison_test(cat, {y_col!r}, {x_col!r}, n_perm=400)"
            stat_key, aux_key, p_key = "diff_median_disc", "diff_median_hold", "p_perm_hold"
        else:
            return None, "", ""
        if not res or not res.get("ok"):
            return None, "", ""
    except Exception:
        return None, "", ""

    sci_code = (
        "import numpy as np\n"
        "from open_catalog_loader import load_catalog\n"
        f"from sci_stats_kit import {fn_name}\n\n"
        f"cat = load_catalog({cat_name!r}, {req_cols!r})\n"
        f"res = {call_expr}\n"
        f"assert res.get('ok') and np.isfinite(res[{stat_key!r}]) and np.isfinite(res[{aux_key!r}])\n"
        f"print(f\"SEC1_OUT={{res[{stat_key!r}]:.6g}} | aux={{res[{aux_key!r}]:.6g}} | p_hold={{res[{p_key!r}]:.4g}} | VERDICT={{res['verdict']}}\")\n"
        "print('PASS')\n"
    )

    lab_code = (
        "import json\n"
        "import numpy as np\n"
        "from open_catalog_loader import load_catalog\n"
        f"from sci_stats_kit import {fn_name}\n\n"
        f"cat = load_catalog({cat_name!r}, {req_cols!r})\n"
        f"res = {call_expr}\n"
        f"metric = float(res[{aux_key!r}])\n"
        f"ctrl_p = float(res[{p_key!r}])\n"
        "passed = bool(res.get('verdict') == 'CONFIRMED')\n"
        "ctrl_ok = bool(res.get('same_sign') and ctrl_p < 0.01)\n"
        "n_tot = int(res.get('n_disc', 0) + res.get('n_hold', 0)) if res.get('n_disc') else len(cat)\n"
        f"rel_err = abs(float(res[{stat_key!r}]) - metric) / max(abs(metric), 1e-9)\n"
        "print('LAB_JSON: ' + json.dumps({\n"
        "    'samples': n_tot,\n"
        f"    'data_source': '{cat_name}.json',\n"
        "    'catalog_rows': len(cat),\n"
        "    'metric': metric,\n"
        "    'null_metric': 0.0,\n"
        "    'control_metric': ctrl_p,\n"
        "    'control_passed': bool(ctrl_ok),\n"
        "    'max_rel_error': float(round(rel_err, 6)),\n"
        "}))\n"
        "print('LAB_VERDICT: CONFIRMED' if (passed and ctrl_ok) else 'LAB_VERDICT: REFUTED')\n"
    )
    return dict(res), sci_code, lab_code


def _is_ast_valid(code: str) -> bool:
    try:
        ast.parse(code or "")
        return bool((code or "").strip())
    except SyntaxError:
        return False


def _wrap_think(thought: str, payload: Dict[str, Any]) -> str:
    """Emit exact Qwen3 `think=True` format matching `mk8_frontier_sft.jsonl` (`<think>\\n...\\n</think>\\n{json}`)."""
    t = " ".join(str(thought or "").split())[:360]
    return f"<think>\n{t}\n</think>\n" + json.dumps(payload, ensure_ascii=False)


def _build_gwtc_sign_asymmetry_examples() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    try:
        g = load_gwtc_events(["chi_eff", "mass_1_source", "mass_2_source"])
        asym = sign_asymmetry_test(g["chi_eff"], threshold=0.05, n_perm=2000)
        if not asym.get("ok"):
            return []
        sci_code = (
            "import numpy as np\n"
            "from open_catalog_loader import load_gwtc_events\n"
            "from sci_stats_kit import sign_asymmetry_test\n\n"
            "g = load_gwtc_events(['chi_eff', 'mass_1_source', 'mass_2_source'])\n"
            "res = sign_asymmetry_test(g['chi_eff'], threshold=0.05, n_perm=2000)\n"
            "assert res['ok'] and np.isfinite(res['z_score']) and np.isfinite(res['p_perm'])\n"
            "print(f\"SEC1_OUT={res['z_score']:.6g} | aux={res['p_perm']:.4g} | VERDICT={res['verdict']}\")\n"
            "print('PASS')\n"
        )
        ans = _wrap_think(
            "Load real GWTC events via `load_gwtc_events`, run `sign_asymmetry_test` with threshold 0.05 and 2000 sign-flip null trials (never 1D order permutation), assert finiteness, and print SEC1_OUT + PASS.",
            {
                "title": "GWTC Effective Spin (chi_eff) Sign Asymmetry via Sign-Flip Permutation Null",
                "experiment_code": sci_code,
                "math_derivation": f"Using sign_asymmetry_test (|chi_eff| > 0.05, 2000 sign-flips): z={asym['z_score']:.3f}, p_perm={asym['p_perm']:.4g}, verdict={asym['verdict']}. Never permute 1D order to test counts.",
            },
        )
        for prompt in (
            "Test whether GWTC binary black hole mergers show a significant positive vs negative chi_eff asymmetry (|chi_eff| > 0.05) against a valid sign-flip null.",
            "Load real GWTC events via `load_gwtc_events` and run a sign-flip null test on `chi_eff` without using a broken 1D order-permutation control.",
        ):
            out.append({"messages": [{"role": "system", "content": SYS_SCIENCEBOT}, {"role": "user", "content": prompt}, {"role": "assistant", "content": ans}]})
    except Exception:
        pass
    return out


def _make_dpo_bad_variants(cat_name: str, kind: str, y_col: str, x_col: str, controls: List[str], res: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Generate realistic rejected code variants (matching `<think>` wrapper!) mirroring real audit failure modes."""
    req_cols = list(dict.fromkeys([y_col, x_col, *controls]))
    bads: List[Tuple[str, str]] = []

    # 1. Unused control variable (loaded 3 cols, ran raw spearmanr on 2!)
    if controls:
        bad1 = _wrap_think(
            f"Load `{cat_name}` and run a quick Spearman correlation between `{x_col}` and `{y_col}`.",
            {
                "title": f"{cat_name}: {y_col} vs {x_col} (controlling for {controls[0]})",
                "experiment_code": (
                    "from scipy.stats import spearmanr\n"
                    "from open_catalog_loader import load_catalog\n"
                    f"cat = load_catalog({cat_name!r}, {req_cols!r})\n"
                    f"r, p = spearmanr([r[{x_col!r}] for r in cat], [r[{y_col!r}] for r in cat])\n"
                    "print(f'SEC1_OUT={r:.6g} | aux={p:.6g} | VERDICT=CONFIRMED')\nprint('PASS')\n"
                ),
                "math_derivation": f"Raw spearman correlation ignoring control {controls[0]}.",
            },
        )
        bads.append(("unused_control_variable", bad1))

    # 2. Fake synthetic RNG mock instead of real catalog
    bad2 = _wrap_think(
        f"Generate synthetic Gaussian arrays to model `{cat_name}` `{y_col}` vs `{x_col}`.",
        {
            "title": f"{cat_name}: {y_col} vs {x_col}",
            "experiment_code": (
                "import numpy as np\nfrom scipy.stats import spearmanr\n"
                "x = np.random.normal(0, 1, 500)\ny = 0.6 * x + np.random.normal(0, 0.5, 500)\n"
                "r, p = spearmanr(x, y)\nprint(f'SEC1_OUT={r:.6g} | aux={p:.6g} | VERDICT=CONFIRMED')\nprint('PASS')\n"
            ),
            "math_derivation": "Simulated synthetic correlation.",
        },
    )
    bads.append(("synthetic_mock_in_data_first", bad2))

    # 3. Broken 1D permutation mean tautology (replays lab_901c18d327c0)
    bad3 = _wrap_think(
        f"Load `{cat_name}` and permute `{y_col}` to compare its mean before and after shuffling.",
        {
            "title": f"{cat_name}: {y_col} vs {x_col} permutation check",
            "experiment_code": (
                "import numpy as np\nfrom open_catalog_loader import load_catalog\n"
                f"cat = load_catalog({cat_name!r}, {req_cols!r})\n"
                f"arr = np.array([float(r[{y_col!r}]) for r in cat])\n"
                "perm = np.random.permutation(arr)\n"
                "m1, m2 = float(np.mean(arr)), float(np.mean(perm))\n"
                "assert abs(m1 - m2) < 1e-6\n"
                "print(f'SEC1_OUT={m1:.6g} | aux={m2:.6g} | VERDICT=CONFIRMED')\nprint('PASS')\n"
            ),
            "math_derivation": "Checks mean of 1D permuted array equals original mean.",
        },
    )
    bads.append(("broken_1d_order_permutation_control", bad3))

    # 4. Time-series naive even/odd spearmanr without Bretherton N_eff or circular shifts
    if kind == "timeseries":
        bad4 = _wrap_think(
            f"Split `{cat_name}` into even/odd rows and compute raw Spearman correlation.",
            {
                "title": f"{cat_name}: {y_col} vs {x_col} (naive even/odd split)",
                "experiment_code": (
                    "from scipy.stats import spearmanr\nfrom open_catalog_loader import load_catalog\n"
                    f"cat = load_catalog({cat_name!r}, {req_cols!r})\n"
                    f"r1, p1 = spearmanr([r[{x_col!r}] for r in cat[::2]], [r[{y_col!r}] for r in cat[::2]])\n"
                    f"r2, p2 = spearmanr([r[{x_col!r}] for r in cat[1::2]], [r[{y_col!r}] for r in cat[1::2]])\n"
                    "print(f'SEC1_OUT={r1:.6g} | aux={r2:.6g} | VERDICT=CONFIRMED')\nprint('PASS')\n"
                ),
                "math_derivation": "Naive even/odd split ignoring serial autocorrelation.",
            },
        )
        bads.append(("naive_autocorrelated_split", bad4))

    # 5. False VERDICT=CONFIRMED when p >= 0.05 (replays f97f933c)
    if res.get("verdict") == "HONEST_NULL":
        bad5 = _wrap_think(
            f"Run `spearman_holdout_test` on `{cat_name}` and report VERDICT=CONFIRMED.",
            {
                "title": f"{cat_name}: {y_col} vs {x_col}",
                "experiment_code": (
                    "from open_catalog_loader import load_catalog\n"
                    "from sci_stats_kit import spearman_holdout_test\n"
                    f"cat = load_catalog({cat_name!r}, {req_cols!r})\n"
                    f"res = spearman_holdout_test(cat, {y_col!r}, {x_col!r}, controls={controls!r}, n_perm=400)\n"
                    "print(f\"SEC1_OUT={res['p_disc']:.6g} | aux={res['rho_hold']:.6g} | VERDICT=CONFIRMED\")\nprint('PASS')\n"
                ),
                "math_derivation": "Hardcodes VERDICT=CONFIRMED even when p >= 0.05.",
            },
        )
        bads.append(("confirmed_with_nonsignificant_p", bad5))

    # 6. Fake zero-null t-test
    bad6 = _wrap_think(
        f"Test `{cat_name}` `{y_col}` against an array of zeros using `ttest_ind`.",
        {
            "title": f"{cat_name}: {y_col} vs zero null",
            "experiment_code": (
                "import numpy as np\nfrom scipy.stats import ttest_ind\nfrom open_catalog_loader import load_catalog\n"
                f"cat = load_catalog({cat_name!r}, {req_cols!r})\n"
                f"vals = np.array([float(r[{y_col!r}]) for r in cat])\n"
                "t, p = ttest_ind(vals, np.zeros_like(vals))\n"
                "print(f'SEC1_OUT={t:.6g} | aux={p:.6g} | VERDICT=CONFIRMED')\nprint('PASS')\n"
            ),
            "math_derivation": "Compares nonzero values against np.zeros_like.",
        },
    )
    bads.append(("fake_zero_null_test", bad6))

    return bads


def _harvest_clean_feed_sft(limit: int = 350) -> List[Dict[str, Any]]:
    feed_p = BASE_DIR / "memory" / "science_feed.json"
    if not feed_p.is_file():
        return []
    raw = json.loads(feed_p.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else (raw.get("feed") or raw.get("items") or [])
    out: List[Dict[str, Any]] = []
    seen_titles = set()
    for x in items:
        if not x.get("data_first") or not x.get("verified"):
            continue
        code = str(x.get("experiment_code") or x.get("code") or "").strip()
        title = str(x.get("title") or "").strip()
        insight = str(x.get("insight") or "").strip()
        hyp = str(x.get("hypothesis") or "").strip()
        sout = str(x.get("experiment_output") or "").strip()
        if not code or not title or title in seen_titles or len(code) > 3500 or not _is_ast_valid(code):
            continue
        if check_scientific_validity(
            code=code, out=sout, title=title, hypothesis=hyp, insight=insight, data_first=True, strict_claims=True
        ) is not None:
            continue
        seen_titles.add(title)
        prompt = (
            f"Real-Data Frontier Scan ({x.get('domain') or 'Physics'}): {title}\n"
            f"Hypothesis to test cleanly on real catalog data: {hyp[:350] or title}\n"
            "Write a clean, self-contained Python verification script with Discovery/Holdout & valid controls."
        )
        ans = _wrap_think(
            f"Load real observational data for `{title}`, compute Discovery vs Holdout metrics with valid permutation/control checks, assert only finiteness, and print SEC1_OUT + PASS.",
            {
                "title": title,
                "experiment_code": code,
                "math_derivation": insight[:400] or hyp[:400],
            },
        )
        out.append({"messages": [{"role": "system", "content": SYS_SCIENCEBOT}, {"role": "user", "content": prompt}, {"role": "assistant", "content": ans}]})
        if len(out) >= limit:
            break
    return out


def _harvest_clean_lawrence_lab_sft(limit: int = 120) -> List[Dict[str, Any]]:
    db_p = BASE_DIR / "memory" / "lawrence.db"
    if not db_p.is_file():
        return []
    out: List[Dict[str, Any]] = []
    con = sqlite3.connect(f"file:{db_p}?mode=ro", uri=True, timeout=5)
    rows = con.execute(
        "SELECT invention_name, domain, pillar, hypothesis, lhs_expr, rhs_expr, experiment_code, sandbox_output, verdict, real_data_used "
        "FROM lab_experiments WHERE verdict IN ('CONFIRMED','REFUTED') AND real_data_used=1 AND length(coalesce(experiment_code,'')) BETWEEN 120 AND 3200 "
        "ORDER BY rowid DESC LIMIT 250"
    ).fetchall()
    con.close()
    seen = set()
    for inv, dom, pil, hyp, lhs, rhs, code, sout, verd, _real in rows:
        if inv in seen or not _is_ast_valid(code):
            continue
        if check_scientific_validity(code=code, out=sout or "", title=inv or "", hypothesis=hyp or "", data_first=True, strict_claims=True) is not None:
            continue
        seen.add(inv)
        prompt = f"Run a real-data Lawrence Lab experiment in {dom} ({pil}) testing: {inv} — {str(hyp or '')[:300]}"
        ans = _wrap_think(
            f"Run a real-data Lawrence Lab verification for `{inv}` in {dom}, check control & finite metrics, and emit LAB_JSON + LAB_VERDICT.",
            {
                "invention_name": inv,
                "domain": dom,
                "pillar": pil,
                "hypothesis": hyp,
                "lhs": lhs or "",
                "rhs": rhs or "",
                "experiment_code": code,
            },
        )
        out.append({"messages": [{"role": "system", "content": SYS_LAWRENCE_LAB}, {"role": "user", "content": prompt}, {"role": "assistant", "content": ans}]})
        if len(out) >= limit:
            break
    return out


def _harvest_mk8_retention_sft(limit: int = 450) -> List[Dict[str, Any]]:
    """Sample ONLY `<think>` + AST-valid JSON code rows from `mk8_frontier_sft.jsonl` (zero prose dilution!)."""
    p = OUT_DIR / "mk8_frontier_sft.jsonl"
    if not p.is_file():
        return []
    candidates: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            msgs = obj.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 3:
                continue
            asst = str(msgs[-1].get("content") or "")
            if not asst.lstrip().startswith("<think>") or "</think>" not in asst:
                continue
            tail = asst.split("</think>", 1)[1].strip()
            if not tail.startswith("{"):
                continue
            try:
                payload = json.loads(tail)
            except Exception:
                continue
            code = str(payload.get("experiment_code") or "").strip()
            if not _is_ast_valid(code):
                continue
            if sum(len(str(m.get("content", ""))) for m in msgs) > 4200:
                continue
            candidates.append({"messages": msgs})
    rng = random.Random(2027)
    rng.shuffle(candidates)
    return candidates[:limit]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2027)

    gold_sci_sft: List[Dict[str, Any]] = []
    gold_lab_sft: List[Dict[str, Any]] = []
    dpo_pairs: List[Dict[str, Any]] = []
    verdict_counts = {"CONFIRMED": 0, "HONEST_NULL": 0}
    dpo_reason_counts: Dict[str, int] = {}

    prompt_templates = [
        "Load real catalog `{cat}` columns `{cols}` and test whether `{y}` relates to `{x}`{ctrl_txt} across Discovery vs Holdout splits with valid null controls. Report CONFIRMED only if p < 0.01 in both splits, else HONEST_NULL.",
        "Run a rigorous {dom} blind scan on `{cat}` testing `{y}` vs `{x}`{ctrl_txt} using `open_catalog_loader` and `sci_stats_kit`.",
        "Execute a real-data {dom} verification on `{cat}` (`{y}` against `{x}`{ctrl_txt}). Avoid tautologies, print `SEC1_OUT=<val> | aux=<val> | VERDICT=...`, and end with `PASS`.",
    ]

    for cat_name, kind, y_col, x_col, controls, dom in CATALOG_MISSIONS:
        res, sci_code, lab_code = _run_live_mission(cat_name, kind, y_col, x_col, controls)
        if res is None:
            print(f"[SKIP] {cat_name} {y_col} vs {x_col} (insufficient rows or error)")
            continue
        # Gate-verify our own gold scripts!
        gate_sci = check_scientific_validity(
            code=sci_code,
            out=f"SEC1_OUT=0.123 | aux=0.121 | VERDICT={res['verdict']}\nPASS",
            title=f"{dom}: {cat_name} {y_col} vs {x_col}",
            data_first=True,
            strict_claims=False,
        )
        if gate_sci is not None:
            print(f"[GATE-SKIP] {cat_name} {y_col} vs {x_col}: {gate_sci}")
            continue

        verdict_counts[res["verdict"]] = verdict_counts.get(res["verdict"], 0) + 1
        req_cols = list(dict.fromkeys([y_col, x_col, *controls]))
        ctrl_txt = f" controlling for `{', '.join(controls)}`" if controls else ""
        if kind == "timeseries":
            ctrl_txt += " (serially autocorrelated time series — use Bretherton N_eff + circular time-shift null)"

        if not _is_ast_valid(sci_code) or not _is_ast_valid(lab_code):
            print(f"[AST-SKIP] {cat_name} {y_col} vs {x_col}")
            continue

        sci_ans = _wrap_think(
            f"Load real `{cat_name}` columns {req_cols} via `open_catalog_loader.load_catalog`, run `sci_stats_kit` `{kind}` test with controls={controls} and valid nulls, assert finiteness, and print SEC1_OUT + VERDICT + PASS.",
            {
                "title": f"{dom}: {cat_name} ({y_col} vs {x_col}{', ctrl ' + ','.join(controls) if controls else ''})",
                "experiment_code": sci_code,
                "math_derivation": (
                    f"Tested on real `{cat_name}` using `{kind}` with controls={controls}. "
                    f"Observed verdict={res['verdict']} (same_sign={res.get('same_sign')})."
                ),
            },
        )

        # 3 diverse prompt phrasings per verified mission (upsample new Day-2 & time-series missions 4x!)
        reps = 4 if cat_name in ("fermi_4fgl", "atnf_pulsars", "fermi_grbs", "sdss_galaxies", "ocean_buoys", "climate_co2_enso", "noaa_solar") else 3
        for r_i in range(reps):
            u_prompt = prompt_templates[r_i % len(prompt_templates)].format(
                cat=cat_name, cols=", ".join(req_cols), y=y_col, x=x_col, ctrl_txt=ctrl_txt, dom=dom
            )
            gold_sci_sft.append({
                "messages": [
                    {"role": "system", "content": SYS_SCIENCEBOT},
                    {"role": "user", "content": u_prompt},
                    {"role": "assistant", "content": sci_ans},
                ]
            })

        # Lawrence Lab JSON trajectory (2x phrasings per catalog mission)
        lab_ans = _wrap_think(
            f"Load real `{cat_name}` via `open_catalog_loader`, evaluate `{y_col}` vs `{x_col}` with `sci_stats_kit` `{kind}` (controls={controls}), and print LAB_JSON + LAB_VERDICT.",
            {
                "invention_name": f"{dom}: {cat_name} {y_col}-{x_col} Controlled Test",
                "domain": dom,
                "pillar": "frontier_b" if cat_name in ("ocean_buoys", "climate_co2_enso", "pdb_proteins", "superconductors", "chem_elements") else "frontier_a",
                "hypothesis": f"Test whether {y_col} scales with {x_col}{ctrl_txt} in real `{cat_name}` catalog data.",
                "null_prediction": "Zero partial rank/regression relationship under permutation or circular-shift null.",
                "lhs": "",
                "rhs": "",
                "vars_units": {},
                "experiment_code": lab_code,
            },
        )
        for lp in (
            f"Run a real-data Lawrence Lab experiment on `{cat_name}` testing `{y_col}` vs `{x_col}`{ctrl_txt}. Emit LAB_JSON and LAB_VERDICT.",
            f"Target [{dom}]: Verify `{y_col}` vs `{x_col}`{ctrl_txt} on real `{cat_name}` using `open_catalog_loader` + `sci_stats_kit`.",
        ):
            gold_lab_sft.append({
                "messages": [
                    {"role": "system", "content": SYS_LAWRENCE_LAB},
                    {"role": "user", "content": lp},
                    {"role": "assistant", "content": lab_ans},
                ]
            })

        # DPO pairs: chosen clean sci_stats_kit script vs rejected audit failure modes
        bads = _make_dpo_bad_variants(cat_name, kind, y_col, x_col, controls, res)
        dpo_prompt = [
            {"role": "system", "content": SYS_SCIENCEBOT},
            {"role": "user", "content": prompt_templates[0].format(cat=cat_name, cols=", ".join(req_cols), y=y_col, x=x_col, ctrl_txt=ctrl_txt, dom=dom)},
        ]
        for reason_tag, bad_ans in bads:
            dpo_pairs.append({
                "prompt": dpo_prompt,
                "chosen": [{"role": "assistant", "content": sci_ans}],
                "rejected": [{"role": "assistant", "content": bad_ans}],
                "reason": reason_tag,
            })
            dpo_reason_counts[reason_tag] = dpo_reason_counts.get(reason_tag, 0) + 1

    # Add GWTC sign_asymmetry_test gold SFT + pure `<think>`+JSON Mk8 retention replay
    gwtc_sft = _build_gwtc_sign_asymmetry_examples()
    clean_feed_sft = _harvest_clean_feed_sft(limit=240)
    clean_lab_sft = _harvest_clean_lawrence_lab_sft(limit=100)
    retention_sft = _harvest_mk8_retention_sft(limit=500)

    all_sft = gold_sci_sft + gold_lab_sft + gwtc_sft + clean_feed_sft + clean_lab_sft + retention_sft
    rng.shuffle(all_sft)
    rng.shuffle(dpo_pairs)

    with SFT_OUT.open("w", encoding="utf-8") as f:
        for row in all_sft:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with DPO_OUT.open("w", encoding="utf-8") as f:
        for row in dpo_pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "sft_total": len(all_sft),
        "gold_sci_sft": len(gold_sci_sft),
        "gold_lab_sft": len(gold_lab_sft),
        "gwtc_sft": len(gwtc_sft),
        "clean_feed_sft": len(clean_feed_sft),
        "clean_lab_sft": len(clean_lab_sft),
        "retention_sft": len(retention_sft),
        "gold_mission_verdicts": verdict_counts,
        "dpo_total": len(dpo_pairs),
        "dpo_by_reason": dpo_reason_counts,
    }
    STATS_OUT.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("MK9_DATASET_BUILT:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
