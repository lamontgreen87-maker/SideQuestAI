"""Tests for scientific_validity_gate.py replaying real audited failure modes and genuine passing scripts."""
import moltbook_bridge as mb
from scientific_validity_gate import check_scientific_validity
from sharded_science import detect_empirical_integrity_issue


def test_rejects_circular_gaia_subgroup_tautology():
    code = """
import numpy as np
from scipy.stats import ks_2samp
from open_catalog_loader import load_catalog
cat = load_catalog('gaia_stars', ['mh_gspphot', 'teff_gspphot'])
mh = cat['mh_gspphot']
teef = cat['teff_gspphot']
metal_poor_cool = (mh < -1.0) & (teef < 5000)
baseline_pop = ~metal_poor_cool
ks_stat, p_val = ks_2samp(mh[baseline_pop], mh[metal_poor_cool])
print(f"SEC2_OUT={p_val:.6g} | aux=PASS")
"""
    err = check_scientific_validity(
        code=code,
        out="SEC2_OUT=4.37503e-126 | aux=PASS",
        title="Gaia DR3 Metal-Poor Cool Stars Exhibit Anomalous v_tan_kms Outliers",
        hypothesis="Metal-poor cool stars exhibit v_tan_kms outliers beyond 5 sigma.",
        data_first=True,
    )
    assert err is not None and "circular_subgroup_test" in err
    assert detect_empirical_integrity_issue(code, "SEC2_OUT=4.37503e-126 | aux=PASS", obs_probe="gaia") is not None


def test_rejects_synthetic_exoplanet_and_zeros_like_null():
    code = """
import numpy as np
from scipy.stats import ttest_ind
obs_temp = np.random.uniform(200, 500, size=1140)
residuals_alpha = [abs(obs_temp - obs_temp * (1 - a)).mean() for a in np.linspace(0.1, 0.5, 10)]
_, p_val = ttest_ind(np.array(residuals_alpha), np.zeros_like(residuals_alpha))
print(f"SEC3_OUT={residuals_alpha[0]:.6g} | aux={p_val:.6g}")
"""
    err = check_scientific_validity(
        code=code,
        out="SEC3_OUT=35.2093 | aux=1.4116e-06",
        title="Radiative Equilibrium Temperature Residual Sensitivity to Albedo Assumptions",
        hypothesis="Residuals across n=1140 exoplanets scale linearly with albedo.",
        data_first=False,
    )
    assert err is not None and "fake_zero_null_test" in err
    assert mb._is_clean_for_public({
        "title": "Radiative Equilibrium Temperature Residual Sensitivity to Albedo Assumptions",
        "hypothesis": "Residuals across n=1140 exoplanets scale linearly with albedo.",
        "insight": "Residuals scale linearly with albedo variation across 1140 exoplanets with high significance.",
        "experiment_code": code,
        "experiment_output": "SEC3_OUT=35.2093 | aux=1.4116e-06",
    }) is False


def test_rejects_uncomputed_claimed_control_and_permutation_null():
    code = """
from scipy.stats import spearmanr
from open_catalog_loader import load_catalog
cat = load_catalog('superconductors', ['critical_temp', 'wtd_mean_thermal_conductivity'])
xd, yd = cat['discovery']['critical_temp'], cat['discovery']['wtd_mean_thermal_conductivity']
r1, p1 = spearmanr(xd, yd)
cat2 = load_catalog('superconductors', ['critical_temp', 'number_of_elements'])
r2, p2 = spearmanr(cat2['discovery']['critical_temp'], cat2['discovery']['number_of_elements'])
print(f"SEC1_OUT={r1:.6g} | aux={p1:.6g}")
"""
    err = check_scientific_validity(
        code=code,
        out="SEC1_OUT=0.390351 | aux=1.7894e-97",
        title="UCI SuperCon Critical Temp vs Thermal Conductivity (Partial Residuals)",
        hypothesis="Thermal conductivity correlates positively with critical temp after partialing out number_of_elements, exceeding 200 permutation nulls at p < 0.01.",
        data_first=True,
    )
    assert err is not None and "uncomputed_claimed_control" in err


def test_rejects_unphysical_hubble_constant_and_broken_holdout():
    h_err = check_scientific_validity(
        code="from open_catalog_loader import load_catalog\ncat = load_catalog('pantheon_sne', ['zhd', 'mu_sh0es'])\nn = len(cat['discovery']['zhd'])\nprint(f'SEC1_OUT=5.16345e+06 | aux={n}')",
        out="SEC1_OUT=5.16345e+06 | aux=100",
        title="Pantheon+ SNe Local Hubble Flow Fit",
        hypothesis="Weighted least-squares fit yields local Hubble constant H0 ≈ 73.4 km/s/Mpc.",
        data_first=True,
    )
    assert h_err is not None and "unphysical_hubble_constant" in h_err

    b_err = check_scientific_validity(
        code="import numpy as np\neven_mask = np.isfinite(xd) & np.isfinite(yd)\nx_odd = xd[~even_mask]\nprint('SEC2_OUT=133 | aux=0')",
        out="SEC2_OUT=133 | aux=0",
        title="NOAA Solar Cycle Scan",
        hypothesis="Solar cycle correlation holds in holdout.",
        data_first=True,
    )
    assert b_err is not None and "broken_holdout_split" in b_err


def test_accepts_genuine_partial_residual_with_permutation_null_and_independent_outcome():
    # 1. Valid partial residual + 200 permutations on real UCI SuperCon
    good_supercon = """
import numpy as np
from scipy.stats import spearmanr
from open_catalog_loader import load_catalog
cat = load_catalog('superconductors', ['critical_temp', 'wtd_mean_thermal_conductivity', 'number_of_elements'])
x = cat['discovery']['wtd_mean_thermal_conductivity']
y = cat['discovery']['critical_temp']
z = cat['discovery']['number_of_elements']
A = np.column_stack([np.ones_like(z), z])
rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
obs_r, _ = spearmanr(rx, ry)
rng = np.random.default_rng(42)
nulls = [spearmanr(rng.permutation(rx), ry)[0] for _ in range(200)]
p_perm = (np.sum(np.abs(nulls) >= abs(obs_r)) + 1) / 201.0
print(f"SEC1_OUT={obs_r:.6g} | aux={p_perm:.6g}")
"""
    assert check_scientific_validity(
        code=good_supercon,
        out="SEC1_OUT=0.2415 | aux=0.004975",
        title="UCI SuperCon Critical Temp vs Thermal Conductivity (Partial Residuals)",
        hypothesis="Thermal conductivity correlates with critical temp after partialing out number_of_elements, exceeding 200 permutation nulls at p < 0.01.",
        data_first=True,
    ) is None

    # 2. Valid Gaia test comparing independent outcome v_tan_kms across mh/teff subgroup
    good_gaia = """
from scipy.stats import ks_2samp
from open_catalog_loader import load_catalog
cat = load_catalog('gaia_stars', ['mh_gspphot', 'teff_gspphot', 'v_tan_kms'])
mh = cat['discovery']['mh_gspphot']
teff = cat['discovery']['teff_gspphot']
vtan = cat['discovery']['v_tan_kms']
mask = (mh < -1.0) & (teff < 5000)
ks_stat, p_val = ks_2samp(vtan[~mask], vtan[mask])
print(f"SEC1_OUT={ks_stat:.6g} | aux={p_val:.6g}")
"""
    assert check_scientific_validity(
        code=good_gaia,
        out="SEC1_OUT=0.312 | aux=1.2e-05",
        title="Gaia DR3 Metal-Poor Cool Stars v_tan_kms Distribution",
        hypothesis="Metal-poor cool stars exhibit higher tangential velocities v_tan_kms than baseline stars in Gaia DR3.",
        data_first=True,
    ) is None


def test_rejects_hardcoded_aux_broken_corrcoef_and_duplicate_sections():
    # 1. Hardcoded aux=-0.874 (replays 29bb50f6)
    c1 = """
from scipy.stats import spearmanr
from open_catalog_loader import load_catalog
cat = load_catalog('gaia_stars', ['radial_velocity', 'v_tan_kms'])
r = spearmanr(cat['discovery']['radial_velocity'], cat['discovery']['v_tan_kms'])[0]
print(f"SEC2_OUT={r:.6g} | aux=-0.874")
"""
    e1 = check_scientific_validity(code=c1, out="SEC2_OUT=0.0248 | aux=-0.874", title="Gaia Scan", data_first=True)
    assert e1 is not None and "hardcoded_aux_literal" in e1

    # 2. Broken np.corrcoef([x, y], rowvar=False) (replays 00f62815)
    c2 = """
import numpy as np
from open_catalog_loader import load_catalog
cat = load_catalog('chime_frb', ['dm_fitb', 'width_fitb'])
d = cat['discovery']
r = np.corrcoef([d['dm_fitb'], d['width_fitb']], rowvar=False)[0][1]
print(f"SEC1_OUT={r:.6g} | aux=PASS")
"""
    e2 = check_scientific_validity(code=c2, out="SEC1_OUT=1 | aux=PASS", title="CHIME FRB", data_first=True)
    assert e2 is not None and "broken_corrcoef_rowvar_false" in e2

    # 3. Duplicate Section-1 and Section-2 (replays f996daaf & 03805ad7)
    c3 = """
import numpy as np
from open_catalog_loader import load_gwtc_events
def run_section_1():
    gw = load_gwtc_events(['mass_1_source', 'mass_2_source'])
    nu = [m1 * m2 / (abs(m1 + m2) ** 2) for m1, m2 in zip(gw['mass_1_source'], gw['mass_2_source'])]
    print(f"SEC1_OUT={np.mean(nu):.6g} | aux=PASS")
def run_section_2():
    gw = load_gwtc_events(['mass_1_source', 'mass_2_source'])
    nu = [m1 * m2 / (abs(m1 + m2) ** 2) for m1, m2 in zip(gw['mass_1_source'], gw['mass_2_source'])]
    print(f"SEC2_OUT={np.mean(nu):.6g} | aux=PASS")
"""
    e3 = check_scientific_validity(code=c3, out="SEC1_OUT=0.233 | SEC2_OUT=0.233", title="GWTC", data_first=True)
    assert e3 is not None and "duplicate_section_computation" in e3

    # 4. Valid distinct sections (discovery vs holdout!) MUST PASS
    c_ok = """
from scipy.stats import spearmanr
from open_catalog_loader import load_catalog
def run_section_1():
    cat = load_catalog('gaia_stars', ['radial_velocity', 'v_tan_kms'])
    r, p = spearmanr(cat['discovery']['radial_velocity'], cat['discovery']['v_tan_kms'])
    print(f"SEC1_OUT={r:.6g} | aux={p:.6g}")
def run_section_2():
    cat = load_catalog('gaia_stars', ['radial_velocity', 'v_tan_kms'])
    r, p = spearmanr(cat['holdout']['radial_velocity'], cat['holdout']['v_tan_kms'])
    print(f"SEC2_OUT={r:.6g} | aux={p:.6g}")
"""
    assert check_scientific_validity(code=c_ok, out="SEC1_OUT=0.21 | aux=0.001", title="Gaia Split", data_first=True) is None


def test_rejects_missing_claimed_columns_and_indirect_zero_null():
    # 1. Claims n_over_z and binding_per_a_kev, loads ['z', 'n'] instead (replays accf84a7)
    c_iso = """
from scipy.stats import spearmanr
from open_catalog_loader import load_catalog
cat = load_catalog('iaea_nuclides', ['z', 'n'])
r, p = spearmanr(cat['discovery']['z'], cat['discovery']['n'])
print(f"SEC1_OUT={r:.6g} | aux={p:.6g}")
"""
    e_iso = check_scientific_validity(
        code=c_iso,
        out="SEC1_OUT=0.968 | aux=0",
        title="Positive Correlation Between n_over_z and binding_per_a_kev Across Isotopes",
        hypothesis="The ratio n_over_z is positively correlated with binding_per_a_kev across isotopes.",
        data_first=True,
    )
    assert e_iso is not None and "claimed_columns_missing_from_code" in e_iso

    # 2. Claims mu_sh0es, loads ['zhd', 'zhel'] instead (replays 99c23124)
    c_sne = """
import numpy as np
from open_catalog_loader import load_catalog
cat = load_catalog('pantheon_sne', ['zhd', 'zhel'])
r = float(np.corrcoef(cat['discovery']['zhd'], cat['discovery']['zhel'])[0][1])
print(f"SEC2_OUT={r:.6g} | aux=ok")
"""
    e_sne = check_scientific_validity(
        code=c_sne,
        out="SEC2_OUT=0.999992 | aux=ok",
        title="Pantheon+ SNe Local Hubble Flow Fit Confirms Valid zhd vs mu_sh0es Slope",
        hypothesis="The slope of zhd vs mu_sh0es matches 5*log10(c/H0)+25.",
        data_first=True,
    )
    assert e_sne is not None and ("claimed_columns_missing_from_code" in e_sne or "definitional_catalog_tautology" in e_sne)

    # 3. Indirect zero-null variable assignment (replays 569a29b7)
    c_ind = """
import numpy as np
from scipy.stats import ttest_ind
obsc_flux = 1e-7 * (1.0 + 0.2 * np.random.randn(100))
null_null = np.zeros_like(obsc_flux)
t_stat, p_val = ttest_ind(obsc_flux, null_null)
print(f"SEC3_OUT={t_stat:.6g} | aux={p_val:.6g}")
"""
    e_ind = check_scientific_validity(
        code=c_ind,
        out="SEC3_OUT=11.46 | aux=1e-23",
        title="High-Energy Neutrino Fluxes in Starburst Galaxies",
        data_first=False,
    )
    assert e_ind is not None and "fake_zero_null_test" in e_ind


def test_rejects_unused_catalog_load_00596_hubble_and_chime_dm_tautology():
    # Replays 4153d19e: unused load_gwtc_events + duplicate sections + 1000x unit-bug H0=0.0595784
    c_gwtc = """
from open_catalog_loader import load_gwtc_events
def run_section_1():
    import numpy as np
    from open_catalog_loader import load_gwtc_events
    g = load_gwtc_events(['mass_1_source'])
    h0 = 299792458.0 / (5031.9 * 1e6)
    print(f"SEC1_OUT={h0:.6g} | aux=PASS")
def run_section_2():
    import numpy as np
    gwtc_data = load_gwtc_events(['mass_1_source'])
    h0 = 299792458.0 / (5031.9 * 1e6)
    print(f"SEC2_OUT={h0:.6g} | aux=PASS")
"""
    e_gwtc = check_scientific_validity(
        code=c_gwtc,
        out="SEC1_OUT=0.0595784 | aux=PASS\nSEC2_OUT=0.0595784 | aux=PASS",
        title="GWTC Slice #3: Standard Siren d_L/z Scaling",
        hypothesis="The mean d_L/z of 5031.9 Mpc implies an inferred H0 ~ 72 km/s/Mpc.",
        data_first=True,
    )
    assert e_gwtc is not None and ("unused_catalog_load" in e_gwtc or "unphysical_hubble_constant" in e_gwtc)

    # Also test unphysical H0=0.0596 even when catalog IS used
    e_h0_low = check_scientific_validity(
        code="from open_catalog_loader import load_gwtc_events\ng = load_gwtc_events(['redshift'])\nn = len(g['redshift'])\nh0 = 299792458.0 / (float(g['redshift'].mean()) * 1e9)\nprint(f'SEC1_OUT={h0:.6g} | aux={n}')",
        out="SEC1_OUT=0.0595784 | aux=90",
        title="GWTC Slice #3: Standard Siren d_L/z Scaling",
        hypothesis="Implies H0 ~ 72 km/s/Mpc.",
        data_first=True,
    )
    assert e_h0_low is not None and "unphysical_hubble_constant" in e_h0_low

    # Replays a2d45e31: CHIME dm_fitb vs dm_exc_ne2001 definitional tautology + plural permutation nulls uncomputed
    c_frb = """
from scipy.stats import spearmanr
from open_catalog_loader import load_catalog
cat = load_catalog('chime_frb', ['dm_fitb', 'dm_exc_ne2001'])
r1 = spearmanr(cat['discovery']['dm_fitb'], cat['discovery']['dm_exc_ne2001'])[0]
r2 = spearmanr(cat['holdout']['dm_fitb'], cat['holdout']['dm_exc_ne2001'])[0]
print(f"SEC1_OUT={r1:.6g} | aux={r2:.6g}")
"""
    e_frb = check_scientific_validity(
        code=c_frb,
        out="SEC1_OUT=0.961974 | aux=0.973274",
        title="Spearman Rank Correlation Between DM Fit and Excursion Model Correction",
        hypothesis="Spearman correlation between dm_fitb and dm_exc_ne2001 outperforms >=200 permutation nulls at p < 0.01.",
        data_first=True,
    )
    assert e_frb is not None and "definitional_catalog_tautology" in e_frb

    # Test plural 'permutation nulls' specifically on non-tautological columns
    c_noperm = """
from scipy.stats import spearmanr
from open_catalog_loader import load_catalog
cat = load_catalog('chime_frb', ['dm_fitb', 'width_fitb'])
r1, p1 = spearmanr(cat['discovery']['dm_fitb'], cat['discovery']['width_fitb'])
print(f"SEC1_OUT={r1:.6g} | aux={p1:.6g}")
"""
    e_noperm = check_scientific_validity(
        code=c_noperm,
        out="SEC1_OUT=0.31 | aux=0.002",
        title="CHIME FRB Dispersion vs Pulse Width",
        hypothesis="Correlation between dm_fitb and width_fitb outperforms >=200 permutation nulls at p < 0.01.",
        data_first=True,
    )
    assert e_noperm is not None and "uncomputed_claimed_permutation_null" in e_noperm


def test_rejects_star_vs_planet_sign_flip_fake_holdout_backtick_col_and_fireball_tautology():
    # 1. Replays 1a76c6de: Host-star scaling title/hyp loading planet columns pl_rade/pl_bmasse
    c_star = """
import numpy as np
from open_catalog_loader import load_catalog
cat = load_catalog('exoplanets', ['pl_rade', 'pl_bmasse'])
xd, yd = cat['discovery']['pl_rade'], cat['discovery']['pl_bmasse']
a, r = float(np.mean(xd)), float(np.mean(yd))
print(f"SEC2_OUT={a:.3f} | aux={r:.3f}")
"""
    e_star = check_scientific_validity(
        code=c_star,
        out="SEC2_OUT=2.346 | aux=0.921",
        title="Main-Sequence Host Star Mass-Radius-Luminosity Scaling",
        hypothesis="The observed radius-mass scaling relation for main-sequence exoplanet hosts (R_star ~ M_star^alpha) deviates from null.",
        data_first=True,
    )
    assert e_star is not None and "star_vs_planet_column_mismatch" in e_star

    # 2. Replays 9c6f455b: Sign flip ("Increases / positively correlates" vs r = -0.7385) + duplicate discovery in holdout claim
    c_sup = """
from scipy.stats import spearmanr
from open_catalog_loader import load_catalog
def run_section_1():
    cat = load_catalog('superconductors', ['critical_temp', 'wtd_mean_valence'])
    r, p = spearmanr(cat['discovery']['critical_temp'], cat['discovery']['wtd_mean_valence'])
    print(f"SEC1_OUT={r:.6g} | aux={p:.6g}")
def run_section_2():
    cat = load_catalog('superconductors', ['critical_temp', 'wtd_mean_valence'])
    r, p = spearmanr(cat['discovery']['critical_temp'], cat['discovery']['wtd_mean_valence'])
    h = cat['holdout']['critical_temp']
    print(f"SEC2_OUT={r:.6g} | aux={p:.6g}")
"""
    e_sup = check_scientific_validity(
        code=c_sup,
        out="SEC1_OUT=-0.738475 | aux=0\nSEC2_OUT=-0.738475 | aux=0",
        title="Critical Temperature Increases with Weighted Mean Valence in Superconductors (Holdout Replication)",
        hypothesis="The weighted mean valence positively correlates with critical temperature.",
        data_first=True,
    )
    assert e_sup is not None and ("sign_contradiction_with_claim" in e_sup or "duplicate_discovery_instead_of_holdout" in e_sup)

    # 3. Replays c7e72ba7: Backticked `delta_r` & permutation-null claimed, never loaded/computed
    c_cern = """
from scipy.stats import spearmanr
from open_catalog_loader import load_catalog
cat = load_catalog('cern_dimuon', ['invariant_mass_gev', 'dimuon_pt_gev'])
r, p = spearmanr(cat['discovery']['invariant_mass_gev'], cat['discovery']['dimuon_pt_gev'])
print(f"SEC1_OUT={r:.6g} | aux={p:.6g}")
"""
    e_cern = check_scientific_validity(
        code=c_cern,
        out="SEC1_OUT=-0.2549 | aux=8.1e-63",
        title="Spearman Correlation Between Angular Separation and Invariant Mass in CERN Dimuon Collisions",
        hypothesis="The Spearman correlation between `delta_r` and `invariant_mass_gev` is stronger than its permutation-null baseline.",
        data_first=True,
    )
    assert e_cern is not None and ("uncomputed_claimed_permutation_null" in e_cern or "claimed_columns_missing_from_code" in e_cern)

    # 4. Replays 10919f8f/400c2891/a7ccb772: NASA Fireball energy_1e10j vs impact_e_kt definitional tautology
    c_fb = """
from scipy.stats import spearmanr
from open_catalog_loader import load_catalog
cat = load_catalog('nasa_fireballs', ['energy_1e10j', 'impact_e_kt'])
r, p = spearmanr(cat['discovery']['energy_1e10j'], cat['discovery']['impact_e_kt'])
print(f"SEC1_OUT={r:.6g} | aux={p:.6g}")
"""
    e_fb = check_scientific_validity(
        code=c_fb,
        out="SEC1_OUT=0.999771 | aux=0",
        title="Spearman Rank Correlation Between Energy & Yield in Fireball Data",
        hypothesis="Correlation between energy_1e10j and impact_e_kt exceeds zero.",
        data_first=True,
    )
    assert e_fb is not None and "definitional_catalog_tautology" in e_fb


def test_rejects_null_pvalue_confirmed_two_col_control_sec_out_dup_and_random_vs_random():
    # 1. Replays d8cf0871: VERDICT=CONFIRMED with p=0.648 on p < 0.01 claim
    c_sdss = """
from scipy.stats import linregress, pearsonr
from open_catalog_loader import load_catalog
cat = load_catalog('smbh_quasars', ['g_minus_i', 'log_edd_ratio', 'z'])
_h = cat['holdout']['g_minus_i']
slope, intercept, r_val_d, p_val_d, _ = linregress(cat['discovery']['g_minus_i'], cat['discovery']['log_edd_ratio'])
print(f"SEC1_OUT={r_val_d:.6g} | aux={p_val_d:.6g}")
print(f"VERDICT=CONFIRMED | rho_d={r_val_d:.6f} (p={p_val_d:.4e})")
"""
    e_sdss = check_scientific_validity(
        code=c_sdss,
        out="SEC1_OUT=-0.009135 | aux=0.647993\nVERDICT=CONFIRMED | rho_d=-0.009135 (p=6.4799e-01)",
        title="SDSS DR7 Quasar SMBH Scan",
        hypothesis="The observed color index correlates significantly with log_edd_ratio at p < 0.01 across discovery and holdout.",
        data_first=True,
    )
    assert e_sdss is not None and "null_pvalue_contradicts_significance_claim" in e_sdss

    # 2. Replays dcb651f3: 'accounting for number of protein chains' while loading only 2 columns
    c_pdb = """
from scipy.stats import linregress
from open_catalog_loader import load_catalog
cat = load_catalog('pdb_proteins', ['mw_kda', 'resolution_a'])
s, i, r, p, _ = linregress(cat['discovery']['mw_kda'], cat['discovery']['resolution_a'])
print(f"SEC1_OUT={s:.6g} | aux={r:.6g}")
"""
    e_pdb = check_scientific_validity(
        code=c_pdb,
        out="SEC1_OUT=0.000195 | aux=0.1977",
        title="Molecular Weight vs Structural Resolution in Protein Data Bank",
        hypothesis="Molecular weight (mw_kda) scales positively with structural resolution (resolution_a), even after accounting for the number of protein chains.",
        data_first=True,
    )
    assert e_pdb is not None and "uncomputed_claimed_control" in e_pdb

    # 3. Replays ab1244b0: SEC_OUT == SEC2_OUT identical discovery value under holdout claim
    c_buoy = """
import numpy as np
from open_catalog_loader import load_catalog
cat = load_catalog('ocean_buoys', ['wind_ms', 'wave_steepness'])
k, c = np.polyfit(cat['discovery']['wind_ms'], cat['discovery']['wave_steepness'], 1)
h = cat['holdout']['wind_ms']
print(f"SEC_OUT={k:.6g}, baseline={c:.6g}")
print(f"SEC2_OUT={k:.6g} | aux={c:.6g}")
"""
    e_buoy = check_scientific_validity(
        code=c_buoy,
        out="SEC_OUT=0.00224948, baseline=0.0013438\nSEC2_OUT=0.00224948 | aux=0.0013438",
        title="Wind Speed vs Wave Steepness Scaling in Offshore Buoy Data",
        hypothesis="Linear regression of wind_ms against wave_steepness holds across both discovery/holdout splits.",
        data_first=True,
    )
    assert e_buoy is not None and "duplicate_discovery_instead_of_holdout" in e_buoy

    # 4. Replays 02d03cd1: 'permuted residuals' uncomputed + p=0.708 null contradiction
    c_gaia = """
from scipy import stats
from open_catalog_loader import load_catalog
cat = load_catalog('gaia_stars', ['parallax_mas', 'abs_mg'])
r, p_val_d = stats.spearmanr(cat['discovery']['parallax_mas'], cat['discovery']['abs_mg'])
print(f"SEC1_OUT={r:.6g} | aux={p_val_d:.6g}")
"""
    e_gaia = check_scientific_validity(
        code=c_gaia,
        out="SEC1_OUT=0.0168 | aux=0.7077",
        title="ESA Gaia DR3 Stellar Kinematics & HR-Diagram Scan",
        hypothesis="The Spearman correlation between parallax_mas and abs_mg will be significantly different from zero compared to a null distribution of permuted residuals.",
        data_first=True,
    )
    assert e_gaia is not None and ("uncomputed_claimed_permutation_null" in e_gaia or "null_pvalue_contradicts_significance_claim" in e_gaia)

    # 5. Replays 17a60420: pure random-vs-random ttest_ind(np.random.rand(10), np.random.rand(10))
    c_rng = """
import numpy as np
from scipy.stats import ttest_ind
g1 = np.random.rand(10)
g2 = np.random.rand(10)
t, p_value = ttest_ind(g1, g2)
print(f"SEC1_OUT={t:.6g} | aux={p_value:.6g}")
"""
    e_rng = check_scientific_validity(
        code=c_rng,
        out="SEC1_OUT=-0.348 | aux=0.731",
        title="Fusion of Molecular Experts",
        hypothesis="Coupled LLMs outperform individual models by 20%.",
        data_first=False,
    )
    assert e_rng is not None and "fake_random_vs_random_test" in e_rng


def test_rejects_hardcoded_toy_ttest_and_deviates_significantly_null_p():
    # 1. Replays 2c9e2f7d: hardcoded 3-element list [0.8, 0.75, 0.9] with ttest_1samp & p=0.742
    c_gwtc_toy = """
from scipy import stats
observed_radiated_mass_fraction = [0.8, 0.75, 0.9]
t_statistic, p_value = stats.ttest_1samp(observed_radiated_mass_fraction, 0.8)
print(f"SEC2_OUT={t_statistic:.6g} | aux={p_value:.6g}")
"""
    e1 = check_scientific_validity(
        code=c_gwtc_toy,
        out="SEC2_OUT=0.377964 | aux=0.741801",
        title="Quantitative Ringdown Consistency Test for GWTC Black Hole Mergers",
        hypothesis="Observed radiated mass fraction deviates significantly from theoretical prediction at 95% confidence.",
        data_first=False,
    )
    assert e1 is not None and "hardcoded_toy_stat_test" in e1

    # 2. Replays fd423ec6: hardcoded nested list [[10.5, 11.8], [9.7, 13.4]] with ttest_ind
    c_bd = """
from scipy import stats
delta_t_depth = [[10.5, 11.8], [9.7, 13.4]]
t_stat, p_val = stats.ttest_ind(delta_t_depth[0], delta_t_depth[1])
print(f"SEC2_OUT={t_stat:.6g} | aux={p_val:.6g}")
"""
    e2 = check_scientific_validity(
        code=c_bd,
        out="SEC2_OUT=-0.203991 | aux=0.857234",
        title="Pair of Transiting Brown Dwarfs on Eccentric 100-Day Orbits",
        hypothesis="Observed transit depth variation will exceed the null baseline by at least 5%.",
        data_first=False,
    )
    assert e2 is not None and "hardcoded_toy_stat_test" in e2

    # 3. Real loaded arrays with 'deviates significantly at 95% confidence' but p=0.742 -> null_pvalue_contradicts_significance_claim
    c_real_null = """
from scipy import stats
from open_catalog_loader import load_gwtc_events
gw = load_gwtc_events(['mass_1_source'])
t_statistic, p_value = stats.ttest_1samp(gw['mass_1_source'], 30.0)
print(f"SEC2_OUT={t_statistic:.6g} | aux={p_value:.6g}")
"""
    e3 = check_scientific_validity(
        code=c_real_null,
        out="SEC2_OUT=0.377964 | aux=0.741801",
        title="GWTC Black Hole Mass Test",
        hypothesis="Observed mass deviates significantly from theoretical prediction at 95% confidence.",
        data_first=True,
    )
    assert e3 is not None and "null_pvalue_contradicts_significance_claim" in e3


def test_blocks_unused_control_self_subtraction_and_1d_order_perm():
    # 1. Replays b8f82b12: loads n_over_z in load_catalog but never uses it
    c_unused = """
import scipy.stats
from open_catalog_loader import load_catalog
cat = load_catalog('iaea_nuclides', ['z', 'n_over_z', 'charge_radius_fm'])
xd, yd = cat['discovery']['z'], cat['discovery']['charge_radius_fm']
slope, _, _, p, _ = scipy.stats.linregress(xd, yd)
print(f"SEC1_OUT={slope:.6g} | aux={p:.6g}")
"""
    e1 = check_scientific_validity(
        code=c_unused,
        out="SEC1_OUT=0.0342447 | aux=0.000000",
        title="Charge Radius Scales with Atomic Number Raised to 1/3, Adjusted by Neutron-to-Proton Ratio",
        hypothesis="Charge radius scales linearly with atomic number raised to 1/3, adjusted for neutron-to-proton ratio.",
        data_first=True,
    )
    assert e1 is not None and "unused_control_variable" in e1

    # 2. Clean sci_stats_kit version using all 3 columns -> PASSES
    c_clean = """
from open_catalog_loader import load_catalog
from sci_stats_kit import partial_ols_test
cat = load_catalog('iaea_nuclides', ['z', 'n_over_z', 'charge_radius_fm'])
res = partial_ols_test(cat, 'charge_radius_fm', 'z', controls=['n_over_z'], x_transform='cbrt', n_perm=400)
print(f"SEC1_OUT={res['beta_disc']:.6g} | p_hold={res['p_hold']:.3e} | VERDICT={res['verdict']}")
"""
    e_ok = check_scientific_validity(
        code=c_clean,
        out="SEC1_OUT=1.18 | p_hold=1.0e-20 | VERDICT=CONFIRMED",
        title="Charge Radius Scales with Atomic Number Raised to 1/3, Adjusted by Neutron-to-Proton Ratio",
        hypothesis="Charge radius scales linearly with atomic number raised to 1/3, adjusted for neutron-to-proton ratio.",
        data_first=True,
    )
    assert e_ok is None

    # 3. Replays lab_0ee6fb16132a: self-subtraction tautology X - X
    c_sub = """
m1, m2 = 85.0, 66.0
res = abs((m1 * m2) ** (3 / 5) * (m1 + m2) ** (1 / 5) - (m1 * m2) ** (3 / 5) * (m1 + m2) ** (1 / 5))
print(f"SEC1_OUT={res:.6g}")
"""
    e2 = check_scientific_validity(code=c_sub, out="SEC1_OUT=0")
    assert e2 is not None and "self_subtraction_tautology" in e2

    # 4. Replays lab_2d133de62282: 1D order-permutation control on threshold counts
    c_perm1d = """
import numpy as np
from open_catalog_loader import load_gwtc_events
g = load_gwtc_events(['chi_eff'])
chi_eff = g['chi_eff']
rng = np.random.default_rng(42)
for _ in range(100):
    perm = rng.permutation(chi_eff)
    na = int(np.sum(perm > 0.05))
    nb = int(np.sum(perm < -0.05))
print(f"SEC1_OUT={na - nb}")
"""
    e3 = check_scientific_validity(code=c_perm1d, out="SEC1_OUT=90")
    assert e3 is not None and "broken_1d_order_permutation_control" in e3


def test_blocks_out_of_bounds_pvalue_and_assert_only_duplicate_sections():
    # 1. Replays de9b6748: impossible p_val=2.8e+07 in conclusion/stdout
    e_pv = check_scientific_validity(
        code="x = 1\nprint(x)",
        out="SEC1_OUT=3.73e+07 | aux=2.82e+07",
        insight="VERDICT=CONFIRMED | N=5800, effect_size=3.7e+07, p_val=2.8e+07",
    )
    assert e_pv is not None and "invalid_pvalue_out_of_bounds" in e_pv

    # 2. Replays bffd3b0e: identical Section-1 & Section-2 differing only by `assert np.isfinite(...)`
    c_dup = """
import numpy as np
def run_section_1():
    x = np.mean([1.0, 2.0, 3.0])
    assert np.isfinite(x)
    print(f"SEC1_OUT={x:.4f}")
def run_section_2():
    x = np.mean([1.0, 2.0, 3.0])
    print(f"SEC1_OUT={x:.4f}")
"""
    e_dup = check_scientific_validity(code=c_dup, out="SEC1_OUT=2.0000")
    assert e_dup is not None and "duplicate_section_computation" in e_dup


def test_blind_scanner_blocks_trivial_and_fit_coupled_pairs():
    import science_bot as sb

    # Specific pairs caught in tonight's audit must be explicitly blocked (order-insensitive)
    for cat, a, b in [
        ("CHIME-FRB", "sp_idx", "peak_freq"),
        ("CHIME-FRB", "peak_freq", "sp_idx"),
        ("Exoplanets", "pl_eqt", "pl_orbper"),
        ("NOAASolar", "ssn", "f107_flux"),
        ("SMBH-Quasars", "log_bh_msun", "log_edd_ratio"),
        ("CERN-CMS", "delta_r", "invariant_mass_gev"),
        ("IAEA-Nuclides", "a**(1/3)", "charge_radius_fm"),
    ]:
        blocked, reason = sb.is_trivial_or_coupled_blind_pair(cat, a, b)
        assert blocked and reason, f"Expected blocked: {(cat, a, b)}"

    # Non-trivial scientific probes must remain allowed
    for cat, a, b in [
        ("CHIME-FRB", "dm_exc_ne2001", "scat_time"),
        ("Exoplanets", "pl_orbeccen", "st_age"),
        ("SMBH-Quasars", "g_minus_i", "log_bh_msun"),
        ("NOAA-OceanBuoys", "gust_factor", "wave_steepness"),
    ]:
        blocked, _ = sb.is_trivial_or_coupled_blind_pair(cat, a, b)
        assert not blocked, f"Unexpectedly blocked: {(cat, a, b)}"

    # Full sweep of _build_blind_discovery_probe must never emit any blocked pair
    probes = [sb._build_blind_discovery_probe(i).lower() for i in range(120)]
    for (_cat, pair), _reason in sb._TRIVIAL_OR_COUPLED_BLIND_PAIRS.items():
        a, b = sorted(pair)
        for p in probes:
            assert f"({a} vs {b}," not in p and f"({b} vs {a}," not in p


def test_blocks_1d_permutation_mean_tautology_replay_lab_901c18d327c0():
    # Replays lab_901c18d327c0: permuting masses_kg and computing mean(f(scrambled_masses)) == mean(f(masses_kg))
    c_bad = """
import numpy as np
from open_catalog_loader import load_gwtc_events
G = 6.67430e-11
c = 299792458.0
l_P = 1.616255e-35
kappa = 1.0
Msun = 1.989e30
g = load_gwtc_events(['mass_1_source', 'mass_2_source'])
masses_kg = (np.array(g['mass_1_source']) + np.array(g['mass_2_source'])) * Msun
r_s = 2.0 * G * masses_kg / (c**2)
h1_metrics = kappa * (l_P / r_s)**2
mean_h1 = np.mean(h1_metrics)
scrambled_masses = np.random.permutation(masses_kg)
r_s_scrambled = 2.0 * G * scrambled_masses / (c**2)
control_metrics = kappa * (l_P / r_s_scrambled)**2
mean_control = np.mean(control_metrics)
print(mean_h1, mean_control)
"""
    err = check_scientific_validity(code=c_bad, out="5.59e-80 5.59e-80", data_first=True)
    assert err is not None and "broken_1d_order_permutation_control" in err

    # Legitimate 2-variable paired permutation MUST still pass!
    c_good = """
import numpy as np
from scipy.stats import spearmanr
from open_catalog_loader import load_gwtc_events
g = load_gwtc_events(['mass_1_source', 'chi_eff'])
x = np.array(g['mass_1_source'])
y = np.array(g['chi_eff'])
perm_x = np.random.permutation(x)
r_null, _ = spearmanr(perm_x, y)
print(f"SEC1_OUT={r_null:.4f}")
"""
    assert check_scientific_validity(code=c_good, out="SEC1_OUT=0.0123", data_first=True) is None


def test_blocks_confirmed_with_nonsignificant_p_and_loads_day2_catalogs():
    from open_catalog_loader import load_catalog

    # 1. Replays f97f933c: SEC1_OUT printed from p_val = 0.594898 yet claims VERDICT=CONFIRMED
    c_ns = """
from open_catalog_loader import load_catalog
from sci_stats_kit import spearman_holdout_test
cat = load_catalog('chime_frb', ['dm_fitb', 'scat_time', 'flux'])
res = spearman_holdout_test(cat, 'flux', 'scat_time', controls=['dm_fitb'])
print(f"SEC1_OUT={res.get('p_val', 0):.6g} | aux={res.get('rho_hold', 0):.6g}")
"""
    err = check_scientific_validity(
        code=c_ns,
        out="SEC1_OUT=0.594898 | aux=0",
        insight="VERDICT=CONFIRMED | SEC1_OUT=0.594898 | aux=0",
        data_first=True,
    )
    assert err is not None and "confirmed_with_nonsignificant_p" in err

    # 2. All 4 Day-2 observational catalogs + aliases load cleanly from disk
    for alias, cols in [
        ("fermi_4fgl", ["pl_index", "variability_index", "log10_energy_flux"]),
        ("pulsars", ["abs_bii", "log10_period", "dm"]),
        ("grbs", ["log10_t90", "log10_epeak", "log10_fluence"]),
        ("galaxies", ["concentration", "u_r_color", "abs_mag_r"]),
    ]:
        rows = load_catalog(alias, cols)
        assert len(rows) >= 500, f"Catalog {alias} too small: {len(rows)}"


def test_blocks_sharded_preamble_random_vs_random_and_placeholder_comments():
    # Replays 2e60850f verbatim: auto-injected `from open_catalog_loader import ...` MUST NOT mask random-vs-random mock!
    c_rvr = """
try:
    from open_catalog_loader import load_catalog, load_gwosc_strain, load_gwtc_events
except Exception:
    pass

def run_section_2():
    import numpy as np
    from scipy.stats import ttest_ind
    data1 = np.random.normal(loc=0.5, scale=0.1, size=100)
    data2 = np.random.normal(loc=0.45, scale=0.1, size=100)
    t_stat, p_val = ttest_ind(data1, data2)
    print(f"SEC2_OUT={t_stat:.6g} | aux={p_val:.6g}")
"""
    err1 = check_scientific_validity(
        code=c_rvr,
        out="SEC2_OUT=4.58 | aux=8.1e-06",
        title="Discrete teleparallel quantum cosmology",
        data_first=False,
    )
    assert err1 is not None and "random_vs_random" in err1

    c_ph = """
import numpy as np
# Example calculation (replace with actual paper equations)
x = 3e8**3 / (6.674e-11 * 1.054e-34)
print(f"SEC1_OUT={x:.6g} | aux=1.0")
"""
    err2 = check_scientific_validity(code=c_ph, out="SEC1_OUT=3.8e+69 | aux=1.0", data_first=False)
    assert err2 is not None and "placeholder_boilerplate_code" in err2


def test_blocks_silent_get_fallback_and_scinotation_hardcoded_aux():
    # Replays c5d1209d: res.get('rho_disc', 0.5) silently prints 0.5 when ok=False
    c_fb = """
from open_catalog_loader import load_catalog
from sci_stats_kit import spearman_holdout_test
cat = load_catalog('pantheon_sne', ['zhd', 'mu_sh0es', 'm_b_corr'])
res = spearman_holdout_test(cat, 'mu_sh0es', 'zhd', controls=['m_b_corr'], n_perm=400)
print(f"SEC1_OUT={float(res.get('rho_disc', 0.5)):6g} | aux={float(res.get('p_hold', 0.5)):6g}")
"""
    err_fb = check_scientific_validity(
        code=c_fb,
        out="SEC1_OUT=   0.5 | aux=   0.5",
        insight="VERDICT=CONFIRMED",
        data_first=True,
    )
    assert err_fb is not None and "silent_dict_get_fallback" in err_fb

    # Replays ea33000c: hardcoded scientific-notation `aux=-2.598e+03 | VERDICT=CONFIRMED`
    c_aux = """
from open_catalog_loader import load_catalog
from sci_stats_kit import spearman_holdout_test
cat = load_catalog('gaia_stars', ['teff_gspphot', 'logg_gspphot', 'mh_gspphot'])
res = spearman_holdout_test(cat, 'logg_gspphot', 'teff_gspphot', controls=['mh_gspphot'], n_perm=400)
pri = float(res['rho_disc'])
print(f"SEC1_OUT={pri:.6g} | aux=-2.598e+03 | VERDICT=CONFIRMED")
"""
    err_aux = check_scientific_validity(
        code=c_aux,
        out="SEC1_OUT=-0.487746 | aux=-2.598e+03 | VERDICT=CONFIRMED",
        data_first=True,
    )
    assert err_aux is not None and "hardcoded_aux_literal" in err_aux

    # Replays 92328333: claims "significantly different" in insight while printing p=0.490070
    err_prose = check_scientific_validity(
        code="print('PASS | p=0.364429')",
        out="PASS | p=0.364429",
        insight="The crush tensor is significantly different than chance alone (p=0.490070).",
        data_first=False,
    )
    assert err_prose is not None and "confirmed_with_nonsignificant_p" in err_prose


def test_rejects_gwtc_mass_vs_final_mass_tautology():
    # Replays e9cf59d5: correlating mass_1_source with final_mass_source (mass conservation r~0.99)
    code = """
import numpy as np
from scipy.stats import spearmanr
from open_catalog_loader import load_gwtc_events
g = load_gwtc_events(['mass_1_source', 'final_mass_source'])['events']
m1 = np.array([float(r['mass_1_source']) for r in g])
mf = np.array([float(r['final_mass_source']) for r in g])
rho, p = spearmanr(m1, mf)
print(f"SEC1_OUT={rho:.6g} | aux={p:.6g}")
"""
    err = check_scientific_validity(
        code=code,
        out="SEC1_OUT=0.987853 | aux=5.12536e-226",
        title="GWTC Slice #1: Chirp Mass & SNR Correlation",
        hypothesis="Chirp mass correlates with effective spin.",
        data_first=True,
    )
    assert err is not None and "definitional_catalog_tautology" in err














