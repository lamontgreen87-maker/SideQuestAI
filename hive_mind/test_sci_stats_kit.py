"""Unit tests for sci_stats_kit.py — verifying real covariate control, nulls, and real catalogs."""
import math
import os
import numpy as np
import pytest

from open_catalog_loader import load_catalog, load_gwtc_events
from sci_stats_kit import (
    finite_arrays,
    group_comparison_test,
    partial_ols_test,
    power_law_test,
    sign_asymmetry_test,
    spearman_holdout_test,
)


def test_finite_arrays_filters_nans_bools_and_nonpositive():
    a, b = finite_arrays([1.0, float("nan"), -2.0, 4.0, True], [10.0, 20.0, 30.0, 40.0, 50.0], positive_indices=(0,))
    assert list(a) == [1.0, 4.0]
    assert list(b) == [10.0, 40.0]


def test_partial_ols_controls_confounder_and_rejects_spurious():
    rng = np.random.default_rng(7)
    n = 400
    z = rng.normal(size=n)
    # x and y both driven ONLY by confounder z — no direct x -> y link!
    x = 2.0 * z + rng.normal(scale=0.5, size=n)
    y = 3.0 * z + rng.normal(scale=0.5, size=n)
    rows = [{"x": float(xi), "y": float(yi), "z": float(zi)} for xi, yi, zi in zip(x, y, z)]

    uncontrolled = partial_ols_test(rows, "y", "x", controls=(), n_perm=100)
    controlled = partial_ols_test(rows, "y", "x", controls=("z",), n_perm=100)
    assert uncontrolled["verdict"] == "CONFIRMED"
    assert controlled["verdict"] == "HONEST_NULL"
    assert abs(controlled["partial_r_disc"]) < 0.25


def test_partial_ols_detects_real_effect_with_transform():
    rng = np.random.default_rng(11)
    n = 400
    z = rng.uniform(1.0, 100.0, size=n)
    nz = rng.uniform(1.0, 1.6, size=n)
    r = 1.2 * np.cbrt(z) + 0.4 * nz + rng.normal(scale=0.05, size=n)
    rows = [{"z": float(zi), "n_over_z": float(nzi), "r": float(ri)} for zi, nzi, ri in zip(z, nz, r)]

    res = partial_ols_test(rows, "r", "z", controls=("n_over_z",), x_transform="cbrt", n_perm=150)
    assert res["ok"] is True
    assert res["verdict"] == "CONFIRMED"
    assert abs(res["beta_disc"] - 1.2) < 0.08
    assert res["r2_hold_oos"] > 0.95
    assert res["controls_used"] == ["n_over_z"]


def test_power_law_test_recovers_exponent():
    rng = np.random.default_rng(19)
    n = 300
    x = rng.uniform(0.5, 50.0, size=n)
    y = 2.5 * (x ** 1.75) * np.exp(rng.normal(scale=0.05, size=n))
    rows = [{"x": float(xi), "y": float(yi)} for xi, yi in zip(x, y)]

    res = power_law_test(rows, "y", "x", n_perm=100)
    assert res["verdict"] == "CONFIRMED"
    assert abs(res["exponent_disc"] - 1.75) < 0.05
    assert res["r2_hold_oos"] > 0.98


def test_sign_asymmetry_exact_z_and_true_sign_flip_null():
    # Symmetric values -> HONEST_NULL
    rng = np.random.default_rng(3)
    sym = rng.normal(0.0, 0.3, size=200)
    res_null = sign_asymmetry_test(sym, threshold=0.05, n_perm=1000)
    assert res_null["verdict"] == "HONEST_NULL"

    # 128 aligned vs 38 anti-aligned -> exact z = 90 / sqrt(166) = 6.9853, NOT 9.88!
    skewed = [0.2] * 128 + [-0.2] * 38 + [0.01] * 107
    res_skew = sign_asymmetry_test(skewed, threshold=0.05, n_perm=2000)
    assert res_skew["verdict"] == "CONFIRMED"
    assert res_skew["n_pos"] == 128 and res_skew["n_neg"] == 38
    assert abs(res_skew["z_score"] - (90.0 / math.sqrt(166.0))) < 1e-6
    assert res_skew["p_sign_flip"] < 0.001


def test_spearman_and_group_comparison():
    rng = np.random.default_rng(29)
    n = 300
    g = rng.uniform(0.0, 10.0, size=n)
    y = np.where(g > 5.0, 3.0, 0.0) + rng.normal(size=n)
    rows = [{"g": float(gi), "y": float(yi)} for gi, yi in zip(g, y)]

    s_res = spearman_holdout_test(rows, "y", "g", n_perm=100)
    g_res = group_comparison_test(rows, "y", "g", split_value=5.0, n_perm=100)
    assert s_res["verdict"] == "CONFIRMED"
    assert g_res["verdict"] == "CONFIRMED"


def test_real_catalog_iaea_and_gwtc():
    cat = load_catalog("iaea_nuclides", ["z", "n_over_z", "charge_radius_fm"])
    res = partial_ols_test(cat, "charge_radius_fm", "z", controls=("n_over_z",), x_transform="cbrt", n_perm=100)
    assert res["ok"] is True
    assert res["n_disc"] > 100 and res["n_hold"] > 100
    assert res["r2_hold_oos"] > 0.90

    gwtc = load_gwtc_events()
    chi = [ev.get("chi_eff") for ev in gwtc]
    asym = sign_asymmetry_test(chi, threshold=0.05, n_perm=1000)
    assert asym["ok"] is True
    assert asym["n_pos"] > asym["n_neg"]
    assert abs(asym["z_score"] - (asym["n_pos"] - asym["n_neg"]) / math.sqrt(asym["n_total"])) < 1e-6


def test_two_array_shorthand_and_catalog_aliases():
    rng = np.random.default_rng(77)
    x = rng.uniform(1.0, 20.0, size=200)
    z = rng.normal(size=200)
    y = 2.0 * x + 0.5 * z + rng.normal(scale=0.3, size=200)

    s2 = spearman_holdout_test(x, y, n_perm=100)
    p2 = partial_ols_test(x, y, controls=[z], n_perm=100)
    assert s2["verdict"] == "CONFIRMED"
    assert p2["verdict"] == "CONFIRMED"
    assert abs(p2["beta_disc"] - 2.0) < 0.15

    # Catalog aliases: GWTC & solar_indices
    g_alias = load_catalog("GWTC", ["chi_eff"])
    assert len(g_alias) > 100
    sol_alias = load_catalog("solar_indices")
    assert len(sol_alias) > 50

    # Natural return-dict key aliases (StatsResult) + function aliases
    from sci_stats_kit import spearman_rank_correlation, partial_correlation_test
    assert p2["slope"] == p2["beta_disc"]
    assert p2["p_val_discovery"] == p2["p_disc"]
    assert p2["p_val_holdout"] == p2["p_hold"]
    assert p2["r_value"] == p2["partial_r_disc"]
    assert s2["rho"] == s2["rho_disc"]
    assert s2["p_value"] == s2["p_disc"]
    assert spearman_rank_correlation(x, y, n_perm=100)["verdict"] == "CONFIRMED"
    assert partial_correlation_test(x, y, controls=[z], n_perm=100)["verdict"] == "CONFIRMED"


def test_autocorrelation_adjusted_test_bretherton_and_circular_shift():
    from sci_stats_kit import autocorrelation_adjusted_test

    # 1. Two independent AR(1) random walks MUST be rejected (HONEST_NULL) under Bretherton N_eff + circular shift!
    rng = np.random.default_rng(123)
    n = 400
    x = np.zeros(n)
    y = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.92 * x[i - 1] + rng.normal()
        y[i] = 0.92 * y[i - 1] + rng.normal()
    res_rw = autocorrelation_adjusted_test(x, y, n_shift=200, seed=123)
    assert res_rw["ok"] is True
    assert res_rw["n_eff_disc"] < res_rw["n_disc"] * 0.4  # Bretherton strongly shrinks N_eff on AR(1)
    assert res_rw["verdict"] == "HONEST_NULL"

    # 2. Genuine coupled autocorrelated signal MUST confirm under both Bretherton N_eff & circular shift!
    y_true = 0.85 * x + rng.normal(scale=0.5, size=n)
    res_sig = autocorrelation_adjusted_test(x, y_true, n_shift=200, seed=123)
    assert res_sig["ok"] is True
    assert res_sig["verdict"] == "CONFIRMED"
    assert res_sig["p_circ_disc"] < 0.01 and res_sig["p_circ_hold"] < 0.01

    # 3. Real NOAA Ocean Buoys wind_ms vs wave_steepness controlling for pressure_hpa MUST survive!
    buoys = load_catalog("ocean_buoys", ["wind_ms", "wave_steepness", "pressure_hpa"])
    res_buoy = autocorrelation_adjusted_test(buoys, "wave_steepness", "wind_ms", controls=["pressure_hpa"], n_shift=300)
    assert res_buoy["ok"] is True
    assert res_buoy["verdict"] == "CONFIRMED"
    assert res_buoy["n_eff_disc"] < res_buoy["n_disc"]

    # 4. 3-array positional shorthand (x_arr, y_arr, ctrl_arr) + n_perm= alias
    wx = np.array([r["wind_ms"] for r in buoys], dtype=float)
    wy = np.array([r["wave_steepness"] for r in buoys], dtype=float)
    wc = np.array([r["pressure_hpa"] for r in buoys], dtype=float)
    res_3 = autocorrelation_adjusted_test(wx, wy, wc, n_perm=200)
    assert res_3["ok"] is True and res_3["verdict"] == "CONFIRMED"
    res_p3 = partial_ols_test(wx, wy, wc, n_perm=100)
    assert res_p3["ok"] is True and res_p3["verdict"] == "CONFIRMED"
    res_s3 = spearman_holdout_test(wx, wy, wc, n_perm=100)
    assert res_s3["ok"] is True and res_s3["verdict"] == "CONFIRMED"




