"""Physics & numerical verification tests for kerr_gpu_lab.py (CPU-safe during GPU training)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HIVE_DIR = Path(__file__).resolve().parent
if str(HIVE_DIR) not in sys.path:
    sys.path.insert(0, str(HIVE_DIR))

import kerr_gpu_lab as bh


def test_schwarzschild_and_extremal_kerr_exact_limits() -> None:
    schw = bh.kerr_properties(10.0, 0.0)
    assert math.isclose(schw["r_plus_rg"], 2.0, rel_tol=1e-6)
    assert math.isclose(schw["r_isco_pro_rg"], 6.0, rel_tol=1e-6)
    assert math.isclose(schw["r_ph_pro_rg"], 3.0, rel_tol=1e-6)
    assert math.isclose(schw["radiative_efficiency"], 1.0 - math.sqrt(8.0 / 9.0), rel_tol=1e-5)

    kerr = bh.kerr_properties(10.0, 0.998)
    assert 1.22 < kerr["r_isco_pro_rg"] < 1.25
    assert 0.30 < kerr["radiative_efficiency"] < 0.35
    assert kerr["extractable_energy_frac"] > 0.25


def test_kerr_shadow_and_lyapunov_signatures() -> None:
    ly_s = bh.kerr_lyapunov_exponent(0.0)
    assert math.isclose(ly_s["gamma_prograde"], 1.0, rel_tol=1e-6)
    assert math.isclose(ly_s["demag_half_orbit_prograde"], math.exp(-math.pi), rel_tol=1e-5)

    sh_s = bh.kerr_shadow_curve(1e-4, inc_deg=90.0)
    assert math.isclose(sh_s["shadow_width_rg"], 2.0 * math.sqrt(27.0), rel_tol=1e-2)
    assert abs(sh_s["centroid_shift_rg"]) < 0.05

    sh_k = bh.kerr_shadow_curve(0.95, inc_deg=90.0)
    # High-spin equatorial Kerr shadow shifts horizontally and becomes D-shaped (height > width)
    assert abs(sh_k["centroid_shift_rg"]) > 1.2
    assert sh_k["axis_ratio"] > 1.05


def test_gw150914_qnm_and_hawking_area_theorem() -> None:
    # GW150914: source-frame Mf=62 Msun, af=0.67, z=0.09 -> detector-frame f_220 ~ 250 Hz, tau ~ 4.0 ms
    qnm = bh.kerr_qnm_mode(62.0, 0.67, l=2, m=2, n=0, redshift=0.09)
    assert 245.0 < qnm["freq_hz"] < 255.0
    assert 3.8 < qnm["tau_ms"] < 4.5

    area = bh.check_hawking_area_theorem(35.6, 30.6, 0.0, 0.0, 62.0, 0.67)
    assert area["area_theorem_satisfied"] == 1.0
    assert area["delta_a_frac"] > 0.35
    assert 0.04 < area["e_rad_frac"] < 0.08


def test_geodesic_ray_tracer_recovers_schwarzschild_and_kerr_capture_bounds() -> None:
    bs = np.linspace(-8.0, 8.0, 321)
    res_s = bh.trace_kerr_photons_gpu(0.0, bs, r_obs=40.0, n_steps=450, dlam=0.2, device="cpu")
    assert res_s["device"] == "cpu"
    assert abs(res_s["b_crit_max"] - math.sqrt(27.0)) < 0.15
    assert abs(res_s["b_crit_min"] + math.sqrt(27.0)) < 0.15

    res_k = bh.trace_kerr_photons_gpu(0.95, bs, r_obs=40.0, n_steps=450, dlam=0.2, device="cpu")
    # Prograde photons (+b) pass closer; retrograde (-b) are captured further out
    assert res_k["b_crit_max"] < 3.6
    assert res_k["b_crit_min"] < -6.3


def test_ligo_time_slide_on_real_gwosc_hdf5_if_present() -> None:
    man_path = HIVE_DIR / "memory" / "gwosc_strain" / "manifest.json"
    if not man_path.is_file():
        return
    import h5py

    events = json.loads(man_path.read_text(encoding="utf-8")).get("events", {})
    ev = next(iter(events.values()))
    h1 = h5py.File(ev["detectors"]["H1"]["file"], "r")["strain"]["Strain"][()]
    l1 = h5py.File(ev["detectors"]["L1"]["file"], "r")["strain"]["Strain"][()]
    out = bh.ligo_time_slide_coherence_gpu(h1, l1, n_slides=500, device="cpu")
    assert out["n_slides"] == 500
    assert 0.0 < out["p_empirical"] <= 1.0
    assert math.isfinite(out["obs_peak_corr"])
