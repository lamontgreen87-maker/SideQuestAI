"""Kerr Black Hole Spacetime & LIGO GPU/CPU Physics Toolkit for Lawrence.

Designed for dual-precision execution on AMD Radeon RX 9060 XT (PyTorch ROCm FP32
for massive parallel ray tracing, FFT matched filtering, and 10,000-trial time-slide nulls)
with automatic exact NumPy/SciPy FP64 fallback on CPU whenever the GPU is busy or unavailable.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np

# CODATA / IAU exact constants (SI)
G_SI = 6.67430e-11
C_SI = 299792458.0
HBAR_SI = 1.054571817e-34
KB_SI = 1.380649e-23
MSUN_KG = 1.988409870698051e30
GM_SUN_OVER_C2 = G_SI * MSUN_KG / (C_SI ** 2)        # ~1476.625 m
GM_SUN_OVER_C3 = G_SI * MSUN_KG / (C_SI ** 3)        # ~4.925490947e-6 s
L_PLANCK_SI = math.sqrt(HBAR_SI * G_SI / (C_SI ** 3))


def select_compute_device(prefer: str = "auto", min_free_vram_gb: float = 1.5) -> str:
    """Return 'cuda' (ROCm/CUDA GPU) if requested & enough free VRAM exists, else 'cpu'."""
    pref = (prefer or "auto").strip().lower()
    if pref == "cpu":
        return "cpu"
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        if pref == "cuda":
            return "cuda"
        free_b, _ = torch.cuda.mem_get_info(0)
        if free_b >= min_free_vram_gb * (1024 ** 3):
            return "cuda"
    except Exception:
        pass
    return "cpu"


def kerr_properties(mass_msun: float, a_star: float) -> Dict[str, float]:
    """Compute exact Kerr black hole geometry, ISCO, photon spheres, and horizon thermodynamics."""
    m = float(mass_msun)
    if m <= 0:
        raise ValueError("mass_msun must be > 0")
    a = max(-0.999999, min(0.999999, float(a_star)))
    aa = abs(a)
    root = math.sqrt(max(0.0, 1.0 - aa * aa))

    # Dimensionless radii (in units of r_g = GM/c^2)
    r_plus = 1.0 + root
    r_minus = 1.0 - root
    area_dimless = 8.0 * math.pi * r_plus  # A_H / r_g^2
    m_irr_frac = math.sqrt(0.5 * r_plus)

    # Exact Bardeen-Press-Teukolsky (1972) ISCO in units of r_g
    z1 = 1.0 + ((1.0 - aa * aa) ** (1.0 / 3.0)) * (((1.0 + aa) ** (1.0 / 3.0)) + ((1.0 - aa) ** (1.0 / 3.0)))
    z2 = math.sqrt(3.0 * aa * aa + z1 * z1)
    r_isco_pro = 3.0 + z2 - math.sqrt(max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2)))
    r_isco_retro = 3.0 + z2 + math.sqrt(max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2)))

    # Equatorial photon orbits
    r_ph_pro = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(-aa)))
    r_ph_retro = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(aa)))

    # Novikov-Thorne radiative efficiency at prograde ISCO: eta = 1 - E(r_isco)
    e_isco = math.sqrt(max(1e-12, 1.0 - 2.0 / (3.0 * r_isco_pro)))
    eta_nt = 1.0 - e_isco

    # Physical SI quantities
    r_g_m = m * GM_SUN_OVER_C2
    t_g_s = m * GM_SUN_OVER_C3
    area_m2 = area_dimless * (r_g_m ** 2)
    # Surface gravity kappa = c^2 * sqrt(1 - a^2) / (2 * r_g * r_plus)
    kappa_si = (C_SI ** 2) * root / (2.0 * r_g_m * r_plus)
    t_hawking_k = HBAR_SI * kappa_si / (2.0 * math.pi * KB_SI * C_SI)
    s_bh_over_kb = area_m2 / (4.0 * (L_PLANCK_SI ** 2))
    omega_h_rad_s = aa / (2.0 * r_plus * t_g_s)

    return {
        "mass_msun": m,
        "a_star": a,
        "r_g_m": r_g_m,
        "r_plus_rg": r_plus,
        "r_minus_rg": r_minus,
        "r_plus_km": r_plus * r_g_m / 1e3,
        "r_isco_pro_rg": r_isco_pro,
        "r_isco_retro_rg": r_isco_retro,
        "r_ph_pro_rg": r_ph_pro,
        "r_ph_retro_rg": r_ph_retro,
        "radiative_efficiency": eta_nt,
        "m_irr_msun": m * m_irr_frac,
        "extractable_energy_frac": 1.0 - m_irr_frac,
        "horizon_area_rg2": area_dimless,
        "horizon_area_m2": area_m2,
        "omega_h_rad_s": omega_h_rad_s,
        "t_hawking_k": t_hawking_k,
        "entropy_s_over_kb": s_bh_over_kb,
    }


def kerr_shadow_curve(a_star: float, inc_deg: float = 90.0, n_pts: int = 256) -> Dict[str, Any]:
    """Exact Bardeen Kerr black hole shadow critical curve (alpha, beta) & EHT observables in units of r_g."""
    a = max(1e-5, min(0.9999, abs(float(a_star))))
    inc = math.radians(max(1.0, min(179.0, float(inc_deg))))
    sin_i = math.sin(inc)
    cos_i = math.cos(inc)

    r_ph_pro = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(-a)))
    r_ph_retro = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(a)))
    r = np.linspace(r_ph_pro + 1e-6, r_ph_retro - 1e-6, max(32, int(n_pts)), dtype=np.float64)

    xi = -(r * r * (r - 3.0) + a * a * (r + 1.0)) / (a * (r - 1.0))
    eta = -(r ** 3) * (r * (r - 3.0) ** 2 - 4.0 * a * a) / ((a * (r - 1.0)) ** 2)

    beta_sq = eta + (a * a) * (cos_i ** 2) - (xi ** 2) * ((cos_i / sin_i) ** 2)
    mask = beta_sq >= 0.0
    if not np.any(mask):
        # Near-polar fallback (Schwarzschild circle of radius sqrt(27))
        th = np.linspace(0.0, 2.0 * math.pi, n_pts)
        rad = math.sqrt(27.0)
        return {
            "alpha": (rad * np.cos(th)).tolist(),
            "beta": (rad * np.sin(th)).tolist(),
            "shadow_width_rg": 2.0 * rad,
            "shadow_height_rg": 2.0 * rad,
            "centroid_shift_rg": 0.0,
            "axis_ratio": 1.0,
        }

    alpha = -xi[mask] / sin_i
    beta_pos = np.sqrt(beta_sq[mask])
    a_full = np.concatenate([alpha, alpha[::-1]])
    b_full = np.concatenate([beta_pos, -beta_pos[::-1]])

    width = float(np.max(a_full) - np.min(a_full))
    height = float(np.max(b_full) - np.min(b_full))
    centroid = float(0.5 * (np.max(a_full) + np.min(a_full)))
    return {
        "alpha": a_full.tolist(),
        "beta": b_full.tolist(),
        "shadow_width_rg": width,
        "shadow_height_rg": height,
        "centroid_shift_rg": centroid,
        "axis_ratio": height / max(width, 1e-9),
    }


def kerr_lyapunov_exponent(a_star: float) -> Dict[str, float]:
    """Equatorial Kerr photon-ring Lyapunov exponents gamma_+/- & sub-ring flux demagnification exp(-pi*gamma)."""
    a = max(0.0, min(0.9999, abs(float(a_star))))
    out: Dict[str, float] = {"a_star": a}
    for label, sign in (("prograde", -1.0), ("retrograde", 1.0)):
        r0 = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(sign * a)))
        # From R''(r0) = 12*r0^2 + 2*(a^2 - xi^2) where xi = -sign*(r0^2*(r0-3)+a^2*(r0+1))/(a*(r0-1))
        if a < 1e-6:
            gamma = 1.0  # Exact Schwarzschild: gamma = 1, demagnification = exp(-pi) ~ 0.04321
        else:
            xi = -(r0 * r0 * (r0 - 3.0) + a * a * (r0 + 1.0)) / (a * (r0 - 1.0))
            delta = r0 * r0 - 2.0 * r0 + a * a
            # Radial instability rate per azimuthal radian d(ln dr)/dphi -> Johnson+ 2020
            r_pp = 12.0 * r0 * r0 + 2.0 * (a * a - xi * xi)
            dphi_dl = (a * (2.0 * r0 - a * xi) / delta + xi)
            gamma = math.sqrt(max(0.0, r_pp / 2.0)) / max(1e-9, abs(dphi_dl))
        out[f"r_ph_{label}_rg"] = r0
        out[f"gamma_{label}"] = gamma
        out[f"demag_half_orbit_{label}"] = math.exp(-math.pi * gamma)
    return out


def kerr_qnm_mode(
    final_mass_msun: float,
    final_spin: float,
    l: int = 2,
    m: int = 2,
    n: int = 0,
    redshift: float = 0.0,
) -> Dict[str, float]:
    """Berti-Cardoso-Will (2006) Kerr black hole Quasinormal Mode frequency f (Hz), damping time tau (ms), and Q.

    Pass `redshift` (e.g. z=0.09 for GW150914) to convert source-frame `final_mass_msun` into detector-frame f_obs & tau_obs.
    """
    # (f1, f2, f3, q1, q2, q3) from Berti+ 2006 Table VIII (gr-qc/0512160)
    coeffs = {
        (2, 2, 0): (1.5251, -1.1568, 0.1292, 0.7000, 1.4187, -0.4990),
        (2, 2, 1): (1.3673, -1.0260, 0.1628, 0.1000, 0.5436, -0.4731),
        (3, 3, 0): (1.8956, -1.3043, 0.1818, 0.9000, 2.3430, -0.4810),
        (2, 1, 0): (0.6000, -0.2339, 0.4175, -0.3000, 2.3561, -0.2277),
    }
    key = (int(l), int(m), int(n))
    if key not in coeffs:
        raise ValueError(f"Unsupported QNM mode {key}; supported={list(coeffs.keys())}")
    f1, f2, f3, q1, q2, q3 = coeffs[key]
    a = max(0.0, min(0.998, abs(float(final_spin))))
    mf = float(final_mass_msun)
    z = max(0.0, float(redshift))
    one_m_a = max(1e-6, 1.0 - a)
    omega_m = f1 + f2 * (one_m_a ** f3)
    q_val = q1 + q2 * (one_m_a ** q3)
    t_g = mf * (1.0 + z) * GM_SUN_OVER_C3
    freq_hz = omega_m / (2.0 * math.pi * t_g)
    tau_s = q_val / (math.pi * freq_hz)
    return {
        "mode": f"({l},{m},{n})",
        "final_mass_msun": mf,
        "final_spin": a,
        "redshift": z,
        "omega_m": omega_m,
        "freq_hz": freq_hz,
        "tau_ms": tau_s * 1e3,
        "quality_factor": q_val,
    }


def check_hawking_area_theorem(
    m1_msun: float,
    m2_msun: float,
    a1: float,
    a2: float,
    mf_msun: float,
    af: float,
) -> Dict[str, float]:
    """Verify Hawking's Black Hole Area Theorem (A_final >= A_1 + A_2) on binary merger parameters."""
    p1 = kerr_properties(m1_msun, a1)
    p2 = kerr_properties(m2_msun, a2)
    pf = kerr_properties(mf_msun, af)
    a_init = p1["horizon_area_m2"] + p2["horizon_area_m2"]
    a_final = pf["horizon_area_m2"]
    frac_change = (a_final - a_init) / max(a_init, 1e-30)
    m_tot = float(m1_msun) + float(m2_msun)
    e_rad_frac = (m_tot - float(mf_msun)) / max(m_tot, 1e-12)
    return {
        "a_init_m2": a_init,
        "a_final_m2": a_final,
        "delta_a_frac": frac_change,
        "area_theorem_satisfied": float(a_final >= a_init),
        "e_rad_frac": e_rad_frac,
    }


def trace_kerr_photons_gpu(
    a_star: float,
    impact_b: np.ndarray,
    *,
    r_obs: float = 50.0,
    n_steps: int = 400,
    dlam: float = 0.25,
    device: str = "auto",
) -> Dict[str, Any]:
    """Batched equatorial Kerr null geodesic ray tracer (PyTorch ROCm FP32 on RX 9060 XT or NumPy FP64 CPU).

    Integrates d^2r/dlam^2 and dphi/dlam for an array of impact parameters `b = L_z / E`
    launched inward from `r = r_obs` on the equatorial plane (theta = pi/2).
    """
    dev = select_compute_device(device)
    a = max(-0.999, min(0.999, float(a_star)))
    r_plus = 1.0 + math.sqrt(max(0.0, 1.0 - a * a))
    b_arr = np.asarray(impact_b, dtype=np.float64)

    def _rhs_np(r_v: np.ndarray, b_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Equatorial Kerr null potential: R(r) = r^4 + (a^2 - b^2)*r^2 + 2*(b - a)^2*r
        # dr/dlam = +/- sqrt(R)/r^2 -> second order: d^2r/dlam^2 = (R'(r)*r - 4*R(r)) / (2 * r^5)
        r2 = r_v * r_v
        r4 = r2 * r2
        c2 = a * a - b_v * b_v
        c1 = 2.0 * (b_v - a) ** 2
        R = r4 + c2 * r2 + c1 * r_v
        dR = 4.0 * r_v * r2 + 2.0 * c2 * r_v + c1
        acc_r = (dR * r_v - 4.0 * R) / (2.0 * r4 * r_v + 1e-12)
        delta = np.maximum(r2 - 2.0 * r_v + a * a, 1e-6)
        dphi = (2.0 * a + (r_v - 2.0) * b_v) / (r_v * delta + 1e-12)
        return acc_r, dphi

    if dev == "cuda":
        import torch

        b_t = torch.tensor(b_arr, device="cuda", dtype=torch.float32)
        r_t = torch.full_like(b_t, float(r_obs))
        c2_t = (a * a) - b_t * b_t
        c1_t = 2.0 * (b_t - a) ** 2
        R0 = (r_t ** 4) + c2_t * (r_t ** 2) + c1_t * r_t
        vr_t = -torch.sqrt(torch.clamp(R0, min=0.0)) / (r_t ** 2)
        phi_t = torch.zeros_like(b_t)
        captured = torch.zeros(b_t.shape, device="cuda", dtype=torch.bool)
        escaped = torch.zeros(b_t.shape, device="cuda", dtype=torch.bool)
        r_min = r_t.clone()

        for _ in range(int(n_steps)):
            active = ~(captured | escaped)
            if not bool(active.any()):
                break
            r_c = torch.clamp(r_t, min=r_plus * 1.005)
            r2 = r_c * r_c
            r4 = r2 * r2
            R = r4 + c2_t * r2 + c1_t * r_c
            dR = 4.0 * r_c * r2 + 2.0 * c2_t * r_c + c1_t
            acc = (dR * r_c - 4.0 * R) / (2.0 * r4 * r_c + 1e-9)
            delta = torch.clamp(r2 - 2.0 * r_c + a * a, min=1e-5)
            dphi = (2.0 * a + (r_c - 2.0) * b_t) / (r_c * delta + 1e-9)
            # Velocity-Verlet step (symplectic & GPU-fast)
            dt = float(dlam)
            r_next = r_t + vr_t * dt + 0.5 * acc * dt * dt
            r_n_c = torch.clamp(r_next, min=r_plus * 1.005)
            r2n = r_n_c * r_n_c
            r4n = r2n * r2n
            Rn = r4n + c2_t * r2n + c1_t * r_n_c
            dRn = 4.0 * r_n_c * r2n + 2.0 * c2_t * r_n_c + c1_t
            acc_n = (dRn * r_n_c - 4.0 * Rn) / (2.0 * r4n * r_n_c + 1e-9)
            vr_next = vr_t + 0.5 * (acc + acc_n) * dt

            r_t = torch.where(active, r_next, r_t)
            vr_t = torch.where(active, vr_next, vr_t)
            phi_t = torch.where(active, phi_t + dphi * dt, phi_t)
            r_min = torch.minimum(r_min, r_t)
            captured = captured | (r_t <= r_plus * 1.02)
            escaped = escaped | ((r_t >= float(r_obs) * 1.05) & (vr_t > 0.0))

        torch.cuda.synchronize()
        cap_np = captured.cpu().numpy()
        phi_np = phi_t.cpu().numpy()
        rmin_np = r_min.cpu().numpy()
    else:
        r_v = np.full_like(b_arr, float(r_obs))
        c2 = a * a - b_arr * b_arr
        c1 = 2.0 * (b_arr - a) ** 2
        R0 = (r_v ** 4) + c2 * (r_v ** 2) + c1 * r_v
        vr = -np.sqrt(np.maximum(R0, 0.0)) / (r_v ** 2)
        phi = np.zeros_like(b_arr)
        cap_np = np.zeros(b_arr.shape, dtype=bool)
        esc_np = np.zeros(b_arr.shape, dtype=bool)
        rmin_np = r_v.copy()
        dt = float(dlam)
        for _ in range(int(n_steps)):
            active = ~(cap_np | esc_np)
            if not np.any(active):
                break
            rc = np.maximum(r_v, r_plus * 1.005)
            acc, dphi = _rhs_np(rc, b_arr)
            r_next = r_v + vr * dt + 0.5 * acc * dt * dt
            acc_n, _ = _rhs_np(np.maximum(r_next, r_plus * 1.005), b_arr)
            vr_next = vr + 0.5 * (acc + acc_n) * dt
            r_v = np.where(active, r_next, r_v)
            vr = np.where(active, vr_next, vr)
            phi = np.where(active, phi + dphi * dt, phi)
            rmin_np = np.minimum(rmin_np, r_v)
            cap_np |= r_v <= r_plus * 1.02
            esc_np |= (r_v >= float(r_obs) * 1.05) & (vr > 0.0)
        phi_np = phi

    cap_b = b_arr[cap_np]
    return {
        "device": dev,
        "a_star": a,
        "n_rays": int(b_arr.size),
        "n_captured": int(np.sum(cap_np)),
        "capture_fraction": float(np.mean(cap_np)),
        "b_crit_min": float(np.min(cap_b)) if cap_b.size else float("nan"),
        "b_crit_max": float(np.max(cap_b)) if cap_b.size else float("nan"),
        "captured": cap_np,
        "delta_phi_rad": phi_np,
        "r_min_rg": rmin_np,
    }


def ligo_time_slide_coherence_gpu(
    h1_strain: np.ndarray,
    l1_strain: np.ndarray,
    *,
    fs: float = 4096.0,
    f_low: float = 35.0,
    f_high: float = 350.0,
    n_slides: int = 2000,
    seed: int = 42,
    device: str = "auto",
) -> Dict[str, Any]:
    """Bandpass + whiten real H1/L1 LIGO strain and run N time-slide nulls (GPU FP32 or CPU FP64)."""
    h1 = np.asarray(h1_strain, dtype=np.float64)
    l1 = np.asarray(l1_strain, dtype=np.float64)
    n = min(h1.size, l1.size)
    h1 = h1[:n] - np.mean(h1[:n])
    l1 = l1[:n] - np.mean(l1[:n])

    win = np.hanning(n)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    band = (freqs >= f_low) & (freqs <= f_high)

    H1 = np.fft.rfft(h1 * win)
    L1 = np.fft.rfft(l1 * win)
    # Smooth amplitude whitening inside band
    asd1 = np.sqrt(np.maximum(np.abs(H1) ** 2, 1e-60))
    asd2 = np.sqrt(np.maximum(np.abs(L1) ** 2, 1e-60))
    H1w = np.where(band, H1 / asd1, 0.0)
    L1w = np.where(band, L1 / asd2, 0.0)

    x1 = np.fft.irfft(H1w, n=n)
    x2 = np.fft.irfft(L1w, n=n)
    # Trim 1s edges to remove window artifacts
    pad = min(int(fs), n // 8)
    x1 = x1[pad : n - pad]
    x2 = x2[pad : n - pad]
    x1 = (x1 - x1.mean()) / (x1.std() + 1e-12)
    x2 = (x2 - x2.mean()) / (x2.std() + 1e-12)

    # Search physical light-travel delay +/- 10 ms between Hanford & Livingston
    max_lag = max(1, int(0.010 * fs))
    lags = np.arange(-max_lag, max_lag + 1)

    dev = select_compute_device(device)
    rng = np.random.default_rng(seed)
    m = x1.size
    min_slide = int(0.5 * fs)
    slides = rng.integers(min_slide, m - min_slide, size=int(n_slides))

    if dev == "cuda":
        import torch

        t1 = torch.tensor(x1, device="cuda", dtype=torch.float32)
        t2 = torch.tensor(x2, device="cuda", dtype=torch.float32)
        # Observed peak |corr| over physical +/-10 ms window
        obs_vals = [float(torch.abs(torch.dot(t1, torch.roll(t2, int(lg))) / m).item()) for lg in lags]
        obs_peak = max(obs_vals)
        best_lag_ms = float(lags[int(np.argmax(obs_vals))] / fs * 1e3)
        # Fast FFT cross-correlation gives exact correlation at ALL lags simultaneously!
        F1 = torch.fft.rfft(t1)
        F2 = torch.fft.rfft(t2)
        xc_all = torch.abs(torch.fft.irfft(F1 * torch.conj(F2), n=m)) / m
        null_peaks = xc_all[torch.tensor(slides, device="cuda", dtype=torch.long)].cpu().numpy()
    else:
        F1 = np.fft.rfft(x1)
        F2 = np.fft.rfft(x2)
        xc_all = np.abs(np.fft.irfft(F1 * np.conj(F2), n=m)) / m
        lag_idx = lags % m
        obs_vals = xc_all[lag_idx]
        best_i = int(np.argmax(obs_vals))
        obs_peak = float(obs_vals[best_i])
        best_lag_ms = float(lags[best_i] / fs * 1e3)
        null_peaks = xc_all[slides]

    p_emp = float((np.sum(null_peaks >= obs_peak) + 1) / (null_peaks.size + 1))
    z_score = float((obs_peak - np.mean(null_peaks)) / (np.std(null_peaks) + 1e-12))
    return {
        "device": dev,
        "obs_peak_corr": obs_peak,
        "best_lag_ms": best_lag_ms,
        "null_mean": float(np.mean(null_peaks)),
        "null_std": float(np.std(null_peaks)),
        "z_score": z_score,
        "p_empirical": p_emp,
        "n_slides": int(n_slides),
    }
