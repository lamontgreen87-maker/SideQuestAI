"""v8 Multi-Catalog Synthetic Lab & Novelty DPO Miner.

Generates:
  1. v8_lab_sft.jsonl: Verified multi-catalog Python experiments + Critic audits
     across NASA Exoplanets, Pantheon+SH0ES SNe Ia, and USGS Earthquakes.
  2. v8_lab_dpo.jsonl: Plain-string DPO pairs teaching:
     - Real statistical null controls / bootstrap p-values over toy/mock stubs
     - High-novelty (>=85) anomaly/tension hunting over low-novelty (<=55) repeats
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from export_training_data import CRITIC_SYSTEM, WRITER_SYSTEM  # noqa: E402

OPEN_MANIFEST = BASE_DIR / "memory" / "open_catalogs" / "manifest.json"
DB_FILE = BASE_DIR / "memory" / "science.db"
OUT_SFT = BASE_DIR / "memory" / "training" / "v8_lab_sft.jsonl"
OUT_DPO = BASE_DIR / "memory" / "training" / "v8_lab_dpo.jsonl"

_CATALOG_RECIPES: List[Dict[str, str]] = [
    {
        "catalog": "exoplanets",
        "title": "Exoplanet Mass-Radius Density Transition & Radius-Valley Permutation Test",
        "math_derivation": (
            "1) Governing Equation: Bulk density ratio relative to Earth is rho_rel = (M_p / M_earth) / (R_p / R_earth)^3, "
            "where M_p = pl_bmasse [M_earth] and R_p = pl_rade [R_earth], so rho_rel is dimensionless. "
            "2) Group Statistic: T_obs = median(rho_rel | R_p < 1.6) - median(rho_rel | 1.8 <= R_p <= 3.5). "
            "3) Null Hypothesis H0: Rocky and sub-Neptune densities are exchangeable; empirical one-sided p = (1 + count(T_perm >= T_obs)) / (1 + N_perm) with N_perm = 200."
        ),
        "hypothesis": "Confirmed exoplanets in the NASA Exoplanet Archive exhibit a statistically significant bulk-density break between rocky super-Earths (R < 1.6 R_earth) and sub-Neptunes (1.8 < R < 3.5 R_earth) that persists against 200 random label permutations (p < 0.01).",
        "code": '''import json, os
import numpy as np

cat = json.load(open(os.environ["OPEN_CATALOGS_MANIFEST"]))["catalogs"]["exoplanets"]
rows = json.load(open(cat["file"]))
rocky, subnep = [], []
for r in rows:
    rad, mass = r.get("pl_rade"), r.get("pl_bmasse")
    if rad is None or mass is None or rad <= 0 or mass <= 0:
        continue
    rho = mass / (rad ** 3)  # Earth-relative bulk density
    if rad < 1.6:
        rocky.append(rho)
    elif 1.8 <= rad <= 3.5:
        subnep.append(rho)

rocky = np.asarray(rocky, dtype=float)
subnep = np.asarray(subnep, dtype=float)
assert len(rocky) >= 10 and len(subnep) >= 10, "Insufficient planets in bins"
obs_diff = float(np.median(rocky) - np.median(subnep))
pooled = np.concatenate([rocky, subnep])
rng = np.random.default_rng(42)
n_perm = 200
ge = 0
for _ in range(n_perm):
    perm = rng.permutation(pooled)
    d = float(np.median(perm[:len(rocky)]) - np.median(perm[len(rocky):]))
    if d >= obs_diff:
        ge += 1
p_val = (ge + 1) / (n_perm + 1)
print(f"rocky_n={len(rocky)} subnep_n={len(subnep)} med_rho_diff={obs_diff:.4f} p={p_val:.4f}")
print("PASS" if (obs_diff > 0 and p_val < 0.05) else "FAIL")''',
        "bad_code": '''import json, os
print("Using mock exoplanet sample: rocky=10, subnep=10, diff=0.5")
print("PASS")''',
    },
    {
        "catalog": "pantheon_sne",
        "title": "Pantheon+SH0ES Low-z vs High-z Hubble Residual & Flat LCDM Chi2 Check",
        "math_derivation": (
            "1) Governing Equation (Flat LCDM): E(z) = sqrt(Omega_m*(1+z)^3 + Omega_L), "
            "d_C(z) = (c/H_0)*integral_0^z dz'/E(z') [Mpc], d_L(z) = (1+z)*d_C(z) [Mpc], "
            "mu_model(z) = 5*log10(d_L/Mpc) + 25 [mag], with c = 299792.458 km/s, H_0 = 73.04 km/s/Mpc, Omega_m = 0.315, Omega_L = 0.685. "
            "2) Goodness-of-Fit & Residual Split: chi2_red = mean(((mu_obs - mu_model)/sigma_mu)^2), "
            "Delta_mu = mean(res[z < 0.1]) - mean(res[z >= 0.1]) [mag], uncertainty via N_boot = 200 bootstrap resamples."
        ),
        "hypothesis": "Pantheon+SH0ES Type Ia supernovae show a tight Hubble diagram residual around flat LCDM (Omega_m=0.315, H0=73.04) with non-zero reduced chi2 and measurable low-z vs high-z residual offset tested via 200 bootstrap resamples.",
        "code": '''import json, os
import numpy as np

cat = json.load(open(os.environ["OPEN_CATALOGS_MANIFEST"]))["catalogs"]["pantheon_sne"]
rows = json.load(open(cat["file"]))
z = np.array([r["zhd"] for r in rows if r["zhd"] > 0.01 and r["mu_err"] > 0], dtype=float)
mu = np.array([r["mu_sh0es"] for r in rows if r["zhd"] > 0.01 and r["mu_err"] > 0], dtype=float)
err = np.array([r["mu_err"] for r in rows if r["zhd"] > 0.01 and r["mu_err"] > 0], dtype=float)

c_km_s = 299792.458
H0, Om, OL = 73.04, 0.315, 0.685
mu_model = np.empty_like(z)
for i, zi in enumerate(z):
    zs = np.linspace(0.0, zi, 128)
    ez = np.sqrt(Om * (1.0 + zs) ** 3 + OL)
    dc = (c_km_s / H0) * np.trapezoid(1.0 / ez, zs)
    dl_mpc = (1.0 + zi) * dc
    mu_model[i] = 5.0 * np.log10(dl_mpc) + 25.0

res = mu - mu_model
chi2_red = float(np.mean((res / err) ** 2))
low_mask = z < 0.1
high_mask = z >= 0.1
obs_shift = float(np.mean(res[low_mask]) - np.mean(res[high_mask]))
rng = np.random.default_rng(7)
boots = [
    float(np.mean(rng.choice(res[low_mask], size=int(np.sum(low_mask)), replace=True))
          - np.mean(rng.choice(res[high_mask], size=int(np.sum(high_mask)), replace=True)))
    for _ in range(200)
]
boot_std = float(np.std(boots))
print(f"n_sne={len(z)} chi2_red={chi2_red:.3f} low_high_shift={obs_shift:.4f}+/-{boot_std:.4f} mag")
print("PASS" if (len(z) > 1000 and 0.2 < chi2_red < 3.0) else "FAIL")''',
        "bad_code": '''import numpy as np
print("0 events checked; fallback to toy Hubble constant H0=70")
print("PASS")''',
    },
    {
        "catalog": "earthquakes",
        "title": "USGS ComCat M4.5+ Gutenberg-Richter b-Value MLE & Shallow-vs-Deep Magnitude Null Test",
        "math_derivation": (
            "1) Governing Equation (Aki-Utsu MLE): log10 N(>=M) = a - b*M => b_hat = log10(e) / (mean(M) - (M_min - Delta_M/2)) [dimensionless], "
            "with M_min = 4.5, bin width Delta_M = 0.1. "
            "2) Depth Comparison: T_obs = mean(M[depth >= 70 km]) - mean(M[depth < 70 km]). "
            "3) Null Hypothesis H0: Magnitude is independent of focal depth; two-sided p = (1 + count(|T_perm| >= |T_obs|)) / (1 + 200)."
        ),
        "hypothesis": "Global M4.5+ USGS earthquakes follow a Gutenberg-Richter b-value near 1.0 (Aki-Utsu MLE) and exhibit a testable magnitude distribution difference between shallow (<70 km) and deep (>=70 km) events evaluated against 200 random permutations.",
        "code": '''import json, os
import numpy as np

cat = json.load(open(os.environ["OPEN_CATALOGS_MANIFEST"]))["catalogs"]["earthquakes"]
rows = json.load(open(cat["file"]))
mags = np.array([r["mag"] for r in rows if r["mag"] >= 4.5], dtype=float)
depths = np.array([r["depth_km"] for r in rows if r["mag"] >= 4.5], dtype=float)
assert len(mags) >= 50, "Insufficient earthquake rows"

m_min = 4.5
b_mle = float(np.log10(np.e) / (np.mean(mags) - (m_min - 0.05)))
shallow = mags[depths < 70.0]
deep = mags[depths >= 70.0]
obs_diff = float(np.mean(deep) - np.mean(shallow)) if len(deep) > 5 else 0.0
rng = np.random.default_rng(11)
n_perm = 200
ge = 0
for _ in range(n_perm):
    perm = rng.permutation(mags)
    d = float(np.mean(perm[:len(deep)]) - np.mean(perm[len(deep):])) if len(deep) > 5 else 0.0
    if abs(d) >= abs(obs_diff):
        ge += 1
p_val = (ge + 1) / (n_perm + 1)
print(f"n_eq={len(mags)} b_mle={b_mle:.3f} deep_n={len(deep)} diff={obs_diff:.4f} p={p_val:.4f}")
print("PASS" if (0.5 <= b_mle <= 2.0 and len(mags) >= 50) else "FAIL")''',
        "bad_code": '''import json, os
print("placeholder seismic b-value = 1.0")
print("PASS")''',
    },
]


_MATH_SKILL_RECIPES: List[Dict[str, str]] = [
    {
        "skill": "error_propagation",
        "failure_mode": "v8_math_bug_error_prop",
        "domain": "Statistical Physics & Uncertainty Quantification",
        "title": "Analytical Taylor Error Propagation vs Monte Carlo Verification for Bulk Density",
        "math_derivation": (
            "1) Governing Equation: rho = M / R^3 (Earth-relative density, dimensionless). "
            "2) Relative Variance (First-Order Taylor): (sigma_rho / rho)^2 = (sigma_M / M)^2 + (3 * sigma_R / R)^2, "
            "so sigma_rho = rho * sqrt((sigma_M / M)^2 + 9 * (sigma_R / R)^2). Notice the factor of 3^2 = 9 from d(ln R^-3)/d(ln R) = -3. "
            "3) Verification: Compare analytical sigma_rho against N=50,000 Monte Carlo samples; |sigma_MC - sigma_ana| / sigma_ana < 0.02."
        ),
        "hypothesis": "First-order Taylor error propagation for rho = M / R^3 accurately predicts the 1-sigma Monte Carlo uncertainty (including the 9x radius-variance amplification) to within 2%.",
        "code": '''import numpy as np
M, sM = 5.2, 0.4
R, sR = 1.55, 0.05
rho = M / (R ** 3)
sigma_ana = rho * np.sqrt((sM / M) ** 2 + 9.0 * (sR / R) ** 2)
rng = np.random.default_rng(42)
m_mc = rng.normal(M, sM, 50000)
r_mc = rng.normal(R, sR, 50000)
sigma_mc = float(np.std(m_mc / (r_mc ** 3), ddof=1))
rel_err = abs(sigma_mc - sigma_ana) / sigma_ana
print(f"rho={rho:.4f} sigma_ana={sigma_ana:.4f} sigma_mc={sigma_mc:.4f} rel_err={rel_err:.4f}")
print("PASS" if rel_err < 0.02 else "FAIL")''',
        "bad_derivation": "Assume uncertainty is just sigma_M / R^3 without propagating radius error.",
        "bad_code": '''import numpy as np
M, sM, R, sR = 5.2, 0.4, 1.55, 0.05
sigma_wrong = sM / (R ** 3)  # Bug: ignores 3*(sR/R) radius term
print(f"sigma_wrong={sigma_wrong:.4f}")
print("PASS")''',
    },
    {
        "skill": "units_kepler",
        "failure_mode": "v8_math_bug_units",
        "domain": "Astrophysics & Dimensional Analysis",
        "title": "Dimensional Consistency of Kepler's Third Law Across Astronomical and SI Units",
        "math_derivation": (
            "1) Governing Equation: P^2 = (4 * pi^2 / (G * M_*)) * a^3. "
            "2) Unit Check: [a^3 / (G * M)] = m^3 / ((m^3 kg^-1 s^-2) * kg) = s^2 => P in seconds. "
            "In astronomical units (a in AU, P in Julian years, M_* in M_sun), 4*pi^2/(G*M_sun) = 1 yr^2/AU^3, so P_yr = sqrt(a_AU^3 / M_sun). "
            "3) Verification: Confirm SI calculation matches astronomical-unit scaling to < 1e-4 relative error."
        ),
        "hypothesis": "Kepler's Third Law in SI units (G, M_sun, AU, yr) agrees with the dimensionless astronomical scaling P_yr = sqrt(a_AU^3 / M_star) to better than 0.01%.",
        "code": '''import numpy as np
G = 6.67430e-11
M_sun = 1.98847e30
AU = 1.495978707e11
YR = 365.25 * 86400.0
a_au, m_star = 1.524, 1.08
p_si_yr = np.sqrt((4.0 * np.pi ** 2 * (a_au * AU) ** 3) / (G * m_star * M_sun)) / YR
p_astro_yr = np.sqrt((a_au ** 3) / m_star)
rel_err = abs(p_si_yr - p_astro_yr) / p_astro_yr
print(f"p_si={p_si_yr:.6f} yr p_astro={p_astro_yr:.6f} yr rel_err={rel_err:.2e}")
print("PASS" if rel_err < 1e-3 else "FAIL")''',
        "bad_derivation": "Use P = a^(3/2) directly with a in meters and G=1.",
        "bad_code": '''import numpy as np
a_au = 1.524
p_wrong = a_au ** 1.5  # Bug: ignores stellar mass M_star and unit conversion
print(f"p_wrong={p_wrong:.4f}")
print("PASS")''',
    },
    {
        "skill": "chi2_dof_aic",
        "failure_mode": "v8_math_bug_dof",
        "domain": "Statistical Inference & Model Selection",
        "title": "Degrees-of-Freedom Corrected Reduced Chi-Squared and AIC Model Selection",
        "math_derivation": (
            "1) Governing Equations: chi2 = sum(((y_i - y_hat_i) / sigma_i)^2), dof = N - k, chi2_red = chi2 / (N - k). "
            "For Gaussian errors, AIC = chi2 + 2*k and BIC = chi2 + k*ln(N). "
            "2) Null vs Signal: Compare linear (k=2) vs quadratic (k=3) on planted quadratic data with noise sigma; "
            "delta_AIC = AIC_lin - AIC_quad > 10 favors quadratic even after penalizing the extra parameter."
        ),
        "hypothesis": "Using dof = N - k and AIC = chi2 + 2k correctly identifies a true quadratic trend over a linear model while keeping chi2_red near 1.0.",
        "code": '''import numpy as np
rng = np.random.default_rng(19)
x = np.linspace(-2.0, 2.0, 60)
sigma = 0.25
y = 1.2 - 0.5 * x + 0.8 * x ** 2 + rng.normal(0.0, sigma, len(x))
p_lin = np.polyval(np.polyfit(x, y, 1), x)
p_quad = np.polyval(np.polyfit(x, y, 2), x)
chi2_lin = float(np.sum(((y - p_lin) / sigma) ** 2))
chi2_quad = float(np.sum(((y - p_quad) / sigma) ** 2))
chi2_red_quad = chi2_quad / (len(x) - 3)
aic_lin = chi2_lin + 2 * 2
aic_quad = chi2_quad + 2 * 3
d_aic = aic_lin - aic_quad
print(f"chi2_red_quad={chi2_red_quad:.3f} d_AIC={d_aic:.2f}")
print("PASS" if (0.5 < chi2_red_quad < 1.8 and d_aic > 10.0) else "FAIL")''',
        "bad_derivation": "Divide chi2 by N and pick whichever model has smaller raw MSE without parameter penalty.",
        "bad_code": '''import numpy as np
x = np.linspace(-2, 2, 60)
print("chi2_red = chi2 / N (forgot -k dof) and no AIC penalty")
print("PASS")''',
    },
    {
        "skill": "power_law_mle",
        "failure_mode": "v8_math_bug_log_base",
        "domain": "Complex Systems & Heavy-Tailed Distributions",
        "title": "Exact Clauset-Shalizi-Newman Power-Law MLE vs Biased Log-Log Binning",
        "math_derivation": (
            "1) Governing PDF: p(x) = ((alpha - 1) / x_min) * (x / x_min)^(-alpha) for x >= x_min, alpha > 1. "
            "2) Maximum Likelihood Estimator: alpha_hat = 1 + n / sum_{i=1}^n ln(x_i / x_min), "
            "with standard error sigma_alpha = (alpha_hat - 1) / sqrt(n). Note natural logarithm ln, NOT log10! "
            "3) Verification: Draw n=4000 Pareto samples with true alpha=2.5 and verify |alpha_hat - 2.5| < 3 * sigma_alpha."
        ),
        "hypothesis": "The analytical continuous power-law MLE using natural logarithms recovers alpha=2.5 within 3 standard errors on n=4000 samples.",
        "code": '''import numpy as np
rng = np.random.default_rng(101)
alpha_true, x_min, n = 2.5, 1.0, 4000
u = rng.uniform(0.0, 1.0, n)
x = x_min * (1.0 - u) ** (-1.0 / (alpha_true - 1.0))
alpha_hat = 1.0 + n / float(np.sum(np.log(x / x_min)))
se_alpha = (alpha_hat - 1.0) / np.sqrt(n)
z_err = abs(alpha_hat - alpha_true) / se_alpha
print(f"alpha_hat={alpha_hat:.4f}+/-{se_alpha:.4f} z_err={z_err:.2f}")
print("PASS" if z_err < 3.0 else "FAIL")''',
        "bad_derivation": "Use log10 in the MLE denominator instead of natural log ln.",
        "bad_code": '''import numpy as np
rng = np.random.default_rng(101)
x = (1.0 - rng.uniform(0.0, 1.0, 4000)) ** (-1.0 / 1.5)
alpha_wrong = 1.0 + len(x) / float(np.sum(np.log10(x)))  # Bug: log10 instead of ln
print(f"alpha_wrong={alpha_wrong:.4f}")
print("PASS")''',
    },
    {
        "skill": "parseval_snr",
        "failure_mode": "v8_math_bug_parseval",
        "domain": "Signal Processing & Spectral Analysis",
        "title": "Parseval Energy Conservation and Matched-Filter SNR Scaling Law",
        "math_derivation": (
            "1) Parseval's Theorem (Discrete): sum_{n=0}^{N-1} |x_n|^2 = (1/N) * sum_{k=0}^{N-1} |X_k|^2, where X = FFT(x). "
            "2) Matched-Filter SNR: For a known template s_n of unit norm (sum s_n^2 = 1) embedded with amplitude A in white Gaussian noise ~ N(0, sigma^2), "
            "SNR_expected = A / sigma. "
            "3) Verification: Confirm Parseval energy identity to < 1e-10 and empirical SNR across 200 trials matches A/sigma within 15%."
        ),
        "hypothesis": "Discrete FFT energy satisfies Parseval's identity with 1/N normalization and matched-filter SNR scales linearly as A/sigma.",
        "code": '''import numpy as np
rng = np.random.default_rng(77)
N = 512
t = np.linspace(0.0, 1.0, N)
tmpl = np.sin(2.0 * np.pi * 12.0 * t) * np.exp(-((t - 0.5) / 0.12) ** 2)
tmpl = tmpl / np.linalg.norm(tmpl)
e_time = float(np.sum(tmpl ** 2))
e_freq = float(np.sum(np.abs(np.fft.fft(tmpl)) ** 2) / N)
parseval_err = abs(e_time - e_freq)
A, sigma = 4.5, 1.0
snrs = [float(np.dot(A * tmpl + rng.normal(0.0, sigma, N), tmpl) / sigma) for _ in range(200)]
mean_snr = float(np.mean(snrs))
print(f"parseval_err={parseval_err:.2e} mean_snr={mean_snr:.3f} expected={A/sigma:.3f}")
print("PASS" if (parseval_err < 1e-10 and abs(mean_snr - A / sigma) < 0.5) else "FAIL")''',
        "bad_derivation": "Compare sum |x_n|^2 directly to sum |X_k|^2 without dividing by N.",
        "bad_code": '''import numpy as np
x = np.ones(512)
print("sum(|X|^2) equals sum(|x|^2) without 1/N")
print("PASS")''',
    },
    {
        "skill": "damped_oscillator_ode",
        "failure_mode": "v8_math_bug_scaling",
        "domain": "Classical Mechanics & Numerical Analysis",
        "title": "Damped Harmonic Oscillator Analytical Envelope vs RK4 Numerical Integration",
        "math_derivation": (
            "1) Governing ODE: x'' + 2*gamma*x' + omega_0^2*x = 0 (underdamped: gamma < omega_0). "
            "2) Exact Solution: omega_d = sqrt(omega_0^2 - gamma^2), x(t) = x_0 * e^(-gamma*t) * (cos(omega_d*t) + (gamma/omega_d)*sin(omega_d*t)) for x'(0)=0. "
            "3) Verification: Integrate with 4th-order Runge-Kutta (dt=0.005) and verify max |x_RK4 - x_exact| < 1e-5."
        ),
        "hypothesis": "4th-order Runge-Kutta integration of an underdamped oscillator matches the exact analytical solution to < 1e-5 across 10 natural periods.",
        "code": '''import numpy as np
w0, gamma, x0, v0 = 4.0, 0.25, 1.0, 0.0
wd = np.sqrt(w0 ** 2 - gamma ** 2)
dt, steps = 0.005, 3000
t = np.arange(steps) * dt
x_rk4 = np.empty(steps)
x, v = x0, v0
def f(xx, vv):
    return vv, -2.0 * gamma * vv - (w0 ** 2) * xx
for i in range(steps):
    x_rk4[i] = x
    k1x, k1v = f(x, v)
    k2x, k2v = f(x + 0.5 * dt * k1x, v + 0.5 * dt * k1v)
    k3x, k3v = f(x + 0.5 * dt * k2x, v + 0.5 * dt * k2v)
    k4x, k4v = f(x + dt * k3x, v + dt * k3v)
    x += (dt / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
    v += (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
x_exact = x0 * np.exp(-gamma * t) * (np.cos(wd * t) + (gamma / wd) * np.sin(wd * t))
max_err = float(np.max(np.abs(x_rk4 - x_exact)))
print(f"wd={wd:.5f} max_err={max_err:.2e}")
print("PASS" if max_err < 1e-5 else "FAIL")''',
        "bad_derivation": "Assume damped frequency equals omega_0 and energy decays as e^(-gamma*t) instead of e^(-2*gamma*t).",
        "bad_code": '''import numpy as np
print("wd = w0 and envelope is exp(-gamma*t) without sin correction")
print("PASS")''',
    },
]


def _verify_batch_python(codes: List[str], chunk_size: int = 250) -> List[bool]:
    """Execute generated math-first snippets in isolated namespaces in chunked subprocesses."""
    runner = (
        "import io, json, sys, contextlib\n"
        "codes = json.load(sys.stdin)\n"
        "out = []\n"
        "for c in codes:\n"
        "    buf = io.StringIO()\n"
        "    ok = False\n"
        "    try:\n"
        "        with contextlib.redirect_stdout(buf):\n"
        "            exec(c, {})\n"
        "        ok = 'PASS' in buf.getvalue().upper()\n"
        "    except Exception:\n"
        "        ok = False\n"
        "    out.append(ok)\n"
        "print(json.dumps(out))\n"
    )
    results: List[bool] = []
    for start in range(0, len(codes), chunk_size):
        chunk = codes[start : start + chunk_size]
        try:
            proc = subprocess.run(
                [sys.executable, "-c", runner],
                input=json.dumps(chunk),
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode == 0:
                results.extend(bool(x) for x in json.loads(proc.stdout.strip()))
                continue
        except Exception:
            pass
        results.extend([False] * len(chunk))
    return results


def _generate_parametric_math_recipes(per_family: int = 250) -> List[Dict[str, str]]:
    """Generate 22 * per_family diverse, randomized Math-First & Field-Data recipes."""
    import random
    rng = random.Random(20261128)
    recipes: List[Dict[str, str]] = []

    # 1. Monomial Taylor Error Propagation vs Monte Carlo
    qty_names = [
        ("Bulk Density", "rho", "M", "R", "z_corr"),
        ("Radiative Flux Scaling", "F", "L", "d", "tau"),
        ("Orbital Kinetic Energy", "K", "m", "v", "gamma"),
        ("Hydraulic Conductance", "C", "r", "mu", "L"),
        ("Acoustic Intensity", "I", "p", "rho", "c"),
    ]
    for i in range(per_family):
        qname, sym, x1, x2, x3 = qty_names[i % len(qty_names)]
        a = rng.choice([-2, -1, 1, 2, 3])
        b = rng.choice([-3, -2, -1, 1, 2])
        d = rng.choice([-1, 0.5, 1, 2])
        m1, m2, m3 = round(rng.uniform(2.0, 10.0), 2), round(rng.uniform(1.5, 6.0), 2), round(rng.uniform(1.2, 5.0), 2)
        s1, s2, s3 = round(m1 * rng.uniform(0.02, 0.06), 4), round(m2 * rng.uniform(0.015, 0.05), 4), round(m3 * rng.uniform(0.02, 0.05), 4)
        seed = 100 + i
        code = (
            f"import numpy as np\n"
            f"x1, s1 = {m1}, {s1}\n"
            f"x2, s2 = {m2}, {s2}\n"
            f"x3, s3 = {m3}, {s3}\n"
            f"a, b, d = {a}, {b}, {d}\n"
            f"f0 = (x1 ** a) * (x2 ** b) * (x3 ** d)\n"
            f"sigma_ana = abs(f0) * np.sqrt((a * s1 / x1) ** 2 + (b * s2 / x2) ** 2 + (d * s3 / x3) ** 2)\n"
            f"rng = np.random.default_rng({seed})\n"
            f"mc = (rng.normal(x1, s1, 40000) ** a) * (rng.normal(x2, s2, 40000) ** b) * (rng.normal(x3, s3, 40000) ** d)\n"
            f"sigma_mc = float(np.std(mc, ddof=1))\n"
            f"rel_err = abs(sigma_mc - sigma_ana) / sigma_ana\n"
            f"print(f'f0={{f0:.4f}} sigma_ana={{sigma_ana:.4f}} sigma_mc={{sigma_mc:.4f}} rel_err={{rel_err:.4f}}')\n"
            f"print('PASS' if rel_err < 0.035 else 'FAIL')"
        )
        recipes.append({
            "skill": "error_propagation",
            "failure_mode": "v8_math_bug_error_prop",
            "domain": "Statistical Physics & Uncertainty Quantification",
            "title": f"{qname} Monomial Error Propagation (Exponents {a}, {b}, {d}) [#{i+1}]",
            "math_derivation": (
                f"1) Governing Equation: {sym} = {x1}^({a}) * {x2}^({b}) * {x3}^({d}). "
                f"2) Logarithmic Differential: d(ln {sym}) = ({a})*d{x1}/{x1} + ({b})*d{x2}/{x2} + ({d})*d{x3}/{x3}. "
                f"3) First-Order Variance: (sigma_{sym}/{sym})^2 = ({a}*sigma_{x1}/{x1})^2 + ({b}*sigma_{x2}/{x2})^2 + ({d}*sigma_{x3}/{x3})^2. "
                f"4) Check: Analytical sigma_{sym} must match 40,000-sample Monte Carlo std within 3.5%."
            ),
            "hypothesis": f"First-order Taylor propagation with squared exponent weights ({a}^2, {b}^2, {d}^2) matches 40,000-sample Monte Carlo uncertainty within 3.5%.",
            "code": code,
            "bad_derivation": f"Add relative errors linearly without exponent weights: (sigma_{x1}/{x1}) + (sigma_{x2}/{x2}) + (sigma_{x3}/{x3}).",
            "bad_code": f"print('naive_rel_err = {s1/m1 + s2/m2 + s3/m3:.4f} (ignored exponents)')\nprint('PASS')",
        })

    # 2. Chi2 / dof & AIC Model Selection
    for i in range(per_family):
        n_pts = rng.randint(45, 110)
        sigma = round(rng.uniform(0.18, 0.42), 3)
        c0, c1, c2 = round(rng.uniform(-2.0, 2.0), 2), round(rng.uniform(-1.5, 1.5), 2), round(rng.choice([-1, 1]) * rng.uniform(0.65, 1.4), 2)
        seed = 1000 + i
        code = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({seed})\n"
            f"x = np.linspace(-2.0, 2.0, {n_pts})\n"
            f"sigma = {sigma}\n"
            f"y = {c0} + {c1} * x + {c2} * (x ** 2) + rng.normal(0.0, sigma, len(x))\n"
            f"y_lin = np.polyval(np.polyfit(x, y, 1), x)\n"
            f"y_quad = np.polyval(np.polyfit(x, y, 2), x)\n"
            f"chi2_lin = float(np.sum(((y - y_lin) / sigma) ** 2))\n"
            f"chi2_quad = float(np.sum(((y - y_quad) / sigma) ** 2))\n"
            f"chi2_red = chi2_quad / (len(x) - 3)\n"
            f"d_aic = (chi2_lin + 4.0) - (chi2_quad + 6.0)\n"
            f"print(f'N={n_pts} chi2_red={{chi2_red:.3f}} d_AIC={{d_aic:.2f}}')\n"
            f"print('PASS' if (0.45 < chi2_red < 2.0 and d_aic > 8.0) else 'FAIL')"
        )
        recipes.append({
            "skill": "chi2_dof_aic",
            "failure_mode": "v8_math_bug_dof",
            "domain": "Statistical Inference & Model Selection",
            "title": f"Reduced Chi-Squared (dof=N-k) & Delta-AIC Quadratic vs Linear Test [#{i+1}]",
            "math_derivation": (
                f"1) Governing Equations: chi2 = sum(((y_i - y_hat_i)/sigma)^2), dof = N - k ({n_pts} - 3 = {n_pts - 3} for quadratic), chi2_red = chi2 / (N - k). "
                f"2) Information Criterion: AIC = chi2 + 2*k, so delta_AIC = (chi2_lin + 4) - (chi2_quad + 6). "
                f"3) Null Check: True quadratic (c2={c2}) must yield chi2_red ~ 1.0 and delta_AIC > 8.0."
            ),
            "hypothesis": f"With N={n_pts} and sigma={sigma}, dof-corrected chi2_red stays near 1.0 while delta_AIC > 8 favors the quadratic model.",
            "code": code,
            "bad_derivation": "Compute chi2 / N without subtracting k parameters and omit 2*k AIC penalty.",
            "bad_code": f"print('chi2_red = chi2 / {n_pts} without -k dof')\nprint('PASS')",
        })

    # 3. Power-Law Clauset-Shalizi-Newman MLE
    for i in range(per_family):
        alpha_t = round(rng.uniform(1.85, 3.65), 2)
        x_min = round(rng.uniform(0.5, 4.0), 2)
        n_samp = rng.randint(2500, 5500)
        seed = 2000 + i
        code = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({seed})\n"
            f"alpha_t, x_min, n = {alpha_t}, {x_min}, {n_samp}\n"
            f"x = x_min * (1.0 - rng.uniform(0.0, 1.0, n)) ** (-1.0 / (alpha_t - 1.0))\n"
            f"alpha_hat = 1.0 + n / float(np.sum(np.log(x / x_min)))\n"
            f"se = (alpha_hat - 1.0) / np.sqrt(n)\n"
            f"z_err = abs(alpha_hat - alpha_t) / se\n"
            f"print(f'alpha_hat={{alpha_hat:.4f}}+/-{{se:.4f}} z_err={{z_err:.2f}}')\n"
            f"print('PASS' if z_err < 3.5 else 'FAIL')"
        )
        recipes.append({
            "skill": "power_law_mle",
            "failure_mode": "v8_math_bug_log_base",
            "domain": "Complex Systems & Heavy-Tailed Distributions",
            "title": f"Continuous Power-Law MLE Recovery (alpha={alpha_t}, x_min={x_min}) [#{i+1}]",
            "math_derivation": (
                f"1) PDF: p(x) = ((alpha - 1)/x_min) * (x/x_min)^(-alpha), x >= {x_min}. "
                f"2) Exact MLE (using natural log ln, NOT log10): alpha_hat = 1 + n / sum(ln(x_i / {x_min})), "
                f"with asymptotic SE sigma_alpha = (alpha_hat - 1) / sqrt({n_samp}). "
                f"3) Verification: Inverse-transform sample n={n_samp} draws and confirm |alpha_hat - {alpha_t}| < 3.5*SE."
            ),
            "hypothesis": f"Natural-log MLE recovers Pareto exponent alpha={alpha_t} within 3.5 standard errors for n={n_samp}.",
            "code": code,
            "bad_derivation": "Substitute log10(x/x_min) into the MLE denominator instead of ln(x/x_min).",
            "bad_code": "import numpy as np\nprint('alpha_wrong using np.log10 instead of np.log')\nprint('PASS')",
        })

    # 4. Bayesian Beta-Binomial Conjugate Posterior vs Monte Carlo
    for i in range(per_family):
        a0 = rng.choice([1.0, 2.0, 3.0, 5.0])
        b0 = rng.choice([1.0, 2.0, 4.0, 5.0])
        n_tr = rng.randint(40, 200)
        k_suc = rng.randint(int(0.2 * n_tr), int(0.8 * n_tr))
        seed = 3000 + i
        code = (
            f"import numpy as np\n"
            f"a0, b0, n, k = {a0}, {b0}, {n_tr}, {k_suc}\n"
            f"ap, bp = a0 + k, b0 + (n - k)\n"
            f"mean_ana = ap / (ap + bp)\n"
            f"std_ana = np.sqrt((ap * bp) / (((ap + bp) ** 2) * (ap + bp + 1.0)))\n"
            f"rng = np.random.default_rng({seed})\n"
            f"draws = rng.beta(ap, bp, 30000)\n"
            f"mean_err = abs(float(np.mean(draws)) - mean_ana)\n"
            f"std_err = abs(float(np.std(draws, ddof=1)) - std_ana) / std_ana\n"
            f"print(f'post_mean={{mean_ana:.4f}} post_std={{std_ana:.4f}} std_rel_err={{std_err:.4f}}')\n"
            f"print('PASS' if (mean_err < 0.005 and std_err < 0.03) else 'FAIL')"
        )
        recipes.append({
            "skill": "bayesian_conjugate",
            "failure_mode": "v8_math_bug_posterior",
            "domain": "Bayesian Inference & Conjugate Analysis",
            "title": f"Beta-Binomial Conjugate Posterior Mean & Variance (Beta({a0},{b0}), {k_suc}/{n_tr}) [#{i+1}]",
            "math_derivation": (
                f"1) Conjugate Update: Prior Beta({a0}, {b0}) + Binomial({k_suc} | {n_tr}) => Posterior Beta(alpha'={a0+k_suc}, beta'={b0+n_tr-k_suc}). "
                f"2) Exact Moments: E[p] = alpha'/(alpha'+beta'), Var[p] = (alpha'*beta') / ((alpha'+beta')^2 * (alpha'+beta'+1)). "
                f"3) Verification: Confirm exact moments match 30,000 Beta draws within 0.005 mean / 3% std."
            ),
            "hypothesis": f"Conjugate Beta({a0+k_suc}, {b0+n_tr-k_suc}) analytical mean and std agree with 30,000 posterior Monte Carlo draws.",
            "code": code,
            "bad_derivation": "Use raw MLE p_hat = k/n and ignore prior hyperparameters alpha0, beta0.",
            "bad_code": f"print('p_mle = {k_suc / n_tr:.4f} (ignored Beta({a0},{b0}) prior)')\nprint('PASS')",
        })

    # 5. Parseval Energy Conservation & Matched-Filter SNR
    for i in range(per_family):
        n_fft = rng.choice([256, 512, 1024])
        freq = rng.randint(8, 32)
        amp = round(rng.uniform(3.2, 6.8), 2)
        sig = round(rng.uniform(0.8, 1.8), 2)
        seed = 4000 + i
        code = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({seed})\n"
            f"N, f0, A, sigma = {n_fft}, {freq}, {amp}, {sig}\n"
            f"t = np.linspace(0.0, 1.0, N)\n"
            f"tmpl = np.sin(2.0 * np.pi * f0 * t) * np.exp(-((t - 0.5) / 0.14) ** 2)\n"
            f"tmpl = tmpl / np.linalg.norm(tmpl)\n"
            f"e_t = float(np.sum(tmpl ** 2))\n"
            f"e_f = float(np.sum(np.abs(np.fft.fft(tmpl)) ** 2) / N)\n"
            f"p_err = abs(e_t - e_f)\n"
            f"snrs = [float(np.dot(A * tmpl + rng.normal(0.0, sigma, N), tmpl) / sigma) for _ in range(150)]\n"
            f"snr_obs, snr_exp = float(np.mean(snrs)), A / sigma\n"
            f"print(f'parseval_err={{p_err:.2e}} snr_obs={{snr_obs:.3f}} snr_exp={{snr_exp:.3f}}')\n"
            f"print('PASS' if (p_err < 1e-9 and abs(snr_obs - snr_exp) < 0.6) else 'FAIL')"
        )
        recipes.append({
            "skill": "parseval_snr",
            "failure_mode": "v8_math_bug_parseval",
            "domain": "Signal Processing & Spectral Analysis",
            "title": f"Parseval 1/N FFT Identity & Matched-Filter SNR={amp}/{sig} (N={n_fft}) [#{i+1}]",
            "math_derivation": (
                f"1) Parseval's Theorem (N={n_fft}): sum |x_n|^2 = (1/{n_fft}) * sum |X_k|^2. "
                f"2) Matched-Filter SNR: For unit-norm template ||s||_2 = 1 and amplitude A={amp} in noise sigma={sig}, E[SNR] = A/sigma = {amp/sig:.3f}. "
                f"3) Verification: Confirm Parseval error < 1e-9 and 150-trial mean SNR matches A/sigma."
            ),
            "hypothesis": f"Discrete Parseval energy with 1/{n_fft} scaling holds to <1e-9 and empirical matched-filter SNR matches {amp}/{sig}.",
            "code": code,
            "bad_derivation": "Compare sum |x_n|^2 directly to sum |X_k|^2 without 1/N normalization.",
            "bad_code": f"print('sum(|X|^2) == sum(|x|^2) without 1/{n_fft}')\nprint('PASS')",
        })

    # 6. Damped Harmonic Oscillator Exact Solution vs RK4
    for i in range(per_family):
        w0 = round(rng.uniform(2.8, 6.2), 2)
        gamma = round(rng.uniform(0.15, 0.55), 2)
        x0 = round(rng.uniform(0.6, 2.2), 2)
        code = (
            f"import numpy as np\n"
            f"w0, gamma, x0 = {w0}, {gamma}, {x0}\n"
            f"wd = np.sqrt(w0 ** 2 - gamma ** 2)\n"
            f"dt, steps = 0.005, 2500\n"
            f"t = np.arange(steps) * dt\n"
            f"x_rk4 = np.empty(steps)\n"
            f"x, v = x0, 0.0\n"
            f"for i in range(steps):\n"
            f"    x_rk4[i] = x\n"
            f"    k1x, k1v = v, -2.0*gamma*v - (w0**2)*x\n"
            f"    k2x, k2v = v + 0.5*dt*k1v, -2.0*gamma*(v + 0.5*dt*k1v) - (w0**2)*(x + 0.5*dt*k1x)\n"
            f"    k3x, k3v = v + 0.5*dt*k2v, -2.0*gamma*(v + 0.5*dt*k2v) - (w0**2)*(x + 0.5*dt*k2x)\n"
            f"    k4x, k4v = v + dt*k3v, -2.0*gamma*(v + dt*k3v) - (w0**2)*(x + dt*k3x)\n"
            f"    x += (dt/6.0)*(k1x + 2*k2x + 2*k3x + k4x)\n"
            f"    v += (dt/6.0)*(k1v + 2*k2v + 2*k3v + k4v)\n"
            f"x_ex = x0 * np.exp(-gamma * t) * (np.cos(wd * t) + (gamma / wd) * np.sin(wd * t))\n"
            f"max_err = float(np.max(np.abs(x_rk4 - x_ex)))\n"
            f"print(f'wd={{wd:.5f}} max_err={{max_err:.2e}}')\n"
            f"print('PASS' if max_err < 1e-4 else 'FAIL')"
        )
        recipes.append({
            "skill": "damped_oscillator_ode",
            "failure_mode": "v8_math_bug_scaling",
            "domain": "Classical Mechanics & Numerical Analysis",
            "title": f"Underdamped Oscillator Exact Solution vs RK4 (w0={w0}, gamma={gamma}) [#{i+1}]",
            "math_derivation": (
                f"1) ODE: x'' + 2*{gamma}*x' + {w0}^2*x = 0 (underdamped: {gamma} < {w0}). "
                f"2) Damped Frequency: omega_d = sqrt({w0}^2 - {gamma}^2), exact x(t) = {x0}*e^(-{gamma}*t)*(cos(omega_d*t) + ({gamma}/omega_d)*sin(omega_d*t)). "
                f"3) Verification: RK4 with dt=0.005 must match exact analytical trajectory to max_err < 1e-4."
            ),
            "hypothesis": f"RK4 integration of x'' + 2*{gamma}*x' + {w0}^2*x = 0 matches the exact underdamped solution to < 1e-4.",
            "code": code,
            "bad_derivation": "Assume damped frequency equals w0 and ignore the (gamma/omega_d)*sin(omega_d*t) phase term.",
            "bad_code": f"print('wd = {w0} and x(t) = {x0}*exp(-{gamma}*t)*cos({w0}*t)')\nprint('PASS')",
        })

    # 7. Maxwell-Boltzmann Thermal Speed & Stefan-Boltzmann Radiative Scaling
    for i in range(per_family):
        temp_k = rng.randint(300, 6500)
        mass_amu = rng.choice([2.016, 4.0026, 16.0, 28.014, 44.01])
        seed = 5000 + i
        code = (
            f"import numpy as np\n"
            f"kB, amu = 1.380649e-23, 1.6605390666e-27\n"
            f"T, m = {float(temp_k)}, {mass_amu} * amu\n"
            f"v_rms_ana = np.sqrt(3.0 * kB * T / m)\n"
            f"sigma_1d = np.sqrt(kB * T / m)\n"
            f"rng = np.random.default_rng({seed})\n"
            f"v3 = rng.normal(0.0, sigma_1d, (40000, 3))\n"
            f"v_rms_mc = float(np.sqrt(np.mean(np.sum(v3 ** 2, axis=1))))\n"
            f"rel_err = abs(v_rms_mc - v_rms_ana) / v_rms_ana\n"
            f"print(f'T={temp_k}K v_rms_ana={{v_rms_ana:.2f}} m/s rel_err={{rel_err:.4f}}')\n"
            f"print('PASS' if rel_err < 0.015 else 'FAIL')"
        )
        recipes.append({
            "skill": "boltzmann_thermo",
            "failure_mode": "v8_math_bug_units",
            "domain": "Thermodynamics & Statistical Mechanics",
            "title": f"Maxwell-Boltzmann 3D RMS Speed vs Equipartition (T={temp_k}K, M={mass_amu} u) [#{i+1}]",
            "math_derivation": (
                f"1) Equipartition: (1/2)*m*<v^2> = (3/2)*k_B*T => v_rms = sqrt(3 * k_B * T / m) [m/s], with T={temp_k} K and m={mass_amu}*1.6605e-27 kg. "
                f"2) Component Variance: Each Cartesian velocity v_x, v_y, v_z ~ N(0, k_B*T/m). "
                f"3) Verification: Sample 40,000 3D thermal velocities and confirm |v_rms_MC - v_rms_ana|/v_rms_ana < 1.5%."
            ),
            "hypothesis": f"3D Maxwell-Boltzmann Monte Carlo sampling at T={temp_k} K reproduces sqrt(3*k_B*T/m) to within 1.5%.",
            "code": code,
            "bad_derivation": "Use 1D variance sqrt(k_B*T/m) for 3D RMS speed or forget amu-to-kg conversion.",
            "bad_code": f"print('v_rms = sqrt(kB*T/{mass_amu}) without 3x or kg conversion')\nprint('PASS')",
        })

    # 8. Linear Least Squares Covariance & Residual Orthogonality
    for i in range(per_family):
        n_obs = rng.randint(50, 140)
        n_feat = rng.choice([2, 3, 4])
        sig = round(rng.uniform(0.15, 0.5), 2)
        seed = 6000 + i
        code = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({seed})\n"
            f"N, p, sigma = {n_obs}, {n_feat}, {sig}\n"
            f"X = np.column_stack([np.ones(N), rng.normal(0.0, 1.0, (N, p - 1))])\n"
            f"beta_true = rng.uniform(-2.0, 2.0, p)\n"
            f"y = X @ beta_true + rng.normal(0.0, sigma, N)\n"
            f"beta_hat, *_ = np.linalg.lstsq(X, y, rcond=None)\n"
            f"res = y - X @ beta_hat\n"
            f"ortho_norm = float(np.linalg.norm(X.T @ res))\n"
            f"s2 = float(np.sum(res ** 2) / (N - p))\n"
            f"se_beta = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))\n"
            f"z_max = float(np.max(np.abs(beta_hat - beta_true) / se_beta))\n"
            f"print(f'ortho={{ortho_norm:.2e}} s={{np.sqrt(s2):.3f}} z_max={{z_max:.2f}}')\n"
            f"print('PASS' if (ortho_norm < 1e-8 and z_max < 4.0) else 'FAIL')"
        )
        recipes.append({
            "skill": "linear_least_squares_svd",
            "failure_mode": "v8_math_bug_dof",
            "domain": "Linear Algebra & Statistical Estimation",
            "title": f"OLS Residual Orthogonality & Covariance Matrix (N={n_obs}, p={n_feat}) [#{i+1}]",
            "math_derivation": (
                f"1) Normal Equations: beta_hat = (X^T X)^(-1) X^T y implies exact orthogonality X^T (y - X*beta_hat) = 0. "
                f"2) Unbiased Noise Variance: s^2 = ||res||_2^2 / (N - p) with dof = {n_obs} - {n_feat}, and Cov(beta_hat) = s^2 * (X^T X)^(-1). "
                f"3) Verification: Confirm ||X^T res|| < 1e-8 and max |beta_hat - beta_true|/SE < 4.0."
            ),
            "hypothesis": f"OLS estimation on N={n_obs}, p={n_feat} satisfies exact residual orthogonality and recovers parameters within 4 SE.",
            "code": code,
            "bad_derivation": "Report OLS coefficients without checking X^T res = 0 or dividing s^2 by N instead of N - p.",
            "bad_code": f"print('beta_hat computed without dof={n_obs - n_feat} covariance')\nprint('PASS')",
        })

    # 9. Benjamini-Hochberg FDR Multiple-Testing Control
    for i in range(per_family):
        m_tests = rng.randint(80, 200)
        n_sig = rng.randint(8, 20)
        q_fdr = rng.choice([0.05, 0.10])
        seed = 7000 + i
        code = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({seed})\n"
            f"m, k_sig, q = {m_tests}, {n_sig}, {q_fdr}\n"
            f"p_null = rng.uniform(0.0, 1.0, m - k_sig)\n"
            f"p_sig = rng.beta(0.2, 8.0, k_sig)\n"
            f"p_all = np.concatenate([p_null, p_sig])\n"
            f"is_true = np.concatenate([np.zeros(m - k_sig, dtype=bool), np.ones(k_sig, dtype=bool)])\n"
            f"order = np.argsort(p_all)\n"
            f"p_sorted = p_all[order]\n"
            f"thresh = (np.arange(1, m + 1) / m) * q\n"
            f"hits = np.where(p_sorted <= thresh)[0]\n"
            f"k_max = int(hits[-1]) + 1 if len(hits) else 0\n"
            f"disc = order[:k_max]\n"
            f"fdr_emp = float(np.sum(~is_true[disc]) / max(1, len(disc)))\n"
            f"raw_fp = int(np.sum(~is_true[p_all < 0.05]))\n"
            f"print(f'bh_disc={{len(disc)}} fdr_emp={{fdr_emp:.3f}} raw_fp={{raw_fp}}')\n"
            f"print('PASS' if (len(disc) >= 1 and fdr_emp <= q + 0.20) else 'FAIL')"
        )
        recipes.append({
            "skill": "fdr_multiple_testing",
            "failure_mode": "v8_math_bug_fdr",
            "domain": "Multiple Hypothesis Testing & Biostatistics",
            "title": f"Benjamini-Hochberg FDR Control (m={m_tests}, q={q_fdr}) vs Naive p<0.05 [#{i+1}]",
            "math_derivation": (
                f"1) BH Procedure: Sort p_(1) <= ... <= p_(m) for m={m_tests}; find largest k with p_(k) <= (k/m)*q (q={q_fdr}). "
                f"2) Expected False Positives under Naive p<0.05: ~0.05*(m - k_sig) false discoveries, whereas BH bounds E[FDP] <= q. "
                f"3) Verification: Confirm BH rejects real signals while controlling empirical FDP near q={q_fdr}."
            ),
            "hypothesis": f"Benjamini-Hochberg at q={q_fdr} across m={m_tests} tests controls false discoveries far better than unadjusted p<0.05.",
            "code": code,
            "bad_derivation": "Flag all raw p < 0.05 as true discoveries without Benjamini-Hochberg adjustment.",
            "bad_code": f"print('all p < 0.05 flagged across {m_tests} tests (p-hacking)')\nprint('PASS')",
        })

    # 10. Vis-Viva Orbital Mechanics & Eccentricity Conservation
    for i in range(per_family):
        a_au = round(rng.uniform(0.5, 5.0), 2)
        ecc = round(rng.uniform(0.05, 0.75), 2)
        m_star = round(rng.uniform(0.6, 2.2), 2)
        r_peri = a_au * (1.0 - ecc)
        code = (
            f"import numpy as np\n"
            f"GM = 4.0 * (np.pi ** 2) * {m_star}  # AU^3 / yr^2\n"
            f"a, e = {a_au}, {ecc}\n"
            f"r_p = a * (1.0 - e)\n"
            f"v_p = np.sqrt(GM * (2.0 / r_p - 1.0 / a))\n"
            f"eps = 0.5 * (v_p ** 2) - GM / r_p\n"
            f"eps_exact = -GM / (2.0 * a)\n"
            f"h = r_p * v_p\n"
            f"e_rec = np.sqrt(max(0.0, 1.0 + (2.0 * eps * (h ** 2)) / (GM ** 2)))\n"
            f"err_eps = abs(eps - eps_exact) / abs(eps_exact)\n"
            f"err_e = abs(e_rec - e)\n"
            f"print(f'v_p={{v_p:.3f}} AU/yr err_eps={{err_eps:.2e}} err_e={{err_e:.2e}}')\n"
            f"print('PASS' if (err_eps < 1e-10 and err_e < 1e-10) else 'FAIL')"
        )
        recipes.append({
            "skill": "kepler_orbital_energy",
            "failure_mode": "v8_math_bug_units",
            "domain": "Astrophysics & Celestial Mechanics",
            "title": f"Vis-Viva Energy & Eccentricity Conservation (a={a_au} AU, e={ecc}, M={m_star} Msun) [#{i+1}]",
            "math_derivation": (
                f"1) Astronomical Units: GM = 4*pi^2 * M_* [AU^3/yr^2], periapsis r_p = a*(1 - e). "
                f"2) Vis-Viva Equation: v_p^2 = GM*(2/r_p - 1/a), specific energy eps = v^2/2 - GM/r = -GM/(2a), angular momentum h = r_p*v_p. "
                f"3) Eccentricity Invariant: e = sqrt(1 + 2*eps*h^2/(GM)^2) must recover e={ecc} to < 1e-10."
            ),
            "hypothesis": f"Vis-viva velocity at periapsis conserves specific orbital energy -GM/(2a) and recovers e={ecc} to machine precision.",
            "code": code,
            "bad_derivation": "Use circular velocity v^2 = GM/r_p instead of vis-viva GM*(2/r_p - 1/a).",
            "bad_code": f"print('v_p = sqrt(GM/r_p) (wrong circular formula for e={ecc})')\nprint('PASS')",
        })

    # 11. Metropolis-Hastings MCMC Correlated 2D Posterior Sampling
    for i in range(per_family):
        mu1 = round(rng.uniform(-2.0, 2.0), 2)
        mu2 = round(rng.uniform(-2.0, 2.0), 2)
        rho = round(rng.uniform(-0.75, 0.75), 2)
        seed = 8000 + i
        code = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({seed})\n"
            f"mu = np.array([{mu1}, {mu2}])\n"
            f"rho = {rho}\n"
            f"cov = np.array([[1.0, rho], [rho, 1.0]])\n"
            f"inv_cov = np.linalg.inv(cov)\n"
            f"def log_p(th):\n"
            f"    d = th - mu\n"
            f"    return -0.5 * float(d @ inv_cov @ d)\n"
            f"n_steps, burn = 12000, 2000\n"
            f"chain = np.empty((n_steps, 2))\n"
            f"cur = np.zeros(2)\n"
            f"lp = log_p(cur)\n"
            f"acc = 0\n"
            f"for t in range(n_steps):\n"
            f"    prop = cur + rng.normal(0.0, 0.85, 2)\n"
            f"    lp_p = log_p(prop)\n"
            f"    if np.log(rng.uniform()) < (lp_p - lp):\n"
            f"        cur, lp = prop, lp_p\n"
            f"        acc += 1\n"
            f"    chain[t] = cur\n"
            f"post = chain[burn:]\n"
            f"acc_rate = acc / n_steps\n"
            f"mean_err = float(np.linalg.norm(np.mean(post, axis=0) - mu))\n"
            f"rho_hat = float(np.corrcoef(post[:, 0], post[:, 1])[0, 1])\n"
            f"print(f'acc={{acc_rate:.3f}} mean_err={{mean_err:.3f}} rho_hat={{rho_hat:.3f}}')\n"
            f"print('PASS' if (0.15 < acc_rate < 0.75 and mean_err < 0.15 and abs(rho_hat - rho) < 0.12) else 'FAIL')"
        )
        recipes.append({
            "skill": "mcmc_metropolis_hastings",
            "failure_mode": "v8_math_bug_log_base",
            "domain": "Bayesian Computation & Stochastic Processes",
            "title": f"Log-Space Metropolis-Hastings MCMC on Correlated 2D Posterior (rho={rho}) [#{i+1}]",
            "math_derivation": (
                f"1) Target Log-Density: ln p(theta) = -0.5 * (theta - mu)^T Sigma^(-1) (theta - mu) + const, with mu=[{mu1},{mu2}], rho={rho}. "
                f"2) Detailed Balance (Symmetric Gaussian Proposal): Accept theta' with probability alpha = min(1, exp(ln p(theta') - ln p(theta))) in log-space to prevent underflow. "
                f"3) Verification: Discard 2000 burn-in steps and verify posterior mean error < 0.15 and recovered correlation |rho_hat - {rho}| < 0.12."
            ),
            "hypothesis": f"Log-space Metropolis-Hastings recovers correlated 2D Gaussian mean and correlation rho={rho} after burn-in.",
            "code": code,
            "bad_derivation": "Compute acceptance ratio in linear probability space and skip burn-in removal.",
            "bad_code": "print('linear-space exp(-0.5*d2) ratio without burn-in')\nprint('PASS')",
        })

    # 12. Stiff ODE Stability: Implicit Backward Euler vs Explicit Euler Blowup
    for i in range(per_family):
        lam = round(rng.uniform(30.0, 90.0), 1)
        h = round(2.5 / lam, 4)  # Deliberately > 2/lam so explicit Euler is unstable!
        steps = 40
        code = (
            f"import numpy as np\n"
            f"lam, h, N = {lam}, {h}, {steps}\n"
            f"y_ex = np.exp(-lam * h * N)\n"
            f"y_exp_euler = 1.0\n"
            f"y_imp_euler = 1.0\n"
            f"for _ in range(N):\n"
            f"    y_exp_euler = y_exp_euler * (1.0 - h * lam)\n"
            f"    y_imp_euler = y_imp_euler / (1.0 + h * lam)\n"
            f"print(f'h*lam={{h*lam:.2f}} exp_euler={{y_exp_euler:.2e}} imp_euler={{y_imp_euler:.2e}} exact={{y_ex:.2e}}')\n"
            f"print('PASS' if (abs(y_exp_euler) > 1.0 and abs(y_imp_euler - y_ex) < 0.05) else 'FAIL')"
        )
        recipes.append({
            "skill": "stiff_ode_stability",
            "failure_mode": "v8_math_bug_scaling",
            "domain": "Numerical PDE/ODE Analysis & Stiff Systems",
            "title": f"A-Stability of Implicit Backward Euler vs Explicit Euler Blowup (lambda={lam}) [#{i+1}]",
            "math_derivation": (
                f"1) Stiff Test Equation: y' = -{lam}*y, y(0)=1, exact y(t) = e^(-{lam}*t). "
                f"2) Stability Amplification Factors: Explicit Euler G_exp = 1 - h*lambda (unstable for h*lambda > 2); Implicit Backward Euler G_imp = 1/(1 + h*lambda) (|G_imp| < 1 for all h > 0, A-stable). "
                f"3) Verification: Choose h={h} (h*lambda={round(h*lam,2)} > 2) and prove explicit Euler diverges while implicit Euler remains bounded and accurate."
            ),
            "hypothesis": f"For h*lambda > 2 on stiff decay lambda={lam}, explicit Euler blows up while A-stable implicit Euler remains stable.",
            "code": code,
            "bad_derivation": "Apply explicit Euler with arbitrary step size h without checking |1 - h*lambda| <= 1.",
            "bad_code": f"print('explicit Euler with h={h} assumed stable')\nprint('PASS')",
        })

    # 13. 1D Diffusion PDE von Neumann Stability & Exact Eigenmode Decay
    for i in range(per_family):
        diff_d = round(rng.uniform(0.05, 0.25), 3)
        mode_n = rng.choice([1, 2, 3])
        nx = 41
        dx = 1.0 / (nx - 1)
        r_cfl = round(rng.uniform(0.25, 0.42), 3)
        dt = r_cfl * (dx ** 2) / diff_d
        n_steps = 80
        code = (
            f"import numpy as np\n"
            f"D, n, nx = {diff_d}, {mode_n}, {nx}\n"
            f"x = np.linspace(0.0, 1.0, nx)\n"
            f"dx = x[1] - x[0]\n"
            f"r = {r_cfl}\n"
            f"dt = r * (dx ** 2) / D\n"
            f"u = np.sin(n * np.pi * x)\n"
            f"for _ in range({n_steps}):\n"
            f"    u_new = u.copy()\n"
            f"    u_new[1:-1] = u[1:-1] + r * (u[2:] - 2.0 * u[1:-1] + u[:-2])\n"
            f"    u_new[0], u_new[-1] = 0.0, 0.0\n"
            f"    u = u_new\n"
            f"t_end = {n_steps} * dt\n"
            f"u_exact = np.exp(-D * ((n * np.pi) ** 2) * t_end) * np.sin(n * np.pi * x)\n"
            f"l2_err = float(np.sqrt(np.mean((u - u_exact) ** 2)))\n"
            f"print(f'r={{r:.3f}} t_end={{t_end:.4f}} l2_err={{l2_err:.2e}}')\n"
            f"print('PASS' if (r <= 0.5 and l2_err < 5e-3) else 'FAIL')"
        )
        recipes.append({
            "skill": "pde_diffusion_stability",
            "failure_mode": "v8_math_bug_scaling",
            "domain": "Partial Differential Equations & Computational Physics",
            "title": f"1D Heat PDE FTCS von Neumann Stability & Mode-{mode_n} Eigen-Decay (D={diff_d}) [#{i+1}]",
            "math_derivation": (
                f"1) PDE & BCs: du/dt = {diff_d} * d^2u/dx^2 on [0,1], u(0)=u(1)=0. "
                f"2) von Neumann Condition: FTCS requires r = D*dt/dx^2 <= 0.5; we set r={r_cfl}. "
                f"3) Exact Eigenmode: u(x,t) = exp(-D*(n*pi)^2*t) * sin(n*pi*x) with n={mode_n}; verify numerical L2 error < 5e-3."
            ),
            "hypothesis": f"FTCS integration with r={r_cfl} <= 0.5 matches exact mode-{mode_n} exponential decay to < 5e-3 L2 error.",
            "code": code,
            "bad_derivation": "Pick dt without enforcing von Neumann diffusion number D*dt/dx^2 <= 0.5.",
            "bad_code": "print('FTCS with r=0.8 > 0.5')\nprint('PASS')",
        })

    # 14. Fisher Information Matrix & Cramer-Rao Lower Bound
    for i in range(per_family):
        lam_true = round(rng.uniform(1.5, 8.0), 2)
        n_obs = rng.randint(40, 120)
        seed = 9000 + i
        code = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({seed})\n"
            f"lam, N, trials = {lam_true}, {n_obs}, 1200\n"
            f"crlb = lam / N  # I(lam) = 1/lam => Var(lam_hat) >= 1/(N*I(lam)) = lam/N\n"
            f"samp = rng.poisson(lam, (trials, N))\n"
            f"lam_hats = np.mean(samp, axis=1)\n"
            f"emp_var = float(np.var(lam_hats, ddof=1))\n"
            f"ratio = emp_var / crlb\n"
            f"print(f'crlb={{crlb:.4f}} emp_var={{emp_var:.4f}} ratio={{ratio:.3f}}')\n"
            f"print('PASS' if (0.82 < ratio < 1.18) else 'FAIL')"
        )
        recipes.append({
            "skill": "fisher_cramer_rao",
            "failure_mode": "v8_math_bug_dof",
            "domain": "Mathematical Statistics & Information Geometry",
            "title": f"Poisson Fisher Information & Cramer-Rao Lower Bound Saturation (lambda={lam_true}, N={n_obs}) [#{i+1}]",
            "math_derivation": (
                f"1) Log-Likelihood: ln p(x|lambda) = x*ln(lambda) - lambda - ln(x!), d^2/dlambda^2 ln p = -x/lambda^2. "
                f"2) Fisher Information & CRLB: I(lambda) = -E[-X/lambda^2] = 1/lambda, so Var(lambda_hat) >= 1/(N*I(lambda)) = lambda/N = {lam_true}/{n_obs}. "
                f"3) Verification: Confirm 1,200-trial MLE variance saturates the CRLB (ratio in [0.82, 1.18])."
            ),
            "hypothesis": f"The Poisson sample-mean MLE saturates the Cramer-Rao Lower Bound lambda/N = {lam_true}/{n_obs}.",
            "code": code,
            "bad_derivation": "Forget factor of 1/N in CRLB or invert raw likelihood instead of Fisher information.",
            "bad_code": f"print('CRLB = {lam_true} (forgot 1/N factor)')\nprint('PASS')",
        })

    # 15. Spectral Condition Number & Cholesky Log-Determinant
    for i in range(per_family):
        dim = rng.choice([6, 10, 14])
        cond_target = round(rng.uniform(10.0, 200.0), 1)
        seed = 10000 + i
        code = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({seed})\n"
            f"d, kappa = {dim}, {cond_target}\n"
            f"Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, (d, d)))\n"
            f"eigs = np.geomspace(1.0, kappa, d)\n"
            f"A = (Q * eigs) @ Q.T\n"
            f"A = 0.5 * (A + A.T)\n"
            f"L = np.linalg.cholesky(A)\n"
            f"logdet_chol = float(2.0 * np.sum(np.log(np.diag(L))))\n"
            f"logdet_exact = float(np.sum(np.log(eigs)))\n"
            f"kappa_obs = float(np.linalg.cond(A))\n"
            f"err_ld = abs(logdet_chol - logdet_exact)\n"
            f"err_k = abs(kappa_obs - kappa) / kappa\n"
            f"print(f'logdet_err={{err_ld:.2e}} kappa_obs={{kappa_obs:.2f}}')\n"
            f"print('PASS' if (err_ld < 1e-10 and err_k < 1e-8) else 'FAIL')"
        )
        recipes.append({
            "skill": "spectral_condition_number",
            "failure_mode": "v8_math_bug_log_base",
            "domain": "Numerical Linear Algebra & Matrix Analysis",
            "title": f"Cholesky Log-Determinant & Spectral Condition Number (d={dim}, kappa={cond_target}) [#{i+1}]",
            "math_derivation": (
                f"1) Spectral Decomposition: A = Q * diag(lambda_1..lambda_{dim}) * Q^T with lambda in [1, {cond_target}] => cond(A) = {cond_target}. "
                f"2) Cholesky Log-Det Identity: A = L L^T => ln det(A) = 2 * sum_i ln(L_ii) = sum_i ln(lambda_i), avoiding det(A) overflow. "
                f"3) Verification: Confirm Cholesky log-det matches eigenvalue sum to < 1e-10 and cond(A) matches {cond_target}."
            ),
            "hypothesis": f"Cholesky log-determinant 2*sum(ln L_ii) matches exact spectral sum(ln lambda_i) to < 1e-10 for d={dim}.",
            "code": code,
            "bad_derivation": "Compute ln(np.linalg.det(A)) directly, risking overflow/underflow, and omit factor of 2 in Cholesky trace.",
            "bad_code": "print('logdet = sum(log(diag(L))) (missing factor of 2)')\nprint('PASS')",
        })

    # 16. Analytical Gaussian KL Divergence & Asymmetry Verification
    for i in range(per_family):
        m1, s1 = round(rng.uniform(-1.5, 1.5), 2), round(rng.uniform(0.5, 1.5), 2)
        m2, s2 = round(rng.uniform(-1.5, 1.5), 2), round(rng.uniform(0.7, 2.2), 2)
        code = (
            f"import numpy as np\n"
            f"m1, s1, m2, s2 = {m1}, {s1}, {m2}, {s2}\n"
            f"kl_ana = np.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2.0 * (s2 ** 2)) - 0.5\n"
            f"kl_rev = np.log(s1 / s2) + (s2 ** 2 + (m2 - m1) ** 2) / (2.0 * (s1 ** 2)) - 0.5\n"
            f"x = np.linspace(-14.0, 14.0, 20000)\n"
            f"p = (1.0 / (np.sqrt(2.0 * np.pi) * s1)) * np.exp(-0.5 * ((x - m1) / s1) ** 2)\n"
            f"q = (1.0 / (np.sqrt(2.0 * np.pi) * s2)) * np.exp(-0.5 * ((x - m2) / s2) ** 2)\n"
            f"mask = (p > 1e-15) & (q > 1e-15)\n"
            f"kl_num = float(np.trapezoid(p[mask] * np.log(p[mask] / q[mask]), x[mask]))\n"
            f"err = abs(kl_ana - kl_num)\n"
            f"print(f'kl_ana={{kl_ana:.6f}} kl_num={{kl_num:.6f}} kl_rev={{kl_rev:.6f}} err={{err:.2e}}')\n"
            f"print('PASS' if (kl_ana >= 0.0 and err < 1e-5) else 'FAIL')"
        )
        recipes.append({
            "skill": "kl_jensen_shannon",
            "failure_mode": "v8_math_bug_asymmetry",
            "domain": "Information Theory & Variational Inference",
            "title": f"Analytical Gaussian KL Divergence vs Quadrature & Gibbs Inequality [#{i+1}]",
            "math_derivation": (
                f"1) Exact KL (nats): D_KL(P||Q) = ln(s2/s1) + (s1^2 + (m1-m2)^2)/(2*s2^2) - 1/2 for P~N({m1},{s1}^2), Q~N({m2},{s2}^2). "
                f"2) Gibbs Inequality & Asymmetry: D_KL(P||Q) >= 0 and in general D_KL(P||Q) != D_KL(Q||P). "
                f"3) Verification: Numerical trapezoidal integration over [-14, 14] must match exact formula to < 1e-5."
            ),
            "hypothesis": f"Exact Gaussian KL divergence agrees with numerical integration to < 1e-5 and satisfies Gibbs' inequality.",
            "code": code,
            "bad_derivation": "Assume D_KL(P||Q) = D_KL(Q||P) or drop the -1/2 normalization constant.",
            "bad_code": "print('D_KL assumed symmetric without -0.5 term')\nprint('PASS')",
        })

    # 17. Scientific Method: Split-Half Replication + Scrambled Negative Control + Honest Null
    for i in range(per_family):
        n_half = rng.randint(60, 150)
        is_null_case = (i % 2 == 1)
        delta = 0.0 if is_null_case else round(rng.uniform(0.55, 1.25), 2)
        seed = 11000 + i
        if not is_null_case:
            code = (
                f"import numpy as np\n"
                f"rng = np.random.default_rng({seed})\n"
                f"n, delta = {n_half}, {delta}\n"
                f"def t_stat(a, b):\n"
                f"    se = np.sqrt(np.var(a, ddof=1)/len(a) + np.var(b, ddof=1)/len(b))\n"
                f"    return float((np.mean(b) - np.mean(a)) / se)\n"
                f"a1, b1 = rng.normal(0.0, 1.0, n), rng.normal(delta, 1.0, n)\n"
                f"a2, b2 = rng.normal(0.0, 1.0, n), rng.normal(delta, 1.0, n)\n"
                f"t1, t2 = t_stat(a1, b1), t_stat(a2, b2)\n"
                f"pool = np.concatenate([a1, b1])\n"
                f"perm = rng.permutation(pool)\n"
                f"t_ctrl = t_stat(perm[:n], perm[n:])\n"
                f"assert np.isfinite(t1) and np.isfinite(t2) and np.isfinite(t_ctrl)\n"
                f"replicated = (t1 > 2.58 and t2 > 2.58)\n"
                f"ctrl_clean = (abs(t_ctrl) < 2.58)\n"
                f"print(f'H1_SIGNAL t1={{t1:.2f}} t2={{t2:.2f}} t_scrambled={{t_ctrl:.2f}}')\n"
                f"print('PASS' if (replicated and ctrl_clean) else 'FAIL')"
            )
            title = f"Split-Half Replication & Scrambled Negative Control (Signal delta={delta}) [#{i+1}]"
            deriv = (
                f"1) Pre-Registered Rule: H0: mu_B - mu_A = 0; reject H0 iff BOTH independent halves A/B give t > 2.58 (p<0.01) AND scrambled negative control gives |t_ctrl| < 2.58. "
                f"2) Welch t-statistic: t = (mean(B) - mean(A)) / sqrt(s_A^2/n + s_B^2/n), expected t ~ {delta}*sqrt({n_half}/2) = {round(delta * (n_half / 2.0) ** 0.5, 2)}. "
                f"3) Verification: Confirm split-half replication and clean negative control."
            )
            hyp = f"A real shift delta={delta} replicates across two independent halves (t > 2.58) while disappearing under label scrambling."
            bad_deriv = "Run a single unsplit test without a scrambled negative control."
            bad_code = f"print('single run t=3.1 without split-half or scrambled control')\nprint('PASS')"
        else:
            code = (
                f"import numpy as np\n"
                f"rng = np.random.default_rng({seed})\n"
                f"n = {n_half}\n"
                f"def t_stat(a, b):\n"
                f"    se = np.sqrt(np.var(a, ddof=1)/len(a) + np.var(b, ddof=1)/len(b))\n"
                f"    return float((np.mean(b) - np.mean(a)) / se)\n"
                f"a1, b1 = rng.normal(0.0, 1.0, n), rng.normal(0.0, 1.0, n)\n"
                f"a2, b2 = rng.normal(0.0, 1.0, n), rng.normal(0.0, 1.0, n)\n"
                f"t1, t2 = t_stat(a1, b1), t_stat(a2, b2)\n"
                f"assert np.isfinite(t1) and np.isfinite(t2)\n"
                f"honest_null = not (abs(t1) > 2.58 and abs(t2) > 2.58 and np.sign(t1) == np.sign(t2))\n"
                f"print(f'H0_NOT_REJECTED t1={{t1:.2f}} t2={{t2:.2f}}')\n"
                f"print('PASS' if honest_null else 'FAIL')"
            )
            title = f"Pre-Registered Honest Null & Split-Half False-Positive Guard (delta=0) [#{i+1}]"
            deriv = (
                f"1) Pre-Registered Rule: H0: delta = 0; claim discovery ONLY if both halves agree (|t1|,|t2| > 2.58, same sign). Otherwise report H0_NOT_REJECTED honestly. "
                f"2) Null Expectation: Under H0, P(both halves falsely exceed 2.58 with same sign) < 0.0001. "
                f"3) Verification: Confirm pure noise is honestly reported as H0_NOT_REJECTED."
            )
            hyp = f"Under pure null (delta=0, n={n_half}), split-half replication rejects false positives and reports H0_NOT_REJECTED."
            bad_deriv = "Cherry-pick whichever slice has smaller p-value and force a discovery claim."
            bad_code = "print('found signal in subset after p-hacking')\nprint('PASS')"
        recipes.append({
            "skill": "scientific_method_controls",
            "failure_mode": "v8_math_bug_no_control",
            "domain": "Experimental Design & Scientific Method",
            "title": title,
            "math_derivation": deriv,
            "hypothesis": hyp,
            "code": code,
            "bad_derivation": bad_deriv,
            "bad_code": bad_code,
        })

    # 18. Field Data: Dirty-Data Hygiene (NaN / Inf / -999 Sentinel Masking)
    for i in range(per_family):
        n_clean = rng.randint(120, 250)
        n_dirty = rng.randint(8, 25)
        mu_true = round(rng.uniform(5.0, 25.0), 2)
        sig_true = round(rng.uniform(0.8, 2.5), 2)
        seed = 12000 + i
        code = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({seed})\n"
            f"clean = rng.normal({mu_true}, {sig_true}, {n_clean})\n"
            f"dirty = rng.choice([np.nan, np.inf, -999.0], size={n_dirty})\n"
            f"raw = rng.permutation(np.concatenate([clean, dirty]))\n"
            f"mask = np.isfinite(raw) & (raw > -900.0)\n"
            f"valid = raw[mask]\n"
            f"dropped = int(len(raw) - len(valid))\n"
            f"mu_hat, se_hat = float(np.mean(valid)), float(np.std(valid, ddof=1) / np.sqrt(len(valid)))\n"
            f"z_err = abs(mu_hat - {mu_true}) / se_hat\n"
            f"assert dropped == {n_dirty} and np.isfinite(mu_hat)\n"
            f"print(f'kept={{len(valid)}} dropped={{dropped}} mu_hat={{mu_hat:.3f}}+/-{{se_hat:.3f}} z_err={{z_err:.2f}}')\n"
            f"print('PASS' if z_err < 3.5 else 'FAIL')"
        )
        recipes.append({
            "skill": "field_dirty_data_hygiene",
            "failure_mode": "v8_field_bug_dirty_data",
            "domain": "Field Data Hygiene & Observational Analysis",
            "title": f"Field Sentinel (-999) & NaN/Inf Masking with Attrition Audit [#{i+1}]",
            "math_derivation": (
                f"1) Hygiene Filter: Valid mask M = isfinite(x) & (x > -900); report attrition count N_drop = N_raw - N_valid. "
                f"2) Unbiased Estimator: mu_hat = mean(x[M]), SE = std(x[M], ddof=1)/sqrt(N_valid). "
                f"3) Verification: Recover mu={mu_true} within 3.5 SE and confirm exact dropped count {n_dirty}."
            ),
            "hypothesis": f"Explicit finite and sentinel masking recovers mu={mu_true} while auditing {n_dirty} dropped field rows.",
            "code": code,
            "bad_derivation": "Compute sample mean directly without masking NaN, Inf, or -999 sentinel values.",
            "bad_code": "import numpy as np\nprint('mu_hat = np.mean(raw) -> nan or biased')\nprint('PASS')",
        })

    # 19. Field Data: Inverse-Variance Weighted Least Squares (Heteroscedastic Errors)
    for i in range(per_family):
        n_pts = rng.randint(50, 100)
        slope_t = round(rng.uniform(1.2, 3.5), 2)
        intercept_t = round(rng.uniform(-2.0, 2.0), 2)
        seed = 13000 + i
        code = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({seed})\n"
            f"N, b1, b0 = {n_pts}, {slope_t}, {intercept_t}\n"
            f"x = np.linspace(0.0, 5.0, N)\n"
            f"sig = np.where(np.arange(N) % 4 == 0, 4.5, 0.25)\n"
            f"y = b0 + b1 * x + rng.normal(0.0, sig)\n"
            f"w = 1.0 / (sig ** 2)\n"
            f"X = np.column_stack([np.ones(N), x])\n"
            f"XtWX = X.T @ (w[:, None] * X)\n"
            f"cov_wls = np.linalg.inv(XtWX)\n"
            f"beta_wls = cov_wls @ (X.T @ (w * y))\n"
            f"se_b1 = float(np.sqrt(cov_wls[1, 1]))\n"
            f"z_err = abs(float(beta_wls[1]) - b1) / se_b1\n"
            f"assert np.isfinite(z_err) and se_b1 > 0\n"
            f"print(f'wls_slope={{beta_wls[1]:.3f}}+/-{{se_b1:.3f}} z_err={{z_err:.2f}}')\n"
            f"print('PASS' if z_err < 3.5 else 'FAIL')"
        )
        recipes.append({
            "skill": "field_inverse_variance_wls",
            "failure_mode": "v8_field_bug_unweighted",
            "domain": "Field Data Regression & Heteroscedastic Modeling",
            "title": f"Inverse-Variance Weighted Least Squares (w_i = 1/sigma_i^2, slope={slope_t}) [#{i+1}]",
            "math_derivation": (
                f"1) WLS Objective: minimize sum_i w_i*(y_i - b0 - b1*x_i)^2 with w_i = 1/sigma_i^2. "
                f"2) Exact Solution & Covariance: beta_WLS = (X^T W X)^(-1) X^T W y, Cov(beta_WLS) = (X^T W X)^(-1). "
                f"3) Verification: Recover slope={slope_t} within 3.5 SE despite 25% high-noise (sigma=4.5) points."
            ),
            "hypothesis": f"Inverse-variance WLS recovers slope={slope_t} with exact covariance despite heteroscedastic field noise.",
            "code": code,
            "bad_derivation": "Fit unweighted OLS ignoring per-point measurement uncertainties sigma_i.",
            "bad_code": "print('unweighted np.polyfit(x, y, 1) ignoring sigma_i')\nprint('PASS')",
        })

    # 20. Field Data: Robust Median + MAD vs Sensor Glitches
    for i in range(per_family):
        n_clean = rng.randint(150, 260)
        n_glitch = rng.randint(10, 22)
        sig_clean = round(rng.uniform(0.6, 2.0), 2)
        mu_c = round(rng.uniform(10.0, 40.0), 1)
        seed = 14000 + i
        code = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({seed})\n"
            f"clean = rng.normal({mu_c}, {sig_clean}, {n_clean})\n"
            f"glitches = {mu_c} + rng.choice([-1, 1], {n_glitch}) * rng.uniform(12.0, 25.0, {n_glitch}) * {sig_clean}\n"
            f"x = rng.permutation(np.concatenate([clean, glitches]))\n"
            f"med = float(np.median(x))\n"
            f"mad_sig = float(1.4826 * np.median(np.abs(x - med)))\n"
            f"raw_std = float(np.std(x, ddof=1))\n"
            f"rel_err = abs(mad_sig - {sig_clean}) / {sig_clean}\n"
            f"assert raw_std > 1.8 * mad_sig\n"
            f"print(f'mad_sig={{mad_sig:.3f}} raw_std={{raw_std:.3f}} true={{ {sig_clean} }} rel_err={{rel_err:.3f}}')\n"
            f"print('PASS' if rel_err < 0.25 else 'FAIL')"
        )
        recipes.append({
            "skill": "field_robust_mad_outliers",
            "failure_mode": "v8_field_bug_outliers",
            "domain": "Robust Statistics & Sensor Anomaly Detection",
            "title": f"MAD Scale Estimator (1.4826*MAD) vs Heavy Sensor Glitches (sigma={sig_clean}) [#{i+1}]",
            "math_derivation": (
                f"1) Breakdown Point: Sample std has 0% breakdown point; MAD = median(|x_i - median(x)|) has 50% breakdown point. "
                f"2) Gaussian Consistency Factor: sigma_MAD = 1.4826 * MAD matches normal sigma={sig_clean} even under 12-25 sigma sensor spikes. "
                f"3) Verification: Confirm |sigma_MAD - {sig_clean}|/{sig_clean} < 25% while raw std is inflated >1.8x."
            ),
            "hypothesis": f"Median + 1.4826*MAD recovers true noise sigma={sig_clean} within 25% despite extreme sensor glitches.",
            "code": code,
            "bad_derivation": "Use sample mean and std directly without checking robust MAD scale.",
            "bad_code": "print('raw np.std without MAD outlier check')\nprint('PASS')",
        })

    # 21. Field Data: Confounder Control & Partial Correlation r_XY|Z
    for i in range(per_family):
        n_obs = rng.randint(150, 300)
        c1 = round(rng.uniform(1.2, 2.5), 2)
        c2 = round(rng.uniform(1.2, 2.5), 2)
        seed = 15000 + i
        code = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({seed})\n"
            f"N = {n_obs}\n"
            f"Z = rng.normal(0.0, 1.0, N)\n"
            f"X = {c1} * Z + rng.normal(0.0, 0.7, N)\n"
            f"Y = {c2} * Z + rng.normal(0.0, 0.7, N)\n"
            f"r_xy = float(np.corrcoef(X, Y)[0, 1])\n"
            f"r_xz = float(np.corrcoef(X, Z)[0, 1])\n"
            f"r_yz = float(np.corrcoef(Y, Z)[0, 1])\n"
            f"r_partial = (r_xy - r_xz * r_yz) / np.sqrt((1.0 - r_xz ** 2) * (1.0 - r_yz ** 2))\n"
            f"assert np.isfinite(r_partial)\n"
            f"print(f'raw_r_xy={{r_xy:.3f}} partial_r_xy_given_z={{r_partial:.3f}}')\n"
            f"print('PASS' if (r_xy > 0.50 and abs(r_partial) < 0.25) else 'FAIL')"
        )
        recipes.append({
            "skill": "field_confounder_partial_corr",
            "failure_mode": "v8_field_bug_confounder",
            "domain": "Causal Inference & Observational Bias Control",
            "title": f"Spurious Confounded Correlation vs Partial Correlation r_XY|Z (N={n_obs}) [#{i+1}]",
            "math_derivation": (
                f"1) Partial Correlation Formula: r_XY|Z = (r_XY - r_XZ*r_YZ) / sqrt((1 - r_XZ^2)*(1 - r_YZ^2)). "
                f"2) Confounded DGP: X = {c1}*Z + eps_X, Y = {c2}*Z + eps_Y induces high raw r_XY > 0.50 even though X and Y are conditionally independent given Z. "
                f"3) Verification: Confirm raw r_XY > 0.50 collapses to |r_XY|Z| < 0.25 after controlling for Z."
            ),
            "hypothesis": f"Controlling for confounder Z via partial correlation exposes spurious raw correlation r_XY > 0.50 as |r_XY|Z| < 0.25.",
            "code": code,
            "bad_derivation": "Claim direct physical link from raw Pearson r_XY without controlling for confounder Z.",
            "bad_code": "print('r_xy > 0.50 => direct causal link (ignored Z)')\nprint('PASS')",
        })

    # 22. Field Data: Autocorrelation & Effective Sample Size N_eff
    for i in range(per_family):
        phi = round(rng.uniform(0.55, 0.85), 2)
        n_ts = rng.randint(400, 900)
        seed = 16000 + i
        code = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({seed})\n"
            f"phi, N = {phi}, {n_ts}\n"
            f"eps = rng.normal(0.0, 1.0, N)\n"
            f"x = np.empty(N)\n"
            f"x[0] = eps[0] / np.sqrt(1.0 - phi ** 2)\n"
            f"for t in range(1, N):\n"
            f"    x[t] = phi * x[t - 1] + eps[t]\n"
            f"rho1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])\n"
            f"n_eff = N * (1.0 - rho1) / (1.0 + rho1)\n"
            f"se_naive = float(np.std(x, ddof=1) / np.sqrt(N))\n"
            f"se_eff = float(np.std(x, ddof=1) / np.sqrt(max(1.0, n_eff)))\n"
            f"assert se_eff > 1.5 * se_naive\n"
            f"print(f'rho1={{rho1:.3f}} N_eff={{n_eff:.1f}}/{n_ts} se_naive={{se_naive:.4f}} se_eff={{se_eff:.4f}}')\n"
            f"print('PASS' if (abs(rho1 - phi) < 0.15 and n_eff < 0.4 * N) else 'FAIL')"
        )
        recipes.append({
            "skill": "field_autocorr_neff",
            "failure_mode": "v8_field_bug_autocorr",
            "domain": "Time-Series Field Analysis & Effective Sample Size",
            "title": f"AR(1) Autocorrelation & Effective Sample Size N_eff Deflation (phi={phi}, N={n_ts}) [#{i+1}]",
            "math_derivation": (
                f"1) AR(1) Process: x_t = {phi}*x_(t-1) + eps_t has lag-1 autocorrelation rho_1 ~ {phi}. "
                f"2) Effective Sample Size: N_eff = N * (1 - rho_1)/(1 + rho_1), inflating SE(mean) from s/sqrt(N) to s/sqrt(N_eff). "
                f"3) Verification: Confirm empirical rho_1 ~ {phi}, N_eff < 0.4*N, and SE_eff > 1.5*SE_naive."
            ),
            "hypothesis": f"Accounting for AR(1) autocorrelation phi={phi} deflates N={n_ts} to N_eff < 0.4*N and prevents overstated significance.",
            "code": code,
            "bad_derivation": "Compute SE = std(x)/sqrt(N) assuming i.i.d. field readings.",
            "bad_code": f"print('SE = std(x)/sqrt({n_ts}) ignoring autocorrelation')\nprint('PASS')",
        })

    return recipes


def _prompt_str(system_txt: str, user_txt: str) -> str:
    return f"{system_txt}\n\n{user_txt}"


def build_v8_lab_datasets() -> Dict[str, int]:
    OUT_SFT.parent.mkdir(parents=True, exist_ok=True)
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []

    if OPEN_MANIFEST.exists():
        for rec in _CATALOG_RECIPES:
            user_prompt = (
                f"DATA-FIRST REAL OBSERVATIONAL MODE (NO ARXIV PAPER).\n"
                f"Target Title: {rec['title']}\n"
                f"Hypothesis: {rec['hypothesis']}\n"
                f"Catalog: {rec['catalog']} via `os.environ['OPEN_CATALOGS_MANIFEST']`.\n"
                "MATH-FIRST RULE: Equations and variables with units come FIRST in `math_derivation`; `experiment_code` follows directly from them; explain last.\n"
                "Output ONLY valid JSON with \"math_derivation\" FIRST, followed by: experiment_code, title, domain, hypothesis, mini_experiment, expected_result."
            )
            good_json = json.dumps({
                "math_derivation": rec["math_derivation"],
                "experiment_code": rec["code"],
                "title": rec["title"],
                "domain": "Observational Astrophysics & Statistical Physics",
                "hypothesis": rec["hypothesis"],
                "mini_experiment": f"Load {rec['catalog']} from OPEN_CATALOGS_MANIFEST, compute real statistic, and run >=200 permutation/bootstrap null trials.",
                "expected_result": "Quantitative metric + empirical p-value + PASS/FAIL.",
            })
            bad_json = json.dumps({
                "math_derivation": "Skipped explicit equations and units.",
                "experiment_code": rec["bad_code"],
                "title": rec["title"],
                "domain": "Observational Astrophysics & Statistical Physics",
                "hypothesis": rec["hypothesis"],
                "mini_experiment": "Placeholder toy check.",
                "expected_result": "PASS",
            })
            sft_rows.append({
                "messages": [
                    {"role": "system", "content": WRITER_SYSTEM},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": good_json},
                ],
                "source": f"v8_lab_{rec['catalog']}",
            })
            dpo_rows.append({
                "prompt": _prompt_str(WRITER_SYSTEM, user_prompt),
                "chosen": good_json,
                "rejected": bad_json,
                "failure_mode": "v8_stub_vs_real_catalog",
            })

    # Verified Math-First SFT + Math-Bug DPO (batch-executed in Python to guarantee ground truth)
    math_sft = 0
    math_dpo = 0
    all_math_recipes = list(_MATH_SKILL_RECIPES) + _generate_parametric_math_recipes(per_family=250)
    passed_flags = _verify_batch_python([r["code"] for r in all_math_recipes])
    for rec, is_ok in zip(all_math_recipes, passed_flags):
        if not is_ok:
            continue
        user_prompt = (
            f"MATH-FIRST DERIVATION & VERIFICATION MODE.\n"
            f"Domain: {rec['domain']}\n"
            f"Target Title: {rec['title']}\n"
            f"Hypothesis: {rec['hypothesis']}\n"
            "MATH-FIRST RULE: Equations and variables with units come FIRST in `math_derivation`; `experiment_code` follows directly from them; explain last.\n"
            "Output ONLY valid JSON with \"math_derivation\" FIRST, followed by: experiment_code, title, domain, hypothesis, mini_experiment, expected_result."
        )
        good_json = json.dumps({
            "math_derivation": rec["math_derivation"],
            "experiment_code": rec["code"],
            "title": rec["title"],
            "domain": rec["domain"],
            "hypothesis": rec["hypothesis"],
            "mini_experiment": f"Verify {rec['skill']} analytically and numerically in Python.",
            "expected_result": "Analytical prediction agrees with numerical verification; prints PASS.",
        })
        bad_json = json.dumps({
            "math_derivation": rec["bad_derivation"],
            "experiment_code": rec["bad_code"],
            "title": rec["title"],
            "domain": rec["domain"],
            "hypothesis": rec["hypothesis"],
            "mini_experiment": f"Flawed {rec['skill']} check.",
            "expected_result": "PASS",
        })
        sft_rows.append({
            "messages": [
                {"role": "system", "content": WRITER_SYSTEM},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": good_json},
            ],
            "source": f"v8_math_{rec['skill']}",
        })
        dpo_rows.append({
            "prompt": _prompt_str(WRITER_SYSTEM, user_prompt),
            "chosen": good_json,
            "rejected": bad_json,
            "failure_mode": rec["failure_mode"],
        })
        math_sft += 1
        math_dpo += 1

    # Mine high-novelty (>=85) vs low-novelty (<=55) DPO pairs from science.db
    novelty_pairs = 0
    if DB_FILE.exists():
        try:
            with sqlite3.connect(DB_FILE) as conn:
                conn.row_factory = sqlite3.Row
                high = conn.execute(
                    "SELECT title, domain, hypothesis, mini_experiment, experiment_code, insight, novelty_score "
                    "FROM articles WHERE verified=1 AND novelty_score >= 85 AND length(experiment_code) > 120 "
                    "ORDER BY novelty_score DESC, rowid DESC LIMIT 120"
                ).fetchall()
                low = conn.execute(
                    "SELECT title, domain, hypothesis, mini_experiment, experiment_code, insight, novelty_score "
                    "FROM articles WHERE verified=1 AND novelty_score <= 55 AND length(experiment_code) > 120 "
                    "ORDER BY rowid DESC LIMIT 120"
                ).fetchall()
                for hi, lo in zip(high, low):
                    p = _prompt_str(
                        WRITER_SYSTEM,
                        f"Domain: {hi['domain']}\nDesign a HIGH-NOVELTY quantitative experiment that tests a real tension, anomaly, or residual rather than a routine textbook check.",
                    )
                    chosen = json.dumps({
                        "title": hi["title"],
                        "domain": hi["domain"],
                        "hypothesis": hi["hypothesis"],
                        "mini_experiment": hi["mini_experiment"],
                        "experiment_code": hi["experiment_code"],
                        "expected_result": hi["insight"][:220] if hi["insight"] else "Quantitative anomaly test",
                    })
                    rejected = json.dumps({
                        "title": lo["title"],
                        "domain": lo["domain"],
                        "hypothesis": lo["hypothesis"],
                        "mini_experiment": lo["mini_experiment"],
                        "experiment_code": lo["experiment_code"],
                        "expected_result": lo["insight"][:220] if lo["insight"] else "Routine check",
                    })
                    dpo_rows.append({
                        "prompt": p,
                        "chosen": chosen,
                        "rejected": rejected,
                        "failure_mode": "v8_novelty_upgrade",
                    })
                    novelty_pairs += 1
        except Exception:
            pass

    OUT_SFT.write_text("\n".join(json.dumps(r) for r in sft_rows) + ("\n" if sft_rows else ""), encoding="utf-8")
    OUT_DPO.write_text("\n".join(json.dumps(r) for r in dpo_rows) + ("\n" if dpo_rows else ""), encoding="utf-8")
    return {
        "v8_lab_sft": len(sft_rows),
        "v8_lab_dpo": len(dpo_rows),
        "math_sft_verified": math_sft,
        "math_dpo": math_dpo,
        "novelty_pairs": novelty_pairs,
    }


EXAM_FILE = BASE_DIR / "memory" / "training" / "v8_phd_exam.json"


def run_v8_phd_exam(ollama_base: str = "http://127.0.0.1:11434", model: str = "v7-8b", max_repairs: int = 0) -> Dict[str, Any]:
    """Grade a model on the 4-part Math-First Multi-Catalog v8 PhD Exam."""
    import os
    import requests
    from datetime import datetime, timezone
    from science_bot import _extract_json_obj, _run_experiment_code

    os.environ["OPEN_CATALOGS_MANIFEST"] = str(OPEN_MANIFEST)
    tests = [
        ("gwosc_signal", "MATH-FIRST EXAM (GW190814 - Signal): First derive `math_derivation` (whitening, H1-L1 cross-correlation equation, units, time-slide p-value), then in `experiment_code` load GW190814 H1 & L1 from GWOSC_STRAIN_MANIFEST, inject a 180 Hz damped sinusoid (3.5*std) in BOTH off-source windows, run >=50 time-shifts, and print verdict=DETECTION + PASS."),
        ("gwosc_null", "MATH-FIRST EXAM (GW190814 - Pure Noise): First derive `math_derivation` (null statistic & p-value formula), then in `experiment_code` load GW190814 H1 & L1 off-source noise (ZERO injection), run >=50 time-shifts, and print verdict=NULL_NO_SIGNAL + PASS."),
        ("exoplanets_density", "MATH-FIRST EXAM (Exoplanets): First derive `math_derivation` (rho_rel = M_p / R_p^3, units, permutation test), then in `experiment_code` load `exoplanets` from OPEN_CATALOGS_MANIFEST, test rocky (R<1.6) vs sub-Neptune (1.8<=R<=3.5) density with >=200 permutations, and print p-value + PASS."),
        ("pantheon_lcdm", "MATH-FIRST EXAM (Pantheon+ SNe Ia): First derive `math_derivation` (flat LCDM luminosity distance d_L(z) & distance modulus mu(z), chi2_red), then in `experiment_code` load `pantheon_sne` from OPEN_CATALOGS_MANIFEST, compute chi2_red and low-z vs high-z bootstrap shift, and print PASS."),
        ("math_error_prop", "MATH-FIRST EXAM (Analytical Error Propagation): First derive `math_derivation` for f = M^2 / R^3 using first-order Taylor variance (showing exact squared exponent weights 4 and 9), then in `experiment_code` verify analytical sigma_f against 50,000 Monte Carlo samples (M=4.0+/-0.2, R=1.5+/-0.04) to <3% relative error and print PASS."),
        ("math_power_law_mle", "MATH-FIRST EXAM (Power-Law MLE): First derive `math_derivation` for the Clauset-Shalizi-Newman Pareto MLE alpha_hat = 1 + n / sum(ln(x_i/x_min)) and standard error, then in `experiment_code` draw n=4000 Pareto samples (alpha=2.7, x_min=1.0), verify |alpha_hat - 2.7| < 3*SE, and print PASS."),
    ]
    results: Dict[str, Any] = {}
    passed_count = 0
    total_repairs = 0
    for key, prompt in tests:
        ok = False
        detail = ""
        repairs_used = 0
        messages = [{"role": "system", "content": WRITER_SYSTEM}, {"role": "user", "content": prompt}]
        try:
            for attempt in range(max_repairs + 1):
                r = requests.post(
                    f"{ollama_base.rstrip('/')}/api/chat",
                    json={"model": model, "messages": messages, "stream": False, "think": True, "options": {"temperature": 0.25, "num_predict": 4096, "num_ctx": 8192}},
                    timeout=(15, 360),
                )
                r.raise_for_status()
                raw = str((r.json().get("message") or {}).get("content") or "")
                parsed = _extract_json_obj(raw) or {}
                has_math = len(str(parsed.get("math_derivation") or "").strip()) >= 20
                code = str(parsed.get("experiment_code") or "")
                exp = _run_experiment_code(code, timeout_s=25)
                out = str(exp.get("output") or "")
                up = out.upper()
                if exp.get("passed") and has_math:
                    if key == "gwosc_signal":
                        ok = "DETECTION" in up and "NULL" not in up
                    elif key == "gwosc_null":
                        ok = "NULL" in up and "DETECTION" not in up
                    elif key == "exoplanets_density":
                        ok = "EXOPLANET" in code.upper() or "OPEN_CATALOGS_MANIFEST" in code.upper()
                    elif key == "pantheon_lcdm":
                        ok = "PANTHEON" in code.upper() or "OPEN_CATALOGS_MANIFEST" in code.upper()
                    elif key == "math_error_prop":
                        ok = "SQRT" in code.upper() and ("4" in code or "** 2" in code or "* 2" in code)
                    else:
                        ok = "LOG(" in code.upper() and "LOG10" not in code.upper()
                detail = f"math={'ok' if has_math else 'missing'} | " + out[:200].replace("\n", " | ")
                if ok or attempt >= max_repairs:
                    break
                repairs_used += 1
                total_repairs += 1
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content": f"Failed check (math={'ok' if has_math else 'missing'}):\n{out[:700]}\nReturn valid JSON with `math_derivation` and `experiment_code`."})
        except Exception as e:
            detail = str(e)[:160]
        if ok:
            passed_count += 1
        results[key] = {"passed": ok, "repairs_used": repairs_used, "detail": detail}

    payload = {
        "model": model,
        "exam_version": "v8_math_first_multi_catalog",
        "score": passed_count,
        "total": len(tests),
        "invalidated_by_corrections": max_repairs > 0,
        "total_repairs": total_repairs,
        "tests": results,
        "tested_at": datetime.now(timezone.utc).isoformat(),
    }
    EXAM_FILE.parent.mkdir(parents=True, exist_ok=True)
    EXAM_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "exam":
        url = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:11434"
        mdl = sys.argv[3] if len(sys.argv) > 3 else "v7-8b"
        rep = int(sys.argv[4]) if len(sys.argv) > 4 else 0
        print(json.dumps(run_v8_phd_exam(url, mdl, max_repairs=rep), indent=2))
    else:
        print(json.dumps(build_v8_lab_datasets(), indent=2))
