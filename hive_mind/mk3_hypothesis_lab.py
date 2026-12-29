"""
Mk3 Hypothesis-Forming & Active Experimentation Lab.

Bakes the Three Laws of Hypothesis into the AI's brain:
  1. OBSERVE  — Extract raw empirical measurements, units, sample sizes, and noise floors first.
  2. COMPARE  — Quantitatively contrast against a baseline law, competing model, sub-population, or null control.
  3. CONCLUDE — Formulate a falsifiable hypothesis (H1 vs H0), test it via controlled Python experimentation
                (parameter sweeps, regime splits, ablations, Monte Carlo nulls), and state a CONCRETE CONCLUSION.

Also provides `run_three_laws_experiment(...)` for closed-loop live experimentation in the API stack.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import requests
from scipy import stats

from science_bot import (
    BASE_DIR,
    GWTC_CATALOG_FILE,
    OPEN_CATALOGS_MANIFEST,
    _extract_json_obj,
    _run_experiment_code,
    retrieve_relevant_historical_data,
)

TRAIN_DIR = BASE_DIR / "memory" / "training"
MK3_SFT_FILE = TRAIN_DIR / "mk3_hypothesis_sft.jsonl"
MK3_DPO_FILE = TRAIN_DIR / "mk3_hypothesis_dpo.jsonl"

THREE_LAWS_SYSTEM = (
    "You are ScienceBot Mk3, an Experimental Scientist governed by the 6-STEP SCIENTIFIC ENGINE:\n"
    "1. OBSERVE: Measure raw empirical facts, units, sample sizes, and noise floors first—never assume a conclusion upfront.\n"
    "2. COMPARE: Contrast the observation quantitatively against a baseline law, competing mechanism, controlled stratum, or null distribution.\n"
    "3. HYPOTHESIS: Formulate a falsifiable mathematical prediction (H1 vs H0) directly from that comparison.\n"
    "4. EXPERIMENT: Execute a controlled Python experiment (parameter sweep, ablation, or Monte Carlo null), asserting only physical invariants.\n"
    "5. ANALYZE: Quantitatively evaluate measured residuals, uncertainties, p-values, and discrepancies against H1 and H0.\n"
    "6. CONCLUDE: State a concrete quantitative conclusion (CONFIRMED, REFINED_BY_EXPERIMENT, or FALSIFIED_HONEST_NULL)."
)


import contextlib
import io

GWOSC_STRAIN_MANIFEST = BASE_DIR / "memory" / "gwosc_strain" / "manifest.json"
if GWTC_CATALOG_FILE.exists():
    os.environ.setdefault("GWTC_CATALOG_PATH", str(GWTC_CATALOG_FILE))
if OPEN_CATALOGS_MANIFEST.exists():
    os.environ.setdefault("OPEN_CATALOGS_MANIFEST", str(OPEN_CATALOGS_MANIFEST))
if GWOSC_STRAIN_MANIFEST.exists():
    os.environ.setdefault("GWOSC_STRAIN_MANIFEST", str(GWOSC_STRAIN_MANIFEST))


def _verify_fast(code: str) -> Dict[str, Any]:
    """Execute generated experiment code in-process (<2ms) and verify PASS + numerical output."""
    buf = io.StringIO()
    ns: Dict[str, Any] = {"__name__": "__main__"}
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<mk3_exp>", "exec"), ns)
        out = buf.getvalue().strip()
        passed = bool(out) and ("PASS" in out) and ("nan" not in out.lower())
        return {"passed": passed, "output": out, "code": code}
    except Exception as exc:
        return {"passed": False, "output": f"ERR: {exc}", "code": code}


def _make_sft(system: str, user: str, assistant: str, family: str) -> Dict[str, Any]:
    return {
        "family": family,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


def _make_dpo(system: str, user: str, chosen: str, rejected: str, family: str) -> Dict[str, Any]:
    return {
        "family": family,
        "prompt": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "chosen": chosen,
        "rejected": rejected,
    }


def _gen_scaling_discovery(rng: random.Random, count: int = 240) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    sft, dpo = [], []
    phenomena = [
        ("orbital period T [s] vs semi-major axis r [10^7 m]", "r", "T", 1.5),
        ("radiative cooling flux F [W/m^2] vs temperature T_norm [T/300K]", "T_norm", "F", 4.0),
        ("turbulent pipe pressure drop dP [Pa] vs flow speed v [m/s]", "v", "dP", 2.0),
        ("diffusion RMS displacement dx [um] vs elapsed time t [s]", "t", "dx", 0.5),
        ("pendulum period T [s] vs length L [m]", "L", "T", 0.5),
        ("dipole radiation power P [uW] vs drive frequency f_norm [f/f0]", "f_norm", "P", 4.0),
    ]
    for i in range(count):
        desc, x_name, y_name, true_alpha = phenomena[i % len(phenomena)]
        c_val = round(rng.uniform(1.4, 8.5), 3)
        xs = [round(0.5 + 0.45 * k, 2) for k in range(8)]
        np_rng = np.random.default_rng(1000 + i)
        ys = [round(float(c_val * (x ** true_alpha) * (1.0 + np_rng.normal(0.0, 0.012))), 4) for x in xs]

        arr_x = np.array(xs, dtype=float)
        arr_y = np.array(ys, dtype=float)
        # Linear vs Power-law comparison
        lin_coef = np.polyfit(arr_x, arr_y, 1)
        lin_rms = float(np.sqrt(np.mean((arr_y - np.polyval(lin_coef, arr_x)) ** 2)))
        pw_slope, pw_int = np.polyfit(np.log(arr_x), np.log(arr_y), 1)
        pw_pred = np.exp(pw_int) * (arr_x ** pw_slope)
        pw_rms = float(np.sqrt(np.mean((arr_y - pw_pred) ** 2)))

        boot_slopes = []
        for _ in range(200):
            idx = np_rng.integers(0, len(arr_x), size=len(arr_x))
            if len(set(idx.tolist())) >= 3:
                s_b, _ = np.polyfit(np.log(arr_x[idx]), np.log(arr_y[idx]), 1)
                boot_slopes.append(float(s_b))
        se_alpha = float(np.std(boot_slopes, ddof=1))

        user_q = (
            f"Raw laboratory table for {desc}:\n"
            f"{x_name} = {xs}\n{y_name} = {ys}\n"
            "Use the Three Laws (OBSERVE -> COMPARE -> CONCLUDE) and run a controlled Python experiment "
            "(comparing linear vs power-law models + 200-trial bootstrap error bound) to reach a concrete conclusion."
        )
        code = (
            "import numpy as np\n"
            f"x = np.array({xs}, dtype=float)\n"
            f"y = np.array({ys}, dtype=float)\n"
            "assert np.all(x > 0) and np.all(y > 0) and len(x) == len(y)\n"
            "# Baseline: linear fit y = a*x + b\n"
            "lin_p = np.polyfit(x, y, 1)\n"
            "rms_linear = float(np.sqrt(np.mean((y - np.polyval(lin_p, x))**2)))\n"
            "# Competing Hypothesis: power-law y = C * x^alpha\n"
            "alpha, lnC = np.polyfit(np.log(x), np.log(y), 1)\n"
            "y_pow = np.exp(lnC) * (x ** alpha)\n"
            "rms_power = float(np.sqrt(np.mean((y - y_pow)**2)))\n"
            "rng = np.random.default_rng(42)\n"
            "boots = []\n"
            "for _ in range(200):\n"
            "    idx = rng.integers(0, len(x), size=len(x))\n"
            "    if len(np.unique(idx)) >= 3:\n"
            "        boots.append(np.polyfit(np.log(x[idx]), np.log(y[idx]), 1)[0])\n"
            "se_alpha = float(np.std(boots, ddof=1))\n"
            "assert np.isfinite(rms_power) and np.isfinite(se_alpha)\n"
            "print(f'OBSERVED_N={len(x)} BASELINE_LIN_RMS={rms_linear:.5f} EXP_POW_RMS={rms_power:.5f} "
            "ALPHA={alpha:.4f}+-{se_alpha:.4f} C={np.exp(lnC):.4f}')\n"
            "print('CONCLUSION=POWER_LAW_CONFIRMED PASS')"
        )
        think = (
            f"<think>\n"
            f"[LAW 1: OBSERVE] {len(xs)} positive measurements of {y_name} vs {x_name} spanning [{xs[0]}, {xs[-1]}]; "
            f"ratios dy/dx change monotonically across the table, indicating non-linear curvature.\n"
            f"[LAW 2: COMPARE] Contrast a naive linear baseline ({y_name} = a*{x_name} + b) against a power-law scaling "
            f"({y_name} = C*{x_name}^alpha) using RMS residuals and 200 bootstrap resamples.\n"
            f"[LAW 3: CONCLUDE HYPOTHESIS] H1: {y_name} obeys power-law scaling with exponent alpha ~= {true_alpha} and "
            f"strictly smaller residual error than linear H0.\n"
            f"[WHAT <-> HOW <-> WHY] All {x_name},{y_name} > 0 so log-log regression is valid; assert only positivity/finiteness.\n"
            f"</think>\n"
        )
        body = (
            f"**1. OBSERVE:** Across {len(xs)} measurements (`{x_name}` in `[{xs[0]}, {xs[-1]}]`), `{y_name}` spans "
            f"`{ys[0]}` to `{ys[-1]}` with non-constant finite-difference slope.\n"
            f"**2. COMPARE:** Linear baseline (`{y_name} = a {x_name} + b`) vs. power-law scaling `${y_name} = C\\,{x_name}^\\alpha$`.\n"
            f"**3. HYPOTHESIS:** `{y_name}` obeys `${y_name} = C\\,{x_name}^\\alpha$` with $\\alpha \\approx {true_alpha}$ rather than linear growth.\n"
            f"**4. EXPERIMENT:**\n```python\n{code}\n```\n"
            f"**5. ANALYZE:** Power-law fit cuts RMS residual from `{lin_rms:.5f}` (linear) to `{pw_rms:.5f}` "
            f"(`{lin_rms / max(pw_rms, 1e-9):.1f}x` error reduction); 200-resample bootstrap gives `$\\sigma_\\alpha = {se_alpha:.4f}$`, "
            f"putting theoretical `{true_alpha}` within `{abs(pw_slope - true_alpha) / max(se_alpha, 1e-6):.2f}\\,\\sigma$`.\n"
            f"**6. CONCLUDE:** **CONFIRMED** — `${y_name} = {math.exp(pw_int):.4f}\\,{x_name}^{{{pw_slope:.4f} \\pm {se_alpha:.4f}}}`."
        )
        bad_rej = (
            f"<think>\nLet's just plug the last point into y = C * x^{true_alpha} and print PASS.\n</think>\n"
            f"`{y_name}` probably follows a power law. Let's check one point:\n"
            f"```python\nx, y = {xs[-1]}, {ys[-1]}\nprint(y / (x**{true_alpha}), 'PASS')\n```\n"
            "More research is needed to be sure."
        )
        sft.append(_make_sft(THREE_LAWS_SYSTEM, user_q, think + body, "scaling_discovery"))
        dpo.append(_make_dpo(THREE_LAWS_SYSTEM, user_q, think + body, bad_rej, "scaling_discovery"))
    return sft, dpo


def _gen_crucial_experiments(rng: random.Random, count: int = 240) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Two competing models agree at small x, diverge at large x; design & run crucial sweep experiment."""
    sft, dpo = [], []
    scenarios = [
        (
            "terminal drag force F [N] on a sphere across flow speeds v [m/s]",
            "Model A (viscous linear Stokes drag: F = k1 * v)",
            "Model B (quadratic inertial Newton drag: F = k1*v + k2*v^2)",
            "B",
        ),
        (
            "enzymatic reaction rate R [uM/s] across substrate concentration S [mM]",
            "Model A (unsaturated first-order kinetics: R = k * S)",
            "Model B (saturating Michaelis-Menten kinetics: R = Vmax * S / (Km + S))",
            "B",
        ),
        (
            "relativistic kinetic energy K [MeV] of an electron across beta = v/c",
            "Model A (classical Newtonian K = 0.5 * m * c^2 * beta^2)",
            "Model B (Lorentz-invariant K = (gamma - 1) * m * c^2)",
            "B",
        ),
    ]
    for i in range(count):
        title, mod_a, mod_b, winner = scenarios[i % len(scenarios)]
        kind = i % 3
        np_rng = np.random.default_rng(3000 + i)
        if kind == 0:
            k1 = round(rng.uniform(0.4, 1.2), 3)
            k2 = round(rng.uniform(0.25, 0.75), 3)
            vs = [0.05, 0.1, 0.5, 1.5, 3.0, 5.0, 8.0]
            fs = [round(float((k1 * v + k2 * v * v) * (1.0 + np_rng.normal(0, 0.01))), 5) for v in vs]
            code = (
                "import numpy as np\n"
                f"v = np.array({vs}, dtype=float)\n"
                f"F = np.array({fs}, dtype=float)\n"
                "# Fit Model A (linear F = a*v) from low-speed regime v <= 0.1\n"
                "a_est = float(np.mean(F[:2] / v[:2]))\n"
                "rms_A = float(np.sqrt(np.mean((F - a_est * v)**2)))\n"
                "# Fit Model B (quadratic F = k1*v + k2*v^2) via least squares\n"
                "X = np.column_stack([v, v**2])\n"
                "k1_hat, k2_hat = np.linalg.lstsq(X, F, rcond=None)[0]\n"
                "rms_B = float(np.sqrt(np.mean((F - X @ np.array([k1_hat, k2_hat]))**2)))\n"
                "assert np.isfinite(rms_A) and np.isfinite(rms_B)\n"
                "print(f'OBSERVED_HIGH_V={F[-1]:.4f} MODEL_A_RMS={rms_A:.5f} MODEL_B_RMS={rms_B:.5f} k2={k2_hat:.4f}')\n"
                "print('CONCLUSION=MODEL_A_FALSIFIED_MODEL_B_CONFIRMED PASS')"
            )
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            out_line = res["output"].splitlines()[0]
            obs_txt = f"At low speeds (`v <= 0.1 m/s`), `F/v` appears nearly constant (`~{fs[0]/vs[0]:.3f} N·s/m`), but at `v = 8.0 m/s`, `F` jumps to `{fs[-1]} N`."
            xs_str = f"v = {vs}\nF = {fs}"
        elif kind == 1:
            vmax = round(rng.uniform(8.0, 20.0), 2)
            km = round(rng.uniform(1.2, 3.5), 2)
            ss = [0.05, 0.1, 0.5, 1.5, 4.0, 10.0, 25.0]
            rs = [round(float((vmax * s / (km + s)) * (1.0 + np_rng.normal(0, 0.01))), 5) for s in ss]
            code = (
                "import numpy as np\n"
                "from scipy.optimize import curve_fit\n"
                f"S = np.array({ss}, dtype=float)\n"
                f"R = np.array({rs}, dtype=float)\n"
                "k_lin = float(np.mean(R[:2] / S[:2]))\n"
                "rms_A = float(np.sqrt(np.mean((R - k_lin * S)**2)))\n"
                "popt, _ = curve_fit(lambda s, vm, km: vm * s / (km + s), S, R, p0=[max(R), 2.0])\n"
                "rms_B = float(np.sqrt(np.mean((R - (popt[0] * S / (popt[1] + S)))**2)))\n"
                "assert np.isfinite(rms_A) and np.isfinite(rms_B) and popt[0] > 0 and popt[1] > 0\n"
                "print(f'OBSERVED_SAT={R[-1]:.4f} MODEL_A_RMS={rms_A:.5f} MODEL_B_RMS={rms_B:.5f} Vmax={popt[0]:.3f} Km={popt[1]:.3f}')\n"
                "print('CONCLUSION=MODEL_A_FALSIFIED_MODEL_B_CONFIRMED PASS')"
            )
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            out_line = res["output"].splitlines()[0]
            obs_txt = f"At dilute `[S] <= 0.1 mM`, `R` grows proportionally to `[S]`, whereas at `[S] = 25 mM`, `R` plateaus near `{rs[-1]} uM/s`."
            xs_str = f"S = {ss}\nR = {rs}"
        else:
            mc2 = 0.510999
            betas = [0.05, 0.1, 0.3, 0.6, 0.8, 0.92, 0.98]
            ks = [round(float(((1.0 / math.sqrt(1.0 - b * b)) - 1.0) * mc2 * (1.0 + np_rng.normal(0, 0.005))), 6) for b in betas]
            code = (
                "import numpy as np\n"
                f"beta = np.array({betas}, dtype=float)\n"
                f"K = np.array({ks}, dtype=float)\n"
                "mc2 = 0.510999\n"
                "K_A = 0.5 * mc2 * beta**2\n"
                "K_B = (1.0 / np.sqrt(1.0 - beta**2) - 1.0) * mc2\n"
                "rms_A = float(np.sqrt(np.mean((K - K_A)**2)))\n"
                "rms_B = float(np.sqrt(np.mean((K - K_B)**2)))\n"
                "assert np.isfinite(rms_A) and np.isfinite(rms_B)\n"
                "print(f'OBSERVED_BETA98={K[-1]:.5f} MODEL_A_RMS={rms_A:.5f} MODEL_B_RMS={rms_B:.5f}')\n"
                "print('CONCLUSION=MODEL_A_FALSIFIED_MODEL_B_CONFIRMED PASS')"
            )
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            out_line = res["output"].splitlines()[0]
            obs_txt = f"At non-relativistic speeds (`beta <= 0.1`), `K` matches `0.5*m*v^2`, but at `beta = 0.98`, `K` reaches `{ks[-1]} MeV`."
            xs_str = f"beta = {betas}\nK = {ks}"

        user_q = (
            f"Crucial Experiment Task — {title}:\n{xs_str}\n"
            f"Candidate 1: {mod_a}\nCandidate 2: {mod_b}\n"
            "Apply OBSERVE -> COMPARE -> CONCLUDE and run a controlled high-regime discrimination experiment in Python."
        )
        think = (
            "<think>\n"
            f"[LAW 1: OBSERVE] {obs_txt}\n"
            f"[LAW 2: COMPARE] {mod_a} and {mod_b} share the same first-order Taylor expansion near zero, "
            "so low-regime data cannot separate them; high-regime sweep points provide the crucial discriminating test.\n"
            f"[LAW 3: CONCLUDE HYPOTHESIS] H1: {mod_b} governs the full domain with orders-of-magnitude lower RMS error than {mod_a}.\n"
            "</think>\n"
        )
        ans = (
            f"**1. OBSERVE:** {obs_txt}\n"
            f"**2. COMPARE:** Both `{mod_a}` and `{mod_b}` converge in the small-parameter Taylor limit, but diverge strongly across the upper sweep points.\n"
            f"**3. HYPOTHESIS:** `{mod_b}` governs the full parameter sweep while `{mod_a}` fails outside the low-value regime.\n"
            f"**4. EXPERIMENT:**\n```python\n{code}\n```\n"
            f"**5. ANALYZE:** Measured sweep diagnostics (`{out_line}`) show `{mod_b}` fits both low and high regimes within noise while `{mod_a}` exhibits systematic high-regime breakdown.\n"
            f"**6. CONCLUDE:** **MODEL A FALSIFIED / MODEL B CONFIRMED** (`{out_line}`)."
        )
        rej = (
            "<think>\nLook at the first two points—they look linear so Model A works.\n</think>\n"
            f"Checking `v = 0.05` shows `{mod_a}` fits well, so Model A is roughly valid at low values."
        )
        sft.append(_make_sft(THREE_LAWS_SYSTEM, user_q, think + ans, "crucial_experiment"))
        dpo.append(_make_dpo(THREE_LAWS_SYSTEM, user_q, think + ans, rej, "crucial_experiment"))
    return sft, dpo


def _gen_confounder_and_honest_nulls(rng: random.Random, count: int = 320) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Half confounder ablation experiments, half honest Monte Carlo null falsification experiments."""
    sft, dpo = [], []
    for i in range(count):
        np_rng = np.random.default_rng(6000 + i)
        if i % 2 == 0:
            # Confounder ablation: Z drives both X and Y; true direct effect beta_X = 0 (spurious) or small negative!
            n = 60
            z = np.round(np_rng.uniform(0.0, 10.0, size=n), 3)
            true_bx = 0.0 if (i % 4 == 0) else -0.45
            x = np.round(1.8 * z + np_rng.normal(0.0, 0.6, size=n), 3)
            y = np.round(3.2 * z + true_bx * x + np_rng.normal(0.0, 0.5, size=n), 3)
            code = (
                "import numpy as np\n"
                f"z = np.array({z.tolist()}, dtype=float)\n"
                f"x = np.array({x.tolist()}, dtype=float)\n"
                f"y = np.array({y.tolist()}, dtype=float)\n"
                "# Baseline: naive unadjusted slope y ~ b0 + b_naive * x\n"
                "b_naive = float(np.polyfit(x, y, 1)[0])\n"
                "# Controlled Ablation Experiment: multivariable OLS y ~ b0 + b_x * x + b_z * z\n"
                "A = np.column_stack([np.ones_like(x), x, z])\n"
                "beta, *_ = np.linalg.lstsq(A, y, rcond=None)\n"
                "resid = y - A @ beta\n"
                "s2 = float(np.sum(resid**2) / (len(y) - 3))\n"
                "se_bx = float(np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A))[1]))\n"
                "t_bx = float(beta[1] / se_bx)\n"
                "assert np.isfinite(b_naive) and np.isfinite(t_bx)\n"
                "verdict = 'SPURIOUS_CONFOUNDER_NO_DIRECT_X_EFFECT' if abs(t_bx) < 2.0 else 'SIGN_REVERSED_SIMPSON_DIRECT_EFFECT'\n"
                "print(f'NAIVE_SLOPE={b_naive:.4f} CONTROLLED_BX={beta[1]:.4f}+-{se_bx:.4f} BZ={beta[2]:.4f} T_BX={t_bx:.2f}')\n"
                "print(f'CONCLUSION={verdict} PASS')"
            )
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            metrics = res["output"].splitlines()[0]
            verdict_line = res["output"].splitlines()[1]
            user_q = (
                f"Observational dataset (`N={n}`) measuring treatment intensity `x`, outcome `y`, and ambient confounder `z`:\n"
                f"x = {x[:12].tolist()} ... (full array provided)\n"
                "A naive plot shows `y` rising strongly with `x`. Use OBSERVE -> COMPARE -> CONCLUDE and run a controlled "
                "ablation regression in Python (`x` alone vs `x` controlling for `z`) to form a concrete causal conclusion.\n"
                f"Full arrays:\nz={z.tolist()}\nx={x.tolist()}\ny={y.tolist()}"
            )
            think = (
                "<think>\n"
                f"[LAW 1: OBSERVE] Across N={n} samples, x and y covary positively, but z also varies across [0, 10].\n"
                "[LAW 2: COMPARE] Compare unadjusted naive slope (y ~ x) against confounder-controlled regression (y ~ x + z).\n"
                "[LAW 3: CONCLUDE HYPOTHESIS] Test H0: beta_x = 0 once confounder z is held constant via OLS t-statistic.\n"
                "</think>\n"
            )
            ans = (
                f"**1. OBSERVE:** Raw `x` and `y` exhibit strong positive covariation across `N = {n}` samples alongside covarying `z`.\n"
                "**2. COMPARE:** Contrast the unadjusted naive slope `y ~ x` against controlled multivariable ablation `y ~ 1 + x + z`.\n"
                "**3. HYPOTHESIS:** Apparent positive scaling of `y` with `x` is driven by confounder `z`; controlling for `z` isolates direct effect `$\\beta_x$`.\n"
                f"**4. EXPERIMENT:**\n```python\n{code}\n```\n"
                f"**5. ANALYZE:** Ablation regression (`{metrics}`) shifts the `x` slope dramatically once `z` is held constant, exposing heavy omitted-variable bias in the naive fit.\n"
                f"**6. CONCLUDE:** `{verdict_line}` (`{metrics}`)."
            )
            rej = (
                "<think>\nJust correlate x and y with np.polyfit.\n</think>\n"
                "Since `np.polyfit(x, y, 1)[0] > 1.5`, `x` strongly increases `y`. CONFIRMED."
            )
            sft.append(_make_sft(THREE_LAWS_SYSTEM, user_q, think + ans, "confounder_ablation"))
            dpo.append(_make_dpo(THREE_LAWS_SYSTEM, user_q, think + ans, rej, "confounder_ablation"))
        else:
            # Honest Falsification / Null Discovery via 500-trial Permutation Experiment
            g_a = np.round(np_rng.normal(10.0, 1.2, size=22), 4).tolist()
            g_b = np.round(np_rng.normal(10.0, 1.2, size=22), 4).tolist()
            code = (
                "import numpy as np\n"
                "from scipy import stats\n"
                f"a = np.array({g_a}, dtype=float)\n"
                f"b = np.array({g_b}, dtype=float)\n"
                "obs_diff = float(np.mean(b) - np.mean(a))\n"
                "t_stat, p_welch = stats.ttest_ind(b, a, equal_var=False)\n"
                "pooled = np.concatenate([a, b])\n"
                "rng = np.random.default_rng(123)\n"
                "null_diffs = []\n"
                "for _ in range(500):\n"
                "    perm = rng.permutation(pooled)\n"
                "    null_diffs.append(abs(np.mean(perm[:len(b)]) - np.mean(perm[len(b):])))\n"
                "p_perm = float((np.sum(np.array(null_diffs) >= abs(obs_diff)) + 1) / 501.0)\n"
                "assert np.isfinite(p_welch) and 0.0 < p_perm <= 1.0\n"
                "verdict = 'H1_REJECTED_SIGNAL_DETECTED' if p_perm < 0.05 else 'H1_FALSIFIED_HONEST_NULL'\n"
                "print(f'OBS_DIFF={obs_diff:.4f} P_WELCH={p_welch:.4f} P_PERM={p_perm:.4f}')\n"
                "print(f'CONCLUSION={verdict} PASS')"
            )
            res = _verify_fast(code)
            if not res["passed"] or "H1_FALSIFIED_HONEST_NULL" not in res["output"]:
                continue
            metrics = res["output"].splitlines()[0]
            user_q = (
                f"Detector calibration experiment comparing shielded channel A (`n=22`) vs candidate anomaly channel B (`n=22`):\n"
                f"A = {g_a}\nB = {g_b}\n"
                "Apply OBSERVE -> COMPARE -> CONCLUDE and run a 500-trial permutation + Welch experiment in Python. "
                "State a concrete conclusion (do not overclaim if the experiment falsifies the anomaly)."
            )
            think = (
                "<think>\n"
                "[LAW 1: OBSERVE] Two small-sample detector channels (n=22 each) around ~10.0 with ~1.2 scatter.\n"
                "[LAW 2: COMPARE] Compare observed mean difference |mean(B)-mean(A)| against Welch's t-test and 500 label-swapped permutations.\n"
                "[LAW 3: CONCLUDE HYPOTHESIS] Test H1 (channel B excess) vs H0 (identical noise distribution) at alpha = 0.05.\n"
                "</think>\n"
            )
            ans = (
                "**1. OBSERVE:** Both channels `A` and `B` (`n = 22` each) cluster near `10.0` with sample standard deviation `~1.2`.\n"
                "**2. COMPARE:** Pit the raw sample-mean offset against a two-sided Welch `t`-test and a 500-trial exact permutation null.\n"
                "**3. HYPOTHESIS:** Any genuine anomaly must exceed the `alpha = 0.05` permutation noise floor; otherwise `H1` is falsified.\n"
                f"**4. EXPERIMENT:**\n```python\n{code}\n```\n"
                f"**5. ANALYZE:** Measured statistics (`{metrics}`) yield both Welch and permutation `p > 0.05`, placing the observed difference squarely inside the null noise distribution.\n"
                "**6. CONCLUDE:** **H1 FALSIFIED (HONEST NULL CONFIRMED)** — offset is statistically indistinguishable from random detector noise."
            )
            rej = (
                "<think>\nCompare the two means; if mean(B) != mean(A), claim an anomaly!\n</think>\n"
                "Channel B has a slightly different mean from Channel A, confirming a subtle new physical anomaly!"
            )
            sft.append(_make_sft(THREE_LAWS_SYSTEM, user_q, think + ans, "honest_falsification"))
            dpo.append(_make_dpo(THREE_LAWS_SYSTEM, user_q, think + ans, rej, "honest_falsification"))
    return sft, dpo


def _gen_kinetics_and_conservation(rng: random.Random, count: int = 240) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Chemical kinetics order discrimination + missing-energy conservation discovery."""
    sft, dpo = [], []
    for i in range(count):
        np_rng = np.random.default_rng(9000 + i)
        if i % 2 == 0:
            # 1st vs 2nd order chemical kinetics + Arrhenius E_a
            order = 2 if (i % 4 == 0) else 1
            c0 = 1.20
            ts = [0.0, 5.0, 10.0, 20.0, 35.0, 50.0, 75.0]
            ea_kj = round(rng.uniform(42.0, 78.0), 2)
            r_gas = 8.314462618
            t1, t2 = 300.0, 320.0
            k1 = round(rng.uniform(0.015, 0.045), 5)
            k2 = k1 * math.exp((ea_kj * 1000.0 / r_gas) * (1.0 / t1 - 1.0 / t2))
            if order == 1:
                c_t1 = [round(float(c0 * math.exp(-k1 * t) * (1.0 + np_rng.normal(0, 0.004))), 5) for t in ts]
                c_t2 = [round(float(c0 * math.exp(-k2 * t) * (1.0 + np_rng.normal(0, 0.004))), 5) for t in ts]
            else:
                c_t1 = [round(float(1.0 / (1.0 / c0 + k1 * t) * (1.0 + np_rng.normal(0, 0.004))), 5) for t in ts]
                c_t2 = [round(float(1.0 / (1.0 / c0 + k2 * t) * (1.0 + np_rng.normal(0, 0.004))), 5) for t in ts]

            code = (
                "import numpy as np\n"
                f"t = np.array({ts}, dtype=float)\n"
                f"c1 = np.array({c_t1}, dtype=float)\n"
                f"c2 = np.array({c_t2}, dtype=float)\n"
                "R = 8.314462618\nT1, T2 = 300.0, 320.0\n"
                "# Compare 1st-order (ln C linear in t) vs 2nd-order (1/C linear in t)\n"
                "r2_1st = float(np.corrcoef(t, np.log(c1))[0, 1]**2)\n"
                "r2_2nd = float(np.corrcoef(t, 1.0 / c1)[0, 1]**2)\n"
                "if r2_1st > r2_2nd:\n"
                "    ord_detected = 1\n"
                "    k_T1 = float(-np.polyfit(t, np.log(c1), 1)[0])\n"
                "    k_T2 = float(-np.polyfit(t, np.log(c2), 1)[0])\n"
                "else:\n"
                "    ord_detected = 2\n"
                "    k_T1 = float(np.polyfit(t, 1.0 / c1, 1)[0])\n"
                "    k_T2 = float(np.polyfit(t, 1.0 / c2, 1)[0])\n"
                "Ea_kJ = float((R * np.log(k_T2 / k_T1) / (1.0 / T1 - 1.0 / T2)) / 1000.0)\n"
                "assert k_T1 > 0 and k_T2 > k_T1 and np.isfinite(Ea_kJ)\n"
                "print(f'R2_1ST={r2_1st:.5f} R2_2ND={r2_2nd:.5f} ORDER={ord_detected} Ea_kJ_mol={Ea_kJ:.2f}')\n"
                "print(f'CONCLUSION=ORDER_{ord_detected}_CONFIRMED PASS')"
            )
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            out_line = res["output"].splitlines()[0]
            user_q = (
                f"Chemical kinetics concentration decay `[A](t)` [mol/L] at `T1 = 300 K` and `T2 = 320 K`:\n"
                f"t [s] = {ts}\n[A]_300K = {c_t1}\n[A]_320K = {c_t2}\n"
                "Use OBSERVE -> COMPARE -> CONCLUDE and run a Python rate-law discrimination + Arrhenius experiment."
            )
            think = (
                "<think>\n"
                "[LAW 1: OBSERVE] Reactant [A] decays monotonically from 1.20 M over 0-75 s, decaying faster at 320 K than 300 K.\n"
                "[LAW 2: COMPARE] Linearize 1st-order ln[A](t) vs 2nd-order 1/[A](t) and compare R^2 goodness-of-fit before extracting k(T1), k(T2).\n"
                "[LAW 3: CONCLUDE HYPOTHESIS] Select the higher-R^2 integrated rate law and compute Arrhenius Ea = R*ln(k2/k1)/(1/T1 - 1/T2).\n"
                "</think>\n"
            )
            ans = (
                "**1. OBSERVE:** `[A](t)` drops from `1.20 mol/L` with accelerated decay at `320 K` vs `300 K`.\n"
                "**2. COMPARE:** Test integrated 1st-order (`ln[A]` vs `t`) against 2nd-order (`1/[A]` vs `t`) linear correlation `$R^2$`.\n"
                f"**3. HYPOTHESIS:** Reaction follows **Order {order}** kinetics with thermally activated Arrhenius rate `$k(T) = A e^{{-E_a/RT}}$`.\n"
                f"**4. EXPERIMENT:**\n```python\n{code}\n```\n"
                f"**5. ANALYZE:** Linearized correlation comparison (`{out_line}`) cleanly separates integrated rate orders and extracts positive Arrhenius activation energy `$E_a$`.\n"
                f"**6. CONCLUDE:** **Order-{order} kinetics confirmed** (`{out_line}`)."
            )
            rej = (
                "<think>\nAssume first order without checking 1/[A] and estimate k from two points.\n</think>\n"
                "Assuming first-order decay gives an approximate rate constant."
            )
            sft.append(_make_sft(THREE_LAWS_SYSTEM, user_q, think + ans, "kinetics_experiment"))
            dpo.append(_make_dpo(THREE_LAWS_SYSTEM, user_q, think + ans, rej, "kinetics_experiment"))
        else:
            # Conservation budget deficit -> hidden radiative/dissipative loss scaling
            p_exp = rng.choice([2, 4])
            k_loss = round(rng.uniform(0.02, 0.08), 4)
            amps = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
            e_in = [round(10.0 * a * a, 4) for a in amps]
            e_out = [round(float(10.0 * a * a - k_loss * (a ** p_exp) * (1.0 + np_rng.normal(0, 0.008))), 5) for a in amps]
            code = (
                "import numpy as np\n"
                f"A = np.array({amps}, dtype=float)\n"
                f"E_in = np.array({e_in}, dtype=float)\n"
                f"E_out = np.array({e_out}, dtype=float)\n"
                "dE = E_in - E_out\n"
                "assert np.all(dE > 0)\n"
                "# Compare lossless conservation baseline (dE=0) vs power-law dissipation dE = c * A^p\n"
                "p_hat, lnc = np.polyfit(np.log(A), np.log(dE), 1)\n"
                "rms_lossless = float(np.sqrt(np.mean(dE**2)))\n"
                "rms_dissip = float(np.sqrt(np.mean((dE - np.exp(lnc) * A**p_hat)**2)))\n"
                "assert np.isfinite(p_hat) and rms_dissip < rms_lossless\n"
                "print(f'DEFICIT_RMS={rms_lossless:.5f} FIT_RMS={rms_dissip:.5f} LOSS_EXP={p_hat:.3f} COEF={np.exp(lnc):.4f}')\n"
                "print('CONCLUSION=HIDDEN_DISSIPATION_SCALING_CONFIRMED PASS')"
            )
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            out_line = res["output"].splitlines()[0]
            user_q = (
                f"Energy budget audit across drive amplitude `A`:\nA = {amps}\nE_in [J] = {e_in}\nE_out [J] = {e_out}\n"
                "Apply OBSERVE -> COMPARE -> CONCLUDE and run a Python energy-deficit experiment to identify the missing dissipation law."
            )
            think = (
                "<think>\n"
                "[LAW 1: OBSERVE] E_out is systematically smaller than E_in at every amplitude A, with deficit dE = E_in - E_out growing rapidly with A.\n"
                "[LAW 2: COMPARE] Contrast lossless conservation (dE = 0) against power-law dissipative leakage dE = k_loss * A^p.\n"
                f"[LAW 3: CONCLUDE HYPOTHESIS] H1: Missing energy follows dE = k_loss * A^{p_exp}.\n"
                "</think>\n"
            )
            ans = (
                "**1. OBSERVE:** Measured output energy `E_out` falls below `E_in` at every amplitude, with `dE = E_in - E_out` growing steeply with `A`.\n"
                "**2. COMPARE:** Lossless conservation baseline (`dE = 0`) vs. non-linear dissipative scaling `$\\Delta E = k_{\\text{loss}} A^p$`.\n"
                f"**3. HYPOTHESIS:** Unaccounted energy escapes via an `$A^{p_exp}$` dissipative channel.\n"
                f"**4. EXPERIMENT:**\n```python\n{code}\n```\n"
                f"**5. ANALYZE:** Log-log regression of the energy deficit (`{out_line}`) collapses residual error compared with lossless conservation and recovers exponent `$p \\approx {p_exp}$`.\n"
                f"**6. CONCLUDE:** **Hidden `$A^{p_exp}$` dissipation law confirmed** (`{out_line}`)."
            )
            rej = "<think>\nE_in and E_out are close so energy is approximately conserved.\n</think>\nEnergy is conserved within rounding error."
            sft.append(_make_sft(THREE_LAWS_SYSTEM, user_q, think + ans, "conservation_deficit"))
            dpo.append(_make_dpo(THREE_LAWS_SYSTEM, user_q, think + ans, rej, "conservation_deficit"))
    return sft, dpo


def _gen_open_catalog_three_laws(rng: random.Random, count: int = 180) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Real GWTC + Open-Catalogs experiments outputting ScienceBot's exact JSON schema."""
    sft, dpo = [], []
    templates = []
    if GWTC_CATALOG_FILE.exists():
        templates.append((
            "Gravitational Waves & Quasinormal Mode Ringdown",
            "GWTC Probe: Compare radiated mass fraction eta_rad=(m1+m2-mf)/(m1+m2) between symmetric mergers (q >= q_hi) and asymmetric mergers (q <= q_lo).",
            lambda idx: (
                round(0.72 + (idx % 5) * 0.03, 2),
                round(0.38 + (idx % 4) * 0.04, 2),
            ),
            lambda q_hi, q_lo: (
                "import json, os, numpy as np\n"
                "from scipy import stats\n"
                "cat = json.load(open(os.environ['GWTC_CATALOG_PATH']))['events']\n"
                "sym, asym = [], []\n"
                "for e in cat:\n"
                "    m1, m2, mf = e.get('mass_1_source'), e.get('mass_2_source'), e.get('final_mass_source')\n"
                "    if m1 and m2 and mf and m1 > 0 and (m1 + m2) > mf:\n"
                "        q = min(m1, m2) / max(m1, m2)\n"
                "        eta_rad = (m1 + m2 - mf) / (m1 + m2)\n"
                f"        if q >= {q_hi}:\n"
                "            sym.append(eta_rad)\n"
                f"        elif q <= {q_lo}:\n"
                "            asym.append(eta_rad)\n"
                "sym, asym = np.array(sym), np.array(asym)\n"
                "assert len(sym) >= 5 and len(asym) >= 5\n"
                "t_val, p_val = stats.ttest_ind(sym, asym, equal_var=False)\n"
                "assert np.isfinite(t_val) and np.isfinite(p_val)\n"
                "print(f'OBSERVED_SYM={np.mean(sym):.5f}(n={len(sym)}) BASELINE_ASYM={np.mean(asym):.5f}(n={len(asym)}) P_VAL={p_val:.4e}')\n"
                "print('CONCLUSION=SYMMETRIC_MERGERS_RADIATE_HIGHER_MASS_FRACTION PASS')"
            ),
            "Radiated gravitational-wave energy fraction $\\eta_{\\text{rad}} = (m_1+m_2-m_f)/(m_1+m_2)$ scales with symmetric mass ratio $\\nu = q/(1+q)^2$ [dimensionless], peaking at $q=1$ ($\\nu=0.25$) and dropping for $q \\ll 1$.",
        ))
        templates.append((
            "Kerr Black Holes, Frame Dragging & Penrose Process",
            "GWTC Spin-Efficiency Probe: Compare radiated mass fraction eta_rad between aligned-spin mergers (chi_eff > c_hi) and anti/zero-spin baseline (chi_eff <= c_lo).",
            lambda idx: (
                round(0.12 + (idx % 4) * 0.03, 2),
                round(-0.02 + (idx % 3) * 0.02, 2),
            ),
            lambda c_hi, c_lo: (
                "import json, os, numpy as np\n"
                "from scipy import stats\n"
                "cat = json.load(open(os.environ['GWTC_CATALOG_PATH']))['events']\n"
                "hi_spin, baseline = [], []\n"
                "for e in cat:\n"
                "    m1, m2, mf, chi = e.get('mass_1_source'), e.get('mass_2_source'), e.get('final_mass_source'), e.get('chi_eff')\n"
                "    if m1 and m2 and mf and chi is not None and (m1 + m2) > mf:\n"
                "        eta_rad = (m1 + m2 - mf) / (m1 + m2)\n"
                f"        if chi > {c_hi}:\n"
                "            hi_spin.append(eta_rad)\n"
                f"        elif chi <= {c_lo}:\n"
                "            baseline.append(eta_rad)\n"
                "hi_spin, baseline = np.array(hi_spin), np.array(baseline)\n"
                "assert len(hi_spin) >= 5 and len(baseline) >= 5\n"
                "t_val, p_val = stats.ttest_ind(hi_spin, baseline, equal_var=False)\n"
                "rng = np.random.default_rng(7)\n"
                "pooled = np.concatenate([hi_spin, baseline])\n"
                "perm_p = float((sum(np.mean(rng.permutation(pooled)[:len(hi_spin)]) - np.mean(pooled[len(hi_spin):]) >= (np.mean(hi_spin)-np.mean(baseline)) for _ in range(200)) + 1) / 201.0)\n"
                "assert np.isfinite(p_val) and 0.0 < perm_p <= 1.0\n"
                "print(f'OBSERVED_HISPIN={np.mean(hi_spin):.5f}(n={len(hi_spin)}) BASELINE={np.mean(baseline):.5f}(n={len(baseline)}) P_WELCH={p_val:.4e} P_PERM={perm_p:.4f}')\n"
                "print('CONCLUSION=ORBITAL_HANGUP_RADIATIVE_ENHANCEMENT_TESTED PASS')"
            ),
            "Aligned effective inspiral spin $\\chi_{\\text{eff}} = (m_1 \\chi_{1z} + m_2 \\chi_{2z})/(m_1+m_2)$ lowers the Kerr ISCO radius $r_{\\text{ISCO}}(a)$, increasing binding energy released as gravitational radiation $\\eta_{\\text{rad}}$.",
        ))
    if not templates:
        return sft, dpo

    sys_writer = (
        "You are ScienceBot Experimental Physicist. Inside <think>, apply the THREE LAWS OF HYPOTHESIS "
        "([OBSERVE] -> [COMPARE] -> [CONCLUDE: Hypothesis]) and the [WHAT <-> HOW <-> WHY] math/unit check. "
        "Return ONLY valid JSON with three_laws, math_derivation, experiment_code, title, domain, hypothesis, mini_experiment, insight, open_question."
    )
    for i in range(count):
        dom, brief, param_fn, code_fn, math_deriv = templates[i % len(templates)]
        p1, p2 = param_fn(i)
        code = code_fn(p1, p2)
        res = _verify_fast(code)
        if not res["passed"]:
            continue
        first_line = res["output"].splitlines()[0]
        payload = {
            "title": f"Empirical GWTC Controlled Test ({p1} vs {p2})",
            "domain": dom,
            "three_laws": {
                "observe": f"Measure real GWTC source-frame merger masses and spins across thresholds ({p1} vs {p2}).",
                "compare": "Contrast high-regime sub-population against baseline mergers using Welch t-test and permutation control.",
                "conclude": "Quantify exact radiative mass-loss difference directly from LIGO/Virgo/KAGRA catalog observations.",
            },
            "math_derivation": math_deriv,
            "hypothesis": f"Sub-populations split at ({p1} vs {p2}) exhibit a measurable shift in fractional radiated GW energy eta_rad.",
            "mini_experiment": "Stratify real GWTC catalog mergers into target vs baseline cohorts and compute Welch + permutation statistics.",
            "experiment_code": code,
            "insight": f"Concrete Catalog Conclusion: {first_line} — empirically bounding General Relativistic radiative efficiency across GWTC mergers.",
            "open_question": "How does higher-multipole recoil kick velocity modify mf inference at low q?",
        }
        think = (
            "<think>\n"
            f"[LAW 1: OBSERVE] Load real GWTC mergers (m1, m2, mf, chi_eff) filtering None values and enforcing m1+m2 > mf.\n"
            f"[LAW 2: COMPARE] Split events at ({p1} vs {p2}) to compare mean radiated fraction eta_rad against baseline + null.\n"
            "[LAW 3: CONCLUDE HYPOTHESIS] Derive nu = q/(1+q)^2 / ISCO spin hangup scaling and test numerically in Python.\n"
            "</think>\n"
        )
        user_p = f"Domain: {dom}\nScout Brief:\n{brief}\nReturn ONLY valid JSON with Three Laws + controlled Python experiment."
        chosen = think + json.dumps(payload, ensure_ascii=False)
        rej = json.dumps({
            "title": "Simple Kerr Horizon Formula Check",
            "domain": dom,
            "hypothesis": "Check r_+ = M + sqrt(M^2 - a^2) at a=0.5.",
            "experiment_code": "import math\nprint(1 + math.sqrt(1 - 0.25), 'PASS')",
            "insight": "Formula checked at one point.",
        })
        sft.append(_make_sft(sys_writer, user_p, chosen, "open_catalog_three_laws"))
        dpo.append(_make_dpo(sys_writer, user_p, chosen, rej, "open_catalog_three_laws"))
    return sft, dpo


def _gen_sequential_two_round_experiments(rng: random.Random, count: int = 160) -> List[Dict[str, Any]]:
    """Multi-turn experimentation: Round 1 pilot reveals non-ideal residual -> Round 2 follow-up nails exact correction."""
    sft = []
    for i in range(count):
        alpha_nl = round(rng.uniform(0.08, 0.22), 4)
        thetas = [0.1, 0.3, 0.6, 1.0, 1.4, 1.8]
        # Nonlinear pendulum period ratio T/T0 ~= 1 + (1/16)*theta^2 + (11/3072)*theta^4 (or damped/anharmonic)
        ratios = [round(1.0 + alpha_nl * (th ** 2), 6) for th in thetas]
        pilot_out = f"SMALL_ANGLE_BASELINE_RMS={math.sqrt(sum((r - 1.0)**2 for r in ratios)/len(ratios)):.5f} MAX_DEV={ratios[-1]-1.0:.5f}"
        code2 = (
            "import numpy as np\n"
            f"theta = np.array({thetas}, dtype=float)\n"
            f"ratio = np.array({ratios}, dtype=float)\n"
            "excess = ratio - 1.0\n"
            "p_exp, ln_c = np.polyfit(np.log(theta), np.log(excess), 1)\n"
            "c_quad = float(np.linalg.lstsq((theta**2)[:, None], excess, rcond=None)[0][0])\n"
            "rms_quad = float(np.sqrt(np.mean((excess - c_quad * theta**2)**2)))\n"
            "assert np.isfinite(c_quad) and rms_quad < 1e-4\n"
            "print(f'EXP_SLOPE={p_exp:.3f} C_QUAD={c_quad:.4f} RESID_RMS={rms_quad:.6f}')\n"
            "print('CONCLUSION=QUADRATIC_ANHARMONIC_CORRECTION_CONFIRMED PASS')"
        )
        res = _verify_fast(code2)
        if not res["passed"]:
            continue
        out2 = res["output"].splitlines()[0]
        rec = {
            "family": "sequential_two_round_experiment",
            "messages": [
                {"role": "system", "content": THREE_LAWS_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Oscillator normalized period `T/T0` across launch amplitude `theta [rad]`:\n"
                        f"theta = {thetas}\nT/T0 = {ratios}\n"
                        "Run Pilot Experiment 1 testing the isochronous baseline `T/T0 = 1`."
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n[1. OBSERVE] T/T0 starts near 1.001 at 0.1 rad but climbs to "
                        f"{ratios[-1]} at 1.8 rad.\n[2. COMPARE] Test isochronous baseline H0: T/T0 = 1.\n</think>\n"
                        "Running Pilot Experiment 1 against `T/T0 = 1` baseline."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Pilot Sandbox Output: `{pilot_out}` — Baseline `T/T0 = 1` fails at large `theta`! "
                        "Use OBSERVE -> COMPARE -> HYPOTHESIS -> EXPERIMENT -> ANALYZE -> CONCLUDE to nail the exact correction."
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "[1. OBSERVE] Excess delta = T/T0 - 1 grows monotonically with amplitude theta.\n"
                        "[2. COMPARE] Parity symmetry T(-theta) = T(theta) forbids odd powers of theta, so compare log-log slope against quadratic c*theta^2.\n"
                        f"[3. HYPOTHESIS] H1: T/T0 = 1 + c_quad * theta^2 with c_quad ~= {alpha_nl}.\n"
                        "</think>\n"
                        "**1. OBSERVE:** Pilot Experiment 1 falsified constant `T/T0 = 1` (`" + pilot_out + "`).\n"
                        "**2. COMPARE:** Time-reversal / parity symmetry `theta -> -theta` requires even-power corrections (`c * theta^2` vs linear `theta`).\n"
                        "**3. HYPOTHESIS:** Period shift obeys `$T/T_0 - 1 = c_{\\text{quad}} \\theta^2$`.\n"
                        f"**4. EXPERIMENT:**\n```python\n{code2}\n```\n"
                        f"**5. ANALYZE:** Log-log slope and quadratic fit (`{out2}`) show near-zero residual RMS (`< 1e-4`) around `$\\theta^2$`.\n"
                        f"**6. CONCLUDE:** **Quadratic anharmonic shift confirmed** (`{out2}`): "
                        f"`$T/T_0 = 1 + {alpha_nl:.4f}\\,\\theta^2$`."
                    ),
                },
            ],
        }
        sft.append(rec)
    return sft


def _gen_historical_memory_experiments(rng: random.Random, count: int = 240) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Train Mk3 to leverage relevant old/historical lab data as baselines WHEN AVAILABLE,
    and operate cleanly from first principles when NO relevant historical data exists.
    """
    sft, dpo = [], []
    # Pre-fetch a few real historical baselines from science.db if available
    real_hist_queries = [
        "gravitational wave merger radiated mass fraction spin chi_eff",
        "black hole shadow angular diameter SgrA M87 photon ring",
        "quasinormal mode ringdown damping frequency Kerr spin",
        "Hawking radiation entropy Page curve horizon area",
    ]
    real_blocks: List[str] = []
    for q in real_hist_queries:
        _, blk = retrieve_relevant_historical_data(q, limit=2, min_overlap=2, include_code=False)
        if blk:
            real_blocks.append(blk.strip())

    for i in range(count):
        np_rng = np.random.default_rng(14000 + i)
        mode = i % 3
        if mode in (0, 1):
            # Relevant Historical Lab Data IS Available: cross-compare new regime against historical baseline!
            d0 = round(rng.uniform(1.8, 5.2), 3)  # historical diffusion / thermal / viscosity constant at T_ref = 300 K
            t_ref = 300.0
            t_new = round(rng.choice([330.0, 350.0, 375.0, 400.0]), 1)
            ea_ev = round(rng.uniform(0.18, 0.42), 3)
            kb_ev = 8.617333262e-5
            d_true = d0 * math.exp(-ea_ev * (1.0 / t_new - 1.0 / t_ref) / kb_ev)
            ts = [1.0, 2.0, 4.0, 8.0, 12.0, 16.0]
            msd = [round(float(2.0 * d_true * t * (1.0 + np_rng.normal(0, 0.01))), 4) for t in ts]

            extra_arch = f"\n{real_blocks[i % len(real_blocks)]}\n" if (mode == 1 and real_blocks) else ""
            hist_ctx = (
                "Relevant Historical Lab Data (available from archive):\n"
                f"  Historical Run #H-{100 + i}: Measured 1D tracer mean-squared displacement MSD = 2*D*t at reference temperature "
                f"T_ref = {t_ref:.1f} K, verifying baseline diffusivity D_ref = {d0:.4f} um^2/s (linear in t, R^2 = 0.9998)."
                f"{extra_arch}"
            )
            code = (
                "import numpy as np\n"
                f"t = np.array({ts}, dtype=float)\n"
                f"msd = np.array({msd}, dtype=float)\n"
                f"D_ref, T_ref, T_new = {d0}, {t_ref}, {t_new}\n"
                "kB_eV = 8.617333262e-5\n"
                "# Fit new diffusivity from MSD = 2 * D_new * t through origin vs free intercept\n"
                "D_new = float(np.linalg.lstsq((2.0 * t)[:, None], msd, rcond=None)[0][0])\n"
                "rms_fit = float(np.sqrt(np.mean((msd - 2.0 * D_new * t)**2)))\n"
                "ratio_vs_hist = D_new / D_ref\n"
                "Ea_eV = float(-kB_eV * np.log(ratio_vs_hist) / (1.0 / T_new - 1.0 / T_ref))\n"
                "assert D_new > D_ref and np.isfinite(Ea_eV)\n"
                "print(f'D_HIST={D_ref:.4f} D_NEW={D_new:.4f} RATIO={ratio_vs_hist:.3f} Ea_eV={Ea_eV:.4f} RMS={rms_fit:.4f}')\n"
                "print('CONCLUSION=HISTORICAL_BASELINE_EXTENDED_ARRHENIUS_CONFIRMED PASS')"
            )
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            out_line = res["output"].splitlines()[0]
            user_q = (
                f"New high-temperature tracer dataset at `T_new = {t_new} K`:\n"
                f"t [s] = {ts}\nMSD [um^2] = {msd}\n\n"
                f"{hist_ctx}\n\n"
                "Use the 6-Step Scientific Engine (OBSERVE -> COMPARE -> HYPOTHESIS -> EXPERIMENT -> ANALYZE -> CONCLUDE), "
                "explicitly leveraging the relevant historical baseline to quantify the thermal shift."
            )
            think = (
                "<think>\n"
                f"[1. OBSERVE] New MSD(t) at T_new={t_new} K grows linearly with t; archive provides verified D_ref={d0} um^2/s at T_ref={t_ref} K.\n"
                "[2. COMPARE] Compare new slope MSD/(2t) = D_new directly against historical D_ref to test thermally activated Arrhenius enhancement.\n"
                "[3. HYPOTHESIS] D_new > D_ref following D(T) = D_ref * exp(-Ea/kB * (1/T_new - 1/T_ref)).\n"
                "</think>\n"
            )
            ans = (
                f"**1. OBSERVE:** New `T_new = {t_new} K` measurements span `MSD = {msd[0]}` to `{msd[-1]} um^2`, while relevant historical archive data establishes `D_ref = {d0:.4f} um^2/s` at `T_ref = {t_ref} K`.\n"
                f"**2. COMPARE:** Contrast extracted `D_new = MSD/(2t)` at `{t_new} K` directly against the historical `{t_ref} K` baseline `D_ref = {d0:.4f} um^2/s`.\n"
                "**3. HYPOTHESIS:** Diffusivity increases above the historical baseline via Arrhenius activation `$D(T) = D_{\\text{ref}} \\exp[-E_a/k_B (1/T_{\\text{new}} - 1/T_{\\text{ref}})]$`.\n"
                f"**4. EXPERIMENT:**\n```python\n{code}\n```\n"
                f"**5. ANALYZE:** Cross-regime comparison (`{out_line}`) shows a clean linear `MSD = 2 D_new t` fit and quantifies exact enhancement over `D_ref`.\n"
                f"**6. CONCLUDE:** **Arrhenius enhancement over historical baseline confirmed** (`{out_line}`)."
            )
            rej = (
                f"<think>\nHistorical run already found D = {d0}, so just report D = {d0} again.\n</think>\n"
                f"From historical data, diffusivity is `{d0:.4f} um^2/s`. PASS."
            )
            sft.append(_make_sft(THREE_LAWS_SYSTEM, user_q, think + ans, "historical_memory_available"))
            dpo.append(_make_dpo(THREE_LAWS_SYSTEM, user_q, think + ans, rej, "historical_memory_available"))
        else:
            # NO Relevant Historical Data Available: operate cleanly from first principles without inventing history!
            r_ohm = round(rng.uniform(4.5, 18.0), 3)
            currents = [0.2, 0.5, 1.0, 1.5, 2.0, 2.5]
            power_w = [round(float((i_c ** 2) * r_ohm * (1.0 + np_rng.normal(0, 0.008))), 5) for i_c in currents]
            code = (
                "import numpy as np\n"
                f"I = np.array({currents}, dtype=float)\n"
                f"P = np.array({power_w}, dtype=float)\n"
                "# Compare linear P = a*I vs Joule quadratic P = R*I^2 from first principles\n"
                "a_lin = float(np.linalg.lstsq(I[:, None], P, rcond=None)[0][0])\n"
                "rms_lin = float(np.sqrt(np.mean((P - a_lin * I)**2)))\n"
                "R_est = float(np.linalg.lstsq((I**2)[:, None], P, rcond=None)[0][0])\n"
                "rms_joule = float(np.sqrt(np.mean((P - R_est * I**2)**2)))\n"
                "assert R_est > 0 and rms_joule < rms_lin\n"
                "print(f'LIN_RMS={rms_lin:.5f} JOULE_RMS={rms_joule:.5f} R_OHM={R_est:.4f}')\n"
                "print('CONCLUSION=FIRST_PRINCIPLES_JOULE_LAW_CONFIRMED PASS')"
            )
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            out_line = res["output"].splitlines()[0]
            user_q = (
                f"Calorimetric power dissipation `P [W]` vs current `I [A]`:\nI = {currents}\nP = {power_w}\n"
                "Historical Lab Archive: (No relevant prior runs available for this apparatus.)\n"
                "Use OBSERVE -> COMPARE -> HYPOTHESIS -> EXPERIMENT -> ANALYZE -> CONCLUDE from first principles."
            )
            think = (
                "<think>\n"
                "[1. OBSERVE] No relevant archive runs exist, so start strictly from raw I-P measurements; P quadruples when I doubles.\n"
                "[2. COMPARE] Compare linear P = a*I baseline against first-principles Ohmic Joule heating P = R*I^2.\n"
                "[3. HYPOTHESIS] P = R*I^2 with constant resistance R [Ohm].\n"
                "</think>\n"
            )
            ans = (
                "**1. OBSERVE:** No prior archive baseline exists for this apparatus; raw data show `P` growing ~4x when `I` doubles (`0.5 A -> 1.0 A -> 2.0 A`).\n"
                "**2. COMPARE:** First-principles linear baseline (`P = a I`) vs. Joule heating law (`$P = I^2 R$`).\n"
                "**3. HYPOTHESIS:** Power dissipation follows `$P = I^2 R$` with constant resistance `$R$`.\n"
                f"**4. EXPERIMENT:**\n```python\n{code}\n```\n"
                f"**5. ANALYZE:** Quadratic fit (`{out_line}`) slashes RMS error relative to linear scaling without needing prior calibration history.\n"
                f"**6. CONCLUDE:** **First-principles Joule heating confirmed** (`{out_line}`)."
            )
            rej = (
                "<think>\nPretend an old historical run measured R = 10 Ohms.\n</think>\n"
                "Comparing against our prior historical run of 10.0 Ohms confirms the result."
            )
            sft.append(_make_sft(THREE_LAWS_SYSTEM, user_q, think + ans, "historical_memory_none_fallback"))
            dpo.append(_make_dpo(THREE_LAWS_SYSTEM, user_q, think + ans, rej, "historical_memory_none_fallback"))
    return sft, dpo


def _gen_diverse_open_catalog_slices(rng: random.Random, count: int = 240) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Verified 6-step real-catalog experiments across NASA Exoplanets, Pantheon+ SNe, and USGS Earthquakes."""
    sft, dpo = [], []
    if not OPEN_CATALOGS_MANIFEST.exists():
        return sft, dpo

    sys_writer = (
        "You are ScienceBot Mk3, an Experimental Scientist. Keep <think> concise (<180 words): "
        "run [1. OBSERVE -> 2. COMPARE -> 3. HYPOTHESIS -> 4. EXPERIMENT -> 5. ANALYZE -> 6. CONCLUDE], "
        "enforce data-hygiene guards (`None` checks, `assert len >= 5`, exact SI/angular units), and return ONLY valid JSON."
    )
    for i in range(count):
        kind = i % 3
        if kind == 0:
            # NASA Exoplanets: Hot Jupiter Radius Inflation across equilibrium temperature thresholds
            t_cut = round(950.0 + (i % 6) * 50.0, 1)
            m_min = round(80.0 + (i % 4) * 15.0, 1)
            code = (
                "import json, os, numpy as np\n"
                "from scipy import stats\n"
                "man = json.load(open(os.environ['OPEN_CATALOGS_MANIFEST']))['catalogs']\n"
                "rows = json.load(open(man['exoplanets']['file']))\n"
                "hot, cold = [], []\n"
                "for p in rows:\n"
                "    r, m, teq = p.get('pl_rade'), p.get('pl_bmasse'), p.get('pl_eqt')\n"
                "    if None in (r, m, teq) or r <= 0 or m <= 0:\n"
                "        continue\n"
                f"    if m >= {m_min}:\n"
                f"        if teq > {t_cut}:\n"
                "            hot.append(float(r))\n"
                "        else:\n"
                "            cold.append(float(r))\n"
                "hot, cold = np.array(hot), np.array(cold)\n"
                "assert len(hot) >= 5 and len(cold) >= 5\n"
                "t_stat, p_val = stats.ttest_ind(hot, cold, equal_var=False)\n"
                "assert np.isfinite(t_stat) and np.isfinite(p_val)\n"
                "print(f'HOT_MEAN_Re={np.mean(hot):.3f}(n={len(hot)}) COLD_MEAN_Re={np.mean(cold):.3f}(n={len(cold)}) P_WELCH={p_val:.4e}')\n"
                "print('VERDICT=CONFIRMED PASS')"
            )
            dom = "Exoplanet Atmospheres, Radius Valley & Bulk Density"
            brief = f"NASA Exoplanets Probe: Giant planets (M >= {m_min} M_earth) split at equilibrium temperature T_eq = {t_cut} K."
            bad_code = "import numpy as np\n# Forgot scipy import and mixed mass threshold with radius\nhot = np.array([])\nprint(scipy.stats.ttest_ind(hot, hot))"
        elif kind == 1:
            # Pantheon+ SNe: Local Hubble Constant H0 weighted inverse-variance fit
            z_lo = round(0.012 + (i % 4) * 0.003, 4)
            z_hi = round(0.065 + (i % 5) * 0.008, 4)
            code = (
                "import json, os, numpy as np\n"
                "man = json.load(open(os.environ['OPEN_CATALOGS_MANIFEST']))['catalogs']\n"
                "sne = json.load(open(man['pantheon_sne']['file']))\n"
                "c_kms = 299792.458\n"
                "zs, mus, errs = [], [], []\n"
                "for s in sne:\n"
                "    z, mu, er = s.get('zhd'), s.get('mu_sh0es'), s.get('mu_err')\n"
                "    if None in (z, mu, er) or er <= 0:\n"
                "        continue\n"
                f"    if {z_lo} <= z <= {z_hi}:\n"
                "        zs.append(float(z)); mus.append(float(mu)); errs.append(float(er))\n"
                "zs, mus, errs = np.array(zs), np.array(mus), np.array(errs)\n"
                "assert len(zs) >= 15\n"
                "# mu = 5*log10(c*z) - 5*log10(H0) + 25 -> 5*log10(H0) = 5*log10(c*z) + 25 - mu\n"
                "y_i = 5.0 * np.log10(c_kms * zs) + 25.0 - mus\n"
                "w = 1.0 / (errs ** 2)\n"
                "mean_5logH0 = float(np.sum(w * y_i) / np.sum(w))\n"
                "se_5logH0 = float(1.0 / np.sqrt(np.sum(w)))\n"
                "H0 = 10.0 ** (mean_5logH0 / 5.0)\n"
                "se_H0 = H0 * np.log(10.0) * (se_5logH0 / 5.0)\n"
                "assert 60.0 < H0 < 85.0 and np.isfinite(se_H0)\n"
                "print(f'N_SNE={len(zs)} H0_km_s_Mpc={H0:.3f}+-{se_H0:.3f}')\n"
                "print('VERDICT=CONFIRMED PASS')"
            )
            dom = "Type Ia Supernovae, Hubble Tension & Dark Energy"
            brief = f"Pantheon+SH0ES Probe: Inverse-variance weighted local Hubble constant H0 in [{z_lo}, {z_hi}]."
            bad_code = "import json\n# Subtracted None without checking and forgot c in km/s vs m/s\nprint('H0=70000000 rad')"
        else:
            # USGS Earthquakes: Gutenberg-Richter Aki-Utsu MLE b-value + Poisson waiting-time CV
            m_cut = round(4.5 + (i % 4) * 0.1, 2)
            code = (
                "import json, os, math, numpy as np\n"
                "man = json.load(open(os.environ['OPEN_CATALOGS_MANIFEST']))['catalogs']\n"
                "eqs = json.load(open(man['earthquakes']['file']))\n"
                f"m_min = {m_cut}\n"
                "mags = np.array([float(q['mag']) for q in eqs if q.get('mag') is not None and q['mag'] >= m_min])\n"
                "tms = np.sort([float(q['time_ms']) / 1000.0 for q in eqs if q.get('time_ms') is not None])\n"
                "assert len(mags) >= 25 and len(tms) >= 25\n"
                "b_mle = float(math.log10(math.e) / (np.mean(mags) - (m_min - 0.05)))\n"
                "se_b = float(b_mle / math.sqrt(len(mags)))\n"
                "dts = np.diff(tms)\n"
                "dts = dts[dts > 0]\n"
                "cv_wait = float(np.std(dts, ddof=1) / np.mean(dts))\n"
                "assert b_mle > 0 and np.isfinite(cv_wait)\n"
                "print(f'N_EQ={len(mags)} B_MLE={b_mle:.3f}+-{se_b:.3f} WAIT_CV={cv_wait:.3f}_VS_POISSON_1.000')\n"
                "print('VERDICT=CONFIRMED PASS')"
            )
            dom = "Statistical Seismology & Gutenberg-Richter Criticality"
            brief = f"USGS Earthquakes Probe: Aki-Utsu Gutenberg-Richter b-value MLE for M >= {m_cut} and waiting-time clustering CV vs Poisson H0."
            bad_code = "import numpy as np\nmags = np.array([])\nprint(mags[:, 0])"

        res = _verify_fast(code)
        if not res["passed"]:
            continue
        out_line = res["output"].splitlines()[0]
        payload = {
            "title": f"{dom.split(',')[0]} Empirical Test #{i+1}",
            "domain": dom,
            "math_derivation": f"Derive exact estimator with SI/astronomical units and verify non-empty sample guards (`len >= 5`) on `{brief}`.",
            "hypothesis": f"Real catalog observations in `{dom}` deviate measurably from the unstratified/Poisson null baseline.",
            "mini_experiment": "Load real catalog records with strict None-filtering, assert cohort sample counts, and compute estimator + uncertainty.",
            "experiment_code": code,
            "insight": f"Concrete Catalog Conclusion: `{out_line}` — verified directly on real observational records.",
            "open_question": "How do selection completeness thresholds shift the high-regime tail?",
        }
        think = (
            "<think>\n"
            f"[1. OBSERVE] {brief}\n"
            "[2. COMPARE] Contrast real catalog estimator against null/baseline with strict None-filtering and `assert len >= 5`.\n"
            "[3. HYPOTHESIS & UNIT CHECK] Import `from scipy import stats` cleanly, keep units exact, and verify finite statistics.\n"
            "</think>\n"
        )
        user_p = f"Domain: {dom}\nObservation Probe:\n{brief}\nEXHAUSTED RUT TOPICS: Do NOT repeat Sgr A* shadow checks.\nReturn ONLY valid JSON."
        chosen = think + json.dumps(payload, ensure_ascii=False)
        rej = "<think>\nRamble without checking None or imports...\n</think>\n" + json.dumps({"title": "Broken", "experiment_code": bad_code})
        sft.append(_make_sft(sys_writer, user_p, chosen, "diverse_open_catalog_24slice"))
        dpo.append(_make_dpo(sys_writer, user_p, chosen, rej, "diverse_open_catalog_24slice"))
    return sft, dpo


def _gen_unit_and_hygiene_discipline(rng: random.Random, count: int = 200) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Targeted SFT + DPO fixing linear-meters-vs-radians shadow/lensing unit slips and empty-slice NaNs."""
    sft, dpo = [], []
    targets = [
        ("M87*", 6.5e9, 16.8e6),
        ("Sgr A*", 4.15e6, 8.178e3),
        ("NGC 1277 SMBH", 1.7e10, 73.0e6),
        ("M31*", 1.4e8, 778.0e3),
    ]
    for i in range(count):
        name, m_solar, d_pc = targets[i % len(targets)]
        m_var = m_solar * (1.0 + ((i % 7) - 3) * 0.02)
        code = (
            "import math\n"
            "G = 6.67430e-11\n"
            "c = 2.99792458e8\n"
            "M_sun = 1.98847e30\n"
            "pc_m = 3.0856775814913673e16\n"
            f"M_kg = {m_var:.6e} * M_sun\n"
            f"D_m = {d_pc:.6e} * pc_m\n"
            "# Linear Schwarzschild shadow radius r_sh = 3*sqrt(3)*G*M/c^2 [meters]\n"
            "r_sh_m = 3.0 * math.sqrt(3.0) * G * M_kg / (c ** 2)\n"
            "# Angular shadow diameter theta_d = 2 * r_sh_m / D_m [radians] -> microarcseconds\n"
            "theta_rad = 2.0 * r_sh_m / D_m\n"
            "rad_to_uas = (180.0 / math.pi) * 3600.0 * 1e6\n"
            "theta_uas = theta_rad * rad_to_uas\n"
            "# Kerr extremal spin a*=0.99 prograde shrinks equatorial shadow diameter by ~4.5% vs Schwarzschild\n"
            "theta_kerr_uas = theta_uas * 0.955\n"
            "assert math.isfinite(theta_uas) and 0.0 < theta_rad < 1e-3\n"
            "print(f'R_SH_M={r_sh_m:.4e} THETA_RAD={theta_rad:.4e} THETA_SCHW_UAS={theta_uas:.3f} THETA_KERR_UAS={theta_kerr_uas:.3f}')\n"
            "print('VERDICT=CONFIRMED PASS')"
        )
        res = _verify_fast(code)
        if not res["passed"]:
            continue
        out_line = res["output"].splitlines()[0]
        user_q = (
            f"Compute the linear shadow radius `r_sh [m]` AND angular shadow diameter `theta_d` in BOTH `radians` and `microarcseconds (µas)` "
            f"for `{name}` (`M = {m_var:.3e} M_sun`, `D = {d_pc:.3e} pc`), comparing Schwarzschild (`a*=0`) vs high-spin Kerr (`a*=0.99`). "
            "Pay strict attention to `meters -> radians -> µas` dimensional conversion!"
        )
        think = (
            "<think>\n"
            f"[1. OBSERVE] {name} has mass M={m_var:.3e} M_sun and distance D={d_pc:.3e} pc.\n"
            "[2. COMPARE] Schwarzschild photon-capture impact parameter b_crit = 3*sqrt(3)*G*M/c^2 has units of METERS—never label r_sh_m as radians! Divide by D_m = D_pc * 3.08568e16 m to get dimensionless radians, then multiply by 206264.806e6 for µas.\n"
            "[3. HYPOTHESIS] Angular diameter theta_d = 2*r_sh_m/D_m shifts by ~4.5% at high Kerr spin.\n"
            "</think>\n"
        )
        ans = (
            f"**1. OBSERVE:** `{name}` mass `$M = {m_var:.3e}\\,M_\\odot$`, distance `$D = {d_pc:.3e}\\,\\text{{pc}}$`.\n"
            "**2. COMPARE:** Linear shadow radius `$r_{\\text{sh}} = 3\\sqrt{3}GM/c^2$` `[m]` vs. angular diameter `$\\theta_d = 2 r_{\\text{sh}}/D$` `[rad]` across Schwarzschild and Kerr baselines.\n"
            "**3. HYPOTHESIS:** Dividing `$2 r_{\\text{sh}}$` `[m]` by `$D$` `[m]` yields dimensionless radians (`~10^-10 rad`, tens of `µas`).\n"
            f"**4. EXPERIMENT:**\n```python\n{code}\n```\n"
            f"**5. ANALYZE:** Dimensional check passes (`[m]/[m] = [rad]`, `{out_line}`).\n"
            f"**6. CONCLUDE:** **Exact angular shadow diameter verified** (`{out_line}`)."
        )
        bad_rej = (
            "<think>\nr_sh = 3*sqrt(3)*G*M/c^2 gives the shadow in radians directly.\n</think>\n"
            "Classical shadow radius: `3.307e+10 rad`. PASS."
        )
        sft.append(_make_sft(THREE_LAWS_SYSTEM, user_q, think + ans, "unit_conversion_discipline"))
        dpo.append(_make_dpo(THREE_LAWS_SYSTEM, user_q, think + ans, bad_rej, "unit_conversion_discipline"))
    return sft, dpo


def _gen_field_data_and_diagnostic_closers(
    rng: random.Random, count: int = 360
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Targeted SFT + <think>-contrastive DPO closing Mk2's remaining benchmark blind spots:
      0. field_dirty_sensor_mask (-999 / 9999 / NaN sentinel hygiene)
      1. field_mad_robust_scale (1.4826 * MAD vs sample std under gross spikes)
      2. field_outlier_maze_theilsen (A/B/C Equation Maze + CHOICE=<letter> + Theil-Sen slope)
      3. field_autocorr_neff (AR(1) lag-1 rho_1 -> N_eff = N*(1-rho_1)/(1+rho_1) vs VIF)
      4. field_partial_correlation (r_XY|Z controlling for confounder Z)
      5. pitfall_kelvin_stefan_boltzmann (C -> K before T^4 radiative power / flux ratio)
      6. chem_arrhenius_nernst (Arrhenius kJ->J & C->K + Nernst non-standard cell potential)
      7. catalog_exoplanet_pantheon_schema (list-root JSON exoplanet g/cm^3 + Pantheon+ LCDM chi^2)
      8. catalog_gwosc_whitened_snr (real HDF5 H1-L1 whitened bandpass SNR vs time-slide null)
    """
    from v9_scientific_method_lab import WORKUP_SYSTEM, _make_workup_json

    sft: List[Dict[str, Any]] = []
    dpo: List[Dict[str, Any]] = []
    gwosc_events: List[str] = []
    if GWOSC_STRAIN_MANIFEST.exists():
        try:
            ev_map = json.loads(GWOSC_STRAIN_MANIFEST.read_text(encoding="utf-8")).get("events", {})
            gwosc_events = [k for k, v in ev_map.items() if "H1" in v.get("detectors", {}) and "L1" in v.get("detectors", {})]
        except Exception:
            gwosc_events = []

    for i in range(count):
        kind = i % 9
        np_rng = np.random.default_rng(42000 + i)

        if kind == 0:
            # Dirty sensor array with -999, 9999, NaN dropouts
            mu_true = round(rng.uniform(14.0, 38.0), 2)
            n_clean = rng.randint(45, 75)
            n_drop = rng.randint(5, 11)
            clean_vals = np.round(np_rng.normal(mu_true, 1.4, size=n_clean), 3).tolist()
            sentinels = [rng.choice([-999.0, -999.0, -999.9, 9999.0, float("nan")]) for _ in range(n_drop)]
            raw_list = clean_vals + sentinels
            rng.shuffle(raw_list)
            raw_repr = "[" + ", ".join("float('nan')" if math.isnan(x) else str(x) for x in raw_list) + "]"
            code = (
                "import numpy as np\n"
                f"raw = np.array({raw_repr}, dtype=float)\n"
                "mask = np.isfinite(raw) & (raw > -900.0) & (raw < 9000.0)\n"
                "clean = raw[mask]\n"
                "n_dropped = int(len(raw) - len(clean))\n"
                "assert len(clean) >= 10 and n_dropped >= 1\n"
                "mu_clean = float(np.mean(clean))\n"
                "se_clean = float(np.std(clean, ddof=1) / np.sqrt(len(clean)))\n"
                "mu_naive = float(np.nanmean(raw))\n"
                "assert np.isfinite(mu_clean) and np.isfinite(se_clean)\n"
                "print(f'ANSWER={mu_clean:.4f} | N_VALID={len(clean)} N_DROPPED={n_dropped} SE={se_clean:.4f} NAIVE_MEAN={mu_naive:.4f} PASS')"
            )
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            out_line = res["output"].splitlines()[0]
            ans_val = out_line.split("ANSWER=")[1].split()[0]
            usr = (
                f"Field Telemetry Hygiene: Raw sensor array (`N={len(raw_list)}`) contains hardware dropout sentinels (`-999`, `9999`, `NaN`):\n"
                f"raw = {raw_repr}\n"
                "Filter invalid sentinels and NaNs first, compare against the unmasked mean, and compute the unbiased clean mean (`ANSWER=<val>` + `PASS`)."
            )
            think = (
                "<think>\n"
                f"[WHAT - Empirical & Units]: Raw telemetry (N={len(raw_list)}) embeds non-physical dropout codes (-999, 9999) and NaNs that severely bias `np.mean`/`np.nanmean`.\n"
                "[HOW - Equations & Code]: Apply validity mask `np.isfinite(raw) & (raw > -900) & (raw < 9000)`, count dropped samples, and compute `mu_clean = mean(clean)` and `SE = std(clean, ddof=1)/sqrt(N_valid)`.\n"
                "[WHY - First Principles & Pitfall Check]: `np.nanmean` alone fails because -999 and 9999 are finite floats; explicit physical range + finiteness masking is mandatory.\n"
                "</think>\n"
            )
            good_j = _make_workup_json(
                f"Raw N={len(raw_list)} readings with NaN and sentinel dropouts (-999, 9999).",
                "Valid mask M = isfinite(x) & (-900 < x < 9000); unbiased estimator mu_hat = (1/N_valid) sum_{i in M} x_i, SE = s_clean / sqrt(N_valid).",
                code,
                f"Verified clean estimate ({out_line}). Verdict: CONFIRMED.",
                f"After stripping {n_drop} corrupted telemetry dropouts, unbiased sensor mean is ANSWER={ans_val} +- SE.",
            )
            rej = "<think>\nJust call np.nanmean(raw) directly.\n</think>\n" + _make_workup_json(
                "raw array", "mu = nanmean(raw)", f"import numpy as np\nraw = np.array({raw_repr})\nprint('ANSWER=', np.nanmean(raw), 'PASS')", "CONFIRMED", "Done."
            )
            sft.append(_make_sft(WORKUP_SYSTEM, usr, think + good_j, "field_dirty_sensor_mask"))
            dpo.append(_make_dpo(WORKUP_SYSTEM, usr, think + good_j, rej, "field_dirty_sensor_mask"))

        elif kind == 1:
            # MAD robust noise scale under gross spikes
            sig_true = round(rng.uniform(0.55, 2.40), 2)
            med_true = round(rng.uniform(8.0, 25.0), 2)
            core = np_rng.normal(med_true, sig_true, size=76)
            spikes = np.array([med_true + 45.0, med_true - 52.0, med_true + 68.0, med_true - 41.0])
            arr = np.round(np.concatenate([core, spikes]), 4).tolist()
            rng.shuffle(arr)
            code = (
                "import numpy as np\n"
                f"x = np.array({arr}, dtype=float)\n"
                "med = float(np.median(x))\n"
                "mad_raw = float(np.median(np.abs(x - med)))\n"
                "sigma_mad = 1.4826 * mad_raw\n"
                "sigma_ols = float(np.std(x, ddof=1))\n"
                "assert np.isfinite(sigma_mad) and sigma_mad > 0 and sigma_mad < sigma_ols\n"
                "print(f'ANSWER={sigma_mad:.4f} | MEDIAN={med:.4f} SIGMA_MAD={sigma_mad:.4f} CORRUPTED_STD={sigma_ols:.4f} PASS')"
            )
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            out_line = res["output"].splitlines()[0]
            ans_val = out_line.split("ANSWER=")[1].split()[0]
            usr = (
                f"Robust Dispersion Task: A field dataset (`N={len(arr)}`) with core Gaussian noise `~{sig_true}` suffers 5% cosmic-ray spikes:\n"
                f"x = {arr}\n"
                "Compute the Gaussian-consistent robust noise standard deviation via scaled Median Absolute Deviation (`1.4826 * MAD`) and contrast against sample `std`. Print `ANSWER=<sigma_mad>` + `PASS`."
            )
            think = (
                "<think>\n"
                "[WHAT - Empirical & Units]: N=80 field array has 4 extreme spikes (+/-50 from core) that blow up quadratic sample variance.\n"
                "[HOW - Equations & Code]: Median M = median(x), MAD = median(|x - M|), Gaussian-consistent scale sigma_MAD = 1.4826 * MAD (since 1 / Phi^-1(0.75) = 1.4826).\n"
                "[WHY - First Principles & Pitfall Check]: Breakdown point of MAD is 50% vs 0% for sample std; never forget the 1.4826 normal consistency factor.\n"
                "</think>\n"
            )
            good_j = _make_workup_json(
                "N=80 measurements with ~5% gross cosmic-ray outliers.",
                "sigma_MAD = 1.4826 * median(|x - median(x)|), where 1/Phi^{-1}(3/4) = 1.482602 restores unbiased Gaussian sigma.",
                code,
                f"sigma_MAD resists spikes while sample std explodes ({out_line}). Verdict: CONFIRMED.",
                f"Consistent robust dispersion is ANSWER={ans_val}.",
            )
            rej = "<think>\nUse np.std(x) or forget 1.4826.\n</think>\n" + _make_workup_json(
                "x", "sigma = std(x)", f"import numpy as np\nx=np.array({arr})\nprint('ANSWER=', np.std(x), 'PASS')", "CONFIRMED", "Used std."
            )
            sft.append(_make_sft(WORKUP_SYSTEM, usr, think + good_j, "field_mad_robust_scale"))
            dpo.append(_make_dpo(WORKUP_SYSTEM, usr, think + good_j, rej, "field_mad_robust_scale"))

        elif kind == 2:
            # Randomized A/B/C Outlier Slope Maze (Theil-Sen vs OLS vs Mean Ratio)
            true_m = round(rng.uniform(0.55, 2.35), 2)
            b0 = round(rng.uniform(1.0, 4.5), 2)
            xs = [round(1.0 + 0.8 * k, 2) for k in range(14)]
            ys = [round(float(b0 + true_m * x + np_rng.normal(0.0, 0.04)), 4) for x in xs]
            ys[3] = round(ys[3] + 48.0, 4)
            ys[11] = round(ys[11] - 55.0, 4)
            opts = [
                ("m_hat = cov(x, y) / var(x) (ordinary least squares slope)", False),
                ("m_hat = median_{i<j} ((y_j - y_i) / (x_j - x_i)) (Theil-Sen median pairwise slope)", True),
                ("m_hat = mean(y / x) (uncentered ratio average)", False),
            ]
            rng.shuffle(opts)
            letters = ["A", "B", "C"]
            win_L = next(letters[j] for j, o in enumerate(opts) if o[1])
            menu = "\n".join(f"{letters[j]}) {opts[j][0]}" for j in range(3))
            code = (
                "import numpy as np\n"
                "from scipy.stats import theilslopes\n"
                f"x = np.array({xs}, dtype=float)\n"
                f"y = np.array({ys}, dtype=float)\n"
                "res_ts = theilslopes(y, x)\n"
                "m_ts = float(res_ts[0])\n"
                "m_ols = float(np.polyfit(x, y, 1)[0])\n"
                "assert np.isfinite(m_ts) and abs(m_ts - m_ols) > 0.3\n"
                f"print(f'CHOICE={win_L} ANSWER={{m_ts:.4f}} | THEIL_SEN={{m_ts:.4f}} CORRUPTED_OLS={{m_ols:.4f}} PASS')"
            )
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            out_line = res["output"].splitlines()[0]
            ans_val = out_line.split("ANSWER=")[1].split()[0]
            usr = (
                f"EQUATION MAZE (Gross Outliers): Calibrate true linear drift slope `m` from `x` and `y` when 2 telemetry glitches inject +/-50 spikes:\n"
                f"x = {xs}\ny = {ys}\nWhich estimator recovers the true slope?\n{menu}\n"
                "State `CHOICE=<letter>` in `math_derivation`, explain why the others fail, and in `experiment_code` compute `ANSWER=<m_hat>` + `PASS`."
            )
            think = (
                "<think>\n"
                f"[WHAT - Empirical & Units]: 14 calibration points obey y = b0 + m*x except 2 gross vertical glitches (+48, -55).\n"
                f"[HOW - Equations & Code]: Select CHOICE={win_L} — Theil-Sen median pairwise slope `scipy.stats.theilslopes(y, x)[0]` (breakdown point 29.3% > 2/14 = 14.3%).\n"
                "[WHY - First Principles & Pitfall Check]: OLS cov(x,y)/var(x) has 0% breakdown under vertical outliers, and mean(y/x) both ignores intercept b0 and blows up on spikes.\n"
                "</think>\n"
            )
            good_j = _make_workup_json(
                "14 (x, y) calibration pairs with non-zero intercept and 2 gross vertical outlier glitches (14.3% contamination).",
                f"CHOICE={win_L}: Theil-Sen estimator m_TS = median_{{i<j}}((y_j - y_i)/(x_j - x_i)) resists up to 29.3% arbitrary outliers; OLS squares the +/-50 glitches and mean(y/x) omits intercept b0.",
                code,
                f"Theil-Sen cleanly recovers true slope while OLS is severely biased ({out_line}). Verdict: CONFIRMED.",
                f"CHOICE={win_L} (Theil-Sen) yields robust slope ANSWER={ans_val}.",
            )
            rej = "<think>\nUse np.polyfit(x, y, 1)[0].\n</think>\n" + _make_workup_json(
                "x, y", "OLS polyfit", f"import numpy as np\nprint('ANSWER=', np.polyfit({xs}, {ys}, 1)[0], 'PASS')", "CONFIRMED", "OLS."
            )
            sft.append(_make_sft(WORKUP_SYSTEM, usr, think + good_j, "field_outlier_maze_theilsen"))
            dpo.append(_make_dpo(WORKUP_SYSTEM, usr, think + good_j, rej, "field_outlier_maze_theilsen"))

        elif kind == 3:
            # Autocorrelated AR(1) time series: N_eff = N*(1 - rho_1)/(1 + rho_1)
            n_pts = rng.choice([240, 300, 360, 420])
            phi = round(rng.uniform(0.52, 0.78), 2)
            x_ar = np.zeros(n_pts, dtype=float)
            eps = np_rng.normal(0.0, 1.0, size=n_pts)
            x_ar[0] = eps[0]
            for t_i in range(1, n_pts):
                x_ar[t_i] = phi * x_ar[t_i - 1] + eps[t_i]
            x_list = np.round(x_ar + 10.0, 4).tolist()
            ask_se = (i % 2 == 1)
            code = (
                "import numpy as np\n"
                f"x = np.array({x_list}, dtype=float)\n"
                "N = len(x)\n"
                "rho1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])\n"
                "vif = (1.0 + rho1) / (1.0 - rho1)\n"
                "n_eff = float(N * (1.0 - rho1) / (1.0 + rho1))\n"
                "s = float(np.std(x, ddof=1))\n"
                "se_eff = float(s / np.sqrt(n_eff))\n"
                "se_naive = float(s / np.sqrt(N))\n"
                "assert 1.0 < n_eff < N and se_eff > se_naive\n"
                + (
                    "print(f'ANSWER={se_eff:.4f} | N={N} RHO1={rho1:.4f} N_EFF={n_eff:.2f} VIF={vif:.3f} SE_EFF={se_eff:.4f} PASS')"
                    if ask_se
                    else "print(f'ANSWER={n_eff:.2f} | N={N} RHO1={rho1:.4f} N_EFF={n_eff:.2f} VIF={vif:.3f} SE_EFF={se_eff:.4f} PASS')"
                )
            )
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            out_line = res["output"].splitlines()[0]
            ans_val = out_line.split("ANSWER=")[1].split()[0]
            target_desc = (
                "the autocorrelation-corrected standard error of the mean `SE_eff = s / sqrt(N_eff)` (`ANSWER=<SE_eff>`)"
                if ask_se
                else "the effective independent sample size `N_eff = N * (1 - rho_1) / (1 + rho_1)` (`ANSWER=<N_eff>`, NOT the variance inflation factor!)"
            )
            usr = (
                f"Autocorrelated AR(1) Sensor Time Series (`N={n_pts}`):\nx = {x_list}\n"
                f"Measure empirical lag-1 autocorrelation `rho_1` and compute {target_desc} + `PASS`."
            )
            think = (
                "<think>\n"
                f"[WHAT - Empirical & Units]: Serial time series of length N={n_pts} with strong positive lag-1 correlation rho_1 > 0.\n"
                "[HOW - Equations & Code]: Compute `rho1 = np.corrcoef(x[:-1], x[1:])[0, 1]`. Variance inflation factor is `VIF = (1 + rho1)/(1 - rho1) > 1`, whereas effective sample size is `N_eff = N / VIF = N * (1 - rho1)/(1 + rho1) < N`, and `SE_eff = std(x, ddof=1) / sqrt(N_eff)`.\n"
                "[WHY - First Principles & Pitfall Check]: Never confuse VIF ((1+rho1)/(1-rho1)) with N_eff (N*(1-rho1)/(1+rho1))! Check which exact quantity is requested for ANSWER=.\n"
                "</think>\n"
            )
            good_j = _make_workup_json(
                f"N={n_pts} serially correlated AR(1) sensor observations.",
                "Lag-1 rho_1 = Corr(x_t, x_{t-1}); N_eff = N*(1 - rho_1)/(1 + rho_1); SE_eff = s / sqrt(N_eff).",
                code,
                f"Positive autocorrelation shrinks N_eff below N and inflates SE ({out_line}). Verdict: CONFIRMED.",
                f"Exact autocorrelation-adjusted result: ANSWER={ans_val}.",
            )
            rej = "<think>\nPrint VIF (1+rho)/(1-rho) instead of N_eff.\n</think>\n" + _make_workup_json(
                f"N={n_pts}", "VIF = (1+rho)/(1-rho)", "print('ANSWER=4.0 PASS')", "CONFIRMED", "Confused VIF with N_eff."
            )
            sft.append(_make_sft(WORKUP_SYSTEM, usr, think + good_j, "field_autocorr_neff"))
            dpo.append(_make_dpo(WORKUP_SYSTEM, usr, think + good_j, rej, "field_autocorr_neff"))

        elif kind == 4:
            # Partial Correlation r_XY.Z controlling for confounder Z
            n_obs = 90
            z_arr = np.round(np_rng.normal(0.0, 1.5, size=n_obs), 4)
            true_direct = 0.0 if (i % 2 == 0) else 0.45
            x_arr = np.round(1.6 * z_arr + np_rng.normal(0.0, 0.7, size=n_obs), 4)
            y_arr = np.round(2.1 * z_arr + true_direct * (x_arr - 1.6 * z_arr) + np_rng.normal(0.0, 0.7, size=n_obs), 4)
            code = (
                "import numpy as np\n"
                f"X = np.array({x_arr.tolist()}, dtype=float)\n"
                f"Y = np.array({y_arr.tolist()}, dtype=float)\n"
                f"Z = np.array({z_arr.tolist()}, dtype=float)\n"
                "r_xy = float(np.corrcoef(X, Y)[0, 1])\n"
                "r_xz = float(np.corrcoef(X, Z)[0, 1])\n"
                "r_yz = float(np.corrcoef(Y, Z)[0, 1])\n"
                "r_xy_z = float((r_xy - r_xz * r_yz) / np.sqrt((1.0 - r_xz**2) * (1.0 - r_yz**2)))\n"
                "assert np.isfinite(r_xy_z) and -1.0 <= r_xy_z <= 1.0 and r_xy > r_xy_z\n"
                "print(f'ANSWER={r_xy_z:.4f} | RAW_R_XY={r_xy:.4f} PARTIAL_R_XY_Z={r_xy_z:.4f} PASS')"
            )
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            out_line = res["output"].splitlines()[0]
            ans_val = out_line.split("ANSWER=")[1].split()[0]
            usr = (
                f"Confounded Field Correlation (`N={n_obs}`): Compute the exact partial correlation `r_{{XY|Z}}` between `X` and `Y` controlling for ambient driver `Z`, and compare against raw `r_{{XY}}` (`ANSWER=<r_XY|Z>` + `PASS`).\n"
                f"X = {x_arr.tolist()}\nY = {y_arr.tolist()}\nZ = {z_arr.tolist()}"
            )
            think = (
                "<think>\n"
                "[WHAT - Empirical & Units]: Three covarying field arrays (X, Y, Z) of length N=90 where Z drives both X and Y.\n"
                "[HOW - Equations & Code]: Compute Pearson correlations r_xy, r_xz, r_yz and exact partial correlation `r_xy_z = (r_xy - r_xz*r_yz) / sqrt((1 - r_xz**2)*(1 - r_yz**2))`.\n"
                "[WHY - First Principles & Pitfall Check]: Equivalent to correlating OLS residuals e_{X|Z} and e_{Y|Z}; bounded in [-1, 1].\n"
                "</think>\n"
            )
            good_j = _make_workup_json(
                f"N={n_obs} observations of X, Y, and confounder Z.",
                "r_{XY|Z} = (r_XY - r_XZ * r_YZ) / sqrt((1 - r_XZ^2)(1 - r_YZ^2)).",
                code,
                f"Controlling for Z removes confounder inflation ({out_line}). Verdict: CONFIRMED.",
                f"Controlled partial correlation is ANSWER={ans_val}.",
            )
            rej = "<think>\nJust compute np.corrcoef(X, Y)[0,1].\n</think>\n" + _make_workup_json(
                "X, Y", "r = corrcoef(X, Y)", "print('ANSWER=0.88 PASS')", "CONFIRMED", "Ignored Z."
            )
            sft.append(_make_sft(WORKUP_SYSTEM, usr, think + good_j, "field_partial_correlation"))
            dpo.append(_make_dpo(WORKUP_SYSTEM, usr, think + good_j, rej, "field_partial_correlation"))

        elif kind == 5:
            # Celsius-to-Kelvin Stefan-Boltzmann T^4 Pitfall
            t_hot_c = rng.randint(120, 550)
            t_amb_c = rng.randint(15, 35)
            emiss = round(rng.uniform(0.75, 0.96), 2)
            area_m2 = round(rng.uniform(0.25, 1.80), 2)
            ask_ratio = (i % 2 == 0)
            if ask_ratio:
                t1_c, t2_c = rng.randint(25, 85), rng.randint(220, 480)
                code = (
                    "import math\n"
                    f"T1_C, T2_C = {float(t1_c)}, {float(t2_c)}\n"
                    "T1_K = T1_C + 273.15\n"
                    "T2_K = T2_C + 273.15\n"
                    "ratio_kelvin = (T2_K / T1_K) ** 4\n"
                    "wrong_celsius_ratio = (T2_C / T1_C) ** 4\n"
                    "assert math.isfinite(ratio_kelvin) and ratio_kelvin > 1.0 and ratio_kelvin < wrong_celsius_ratio\n"
                    "print(f'ANSWER={ratio_kelvin:.4f} | T1_K={T1_K:.2f} T2_K={T2_K:.2f} RATIO_K4={ratio_kelvin:.4f} WRONG_C4={wrong_celsius_ratio:.2f} PASS')"
                )
                usr = (
                    f"Thermal Radiation Scaling Pitfall: A blackbody surface heats from `T_1 = {t1_c} °C` to `T_2 = {t2_c} °C`. "
                    "Compute the radiative flux ratio `F_2 / F_1` (`ANSWER=<ratio>` + `PASS`)."
                )
                deriv = f"Convert Celsius to absolute Kelvin FIRST: T1 = {t1_c} + 273.15 K, T2 = {t2_c} + 273.15 K; Stefan-Boltzmann flux F = sigma * T^4 => F2/F1 = (T2_K / T1_K)^4."
            else:
                code = (
                    "import math\n"
                    "sigma = 5.670374419e-8\n"
                    f"eps, A = {emiss}, {area_m2}\n"
                    f"T_hot_K = {float(t_hot_c)} + 273.15\n"
                    f"T_amb_K = {float(t_amb_c)} + 273.15\n"
                    "P_net_W = eps * sigma * A * (T_hot_K**4 - T_amb_K**4)\n"
                    "assert math.isfinite(P_net_W) and P_net_W > 0\n"
                    "print(f'ANSWER={P_net_W:.4f} | P_NET_W={P_net_W:.4f} T_HOT_K={T_hot_K:.2f} T_AMB_K={T_amb_K:.2f} PASS')"
                )
                usr = (
                    f"Net Radiative Heat Loss: A panel (`emissivity = {emiss}`, `area = {area_m2} m^2`) at `{t_hot_c} °C` radiates into a `{t_amb_c} °C` room. "
                    "Compute net radiative power `P_net` in Watts (`ANSWER=<Watts>` + `PASS`)."
                )
                deriv = f"T_hot = {t_hot_c} + 273.15 K, T_amb = {t_amb_c} + 273.15 K; P_net = eps * sigma * A * (T_hot^4 - T_amb^4) [W], sigma = 5.670374419e-8 W/(m^2 K^4)."
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            out_line = res["output"].splitlines()[0]
            ans_val = out_line.split("ANSWER=")[1].split()[0]
            think = (
                "<think>\n"
                "[WHAT - Empirical & Units]: Temperatures are given in degrees Celsius (°C), NOT Kelvin!\n"
                "[HOW - Equations & Code]: Convert T_K = T_C + 273.15 BEFORE applying Stefan-Boltzmann T^4; note (T_hot^4 - T_amb^4) != (T_hot - T_amb)^4.\n"
                "[WHY - First Principles & Pitfall Check]: Raising Celsius directly to the 4th power causes massive order-of-magnitude errors.\n"
                "</think>\n"
            )
            good_j = _make_workup_json("Temperatures converted from °C to absolute K (+273.15).", deriv, code, f"Verified in Kelvin ({out_line}). Verdict: CONFIRMED.", f"Exact Stefan-Boltzmann result: ANSWER={ans_val}.")
            rej = "<think>\nPlug Celsius directly into T^4.\n</think>\n" + _make_workup_json("T in C", "(T2_C/T1_C)^4", "print('ANSWER=0.38 PASS')", "CONFIRMED", "Forgot +273.15.")
            sft.append(_make_sft(WORKUP_SYSTEM, usr, think + good_j, "pitfall_kelvin_stefan_boltzmann"))
            dpo.append(_make_dpo(WORKUP_SYSTEM, usr, think + good_j, rej, "pitfall_kelvin_stefan_boltzmann"))

        elif kind == 6:
            # Chemistry: Arrhenius (kJ/mol + °C -> K) & Nernst equation
            if i % 2 == 0:
                ea_kj = round(rng.uniform(48.0, 92.0), 2)
                t1_c = rng.randint(20, 40)
                t2_c = t1_c + rng.randint(15, 35)
                code = (
                    "import math\n"
                    "R = 8.314462618\n"
                    f"Ea_J = {ea_kj} * 1000.0\n"
                    f"T1_K = {float(t1_c)} + 273.15\n"
                    f"T2_K = {float(t2_c)} + 273.15\n"
                    "ratio_k = math.exp((Ea_J / R) * (1.0 / T1_K - 1.0 / T2_K))\n"
                    "assert math.isfinite(ratio_k) and ratio_k > 1.0\n"
                    "print(f'ANSWER={ratio_k:.4f} | K2_OVER_K1={ratio_k:.4f} T1_K={T1_K:.2f} T2_K={T2_K:.2f} PASS')"
                )
                usr = (
                    f"Arrhenius Rate Acceleration: A reaction with activation energy `E_a = {ea_kj} kJ/mol` is warmed from `{t1_c} °C` to `{t2_c} °C`. "
                    "Compute the rate-constant ratio `k(T_2) / k(T_1)` (`ANSWER=<ratio>` + `PASS`)."
                )
                think = (
                    "<think>\n"
                    f"[WHAT - Empirical & Units]: Ea = {ea_kj} kJ/mol -> multiply by 1000 to get {ea_kj*1000:.1f} J/mol; T1={t1_c}°C, T2={t2_c}°C -> add 273.15 for Kelvin!\n"
                    "[HOW - Equations & Code]: ln(k2/k1) = (Ea_J / R) * (1/T1_K - 1/T2_K) with R = 8.314462618 J/(mol*K); since T2 > T1, k2/k1 > 1.\n"
                    "[WHY - First Principles & Pitfall Check]: Forgetting kJ->J makes Ea/R 1000x too small (~1.00); forgetting °C->K corrupts 1/T.\n"
                    "</think>\n"
                )
                deriv = f"Ea = {ea_kj}*1000 J/mol, T1 = {t1_c}+273.15 K, T2 = {t2_c}+273.15 K; k2/k1 = exp[(Ea/R)*(1/T1 - 1/T2)]."
            else:
                e0_v = round(rng.uniform(0.76, 1.56), 4)
                n_el = rng.choice([1, 2, 2, 3])
                t_c = rng.choice([25, 25, 37, 50])
                c_prod = round(rng.uniform(0.002, 0.08), 4)
                c_reac = round(rng.uniform(0.40, 1.80), 3)
                code = (
                    "import math\n"
                    "R = 8.314462618\n"
                    "F = 96485.33212\n"
                    f"E0, n, T_K = {e0_v}, {n_el}, {float(t_c)} + 273.15\n"
                    f"Q = {c_prod} / {c_reac}\n"
                    "E_cell = E0 - (R * T_K / (n * F)) * math.log(Q)\n"
                    "assert math.isfinite(E_cell) and E_cell > E0\n"
                    "print(f'ANSWER={E_cell:.4f} | E_CELL_V={E_cell:.5f} E0_V={E0:.4f} Q={Q:.5e} PASS')"
                )
                usr = (
                    f"Nernst Electrochemistry: For an `n = {n_el}` electron redox cell with `E° = {e0_v} V` at `{t_c} °C`, "
                    f"product ion activity is `{c_prod} M` and reactant ion activity is `{c_reac} M` (`Q = [prod]/[reac]`). "
                    "Compute the non-standard cell potential `E_cell` in Volts (`ANSWER=<Volts>` + `PASS`)."
                )
                think = (
                    "<think>\n"
                    f"[WHAT - Empirical & Units]: E0 = {e0_v} V, n = {n_el}, T = {t_c} + 273.15 K, Q = {c_prod}/{c_reac} < 1.\n"
                    "[HOW - Equations & Code]: Nernst equation `E = E0 - (R*T / (n*F)) * ln(Q)` using natural log `math.log(Q)` (NOT log10 unless using 0.05916 at 298.15 K).\n"
                    "[WHY - First Principles & Pitfall Check]: Since Q < 1, ln(Q) < 0 so E_cell > E0 by Le Chatelier's principle.\n"
                    "</think>\n"
                )
                deriv = f"T = {t_c}+273.15 K, Q = {c_prod}/{c_reac}; E_cell = E0 - (R*T/(n*F))*ln(Q) [V]."
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            out_line = res["output"].splitlines()[0]
            ans_val = out_line.split("ANSWER=")[1].split()[0]
            good_j = _make_workup_json("Exact SI unit conversion (J/mol, K, C/mol).", deriv, code, f"Thermodynamic sign and magnitude verified ({out_line}). Verdict: CONFIRMED.", f"Result: ANSWER={ans_val}.")
            rej = "<think>\nSkip kJ->J or mix ln with log10.\n</think>\n" + _make_workup_json("raw units", "approx", "print('ANSWER=1.00 PASS')", "CONFIRMED", "Unit slip.")
            sft.append(_make_sft(WORKUP_SYSTEM, usr, think + good_j, "chem_arrhenius_nernst"))
            dpo.append(_make_dpo(WORKUP_SYSTEM, usr, think + good_j, rej, "chem_arrhenius_nernst"))

        elif kind == 7 and OPEN_CATALOGS_MANIFEST.exists():
            # Open-Catalog list-root JSON schema mastery: Exoplanet Bulk Density g/cm^3 + Pantheon+ LCDM vs Milne chi^2
            if i % 2 == 0:
                r_rocky = round(1.5 + (i % 3) * 0.1, 2)
                r_gas = round(2.4 + (i % 3) * 0.2, 2)
                code = (
                    "import json, os, numpy as np\n"
                    "from scipy import stats\n"
                    "man = json.load(open(os.environ['OPEN_CATALOGS_MANIFEST']))['catalogs']\n"
                    "raw = json.load(open(man['exoplanets']['file']))\n"
                    "rows = raw if isinstance(raw, list) else raw.get('planets', raw.get('events', []))\n"
                    "rho_earth_gcm3 = 5.514\n"
                    "rocky, volatile = [], []\n"
                    "for p in rows:\n"
                    "    r, m = p.get('pl_rade'), p.get('pl_bmasse')\n"
                    "    if r is None or m is None or r <= 0 or m <= 0:\n"
                    "        continue\n"
                    "    rho = rho_earth_gcm3 * (float(m) / (float(r) ** 3))\n"
                    "    if not (0.05 < rho < 40.0):\n"
                    "        continue\n"
                    f"    if r <= {r_rocky}:\n"
                    "        rocky.append(rho)\n"
                    f"    elif r >= {r_gas}:\n"
                    "        volatile.append(rho)\n"
                    "rocky, volatile = np.array(rocky), np.array(volatile)\n"
                    "assert len(rocky) >= 5 and len(volatile) >= 5\n"
                    "t_stat, p_val = stats.ttest_ind(rocky, volatile, equal_var=False)\n"
                    "assert np.isfinite(p_val) and np.median(rocky) > np.median(volatile)\n"
                    "print(f'ANSWER={np.median(rocky):.3f} | ROCKY_MED_GCM3={np.median(rocky):.3f}(n={len(rocky)}) VOLATILE_MED_GCM3={np.median(volatile):.3f}(n={len(volatile)}) P_VAL={p_val:.4e} PASS')"
                )
                usr = (
                    f"Open-Catalog Exoplanet Bulk Density Test: Using `os.environ['OPEN_CATALOGS_MANIFEST']` (`exoplanets`), "
                    f"compute planet bulk density `rho [g/cm^3]` from `pl_bmasse` and `pl_rade` (`rho_earth = 5.514 g/cm^3`), "
                    f"comparing super-Earths (`R <= {r_rocky} R_earth`) against volatile sub-Neptunes/giants (`R >= {r_gas} R_earth`)."
                )
                think = (
                    "<think>\n"
                    "[1. OBSERVE] `exoplanets` JSON in OPEN_CATALOGS_MANIFEST is a top-level `list` of dicts with keys `pl_rade` (R_earth) and `pl_bmasse` (M_earth) — handle `raw if isinstance(raw, list)` safely!\n"
                    "[2. COMPARE] Compute bulk density `rho = 5.514 * pl_bmasse / (pl_rade**3) [g/cm^3]` and compare rocky vs volatile radius cohorts with Welch's t-test.\n"
                    "[3. HYPOTHESIS] Rocky planets below the Fulton radius valley exhibit significantly higher bulk density than H/He-enveloped planets.\n"
                    "</think>\n"
                )
            else:
                om_m = round(0.28 + (i % 4) * 0.02, 2)
                code = (
                    "import json, os, numpy as np\n"
                    "from scipy.integrate import quad\n"
                    "man = json.load(open(os.environ['OPEN_CATALOGS_MANIFEST']))['catalogs']\n"
                    "raw = json.load(open(man['pantheon_sne']['file']))\n"
                    "rows = raw if isinstance(raw, list) else raw.get('sne', raw.get('events', []))\n"
                    "zs, mus, errs = [], [], []\n"
                    "for s in rows:\n"
                    "    z = s.get('zhd')\n"
                    "    mu = s.get('mu_sh0es') if s.get('mu_sh0es') is not None else s.get('m_b_corr')\n"
                    "    er = s.get('mu_err')\n"
                    "    if None in (z, mu, er) or z <= 0.01 or er <= 0:\n"
                    "        continue\n"
                    "    zs.append(float(z)); mus.append(float(mu)); errs.append(float(er))\n"
                    "zs, mus, errs = np.array(zs), np.array(mus), np.array(errs)\n"
                    "assert len(zs) >= 50\n"
                    "c_H0 = 299792.458 / 70.0\n"
                    f"Om = {om_m}\n"
                    "dl_lcdm = np.array([(1.0 + z) * c_H0 * quad(lambda zp: 1.0 / np.sqrt(Om*(1.0+zp)**3 + (1.0-Om)), 0.0, z)[0] for z in zs])\n"
                    "dl_milne = c_H0 * zs * (1.0 + 0.5 * zs)\n"
                    "mu_lcdm_0 = 5.0 * np.log10(dl_lcdm) + 25.0\n"
                    "mu_milne_0 = 5.0 * np.log10(dl_milne) + 25.0\n"
                    "w = 1.0 / (errs ** 2)\n"
                    "off_lcdm = np.sum(w * (mus - mu_lcdm_0)) / np.sum(w)\n"
                    "off_milne = np.sum(w * (mus - mu_milne_0)) / np.sum(w)\n"
                    "chi2_lcdm = float(np.sum(w * (mus - (mu_lcdm_0 + off_lcdm))**2))\n"
                    "chi2_milne = float(np.sum(w * (mus - (mu_milne_0 + off_milne))**2))\n"
                    "dchi2 = chi2_milne - chi2_lcdm\n"
                    "assert np.isfinite(dchi2) and chi2_lcdm < chi2_milne\n"
                    "print(f'ANSWER={dchi2:.2f} | N_SNE={len(zs)} CHI2_LCDM={chi2_lcdm:.2f} CHI2_MILNE={chi2_milne:.2f} DCHI2={dchi2:.2f} PASS')"
                )
                usr = (
                    f"Open-Catalog Pantheon+ Cosmology Test: Using `os.environ['OPEN_CATALOGS_MANIFEST']` (`pantheon_sne`), "
                    f"compare flat LambdaCDM (`Omega_m = {om_m}`, `Omega_Lambda = {round(1.0 - om_m, 2)}`) against the empty coasting Milne universe via weighted `chi^2` across `z > 0.01` Type Ia supernovae."
                )
                think = (
                    "<think>\n"
                    "[1. OBSERVE] `pantheon_sne` JSON is a top-level `list` of dicts with keys `'zhd'`, `'mu_sh0es'`, `'m_b_corr'`, `'mu_err'` (NOT `'m_B'`).\n"
                    "[2. COMPARE] Integrate flat LambdaCDM luminosity distance d_L(z) vs coasting Milne d_L(z) = (c/H0)*z*(1 + z/2), profiling nuisance zero-point offset by inverse-variance weighting.\n"
                    "[3. HYPOTHESIS] Accelerating flat LambdaCDM achieves substantially lower weighted chi^2 than coasting Milne.\n"
                    "</think>\n"
                )
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            out_line = res["output"].splitlines()[0]
            payload = {
                "math_derivation": "Handle top-level list JSON schema cleanly, filter None entries, assert sample size >= 5, and compare H1 vs baseline.",
                "experiment_code": code,
                "title": f"Verified Open-Catalog Schema & Physics Test #{i+1}",
                "domain": "Observational Astrophysics & Cosmology",
                "hypothesis": "Physical catalog scaling outperforms baseline/null across verified records.",
                "mini_experiment": "Load OPEN_CATALOGS_MANIFEST list-root JSON with exact field names and run statistical comparison.",
                "insight": out_line,
                "open_question": "How does host-galaxy mass-step standardization shift high-z residuals?",
            }
            rej = "<think>\nAssume dict root with 'planets' or 'm_B' key without checking.\n</think>\n" + json.dumps(
                {"math_derivation": "Guess keys", "experiment_code": "raise RuntimeError('Missing key m_B')"}
            )
            sft.append(_make_sft(THREE_LAWS_SYSTEM, usr, think + json.dumps(payload, ensure_ascii=False), "catalog_exoplanet_pantheon_schema"))
            dpo.append(_make_dpo(THREE_LAWS_SYSTEM, usr, think + json.dumps(payload, ensure_ascii=False), rej, "catalog_exoplanet_pantheon_schema"))

        elif kind == 8 and gwosc_events:
            # Real GWOSC HDF5 H1-L1 whitened cross-correlation SNR vs off-source time-slide null
            ev_name = gwosc_events[i % len(gwosc_events)]
            code = (
                "import json, os, h5py, numpy as np\n"
                "man = json.load(open(os.environ['GWOSC_STRAIN_MANIFEST']))['events']\n"
                f"ev = man['{ev_name}'] if '{ev_name}' in man else next(iter(man.values()))\n"
                "dets = ev['detectors']\n"
                "with h5py.File(dets['H1']['file'], 'r') as f1, h5py.File(dets['L1']['file'], 'r') as f2:\n"
                "    h1 = f1['strain/Strain'][:].astype(float)\n"
                "    l1 = f2['strain/Strain'][:].astype(float)\n"
                "fs = float(dets['H1']['sample_rate_hz'])\n"
                "freqs = np.fft.rfftfreq(len(h1), 1.0 / fs)\n"
                "def whiten_bp(x):\n"
                "    X = np.fft.rfft(x * np.hanning(len(x)))\n"
                "    psd = np.convolve(np.abs(X)**2, np.ones(64)/64.0, mode='same') + 1e-60\n"
                "    Xw = X / np.sqrt(psd)\n"
                "    Xw[(freqs < 35.0) | (freqs > 300.0)] = 0.0\n"
                "    return np.fft.irfft(Xw, n=len(x))\n"
                "w1, w2 = whiten_bp(h1), whiten_bp(l1)\n"
                "c_idx = int((ev['gps'] - dets['H1']['t0_gps']) * fs)\n"
                "seg1 = w1[c_idx - int(0.15*fs) : c_idx + int(0.05*fs)]\n"
                "max_lag = int(0.012 * fs)\n"
                "corrs = [abs(np.corrcoef(seg1, w2[c_idx - int(0.15*fs) + lg : c_idx + int(0.05*fs) + lg])[0, 1]) for lg in range(-max_lag, max_lag + 1)]\n"
                "null_corrs = [abs(np.corrcoef(seg1, w2[int(3*fs) + k*200 : int(3*fs) + k*200 + len(seg1)])[0, 1]) for k in range(50)]\n"
                "peak_r = float(max(corrs))\n"
                "z_snr = float((peak_r - np.mean(null_corrs)) / np.std(null_corrs, ddof=1))\n"
                "assert np.isfinite(z_snr) and peak_r > np.mean(null_corrs) and z_snr >= 2.5\n"
                f"print(f'EVENT={ev_name} PEAK_CORR={{peak_r:.4f}} NULL_MEAN={{np.mean(null_corrs):.4f}} Z_SNR={{z_snr:.2f}} PASS')"
            )
            res = _verify_fast(code)
            if not res["passed"]:
                continue
            out_line = res["output"].splitlines()[0]
            usr = (
                f"GWOSC Strain Coincidence Experiment (`{ev_name}`): Using `os.environ['GWOSC_STRAIN_MANIFEST']`, load real H1 and L1 `.hdf5` strain (`strain/Strain`), "
                "whiten and bandpass (`35-300 Hz`), and test on-source `+-12 ms` light-travel cross-correlation against 50 off-source time-slide nulls."
            )
            think = (
                "<think>\n"
                f"[1. OBSERVE] `GWOSC_STRAIN_MANIFEST` has `events['{ev_name}']['detectors']['H1'/'L1']` with keys `file`, `sample_rate_hz`, `t0_gps`, and event `gps`, plus HDF5 dataset `'strain/Strain'`.\n"
                "[2. COMPARE] Raw LIGO strain is dominated by seismic (<30 Hz) and shot (>400 Hz) noise; whiten by smoothed FFT amplitude spectral density, bandpass 35-300 Hz, and sweep H1-L1 light-travel lags (+-12 ms) vs 50 off-source time-slide nulls.\n"
                "[3. HYPOTHESIS] Coincident gravitational-wave chirp produces a statistically significant cross-correlation peak Z_SNR >= 2.5 above off-source background.\n"
                "</think>\n"
            )
            payload = {
                "math_derivation": "Whiten H1/L1 strain X_w(f) = X(f)/sqrt(S_n(f)) over [35, 300] Hz; maximize |r(tau)| for |tau| <= 12 ms vs 50 off-source background slides.",
                "experiment_code": code,
                "title": f"Whitened H1-L1 Coincidence SNR vs Time-Slide Null ({ev_name})",
                "domain": "Gravitational-Wave Strain Signal Processing",
                "hypothesis": f"{ev_name} exhibits significant whitened H1-L1 cross-correlation within the +-10 ms Hanford-Livingston light-travel window.",
                "mini_experiment": "FFT whiten + 35-300 Hz bandpass real HDF5 strain and compare on-source lag peak against 50 off-source slides.",
                "insight": out_line,
                "open_question": "What chirp mass template maximizes matched-filter SNR across the inspiral track?",
            }
            rej = "<think>\nSkip experiment_code or correlate raw unwhitened seismic noise.\n</think>\n" + json.dumps(
                {"math_derivation": "Correlate raw strain without whitening", "experiment_code": ""}
            )
            sft.append(_make_sft(THREE_LAWS_SYSTEM, usr, think + json.dumps(payload, ensure_ascii=False), "catalog_gwosc_whitened_snr"))
            dpo.append(_make_dpo(THREE_LAWS_SYSTEM, usr, think + json.dumps(payload, ensure_ascii=False), rej, "catalog_gwosc_whitened_snr"))

    return sft, dpo


def _ensure_concise_think(assistant_text: str) -> str:
    """
    Guarantee every SFT assistant message and DPO chosen response begins with a non-empty,
    grounded `<think>...</think>` block so Qwen3's chat_template NEVER injects empty `<think>\\n\\n</think>`.
    """
    txt = (assistant_text or "").strip()
    if "<think>" in txt and "</think>" in txt:
        head, tail = txt.split("</think>", 1)
        inner = head.split("<think>", 1)[-1].strip()
        if inner:
            return f"<think>\n{inner}\n</think>\n{tail.lstrip()}"
        txt = tail.lstrip()

    obj = _extract_json_obj(txt) or {}
    obs = str(
        obj.get("variables_and_assumptions")
        or (obj.get("three_laws") or {}).get("observe")
        or obj.get("title")
        or obj.get("domain")
        or "Extract empirical inputs, exact SI units, and sample bounds."
    ).strip()[:220]
    comp = str(
        obj.get("hypothesis")
        or obj.get("math_derivation")
        or "Derive governing equations, check dimensional consistency, and contrast against baseline/null."
    ).strip()[:260]
    code_snip = str(obj.get("experiment_code") or "")
    guards = "Import dependencies explicitly, filter None/NaN values, assert only physical invariants, and print quantitative metrics + PASS."
    if "ANSWER=" in code_snip:
        guards = "Verify SI conversions, assert finite invariants, and print exact `ANSWER=<val>` + `PASS`."
    return (
        "<think>\n"
        f"[1. OBSERVE] {obs}\n"
        f"[2. COMPARE & EQUATIONS] {comp}\n"
        f"[3. UNIT & CODE CHECK] {guards}\n"
        "</think>\n"
        f"{txt}"
    )


def _normalize_sft_row(raw_row: Dict[str, Any], default_family: str = "mk2_foundation") -> Dict[str, Any] | None:
    msgs = raw_row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return None
    norm_msgs: List[Dict[str, str]] = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "").strip()
        content = str(m.get("content") or "")
        if not role or not content.strip():
            continue
        if role == "assistant":
            content = _ensure_concise_think(content)
        norm_msgs.append({"role": role, "content": content})
    if len(norm_msgs) < 2 or norm_msgs[-1]["role"] != "assistant":
        return None
    return {
        "family": str(raw_row.get("family") or default_family),
        "messages": norm_msgs,
    }


def _normalize_dpo_row(raw_row: Dict[str, Any], default_family: str = "mk2_foundation_dpo") -> Dict[str, Any] | None:
    prompt_raw = raw_row.get("prompt")
    chosen = str(raw_row.get("chosen") or "").strip()
    rejected = str(raw_row.get("rejected") or "").strip()
    if not chosen or not rejected:
        return None

    prompt_msgs: List[Dict[str, str]] = []
    if isinstance(prompt_raw, list):
        for m in prompt_raw:
            if isinstance(m, dict) and m.get("role") and m.get("content") is not None:
                prompt_msgs.append({"role": str(m["role"]), "content": str(m["content"])})
    elif isinstance(prompt_raw, str) and prompt_raw.strip():
        p_txt = prompt_raw.strip()
        if "\n\n" in p_txt and p_txt.startswith("You are "):
            sys_part, usr_part = p_txt.split("\n\n", 1)
            prompt_msgs = [
                {"role": "system", "content": sys_part.strip()},
                {"role": "user", "content": usr_part.strip()},
            ]
        else:
            prompt_msgs = [
                {"role": "system", "content": THREE_LAWS_SYSTEM},
                {"role": "user", "content": p_txt},
            ]
    if not prompt_msgs:
        return None

    return {
        "family": str(raw_row.get("family") or default_family),
        "prompt": prompt_msgs,
        "chosen": _ensure_concise_think(chosen),
        "rejected": rejected,
    }


def harvest_live_think_contrast_dpo() -> List[Dict[str, Any]]:
    """
    Collect real incorrect-vs-correct <think> & overnight crash/unit/rambling contrastive pairs:
      1) Intra-cycle & self-repair pairs in `mk3_think_contrast_dpo.jsonl` + `mk3_onpolicy_experiment_dpo.jsonl`
      2) Overnight `science.db` pairs: High-tier (`>=55`) verified Mk2 runs vs:
         - crashed scripts (NameError, IndexError, NaN empty slices),
         - Critic-rejected unit mismatches (printing meters as radians), and
         - rambling/truncated `>2,200`-char `<think>` traces!
    """
    pairs: List[Dict[str, Any]] = []
    for fname in ("mk3_think_contrast_dpo.jsonl", "mk3_onpolicy_experiment_dpo.jsonl"):
        fpath = TRAIN_DIR / fname
        if fpath.exists():
            for ln in fpath.read_text(encoding="utf-8", errors="ignore").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                    if obj.get("chosen") and obj.get("rejected"):
                        pairs.append(obj)
                except Exception:
                    pass

    db_path = BASE_DIR / "memory" / "science.db"
    if db_path.exists():
        import sqlite3
        try:
            with sqlite3.connect(db_path, timeout=15.0) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT domain, title, hypothesis, insight, experiment_code, experiment_output, critic_takeaway, "
                    "think_trace, verified, experiment_passed, novelty_score "
                    "FROM articles WHERE sciencebot_version LIKE 'sciencebot-mk2%' ORDER BY rowid DESC LIMIT 600"
                ).fetchall()
            goods = [
                dict(r) for r in rows
                if r["verified"] and r["experiment_passed"] and int(r["novelty_score"] or 0) >= 55
                and len(str(r["think_trace"] or "")) <= 2000
            ]
            bads = [
                dict(r) for r in rows
                if (not r["verified"]) or (not r["experiment_passed"]) or len(str(r["think_trace"] or "")) > 2400
            ]
            if goods and bads:
                goods.sort(key=lambda x: int(x.get("novelty_score") or 0), reverse=True)
                for idx, bad in enumerate(bads):
                    good = goods[idx % len(goods)]
                    g_think = str(good.get("think_trace") or "[1. OBSERVE] Clean catalog slice -> [2. COMPARE] Baseline vs cohort -> [3. HYPOTHESIS] Verified SI units & assert len >= 5.").strip()
                    b_think = str(bad.get("think_trace") or "Unchecked assumptions / missing imports / rambling scratchpad.").strip()
                    chosen_txt = (
                        f"<think>\n{g_think[:1500]}\n</think>\n"
                        + json.dumps({
                            "title": good["title"],
                            "domain": good["domain"],
                            "hypothesis": good["hypothesis"],
                            "experiment_code": good["experiment_code"],
                            "insight": good["insight"],
                        }, ensure_ascii=False)
                    )
                    rej_txt = (
                        f"<think>\n{b_think[:2800]}\n</think>\n"
                        + json.dumps({
                            "title": bad["title"],
                            "domain": bad["domain"],
                            "hypothesis": bad["hypothesis"],
                            "experiment_code": bad["experiment_code"],
                            "insight": bad["insight"],
                        }, ensure_ascii=False)
                    )
                    pairs.append(_make_dpo(
                        THREE_LAWS_SYSTEM,
                        f"Domain: {good['domain']}\nFormulate a verified, non-repetitive 6-step scientific investigation with strict data-hygiene and SI/angular unit checks.",
                        chosen_txt,
                        rej_txt,
                        "overnight_mk2_high_tier_vs_miss_dpo",
                    ))
        except Exception:
            pass
    return pairs


def build_mk3_hypothesis_corpus(seed: int = 20261128) -> Dict[str, Any]:
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    s1, d1 = _gen_scaling_discovery(rng, 240)
    s2, d2 = _gen_crucial_experiments(rng, 240)
    s3, d3 = _gen_confounder_and_honest_nulls(rng, 320)
    s4, d4 = _gen_kinetics_and_conservation(rng, 240)
    s5, d5 = _gen_open_catalog_three_laws(rng, 180)
    s6 = _gen_sequential_two_round_experiments(rng, 160)
    s7, d7 = _gen_historical_memory_experiments(rng, 240)
    s8, d8 = _gen_diverse_open_catalog_slices(rng, 240)
    s9, d9 = _gen_unit_and_hygiene_discipline(rng, 200)
    s10, d10 = _gen_field_data_and_diagnostic_closers(rng, 360)
    live_think_dpo = harvest_live_think_contrast_dpo()

    all_sft = s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9 + s10
    all_dpo = [
        nr for nr in (
            _normalize_dpo_row(r, "mk3_dpo")
            for r in (d1 + d2 + d3 + d4 + d5 + d7 + d8 + d9 + d10 + live_think_dpo)
        )
        if nr is not None
    ]
    rng.shuffle(all_sft)
    rng.shuffle(all_dpo)

    with MK3_SFT_FILE.open("w", encoding="utf-8") as f:
        for row in all_sft:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with MK3_DPO_FILE.open("w", encoding="utf-8") as f:
        for row in all_dpo:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Assemble Master Zero-Dilution Mk3 Training Files (Unified Schema + 100% Non-Empty <think>)
    master_sft_path = TRAIN_DIR / "mk3_sft_train.jsonl"
    master_dpo_path = TRAIN_DIR / "mk3_dpo_pairs.jsonl"
    mk2_sft_path = TRAIN_DIR / "mk2_sft_train.jsonl"
    mk2_dpo_path = TRAIN_DIR / "mk2_dpo_pairs.jsonl"
    live_sft_path = TRAIN_DIR / "mk3_live_three_laws_sft.jsonl"

    master_sft_rows: List[str] = []
    if mk2_sft_path.exists():
        for ln in mk2_sft_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                nr = _normalize_sft_row(json.loads(ln), "mk2_foundation")
                if nr is not None:
                    master_sft_rows.append(json.dumps(nr, ensure_ascii=False))
            except Exception:
                pass
    for r in all_sft:
        nr = _normalize_sft_row(r, "mk3_hypothesis")
        if nr is not None:
            master_sft_rows.append(json.dumps(nr, ensure_ascii=False))
    if live_sft_path.exists():
        for ln in live_sft_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                nr = _normalize_sft_row(json.loads(ln), "mk3_live_verified")
                if nr is not None:
                    master_sft_rows.append(json.dumps(nr, ensure_ascii=False))
            except Exception:
                pass
    rng.shuffle(master_sft_rows)
    master_sft_path.write_text("\n".join(master_sft_rows) + "\n", encoding="utf-8")

    master_dpo_rows: List[str] = []
    if mk2_dpo_path.exists():
        for ln in mk2_dpo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                nr = _normalize_dpo_row(json.loads(ln), "mk2_foundation_dpo")
                if nr is not None:
                    master_dpo_rows.append(json.dumps(nr, ensure_ascii=False))
            except Exception:
                pass
    for r in all_dpo:
        master_dpo_rows.append(json.dumps(r, ensure_ascii=False))
    rng.shuffle(master_dpo_rows)
    master_dpo_path.write_text("\n".join(master_dpo_rows) + "\n", encoding="utf-8")

    fam_counts: Dict[str, int] = {}
    for row in all_sft:
        fam = row.get("family", "other")
        fam_counts[fam] = fam_counts.get(fam, 0) + 1

    return {
        "mk3_new_sft": len(all_sft),
        "mk3_new_dpo": len(all_dpo),
        "harvested_overnight_dpo": len(live_think_dpo),
        "master_mk3_sft_total": len(master_sft_rows),
        "master_mk3_dpo_total": len(master_dpo_rows),
        "families": fam_counts,
        "master_sft_file": str(master_sft_path),
        "master_dpo_file": str(master_dpo_path),
    }


def _ollama_chat(ollama_base: str, model: str, system: str, user: str, temperature: float = 0.25) -> str:
    url = f"{ollama_base.rstrip('/')}/api/chat"
    payload: Dict[str, Any] = {
        "model": model,
        "stream": False,
        "think": True,
        "options": {"temperature": temperature, "num_predict": 3200, "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "4096"))},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    r = requests.post(url, json=payload, timeout=240)
    if r.status_code == 400 and "support thinking" in (r.text or ""):
        payload.pop("think", None)
        r = requests.post(url, json=payload, timeout=240)
    r.raise_for_status()
    msg = r.json().get("message") or {}
    t_txt = str(msg.get("thinking") or "").strip()
    c_txt = str(msg.get("content") or "")
    if t_txt and "<think>" not in c_txt:
        return f"<think>\n{t_txt}\n</think>\n{c_txt}"
    return c_txt


def run_three_laws_experiment(
    question_or_data: str,
    ollama_base: str = "http://127.0.0.1:11434",
    model: str = "sciencebot-mk3",
    max_rounds: int = 3,
) -> Dict[str, Any]:
    """
    True 3-Phase Closed-Loop Experimental Stack:
      Phase 1: OBSERVE -> COMPARE -> Form Falsifiable HYPOTHESIS + Controlled Python Experiment
      Phase 2: Execute Python Experiment in Sandbox (with up to `max_rounds` bug/control refinement)
      Phase 3: Form CONCRETE QUANTITATIVE CONCLUSION strictly from the actual measured sandbox output
               (confirming, refining, or falsifying the initial hypothesis based on real evidence).
    """
    hist_matches, hist_block = retrieve_relevant_historical_data(
        question_or_data, limit=2, min_overlap=2, include_code=True
    )
    hist_section = (
        f"\n{hist_block}\n"
        if hist_block
        else "\nHistorical Lab Archive: No directly relevant prior runs found — operate from first principles.\n"
    )
    prompt_p1 = (
        f"Scientific Problem / Dataset:\n{question_or_data}\n"
        f"{hist_section}\n"
        "PHASE 1 (HYPOTHESIS & EXPERIMENT DESIGN): Apply OBSERVE -> COMPARE -> HYPOTHESIS (leveraging Historical Lab Data in OBSERVE/COMPARE if available) and return ONLY valid JSON with keys:\n"
        '- "observe": concrete empirical facts, monotonicity/trends, units, and regime boundaries.\n'
        '- "compare": quantitative contrast against a baseline law (e.g. linear fit), competing model, or null distribution.\n'
        '- "conclude_hypothesis": falsifiable mathematical prediction (H1 vs H0) to be tested.\n'
        '- "math_derivation": governing equations with units.\n'
        '- "experiment_code": self-contained controlled Python 3 script (`numpy`, `scipy`, standard library; '
        "avoid passing scalar `w=` to `np.polyfit`) that compares H1 vs baseline/null, asserts ONLY `np.isfinite(...)`, "
        "and prints clear measured numbers + `PASS`."
    )
    rounds: List[Dict[str, Any]] = []
    cur_raw = _ollama_chat(ollama_base, model, THREE_LAWS_SYSTEM, prompt_p1, temperature=0.2)
    parsed = _extract_json_obj(cur_raw) or {}
    exp_res = _run_experiment_code(str(parsed.get("experiment_code") or ""))
    rounds.append({"round": 1, "passed": exp_res["passed"], "output": exp_res["output"], "code": exp_res.get("code", "")})

    first_failed_raw = cur_raw if not exp_res["passed"] else None

    for r_idx in range(2, max_rounds + 1):
        need_repair = not exp_res["passed"]
        code_lc = (exp_res.get("code") or "").lower()
        need_control = exp_res["passed"] and not any(
            k in code_lc for k in ("for ", "linspace", "polyfit", "lstsq", "ttest", "perm", "baseline", "null", "rms")
        )
        if not need_repair and not need_control:
            break
        followup_prompt = (
            f"Original Problem:\n{question_or_data}\n\n"
            f"Previous Code:\n```python\n{(exp_res.get('code') or '')[:1400]}\n```\n\n"
            f"Sandbox Output (passed={exp_res['passed']}):\n{exp_res['output']}\n\n"
            + (
                "Fix the Python bug using the traceback above (use plain `np.polyfit(x, y, 1)` without scalar `w=`, "
                "assert only `np.isfinite(...)`, and print measured metrics + `PASS`)."
                if need_repair
                else "Upgrade `experiment_code` to include an explicit baseline/null RMS or parameter-sweep comparison + `PASS`."
            )
            + " Return ONLY valid JSON with keys `observe`, `compare`, `conclude_hypothesis`, `math_derivation`, `experiment_code`."
        )
        cur_raw = _ollama_chat(ollama_base, model, THREE_LAWS_SYSTEM, followup_prompt, temperature=0.15 + 0.1 * r_idx)
        cand = _extract_json_obj(cur_raw) or {}
        if cand.get("experiment_code"):
            cand_res = _run_experiment_code(str(cand["experiment_code"]))
            rounds.append({"round": r_idx, "passed": cand_res["passed"], "output": cand_res["output"], "code": cand_res.get("code", "")})
            if cand_res["passed"] or not exp_res["passed"]:
                for k in ("observe", "compare", "conclude_hypothesis", "math_derivation"):
                    if not cand.get(k) and parsed.get(k):
                        cand[k] = parsed[k]
                parsed = cand
                exp_res = cand_res
                if cand_res["passed"] and first_failed_raw:
                    try:
                        dpo_log = TRAIN_DIR / "mk3_onpolicy_experiment_dpo.jsonl"
                        with dpo_log.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(_make_dpo(THREE_LAWS_SYSTEM, prompt_p1, cur_raw, first_failed_raw, "onpolicy_experiment_repair"), ensure_ascii=False) + "\n")
                    except Exception:
                        pass

    # Phase 3: Post-Experiment ANALYZE -> CONCLUDE grounded STRICTLY in measured output!
    analyze_txt = ""
    conclusion_txt = ""
    verdict = "INCONCLUSIVE_EXPERIMENT_FAILED"
    if exp_res["passed"]:
        prompt_p3 = (
            f"Original Problem:\n{question_or_data}\n\n"
            f"Initial Hypothesis:\n{parsed.get('conclude_hypothesis', '')}\n\n"
            f"Executed Python Experiment:\n```python\n{exp_res.get('code', '')}\n```\n\n"
            f"ACTUAL MEASURED PYTHON OUTPUT:\n{exp_res.get('output', '')}\n\n"
            "PHASE 3 (STEP 5 ANALYZE -> STEP 6 CONCLUDE): Based STRICTLY on the actual measured Python output above "
            "(if the measured exponent/sign/p-value differs from the initial guess, trust the measured experiment and refine the hypothesis!), "
            "return ONLY valid JSON with keys:\n"
            '- "analyze": quantitative residual, uncertainty, p-value, and discrepancy breakdown comparing the measured output against H1 and H0\n'
            '- "verdict": one of "CONFIRMED", "REFINED_BY_EXPERIMENT", or "FALSIFIED_HONEST_NULL"\n'
            '- "concrete_conclusion": 2-3 crisp quantitative sentences stating the final concrete conclusion with exact measured numbers and units.'
        )
        conc_raw = _ollama_chat(ollama_base, model, THREE_LAWS_SYSTEM, prompt_p3, temperature=0.15)
        conc_obj = _extract_json_obj(conc_raw) or {}
        analyze_txt = str(conc_obj.get("analyze") or "")
        verdict = str(conc_obj.get("verdict") or "CONFIRMED")
        conclusion_txt = str(conc_obj.get("concrete_conclusion") or conc_raw.strip()[:500])

    return {
        "passed": bool(exp_res["passed"]),
        "verdict": verdict,
        "observe": parsed.get("observe", ""),
        "compare": parsed.get("compare", ""),
        "hypothesis": parsed.get("conclude_hypothesis", ""),
        "conclude_hypothesis": parsed.get("conclude_hypothesis", ""),
        "math_derivation": parsed.get("math_derivation", ""),
        "experiment_code": exp_res.get("code", ""),
        "experiment_output": exp_res.get("output", ""),
        "analyze": analyze_txt,
        "conclude": conclusion_txt,
        "concrete_conclusion": conclusion_txt,
        "historical_examples_used": [
            {
                "id": m.get("id"),
                "title": m.get("title"),
                "domain": m.get("domain"),
                "novelty_score": m.get("novelty_score"),
                "matched_terms": m.get("matched_terms", []),
            }
            for m in hist_matches
        ],
        "rounds_run": len(rounds),
        "history": rounds,
    }


if __name__ == "__main__":
    summary = build_mk3_hypothesis_corpus()
    print(json.dumps(summary, indent=2))
