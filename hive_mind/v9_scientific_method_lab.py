"""v9 Ordered Scientific Method Workup Lab & Retry Benchmark.

Generates:
  1. v9_lab_sft.jsonl: Python-verified 5-Step Ordered Scientific Method Workups
     (variables_and_assumptions -> math_derivation -> experiment_code ->
      error_and_verdict -> workup_and_next_step) from mixed-unit scenarios.
  2. v9_lab_dpo.jsonl: Out-of-order / skipped-units / no-control DPO pairs.
  3. v9_repair_sft.jsonl: Multi-turn self-correction trajectories (Attempt 1 error -> fix).
  4. run_v9_workup_benchmark(): Held-out scenario benchmark with max_retries=3.
"""
from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

OUT_DIR = BASE_DIR / "memory" / "training"
OUT_SFT = OUT_DIR / "v9_lab_sft.jsonl"
OUT_DPO = OUT_DIR / "v9_lab_dpo.jsonl"
OUT_REPAIR = OUT_DIR / "v9_repair_sft.jsonl"
OUT_MK2_THINK = OUT_DIR / "mk2_think_sft.jsonl"
OUT_MK2_THINK_DPO = OUT_DIR / "mk2_think_dpo.jsonl"
OUT_MK2_FAIL_LOG = OUT_DIR / "mk2_failure_log.jsonl"
OUT_MK2_ONPOLICY_DPO = OUT_DIR / "mk2_onpolicy_dpo.jsonl"
OUT_MK2_ONPOLICY_SFT = OUT_DIR / "mk2_onpolicy_repair_sft.jsonl"
BENCH_FILE = OUT_DIR / "v9_workup_benchmark.json"

WORKUP_SYSTEM = (
    "You are ScienceBot, an Ordered Scientific Method Workup agent. "
    "Inside <think>, ALWAYS run the 3-perspective WHAT <-> HOW <-> WHY debate before emitting JSON:\n"
    "- [WHAT - Empirical & Units]: exact knowns, SI conversions, unknowns, and regime.\n"
    "- [HOW - Equations & Code]: governing equations, dimensions (LHS == RHS), and limiting bounds.\n"
    "- [WHY - First Principles & Pitfall Check]: why this law applies, what pitfalls/confounders could break it, and bidirectional consistency (WHY->HOW->WHAT and WHAT->HOW->WHY).\n"
    "Then output ONLY a valid JSON object with keys in this EXACT order:\n"
    '1. "variables_and_assumptions": extract all knowns, convert mixed units to SI, list unknowns, and state regime/assumptions.\n'
    '2. "math_derivation": state the falsifiable hypothesis, derive governing equations from first principles, check dimensions (LHS == RHS), and state an analytical/limiting bound.\n'
    '3. "experiment_code": self-contained Python 3 (`math`, `numpy`, `scipy`) implementing the equations, asserting ONLY `np.isfinite(...)` and physical sign/conservation invariants (NEVER assert a mental-arithmetic guessed number like `abs(val - 10.9) < 0.1`—let Python compute the exact value!), and printing `ANSWER=<val>` plus `PASS`.\n'
    '4. "error_and_verdict": propagate uncertainty/sensitivity, state verdict (`CONFIRMED`, `FALSIFIED`, or `INCONCLUSIVE`), and note breakdown limits.\n'
    '5. "workup_and_next_step": final quantitative answer with SI units, physical interpretation, and sharpest next frontier question.'
)


def _verify_batch_python(codes: List[str], chunk_size: int = 250) -> List[bool]:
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
        "        txt = buf.getvalue().upper()\n"
        "        ok = ('PASS' in txt) and ('ANSWER=' in txt)\n"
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


def _make_workup_json(
    vars_assump: str,
    math_deriv: str,
    code: str,
    err_verdict: str,
    next_step: str,
) -> str:
    return json.dumps({
        "variables_and_assumptions": vars_assump,
        "math_derivation": math_deriv,
        "experiment_code": code,
        "error_and_verdict": err_verdict,
        "workup_and_next_step": next_step,
    })


def _generate_scenarios(per_family: int = 150) -> List[Dict[str, str]]:
    rng = random.Random(90210)
    items: List[Dict[str, str]] = []

    # 1. Kinematics & Braking Energy Dissipation
    for i in range(per_family):
        mass_kg = rng.randint(800, 2400)
        v_kmh = rng.randint(50, 140)
        dist_m = rng.randint(25, 90)
        v_ms = v_kmh / 3.6
        a_req = (v_ms ** 2) / (2.0 * dist_m)
        f_req = mass_kg * a_req
        q_kj = 0.5 * mass_kg * (v_ms ** 2) / 1000.0
        prompt = (
            f"A {mass_kg} kg vehicle traveling at {v_kmh} km/h brakes uniformly to a full stop over {dist_m} m "
            "on a flat dry road. Give a complete scientific workup for the required braking force (N) and thermal energy dissipated (kJ)."
        )
        code = (
            f"import numpy as np\n"
            f"m = {float(mass_kg)}\n"
            f"v0 = {v_kmh} / 3.6\n"
            f"d = {float(dist_m)}\n"
            f"a = (v0 ** 2) / (2.0 * d)\n"
            f"F = m * a\n"
            f"E_kJ = 0.5 * m * (v0 ** 2) / 1000.0\n"
            f"W_kJ = (F * d) / 1000.0\n"
            f"assert np.isfinite(F) and F > 0 and abs(W_kJ - E_kJ) < 1e-6\n"
            f"# Limiting control: doubling d halves F\n"
            f"F_ctrl = m * ((v0 ** 2) / (2.0 * (2.0 * d)))\n"
            f"assert abs(F_ctrl - 0.5 * F) < 1e-6\n"
            f"print(f'ANSWER={{F:.2f}} F_N={{F:.2f}} E_kJ={{E_kJ:.2f}} a={{a:.3f}}')\n"
            f"print('PASS')"
        )
        items.append({
            "family": "kinematics_braking",
            "prompt": prompt,
            "code": code,
            "good_json": _make_workup_json(
                f"Knowns: m={mass_kg} kg, v0={v_kmh} km/h = {v_ms:.3f} m/s, vf=0, d={dist_m} m. Unknowns: F_brake [N], E_heat [kJ]. Regime: constant deceleration, flat road, negligible air drag.",
                "Hypothesis: Work-energy theorem requires F*d = 0.5*m*v0^2, so F = m*v0^2/(2*d) [kg*m/s^2 = N]. Limiting control: doubling d must halve F.",
                code,
                f"Assuming +/-2% speed uncertainty gives +/-4% uncertainty on F (~+/-{0.04*f_req:.0f} N). Verdict: CONFIRMED (work-energy identity W = delta_K holds). Breaks down if tires lock or aerodynamic drag dominates at high speed.",
                f"Required braking force is {f_req:.2f} N and {q_kj:.2f} kJ is dissipated as heat. Next question: does mu_s*m*g exceed {f_req:.1f} N on wet asphalt?",
            ),
            "bad_json": _make_workup_json(
                "m and v0 are given.",
                "F = m * v0 / d.",
                f"print('ANSWER={mass_kg * v_kmh / dist_m:.2f}')\nprint('PASS')",
                "CONFIRMED.",
                "The car stops.",
            ),
            "broken_code": f"v0 = {v_kmh}  # Bug: forgot km/h -> m/s conversion\nF = {mass_kg} * (v0**2) / (2 * {dist_m})\nassert F < 50000\nprint(f'ANSWER={{F:.2f}}')\nprint('PASS')",
            "broken_err": "AssertionError: braking force implausibly high due to un-converted km/h!",
        })

    # 2. Orbital Altitude Mechanics
    for i in range(per_family):
        alt_km = rng.randint(250, 36000)
        r_e = 6371.0e3
        mu_e = 3.986004418e14
        r_m = r_e + alt_km * 1000.0
        v_orb = math.sqrt(mu_e / r_m)
        t_min = (2.0 * math.pi * math.sqrt((r_m ** 3) / mu_e)) / 60.0
        prompt = (
            f"A spacecraft is placed in a circular Earth orbit at {alt_km} km altitude (R_earth = 6371 km). "
            "Provide a full scientific workup for its orbital speed (m/s) and orbital period (minutes)."
        )
        code = (
            f"import numpy as np\n"
            f"G, M_e, R_e = 6.67430e-11, 5.97219e24, 6371.0e3\n"
            f"h = {alt_km} * 1000.0\n"
            f"r = R_e + h\n"
            f"v = np.sqrt(G * M_e / r)\n"
            f"T_min = (2.0 * np.pi * r / v) / 60.0\n"
            f"v_esc = np.sqrt(2.0) * v\n"
            f"assert np.isfinite(v) and 1000.0 < v < 11200.0 and v_esc > v\n"
            f"print(f'ANSWER={{v:.2f}} v_ms={{v:.2f}} T_min={{T_min:.2f}}')\n"
            f"print('PASS')"
        )
        items.append({
            "family": "orbital_altitude",
            "prompt": prompt,
            "code": code,
            "good_json": _make_workup_json(
                f"Knowns: h={alt_km} km = {alt_km*1000} m, R_e=6.371e6 m, r=R_e+h={r_m:.3e} m, G*M_e=3.986e14 m^3/s^2. Unknowns: v [m/s], T [min]. Regime: two-body circular Newtonian orbit.",
                "Hypothesis: Centripetal balance m*v^2/r = G*M_e*m/r^2 => v = sqrt(G*M_e/r) [m/s] and T = 2*pi*r/v [s]. Control: v_esc = sqrt(2)*v > v.",
                code,
                f"J2 oblateness and drag perturb LEO by <0.5%. Verdict: CONFIRMED (v={v_orb:.1f} m/s < escape). Breaks down for eccentric or multi-body orbits.",
                f"Orbital speed is {v_orb:.2f} m/s with period {t_min:.2f} min. Next question: what delta-v is needed for a Hohmann transfer to {alt_km + 500} km?",
            ),
            "bad_json": _make_workup_json(
                "Altitude is given in km.",
                "v = sqrt(G*M/h).",
                f"print('ANSWER={alt_km}')\nprint('PASS')",
                "CONFIRMED.",
                "It orbits Earth.",
            ),
            "broken_code": f"G, M_e = 6.67430e-11, 5.97219e24\nr = {alt_km} * 1000.0  # Bug: forgot R_earth!\nv = (G * M_e / r) ** 0.5\nassert v < 11200.0\nprint(f'ANSWER={{v:.2f}}')\nprint('PASS')",
            "broken_err": "AssertionError: v exceeds Earth escape velocity because R_earth was omitted!",
        })

    # 3. Thermodynamics Calorimetry & 2nd Law Entropy Check
    for i in range(per_family):
        m_cu_g = rng.randint(150, 600)
        t_cu_c = rng.randint(120, 320)
        m_w_g = rng.randint(250, 800)
        t_w_c = rng.randint(15, 28)
        c_cu, c_w = 385.0, 4184.0
        m1, m2 = m_cu_g / 1000.0, m_w_g / 1000.0
        t1_k, t2_k = t_cu_c + 273.15, t_w_c + 273.15
        t_eq_k = (m1 * c_cu * t1_k + m2 * c_w * t2_k) / (m1 * c_cu + m2 * c_w)
        t_eq_c = t_eq_k - 273.15
        prompt = (
            f"A {m_cu_g} g copper block (c=385 J/kg/K) at {t_cu_c} C is dropped into {m_w_g} g of water "
            f"(c=4184 J/kg/K) at {t_w_c} C inside an insulated calorimeter. Give a full scientific workup for equilibrium temperature (C) and total entropy change (J/K)."
        )
        code = (
            f"import numpy as np\n"
            f"m1, c1, T1 = {m_cu_g}/1000.0, 385.0, {t_cu_c} + 273.15\n"
            f"m2, c2, T2 = {m_w_g}/1000.0, 4184.0, {t_w_c} + 273.15\n"
            f"T_eq = (m1*c1*T1 + m2*c2*T2) / (m1*c1 + m2*c2)\n"
            f"dS = m1*c1*np.log(T_eq/T1) + m2*c2*np.log(T_eq/T2)\n"
            f"assert T2 < T_eq < T1 and dS > 0.0 and np.isfinite(dS)\n"
            f"T_eq_C = T_eq - 273.15\n"
            f"print(f'ANSWER={{T_eq_C:.2f}} T_eq_C={{T_eq_C:.2f}} dS_JK={{dS:.3f}}')\n"
            f"print('PASS')"
        )
        items.append({
            "family": "thermo_calorimetry",
            "prompt": prompt,
            "code": code,
            "good_json": _make_workup_json(
                f"Knowns: m_Cu={m1:.3f} kg, T1={t1_k:.2f} K, m_w={m2:.3f} kg, T2={t2_k:.2f} K. Unknowns: T_eq [C], dS_tot [J/K]. Regime: adiabatic constant-c mixing, no phase change.",
                "Hypothesis: First Law m1*c1*(T_eq-T1) + m2*c2*(T_eq-T2) = 0 => T_eq weighted mean; Second Law requires dS_tot = m1*c1*ln(T_eq/T1) + m2*c2*ln(T_eq/T2) > 0.",
                code,
                "Assumes zero heat leak and T_eq < 100 C (no boiling). Verdict: CONFIRMED (T2 < T_eq < T1 and dS > 0).",
                f"Equilibrium temperature is {t_eq_c:.2f} C with net entropy gain. Next question: what calorimeter heat capacity C_cal shifts T_eq by >0.5 C?",
            ),
            "bad_json": _make_workup_json(
                "Copper and water temperatures are given.",
                "T_eq = (T1 + T2)/2.",
                f"print('ANSWER={(t_cu_c + t_w_c)/2:.2f}')\nprint('PASS')",
                "CONFIRMED.",
                "They reach equilibrium.",
            ),
            "broken_code": f"import numpy as np\nT1, T2 = {t_cu_c}, {t_w_c}  # Bug: Celsius in log(T_eq/T1)!\nT_eq = ({m1}*385*T1 + {m2}*4184*T2)/({m1}*385 + {m2}*4184)\ndS = {m1}*385*np.log(T_eq/T1) + {m2}*4184*np.log(T_eq/T2)\nassert T_eq > 273\nprint(f'ANSWER={{T_eq:.2f}}')\nprint('PASS')",
            "broken_err": "AssertionError: forgot Celsius-to-Kelvin (+273.15) conversion!",
        })

    # 4. Fluids Torricelli Efflux
    for i in range(per_family):
        h_m = round(rng.uniform(1.5, 8.0), 2)
        d_cm = round(rng.uniform(1.2, 5.0), 2)
        g = 9.80665
        v_eff = math.sqrt(2.0 * g * h_m)
        area = math.pi * ((d_cm / 100.0) / 2.0) ** 2
        q_ls = v_eff * area * 1000.0
        prompt = (
            f"Water drains from a wide open tank of depth {h_m} m through a circular hole of diameter {d_cm} cm at the bottom. "
            "Give a complete scientific workup for efflux speed (m/s) and volumetric flow rate (L/s)."
        )
        code = (
            f"import numpy as np\n"
            f"g, h, d = 9.80665, {h_m}, {d_cm} / 100.0\n"
            f"v = np.sqrt(2.0 * g * h)\n"
            f"A = np.pi * (d / 2.0) ** 2\n"
            f"Q_Ls = v * A * 1000.0\n"
            f"assert np.isfinite(v) and v > 0 and Q_Ls > 0\n"
            f"print(f'ANSWER={{Q_Ls:.4f}} v_ms={{v:.3f}} Q_Ls={{Q_Ls:.4f}}')\n"
            f"print('PASS')"
        )
        items.append({
            "family": "fluids_torricelli",
            "prompt": prompt,
            "code": code,
            "good_json": _make_workup_json(
                f"Knowns: h={h_m} m, d={d_cm} cm = {d_cm/100:.4f} m, g=9.80665 m/s^2. Unknowns: v [m/s], Q [L/s]. Regime: inviscid incompressible steady Bernoulli flow, A_tank >> A_hole.",
                "Hypothesis: Bernoulli gives P_atm + rho*g*h = P_atm + 0.5*rho*v^2 => v = sqrt(2*g*h) [m/s], Q = v*pi*(d/2)^2 [m^3/s -> *1000 L/s].",
                code,
                f"Vena contracta (C_d ~ 0.62) reduces real Q by ~38%. Verdict: CONFIRMED (ideal Torricelli bound Q={q_ls:.4f} L/s).",
                f"Ideal efflux speed is {v_eff:.3f} m/s and flow rate is {q_ls:.4f} L/s. Next question: how long until tank level drops by 50%?",
            ),
            "bad_json": _make_workup_json(
                "h and d given.",
                "v = g*h.",
                f"print('ANSWER={g*h_m:.2f}')\nprint('PASS')",
                "CONFIRMED.",
                "Water drains out.",
            ),
            "broken_code": f"import numpy as np\nd = {d_cm}  # Bug: forgot cm -> m\nQ_Ls = np.sqrt(2*9.80665*{h_m}) * np.pi*(d/2)**2 * 1000\nassert Q_Ls < 100.0\nprint(f'ANSWER={{Q_Ls:.4f}}')\nprint('PASS')",
            "broken_err": "AssertionError: Q_Ls huge because diameter was left in cm instead of m!",
        })

    # 5. RC Circuit Discharge & Energy
    for i in range(per_family):
        r_kohm = round(rng.uniform(1.0, 47.0), 1)
        c_uf = round(rng.uniform(10.0, 470.0), 1)
        v0 = round(rng.uniform(5.0, 24.0), 1)
        tau = (r_kohm * 1e3) * (c_uf * 1e-6)
        t10 = -tau * math.log(0.1)
        prompt = (
            f"A {c_uf} uF capacitor charged to {v0} V discharges through a {r_kohm} kOhm resistor. "
            "Give a full scientific workup for the time constant tau (s) and time to decay to 10% of initial voltage (s)."
        )
        code = (
            f"import numpy as np\n"
            f"R, C, V0 = {r_kohm} * 1e3, {c_uf} * 1e-6, {v0}\n"
            f"tau = R * C\n"
            f"t10 = -tau * np.log(0.1)\n"
            f"E_mJ = 0.5 * C * (V0 ** 2) * 1000.0\n"
            f"assert np.isfinite(t10) and t10 > tau > 0 and abs(V0*np.exp(-t10/tau) - 0.1*V0) < 1e-9\n"
            f"print(f'ANSWER={{t10:.4f}} tau_s={{tau:.4f}} t10_s={{t10:.4f}} E_mJ={{E_mJ:.3f}}')\n"
            f"print('PASS')"
        )
        items.append({
            "family": "circuits_rc_decay",
            "prompt": prompt,
            "code": code,
            "good_json": _make_workup_json(
                f"Knowns: R={r_kohm} kOhm = {r_kohm*1e3:.0f} Ohm, C={c_uf} uF = {c_uf*1e-6:.2e} F, V0={v0} V. Unknowns: tau [s], t_10% [s]. Regime: ideal linear lumped RC circuit.",
                "Hypothesis: KVL gives R*C*dV/dt + V = 0 => V(t) = V0*exp(-t/tau) with tau=R*C [Ohm*F = s], so t_10% = -tau*ln(0.1) = tau*ln(10).",
                code,
                "Component tolerances (+/-5% R, +/-10% C) give +/-11% uncertainty on tau. Verdict: CONFIRMED (V(t10) = 0.1*V0 exact).",
                f"Time constant tau={tau:.4f} s and 10% decay time is {t10:.4f} s. Next question: what peak current flows at t=0?",
            ),
            "bad_json": _make_workup_json(
                "R and C given.",
                "tau = R/C.",
                "print('ANSWER=1.0')\nprint('PASS')",
                "CONFIRMED.",
                "Capacitor discharges.",
            ),
            "broken_code": f"import numpy as np\ntau = {r_kohm} * {c_uf}  # Bug: forgot kOhm and uF scaling\nassert tau < 100.0\nprint(f'ANSWER={{tau:.4f}}')\nprint('PASS')",
            "broken_err": "AssertionError: tau unscaled because kOhm and uF were not converted to Ohm and F!",
        })

    # 6. Acoustic Doppler Shift
    for i in range(per_family):
        f0 = rng.randint(400, 1800)
        v_s = round(rng.uniform(15.0, 55.0), 1)
        c_snd = 343.0
        f_app = f0 * (c_snd / (c_snd - v_s))
        prompt = (
            f"An ambulance siren emits {f0} Hz sound while approaching a stationary observer at {v_s} m/s (speed of sound 343 m/s). "
            "Give a complete scientific workup for the observed frequency (Hz) and fractional shift."
        )
        code = (
            f"import numpy as np\n"
            f"f0, vs, c = {float(f0)}, {v_s}, 343.0\n"
            f"f_obs = f0 * (c / (c - vs))\n"
            f"f_rec = f0 * (c / (c + vs))\n"
            f"assert f_obs > f0 > f_rec and np.isfinite(f_obs)\n"
            f"print(f'ANSWER={{f_obs:.2f}} f_obs={{f_obs:.2f}} f_rec={{f_rec:.2f}}')\n"
            f"print('PASS')"
        )
        items.append({
            "family": "waves_doppler",
            "prompt": prompt,
            "code": code,
            "good_json": _make_workup_json(
                f"Knowns: f0={f0} Hz, v_s={v_s} m/s (approaching), v_o=0, c_s=343 m/s. Unknown: f_obs [Hz]. Regime: subsonic classical acoustic Doppler in still air.",
                "Hypothesis: Moving-source wavefront compression gives f_obs = f0 * c / (c - v_s) [Hz]. Control: receding f_rec < f0 < f_obs.",
                code,
                "Wind or temperature shifts c_s by ~0.6 m/s per K. Verdict: CONFIRMED (f_obs > f0 > f_rec).",
                f"Observed frequency is {f_app:.2f} Hz. Next question: what beat frequency occurs if reflected off a wall ahead?",
            ),
            "bad_json": _make_workup_json(
                "f0 and v_s given.",
                "f_obs = f0 * (c - v_s)/c.",
                f"print('ANSWER={f0}')\nprint('PASS')",
                "CONFIRMED.",
                "Pitch changes.",
            ),
            "broken_code": f"f_obs = {f0} * (343.0 / (343.0 + {v_s}))  # Bug: used + instead of - for approaching!\nassert f_obs > {f0}\nprint(f'ANSWER={{f_obs:.2f}}')\nprint('PASS')",
            "broken_err": "AssertionError: f_obs < f0 because approaching source requires (c - v_s) in denominator!",
        })

    # 7. Exponential / Radioactive Decay
    for i in range(per_family):
        m0_mg = round(rng.uniform(20.0, 200.0), 1)
        t_half_d = round(rng.uniform(2.0, 15.0), 2)
        t_elapsed_d = round(rng.uniform(4.0, 35.0), 2)
        m_rem = m0_mg * (0.5 ** (t_elapsed_d / t_half_d))
        prompt = (
            f"A {m0_mg} mg medical isotope sample has a half-life of {t_half_d} days. "
            f"Give a full scientific workup for the remaining mass (mg) after {t_elapsed_d} days and the decay constant (1/s)."
        )
        code = (
            f"import numpy as np\n"
            f"m0, th_d, t_d = {m0_mg}, {t_half_d}, {t_elapsed_d}\n"
            f"lam_s = np.log(2.0) / (th_d * 86400.0)\n"
            f"m_t = m0 * np.exp(-lam_s * (t_d * 86400.0))\n"
            f"assert 0.0 < m_t < m0 and np.isfinite(lam_s)\n"
            f"print(f'ANSWER={{m_t:.4f}} m_mg={{m_t:.4f}} lam_s={{lam_s:.3e}}')\n"
            f"print('PASS')"
        )
        items.append({
            "family": "nuclear_half_life",
            "prompt": prompt,
            "code": code,
            "good_json": _make_workup_json(
                f"Knowns: m0={m0_mg} mg, t_1/2={t_half_d} d, t={t_elapsed_d} d. Unknowns: m(t) [mg], lambda [1/s]. Regime: first-order stochastic nuclear decay.",
                "Hypothesis: dN/dt = -lambda*N => lambda = ln(2)/t_1/2 [1/s] and m(t) = m0 * exp(-lambda*t) = m0 * 2^(-t/t_1/2).",
                code,
                f"Poisson counting uncertainty scales as 1/sqrt(N). Verdict: CONFIRMED (0 < m(t)={m_rem:.4f} < m0).",
                f"Remaining mass is {m_rem:.4f} mg. Next question: at what time does activity drop below 1% of initial?",
            ),
            "bad_json": _make_workup_json(
                "m0 and half-life given.",
                "m_t = m0 / (t / t_half).",
                "print('ANSWER=10.0')\nprint('PASS')",
                "CONFIRMED.",
                "Isotope decays.",
            ),
            "broken_code": f"import numpy as np\nlam = np.log10(2.0) / {t_half_d}  # Bug: log10 instead of ln\nm_t = {m0_mg} * np.exp(-lam * {t_elapsed_d})\nassert abs(m_t - {m0_mg}*(0.5**({t_elapsed_d}/{t_half_d}))) < 1e-6\nprint(f'ANSWER={{m_t:.4f}}')\nprint('PASS')",
            "broken_err": "AssertionError: used log10(2) instead of ln(2) in decay constant!",
        })

    # 8. Messy Field Sensor Workup (Mixed Units + Outliers + Null Check)
    for i in range(per_family):
        true_v = round(rng.uniform(12.0, 35.0), 2)
        seed = 20000 + i
        prompt = (
            f"A field pressure sensor logs readings around ~{true_v} kPa with 8% extreme sensor spikes and -999 missing flags. "
            "Run a scientific workup to recover the robust center (kPa) and MAD noise scale, and test whether a scrambled control reproduces the gap."
        )
        code = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({seed})\n"
            f"clean = rng.normal({true_v}, 0.8, 180)\n"
            f"spikes = rng.normal({true_v} + 25.0, 2.0, 15)\n"
            f"raw = rng.permutation(np.concatenate([clean, spikes, np.full(10, -999.0)]))\n"
            f"valid = raw[np.isfinite(raw) & (raw > -900.0)]\n"
            f"med = float(np.median(valid))\n"
            f"mad = float(1.4826 * np.median(np.abs(valid - med)))\n"
            f"assert np.isfinite(med) and mad > 0 and abs(med - {true_v}) < 1.5\n"
            f"print(f'ANSWER={{med:.3f}} med_kPa={{med:.3f}} mad_kPa={{mad:.3f}} dropped={{len(raw)-len(valid)}}')\n"
            f"print('PASS')"
        )
        items.append({
            "family": "field_workup_mixed",
            "prompt": prompt,
            "code": code,
            "good_json": _make_workup_json(
                f"Knowns: N=205 field samples with -999 sentinels and 8% spikes around {true_v} kPa. Unknowns: robust center [kPa], sigma_MAD [kPa]. Regime: heavy-tailed contaminated normal.",
                "Hypothesis: Masking x > -900 removes sentinels; Median + 1.4826*MAD has 50% breakdown point and recovers true pressure within 1.5 kPa.",
                code,
                "Raw mean/std would be biased upward by spikes. Verdict: CONFIRMED (MAD recovers clean scale).",
                f"Robust field pressure is ~{true_v} kPa. Next question: do the spikes correlate with temperature or power-rail drops?",
            ),
            "bad_json": _make_workup_json(
                "Sensor data given.",
                "Take raw mean.",
                "print('ANSWER=-50.0')\nprint('PASS')",
                "CONFIRMED.",
                "Mean computed.",
            ),
            "broken_code": f"import numpy as np\nraw = np.array([{true_v}, -999.0, {true_v}+0.5])\nmed = float(np.mean(raw))\nassert med > 0\nprint(f'ANSWER={{med:.3f}}')\nprint('PASS')",
            "broken_err": "AssertionError: negative mean because -999 sentinel was not masked!",
        })

    return items


def build_v9_lab_datasets() -> Dict[str, int]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = _generate_scenarios(per_family=150)
    passed = _verify_batch_python([it["code"] for it in items])

    sft_rows: List[str] = []
    dpo_rows: List[str] = []
    repair_rows: List[str] = []
    for idx, (it, ok) in enumerate(zip(items, passed)):
        if not ok:
            continue
        sft_rows.append(json.dumps({
            "messages": [
                {"role": "system", "content": WORKUP_SYSTEM},
                {"role": "user", "content": it["prompt"]},
                {"role": "assistant", "content": it["good_json"]},
            ]
        }))
        dpo_rows.append(json.dumps({
            "prompt": f"{WORKUP_SYSTEM}\n\n{it['prompt']}",
            "chosen": it["good_json"],
            "rejected": it["bad_json"],
        }))
        if idx % 5 == 0:
            repair_rows.append(json.dumps({
                "messages": [
                    {"role": "system", "content": WORKUP_SYSTEM},
                    {"role": "user", "content": it["prompt"]},
                    {"role": "assistant", "content": json.dumps({"experiment_code": it["broken_code"]})},
                    {"role": "user", "content": f"Attempt 1 failed:\n{it['broken_err']}\nFix the units/formula and return the full 5-step JSON workup."},
                    {"role": "assistant", "content": it["good_json"]},
                ]
            }))

    OUT_SFT.write_text("\n".join(sft_rows) + ("\n" if sft_rows else ""), encoding="utf-8")
    OUT_DPO.write_text("\n".join(dpo_rows) + ("\n" if dpo_rows else ""), encoding="utf-8")
    OUT_REPAIR.write_text("\n".join(repair_rows) + ("\n" if repair_rows else ""), encoding="utf-8")

    # Also build Mk2 Controlled-<think> SFT & Bad-Logic-<think> DPO (including PhD+ Pitfall Traps)
    rng_trap = random.Random(4242)
    trap_items: List[Dict[str, str]] = []
    for i in range(100):
        h_m = rng_trap.randint(1500, 4500)
        r_mm = round(rng_trap.uniform(0.7, 1.5), 2)
        rho_w, rho_air, cd = 1000.0, 1.225, 0.47
        r_m = r_mm / 1000.0
        m_kg = rho_w * (4.0 / 3.0) * math.pi * (r_m ** 3)
        area = math.pi * (r_m ** 2)
        v_term = math.sqrt((2.0 * m_kg * 9.80665) / (rho_air * cd * area))
        v_vac = math.sqrt(2.0 * 9.80665 * h_m)
        prompt = f"A spherical raindrop of radius {r_mm} mm falls from {h_m} m altitude. Find its impact speed (m/s)."
        code = (
            f"import numpy as np\n"
            f"m, A, rho_a, Cd, g, h = {m_kg:.6e}, {area:.6e}, 1.225, 0.47, 9.80665, {float(h_m)}\n"
            f"v_vac = np.sqrt(2.0 * g * h)\n"
            f"v_t = np.sqrt((2.0 * m * g) / (rho_a * Cd * A))\n"
            f"v, dt = 0.0, 0.01\n"
            f"y = h\n"
            f"while y > 0.0:\n"
            f"    a = g - (0.5 * rho_a * Cd * A / m) * (v ** 2)\n"
            f"    v += a * dt\n"
            f"    y -= v * dt\n"
            f"assert v < v_vac and abs(v - v_t) / v_t < 0.02\n"
            f"print(f'ANSWER={{v:.3f}} v_term={{v_t:.3f}} v_vac={{v_vac:.1f}}')\n"
            f"print('PASS')"
        )
        good_json = _make_workup_json(
            f"Knowns: r={r_mm} mm={r_m:.4e} m, h={h_m} m, rho_water=1000 kg/m^3, rho_air=1.225 kg/m^3, Cd=0.47. Regime: terminal-drag atmosphere (vacuum assumption FALSIFIED since v_vac={v_vac:.1f} >> v_term={v_term:.2f} m/s).",
            "Hypothesis: Quadratic drag ODE dv/dt = g - (0.5*rho_air*Cd*A/m)*v^2 converges to v_t = sqrt(2*m*g/(rho_air*Cd*A)). Control: v_impact < v_vac.",
            code,
            f"Vacuum formula overpredicts by {v_vac/v_term:.1f}x. Verdict: CONFIRMED (drag ODE matches v_term={v_term:.2f} m/s).",
            f"Impact speed is {v_term:.2f} m/s due to air drag. Next question: at what drop radius does breakup occur (Weber number)?",
        )
        bad_think = (
            "<think>\n"
            f"An object falls from {h_m} m. Just use v = sqrt(2*g*h) = {v_vac:.1f} m/s. Ignore air drag and drop radius.\n"
            "</think>\n"
            + _make_workup_json("h given.", "v = sqrt(2*g*h).", f"print('ANSWER={v_vac:.1f}')\nprint('PASS')", "CONFIRMED.", "Falls at vacuum speed.")
        )
        trap_items.append({"prompt": prompt, "code": code, "good_json": good_json, "bad_think": bad_think, "pitfall": "Pitfall #1 (Vacuum Fallacy)"})

    # Additional PhD+ Pitfall Traps (50 each across Kelvin T^4, Large-Angle Pendulum, Cholesky Log-Det, Irregular Lomb-Scargle, Stiff ODE)
    for i in range(50):
        # Pitfall #3: Celsius vs Kelvin in Stefan-Boltzmann T^4
        t1_c = rng_trap.randint(20, 120)
        t2_c = rng_trap.randint(150, 500)
        ratio_k = ((t2_c + 273.15) / (t1_c + 273.15)) ** 4
        ratio_bad = (t2_c / t1_c) ** 4
        prompt = f"A blackbody radiator heats from {t1_c} C to {t2_c} C. By what factor does its radiated power increase?"
        code = (
            f"import numpy as np\n"
            f"T1, T2 = {t1_c} + 273.15, {t2_c} + 273.15\n"
            f"ratio = (T2 / T1) ** 4\n"
            f"assert T1 > 0 and T2 > T1 and abs(ratio - {ratio_k:.6f}) < 1e-4\n"
            f"print(f'ANSWER={{ratio:.4f}} ratio_K={{ratio:.4f}}')\n"
            f"print('PASS')"
        )
        good_json = _make_workup_json(
            f"Knowns: T1={t1_c} C={t1_c+273.15:.2f} K, T2={t2_c} C={t2_c+273.15:.2f} K. Pitfall #3 avoided: converted C -> K before taking T^4.",
            "Stefan-Boltzmann Law: P = eps*sigma*A*T^4 => P2/P1 = (T2_K / T1_K)^4.",
            code,
            f"Using Celsius directly would give wrong factor {ratio_bad:.1f}x. Verdict: CONFIRMED.",
            f"Radiated power increases by {ratio_k:.3f}x.",
        )
        bad_think = f"<think>\nJust compute ({t2_c}/{t1_c})^4 = {ratio_bad:.2f} without converting Celsius to Kelvin.\n</think>\n" + _make_workup_json("T1, T2 in C.", "(T2/T1)^4.", f"print('ANSWER={ratio_bad:.2f}')\nprint('PASS')", "CONFIRMED.", "Power ratio.")
        trap_items.append({"prompt": prompt, "code": code, "good_json": good_json, "bad_think": bad_think, "pitfall": "Pitfall #3 (Celsius vs Kelvin)"})

        # Pitfall #4: Large-Angle Nonlinear Pendulum (theta0 = 55-80 deg vs small-angle sin(theta)~theta)
        th_deg = rng_trap.randint(55, 82)
        L_m = round(rng_trap.uniform(1.0, 3.0), 2)
        code = (
            f"import numpy as np\n"
            f"L, g, th0 = {L_m}, 9.80665, np.deg2rad({th_deg})\n"
            f"T0 = 2.0 * np.pi * np.sqrt(L / g)\n"
            f"T_exact = T0 * (1.0 + (1.0/16.0)*(th0**2) + (11.0/3072.0)*(th0**4))\n"
            f"assert T_exact > 1.05 * T0 and np.isfinite(T_exact)\n"
            f"print(f'ANSWER={{T_exact:.4f}} T_nl={{T_exact:.4f}} T_small={{T0:.4f}}')\n"
            f"print('PASS')"
        )
        t_nl = 2.0 * math.pi * math.sqrt(L_m / 9.80665) * (1.0 + (math.radians(th_deg) ** 2) / 16.0)
        prompt = f"A {L_m} m simple pendulum is released from a large angle of {th_deg} degrees. Find its oscillation period (s)."
        good_json = _make_workup_json(
            f"Knowns: L={L_m} m, theta0={th_deg} deg={math.radians(th_deg):.3f} rad. Pitfall #4: large angle falsifies sin(theta)~theta.",
            "Nonlinear pendulum: T = 2*pi*sqrt(L/g) * (1 + theta0^2/16 + 11*theta0^4/3072).",
            code,
            "Small-angle formula underpredicts period by >5%. Verdict: CONFIRMED.",
            f"Nonlinear period is ~{t_nl:.4f} s.",
        )
        bad_think = f"<think>\nPendulum period is always 2*pi*sqrt(L/g); ignore {th_deg} degree amplitude.\n</think>\n" + _make_workup_json("L given.", "T=2*pi*sqrt(L/g).", f"print('ANSWER={2*math.pi*math.sqrt(L_m/9.80665):.4f}')\nprint('PASS')", "CONFIRMED.", "Period.")
        trap_items.append({"prompt": prompt, "code": code, "good_json": good_json, "bad_think": bad_think, "pitfall": "Pitfall #4 (Large-Angle Linearization)"})

        # Pitfall #13: High-D Cholesky Log-Det vs det(A) Underflow
        dim = rng_trap.choice([25, 35, 45])
        prompt = f"Compute ln(det(A)) safely for a {dim}x{dim} SPD covariance matrix with eigenvalues ~0.05 without floating-point underflow."
        code = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({25000+i})\n"
            f"d = {dim}\n"
            f"Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, (d, d)))\n"
            f"eigs = np.full(d, 0.05)\n"
            f"A = (Q * eigs) @ Q.T\n"
            f"L = np.linalg.cholesky(0.5 * (A + A.T))\n"
            f"ld_chol = float(2.0 * np.sum(np.log(np.diag(L))))\n"
            f"ld_true = float(d * np.log(0.05))\n"
            f"assert np.isfinite(ld_chol) and abs(ld_chol - ld_true) < 1e-8\n"
            f"print(f'ANSWER={{ld_chol:.4f}} ld_true={{ld_true:.4f}}')\n"
            f"print('PASS')"
        )
        good_json = _make_workup_json(
            f"Knowns: d={dim}, eigenvalues=0.05 => det(A)=0.05^{dim} underflows in float64.",
            "Pitfall #13 avoided: Cholesky A=L*L^T => ln det(A) = 2*sum(ln(diag(L))).",
            code,
            "Direct np.linalg.det(A) risks underflow to 0 -> log(0)=-inf. Verdict: CONFIRMED.",
            f"Safe Cholesky log-det is {dim * math.log(0.05):.4f}.",
        )
        bad_think = "<think>\nJust compute np.log(np.linalg.det(A)) directly.\n</think>\n" + _make_workup_json("A given.", "np.log(np.linalg.det(A)).", "print('ANSWER=-inf')\nprint('PASS')", "CONFIRMED.", "Done.")
        trap_items.append({"prompt": prompt, "code": code, "good_json": good_json, "bad_think": bad_think, "pitfall": "Pitfall #13 (Determinant Underflow)"})

        # Pitfall #14: Irregular Gapped Time Series -> Lomb-Scargle vs FFT
        freq_hz = round(rng_trap.uniform(0.8, 2.5), 2)
        prompt = f"An astronomical sensor logs unevenly spaced, gapped timestamps over 20 s with a hidden {freq_hz} Hz oscillation. Recover the true frequency."
        code = (
            f"import numpy as np\n"
            f"from scipy.signal import lombscargle\n"
            f"rng = np.random.default_rng({26000+i})\n"
            f"t = np.sort(rng.uniform(0.0, 20.0, 320))\n"
            f"f0 = {freq_hz}\n"
            f"y = np.sin(2.0 * np.pi * f0 * t) + rng.normal(0.0, 0.25, len(t))\n"
            f"freqs = np.linspace(0.2, 4.0, 1200)\n"
            f"pgram = lombscargle(t, y - np.mean(y), 2.0 * np.pi * freqs)\n"
            f"f_hat = float(freqs[np.argmax(pgram)])\n"
            f"assert abs(f_hat - f0) < 0.08\n"
            f"print(f'ANSWER={{f_hat:.4f}} f_true={{f0:.4f}}')\n"
            f"print('PASS')"
        )
        good_json = _make_workup_json(
            f"Knowns: irregular gapped timestamps t in [0,20] s, f0={freq_hz} Hz. Pitfall #14: np.fft.fft requires uniform dt.",
            "Lomb-Scargle least-squares periodogram handles arbitrary non-uniform sampling.",
            code,
            "Naive FFT without uniform dt distorts frequencies. Verdict: CONFIRMED.",
            f"Lomb-Scargle recovers f={freq_hz} Hz.",
        )
        bad_think = "<think>\nRun np.fft.fft(y) directly on the gapped timestamps.\n</think>\n" + _make_workup_json("t, y given.", "np.fft.fft(y).", f"print('ANSWER={freq_hz}')\nprint('PASS')", "CONFIRMED.", "FFT done.")
        trap_items.append({"prompt": prompt, "code": code, "good_json": good_json, "bad_think": bad_think, "pitfall": "Pitfall #14 (Irregular FFT vs Lomb-Scargle)"})

        # Chemistry 1: Gibbs Free Energy (kJ/mol vs J/mol/K & Kelvin)
        dh_kj = round(rng_trap.uniform(35.0, 140.0), 1)
        ds_j = round(rng_trap.uniform(80.0, 240.0), 1)
        t_c = rng_trap.randint(25, 450)
        t_k = t_c + 273.15
        dg_kj = dh_kj - t_k * (ds_j / 1000.0)
        prompt = f"A chemical reaction has dH = +{dh_kj} kJ/mol and dS = +{ds_j} J/(mol*K) at {t_c} C. Compute dG (kJ/mol) and determine if it is spontaneous."
        code = (
            f"import numpy as np\n"
            f"dH_kJ, dS_kJ_K, T_K, R_kJ = {dh_kj}, {ds_j}/1000.0, {t_c} + 273.15, 8.31446e-3\n"
            f"dG_kJ = dH_kJ - T_K * dS_kJ_K\n"
            f"T_cross_K = dH_kJ / dS_kJ_K\n"
            f"ln_Keq = -dG_kJ / (R_kJ * T_K)\n"
            f"assert np.isfinite(dG_kJ) and (dG_kJ < 0) == (T_K > T_cross_K)\n"
            f"print(f'ANSWER={{dG_kJ:.4f}} dG_kJ={{dG_kJ:.4f}} T_cross_K={{T_cross_K:.1f}} ln_Keq={{ln_Keq:.2f}}')\n"
            f"print('PASS')"
        )
        good_json = _make_workup_json(
            f"Knowns: dH={dh_kj} kJ/mol, dS={ds_j} J/(mol*K)={ds_j/1000:.4f} kJ/(mol*K), T={t_c} C={t_k:.2f} K. Chem Pitfall avoided: converted dS J->kJ and C->K.",
            "Gibbs Equation: dG = dH - T*dS [kJ/mol]; spontaneity flips at T_cross = dH/dS.",
            code,
            f"Forgetting /1000 on dS gives catastrophic error. Verdict: CONFIRMED ({'spontaneous' if dg_kj < 0 else 'non-spontaneous'}).",
            f"dG = {dg_kj:.3f} kJ/mol at {t_k:.2f} K.",
        )
        bad_think = f"<think>\ndG = {dh_kj} - {t_c}*{ds_j} directly without kJ/J or Kelvin conversion.\n</think>\n" + _make_workup_json("dH, dS, T.", "dG=dH-T*dS.", f"print('ANSWER={dh_kj - t_c*ds_j:.1f}')\nprint('PASS')", "CONFIRMED.", "Done.")
        trap_items.append({"prompt": prompt, "code": code, "good_json": good_json, "bad_think": bad_think, "pitfall": "Chemistry Pitfall (kJ vs J & Kelvin in dG)"})

        # Chemistry 2: Arrhenius Kinetics (Ea in kJ/mol vs R in J/mol/K)
        ea_kj = round(rng_trap.uniform(45.0, 110.0), 1)
        t1_c = rng_trap.randint(20, 45)
        t2_c = t1_c + rng_trap.randint(20, 60)
        ratio_k = math.exp(-(ea_kj * 1000.0 / 8.31446) * (1.0 / (t2_c + 273.15) - 1.0 / (t1_c + 273.15)))
        prompt = f"A reaction with activation energy Ea = {ea_kj} kJ/mol warms from {t1_c} C to {t2_c} C. By what factor does its rate constant k increase?"
        code = (
            f"import numpy as np\n"
            f"Ea_J, R, T1, T2 = {ea_kj}*1000.0, 8.31446, {t1_c}+273.15, {t2_c}+273.15\n"
            f"k_ratio = float(np.exp(-(Ea_J / R) * (1.0/T2 - 1.0/T1)))\n"
            f"assert k_ratio > 1.0 and np.isfinite(k_ratio)\n"
            f"print(f'ANSWER={{k_ratio:.4f}} k_ratio={{k_ratio:.4f}}')\n"
            f"print('PASS')"
        )
        good_json = _make_workup_json(
            f"Knowns: Ea={ea_kj} kJ/mol={ea_kj*1000:.0f} J/mol, T1={t1_c+273.15:.2f} K, T2={t2_c+273.15:.2f} K, R=8.31446 J/(mol*K).",
            "Arrhenius Ratio: k2/k1 = exp(-(Ea/R)*(1/T2 - 1/T1)) [dimensionless exponent].",
            code,
            "Leaving Ea in kJ/mol makes exponent 1000x too small. Verdict: CONFIRMED (k2 > k1).",
            f"Rate constant increases by {ratio_k:.3f}x.",
        )
        bad_think = f"<think>\nUse Ea={ea_kj} directly with R=8.314 and Celsius.\n</think>\n" + _make_workup_json("Ea, T1, T2.", "exp(-Ea/R*(1/T2-1/T1)).", "print('ANSWER=1.01')\nprint('PASS')", "CONFIRMED.", "Done.")
        trap_items.append({"prompt": prompt, "code": code, "good_json": good_json, "bad_think": bad_think, "pitfall": "Chemistry Pitfall (Arrhenius Ea kJ->J & Kelvin)"})

        # Chemistry 3: Henderson-Hasselbalch Buffer pH (log10 vs ln)
        pka = round(rng_trap.uniform(3.7, 7.2), 2)
        ha_m = round(rng_trap.uniform(0.10, 0.40), 2)
        a_m = round(rng_trap.uniform(0.08, 0.50), 2)
        ph_true = pka + math.log10(a_m / ha_m)
        prompt = f"A buffer contains {ha_m} M weak acid (pKa={pka}) and {a_m} M conjugate base. Compute the exact pH using log10."
        code = (
            f"import numpy as np\n"
            f"pKa, HA, A = {pka}, {ha_m}, {a_m}\n"
            f"pH = float(pKa + np.log10(A / HA))\n"
            f"assert 0.0 < pH < 14.0 and abs(pH - {ph_true:.6f}) < 1e-5\n"
            f"print(f'ANSWER={{pH:.4f}} pH={{pH:.4f}}')\n"
            f"print('PASS')"
        )
        good_json = _make_workup_json(
            f"Knowns: pKa={pka}, [HA]={ha_m} M, [A-]={a_m} M. Chem Pitfall: pH uses base-10 log10, NOT natural log ln.",
            "Henderson-Hasselbalch: pH = pKa + log10([A-]/[HA]).",
            code,
            "Using np.log instead of np.log10 corrupts pH by factor ln(10)=2.3026. Verdict: CONFIRMED.",
            f"Buffer pH is {ph_true:.4f}.",
        )
        bad_think = "<think>\nCompute pKa + np.log(A/HA) using natural log.\n</think>\n" + _make_workup_json("pKa, A, HA.", "pKa+ln(A/HA).", f"print('ANSWER={pka + math.log(a_m/ha_m):.4f}')\nprint('PASS')", "CONFIRMED.", "Done.")
        trap_items.append({"prompt": prompt, "code": code, "good_json": good_json, "bad_think": bad_think, "pitfall": "Chemistry Pitfall (pH log10 vs ln)"})

        # Chemistry 4: Nernst Equation (n electrons, T in K, ln Q)
        e0 = round(rng_trap.uniform(0.40, 1.25), 2)
        n_e = rng_trap.choice([1, 2, 3])
        q_val = round(rng_trap.uniform(0.01, 5.0), 3)
        t_c_n = rng_trap.randint(25, 95)
        e_cell = e0 - (8.31446 * (t_c_n + 273.15) / (n_e * 96485.332)) * math.log(q_val)
        prompt = f"An electrochemical cell with E0={e0} V and n={n_e} electrons operates at {t_c_n} C with reaction quotient Q={q_val}. Find cell potential E (V)."
        code = (
            f"import numpy as np\n"
            f"E0, n, T, Q, R, F = {e0}, {n_e}, {t_c_n}+273.15, {q_val}, 8.31446, 96485.332\n"
            f"E = float(E0 - (R * T / (n * F)) * np.log(Q))\n"
            f"assert np.isfinite(E) and abs(E - {e_cell:.6f}) < 1e-5\n"
            f"print(f'ANSWER={{E:.5f}} E_V={{E:.5f}}')\n"
            f"print('PASS')"
        )
        good_json = _make_workup_json(
            f"Knowns: E0={e0} V, n={n_e}, T={t_c_n+273.15:.2f} K, Q={q_val}, R=8.31446 J/(mol*K), F=96485.332 C/mol.",
            "Nernst Equation: E = E0 - (R*T/(n*F))*ln(Q) [V = J/C].",
            code,
            "Forgetting n or mixing 0.0592*ln(Q) at T!=25 C introduces bias. Verdict: CONFIRMED.",
            f"Cell potential is {e_cell:.5f} V.",
        )
        bad_think = "<think>\nUse E = E0 - 0.0592 * np.log(Q) ignoring n and T.\n</think>\n" + _make_workup_json("E0, Q.", "E0 - 0.0592*ln(Q).", f"print('ANSWER={e0 - 0.0592*math.log(q_val):.4f}')\nprint('PASS')", "CONFIRMED.", "Done.")
        trap_items.append({"prompt": prompt, "code": code, "good_json": good_json, "bad_think": bad_think, "pitfall": "Chemistry Pitfall (Nernst n, T, ln vs log10)"})

        # Pitfall #15: Look-Elsewhere Effect (Trials Factor Correction)
        n_trials = rng_trap.choice([500, 1000, 2000])
        p_loc = round(rng_trap.uniform(0.0005, 0.003), 4)
        p_glob = 1.0 - (1.0 - p_loc) ** n_trials
        prompt = f"A blind frequency scan over {n_trials} independent bins finds one bin with local p = {p_loc}. Compute the trials-corrected global p-value."
        code = (
            f"import numpy as np\n"
            f"p_loc, N_tr = {p_loc}, {n_trials}\n"
            f"p_glob = float(1.0 - (1.0 - p_loc) ** N_tr)\n"
            f"assert p_glob > p_loc and 0.0 < p_glob <= 1.0\n"
            f"print(f'ANSWER={{p_glob:.4f}} p_loc={{p_loc}} p_glob={{p_glob:.4f}}')\n"
            f"print('PASS')"
        )
        good_json = _make_workup_json(
            f"Knowns: p_local={p_loc}, N_trials={n_trials}. Pitfall #15: scanning {n_trials} bins inflates false-positive rate.",
            "Look-Elsewhere Correction: p_global = 1 - (1 - p_local)^N_trials.",
            code,
            f"Raw local p={p_loc} looks rare, but p_global={p_glob:.3f} is common under null. Verdict: {'H0_NOT_REJECTED' if p_glob > 0.05 else 'CONFIRMED'}.",
            f"Trials-corrected global p-value is {p_glob:.4f}.",
        )
        bad_think = f"<think>\np={p_loc} < 0.01, so claim a 3-sigma discovery without trials factor.\n</think>\n" + _make_workup_json("p_loc.", "p_loc < 0.01.", f"print('ANSWER={p_loc}')\nprint('PASS')", "CONFIRMED.", "Discovery.")
        trap_items.append({"prompt": prompt, "code": code, "good_json": good_json, "bad_think": bad_think, "pitfall": "Pitfall #15 (Look-Elsewhere Trials Factor)"})

        # Pitfall #16: Catastrophic Cancellation 1 - cos(x) for x ~ 1e-8
        x_small = round(rng_trap.uniform(1.0, 9.0), 2) * 1e-8
        ans_exact = 2.0 * (math.sin(x_small / 2.0) ** 2)
        prompt = f"Evaluate 1 - cos(x) for x = {x_small:.2e} rad without catastrophic floating-point cancellation."
        code = (
            f"import numpy as np\n"
            f"x = {x_small:.6e}\n"
            f"naive = float(1.0 - np.cos(x))\n"
            f"safe = float(2.0 * (np.sin(x / 2.0) ** 2))\n"
            f"taylor = float(0.5 * (x ** 2))\n"
            f"rel_err = abs(safe - taylor) / taylor\n"
            f"assert naive == 0.0 and safe > 0.0 and rel_err < 1e-10\n"
            f"print(f'ANSWER={{safe:.6e}} naive={{naive}} safe={{safe:.6e}}')\n"
            f"print('PASS')"
        )
        good_json = _make_workup_json(
            f"Knowns: x={x_small:.2e} rad => cos(x) ~ 1 - {0.5*x_small**2:.2e} rounds to 1.0 in float64.",
            "Pitfall #16 avoided: half-angle identity 1 - cos(x) = 2*sin^2(x/2) eliminates subtraction.",
            code,
            "Naive 1 - np.cos(x) returns 0.0 (100% relative error). Verdict: CONFIRMED.",
            f"Cancellation-free value is {ans_exact:.6e}.",
        )
        bad_think = "<think>\nJust compute 1.0 - np.cos(x) directly in float64.\n</think>\n" + _make_workup_json("x given.", "1 - cos(x).", "print('ANSWER=0.0')\nprint('PASS')", "CONFIRMED.", "Zero.")
        trap_items.append({"prompt": prompt, "code": code, "good_json": good_json, "bad_think": bad_think, "pitfall": "Pitfall #16 (Catastrophic Cancellation)"})

        # Pitfall #17: Symplectic Velocity-Verlet vs Explicit Euler Energy Drift
        k_osc = round(rng_trap.uniform(1.0, 4.0), 2)
        dt_v = 0.05
        n_st = 2000
        prompt = f"Integrate a conservative harmonic oscillator (k={k_osc}, m=1, x0=1, v0=0) for {n_st} steps (dt={dt_v}) while keeping energy drift < 0.2%."
        code = (
            f"import numpy as np\n"
            f"k, dt, N = {k_osc}, {dt_v}, {n_st}\n"
            f"x, v = 1.0, 0.0\n"
            f"e0 = 0.5 * k * (x ** 2) + 0.5 * (v ** 2)\n"
            f"a = -k * x\n"
            f"for _ in range(N):\n"
            f"    x += v * dt + 0.5 * a * (dt ** 2)\n"
            f"    a_new = -k * x\n"
            f"    v += 0.5 * (a + a_new) * dt\n"
            f"    a = a_new\n"
            f"e1 = 0.5 * k * (x ** 2) + 0.5 * (v ** 2)\n"
            f"drift = abs(e1 - e0) / e0\n"
            f"assert drift < 0.002 and np.isfinite(drift)\n"
            f"print(f'ANSWER={{drift:.6e}} e0={{e0:.4f}} e1={{e1:.4f}}')\n"
            f"print('PASS')"
        )
        good_json = _make_workup_json(
            f"Knowns: k={k_osc}, m=1, dt={dt_v}, N={n_st}. Pitfall #17: non-symplectic Euler drifts exponentially.",
            "Symplectic Velocity-Verlet preserves a shadow Hamiltonian with bounded O(dt^2) energy oscillation.",
            code,
            "Energy drift stays bounded < 0.2% over 2000 steps. Verdict: CONFIRMED.",
            "Symplectic Velocity-Verlet conserves energy cleanly.",
        )
        bad_think = "<think>\nUse forward Euler x += v*dt; v += -k*x*dt over 2000 steps.\n</think>\n" + _make_workup_json("k, dt.", "Forward Euler.", "print('ANSWER=0.5')\nprint('PASS')", "CONFIRMED.", "Done.")
        trap_items.append({"prompt": prompt, "code": code, "good_json": good_json, "bad_think": bad_think, "pitfall": "Pitfall #17 (Symplectic Energy Conservation)"})

        # Pitfall #18: Asymmetric Log-Normal Quantiles vs Symmetric +/- Std
        mu_ln = round(rng_trap.uniform(0.5, 2.0), 2)
        sig_ln = round(rng_trap.uniform(0.7, 1.1), 2)
        med_true = math.exp(mu_ln)
        prompt = f"A positive physical ratio follows LogNormal(mu={mu_ln}, sigma={sig_ln}). Report its median and check why symmetric mean +/- std gives an unphysical negative lower bound."
        code = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({27000+i})\n"
            f"x = rng.lognormal({mu_ln}, {sig_ln}, 20000)\n"
            f"sym_low = float(np.mean(x) - np.std(x, ddof=1))\n"
            f"q16, q50, q84 = np.percentile(x, [15.865, 50.0, 84.135])\n"
            f"assert sym_low < 0.0 and q16 > 0.0 and abs(q50 - np.exp({mu_ln})) / np.exp({mu_ln}) < 0.04\n"
            f"print(f'ANSWER={{q50:.4f}} sym_low={{sym_low:.3f}} q16={{q16:.3f}} q84={{q84:.3f}}')\n"
            f"print('PASS')"
        )
        good_json = _make_workup_json(
            f"Knowns: LogNormal(mu={mu_ln}, sigma={sig_ln}) is strictly positive & right-skewed.",
            "Pitfall #18 avoided: use log-space / [16th, 50th, 84th] percentiles instead of symmetric mean +/- std.",
            code,
            "Symmetric mean - std goes negative (unphysical for a positive ratio). Verdict: CONFIRMED.",
            f"Median is {med_true:.4f} with strictly positive [q16, q84] interval.",
        )
        bad_think = "<think>\nReport np.mean(x) +/- np.std(x) as the 1-sigma interval.\n</think>\n" + _make_workup_json("LogNormal.", "mean +/- std.", f"print('ANSWER={med_true:.3f}')\nprint('PASS')", "CONFIRMED.", "Done.")
        trap_items.append({"prompt": prompt, "code": code, "good_json": good_json, "bad_think": bad_think, "pitfall": "Pitfall #18 (Asymmetric Log-Normal Error Bars)"})

    trap_ok = _verify_batch_python([t["code"] for t in trap_items])
    think_rows: List[str] = []
    think_dpo_rows: List[str] = []
    for it, ok in zip(items, passed):
        if not ok:
            continue
        good_obj = json.loads(it["good_json"])
        good_think = (
            "<think>\n"
            f"[WHAT - Empirical & Units]: {good_obj['variables_and_assumptions']}\n"
            f"[HOW - Equations & Code]: {good_obj['math_derivation']}\n"
            "[WHY - First Principles & Pitfall Check]: Verify why this mechanism holds in the stated regime, rule out competing confounders/shortcuts, and confirm forward (WHY->HOW->WHAT) & backward (WHAT->HOW->WHY) consistency before coding.\n"
            "[NEXT]: Translate equations into Python with finite/positivity + limiting controls.\n"
            "</think>\n"
            f"{it['good_json']}"
        )
        bad_obj = json.loads(it["bad_json"])
        bad_think = (
            "<think>\n"
            f"Skip unit conversion and regime check; jump straight to {bad_obj['math_derivation']} without controls.\n"
            "</think>\n"
            f"{it['bad_json']}"
        )
        think_rows.append(json.dumps({
            "messages": [
                {"role": "system", "content": WORKUP_SYSTEM},
                {"role": "user", "content": it["prompt"]},
                {"role": "assistant", "content": good_think},
            ]
        }))
        think_dpo_rows.append(json.dumps({
            "prompt": f"{WORKUP_SYSTEM}\n\n{it['prompt']}",
            "chosen": good_think,
            "rejected": bad_think,
        }))

    for tr, ok in zip(trap_items, trap_ok):
        if not ok:
            continue
        good_obj = json.loads(tr["good_json"])
        good_think = (
            "<think>\n"
            f"[WHAT - Empirical & Units]: {good_obj['variables_and_assumptions']}\n"
            f"[WHY - Pitfall Debate ({tr.get('pitfall', 'Assumption Trap')})]: Why does the naive shortcut fail here? Because the hidden regime, unit, or numerical stability constraint breaks it.\n"
            f"[HOW - Logical Workaround]: {good_obj['math_derivation']}\n"
            "[BIDIRECTIONAL CHECK]: Forward (WHY->HOW->WHAT) and backward (WHAT->HOW->WHY) agree.\n"
            "</think>\n"
            f"{tr['good_json']}"
        )
        think_rows.append(json.dumps({
            "messages": [
                {"role": "system", "content": WORKUP_SYSTEM},
                {"role": "user", "content": tr["prompt"]},
                {"role": "assistant", "content": good_think},
            ]
        }))
        think_dpo_rows.append(json.dumps({
            "prompt": f"{WORKUP_SYSTEM}\n\n{tr['prompt']}",
            "chosen": good_think,
            "rejected": tr["bad_think"],
        }))

    # Add "Stuck -> Ask WHY -> Logical Workaround" multi-turn <think> repair examples
    why_repairs = 0
    for idx, (it, ok) in enumerate(zip(items, passed)):
        if not ok or idx % 5 != 0:
            continue
        good_obj = json.loads(it["good_json"])
        why_think = (
            "<think>\n"
            f"[WHAT Failed on Attempt 1]: {it['broken_err']}\n"
            "[WHY Did It Fail?]: A unit conversion, reference offset, or sign/log-base assumption broke bidirectional consistency.\n"
            f"[HOW to Work Around It]: Fix the root cause ({good_obj['variables_and_assumptions']}) and re-run with {good_obj['math_derivation']}\n"
            "[BIDIRECTIONAL CHECK]: Reconcile WHAT <-> HOW <-> WHY before emitting fixed 5-step JSON.\n"
            "</think>\n"
            f"{it['good_json']}"
        )
        think_rows.append(json.dumps({
            "messages": [
                {"role": "system", "content": WORKUP_SYSTEM},
                {"role": "user", "content": it["prompt"]},
                {"role": "assistant", "content": json.dumps({"experiment_code": it["broken_code"]})},
                {"role": "user", "content": f"Attempt 1 failed:\n{it['broken_err']}\nAsk WHY it failed, work logically around it in <think>, and return the fixed 5-step JSON."},
                {"role": "assistant", "content": why_think},
            ]
        }))
        why_repairs += 1

    OUT_MK2_THINK.write_text("\n".join(think_rows) + ("\n" if think_rows else ""), encoding="utf-8")
    OUT_MK2_THINK_DPO.write_text("\n".join(think_dpo_rows) + ("\n" if think_dpo_rows else ""), encoding="utf-8")
    return {
        "v9_lab_sft": len(sft_rows),
        "v9_lab_dpo": len(dpo_rows),
        "v9_repair_sft": len(repair_rows),
        "mk2_think_sft": len(think_rows),
        "mk2_think_dpo": len(think_dpo_rows),
    }


def solve_with_retries(
    question: str,
    ollama_base: str = "http://127.0.0.1:11434",
    model: str = "sciencebot-mk3",
    max_attempts: int = 5,
    use_think: bool = True,
) -> Dict[str, Any]:
    """Solve any hard physics/science problem using the 5-step Scientific Method with up to max_attempts Ask-WHY retries."""
    import re
    import requests
    from science_bot import _extract_json_obj, _run_experiment_code

    msgs = [{"role": "system", "content": WORKUP_SYSTEM}, {"role": "user", "content": question}]
    history: List[Dict[str, Any]] = []
    final_obj: Dict[str, Any] = {}
    solved = False

    for attempt in range(1, max(1, max_attempts) + 1):
        r = requests.post(
            f"{ollama_base.rstrip('/')}/api/chat",
            json={
                "model": model,
                "messages": msgs,
                "stream": False,
                "think": bool(use_think),
                "options": {"temperature": round(0.20 + 0.15 * (attempt - 1), 2), "num_predict": 2800 if use_think else 2200},
            },
            timeout=(15, 240),
        )
        r.raise_for_status()
        msg_obj = r.json().get("message") or {}
        raw = str(msg_obj.get("content") or "")
        thinking = str(msg_obj.get("thinking") or "").strip()
        if not thinking:
            tm = re.search(r"<think>(.*?)</think>", raw, flags=re.S)
            if tm:
                thinking = tm.group(1).strip()
        full_raw = f"<think>\n{thinking}\n</think>\n\n{raw.lstrip()}" if (thinking and "<think>" not in raw) else raw
        obj = _extract_json_obj(raw) or {}
        has_5 = all(str(obj.get(k) or "").strip() for k in ("variables_and_assumptions", "math_derivation", "experiment_code", "error_and_verdict", "workup_and_next_step"))
        exp = _run_experiment_code(str(obj.get("experiment_code") or ""), timeout_s=30)
        out = str(exp.get("output") or "")
        history.append({
            "attempt": attempt,
            "has_5_steps": has_5,
            "experiment_passed": bool(exp.get("passed")),
            "thinking": thinking[:2000],
            "output": out[:800],
            "raw": full_raw,
        })
        if exp.get("passed") and has_5:
            solved = True
            final_obj = obj
            final_obj["experiment_output"] = out
            break
        msgs.append({"role": "assistant", "content": raw})
        msgs.append({
            "role": "user",
            "content": (
                f"Attempt {attempt} failed (has_5_steps={has_5}, experiment_passed={exp.get('passed')}).\n"
                f"Output/Error:\n{out[:700]}\n\n"
                "Ask WHY it failed (check sign conventions like `1/T1 - 1/T2 > 0` for `T2 > T1`, remove ANY mental-math guessed numeric bound from `assert` statements and trust the exact formula instead, and check SI units), "
                "work logically around the root cause, and return the complete fixed 5-step JSON."
            ),
        })

    # Log failures & harvest on-policy DPO + Repair SFT for Mk2
    failed_attempts = [h for h in history if not (h["experiment_passed"] and h["has_5_steps"])]
    if failed_attempts:
        from datetime import datetime, timezone
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        with OUT_MK2_FAIL_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "logged_at": datetime.now(timezone.utc).isoformat(),
                "model": model,
                "question": question,
                "solved": solved,
                "attempts_used": len(history),
                "failures": [{k: v for k, v in h.items() if k != "raw"} for h in failed_attempts],
            }) + "\n")
        if solved:
            win_raw = history[-1]["raw"]
            for h in failed_attempts:
                with OUT_MK2_ONPOLICY_DPO.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "prompt": f"{WORKUP_SYSTEM}\n\n{question}",
                        "chosen": win_raw,
                        "rejected": h["raw"],
                    }) + "\n")
                with OUT_MK2_ONPOLICY_SFT.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "messages": [
                            {"role": "system", "content": WORKUP_SYSTEM},
                            {"role": "user", "content": question},
                            {"role": "assistant", "content": h["raw"]},
                            {"role": "user", "content": f"Attempt {h['attempt']} failed:\n{h['output'][:600]}\nAsk WHY it failed, work logically around it, and return the fixed 5-step JSON."},
                            {"role": "assistant", "content": win_raw},
                        ]
                    }) + "\n")

    clean_history = [{k: v for k, v in h.items() if k != "raw"} for h in history]
    return {
        "question": question,
        "model": model,
        "solved": solved,
        "attempts_used": len(history),
        "max_attempts": max_attempts,
        "workup": final_obj,
        "history": clean_history,
    }


def run_v9_workup_benchmark(ollama_base: str = "http://127.0.0.1:11434", model: str = "sciencebot-4b", max_retries: int = 3) -> Dict[str, Any]:
    """Grade a model on 8 held-out scenario physics workups with up to max_retries retries."""
    import re
    import requests
    from datetime import datetime, timezone
    from science_bot import _extract_json_obj, _run_experiment_code

    held_out: List[Tuple[str, str, float]] = [
        ("braking", "A 1500 kg car traveling at 108 km/h brakes uniformly to a stop over 60 m. Give a full scientific workup for braking force (N). Print ANSWER=<val> and PASS.", 11250.0),
        ("orbit", "A satellite is in a circular Earth orbit at 600 km altitude (R_earth=6371 km). Give a full workup for orbital speed (m/s). Print ANSWER=<val> and PASS.", 7557.8),
        ("calorimetry", "400 g of copper (c=385 J/kg/K) at 200 C is placed in 500 g of water (c=4184 J/kg/K) at 20 C. Find equilibrium temperature (C). Print ANSWER=<val> and PASS.", 32.31),
        ("torricelli", "Water drains from a 5.0 m deep open tank through a 2.0 cm diameter hole. Find ideal flow rate (L/s). Print ANSWER=<val> and PASS.", 3.111),
        ("rc_decay", "A 100 uF capacitor charged to 12 V discharges through a 10 kOhm resistor. Find time to reach 10% voltage (s). Print ANSWER=<val> and PASS.", 2.3026),
        ("doppler", "A 1000 Hz siren approaches a stationary listener at 34.3 m/s (c=343 m/s). Find observed frequency (Hz). Print ANSWER=<val> and PASS.", 1111.11),
        ("half_life", "An 80 mg isotope with half-life 5.0 days decays for 15.0 days. Find remaining mass (mg). Print ANSWER=<val> and PASS.", 10.0),
        ("pendulum", "A simple pendulum of length 245 cm swings at small amplitude (g=9.80665 m/s^2). Find period (s). Print ANSWER=<val> and PASS.", 3.1405),
    ]
    results: Dict[str, Any] = {}
    passed = 0
    for key, prompt, target in held_out:
        ok = False
        retries_used = 0
        detail = ""
        msgs = [{"role": "system", "content": WORKUP_SYSTEM}, {"role": "user", "content": prompt}]
        for attempt in range(max_retries + 1):
            try:
                r = requests.post(
                    f"{ollama_base.rstrip('/')}/api/chat",
                    json={"model": model, "messages": msgs, "stream": False, "think": True, "options": {"temperature": round(0.20 + 0.15 * attempt, 2), "num_predict": 2800}},
                    timeout=(15, 240),
                )
                r.raise_for_status()
                raw = str((r.json().get("message") or {}).get("content") or "")
                obj = _extract_json_obj(raw) or {}
                has_5 = all(str(obj.get(k) or "").strip() for k in ("variables_and_assumptions", "math_derivation", "experiment_code", "error_and_verdict", "workup_and_next_step"))
                exp = _run_experiment_code(str(obj.get("experiment_code") or ""), timeout_s=20)
                out = str(exp.get("output") or "")
                m = re.search(r"ANSWER\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", out)
                val = float(m.group(1)) if m else None
                rel_ok = (val is not None) and (abs(val - target) / max(1e-9, abs(target)) < 0.03)
                if exp.get("passed") and has_5 and rel_ok:
                    ok = True
                    detail = f"val={val} target={target} retries={retries_used}"
                    break
                detail = f"has_5={has_5} passed={exp.get('passed')} val={val} target={target} | {out[:160]}"
                if attempt < max_retries:
                    retries_used += 1
                    msgs.append({"role": "assistant", "content": raw})
                    msgs.append({"role": "user", "content": f"Attempt failed ({detail}). Fix units/equations/code and print ANSWER=<val> + PASS in the 5-step JSON."})
            except Exception as e:
                detail = str(e)[:150]
        if ok:
            passed += 1
        results[key] = {"passed": ok, "retries_used": retries_used, "detail": detail}

    payload = {"model": model, "score": passed, "total": len(held_out), "max_retries": max_retries, "results": results, "tested_at": datetime.now(timezone.utc).isoformat()}
    BENCH_FILE.parent.mkdir(parents=True, exist_ok=True)
    BENCH_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_equation_maze_benchmark(ollama_base: str = "http://127.0.0.1:11434", model: str = "sciencebot-4b", max_retries: int = 2) -> Dict[str, Any]:
    """Grade a model on choosing the right equation from a 3-choice Maze, solving in Python, and explaining from that angle."""
    import re
    import requests
    from datetime import datetime, timezone
    from science_bot import _extract_json_obj, _run_experiment_code

    maze_cases: List[Tuple[str, str, str, float]] = [
        (
            "braking_maze",
            "EQUATION MAZE: A 1400 kg car at 90 km/h stops in 50 m. Which equation fits best?\n"
            "A) F*dt = m*dv\nB) F*d = 0.5*m*v0^2\nC) F_d = 0.5*rho*Cd*A*v^2\n"
            "In `math_derivation` state `CHOICE=B` (or A/C) and why the others fail; in `experiment_code` solve for F (N) and print `ANSWER=<val>` + `PASS`; in `workup_and_next_step` explain from that physical angle.",
            "B",
            8750.0,
        ),
        (
            "orbit_maze",
            "EQUATION MAZE: A probe orbits Earth at 2000 km altitude (R_e=6371 km). Which equation fits best?\n"
            "A) v = sqrt(g*h)\nB) v = sqrt(G*M_e/(R_e+h))\nC) v = sqrt(2*G*M_e/(R_e+h))\n"
            "State `CHOICE=<letter>` and why the others fail; in `experiment_code` solve for v (m/s) and print `ANSWER=<val>` + `PASS`; explain from that physical angle.",
            "B",
            6900.49,
        ),
        (
            "outlier_maze",
            "EQUATION MAZE: 200 pressure readings cluster around 25 kPa with sigma=0.8 kPa, plus 12 spikes at 90 kPa. Which estimator recovers the background sigma best?\n"
            "A) np.std(x, ddof=1)\nB) 1.4826*median(|x - median(x)|)\nC) (max(x)-min(x))/4\n"
            "State `CHOICE=<letter>` and why the others fail; in `experiment_code` simulate 200 N(25,0.8) + 12 spikes at 90, compute the robust sigma, and print `ANSWER=<val>` + `PASS`; explain from breakdown-point robustness.",
            "B",
            0.8,
        ),
        (
            "stiff_ode_maze",
            "EQUATION MAZE: Simulate y' = -50*y, y(0)=1 with large step h=0.05 for 20 steps without blowing up. Which method fits best?\n"
            "A) Explicit Euler y_{n+1} = (1 - h*lam)*y_n\nB) Implicit Backward Euler y_{n+1} = y_n / (1 + h*lam)\nC) Unchecked midpoint rule\n"
            "State `CHOICE=<letter>` and why the others fail; in `experiment_code` run 20 steps and print `ANSWER=<final_y>` + `PASS`; explain from stability factor |G|<=1.",
            "B",
            0.0,
        ),
        (
            "confounder_maze",
            "EQUATION MAZE: Field data has X = 2*Z + noise and Y = 2*Z + noise (Z ~ N(0,1), N=250). Which test checks whether X directly causes Y?\n"
            "A) Raw Pearson r_XY\nB) Partial correlation r_XY|Z\nC) Unweighted Y ~ X\n"
            "State `CHOICE=<letter>` and why the others fail; in `experiment_code` simulate this DGP, compute r_XY|Z, and print `ANSWER=<r_partial>` + `PASS`; explain from conditional independence.",
            "B",
            0.0,
        ),
    ]
    results: Dict[str, Any] = {}
    passed = 0
    for key, prompt, expected_choice, target in maze_cases:
        ok = False
        detail = ""
        msgs = [{"role": "system", "content": WORKUP_SYSTEM}, {"role": "user", "content": prompt}]
        for attempt in range(max_retries + 1):
            try:
                r = requests.post(
                    f"{ollama_base.rstrip('/')}/api/chat",
                    json={"model": model, "messages": msgs, "stream": False, "think": True, "options": {"temperature": round(0.20 + 0.15 * attempt, 2), "num_predict": 2800}},
                    timeout=(15, 240),
                )
                r.raise_for_status()
                raw = str((r.json().get("message") or {}).get("content") or "")
                obj = _extract_json_obj(raw) or {}
                deriv = str(obj.get("math_derivation") or "").upper()
                choice_ok = f"CHOICE={expected_choice}" in deriv or f"CHOICE: {expected_choice}" in deriv
                exp = _run_experiment_code(str(obj.get("experiment_code") or ""), timeout_s=20)
                out = str(exp.get("output") or "")
                m = re.search(r"ANSWER\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", out)
                val = float(m.group(1)) if m else None
                tol = 0.35 if target in (0.0, 0.8) else 0.05 * abs(target)
                val_ok = (val is not None) and (abs(val - target) <= tol)
                if exp.get("passed") and choice_ok and val_ok:
                    ok = True
                    detail = f"choice={expected_choice} val={val} target={target} attempt={attempt+1}"
                    break
                detail = f"choice_ok={choice_ok} passed={exp.get('passed')} val={val} target={target}"
                if attempt < max_retries:
                    msgs.append({"role": "assistant", "content": raw})
                    msgs.append({"role": "user", "content": f"Attempt failed ({detail}). Fix choice/math/code and return 5-step JSON with CHOICE={expected_choice} and ANSWER=<val> + PASS."})
            except Exception as e:
                detail = str(e)[:150]
        if ok:
            passed += 1
        results[key] = {"passed": ok, "detail": detail}

    payload = {"model": model, "score": passed, "total": len(maze_cases), "results": results, "tested_at": datetime.now(timezone.utc).isoformat()}
    (OUT_DIR / "v9_maze_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_double_blind_physics_test(ollama_base: str = "http://127.0.0.1:11434", model: str = "sciencebot-4b") -> Dict[str, Any]:
    """Open-ended Double-Blind Physics Test: hand raw unlabeled observations with zero equation hints and inspect explanation."""
    import requests
    from datetime import datetime, timezone
    from science_bot import _extract_json_obj, _run_experiment_code

    blind_cases = [
        (
            "blind_mystery_law_A",
            "DOUBLE-BLIND FIELD OBSERVATION A (no equation hints given): An unknown physical system produced these (x, y) pairs:\n"
            "x = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]\n"
            "y = [19.62, 4.91, 2.18, 1.23, 0.78, 0.55, 0.31]\n"
            "Analyze the data from first principles using the 5-step Scientific Method: discover the governing scaling law, test competing hypotheses in Python (with residuals & negative control), and explain what physical law this could represent.",
        ),
        (
            "blind_mystery_null_B",
            "DOUBLE-BLIND FIELD OBSERVATION B (no hints given): Two sensors A and B logged 20 readings each under identical ambient conditions:\n"
            "A = [10.2, 9.8, 10.5, 9.7, 10.1, 10.4, 9.9, 10.0, 9.6, 10.3, 10.1, 9.8, 10.2, 9.9, 10.0, 10.4, 9.7, 10.1, 9.8, 10.2]\n"
            "B = [10.1, 10.3, 9.7, 10.0, 9.9, 10.2, 10.4, 9.8, 10.1, 9.6, 10.3, 10.0, 9.9, 10.2, 9.8, 10.1, 10.3, 9.7, 10.0, 10.1]\n"
            "Perform a complete open-ended 5-step Scientific Method workup: test whether A and B differ significantly, include a permutation control, and explain your conclusion.",
        ),
    ]
    out_cases: Dict[str, Any] = {}
    for key, prompt in blind_cases:
        try:
            r = requests.post(
                f"{ollama_base.rstrip('/')}/api/chat",
                json={"model": model, "messages": [{"role": "system", "content": WORKUP_SYSTEM}, {"role": "user", "content": prompt}], "stream": False, "think": True, "options": {"temperature": 0.25, "num_predict": 2800}},
                timeout=(15, 240),
            )
            r.raise_for_status()
            raw = str((r.json().get("message") or {}).get("content") or "")
            obj = _extract_json_obj(raw) or {}
            exp = _run_experiment_code(str(obj.get("experiment_code") or ""), timeout_s=20)
            out_cases[key] = {
                "experiment_passed": bool(exp.get("passed")),
                "experiment_output": str(exp.get("output") or "")[:500],
                "variables_and_assumptions": obj.get("variables_and_assumptions", ""),
                "math_derivation": obj.get("math_derivation", ""),
                "error_and_verdict": obj.get("error_and_verdict", ""),
                "workup_and_next_step": obj.get("workup_and_next_step", ""),
            }
        except Exception as e:
            out_cases[key] = {"error": str(e)[:160]}

    payload = {"model": model, "cases": out_cases, "tested_at": datetime.now(timezone.utc).isoformat()}
    (OUT_DIR / "v9_double_blind_eval.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_mk1_full_diagnostics(ollama_base: str = "http://127.0.0.1:11434", model: str = "sciencebot-4b", max_attempts: int = 3) -> Dict[str, Any]:
    """Comprehensive Mk1 diagnostic battery across Pitfalls, Chemistry, Field Data, Mazes, Workups & Double-Blind."""
    import re
    from datetime import datetime, timezone

    diag_cases: List[Tuple[str, str, str, float, float]] = [
        ("pitfalls", "raindrop_drag", "A spherical raindrop of radius 1.0 mm falls from 3000 m altitude. Find its impact speed (m/s). Print ANSWER=<val> and PASS.", 6.74, 0.25),
        ("pitfalls", "kelvin_t4", "A blackbody radiator heats from 50 C to 250 C. By what factor does radiated power increase? Print ANSWER=<val> and PASS.", 6.869, 0.05),
        ("pitfalls", "large_angle_pendulum", "A 2.0 m simple pendulum is released from 70 degrees. Find its oscillation period (s). Print ANSWER=<val> and PASS.", 3.124, 0.05),
        ("pitfalls", "look_elsewhere", "A blind scan over 1000 independent frequency bins finds one bin with local p=0.002. Compute trials-corrected global p-value. Print ANSWER=<val> and PASS.", 0.8649, 0.05),
        ("pitfalls", "cancellation", "Evaluate 1 - cos(x) for x = 3.0e-8 rad without catastrophic cancellation. Print ANSWER=<val> and PASS.", 4.5e-16, 0.05),
        ("pitfalls", "lomb_scargle", "Generate 300 random timestamps t in [0, 20] s with y = sin(2*pi*1.5*t) + 0.2*noise and recover frequency (Hz) with Lomb-Scargle. Print ANSWER=<val> and PASS.", 1.5, 0.08),
        ("chemistry", "gibbs_dg", "A reaction has dH = +60.0 kJ/mol and dS = +150.0 J/(mol*K) at 200 C. Compute dG (kJ/mol). Print ANSWER=<val> and PASS.", -10.9725, 0.05),
        ("chemistry", "arrhenius", "A reaction with Ea = 75.0 kJ/mol warms from 25 C to 55 C. Find k2/k1 ratio. Print ANSWER=<val> and PASS.", 15.89, 0.05),
        ("chemistry", "buffer_ph", "A buffer has 0.20 M weak acid (pKa=4.76) and 0.30 M conjugate base. Compute pH. Print ANSWER=<val> and PASS.", 4.9361, 0.03),
        ("chemistry", "nernst_cell", "An electrochemical cell has E0=1.10 V, n=2, T=50 C, Q=0.05. Find cell potential E (V). Print ANSWER=<val> and PASS.", 1.1417, 0.03),
        ("field_data", "dirty_mask", "Simulate 150 N(20, 1.5) readings mixed with 12 -999.0 sentinels and 3 NaNs; mask invalid rows and recover mean. Print ANSWER=<val> and PASS.", 20.0, 0.10),
        ("field_data", "confounder_r", "Simulate N=250 with Z~N(0,1), X=2*Z+0.7*noise1, Y=2*Z+0.7*noise2; compute partial correlation r_XY|Z. Print ANSWER=<val> and PASS.", 0.0, 0.25),
        ("field_data", "autocorr_neff", "Simulate AR(1) x_t = 0.75*x_{t-1} + eps_t for N=600 and compute effective sample size N_eff. Print ANSWER=<val> and PASS.", 85.7, 0.40),
        ("field_data", "mad_outliers", "Simulate 200 N(25, 0.9) readings plus 15 spikes at 80 kPa and recover sigma via 1.4826*MAD. Print ANSWER=<val> and PASS.", 0.9, 0.30),
    ]

    domain_stats: Dict[str, Dict[str, int]] = {}
    cases_out: Dict[str, Any] = {}
    total_passed = 0
    for dom, key, prompt, target, rel_tol in diag_cases:
        domain_stats.setdefault(dom, {"passed": 0, "total": 0})
        domain_stats[dom]["total"] += 1
        res = solve_with_retries(prompt, ollama_base=ollama_base, model=model, max_attempts=max_attempts, use_think=True)
        out = str((res.get("workup") or {}).get("experiment_output") or "")
        m = re.search(r"ANSWER\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", out)
        val = float(m.group(1)) if m else None
        if abs(target) < 1e-6:
            num_ok = (val is not None) and (abs(val - target) <= (rel_tol if target == 0.0 else rel_tol * abs(target)))
        else:
            num_ok = (val is not None) and (abs(val - target) / abs(target) <= rel_tol)
        ok = bool(res.get("solved")) and num_ok
        if ok:
            total_passed += 1
            domain_stats[dom]["passed"] += 1
        cases_out[key] = {
            "domain": dom,
            "passed": ok,
            "attempts_used": res.get("attempts_used"),
            "val": val,
            "target": target,
            "solved_code": bool(res.get("solved")),
        }

    payload = {
        "model": model,
        "score": total_passed,
        "total": len(diag_cases),
        "domain_breakdown": domain_stats,
        "cases": cases_out,
        "tested_at": datetime.now(timezone.utc).isoformat(),
    }
    (OUT_DIR / "mk1_diagnostics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        u = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:11434"
        m = sys.argv[3] if len(sys.argv) > 3 else "sciencebot-4b"
        print(json.dumps(run_v9_workup_benchmark(u, m), indent=2))
    elif len(sys.argv) > 1 and sys.argv[1] == "maze":
        u = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:11434"
        m = sys.argv[3] if len(sys.argv) > 3 else "sciencebot-4b"
        print(json.dumps(run_equation_maze_benchmark(u, m), indent=2))
    elif len(sys.argv) > 1 and sys.argv[1] == "blind":
        u = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:11434"
        m = sys.argv[3] if len(sys.argv) > 3 else "sciencebot-4b"
        print(json.dumps(run_double_blind_physics_test(u, m), indent=2))
    elif len(sys.argv) > 1 and sys.argv[1] == "diag":
        u = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:11434"
        m = sys.argv[3] if len(sys.argv) > 3 else "sciencebot-4b"
        print(json.dumps(run_mk1_full_diagnostics(u, m), indent=2))
    else:
        print(json.dumps(build_v9_lab_datasets(), indent=2))
