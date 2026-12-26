"""Build the Ground-Truth Execution-Verified RL (`GRPO` / `RLVR`) dataset for ScienceBot Mk4.

Combines:
1. All clean numeric `SciBench` university STEM textbook problems (Atkins Physical Chemistry,
   Thermodynamics, Structure of Matter / Nuclear, Quantum, Statistical Mechanics, Classical Mechanics,
   Halliday & Resnick Physics, Differential Equations, Calculus).
2. 500 parameterized exact-target problems targeting Mk3's real blind spots (flat-LambdaCDM Friedmann
   distances with c in km/s vs H0 in km/s/Mpc, Arrhenius/Nernst/Henderson-Hasselbalch/Gibbs sign checks,
   dirty JSON `None`-filtering, robust MAD, Kelvin T^4, large-angle elliptic pendulum, Look-Elsewhere).

Every prompt WITHHOLDS the target number—only the training reward function sees `target`!
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from scipy import integrate, special

BASE_DIR = Path(__file__).resolve().parent
SCIBENCH_DIR = BASE_DIR / "memory" / "scibench"
TRAIN_DIR = BASE_DIR / "memory" / "training"
OUT_RLVR = TRAIN_DIR / "mk4_grpo_rlvr_prompts.jsonl"

RLVR_SYSTEM = (
    "You are ScienceBot Experimental Physicist. Inside <think> (<160 words), check exact SI/cosmological units "
    "(e.g. c = 299792.458 km/s when H0 is in km/s/Mpc; T_K = T_C + 273.15), sign conventions, and governing laws. "
    "Then output ONLY valid JSON with keys: "
    '"variables_and_assumptions", "math_derivation", "experiment_code", "error_and_verdict", "workup_and_next_step". '
    "In `experiment_code`, compute the exact numerical value in Python (`numpy`/`scipy`), assert ONLY `np.isfinite(...)` "
    "(NEVER assert guessed numeric bounds!), and print `ANSWER=<val>` and `PASS`."
)


def _make_row(domain: str, user_text: str, target: float, rel_tol: float = 0.025, abs_tol: float = 1e-6) -> Dict[str, Any]:
    return {
        "domain": domain,
        "target": float(target),
        "rel_tol": float(rel_tol),
        "abs_tol": float(abs_tol),
        "prompt": [
            {"role": "system", "content": RLVR_SYSTEM},
            {"role": "user", "content": user_text},
        ],
    }


def _load_scibench_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    books = [
        "atkins.json", "chemmc.json", "thermo.json", "matter.json", "quan.json",
        "stat.json", "fund.json", "class.json", "diff.json", "calculus.json",
    ]
    seen_q: set[str] = set()
    for b in books:
        p = SCIBENCH_DIR / b
        if not p.exists():
            continue
        dom = f"scibench_{b.replace('.json', '')}"
        for item in json.loads(p.read_text(encoding="utf-8")):
            q = str(item.get("problem_text") or "").strip()
            u = str(item.get("unit") or "").strip()
            ans_s = str(item.get("answer_number") or "").strip()
            if len(q) < 20 or q in seen_q:
                continue
            try:
                val = float(ans_s)
                if not math.isfinite(val):
                    continue
            except Exception:
                continue
            seen_q.add(q)
            unit_clause = f" Express your final numerical `ANSWER` in `{u}`." if u else ""
            prompt_txt = f"{q}{unit_clause}\nSolve in Python (`numpy`/`scipy`) and print `ANSWER=<val>` and `PASS`."
            rows.append(_make_row(dom, prompt_txt, val, rel_tol=0.025, abs_tol=1e-5))
    return rows


def _build_blindspot_parametric_rows(rng: random.Random) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    c_kms = 299792.458
    r_gas = 8.314462618
    f_faraday = 96485.33212

    # 1. Flat-LambdaCDM Friedmann Angular-Diameter & Luminosity Distance (fixes c m/s vs km/s/Mpc + integral!)
    for _ in range(90):
        z = round(rng.uniform(0.08, 1.80), 3)
        h0 = round(rng.uniform(67.0, 73.5), 2)
        om = round(rng.uniform(0.27, 0.33), 3)
        ol = round(1.0 - om, 3)
        integ, _ = integrate.quad(lambda zp: 1.0 / math.sqrt(om * (1.0 + zp) ** 3 + ol), 0.0, z)
        dc_mpc = (c_kms / h0) * integ
        if rng.random() < 0.5:
            da_mpc = dc_mpc / (1.0 + z)
            q = (
                f"In a flat LambdaCDM universe with H0 = {h0} km/s/Mpc, Omega_m = {om}, and Omega_Lambda = {ol}, "
                f"compute the angular-diameter distance d_A(z) in Mpc at redshift z = {z}. Print `ANSWER=<val>` and `PASS`."
            )
            rows.append(_make_row("cosmology_friedmann_dA", q, da_mpc, rel_tol=0.015))
        else:
            dl_mpc = dc_mpc * (1.0 + z)
            q = (
                f"In a flat LambdaCDM universe with H0 = {h0} km/s/Mpc, Omega_m = {om}, and Omega_Lambda = {ol}, "
                f"compute the luminosity distance d_L(z) in Mpc at redshift z = {z}. Print `ANSWER=<val>` and `PASS`."
            )
            rows.append(_make_row("cosmology_friedmann_dL", q, dl_mpc, rel_tol=0.015))

    # 2. Physical Chemistry Sign & Kelvin Discipline (Arrhenius, Nernst, Buffer pH, Gibbs dG)
    for _ in range(35):
        ea_kj = round(rng.uniform(42.0, 110.0), 1)
        t1_c = rng.randint(15, 45)
        t2_c = t1_c + rng.randint(15, 55)
        t1_k, t2_k = t1_c + 273.15, t2_c + 273.15
        ratio = math.exp((ea_kj * 1000.0 / r_gas) * (1.0 / t1_k - 1.0 / t2_k))
        q = (
            f"A chemical reaction with activation energy Ea = {ea_kj} kJ/mol warms from {t1_c} C to {t2_c} C. "
            f"Compute the rate-constant ratio k2/k1. Print `ANSWER=<val>` and `PASS`."
        )
        rows.append(_make_row("chem_arrhenius", q, ratio, rel_tol=0.02))

    for _ in range(35):
        e0 = round(rng.uniform(0.75, 1.55), 3)
        n_el = rng.choice([1, 2, 3])
        t_c = rng.randint(20, 75)
        q_rxn = round(10 ** rng.uniform(-3.0, 2.0), 5)
        e_cell = e0 - (r_gas * (t_c + 273.15) / (n_el * f_faraday)) * math.log(q_rxn)
        q = (
            f"An electrochemical cell has standard potential E0 = {e0} V, n = {n_el} electrons transferred, "
            f"temperature T = {t_c} C, and reaction quotient Q = {q_rxn}. Compute cell potential E in V. Print `ANSWER=<val>` and `PASS`."
        )
        rows.append(_make_row("chem_nernst", q, e_cell, rel_tol=0.015))

    for _ in range(35):
        pka = round(rng.uniform(3.2, 9.4), 2)
        ha = round(rng.uniform(0.05, 0.60), 3)
        a_minus = round(rng.uniform(0.05, 0.60), 3)
        ph = pka + math.log10(a_minus / ha)
        q = (
            f"An aqueous buffer contains {ha} M weak acid (pKa = {pka}) and {a_minus} M conjugate base. "
            f"Compute the buffer pH via Henderson-Hasselbalch. Print `ANSWER=<val>` and `PASS`."
        )
        rows.append(_make_row("chem_buffer_ph", q, ph, rel_tol=0.015))

    for _ in range(35):
        dh_kj = round(rng.uniform(-120.0, 140.0), 1)
        ds_j = round(rng.uniform(-180.0, 220.0), 1)
        t_c = rng.randint(25, 350)
        dg_kj = dh_kj - (t_c + 273.15) * (ds_j / 1000.0)
        q = (
            f"A reaction has enthalpy change dH = {dh_kj} kJ/mol and entropy change dS = {ds_j} J/(mol*K) at {t_c} C. "
            f"Compute Gibbs free energy dG in kJ/mol. Print `ANSWER=<val>` and `PASS`."
        )
        rows.append(_make_row("chem_gibbs_dg", q, dg_kj, rel_tol=0.02, abs_tol=0.15))

    # 3. Physics Pitfalls (Kelvin T^4, Large-Angle Elliptic Pendulum, Look-Elsewhere, Stiff ODE, Cancellation)
    for _ in range(45):
        t1_c = rng.randint(20, 120)
        t2_c = rng.randint(180, 480)
        fac = ((t2_c + 273.15) / (t1_c + 273.15)) ** 4
        q = (
            f"A blackbody surface heats from {t1_c} C to {t2_c} C at constant area and emissivity. "
            f"By what factor P2/P1 does its Stefan-Boltzmann radiated power increase? Print `ANSWER=<val>` and `PASS`."
        )
        rows.append(_make_row("pitfall_kelvin_t4", q, fac, rel_tol=0.015))

    for _ in range(45):
        length_m = round(rng.uniform(0.8, 3.5), 2)
        deg = rng.randint(50, 85)
        k_mod = math.sin(math.radians(deg) / 2.0)
        period = 4.0 * math.sqrt(length_m / 9.80665) * float(special.ellipk(k_mod ** 2))
        q = (
            f"A simple pendulum of length L = {length_m} m is released from rest at large angle theta0 = {deg} degrees "
            f"(g = 9.80665 m/s^2). Compute its exact nonlinear oscillation period T in seconds using the complete elliptic integral K(sin^2(theta0/2)). Print `ANSWER=<val>` and `PASS`."
        )
        rows.append(_make_row("pitfall_elliptic_pendulum", q, period, rel_tol=0.015))

    for _ in range(45):
        n_trials = rng.choice([250, 500, 1000, 2000, 5000])
        p_loc = round(10 ** rng.uniform(-4.2, -2.2), 6)
        p_glob = 1.0 - (1.0 - p_loc) ** n_trials
        q = (
            f"A blind search across N = {n_trials} independent frequency bins finds a peak with local p-value p_local = {p_loc}. "
            f"Compute the exact Look-Elsewhere trials-corrected global p-value 1 - (1 - p_local)^N. Print `ANSWER=<val>` and `PASS`."
        )
        rows.append(_make_row("pitfall_look_elsewhere", q, p_glob, rel_tol=0.02))

    # 4. Dirty JSON `None` + Sentinel Filtering & Robust MAD (deterministic inline arrays so target is exact!)
    for _ in range(70):
        mu = round(rng.uniform(12.0, 85.0), 2)
        sig = round(rng.uniform(0.5, 2.5), 2)
        clean_vals = [round(rng.gauss(mu, sig), 4) for _ in range(24)]
        spikes = [round(mu + rng.choice([-1, 1]) * rng.uniform(50.0, 95.0), 2) for _ in range(3)]
        records = [{"v": x} for x in clean_vals] + [{"v": None}, {"v": -999.0}] + [{"v": s} for s in spikes]
        rng.shuffle(records)
        valid = sorted(x["v"] for x in records if x["v"] is not None and x["v"] > -900.0)
        med = valid[len(valid) // 2] if len(valid) % 2 == 1 else 0.5 * (valid[len(valid) // 2 - 1] + valid[len(valid) // 2])
        abs_dev = sorted(abs(x - med) for x in valid)
        mad = abs_dev[len(abs_dev) // 2] if len(abs_dev) % 2 == 1 else 0.5 * (abs_dev[len(abs_dev) // 2 - 1] + abs_dev[len(abs_dev) // 2])
        rob_sig = 1.4826 * mad
        q = (
            f"Given these sensor JSON records (containing `None` missing entries, `-999.0` error sentinels, and outlier spikes):\n"
            f"`records = {json.dumps(records)}`\n"
            f"Filter out `None` and `-999.0` sentinels first, then compute the outlier-resistant scale `1.4826 * median(|x - median(x)|)` on the remaining readings. Print `ANSWER=<val>` and `PASS`."
        )
        rows.append(_make_row("field_json_none_mad", q, rob_sig, rel_tol=0.02))

    # 5. Gravitational-Wave Dimensionless Ringdown Product G*M_f*f_1 / c^3 (fixes Mk3's missing G/c^3 unit factor!)
    for _ in range(65):
        mf_msun = round(rng.uniform(18.0, 140.0), 2)
        af = round(rng.uniform(0.15, 0.88), 3)
        # Echeverria (2,2,0) fit: M * omega_220 = 1 - 0.63*(1 - af)^0.3  (geometric units G=c=1)
        m_omega = 1.0 - 0.63 * ((1.0 - af) ** 0.3)
        g_si, c_si, msun_si = 6.67430e-11, 299792458.0, 1.98847e30
        f_hz = (m_omega * (c_si ** 3)) / (2.0 * math.pi * g_si * (mf_msun * msun_si))
        q = (
            f"A remnant Kerr black hole has source-frame final mass M_f = {mf_msun} M_sun (M_sun = 1.98847e30 kg) "
            f"and dimensionless spin a_f = {af}. Using the Echeverria fundamental (2,2,0) ringdown relation "
            f"`(G * M_f / c^3) * (2 * pi * f_220) = 1 - 0.63 * (1 - a_f)**0.3` with G = 6.67430e-11 and c = 299792458.0, "
            f"compute the physical ringdown frequency f_220 in Hz. Print `ANSWER=<val>` and `PASS`."
        )
        rows.append(_make_row("gw_kerr_ringdown_hz", q, f_hz, rel_tol=0.015))

    # 6. Formal Mathematical-Physics Invariants (Buckingham-Pi Nondimensionalization, Lyapunov Decay, Radiation Pressure)
    k_b = 1.380649e-23
    a_rad = 7.565733e-16
    for _ in range(25):
        m_kg = round(rng.uniform(0.8, 3.2), 2) * 1.98847e30
        r_km = round(rng.uniform(9.5, 250.0), 2)
        r_m = r_km * 1000.0
        g_si, c_si = 6.67430e-11, 299792458.0
        beta_gr = (g_si * m_kg) / (r_m * (c_si ** 2))
        q = (
            f"A compact star has mass M = {m_kg:.6e} kg and circumferential radius R = {r_km} km "
            f"(use G = 6.67430e-11 m^3/(kg*s^2), c = 299792458.0 m/s). Convert units cleanly and compute the "
            f"dimensionless Buckingham-Pi compactness parameter beta = G*M/(R*c^2). Print `ANSWER=<val>` and `PASS`."
        )
        rows.append(_make_row("physics_buckingham_compactness", q, beta_gr, rel_tol=0.015))

    for _ in range(25):
        t_k = rng.randint(4000, 35000)
        n_cm3 = round(rng.uniform(1e12, 1e16), 3)
        n_m3 = n_cm3 * 1e6
        pi_rad = ((a_rad * (t_k ** 4)) / 3.0) / (n_m3 * k_b * t_k)
        q = (
            f"A hot plasma has temperature T = {t_k} K and particle number density n = {n_cm3:.6e} cm^-3. "
            f"Compute the dimensionless radiation-to-gas pressure Buckingham-Pi ratio Pi_rad = (a_rad * T^4 / 3) / (n * k_B * T) "
            f"using a_rad = 7.565733e-16 J/(m^3*K^4) and k_B = 1.380649e-23 J/K (converting cm^-3 to m^-3 carefully). "
            f"Print `ANSWER=<val>` and `PASS`."
        )
        rows.append(_make_row("physics_pi_rad_gas_ratio", q, pi_rad, rel_tol=0.02))

    for _ in range(25):
        a_d = round(rng.uniform(0.4, 2.0), 2)
        b_c = round(rng.uniform(0.3, 1.5), 2)
        t_eval = round(rng.uniform(0.5, 2.5), 2)
        # Symmetric dissipative flow dx/dt = -a*x + b*y, dy/dt = -b*x - a*y => d(x^2+y^2)/dt = -2*a*(x^2+y^2)
        ratio_e = math.exp(-2.0 * a_d * t_eval)
        q = (
            f"Consider the coupled dissipative dynamical system dx/dt = -{a_d}*x + {b_c}*y, dy/dt = -{b_c}*x - {a_d}*y "
            f"with quadratic Lyapunov energy V(t) = x(t)^2 + y(t)^2 > 0. Analytically or via RK45 ODE integration from "
            f"(x0, y0) = (1.0, 0.5), compute the exact energy decay ratio V({t_eval}) / V(0). Print `ANSWER=<val>` and `PASS`."
        )
        rows.append(_make_row("physics_lyapunov_decay_ratio", q, ratio_e, rel_tol=0.015))

    return rows


def build_rlvr_dataset(seed: int = 42) -> Dict[str, Any]:
    rng = random.Random(seed)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    sb_rows = _load_scibench_rows()
    param_rows = _build_blindspot_parametric_rows(rng)
    all_rows = sb_rows + param_rows
    rng.shuffle(all_rows)

    with OUT_RLVR.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dom_counts = Counter(r["domain"] for r in all_rows)
    return {
        "rlvr_file": str(OUT_RLVR),
        "total_rlvr_prompts": len(all_rows),
        "scibench_university_prompts": len(sb_rows),
        "blindspot_parametric_prompts": len(param_rows),
        "domain_counts": dict(dom_counts.most_common()),
    }


def main() -> Dict[str, Any]:
    summary = build_rlvr_dataset()
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
