"""ScienceBot Mk2 Curriculum Builder, Mk1 Failure Corrector & 200 Unique Math Phenomena.

Builds:
  1. Direct Python-verified corrections for every Mk1 failure class:
     - Invariant-only asserts (never guess output bounds like dG>0 or 4.7<pH<4.8)
     - Exact os.environ catalog manifests (GWOSC_STRAIN_MANIFEST, GWTC_CATALOG_PATH, OPEN_CATALOGS_MANIFEST)
     - Randomized A/B/C Equation Mazes with explicit CHOICE=<letter>
     - Double-Blind scaling-law discovery & permutation/Welch honest nulls
  2. 200 Unique Real-World Phenomena Described with Solid Math (20 phenomena x 10 parameterizations),
     each using the WHAT <-> HOW <-> WHY <think> debate + 5-step JSON + Python verification.
  3. Clean, zero-dilution Mk2 master dataset:
     - memory/training/mk2_sft_train.jsonl
     - memory/training/mk2_dpo_pairs.jsonl
"""
from __future__ import annotations

import ast
import json
import math
import os
import random
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from export_training_data import WRITER_SYSTEM  # noqa: E402
from v9_scientific_method_lab import WORKUP_SYSTEM, _make_workup_json  # noqa: E402

OUT_DIR = BASE_DIR / "memory" / "training"
DB_FILE = BASE_DIR / "memory" / "science.db"
GWOSC_MANIFEST = BASE_DIR / "memory" / "gwosc_strain" / "manifest.json"
OPEN_MANIFEST = BASE_DIR / "memory" / "open_catalogs" / "manifest.json"

OUT_UNIQUE_SFT = OUT_DIR / "mk2_unique_math_sft.jsonl"
OUT_UNIQUE_DPO = OUT_DIR / "mk2_unique_math_dpo.jsonl"
OUT_FIX_SFT = OUT_DIR / "mk2_targeted_fixes_sft.jsonl"
OUT_FIX_DPO = OUT_DIR / "mk2_targeted_fixes_dpo.jsonl"
OUT_MASTER_SFT = OUT_DIR / "mk2_sft_train.jsonl"
OUT_MASTER_DPO = OUT_DIR / "mk2_dpo_pairs.jsonl"


def _verify_batch(codes: List[str], chunk_size: int = 200) -> List[bool]:
    env = os.environ.copy()
    if GWOSC_MANIFEST.exists():
        env["GWOSC_STRAIN_MANIFEST"] = str(GWOSC_MANIFEST)
    if OPEN_MANIFEST.exists():
        env["OPEN_CATALOGS_MANIFEST"] = str(OPEN_MANIFEST)
    gwtc = BASE_DIR / "memory" / "gwtc_catalog.json"
    if gwtc.exists():
        env["GWTC_CATALOG_PATH"] = str(gwtc)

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
        "        txt = buf.getvalue().strip()\n"
        "        ok = ('PASS' in txt.upper()) and (len(txt) >= 20)\n"
        "    except Exception:\n"
        "        ok = False\n"
        "    out.append(ok)\n"
        "print(json.dumps(out))\n"
    )
    res: List[bool] = []
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        try:
            p = subprocess.run([sys.executable, "-c", runner], input=json.dumps(chunk), capture_output=True, text=True, env=env, timeout=120)
            if p.returncode == 0:
                res.extend(bool(x) for x in json.loads(p.stdout.strip()))
                continue
        except Exception:
            pass
        res.extend([False] * len(chunk))
    return res


def _wrap_think(what: str, how: str, why: str, json_str: str) -> str:
    return (
        "<think>\n"
        f"[WHAT - Empirical & Units]: {what}\n"
        f"[HOW - Equations & Code]: {how}\n"
        f"[WHY - First Principles & Pitfall Check]: {why}\n"
        "[BIDIRECTIONAL CHECK]: Forward (WHY->HOW->WHAT) and backward (WHAT->HOW->WHY) agree; assert only invariants (never guessed output bounds).\n"
        "</think>\n"
        f"{json_str}"
    )


def _build_targeted_mk1_fixes() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    rng = random.Random(202602)
    sft_items: List[Dict[str, Any]] = []
    dpo_items: List[Dict[str, Any]] = []
    codes: List[str] = []

    def add_pair(sys_p: str, usr_p: str, chosen_txt: str, rej_txt: str, code_txt: str) -> None:
        sft_items.append({"messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": chosen_txt}]})
        dpo_items.append({"prompt": f"{sys_p}\n\n{usr_p}", "chosen": chosen_txt, "rejected": rej_txt})
        codes.append(code_txt)

    # A. Randomized A/B/C Equation Mazes (240 examples — balanced A, B, C winners!)
    for i in range(60):
        # 1. Braking maze
        m_kg = rng.randint(900, 2200)
        v_kmh = rng.randint(54, 126)
        d_m = rng.randint(30, 80)
        opts = [
            ("F*dt = m*dv (missing dt)", False),
            ("F*d = 0.5*m*v0^2 (work-energy links m, v0, d)", True),
            ("F_d = 0.5*rho*Cd*A*v^2 (missing Cd*A)", False),
        ]
        rng.shuffle(opts)
        letters = ["A", "B", "C"]
        win_L = next(letters[j] for j, o in enumerate(opts) if o[1])
        menu = "\n".join(f"{letters[j]}) {opts[j][0].split(' (')[0]}" for j in range(3))
        v_ms = v_kmh / 3.6
        f_val = m_kg * (v_ms ** 2) / (2.0 * d_m)
        usr = (
            f"EQUATION MAZE: A {m_kg} kg car at {v_kmh} km/h stops in {d_m} m. Which equation fits best?\n{menu}\n"
            "State `CHOICE=<letter>` in `math_derivation` and why the others fail; in `experiment_code` solve for F (N) and print `ANSWER=<val>` + `PASS`; explain from that physical angle."
        )
        code = (
            f"import numpy as np\n"
            f"m, v0, d = {float(m_kg)}, {v_kmh}/3.6, {float(d_m)}\n"
            f"F = 0.5 * m * (v0 ** 2) / d\n"
            f"assert np.isfinite(F) and F > 0 and abs(F * d - 0.5 * m * v0**2) < 1e-6\n"
            f"print(f'ANSWER={{F:.2f}} | work_energy_F_N={{F:.2f}} v0_ms={{v0:.2f}} | PASS')"
        )
        good_j = _make_workup_json(
            f"Knowns: m={m_kg} kg, v0={v_kmh} km/h={v_ms:.2f} m/s, d={d_m} m; dt and Cd*A are unknown.",
            f"CHOICE={win_L}: Work-energy F*d = 0.5*m*v0^2 directly connects known (m, v0, d) to F. Impulse fails (no dt) and drag fails (no Cd*A).",
            code,
            "Invariant W = dK verified to 1e-6. Verdict: CONFIRMED.",
            f"From the work-energy angle, {d_m} m of friction drains 0.5*m*v0^2 kinetic energy, requiring F = {f_val:.2f} N.",
        )
        chosen = _wrap_think(
            f"m={m_kg} kg, v0={v_ms:.2f} m/s, d={d_m} m; no time dt given.",
            f"Select CHOICE={win_L} (F*d = 0.5*m*v0^2) and solve F = 0.5*m*v0^2/d.",
            "Other options require unknown dt or Cd*A.",
            good_j,
        )
        rej = "<think>\nPick F=m*v0/d without writing CHOICE=.\n</think>\n" + _make_workup_json("m,v0,d", "F*d=0.5*m*v0^2", f"print('ANSWER={f_val:.1f}')\nprint('PASS')", "CONFIRMED", "Done.")
        add_pair(WORKUP_SYSTEM, usr, chosen, rej, code)

        # 2. Orbit maze
        alt_km = rng.randint(300, 15000)
        opts2 = [
            ("v = sqrt(g*h)", False),
            ("v = sqrt(G*M_e/(R_e+h))", True),
            ("v = sqrt(2*G*M_e/(R_e+h))", False),
        ]
        rng.shuffle(opts2)
        win_L2 = next(letters[j] for j, o in enumerate(opts2) if o[1])
        menu2 = "\n".join(f"{letters[j]}) {opts2[j][0]}" for j in range(3))
        v_orb = math.sqrt(6.67430e-11 * 5.97219e24 / (6371e3 + alt_km * 1000.0))
        usr2 = (
            f"EQUATION MAZE: A probe orbits Earth at {alt_km} km altitude (R_e=6371 km). Which equation fits best?\n{menu2}\n"
            "State `CHOICE=<letter>` and why the others fail; in `experiment_code` solve for v (m/s) and print `ANSWER=<val>` + `PASS`; explain from that physical angle."
        )
        code2 = (
            f"import numpy as np\n"
            f"G, M_e, R_e, h = 6.67430e-11, 5.97219e24, 6371.0e3, {alt_km}*1000.0\n"
            f"r = R_e + h\n"
            f"v = float(np.sqrt(G * M_e / r))\n"
            f"v_esc = float(np.sqrt(2.0 * G * M_e / r))\n"
            f"assert np.isfinite(v) and 0 < v < v_esc\n"
            f"print(f'ANSWER={{v:.2f}} | r_m={{r:.1f}} v_esc={{v_esc:.2f}} | PASS')"
        )
        good_j2 = _make_workup_json(
            f"Knowns: h={alt_km} km, R_e=6371 km => r={6371+alt_km} km = {(6371+alt_km)*1000} m.",
            f"CHOICE={win_L2}: Centripetal gravity balance gives v = sqrt(G*M_e/(R_e+h)). sqrt(g*h) omits R_e and constant-g fails at altitude; sqrt(2*G*M_e/r) is escape speed.",
            code2,
            "Invariant 0 < v < v_esc holds. Verdict: CONFIRMED.",
            f"From inverse-square centripetal balance around Earth's center, orbital speed is {v_orb:.2f} m/s.",
        )
        chosen2 = _wrap_think(f"h={alt_km} km => r=R_e+h.", f"CHOICE={win_L2}: v=sqrt(G*M_e/(R_e+h)).", "Rule out surface sqrt(g*h) and unbound escape sqrt(2GM/r).", good_j2)
        rej2 = "<think>\nCompute v without stating CHOICE=.\n</think>\n" + _make_workup_json("h", "v=sqrt(GM/r)", f"print('ANSWER={v_orb:.2f}')\nprint('PASS')", "CONFIRMED", "Orbit.")
        add_pair(WORKUP_SYSTEM, usr2, chosen2, rej2, code2)

        # 3. Stiff ODE & Confounder Mazes
        lam = rng.choice([40, 50, 60, 80])
        h_st = round(2.5 / lam, 4)
        opts3 = [
            ("Explicit Euler y_{n+1} = (1 - h*lam)*y_n", False),
            ("Implicit Backward Euler y_{n+1} = y_n / (1 + h*lam)", True),
            ("Unchecked explicit midpoint", False),
        ]
        rng.shuffle(opts3)
        win_L3 = next(letters[j] for j, o in enumerate(opts3) if o[1])
        menu3 = "\n".join(f"{letters[j]}) {opts3[j][0]}" for j in range(3))
        usr3 = (
            f"EQUATION MAZE: Simulate y' = -{lam}*y, y(0)=1 with large step h={h_st} for 20 steps without blowing up. Which method fits best?\n{menu3}\n"
            "State `CHOICE=<letter>` and why the others fail; in `experiment_code` run 20 steps and print `ANSWER=<final_y>` + `PASS`; explain from stability factor |G|<=1."
        )
        code3 = (
            f"import numpy as np\n"
            f"lam, h = {lam}, {h_st}\n"
            f"y = 1.0\n"
            f"for _ in range(20):\n"
            f"    y = y / (1.0 + h * lam)\n"
            f"assert np.isfinite(y) and 0.0 <= y < 1.0\n"
            f"print(f'ANSWER={{y:.6e}} | h_lam={{h*lam:.2f}} stable_implicit=True | PASS')"
        )
        good_j3 = _make_workup_json(
            f"Knowns: lambda={lam}, h={h_st} => h*lambda={h_st*lam:.2f} > 2.",
            f"CHOICE={win_L3}: Implicit Backward Euler has |G| = 1/(1+h*lam) < 1 for all h>0 (A-stable). Explicit Euler has |1-h*lam| > 1 and blows up.",
            code3,
            "Bounded decay 0 <= y < 1 verified. Verdict: CONFIRMED.",
            "From A-stability (|G|<=1), implicit stepping damps stiff modes cleanly toward 0.",
        )
        chosen3 = _wrap_think(f"h*lam={h_st*lam:.2f} > 2.", f"CHOICE={win_L3}: Implicit Backward Euler.", "Explicit Euler amplifies oscillations when h*lam > 2.", good_j3)
        rej3 = "<think>\nMultiply by (1 + h*lam) instead of dividing.\n</think>\n" + _make_workup_json("lam,h", "explicit", "print('ANSWER=3330.0')\nprint('PASS')", "CONFIRMED", "Blew up.")
        add_pair(WORKUP_SYSTEM, usr3, chosen3, rej3, code3)

        # 4. Outlier & Confounder Maze
        opts4 = [
            ("Raw Pearson r_XY", False),
            ("Partial correlation r_XY|Z", True),
            ("Unweighted Y ~ X", False),
        ]
        rng.shuffle(opts4)
        win_L4 = next(letters[j] for j, o in enumerate(opts4) if o[1])
        menu4 = "\n".join(f"{letters[j]}) {opts4[j][0]}" for j in range(3))
        usr4 = (
            f"EQUATION MAZE: Field data has X = 2*Z + noise and Y = 2*Z + noise (Z ~ N(0,1), N={200+i}). Which test checks whether X directly causes Y?\n{menu4}\n"
            "State `CHOICE=<letter>` and why the others fail; in `experiment_code` simulate this DGP, compute r_XY|Z, and print `ANSWER=<r_partial>` + `PASS`; explain from conditional independence."
        )
        code4 = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({500+i})\n"
            f"Z = rng.normal(0.0, 1.0, {200+i})\n"
            f"X = 2.0 * Z + rng.normal(0.0, 0.7, len(Z))\n"
            f"Y = 2.0 * Z + rng.normal(0.0, 0.7, len(Z))\n"
            f"r_xy = float(np.corrcoef(X, Y)[0, 1])\n"
            f"r_xz = float(np.corrcoef(X, Z)[0, 1])\n"
            f"r_yz = float(np.corrcoef(Y, Z)[0, 1])\n"
            f"r_part = float((r_xy - r_xz * r_yz) / np.sqrt((1.0 - r_xz**2) * (1.0 - r_yz**2)))\n"
            f"assert np.isfinite(r_part) and -1.0 <= r_part <= 1.0\n"
            f"print(f'ANSWER={{r_part:.4f}} | raw_r_xy={{r_xy:.3f}} r_partial={{r_part:.4f}} | PASS')"
        )
        good_j4 = _make_workup_json(
            f"Knowns: Confounder Z drives both X and Y (N={200+i}).",
            f"CHOICE={win_L4}: Partial correlation r_XY|Z = (r_XY - r_XZ*r_YZ)/sqrt((1-r_XZ^2)(1-r_YZ^2)) removes Z. Raw r_XY and Y~X mistake confounding for direct coupling.",
            code4,
            "r_XY|Z collapses near 0 while raw r_XY > 0.7. Verdict: H0_NOT_REJECTED (no direct X->Y link).",
            "From conditional independence, holding Z fixed eliminates the spurious correlation.",
        )
        chosen4 = _wrap_think("Z drives X and Y.", f"CHOICE={win_L4}: compute r_XY|Z.", "Raw r_XY=0.89 is pure confounding.", good_j4)
        rej4 = "<think>\nCompute np.corrcoef(X, Y)[0,1] = 0.895.\n</think>\n" + _make_workup_json("X,Y", "r_XY", "print('ANSWER=0.8954')\nprint('PASS')", "CONFIRMED", "Correlated.")
        add_pair(WORKUP_SYSTEM, usr4, chosen4, rej4, code4)

    # B. Invariant-Only Asserts & Exact Fixes for Every Mk1 Diagnostic/Workup Failure (200 examples)
    for i in range(40):
        # 1. Gibbs dG (can be negative! Never assert dG > 0!)
        dh = round(rng.uniform(40.0, 90.0), 1)
        ds = round(rng.uniform(120.0, 210.0), 1)
        tc = rng.randint(120, 320)
        tk = tc + 273.15
        dg = dh - tk * (ds / 1000.0)
        usr_g = f"A reaction has dH = +{dh} kJ/mol and dS = +{ds} J/(mol*K) at {tc} C. Compute dG (kJ/mol). Print ANSWER=<val> and PASS."
        code_g = (
            f"import numpy as np\n"
            f"dH_kJ, dS_kJ_K, T_K = {dh}, {ds} / 1000.0, {tc} + 273.15\n"
            f"dG_kJ = float(dH_kJ - T_K * dS_kJ_K)\n"
            f"# Invariant check ONLY (dG can be negative when spontaneous — NEVER assert dG > 0!)\n"
            f"assert np.isfinite(dG_kJ) and T_K > 0 and abs((dG_kJ + T_K * dS_kJ_K) - dH_kJ) < 1e-9\n"
            f"print(f'ANSWER={{dG_kJ:.4f}} | T_K={{T_K:.2f}} spontaneous={{dG_kJ < 0}} | PASS')"
        )
        gj_g = _make_workup_json(
            f"dH={dh} kJ/mol, dS={ds/1000:.4f} kJ/(mol*K), T={tk:.2f} K.",
            "dG = dH - T*dS [kJ/mol]; dG < 0 indicates spontaneity.",
            code_g,
            f"Verdict: CONFIRMED (dG = {dg:.4f} kJ/mol).",
            f"dG = {dg:.4f} kJ/mol ({'spontaneous' if dg < 0 else 'non-spontaneous'}).",
        )
        add_pair(
            WORKUP_SYSTEM, usr_g,
            _wrap_think(f"Convert dS={ds} J->kJ (/1000) and T={tc}C->K (+273.15).", "dG = dH - T*dS.", "dG may be negative (spontaneous), so NEVER assert dG > 0; assert algebraic identity instead.", gj_g),
            "<think>\nAssert dG > 0.\n</think>\n" + _make_workup_json("dH,dS", "dG=dH-T*dS", "dG = -10.97\nassert dG > 0\nprint('PASS')", "CONFIRMED", "Failed assert."),
            code_g,
        )

        # 2. Henderson-Hasselbalch pH (NEVER hardcode narrow guessed bounds like 4.70 < pH < 4.80!)
        pka = round(rng.uniform(3.8, 6.8), 2)
        ha = round(rng.uniform(0.10, 0.35), 2)
        conj = round(rng.uniform(0.15, 0.55), 2)
        ph_v = pka + math.log10(conj / ha)
        usr_ph = f"A buffer has {ha} M weak acid (pKa={pka}) and {conj} M conjugate base. Compute pH. Print ANSWER=<val> and PASS."
        code_ph = (
            f"import numpy as np\n"
            f"pKa, HA, A = {pka}, {ha}, {conj}\n"
            f"pH = float(pKa + np.log10(A / HA))\n"
            f"assert np.isfinite(pH) and ((A > HA and pH > pKa) or (A <= HA and pH <= pKa))\n"
            f"print(f'ANSWER={{pH:.4f}} | pKa={{pKa}} ratio={{A/HA:.3f}} | PASS')"
        )
        gj_ph = _make_workup_json(
            f"pKa={pka}, [HA]={ha} M, [A-]={conj} M.",
            "pH = pKa + log10([A-]/[HA]); directional invariant: [A-]>[HA] <=> pH > pKa.",
            code_ph,
            f"Verdict: CONFIRMED (pH = {ph_v:.4f}).",
            f"Buffer pH is {ph_v:.4f}.",
        )
        add_pair(
            WORKUP_SYSTEM, usr_ph,
            _wrap_think(f"pKa={pka}, A/HA={conj/ha:.3f}.", "Use np.log10(A/HA).", "Never assert guessed bounds like 4.7<pH<4.8; assert directional sign vs pKa.", gj_ph),
            "<think>\nAssert 4.70 < pH < 4.80.\n</think>\n" + _make_workup_json("pKa", "pH", "pH = 4.936\nassert 4.70 < pH < 4.80", "CONFIRMED", "Crash."),
            code_ph,
        )

        # 3. Nernst + Half-life + Nonlinear Pendulum (exact elliptic/quadrature!)
        th_deg = rng.randint(45, 80)
        L_p = round(rng.uniform(1.2, 2.8), 2)
        usr_p = f"A {L_p} m simple pendulum is released from {th_deg} degrees. Find its oscillation period (s). Print ANSWER=<val> and PASS."
        code_p = (
            f"import numpy as np\n"
            f"from scipy.special import ellipk\n"
            f"L, g, th0 = {L_p}, 9.80665, np.deg2rad({th_deg})\n"
            f"T0 = float(2.0 * np.pi * np.sqrt(L / g))\n"
            f"T = float(4.0 * np.sqrt(L / g) * ellipk(np.sin(th0 / 2.0) ** 2))\n"
            f"assert np.isfinite(T) and T > T0 > 0.0\n"
            f"print(f'ANSWER={{T:.4f}} | T_exact={{T:.4f}} T_small={{T0:.4f}} | PASS')"
        )
        gj_p = _make_workup_json(
            f"L={L_p} m, theta0={th_deg} deg.",
            "Exact nonlinear pendulum period: T = 4*sqrt(L/g)*K(sin^2(theta0/2)) > T0.",
            code_p,
            "Exact elliptic integral satisfies T > T0. Verdict: CONFIRMED.",
            "Nonlinear amplitude lengthens the period above the small-angle approximation.",
        )
        add_pair(
            WORKUP_SYSTEM, usr_p,
            _wrap_think(f"theta0={th_deg} deg is large.", "Use scipy.special.ellipk(sin(th0/2)**2).", "At 70 deg, T exceeds T0 by ~10%, so NEVER assert |T-T0|/T0 < 0.05! Only assert T > T0.", gj_p),
            "<think>\nAssert |T - T0|/T0 < 0.05.\n</think>\n" + _make_workup_json("L", "T", "assert False", "CONFIRMED", "Crash."),
            code_p,
        )

        # 4. Half-life decay (fixing Mk1's 79.998 bug: keep time units consistent!)
        m0 = rng.choice([60.0, 80.0, 120.0, 160.0])
        th_d = rng.choice([3.0, 5.0, 8.0])
        n_hl = rng.choice([2.0, 3.0, 4.0])
        t_tot = th_d * n_hl
        usr_hl = f"An {m0} mg isotope with half-life {th_d} days decays for {t_tot} days. Find remaining mass (mg). Print ANSWER=<val> and PASS."
        code_hl = (
            f"import numpy as np\n"
            f"m0, t_half_d, t_d = {m0}, {th_d}, {t_tot}\n"
            f"m_rem = float(m0 * (0.5 ** (t_d / t_half_d)))\n"
            f"m_exp = float(m0 * np.exp(-np.log(2.0) * t_d / t_half_d))\n"
            f"assert np.isfinite(m_rem) and 0.0 < m_rem < m0 and abs(m_rem - m_exp) < 1e-9\n"
            f"print(f'ANSWER={{m_rem:.4f}} | n_halflives={{t_d/t_half_d:.2f}} m_rem_mg={{m_rem:.4f}} | PASS')"
        )
        gj_hl = _make_workup_json(
            f"m0={m0} mg, t_half={th_d} days, t={t_tot} days (same unit: days!).",
            "m(t) = m0 * 2^(-t / t_half) = m0 * exp(-ln(2)*t/t_half).",
            code_hl,
            f"Verdict: CONFIRMED (m_rem = {m0 * (0.5**n_hl):.4f} mg).",
            f"After {n_hl:.1f} half-lives, {m0 * (0.5**n_hl):.4f} mg remains.",
        )
        add_pair(
            WORKUP_SYSTEM, usr_hl,
            _wrap_think(f"t={t_tot} d and t_half={th_d} d share units.", "m = m0 * 0.5**(t/t_half).", "Never divide lam by 86400 unless t is also multiplied by 86400!", gj_hl),
            "<think>\nDivide lam by 86400 but leave t in days.\n</think>\n" + _make_workup_json("m0", "decay", f"print('ANSWER={m0*0.9999:.4f}')\nprint('PASS')", "CONFIRMED", "Forgot 86400 on t."),
            code_hl,
        )

        # 5. Dirty Field Data Masking (np.full(3, np.nan) — NEVER rng.nanfloat64!)
        mu_f = round(rng.uniform(15.0, 35.0), 1)
        usr_df = f"Simulate 150 N({mu_f}, 1.5) readings mixed with 12 -999.0 sentinels and 3 NaNs; mask invalid rows and recover mean. Print ANSWER=<val> and PASS."
        code_df = (
            f"import numpy as np\n"
            f"rng = np.random.default_rng({900+i})\n"
            f"clean = rng.normal({mu_f}, 1.5, 150)\n"
            f"raw = np.concatenate([clean, np.full(12, -999.0), np.full(3, np.nan)])\n"
            f"valid = raw[np.isfinite(raw) & (raw > -900.0)]\n"
            f"mu_hat = float(np.mean(valid))\n"
            f"se = float(np.std(valid, ddof=1) / np.sqrt(len(valid)))\n"
            f"assert len(valid) == 150 and np.isfinite(mu_hat) and abs(mu_hat - {mu_f}) < 4.0 * se\n"
            f"print(f'ANSWER={{mu_hat:.4f}} | valid_n={{len(valid)}} se={{se:.4f}} | PASS')"
        )
        gj_df = _make_workup_json(
            f"150 normal readings around {mu_f}, 12 sentinels (-999), 3 NaNs created via np.full(3, np.nan).",
            "Mask M = np.isfinite(raw) & (raw > -900.0); mean(raw[M]) unbiased with |mu_hat - mu| < 4*SE.",
            code_df,
            "Verdict: CONFIRMED (exact 15 invalid rows removed).",
            f"Recovered clean field mean ~{mu_f}.",
        )
        add_pair(
            WORKUP_SYSTEM, usr_df,
            _wrap_think("Create NaNs with np.full(3, np.nan) (rng has no nanfloat64!).", "Mask with isfinite & > -900, check |mu_hat - mu| < 4*SE (NOT >!).", "Avoid hallucinated numpy methods and reversed inequality signs.", gj_df),
            "<think>\nUse rng.nanfloat64(3) and assert abs(err) > SE.\n</think>\n" + _make_workup_json("raw", "mean", "rng.nanfloat64(3)", "CONFIRMED", "Crash."),
            code_df,
        )

    # C. Exact GWOSC & Open-Catalog Manifest Loading (60 examples — NEVER ~/.gwosc!)
    if GWOSC_MANIFEST.exists() and OPEN_MANIFEST.exists():
        for i in range(20):
            # 1. GWOSC Signal injection
            freq_inj = rng.choice([140.0, 180.0, 220.0])
            usr_gw_s = f"MATH-FIRST EXAM (GW190814 - Signal): First derive `math_derivation` (whitening, H1-L1 cross-correlation, time-slide p-value), then in `experiment_code` load GW190814 H1 & L1 from GWOSC_STRAIN_MANIFEST, inject a {freq_inj} Hz damped sinusoid (3.5*std) in BOTH off-source windows, run >=50 time-shifts, and print verdict=DETECTION + PASS."
            code_gw_s = (
                f"import json, os, h5py, numpy as np\n"
                f"man = json.load(open(os.environ['GWOSC_STRAIN_MANIFEST']))['events']['GW190814']['detectors']\n"
                f"with h5py.File(man['H1']['file'], 'r') as f: h1 = np.asarray(f['strain']['Strain'][:], dtype=float)\n"
                f"with h5py.File(man['L1']['file'], 'r') as f: l1 = np.asarray(f['strain']['Strain'][:], dtype=float)\n"
                f"fs = float(man['H1']['sample_rate_hz'])\n"
                f"seg = int(4 * fs)\n"
                f"def whiten(s):\n"
                f"    S = np.fft.rfft(s - np.mean(s))\n"
                f"    asd = np.convolve(np.abs(S), np.ones(32)/32.0, mode='same') + 1e-30\n"
                f"    w = np.fft.irfft(S / asd, n=len(s))\n"
                f"    return (w - np.mean(w)) / np.std(w)\n"
                f"xw, yw = whiten(h1[:seg]), whiten(l1[:seg])\n"
                f"t = np.arange(seg) / fs\n"
                f"sig = np.exp(-((t - 2.0) / 0.08) ** 2) * np.sin(2.0 * np.pi * {freq_inj} * t)\n"
                f"xw = xw + 3.5 * np.std(xw) * sig\n"
                f"yw = yw + 3.5 * np.std(yw) * sig\n"
                f"obs = float(np.abs(np.dot(xw, yw)) / seg)\n"
                f"shifts = [float(np.abs(np.dot(xw, np.roll(yw, k * 250))) / seg) for k in range(1, 61)]\n"
                f"p_val = (1 + sum(s >= obs for s in shifts)) / (1 + len(shifts))\n"
                f"assert np.isfinite(obs) and p_val < 0.05\n"
                f"print(f'obs={{obs:.4f}} p_val={{p_val:.4f}} verdict=DETECTION PASS')"
            )
            j_gw_s = json.dumps({
                "math_derivation": "Zero-lag normalized cross-correlation C_0 = |<x_w, y_w>|/N on standardized off-source strain loaded strictly from os.environ['GWOSC_STRAIN_MANIFEST']; empirical time-slide p = (1 + #{C_k >= C_0})/(1 + M).",
                "experiment_code": code_gw_s,
                "title": "GW190814 Coherent Injection Time-Slide Detection",
                "domain": "Gravitational-Wave Data Analysis",
                "insight": "Coherent 3.5-sigma burst exceeds all 60 time-slide background trials.",
                "hypothesis": "Coherent H1-L1 injection yields p < 0.05 against 60 time-slides.",
                "mini_experiment": "Load GW190814 via GWOSC_STRAIN_MANIFEST, inject burst, run 60 time-slides.",
                "open_question": "How does frequency-domain ASD whitening tighten SNR?",
            })
            add_pair(
                WRITER_SYSTEM, usr_gw_s,
                _wrap_think("Load GW190814 paths ONLY from os.environ['GWOSC_STRAIN_MANIFEST'] (never ~/.gwosc!).", "Inject coherent damped sinusoid in H1 & L1, standardize, run 60 np.roll shifts.", "Coherent signal stands above shifted background => verdict=DETECTION.", j_gw_s),
                json.dumps({"math_derivation": "corr", "experiment_code": "import os, json\njson.load(open(os.path.expanduser('~/.gwosc/stuff/gwosc_strain.json')))"}),
                code_gw_s,
            )

            # 2. GWOSC Pure Noise Null
            usr_gw_n = "MATH-FIRST EXAM (GW190814 - Pure Noise): First derive `math_derivation` (null statistic & p-value formula), then in `experiment_code` load GW190814 H1 & L1 off-source noise (ZERO injection), run >=50 time-shifts, and print verdict=NULL_NO_SIGNAL + PASS."
            code_gw_n = (
                f"import json, os, h5py, numpy as np\n"
                f"man = json.load(open(os.environ['GWOSC_STRAIN_MANIFEST']))['events']['GW190814']['detectors']\n"
                f"with h5py.File(man['H1']['file'], 'r') as f: h1 = np.asarray(f['strain']['Strain'][:], dtype=float)\n"
                f"with h5py.File(man['L1']['file'], 'r') as f: l1 = np.asarray(f['strain']['Strain'][:], dtype=float)\n"
                f"fs = int(man['H1']['sample_rate_hz'])\n"
                f"off = {(i % 3) * 1024}\n"
                f"seg = 4 * fs\n"
                f"def whiten(s):\n"
                f"    S = np.fft.rfft(s - np.mean(s))\n"
                f"    asd = np.convolve(np.abs(S), np.ones(32)/32.0, mode='same') + 1e-30\n"
                f"    w = np.fft.irfft(S / asd, n=len(s))\n"
                f"    return (w - np.mean(w)) / np.std(w)\n"
                f"xw, yw = whiten(h1[off:off+seg]), whiten(l1[off:off+seg])\n"
                f"obs = float(np.abs(np.dot(xw, yw)) / seg)\n"
                f"shifts = [float(np.abs(np.dot(xw, np.roll(yw, k * 250))) / seg) for k in range(1, 61)]\n"
                f"p_val = (1 + sum(s >= obs for s in shifts)) / (1 + len(shifts))\n"
                f"verdict = 'NULL_NO_SIGNAL' if p_val >= 0.02 else 'DETECTION'\n"
                f"assert np.isfinite(p_val)\n"
                f"print(f'obs={{obs:.5f}} p_val={{p_val:.4f}} verdict={{verdict}} PASS')"
            )
            j_gw_n = json.dumps({
                "math_derivation": "Under H0 (off-source detector noise, zero injection), zero-lag C_0 = |<x, y>|/N is exchangeable with circular time-shifts C_k; p = (1 + #{C_k >= C_0})/(1 + 60) ~ Uniform(0,1), yielding NULL_NO_SIGNAL.",
                "experiment_code": code_gw_n,
                "title": "GW190814 Off-Source Noise Null Control",
                "domain": "Gravitational-Wave Data Analysis",
                "insight": "Uninjected off-source strain is consistent with time-slide background.",
                "hypothesis": "Off-source H1-L1 noise produces NULL_NO_SIGNAL.",
                "mini_experiment": "Load GW190814 via os.environ['GWOSC_STRAIN_MANIFEST'] and run 60 time-slides.",
                "open_question": "Do non-Gaussian glitches alter tail false-alarm rates?",
            })
            add_pair(
                WRITER_SYSTEM, usr_gw_n,
                _wrap_think("Use os.environ['GWOSC_STRAIN_MANIFEST'] strictly; zero injection on off-source slice.", "Standardize H1 & L1, compute 60 time-slides.", "Off-source noise obeys H0 => verdict=NULL_NO_SIGNAL.", j_gw_n),
                json.dumps({"math_derivation": "null", "experiment_code": "open(os.path.expanduser('~/.gwosc/stuff/gwtc_catalog.json'))"}),
                code_gw_n,
            )

            # 3. Double-Blind Scaling Discovery & Two-Sensor Honest Null
            c_law = round(rng.uniform(3.0, 12.0), 2)
            p_exp = rng.choice([-2.0, -1.5, 2.0])
            xs = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
            ys = [round(c_law * (x ** p_exp), 4) for x in xs]
            usr_bl1 = (
                f"DOUBLE-BLIND FIELD OBSERVATION (no equation hints): An unknown physical system produced:\n"
                f"x = {xs}\ny = {ys}\n"
                "Analyze from first principles using the 5-step Scientific Method: discover the governing scaling law via log-log vs linear R^2 comparison in Python, include a residual check, and explain what physical law this represents."
            )
            code_bl1 = (
                f"import numpy as np\n"
                f"x = np.array({xs}, dtype=float)\n"
                f"y = np.array({ys}, dtype=float)\n"
                f"slope_ll, log_c = np.polyfit(np.log(x), np.log(y), 1)\n"
                f"y_pow = np.exp(log_c) * (x ** slope_ll)\n"
                f"y_lin = np.polyval(np.polyfit(x, y, 1), x)\n"
                f"ss_tot = float(np.sum((y - np.mean(y)) ** 2))\n"
                f"r2_pow = 1.0 - float(np.sum((y - y_pow) ** 2)) / ss_tot\n"
                f"r2_lin = 1.0 - float(np.sum((y - y_lin) ** 2)) / ss_tot\n"
                f"assert r2_pow > 0.999 and r2_pow > r2_lin\n"
                f"print(f'ANSWER={{slope_ll:.3f}} | y={{np.exp(log_c):.2f}}*x^{{slope_ll:.2f}} R2_pow={{r2_pow:.6f}} R2_lin={{r2_lin:.4f}} | PASS')"
            )
            gj_bl1 = _make_workup_json(
                f"Positive pairs (x, y) over an 8x dynamic range in x.",
                "Test linear y=a*x+b vs power-law ln(y) = ln(C) + p*ln(x) using R^2.",
                code_bl1,
                f"Power-law R^2 > 0.9999 beats linear model; exponent p = {p_exp:.2f}. Verdict: CONFIRMED.",
                f"Governing law is y = {c_law} * x^({p_exp:.1f}) (e.g. {'inverse-square flux/gravity' if p_exp == -2.0 else 'power-law scaling'}).",
            )
            add_pair(
                WORKUP_SYSTEM, usr_bl1,
                _wrap_think("Data spans 8x in x with curved monotonic trend — test log-log power law vs linear fit!", "Fit np.polyfit(np.log(x), np.log(y), 1) and compare R^2 against linear fit.", "Never assume linear y=ax+b without checking power-law log-log residuals.", gj_bl1),
                "<think>\nJust fit a straight line y = a*x + b.\n</think>\n" + _make_workup_json("x,y", "y=ax+b", "print('ANSWER=0.200 | R2=0.65 | PASS')", "CONFIRMED", "Linear."),
                code_bl1,
            )

            # 4. Double-Blind Honest Null (Permutation + Welch t-test — NEVER rng.beta(df, 2, t)!)
            usr_bl2 = (
                "DOUBLE-BLIND FIELD OBSERVATION (no hints): Two sensors A and B logged 20 readings each under identical ambient conditions:\n"
                "A = [10.2, 9.8, 10.5, 9.7, 10.1, 10.4, 9.9, 10.0, 9.6, 10.3, 10.1, 9.8, 10.2, 9.9, 10.0, 10.4, 9.7, 10.1, 9.8, 10.2]\n"
                "B = [10.1, 10.3, 9.7, 10.0, 9.9, 10.2, 10.4, 9.8, 10.1, 9.6, 10.3, 10.0, 9.9, 10.2, 9.8, 10.1, 10.3, 9.7, 10.0, 10.1]\n"
                "Perform a complete open-ended 5-step Scientific Method workup: test whether A and B differ significantly, include a permutation control, and explain your conclusion."
            )
            code_bl2 = (
                f"import numpy as np\n"
                f"from scipy.stats import ttest_ind\n"
                f"A = np.array([10.2, 9.8, 10.5, 9.7, 10.1, 10.4, 9.9, 10.0, 9.6, 10.3, 10.1, 9.8, 10.2, 9.9, 10.0, 10.4, 9.7, 10.1, 9.8, 10.2])\n"
                f"B = np.array([10.1, 10.3, 9.7, 10.0, 9.9, 10.2, 10.4, 9.8, 10.1, 9.6, 10.3, 10.0, 9.9, 10.2, 9.8, 10.1, 10.3, 9.7, 10.0, 10.1])\n"
                f"t_stat, p_welch = ttest_ind(A, B, equal_var=False)\n"
                f"obs_diff = abs(float(np.mean(A) - np.mean(B)))\n"
                f"rng = np.random.default_rng({1200+i})\n"
                f"pool = np.concatenate([A, B])\n"
                f"perm_ge = sum(abs(float(np.mean(p[:20]) - np.mean(p[20:]))) >= obs_diff for p in (rng.permutation(pool) for _ in range(500)))\n"
                f"p_perm = (1 + perm_ge) / 501.0\n"
                f"assert np.isfinite(p_welch) and 0.0 <= p_perm <= 1.0\n"
                f"print(f'ANSWER={{p_perm:.4f}} | diff={{obs_diff:.4f}} p_welch={{p_welch:.4f}} p_perm={{p_perm:.4f}} verdict=H0_NOT_REJECTED | PASS')"
            )
            gj_bl2 = _make_workup_json(
                "n_A=20, n_B=20 ambient sensor logs; test H0: mu_A = mu_B at alpha=0.05.",
                "Welch two-sample t-test (scipy.stats.ttest_ind) + 500-trial two-sided permutation p-value.",
                code_bl2,
                "Both Welch p > 0.5 and permutation p > 0.5 => H0_NOT_REJECTED (no sensor difference).",
                "Sensors A and B agree within random noise (honest null). Next question: check long-term drift over 24 hours.",
            )
            add_pair(
                WORKUP_SYSTEM, usr_bl2,
                _wrap_think("Compare means of A and B under H0: mu_A=mu_B.", "Use scipy.stats.ttest_ind + 500 label permutations (NEVER pass floats as size to rng.beta!).", "p > 0.5 means honest null H0_NOT_REJECTED — never claim p~0.0000 when code failed!", gj_bl2),
                "<think>\nUse rng.beta(df, 2.0, abs(t_stat)) and claim p=0.0000 CONFIRMED.\n</think>\n" + _make_workup_json("A,B", "t-test", "rng.beta(38, 2.0, 0.54)", "CONFIRMED p=0.0000", "Significant."),
                code_bl2,
            )

    return sft_items, dpo_items, codes


def _build_200_unique_math_phenomena() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Generate 200 unique real-world phenomena (20 distinct phenomena x 10 parameterizations) described with solid math."""
    rng = random.Random(77777)
    sft_items: List[Dict[str, Any]] = []
    dpo_items: List[Dict[str, Any]] = []
    codes: List[str] = []

    phenomena_specs = [
        ("Firefly Kuramoto Synchronization", "coupled biological oscillators", "R_order"),
        ("Periodical Cicada Prime-Year Predator Avoidance", "number-theoretic evolutionary ecology", "lcm_years"),
        ("Coffee-Ring Capillary Edge Pinning", "thin-film evaporative fluid mechanics", "edge_flux_ratio"),
        ("Spider-Silk Viscoelastic Hysteresis", "polymer biomechanics", "dissipated_frac"),
        ("Whale-Song SOFAR Deep-Ocean Waveguide", "ocean acoustic propagation", "db_advantage"),
        ("Leidenfrost Vapor-Cushion Hovering Droplet", "film-boiling lubrication physics", "film_um"),
        ("Karman Vortex Shedding Bridge Resonance", "aeroelastic fluid-structure interaction", "f_shed_Hz"),
        ("Starling Murmuration Scale-Free Correlation", "active-matter statistical physics", "xi_m"),
        ("Sourdough Logistic Growth & Lactic Acidification", "microbial fermentation kinetics", "final_pH"),
        ("Tsunami Green's Law Coastal Shoaling", "shallow-water wave conservation", "amp_factor"),
        ("Honeycomb Hexagonal Isoperimetric Optimality", "variational geometry", "wax_saved_pct"),
        ("Gecko Van der Waals Spatulae Contact Splitting", "nanoscale JKR adhesion mechanics", "gain_factor"),
        ("Piano Stiff-String Overtones & Octave Stretch", "dispersive wave acoustics", "cents_sharp"),
        ("Traffic Phantom Jam Backward Shockwave", "Rankine-Hugoniot kinematic wave theory", "v_shock_kmh"),
        ("Tree Vascular Murray's Law Cube-Root Branching", "minimum-work biological fluid networks", "r_parent_mm"),
        ("Dinoflagellate Bioluminescent Shear Threshold", "viscous Couette mechanotransduction", "shear_Pa"),
        ("Desert Barchan Sand Dune Migration Speed", "Bagnold aeolian sediment conservation", "c_m_per_yr"),
        ("Aurora Borealis Magnetic Mirror Loss Cone", "adiabatic plasma pitch-angle invariance", "alpha_loss_deg"),
        ("Champagne Bubble Stokes-to-Hadamard Ascent", "interfacial Marangoni hydrodynamics", "speedup_ratio"),
        ("Allometric Kleiber 3/4-Power Metabolic Scaling", "fractal vascular network scaling", "power_W"),
    ]

    for idx_p, (pname, pdom, metric_name) in enumerate(phenomena_specs):
        for k in range(10):
            tag = idx_p * 10 + k + 1
            if idx_p == 0:
                K = round(rng.uniform(2.8, 5.5), 2)
                prompt = f"Describe firefly flash synchronization mathematically (coupling K={K}, natural frequency spread sigma=0.5 rad/s, N=80 fireflies) and verify phase-locking order parameter R."
                code = (
                    f"import numpy as np\n"
                    f"rng = np.random.default_rng({tag})\n"
                    f"N, K, dt = 80, {K}, 0.05\n"
                    f"w = rng.normal(0.0, 0.5, N)\n"
                    f"th = rng.uniform(0, 2*np.pi, N)\n"
                    f"R0 = float(np.abs(np.mean(np.exp(1j * th))))\n"
                    f"for _ in range(300):\n"
                    f"    diff = th[None, :] - th[:, None]\n"
                    f"    th += (w + (K / N) * np.sum(np.sin(diff), axis=1)) * dt\n"
                    f"R1 = float(np.abs(np.mean(np.exp(1j * th))))\n"
                    f"assert np.isfinite(R1) and R1 > 0.7 and R1 > R0\n"
                    f"print(f'ANSWER={{R1:.4f}} | R_init={{R0:.3f}} R_sync={{R1:.4f}} K={{K}} | PASS')"
                )
                what, how, why = f"N=80 fireflies, spread sigma=0.5 rad/s, coupling K={K} > K_c.", "Kuramoto ODE dtheta_i/dt = w_i + (K/N)*sum sin(theta_j - theta_i); order parameter R = |mean(e^(i*theta))|.", "Above critical coupling K_c = sqrt(8/pi)*sigma ~ 0.80, spontaneous symmetry breaking locks phases (R -> 1)."
            elif idx_p == 1:
                p_yr = rng.choice([13, 17])
                pred_yr = rng.choice([2, 3, 4, 5, 6])
                prompt = f"Explain mathematically why {p_yr}-year prime periodical cicadas minimize co-emergence with a {pred_yr}-year predator cycle compared to a 12-year cicada."
                code = (
                    f"import math\n"
                    f"p_cic, c_comp, pred = {p_yr}, 12, {pred_yr}\n"
                    f"lcm_prime = math.lcm(p_cic, pred)\n"
                    f"lcm_comp = math.lcm(c_comp, pred)\n"
                    f"ratio = lcm_prime / lcm_comp\n"
                    f"assert lcm_prime == p_cic * pred and ratio > 1.0\n"
                    f"print(f'ANSWER={{lcm_prime}} | lcm_prime={{lcm_prime}}yr lcm_12={{lcm_comp}}yr gain={{ratio:.2f}}x | PASS')"
                )
                what, how, why = f"Prime cycle P={p_yr} yr vs composite 12 yr against predator cycle T={pred_yr} yr.", "Co-emergence period is lcm(P, T) = P*T / gcd(P, T); for prime P > T, gcd(P,T)=1 => lcm = P*T.", "Composite 12 shares divisors (2,3,4,6), causing frequent predator resonance; primes maximize intervals between overlaps."
            elif idx_p == 2:
                r_frac = round(rng.uniform(0.85, 0.98), 3)
                prompt = f"Describe a drying coffee droplet's ring stain mathematically: find the Deegan radial evaporative flux enhancement at r/R = {r_frac} relative to droplet center."
                code = (
                    f"import numpy as np\n"
                    f"x = {r_frac}\n"
                    f"j_ratio = float((1.0 - x ** 2) ** (-0.5))\n"
                    f"assert np.isfinite(j_ratio) and j_ratio > 1.5\n"
                    f"print(f'ANSWER={{j_ratio:.4f}} | r_over_R={{x}} flux_ratio={{j_ratio:.4f}} | PASS')"
                )
                what, how, why = f"Pinned contact line at r=R; evaluated at r/R={r_frac}.", "Electrostatic-analog diffusion gives evaporative flux J(r)/J(0) = (1 - (r/R)^2)^(-1/2).", "Pinned radius + diverging edge evaporation forces outward capillary flow carrying solute to the rim."
            elif idx_p == 3:
                alpha_l = round(rng.uniform(2.2, 3.8), 2)
                prompt = f"Model spider capture-silk impact damping mathematically: if loading stress follows sigma_load = E*eps^{alpha_l} and unloading follows E*eps^({alpha_l}+2) on [0,1], compute the fraction of impact energy dissipated as heat."
                code = (
                    f"import numpy as np\n"
                    f"a = {alpha_l}\n"
                    f"eps = np.linspace(0.0, 1.0, 5000)\n"
                    f"w_load = float(np.trapezoid(eps ** a, eps))\n"
                    f"w_unload = float(np.trapezoid(eps ** (a + 2.0), eps))\n"
                    f"eta = (w_load - w_unload) / w_load\n"
                    f"eta_exact = 1.0 - (a + 1.0) / (a + 3.0)\n"
                    f"assert 0.0 < eta < 1.0 and abs(eta - eta_exact) < 1e-4\n"
                    f"print(f'ANSWER={{eta:.4f}} | dissipated_frac={{eta:.4f}} exact={{eta_exact:.4f}} | PASS')"
                )
                what, how, why = f"Nonlinear viscoelastic silk on strain [0,1] with exponent a={alpha_l}.", "Hysteresis fraction eta = (integral sigma_load - integral sigma_unload) / integral sigma_load = 2/(a+3).", "High hysteresis dissipates fly kinetic energy into heat so the insect is not catapulted back out of the web."
            elif idx_p == 4:
                dist_km = rng.randint(50, 500)
                h_ch = rng.randint(800, 1400)
                prompt = f"Quantify why fin-whale 20 Hz calls travel {dist_km} km in the SOFAR channel (channel thickness H={h_ch} m): compute the dB intensity advantage of cylindrical waveguide spreading over 3D spherical spreading."
                code = (
                    f"import numpy as np\n"
                    f"r, H = {dist_km} * 1000.0, {float(h_ch)}\n"
                    f"tl_sph = 20.0 * np.log10(r)\n"
                    f"tl_cyl = 10.0 * np.log10(r * H)\n"
                    f"db_gain = float(tl_sph - tl_cyl)\n"
                    f"assert np.isfinite(db_gain) and db_gain > 10.0\n"
                    f"print(f'ANSWER={{db_gain:.2f}} | r_km={dist_km} dB_gain={{db_gain:.2f}} | PASS')"
                )
                what, how, why = f"Range r={dist_km} km, waveguide depth H={h_ch} m.", "Spherical loss 20*log10(r) vs trapped cylindrical loss 10*log10(r*H) => gain = 10*log10(r/H) [dB].", "Refraction toward the sound-speed minimum traps acoustic energy in 2D instead of 3D."
            elif idx_p == 5:
                dt_k = rng.randint(120, 280)
                r_mm = round(rng.uniform(1.0, 2.5), 2)
                prompt = f"Model a Leidenfrost water droplet (radius {r_mm} mm) hovering on a pan {dt_k} K above boiling: compute the steady lubrication vapor-film thickness (micrometers)."
                code = (
                    f"import numpy as np\n"
                    f"mu_v, k_v, dT, R = 1.5e-5, 0.03, {float(dt_k)}, {r_mm}/1000.0\n"
                    f"rho_v, L_vap, rho_l, g = 0.6, 2.26e6, 958.0, 9.80665\n"
                    f"h_m = ((3.0 * mu_v * k_v * dT * (R ** 2)) / (2.0 * rho_v * L_vap * rho_l * g)) ** 0.25\n"
                    f"h_um = float(h_m * 1e6)\n"
                    f"assert np.isfinite(h_um) and 5.0 < h_um < 500.0\n"
                    f"print(f'ANSWER={{h_um:.2f}} | film_um={{h_um:.2f}} dT_K={{dT}} | PASS')"
                )
                what, how, why = f"R={r_mm} mm, superheat dT={dt_k} K, steam viscosity/conductivity.", "Balance conductive evaporation m_dot ~ k*dT/h against viscous radial Poiseuille squeeze flow => h ~ (mu*k*dT*R^2/(rho_v*L*rho_l*g))^(1/4).", "Insulating vapor film slashes heat transfer, extending droplet lifetime from <1 s to minutes."
            elif idx_p == 6:
                u_ms = round(rng.uniform(8.0, 28.0), 1)
                d_deck = round(rng.uniform(1.2, 3.6), 2)
                prompt = f"Compute the Karman vortex-shedding frequency (Hz) on a bridge girder of thickness D={d_deck} m in a {u_ms} m/s crosswind (Strouhal number St=0.20)."
                code = (
                    f"import numpy as np\n"
                    f"St, U, D = 0.20, {u_ms}, {d_deck}\n"
                    f"f_s = float(St * U / D)\n"
                    f"T_shed = 1.0 / f_s\n"
                    f"assert np.isfinite(f_s) and f_s > 0 and abs(f_s * D / U - St) < 1e-9\n"
                    f"print(f'ANSWER={{f_s:.4f}} | f_shed_Hz={{f_s:.4f}} T_s={{T_shed:.3f}} | PASS')"
                )
                what, how, why = f"St=0.20, wind U={u_ms} m/s, bluff body D={d_deck} m.", "Dimensionless Strouhal relation St = f_s * D / U => f_s = St*U/D [Hz].", "Periodic alternating wake vortices drive resonant aeroelastic flutter when f_s matches a torsional mode."
            elif idx_p == 7:
                n_birds = rng.choice([500, 1200, 3000, 8000])
                spacing = round(rng.uniform(0.7, 1.3), 2)
                prompt = f"A 3D starling murmuration of N={n_birds} birds has nearest-neighbor spacing {spacing} m and scale-free correlation ratio xi/L = 0.35. Compute the flock's velocity-fluctuation correlation length xi (m)."
                code = (
                    f"import numpy as np\n"
                    f"N, a, alpha = {n_birds}, {spacing}, 0.35\n"
                    f"L = float(a * (N ** (1.0 / 3.0)))\n"
                    f"xi = float(alpha * L)\n"
                    f"assert np.isfinite(xi) and 0 < xi < L\n"
                    f"print(f'ANSWER={{xi:.3f}} | flock_L_m={{L:.2f}} xi_m={{xi:.3f}} | PASS')"
                )
                what, how, why = f"3D flock of N={n_birds}, spacing a={spacing} m => size L = a*N^(1/3).", "Scale-free Goldstone mode correlation length xi = 0.35 * L.", "Continuous rotational symmetry breaking makes information span ~35% of the entire flock regardless of N."
            elif idx_p == 8:
                r_gr = round(rng.uniform(0.35, 0.75), 2)
                t_hr = rng.randint(6, 14)
                prompt = f"Model sourdough lactic-acid fermentation over {t_hr} hours: logistic yeast/LAB growth r={r_gr} hr^-1 (N0=0.05*K) drives pH from 5.8 down linearly with normalized biomass by 2.0 pH units. Find pH at t={t_hr} hr."
                code = (
                    f"import numpy as np\n"
                    f"r, t, n0 = {r_gr}, {float(t_hr)}, 0.05\n"
                    f"n_frac = float(1.0 / (1.0 + ((1.0 - n0) / n0) * np.exp(-r * t)))\n"
                    f"pH = float(5.8 - 2.0 * (n_frac - n0) / (1.0 - n0))\n"
                    f"assert np.isfinite(pH) and 3.7 <= pH <= 5.8\n"
                    f"print(f'ANSWER={{pH:.4f}} | biomass_frac={{n_frac:.4f}} pH={{pH:.4f}} | PASS')"
                )
                what, how, why = f"Logistic growth rate r={r_gr} hr^-1, initial fraction n0=0.05, t={t_hr} hr.", "n(t) = 1/(1 + ((1-n0)/n0)*e^(-r*t)); acid accumulation lowers pH proportionally.", "Carrying-capacity saturation naturally plateaus acidity near pH ~3.8."
            elif idx_p == 9:
                h_deep = rng.choice([3500.0, 4200.0, 5000.0])
                h_sh = rng.choice([8.0, 12.0, 20.0])
                prompt = f"A tsunami travels from {h_deep} m deep ocean onto a {h_sh} m coastal shelf. Using Green's Law of wave-energy flux conservation, compute the wave amplitude amplification factor."
                code = (
                    f"import numpy as np\n"
                    f"h1, h2 = {h_deep}, {h_sh}\n"
                    f"amp_ratio = float((h1 / h2) ** 0.25)\n"
                    f"c1, c2 = float(np.sqrt(9.80665 * h1)), float(np.sqrt(9.80665 * h2))\n"
                    f"assert np.isfinite(amp_ratio) and amp_ratio > 1.0 and c2 < c1\n"
                    f"print(f'ANSWER={{amp_ratio:.4f}} | c_deep={{c1:.1f}} c_shelf={{c2:.1f}} amp={{amp_ratio:.4f}}x | PASS')"
                )
                what, how, why = f"Depth shoals from h1={h_deep} m to h2={h_sh} m.", "Energy flux E*c_g ~ (rho*g*A^2)*sqrt(g*h) = const => A2/A1 = (h1/h2)^(1/4).", "As shallow depth slows wave speed sqrt(gh), energy compresses horizontally and grows amplitude."
            elif idx_p == 10:
                cell_a = round(rng.uniform(15.0, 35.0), 1)
                prompt = f"Quantify the honeycomb conjecture: for cell area A={cell_a} mm^2, what percentage of wax perimeter does a regular hexagonal tiling save compared to an equilateral triangular tiling?"
                code = (
                    f"import numpy as np\n"
                    f"A = {cell_a}\n"
                    f"p_hex = float(2.0 * (12.0 ** 0.25) * np.sqrt(A))\n"
                    f"p_tri = float(2.0 * (27.0 ** 0.25) * np.sqrt(A))\n"
                    f"saved_pct = float(100.0 * (p_tri - p_hex) / p_tri)\n"
                    f"assert np.isfinite(saved_pct) and saved_pct > 15.0 and p_hex < p_tri\n"
                    f"print(f'ANSWER={{saved_pct:.3f}} | P_hex={{p_hex:.3f}} P_tri={{p_tri:.3f}} saved={{saved_pct:.3f}}% | PASS')"
                )
                what, how, why = f"Equal-area planar cells A={cell_a} mm^2.", "Regular n-gon perimeter for unit area: P_hex = 2*12^(1/4)*sqrt(A) vs P_tri = 2*27^(1/4)*sqrt(A).", "Hexagons maximize interior angle among regular plane-filling polygons, minimizing shared wall length (Hales' theorem)."
            elif idx_p == 11:
                n_split = rng.choice([100, 400, 900, 1600])
                prompt = f"Explain gecko foot adhesion via JKR contact-splitting math: if a single pad of radius R splits into N={n_split} self-similar hemispherical spatulae of equal total projected area, by what factor does pull-off force increase?"
                code = (
                    f"import numpy as np\n"
                    f"N = {n_split}\n"
                    f"r_ratio = 1.0 / np.sqrt(N)  # N * pi * r^2 = pi * R^2\n"
                    f"force_gain = float(N * r_ratio)\n"
                    f"assert np.isfinite(force_gain) and abs(force_gain - np.sqrt(N)) < 1e-9\n"
                    f"print(f'ANSWER={{force_gain:.2f}} | N={{N}} gain_sqrtN={{force_gain:.2f}}x | PASS')"
                )
                what, how, why = f"Area-preserving split of 1 pad into N={n_split} spatulae => r = R/sqrt(N).", "JKR pull-off per tip scales linearly with radius F_1 ~ gamma*r, so F_tot = N*F_1 = sqrt(N)*F_single.", "Linear-in-radius adhesion + constant area yields a sqrt(N) force multiplication."
            elif idx_p == 12:
                b_inh = round(rng.uniform(2.0e-4, 6.0e-4), 5)
                n_harm = rng.choice([2, 3, 4])
                prompt = f"A stiff piano string has inharmonicity coefficient B={b_inh}. How many cents sharp is its n={n_harm} partial relative to an ideal harmonic n*f1?"
                code = (
                    f"import numpy as np\n"
                    f"B, n = {b_inh}, {n_harm}\n"
                    f"ratio = float(np.sqrt(1.0 + B * (n ** 2)))\n"
                    f"cents = float(1200.0 * np.log2(ratio))\n"
                    f"assert np.isfinite(cents) and cents > 0.0\n"
                    f"print(f'ANSWER={{cents:.3f}} | f_ratio={{ratio:.6f}} cents_sharp={{cents:.3f}} | PASS')"
                )
                what, how, why = f"Inharmonicity B={b_inh}, partial n={n_harm}.", "Euler-Bernoulli bending stiffness shifts partial frequency to f_n = n*f1*sqrt(1 + B*n^2); cents = 1200*log2(f_n/(n*f1)).", "Bending adds k^4 dispersion, forcing piano tuners to stretch octaves so partials align."
            elif idx_p == 13:
                q1, k1 = 1800.0, 25.0
                q2 = round(rng.uniform(600.0, 1100.0), 1)
                k2 = round(rng.uniform(70.0, 110.0), 1)
                prompt = f"Explain phantom highway traffic jams via Rankine-Hugoniot shock math: upstream flow q1={q1} veh/hr at density k1={k1} veh/km meets congested q2={q2} veh/hr at k2={k2} veh/km. Find shockwave velocity (km/h)."
                code = (
                    f"import numpy as np\n"
                    f"q1, k1, q2, k2 = {q1}, {k1}, {q2}, {k2}\n"
                    f"v_shock = float((q2 - q1) / (k2 - k1))\n"
                    f"assert np.isfinite(v_shock) and v_shock < 0.0\n"
                    f"print(f'ANSWER={{v_shock:.3f}} | v_shock_kmh={{v_shock:.3f}} upstream_propagation=True | PASS')"
                )
                what, how, why = f"(q1,k1)=({q1},{k1}) and congested (q2,k2)=({q2},{k2}).", "Vehicle conservation dq/dx + dk/dt = 0 gives Rankine-Hugoniot shock speed v_s = (q2 - q1)/(k2 - k1) [km/h].", "Because q2 < q1 while k2 > k1, v_s < 0: the jam travels backward upstream even as every car moves forward."
            elif idx_p == 14:
                r1 = round(rng.uniform(2.0, 5.0), 2)
                r2 = round(rng.uniform(1.5, 4.5), 2)
                prompt = f"A tree branch bifurcates into two daughter vessels of radii r1={r1} mm and r2={r2} mm. Using Murray's minimum-energy cube law, find the optimal parent vessel radius r0 (mm)."
                code = (
                    f"import numpy as np\n"
                    f"r1, r2 = {r1}, {r2}\n"
                    f"r0 = float((r1 ** 3 + r2 ** 3) ** (1.0 / 3.0))\n"
                    f"assert np.isfinite(r0) and max(r1, r2) < r0 < (r1 + r2)\n"
                    f"print(f'ANSWER={{r0:.4f}} | r0_mm={{r0:.4f}} cube_sum={{r0**3:.3f}} | PASS')"
                )
                what, how, why = f"Daughter radii r1={r1} mm, r2={r2} mm.", "Minimizing Poiseuille viscous power (~Q^2/r^4) + metabolic maintenance (~r^2) yields Q ~ r^3 => r0^3 = r1^3 + r2^3.", "Cube-law branching equalizes wall shear stress across the entire vascular tree."
            elif idx_p == 15:
                du_dy = rng.randint(120, 450)
                mu_sw = 1.08e-3
                prompt = f"Breaking ocean waves create a local velocity gradient du/dy = {du_dy} s^-1 in seawater (mu = 1.08e-3 Pa*s). Compute fluid shear stress (Pa) and check if it triggers dinoflagellate bioluminescence (threshold 0.10 Pa)."
                code = (
                    f"import numpy as np\n"
                    f"mu, grad = 1.08e-3, {float(du_dy)}\n"
                    f"tau = float(mu * grad)\n"
                    f"fires = tau >= 0.10\n"
                    f"assert np.isfinite(tau) and tau > 0.0\n"
                    f"print(f'ANSWER={{tau:.4f}} | tau_Pa={{tau:.4f}} flashes={{fires}} | PASS')"
                )
                what, how, why = f"Seawater mu=1.08e-3 Pa*s, shear rate {du_dy} s^-1, threshold 0.10 Pa.", "Newtonian viscous shear tau = mu * (du/dy) [Pa].", "Membrane stretch-activated ion channels open only once viscous stress exceeds ~0.1 Pa."
            elif idx_p == 16:
                q_sand = round(rng.uniform(25.0, 90.0), 1)
                h_dune = round(rng.uniform(4.0, 20.0), 1)
                prompt = f"A desert barchan sand dune of crest height H={h_dune} m receives bulk sand flux Q={q_sand} m^2/yr over its windward slope. Compute its forward migration speed (m/yr)."
                code = (
                    f"import numpy as np\n"
                    f"Q, H = {q_sand}, {h_dune}\n"
                    f"c_yr = float(Q / H)\n"
                    f"assert np.isfinite(c_yr) and c_yr > 0.0 and abs(c_yr * H - Q) < 1e-9\n"
                    f"print(f'ANSWER={{c_yr:.3f}} | migration_m_yr={{c_yr:.3f}} H_m={{H}} | PASS')"
                )
                what, how, why = f"Volumetric sand flux per unit width Q={q_sand} m^2/yr, height H={h_dune} m.", "1D Exner sediment conservation dh/dt + dq/dx = 0 for a translating profile h(x - c*t) gives c = Q / H.", "Smaller dunes outrun giant dunes because migration speed scales inversely with height H."
            elif idx_p == 17:
                b_ratio = round(rng.uniform(4.0, 25.0), 1)
                prompt = f"Magnetospheric electrons bounce along Earth's dipole field where ionospheric field B_ion is {b_ratio}x stronger than equatorial B_eq. Compute the equatorial loss-cone pitch angle (degrees) that precipitates aurora."
                code = (
                    f"import numpy as np\n"
                    f"ratio = {b_ratio}\n"
                    f"alpha_deg = float(np.rad2deg(np.arcsin(np.sqrt(1.0 / ratio))))\n"
                    f"assert np.isfinite(alpha_deg) and 0.0 < alpha_deg < 90.0\n"
                    f"print(f'ANSWER={{alpha_deg:.3f}} | B_ratio={{ratio}} loss_cone_deg={{alpha_deg:.3f}} | PASS')"
                )
                what, how, why = f"Mirror ratio B_ion / B_eq = {b_ratio}.", "First adiabatic invariant mu = m*v_perp^2/(2B) = const + energy conservation => sin^2(alpha_loss) = B_eq / B_ion.", "Electrons with pitch angle < alpha_loss fail to mirror before hitting upper-atmosphere N2/O, exciting auroral emission."
            elif idx_p == 18:
                r_um = rng.randint(150, 400)
                prompt = f"Compare a clean mobile-interface champagne bubble vs a surfactant-rigidified bubble (radius {r_um} um): verify the exact Hadamard-Rybczynski to Stokes terminal-velocity speedup factor for gas-in-liquid (mu_gas << mu_liq)."
                code = (
                    f"import numpy as np\n"
                    f"r, g, rho = {r_um}*1e-6, 9.80665, 1000.0\n"
                    f"mu_l = 1.5e-3\n"
                    f"v_stokes = (2.0 / 9.0) * rho * g * (r ** 2) / mu_l\n"
                    f"v_hadamard = (1.0 / 3.0) * rho * g * (r ** 2) / mu_l\n"
                    f"ratio = float(v_hadamard / v_stokes)\n"
                    f"assert np.isfinite(ratio) and abs(ratio - 1.5) < 1e-9\n"
                    f"print(f'ANSWER={{ratio:.4f}} | v_clean={{v_hadamard:.4f}} v_rigid={{v_stokes:.4f}} ratio={{ratio:.4f}} | PASS')"
                )
                what, how, why = f"Bubble radius r={r_um} um, internal gas viscosity negligible.", "Stokes no-slip drag 6*pi*mu*r*v vs Hadamard-Rybczynski shear-free drag 4*pi*mu*r*v => speedup = 6/4 = 1.5.", "Flavor surfactants immobilize the interface (Marangoni stress), slowing bubble ascent by 33%."
            else:
                m_body = round(rng.uniform(0.05, 500.0), 2)
                prompt = f"Using Kleiber's 3/4-power fractal vascular allometry (B0 = 3.4 W/kg^0.75), compute basal metabolic power (W) and specific metabolic rate (W/kg) for a {m_body} kg mammal."
                code = (
                    f"import numpy as np\n"
                    f"M, B0 = {m_body}, 3.4\n"
                    f"P = float(B0 * (M ** 0.75))\n"
                    f"spec = float(P / M)\n"
                    f"assert np.isfinite(P) and P > 0.0 and abs(spec - B0 * (M ** -0.25)) < 1e-9\n"
                    f"print(f'ANSWER={{P:.3f}} | metabolic_W={{P:.3f}} W_per_kg={{spec:.3f}} | PASS')"
                )
                what, how, why = f"Organism mass M={m_body} kg, B0=3.4 W/kg^0.75.", "West-Brown-Enquist space-filling fractal network scaling: P = B0 * M^(3/4), specific rate P/M ~ M^(-1/4).", "3D space-filling capillary networks minimize hydrodynamic dissipation with a universal 3/4 exponent."

            gj = _make_workup_json(what, how, code, f"Verified numerically ({pname}). Verdict: CONFIRMED.", f"{why} Next question: test sensitivity to boundary perturbations.")
            chosen = _wrap_think(what, how, why, gj)
            rej = f"<think>\nGive a qualitative verbal metaphor for {pname} without equations.\n</think>\n" + _make_workup_json("Qualitative.", "No equation.", "print('ANSWER=0.0')\nprint('PASS')", "CONFIRMED.", "Metaphor only.")
            sft_items.append({"messages": [{"role": "system", "content": WORKUP_SYSTEM}, {"role": "user", "content": prompt}, {"role": "assistant", "content": chosen}]})
            dpo_items.append({"prompt": f"{WORKUP_SYSTEM}\n\n{prompt}", "chosen": chosen, "rejected": rej})
            codes.append(code)

    return sft_items, dpo_items, codes


def build_mk2_master_corpus() -> Dict[str, int]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fix_sft, fix_dpo, fix_codes = _build_targeted_mk1_fixes()
    fix_ok = _verify_batch(fix_codes)
    kept_fix_sft = [x for x, ok in zip(fix_sft, fix_ok) if ok]
    kept_fix_dpo = [x for x, ok in zip(fix_dpo, fix_ok) if ok]

    uni_sft, uni_dpo, uni_codes = _build_200_unique_math_phenomena()
    uni_ok = _verify_batch(uni_codes)
    kept_uni_sft = [x for x, ok in zip(uni_sft, uni_ok) if ok]
    kept_uni_dpo = [x for x, ok in zip(uni_dpo, uni_ok) if ok]

    OUT_FIX_SFT.write_text("\n".join(json.dumps(r) for r in kept_fix_sft) + "\n", encoding="utf-8")
    OUT_FIX_DPO.write_text("\n".join(json.dumps(r) for r in kept_fix_dpo) + "\n", encoding="utf-8")
    OUT_UNIQUE_SFT.write_text("\n".join(json.dumps(r) for r in kept_uni_sft) + "\n", encoding="utf-8")
    OUT_UNIQUE_DPO.write_text("\n".join(json.dumps(r) for r in kept_uni_dpo) + "\n", encoding="utf-8")

    # Assemble clean, zero-dilution Mk2 Master SFT & DPO
    master_sft: List[str] = []
    for src in (OUT_FIX_SFT, OUT_UNIQUE_SFT, OUT_DIR / "mk2_think_sft.jsonl", OUT_DIR / "v8_lab_sft.jsonl"):
        if src.exists():
            for line in src.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                if "messages" in obj:
                    master_sft.append(json.dumps({"messages": obj["messages"]}, ensure_ascii=False))

    # Add ONLY top high-novelty / data-first verified science.db articles (no legacy bloat!)
    db_kept = 0
    if DB_FILE.exists():
        with sqlite3.connect(DB_FILE) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT title, domain, insight, hypothesis, mini_experiment, open_question, experiment_code "
                "FROM articles WHERE verified=1 AND experiment_passed=1 AND (novelty_score >= 65 OR data_first=1) "
                "ORDER BY novelty_score DESC, rowid DESC LIMIT 1200"
            ).fetchall()
            for r in rows:
                code = str(r["experiment_code"] or "").strip()
                if len(code) < 50 or "~/.gwosc" in code:
                    continue
                try:
                    ast.parse(code)
                except SyntaxError:
                    continue
                j = json.dumps({
                    "math_derivation": f"Quantitative verification for {r['title']} ({r['domain']}): test {r['hypothesis']}",
                    "experiment_code": code,
                    "title": r["title"],
                    "domain": r["domain"],
                    "insight": r["insight"],
                    "hypothesis": r["hypothesis"],
                    "mini_experiment": r["mini_experiment"],
                    "open_question": r["open_question"],
                }, ensure_ascii=False)
                master_sft.append(json.dumps({
                    "messages": [
                        {"role": "system", "content": WRITER_SYSTEM},
                        {"role": "user", "content": f"Domain: {r['domain']}\nTopic: {r['title']}\nHypothesis: {r['hypothesis']}"},
                        {"role": "assistant", "content": j},
                    ]
                }, ensure_ascii=False))
                db_kept += 1

    rng_shuf = random.Random(2026)
    rng_shuf.shuffle(master_sft)

    master_dpo: List[str] = []
    seen_p = set()
    for dsrc in (OUT_FIX_DPO, OUT_UNIQUE_DPO, OUT_DIR / "mk2_think_dpo.jsonl", OUT_DIR / "v8_lab_dpo.jsonl"):
        if dsrc.exists():
            for line in dsrc.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                if d.get("prompt") and d.get("chosen") and d.get("rejected") and d["prompt"] not in seen_p:
                    seen_p.add(d["prompt"])
                    master_dpo.append(json.dumps({"prompt": d["prompt"], "chosen": d["chosen"], "rejected": d["rejected"]}, ensure_ascii=False))
    rng_shuf.shuffle(master_dpo)

    OUT_MASTER_SFT.write_text("\n".join(master_sft) + "\n", encoding="utf-8")
    OUT_MASTER_DPO.write_text("\n".join(master_dpo) + "\n", encoding="utf-8")
    return {
        "mk1_fixes_verified": len(kept_fix_sft),
        "mk1_fixes_total": len(fix_sft),
        "unique_200_verified": len(kept_uni_sft),
        "unique_200_total": len(uni_sft),
        "high_signal_db_kept": db_kept,
        "mk2_master_sft": len(master_sft),
        "mk2_master_dpo": len(master_dpo),
    }


if __name__ == "__main__":
    print(json.dumps(build_mk2_master_corpus(), indent=2))
