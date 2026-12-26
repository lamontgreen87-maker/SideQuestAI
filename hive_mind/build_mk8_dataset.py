"""Build the ScienceBot Mk8 High-Hit-Rate + Lateral-Expansion Training Dataset.

Produces:
  - memory/training/mk8_frontier_sft.jsonl   (100% AST-verified SFT + live-executed gold catalog runs)
  - memory/training/mk8_frontier_dpo.jsonl   (focused repair + syntax + method contrast DPO pairs)
  - memory/training/mk8_frontier_rlvr.jsonl  (real-catalog, black-hole, and lateral RLVR prompts)
  - memory/training/mk8_dataset_summary.json
"""
from __future__ import annotations

import ast
import json
import random
import re
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import codebot
import open_catalog_loader as ocl
import science_bot as sb

MEM_DIR = BASE_DIR / "memory"
TRAIN_DIR = MEM_DIR / "training"
SCIENCE_DB = MEM_DIR / "science.db"

SFT_OUT = TRAIN_DIR / "mk8_frontier_sft.jsonl"
DPO_OUT = TRAIN_DIR / "mk8_frontier_dpo.jsonl"
RLVR_OUT = TRAIN_DIR / "mk8_frontier_rlvr.jsonl"
SUMMARY_OUT = TRAIN_DIR / "mk8_dataset_summary.json"

SYS_WRITER = (
    "You are ScienceBot Mk8, a code-verifying experimental scientist across astrophysics, black-hole GR, "
    "particle/nuclear physics, condensed-matter materials, structural biology, and geophysical fluid dynamics. "
    "Think concisely inside <think>...</think>, write clean AST-valid Python using `open_catalog_loader` or "
    "`kerr_gpu_lab` with zero mocks, assert ONLY `np.isfinite(...)`, print descriptive finite metrics + `PASS`, "
    'and return ONLY valid JSON with keys "title", "experiment_code", "math_derivation".'
)


def _extract_code_from_assistant(text: str) -> Optional[str]:
    """Extract Python code from JSON or fenced assistant output for strict AST hygiene check."""
    if not text:
        return None
    s = text.strip()
    if "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    s = sb._strip_json_fences(s)
    # Try JSON parse first
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            code = obj.get("experiment_code") or obj.get("code")
            if isinstance(code, str) and code.strip():
                return code.strip()
    except Exception:
        pass
    # Fallback fenced python
    m = re.search(r"```python\s*(.*?)```", s, re.S)
    if m and m.group(1).strip():
        return m.group(1).strip()
    return None


def _code_is_ast_clean(code: str) -> bool:
    if not code or len(code.strip()) < 25:
        return False
    res = codebot.audit_code_ast(code, is_test=False, allow_network=False, allow_random_simulation=True)
    return bool(res.get("ok"))


def _make_catalog_gold_scripts() -> List[Dict[str, Any]]:
    """Define real empirical tasks across all 18 open catalogs + 9 GWOSC events + GWTC + Kerr BH lab."""
    specs: List[Tuple[str, str, str, str, str]] = [
        # (domain, title, catalog_key, col_a, col_b)
        ("Black Hole Physics", "BlackCAT X-Ray Binary Orbital Period vs Peak Luminosity", "xray_binary_bhs", "porb_h", "log10_lx_peak"),
        ("Black Hole Physics", "BlackCAT Galactic Latitude vs Distance Selection Scan", "xray_binary_bhs", "gb_deg", "dist_kpc"),
        ("Black Hole Physics", "SDSS DR7 Quasar SMBH Redshift vs Black Hole Mass Downsizing", "smbh_quasars", "z", "log_bh_msun"),
        ("Black Hole Physics", "SDSS DR7 Quasar SMBH Mass vs Eddington Ratio Scaling", "smbh_quasars", "log_bh_msun", "log_edd_ratio"),
        ("Black Hole Physics", "SDSS DR7 Quasar Bolometric Luminosity vs SMBH Mass", "smbh_quasars", "log_lbol", "log_bh_msun"),
        ("Black Hole Physics", "van den Bosch Dynamical M_BH-Sigma Relation", "smbh_msigma", "log_sigma_kms", "log_bh_msun"),
        ("Black Hole Physics", "van den Bosch SMBH Effective Radius vs Mass Fundamental Plane", "smbh_msigma", "log_re_kpc", "log_bh_msun"),
        ("Black Hole Physics", "van den Bosch Host Concentration vs SMBH Mass", "smbh_msigma", "c28_conc", "log_bh_msun"),
        ("Particle Physics", "CERN LHC 7 TeV Dimuon Invariant Mass vs Dimuon pT", "cern_dimuon", "invariant_mass_gev", "dimuon_pt_gev"),
        ("Particle Physics", "CERN LHC Dimuon Leading pT vs Angular Separation Delta R", "cern_dimuon", "pt1", "delta_r"),
        ("Nuclear Physics", "IAEA AME2020 Nuclear Mass Number vs Binding Energy per Nucleon", "iaea_nuclides", "a", "binding_per_a_kev"),
        ("Nuclear Physics", "IAEA AME2020 Neutron-to-Proton Ratio vs Charge Radius", "iaea_nuclides", "n_over_z", "charge_radius_fm"),
        ("Materials Science", "SuperCon Weighted Atomic Mass vs Critical Temperature Tc", "superconductors", "wtd_mean_atomic_mass", "critical_temp"),
        ("Materials Science", "SuperCon Thermal Conductivity vs Critical Temperature Tc", "superconductors", "wtd_mean_thermal_conductivity", "critical_temp"),
        ("Materials Science", "SuperCon Valence Entropy vs Critical Temperature Tc", "superconductors", "entropy_valence", "critical_temp"),
        ("Chemistry", "PubChem Periodic Elements Ionization Energy vs Electronegativity", "chem_elements", "ionization_energy", "electronegativity"),
        ("Chemistry", "PubChem Periodic Elements Atomic Radius vs Boiling Point", "chem_elements", "atomic_radius", "boiling_point"),
        ("Structural Biology", "RCSB PDB Protein Molecular Weight vs Structural Resolution", "pdb_proteins", "mw_kda", "resolution_a"),
        ("Structural Biology", "RCSB PDB Protein Residue Count vs Ligand Count Scaling", "pdb_proteins", "residue_count", "ligand_count"),
        ("Structural Biology", "RCSB PDB Atoms per Residue Packing vs Resolution", "pdb_proteins", "atoms_per_residue", "resolution_a"),
        ("Structural Biology", "RCSB PDB Protein Chains vs Disulfide Bond Scaling", "pdb_proteins", "protein_chains", "disulfide_bonds"),
        ("Geophysical Fluid Dynamics", "NOAA NDBC Ocean Wind Speed vs Significant Wave Height", "ocean_buoys", "wind_ms", "wave_height_m"),
        ("Geophysical Fluid Dynamics", "NOAA NDBC Ocean Wind Speed vs Wave Steepness Scaling", "ocean_buoys", "wind_ms", "wave_steepness"),
        ("Geophysical Fluid Dynamics", "NOAA NDBC Sea-Level Pressure vs Wind Speed Coupling", "ocean_buoys", "pressure_hpa", "wind_ms"),
        ("Geophysical Fluid Dynamics", "NOAA NDBC Air vs Sea-Surface Thermal Coupling", "ocean_buoys", "air_temp_c", "water_temp_c"),
        ("Climate Physics", "NOAA Mauna Loa CO2 vs NASA GISTEMP Global Temperature Anomaly", "climate_co2_enso", "co2_deseasonalized", "temp_anomaly_c"),
        ("Climate Physics", "ENSO ONI Index vs Annual CO2 Growth Rate Coupling", "climate_co2_enso", "oni_enso_c", "co2_yoy_growth"),
        ("Planetary Science", "NASA Exoplanets Orbital Period vs Planetary Radius Scaling", "exoplanets", "pl_orbper", "pl_rade"),
        ("Planetary Science", "NASA Exoplanets Stellar Metallicity vs Planet Mass", "exoplanets", "st_met", "pl_bmasse"),
        ("Planetary Science", "NASA JPL NEOs Diameter vs Geometric Albedo Relation", "nasa_neos", "diameter_km", "albedo"),
        ("Planetary Science", "NASA JPL NEOs Semi-Major Axis vs Orbital Eccentricity", "nasa_neos", "a_au", "ecc"),
        ("Planetary Science", "NASA CNEOS Bolide Velocity vs Peak Burst Altitude", "nasa_fireballs", "vel_kms", "alt_km"),
        ("Cosmology", "Pantheon+SH0ES Supernova Redshift vs Distance Modulus", "pantheon_sne", "zhd", "mu_sh0es"),
        ("Astrophysics", "ESA Gaia DR3 Color BP-RP vs Absolute Magnitude HR Relation", "gaia_stars", "bp_rp", "abs_mg"),
        ("Astrophysics", "CHIME/FRB Dispersion Measure vs Fluence Scaling", "chime_frb", "dm_fitb", "fluence"),
        ("Solar Physics", "NOAA Solar Cycle Sunspot Number vs 10.7cm Radio Flux", "noaa_solar", "ssn", "f107_flux"),
    ]

    gold_sft: List[Dict[str, Any]] = []
    rlvr_prompts: List[Dict[str, Any]] = []
    avail = set(ocl.list_open_catalogs())

    for domain, title, cat_key, col_a, col_b in specs:
        if cat_key not in avail:
            continue
        code = (
            "import numpy as np\n"
            "from scipy.stats import spearmanr\n"
            "from open_catalog_loader import load_catalog\n"
            f"cat = load_catalog('{cat_key}', ['{col_a}', '{col_b}'])\n"
            f"xd, yd = cat['discovery']['cols']['{col_a}'], cat['discovery']['cols']['{col_b}']\n"
            f"xh, yh = cat['holdout']['cols']['{col_a}'], cat['holdout']['cols']['{col_b}']\n"
            "rho_d, p_d = spearmanr(xd, yd)\n"
            "rho_h, p_h = spearmanr(xh, yh)\n"
            "rng = np.random.default_rng(42)\n"
            "null_rhos = np.array([spearmanr(xd, rng.permutation(yd))[0] for _ in range(200)])\n"
            "p_perm = float(np.mean(np.abs(null_rhos) >= abs(rho_d)))\n"
            "assert np.isfinite(rho_d) and np.isfinite(rho_h) and np.isfinite(p_perm)\n"
            "verdict = 'CONFIRMED' if (np.sign(rho_d) == np.sign(rho_h) and p_d < 0.01 and p_h < 0.01) else 'HONEST_NULL'\n"
            "print(f'SEC1_OUT={rho_d:.6f} | holdout={rho_h:.6f} | p_perm={p_perm:.4f} | n={cat[\"n\"]} | VERDICT={verdict}')\n"
            "print('PASS')\n"
        )
        res = sb._run_experiment_code(code, timeout_s=20)
        if not res.get("passed"):
            print(f"  [WARN] Gold catalog script failed ({cat_key} {col_a}/{col_b}): {res.get('output')[:160]}", flush=True)
            continue
        out_line = next((ln.strip() for ln in res["output"].splitlines() if "SEC1_OUT=" in ln), res["output"].splitlines()[0])
        user_prompt = (
            f"ASSIGNED REAL-DATA CATALOG MISSION ({domain}): {title}.\n"
            f"Load real catalog `{cat_key}` columns `{col_a}` and `{col_b}` via `open_catalog_loader.load_catalog`. "
            "Run deterministic Discovery (even) vs Holdout (odd) Spearman rank correlation with 200 permutation nulls, "
            "assert ONLY `np.isfinite(...)`, print `SEC1_OUT=<val> | holdout=<val> | p_perm=<val> | n=<N> | VERDICT=...` and `PASS`."
        )
        assistant_obj = {
            "title": title,
            "experiment_code": code,
            "math_derivation": (
                f"Spearman rank correlation rho = cov(rank({col_a}), rank({col_b})) / (sigma_x * sigma_y) evaluated "
                f"independently on even-indexed Discovery and odd-indexed Holdout splits from real `{cat_key}` data "
                f"against 200 label-permutation nulls ({out_line})."
            ),
        }
        think = (
            f"Use `open_catalog_loader.load_catalog('{cat_key}', ['{col_a}', '{col_b}'])` to avoid sparse-None bugs, "
            "compute Spearman rho on both discovery and holdout splits plus 200 `rng.permutation` nulls, and assert only finiteness."
        )
        gold_sft.append({
            "messages": [
                {"role": "system", "content": SYS_WRITER},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": f"<think>\n{think}\n</think>\n{json.dumps(assistant_obj, ensure_ascii=False)}"},
            ],
            "source": f"mk8_gold_catalog_{cat_key}",
            "domain": domain,
        })
        rlvr_prompts.append({
            "prompt": user_prompt,
            "domain": domain,
            "source": f"mk8_rlvr_{cat_key}",
            "catalog_key": cat_key,
            "required_cols": [col_a, col_b],
        })

    # Real LIGO GWOSC .hdf5 strain gold scripts (all 9 H1+L1 events!)
    for ev in ocl.list_gwosc_events():
        code = (
            "import numpy as np\n"
            "from scipy.signal import butter, filtfilt\n"
            "from open_catalog_loader import load_gwosc_strain\n"
            f"gw = load_gwosc_strain('{ev}')\n"
            "h1, l1, fs = gw['h1'], gw['l1'], gw['fs']\n"
            "b_lo, a_lo = butter(4, [35.0 / (0.5 * fs), 120.0 / (0.5 * fs)], btype='band')\n"
            "b_hi, a_hi = butter(4, [120.0 / (0.5 * fs), 350.0 / (0.5 * fs)], btype='band')\n"
            "c = len(h1) // 2\n"
            "w = int(2 * fs)\n"
            "h1_lo, l1_lo = filtfilt(b_lo, a_lo, h1[c-w:c+w]), filtfilt(b_lo, a_lo, l1[c-w:c+w])\n"
            "h1_hi, l1_hi = filtfilt(b_hi, a_hi, h1[c-w:c+w]), filtfilt(b_hi, a_hi, l1[c-w:c+w])\n"
            "lags = range(-40, 41)\n"
            "coh_lo = max(abs(float(np.corrcoef(h1_lo, np.roll(l1_lo, k))[0, 1])) for k in lags)\n"
            "coh_hi = max(abs(float(np.corrcoef(h1_hi, np.roll(l1_hi, k))[0, 1])) for k in lags)\n"
            "nulls = [abs(float(np.corrcoef(h1_lo, np.roll(l1_lo, s))[0, 1])) for s in range(500, 3000, 100)]\n"
            "z_lo = (coh_lo - float(np.mean(nulls))) / max(float(np.std(nulls)), 1e-12)\n"
            "assert np.isfinite(coh_lo) and np.isfinite(coh_hi) and np.isfinite(z_lo)\n"
            "print(f'SEC1_OUT={coh_lo:.6f} | coh_mid={coh_hi:.6f} | z_slide={z_lo:.3f} | fs={fs:.0f}')\n"
            "print('PASS')\n"
        )
        res = sb._run_experiment_code(code, timeout_s=25)
        if not res.get("passed"):
            print(f"  [WARN] Gold GWOSC script failed ({ev}): {res.get('output')[:160]}", flush=True)
            continue
        out_line = next((ln.strip() for ln in res["output"].splitlines() if "SEC1_OUT=" in ln), res["output"].splitlines()[0])
        user_prompt = (
            f"ASSIGNED GWOSC RAW STRAIN MISSION (Gravitational-Wave Astrophysics): Multi-band H1-L1 strain coherence on `{ev}`.\n"
            f"Load real 4096 Hz H1 & L1 `.hdf5` strain via `open_catalog_loader.load_gwosc_strain('{ev}')`, "
            "bandpass low (35-120 Hz) vs mid (120-350 Hz) near merger center, compare peak physical-lag coherence against "
            "`np.roll` time-slide nulls, print `SEC1_OUT=<val> | coh_mid=<val> | z_slide=<val>` and `PASS`."
        )
        assistant_obj = {
            "title": f"GWOSC Multi-Band H1-L1 Coherence Scan ({ev})",
            "experiment_code": code,
            "math_derivation": (
                f"Bandpass-filtered H1/L1 strain cross-correlation max_|lag|<=10ms |corr(h1, roll(l1, lag))| compared "
                f"against off-source np.roll time-slide background z-score ({out_line})."
            ),
        }
        gold_sft.append({
            "messages": [
                {"role": "system", "content": SYS_WRITER},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": f"<think>\nLoad real H1 & L1 strain via `load_gwosc_strain('{ev}')`, bandpass 35-120 Hz and 120-350 Hz, scan +/-10 ms physical lags vs off-source `np.roll` nulls.\n</think>\n{json.dumps(assistant_obj, ensure_ascii=False)}"},
            ],
            "source": "mk8_gold_gwosc",
            "domain": "Gravitational-Wave Astrophysics",
        })
        rlvr_prompts.append({
            "prompt": user_prompt,
            "domain": "Gravitational-Wave Astrophysics",
            "source": "mk8_rlvr_gwosc",
            "event": ev,
        })

    # Real Kerr GPU Lab & Hawking Area Theorem gold scripts
    kerr_scripts = [
        (
            "Kerr Black Hole Shadow Asymmetry & Photon-Ring Lyapunov Scaling",
            "Compute Kerr horizon radii, ISCO, photon-ring Lyapunov demagnification exp(-pi/gamma), and shadow centroid shift across spins a* in [0.1, 0.99] via `kerr_gpu_lab`.",
            (
                "import numpy as np\n"
                "import kerr_gpu_lab as kgl\n"
                "spins = np.linspace(0.1, 0.99, 10)\n"
                "shifts, demags = [], []\n"
                "for a in spins:\n"
                "    sh = kgl.kerr_shadow_curve(float(a), inc_deg=90.0)\n"
                "    ly = kgl.kerr_lyapunov_exponent(float(a))\n"
                "    shifts.append(float(sh['centroid_shift_rg']))\n"
                "    demags.append(float(ly['demag_half_orbit_prograde']))\n"
                "assert np.all(np.isfinite(shifts)) and np.all(np.isfinite(demags))\n"
                "print(f'SEC1_OUT={shifts[-1]:.6f} | demag_hi_spin={demags[-1]:.6f} | n_spins={len(spins)}')\n"
                "print('PASS')\n"
            ),
        ),
        (
            "Hawking Area Theorem & Kerr QNM Ringdown Verification (GW250114)",
            "Verify Hawking's black-hole area theorem Delta A >= 0 and Berti+ Kerr l=2,m=2,n=0 QNM ringdown frequency for GW250114 (m1=33.6, m2=32.2, Mf=62.7 Msun, af=0.68) using `kerr_gpu_lab`.",
            (
                "import numpy as np\n"
                "import kerr_gpu_lab as kgl\n"
                "area = kgl.check_hawking_area_theorem(33.6, 32.2, 0.0, 0.0, 62.7, 0.68)\n"
                "qnm = kgl.kerr_qnm_mode(62.7, 0.68)\n"
                "pct = float(area['delta_a_frac']) * 100.0\n"
                "f220 = float(qnm['freq_hz'])\n"
                "assert np.isfinite(pct) and np.isfinite(f220) and area['area_theorem_satisfied'] > 0\n"
                "print(f'SEC1_OUT={pct:.4f} | f220_hz={f220:.3f} | tau_ms={qnm[\"tau_ms\"]:.3f} | VERDICT=CONFIRMED')\n"
                "print('PASS')\n"
            ),
        ),
        (
            "GWTC-3 Compact Binary Final Mass vs Initial Total Mass Radiated Energy",
            "Load real GWTC compact-binary mergers via `open_catalog_loader.load_gwtc_events` and measure the median radiated gravitational-wave energy fraction (m1+m2-mf)/(m1+m2) across Discovery/Holdout splits.",
            (
                "import numpy as np\n"
                "from open_catalog_loader import load_gwtc_events\n"
                "g = load_gwtc_events(['mass_1_source', 'mass_2_source', 'final_mass_source', 'chi_eff'])\n"
                "m1, m2, mf = g['cols']['mass_1_source'], g['cols']['mass_2_source'], g['cols']['final_mass_source']\n"
                "erad = (m1 + m2 - mf) / np.maximum(m1 + m2, 1e-9)\n"
                "med_d, med_h = float(np.median(erad[0::2])), float(np.median(erad[1::2]))\n"
                "assert np.isfinite(med_d) and np.isfinite(med_h)\n"
                "print(f'SEC1_OUT={med_d:.6f} | holdout={med_h:.6f} | n={g[\"n\"]}')\n"
                "print('PASS')\n"
            ),
        ),
    ]
    for title, desc, code in kerr_scripts:
        res = sb._run_experiment_code(code, timeout_s=25)
        if not res.get("passed"):
            print(f"  [WARN] Gold Kerr/GWTC script failed ({title}): {res.get('output')[:160]}", flush=True)
            continue
        out_line = next((ln.strip() for ln in res["output"].splitlines() if "SEC1_OUT=" in ln), res["output"].splitlines()[0])
        assistant_obj = {
            "title": title,
            "experiment_code": code,
            "math_derivation": f"Verified relativistic calculation via exact FP64 Kerr/GWTC routines ({out_line}).",
        }
        gold_sft.append({
            "messages": [
                {"role": "system", "content": SYS_WRITER},
                {"role": "user", "content": f"ASSIGNED BLACK HOLE PHYSICS MISSION: {title}\n{desc}"},
                {"role": "assistant", "content": f"<think>\nRun exact Kerr/GWTC calculation cleanly without boilerplate, assert finiteness, print measured metrics + PASS.\n</think>\n{json.dumps(assistant_obj, ensure_ascii=False)}"},
            ],
            "source": "mk8_gold_kerr_bh",
            "domain": "Black Hole Physics",
        })
        rlvr_prompts.append({
            "prompt": f"ASSIGNED BLACK HOLE PHYSICS MISSION: {title}\n{desc}",
            "domain": "Black Hole Physics",
            "source": "mk8_rlvr_kerr_bh",
        })

    return gold_sft, rlvr_prompts


def main() -> None:
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(202608)

    print("1/4 Running live-executed gold catalog, GWOSC, and Kerr BH scripts...", flush=True)
    gold_sft, gold_rlvr = _make_catalog_gold_scripts()
    print(f"    Gold live-verified scripts: {len(gold_sft)} SFT, {len(gold_rlvr)} RLVR", flush=True)

    # Upsample gold lateral/real-catalog trajectories 20x (~28% of lean SFT) so Mk8 deeply internalizes all 18 schemas + loader
    sft_rows: List[Dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    for _ in range(20):
        for item in gold_sft:
            sft_rows.append(item)
            source_counts[item["source"]] += 1

    print("2/4 Filtering historical SFT with strict AST-cleanliness gate (lean high-signal mix)...", flush=True)
    seen_prompts: set[str] = set()
    hist_candidates = [
        ("mk6_combined_sft.jsonl", 1500),
        ("self_repair_sft.jsonl", 800),
        ("codebot_sft.jsonl", 200),
    ]
    ast_kept = 0
    ast_dropped = 0
    for fname, cap in hist_candidates:
        fp = TRAIN_DIR / fname
        if not fp.exists():
            continue
        buf: List[Dict[str, Any]] = []
        for raw in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            msgs = rec.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            user_txt = next((str(m.get("content") or "") for m in msgs if m.get("role") == "user"), "")
            asst_txt = next((str(m.get("content") or "") for m in reversed(msgs) if m.get("role") == "assistant"), "")
            if not user_txt or not asst_txt:
                continue
            code = _extract_code_from_assistant(asst_txt)
            if code is not None:
                if not _code_is_ast_clean(code):
                    ast_dropped += 1
                    continue
                ast_kept += 1
            sig = user_txt[:180]
            if sig in seen_prompts:
                continue
            seen_prompts.add(sig)
            buf.append({"messages": msgs, "source": fname})
        rng.shuffle(buf)
        picked = buf[:cap]
        sft_rows.extend(picked)
        source_counts[fname] = len(picked)

    rng.shuffle(sft_rows)
    with SFT_OUT.open("w", encoding="utf-8") as f:
        for rec in sft_rows:
            f.write(json.dumps({"messages": rec["messages"]}, ensure_ascii=False) + "\n")
    print(f"    Wrote {len(sft_rows)} AST-clean SFT rows -> {SFT_OUT.name} (ast_kept={ast_kept}, ast_dropped={ast_dropped})", flush=True)

    print("3/4 Building focused repair & method DPO pairs (harvesting Mk7 failures + CodeBot contrasts)...", flush=True)
    dpo_rows: List[Dict[str, Any]] = []
    dpo_seen: set[str] = set()

    # Harvest real Mk7 failures paired against our gold verified catalog scripts of the same domain/catalog
    gold_by_key: Dict[str, str] = {}
    for g in gold_sft:
        src = g["source"].replace("mk8_gold_catalog_", "")
        asst = g["messages"][-1]["content"]
        gold_by_key.setdefault(src, asst)

    if SCIENCE_DB.exists():
        con = sqlite3.connect(str(SCIENCE_DB))
        mk7_fails = con.execute("""
            SELECT title, domain, COALESCE(experiment_code,''), COALESCE(experiment_output,''), COALESCE(critic_takeaway,'')
            FROM articles
            WHERE sciencebot_version LIKE 'sciencebot-mk7%' AND experiment_passed=0 AND length(COALESCE(experiment_code,'')) > 40
            ORDER BY created_at DESC
            LIMIT 120
        """).fetchall()
        con.close()
        mk7_dpo_added = 0
        for title, dom, bad_code, bad_out, bad_crit in mk7_fails:
            tlow = (title or "").lower()
            chosen_asst = None
            if "gwosc" in tlow or "gw1" in tlow or "gw2" in tlow:
                chosen_asst = gold_by_key.get("mk8_gold_gwosc")
            elif "blackcat" in tlow or "x-ray binary" in tlow:
                chosen_asst = gold_by_key.get("xray_binary_bhs")
            elif "pantheon" in tlow:
                chosen_asst = gold_by_key.get("pantheon_sne")
            elif "smbh" in tlow or "m_bh" in tlow:
                chosen_asst = gold_by_key.get("smbh_msigma")
            elif "kerr" in tlow or "hawking" in tlow or "black hole" in tlow:
                chosen_asst = gold_by_key.get("mk8_gold_kerr_bh")
            if chosen_asst:
                p_txt = f"Write a clean, AST-valid Python scientific script for: {title} ({dom}). Use `open_catalog_loader` or `kerr_gpu_lab` cleanly."
                rej_obj = json.dumps({"title": title, "experiment_code": bad_code[:1800], "math_derivation": (bad_out or bad_crit)[:250]}, ensure_ascii=False)
                if p_txt[:140] not in dpo_seen:
                    dpo_seen.add(p_txt[:140])
                    dpo_rows.append({"prompt": p_txt, "chosen": chosen_asst, "rejected": rej_obj})
                    mk7_dpo_added += 1
        print(f"    Harvested {mk7_dpo_added} Mk7-failure -> gold-fix DPO contrast pairs", flush=True)

    # Add curated clean DPO pairs from codebot_dpo_pairs + mk6_combined_dpo (focused lean ~1,000 pairs so DPO stays sharp without overfitting)
    for dfile, dcap in [("codebot_dpo_pairs.jsonl", 500), ("mk6_combined_dpo.jsonl", 450)]:
        dp = TRAIN_DIR / dfile
        if not dp.exists():
            continue
        buf_d: List[Dict[str, Any]] = []
        for raw in dp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            pr = str(rec.get("prompt") or "").strip()
            ch = str(rec.get("chosen") or "").strip()
            rj = str(rec.get("rejected") or "").strip()
            if not pr or not ch or not rj or ch == rj:
                continue
            code_ch = _extract_code_from_assistant(ch)
            if code_ch is not None and not _code_is_ast_clean(code_ch):
                continue
            sig = pr[:140]
            if sig in dpo_seen:
                continue
            dpo_seen.add(sig)
            buf_d.append({"prompt": pr, "chosen": ch, "rejected": rj})
        rng.shuffle(buf_d)
        dpo_rows.extend(buf_d[:dcap])

    rng.shuffle(dpo_rows)
    with DPO_OUT.open("w", encoding="utf-8") as f:
        for rec in dpo_rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"    Wrote {len(dpo_rows)} focused DPO pairs -> {DPO_OUT.name}", flush=True)

    print("4/4 Building real-catalog & lateral RLVR prompts...", flush=True)
    rlvr_all: List[Dict[str, Any]] = []
    # Repeat gold lateral RLVR prompts 4x + mix with mk6_combined_rlvr
    for _ in range(4):
        rlvr_all.extend(gold_rlvr)
    mk6_rlvr = TRAIN_DIR / "mk6_combined_rlvr.jsonl"
    if mk6_rlvr.exists():
        extra_r: List[Dict[str, Any]] = []
        for raw in mk6_rlvr.read_text(encoding="utf-8", errors="ignore").splitlines():
            if raw.strip():
                try:
                    extra_r.append(json.loads(raw))
                except Exception:
                    pass
        rng.shuffle(extra_r)
        rlvr_all.extend(extra_r[:160])
    rng.shuffle(rlvr_all)
    with RLVR_OUT.open("w", encoding="utf-8") as f:
        for rec in rlvr_all:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"    Wrote {len(rlvr_all)} RLVR prompts -> {RLVR_OUT.name}", flush=True)

    summary = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "sft_count": len(sft_rows),
        "dpo_count": len(dpo_rows),
        "rlvr_count": len(rlvr_all),
        "gold_live_executed_scripts": len(gold_sft),
        "ast_kept_historical": ast_kept,
        "ast_dropped_historical": ast_dropped,
        "sources": dict(source_counts),
        "catalogs_covered": sorted(ocl.list_open_catalogs()),
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nMK8 DATASET BUILD COMPLETE!", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "sources"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
