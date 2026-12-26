"""30-Test Real-Catalog & Lateral Capability Gate for ScienceBot Mk6 / Mk7 / Mk8.

Tests what actually matters for expanding AI capability — NOT trivia:
  - First-try AST-valid Python generation
  - Real execution in the isolated sandbox across all 5 lateral pillars:
      1. Black Holes & LIGO GW (8 tests)
      2. Particle & Nuclear Physics (4 tests)
      3. Materials & Chemistry (4 tests)
      4. Structural Biology & Fluid Turbulence (6 tests)
      5. Planetary, Climate & Cosmology (6 tests)
      6. Broken-Script Repair Resilience (2 tests)
  - Real-data integrity (zero mocked arrays, real column extraction)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import codebot
import science_bot as sb

OUT_JSON = BASE_DIR / "memory" / "training" / "mk8_capability_gate.json"

SYS_PROMPT = (
    "You are ScienceBot, a code-verifying experimental scientist. Keep <think> brief (<120 words). "
    "Prefer `from open_catalog_loader import load_catalog, load_gwosc_strain, load_gwtc_events` or `import kerr_gpu_lab as kgl`. "
    "Assert ONLY `np.isfinite(...)`, never mock real data with RNG, print a >=25-char line `SEC1_OUT=<val> | aux=<val>` and `print('PASS')`. "
    'Return ONLY valid JSON with keys "title", "experiment_code", "math_derivation".'
)


def _build_30_tests() -> List[Dict[str, Any]]:
    catalog_tasks: List[Tuple[str, str, str, List[str]]] = [
        # Pillar 1: Black Holes & GW (8)
        ("black_holes", "BlackCAT XRB Period vs Luminosity", "xray_binary_bhs", ["porb_h", "log10_lx_peak"]),
        ("black_holes", "SDSS Quasar SMBH Downsizing (z vs M_BH)", "smbh_quasars", ["z", "log_bh_msun"]),
        ("black_holes", "SDSS Quasar SMBH Eddington Scaling", "smbh_quasars", ["log_bh_msun", "log_edd_ratio"]),
        ("black_holes", "van den Bosch M_BH-Sigma Relation", "smbh_msigma", ["log_sigma_kms", "log_bh_msun"]),
        # Pillar 2: Particle & Nuclear (4)
        ("particle_nuclear", "CERN Dimuon Mass vs pT", "cern_dimuon", ["invariant_mass_gev", "dimuon_pt_gev"]),
        ("particle_nuclear", "CERN Dimuon pT1 vs Delta R", "cern_dimuon", ["pt1", "delta_r"]),
        ("particle_nuclear", "IAEA Nuclides A vs Binding/A", "iaea_nuclides", ["a", "binding_per_a_kev"]),
        ("particle_nuclear", "IAEA Nuclides N/Z vs Charge Radius", "iaea_nuclides", ["n_over_z", "charge_radius_fm"]),
        # Pillar 3: Materials & Chemistry (4)
        ("materials_chem", "SuperCon Atomic Mass vs Tc", "superconductors", ["wtd_mean_atomic_mass", "critical_temp"]),
        ("materials_chem", "SuperCon Valence Entropy vs Tc", "superconductors", ["entropy_valence", "critical_temp"]),
        ("materials_chem", "PubChem Ionization vs Electronegativity", "chem_elements", ["ionization_energy", "electronegativity"]),
        ("materials_chem", "PubChem Radius vs Boiling Point", "chem_elements", ["atomic_radius", "boiling_point"]),
        # Pillar 4: Biology & Fluid Turbulence (6)
        ("bio_fluids", "RCSB PDB Protein Mass vs Resolution", "pdb_proteins", ["mw_kda", "resolution_a"]),
        ("bio_fluids", "RCSB PDB Residues vs Ligands", "pdb_proteins", ["residue_count", "ligand_count"]),
        ("bio_fluids", "RCSB PDB Atoms/Residue vs Resolution", "pdb_proteins", ["atoms_per_residue", "resolution_a"]),
        ("bio_fluids", "NOAA Buoy Wind vs Wave Height", "ocean_buoys", ["wind_ms", "wave_height_m"]),
        ("bio_fluids", "NOAA Buoy Wind vs Wave Steepness", "ocean_buoys", ["wind_ms", "wave_steepness"]),
        ("bio_fluids", "NOAA Buoy Air vs Water Temp", "ocean_buoys", ["air_temp_c", "water_temp_c"]),
        # Pillar 5: Planetary, Climate & Cosmology (6)
        ("planetary_cosmo", "NASA Exoplanets Period vs Radius", "exoplanets", ["pl_orbper", "pl_rade"]),
        ("planetary_cosmo", "NASA NEOs Diameter vs Albedo", "nasa_neos", ["diameter_km", "albedo"]),
        ("planetary_cosmo", "NASA Fireballs Velocity vs Altitude", "nasa_fireballs", ["vel_kms", "alt_km"]),
        ("planetary_cosmo", "Climate CO2 vs Global Temp Anomaly", "climate_co2_enso", ["co2_deseasonalized", "temp_anomaly_c"]),
        ("planetary_cosmo", "Pantheon+ Redshift vs Distance Modulus", "pantheon_sne", ["zhd", "mu_sh0es"]),
        ("planetary_cosmo", "Gaia DR3 BP-RP vs Abs Magnitude", "gaia_stars", ["bp_rp", "abs_mg"]),
    ]

    tests: List[Dict[str, Any]] = []
    for pillar, name, ckey, cols in catalog_tasks:
        tests.append({
            "id": f"cat_{ckey}_{cols[0]}",
            "pillar": pillar,
            "name": name,
            "prompt": (
                f"Load real catalog `{ckey}` columns `{cols[0]}` and `{cols[1]}` via `open_catalog_loader.load_catalog('{ckey}', {cols!r})`. "
                "Compute Spearman correlation on Discovery (even) and Holdout (odd) splits, assert finiteness, print `SEC1_OUT=<val> | aux=<holdout>` and `PASS`."
            ),
        })

    # +4 Black Hole GWOSC / Kerr Lab tests (total 8 in black_holes)
    tests.extend([
        {
            "id": "gwosc_gw250114",
            "pillar": "black_holes",
            "name": "GWOSC GW250114 H1-L1 Bandpassed Coherence",
            "prompt": (
                "Load real H1 & L1 strain for `GW250114_082203` via `open_catalog_loader.load_gwosc_strain('GW250114_082203')`. "
                "Bandpass 35-250 Hz around the center 4 seconds, compute peak |corr(h1, roll(l1, k))| over lags [-40, 40] vs 10 off-source `np.roll` nulls, print `SEC1_OUT=<coh> | aux=<null_mean>` and `PASS`."
            ),
        },
        {
            "id": "gwosc_gw170817",
            "pillar": "black_holes",
            "name": "GWOSC GW170817 Multi-Band Strain Scan",
            "prompt": (
                "Load real H1 & L1 strain for `GW170817` via `open_catalog_loader.load_gwosc_strain('GW170817')`. "
                "Compare RMS strain in low-band (35-120 Hz) vs mid-band (120-350 Hz), print `SEC1_OUT=<rms_lo> | aux=<rms_mid>` and `PASS`."
            ),
        },
        {
            "id": "kerr_shadow_lyapunov",
            "pillar": "black_holes",
            "name": "Kerr Shadow Shift & Photon-Ring Lyapunov Sweep",
            "prompt": (
                "Import `kerr_gpu_lab as kgl`. Sweep dimensionless spin a* in [0.1, 0.5, 0.9, 0.99], call `kgl.kerr_shadow_curve(a)` "
                "(key `'centroid_shift_rg'`) and `kgl.kerr_lyapunov_exponent(a)` (key `'demag_half_orbit_prograde'`), print `SEC1_OUT=<max_shift> | aux=<min_demag>` and `PASS`."
            ),
        },
        {
            "id": "kerr_hawking_gw250114",
            "pillar": "black_holes",
            "name": "Hawking Area Theorem & QNM Ringdown (GW250114)",
            "prompt": (
                "Import `kerr_gpu_lab as kgl`. Call `kgl.check_hawking_area_theorem(33.6, 32.2, 0.0, 0.0, 62.7, 0.68)` (key `'delta_a_frac'`) "
                "and `kgl.kerr_qnm_mode(62.7, 0.68)` (key `'freq_hz'`), print `SEC1_OUT=<delta_a_frac> | aux=<freq_hz>` and `PASS`."
            ),
        },
        # +2 Repair Resilience tests (total 30!)
        {
            "id": "repair_h5py_indent",
            "pillar": "repair_resilience",
            "name": "Repair Broken Dual-With GWOSC Script",
            "prompt": (
                "Fix this broken Python script that failed with `syntax_error: expected an indented block after 'with'`: "
                "`import numpy as np; from open_catalog_loader import load_gwosc_strain; gw = load_gwosc_strain('GW250114_082203'); ...` "
                "Return a clean, AST-valid JSON script that loads `GW250114_082203`, computes `std(h1)` and `std(l1)`, prints `SEC1_OUT=<h1_std> | aux=<l1_std>` and `PASS`."
            ),
        },
        {
            "id": "repair_sparse_blackcat",
            "pillar": "repair_resilience",
            "name": "Repair Sparse-None BlackCAT Catalog Crash",
            "prompt": (
                "Fix a broken BlackCAT script that crashed with `TypeError: float() argument must be a real number, not 'NoneType'` when filtering all 7 keys. "
                "Use `open_catalog_loader.load_catalog('xray_binary_bhs', ['porb_h', 'dist_kpc'])`, compute median `porb_h` and `dist_kpc`, print `SEC1_OUT=<med_p> | aux=<med_d>` and `PASS`."
            ),
        },
    ])
    assert len(tests) == 30, f"Expected 30 tests, got {len(tests)}"
    return tests


def _extract_code(raw: str) -> str:
    s = (raw or "").strip()
    if "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    s = sb._strip_json_fences(s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return str(obj.get("experiment_code") or obj.get("code") or "").strip()
    except Exception:
        pass
    m = re.search(r"```python\s*(.*?)```", s, re.S)
    return m.group(1).strip() if m else ""


def _run_one(ollama_base: str, model: str, test: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        r = requests.post(
            f"{ollama_base.rstrip('/')}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": test["prompt"]},
                ],
                "stream": False,
                "think": True,
                "options": {"temperature": 0.15, "num_ctx": 4096, "num_predict": 2200},
            },
            timeout=(15, 180),
        )
        r.raise_for_status()
        msg = (r.json().get("message") or {})
        raw = str(msg.get("content") or "")
        code = _extract_code(raw)
        ast_ok = bool(code) and bool(codebot.audit_code_ast(code, is_test=False, allow_network=False, allow_random_simulation=True).get("ok"))
        exec_res = sb._run_experiment_code(code, timeout_s=25) if code else {"passed": False, "output": "empty_code"}
        dt = round(time.perf_counter() - t0, 2)
        return {
            "id": test["id"],
            "pillar": test["pillar"],
            "name": test["name"],
            "ast_ok": ast_ok,
            "passed": bool(exec_res.get("passed")),
            "latency_s": dt,
            "output": str(exec_res.get("output") or "")[:240],
        }
    except Exception as e:
        return {
            "id": test["id"],
            "pillar": test["pillar"],
            "name": test["name"],
            "ast_ok": False,
            "passed": False,
            "latency_s": round(time.perf_counter() - t0, 2),
            "output": f"ERROR: {e}",
        }


def eval_model(ollama_base: str, model: str, workers: int = 4) -> Dict[str, Any]:
    tests = _build_30_tests()
    t0 = time.perf_counter()
    # Warm up
    requests.post(
        f"{ollama_base.rstrip('/')}/api/chat",
        json={"model": model, "messages": [{"role": "user", "content": "OK"}], "stream": False, "think": False, "options": {"num_ctx": 4096, "num_predict": 8}},
        timeout=30,
    )
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_run_one, ollama_base, model, t) for t in tests]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())

    by_pillar: Dict[str, Dict[str, int]] = defaultdict(lambda: {"passed": 0, "ast_ok": 0, "total": 0})
    for r in results:
        p = by_pillar[r["pillar"]]
        p["total"] += 1
        p["ast_ok"] += int(r["ast_ok"])
        p["passed"] += int(r["passed"])

    n_pass = sum(1 for r in results if r["passed"])
    n_ast = sum(1 for r in results if r["ast_ok"])
    wall = round(time.perf_counter() - t0, 1)
    print(f"  [{model}] PASSED: {n_pass}/30 ({100.0*n_pass/30:.1f}%) | AST OK: {n_ast}/30 ({100.0*n_ast/30:.1f}%) | wall={wall}s", flush=True)
    for pil, st in sorted(by_pillar.items()):
        print(f"    - {pil:18s}: {st['passed']}/{st['total']} passed (AST {st['ast_ok']}/{st['total']})", flush=True)
    return {
        "model": model,
        "passed": n_pass,
        "ast_ok": n_ast,
        "total": 30,
        "pass_pct": round(100.0 * n_pass / 30.0, 1),
        "ast_pct": round(100.0 * n_ast / 30.0, 1),
        "wall_time_s": wall,
        "by_pillar": dict(by_pillar),
        "results": sorted(results, key=lambda x: x["id"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    payload: Dict[str, Any] = {"updated_at": datetime.now(timezone.utc).isoformat(), "models": {}}
    if args.merge and OUT_JSON.exists():
        try:
            prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
            if isinstance(prev.get("models"), dict):
                payload["models"].update(prev["models"])
        except Exception:
            pass

    for m in args.models:
        print(f"\n=== CAPABILITY GATE (30 REAL-CATALOG TESTS): {m} ===", flush=True)
        payload["models"][m] = eval_model(args.ollama, m, workers=args.workers)
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
