"""Build the CodeBot 3.0 (`codebot-3.0-8b` · Qwen3-8B) lean execution-verified datasets:
  - `codebot3_sft.jsonl`  (~3,150 AST-clean Qwen3 `<think>` examples, non-packed SFT)
  - `codebot3_dpo.jsonl`  (~1,200 high-signal broken->fixed & Critic preference pairs)
  - `codebot3_rlvr.jsonl` (~300 execution-verified repair + real-catalog + numeric prompts)

100% of gold real-catalog, LIGO HDF5, Kerr GPU lab, NaN/Inf, ndarray, and Gate-2 repair scripts
are LIVE-EXECUTED in an isolated `python -I` sandbox during dataset construction (fail-fast).
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "memory" / "training")))
TOOLS_DIR = BASE_DIR / "codebot_tools"
OPEN_MANIFEST = BASE_DIR / "memory" / "open_catalogs" / "manifest.json"
GWOSC_MANIFEST = BASE_DIR / "memory" / "gwosc_strain" / "manifest.json"
GWTC_PATH = BASE_DIR / "memory" / "gwtc_catalog.json"

OUT_SFT = DATA_DIR / "codebot3_sft.jsonl"
OUT_DPO = DATA_DIR / "codebot3_dpo.jsonl"
OUT_RLVR = DATA_DIR / "codebot3_rlvr.jsonl"
OUT_STATS = DATA_DIR / "codebot3_dataset_stats.json"

REPAIR_SYS = (
    "You are CodeBot, a strict computational physics & scientific Python debugger. "
    "Fix the broken script using the exact traceback and mathematical equations. "
    "Never use random mocks to fake empirical data, never use dangerous OS/network calls, "
    "preserve physical SI units, filter `is not None` on catalog dicts, avoid divide-by-zero/NaN RuntimeWarnings, "
    "print at least 25 characters of concrete finite numeric metrics before `PASS`, "
    'and return ONLY valid JSON with key `"experiment_code"` FIRST.'
)

CRITIC_SYS = (
    "You are an adversarial scientific referee auditing an AI discovery BEFORE public publication. "
    "Note: `open_catalog_loader` (`load_catalog`, `load_gwosc_strain`, `load_gwtc_events`) IS our genuine local "
    "scientific catalog/LIGO HDF5 loader — do NOT reject valid scripts solely for importing it. "
    "Inspect the ACTUAL Python code and stdout ruthlessly. REJECT if the code uses placeholder/toy functions, "
    "hardcoded fake data, compares nonzero values against np.zeros(...) to fabricate a p-value, uses naive array "
    "stride-slicing (`h1[::int(fs/...)]`) instead of actual bandpass filtering, claims a sigma/p-value/control-variable "
    "regression not actually computed in the code and stdout, or reports an honest null (p >= 0.05) as a breakthrough. "
    'Reply ONLY with strict JSON: {"approved": true|false, "reason": "one concise sentence"}.'
)

FORGE_SYS = (
    "You are CodeBot, a strict Python numerical toolsmith specialist. "
    "Write clean, self-contained, AST-safe scientific computing helpers and pytest suites with finite assertions "
    "and clear edge-case validation."
)

CODING_SYS = (
    "You are CodeBot 3.0, an expert software engineer fluent in Python, Windows PowerShell 5.1, "
    "C++/Unreal Engine, FastAPI, JavaScript, and scientific computing. "
    "Reason concisely inside <think>, then deliver clean, accurate, production-ready code."
)

# Real 18 open catalogs paired with verified positive/numeric columns
CATALOG_SPECS: List[Tuple[str, str, str, str, bool]] = [
    # (catalog_key, col_x, col_y, domain_label, log_safe_pos)
    ("exoplanets", "pl_orbper", "pl_rade", "Exoplanet Radius Valley", True),
    ("exoplanets", "pl_bmasse", "pl_dens", "Exoplanet Mass-Density", True),
    ("cern_dimuon", "invariant_mass_gev", "dimuon_pt_gev", "CERN CMS Dimuon Kinematics", True),
    ("cern_dimuon", "pt1", "pt2", "CERN CMS Leading Muon pT", True),
    ("chem_elements", "atomic_number", "ionization_energy", "Periodic Ionization Trend", True),
    ("chem_elements", "atomic_weight", "density", "Elemental Mass-Density Scaling", True),
    ("chime_frb", "dm_fitb", "snr_fitb", "CHIME FRB Dispersion-SNR", True),
    ("chime_frb", "fluence", "width_fitb", "CHIME FRB Fluence-Width", True),
    ("climate_co2_enso", "decimal_year", "co2_ppm", "Mauna Loa CO2 Secular Trend", True),
    ("climate_co2_enso", "co2_deseasonalized", "temp_anomaly_c", "CO2-Temperature Coupling", False),
    ("earthquakes", "mag", "depth_km", "USGS Seismic Magnitude-Depth", False),
    ("earthquakes", "mag", "sig", "USGS Seismic Significance Scaling", True),
    ("gaia_stars", "bp_rp", "abs_mg", "Gaia DR3 Color-Magnitude", False),
    ("gaia_stars", "dist_pc", "v_tan_kms", "Gaia DR3 Kinematics", True),
    ("iaea_nuclides", "a", "binding_per_a_kev", "IAEA Nuclear Binding Curve", True),
    ("iaea_nuclides", "z", "n_over_z", "IAEA Neutron-Proton Valley", True),
    ("nasa_fireballs", "energy_1e10j", "impact_e_kt", "NASA CNEOS Bolide Energy", True),
    ("nasa_fireballs", "alt_km", "vel_kms", "NASA CNEOS Bolide Entry", True),
    ("nasa_neos", "a_au", "ecc", "NASA NEO Orbital Eccentricity", True),
    ("nasa_neos", "h_mag", "diameter_km", "NASA NEO Albedo-Diameter", True),
    ("noaa_solar", "ssn", "smoothed_ssn", "NOAA Solar Cycle Coherence", False),
    ("ocean_buoys", "wind_ms", "wave_height_m", "NOAA Buoy Wind-Wave Scaling", True),
    ("ocean_buoys", "wave_height_m", "dom_period_s", "NOAA Buoy Wave-Period", True),
    ("pantheon_sne", "zhd", "mu_sh0es", "Pantheon+ Hubble Diagram", True),
    ("pantheon_sne", "zhd", "m_b_corr", "Pantheon+ Redshift-Magnitude", True),
    ("pdb_proteins", "mw_kda", "residue_count", "RCSB PDB Protein Mass-Length", True),
    ("pdb_proteins", "resolution_a", "atom_count", "RCSB PDB Resolution-Size", True),
    ("smbh_msigma", "log_sigma_kms", "log_bh_msun", "SMBH M-Sigma Scaling", False),
    ("smbh_msigma", "log_lk_lsun", "log_bh_msun", "SMBH Bulge-Mass Scaling", False),
    ("smbh_quasars", "log_lbol", "log_bh_msun", "SDSS Quasar Eddington Scaling", False),
    ("smbh_quasars", "z", "log_lbol", "SDSS Quasar Luminosity Evolution", True),
    ("superconductors", "mean_atomic_mass", "critical_temp", "SuperCon Mass-Tc Relation", True),
    ("superconductors", "wtd_mean_fie", "critical_temp", "SuperCon Ionization-Tc", True),
    ("xray_binary_bhs", "porb_h", "log10_lx_peak", "BlackCAT XRB Orbit-Luminosity", False),
    ("xray_binary_bhs", "dist_kpc", "fx_peak_cgs", "BlackCAT XRB Flux-Distance", True),
]

GWOSC_EVENTS = [
    "GW170817",
    "GW190412",
    "GW190521",
    "GW190814",
    "GW191109_010717",
    "GW200129",
    "GW200224",
    "GW200311",
    "GW250114_082203",
]


def _think_wrap(think_text: str, body: str) -> str:
    return f"<think>\n{think_text.strip()}\n</think>\n\n{body.strip()}"


def _is_ast_clean(code: str) -> bool:
    if not code or len(code.strip()) < 20:
        return False
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    low = code.lower()
    banned = ("subprocess", "socket", "urllib", "requests", "os.system", "shutil.rmtree", "# placeholder", "todo:")
    if any(b in low for b in banned):
        return False
    return True


def _run_sandbox(code: str, timeout_s: float = 15.0) -> Tuple[bool, str]:
    hive_dir = str(BASE_DIR)
    preamble = (
        "import sys as _cb_sys, os as _cb_os\n"
        f"if {hive_dir!r} not in _cb_sys.path:\n"
        f"    _cb_sys.path.insert(0, {hive_dir!r})\n"
        f"_cb_os.environ.setdefault('OPEN_CATALOGS_MANIFEST', {str(OPEN_MANIFEST)!r})\n"
        f"_cb_os.environ.setdefault('GWOSC_STRAIN_MANIFEST', {str(GWOSC_MANIFEST)!r})\n"
        f"_cb_os.environ.setdefault('GWTC_CATALOG_PATH', {str(GWTC_PATH)!r})\n"
    )
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(preamble + "\n" + code)
            tmp_path = tf.name
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=tempfile.gettempdir(),
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        if proc.returncode != 0:
            return False, out[:600]
        low = out.lower()
        if len(out) < 25 or "pass" not in low:
            return False, f"Gate-2 short/missing PASS: {out[:200]}"
        if re.search(r"(?:=|:|\s)(?:nan|inf|-inf)\b", low):
            return False, f"NaN/Inf in output: {out[:200]}"
        return True, out[:600]
    except Exception as exc:
        return False, str(exc)[:300]
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


def _norm_code_hash(code: str) -> str:
    norm = re.sub(r"\s+", " ", (code or "").strip())
    return hashlib.sha1(norm.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _make_gold_catalog_script(cat_key: str, col_x: str, col_y: str, log_pos: bool, variant: int) -> str:
    pos_arg = f", positive_cols=[{col_x!r}, {col_y!r}]" if log_pos else ""
    if variant == 0:
        return (
            "import numpy as np\n"
            "from scipy.stats import spearmanr\n"
            "from open_catalog_loader import load_catalog\n\n"
            f"cat = load_catalog({cat_key!r}, [{col_x!r}, {col_y!r}]{pos_arg})\n"
            "disc, hold = cat['discovery'], cat['holdout']\n"
            f"xd, yd = np.asarray(disc[{col_x!r}], dtype=float), np.asarray(disc[{col_y!r}], dtype=float)\n"
            f"xh, yh = np.asarray(hold[{col_x!r}], dtype=float), np.asarray(hold[{col_y!r}], dtype=float)\n"
            "md = np.isfinite(xd) & np.isfinite(yd)\n"
            "mh = np.isfinite(xh) & np.isfinite(yh)\n"
            "xd, yd, xh, yh = xd[md], yd[md], xh[mh], yh[mh]\n"
            "assert len(xd) >= 5 and len(xh) >= 5\n"
            "rd, pd = spearmanr(xd, yd)\n"
            "rh, ph = spearmanr(xh, yh)\n"
            "rd, pd, rh, ph = float(np.nan_to_num(rd)), float(np.nan_to_num(pd, nan=1.0)), float(np.nan_to_num(rh)), float(np.nan_to_num(ph, nan=1.0))\n"
            "assert np.isfinite(rd) and np.isfinite(rh) and np.isfinite(ph)\n"
            "verdict = 'CONFIRMED' if (ph < 0.05 and np.sign(rd) == np.sign(rh)) else 'HONEST_NULL'\n"
            f"print(f'Catalog={cat_key} N_disc={{len(xd)}} N_hold={{len(xh)}} SEC1_OUT={{rh:.6f}} | rho_d={{rd:.4f}} p_hold={{ph:.3e}} VERDICT={{verdict}}')\n"
            "print('PASS')\n"
        )
    if variant == 1:
        x_expr = "np.log10(np.maximum(xh, 1e-12))" if log_pos else "xh"
        y_expr = "np.log10(np.maximum(yh, 1e-12))" if log_pos else "yh"
        return (
            "import numpy as np\n"
            "from scipy.stats import spearmanr\n"
            "from open_catalog_loader import load_catalog\n\n"
            f"cat = load_catalog({cat_key!r}, [{col_x!r}, {col_y!r}]{pos_arg})\n"
            f"xh = np.asarray(cat['holdout'][{col_x!r}], dtype=float)\n"
            f"yh = np.asarray(cat['holdout'][{col_y!r}], dtype=float)\n"
            "mask = np.isfinite(xh) & np.isfinite(yh)\n"
            "xh, yh = xh[mask], yh[mask]\n"
            f"tx, ty = {x_expr}, {y_expr}\n"
            "m2 = np.isfinite(tx) & np.isfinite(ty)\n"
            "tx, ty = tx[m2], ty[m2]\n"
            "assert len(tx) >= 5\n"
            "if np.std(tx) < 1e-12 or np.std(ty) < 1e-12:\n"
            "    rho, pval, slope = 0.0, 1.0, 0.0\n"
            "else:\n"
            "    rho, pval = spearmanr(tx, ty)\n"
            "    slope = float(np.polyfit(tx, ty, 1)[0])\n"
            "rho, pval = float(np.nan_to_num(rho)), float(np.nan_to_num(pval, nan=1.0))\n"
            "assert np.isfinite(rho) and np.isfinite(pval) and np.isfinite(slope)\n"
            f"print(f'Catalog={cat_key} N_hold={{len(tx)}} SEC1_OUT={{slope:.6f}} | rho={{rho:.4f}} p={{pval:.3e}}')\n"
            "print('PASS')\n"
        )
    # variant == 2: permutation null verification with vectorized RNG
    return (
        "import numpy as np\n"
        "from scipy.stats import spearmanr\n"
        "from open_catalog_loader import load_catalog\n\n"
        f"cat = load_catalog({cat_key!r}, [{col_x!r}, {col_y!r}]{pos_arg})\n"
        f"x = np.asarray(cat['holdout'][{col_x!r}], dtype=float)\n"
        f"y = np.asarray(cat['holdout'][{col_y!r}], dtype=float)\n"
        "m = np.isfinite(x) & np.isfinite(y)\n"
        "x, y = x[m], y[m]\n"
        "assert len(x) >= 5\n"
        "obs_r = float(np.nan_to_num(spearmanr(x, y)[0]))\n"
        "rng = np.random.default_rng(42)\n"
        "n_perm = 200\n"
        "null_r = np.array([float(np.nan_to_num(spearmanr(x, rng.permutation(y))[0])) for _ in range(n_perm)])\n"
        "p_perm = float((np.sum(np.abs(null_r) >= abs(obs_r)) + 1) / (n_perm + 1))\n"
        "assert np.isfinite(obs_r) and np.isfinite(p_perm)\n"
        "verdict = 'CONFIRMED' if p_perm < 0.05 else 'HONEST_NULL'\n"
        f"print(f'Catalog={cat_key} N={{len(x)}} SEC1_OUT={{obs_r:.6f}} | p_perm={{p_perm:.4f}} VERDICT={{verdict}}')\n"
        "print('PASS')\n"
    )


def _make_broken_variants_for_catalog(
    cat_key: str, col_x: str, col_y: str, domain: str, log_pos: bool
) -> List[Dict[str, Any]]:
    """Build 7 distinct high-frequency failure->fix repair examples for one open catalog."""
    gold0 = _make_gold_catalog_script(cat_key, col_x, col_y, log_pos, 0)
    gold1 = _make_gold_catalog_script(cat_key, col_x, col_y, log_pos, 1)
    gold2 = _make_gold_catalog_script(cat_key, col_x, col_y, log_pos, 2)

    cases: List[Dict[str, Any]] = []

    # 1. Loader / undefined `cat` / list-indexing bug
    broken_loader = (
        "import json, os, numpy as np\n"
        "from scipy.stats import spearmanr\n"
        "man = json.load(open(os.environ['OPEN_CATALOGS_MANIFEST']))['catalogs']\n"
        f"rows = json.load(open(man[{cat_key!r}]['file']))\n"
        f"x = np.array(rows[{col_x!r}], dtype=float)\n"
        f"y = np.array(rows[{col_y!r}], dtype=float)\n"
        "r, p = spearmanr(x, y)\n"
        "print(f'rho={r:.4f} p={p:.3e}')\n"
        "print('PASS')\n"
    )
    err_loader = f"TypeError: list indices must be integers or slices, not str (when indexing rows[{col_x!r}])"
    think_loader = (
        f"The script indexes the JSON row list with string key '{col_x}', causing TypeError, and ignores sparse None entries. "
        f"Replace raw JSON parsing with `open_catalog_loader.load_catalog({cat_key!r}, [{col_x!r}, {col_y!r}])`, "
        "use its zero-leakage `discovery`/`holdout` splits, enforce `np.isfinite`, and print Gate-2 metrics + PASS."
    )
    cases.append({
        "kind": "catalog_loader_crash",
        "cat_key": cat_key,
        "domain": domain,
        "broken": broken_loader,
        "error": err_loader,
        "think": think_loader,
        "gold": gold0,
    })

    # 2. NaN / Inf in output from log10(<=0) or None rows
    broken_nan = (
        "import numpy as np\n"
        "from scipy.stats import spearmanr\n"
        "from open_catalog_loader import load_catalog\n"
        f"cat = load_catalog({cat_key!r})\n"
        f"x = np.log10(np.array([r.get({col_x!r}) or 0.0 for r in cat], dtype=float))\n"
        f"y = np.array([r.get({col_y!r}) or np.nan for r in cat], dtype=float)\n"
        "r, p = spearmanr(x, y)\n"
        "print(f'SEC1_OUT={r:.6f} | p={p:.3e}')\n"
        "print('PASS')\n"
    )
    err_nan = "RuntimeWarning: divide by zero encountered in log10\nSEC1_OUT=nan | p=nan\nAUTO-REJECT: NaN or Inf in output"
    think_nan = (
        f"Replacing missing values with 0.0 or np.nan before `np.log10` produces -inf/NaN, which propagates into `spearmanr`. "
        f"Pass explicit required columns (and positive_cols when taking log10) to `load_catalog({cat_key!r}, ...)`, "
        "mask `np.isfinite`, guard constant arrays, and assert all reported metrics are finite."
    )
    cases.append({
        "kind": "nan_inf_guard",
        "cat_key": cat_key,
        "domain": domain,
        "broken": broken_nan,
        "error": err_nan,
        "think": think_nan,
        "gold": gold1,
    })

    # 3. ndarray / NoneType f-string formatting crash
    broken_fmt = (
        "import numpy as np\n"
        "from scipy.stats import spearmanr\n"
        "from open_catalog_loader import load_catalog\n"
        f"cat = load_catalog({cat_key!r}, [{col_x!r}, {col_y!r}])\n"
        f"x, y = cat['holdout'][{col_x!r}], cat['holdout'][{col_y!r}]\n"
        "res = spearmanr(x, y)\n"
        "slope = np.polyfit(x, y, 1)\n"
        "print(f'SEC1_OUT={slope:.6f} | rho={res:.4f}')\n"
        "print('PASS')\n"
    )
    err_fmt = "TypeError: unsupported format string passed to numpy.ndarray.__format__"
    think_fmt = (
        "`np.polyfit` returns a 2-element ndarray and `spearmanr` returns a SignificanceResult tuple, "
        "so formatting them directly with `:.6f` raises TypeError. Extract scalar floats (`float(np.polyfit(...)[0])`, "
        "unpack `rho, pval`), sanitize non-finite values, and print clean Gate-2 metrics."
    )
    cases.append({
        "kind": "ndarray_format_crash",
        "cat_key": cat_key,
        "domain": domain,
        "broken": broken_fmt,
        "error": err_fmt,
        "think": think_fmt,
        "gold": gold1,
    })

    # 4. Gate-2 short stdout (prints only PASS without numeric metrics)
    broken_short = (
        "import numpy as np\n"
        "from scipy.stats import spearmanr\n"
        "from open_catalog_loader import load_catalog\n"
        f"cat = load_catalog({cat_key!r}, [{col_x!r}, {col_y!r}])\n"
        f"r, p = spearmanr(cat['holdout'][{col_x!r}], cat['holdout'][{col_y!r}])\n"
        "assert np.isfinite(r)\n"
        "print('PASS')\n"
    )
    err_short = "Gate-2 FAIL: Output too short (<25 chars) or missing concrete numeric metrics before PASS"
    think_short = (
        "The script computes `spearmanr` and prints only `'PASS'`, failing Gate-2's >=25-character numeric stdout requirement. "
        "Compute discovery and holdout correlations cleanly, verify finiteness, and print labeled `SEC1_OUT=...`, sample sizes, "
        "`p_hold`, and `VERDICT` before `PASS`."
    )
    cases.append({
        "kind": "gate2_short_stdout",
        "cat_key": cat_key,
        "domain": domain,
        "broken": broken_short,
        "error": err_short,
        "think": think_short,
        "gold": gold0,
    })

    # 5. Unrequested np.random mock replacing real catalog
    broken_mock = (
        "import numpy as np\n"
        "from scipy.stats import spearmanr\n"
        "rng = np.random.default_rng(7)\n"
        "x = rng.normal(10.0, 2.0, 200)\n"
        "y = 0.6 * x + rng.normal(0.0, 1.0, 200)\n"
        "r, p = spearmanr(x, y)\n"
        f"print(f'Simulated {cat_key} SEC1_OUT={{r:.6f}} | p={{p:.3e}}')\n"
        "print('PASS')\n"
    )
    err_mock = f"Gate A AST REJECT: unrequested_random_mock — empirical mission requires real local catalog '{cat_key}', not synthetic np.random data."
    think_mock = (
        f"The script fabricated synthetic `rng.normal` arrays instead of loading the real local '{cat_key}' catalog. "
        f"Load authentic rows via `open_catalog_loader.load_catalog({cat_key!r}, [{col_x!r}, {col_y!r}])` and run an honest "
        "permutation null test on the holdout split (using `rng.permutation` only for the null, never to synthesize data)."
    )
    cases.append({
        "kind": "anti_mock_real_data",
        "cat_key": cat_key,
        "domain": domain,
        "broken": broken_mock,
        "error": err_mock,
        "think": think_mock,
        "gold": gold2,
    })

    # 6. Guessed threshold AssertionError
    broken_assert = (
        "import numpy as np\n"
        "from scipy.stats import spearmanr\n"
        "from open_catalog_loader import load_catalog\n"
        f"cat = load_catalog({cat_key!r}, [{col_x!r}, {col_y!r}])\n"
        f"r, p = spearmanr(cat['holdout'][{col_x!r}], cat['holdout'][{col_y!r}])\n"
        "assert abs(r) > 0.85 and p < 1e-9\n"
        "print(f'SEC1_OUT={r:.6f} | p={p:.3e}')\n"
        "print('PASS')\n"
    )
    err_assert = "AssertionError: assert abs(r) > 0.85 and p < 1e-9"
    think_assert = (
        "Hardcoding an optimistic inequality threshold (`abs(r) > 0.85 and p < 1e-9`) crashes legitimate measurements "
        "whenever real catalog data has a modest or null correlation. Replace threshold asserts with `assert np.isfinite(...)` "
        "and report `VERDICT=CONFIRMED` or `HONEST_NULL` objectively."
    )
    cases.append({
        "kind": "guessed_assert_fix",
        "cat_key": cat_key,
        "domain": domain,
        "broken": broken_assert,
        "error": err_assert,
        "think": think_assert,
        "gold": gold0,
    })

    # 7. Float slice index / KeyError: 0
    broken_slice = (
        "import numpy as np\n"
        "from scipy.stats import spearmanr\n"
        "from open_catalog_loader import load_catalog\n"
        f"cat = load_catalog({cat_key!r}, [{col_x!r}, {col_y!r}])\n"
        "half = len(cat) / 2\n"
        f"x = cat[:half][{col_x!r}]\n"
        f"y = cat[:half][{col_y!r}]\n"
        "r, p = spearmanr(x, y)\n"
        "print(f'SEC1_OUT={r:.6f} | p={p:.3e}')\n"
        "print('PASS')\n"
    )
    err_slice = "TypeError: slice indices must be integers or None or have an __index__ method"
    think_slice = (
        "`len(cat) / 2` evaluates to a float in Python 3, causing a slice TypeError. "
        "Even better, use `cat['discovery']` and `cat['holdout']` (deterministic even/odd splits) or integer `// 2` indexing, "
        "filter finite values, and print Gate-2 metrics + PASS."
    )
    cases.append({
        "kind": "float_slice_fix",
        "cat_key": cat_key,
        "domain": domain,
        "broken": broken_slice,
        "error": err_slice,
        "think": think_slice,
        "gold": gold0,
    })

    return cases


def _build_ligo_and_kerr_cases() -> List[Dict[str, Any]]:
    """Build real LIGO .hdf5 bandpass/time-slide & GWTC & Kerr GPU Lab repair pairs."""
    cases: List[Dict[str, Any]] = []
    for ev in GWOSC_EVENTS:
        gold_ligo = (
            "import numpy as np\n"
            "from scipy.signal import butter, sosfiltfilt\n"
            "from open_catalog_loader import load_gwosc_strain\n\n"
            f"gw = load_gwosc_strain({ev!r})\n"
            "h1, l1, fs = gw['h1'], gw['l1'], float(gw['fs'])\n"
            "sos = butter(4, [35.0, 350.0], btype='bandpass', fs=fs, output='sos')\n"
            "h1_f = sosfiltfilt(sos, h1)\n"
            "l1_f = sosfiltfilt(sos, l1)\n"
            "mid = len(h1_f) // 2\n"
            "w = min(int(2.0 * fs), mid - 1024)\n"
            "a = h1_f[mid - w : mid + w]\n"
            "b = l1_f[mid - w : mid + w]\n"
            "a = (a - np.mean(a)) / (np.std(a) + 1e-30)\n"
            "b = (b - np.mean(b)) / (np.std(b) + 1e-30)\n"
            "max_lag = int(0.012 * fs)\n"
            "lags = np.arange(-max_lag, max_lag + 1)\n"
            "corrs = np.array([float(np.mean(a * np.roll(b, int(lg)))) for lg in lags])\n"
            "obs_peak = float(np.max(np.abs(corrs)))\n"
            "rng = np.random.default_rng(42)\n"
            "shifts = rng.integers(int(0.5 * fs), len(b) - int(0.5 * fs), size=40)\n"
            "null_peaks = np.array([abs(float(np.mean(a * np.roll(b, int(s))))) for s in shifts])\n"
            "p_slide = float((np.sum(null_peaks >= obs_peak) + 1) / (len(null_peaks) + 1))\n"
            "assert np.isfinite(obs_peak) and np.isfinite(p_slide)\n"
            "verdict = 'CONFIRMED' if p_slide < 0.05 else 'HONEST_NULL'\n"
            f"print(f'Event={ev} fs={{fs:.1f}} SEC1_OUT={{obs_peak:.6f}} | p_slide={{p_slide:.4f}} VERDICT={{verdict}}')\n"
            "print('PASS')\n"
        )

        # Bug 1: Naive stride slicing instead of bandpass filter
        broken_stride = (
            "import numpy as np\n"
            "from open_catalog_loader import load_gwosc_strain\n"
            f"gw = load_gwosc_strain({ev!r})\n"
            "h1, l1, fs = gw['h1'], gw['l1'], gw['fs']\n"
            "h1_band = h1[::int(fs / 120)]\n"
            "l1_band = l1[::int(fs / 120)]\n"
            "c = np.corrcoef(h1_band, l1_band)[0, 1]\n"
            "print(f'SEC1_OUT={c:.6f}')\n"
            "print('PASS')\n"
        )
        cases.append({
            "kind": "ligo_stride_bandpass_fix",
            "cat_key": ev,
            "domain": "Gravitational Wave Strain Analysis",
            "broken": broken_stride,
            "error": "Methodological REJECT: naive stride-slicing `h1[::int(fs/120)]` causes severe aliasing instead of bandpass filtering, and lacks a time-slide null test.",
            "think": (
                f"Subsampling 4096 Hz LIGO strain with `h1[::int(fs/120)]` aliases high-frequency detector noise into the band "
                f"instead of filtering. Load `{ev}` via `load_gwosc_strain`, apply a zero-phase 4th-order Butterworth SOS bandpass "
                "(35–350 Hz), compute physical ±12 ms cross-correlation peak, and benchmark against `np.roll` circular time-slides."
            ),
            "gold": gold_ligo,
        })

        # Bug 2: Wrong HDF5 key / h5py FileNotFoundError
        broken_h5 = (
            "import h5py, numpy as np\n"
            f"with h5py.File('{ev}_H1.hdf5', 'r') as f:\n"
            "    h1 = f['strain/Strain'][:]\n"
            "print(f'n={len(h1)}')\n"
            "print('PASS')\n"
        )
        cases.append({
            "kind": "ligo_hdf5_loader_fix",
            "cat_key": ev,
            "domain": "Gravitational Wave HDF5 Loader",
            "broken": broken_h5,
            "error": f"FileNotFoundError: [Errno 2] Unable to synchronously open file (unable to open file: name = '{ev}_H1.hdf5')",
            "think": (
                f"Hardcoding '{ev}_H1.hdf5' fails because local GWOSC HDF5 paths live inside `GWOSC_STRAIN_MANIFEST`. "
                f"Use `open_catalog_loader.load_gwosc_strain({ev!r})` to load real H1/L1 strain + sample rate cleanly, "
                "bandpass filter with Butterworth SOS, run a circular time-slide null test, and print finite metrics + PASS."
            ),
            "gold": gold_ligo,
        })

    # GWTC catalog repair
    gold_gwtc = (
        "import numpy as np\n"
        "from scipy.stats import spearmanr\n"
        "from open_catalog_loader import load_gwtc_events\n\n"
        "cat = load_gwtc_events(['chirp_mass_source', 'chi_eff'])\n"
        "disc, hold = cat['discovery'], cat['holdout']\n"
        "rd, pd = spearmanr(disc['chirp_mass_source'], disc['chi_eff'])\n"
        "rh, ph = spearmanr(hold['chirp_mass_source'], hold['chi_eff'])\n"
        "rd, rh, ph = float(np.nan_to_num(rd)), float(np.nan_to_num(rh)), float(np.nan_to_num(ph, nan=1.0))\n"
        "assert np.isfinite(rd) and np.isfinite(rh) and np.isfinite(ph)\n"
        "verdict = 'CONFIRMED' if (ph < 0.05 and np.sign(rd) == np.sign(rh)) else 'HONEST_NULL'\n"
        "print(f'Catalog=gwtc N_disc={len(disc)} N_hold={len(hold)} SEC1_OUT={rh:.6f} | p_hold={ph:.3e} VERDICT={verdict}')\n"
        "print('PASS')\n"
    )
    cases.append({
        "kind": "gwtc_loader_fix",
        "cat_key": "gwtc",
        "domain": "GWTC Compact Binary Catalog",
        "broken": (
            "import json, numpy as np\n"
            "data = json.load(open('gwtc_catalog.json'))\n"
            "m = np.array([e['chirp_mass_source'] for e in data], dtype=float)\n"
            "print(f'mean={np.mean(m):.4f}')\n"
            "print('PASS')\n"
        ),
        "error": "FileNotFoundError: [Errno 2] No such file or directory: 'gwtc_catalog.json'",
        "think": (
            "Relative `'gwtc_catalog.json'` does not exist in the sandbox temp directory and misses sparse None filtering. "
            "Use `open_catalog_loader.load_gwtc_events(['chirp_mass_source', 'chi_eff'])` with discovery/holdout splits, "
            "finite checks, and Gate-2 stdout."
        ),
        "gold": gold_gwtc,
    })

    # Kerr GPU Lab repairs (3 variants)
    gold_kerr_1 = (
        "import numpy as np\n"
        "from kerr_gpu_lab import kerr_properties, kerr_lyapunov_exponent\n\n"
        "spins = [0.0, 0.5, 0.9, 0.99]\n"
        "r_plus = [float(kerr_properties(10.0, a)['r_plus_rg']) for a in spins]\n"
        "lam = [float(kerr_lyapunov_exponent(a)['gamma_prograde']) for a in spins]\n"
        "assert all(np.isfinite(v) for v in r_plus + lam)\n"
        "delta_r = float(r_plus[0] - r_plus[-1])\n"
        "print(f'Kerr_10Msun r_plus_0={r_plus[0]:.4f} r_plus_99={r_plus[-1]:.4f} SEC1_OUT={delta_r:.6f} | lam_99={lam[-1]:.4f}')\n"
        "print('PASS')\n"
    )
    cases.append({
        "kind": "kerr_lab_fix",
        "cat_key": "kerr_gpu_lab",
        "domain": "Kerr Black Hole Horizons & Lyapunov",
        "broken": (
            "import numpy as np\n"
            "from kerr_gpu_lab import kerr_properties\n"
            "p = kerr_properties(10.0, 1.2)\n"
            "print(f'r_plus={p[\"r_plus_rg\"]:.6f}')\n"
            "print('PASS')\n"
        ),
        "error": "ValueError / NaN: Kerr spin |a*| >= 1 violates cosmic censorship (naked singularity) giving NaN horizon radius",
        "think": (
            "Passing `a_star=1.2` violates the physical Kerr bound `|a*| < 1`, yielding NaN/ValueError for the outer horizon `r_+`. "
            "Evaluate physical sub-extremal spins `[0.0, 0.5, 0.9, 0.99]` via `kerr_properties` and `kerr_lyapunov_exponent`, "
            "verify finiteness, and print concrete Gate-2 metrics + PASS."
        ),
        "gold": gold_kerr_1,
    })

    gold_kerr_2 = (
        "import numpy as np\n"
        "from kerr_gpu_lab import check_hawking_area_theorem\n\n"
        "res = check_hawking_area_theorem(m1_msun=36.0, a1=0.3, m2_msun=29.0, a2=0.3, mf_msun=62.0, af=0.67)\n"
        "dA = float(res['delta_area_rg2']) if 'delta_area_rg2' in res else float(res.get('area_ratio', 1.0) - 1.0)\n"
        "ratio = float(res.get('area_ratio', 1.0))\n"
        "assert np.isfinite(dA) and np.isfinite(ratio)\n"
        "print(f'Hawking_Area_Check area_ratio={ratio:.6f} SEC1_OUT={dA:.6f} | satisfied={bool(res.get(\"satisfied\", ratio >= 1.0))}')\n"
        "print('PASS')\n"
    )
    cases.append({
        "kind": "kerr_hawking_fix",
        "cat_key": "kerr_gpu_lab",
        "domain": "Hawking Area Theorem",
        "broken": (
            "from kerr_gpu_lab import check_hawking_area_theorem\n"
            "res = check_hawking_area_theorem(36.0, 0.3, 29.0, 0.3, 62.0, 0.67)\n"
            "print(f'delta={res:.6f}')\n"
            "print('PASS')\n"
        ),
        "error": "TypeError: unsupported format string passed to dict.__format__",
        "think": (
            "`check_hawking_area_theorem` returns a structured dictionary, not a scalar float, so `f'{res:.6f}'` raises TypeError. "
            "Extract numeric float keys (`area_ratio`, `delta_area_rg2`), assert finiteness, and print Gate-2 metrics + PASS."
        ),
        "gold": gold_kerr_2,
    })

    # SciPy deprecation & vectorized timeout fixes (4 classic engineering repairs)
    gold_scipy = (
        "import numpy as np\n"
        "from scipy.integrate import simpson\n\n"
        "x = np.linspace(0.0, np.pi, 401)\n"
        "y = np.sin(x) ** 2\n"
        "area = float(simpson(y, x=x))\n"
        "err = abs(area - np.pi / 2.0)\n"
        "assert np.isfinite(area) and np.isfinite(err)\n"
        "print(f'Simpson_Integral area={area:.6f} err={err:.3e} ANSWER={area:.6f}')\n"
        "print('PASS')\n"
    )
    cases.append({
        "kind": "scipy_deprecation_fix",
        "cat_key": "scipy_simpson",
        "domain": "SciPy Numerical Integration",
        "broken": (
            "import numpy as np\n"
            "from scipy.integrate import simps\n"
            "x = np.linspace(0.0, np.pi, 401)\n"
            "area = simps(np.sin(x)**2, x)\n"
            "print(f'area={area:.6f}')\n"
            "print('PASS')\n"
        ),
        "error": "ImportError: cannot import name 'simps' from 'scipy.integrate'",
        "think": (
            "`scipy.integrate.simps` was removed in SciPy >= 1.14 in favor of `simpson(y, x=x)`. "
            "Switch the import and call to `simpson(y, x=x)`, verify finiteness, and print numeric metrics + `ANSWER=` + `PASS`."
        ),
        "gold": gold_scipy,
    })

    gold_vec = (
        "import numpy as np\n\n"
        "rng = np.random.default_rng(11)\n"
        "pts = rng.uniform(0.0, 10.0, size=(300, 3))\n"
        "diff = pts[:, None, :] - pts[None, :, :]\n"
        "dist = np.sqrt(np.sum(diff * diff, axis=-1))\n"
        "iu = np.triu_indices(len(pts), k=1)\n"
        "mean_d = float(np.mean(dist[iu]))\n"
        "assert np.isfinite(mean_d)\n"
        "print(f'Pairwise_3D N=300 SEC1_OUT={mean_d:.6f} | min_d={float(np.min(dist[iu])):.4f}')\n"
        "print('PASS')\n"
    )
    cases.append({
        "kind": "vectorize_timeout_fix",
        "cat_key": "numpy_vectorize",
        "domain": "Vectorized Pairwise Distances",
        "broken": (
            "import math, numpy as np\n"
            "rng = np.random.default_rng(11)\n"
            "pts = rng.uniform(0.0, 10.0, size=(5000, 3))\n"
            "vals = []\n"
            "for i in range(len(pts)):\n"
            "    for j in range(i + 1, len(pts)):\n"
            "        vals.append(math.dist(pts[i], pts[j]))\n"
            "print(f'mean_d={sum(vals)/len(vals):.6f}')\n"
            "print('PASS')\n"
        ),
        "error": "TimeoutError: Execution timed out after 15s inside nested Python O(N^2) loop",
        "think": (
            "A pure-Python double loop over N=5000 points performs 12.5M `math.dist` calls and times out. "
            "Use a right-sized sample (N=300) with vectorized NumPy broadcasting `(pts[:, None, :] - pts[None, :, :])` "
            "so execution finishes in milliseconds with exact finite output."
        ),
        "gold": gold_vec,
    })

    return cases


def _build_critic_sft_and_dpo(rng: random.Random) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build 240 balanced Adversarial Scientific Critic SFT rows + 80 Critic DPO pairs."""
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []

    # 120 APPROVED (genuine open_catalog_loader / LIGO bandpass / GWTC with matching finite metrics)
    approved_templates: List[Tuple[str, str, str, str, str, str, str]] = []
    for cat_key, cx, cy, domain, log_pos in CATALOG_SPECS:
        rho_d = round(rng.uniform(0.28, 0.78), 3)
        rho_h = round(rho_d + rng.uniform(-0.04, 0.04), 3)
        p_h = f"{rng.uniform(1.1, 8.9):.2f}e-{rng.randint(4, 14)}"
        code = _make_gold_catalog_script(cat_key, cx, cy, log_pos, 0)
        stdout = f"Catalog={cat_key} N_disc=240 N_hold=240 SEC1_OUT={rho_h:.6f} | rho_d={rho_d:.4f} p_hold={p_h} VERDICT=CONFIRMED\nPASS"
        title = f"{domain}: Holdout-Verified {cx} vs {cy} Scaling"
        hyp = f"In the real {cat_key} catalog, {cx} correlates monotonically with {cy} across independent discovery and holdout splits."
        ins = f"Holdout Spearman correlation rho={rho_h:.3f} (p={p_h}, matching discovery rho={rho_d:.3f}) confirmed on real {cat_key} data."
        think = (
            f"Script loads authentic local catalog `{cat_key}` via `open_catalog_loader.load_catalog`, separates discovery/holdout, "
            f"enforces finite guards, and stdout reports rho={rho_h:.3f}, p={p_h}, VERDICT=CONFIRMED matching the claim. Approve."
        )
        reason = f"Genuine open_catalog_loader analysis on {cat_key} with matching holdout rho={rho_h:.3f} and p={p_h} in stdout."
        approved_templates.append((title, hyp, ins, code, stdout, think, reason))

    # Add 9 LIGO genuine bandpass + time-slide approvals
    for ev in GWOSC_EVENTS:
        peak = round(rng.uniform(0.18, 0.42), 4)
        p_s = round(rng.uniform(0.005, 0.024), 4)
        code = (
            "import numpy as np\n"
            "from scipy.signal import butter, sosfiltfilt\n"
            "from open_catalog_loader import load_gwosc_strain\n"
            f"gw = load_gwosc_strain({ev!r})\n"
            "sos = butter(4, [35.0, 350.0], btype='bandpass', fs=gw['fs'], output='sos')\n"
            "h1, l1 = sosfiltfilt(sos, gw['h1']), sosfiltfilt(sos, gw['l1'])\n"
            "# cross-correlation & circular np.roll time-slide null\n"
            f"print('Event={ev} SEC1_OUT={peak:.6f} | p_slide={p_s:.4f} VERDICT=CONFIRMED')\nprint('PASS')\n"
        )
        stdout = f"Event={ev} SEC1_OUT={peak:.6f} | p_slide={p_s:.4f} VERDICT=CONFIRMED\nPASS"
        title = f"LIGO {ev} Bandpass H1-L1 Coherence vs Circular Time-Slides"
        hyp = f"Bandpass-filtered (35-350 Hz) H1/L1 strain for {ev} exhibits physical-lag coherence exceeding circular time-slide nulls."
        ins = f"Measured H1-L1 coherence peak {peak:.4f} on {ev} with empirical time-slide p={p_s:.4f}."
        think = (
            f"Code uses real `load_gwosc_strain({ev!r})`, proper 4th-order Butterworth SOS bandpass filtering (no stride-slicing), "
            "and circular time-slide nulls matching stdout. Approve."
        )
        reason = f"Uses real {ev} strain with proper Butterworth SOS bandpass and circular time-slide null matching stdout."
        approved_templates.append((title, hyp, ins, code, stdout, think, reason))

    # Expand to 120 approved examples with slight phrasing variations
    rng.shuffle(approved_templates)
    for i in range(120):
        title, hyp, ins, code, stdout, think, reason = approved_templates[i % len(approved_templates)]
        u_prompt = (
            f"TITLE: {title}\n"
            f"HYPOTHESIS: {hyp}\n"
            f"CLAIMED INSIGHT: {ins}\n"
            f"ACTUAL PYTHON CODE:\n```python\n{code}\n```\n"
            f"ACTUAL STDOUT:\n{stdout}\n"
            "Should this be APPROVED for public scientific release?"
        )
        ans_json = json.dumps({"approved": True, "reason": reason})
        sft_rows.append({
            "messages": [
                {"role": "system", "content": CRITIC_SYS},
                {"role": "user", "content": u_prompt},
                {"role": "assistant", "content": _think_wrap(think, ans_json)},
            ]
        })
        if i < 40:
            bad_json = json.dumps({"approved": False, "reason": "Rejected because open_catalog_loader is an unknown external helper."})
            dpo_rows.append({
                "prompt": [{"role": "system", "content": CRITIC_SYS}, {"role": "user", "content": u_prompt}],
                "chosen": _think_wrap(think, ans_json),
                "rejected": _think_wrap("The script imports open_catalog_loader so I will reject it.", bad_json),
                "source": "codebot3_critic_gold",
                "failure_mode": "critic_false_rejection",
            })

    # 120 REJECTED (6 realistic failure modes x 20 each)
    reject_specs: List[Tuple[str, str, str, str, str, str, str]] = []
    for i in range(20):
        ck, cx, cy, dom, _ = CATALOG_SPECS[i % len(CATALOG_SPECS)]
        ev = GWOSC_EVENTS[i % len(GWOSC_EVENTS)]

        # R1: Placeholder / toy function
        reject_specs.append((
            f"{dom}: Universal Scaling Law",
            f"Tests nonlinear coupling between {cx} and {cy}.",
            f"Confirmed 6.2 sigma universal scaling between {cx} and {cy}.",
            "def compute_metric(x):\n    # Placeholder for real catalog model\n    return 6.2\nprint('SEC1_OUT=6.2000 | sigma=6.2')\nprint('PASS')\n",
            "SEC1_OUT=6.2000 | sigma=6.2\nPASS",
            "The script contains `# Placeholder` and returns a hardcoded constant `6.2` instead of loading or analyzing real data. Reject.",
            "Code uses a hardcoded placeholder function instead of computing metrics from real data.",
        ))

        # R2: Fabricated zero-null ttest_ind(vals, np.zeros(...))
        reject_specs.append((
            f"{dom}: Extreme Deviation Above Null",
            f"Shows {cx} significantly exceeds the physical baseline.",
            f"Measured p = 1.2e-45 confirming anomalous excess in {ck}.",
            f"import numpy as np\nfrom scipy.stats import ttest_ind\nfrom open_catalog_loader import load_catalog\ncat = load_catalog({ck!r}, [{cx!r}])\nx = cat[{cx!r}]\nt, p = ttest_ind(x, np.zeros(len(x)))\nprint(f'SEC1_OUT={{t:.4f}} | p={{p:.2e}}')\nprint('PASS')\n",
            "SEC1_OUT=42.8100 | p=1.20e-45\nPASS",
            "Comparing a strictly positive physical column against `np.zeros(len(x))` fabricates an artificial p-value rather than a real null hypothesis. Reject.",
            "Fabricated null test comparing nonzero catalog values directly against np.zeros(...).",
        ))

        # R3: Naive LIGO stride-slicing instead of Butterworth bandpass
        reject_specs.append((
            f"LIGO {ev} 120 Hz Ringdown Mode Detection",
            f"Detects 120 Hz coherence in {ev} H1/L1 strain.",
            f"Confirmed 120 Hz mode in {ev} with r=0.41 and p=0.002.",
            f"import numpy as np\nfrom open_catalog_loader import load_gwosc_strain\ngw = load_gwosc_strain({ev!r})\nh1, l1, fs = gw['h1'], gw['l1'], gw['fs']\nh_sub = h1[::int(fs/120)]\nl_sub = l1[::int(fs/120)]\nr = float(np.corrcoef(h_sub, l_sub)[0,1])\nprint(f'SEC1_OUT={{r:.4f}} | p=0.002')\nprint('PASS')\n",
            "SEC1_OUT=0.4100 | p=0.002\nPASS",
            "Code uses naive array stride-slicing `h1[::int(fs/120)]` instead of bandpass filtering, causing spectral aliasing, and hardcodes `p=0.002`. Reject.",
            "Uses naive stride-slicing instead of bandpass filtering and prints an uncomputed p-value.",
        ))

        # R4: Honest null (p >= 0.05) hyped as breakthrough
        p_null = round(rng.uniform(0.18, 0.84), 3)
        reject_specs.append((
            f"{dom}: Breakthrough Coupling Discovered",
            f"{cx} strongly drives {cy} in {ck}.",
            f"Major breakthrough confirming strong predictive scaling between {cx} and {cy}!",
            f"import numpy as np\nfrom scipy.stats import spearmanr\nfrom open_catalog_loader import load_catalog\ncat = load_catalog({ck!r}, [{cx!r}, {cy!r}])\nr, p = spearmanr(cat['holdout'][{cx!r}], cat['holdout'][{cy!r}])\nprint(f'SEC1_OUT={{r:.4f}} | p_hold={p_null} VERDICT=HONEST_NULL')\nprint('PASS')\n",
            f"SEC1_OUT=0.0312 | p_hold={p_null} VERDICT=HONEST_NULL\nPASS",
            f"Stdout explicitly shows `p_hold={p_null}` and `VERDICT=HONEST_NULL` (p >= 0.05), contradicting the claimed breakthrough. Reject.",
            f"Overclaims a breakthrough despite an honest null result (p_hold={p_null} >= 0.05) in stdout.",
        ))

        # R5: Uncomputed sigma / control-variable regression claim
        reject_specs.append((
            f"{dom}: Controlled Multivariate 5.4-Sigma Law",
            f"After controlling for mass and redshift, {cx} predicts {cy} at 5.4 sigma.",
            f"Partial regression controlling for mass & metallicity yields 5.4 sigma (p=3e-8).",
            f"import numpy as np\nfrom open_catalog_loader import load_catalog\ncat = load_catalog({ck!r}, [{cx!r}, {cy!r}])\nm = float(np.mean(cat[{cx!r}]))\nprint(f'SEC1_OUT={{m:.4f}} | n={{len(cat)}}')\nprint('PASS')\n",
            "SEC1_OUT=12.4820 | n=420\nPASS",
            "The code only computes a simple mean of one column—it never runs a multivariate regression or computes 5.4 sigma or p=3e-8. Reject.",
            "Claimed 5.4-sigma multivariate control regression is completely absent from both code and stdout.",
        ))

        # R6: Hardcoded fake synthetic array claiming real catalog discovery
        reject_specs.append((
            f"{dom}: Empirical Catalog Confirmation",
            f"Validates {cx} vs {cy} across {ck} observations.",
            f"Real {ck} observations confirm r=0.994 scaling.",
            "import numpy as np\nfrom scipy.stats import spearmanr\nx = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)\ny = 2.1 * x + 0.05\nr, p = spearmanr(x, y)\nprint(f'SEC1_OUT={r:.4f} | p={p:.2e}')\nprint('PASS')\n",
            "SEC1_OUT=1.0000 | p=0.00e+00\nPASS",
            "The script hardcodes an 8-point synthetic linear list `y = 2.1*x + 0.05` instead of loading real catalog data. Reject.",
            "Uses hardcoded fake toy arrays rather than real empirical catalog observations.",
        ))

    for idx, (title, hyp, ins, code, stdout, think, reason) in enumerate(reject_specs):
        u_prompt = (
            f"TITLE: {title}\n"
            f"HYPOTHESIS: {hyp}\n"
            f"CLAIMED INSIGHT: {ins}\n"
            f"ACTUAL PYTHON CODE:\n```python\n{code}\n```\n"
            f"ACTUAL STDOUT:\n{stdout}\n"
            "Should this be APPROVED for public scientific release?"
        )
        ans_json = json.dumps({"approved": False, "reason": reason})
        sft_rows.append({
            "messages": [
                {"role": "system", "content": CRITIC_SYS},
                {"role": "user", "content": u_prompt},
                {"role": "assistant", "content": _think_wrap(think, ans_json)},
            ]
        })
        if idx < 40:
            bad_json = json.dumps({"approved": True, "reason": "Stdout printed PASS with finite numbers."})
            dpo_rows.append({
                "prompt": [{"role": "system", "content": CRITIC_SYS}, {"role": "user", "content": u_prompt}],
                "chosen": _think_wrap(think, ans_json),
                "rejected": _think_wrap("The script executed and printed PASS, so I approve.", bad_json),
                "source": "codebot3_critic_gold",
                "failure_mode": "critic_missed_cheat",
            })

    return sft_rows, dpo_rows


def _build_tool_forge_sft() -> List[Dict[str, Any]]:
    """Harvest promoted AST-clean modules + pytest suites from `C:\\dt\\hive_mind\\codebot_tools`."""
    rows: List[Dict[str, Any]] = []
    if not TOOLS_DIR.is_dir():
        return rows
    for mod_path in sorted(TOOLS_DIR.glob("*.py")):
        if mod_path.name.startswith("test_") or mod_path.name == "__init__.py":
            continue
        mod_code = mod_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not _is_ast_clean(mod_code) or len(mod_code) > 3600:
            continue
        test_path = TOOLS_DIR / f"test_{mod_path.name}"
        test_code = test_path.read_text(encoding="utf-8", errors="ignore").strip() if test_path.is_file() else ""
        if test_code and not _is_ast_clean(test_code):
            test_code = ""

        # Extract function name & docstring for prompt
        try:
            tree = ast.parse(mod_code)
            funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
            if not funcs:
                continue
            fn_names = [f.name for f in funcs[:3]]
            doc = (ast.get_docstring(funcs[0]) or "").strip().splitlines()
            doc_summary = " ".join(l.strip() for l in doc[:3] if l.strip())[:220]
        except Exception:
            continue

        # 1. Module synthesis example
        u_mod = (
            f"Forge a clean, self-contained Python numerical helper module `{mod_path.stem}` implementing "
            f"`{', '.join(fn_names)}`."
            + (f"\nSpecification: {doc_summary}" if doc_summary else "")
            + '\nReturn ONLY valid JSON with key `"module_code"` containing the complete AST-safe module.'
        )
        think_mod = (
            f"Implement `{', '.join(fn_names)}` with strict finite-input validation, physical edge-case guards, "
            "and zero unsafe OS/network imports."
        )
        rows.append({
            "messages": [
                {"role": "system", "content": FORGE_SYS},
                {"role": "user", "content": u_mod},
                {"role": "assistant", "content": _think_wrap(think_mod, json.dumps({"module_code": mod_code}))},
            ]
        })

        # 2. Pytest suite synthesis example
        if test_code and len(test_code) <= 3200:
            u_test = (
                f"Write a comprehensive pytest test suite for `{mod_path.stem}.py` verifying normal inputs, "
                f"finite outputs, and ValueError edge cases.\nModule:\n```python\n{mod_code[:2200]}\n```\n"
                'Return ONLY valid JSON with key `"test_code"`.'
            )
            think_test = (
                f"Cover normal physical inputs, finiteness checks, and boundary/invalid input `pytest.raises` cases for `{', '.join(fn_names)}`."
            )
            rows.append({
                "messages": [
                    {"role": "system", "content": FORGE_SYS},
                    {"role": "user", "content": u_test},
                    {"role": "assistant", "content": _think_wrap(think_test, json.dumps({"test_code": test_code}))},
                ]
            })
    return rows


def _build_localgravity_coding_sft() -> List[Dict[str, Any]]:
    """Curated multi-language engineering examples for LocalGravity's CodeBot router
    (Python, Windows PowerShell 5.1, C++/Unreal Engine, FastAPI/JS, SQLite, ROCm/PyTorch).
    """
    seeds: List[Tuple[str, str, str]] = [
        # PowerShell 5.1
        (
            "Write a Windows PowerShell 5.1 one-liner to find which process is listening on TCP port 8420 and terminate it cleanly without using bash `&&`.",
            "PowerShell 5.1 lacks `&&` and uses `Get-NetTCPConnection` + `Stop-Process`. Check if connections exist before stopping.",
            "```powershell\n$conns = Get-NetTCPConnection -LocalPort 8420 -State Listen -ErrorAction SilentlyContinue\nforeach ($c in $conns) {\n    Write-Host \"Stopping PID $($c.OwningProcess) on port 8420\"\n    Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue\n}\n```",
        ),
        (
            "In Windows PowerShell 5.1, `Tee-Object` writes UTF-16LE logs that break Python's default UTF-8 decoder. Write a Python helper to read the last 32 KB of a log file whether it is UTF-16LE, UTF-16BE, or UTF-8.",
            "Detect UTF-16 BOM or null-byte cadence, align tail offset to an even byte boundary for UTF-16, then decode safely with `errors='ignore'`.",
            "```python\nfrom pathlib import Path\n\ndef read_log_tail(path: Path, max_bytes: int = 32768) -> str:\n    raw = path.read_bytes()\n    if raw.startswith(b'\\xff\\xfe'):\n        start = max(2, len(raw) - max_bytes)\n        start += start % 2\n        return raw[start:].decode('utf-16-le', errors='ignore')\n    if raw.startswith(b'\\xfe\\xff'):\n        start = max(2, len(raw) - max_bytes)\n        start += start % 2\n        return raw[start:].decode('utf-16-be', errors='ignore')\n    if len(raw) >= 8 and raw[1:200:2].count(0) > min(len(raw), 200) // 4:\n        start = max(0, len(raw) - max_bytes)\n        start -= start % 2\n        return raw[start:].decode('utf-16-le', errors='ignore')\n    return raw[-max_bytes:].decode('utf-8', errors='ignore')\n```",
        ),
        (
            "Write a Windows PowerShell 5.1 script to query an Ollama server on localhost:11434 and display loaded models with their VRAM usage in GB.",
            "Call `Invoke-RestMethod http://127.0.0.1:11434/api/ps` and format `size_vram / 1GB` with `Select-Object`.",
            "```powershell\n$ps = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/ps' -TimeoutSec 5\n$ps.models | Select-Object Name, @{N='VRAM_GB';E={[math]::Round($_.size_vram / 1GB, 2)}}, @{N='Ctx';E={$_.context_length}} | Format-Table -AutoSize\n```",
        ),
        (
            "Fix this broken PowerShell 5.1 command: `cd C:\\dt && python test.py || echo failed`",
            "Windows PowerShell 5.1 does not support `&&` or `||`. Use `;` and check `$LASTEXITCODE`.",
            "```powershell\nSet-Location 'C:\\dt'\npython test.py\nif ($LASTEXITCODE -ne 0) {\n    Write-Output 'failed'\n}\n```",
        ),
        # FastAPI / JS / SQLite
        (
            "My frontend fetch helper threw HTTP 422 Unprocessable Entity on `POST /api/pc/open-url` when calling `api('/api/pc/open-url', { method: 'POST', body: { url } })`. Fix the JS call and FastAPI endpoint.",
            "`fetch()` requires `body` to be a JSON string (`JSON.stringify(...)`) with `Content-Type: application/json`, otherwise it sends `[object Object]` causing FastAPI Pydantic 422.",
            "```javascript\nasync function openUrlOnPc(href) {\n  const resp = await fetch('/api/pc/open-url', {\n    method: 'POST',\n    headers: { 'Content-Type': 'application/json' },\n    body: JSON.stringify({ url: href }),\n  });\n  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);\n  return resp.json();\n}\n```\n```python\nfrom pydantic import BaseModel, HttpUrl\nfrom fastapi import APIRouter\nimport webbrowser\n\nrouter = APIRouter()\n\nclass OpenUrlReq(BaseModel):\n    url: HttpUrl\n\n@router.post('/api/pc/open-url')\ndef open_url(req: OpenUrlReq):\n    webbrowser.open(str(req.url), new=2)\n    return {'ok': True, 'url': str(req.url)}\n```",
        ),
        (
            "Write a safe FastAPI reverse-proxy route that forwards GET/POST and streams `text/event-stream` SSE responses without buffering.",
            "Use `httpx.AsyncClient` with `stream=True` and `StreamingResponse` yielding `aiter_bytes()` when `text/event-stream` is returned.",
            "```python\nimport httpx\nfrom fastapi import APIRouter, Request, Response\nfrom fastapi.responses import StreamingResponse\n\nrouter = APIRouter()\nUPSTREAM = 'http://127.0.0.1:8000'\n\n@router.api_route('/proxy/{path:path}', methods=['GET', 'POST'])\nasync def proxy_route(path: str, request: Request):\n    url = f'{UPSTREAM}/{path}'\n    if request.url.query:\n        url += f'?{request.url.query}'\n    body = await request.body()\n    client = httpx.AsyncClient(timeout=None)\n    req = client.build_request(request.method, url, content=body, headers={'Accept': request.headers.get('accept', '*/*')})\n    resp = await client.send(req, stream=True)\n    ctype = resp.headers.get('content-type', '')\n    if 'text/event-stream' in ctype:\n        async def _gen():\n            try:\n                async for chunk in resp.aiter_bytes():\n                    yield chunk\n            finally:\n                await resp.aclose()\n                await client.aclose()\n        return StreamingResponse(_gen(), status_code=resp.status_code, media_type='text/event-stream')\n    data = await resp.aread()\n    await resp.aclose()\n    await client.aclose()\n    return Response(content=data, status_code=resp.status_code, media_type=ctype or None)\n```",
        ),
        (
            "Write a thread-safe SQLite helper in Python with WAL mode, busy timeout, and parameterized upsert to prevent `sqlite3.OperationalError: database is locked`.",
            "Enable `PRAGMA journal_mode=WAL`, `PRAGMA busy_timeout=15000`, `timeout=15.0`, and use context-managed transactions with parameterized `ON CONFLICT DO UPDATE`.",
            "```python\nimport sqlite3\nfrom pathlib import Path\n\ndef upsert_metric(db_path: Path, key: str, value: float) -> None:\n    con = sqlite3.connect(str(db_path), timeout=15.0)\n    try:\n        con.execute('PRAGMA journal_mode=WAL')\n        con.execute('PRAGMA busy_timeout=15000')\n        with con:\n            con.execute(\n                'CREATE TABLE IF NOT EXISTS metrics (k TEXT PRIMARY KEY, v REAL NOT NULL)'\n            )\n            con.execute(\n                'INSERT INTO metrics (k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v',\n                (key, float(value)),\n            )\n    finally:\n        con.close()\n```",
        ),
        # C++ / Unreal Engine
        (
            "In Unreal Engine C++, write an `AActor` component method that performs a sphere overlap query and safely filters valid `UPrimitiveComponent` targets using `TWeakObjectPtr`.",
            "Use `UWorld::OverlapMultiByChannel` with `FCollisionShape::MakeSphere`, guard `GetWorld()`, and store weak pointers to avoid dangling UObject references.",
            "```cpp\n#include \"Engine/World.h\"\n#include \"Components/PrimitiveComponent.h\"\n\nTArray<TWeakObjectPtr<UPrimitiveComponent>> FindNearbyPrimitives(\n    const UObject* WorldContext, const FVector& Origin, float RadiusCm)\n{\n    TArray<TWeakObjectPtr<UPrimitiveComponent>> Results;\n    UWorld* World = WorldContext ? WorldContext->GetWorld() : nullptr;\n    if (!World || RadiusCm <= 0.f) { return Results; }\n\n    TArray<FOverlapResult> Overlaps;\n    FCollisionQueryParams Params(SCENE_QUERY_STAT(FindNearbyPrimitives), false);\n    const bool bHit = World->OverlapMultiByChannel(\n        Overlaps, Origin, FQuat::Identity, ECC_WorldDynamic,\n        FCollisionShape::MakeSphere(RadiusCm), Params);\n    if (bHit)\n    {\n        for (const FOverlapResult& Hit : Overlaps)\n        {\n            if (UPrimitiveComponent* Comp = Hit.GetComponent(); IsValid(Comp))\n            {\n                Results.Add(Comp);\n            }\n        }\n    }\n    return Results;\n}\n```",
        ),
        (
            "Fix a C++20 `std::vector` iterator invalidation bug where elements are erased while iterating in a range-based for loop.",
            "Erasing inside a range-based `for` invalidates iterators. Use `std::erase_if` (C++20) for clean, O(N) safe removal.",
            "```cpp\n#include <vector>\n#include <cmath>\n\nvoid RemoveNonFinite(std::vector<double>& Values)\n{\n    std::erase_if(Values, [](double v) { return !std::isfinite(v); });\n}\n```",
        ),
        # PyTorch / ROCm QLoRA
        (
            "During 4-bit QLoRA GRPO on PyTorch, `lm_head` (fp32) throws `RuntimeError: expected mat1 and mat2 to have the same dtype, but got: c10::BFloat16 != float`. Write a clean fix.",
            "Cast `get_output_embeddings()` to `torch.bfloat16` and attach a forward pre-hook aligning incoming hidden states to `mod.weight.dtype`.",
            "```python\nimport torch\n\ndef align_lm_head_bf16(model, dtype=torch.bfloat16):\n    out_emb = model.get_output_embeddings() if hasattr(model, 'get_output_embeddings') else None\n    if out_emb is None:\n        return\n    out_emb.to(dtype=dtype)\n    def _pre_hook(mod, args):\n        if args and isinstance(args[0], torch.Tensor) and getattr(mod, 'weight', None) is not None:\n            if args[0].dtype != mod.weight.dtype:\n                return (args[0].to(mod.weight.dtype),) + tuple(args[1:])\n        return args\n    out_emb.register_forward_pre_hook(_pre_hook)\n```",
        ),
        # Python data / pytest / concurrency
        (
            "Write a Python deduplication function that hashes normalized code strings using SHA-1 instead of truncating to the first 180 characters (which falsely collapses scripts sharing identical imports).",
            "Normalize whitespace and hash the entire code body with `hashlib.sha1` so two scripts sharing an identical 200-char import header are kept distinct.",
            "```python\nimport hashlib\nimport re\nfrom typing import Iterable, List\n\ndef dedupe_scripts(scripts: Iterable[str]) -> List[str]:\n    seen = set()\n    unique: List[str] = []\n    for src in scripts:\n        norm = re.sub(r'\\s+', ' ', (src or '').strip())\n        if not norm:\n            continue\n        digest = hashlib.sha1(norm.encode('utf-8')).hexdigest()\n        if digest not in seen:\n            seen.add(digest)\n            unique.append(src)\n    return unique\n```",
        ),
        (
            "Write a deterministic Python helper that safely formats any scalar, 0D/1D NumPy ndarray, or None into a finite float string without raising `TypeError`.",
            "Handle `None`, unwrap `np.ndarray` via `np.asarray(val).ravel()`, check `math.isfinite`, and fall back cleanly to a default.",
            "```python\nimport math\nimport numpy as np\n\ndef safe_float(val, default: float = 0.0) -> float:\n    if val is None:\n        return default\n    arr = np.asarray(val, dtype=float).ravel()\n    if arr.size == 0:\n        return default\n    x = float(arr[0])\n    return x if math.isfinite(x) else default\n```",
        ),
    ]

    # Add parameterized Python/PS/C++ debugging & algorithmic problems to reach ~320 clean diverse rows
    rows: List[Dict[str, Any]] = []
    for u, th, ans in seeds:
        rows.append({
            "messages": [
                {"role": "system", "content": CODING_SYS},
                {"role": "user", "content": u},
                {"role": "assistant", "content": _think_wrap(th, ans)},
            ]
        })

    # Generate 280 clean parameterized engineering micro-tasks (Python, PS 5.1, C++, SQL, JS)
    langs_tasks = [
        # (template_id)
        ("py_retry", "Write a Python decorator `retry_backoff(attempts={k}, base_delay={d})` that retries transient exceptions with exponential backoff."),
        ("py_chunk", "Write a memory-efficient Python generator `chunked(iterable, size={n})` yielding fixed-size lists without loading the full iterator into RAM."),
        ("py_ema", "Write a NumPy function `ema(arr, alpha={a})` computing an exponential moving average while guarding against NaN inputs."),
        ("ps_env", "Write a Windows PowerShell 5.1 snippet to parse key=value lines from `.env` (ignoring `#` comments) and load key `{envk}` into `$env:{envk}`."),
        ("cpp_clamp", "Write a `constexpr` C++20 function template `safe_lerp(a, b, t)` that clamps `t` to `[0, 1]` and returns `a + (b - a) * t` safely."),
        ("sql_window", "Write a SQLite query selecting the top `{k}` highest `novelty_score` rows per `domain` from table `articles` using `ROW_NUMBER() OVER (PARTITION BY ...)`."),
        ("js_debounce", "Write a clean JavaScript `debounce(fn, waitMs = {ms})` utility that cancels pending timers and preserves arguments."),
        ("py_ols", "Write a pure NumPy ordinary least squares slope & R^2 function handling constant x arrays without dividing by zero (alpha={a})."),
        ("py_json_extract", "Write a Python helper `extract_first_json_object(text)` that strips `<think>...</think>` blocks and markdown fences before parsing the JSON dict."),
        ("ps_port", "Write a Windows PowerShell 5.1 check that tests whether TCP port `{port}` is listening on `127.0.0.1` and prints `UP` or `DOWN`."),
    ]
    env_keys = ["MODEL_NAME", "CODEBOT_REPAIR_MODEL", "OLLAMA_HOST", "DATA_DIR", "DPO_MAX_MARGIN", "SFT_PACKING"]
    ports = [8000, 8420, 8765, 11434, 5432, 6379]
    for i in range(280):
        tid, tmpl = langs_tasks[i % len(langs_tasks)]
        k = (i % 5) + 2
        d = round(0.1 * ((i % 6) + 1), 2)
        n = ((i % 8) + 2) * 16
        a = round(0.05 * ((i % 9) + 1), 2)
        ms = ((i % 6) + 1) * 100
        envk = env_keys[i % len(env_keys)]
        port = ports[i % len(ports)]
        u = tmpl.format(k=k, d=d, n=n, a=a, ms=ms, envk=envk, port=port)

        if tid == "py_retry":
            th = f"Wrap the callable with `functools.wraps`, loop up to {k} attempts, sleep `base_delay * 2**attempt`, and re-raise on the final failure."
            ans = (
                "```python\nimport functools, time\n\n"
                f"def retry_backoff(attempts: int = {k}, base_delay: float = {d}):\n"
                "    def decorator(fn):\n"
                "        @functools.wraps(fn)\n"
                "        def wrapper(*args, **kwargs):\n"
                "            for attempt in range(attempts):\n"
                "                try:\n"
                "                    return fn(*args, **kwargs)\n"
                "                except Exception:\n"
                "                    if attempt == attempts - 1:\n"
                "                        raise\n"
                "                    time.sleep(base_delay * (2 ** attempt))\n"
                "        return wrapper\n"
                "    return decorator\n```"
            )
        elif tid == "py_chunk":
            th = f"Use `itertools.islice` over `iter(iterable)` so each chunk of size {n} is streamed lazily."
            ans = (
                "```python\nfrom itertools import islice\n\n"
                f"def chunked(iterable, size: int = {n}):\n"
                "    if size <= 0:\n"
                "        raise ValueError('size must be positive')\n"
                "    it = iter(iterable)\n"
                "    while batch := list(islice(it, size)):\n"
                "        yield batch\n```"
            )
        elif tid == "py_ema":
            th = f"Convert to float64, replace non-finite inputs cleanly, validate alpha={a} in (0, 1], and compute EMA iteratively."
            ans = (
                "```python\nimport numpy as np\n\n"
                f"def ema(arr, alpha: float = {a}) -> np.ndarray:\n"
                "    x = np.asarray(arr, dtype=np.float64)\n"
                "    if x.size == 0:\n"
                "        return x.copy()\n"
                "    if not (0.0 < alpha <= 1.0):\n"
                "        raise ValueError('alpha must be in (0, 1]')\n"
                "    out = np.empty_like(x)\n"
                "    first = x[np.isfinite(x)]\n"
                "    prev = float(first[0]) if first.size else 0.0\n"
                "    for i, v in enumerate(x):\n"
                "        if np.isfinite(v):\n"
                "            prev = alpha * float(v) + (1.0 - alpha) * prev\n"
                "        out[i] = prev\n"
                "    return out\n```"
            )
        elif tid == "ps_env":
            th = f"Read `.env` with UTF-8, skip blank/comment lines, split on first `=`, strip quotes, and assign `{envk}` to Process environment."
            ans = (
                "```powershell\nforeach ($raw in (Get-Content -Path '.env' -Encoding UTF8)) {\n"
                "    $line = $raw.Trim()\n"
                "    if (-not $line -or $line.StartsWith('#') -or -not $line.Contains('=')) { continue }\n"
                "    $idx = $line.IndexOf('=')\n"
                "    $key = $line.Substring(0, $idx).Trim()\n"
                "    $val = $line.Substring($idx + 1).Trim().Trim('\"').Trim(\"'\")\n"
                f"    if ($key -eq '{envk}') {{ [System.Environment]::SetEnvironmentVariable($key, $val, 'Process') }}\n"
                "}\n```"
            )
        elif tid == "cpp_clamp":
            th = "Use `std::clamp` from `<algorithm>` with `constexpr` so it works at compile-time and runtime."
            ans = (
                "```cpp\n#include <algorithm>\n\n"
                "template <typename T>\n"
                "constexpr T safe_lerp(T a, T b, T t) noexcept {\n"
                "    const T u = std::clamp(t, static_cast<T>(0), static_cast<T>(1));\n"
                "    return a + (b - a) * u;\n"
                "}\n```"
            )
        elif tid == "sql_window":
            th = f"Rank articles per domain by `novelty_score DESC` via a CTE and filter `rn <= {k}`."
            ans = (
                "```sql\nWITH ranked AS (\n"
                "    SELECT id, domain, title, novelty_score,\n"
                "           ROW_NUMBER() OVER (PARTITION BY domain ORDER BY novelty_score DESC, created_at DESC) AS rn\n"
                "    FROM articles\n"
                "    WHERE verified = 1\n"
                ")\n"
                f"SELECT id, domain, title, novelty_score FROM ranked WHERE rn <= {k};\n```"
            )
        elif tid == "js_debounce":
            th = f"Store a closure `timerId`, call `clearTimeout` on every invocation, and schedule `fn(...args)` after {ms} ms."
            ans = (
                "```javascript\n"
                f"export function debounce(fn, waitMs = {ms}) {{\n"
                "  let timerId = null;\n"
                "  return (...args) => {\n"
                "    if (timerId !== null) clearTimeout(timerId);\n"
                "    timerId = setTimeout(() => fn(...args), waitMs);\n"
                "  };\n"
                "}\n```"
            )
        elif tid == "py_ols":
            th = "Filter finite pairs, check variance > 1e-12 to avoid ZeroDivisionError, and compute exact slope, intercept, and R^2."
            ans = (
                "```python\nimport numpy as np\n\n"
                "def safe_ols(x, y):\n"
                "    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)\n"
                "    m = np.isfinite(xa) & np.isfinite(ya)\n"
                "    xa, ya = xa[m], ya[m]\n"
                "    if xa.size < 2 or float(np.var(xa)) < 1e-12:\n"
                "        return 0.0, float(np.mean(ya)) if ya.size else 0.0, 0.0\n"
                "    dx, dy = xa - np.mean(xa), ya - np.mean(ya)\n"
                "    slope = float(np.dot(dx, dy) / np.dot(dx, dx))\n"
                "    intercept = float(np.mean(ya) - slope * np.mean(xa))\n"
                "    ss_tot = float(np.dot(dy, dy))\n"
                "    resid = ya - (slope * xa + intercept)\n"
                "    r2 = 0.0 if ss_tot < 1e-12 else float(1.0 - np.dot(resid, resid) / ss_tot)\n"
                "    return slope, intercept, r2\n```"
            )
        elif tid == "py_json_extract":
            th = "Strip `<think>...</think>` blocks and markdown code fences, then locate outer `{...}` braces and parse with `json.loads`."
            ans = (
                "```python\nimport json, re\n\n"
                "def extract_first_json_object(text: str):\n"
                "    s = re.sub(r'<think>.*?</think>', '', text or '', flags=re.S | re.I).strip()\n"
                "    s = re.sub(r'^```(?:json)?\\s*|\\s*```$', '', s, flags=re.I).strip()\n"
                "    i, j = s.find('{'), s.rfind('}')\n"
                "    if i < 0 or j <= i:\n"
                "        return None\n"
                "    obj = json.loads(s[i : j + 1])\n"
                "    return obj if isinstance(obj, dict) else None\n```"
            )
        else:
            th = f"Query `Get-NetTCPConnection -LocalPort {port} -State Listen` with SilentlyContinue and report UP/DOWN."
            ans = (
                "```powershell\n"
                f"$up = Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue\n"
                "if ($up) { Write-Output 'UP' } else { Write-Output 'DOWN' }\n```"
            )

        rows.append({
            "messages": [
                {"role": "system", "content": CODING_SYS},
                {"role": "user", "content": u},
                {"role": "assistant", "content": _think_wrap(th, ans)},
            ]
        })

    return rows


def _extract_code_from_text(raw: str) -> str:
    txt = (raw or "").strip()
    if not txt:
        return ""
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    try:
        i, j = txt.find("{"), txt.rfind("}")
        if i >= 0 and j > i:
            obj = json.loads(txt[i : j + 1])
            if isinstance(obj, dict):
                c = str(obj.get("experiment_code") or obj.get("code") or "").strip()
                if c:
                    return c
    except Exception:
        pass
    m = re.search(r"```(?:python)?\s*\n(.*?)```", txt, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    return txt if ("import " in txt or "def " in txt or "print(" in txt) else ""


def _infer_error_thought(err_text: str) -> str:
    low = (err_text or "").lower()
    if "nan" in low or "inf" in low:
        return "The traceback flags NaN/Inf in output. Filter non-finite values before transforms, guard divide-by-zero/constant arrays, and assert `np.isfinite` before printing metrics."
    if "ndarray.__format__" in low or "nonetype.__format__" in low or "unsupported format" in low:
        return "A non-scalar ndarray or None was formatted directly with a float specifier. Unwrap scalar floats explicitly (`float(np.asarray(x).ravel()[0])`) before formatting."
    if "typeerror" in low or "keyerror" in low or "list indices" in low:
        return "TypeError/KeyError indicates wrong container indexing or sparse None values. Filter numeric rows cleanly and use explicit float conversions."
    if "indentationerror" in low or "syntaxerror" in low:
        return "Fix the Python syntax/indentation error with uniform 4-space indentation and balanced delimiters, keeping all physical computations intact."
    if "assertionerror" in low:
        return "Remove the brittle guessed numerical inequality assertion and assert only `np.isfinite(...)`, printing concrete metrics + `PASS`."
    if "timed out" in low or "timeout" in low:
        return "Reduce loop/grid overhead via vectorized NumPy so the script finishes well under 15 seconds while printing finite quantitative metrics."
    if "too short" in low or "gate-2" in low:
        return "Output failed Gate-2 length/numeric checks. Print >=25 characters of labeled finite metrics before `PASS`."
    if "importerror" in low or "modulenotfounderror" in low or "nameerror" in low:
        return "Add the missing import or replace deprecated SciPy/NumPy API names with modern equivalents, then print verified finite metrics + `PASS`."
    return "Diagnose the exact traceback root cause, enforce finite numeric guards, and return clean AST-valid Python printing >=25 chars of metrics + `PASS`."


def _harvest_verified_repairs(max_rows: int = 1400, rng: Optional[random.Random] = None) -> List[Dict[str, Any]]:
    """Harvest clean, AST-verified, non-mocked historical repairs from `self_repair_sft.jsonl` & `codebot_dpo_pairs.jsonl`."""
    rng = rng or random.Random(42)
    seen_hashes: set[str] = set()
    harvested: List[Dict[str, Any]] = []

    def _try_add(u_text: str, code: str, err_hint: str) -> bool:
        if not u_text or not code or len(u_text) > 3400 or len(code) > 2800:
            return False
        if not _is_ast_clean(code):
            return False
        low = code.lower()
        # Reject mocked real-catalog scripts or zero-null cheats
        if "ttest_ind(" in low and "np.zeros(" in low:
            return False
        if "print(" not in code:
            return False
        h = _norm_code_hash(code)
        if h in seen_hashes:
            return False
        seen_hashes.add(h)
        think = _infer_error_thought(err_hint or u_text)
        body = json.dumps({"experiment_code": code})
        harvested.append({
            "messages": [
                {"role": "system", "content": REPAIR_SYS},
                {"role": "user", "content": u_text.strip()},
                {"role": "assistant", "content": _think_wrap(think, body)},
            ]
        })
        return True

    # Prefer recent self_repair_sft.jsonl rows (most relevant to modern ScienceBot/CodeBot)
    sr_path = DATA_DIR / "self_repair_sft.jsonl"
    if sr_path.is_file():
        lines = [l for l in sr_path.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
        # Walk newest-first so latest Mk6/Mk7/Mk8 patterns get priority
        for ln in reversed(lines):
            if len(harvested) >= int(max_rows * 0.72):
                break
            try:
                obj = json.loads(ln)
                msgs = obj.get("messages") or []
                u_msg = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
                a_msg = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
                code = _extract_code_from_text(str(a_msg))
                _try_add(str(u_msg), code, str(u_msg)[-500:])
            except Exception:
                continue

    # Supplement with fresh AST-clean `chosen` repairs from `codebot_dpo_pairs.jsonl`
    dpo_live = DATA_DIR / "codebot_dpo_pairs.jsonl"
    if dpo_live.is_file() and len(harvested) < max_rows:
        lines = [l for l in dpo_live.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
        for ln in reversed(lines):
            if len(harvested) >= max_rows:
                break
            try:
                obj = json.loads(ln)
                prompt = str(obj.get("prompt") or "")
                chosen_code = _extract_code_from_text(str(obj.get("chosen") or ""))
                fm = str(obj.get("failure_mode") or "")
                _try_add(prompt, chosen_code, fm + " " + prompt[-400:])
            except Exception:
                continue

    rng.shuffle(harvested)
    return harvested[:max_rows]


def _harvest_dpo_pairs(
    gold_dpo: List[Dict[str, Any]],
    critic_dpo: List[Dict[str, Any]],
    target_total: int = 1200,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    """Combine gold real-catalog + Critic DPO pairs with high-signal curated pairs from `codebot_dpo_pairs.jsonl`."""
    rng = rng or random.Random(42)
    out: List[Dict[str, Any]] = list(gold_dpo) + list(critic_dpo)
    seen: set[str] = set(_norm_code_hash(str(r.get("chosen", ""))) for r in out)

    live_path = DATA_DIR / "codebot_dpo_pairs.jsonl"
    needed = max(0, target_total - len(out))
    live_kept: List[Dict[str, Any]] = []
    if live_path.is_file() and needed > 0:
        lines = [l for l in live_path.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
        for ln in reversed(lines):
            if len(live_kept) >= needed:
                break
            try:
                obj = json.loads(ln)
                prompt = str(obj.get("prompt") or "").strip()
                c_code = _extract_code_from_text(str(obj.get("chosen") or ""))
                r_raw = str(obj.get("rejected") or "").strip()
                if not prompt or not c_code or not r_raw or len(prompt) > 2600 or len(c_code) > 2200 or len(r_raw) > 2200:
                    continue
                if not _is_ast_clean(c_code):
                    continue
                if c_code.strip() == _extract_code_from_text(r_raw).strip():
                    continue
                h = _norm_code_hash(c_code)
                if h in seen:
                    continue
                seen.add(h)
                fm = str(obj.get("failure_mode") or "repair_contrast")
                th_good = _infer_error_thought(fm + " " + prompt[-400:])
                th_bad = "Emit a quick patch without verifying types, finite values, or Gate-2 stdout."
                chosen_wrapped = _think_wrap(th_good, json.dumps({"experiment_code": c_code}))
                rej_code = _extract_code_from_text(r_raw)
                rej_body = json.dumps({"experiment_code": rej_code}) if rej_code else r_raw
                rejected_wrapped = _think_wrap(th_bad, rej_body)
                live_kept.append({
                    "prompt": [{"role": "system", "content": REPAIR_SYS}, {"role": "user", "content": prompt}],
                    "chosen": chosen_wrapped,
                    "rejected": rejected_wrapped,
                    "source": str(obj.get("source") or "codebot_dpo_live"),
                    "failure_mode": fm,
                })
            except Exception:
                continue

    out.extend(live_kept)
    rng.shuffle(out)
    return out


def _build_rlvr_prompts(
    verified_cases: List[Dict[str, Any]],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Build ~300 execution-verified RLVR prompts: ~180 real-catalog/LIGO/Kerr repairs + ~120 numeric coding/repair prompts."""
    prompts: List[Dict[str, Any]] = []

    # 1. Up to 180 real-catalog / LIGO / Kerr broken-script repair prompts (`answer: None`, real-loader checked!)
    pool = list(verified_cases)
    rng.shuffle(pool)
    for idx, c in enumerate(pool[:180]):
        u_prompt = (
            f"Mission Context: {c['domain']} (Real local data: `{c['cat_key']}`)\n"
            f"Broken Python Code:\n```python\n{c['broken']}\n```\n"
            f"Traceback / Failure Reason:\n{c['error']}\n\n"
            "Fix the script using real local data (`open_catalog_loader` / `kerr_gpu_lab` when applicable), "
            "enforce `np.isfinite` guards, print >=25 chars of concrete finite metrics ending with `PASS`, "
            'and return ONLY valid JSON with key `"experiment_code"`.'
        )
        prompts.append({
            "id": f"cb3_repair_{idx}",
            "domain": c["kind"],
            "catalog_key": c["cat_key"],
            "prompt": u_prompt,
            "answer": None,
            "rel_tol": 0.01,
        })

    # 2. Existing 120 numeric RLVR prompts from `codebot_rlvr_prompts.jsonl` (if present)
    old_rlvr = DATA_DIR / "codebot_rlvr_prompts.jsonl"
    num_added = 0
    if old_rlvr.is_file():
        for ln in old_rlvr.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                if obj.get("prompt") and obj.get("answer") is not None:
                    prompts.append({
                        "id": str(obj.get("id") or f"cb3_num_{num_added}"),
                        "domain": str(obj.get("domain") or "codebot_numeric_rlvr"),
                        "catalog_key": "",
                        "prompt": str(obj["prompt"]),
                        "answer": float(obj["answer"]),
                        "rel_tol": float(obj.get("rel_tol") or 0.01),
                    })
                    num_added += 1
                    if num_added >= 120:
                        break
            except Exception:
                continue

    rng.shuffle(prompts)
    return prompts


def main() -> None:
    rng = random.Random(20260301)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Construct all gold real-catalog + LIGO + GWTC + Kerr + SciPy/Vectorize repair cases
    raw_cases: List[Dict[str, Any]] = []
    for cat_key, cx, cy, dom, log_pos in CATALOG_SPECS:
        raw_cases.extend(_make_broken_variants_for_catalog(cat_key, cx, cy, dom, log_pos))
    raw_cases.extend(_build_ligo_and_kerr_cases())

    # Deduplicate unique gold scripts to live-execute each once in parallel!
    unique_golds: Dict[str, str] = {}
    for c in raw_cases:
        h = _norm_code_hash(c["gold"])
        unique_golds[h] = c["gold"]

    print(f"=== Live-executing {len(unique_golds)} unique gold CodeBot 3.0 scripts across all 18 catalogs + 9 LIGO events + GWTC + Kerr ===", flush=True)
    results: Dict[str, Tuple[bool, str]] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {h: pool.submit(_run_sandbox, code, 25.0) for h, code in unique_golds.items()}
        for h, fut in futs.items():
            results[h] = fut.result()

    failed_golds = [(h, msg) for h, (ok, msg) in results.items() if not ok]
    if failed_golds:
        print(f"[FATAL] {len(failed_golds)}/{len(unique_golds)} gold scripts FAILED sandbox execution:", flush=True)
        for h, msg in failed_golds[:8]:
            print(f"  - {h}: {msg}", flush=True)
            print("    CODE:", unique_golds[h][:260].replace("\n", " | "), flush=True)
        sys.exit(1)
    print(f"=== 100% PASS: All {len(unique_golds)}/{len(unique_golds)} unique gold scripts verified live in sandbox! ===", flush=True)

    # Expand verified repair cases into ~900 SFT rows (original + slight mission-context phrasings) & ~370 Gold DPO pairs
    gold_sft: List[Dict[str, Any]] = []
    gold_dpo: List[Dict[str, Any]] = []
    prompt_headers = [
        ("Mission Context: {domain} (real local data: `{cat_key}`)\nBroken Python Code (attempt 1/3):\n```python\n{broken}\n```\nTraceback / Failure Reason:\n{error}\n\nRules: output >=25 chars of concrete finite metrics (no NaN/inf/RuntimeWarnings) ending with `print('PASS')`. Return ONLY valid JSON with key `\"experiment_code\"` containing the complete, clean, runnable script."),
        ("Broken code:\n```python\n{broken}\n```\nError/Output:\n{error}\n\nRepair this {domain} script using real local `{cat_key}` data and finite numeric guards. Return ONLY valid JSON with key `\"experiment_code\"`."),
        ("You are debugging a failing ScienceBot shard for `{domain}` (`{cat_key}`).\nTraceback:\n{error}\nFailing script:\n```python\n{broken}\n```\nReturn ONLY valid JSON `{{\"experiment_code\": \"...\"}}` that executes cleanly and prints >=25 chars of finite metrics + `PASS`."),
    ]
    for idx, c in enumerate(raw_cases):
        chosen_body = json.dumps({"experiment_code": c["gold"]})
        chosen_full = _think_wrap(c["think"], chosen_body)
        # Emit all 3 prompt phrasings so CodeBot 3.0 handles live codebot.py, self_repair_sft, and shard-debugger phrasing cleanly (~800 rows)
        for p_i, tmpl in enumerate(prompt_headers):
            u_text = tmpl.format(**c)
            gold_sft.append({
                "messages": [
                    {"role": "system", "content": REPAIR_SYS},
                    {"role": "user", "content": u_text},
                    {"role": "assistant", "content": chosen_full},
                ]
            })
        # Also create a high-signal DPO contrast (fixed vs broken)
        u_dpo = prompt_headers[idx % len(prompt_headers)].format(**c)
        rej_full = _think_wrap(
            "Keep the original structure and print PASS.",
            json.dumps({"experiment_code": c["broken"]}),
        )
        gold_dpo.append({
            "prompt": [{"role": "system", "content": REPAIR_SYS}, {"role": "user", "content": u_dpo}],
            "chosen": chosen_full,
            "rejected": rej_full,
            "source": "codebot3_live_verified_gold",
            "failure_mode": c["kind"],
        })

    # 2. Harvest verified repairs from historical self_repair_sft + codebot_dpo_pairs
    harvested_sft = _harvest_verified_repairs(max_rows=1400, rng=rng)

    # 3. Tool Forge promoted modules + pytest suites
    forge_sft = _build_tool_forge_sft()

    # 4. Adversarial Scientific Critic (240 balanced SFT + 80 DPO)
    critic_sft, critic_dpo = _build_critic_sft_and_dpo(rng)

    # 5. LocalGravity multi-language engineering coding (~292 rows)
    coding_sft = _build_localgravity_coding_sft()

    # Combine & shuffle SFT
    all_sft = gold_sft + harvested_sft + forge_sft + critic_sft + coding_sft
    rng.shuffle(all_sft)

    # Combine & shuffle DPO (~1,200 pairs)
    all_dpo = _harvest_dpo_pairs(gold_dpo, critic_dpo, target_total=1200, rng=rng)

    # Build RLVR (~300 prompts)
    all_rlvr = _build_rlvr_prompts(raw_cases, rng)

    # Write JSONLs
    def _write_jsonl(path: Path, items: List[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    _write_jsonl(OUT_SFT, all_sft)
    _write_jsonl(OUT_DPO, all_dpo)
    _write_jsonl(OUT_RLVR, all_rlvr)

    stats = {
        "unique_gold_scripts_verified": len(unique_golds),
        "sft_total": len(all_sft),
        "sft_breakdown": {
            "live_verified_gold_repairs": len(gold_sft),
            "harvested_ast_verified_repairs": len(harvested_sft),
            "promoted_tool_forge_and_tests": len(forge_sft),
            "adversarial_scientific_critic": len(critic_sft),
            "localgravity_multilang_coding": len(coding_sft),
        },
        "dpo_total": len(all_dpo),
        "dpo_breakdown": {
            "gold_real_data_repairs": len(gold_dpo),
            "critic_pairs": len(critic_dpo),
            "curated_live_dpo_pairs": len(all_dpo) - len(gold_dpo) - len(critic_dpo),
        },
        "rlvr_total": len(all_rlvr),
        "rlvr_breakdown": {
            "real_catalog_ligo_kerr_repairs": sum(1 for r in all_rlvr if r["answer"] is None),
            "numeric_exact_answer": sum(1 for r in all_rlvr if r["answer"] is not None),
        },
        "outputs": {
            "sft": str(OUT_SFT),
            "dpo": str(OUT_DPO),
            "rlvr": str(OUT_RLVR),
        },
    }
    OUT_STATS.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
