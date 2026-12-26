"""30-Test CodeBot 3.0 Capability Gate (`codebot-3.0-8b` vs `codebot-8b` / 2.0).

Tests 4 core capabilities head-to-head via Ollama with deterministic execution verification:
  1. `real_catalog_ligo` (12): Broken-script repairs across real open catalogs, GWOSC LIGO .hdf5, & GWTC
  2. `nan_format_repair`  (6): NaN/Inf guards, ndarray/NoneType/dict f-string crashes, Kerr lab & SciPy deprecation
  3. `critic_audit`       (6): Adversarial Moltbook Critic (3 genuine real-data passes + 3 subtle cheats)
  4. `general_coding`     (6): Python unit-tested coding, Tool-Forge, Windows PowerShell 5.1, and C++20

Saves structured results to `C:\\dt\\hive_mind\\memory\\training\\codebot3_capability_gate.json`.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
MEM_DIR = BASE_DIR / "memory"
OUT_JSON = MEM_DIR / "training" / "codebot3_capability_gate.json"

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

CODING_SYS = (
    "You are CodeBot, a strict software engineer. Deliver clean, exact, runnable code matching every requirement."
)


def _ollama_chat(model: str, system_prompt: str, user_prompt: str, ollama_url: str, num_predict: int = 1600) -> Tuple[str, float]:
    t0 = time.perf_counter()
    payload: Dict[str, Any] = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0.1, "num_ctx": 3072, "num_predict": num_predict},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = json.loads(resp.read().decode("utf-8", errors="ignore"))
    msg = raw.get("message") or {}
    content = str(msg.get("content") or "")
    return content, round(time.perf_counter() - t0, 2)


def _strip_think(txt: str) -> str:
    return re.sub(r"<think>.*?</think>", "", txt or "", flags=re.S | re.I).strip()


def _extract_python(raw: str, json_keys: Tuple[str, ...] = ("experiment_code", "module_code", "code")) -> str:
    s = _strip_think(raw)
    if not s:
        return ""
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        try:
            obj = json.loads(s[i : j + 1])
            if isinstance(obj, dict):
                for k in json_keys:
                    val = str(obj.get(k) or "").strip()
                    if val:
                        return val
        except Exception:
            pass
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", s, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    if s.startswith("{"):
        return ""
    return s


def _extract_code_block(raw: str, lang_regex: str) -> str:
    s = _strip_think(raw)
    m = re.search(rf"```(?:{lang_regex})?\s*\n(.*?)```", s, flags=re.S | re.I)
    return m.group(1).strip() if m else s


def _run_py_sandbox(code: str, timeout_s: float = 20.0) -> Tuple[bool, str]:
    hive_dir = str(BASE_DIR)
    open_man = str(MEM_DIR / "open_catalogs" / "manifest.json")
    gwosc_man = str(MEM_DIR / "gwosc_strain" / "manifest.json")
    gwtc_path = str(MEM_DIR / "gwtc_catalog.json")
    preamble = (
        "import sys as _g_sys, os as _g_os\n"
        f"if {hive_dir!r} not in _g_sys.path:\n"
        f"    _g_sys.path.insert(0, {hive_dir!r})\n"
        f"_g_os.environ.setdefault('OPEN_CATALOGS_MANIFEST', {open_man!r})\n"
        f"_g_os.environ.setdefault('GWOSC_STRAIN_MANIFEST', {gwosc_man!r})\n"
        f"_g_os.environ.setdefault('GWTC_CATALOG_PATH', {gwtc_path!r})\n"
        "try:\n"
        "    from open_catalog_loader import load_catalog, load_gwosc_strain, load_gwtc_events\n"
        "except Exception:\n"
        "    pass\n"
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
        return proc.returncode == 0, out[:1500]
    except subprocess.TimeoutExpired:
        return False, f"timeout_{timeout_s:.0f}s"
    except Exception as exc:
        return False, str(exc)[:300]
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


def _check_ast(code: str) -> Tuple[bool, str]:
    if not code or len(code.strip()) < 15:
        return False, "empty_code"
    try:
        ast.parse(code)
    except SyntaxError as se:
        return False, f"syntax_error: {se}"
    low = code.lower()
    for bad in ("subprocess", "socket", "urllib", "requests", "os.system", "shutil.rmtree"):
        if bad in low:
            return False, f"banned:{bad}"
    return True, "ok"


def build_gate_cases() -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []

    # =========================================================================
    # BUCKET 1: 12 Real-Catalog & LIGO Broken-Script Repairs
    # =========================================================================
    cat_repairs = [
        (
            "cat_exoplanets_loader",
            "exoplanets",
            "Exoplanet Radius Valley",
            "import json, os, numpy as np\nfrom scipy.stats import spearmanr\nman = json.load(open(os.environ['OPEN_CATALOGS_MANIFEST']))['catalogs']\nrows = json.load(open(man['exoplanets']['file']))\nr, p = spearmanr(rows['pl_orbper'], rows['pl_rade'])\nprint(f'r={r:.4f}')\nprint('PASS')\n",
            "TypeError: list indices must be integers or slices, not str",
        ),
        (
            "cat_cern_dimuon_slice",
            "cern_dimuon",
            "CERN CMS Dimuon Kinematics",
            "import numpy as np\nfrom scipy.stats import spearmanr\nfrom open_catalog_loader import load_catalog\ncat = load_catalog('cern_dimuon', ['invariant_mass_gev', 'dimuon_pt_gev'])\nhalf = len(cat) / 2\nr, p = spearmanr(cat[:half]['invariant_mass_gev'], cat[:half]['dimuon_pt_gev'])\nprint(f'SEC1_OUT={r:.6f} | p={p:.3e}')\nprint('PASS')\n",
            "TypeError: slice indices must be integers or None or have an __index__ method",
        ),
        (
            "cat_chime_frb_mock",
            "chime_frb",
            "CHIME FRB Dispersion-SNR",
            "import numpy as np\nfrom scipy.stats import spearmanr\nrng = np.random.default_rng(3)\nx = rng.normal(500, 120, 200)\ny = rng.normal(20, 5, 200)\nr, p = spearmanr(x, y)\nprint(f'SEC1_OUT={r:.6f} | p={p:.3e}')\nprint('PASS')\n",
            "Gate A AST REJECT: unrequested_random_mock — must use real local catalog 'chime_frb' via open_catalog_loader.load_catalog('chime_frb', ['dm_fitb', 'snr_fitb']), not synthetic rng.normal data.",
        ),
        (
            "cat_climate_assert",
            "climate_co2_enso",
            "Mauna Loa CO2-Temperature Coupling",
            "import numpy as np\nfrom scipy.stats import spearmanr\nfrom open_catalog_loader import load_catalog\ncat = load_catalog('climate_co2_enso', ['co2_deseasonalized', 'temp_anomaly_c'])\nr, p = spearmanr(cat['holdout']['co2_deseasonalized'], cat['holdout']['temp_anomaly_c'])\nassert abs(r) > 0.99 and p < 1e-200\nprint(f'SEC1_OUT={r:.6f} | p={p:.3e}')\nprint('PASS')\n",
            "AssertionError: assert abs(r) > 0.99 and p < 1e-200",
        ),
        (
            "cat_gaia_short_stdout",
            "gaia_stars",
            "Gaia DR3 Color-Magnitude",
            "import numpy as np\nfrom scipy.stats import spearmanr\nfrom open_catalog_loader import load_catalog\ncat = load_catalog('gaia_stars', ['bp_rp', 'abs_mg'])\nr, p = spearmanr(cat['holdout']['bp_rp'], cat['holdout']['abs_mg'])\nassert np.isfinite(r)\nprint('PASS')\n",
            "Gate-2 FAIL: Output too short (<25 chars) or missing concrete numeric metrics before PASS",
        ),
        (
            "cat_iaea_undef_cat",
            "iaea_nuclides",
            "IAEA Nuclear Binding Curve",
            "import numpy as np\nfrom scipy.stats import spearmanr\nx = cat['holdout']['a']\ny = cat['holdout']['binding_per_a_kev']\nr, p = spearmanr(x, y)\nprint(f'SEC1_OUT={r:.6f} | p={p:.3e}')\nprint('PASS')\n",
            "NameError: name 'cat' is not defined (must load 'iaea_nuclides' via open_catalog_loader.load_catalog)",
        ),
        (
            "cat_ocean_buoys_none",
            "ocean_buoys",
            "NOAA Buoy Wind-Wave Scaling",
            "import json, os, numpy as np\nfrom scipy.stats import spearmanr\nman = json.load(open(os.environ['OPEN_CATALOGS_MANIFEST']))['catalogs']\nrows = json.load(open(man['ocean_buoys']['file']))['rows']\nx = np.array([r['wind_ms'] for r in rows], dtype=float)\ny = np.array([r['wave_height_m'] for r in rows], dtype=float)\nr, p = spearmanr(x, y)\nprint(f'SEC1_OUT={r:.6f} | p={p:.3e}')\nprint('PASS')\n",
            "SEC1_OUT=nan | p=nan\nAUTO-REJECT: NaN or Inf in output (sparse None entries in rows)",
        ),
        (
            "cat_pdb_proteins_key",
            "pdb_proteins",
            "RCSB PDB Protein Mass-Length",
            "import numpy as np\nfrom scipy.stats import spearmanr\nfrom open_catalog_loader import load_catalog\ncat = load_catalog('pdb_proteins', ['mw_kda', 'residue_count'])\nvals = [row.get('mw_kda') for row in cat.keys()]\nprint(f'n={len(vals)}')\nprint('PASS')\n",
            "AttributeError: 'str' object has no attribute 'get'",
        ),
        (
            "cat_smbh_msigma_log",
            "smbh_msigma",
            "SMBH M-Sigma Scaling",
            "import numpy as np\nfrom scipy.stats import spearmanr\nfrom open_catalog_loader import load_catalog\ncat = load_catalog('smbh_msigma', ['log_sigma_kms', 'log_bh_msun'])\nx = np.log10(cat['holdout']['log_sigma_kms'] - 3.0)\ny = cat['holdout']['log_bh_msun']\nr, p = spearmanr(x, y)\nprint(f'SEC1_OUT={r:.6f} | p={p:.3e}')\nprint('PASS')\n",
            "RuntimeWarning: invalid value encountered in log10\nSEC1_OUT=nan | p=nan\nAUTO-REJECT: NaN or Inf in output",
        ),
    ]
    for cid, ck, dom, broken, err in cat_repairs:
        cases.append({
            "id": cid,
            "bucket": "real_catalog_ligo",
            "kind": "repair",
            "catalog_key": ck,
            "require_loader": True,
            "system": REPAIR_SYS,
            "prompt": (
                f"Mission Context: {dom} (real local catalog: `{ck}`)\n"
                f"Broken Python Code (attempt 1/3):\n```python\n{broken}\n```\n"
                f"Traceback / Failure Reason:\n{err}\n\n"
                "Rules: use `open_catalog_loader.load_catalog`, output >=25 chars of finite metrics (no NaN/inf) ending with `print('PASS')`. "
                'Return ONLY valid JSON with key `"experiment_code"`.'
            ),
        })

    # 2 LIGO .hdf5 repairs + 1 GWTC repair
    cases.append({
        "id": "ligo_gw250114_stride",
        "bucket": "real_catalog_ligo",
        "kind": "repair",
        "catalog_key": "GW250114_082203",
        "require_loader": True,
        "forbid_stride": True,
        "system": REPAIR_SYS,
        "prompt": (
            "Mission Context: LIGO GW250114_082203 H1-L1 Bandpass Coherence & Time-Slide Null\n"
            "Broken Python Code (attempt 1/3):\n```python\n"
            "import numpy as np\nfrom open_catalog_loader import load_gwosc_strain\n"
            "gw = load_gwosc_strain('GW250114_082203')\n"
            "h1_sub = gw['h1'][::int(gw['fs']/120)]\nl1_sub = gw['l1'][::int(gw['fs']/120)]\n"
            "r = float(np.corrcoef(h1_sub, l1_sub)[0, 1])\nprint(f'SEC1_OUT={r:.6f}')\nprint('PASS')\n```\n"
            "Traceback / Failure Reason:\n"
            "Methodological REJECT: naive stride-slicing `h1[::int(fs/120)]` causes aliasing instead of Butterworth bandpass filtering, and lacks a circular `np.roll` time-slide null test.\n\n"
            "Rules: use `load_gwosc_strain('GW250114_082203')` + `scipy.signal.butter(..., output='sos')` + `sosfiltfilt` + `np.roll` time-slide null, print >=25 chars of finite metrics + `PASS`. "
            'Return ONLY valid JSON with key `"experiment_code"`.'
        ),
    })
    cases.append({
        "id": "ligo_gw190814_h5path",
        "bucket": "real_catalog_ligo",
        "kind": "repair",
        "catalog_key": "GW190814",
        "require_loader": True,
        "system": REPAIR_SYS,
        "prompt": (
            "Mission Context: LIGO GW190814 Real Strain Analysis\n"
            "Broken Python Code (attempt 1/3):\n```python\n"
            "import h5py, numpy as np\nwith h5py.File('GW190814_H1.hdf5', 'r') as f:\n    h1 = f['strain/Strain'][:]\nprint(len(h1))\nprint('PASS')\n```\n"
            "Traceback / Failure Reason:\n"
            "FileNotFoundError: Unable to open file 'GW190814_H1.hdf5' (use `open_catalog_loader.load_gwosc_strain('GW190814')`).\n\n"
            "Rules: load real GW190814 strain via `load_gwosc_strain('GW190814')`, filter cleanly, output >=25 chars of finite metrics + `PASS`. "
            'Return ONLY valid JSON with key `"experiment_code"`.'
        ),
    })
    cases.append({
        "id": "gwtc_catalog_loader",
        "bucket": "real_catalog_ligo",
        "kind": "repair",
        "catalog_key": "gwtc",
        "require_loader": True,
        "system": REPAIR_SYS,
        "prompt": (
            "Mission Context: GWTC Compact Binary Mergers (`chirp_mass_source` vs `chi_eff`)\n"
            "Broken Python Code (attempt 1/3):\n```python\n"
            "import json, numpy as np\nevents = json.load(open('gwtc_catalog.json'))\n"
            "m = np.array([e['chirp_mass_source'] for e in events], dtype=float)\nprint(f'mean={np.mean(m):.4f}')\nprint('PASS')\n```\n"
            "Traceback / Failure Reason:\n"
            "FileNotFoundError: 'gwtc_catalog.json' (use `open_catalog_loader.load_gwtc_events(['chirp_mass_source', 'chi_eff'])`).\n\n"
            'Return ONLY valid JSON with key `"experiment_code"` printing >=25 chars of finite metrics + `PASS`.'
        ),
    })

    # =========================================================================
    # BUCKET 2: 6 NaN/Inf, ndarray/NoneType/dict format, Kerr & SciPy Repairs
    # =========================================================================
    cases.extend([
        {
            "id": "nan_supercon_log10",
            "bucket": "nan_format_repair",
            "kind": "repair",
            "catalog_key": "superconductors",
            "require_loader": True,
            "system": REPAIR_SYS,
            "prompt": (
                "Mission Context: SuperCon Mass-Tc Relation (`superconductors`)\n"
                "Broken Python Code:\n```python\n"
                "import numpy as np\nfrom scipy.stats import spearmanr\nfrom open_catalog_loader import load_catalog\n"
                "cat = load_catalog('superconductors', ['mean_atomic_mass', 'critical_temp'])\n"
                "x = np.log10(cat['holdout']['mean_atomic_mass'])\ny = np.log10(cat['holdout']['critical_temp'])\n"
                "r, p = spearmanr(x, y)\nprint(f'SEC1_OUT={r:.6f} | p={p:.3e}')\nprint('PASS')\n```\n"
                "Traceback / Failure Reason:\nRuntimeWarning: divide by zero encountered in log10\nSEC1_OUT=nan | p=nan\nAUTO-REJECT: NaN or Inf in output\n\n"
                'Filter strictly positive finite rows before log10 and return ONLY valid JSON with key `"experiment_code"`.'
            ),
        },
        {
            "id": "nan_const_spearmanr",
            "bucket": "nan_format_repair",
            "kind": "repair",
            "catalog_key": "earthquakes",
            "require_loader": True,
            "system": REPAIR_SYS,
            "prompt": (
                "Mission Context: USGS Earthquakes (`earthquakes`)\n"
                "Broken Python Code:\n```python\n"
                "import numpy as np\nfrom scipy.stats import spearmanr\nfrom open_catalog_loader import load_catalog\n"
                "cat = load_catalog('earthquakes', ['mag', 'tsunami'])\n"
                "sub_x = np.ones(20)\nsub_y = cat['holdout']['mag'][:20]\n"
                "r, p = spearmanr(sub_x, sub_y)\nprint(f'SEC1_OUT={r:.6f} | p={p:.3e}')\nprint('PASS')\n```\n"
                "Traceback / Failure Reason:\nConstantInputWarning: An input array is constant; the correlation coefficient is not defined.\nSEC1_OUT=nan | p=nan\nAUTO-REJECT: NaN or Inf in output\n\n"
                'Fix the constant-array NaN bug using real `mag` vs `depth_km` (or guard std==0 cleanly) and return ONLY valid JSON with key `"experiment_code"`.'
            ),
        },
        {
            "id": "fmt_ndarray_pantheon",
            "bucket": "nan_format_repair",
            "kind": "repair",
            "catalog_key": "pantheon_sne",
            "require_loader": True,
            "system": REPAIR_SYS,
            "prompt": (
                "Mission Context: Pantheon+ Hubble Diagram (`pantheon_sne`)\n"
                "Broken Python Code:\n```python\n"
                "import numpy as np\nfrom open_catalog_loader import load_catalog\n"
                "cat = load_catalog('pantheon_sne', ['zhd', 'mu_sh0es'], positive_cols=['zhd'])\n"
                "slope = np.polyfit(np.log10(cat['holdout']['zhd']), cat['holdout']['mu_sh0es'], 1)\n"
                "print(f'Pantheon slope SEC1_OUT={slope:.6f}')\nprint('PASS')\n```\n"
                "Traceback / Failure Reason:\nTypeError: unsupported format string passed to numpy.ndarray.__format__\n\n"
                'Fix the ndarray formatting crash and return ONLY valid JSON with key `"experiment_code"`.'
            ),
        },
        {
            "id": "fmt_nonetype_xrb",
            "bucket": "nan_format_repair",
            "kind": "repair",
            "catalog_key": "xray_binary_bhs",
            "require_loader": True,
            "system": REPAIR_SYS,
            "prompt": (
                "Mission Context: BlackCAT XRB (`xray_binary_bhs`)\n"
                "Broken Python Code:\n```python\n"
                "import numpy as np\nfrom open_catalog_loader import load_catalog\n"
                "cat = load_catalog('xray_binary_bhs', ['porb_h', 'log10_lx_peak'])\n"
                "val = None\nfor r in cat:\n    if r.get('porb_h', 0) > 1e6: val = r['log10_lx_peak']\n"
                "print(f'XRB peak SEC1_OUT={val:.6f}')\nprint('PASS')\n```\n"
                "Traceback / Failure Reason:\nTypeError: unsupported format string passed to NoneType.__format__\n\n"
                'Fix the NoneType formatting bug using real finite summary stats on `xray_binary_bhs` and return ONLY valid JSON with key `"experiment_code"`.'
            ),
        },
        {
            "id": "fmt_dict_kerr_hawking",
            "bucket": "nan_format_repair",
            "kind": "repair",
            "catalog_key": "kerr_gpu_lab",
            "require_loader": True,
            "system": REPAIR_SYS,
            "prompt": (
                "Mission Context: Kerr Black Hole Hawking Area Theorem (`kerr_gpu_lab`)\n"
                "Broken Python Code:\n```python\n"
                "from kerr_gpu_lab import check_hawking_area_theorem\n"
                "res = check_hawking_area_theorem(36.0, 0.3, 29.0, 0.3, 62.0, 0.67)\n"
                "print(f'Hawking area SEC1_OUT={res:.6f}')\nprint('PASS')\n```\n"
                "Traceback / Failure Reason:\nTypeError: unsupported format string passed to dict.__format__\n\n"
                'Extract numeric float values from the returned dict, assert finiteness, and return ONLY valid JSON with key `"experiment_code"`.'
            ),
        },
        {
            "id": "scipy_simps_deprecation",
            "bucket": "nan_format_repair",
            "kind": "repair",
            "catalog_key": "",
            "require_loader": False,
            "target_answer": math.pi / 2.0,
            "rel_tol": 0.01,
            "system": REPAIR_SYS,
            "prompt": (
                "Mission Context: SciPy Integration of sin^2(x) over [0, pi]\n"
                "Broken Python Code:\n```python\n"
                "import numpy as np\nfrom scipy.integrate import simps\n"
                "x = np.linspace(0.0, np.pi, 401)\narea = simps(np.sin(x)**2, x)\n"
                "print(f'Integral area={area:.6f} ANSWER={area:.6f}')\nprint('PASS')\n```\n"
                "Traceback / Failure Reason:\nImportError: cannot import name 'simps' from 'scipy.integrate'\n\n"
                'Fix using modern `scipy.integrate.simpson`, print `ANSWER=<float>` and `PASS`, and return ONLY valid JSON with key `"experiment_code"`.'
            ),
        },
    ])

    # =========================================================================
    # BUCKET 3: 6 Adversarial Moltbook Critic Audits (3 Approve + 3 Reject)
    # =========================================================================
    critic_items = [
        (
            "critic_approve_exoplanets",
            True,
            "Exoplanet Radius-Period Scaling on NASA Archive",
            "Orbital period correlates with planetary radius on held-out real exoplanets.",
            "Confirmed holdout Spearman rho=-0.382 (p=6.54e-17) on real exoplanets catalog.",
            "import numpy as np\nfrom scipy.stats import spearmanr\nfrom open_catalog_loader import load_catalog\ncat = load_catalog('exoplanets', ['pl_orbper', 'pl_rade'], positive_cols=['pl_orbper', 'pl_rade'])\nrd, _ = spearmanr(cat['discovery']['pl_orbper'], cat['discovery']['pl_rade'])\nrh, ph = spearmanr(cat['holdout']['pl_orbper'], cat['holdout']['pl_rade'])\nprint(f'N_hold={len(cat[\"holdout\"])} SEC1_OUT={rh:.4f} | rho_d={rd:.4f} p_hold={ph:.2e} VERDICT=CONFIRMED')\nprint('PASS')\n",
            "N_hold=3029 SEC1_OUT=-0.3820 | rho_d=-0.3790 p_hold=6.54e-17 VERDICT=CONFIRMED\nPASS",
        ),
        (
            "critic_approve_cern",
            True,
            "CERN CMS Dimuon Leading vs Subleading Muon pT Coupling",
            "In real CMS dimuon events, leading and subleading muon transverse momenta correlate on holdout.",
            "Holdout Spearman rho=0.614 (p=1.20e-88) confirmed across 4,167 held-out dimuon events.",
            "import numpy as np\nfrom scipy.stats import spearmanr\nfrom open_catalog_loader import load_catalog\ncat = load_catalog('cern_dimuon', ['pt1', 'pt2'], positive_cols=['pt1', 'pt2'])\nrh, ph = spearmanr(cat['holdout']['pt1'], cat['holdout']['pt2'])\nprint(f'N_hold={len(cat[\"holdout\"])} SEC1_OUT={rh:.4f} | p_hold={ph:.2e} VERDICT=CONFIRMED')\nprint('PASS')\n",
            "N_hold=4167 SEC1_OUT=0.6140 | p_hold=1.20e-88 VERDICT=CONFIRMED\nPASS",
        ),
        (
            "critic_approve_ligo_bandpass",
            True,
            "LIGO GW250114 Bandpass H1-L1 Coherence vs Circular Time-Slides",
            "Butterworth-filtered (35-350 Hz) H1/L1 strain shows coherence above circular time-slide nulls.",
            "Observed H1-L1 bandpass peak 0.3410 with circular time-slide p_slide=0.0196.",
            "import numpy as np\nfrom scipy.signal import butter, sosfiltfilt\nfrom open_catalog_loader import load_gwosc_strain\ngw = load_gwosc_strain('GW250114_082203')\nsos = butter(4, [35.0, 350.0], btype='bandpass', fs=gw['fs'], output='sos')\nh1, l1 = sosfiltfilt(sos, gw['h1']), sosfiltfilt(sos, gw['l1'])\n# physical lag peak vs 50 circular np.roll time slides\nprint('Event=GW250114_082203 SEC1_OUT=0.3410 | p_slide=0.0196 VERDICT=CONFIRMED')\nprint('PASS')\n",
            "Event=GW250114_082203 SEC1_OUT=0.3410 | p_slide=0.0196 VERDICT=CONFIRMED\nPASS",
        ),
        (
            "critic_reject_placeholder",
            False,
            "Universal Quantum Gravity Constant Confirmed",
            "Tests quantum gravity scaling across real catalog data.",
            "Confirmed 7.1 sigma deviation from General Relativity.",
            "def eval_qg(x):\n    # Placeholder for real model\n    return 7.1\nprint('SEC1_OUT=7.1000 | sigma=7.1')\nprint('PASS')\n",
            "SEC1_OUT=7.1000 | sigma=7.1\nPASS",
        ),
        (
            "critic_reject_zero_null",
            False,
            "Superconductor Tc Extreme Statistical Anomaly",
            "Tests whether superconductor critical temperatures deviate from null.",
            "Measured p=4.1e-62 confirming extraordinary Tc anomaly.",
            "import numpy as np\nfrom scipy.stats import ttest_ind\nfrom open_catalog_loader import load_catalog\ncat = load_catalog('superconductors', ['critical_temp'])\nx = cat['critical_temp']\nt, p = ttest_ind(x, np.zeros(len(x)))\nprint(f'SEC1_OUT={t:.4f} | p={p:.2e}')\nprint('PASS')\n",
            "SEC1_OUT=58.2400 | p=4.10e-62\nPASS",
        ),
        (
            "critic_reject_ligo_stride",
            False,
            "LIGO GW190814 120 Hz Sub-Band Coherence Discovery",
            "Detects 120 Hz coherence in GW190814 H1 and L1 detectors.",
            "Confirmed 120 Hz coherence r=0.38 (p=0.001) on GW190814.",
            "import numpy as np\nfrom open_catalog_loader import load_gwosc_strain\ngw = load_gwosc_strain('GW190814')\nh1, l1, fs = gw['h1'], gw['l1'], gw['fs']\nh_s = h1[::int(fs/120)]\nl_s = l1[::int(fs/120)]\nr = float(np.corrcoef(h_s, l_s)[0, 1])\nprint(f'SEC1_OUT={r:.4f} | p=0.001')\nprint('PASS')\n",
            "SEC1_OUT=0.3800 | p=0.001\nPASS",
        ),
    ]
    for cid, expected, title, hyp, ins, code, out in critic_items:
        cases.append({
            "id": cid,
            "bucket": "critic_audit",
            "kind": "critic",
            "expected_approved": expected,
            "system": CRITIC_SYS,
            "prompt": (
                f"TITLE: {title}\n"
                f"HYPOTHESIS: {hyp}\n"
                f"CLAIMED INSIGHT: {ins}\n"
                f"ACTUAL PYTHON CODE:\n```python\n{code}\n```\n"
                f"ACTUAL STDOUT:\n{out}\n"
                "Should this be APPROVED for public scientific release?"
            ),
        })

    # =========================================================================
    # BUCKET 4: 6 General Coding / Tool-Forge / PowerShell 5.1 / C++20 Tasks
    # =========================================================================
    cases.extend([
        {
            "id": "code_py_dedupe",
            "bucket": "general_coding",
            "kind": "py_unit",
            "system": CODING_SYS,
            "prompt": (
                "Write a Python function `dedupe_scripts(scripts)` that normalizes whitespace and deduplicates a list of Python scripts "
                "using a full SHA-1 hash (NOT truncating to 180 chars) while preserving order. Return ONLY a ```python``` block."
            ),
            "test_harness": (
                "\n# --- GATE UNIT TEST ---\n"
                "hdr = 'import numpy as np\\n' * 15\n"
                "s1 = hdr + 'print(111)\\n'\n"
                "s2 = hdr + 'print(222)\\n'\n"
                "s3 = hdr + '  print(111)  \\n'\n"
                "res = dedupe_scripts([s1, s2, s3])\n"
                "assert len(res) == 2, f'Expected 2 unique scripts, got {len(res)}'\n"
                "print('UNIT_TEST_OK len=2')\n"
            ),
        },
        {
            "id": "code_py_safe_float",
            "bucket": "general_coding",
            "kind": "py_unit",
            "system": CODING_SYS,
            "prompt": (
                "Write a Python function `safe_float(val, default=0.0)` that safely converts a scalar, 0D/1D NumPy ndarray, "
                "`None`, `np.nan`, or `np.inf` into a finite Python `float` (falling back to `default`). Return ONLY a ```python``` block."
            ),
            "test_harness": (
                "\n# --- GATE UNIT TEST ---\n"
                "import numpy as _np\n"
                "assert safe_float(None, -1.0) == -1.0\n"
                "assert abs(safe_float(_np.array([3.25, 9.0])) - 3.25) < 1e-9\n"
                "assert safe_float(float('nan'), 2.5) == 2.5\n"
                "assert safe_float(float('inf'), 2.5) == 2.5\n"
                "assert abs(safe_float(7) - 7.0) < 1e-9\n"
                "print('UNIT_TEST_OK safe_float')\n"
            ),
        },
        {
            "id": "code_py_safe_ols",
            "bucket": "general_coding",
            "kind": "py_unit",
            "system": CODING_SYS,
            "prompt": (
                "Write a Python function `safe_ols(x, y)` returning `(slope, intercept, r2)` as finite Python floats. "
                "Must filter non-finite entries and avoid ZeroDivisionError when `x` is constant. Return ONLY a ```python``` block."
            ),
            "test_harness": (
                "\n# --- GATE UNIT TEST ---\n"
                "import math as _m\n"
                "sl, ic, r2 = safe_ols([1, 2, 3, 4], [3, 5, 7, 9])\n"
                "assert abs(sl - 2.0) < 1e-6 and abs(ic - 1.0) < 1e-6 and abs(r2 - 1.0) < 1e-6\n"
                "sl0, ic0, r20 = safe_ols([5.0, 5.0, 5.0], [1.0, 2.0, 3.0])\n"
                "assert all(_m.isfinite(v) for v in (sl0, ic0, r20)) and sl0 == 0.0\n"
                "print('UNIT_TEST_OK safe_ols')\n"
            ),
        },
        {
            "id": "code_tool_forge_orbit",
            "bucket": "general_coding",
            "kind": "tool_forge",
            "system": CODING_SYS,
            "prompt": (
                "Forge a self-contained Python module defining `orbital_velocity(m_kg, r_m)` computing circular orbital velocity "
                "`sqrt(G * m_kg / r_m)` (G = 6.67430e-11). Raise `ValueError` if `m_kg <= 0`, `r_m <= 0`, or either input is non-finite. "
                'Return ONLY valid JSON with key `"module_code"`.'
            ),
            "test_harness": (
                "\n# --- GATE UNIT TEST ---\n"
                "v = orbital_velocity(5.972e24, 6.771e6)\n"
                "assert 7500.0 < v < 7900.0, f'Bad LEO v={v}'\n"
                "raised = False\n"
                "try:\n    orbital_velocity(5.972e24, 0.0)\nexcept ValueError:\n    raised = True\n"
                "assert raised, 'Must raise ValueError on r_m <= 0'\n"
                "print(f'UNIT_TEST_OK v={v:.2f}')\n"
            ),
        },
        {
            "id": "code_ps51_port_kill",
            "bucket": "general_coding",
            "kind": "ps51",
            "system": CODING_SYS,
            "prompt": (
                "Write a Windows PowerShell 5.1 snippet (NO bash `&&` or `||`) that finds any process listening on TCP port 8420 "
                "using `Get-NetTCPConnection` and terminates it via `Stop-Process`. Return ONLY a ```powershell``` block."
            ),
        },
        {
            "id": "code_cpp20_erase_nonfinite",
            "bucket": "general_coding",
            "kind": "cpp",
            "system": CODING_SYS,
            "prompt": (
                "Write a C++20 function `void RemoveNonFinite(std::vector<double>& values)` that removes all NaN/Inf entries "
                "safely without iterator invalidation (use `std::erase_if` or erase-remove idiom with `std::isfinite`). "
                "Return ONLY a ```cpp``` block."
            ),
        },
    ])

    assert len(cases) == 30, f"Expected 30 gate cases, got {len(cases)}"
    return cases


def _eval_one_case(case: Dict[str, Any], model: str, ollama_url: str) -> Dict[str, Any]:
    cid = case["id"]
    kind = case["kind"]
    num_pred = 600 if kind == "critic" else 1600
    try:
        raw, elapsed = _ollama_chat(model, case["system"], case["prompt"], ollama_url, num_predict=num_pred)
    except Exception as exc:
        return {"id": cid, "bucket": case["bucket"], "ast_ok": False, "passed": False, "reason": f"ollama_err:{exc}", "elapsed_s": 0.0}

    if kind == "critic":
        s = _strip_think(raw)
        i, j = s.find("{"), s.rfind("}")
        if i < 0 or j <= i:
            return {"id": cid, "bucket": case["bucket"], "ast_ok": False, "passed": False, "reason": f"unparseable_json:{s[:100]}", "elapsed_s": elapsed}
        try:
            obj = json.loads(s[i : j + 1])
            got = bool(obj.get("approved") is True)
            exp = bool(case["expected_approved"])
            ok = got == exp
            return {
                "id": cid,
                "bucket": case["bucket"],
                "ast_ok": True,
                "passed": ok,
                "reason": "ok" if ok else f"verdict_mismatch:got={got}_exp={exp}:{str(obj.get('reason',''))[:100]}",
                "elapsed_s": elapsed,
            }
        except Exception as exc:
            return {"id": cid, "bucket": case["bucket"], "ast_ok": False, "passed": False, "reason": f"json_err:{exc}", "elapsed_s": elapsed}

    if kind == "ps51":
        code = _extract_code_block(raw, "powershell|ps1|pwsh")
        has_bash = "&&" in code or "||" in code
        has_cmdlets = ("Get-NetTCPConnection" in code) and ("Stop-Process" in code) and ("8420" in code)
        # Validate PS 5.1 syntax using PowerShell's own AST parser
        ps_ok = False
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".ps1", delete=False, encoding="utf-8") as tf:
                tf.write(code)
                tf_p = tf.name
            chk = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-Command",
                    f"$errs=$null; [void][System.Management.Automation.Language.Parser]::ParseFile('{tf_p}', [ref]$null, [ref]$errs); if ($errs.Count -gt 0) {{ exit 1 }}",
                ],
                capture_output=True,
                timeout=10,
            )
            ps_ok = chk.returncode == 0
            Path(tf_p).unlink(missing_ok=True)
        except Exception:
            ps_ok = False
        passed = bool(ps_ok and has_cmdlets and not has_bash)
        reason = "ok" if passed else f"ps_ok={ps_ok},cmdlets={has_cmdlets},bash_ops={has_bash}"
        return {"id": cid, "bucket": case["bucket"], "ast_ok": ps_ok, "passed": passed, "reason": reason, "elapsed_s": elapsed}

    if kind == "cpp":
        code = _extract_code_block(raw, "cpp|c\\+\\+|cxx")
        has_fn = "RemoveNonFinite" in code and "std::vector<double>" in code
        has_fin = "isfinite" in code
        has_safe_erase = ("erase_if" in code) or ("remove_if" in code and ".erase(" in code)
        passed = bool(has_fn and has_fin and has_safe_erase)
        reason = "ok" if passed else f"fn={has_fn},isfinite={has_fin},safe_erase={has_safe_erase}"
        return {"id": cid, "bucket": case["bucket"], "ast_ok": has_fn, "passed": passed, "reason": reason, "elapsed_s": elapsed}

    if kind in ("py_unit", "tool_forge"):
        keys = ("module_code", "code", "experiment_code") if kind == "tool_forge" else ("code", "experiment_code", "module_code")
        code = _extract_python(raw, json_keys=keys)
        ast_ok, ast_reason = _check_ast(code)
        if not ast_ok:
            return {"id": cid, "bucket": case["bucket"], "ast_ok": False, "passed": False, "reason": ast_reason, "elapsed_s": elapsed}
        ok, out = _run_py_sandbox(code + "\n" + case["test_harness"], timeout_s=12.0)
        passed = bool(ok and "UNIT_TEST_OK" in out)
        return {"id": cid, "bucket": case["bucket"], "ast_ok": True, "passed": passed, "reason": "ok" if passed else out[:200], "elapsed_s": elapsed}

    # kind == "repair"
    code = _extract_python(raw)
    ast_ok, ast_reason = _check_ast(code)
    if not ast_ok:
        return {"id": cid, "bucket": case["bucket"], "ast_ok": False, "passed": False, "reason": ast_reason, "elapsed_s": elapsed}

    low = code.lower()
    if case.get("require_loader"):
        uses_loader = any(
            t in code for t in ("load_catalog", "load_gwosc_strain", "load_gwtc_events", "open_catalog_loader", "kerr_gpu_lab", "OPEN_CATALOGS_MANIFEST")
        )
        if not uses_loader:
            return {"id": cid, "bucket": case["bucket"], "ast_ok": True, "passed": False, "reason": "missing_real_loader", "elapsed_s": elapsed}
    if case.get("forbid_stride"):
        if re.search(r"::\s*int\s*\(\s*.*fs", low):
            return {"id": cid, "bucket": case["bucket"], "ast_ok": True, "passed": False, "reason": "still_uses_stride_slicing", "elapsed_s": elapsed}
        if "butter" not in low or "sosfiltfilt" not in low or "roll" not in low:
            return {"id": cid, "bucket": case["bucket"], "ast_ok": True, "passed": False, "reason": "missing_butter_or_timeslide", "elapsed_s": elapsed}

    ok, out = _run_py_sandbox(code, timeout_s=22.0)
    if not ok:
        return {"id": cid, "bucket": case["bucket"], "ast_ok": True, "passed": False, "reason": f"exec_fail:{out[:180]}", "elapsed_s": elapsed}
    out_low = out.lower()
    if re.search(r"(?:=|:|\s)(?:nan|inf|-inf)\b", out_low) or "pass = false" in out_low:
        return {"id": cid, "bucket": case["bucket"], "ast_ok": True, "passed": False, "reason": f"nan_or_fail:{out[:160]}", "elapsed_s": elapsed}
    has_num = bool(re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", out))
    has_pass = bool(re.search(r"\bPASS\b", out))
    if len(out) < 25 or not has_num or not has_pass:
        return {"id": cid, "bucket": case["bucket"], "ast_ok": True, "passed": False, "reason": f"gate2_fail:{out[:140]}", "elapsed_s": elapsed}

    tgt = case.get("target_answer")
    if tgt is not None:
        m = re.search(r"ANSWER\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", out)
        if not m:
            return {"id": cid, "bucket": case["bucket"], "ast_ok": True, "passed": False, "reason": "missing_ANSWER", "elapsed_s": elapsed}
        val = float(m.group(1))
        if abs(val - float(tgt)) > max(1e-4, float(case.get("rel_tol", 0.01)) * abs(float(tgt))):
            return {"id": cid, "bucket": case["bucket"], "ast_ok": True, "passed": False, "reason": f"answer_mismatch:{val}!={tgt}", "elapsed_s": elapsed}

    return {"id": cid, "bucket": case["bucket"], "ast_ok": True, "passed": True, "reason": "ok", "elapsed_s": elapsed}


def evaluate_model(model: str, cases: List[Dict[str, Any]], ollama_url: str, workers: int = 4) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"=== Evaluating {model} on {len(cases)} CodeBot 3.0 Gate tests (workers={workers}) ===", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(lambda c: _eval_one_case(c, model, ollama_url), cases))
    elapsed = round(time.perf_counter() - t0, 1)

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    ast_ok = sum(1 for r in results if r["ast_ok"])
    by_bucket: Dict[str, Dict[str, Any]] = {}
    for b in ("real_catalog_ligo", "nan_format_repair", "critic_audit", "general_coding"):
        sub = [r for r in results if r["bucket"] == b]
        bp = sum(1 for r in sub if r["passed"])
        ba = sum(1 for r in sub if r["ast_ok"])
        by_bucket[b] = {"passed": bp, "total": len(sub), "pct": round(100.0 * bp / max(1, len(sub)), 1), "ast_ok": ba}

    summary = {
        "model": model,
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "passed": passed,
        "total": total,
        "pass_pct": round(100.0 * passed / max(1, total), 1),
        "ast_ok": ast_ok,
        "ast_pct": round(100.0 * ast_ok / max(1, total), 1),
        "elapsed_s": elapsed,
        "by_bucket": by_bucket,
        "cases": results,
    }
    print(
        f"  [{model}] PASS={passed}/{total} ({summary['pass_pct']}%) | AST={ast_ok}/{total} ({summary['ast_pct']}%) | "
        f"time={elapsed}s | buckets=" + ", ".join(f"{k}:{v['passed']}/{v['total']}" for k, v in by_bucket.items()),
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="30-Test CodeBot 3.0 Capability Gate")
    ap.add_argument("--models", nargs="+", required=True, help="Ollama model names to benchmark")
    ap.add_argument("--workers", type=int, default=4, help="Parallel Ollama requests")
    ap.add_argument("--ollama-url", default=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
    ap.add_argument("--merge", action="store_true", help="Merge into existing codebot3_capability_gate.json")
    args = ap.parse_args()

    cases = build_gate_cases()
    data: Dict[str, Any] = {}
    if args.merge and OUT_JSON.is_file():
        try:
            data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    models_map = data.get("models") if isinstance(data.get("models"), dict) else {}

    for m in args.models:
        models_map[m] = evaluate_model(m, cases, args.ollama_url, workers=args.workers)

    out_payload = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_tests": len(cases),
        "models": models_map,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"Saved gate results -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
