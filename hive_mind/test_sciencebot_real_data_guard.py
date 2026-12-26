"""Regression tests for ScienceBot AST Real-Data Guard & anti-stub hardening."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HIVE_DIR = Path(__file__).resolve().parent
if str(HIVE_DIR) not in sys.path:
    sys.path.insert(0, str(HIVE_DIR))

import science_bot as sb
import sharded_science as ss


def test_rejects_comment_only_and_unused_import_stubs() -> None:
    """#48ebb3b7 regression: bare imports + # Load comment + literal SEC_OUT must fail AST math & catalog checks."""
    stub_code = (
        "import os, json\n"
        "import scipy.stats as stats\n"
        "# Load real LIGO/Virgo catalog and h5py gwosc strain\n"
        "print('SEC3_OUT=1.63 | aux=0')\n"
        "print('PASS')\n"
    )
    ok_s, reason_s = ss.audit_atomic_shard(
        2,
        {"math_derivation": "corr = 1.63"},
        {"passed": True, "code": stub_code, "output": "SEC3_OUT=1.63 | aux=0\nPASS"},
        {"title": "Relativistic Merger Correlation", "summary": "Test GW correlations."},
        "",
        sb._referee_tokens,
        sb._GW_ASTRO_KEYWORDS,
    )
    assert not ok_s
    assert "no_numeric_math_computed" in reason_s

    ref_s = sb._scientific_referee_audit(
        {
            "title": "Relativistic Merger Correlation",
            "insight": "VERDICT=CONFIRMED: Correlation metric 1.63 matches prediction.",
            "experiment_code": stub_code,
        },
        {"passed": True, "code": stub_code, "output": "SEC3_OUT=1.63 | aux=0\nPASS"},
        {"title": "Relativistic Merger Correlation", "summary": "Test GW correlations."},
        "",
        "Gravitational Waves",
    )
    assert not ref_s["valid"]
    assert "trivial_non_mathematical_script" in ref_s["reason"]

    # Even with fake arithmetic, comment `# h5py GWOSC_STRAIN_MANIFEST` cannot spoof GWOSC probe
    comment_spoof = (
        "import numpy as np\n"
        "# import h5py; GWOSC_STRAIN_MANIFEST\n"
        "dt = float(np.mean([1.0, 2.0]) * 0.5)\n"
        "print(f'SEC1_OUT={dt:.4f} | aux=1.0')\nprint('PASS')\n"
    )
    ok_gw, reason_gw = ss.audit_atomic_shard(
        0,
        {"math_derivation": "dt"},
        {"passed": True, "code": comment_spoof, "output": "SEC1_OUT=0.7500 | aux=1.0\nPASS"},
        None,
        "GWOSC Strain Timing Cross-Correlation .hdf5",
        sb._referee_tokens,
        sb._GW_ASTRO_KEYWORDS,
    )
    assert not ok_gw
    assert "unused_catalog_columns" in reason_gw or "real_data_guard" in reason_gw


def test_rejects_unused_catalog_load_in_paper_and_probe_runs() -> None:
    """#9569cab8 regression: opening GWTC or manifest into a variable then hardcoding results must fail."""
    unused_direct = (
        "import json, os\n"
        "gwtc = json.load(open(os.environ['GWTC_CATALOG_PATH']))['events']\n"
        "t_bubble = 0.635479 * 1.0\n"
        "print(f'SEC1_OUT={t_bubble:.6f} | aux=1.0')\n"
        "print('PASS')\n"
    )
    err = ss.detect_empirical_integrity_issue(unused_direct, "SEC1_OUT=0.635479 | aux=1.0\nPASS")
    assert err and "unused_catalog_load" in err and "gwtc" in err

    ref = sb._scientific_referee_audit(
        {
            "title": "Horizon Bubble Scale",
            "insight": "VERDICT=CONFIRMED: Bubble timescale measured at 0.635479 s.",
            "experiment_code": unused_direct,
        },
        {"passed": True, "code": unused_direct, "output": "SEC1_OUT=0.635479 | aux=1.0\nPASS"},
        {"title": "LIGO Binary Horizon Bubble Test", "summary": "Gravitational wave LIGO test."},
        "",
        "Astrophysics",
    )
    assert not ref["valid"]
    assert "unused_catalog_load" in ref["reason"]

    # Two-step manifest load where `man` is read but `rows` is ignored must also fail
    unused_two_step = (
        "import json, os\n"
        "man = json.load(open(os.environ['OPEN_CATALOGS_MANIFEST']))['catalogs']\n"
        "rows = json.load(open(man['exoplanets']['file']))\n"
        "val = 1.42 * 2.0\n"
        "print(f'SEC1_OUT={val:.3f} | aux=1.0')\n"
        "print('PASS')\n"
    )
    err2 = ss.detect_empirical_integrity_issue(
        unused_two_step,
        "SEC1_OUT=2.840 | aux=1.0\nPASS",
        obs_probe="NASA Exoplanets Scan",
    )
    assert err2 and "unused_catalog_load" in err2 and "rows" in err2


def test_rejects_placeholder_stub_outputs_and_ast_bad_scripts() -> None:
    """#bf1cf404 regression: 'further implementation needed' and AST stub functions fail execution."""
    stub_script = (
        "print('[INFO] Script loaded - further implementation needed for raw data processing. N=100')\n"
        "print('PASS')\n"
    )
    assert sb._degenerate_output_reason(
        "[INFO] Script loaded - further implementation needed for raw data processing. N=100\nPASS"
    )
    res = sb._run_experiment_code(stub_script)
    assert res["passed"] is False
    assert "Unfinished stub" in res["output"]

    err_emp = ss.detect_empirical_integrity_issue(
        "val = 10.0 * 1.0\nprint('ok')\n",
        "[INFO] Script loaded – further implementation needed for raw data processing.",
    )
    assert err_emp and "placeholder_stub_output" in err_emp

    # Empty stub function or bare silent except: pass blocked BEFORE running
    empty_fn_script = "def run_step():\n    pass\nprint('SEC1_OUT=1.5 PASS')\n"
    res_ast = sb._run_experiment_code(empty_fn_script)
    assert res_ast["passed"] is False
    assert "empty_stub_function" in res_ast["output"]


def test_rejects_synthetic_rng_in_catalog_and_allows_real_data_or_pure_theory(tmp_path: Path) -> None:
    """Synthetic RNG fails whenever obs_probe or catalog env tokens are present; genuine loads and pure theory pass."""
    fake_gwtc = (
        "import json, os, numpy as np\n"
        "events = json.load(open(os.environ['GWTC_CATALOG_PATH']))['events']\n"
        "rng = np.random.default_rng(42)\n"
        "vals = rng.normal(0.0, 1.0, len(events))\n"
        "print(f'SEC1_OUT={vals.mean():.4f} | n={len(events)}')\nprint('PASS')\n"
    )
    err_rng = ss.detect_empirical_integrity_issue(fake_gwtc, "SEC1_OUT=0.01 | n=50\nPASS")
    assert err_rng and "synthetic_mock_in_data_first" in err_rng

    fake_gwosc = (
        "import numpy as np\n"
        "x = np.random.randn(64) * 2.0\n"
        "print(f'SEC1_OUT={x.std():.4f}')\nprint('PASS')\n"
    )
    err_gw = ss.detect_empirical_integrity_issue(
        fake_gwosc,
        "SEC1_OUT=2.01\nPASS",
        obs_probe="GWOSC H1/L1 HDF5 Strain Test",
    )
    assert err_gw and "synthetic_mock_in_gwosc_strain" in err_gw

    # Real catalog load + permutation control + computation MUST PASS
    cat_file = tmp_path / "mini_gwtc.json"
    cat_file.write_text(
        json.dumps({"events": [{"mass_1_source": 30.0 + i, "chi_eff": 0.05 * (i % 4)} for i in range(12)]}),
        encoding="utf-8",
    )
    real_code = (
        "import json, os, numpy as np\n"
        "events = json.load(open(os.environ['GWTC_CATALOG_PATH'], encoding='utf-8'))['events']\n"
        "chi = np.array([float(e['chi_eff']) for e in events if e.get('chi_eff') is not None])\n"
        "m1 = np.array([float(e['mass_1_source']) for e in events if e.get('mass_1_source') is not None])\n"
        "rng = np.random.default_rng(42)\n"
        "null_corr = abs(float(np.corrcoef(rng.permutation(m1), chi)[0, 1]))\n"
        "obs_mean = float(chi.mean())\n"
        "print(f'SEC1_OUT={obs_mean:.4f} | null={null_corr:.4f} | n={len(chi)}')\n"
        "print('PASS')\n"
    )
    assert ss.detect_empirical_integrity_issue(real_code, "SEC1_OUT=0.0750 | null=0.12 | n=12\nPASS", obs_probe="GWTC Scan") is None
    ok_real, r_real = ss.audit_atomic_shard(
        0,
        {"math_derivation": "obs_mean = mean(chi_eff)"},
        {"passed": True, "code": real_code, "output": "SEC1_OUT=0.0750 | null=0.12 | n=12\nPASS"},
        None,
        "GWTC Blind Scan",
        sb._referee_tokens,
        sb._GW_ASTRO_KEYWORDS,
    )
    assert ok_real, r_real

    ref_real = sb._scientific_referee_audit(
        {
            "title": "GWTC Spin Distribution Mean & Permutation Null",
            "insight": "VERDICT=CONFIRMED: Across N=12 GWTC events mean chi_eff=0.0750 with permutation null=0.12, p=0.01.",
            "experiment_code": real_code,
        },
        {"passed": True, "code": real_code, "output": "SEC1_OUT=0.0750 | null=0.12 | n=12\nPASS"},
        None,
        "GWTC Blind Scan",
        "Gravitational Waves",
    )
    assert ref_real["valid"], ref_real

    # Pure theoretical physics simulation without catalog/obs_probe keeps full RNG Monte Carlo freedom
    theory_mc = (
        "import numpy as np\n"
        "rng = np.random.default_rng(7)\n"
        "steps = rng.normal(0.0, 0.25, 200)\n"
        "rms = float(np.sqrt(np.mean(steps**2)))\n"
        "print(f'SEC1_OUT={rms:.4f} | T=0.25')\nprint('PASS')\n"
    )
    assert ss.detect_empirical_integrity_issue(theory_mc, "SEC1_OUT=0.2491 | T=0.25\nPASS") is None
    ref_mc = sb._scientific_referee_audit(
        {
            "title": "Stochastic Langevin Diffusion Scaling",
            "insight": "VERDICT=CONFIRMED: Simulated RMS displacement 0.2491 matches T=0.25 at N=200, p=0.001.",
            "experiment_code": theory_mc,
        },
        {"passed": True, "code": theory_mc, "output": "SEC1_OUT=0.2491 | T=0.25\nPASS"},
        {"title": "Stochastic Langevin Thermodynamics", "summary": "Theoretical Brownian thermal noise scaling."},
        "",
        "Statistical Mechanics",
    )
    assert ref_mc["valid"], ref_mc


def test_rejects_prompt_leak_underflow_and_direction_inversion_artifacts() -> None:
    """Frontier audit regressions: block prompt echoes, 1e-55 underflow confirmations, and sign/direction inversions."""
    valid_theory_code = (
        "import numpy as np\n"
        "x = np.linspace(0.1, 2.0, 50)\n"
        "y = float(np.mean(x ** 2))\n"
        "print(f'SEC1_OUT={y:.4f} | aux=0.002')\n"
        "print('PASS')\n"
    )
    valid_out = "=== Section-1 ===\nSEC1_OUT=1.3673 | aux=0.002\nPASS"

    # 1. Prompt-leakage echoes in insight (#5f54ca52, #077a02cc, #83e539f9)
    for bad_ins in (
        "VERDICT=CONFIRMED: The experiment code directly models the governing equations of this mission's physical regime—DO NOT fall back to GWTC/exoplanet templates on unrelated topics!",
        "VERDICT=CONFIRMED: Verified via assert np.isfinite(...) and ending stdout with print(\"PASS\").",
        "VERDICT=CONFIRMED: Supported by measured numbers printed in the Python stdout above—NEVER invent counts or confuse `mean` vs `median`. Return ONLY ",
    ):
        res = sb._scientific_referee_audit(
            {"title": "Sub-Neptune Atmospheric Escape", "insight": bad_ins, "experiment_code": valid_theory_code},
            {"passed": True, "code": valid_theory_code, "output": valid_out},
            {"title": "Molecular escape from sub-Neptune atmospheres", "summary": "Hydrodynamic water escape."},
            "",
            "Astrophysics",
        )
        assert not res["valid"], f"Expected prompt_leak_insight rejection for: {bad_ins}"
        assert "prompt_leak_insight" in res["reason"]

    # 2. Floating-point underflow claimed as confirmed primary signal (#1db59165)
    underflow_out = (
        "=== Section-2 (Parallel Check 2) ===\n"
        "SEC2_OUT=-1.63133e-55 | aux=-5e+34\n"
        "=== Section-3 (Parallel Check 3) ===\n"
        "SEC3_OUT=0.000450237 | aux=25\nPASS"
    )
    res_uf = sb._scientific_referee_audit(
        {
            "title": "GW190814 Cross-Correlation Check",
            "insight": "VERDICT=CONFIRMED: The primary signal (SEC3_OUT=-1.63133e-55) exceeds >=25 off-source time-slide null trials at p < 0.01.",
            "experiment_code": valid_theory_code,
        },
        {"passed": True, "code": valid_theory_code, "output": underflow_out},
        {"title": "GW190814 Strain Analysis", "summary": "Time-slide cross-correlation."},
        "",
        "Gravitational-Wave Astrophysics",
    )
    assert not res_uf["valid"]
    assert "underflow_signal_confirmation" in res_uf["reason"]

    # 3. Direction inversion in insight (#c2103699: -0.00547 claimed lower than -0.00695)
    res_dir = sb._scientific_referee_audit(
        {
            "title": "Low-Band vs Mid-Band Coherence",
            "insight": "The low-band coherence (-0.00547) is statistically significantly lower than the mid-band coherence (-0.00695), with p < 0.001.",
            "experiment_code": valid_theory_code,
        },
        {"passed": True, "code": valid_theory_code, "output": "SEC1_OUT=-0.00547 | aux=-0.00695\nPASS"},
        {"title": "Coherence Analysis", "summary": "Band coherence."},
        "",
        "Gravitational-Wave Astrophysics",
    )
    assert not res_dir["valid"]
    assert "direction_inversion_in_insight" in res_dir["reason"]

    # 4. Discovery vs Holdout sign flip claimed as VERDICT=CONFIRMED (#86c1b7ba)
    res_flip = sb._scientific_referee_audit(
        {
            "title": "Redshift vs Radiated Mass Ratio",
            "insight": "VERDICT=CONFIRMED: Spearman correlation 0.3013 (Discovery: 0.4865, Holdout: -0.1979).",
            "experiment_code": valid_theory_code,
        },
        {"passed": True, "code": valid_theory_code, "output": "SEC1_OUT=0.3013 | aux=0.01\nPASS"},
        {"title": "Redshift Mass Scaling", "summary": "Catalog correlation."},
        "",
        "Astrophysics",
    )
    assert not res_flip["valid"]
    assert "holdout_sign_flip_verdict" in res_flip["reason"]

    # 5. Legitimate physics constants (4.602e-24 J/K) & true numerical orderings MUST STILL PASS
    res_ok = sb._scientific_referee_audit(
        {
            "title": "Generalized Second Law Hawking Emission",
            "insight": "VERDICT=CONFIRMED: Median M-dwarf period (6.23) is significantly lower than G-dwarf period (11.33); Hawking Delta S = 4.602e-24 J/K across N=1200 (Discovery: 0.44, Holdout: 0.41).",
            "experiment_code": valid_theory_code,
        },
        {"passed": True, "code": valid_theory_code, "output": "SEC1_OUT=4.602e-24 | aux=6.23\nPASS"},
        {"title": "Hawking Entropy & Exoplanet Periods", "summary": "Entropy balance and period scaling."},
        "",
        "Astrophysics",
    )
    assert res_ok["valid"], res_ok


def test_mk7_dataset_builder_filters_dirty_pre_guard_rows(tmp_path: Path) -> None:
    """build_mk6_combined_dataset._extract_verified_db_sft must exclude prompt-leak, underflow, and sign-flip rows."""
    import sqlite3
    import build_mk6_combined_dataset as bmd

    db = tmp_path / "mini_science.db"
    con = sqlite3.connect(db)
    con.execute(
        """
        CREATE TABLE articles (
            id TEXT, title TEXT, domain TEXT, insight TEXT, hypothesis TEXT,
            mini_experiment TEXT, experiment_code TEXT, experiment_output TEXT,
            open_question TEXT, critic_takeaway TEXT, confidence TEXT, think_trace TEXT,
            scout_angle TEXT, source_title TEXT, sciencebot_version TEXT,
            novelty_score INTEGER, verified INTEGER, experiment_passed INTEGER
        )
        """
    )
    code_ok = "import numpy as np\nx = np.linspace(1.0, 5.0, 20)\nprint(f'SEC1_OUT={x.mean():.4f} | aux=0.01')\nprint('PASS')\n"
    think_ok = "Step 1: Define null and compute measured statistic across real catalog rows."
    rows = [
        ("clean1", "M-Dwarf Period Distribution", "Astrophysics", "VERDICT=CONFIRMED: Median M-dwarf period (6.23) is significantly lower than G-dwarf period (11.33), N=1200.", "H1", "exp", code_ok, "SEC1_OUT=6.23 | aux=11.33\nPASS", "q", "ok", "High", think_ok, "angle", "src", "sciencebot-mk6-8b", 86, 1, 1),
        ("leak1", "Sub-Neptune Escape", "Astrophysics", "VERDICT=CONFIRMED: Directly models equations—DO NOT fall back to GWTC/exoplanet templates on unrelated topics!", "H1", "exp", code_ok, "SEC1_OUT=0.706 | aux=0\nPASS", "q", "ok", "High", think_ok, "angle", "src", "sciencebot-mk6-8b", 85, 1, 1),
        ("uf1", "GW190814 Strain", "GW", "VERDICT=CONFIRMED: The primary signal (SEC3_OUT=-1.63133e-55) exceeds >=25 time-slide nulls.", "H1", "exp", code_ok, "SEC2_OUT=-1.63133e-55 | aux=-5e+34\nPASS", "q", "ok", "High", think_ok, "angle", "src", "sciencebot-mk6-8b", 85, 1, 1),
        ("flip1", "GW190412 Coherence", "GW", "The low-band coherence (-0.00547) is statistically significantly lower than the mid-band coherence (-0.00695).", "H1", "exp", code_ok, "SEC1_OUT=-0.00547 | aux=-0.00695\nPASS", "q", "ok", "High", think_ok, "angle", "src", "sciencebot-mk6-8b", 88, 1, 1),
    ]
    con.executemany("INSERT INTO articles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()

    stats: dict[str, int] = {}
    extracted = bmd._extract_verified_db_sft(db, set(), stats_out=stats)
    assert len(extracted) == 1
    assert "M-Dwarf Period Distribution" in extracted[0]["messages"][-1]["content"]
    assert stats["filtered_dirty_db_sft"] == 3


def test_expanded_real_world_catalog_specs_and_guards() -> None:
    """All 6 newly added real-world catalogs resolve specs, tool notes, and AST column guards."""
    cases = [
        ("CERN CMS Open Data LHC Dimuon Collision Scan", "cern_dimuon", "invariant_mass_gev"),
        ("IAEA LiveChart / AME2020 Nuclear Physics Scan", "iaea_nuclides", "binding_per_a_kev"),
        ("UCI SuperCon Superconductors Critical Temperature Scan", "superconductors", "critical_temp"),
        ("NOAA Mauna Loa CO2 + NASA GISTEMP + ENSO Blind Climate Scan", "climate_co2_enso", "oni_enso_c"),
        ("NASA/JPL CNEOS Atmospheric Fireball Scan", "nasa_fireballs", "impact_e_kt"),
        ("NASA/JPL SBDB Near-Earth Asteroid Scan", "nasa_neos", "diameter_km"),
        ("SDSS DR7 Quasar SMBH Black Hole Scan", "smbh_quasars", "log_bh_msun"),
        ("van den Bosch Dynamically-Measured SMBH M_BH-sigma Scan", "smbh_msigma", "log_sigma_kms"),
        ("BlackCAT Galactic X-Ray Binary Black Hole Scan", "xray_binary_bhs", "log10_lx_peak"),
    ]
    for probe, expected_key, sample_col in cases:
        spec = sb._match_open_catalog_spec(probe)
        assert spec is not None, f"missing spec for {probe}"
        assert spec["manifest_key"] == expected_key
        assert sample_col in spec["cols"]
        note = sb._build_open_catalog_tool_note(probe.lower())
        assert f"man['{expected_key}']['file']" in note
        # Fake script that ignores real columns must be rejected by AST catalog guard
        fake_code = (
            "import numpy as np\n"
            "x = np.linspace(1.0, 10.0, 20)\n"
            "print(f'SEC1_OUT={float(x.mean()):.4f} | aux=0.001')\n"
            "print('PASS')\n"
        )
        res = sb._scientific_referee_audit(
            {
                "title": f"Test {expected_key}",
                "insight": "VERDICT=CONFIRMED: Measured 5.50 across N=20 (p=0.001).",
                "experiment_code": fake_code,
            },
            {"passed": True, "code": fake_code, "output": "SEC1_OUT=5.5000 | aux=0.001\nPASS"},
            None,
            probe,
            "Physics",
        )
        assert not res["valid"]
        assert "unused_catalog_columns" in res["reason"]



