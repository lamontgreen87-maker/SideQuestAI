"""Tests for open_catalog_loader.py and AST real-data guard integration."""
import open_catalog_loader as ocl
import science_bot as sb
import sharded_science as ss


def test_load_all_open_catalogs_and_gwosc() -> None:
    cats = ocl.list_open_catalogs()
    assert len(cats) >= 15
    xrb = ocl.load_catalog("xray_binary_bhs", ["porb_h", "dist_kpc"])
    assert xrb["n"] > 10
    assert len(xrb["cols"]["porb_h"]) == xrb["n"]
    assert xrb["discovery"]["n"] + xrb["holdout"]["n"] == xrb["n"]

    cern = ocl.load_catalog("cern_dimuon", ["invariant_mass_gev", "pt1"])
    assert cern["n"] > 1000
    # Verify ergonomic slicing, direct column access, boolean masks, and row iteration
    assert len(cern[::2]) + len(cern[1::2]) == cern["n"]
    assert len(cern["invariant_mass_gev"]) == cern["n"]
    assert len(cern[cern["split"] == "Discovery"]) == len(cern[::2])
    assert isinstance(next(iter(cern))["invariant_mass_gev"], (int, float))

    evs = ocl.list_gwosc_events()
    assert "GW250114_082203" in evs
    gw = ocl.load_gwosc_strain("GW250114_082203")
    assert gw["n"] >= 4096 * 16
    assert gw["fs"] == 4096.0
    assert len(gw["H1"]["strain"]) == gw["n"]


def test_sandbox_executes_open_catalog_loader_cleanly() -> None:
    code = (
        "import numpy as np\n"
        "from open_catalog_loader import load_catalog\n"
        "cat = load_catalog('xray_binary_bhs', ['porb_h', 'dist_kpc'])\n"
        "r = float(np.corrcoef(cat['cols']['porb_h'], cat['cols']['dist_kpc'])[0, 1])\n"
        "assert np.isfinite(r)\n"
        "print(f'SEC1_OUT={r:.6f} | n={cat[\"n\"]}')\n"
        "print('PASS')\n"
    )
    res = sb._run_experiment_code(code, timeout_s=20)
    assert res["passed"], res["output"]
    facts = ss._collect_catalog_ast_facts(code)
    assert facts["uses_catalog_env"] is True
    assert facts["opens_catalog_file"] is True


def test_sandbox_executes_gwosc_helper_and_passes_ast_guard() -> None:
    code = (
        "import numpy as np\n"
        "from open_catalog_loader import load_gwosc_strain\n"
        "gw = load_gwosc_strain('GW250114_082203')\n"
        "c = float(np.corrcoef(gw['h1'][:4096], gw['l1'][:4096])[0, 1])\n"
        "assert np.isfinite(c)\n"
        "print(f'SEC1_OUT={c:.6f} | n={gw[\"n\"]}')\n"
        "print('PASS')\n"
    )
    res = sb._run_experiment_code(code, timeout_s=20)
    assert res["passed"], res["output"]
    facts = ss._collect_catalog_ast_facts(code)
    assert "open_catalog_loader" in facts["imports"]
    assert "load_gwosc_strain" in facts["call_names"]
    assert facts["uses_catalog_env"] is True
    assert facts["opens_catalog_file"] is True


def test_auto_indent_and_auto_import_and_sharded_gwosc_audit() -> None:
    # 1. Missing indent after `with` gets fixed automatically before AST guard
    bad_indent = (
        "import json, os\n"
        "with open(os.environ['OPEN_CATALOGS_MANIFEST']) as f:\n"
        "man = json.load(f)['catalogs']\n"
        "print(f'SEC1_OUT={len(man)} | aux=1.0')\n"
        "print('PASS')\n"
    )
    res_ind = sb._run_experiment_code(bad_indent, timeout_s=15)
    assert res_ind["passed"], res_ind["output"]

    # 2. Bare `load_catalog(...)` without explicit import executes cleanly
    bare_call = (
        "import numpy as np\n"
        "cat = load_catalog('pdb_proteins', ['mw_kda', 'resolution_a'])\n"
        "r = float(np.corrcoef(cat['mw_kda'], cat['resolution_a'])[0, 1])\n"
        "print(f'SEC1_OUT={r:.6f} | n={cat[\"n\"]}')\n"
        "print('PASS')\n"
    )
    res_bare = sb._run_experiment_code(bare_call, timeout_s=15)
    assert res_bare["passed"], res_bare["output"]

    # 3. sharded_science audit accepts load_gwosc_strain on GWOSC .hdf5 probe
    gw_code = (
        "import numpy as np\n"
        "from open_catalog_loader import load_gwosc_strain\n"
        "gw = load_gwosc_strain('GW250114_082203')\n"
        "val = float(np.std(gw['h1']))\n"
        "print(f'SEC1_OUT={val:.6e} | n={gw[\"n\"]}')\n"
        "print('PASS')\n"
    )
    gw_res = sb._run_experiment_code(gw_code, timeout_s=20)
    assert gw_res["passed"], gw_res["output"]
    ok, reason = ss.audit_atomic_shard(
        0,
        {"title": "GW250114", "experiment_code": gw_code, "math_derivation": "std(h1)"},
        gw_res,
        paper=None,
        obs_probe="GWOSC LIGO Strain Slice #21 (Raw 4096 Hz .hdf5 Detector Strain): GW250114_082203",
        referee_tokens_fn=lambda s: set(),
        gw_keywords=set(),
    )
    assert ok, f"sharded_science rejected valid load_gwosc_strain: {reason}"


def test_blind_discovery_probes_never_hijack_to_exoplanets() -> None:
    seen_keys = set()
    for idx in range(90):
        probe = sb._build_blind_discovery_probe(idx)
        if not probe:
            continue
        spec = sb._match_open_catalog_spec(probe)
        if "supercon" in probe.lower():
            assert spec is not None and spec["manifest_key"] == "superconductors", probe
        if "cern cms" in probe.lower():
            assert spec is not None and spec["manifest_key"] == "cern_dimuon", probe
        if "fireball" in probe.lower():
            assert spec is not None and spec["manifest_key"] == "nasa_fireballs", probe
        if "iaea" in probe.lower():
            assert spec is not None and spec["manifest_key"] == "iaea_nuclides", probe
        if "noaa solar" in probe.lower():
            assert spec is not None and spec["manifest_key"] == "noaa_solar", probe
        if "protein data bank" in probe.lower():
            assert spec is not None and spec["manifest_key"] == "pdb_proteins", probe
        if "ndbc" in probe.lower():
            assert spec is not None and spec["manifest_key"] == "ocean_buoys", probe
        if spec is not None:
            seen_keys.add(spec["manifest_key"])
    assert len(seen_keys) >= 12


def test_split_aliases_and_stitched_section_imports() -> None:
    cat = ocl.load_catalog("superconductors", ["entropy_valence", "critical_temp"])
    assert cat["even_rows"]["n"] == cat["discovery"]["n"]
    assert cat["odd_rows"]["n"] == cat["holdout"]["n"]
    assert cat["even_split"]["n"] == cat["discovery"]["n"]
    cat_d = ocl.load_catalog("superconductors", ["entropy_valence", "critical_temp"], split="discovery")
    assert cat_d["n"] == cat["discovery"]["n"]

    # Stitched S1 (with local imports) + S2 (without repeating imports) must execute cleanly
    shards = [
        {
            "shard_idx": 0,
            "label": "Section-1",
            "code": (
                "from open_catalog_loader import load_catalog\n"
                "import numpy as np\n"
                "cat = load_catalog('superconductors', ['entropy_valence', 'critical_temp'])\n"
                "r = float(np.corrcoef(cat['discovery']['entropy_valence'], cat['discovery']['critical_temp'])[0, 1])\n"
                "print(f'SEC1_OUT={r:.5f} | n={cat[\"discovery\"][\"n\"]}')\n"
                "print('PASS')\n"
            ),
        },
        {
            "shard_idx": 1,
            "label": "Section-2",
            "code": (
                "cat = load_catalog('superconductors', ['entropy_valence', 'critical_temp'])\n"
                "rho, p = spearmanr(cat['holdout']['entropy_valence'], cat['holdout']['critical_temp'])\n"
                "assert np.isfinite(rho)\n"
                "print(f'SEC2_OUT={rho:.5f} | p={p:.3e}')\n"
                "print('PASS')\n"
            ),
        },
    ]
    merged = ss.combine_verified_shard_scripts(shards, total_planned=2)
    res = sb._run_experiment_code(merged, timeout_s=20)
    assert res["passed"], res["output"]
    assert "RECOMBINED_SECTIONS_VERIFIED=2/2" in res["output"]


