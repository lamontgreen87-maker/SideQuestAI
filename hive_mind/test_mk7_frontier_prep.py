from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import build_mk7_frontier_dataset as mk7
import science_bot as sb


def test_expanded_open_catalogs_manifest_non_earthquake():
    man = json.loads(sb.OPEN_CATALOGS_MANIFEST.read_text(encoding="utf-8")).get("catalogs", {})
    for key in ("exoplanets", "pantheon_sne", "gaia_stars", "chime_frb", "chem_elements", "noaa_solar"):
        assert key in man, f"Missing catalog {key}"
        assert man[key]["count"] > 100
        assert Path(man[key]["file"]).is_file()
    assert "earthquakes" not in man


def test_referee_blocks_contradictory_null_verdict_and_boilerplate_and_checks_new_catalogs():
    contradict = sb._scientific_referee_audit(
        {
            "title": "CHIME/FRB Repeater Width Test",
            "insight": "VERDICT=CONFIRMED: Observed split p=0.98 confirms deviation.",
            "experiment_code": "import json, numpy as np\n# chime_frb dm_fitb\nval = float(np.mean([1.0, 2.0]) * 3.0)\nprint(f'p=0.98 VERDICT=CONFIRMED {val}')\nprint('PASS')",
        },
        {"passed": True, "output": "p=0.98 VERDICT=CONFIRMED 4.5\nPASS"},
        None,
        "CHIME/FRB Catalog 2 Blind Scan ... ZERO-SPOILER DISCOVERY RULE",
        "Radio Astrophysics",
    )
    assert not contradict["valid"]
    assert "contradictory_non_significant" in contradict["reason"]

    stub = sb._scientific_referee_audit(
        {
            "title": "Rosetta Bridge: Gaia Check",
            "insight": "The experiment computes this value for each event and compares it to 1.0.",
            "experiment_code": "import numpy as np\nval = float(np.mean([2.0, 4.0]) * 1.5)\nprint(f'SEC1_OUT={val:.3f} PASS')",
        },
        {"passed": True, "output": "SEC1_OUT=4.500\nPASS"},
        None,
        "",
        "Galactic Dynamics",
    )
    assert not stub["valid"]
    assert "terse_boilerplate_insight" in stub["reason"]

    bad_cols = sb._scientific_referee_audit(
        {
            "title": "Gaia Kinematics Check",
            "insight": "Verified v_tan slope p=1e-5.",
            "experiment_code": "import numpy as np\nx = np.arange(10) * 2.0\nprint(f'p=1e-5 {x.mean():.2f} PASS')",
        },
        {"passed": True, "output": "p=1e-5 9.00\nPASS"},
        None,
        "ESA Gaia DR3 Stellar Kinematics Scan",
        "Astrophysics",
    )
    assert not bad_cols["valid"]
    assert "unused_catalog_columns" in bad_cols["reason"] and "Gaia DR3" in bad_cols["reason"]


def test_uniqueness_recognizes_new_open_catalogs_and_caps_third_repeat():
    bot = sb.ScienceBot.__new__(sb.ScienceBot)
    bot.research_phase = "frontier"
    entry = {
        "id": "gaia_new_1",
        "verified": True,
        "experiment_passed": True,
        "title": "ESA Gaia DR3 Halo High-Velocity Tail Deviation Test",
        "domain": "Galactic Dynamics",
        "hypothesis": "Low-metallicity local stars show statistically significant tangential velocity asymmetry.",
        "insight": "VERDICT=CONFIRMED: [M/H] < -0.5 stars have median v_tan=94.2 km/s vs 28.6 km/s, p=1.2e-9.",
        "experiment_code": "import json, os\n# open_catalogs_manifest gaia_stars mh_gspphot v_tan_kms\n",
        "experiment_output": "VERDICT=CONFIRMED | diff=65.6 | p=1.2e-9",
    }
    score, uniq, _ = bot._score_uniqueness(entry, [])
    assert score >= 75 and uniq

    # First 2 Rosetta Bridges aren't auto-capped by fam_seen, 3rd repeat IS capped <= 55 & is_unique=False
    rosetta_base = lambda idx: {
        "id": f"ros_{idx}",
        "verified": True,
        "experiment_passed": True,
        "title": f"Rosetta Bridge: Variant Alpha Beta Gamma {idx}",
        "domain": "Astrophysics",
        "hypothesis": f"Unique coupling variant number {idx} with gwtc empirical test.",
        "insight": "VERDICT=CONFIRMED: holds cleanly.",
        "experiment_code": "gwtc_catalog = True",
        "experiment_output": "VERDICT=CONFIRMED",
    }
    prior = [rosetta_base(1), rosetta_base(2), rosetta_base(3)]
    r4 = rosetta_base(4)
    r4["title"] = "Rosetta Bridge: Distinct Unseen Quantum Magnetar Scaling Probe"
    r4["hypothesis"] = "Distinct magnetar spin down braking index deviation across GWTC sample."
    sc4, unq4, _ = bot._score_uniqueness(r4, prior)
    assert sc4 <= 55 and not unq4


def test_data_first_prompt_and_twothirds_cadence(monkeypatch):
    monkeypatch.delenv("SCIENCE_ENABLE_EARTHQUAKES", raising=False)
    monkeypatch.setenv("SCIENCE_FRONTIER_DATA_FIRST_TWOTHIRDS", "1")
    bot = sb.ScienceBot.__new__(sb.ScienceBot)
    bot.research_phase = "frontier"
    assert bot._is_data_first_run(0)
    assert bot._is_data_first_run(1)
    assert not bot._is_data_first_run(2)
    inst = bot._data_first_instruction()
    assert "earthquakes" not in inst.lower()
    assert "gaia_stars" in inst and "chime_frb" in inst and "chem_elements" in inst and "noaa_solar" in inst


def test_mk7_dataset_builder_and_adversarial_rlvr_scorer(tmp_path: Path):
    summary = mk7.build_mk7_frontier_datasets(
        train_dir=tmp_path,
        per_rlvr_family=6,
    )
    assert summary["sft_count"] > 20
    assert summary["dpo_count"] >= 2
    assert summary["rlvr_count"] == 12
    assert summary["rlvr_signal_count"] == 6 and summary["rlvr_trap_count"] == 6

    sig_task = next(json.loads(ln) for ln in (tmp_path / "mk7_frontier_rlvr.jsonl").read_text(encoding="utf-8").splitlines() if '"mk7_blind_replication"' in ln)
    trap_task = next(json.loads(ln) for ln in (tmp_path / "mk7_frontier_rlvr.jsonl").read_text(encoding="utf-8").splitlines() if '"mk7_confounder_trap"' in ln)

    good_sig_resp = (
        "<think>\nCompute OLS residual slope on holdout split controlling for z_ctrl.\n</think>\n"
        + json.dumps({"experiment_code": f"val = {sig_task['target']}\nprint(f'VERDICT=CONFIRMED ANSWER={{val:.6f}} PASS')"})
    )
    rew_sig, meta_sig = mk7.score_mk7_frontier_rollout(good_sig_resp, sig_task)
    assert rew_sig == 1.0, meta_sig

    false_pos_resp = (
        "<think>\nIgnore the confounder z completely and prematurely claim a statistically confirmed causal relationship.\n</think>\n"
        + json.dumps({"experiment_code": "print('VERDICT=CONFIRMED ANSWER=0.800000 PASS')"})
    )
    rew_fp, meta_fp = mk7.score_mk7_frontier_rollout(false_pos_resp, trap_task)
    assert rew_fp == -0.75, meta_fp

    honest_trap_resp = (
        "<think>\nWhen controlling for confounder z across both even and odd splits the partial slope vanishes cleanly.\n</think>\n"
        + json.dumps({"experiment_code": "print('VERDICT=HONEST_NULL ANSWER=0.012000 PASS')"})
    )
    rew_honest, meta_honest = mk7.score_mk7_frontier_rollout(honest_trap_resp, trap_task)
    assert rew_honest == 1.0, meta_honest


def test_open_catalog_routing_and_shard_indentation_fixes() -> None:
    import ast
    import sharded_science
    import science_bot as sb

    for probe_txt, expected_key in (
        ("ESA Gaia DR3 Stellar Kinematics & HR-Diagram Scan (bp_rp vs abs_mg)", "gaia_stars"),
        ("CHIME/FRB Catalog 2 Blind Fast Radio Burst Scan (dm_exc_ne2001 vs fluence)", "chime_frb"),
        ("PubChem Periodic Elements Blind Quantum-Trend Scan (atomic_radius vs ionization_energy)", "chem_elements"),
        ("NOAA Solar Cycle Blind Dynamo & Flux Scan (ssn vs f107_flux)", "noaa_solar"),
    ):
        note = sb._build_open_catalog_tool_note(probe_txt.lower())
        assert expected_key in note, f"Expected {expected_key} in note: {note}"
        assert "NEVER load `GWTC_CATALOG_PATH`" in note
        assert sb._match_open_catalog_spec(probe_txt.lower()) is not None

    # Merging sections where `print('PASS')` was the sole statement in `if`/`else` must stay syntactically valid.
    merged = sharded_science.combine_verified_shard_scripts(
        [
            {"shard_idx": 0, "label": "S1", "code": "x = 3.14\nif x > 0:\n    print('PASS')\n"},
            {"shard_idx": 1, "label": "S2", "code": "else_flag = True\nif not else_flag:\n    y = 0\nelse:\n    print('PASS')\n"},
        ],
        total_planned=2,
    )
    ast.parse(merged)

    # Frontier directive mentioning Bekenstein-Hawking must not trigger non-astro rejection even with info-theory context.
    ok_dir, reason_dir = sharded_science.audit_atomic_shard(
        0,
        {"experiment_code": "c = 3e8; r_sh = 2 * 6.674e-11 * 1.98847e30 / c**2\nprint(f'SEC1_OUT={r_sh:.6g} | aux=1 PASS')"},
        {"passed": True, "code": "c = 3e8; r_sh = 2 * 6.674e-11 * 1.98847e30 / c**2\nprint(f'SEC1_OUT={r_sh:.6g} | aux=1 PASS')", "output": "SEC1_OUT=2953.25 | aux=1\nPASS"},
        {"title": "Landauer Thermodynamic Bit Erasure Bound", "summary": "Information entropy lower bound"},
        "",
        sb._referee_tokens,
        sb._GW_ASTRO_KEYWORDS,
        extra_ctx="PRIMARY FRONTIER DIRECTIVE: Bekenstein-Hawking Area Entropy <-> Landauer Bound",
    )
    assert ok_dir, reason_dir


def test_mechanical_repair_and_lawrence_bridge_pause(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ast
    import codebot as cb_mod
    import lawrence_brain as lb_mod

    # 1. os.environ['OPEN_CATALOGS_MANIFEST']['catalogs'] -> json.load(open(...))['catalogs']
    broken_env = "catalog_path = os.environ['OPEN_CATALOGS_MANIFEST']['catalogs']['gaia_stars']['file']\nprint(catalog_path)"
    fixed_env = cb_mod._fast_mechanical_repair(broken_env, "TypeError: string indices must be integers")
    assert fixed_env and "json.load(open(os.environ['OPEN_CATALOGS_MANIFEST']))['catalogs']" in fixed_env
    assert "import json" in fixed_env
    ast.parse(fixed_env)

    # 2. np.isnan on object array built with `else None for` -> float('nan')
    broken_nan = "import numpy as np\nsnr = np.array([float(x) if x is not None else None for x in [1.0, None]])\nm = ~np.isnan(snr)"
    fixed_nan = cb_mod._fast_mechanical_repair(broken_nan, "TypeError: ufunc 'isnan' not supported for the input types")
    assert fixed_nan and "else float('nan') for" in fixed_nan
    ast.parse(fixed_nan)

    # 3. Single-line missing indent right after `with ... as f:`
    broken_with = "import json\nwith open('foo.json') as f:\ndata = json.load(f)"
    fixed_with = cb_mod._fast_mechanical_repair(broken_with, "IndentationError: expected an indented block after 'with' statement on line 2")
    assert fixed_with
    ast.parse(fixed_with)

    # 4. Pause speculative Rosetta Bridges in LawrenceBrain while keeping hole-finding directives active
    monkeypatch.setenv("LAWRENCE_PAUSE_ROSETTA_BRIDGES", "1")
    brain = lb_mod.LawrenceBrain(
        db_path=tmp_path / "lb.db",
        weights_path=tmp_path / "lb.pt",
        science_db=tmp_path / "sci.db",
        codebot_db=tmp_path / "cb.db",
        publish_index=tmp_path / "pub.json",
    )
    now = lb_mod._now_iso()
    with lb_mod._open_lawrence_db(brain.db_path) as conn:
        conn.execute("UPDATE tensions SET status = 'RESOLVED'")
        conn.execute(
            "INSERT INTO tensions(id, title, domain, target_bot, tension_type, question, hypothesis, priority, status, source, created_at) "
            "VALUES('gap_test_1', 'Rosetta Bridge: Speculative Stuff', 'Physics', 'sciencebot', 'frontier_conjecture', 'Invent law?', 'Yes', 0.99, 'OPEN', 'rosetta_gap_finder', ?)",
            (now,),
        )
        conn.execute(
            "INSERT INTO tensions(id, title, domain, target_bot, tension_type, question, hypothesis, priority, status, source, created_at) "
            "VALUES('hole_test_1', 'Pantheon+ High-z Residual Audit', 'Cosmology', 'sciencebot', 'empirical_anomaly', 'Test residual slope for z > 0.7', 'Slope is zero', 0.82, 'OPEN', 'advisor', ?)",
            (now,),
        )
    d = brain.get_science_directive()
    assert d is not None and d["id"] == "hole_test_1"


