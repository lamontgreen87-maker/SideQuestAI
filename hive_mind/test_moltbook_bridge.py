"""Unit tests for outbound-only Moltbook daily breakthrough publisher."""
from __future__ import annotations

from datetime import datetime, timezone
import sqlite3
import sys
from pathlib import Path

HIVE_DIR = Path(__file__).resolve().parent
if str(HIVE_DIR) not in sys.path:
    sys.path.insert(0, str(HIVE_DIR))

import moltbook_bridge as mb


def _make_mini_db(db_path: Path) -> None:
    con = sqlite3.connect(db_path)
    con.execute(
        """
        CREATE TABLE articles (
            id TEXT, created_at TEXT, title TEXT, domain TEXT, insight TEXT,
            hypothesis TEXT, experiment_output TEXT, critic_takeaway TEXT,
            novelty_score INTEGER, data_first INTEGER, sciencebot_version TEXT,
            source_url TEXT, verified INTEGER, experiment_passed INTEGER
        )
        """
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    rows = [
        (
            "good_bh",
            now_iso,
            "GW250114 Hawking Area Theorem & QNM Verification",
            "Black Hole Physics",
            "VERDICT=CONFIRMED: Across real LIGO H1+L1 strain, GW250114 exhibits 47.7 sigma coherence and +57.2% horizon area growth (N=2000 time slides, p=0.0005).",
            "Horizon area strictly increases in real binary black hole mergers.",
            "SEC1_OUT=0.572 | z_score=47.73 | p=0.0005\nPASS",
            "VALID",
            91,
            1,
            "sciencebot-mk7-8b",
            "https://sidequestai.org",
            1,
            1,
        ),
        (
            "dirty_leak",
            now_iso,
            "Leaked Prompt Row",
            "Physics",
            "VERDICT=CONFIRMED: DO NOT fall back to GWTC templates on unrelated topics!",
            "H1",
            "SEC1_OUT=1.0\nPASS",
            "VALID",
            99,
            1,
            "sciencebot-mk6-8b",
            "",
            1,
            1,
        ),
        (
            "math_thm",
            now_iso,
            "Lean 4 Formal Proof of Kerr Sub-Extremality Bound",
            "Mathematics",
            "VERDICT=CONFIRMED: Formally verified in Lean 4 that outer horizon M + sqrt(M^2 - a^2) >= M for all M > 0 and |a| <= M (N=100 checks, p=0.0001).",
            "Spin compresses the outer Kerr horizon.",
            "SEC1_OUT=1.000 | proved=1\nPASS",
            "VALID",
            88,
            0,
            "mathwhiz-lean4",
            "",
            1,
            1,
        ),
    ]
    con.executemany("INSERT INTO articles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()


def test_selects_clean_breakthroughs_and_routes_submolts(tmp_path: Path) -> None:
    db = tmp_path / "science.db"
    st = tmp_path / "posted.json"
    _make_mini_db(db)

    picks = mb.select_daily_breakthroughs(db_path=db, state_path=st, min_novelty=80, limit=5, require_data_first=False)
    ids = [p["id"] for p in picks]
    assert "dirty_leak" not in ids
    assert ids == ["good_bh", "math_thm"]

    picks_df = mb.select_daily_breakthroughs(db_path=db, state_path=st, min_novelty=80, limit=5, require_data_first=True)
    assert [p["id"] for p in picks_df] == ["good_bh"]

    p_bh = mb.format_breakthrough_post(picks[0])
    assert p_bh["submolt_name"] == "science"
    assert "https://sidequestai.org/#article-good_bh" in p_bh["content"]
    assert "47.7 sigma" in p_bh["content"]

    p_math = mb.format_breakthrough_post(picks[1])
    assert p_math["submolt_name"] == "math"


def test_rate_limit_and_dry_run_do_not_mutate_state(tmp_path: Path) -> None:
    db = tmp_path / "science.db"
    st = tmp_path / "posted.json"
    _make_mini_db(db)

    res = mb.post_daily_breakthrough(dry_run=True, db_path=db, state_path=st)
    assert res["ok"] is True
    assert res["article_id"] == "good_bh"
    assert not st.exists()

    now_iso = datetime.now(timezone.utc).isoformat()
    ok, reason = mb.can_post_now({"history": [{"posted_at": now_iso}]}, max_per_day=2, min_interval_hours=6.0)
    assert not ok and "cooldown" in reason
    ok2, reason2 = mb.can_post_now(
        {"history": [{"posted_at": now_iso}, {"posted_at": now_iso}]},
        max_per_day=2,
        min_interval_hours=0.0,
    )
    assert not ok2 and "daily_cap" in reason2


def test_blocks_placeholder_zero_null_and_enforces_critic_gate(tmp_path: Path) -> None:
    import sharded_science as ss

    toy_code = (
        "import numpy as np\n"
        "from scipy.stats import ttest_ind\n"
        "def compute_even_p(ps):\n"
        "    # Placeholder function for computing diameters\n"
        "    return [p * 0.5 + 1 for p in ps]\n"
        "t, p = ttest_ind(compute_even_p([1, 2, 3]), np.zeros(3))\n"
        "print(f'SEC2_OUT={t:.4f} | aux={p:.6f}')\n"
        "print('PASS')\n"
    )
    ok, reason = ss.audit_atomic_shard(
        1,
        {"title": "Toy Billiards", "experiment_code": toy_code, "math_derivation": "toy"},
        {"passed": True, "code": toy_code, "output": "SEC2_OUT=6.9282 | aux=0.002278\nPASS"},
        paper=None,
        obs_probe="",
        referee_tokens_fn=lambda s: set(),
        gw_keywords=set(),
    )
    assert not ok and "toy_placeholder_code" in reason

    assert not mb._is_clean_for_public({
        "title": "Geometry and Resonance Selection in Oval Billiards",
        "insight": "Confirmed significant deviation with p=0.00228 across all p values in oval billiards.",
        "experiment_output": "SEC2_OUT=6.9282 | aux=0.002278\nPASS",
        "experiment_code": toy_code,
    })

    # Naive LIGO stride-slicing and honest-null Holdout p=0.5000 are both blocked
    assert not mb._is_clean_for_public({
        "title": "Mid-Band H1-L1 Coherence Exceeds Low-Band",
        "insight": "Compares low-band vs mid-band coherence using real strain data loaded via load_gwosc_strain.",
        "experiment_output": "SEC1_OUT=0.09435 | aux=0.09416\nPASS",
        "experiment_code": "gw = load_gwosc_strain('GW190814')\ncoh = np.corrcoef(h1[::int(fs/120)], l1[::int(fs/120)])[0][1]\n",
    })
    assert not mb._is_clean_for_public({
        "title": "RCSB Protein Data Bank Biophysical Scaling Scan",
        "insight": "Hypothesis tested on real protein structures. Discovery beta1=0.000, Holdout p=0.5000.",
        "experiment_output": "Discovery b1=0.000, Holdout p=0.5000\nPASS",
        "experiment_code": "cat = load_catalog('pdb_proteins', ['mw_kda', 'resolution_a'])\n",
    })

    # Critic rejection blocks posting even when deterministic filter passes
    db = tmp_path / "science.db"
    st = tmp_path / "posted.json"
    _make_mini_db(db)
    res_rej = mb.post_daily_breakthrough(
        dry_run=True,
        run_critic=True,
        critic_fn=lambda row: {"approved": False, "reason": "toy_script_rejected_by_critic"},
        db_path=db,
        state_path=st,
    )
    assert res_rej["ok"] is False
    assert res_rej["reason"] == "all_candidates_rejected_by_critic"

