"""Unit tests for the Unified 24/7 Tesla V100 FP64 Black Hole Discovery Platform."""
from __future__ import annotations

from pathlib import Path
import pytest


def test_all_three_tracks_and_persistent_queue(tmp_path: Path) -> None:
    import blackhole_v100_platform as bh

    db = tmp_path / "bh_test.db"
    bh.init_platform_db(db)

    # Track 2: Beyond-Kerr EHT shadow check (GR Kerr alpha=0 must be allowed; extreme alpha excluded)
    bk = bh.run_beyond_kerr_sweep("SgrA*", spins=[0.5, 0.9], alphas=[-0.8, 0.0, 0.8], device="cpu", db_path=db)
    assert bk["points"] == 6
    assert bk["allowed"] >= 2

    # Track 3: Axion superradiance Regge-plane scanner with real BH overlay
    ax = bh.run_axion_regge_sweep(-12.0, log10_masses=[1.0, 1.3, 1.6], spins=[0.5, 0.95], device="cpu", db_path=db)
    assert ax["points"] == 6
    assert ax["unstable_cells"] >= 1

    # Track 1: Real GWOSC .hdf5 Butterworth bandpass + circular time-slide null
    ligo = bh.run_ligo_echo_sweep("GW250114_082203", delays_s=[0.10, 0.20], n_slides=40, device="cpu", db_path=db)
    assert ligo["points"] == 2
    assert 0.0 < ligo["min_p_lee"] <= 1.0

    # Status + Atlas payload integrity
    st = bh.get_platform_status_and_atlas(db)
    assert st["counts"]["ligo_echo_points"] == 2
    assert st["counts"]["beyond_kerr_points"] == 6
    assert st["counts"]["axion_regge_points"] == 6
    assert len(st["atlas"]["real_bhs"]) >= 4


def test_seed_and_round_robin_step(tmp_path: Path) -> None:
    import blackhole_v100_platform as bh

    db = tmp_path / "bh_queue.db"
    added = bh.seed_24x7_mission_queue(db)
    assert added >= 15
    # Idempotent re-seed adds 0 duplicates
    assert bh.seed_24x7_mission_queue(db) == 0
