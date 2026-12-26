"""Unit tests for HorizonBot (Neural Black Hole Scientist, Auto-V100 Hardware Sensor & Lawrence Bridge)."""
from pathlib import Path
import sqlite3

import blackhole_v100_platform as bh
import horizon_scientist as hs
from lawrence_brain import LawrenceBrain


def test_hardware_sensor_auto_detects_cpu_vs_v100_16gb_vs_v100_32gb(tmp_path: Path):
    db = tmp_path / "bh_test.db"

    # 1. Today: no NVIDIA V100 installed + RX 9060 XT training active -> TIER_0_CPU_SAFE
    c0 = hs.probe_compute_capabilities(
        force_refresh=True,
        db_path=db,
        _override_nvidia_gpus=[],
        _override_torch_cuda_native=False,
        _override_training_lock=True,
    )
    assert c0["tier"] == "TIER_0_CPU_SAFE"
    assert c0["v100_detected"] is False
    assert c0["torch_device"] == "cpu"
    assert c0["sweep_profile"]["allow_3d_grids"] is False
    assert any("No dedicated NVIDIA Tesla V100" in x for x in c0["limitations"])

    # 2. Automatic upgrade when a 16 GB Tesla V100 is plugged in
    c1 = hs.probe_compute_capabilities(
        force_refresh=True,
        db_path=db,
        _override_nvidia_gpus=[{"index": 0, "name": "Tesla V100-PCIE-16GB", "vram_total_gb": 16.0, "vram_free_gb": 15.8, "compute_cap": "7.0"}],
        _override_torch_cuda_native=True,
        _override_training_lock=False,
    )
    assert c1["tier"] == "TIER_1_V100_16GB"
    assert c1["v100_detected"] is True
    assert c1["torch_device"] == "cuda:0"
    assert c1["fp64_tflops_est"] == 7.0
    assert c1["sweep_profile"]["bk_n_pts"] == 2048
    assert c1["sweep_profile"]["allow_3d_grids"] is False
    assert "TIER_0_CPU_SAFE -> TIER_1_V100_16GB" in c1["hardware_upgrade_event"]

    # 3. Automatic upgrade when a 32 GB Tesla V100S is plugged in
    c2 = hs.probe_compute_capabilities(
        force_refresh=True,
        db_path=db,
        _override_nvidia_gpus=[{"index": 0, "name": "Tesla V100S-PCIE-32GB", "vram_total_gb": 32.0, "vram_free_gb": 31.5, "compute_cap": "7.0"}],
        _override_torch_cuda_native=True,
        _override_training_lock=False,
    )
    assert c2["tier"] == "TIER_2_V100_32GB"
    assert c2["v100_detected"] is True
    assert c2["fp64_tflops_est"] == 8.2
    assert c2["sweep_profile"]["allow_3d_grids"] is True
    assert c2["sweep_profile"]["ligo_slides"] == 4096


def test_horizon_neural_discovery_cycle_and_lawrence_reporting(tmp_path: Path):
    bh_db = tmp_path / "bh_nn.db"
    weights = tmp_path / "horizon_net.pt"
    law_db = tmp_path / "lawrence.db"
    law_w = tmp_path / "lawrence.pt"

    # Initialize isolated LawrenceBrain DB
    lb = LawrenceBrain(db_path=law_db, weights_path=law_w)

    # Queue a directive and run 1 full neural active-discovery cycle
    dres = hs.add_directive("Focus on SgrA* EHT shadow boundary at high spin", source="lawrence", db_path=bh_db)
    assert dres["ok"] is True
    assert dres["target_label"] == "SgrA*"

    cycle = hs.run_neural_discovery_cycle(
        target_label="SgrA*",
        max_proposals=4,
        db_path=bh_db,
        weights_path=weights,
        lawrence_db=law_db,
    )
    assert cycle["ok"] is True
    assert cycle["proposals_verified"] == 4
    assert cycle["checkpoint_num"] >= 2
    assert weights.is_file()
    assert cycle["surrogate_rmse_rg"] > 0.0

    # Report discoveries back to Lawrence and confirm KB credit + hardware awareness
    rep = hs.report_discoveries_to_lawrence(db_path=bh_db, lawrence_db=law_db)
    assert rep["ok"] is True
    assert rep["pushed_principles"] >= 1
    assert "HorizonBot" in rep["credited_to"]

    with sqlite3.connect(str(law_db)) as con:
        rows = con.execute("SELECT id, source_bot, contributed_by FROM principles WHERE source_bot='horizonbot'").fetchall()
    assert len(rows) >= 1
    assert "HorizonBot" in rows[0][2]

    # Ask HorizonBot (zero-VRAM deterministic path) and confirm honest GPU limitation disclosure
    ask = hs.ask_horizon_bot("What are your current GPU limits?", use_llm=False, db_path=bh_db)
    assert ask["ok"] is True
    assert "TIER_0_CPU_SAFE" in ask["answer"] or "V100" in ask["answer"]

    # Confirm Lawrence's system prompt explicitly includes HorizonBot & GPU Limitations
    prompt = lb.build_lawrence_system_prompt("Tell me about the black hole lab GPU limits")
    assert "HorizonBot" in prompt
    assert "HorizonBot GPU Limitations" in prompt
