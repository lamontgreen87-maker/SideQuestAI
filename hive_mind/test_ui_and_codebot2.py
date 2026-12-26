"""Tests for CodeBot 2.0 training prep, Mk5/Mk6 version visibility, and live UI telemetry."""
from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path
from unittest import mock

import pytest


def test_codebot_2_rlvr_scorer_and_readiness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import train_codebot_2 as cb2

    good = json.dumps({
        "experiment_code": (
            "import math\n"
            "val = math.sqrt(16.0) * 2.5\n"
            "print(f'Verification check result={val:.6f} ANSWER={val:.6f} PASS')\n"
        )
    })
    r_good, meta_good = cb2.score_codebot_rollout(good, target_answer=10.0, rel_tol=0.01)
    assert meta_good["ast_ok"] is True
    assert meta_good["passed"] is True
    assert r_good >= 1.0

    bad_short = json.dumps({"experiment_code": "x = 1 + 2\nprint(x)\n"})
    r_short, meta_short = cb2.score_codebot_rollout(bad_short, target_answer=None)
    assert meta_short["ast_ok"] is True
    assert meta_short["passed"] is False
    assert r_short < 0

    bad_ast = json.dumps({"experiment_code": "def broken(:"})
    r_ast, meta_ast = cb2.score_codebot_rollout(bad_ast, target_answer=1.0)
    assert meta_ast["ast_ok"] is False
    assert r_ast == -0.6

    # Check readiness gate thresholds cleanly
    tdir = tmp_path / "training"
    tdir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(cb2, "DATA_DIR", tdir)
    monkeypatch.setattr(cb2, "SFT_FILE", tdir / "codebot_sft.jsonl")
    monkeypatch.setattr(cb2, "DPO_FILE", tdir / "codebot_dpo.jsonl")
    monkeypatch.setattr(cb2, "RLVR_FILE", tdir / "codebot_rlvr_prompts.jsonl")
    (tdir / "codebot_sft.jsonl").write_text("{}\n" * 5, encoding="utf-8")
    (tdir / "codebot_dpo.jsonl").write_text("{}\n" * 2, encoding="utf-8")
    (tdir / "codebot_rlvr_prompts.jsonl").write_text("{}\n" * 3, encoding="utf-8")
    r_not = cb2.get_codebot_training_readiness()
    assert r_not["ready"] is False
    assert r_not["sft_rows"] == 5 and r_not["dpo_pairs"] == 2 and r_not["rlvr_prompts"] == 3


def test_sciencebot_loads_mk5_and_mk6_articles_and_exposes_concurrency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import science_bot as sb_mod

    db_path = tmp_path / "science.db"
    feed_path = tmp_path / "feed.json"
    monkeypatch.setattr(sb_mod, "DB_FILE", db_path)
    monkeypatch.setattr(sb_mod, "FEED_FILE", feed_path)
    monkeypatch.setenv("SCIENCEBOT_VERSION_NAME", "sciencebot-mk5-8b")
    monkeypatch.setenv("SCIENCE_CONCURRENT_CYCLES", "2")
    monkeypatch.setenv("OLLAMA_SHARD_NUM_PREDICT", "2400")

    bot = sb_mod.ScienceBot()
    # Insert verified mk4 and mk5 articles cleanly via existing schema helper
    bot._upsert_article_db({
        "id": "mk4_art_1",
        "created_at": "2026-12-12T01:00:00+00:00",
        "title": "Mk4 Kerr Horizon Entropy Test",
        "domain": "Astrophysics",
        "sciencebot_version": "sciencebot-mk4-8b",
        "verified": True,
        "experiment_passed": True,
        "published": True,
        "experiment_code": "print('ANSWER=1.0 PASS')",
    })
    bot._upsert_article_db({
        "id": "mk5_art_1",
        "created_at": "2026-12-12T02:00:00+00:00",
        "title": "Mk5 GWTC Strain Coherence Test",
        "domain": "Gravitational-Wave Astrophysics",
        "sciencebot_version": "sciencebot-mk5-8b",
        "verified": True,
        "experiment_passed": True,
        "published": True,
        "experiment_code": "import h5py\nprint('gwosc_strain_manifest ANSWER=2.0 ruled out discrepancy PASS')",
        "experiment_output": "ruled out discrepancy",
    })

    feed = bot._load_articles_from_db(limit=10)
    ids = {it["id"] for it in feed}
    assert "mk4_art_1" in ids
    assert "mk5_art_1" in ids
    assert bot._count_verified_db() == 2

    st = bot.get_status()
    assert st["concurrent_cycles"] == 2
    assert st["shard_num_predict"] == 2400


def test_api_dual_progress_includes_mk5_codebot2_and_mathwhiz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import api_server
    import science_bot as sb_mod

    mem_dir = tmp_path / "memory"
    tdir = mem_dir / "training"
    tdir.mkdir(parents=True, exist_ok=True)
    db_path = mem_dir / "science.db"
    feed_path = mem_dir / "feed.json"

    monkeypatch.setattr(sb_mod, "DB_FILE", db_path)
    monkeypatch.setattr(sb_mod, "FEED_FILE", feed_path)
    monkeypatch.setattr(api_server.science_bot, "DB_FILE", db_path, raising=False)
    monkeypatch.setattr(api_server.science_bot, "get_status", lambda: {
        "running": True,
        "model": "sciencebot-mk5-8b",
        "provider": "ollama",
        "runs_per_hour": 12.5,
        "concurrent_cycles": 2,
    })
    monkeypatch.setenv("SCIENCE_CONCURRENT_CYCLES", "2")
    monkeypatch.setenv("MATHWHIZ_BRIDGE_URL", "http://127.0.0.1:8765")

    bot = sb_mod.ScienceBot()
    bot._upsert_article_db({
        "id": "mk5_api_1",
        "created_at": "2026-12-12T03:00:00+00:00",
        "title": "Mk5 API Verification",
        "domain": "Quantum Mechanics",
        "sciencebot_version": "sciencebot-mk5-8b",
        "verified": True,
        "experiment_passed": True,
        "published": True,
        "novelty_score": 68,
        "experiment_code": "print('ANSWER=3.14 PASS')",
    })

    (tdir / "self_repair_sft.jsonl").write_text('{"messages":[]}\n' * 3405, encoding="utf-8")
    (tdir / "codebot_dpo_pairs.jsonl").write_text('{"prompt":"p","chosen":"c","rejected":"r"}\n' * 63, encoding="utf-8")
    (tdir / "codebot_rlvr_prompts.jsonl").write_text('{"id":"1"}\n' * 120, encoding="utf-8")
    (tdir / "mk4_sharded_sft.jsonl").write_text("{}\n" * 40, encoding="utf-8")
    (tdir / "mk3_think_contrast_dpo.jsonl").write_text("{}\n" * 12, encoding="utf-8")

    fake_mw = json.dumps({
        "total_problems": 14608,
        "completed_equations": 10302,
        "pending_work_count": 4306,
        "problems_by_verdict": {"VERIFIED": 10302, "UNSOLVED": 2335, "REJECTED": 1887, "PARTIAL": 84},
        "stumpers_verified": 3641,
        "brainstorm_verified": 2891,
        "physics_verified": 8,
        "training_traces": 180101,
        "positive_traces": 126979,
        "unlearned_traces": 101,
        "theorems_proved": 19163,
        "lean4_verified": 15272,
        "frontier_proved": 774,
        "open_frontier_proved": 313,
        "engine": {"running": True, "stage_level": 8, "active_worker_count": 2, "active_workers": [{"label": "Stage 8 #1227"}]},
        "active_checkpoint": {"id": 306, "arena_score": 14.58, "solved_count": 13, "total_eval": 16, "metrics": {"tiered_r1_tier": 5, "tiered_r2_tier": 5, "tiered_r3_tier": 5}},
        "pvp_overview": {"bots": [{"display_name": "SER5 Math Whiz", "elo": 1097.8}]},
    }).encode("utf-8")

    class _FakeResp:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return fake_mw

    monkeypatch.setitem(api_server._MW_STATS_CACHE, "data", None)
    with mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
        payload = api_server._compute_science_dual_progress()

    assert payload["active_generation"] == "Mk5 (8B)"
    assert payload["concurrent_cycles"] == 2
    assert payload["mk5_mission"]["goal"] == 1000
    assert payload["mk5_mission"]["successful_sciences"] == 1
    assert payload["mk5_mission"]["tiers"]["solid_55"] == 1
    assert payload["mk5_mission"]["think_traces_logged"] >= 0
    assert payload["mk5_mission"]["think_dpo_pairs"] >= 0
    assert payload["active_mission"]["successful_sciences"] == 1

    from fastapi.testclient import TestClient
    with TestClient(api_server.app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/science").status_code == 200
    assert payload["codebot_2_data"]["self_repair_sft"] == 3405
    assert payload["codebot_2_data"]["dpo_current"] == 63
    assert payload["codebot_2_data"]["rlvr_prompts"] == 120
    assert payload["codebot_2_data"]["sft_ready"] is True
    assert payload["codebot_2_data"]["dpo_ready"] is False
    assert payload["mk6_corpus"]["mk4_sharded_sft"] == 40
    assert payload["mk6_corpus"]["mk3_think_contrast_dpo"] == 12
    assert payload["mathwhiz_live"]["online"] is True
    assert payload["mathwhiz_live"]["completed_equations"] == 10302
    assert payload["mathwhiz_live"]["theorems_proved"] == 19163

    # Fresh remote Pod progress must take precedence over local Ollama CPU fallback
    (tdir / "runpod_live_progress.json").write_text(json.dumps({
        "pod_id": "lwaly75knmfp8w",
        "gpu": "NVIDIA A40 48GB",
        "cost_per_hr": 0.59,
        "pod_health": "RUNNING (3 lanes) · 17/35 Verified · sciencebot-mk5-8b + codebot-8b",
        "cycles": 35,
        "verified": 17,
        "rate_per_hr": 72.1,
    }), encoding="utf-8")
    with mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
        payload_pod = api_server._compute_science_dual_progress()
    assert payload_pod["live_compute"]["pod_id"] == "lwaly75knmfp8w"
    assert payload_pod["pod2_4090"]["pod_id"] == "lwaly75knmfp8w"

    sci_html = (Path(__file__).resolve().parent / "dashboard" / "science.html").read_text(encoding="utf-8")
    assert "d.live_compute" in sci_html
    assert "d.mk6_mission" in sci_html
    assert "mk6_combined_sft" in sci_html
    assert "lastFeedSignature" in sci_html
    assert "loadInitial(false)" in sci_html


def test_api_dual_progress_isolates_mk6_stats_from_mk5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import api_server
    import science_bot as sb_mod

    mem_dir = tmp_path / "memory"
    tdir = mem_dir / "training"
    tdir.mkdir(parents=True, exist_ok=True)
    db_path = mem_dir / "science.db"
    feed_path = mem_dir / "feed.json"

    monkeypatch.setattr(sb_mod, "DB_FILE", db_path)
    monkeypatch.setattr(sb_mod, "FEED_FILE", feed_path)
    monkeypatch.setattr(api_server.science_bot, "DB_FILE", db_path, raising=False)
    monkeypatch.setattr(api_server.science_bot, "get_status", lambda: {
        "running": True,
        "model": "sciencebot-mk6-8b",
        "provider": "ollama",
        "runs_per_hour": 14.0,
        "concurrent_cycles": 1,
    })

    bot = sb_mod.ScienceBot()
    bot._upsert_article_db({
        "id": "mk5_iso_1",
        "created_at": "2026-12-20T01:00:00+00:00",
        "title": "Mk5 Isolated Row",
        "domain": "Astrophysics",
        "sciencebot_version": "sciencebot-mk5-8b",
        "verified": True,
        "experiment_passed": True,
        "published": True,
        "novelty_score": 72,
    })
    bot._upsert_article_db({
        "id": "mk6_iso_1",
        "created_at": "2026-12-20T21:05:00+00:00",
        "title": "Mk6 Isolated Verified Frontier Row",
        "domain": "Cosmology",
        "sciencebot_version": "sciencebot-mk6-pod",
        "verified": True,
        "experiment_passed": True,
        "published": True,
        "is_unique": True,
        "data_first": True,
        "novelty_score": 91,
        "think_trace": "Checking Gaia DR3 scaling.",
    })
    bot._upsert_article_db({
        "id": "mk6_iso_2",
        "created_at": "2026-12-20T21:06:00+00:00",
        "title": "Mk6 Isolated Rejected Row",
        "domain": "Cosmology",
        "sciencebot_version": "sciencebot-mk6-8b",
        "verified": False,
        "experiment_passed": False,
        "published": False,
    })

    (tdir / "mk6_combined_sft.jsonl").write_text("{}\n" * 10, encoding="utf-8")
    (tdir / "mk6_combined_dpo.jsonl").write_text("{}\n" * 4, encoding="utf-8")
    (tdir / "mk6_combined_rlvr.jsonl").write_text("{}\n" * 3, encoding="utf-8")
    (tdir / "mk7_frontier_sft.jsonl").write_text("{}\n" * 2, encoding="utf-8")

    monkeypatch.setenv("MATHWHIZ_BRIDGE_URL", "off")
    payload = api_server._compute_science_dual_progress()

    assert payload["active_generation"] == "Mk6 (8B)"
    assert payload["mk5_mission"]["total_cycles"] == 1
    assert payload["mk5_mission"]["successful_sciences"] == 1
    assert payload["mk6_mission"]["total_cycles"] == 2
    assert payload["mk6_mission"]["successful_sciences"] == 1
    assert payload["mk6_mission"]["pass_pct"] == 50.0
    assert payload["mk6_mission"]["unique_findings"] == 1
    assert payload["mk6_mission"]["tiers"]["frontier_85"] == 1
    assert payload["mk6_mission"]["tiers"]["data_first"] == 1
    assert payload["mk6_mission"]["think_traces_logged"] == 1
    assert payload["active_mission"] == payload["mk6_mission"]
    assert payload["mk6_corpus"]["mk6_combined_sft"] == 10
    assert payload["mk6_corpus"]["mk6_combined_dpo"] == 4
    assert payload["mk6_corpus"]["mk6_combined_rlvr"] == 3
    assert payload["mk6_corpus"]["mk7_frontier_sft"] == 2


def test_api_dual_progress_isolates_mk7_stats_and_mk8_climb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import api_server
    import science_bot as sb_mod

    mem_dir = tmp_path / "memory"
    tdir = mem_dir / "training"
    tdir.mkdir(parents=True, exist_ok=True)
    db_path = mem_dir / "science.db"
    feed_path = mem_dir / "feed.json"

    monkeypatch.setattr(sb_mod, "DB_FILE", db_path)
    monkeypatch.setattr(sb_mod, "FEED_FILE", feed_path)
    monkeypatch.setattr(api_server.science_bot, "DB_FILE", db_path, raising=False)
    monkeypatch.setattr(api_server.science_bot, "get_status", lambda: {
        "running": True,
        "model": "sciencebot-mk7-8b",
        "provider": "ollama",
        "runs_per_hour": 10.0,
        "concurrent_cycles": 4,
    })

    bot = sb_mod.ScienceBot()
    bot._upsert_article_db({
        "id": "mk6_iso_old",
        "created_at": "2026-12-23T01:00:00+00:00",
        "title": "Mk6 Baseline Row",
        "domain": "Astrophysics",
        "sciencebot_version": "sciencebot-mk6-8b",
        "verified": True,
        "experiment_passed": True,
        "published": True,
        "novelty_score": 74,
    })
    bot._upsert_article_db({
        "id": "mk7_bh_1",
        "created_at": "2026-12-25T14:11:00+00:00",
        "title": "Kerr Photon-Ring Lyapunov Demagnification",
        "domain": "Black Hole Physics",
        "sciencebot_version": "sciencebot-mk7-8b",
        "verified": True,
        "experiment_passed": True,
        "published": True,
        "is_unique": True,
        "data_first": True,
        "novelty_score": 88,
        "think_trace": "Checking Kerr critical curve.",
    })
    bot._upsert_article_db({
        "id": "mk7_bh_2",
        "created_at": "2026-12-25T14:20:00+00:00",
        "title": "GW170817 Incomplete Section",
        "domain": "Gravitational-Wave Astrophysics",
        "sciencebot_version": "sciencebot-mk7-8b",
        "verified": False,
        "experiment_passed": False,
        "published": False,
    })

    (tdir / "mk7_frontier_sft.jsonl").write_text("{}\n" * 15, encoding="utf-8")
    (tdir / "mk7_frontier_dpo.jsonl").write_text("{}\n" * 6, encoding="utf-8")
    (tdir / "mk7_frontier_rlvr.jsonl").write_text("{}\n" * 5, encoding="utf-8")
    (tdir / "mk8_frontier_sft.jsonl").write_text("{}\n" * 3, encoding="utf-8")

    monkeypatch.setenv("MATHWHIZ_BRIDGE_URL", "off")
    payload = api_server._compute_science_dual_progress()

    assert payload["active_generation"] == "Mk7 (8B)"
    assert "Mk7" in payload["lesson"] and "Mk8" in payload["lesson"]
    assert payload["mk6_mission"]["total_cycles"] == 1
    assert payload["mk7_mission"]["total_cycles"] == 2
    assert payload["mk7_mission"]["successful_sciences"] == 1
    assert payload["mk7_mission"]["pass_pct"] == 50.0
    assert payload["mk7_mission"]["unique_findings"] == 1
    assert payload["mk7_mission"]["tiers"]["frontier_85"] == 1
    assert payload["active_mission"] == payload["mk7_mission"]
    assert payload["mk6_corpus"]["mk8_frontier_sft"] == 3

    sci_html = (Path(__file__).resolve().parent / "dashboard" / "science.html").read_text(encoding="utf-8")
    assert "d.mk7_mission" in sci_html
    assert "Climb to Mk8" in sci_html
    assert "activeTrainBox" in sci_html
    assert "renderActiveTrainProgress" in sci_html


def test_parse_local_rocm_train_log_progress(tmp_path: Path) -> None:
    import api_server

    log_p = tmp_path / "train_sciencebot_win_20261225_132304.log"
    log_p.write_text(
        "=== Native Windows ROCm QLoRA Training (sciencebot -> sciencebot-mk8-8b) ===\n"
        " 12%|█▏ | 50/415 [46:28<4:32:13, 44.75s/it]\n"
        "{'loss': 1.4619, 'mean_token_accuracy': 0.6944, 'epoch': 0.12}\n"
        " 12%|█▏ | 51/415 [47:38<5:18:29, 52.50s/it]\n",
        encoding="utf-8",
    )
    info = api_server._parse_local_rocm_train_log(log_p)
    assert info["local"] is True
    assert info["active"] is True
    assert info["model_name"] == "sciencebot-mk8-8b"
    assert info["stage_num"] == 0
    assert info["step"] == 51
    assert info["total_steps"] == 415
    assert info["pct"] == 12.3
    assert info["loss"] == "1.4619"
    assert info["token_acc"] == "69.4%"
    assert info["eta"] == "5:18:29"

    # Also verify PowerShell 5.1 Tee-Object UTF-16LE logs (with BOM \xff\xfe) parse cleanly
    log_u16 = tmp_path / "train_sciencebot_win_20261225_141543.log"
    log_u16.write_bytes(
        (
            "=== Native Windows ROCm QLoRA Training (sciencebot -> sciencebot-mk8-8b) ===\r\n"
            "  1%|          | 4/415 [02:06<3:18:35, 28.99s/it]\r\n"
            "{'loss': 1.8123, 'mean_token_accuracy': 0.642, 'epoch': 0.01}\r\n"
        ).encode("utf-16")
    )
    info16 = api_server._parse_local_rocm_train_log(log_u16)
    assert info16["active"] is True
    assert info16["model_name"] == "sciencebot-mk8-8b"
    assert info16["step"] == 4
    assert info16["total_steps"] == 415
    assert info16["pct"] == 1.0
    assert info16["eta"] == "3:18:35"
    assert info16["loss"] == "1.8123"
    assert info16["token_acc"] == "64.2%"





