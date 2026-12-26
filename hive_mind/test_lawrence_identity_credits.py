"""Tests for user-chosen Lawrence instance naming and Knowledge Base bot contributor credit."""
from __future__ import annotations

from pathlib import Path
import sqlite3
import pytest


def test_fresh_lawrence_requires_user_name_and_persists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import lawrence_identity as li

    id_file = tmp_path / "lawrence_identity.json"
    env_file = tmp_path / ".env"
    env_file.write_text("BRAIN_PROVIDER=ollama\n", encoding="utf-8")
    monkeypatch.delenv("LAWRENCE_NAME", raising=False)
    monkeypatch.setattr(li, "IDENTITY_FILE", id_file)
    monkeypatch.setattr(li, "ENV_FILE", env_file)

    # Fresh install must ask user to pick a name
    fresh = li.get_lawrence_identity()
    assert fresh["needs_naming"] is True
    assert fresh["named_by_user"] is False

    # User picks a custom name -> saved & persisted
    named = li.set_lawrence_identity("Atlas")
    assert named["name"] == "Atlas"
    assert named["needs_naming"] is False
    assert named["named_by_user"] is True
    assert named["instance_id"].startswith("atlas-")
    assert "LAWRENCE_NAME=Atlas" in env_file.read_text(encoding="utf-8")

    # Reload returns exact chosen name & formats bot credits accurately
    reloaded = li.get_lawrence_identity()
    assert reloaded["name"] == "Atlas"
    assert reloaded["needs_naming"] is False
    assert li.format_bot_credit("ScienceBot", model_version="sciencebot-mk8-8b") == "Atlas · ScienceBot Mk8"
    assert li.format_bot_credit("MathWhiz") == "Atlas · MathWhiz"
    assert li.format_bot_credit("CodeBot", model_version="codebot-3.0-8b") == "Atlas · CodeBot (codebot-3.0-8b)"


def test_knowledge_base_preserves_contributing_bot_credit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient
    import api_server
    import lawrence_identity as li
    import science_bot as sb_mod

    id_file = tmp_path / "lawrence_identity.json"
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")
    monkeypatch.delenv("LAWRENCE_NAME", raising=False)
    monkeypatch.setattr(li, "IDENTITY_FILE", id_file)
    monkeypatch.setattr(li, "ENV_FILE", env_file)
    li.set_lawrence_identity("Lawrence", persist_env=False)

    db_path = tmp_path / "science.db"
    feed_path = tmp_path / "feed.json"
    monkeypatch.setattr(sb_mod, "DB_FILE", db_path)
    monkeypatch.setattr(sb_mod, "FEED_FILE", feed_path)
    monkeypatch.setattr(api_server.science_bot, "DB_FILE", db_path, raising=False)
    monkeypatch.setattr(api_server.science_bot, "_publish_static_site", lambda: None)

    bot = sb_mod.ScienceBot()
    # Local discovery gets local bot's credit
    bot._upsert_article_db({
        "id": "loc_001",
        "created_at": "2026-12-26T18:00:00+00:00",
        "title": "Local Exoplanet Radius Valley Scaling",
        "domain": "Exoplanets",
        "insight": "Confirmed real-catalog period-radius scaling.",
        "hypothesis": "Period predicts radius.",
        "verified": True,
        "experiment_passed": True,
        "published": True,
        "sciencebot_version": "sciencebot-mk8-8b",
    })
    api_server.science_bot.feed = bot._load_articles_from_db()
    assert api_server.science_bot.feed[0]["contributor_bot"] == "Lawrence · ScienceBot Mk8"

    # Remote user's custom-named Lawrence ("Nova") contributes via /api/science/contribute -> keeps Nova's credit!
    client = TestClient(api_server.app)
    r = client.post(
        "/api/science/contribute",
        json={
            "id": "rem_002",
            "title": "Remote LIGO GW250114 Ringdown QNM Coherence",
            "domain": "Black Hole Physics",
            "insight": "Independent verification of GW250114 H1-L1 coherence.",
            "verified": True,
            "experiment_passed": True,
            "sciencebot_version": "sciencebot-mk8-8b",
            "lawrence_name": "Nova",
            "contributor_bot": "Nova · ScienceBot Mk8",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["lawrence_name"] == "Nova"
    assert body["contributor_bot"] == "Nova · ScienceBot Mk8"

    # Verify credits endpoint credits BOTH Lawrence and Nova accurately
    cr = client.get("/api/knowledge/credits")
    assert cr.status_code == 200
    cred_map = {x["bot"]: x["articles"] for x in cr.json()["credits"]}
    assert cred_map.get("Lawrence · ScienceBot Mk8") == 1
    assert cred_map.get("Nova · ScienceBot Mk8") == 1

    # Verify renaming via POST /api/lawrence/identity works
    ren = client.post("/api/lawrence/identity", json={"name": "Kepler"})
    assert ren.status_code == 200
    assert ren.json()["identity"]["name"] == "Kepler"
    assert ren.json()["status"]["name"] == "Kepler"
