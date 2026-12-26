"""CLI & HTTP client for registering and battling the host SER5 PvP Math Arena."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

from bot.agent import ChallengerBotAgent
from bot.brain_paths import get_config_path

CONFIG_PATH = get_config_path()


def _http_json(method: str, url: str, payload: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> dict[str, Any]:
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=45.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def register_bot(server_url: str, *, bot_id: str, display_name: str, author: str = "", architecture: str = "StarterPolicyValueNet") -> dict[str, Any]:
    out = _http_json(
        "POST",
        server_url.rstrip("/") + "/api/pvp/register",
        {
            "bot_id": bot_id,
            "display_name": display_name,
            "specialty": "Autonomous Challenger Starter Bot",
            "author": author,
            "architecture": architecture,
        },
    )
    cfg_path = get_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps({"server_url": server_url.rstrip("/"), "bot_id": out["bot"]["bot_id"], "api_key": out["api_key"]}, indent=2), encoding="utf-8")
    return out


def battle_arena(server_url: str | None = None, api_key: str | None = None) -> dict[str, Any]:
    cfg_path = get_config_path()
    creds = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    srv = (server_url or creds.get("server_url") or os.environ.get("PVP_ARENA_URL") or "http://mathwhiz-host:8765").rstrip("/")
    key = api_key or creds.get("api_key") or os.environ.get("PVP_BOT_KEY") or ""
    if not key:
        raise RuntimeError("Missing API key: register your bot first via register_bot().")

    challenges = _http_json("GET", f"{srv}/api/pvp/challenges").get("challenges", [])
    agent = ChallengerBotAgent()
    results = []
    for ch in challenges:
        sol = agent.solve_challenge(ch)
        body: dict[str, Any] = {"challenge_id": ch["id"], "elapsed_ms": sol.get("elapsed_ms", 0.0), "notes": str(sol.get("note") or sol.get("notes") or "")}
        if ch["division"] == "algebra_answers":
            body["verdict"] = sol["verdict"]
            body["solutions"] = sol["solutions"]
        elif ch["division"] == "word_competition":
            body["final_answer"] = sol["final_answer"]
        elif ch["division"] == "lean4_proof":
            body["lean4_code"] = sol["lean4_code"]
        sub = _http_json("POST", f"{srv}/api/pvp/submit", body, headers={"X-Bot-Key": key})
        results.append({"challenge": ch["title"], "division": ch["division"], "verified_ok": sub["verified_ok"], "score": sub["score"], "winner": sub["match"]["winner_bot_id"]})
    board = _http_json("GET", f"{srv}/api/pvp/leaderboard")
    return {"server_url": srv, "submitted": results, "leaderboard": board.get("bots", [])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Battle the Math Whiz PvP Arena")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_reg = sub.add_parser("register")
    p_reg.add_argument("--server", default="http://mathwhiz-host:8765")
    p_reg.add_argument("--bot-id", required=True)
    p_reg.add_argument("--name", required=True)
    p_reg.add_argument("--author", default="")
    p_bat = sub.add_parser("battle")
    p_bat.add_argument("--server", default=None)
    args = ap.parse_args()
    if args.cmd == "register":
        print(json.dumps(register_bot(args.server, bot_id=args.bot_id, display_name=args.name, author=args.author), indent=2))
    else:
        print(json.dumps(battle_arena(args.server), indent=2))
