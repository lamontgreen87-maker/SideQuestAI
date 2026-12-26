"""Standalone Local Challenger Web Dashboard & PvP Control Center (port 8790)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from bot.agent import ChallengerBotAgent
from bot.arena_client import battle_arena, register_bot
from bot.brain_paths import brain_fingerprint, get_brain_dir, get_ckpt_path, get_config_path, get_hist_path, is_brain_locked
from bot.train_from_scratch import train_starter_network

UI_DIR = Path(__file__).resolve().parent
ROOT_DIR = UI_DIR.parent


class TrainReq(BaseModel):
    epochs: int = 12
    lr: float = 2e-3


class TestSolveReq(BaseModel):
    mode: str = "algebra"
    text: str


class RegisterReq(BaseModel):
    server_url: str = "http://mathwhiz-host:8765"
    bot_id: str
    display_name: str
    author: str = ""


class BattleReq(BaseModel):
    server_url: str | None = None


def create_starter_ui_app() -> FastAPI:
    app = FastAPI(title="Math Whiz Challenger Dashboard", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse((UI_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/local/status")
    def local_status() -> dict[str, Any]:
        hist_path = get_hist_path()
        cfg_path = get_config_path()
        ckpt_path = get_ckpt_path()
        hist = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.is_file() else None
        creds = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else None
        guide = (ROOT_DIR / "AI_BUILDER_GUIDE.md").read_text(encoding="utf-8") if (ROOT_DIR / "AI_BUILDER_GUIDE.md").is_file() else ""
        default_srv = os.environ.get("PVP_ARENA_URL", "").strip() or "http://mathwhiz-host:8765"
        return {
            "default_server": default_srv,
            "training": hist,
            "registered": {"bot_id": creds.get("bot_id"), "server_url": creds.get("server_url")} if creds else None,
            "brain_dir": str(get_brain_dir()),
            "brain_exists": ckpt_path.is_file(),
            "brain_locked": is_brain_locked(),
            "brain_sha256": brain_fingerprint(),
            "guide_markdown": guide,
        }

    @app.post("/api/local/train")
    def local_train(req: TrainReq) -> dict[str, Any]:
        try:
            return train_starter_network(epochs=req.epochs, lr=req.lr)
        except PermissionError as exc:
            raise HTTPException(status_code=423, detail=str(exc)) from exc

    @app.post("/api/local/solve")
    def local_solve(req: TestSolveReq) -> dict[str, Any]:
        agent = ChallengerBotAgent()
        if req.mode == "word":
            return agent.solve_word(req.text)
        if req.mode == "lean4":
            return agent.solve_challenge({"division": "lean4_proof", "payload": {"lean_target": req.text}})
        eqs = [p.strip() for p in req.text.split(";") if p.strip()]
        return agent.solve_algebra(eqs)

    @app.post("/api/local/register")
    def local_register(req: RegisterReq) -> dict[str, Any]:
        try:
            return register_bot(req.server_url, bot_id=req.bot_id, display_name=req.display_name, author=req.author)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/local/battle")
    def local_battle(req: BattleReq) -> dict[str, Any]:
        try:
            return battle_arena(server_url=req.server_url)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    args = ap.parse_args()
    uvicorn.run(create_starter_ui_app(), host=args.host, port=args.port)
