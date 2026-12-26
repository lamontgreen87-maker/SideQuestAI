"""Comprehensive tests for Small LLM Translator Coercion, Multiplayer PvP Arena, & Challenger Starter Kit."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from math_whiz.cli import main as cli_main
from math_whiz.lean_kernel import get_lean_status
from math_whiz.memory import ExperienceStore
from math_whiz.pvp_arena import ensure_pvp_daily_challenges, judge_pvp_challenge, register_pvp_bot, submit_pvp_solution
from math_whiz.translator import (
    _coerce_llm_equations,
    _coerce_llm_opt_str,
    _expand_adjacent_vars,
    translate_and_solve,
)
from math_whiz.web import create_app


def _ollama_online() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def test_llm_json_coercion_and_open_prose_with_ollama(tmp_path: Path, monkeypatch) -> None:
    """Verify defensive small-LLM coercion helpers + optional live Ollama autoformalizer."""
    assert _coerce_llm_opt_str("None") is None
    assert _coerce_llm_opt_str("null") is None
    assert _coerce_llm_equations([{"lhs_str": "f", "rhs_str": "3*s"}, "['f + s = 48']"]) == (
        "f = 3*s",
        "f + s = 48",
    )
    assert _expand_adjacent_vars("xy + 2", ["x", "y"]) == "x*y + 2"

    # Deterministic phrasing upgrade: "sum to"
    store = ExperienceStore(tmp_path / "prose.db")
    det = translate_and_solve(
        "If three consecutive odd integers sum to 57, find the largest integer.",
        store=store,
        run_lean4=False,
    )
    assert det.status == "VERIFIED"
    assert det.final_answer == "21"

    if _ollama_online():
        monkeypatch.setenv("MATH_WHIZ_LLM_URL", "http://127.0.0.1:11434/v1")
        monkeypatch.setenv("MATH_WHIZ_LLM_MODEL", "qwen2.5:3b")
        res = translate_and_solve(
            "A father is three times as old as his son, and the sum of their ages is 48. Find the age of the son.",
            store=store,
            run_lean4=False,
        )
        assert res.status == "VERIFIED"
        assert res.final_answer == "12"


def test_pvp_arena_registration_anticheat_critic_and_pairwise_elo(tmp_path: Path) -> None:
    """Verify per-bot keys, answer-hiding, Critic Bounties, Lean anti-cheat, & pairwise Elo."""
    db_path = tmp_path / "pvp.db"
    store = ExperienceStore(db_path)
    app = create_app(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", auth_token="host_secret", start_engine=False)

    with TestClient(app) as client:
        # 1. Register two distinct external bots (one-time per-bot API key)
        reg_a = client.post(
            "/api/pvp/register",
            json={"bot_id": "alice-net", "display_name": "Alice Transformer", "author": "Alice", "architecture": "Transformer"},
        )
        assert reg_a.status_code == 200
        key_a = reg_a.json()["api_key"]
        assert key_a.startswith("mwpvp_")

        reg_b = client.post(
            "/api/pvp/register",
            json={"bot_id": "bob-net", "display_name": "Bob Heuristic", "author": "Bob", "architecture": "Heuristic"},
        )
        assert reg_b.status_code == 200
        key_b = reg_b.json()["api_key"]

        # Reserved host ID cannot be stolen via external registration
        bad_reg = client.post("/api/pvp/register", json={"bot_id": "ser5-math-whiz", "display_name": "Spoofer"})
        assert bad_reg.status_code == 422

        # 2. Public challenges endpoint MUST strip secret answers from word_competition
        ch_res = client.get("/api/pvp/challenges")
        assert ch_res.status_code == 200
        challenges = ch_res.json()["challenges"]
        assert len(challenges) == 8
        word_chs = [c for c in challenges if c["division"] == "word_competition"]
        alg_chs = [c for c in challenges if c["division"] == "algebra_answers"]
        lean_chs = [c for c in challenges if c["division"] == "lean4_proof"]
        assert len(word_chs) == 3 and len(alg_chs) == 3 and len(lean_chs) == 2
        assert "answer" not in word_chs[0]["payload"]

        # Unauthenticated / bogus X-Bot-Key MUST return 401
        unauth = client.post("/api/pvp/submit", json={"challenge_id": alg_chs[0]["id"], "solutions": []})
        assert unauth.status_code == 401
        bad_key = client.post("/api/pvp/submit", headers={"X-Bot-Key": "wrong_key"}, json={"challenge_id": alg_chs[0]["id"]})
        assert bad_key.status_code == 401

        # 3. Division 1 Critic Bounty: Bob submits partial root on coupled Sum-Product challenge; Alice submits BOTH symmetric roots
        coupled_ch = [c for c in alg_chs if len(c["payload"]["equations"]) == 2][0]
        # Fetch underlying challenge equations from store cleanly for ground truth calculation
        raw_coupled = store.get_pvp_challenge(coupled_ch["id"])
        assert raw_coupled is not None
        solved_ser5 = translate_and_solve(" ; ".join(raw_coupled["payload"]["equations"]), store=store, run_lean4=False)
        both_roots = [dict(s) for s in solved_ser5.solutions]
        assert len(both_roots) >= 2

        sub_bob = client.post(
            "/api/pvp/submit",
            headers={"X-Bot-Key": key_b},
            json={"challenge_id": coupled_ch["id"], "verdict": "VERIFIED", "solutions": [both_roots[0]], "elapsed_ms": 25.0},
        )
        assert sub_bob.status_code == 200
        assert sub_bob.json()["verified_ok"] is True

        sub_alice = client.post(
            "/api/pvp/submit",
            headers={"X-Bot-Key": key_a},
            json={"challenge_id": coupled_ch["id"], "verdict": "VERIFIED", "solutions": both_roots, "elapsed_ms": 30.0},
        )
        assert sub_alice.status_code == 200
        match_info = sub_alice.json()["match"]
        assert match_info["winner_bot_id"] == "alice-net"
        subs_by_id = {s["bot_id"]: s for s in match_info["submissions"]}
        assert subs_by_id["bob-net"]["critic_downgraded"] is True
        assert subs_by_id["bob-net"]["verdict"] == "PARTIAL"

        # 4. Leaderboard never leaks API keys & reflects Critic Bounty + Pairwise Elo
        lb = client.get("/api/pvp/leaderboard").json()["bots"]
        lb_map = {b["bot_id"]: b for b in lb}
        assert "api_key_hash" not in lb_map["alice-net"]
        assert lb_map["alice-net"]["elo"] > lb_map["bob-net"]["elo"]
        assert lb_map["alice-net"]["critic_bounties"] >= 1

        # 5. Division 3 Lean 4 anti-cheat checks (changed theorem goal + `sorry` rejected)
        lch = lean_chs[0]
        cheat_sig = client.post(
            "/api/pvp/submit",
            headers={"X-Bot-Key": key_b},
            json={"challenge_id": lch["id"], "lean4_code": "import Mathlib.Tactic\n\ntheorem fake_goal : True := by trivial"},
        )
        assert cheat_sig.status_code == 200
        assert cheat_sig.json()["verified_ok"] is False
        assert cheat_sig.json()["verdict"] == "REJECTED"

        hdr_prefix = lch["payload"]["lean_target"].split(":= by", 1)[0].rstrip() + " := by"
        cheat_sorry = client.post(
            "/api/pvp/submit",
            headers={"X-Bot-Key": key_b},
            json={"challenge_id": lch["id"], "lean4_code": f"{hdr_prefix}\n  sorry\n"},
        )
        assert cheat_sorry.json()["verified_ok"] is False
        assert cheat_sorry.json()["verdict"] == "REJECTED"

        # 6. Host SER5 automated entry (protected by host auth token)
        unauth_ser5 = client.post("/api/pvp/run-ser5?run_lean4=false")
        assert unauth_ser5.status_code == 401
        run_ser5 = client.post("/api/pvp/run-ser5?run_lean4=false", headers={"Authorization": "Bearer host_secret"})
        assert run_ser5.status_code == 200
        assert run_ser5.json()["ser5_entries_added"] == 6  # 3 algebra + 3 word (lean skipped with run_lean4=false)


def test_downloadable_challenger_starter_kit_trains_and_runs_end_to_end(tmp_path: Path) -> None:
    """Download ZIP from server, extract to fresh folder, run its pytest suite, and battle host."""
    db_path = tmp_path / "host.db"
    store = ExperienceStore(db_path)
    app = create_app(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", start_engine=False)

    extract_dir = tmp_path / "extracted_challenger"
    with TestClient(app) as client:
        html = client.get("/").text
        assert "PvP Bot Arena" in html
        assert "Download Challenger Starter Kit" in html

        zres = client.get("/api/pvp/starter-kit.zip")
        assert zres.status_code == 200
        assert "application/zip" in zres.headers["content-type"]

        with zipfile.ZipFile(io.BytesIO(zres.content)) as zf:
            names = set(zf.namelist())
            assert "math-whiz-challenger-kit/AI_BUILDER_GUIDE.md" in names
            assert "math-whiz-challenger-kit/bot/train_from_scratch.py" in names
            assert "math-whiz-challenger-kit/ui/local_arena.py" in names
            assert "math-whiz-challenger-kit/ui/index.html" in names
            zf.extractall(extract_dir)

    kit_root = extract_dir / "math-whiz-challenger-kit"
    assert (kit_root / "tests" / "test_starter_kit.py").is_file()

    # Run pytest directly inside the extracted standalone starter kit folder (clean isolated PYTHONPATH)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(kit_root)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        cwd=str(kit_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"Starter kit pytest failed:\n{proc.stdout}\n{proc.stderr}"

    # Verify extracted ChallengerBotAgent solves real challenges against the host PvP API
    sys.path.insert(0, str(kit_root))
    try:
        from bot.agent import ChallengerBotAgent  # type: ignore[import-not-found]

        agent = ChallengerBotAgent()
        with TestClient(app) as client:
            client.post("/api/pvp/run-ser5?run_lean4=false")
            key = client.post(
                "/api/pvp/register",
                json={"bot_id": "kit-bot-v1", "display_name": "Starter Kit Neural Bot"},
            ).json()["api_key"]
            ch_list = client.get("/api/pvp/challenges").json()["challenges"]
            alg_only = [c for c in ch_list if c["division"] in ("algebra_answers", "word_competition")]
            for ch in alg_only:
                sol = agent.solve_challenge(ch)
                payload = {"challenge_id": ch["id"], "elapsed_ms": sol.get("elapsed_ms", 5.0)}
                if ch["division"] == "algebra_answers":
                    payload["verdict"] = sol["verdict"]
                    payload["solutions"] = sol["solutions"]
                else:
                    payload["final_answer"] = sol["final_answer"]
                sub = client.post("/api/pvp/submit", headers={"X-Bot-Key": key}, json=payload)
                assert sub.status_code == 200
                assert sub.json()["verified_ok"] is True, f"Challenger failed {ch['title']}: {sub.json()}"
    finally:
        if str(kit_root) in sys.path:
            sys.path.remove(str(kit_root))

    # CLI pvp-round & export-starter-kit sanity
    cli_kit_dir = tmp_path / "cli_kit_export"
    assert cli_main(["--db", str(db_path), "pvp-round", "--no-lean4"]) == 0
    assert cli_main(["export-starter-kit", str(cli_kit_dir)]) == 0
    assert (cli_kit_dir / "AI_BUILDER_GUIDE.md").is_file()


def test_starter_kit_brain_dir_and_lock_preserve_weights(tmp_path: Path, monkeypatch) -> None:
    """Custom CHALLENGER_BRAIN_DIR + CHALLENGER_BRAIN_LOCK=1 keeps weights untouched across updates."""
    from math_whiz.pvp_starter import export_challenger_starter_kit

    kit_dir = tmp_path / "kit"
    brain_dir = tmp_path / "persistent_brain"
    export_challenger_starter_kit(kit_dir, server_url="http://mathwhiz-host:8765")

    monkeypatch.setenv("CHALLENGER_BRAIN_DIR", str(brain_dir))
    monkeypatch.delenv("CHALLENGER_BRAIN_LOCK", raising=False)
    monkeypatch.setenv("PVP_ARENA_URL", "http://mathwhiz-host:8765")

    sys.path.insert(0, str(kit_dir))
    try:
        for mod_name in list(sys.modules):
            if mod_name == "bot" or mod_name.startswith("bot.") or mod_name == "ui" or mod_name.startswith("ui."):
                sys.modules.pop(mod_name, None)

        from fastapi.testclient import TestClient  # type: ignore[import-not-found]
        from ui.local_arena import create_starter_ui_app  # type: ignore[import-not-found]

        with TestClient(create_starter_ui_app()) as client:
            r1 = client.post("/api/local/train", json={"epochs": 10})
            assert r1.status_code == 200
            sha_before = r1.json()["brain_sha256"]
            assert sha_before
            assert (brain_dir / "starter_brain.pt").is_file()

            monkeypatch.setenv("CHALLENGER_BRAIN_LOCK", "1")
            st = client.get("/api/local/status").json()
            assert st["brain_locked"] is True
            assert st["brain_sha256"] == sha_before
            assert st["default_server"] == "http://mathwhiz-host:8765"

            blocked = client.post("/api/local/train", json={"epochs": 5})
            assert blocked.status_code == 423
            st_after = client.get("/api/local/status").json()
            assert st_after["brain_sha256"] == sha_before
    finally:
        if str(kit_dir) in sys.path:
            sys.path.remove(str(kit_dir))
        for mod_name in list(sys.modules):
            if mod_name == "bot" or mod_name.startswith("bot.") or mod_name == "ui" or mod_name.startswith("ui."):
                sys.modules.pop(mod_name, None)


def test_host_set_stage_and_rookie_pvp_duel_sync(tmp_path: Path, monkeypatch) -> None:
    """Host Mathbot sets escalating PvP stage rounds and 1-CPU Rookie syncs, duels, and learns."""
    from math_whiz.pvp_arena import run_rookie_pvp_sync, set_pvp_stage_round

    host_db = tmp_path / "host.db"
    rookie_db = tmp_path / "rookie.db"
    host_ckpts = tmp_path / "host_ckpts"
    rookie_ckpts = tmp_path / "rookie_ckpts"

    host_store = ExperienceStore(host_db)
    rookie_store = ExperienceStore(rookie_db)

    # Seed one verified Host stumper equation so Mathbot curates from its learned archive on escalation
    pid = host_store.upsert_problem(
        canonical_sig="HOST_STUMP_R2",
        equations=("sqrt(x + 3) + x = 9",),
        source="frontier:stumper",
        sympy_stumper=True,
    )
    host_store.record_problem_result(
        pid,
        verdict="VERIFIED",
        solutions=({"x": "6"},),
        trace_summary=[{"stage": "Solved stumper"}],
    )

    # 1. Host sets Stage Round 1 (baseline 8 challenges, SER5 enters first)
    st1 = set_pvp_stage_round(host_store, checkpoints_dir=str(host_ckpts), run_lean4=False)
    assert st1["round_num"] == 1
    assert st1["escalated"] is False
    assert st1["challenges_total"] == 8
    assert st1["ser5_entries_added"] == 6  # 3 alg + 3 word (lean skipped with run_lean4=False)

    # Calling again before contenders enter must NOT spam extra rounds
    st1_repeat = set_pvp_stage_round(host_store, checkpoints_dir=str(host_ckpts), run_lean4=False)
    assert st1_repeat["round_num"] == 1
    assert st1_repeat["escalated"] is False
    assert st1_repeat["challenges_total"] == 8

    # 2. Wire Rookie PvP sync over TestClient HTTP against Host API
    host_app = create_app(db_path=host_db, checkpoints_dir=host_ckpts, auth_token="secret_tok", start_engine=False)
    with TestClient(host_app) as client:
        def _fake_http(method: str, url: str, payload=None, *, headers=None, timeout_s: float = 20.0):
            path = "/" + url.split("://", 1)[1].split("/", 1)[1]
            if method == "GET":
                resp = client.get(path, headers=headers or {})
            else:
                resp = client.post(path, json=payload, headers=headers or {})
            resp.raise_for_status()
            return resp.json()

        monkeypatch.setattr("math_whiz.pvp_arena._http_pvp_json", _fake_http)

        r_sync = run_rookie_pvp_sync(
            rookie_store,
            server_url="http://mathwhiz-host:8765",
            bot_id="rookie-1c",
            display_name="Rookie 1-CPU",
            checkpoints_dir=str(rookie_ckpts),
            run_lean4=False,
            max_per_tick=8,
        )
        assert r_sync["played"] == 6
        assert len(r_sync["matches"]) == 6
        lb = client.get("/api/pvp/leaderboard").json()["bots"]
        bot_ids = {b["bot_id"] for b in lb}
        assert {"ser5-math-whiz", "rookie-1c"} <= bot_ids

        # Manual HTTP escalation via /api/pvp/set-stage deals Round 2 & Host sets the bar
        esc_resp = client.post(
            "/api/pvp/set-stage?force_new_round=true&run_lean4=false",
            headers={"X-Math-Whiz-Token": "secret_tok"},
        )
        assert esc_resp.status_code == 200
        esc_json = esc_resp.json()
        assert esc_json["round_num"] == 2
        assert esc_json["escalated"] is True
        assert esc_json["seeded_new"] >= 3
        assert esc_json["challenges_total"] >= 11

        # Rookie steps onto Round 2 and handles remaining open challenges cleanly
        r_sync2 = run_rookie_pvp_sync(
            rookie_store,
            server_url="http://mathwhiz-host:8765",
            bot_id="rookie-1c",
            display_name="Rookie 1-CPU",
            checkpoints_dir=str(rookie_ckpts),
            run_lean4=False,
            max_per_tick=8,
        )
        assert r_sync2["played"] >= 3
        stats = rookie_store.get_app_setting("pvp_rookie_stats")
        assert isinstance(stats, dict) and stats["total_played"] >= 9


def test_external_llm_client_providers_fallback_and_cooldown(tmp_path: Path, monkeypatch) -> None:
    """Verify Gemini/Groq/OpenRouter URL normalization, 400 fallback, and 429 cooldown gating."""
    import io
    import json
    import urllib.error
    import urllib.request
    import math_whiz.llm_client as lc
    from math_whiz.lean_prover import OpenAICompatTacticProposer
    from math_whiz.stage8_researcher import call_stage8_researcher_json
    from math_whiz.translator import translate_and_solve

    assert lc.resolve_chat_completions_url("https://generativelanguage.googleapis.com/v1beta/openai") == (
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )
    assert lc.resolve_chat_completions_url("https://api.groq.com/openai/v1") == (
        "https://api.groq.com/openai/v1/chat/completions"
    )
    assert lc.resolve_chat_completions_url("https://openrouter.ai/api/v1") == (
        "https://openrouter.ai/api/v1/chat/completions"
    )
    assert lc.resolve_chat_completions_url("http://127.0.0.1:11434") == (
        "http://127.0.0.1:11434/v1/chat/completions"
    )
    assert lc.is_local_llm_url("http://host.docker.internal:11434/v1") is True
    assert lc.is_local_llm_url("https://api.groq.com/openai/v1") is False

    seen_reqs: list[tuple[str, dict[str, str], dict[str, object]]] = []
    monkeypatch.setattr(lc, "_LAST_REMOTE_CALL_TS", 0.0)
    monkeypatch.setattr(lc, "_COOLDOWN_UNTIL_TS", 0.0)
    monkeypatch.setenv("MATH_WHIZ_LLM_MIN_INTERVAL_SEC", "0")

    class _FakeResp:
        def __init__(self, payload: dict[str, object]) -> None:
            self._data = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def _fake_urlopen(req, timeout=30.0):
        body = json.loads(req.data.decode("utf-8"))
        hdrs = {k.lower(): v for k, v in req.header_items()}
        seen_reqs.append((req.full_url, hdrs, body))
        # Simulate external endpoint rejecting response_format once (HTTP 400), then succeeding
        if "response_format" in body and "openrouter.ai" in req.full_url:
            raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", None, io.BytesIO(b"{}"))
        if "gemini" in str(body.get("model") or "") and "Translate the competition math problem" in json.dumps(body.get("messages") or []):
            return _FakeResp({
                "choices": [{
                    "message": {
                        "content": json.dumps({
                            "problem_kind": "equation_system",
                            "equations": ["x + y = 12", "x - y = 4"],
                            "domain": {"x": "positive", "y": "positive"},
                            "positive_vars": ["x", "y"],
                            "integer_vars": [],
                            "target_quantity": "x*y",
                            "target_aggregator": None,
                        })
                    }
                }]
            })
        if "rate-limit-test" in str(body.get("model") or ""):
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "12"}, io.BytesIO(b"{}"))
        return _FakeResp({
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "title": "Demo",
                        "tactics": ["  linarith"],
                    })
                }
            }]
        })

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    # 1. OpenRouter header injection + HTTP 400 response_format fallback in researcher
    monkeypatch.setenv("MATH_WHIZ_LLM_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("MATH_WHIZ_LLM_MODEL", "qwen/qwen3-32b:free")
    monkeypatch.setenv("MATH_WHIZ_LLM_KEY", "or_test_key")
    monkeypatch.delenv("MATH_WHIZ_PROVER_URL", raising=False)
    monkeypatch.delenv("MATH_WHIZ_PROVER_MODEL", raising=False)
    monkeypatch.delenv("MATH_WHIZ_PROVER_KEY", raising=False)
    monkeypatch.delenv("MATH_WHIZ_RESEARCHER_URL", raising=False)
    monkeypatch.delenv("MATH_WHIZ_RESEARCHER_MODEL", raising=False)
    parsed, used_mod = call_stage8_researcher_json("sys", "usr", timeout_s=10.0)
    assert used_mod == "qwen/qwen3-32b:free"
    assert parsed and parsed["title"] == "Demo" and parsed["tactics"] == ["  linarith"]
    assert len(seen_reqs) == 2
    assert seen_reqs[0][0] == "https://openrouter.ai/api/v1/chat/completions"
    assert "http-referer" in seen_reqs[0][1]
    assert "response_format" in seen_reqs[0][2]
    assert "response_format" not in seen_reqs[1][2]

    # 2. Gemini /v1beta/openai path in Translator & Prover without injecting /v1/
    seen_reqs.clear()
    monkeypatch.setenv("MATH_WHIZ_LLM_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
    monkeypatch.setenv("MATH_WHIZ_LLM_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("MATH_WHIZ_PROVER_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
    monkeypatch.setenv("MATH_WHIZ_PROVER_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("MATH_WHIZ_PROVER_KEY", "gm_test_key")
    store = ExperienceStore(tmp_path / "ext_gemini.db")
    t_res = translate_and_solve(
        "A father is three times as old as his son, and the sum of their ages is 48. Find the age of the son.",
        store=store,
        run_lean4=False,
    )
    assert any(u == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions" for u, _, _ in seen_reqs)
    assert t_res.plan.equations == ("x + y = 12", "x - y = 4")
    proposer = OpenAICompatTacticProposer()
    assert proposer.is_configured is True
    props = list(proposer.propose_tactics("import Mathlib.Tactic\ntheorem t_demo (x : Real) : x = x := by"))
    assert props and any(url == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions" for url, _, _ in seen_reqs[1:])

    # 3. HTTP 429 activates bounded cooldown so subsequent calls don't hammer the API
    before_calls = len(seen_reqs)
    r1 = lc.post_chat_completions(
        base_url="https://api.groq.com/openai/v1",
        model="rate-limit-test",
        api_key="g_key",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert r1["ok"] is False and r1["error"] == "http_429"
    r2 = lc.post_chat_completions(
        base_url="https://api.groq.com/openai/v1",
        model="rate-limit-test",
        api_key="g_key",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert r2["ok"] is False and "rate_limit_cooldown" in r2["error"]
    assert len(seen_reqs) == before_calls + 1


def test_engine_dispatches_non_stage8_mode_when_internal_stage8_practice_queued(tmp_path: Path, monkeypatch) -> None:
    """Engine must NOT stall at 0 workers in frontier/theorems/hunt when stage8_queue holds only internal practice."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    from math_whiz.engine import EngineCoordinator

    db_path = tmp_path / "stall.db"
    store = ExperienceStore(db_path)
    store.enqueue_stage8_target(
        signature="PRACTICE_INTERNAL_ONLY",
        title="Internal Practice Item",
        track="putnam_algebra",
        domain="putnam_algebra",
        difficulty=2,
        statement="import Mathlib.Tactic\ntheorem p_demo (a : Real) : a = a := by sorry",
        lean_target="import Mathlib.Tactic\ntheorem p_demo (a : Real) : a = a := by sorry",
        is_external_open=False,
        source="generator:stage8_practice",
    )

    eng = EngineCoordinator(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", auto_pilot=True, parallel_workers=1)
    monkeypatch.setattr(
        eng,
        "_choose_curriculum_mode",
        lambda _store, _c: ("frontier", "Steered -> frontier", {"stage8_queue": {"queued": 1, "external_open_queued": 0}}),
    )
    dispatched: list[str] = []
    monkeypatch.setattr(eng, "_run_idle_discovery", lambda mode: dispatched.append(mode))
    eng._started_at = time.time() - 5.0
    eng._executor = ThreadPoolExecutor(max_workers=1)
    try:
        eng._run_loop_tick()
        for f in list(eng._active_futures):
            f.result(timeout=5.0)
        assert dispatched == ["frontier"]
    finally:
        eng._executor.shutdown(wait=True)


def test_status_progress_and_ui_reflect_harvest_velocity_and_pvp(tmp_path: Path) -> None:
    """Verify /api/status, /api/progress, and UI HTML expose live SFT/DPO velocity and PvP standings."""
    from math_whiz.evolution import compute_evolution_ladder

    db_path = tmp_path / "ui_telem.db"
    store = ExperienceStore(db_path)
    store.upsert_theorem_run(
        canonical_sig="THM_UI_1",
        title="Demo Lean Theorem",
        topic="Algebra",
        statement="a = a",
        domain_spec="Real",
        lhs_str="a",
        rhs_str="a",
        status="PROVED",
        proof_certificate="rfl",
        lemmas=[],
        counterexamples=[],
        barrier_tags=[],
        trace_steps=[],
        sft_messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "rfl"}],
        contrastive_pairs=[{"prompt": "x", "chosen": "rfl", "rejected": "sorry", "error_hint": "bad"}],
        source="test:ui",
        cycles_used=1,
        rung="stage4",
        lean4_verified=True,
        lean4_code="import Mathlib.Tactic\ntheorem thm_ui_1 (a : Real) : a = a := by rfl",
    )
    register_pvp_bot(store, bot_id="rookie-1c", display_name="Rookie 1-CPU")

    st = store.get_stats()
    assert st["theorems_last_1h"] >= 1
    assert st["lean4_last_1h"] >= 1
    assert st["theorem_sft_ready"] >= 1
    assert st["theorem_pref_pairs"] >= 1
    assert any(b["bot_id"] == "rookie-1c" for b in (st["pvp_overview"] or {}).get("bots", []))

    ev = compute_evolution_ladder(store)
    harvest = (ev.get("millennium_struggle") or {}).get("harvest") or {}
    assert harvest["lean4_last_24h"] >= 1
    assert harvest["theorem_sft_ready"] >= 1

    app = create_app(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", auth_token="", start_engine=False)
    with TestClient(app) as client:
        html = client.get("/").text
        assert 'id="msHarvestStrip"' in html
        assert 'id="rookieTelemetryStrip"' in html
        assert 'id="pvpTabBtn" onclick="switchTab(\'pvp\'' in html
        st_json = client.get("/api/status").json()
        assert st_json["lean4_last_1h"] >= 1
        assert "pvp_overview" in st_json
        pr_json = client.get("/api/progress").json()
        assert "harvest" in (pr_json["evolution"]["millennium_struggle"])


def test_pvp_style_scoring_dimensions_and_safety_gate(tmp_path: Path) -> None:
    """Verify Form, Creativity, Moves, Pace, and Boldness points & strict unverified gating."""
    from math_whiz.pvp_arena import run_ser5_pvp_round

    db_path = tmp_path / "style_pvp.db"
    store = ExperienceStore(db_path)
    app = create_app(db_path=db_path, checkpoints_dir=tmp_path / "ckpts", auth_token="tok", start_engine=False)

    with TestClient(app) as client:
        bold_key = client.post(
            "/api/pvp/register",
            json={"bot_id": "bold-stylist", "display_name": "Bold Stylist"},
        ).json()["api_key"]
        brute_key = client.post(
            "/api/pvp/register",
            json={"bot_id": "brute-slow", "display_name": "Brute Slow"},
        ).json()["api_key"]
        cheater_key = client.post(
            "/api/pvp/register",
            json={"bot_id": "fake-style-bot", "display_name": "Fake Stylist"},
        ).json()["api_key"]

        chs = client.get("/api/pvp/challenges").json()["challenges"]
        coupled = [c for c in chs if c["division"] == "algebra_answers" and len(c["payload"]["equations"]) == 2][0]
        raw_coupled = store.get_pvp_challenge(coupled["id"])
        assert raw_coupled is not None
        truth = translate_and_solve(" ; ".join(raw_coupled["payload"]["equations"]), store=store, run_lean4=False)
        roots = [dict(s) for s in truth.solutions]
        assert len(roots) >= 2

        # Bold Stylist: clean creative multi-move derivation in 3 cycles & fast 22 ms
        res_bold = client.post(
            "/api/pvp/submit",
            headers={"X-Bot-Key": bold_key},
            json={
                "challenge_id": coupled["id"],
                "verdict": "VERIFIED",
                "solutions": roots,
                "elapsed_ms": 22.0,
                "cycles_used": 3,
                "moves": ["substitute_subtree", "factor_split", "eliminate_variable"],
                "trace_steps": [
                    {"cycle": 1, "move": "substitute_subtree", "accepted": True, "experiment_ok": True, "complexity_before": 14, "complexity_after": 9},
                    {"cycle": 2, "move": "factor_split", "accepted": True, "experiment_ok": True, "complexity_before": 9, "complexity_after": 4},
                    {"cycle": 3, "move": "eliminate_variable", "accepted": True, "experiment_ok": True, "complexity_before": 4, "complexity_after": 2},
                ],
                "notes": "Clean Vieta elimination",
            },
        )
        assert res_bold.status_code == 200
        jb = res_bold.json()
        sb_bold = jb["style_breakdown"]
        assert sb_bold["gated"] is False
        for axis in ("form", "creativity", "moves", "pace", "boldness", "style_total"):
            assert sb_bold[axis] > 0.0

        # Brute Slow: same exact roots, but routine single fallback + wasted abstain loops + 9 cycles + slow
        res_brute = client.post(
            "/api/pvp/submit",
            headers={"X-Bot-Key": brute_key},
            json={
                "challenge_id": coupled["id"],
                "verdict": "VERIFIED",
                "solutions": roots,
                "elapsed_ms": 2800.0,
                "cycles_used": 9,
                "moves": ["sympy_solve_direct"],
                "trace_steps": [
                    {"cycle": 1, "move": "abstain", "accepted": False, "experiment_ok": False, "complexity_before": 14, "complexity_after": 14},
                    {"cycle": 2, "move": "sympy_solve_direct", "accepted": True, "experiment_ok": True, "complexity_before": 14, "complexity_after": 14},
                ],
            },
        )
        assert res_brute.status_code == 200
        jbr = res_brute.json()
        sb_brute = jbr["style_breakdown"]
        assert jb["score"] > jbr["score"]
        assert sb_bold["creativity"] > sb_brute["creativity"]
        assert sb_bold["moves"] > sb_brute["moves"]
        assert sb_bold["pace"] > sb_brute["pace"]
        assert sb_bold["boldness"] > sb_brute["boldness"]
        assert sb_bold["style_total"] > sb_brute["style_total"]
        assert jbr["match"]["winner_bot_id"] == "bold-stylist"

        # Safety Gate: bogus root + flashy fake trace MUST get 0 style points & negative score
        bogus_sub = client.post(
            "/api/pvp/submit",
            headers={"X-Bot-Key": cheater_key},
            json={
                "challenge_id": coupled["id"],
                "verdict": "VERIFIED",
                "solutions": [{"x": "9999", "y": "-9999"}],
                "elapsed_ms": 1.0,
                "cycles_used": 1,
                "moves": ["substitute_subtree", "isolate_and_square", "factor_split"],
            },
        )
        assert bogus_sub.status_code == 200
        jcheat = bogus_sub.json()
        assert jcheat["verified_ok"] is False
        assert jcheat["score"] < 0.0
        assert jcheat["style_breakdown"]["gated"] is True
        assert jcheat["style_breakdown"]["style_total"] == 0.0
        assert jcheat["match"]["winner_bot_id"] == "bold-stylist"

        # Word competition + Lean 4 offline rubric differentiation
        word_ch = [c for c in chs if c["division"] == "word_competition"][0]
        raw_word = store.get_pvp_challenge(word_ch["id"])
        assert raw_word is not None
        word_ok = submit_pvp_solution(
            store,
            challenge_id=int(word_ch["id"]),
            bot_id="bold-stylist",
            verdict="VERIFIED",
            final_answer=str(raw_word["payload"]["answer"]),
            elapsed_ms=35.0,
            moves=["autoformalize", "modular_reduction", "number_theory_eval"],
            cycles_used=3,
        )
        assert word_ok["verified_ok"] is True
        assert word_ok["style_breakdown"]["style_total"] > 25.0

        lean_ch = [c for c in chs if c["division"] == "lean4_proof"][0]
        lean_hdr = lean_ch["payload"]["lean_target"].split(":= by", 1)[0].rstrip() + " := by"
        structured_lean = submit_pvp_solution(
            store,
            challenge_id=int(lean_ch["id"]),
            bot_id="bold-stylist",
            lean4_code=f"{lean_hdr}\n  have hsq : True := trivial\n  nlinarith\n",
            elapsed_ms=900.0,
            run_lean4=False,
        )
        plain_lean = submit_pvp_solution(
            store,
            challenge_id=int(lean_ch["id"]),
            bot_id="brute-slow",
            lean4_code=f"{lean_hdr}\n  simp\n",
            elapsed_ms=900.0,
            run_lean4=False,
        )
        assert structured_lean["style_breakdown"]["creativity"] > plain_lean["style_breakdown"]["creativity"]
        assert structured_lean["style_breakdown"]["boldness"] > plain_lean["style_breakdown"]["boldness"]
        assert structured_lean["score"] > plain_lean["score"]

        # Host SER5 round persists trace_steps & style_breakdown, visible in challenges API & UI HTML
        run_ser5_pvp_round(store, checkpoints_dir=str(tmp_path / "ckpts"), run_lean4=False)
        ch_after = client.get("/api/pvp/challenges").json()["challenges"]
        coupled_after = [c for c in ch_after if c["id"] == coupled["id"]][0]
        bold_row = [s for s in coupled_after["submissions"] if s["bot_id"] == "bold-stylist"][0]
        assert bold_row["answer_payload"]["style_breakdown"]["boldness"] == sb_bold["boldness"]
        html = client.get("/").text
        assert "sp-bold" in html and "Style +" in html


def test_both_bots_learn_from_pvp_competitions_and_style_gaps(tmp_path: Path, monkeypatch) -> None:
    """Verify both Host SER5 and Gaming PC/Rookie learn moves, style upgrades, and DPO pairs."""
    from math_whiz.pvp_arena import SER5_PVP_BOT_ID, learn_from_pvp_competitions, set_pvp_stage_round

    host_db = tmp_path / "host_learn.db"
    rookie_db = tmp_path / "rookie_learn.db"
    host_store = ExperienceStore(host_db)
    rookie_store = ExperienceStore(rookie_db)
    host_ckpts = tmp_path / "h_ckpts"
    host_app = create_app(
        db_path=host_db,
        checkpoints_dir=host_ckpts,
        auth_token="host_tok",
        start_engine=False,
    )

    with TestClient(host_app) as client:
        # 1. Host SER5 sets Round 1 and defends first
        set_res = set_pvp_stage_round(host_store, checkpoints_dir=str(host_ckpts), run_lean4=False)
        assert set_res["ser5_entries_added"] == 6
        assert set_res["ser5_learned"]["newly_learned_matches"] == 6

        chs = client.get("/api/pvp/challenges").json()["challenges"]
        # Pre-compete guard: Gaming PC MUST NOT peek/learn from challenges before it submits
        no_peek = learn_from_pvp_competitions(rookie_store, my_bot_id="gaming-pc", challenges=chs)
        assert no_peek["newly_learned_matches"] == 0
        assert no_peek["traces_added"] == 0

        # 2. Register gaming-pc and battle SER5 across Algebra (fail vs win, plus style victory) & Lean 4
        gk = client.post(
            "/api/pvp/register",
            json={"bot_id": "gaming-pc", "display_name": "Gaming PC Bot"},
        ).json()["api_key"]

        coupled = [c for c in chs if c["division"] == "algebra_answers" and len(c["payload"]["equations"]) == 2][0]
        raw_coupled = host_store.get_pvp_challenge(coupled["id"])
        assert raw_coupled is not None
        truth = translate_and_solve(" ; ".join(raw_coupled["payload"]["equations"]), store=host_store, run_lean4=False)
        roots = [dict(s) for s in truth.solutions]

        # Gaming PC beats SER5 on coupled Algebra with superior bold creative moves & fast pace
        sub_g_win = client.post(
            "/api/pvp/submit",
            headers={"X-Bot-Key": gk},
            json={
                "challenge_id": coupled["id"],
                "verdict": "VERIFIED",
                "solutions": roots,
                "elapsed_ms": 12.0,
                "cycles_used": 2,
                "moves": ["substitute_subtree", "factor_split", "eliminate_variable"],
                "trace_steps": [
                    {"cycle": 1, "move": "substitute_subtree", "accepted": True, "experiment_ok": True, "complexity_before": 14, "complexity_after": 7},
                    {"cycle": 2, "move": "eliminate_variable", "accepted": True, "experiment_ok": True, "complexity_before": 7, "complexity_after": 2},
                ],
                "notes": "Gaming PC Vieta speedrun",
            },
        ).json()
        assert sub_g_win["verified_ok"] is True

        # Gaming PC FAILS radical challenge -> should learn from Host SER5's winning trace + queue stumper
        radical = [c for c in chs if c["division"] == "algebra_answers" and c["id"] != coupled["id"] and not c["payload"].get("is_impossible")][0]
        sub_g_fail = client.post(
            "/api/pvp/submit",
            headers={"X-Bot-Key": gk},
            json={
                "challenge_id": radical["id"],
                "verdict": "VERIFIED",
                "solutions": [{"x": "9999"}],
                "elapsed_ms": 400.0,
                "cycles_used": 5,
                "moves": ["numeric_root_refine"],
            },
        ).json()
        assert sub_g_fail["verified_ok"] is False

        # Gaming PC out-styles Host SER5 on Lean 4 (offline test) with structured calc + nlinarith
        lean_ch = [c for c in chs if c["division"] == "lean4_proof"][0]
        lean_hdr = lean_ch["payload"]["lean_target"].split(":= by", 1)[0].rstrip() + " := by"
        submit_pvp_solution(
            host_store,
            challenge_id=int(lean_ch["id"]),
            bot_id=SER5_PVP_BOT_ID,
            lean4_code=f"{lean_hdr}\n  simp\n",
            elapsed_ms=2500.0,
            run_lean4=False,
        )
        client.post(
            "/api/pvp/submit",
            headers={"X-Bot-Key": gk},
            json={
                "challenge_id": lean_ch["id"],
                "lean4_code": f"{lean_hdr}\n  have h_aux : True := trivial\n  calc\n    _ := by nlinarith\n",
                "elapsed_ms": 500.0,
            },
        )
        # Note: above offline submit runs through /api/pvp/submit (run_lean4=True if lean installed,
        # else let's also ensure deterministic offline test on lean_ch[1] via submit_pvp_solution)
        if len([c for c in chs if c["division"] == "lean4_proof"]) >= 2:
            lean_ch2 = [c for c in chs if c["division"] == "lean4_proof"][1]
            hdr2 = lean_ch2["payload"]["lean_target"].split(":= by", 1)[0].rstrip() + " := by"
            submit_pvp_solution(
                host_store,
                challenge_id=int(lean_ch2["id"]),
                bot_id=SER5_PVP_BOT_ID,
                lean4_code=f"{hdr2}\n  simp\n",
                elapsed_ms=2500.0,
                run_lean4=False,
            )
            submit_pvp_solution(
                host_store,
                challenge_id=int(lean_ch2["id"]),
                bot_id="gaming-pc",
                lean4_code=f"{hdr2}\n  have hsq : True := trivial\n  nlinarith\n",
                elapsed_ms=450.0,
                run_lean4=False,
            )

        # 3. Gaming PC syncs challenges over HTTP & learns from competitions
        refreshed = client.get("/api/pvp/challenges").json()["challenges"]
        g_learn = learn_from_pvp_competitions(rookie_store, my_bot_id="gaming-pc", challenges=refreshed)
        assert g_learn["newly_learned_matches"] >= 2
        assert g_learn["traces_added"] >= 2
        assert g_learn["opp_wins_studied"] >= 1
        assert g_learn["stumpers_queued"] >= 1
        assert g_learn["dpo_pairs_added"] >= 1

        # Gaming PC replay buffer actually contains valid PvP traces for FourMindBrain sleep cycle
        g_samples = rookie_store.load_training_samples(limit=100)
        assert any(s.label >= 0.5 for s in g_samples)
        assert any(s.label < 0.5 for s in g_samples)
        g_thms = rookie_store.list_theorem_runs(status="ALL", limit=50)
        assert any(bool(t.get("contrastive_pairs")) for t in g_thms)

        # 4. Host SER5 learns from Gaming PC's victory & superior Lean style via /api/pvp/learn
        unauth_l = client.post("/api/pvp/learn")
        assert unauth_l.status_code == 401
        h_learn = client.post("/api/pvp/learn", headers={"Authorization": "Bearer host_tok"}).json()
        assert h_learn["opp_wins_studied"] >= 1
        assert h_learn["style_upgrades_learned"] >= 1
        assert h_learn["traces_added"] >= 2
        assert h_learn["dpo_pairs_added"] >= 1

        # Idempotent re-run produces 0 redundant lessons
        h_repeat = client.post("/api/pvp/learn", headers={"Authorization": "Bearer host_tok"}).json()
        assert h_repeat["newly_learned_matches"] == 0
        assert h_repeat["traces_added"] == 0

        # Leaderboard API & UI include learning stats and trigger button
        lb_json = client.get("/api/pvp/leaderboard").json()
        assert SER5_PVP_BOT_ID in (lb_json.get("learning_stats") or {}).get("by_bot", {})
        assert "Learn From Competitions" in client.get("/").text
