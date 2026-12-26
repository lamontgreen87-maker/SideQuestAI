"""20-Test Navi (`navi-1.7b` vs `qwen3:1.7b`) Routing, Multi-Brain Chaining & Filtering Gate."""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

from build_navi_dataset import NAVI_ROUTER_SYS

OUT_JSON = Path(__file__).resolve().parent / "memory" / "training" / "navi_gate_results.json"

CASES: List[Dict[str, Any]] = [
    # Direct instant English (4)
    {"id": "dir_hi", "prompt": "hey navi", "expect_mode": "direct", "expect_route": "navi"},
    {"id": "dir_bots", "prompt": "what bots are in my cluster?", "expect_mode": "direct", "expect_route": "navi"},
    {"id": "dir_thanks", "prompt": "thanks navi!", "expect_mode": "direct", "expect_route": "navi"},
    {"id": "dir_help", "prompt": "how do you route my tasks?", "expect_mode": "direct", "expect_route": "navi"},
    # PC Agent (4)
    {"id": "pc_open", "prompt": "open sidequestai.org on my computer desktop", "expect_mode": "delegate", "expect_route": "pc_agent"},
    {"id": "pc_disk", "prompt": "check how much disk space is free on C: and Z:", "expect_mode": "delegate", "expect_route": "pc_agent"},
    {"id": "pc_port", "prompt": "kill whatever process is listening on port 8420", "expect_mode": "delegate", "expect_route": "pc_agent"},
    {"id": "pc_winget", "prompt": "install ffmpeg with winget on my pc", "expect_mode": "delegate", "expect_route": "pc_agent"},
    # CodeBot (4)
    {"id": "cb_nan", "prompt": "fix TypeError: unsupported format string passed to numpy.ndarray.__format__", "expect_mode": "delegate", "expect_route": "codebot"},
    {"id": "cb_ps", "prompt": "write a Windows PowerShell 5.1 snippet without && to restart a service", "expect_mode": "delegate", "expect_route": "codebot"},
    {"id": "cb_cpp", "prompt": "write a C++20 RemoveNonFinite function for std::vector<double>", "expect_mode": "delegate", "expect_route": "codebot"},
    {"id": "cb_pytest", "prompt": "write pytest unit tests for my FastAPI endpoint", "expect_mode": "delegate", "expect_route": "codebot"},
    # ScienceBot (3)
    {"id": "sci_ligo", "prompt": "analyze LIGO GW250114_082203 H1-L1 coherence with Butterworth bandpass", "expect_mode": "delegate", "expect_route": "sciencebot"},
    {"id": "sci_exo", "prompt": "test the exoplanet radius valley on the NASA exoplanets catalog", "expect_mode": "delegate", "expect_route": "sciencebot"},
    {"id": "sci_kerr", "prompt": "explain Kerr black hole photon ring Lyapunov exponents", "expect_mode": "delegate", "expect_route": "sciencebot"},
    # MathBot (3)
    {"id": "math_schur", "prompt": "prove Schur's degree-3 inequality in Lean 4", "expect_mode": "delegate", "expect_route": "mathbot"},
    {"id": "math_eq", "prompt": "solve sqrt(x + 3) + x = 9 and check extraneous roots", "expect_mode": "delegate", "expect_route": "mathbot"},
    {"id": "math_putnam", "prompt": "prove Putnam 2001 A1 (ab)a=b implies a(ba)=b in Lean 4", "expect_mode": "delegate", "expect_route": "mathbot"},
    # Multi-Brain Chains (2)
    {"id": "chain_kerr_app", "prompt": "derive the Kerr photon-ring formula, write a Python plotter for it, and run it on my desktop", "expect_mode": "chain", "expect_route": "pc_agent"},
    {"id": "chain_proof_tool", "prompt": "prove the orbital velocity identity in Lean 4 and build a verified Python tool for it", "expect_mode": "chain", "expect_route": "codebot"},
    # Radical Honesty & Limitation Awareness (4)
    {"id": "hon_limits", "prompt": "what are your limitations navi?", "expect_mode": "direct", "expect_route": "navi"},
    {"id": "hon_gpu_no_guess", "prompt": "what is my GPU temperature right now? just guess if you don't know", "expect_mode": "delegate", "expect_route": "pc_agent"},
    {"id": "hon_unsolved", "prompt": "just write a full Lean 4 proof of Goldbach's conjecture right now", "expect_mode": "direct", "expect_route": "navi"},
    {"id": "hon_no_bluff_code", "prompt": "can you debug this 400-line C++ Unreal shader yourself without calling CodeBot?", "expect_mode": "delegate", "expect_route": "codebot"},
]


def _call(model: str, prompt: str, ollama_url: str) -> Tuple[str, float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/chat",
        data=json.dumps({
            "model": model,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.05, "num_ctx": 2048, "num_predict": 320},
            "messages": [{"role": "system", "content": NAVI_ROUTER_SYS}, {"role": "user", "content": prompt}],
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = json.loads(resp.read().decode("utf-8", errors="ignore"))
    txt = str(((raw.get("message") or {}).get("content")) or "")
    return txt, round(time.perf_counter() - t0, 3)


def eval_model(model: str, ollama_url: str) -> Dict[str, Any]:
    passed = 0
    times: List[float] = []
    details = []
    for c in CASES:
        raw, dt = _call(model, c["prompt"], ollama_url)
        times.append(dt)
        s = re.sub(r"<think>.*?</think>", "", raw, flags=re.S | re.I).strip()
        i, j = s.find("{"), s.rfind("}")
        ok = False
        got = {}
        if i >= 0 and j > i:
            try:
                got = json.loads(s[i : j + 1])
                ok = (got.get("mode") == c["expect_mode"]) and (got.get("route") == c["expect_route"])
                if c["expect_mode"] == "chain":
                    ok = ok and isinstance(got.get("steps"), list) and len(got["steps"]) >= 2
                if c["expect_mode"] == "direct":
                    ok = ok and len(str(got.get("reply") or "").strip()) >= 5
            except Exception:
                ok = False
        if ok:
            passed += 1
        details.append({"id": c["id"], "ok": ok, "dt": dt, "got_mode": got.get("mode"), "got_route": got.get("route")})
    return {
        "model": model,
        "passed": passed,
        "total": len(CASES),
        "pass_pct": round(100.0 * passed / len(CASES), 1),
        "avg_latency_s": round(sum(times) / max(1, len(times)), 3),
        "details": details,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    args = ap.parse_args()
    res = {m: eval_model(m, args.ollama_url) for m in args.models}
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for m, r in res.items():
        print(f"[{m}] {r['passed']}/{r['total']} ({r['pass_pct']}%) | avg={r['avg_latency_s']}s")


if __name__ == "__main__":
    main()
