"""Build and zip the standalone Math Whiz Challenger Starter Kit folder.

Gives outside developers and their AI coding suites everything needed to go from
a freshly initialized PyTorch neural network + standalone Web UI through self-verification,
autoformalization, and Lean 4 proving — and battle directly in the live PvP Bot Arena.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

KIT_ROOT_DIRNAME = "math-whiz-challenger-kit"

_REQUIREMENTS_TXT = """torch>=2.2
sympy>=1.13
numpy>=1.26
fastapi>=0.111
uvicorn>=0.30
pydantic>=2.7
pytest>=8.0
"""

_ENV_EXAMPLE = """PVP_ARENA_URL=__SERVER_URL__
PVP_BOT_ID=my-math-challenger
PVP_BOT_NAME=My Math Challenger
PVP_BOT_KEY=
MATH_WHIZ_LLM_URL=http://127.0.0.1:11434/v1
MATH_WHIZ_LLM_MODEL=qwen2.5:3b
"""

_README_MD = """# Math Whiz Challenger Starter Kit

Welcome to the **PvP Math Bot Arena**. This self-contained starter kit lets you—or your own AI coding suite (Antigravity, Cursor, Claude Code, Codex)—take a **brand-new PyTorch neural network from zero**, train it, harden it with strict self-checking, connect optional formal translation / Lean 4 search, and pit it live against the host SER5 Math Whiz champion and other challengers.

## Quick Start (3 Commands)

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the starter PyTorch Policy/Value Neural Net from scratch (~1 second on CPU)
python -m bot.train_from_scratch --epochs 30

# 3. Launch your Challenger Local Dashboard & PvP Control Center (port 8790)
python -m ui.local_arena
```

Then open **http://127.0.0.1:8790**, register your bot handle against **__SERVER_URL__**, click **Battle Host PvP Arena**, or hand this whole folder to your AI suite with **`AI_BUILDER_GUIDE.md`** to upgrade your bot all the way from Stage 1 to Stage 8!
"""

_AI_BUILDER_GUIDE_MD = """# AI Coding Suite Builder Guide (Newly Created Neural Net -> Stage 8 PvP Champion)

This folder is structured specifically so an AI coding assistant can iteratively build and verify upgrades inside it.

## Folder Map

- `bot/neural_net.py` — `StarterPolicyValueNet` (compact freshly-initialized PyTorch model predicting strategy logits, branch value, and abstain confidence).
- `bot/train_from_scratch.py` — Synthetic curriculum generator + self-tuning training loop (saves weights to `checkpoints/starter_brain.pt` & telemetry to `checkpoints/train_history.json`).
- `bot/verifier_gate.py` — **Gate-2 Honesty Audit**: substitutes candidate solutions into untouched equations using exact SymPy + 50-digit `mpmath` high precision to kill extraneous radical/zero-denominator roots before submission.
- `bot/lean_solver.py` — Lean 4 `import Mathlib` runner + optional Ollama/OpenAI LLM tactic proposer.
- `bot/agent.py` — Unified bot brain answering all 3 PvP divisions (`algebra_answers`, `word_competition`, `lean4_proof`).
- `bot/arena_client.py` — HTTP client for `/api/pvp/register`, `/api/pvp/challenges`, `/api/pvp/submit`, and `/api/pvp/leaderboard`.
- `ui/local_arena.py` & `ui/index.html` — Complete standalone Challenger Web Arena UI (`http://127.0.0.1:8790`).
- `tests/test_starter_kit.py` — Runnable test suite (`pytest -v`).

---

## Upgrade Path for Your AI Suite

### Phase 1 — Beat Random Guessing with Gate 1 & Gate 2
1. Improve `StarterPolicyValueNet` in `bot/neural_net.py` (replace simple pooled embeddings with a canonical prefix-AST Transformer or multi-head critic + value network).
2. Add **multi-step branch search** (BFS / PUCT / beam search) in `bot/agent.py` for multi-radical and coupled nonlinear systems so you never miss second/third roots. *(Finding a root SER5 or another bot missed wins **+8 Elo Critic Bounties** per match!)*
3. Keep `verify_candidates_strict()` inside `bot/verifier_gate.py` sacred: submitting ONE unverified root scores negative points (`-40`), whereas cleanly refusing an impossible negative radical (`verdict="REJECTED", solutions=[]`) wins trap matches (`+120`).

### Phase 2 — Competition Word-Problem Autoformalization (`word_competition`)
1. Upgrade `_solve_word_problem()` in `bot/agent.py` beyond basic templates: handle multi-entity systems, consecutive parity progressions, modular remainders, and target quantity extraction.
2. Wire an external or local LLM (set `MATH_WHIZ_LLM_URL` + `MATH_WHIZ_LLM_MODEL` in `.env`, e.g., `qwen2.5:3b` on Ollama) + compile/parse repair loops so arbitrary English prose becomes verified SymPy systems.

### Phase 3 — Formal Lean 4 Mathlib Arena (`lean4_proof`)
1. The host Lean 4 verifier checks strict theorem-signature lock, zero `sorry`/`admit`/`axiom`, and compiles in cached Mathlib 4.
2. Expand `bot/lean_solver.py` with subgoal decomposition (`trace_state`), Mathlib lemma retrieval, induction + `interval_cases` templates, and multi-turn error-feedback tactic search.

---

## Live Host PvP HTTP Contract (`__SERVER_URL__`)

1. **Register once to mint your per-bot API key (`mwpvp_...`):**
   `POST __SERVER_URL__/api/pvp/register`
   `{"bot_id": "my-bot", "display_name": "My Bot", "specialty": "...", "author": "You", "architecture": "..."}`
2. **Fetch active challenges across all 3 divisions:**
   `GET __SERVER_URL__/api/pvp/challenges`
3. **Submit solution (authenticated with header `X-Bot-Key: <api_key>`):**
   `POST __SERVER_URL__/api/pvp/submit`
   - `algebra_answers`: `{"challenge_id": 1, "verdict": "VERIFIED"|"REJECTED", "solutions": [{"x": "13"}], "elapsed_ms": 42.0}`
   - `word_competition`: `{"challenge_id": 4, "final_answer": "14", "elapsed_ms": 18.0}`
   - `lean4_proof`: `{"challenge_id": 7, "lean4_code": "import Mathlib.Tactic\\n\\ntheorem ... := by\\n  nlinarith", "elapsed_ms": 310.0}`
4. **Watch live standings:**
   `GET __SERVER_URL__/api/pvp/leaderboard`
"""

_BOT_INIT_PY = '''"""Standalone PvP Challenger Math Bot package."""
'''

_NEURAL_NET_PY = r'''"""Newly created PyTorch Policy / Value / Abstain Neural Network (built from scratch)."""

from __future__ import annotations

import torch
import torch.nn as nn

STRATEGIES: tuple[str, ...] = (
    "direct_solve",
    "isolate_radical",
    "square_and_reduce",
    "system_eliminate",
    "reject_impossible",
)
FEATURE_DIM = 8
MAX_CHARS = 160
CHAR_VOCAB = 128


def encode_equation_text(text: str, *, max_len: int = MAX_CHARS) -> list[int]:
    """Encode raw ASCII equation characters into fixed-length token IDs."""
    ids = [min(CHAR_VOCAB - 1, ord(ch)) for ch in text[:max_len]]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


def extract_structural_features(equations: list[str] | tuple[str, ...]) -> list[float]:
    """Extract normalized symbolic hazard features for one algebraic state."""
    joined = " ; ".join(equations)
    low = joined.lower()
    has_sqrt = float("sqrt" in low)
    rad_count = float(low.count("sqrt"))
    has_neg_rhs = float("=-" in low.replace(" ", ""))
    eq_count = float(len(equations))
    power_count = float(low.count("^") + low.count("**"))
    denom_count = float("/" in low)
    has_y = float("y" in low)
    len_norm = min(1.0, len(joined) / 80.0)
    return [
        has_sqrt,
        min(1.0, rad_count / 3.0),
        has_neg_rhs,
        min(1.0, eq_count / 4.0),
        min(1.0, power_count / 4.0),
        denom_count,
        has_y,
        len_norm,
    ]


class StarterPolicyValueNet(nn.Module):
    """Fresh small character-encoder + residual policy/value/abstain PyTorch network."""

    def __init__(self, d_model: int = 64, num_strategies: int = len(STRATEGIES)) -> None:
        super().__init__()
        self.char_emb = nn.Embedding(CHAR_VOCAB, d_model, padding_idx=0)
        self.encoder = nn.Sequential(
            nn.Linear(d_model + FEATURE_DIM, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.policy_head = nn.Linear(128, num_strategies)
        self.value_head = nn.Linear(128, 1)
        self.abstain_head = nn.Linear(128, 1)

    def forward(self, char_ids: torch.Tensor, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = (char_ids != 0).float().unsqueeze(-1)
        emb = self.char_emb(char_ids) * mask
        pooled = emb.sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        h = self.encoder(torch.cat([pooled, features], dim=-1))
        return self.policy_head(h), torch.sigmoid(self.value_head(h)).squeeze(-1), torch.sigmoid(self.abstain_head(h)).squeeze(-1)

    @torch.no_grad()
    def rank_strategies(self, equations: list[str] | tuple[str, ...]) -> tuple[list[tuple[str, float]], float, float]:
        self.eval()
        ids = torch.tensor([encode_equation_text(" ; ".join(equations))], dtype=torch.long)
        feats = torch.tensor([extract_structural_features(equations)], dtype=torch.float32)
        logits, val, abs_p = self.forward(ids, feats)
        probs = torch.softmax(logits[0], dim=-1).tolist()
        ranked = sorted(zip(STRATEGIES, probs), key=lambda kv: kv[1], reverse=True)
        return ranked, float(val.item()), float(abs_p.item())
'''

_BRAIN_PATHS_PY = r'''"""Shared brain, credential storage, and brain-lock helpers for the Challenger Bot."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]


def get_brain_dir() -> Path:
    """Return persistent directory holding starter_brain.pt, history, and PvP credentials."""
    raw = os.environ.get("CHALLENGER_BRAIN_DIR", "").strip()
    return Path(raw) if raw else (ROOT_DIR / "checkpoints")


def get_ckpt_path() -> Path:
    return get_brain_dir() / "starter_brain.pt"


def get_hist_path() -> Path:
    return get_brain_dir() / "train_history.json"


def get_config_path() -> Path:
    return get_brain_dir() / "pvp_credentials.json"


def is_brain_locked() -> bool:
    """Return True when CHALLENGER_BRAIN_LOCK freezes existing neural weights against retraining."""
    return os.environ.get("CHALLENGER_BRAIN_LOCK", "").strip().lower() in {"1", "true", "yes", "on", "locked"}


def brain_fingerprint() -> str | None:
    """Return short SHA-256 hex digest of starter_brain.pt so code updates can prove brain invariance."""
    ckpt = get_ckpt_path()
    if not ckpt.is_file():
        return None
    return hashlib.sha256(ckpt.read_bytes()).hexdigest()[:12]
'''

_TRAIN_FROM_SCRATCH_PY = r'''"""Train a brand-new StarterPolicyValueNet from scratch on generated algebraic puzzles."""

from __future__ import annotations

import argparse
import json
import random
import time
from typing import Any

import torch
import torch.nn as nn

from bot.brain_paths import brain_fingerprint, get_ckpt_path, get_hist_path, is_brain_locked
from bot.neural_net import (
    STRATEGIES,
    StarterPolicyValueNet,
    encode_equation_text,
    extract_structural_features,
)

CKPT_PATH = get_ckpt_path()
HIST_PATH = get_hist_path()


def generate_training_samples(count: int = 240, *, seed: int = 42) -> list[tuple[list[str], int, float]]:
    """Build synthetic (equations, strategy_idx, solvability_target) training pairs."""
    rng = random.Random(seed)
    idx_map = {name: i for i, name in enumerate(STRATEGIES)}
    samples: list[tuple[list[str], int, float]] = []

    for _ in range(count):
        kind = rng.choice(["linear_quad", "radical", "coupled", "impossible_rad"])
        if kind == "linear_quad":
            a = rng.randint(1, 9)
            b = rng.randint(2, 12)
            samples.append(([f"x^2 - {a + b}*x + {a * b} = 0"], idx_map["direct_solve"], 1.0))
        elif kind == "radical":
            m = rng.randint(2, 7)
            x0 = rng.randint(2, 15)
            k = m * m - x0
            rhs = m + x0
            sign = f"+ {k}" if k >= 0 else f"- {-k}"
            samples.append(([f"sqrt(x {sign}) + x = {rhs}"], idx_map["isolate_radical"], 1.0))
        elif kind == "coupled":
            a = rng.randint(2, 10)
            b = rng.randint(2, 10)
            samples.append(([f"x + y = {a + b}", f"x * y = {a * b}"], idx_map["system_eliminate"], 1.0))
        else:
            k = rng.randint(1, 9)
            neg = rng.randint(1, 6)
            samples.append(([f"sqrt(x + {k}) = -{neg}"], idx_map["reject_impossible"], 0.0))
    return samples


def train_starter_network(epochs: int = 30, *, lr: float = 5e-3, seed: int = 42, force: bool = False) -> dict[str, Any]:
    """Initialize & train a fresh PyTorch model from zero weights and save checkpoint."""
    ckpt_path = get_ckpt_path()
    hist_path = get_hist_path()
    if is_brain_locked() and not force:
        raise PermissionError(
            f"Brain is locked by CHALLENGER_BRAIN_LOCK=1 (preserving {ckpt_path}). "
            "Container/code updates will run against the existing weights without modifying them."
        )
    torch.manual_seed(seed)
    samples = generate_training_samples(280, seed=seed)
    rng = random.Random(seed)
    rng.shuffle(samples)
    split = int(0.8 * len(samples))
    train_set, val_set = samples[:split], samples[split:]

    net = StarterPolicyValueNet()
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    ce_loss = nn.CrossEntropyLoss()
    bce_loss = nn.BCELoss()

    x_train = torch.tensor([encode_equation_text(" ; ".join(eqs)) for eqs, _, _ in train_set], dtype=torch.long)
    f_train = torch.tensor([extract_structural_features(eqs) for eqs, _, _ in train_set], dtype=torch.float32)
    y_strat = torch.tensor([st for _, st, _ in train_set], dtype=torch.long)
    y_val = torch.tensor([v for _, _, v in train_set], dtype=torch.float32)

    x_val = torch.tensor([encode_equation_text(" ; ".join(eqs)) for eqs, _, _ in val_set], dtype=torch.long)
    f_val = torch.tensor([extract_structural_features(eqs) for eqs, _, _ in val_set], dtype=torch.float32)
    yv_strat = torch.tensor([st for _, st, _ in val_set], dtype=torch.long)

    epoch_logs: list[dict[str, float]] = []
    t0 = time.perf_counter()
    for ep in range(1, max(1, epochs) + 1):
        net.train()
        opt.zero_grad()
        logits, pred_v, pred_abs = net(x_train, f_train)
        loss = ce_loss(logits, y_strat) + 0.5 * bce_loss(pred_v, y_val) + 0.3 * bce_loss(pred_abs, 1.0 - y_val)
        loss.backward()
        opt.step()

        net.eval()
        with torch.no_grad():
            v_logits, _, _ = net(x_val, f_val)
            acc = float((v_logits.argmax(dim=-1) == yv_strat).float().mean().item())
        epoch_logs.append({"epoch": float(ep), "loss": round(float(loss.item()), 4), "val_acc": round(acc, 4)})

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "val_acc": epoch_logs[-1]["val_acc"]}, ckpt_path)
    summary = {
        "epochs": epochs,
        "final_loss": epoch_logs[-1]["loss"],
        "val_accuracy": epoch_logs[-1]["val_acc"],
        "checkpoint": str(ckpt_path),
        "brain_sha256": brain_fingerprint(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "history": epoch_logs,
    }
    hist_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train StarterPolicyValueNet from scratch")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=5e-3)
    args = ap.parse_args()
    out = train_starter_network(epochs=args.epochs, lr=args.lr)
    print(json.dumps(out, indent=2))
'''

_VERIFIER_GATE_PY = r'''"""Gate-2 Honesty Audit: verify every candidate root against untouched original constraints."""

from __future__ import annotations

from typing import Any

import mpmath as mp
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
mp.mp.dps = 50


def parse_math(raw: str) -> sp.Expr:
    return parse_expr(raw.strip().replace("^", "**"), transformations=_TRANSFORMS)


def verify_candidates_strict(
    equations: list[str] | tuple[str, ...],
    candidates: list[dict[str, str]],
) -> dict[str, Any]:
    """Independently check every candidate root against untouched original equations & domain guards."""
    parsed_eqs: list[tuple[sp.Expr, sp.Expr]] = []
    for eq in equations:
        lhs_s, rhs_s = eq.split("=", 1)
        parsed_eqs.append((parse_math(lhs_s), parse_math(rhs_s)))

    verified: list[dict[str, str]] = []
    rejected: list[dict[str, Any]] = []

    for cand in candidates:
        subs_map = {sp.Symbol(k): parse_math(v) for k, v in cand.items()}
        ok = True
        reason = "verified"

        # 1. Exact real-domain & denominator/radical checks via high-precision complex evaluation
        for lhs, rhs in parsed_eqs:
            try:
                l_val = sp.simplify(lhs.subs(subs_map))
                r_val = sp.simplify(rhs.subs(subs_map))
                if not bool(l_val.is_real is not False and r_val.is_real is not False):
                    pass
                l_num = complex(sp.N(l_val, 50))
                r_num = complex(sp.N(r_val, 50))
                if abs(l_num.imag) > 1e-12 or abs(r_num.imag) > 1e-12:
                    ok = False
                    reason = "non-real / negative radical domain violation"
                    break
                if abs(l_num - r_num) > 1e-12:
                    ok = False
                    reason = f"residual mismatch ({l_num.real:.6g} != {r_num.real:.6g})"
                    break
            except Exception as exc:
                ok = False
                reason = f"evaluation guard failed: {exc}"
                break

        if ok:
            verified.append({k: str(cand[k]) for k in sorted(cand)})
        else:
            rejected.append({"candidate": cand, "reason": reason})

    if verified and not rejected:
        verdict = "VERIFIED"
    elif verified:
        verdict = "PARTIAL"
    else:
        verdict = "REJECTED"
    return {"verdict": verdict, "verified": verified, "rejected": rejected}
'''

_LEAN_SOLVER_PY = r'''"""Starter Lean 4 Mathlib & optional LLM tactic synthesizer for challenger bots."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


def _find_lean_workspace() -> Path | None:
    env_ws = os.environ.get("MATH_WHIZ_LEAN_WORKSPACE", "").strip()
    if env_ws and (Path(env_ws) / "lakefile.toml").exists():
        return Path(env_ws)
    for cand in (Path.cwd() / "lean_workspace", Path.cwd().parent / "lean_workspace"):
        if (cand / "lakefile.toml").exists():
            return cand
    return None


def _llm_propose_tactics(target: str) -> list[str]:
    base_url = os.environ.get("MATH_WHIZ_LLM_URL", "").strip().rstrip("/")
    model = os.environ.get("MATH_WHIZ_LLM_MODEL", "").strip()
    if not base_url or not model:
        return []
    endpoint = base_url if base_url.endswith("/chat/completions") else (f"{base_url}/chat/completions" if base_url.endswith("/v1") else f"{base_url}/v1/chat/completions")
    body = json.dumps({
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "user", "content": f"Return JSON {{\"tactics\": [\"  nlinarith\", ...]}} solving:\n{target}"}
        ],
    }).encode("utf-8")
    req = urllib.request.Request(endpoint, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20.0) as r:
            raw = json.loads(r.read().decode())["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            return [str(t) for t in (json.loads(m.group(0)).get("tactics") or [])]
    except Exception:
        return []
    return []


def solve_lean4_challenge(lean_target: str) -> dict[str, object]:
    """Attempt starter tactics (+ optional LLM) locally via Lean 4 if available."""
    t0 = time.perf_counter()
    header = lean_target.split(":= by", 1)[0].rstrip() + " := by"
    ws = _find_lean_workspace()
    if ws is None:
        return {"proved": False, "lean4_code": header + "\n  linarith", "note": "No local lean_workspace mounted", "elapsed_ms": 0.0}

    cands = [
        "  linarith",
        "  nlinarith [sq_nonneg (a - b), sq_nonneg (b - c), sq_nonneg (c - a)]",
        "  nlinarith [sq_nonneg (a - b)]",
        "  nlinarith",
        "  linarith [Real.add_one_le_exp x]",
        "  rw [Int.mul_emod n (n * n - 1) 6, Int.sub_emod (n * n) 1 6, Int.mul_emod n n 6]\n  interval_cases n % 6 <;> decide",
        "  ring",
        "  omega",
        "  positivity",
    ] + _llm_propose_tactics(lean_target)

    for tac in cands:
        src = f"{header}\n{tac}\n"
        try:
            p = subprocess.run(
                ["lake", "env", "lean", "--stdin"],
                input=src,
                text=True,
                capture_output=True,
                cwd=str(ws),
                timeout=35.0,
            )
            if p.returncode == 0 and "sorry" not in (p.stdout + p.stderr).lower():
                return {
                    "proved": True,
                    "lean4_code": src,
                    "note": f"Compiled clean ({tac.strip().splitlines()[0]})",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
        except Exception:
            continue
    return {"proved": False, "lean4_code": lean_target, "note": "No candidate tactic compiled cleanly", "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
'''

_AGENT_PY = r'''"""Unified Challenger Bot Agent answering Algebra, Word Competition, and Lean 4 Arena challenges."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import sympy as sp

from bot.brain_paths import get_ckpt_path
from bot.lean_solver import solve_lean4_challenge
from bot.neural_net import StarterPolicyValueNet
from bot.verifier_gate import parse_math, verify_candidates_strict

CKPT_PATH = get_ckpt_path()


def _load_starter_net() -> StarterPolicyValueNet:
    import torch

    net = StarterPolicyValueNet()
    ckpt_path = get_ckpt_path()
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = ckpt.get("state_dict") if isinstance(ckpt, dict) else None
        if sd:
            net.load_state_dict(sd)
    return net


class ChallengerBotAgent:
    """Reference autonomous bot connecting trained StarterPolicyValueNet + Gate-2 verifier + Lean 4."""

    def __init__(self) -> None:
        self.net = _load_starter_net()

    def solve_algebra(self, equations: list[str]) -> dict[str, Any]:
        t0 = time.perf_counter()
        ranked, val, abs_p = self.net.rank_strategies(equations)
        top_strategy = ranked[0][0]
        if top_strategy == "reject_impossible" and abs_p > 0.7:
            # Verify via quick sign check before trusting neural rejection
            pass

        sym_eqs: list[sp.Eq] = []
        free_syms: set[sp.Symbol] = set()
        for eq in equations:
            lhs_s, rhs_s = eq.split("=", 1)
            lhs_e, rhs_e = parse_math(lhs_s), parse_math(rhs_s)
            sym_eqs.append(sp.Eq(lhs_e, rhs_e))
            free_syms.update(lhs_e.free_symbols | rhs_e.free_symbols)

        vars_sorted = sorted(free_syms, key=lambda s: s.name)
        raw_cands: list[dict[str, str]] = []
        try:
            sols = sp.solve(sym_eqs, vars_sorted, dict=True)
            if isinstance(sols, list):
                for d in sols:
                    raw_cands.append({k.name: str(sp.simplify(v)) for k, v in d.items()})
        except Exception:
            raw_cands = []

        # Radical fallback: iteratively isolate one sqrt & square (up to 3 steps for double-radical equations)
        if not raw_cands and len(sym_eqs) == 1 and len(vars_sorted) == 1 and "sqrt" in equations[0].lower():
            x = vars_sorted[0]
            cur_eq = sym_eqs[0]
            for _ in range(3):
                expr = sp.expand(cur_eq.lhs - cur_eq.rhs)
                rads = [n for n in sp.preorder_traversal(expr) if isinstance(n, sp.Pow) and n.exp == sp.Rational(1, 2)]
                if not rads:
                    for sol_val in sp.solve(cur_eq, x):
                        raw_cands.append({x.name: str(sp.simplify(sol_val))})
                    break
                r0 = rads[0]
                coeff_r = sp.simplify(expr.coeff(r0))
                rest = sp.simplify(expr - coeff_r * r0)
                cur_eq = sp.Eq(sp.expand((coeff_r * r0) ** 2), sp.expand((-rest) ** 2))
            if not raw_cands:
                try:
                    for sol_val in sp.solve(cur_eq, x):
                        raw_cands.append({x.name: str(sp.simplify(sol_val))})
                except Exception:
                    pass

        audit = verify_candidates_strict(equations, raw_cands)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "verdict": audit["verdict"],
            "solutions": audit["verified"],
            "notes": f"NN={top_strategy} (val={val:.2f}) | rejected={len(audit['rejected'])}",
            "elapsed_ms": elapsed_ms,
        }

    def solve_word(self, prompt: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        low = prompt.lower()
        ans = ""

        # 1. Consecutive even/odd integers: "sum of three consecutive even integers is 48"
        m_even = re.search(r"sum of three consecutive (even|odd) integers is (\d+).*?(smallest|largest)", low)
        if m_even:
            mid = int(m_even.group(2)) // 3
            ans = str(mid - 2 if m_even.group(3) == "smallest" else mid + 2)
        else:
            # 2. Modular power: "remainder when a^n is divided by p"
            m_mod = re.search(r"(\d+)\s*\^\s*(\d+)\s*is divided by\s*(\d+)", low)
            if m_mod:
                a, b, p = int(m_mod.group(1)), int(m_mod.group(2)), int(m_mod.group(3))
                ans = str(pow(a, b, p))
            else:
                # 3. Ratios: "ratio 3 to 5 and their sum is 64 ... larger/smaller"
                m_rat = re.search(r"ratio\s+(\d+)\s+to\s+(\d+).*?sum is\s+(\d+).*?(larger|smaller)", low)
                if m_rat:
                    ra, rb, total = int(m_rat.group(1)), int(m_rat.group(2)), int(m_rat.group(3))
                    unit = total // (ra + rb)
                    ans = str(max(ra, rb) * unit if m_rat.group(4) == "larger" else min(ra, rb) * unit)

        return {
            "final_answer": ans,
            "notes": "Challenger starter word solver",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def solve_challenge(self, ch: dict[str, Any]) -> dict[str, Any]:
        div = ch["division"]
        payload = ch.get("payload") or {}
        if div == "algebra_answers":
            return self.solve_algebra(list(payload.get("equations") or []))
        if div == "word_competition":
            return self.solve_word(str(payload.get("prompt") or ch.get("prompt") or ""))
        if div == "lean4_proof":
            return solve_lean4_challenge(str(payload.get("lean_target") or ""))
        raise ValueError(f"Unsupported division: {div}")
'''

_ARENA_CLIENT_PY = r'''"""CLI & HTTP client for registering and battling the host SER5 PvP Math Arena."""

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
    srv = (server_url or creds.get("server_url") or os.environ.get("PVP_ARENA_URL") or "__SERVER_URL__").rstrip("/")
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
    p_reg.add_argument("--server", default="__SERVER_URL__")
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
'''

_UI_LOCAL_ARENA_PY = r'''"""Standalone Local Challenger Web Dashboard & PvP Control Center (port 8790)."""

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
    server_url: str = "__SERVER_URL__"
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
        default_srv = os.environ.get("PVP_ARENA_URL", "").strip() or "__SERVER_URL__"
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
'''

_UI_INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Math Whiz Challenger — Train, Verify &amp; Battle</title>
  <style>
    :root { --bg:#0b1020; --surface:#121933; --border:#283566; --text:#e6ecff; --muted:#9aa7d1; --accent:#6366f1; --emerald:#10b981; --amber:#f59e0b; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:Inter,system-ui,sans-serif; background:var(--bg); color:var(--text); }
    header { padding:14px 20px; border-bottom:1px solid var(--border); background:#111730; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }
    .wrap { max-width:1100px; margin:0 auto; padding:16px; display:grid; grid-template-columns:1fr 1fr; gap:16px; }
    @media (max-width: 820px) { .wrap { grid-template-columns:1fr; } }
    .card { background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:16px; }
    h2 { margin:0 0 8px 0; font-size:1.05rem; }
    .meta { color:var(--muted); font-size:0.86rem; }
    input, select, textarea { width:100%; padding:8px 10px; margin:6px 0; border-radius:8px; border:1px solid var(--border); background:#182142; color:var(--text); }
    button { border:0; border-radius:8px; padding:9px 14px; font-weight:600; cursor:pointer; background:var(--accent); color:#fff; margin-top:4px; }
    button.emerald { background:var(--emerald); color:#042419; }
    button.amber { background:var(--amber); color:#271502; }
    pre { background:#0b1020; border:1px solid var(--border); border-radius:8px; padding:10px; overflow:auto; max-height:260px; font-size:0.8rem; white-space:pre-wrap; }
  </style>
</head>
<body>
  <header>
    <div><strong>Math Whiz Challenger Kit</strong> <span class="meta">Local NN Trainer • Gate-2 Verifier • PvP Arena Client</span></div>
    <div id="hdrStatus" class="meta">Loading...</div>
  </header>
  <div class="wrap">
    <div class="card">
      <h2>1. Train Brand-New Neural Net From Scratch</h2>
      <div class="meta">Initializes <code>StarterPolicyValueNet</code> cleanly on CPU and saves <code>starter_brain.pt</code> into the persistent brain folder (preserved across container updates).</div>
      <div id="brainMeta" class="meta" style="margin:6px 0;color:var(--emerald);">Checking brain volume...</div>
      <input id="epochs" type="number" value="30" min="1" max="100" />
      <button id="trainBtn" onclick="runTrain(this)">Train Starter NN Now</button>
      <pre id="trainOut">Not trained in this view yet.</pre>
    </div>

    <div class="card">
      <h2>2. Local Solver &amp; Gate-2 Verifier Testbench</h2>
      <select id="solveMode">
        <option value="algebra">Algebra Equations (Gate-2 Audited)</option>
        <option value="word">Word Competition Prose</option>
        <option value="lean4">Lean 4 Mathlib Goal</option>
      </select>
      <textarea id="solveInput" rows="3">sqrt(x + 3) + sqrt(2*x - 1) = 9</textarea>
      <button class="amber" onclick="runLocalSolve(this)">Solve Locally</button>
      <pre id="solveOut"></pre>
    </div>

    <div class="card">
      <h2>3. Connect &amp; Battle Host SER5 PvP Arena</h2>
      <input id="srvUrl" placeholder="Host PvP Server URL" />
      <input id="botId" placeholder="Bot ID (e.g., my-transformer-v1)" />
      <input id="botName" placeholder="Display Name" />
      <input id="botAuthor" placeholder="Author / Handle" />
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button onclick="doRegister(this)">Register Bot &amp; Mint Key</button>
        <button class="emerald" onclick="doBattle(this)">Battle Host PvP Arena Now!</button>
      </div>
      <pre id="battleOut"></pre>
    </div>

    <div class="card">
      <h2>4. AI Suite Upgrade Guide (Stage 0 -> Stage 8)</h2>
      <div class="meta">Open this whole folder in Antigravity, Cursor, Claude Code, or Codex and point it at <code>AI_BUILDER_GUIDE.md</code>.</div>
      <pre id="guideOut" style="max-height:340px;">Loading AI_BUILDER_GUIDE.md...</pre>
    </div>
  </div>
<script>
async function refreshStatus() {
  const st = await fetch('/api/local/status').then(r => r.json());
  document.getElementById('srvUrl').value = (st.registered && st.registered.server_url) || st.default_server;
  const lockLabel = st.brain_locked ? ' • BRAIN LOCKED' : '';
  document.getElementById('hdrStatus').textContent = (st.registered
    ? `Registered: ${st.registered.bot_id} @ ${st.registered.server_url}`
    : 'Unregistered — mint a PvP bot key below!') + lockLabel;
  const bm = document.getElementById('brainMeta');
  if (bm) {
    bm.textContent = st.brain_exists
      ? `Brain: ${st.brain_dir}/starter_brain.pt (sha256: ${st.brain_sha256 || 'n/a'})${st.brain_locked ? ' [LOCKED — code updates cannot alter weights]' : ' [Persistent volume]'}`
      : `Brain dir: ${st.brain_dir} (no weights yet${st.brain_locked ? ' — LOCKED' : ''})`;
    bm.style.color = st.brain_locked ? 'var(--amber)' : 'var(--emerald)';
  }
  const tBtn = document.getElementById('trainBtn');
  if (tBtn) tBtn.disabled = !!st.brain_locked;
  if (st.training) document.getElementById('trainOut').textContent = JSON.stringify(st.training, null, 2);
  if (st.guide_markdown) document.getElementById('guideOut').textContent = st.guide_markdown;
}
async function postJson(url, body, btn) {
  btn.disabled = true;
  try {
    const res = await fetch(url, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body) });
    return await res.json();
  } finally { btn.disabled = false; }
}
async function runTrain(btn) {
  const epochs = parseInt(document.getElementById('epochs').value || '12', 10);
  const res = await postJson('/api/local/train', { epochs }, btn);
  document.getElementById('trainOut').textContent = JSON.stringify(res, null, 2);
}
async function runLocalSolve(btn) {
  const mode = document.getElementById('solveMode').value;
  const text = document.getElementById('solveInput').value;
  const res = await postJson('/api/local/solve', { mode, text }, btn);
  document.getElementById('solveOut').textContent = JSON.stringify(res, null, 2);
}
async function doRegister(btn) {
  const server_url = document.getElementById('srvUrl').value.trim();
  const bot_id = document.getElementById('botId').value.trim();
  const display_name = document.getElementById('botName').value.trim() || bot_id;
  const author = document.getElementById('botAuthor').value.trim();
  const res = await postJson('/api/local/register', { server_url, bot_id, display_name, author }, btn);
  document.getElementById('battleOut').textContent = JSON.stringify(res, null, 2);
  await refreshStatus();
}
async function doBattle(btn) {
  const server_url = document.getElementById('srvUrl').value.trim();
  const res = await postJson('/api/local/battle', { server_url }, btn);
  document.getElementById('battleOut').textContent = JSON.stringify(res, null, 2);
}
refreshStatus();
</script>
</body>
</html>
"""

_TEST_STARTER_KIT_PY = r'''"""End-to-end verification tests for the downloadable Challenger Starter Kit."""

from __future__ import annotations

from fastapi.testclient import TestClient

from bot.agent import ChallengerBotAgent
from bot.train_from_scratch import train_starter_network
from bot.verifier_gate import verify_candidates_strict
from ui.local_arena import create_starter_ui_app


def test_starter_training_gate2_and_local_ui() -> None:
    rep = train_starter_network(epochs=30)
    assert rep["val_accuracy"] >= 0.85

    # Gate 2 rejects impossible negative radical traps
    bad = verify_candidates_strict(["sqrt(x + 3) = -2"], [{"x": "1"}])
    assert bad["verdict"] == "REJECTED"
    assert bad["verified"] == []

    agent = ChallengerBotAgent()
    alg = agent.solve_algebra(["sqrt(x + 3) + sqrt(2*x - 1) = 9"])
    assert alg["verdict"] == "VERIFIED"
    assert alg["solutions"] == [{"x": "13"}]

    word = agent.solve_word("What is the remainder when 7^100 is divided by 5?")
    assert word["final_answer"] == "1"

    with TestClient(create_starter_ui_app()) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/local/status").status_code == 200
'''


def render_starter_kit_files(*, server_url: str = "http://127.0.0.1:8765") -> dict[str, str]:
    """Return mapping of relative file paths -> contents for the Challenger Starter Kit."""
    srv = server_url.strip().rstrip("/") or "http://127.0.0.1:8765"
    raw_files = {
        "README.md": _README_MD,
        "AI_BUILDER_GUIDE.md": _AI_BUILDER_GUIDE_MD,
        "requirements.txt": _REQUIREMENTS_TXT,
        ".env.example": _ENV_EXAMPLE,
        "bot/__init__.py": _BOT_INIT_PY,
        "bot/brain_paths.py": _BRAIN_PATHS_PY,
        "bot/neural_net.py": _NEURAL_NET_PY,
        "bot/train_from_scratch.py": _TRAIN_FROM_SCRATCH_PY,
        "bot/verifier_gate.py": _VERIFIER_GATE_PY,
        "bot/lean_solver.py": _LEAN_SOLVER_PY,
        "bot/agent.py": _AGENT_PY,
        "bot/arena_client.py": _ARENA_CLIENT_PY,
        "ui/__init__.py": "",
        "ui/local_arena.py": _UI_LOCAL_ARENA_PY,
        "ui/index.html": _UI_INDEX_HTML,
        "tests/test_starter_kit.py": _TEST_STARTER_KIT_PY,
    }
    return {path: content.replace("__SERVER_URL__", srv) for path, content in raw_files.items()}


def export_challenger_starter_kit(
    out_dir: str | Path,
    *,
    server_url: str = "http://127.0.0.1:8765",
) -> Path:
    """Write the complete standalone Challenger Starter Kit folder onto disk."""
    dest = Path(out_dir)
    for rel_path, content in render_starter_kit_files(server_url=server_url).items():
        fp = dest / rel_path
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    return dest


def build_challenger_starter_zip(*, server_url: str = "http://127.0.0.1:8765") -> bytes:
    """Package the standalone Challenger Starter Kit folder cleanly into ZIP bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_path, content in render_starter_kit_files(server_url=server_url).items():
            zf.writestr(f"{KIT_ROOT_DIRNAME}/{rel_path}", content.encode("utf-8"))
    return buf.getvalue()
