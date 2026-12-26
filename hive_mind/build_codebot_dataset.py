"""Dataset & Execution-Verified RLVR Builder for dedicated `codebot-8b` fine-tuning.

Harvests:
1. Verified self-repair trajectories from `memory/training/self_repair_sft.jsonl`.
2. CodeBot Gate A/B broken->passing contrast pairs from `memory/training/codebot_dpo_pairs.jsonl`.
3. Deterministic parametric numerical/scientific coding RLVR tasks compatible with
   `train_mk4_grpo_rlvr.py`.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR / "memory" / "training"
REPAIR_SFT = TRAIN_DIR / "self_repair_sft.jsonl"
CODEBOT_DPO = TRAIN_DIR / "codebot_dpo_pairs.jsonl"

OUT_SFT = TRAIN_DIR / "codebot_sft.jsonl"
OUT_DPO = TRAIN_DIR / "codebot_dpo.jsonl"
OUT_RLVR = TRAIN_DIR / "codebot_rlvr_prompts.jsonl"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                rows.append(obj)
        except Exception:
            pass
    return rows


def build_codebot_rlvr_prompts(rng: random.Random, per_family: int = 20) -> List[Dict[str, Any]]:
    """Generate deterministic numerical coding & verification tasks scored via stdout PASS."""
    rows: List[Dict[str, Any]] = []
    for idx in range(per_family):
        # 1. RK4 / symplectic harmonic oscillator energy conservation error
        k = round(rng.uniform(0.5, 4.0), 3)
        m = round(rng.uniform(0.5, 3.0), 3)
        x0 = round(rng.uniform(0.5, 2.5), 3)
        omega = math.sqrt(k / m)
        period = (2.0 * math.pi) / omega
        prompt = (
            f"Write Python code modeling a harmonic oscillator with m={m} kg, k={k} N/m, "
            f"initial state x(0)={x0} m, v(0)=0 m/s. Compute the natural period T_sec = 2*pi*sqrt(m/k), "
            "integrate 1 full period using `scipy.integrate.solve_ivp` (method='RK45', rtol=1e-9, atol=1e-11), "
            "assert energy conservation |E(T)-E(0)|/E(0) < 1e-6, print `ANSWER=<T_sec:.6f>` and `PASS`."
        )
        rows.append({"id": f"cb_osc_{idx}", "domain": "codebot_scipy_ode", "prompt": prompt, "answer": period, "rel_tol": 0.005})

        # 2. Safe numerical trapezoidal integral under boundary edge test
        a = round(rng.uniform(0.2, 1.5), 3)
        b = round(a + rng.uniform(1.0, 3.0), 3)
        c_coef = round(rng.uniform(0.5, 2.5), 3)
        exact = c_coef * (b**3 - a**3) / 3.0
        prompt_int = (
            f"Write pure-NumPy/Python code using trapezoidal quadrature (N=2000 grid points) to integrate "
            f"f(x) = {c_coef}*x^2 from a={a} to b={b}. Assert convergence against coarse N=200 step, "
            "print `ANSWER=<val:.6f>` and `PASS`."
        )
        rows.append({"id": f"cb_quad_{idx}", "domain": "codebot_numerical_quadrature", "prompt": prompt_int, "answer": exact, "rel_tol": 0.005})

        # 3. Statistical log-likelihood / AIC comparison trap check
        n_pts = rng.randint(40, 120)
        slope = round(rng.uniform(1.2, 3.0), 3)
        # Expected analytical AIC difference scale marker
        ratio = round(rng.uniform(0.15, 0.85), 3)
        prompt_stat = (
            f"Write deterministic Python code (using `rng = np.random.default_rng({idx + 10})`) generating N={n_pts} "
            f"points y = {slope}*x + eps with noise sigma={ratio}, computing exact analytic R^2 of zero-intercept vs true intercept fit, "
            f"printing exact analytical expected sigma={ratio}, `ANSWER={ratio:.6f}` and `PASS`."
        )
        rows.append({"id": f"cb_stat_{idx}", "domain": "codebot_statistics_harness", "prompt": prompt_stat, "answer": ratio, "rel_tol": 0.005})
    return rows


def build_codebot_repair_rlvr_prompts(rng: random.Random, per_family: int = 20) -> List[Dict[str, Any]]:
    """Generate deterministic script-repair RLVR tasks mirroring real ScienceBot failures."""
    rows: List[Dict[str, Any]] = []
    for idx in range(per_family):
        # 1. Unfiltered None values in catalog dicts
        rows_n = rng.randint(15, 30)
        val_a = round(rng.uniform(1.2, 4.5), 2)
        broken_none = (
            f"rows = [{{'val': {val_a}}} for _ in range({rows_n})] + [{{'val': None}}]\n"
            "mean_v = sum(r['val'] for r in rows) / len(rows)\n"
            "print(mean_v)\n"
        )
        rows.append({
            "id": f"cb_rep_none_{idx}",
            "domain": "codebot_repair_none_filter",
            "prompt": (
                f"Repair this broken Python script that crashes with TypeError on None catalog entries:\n```python\n{broken_none}```\n"
                "Filter `r['val'] is not None`, assert finite positive mean, compute the exact mean of valid entries, "
                f"print `ANSWER={val_a:.6f} | N_VALID={rows_n}` and `PASS`."
            ),
            "answer": val_a,
            "rel_tol": 0.005,
        })

        # 2. Gate-2 stdout too short / missing metric & rng.random_sample fix
        n_samp = rng.randint(80, 160)
        target_scale = round(rng.uniform(2.0, 5.0), 3)
        broken_rng = (
            f"rng = np.random.default_rng({idx + 5})\n"
            f"x = rng.random_sample({n_samp}) * {target_scale}\n"
            "print('PASS')\n"
        )
        rows.append({
            "id": f"cb_rep_gate2_{idx}",
            "domain": "codebot_repair_gate2_stdout",
            "prompt": (
                f"Repair this broken Python script that fails with `AttributeError: random_sample` and `AUTO-REJECT: Output too short`:\n```python\n{broken_rng}```\n"
                f"Import `numpy as np`, replace `rng.random_sample` with `rng.random`, compute sample mean, assert finiteness, "
                f"print a >=25-char line `ANSWER={target_scale * 0.5:.6f} | N={n_samp} | MEAN=<val>` (wait: use actual measured mean and target midpoint `{target_scale * 0.5:.6f}`), and end with `PASS`."
            ),
            "answer": target_scale * 0.5,
            "rel_tol": 0.25,
        })

        # 3. Missing math/scipy import + deprecated kstwosamp repair
        alpha = round(rng.uniform(0.3, 1.5), 3)
        broken_imp = (
            f"val = math.sqrt({alpha} * 4.0)\n"
            "res = stats.kstwosamp([1.0, 2.0, 3.0], [1.1, 2.2, 3.3])\n"
            "print('PASS')\n"
        )
        exact_root = math.sqrt(alpha * 4.0)
        rows.append({
            "id": f"cb_rep_imp_{idx}",
            "domain": "codebot_repair_imports_scipy",
            "prompt": (
                f"Repair this broken Python script (`NameError: math/stats` + `AttributeError: kstwosamp` + short stdout):\n```python\n{broken_imp}```\n"
                "Add `import math` and `from scipy import stats`, replace `kstwosamp` with `ks_2samp`, "
                "assert finite results, print `ANSWER=<val:.6f> | KS_P=<p:.6f>` (>=25 chars) and `PASS`."
            ),
            "answer": exact_root,
            "rel_tol": 0.005,
        })
    return rows


def _dpo_pair_key(chosen: str, rejected: str) -> Tuple[str, str]:
    """Return compact hash pair identifying identical DPO contrast examples."""
    h_c = hashlib.sha1(chosen.strip().encode("utf-8", errors="ignore")).hexdigest()[:16]
    h_r = hashlib.sha1(rejected.strip().encode("utf-8", errors="ignore")).hexdigest()[:16]
    return (h_c, h_r)


def _extract_self_repair_dpo_pairs(
    repairs: List[Dict[str, Any]],
    existing_dpos: List[Dict[str, Any]],
    *,
    max_extra: int = 350,
) -> List[Dict[str, Any]]:
    """Mine AST-valid (broken script -> fixed code) DPO pairs from verified self-repair SFT logs."""
    seen: Set[Tuple[str, str]] = {
        _dpo_pair_key(str(d.get("chosen") or ""), str(d.get("rejected") or ""))
        for d in existing_dpos
        if isinstance(d, dict)
    }
    mined: List[Dict[str, Any]] = []
    # Prioritize newest repairs from recent ScienceBot/CodeBot sessions
    for row in reversed(repairs):
        if len(mined) >= max(0, int(max_extra)):
            break
        msgs = row.get("messages") or []
        if not isinstance(msgs, list) or len(msgs) < 3:
            continue
        user_txt = str(msgs[1].get("content") or "")
        asst_txt = str(msgs[2].get("content") or "")
        m_rej = re.search(r"```(?:python)?\s*(.*?)```", user_txt, re.DOTALL | re.IGNORECASE)
        if not m_rej:
            continue
        rej_code = m_rej.group(1).strip()
        chs_code = ""
        try:
            obj = json.loads(asst_txt)
            if isinstance(obj, dict):
                chs_code = str(obj.get("experiment_code") or obj.get("code") or "").strip()
        except Exception:
            m_chs = re.search(r"```(?:python)?\s*(.*?)```", asst_txt, re.DOTALL | re.IGNORECASE)
            if m_chs:
                chs_code = m_chs.group(1).strip()
        if len(rej_code) < 30 or len(chs_code) < 30 or chs_code == rej_code:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                ast.parse(chs_code)
        except SyntaxError:
            continue
        chosen_fmt = f"```python\n{chs_code[:4000]}\n```"
        rejected_fmt = f"```python\n{rej_code[:4000]}\n```"
        key = _dpo_pair_key(chosen_fmt, rejected_fmt)
        if key in seen:
            continue
        seen.add(key)
        mined.append({
            "prompt": f"Fix script error cleanly preserving numerical verification:\n{user_txt[:2400]}",
            "chosen": chosen_fmt,
            "rejected": rejected_fmt,
            "source": "self_repair_sft",
            "failure_mode": "codebot_self_repair_contrast",
        })
    return mined


def build_codebot_datasets(
    *,
    train_dir: Path = TRAIN_DIR,
    seed: int = 42,
    per_rlvr_family: int = 20,
    include_repairs: bool = False,
    max_repair_dpo: int = 350,
    lawrence_db: Path | None = None,
    codebot_db: Path | None = None,
) -> Dict[str, Any]:
    """Assemble SFT, DPO, and RLVR files for future `codebot-8b` Pod training."""
    rng = random.Random(seed)
    train_dir.mkdir(parents=True, exist_ok=True)
    repair_src = train_dir / REPAIR_SFT.name
    dpo_src = train_dir / CODEBOT_DPO.name
    repairs = _load_jsonl(repair_src if repair_src.is_file() else (REPAIR_SFT if train_dir.resolve() == TRAIN_DIR.resolve() else repair_src))
    dpos = _load_jsonl(dpo_src if dpo_src.is_file() else (CODEBOT_DPO if train_dir.resolve() == TRAIN_DIR.resolve() else dpo_src))
    mined_dpos = _extract_self_repair_dpo_pairs(repairs, dpos, max_extra=max_repair_dpo)
    dpos = list(dpos) + mined_dpos

    lawrence_tools_sft = 0
    eff_law_db = lawrence_db if lawrence_db is not None else ((BASE_DIR / "memory" / "lawrence.db") if train_dir.resolve() == TRAIN_DIR.resolve() else None)
    eff_cb_db = codebot_db if codebot_db is not None else ((BASE_DIR / "memory" / "codebot.db") if train_dir.resolve() == TRAIN_DIR.resolve() else None)
    if eff_law_db is not None or eff_cb_db is not None:
        try:
            from lawrence_training_onramp import export_lawrence_codebot_corpora

            onramp = export_lawrence_codebot_corpora(
                lawrence_db=eff_law_db or (BASE_DIR / "memory" / "missing_lawrence.db"),
                codebot_db=eff_cb_db or (BASE_DIR / "memory" / "missing_codebot.db"),
                train_dir=train_dir,
            )
            extra_rows = _load_jsonl(Path(onramp["sft_file"]))
            lawrence_tools_sft = len(extra_rows)
            repairs.extend(extra_rows)
        except Exception:
            pass

    rlvr = build_codebot_rlvr_prompts(rng, per_family=per_rlvr_family)
    if include_repairs:
        rlvr.extend(build_codebot_repair_rlvr_prompts(rng, per_family=per_rlvr_family))
    rng.shuffle(rlvr)

    out_sft = train_dir / OUT_SFT.name
    out_dpo = train_dir / OUT_DPO.name
    out_rlvr = train_dir / OUT_RLVR.name

    with out_sft.open("w", encoding="utf-8") as f:
        for r in repairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with out_dpo.open("w", encoding="utf-8") as f:
        for r in dpos:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with out_rlvr.open("w", encoding="utf-8") as f:
        for r in rlvr:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "sft_file": str(out_sft),
        "sft_count": len(repairs),
        "lawrence_tools_sft_count": lawrence_tools_sft,
        "dpo_file": str(out_dpo),
        "dpo_count": len(dpos),
        "dpo_repair_mined_count": len(mined_dpos),
        "rlvr_file": str(out_rlvr),
        "rlvr_count": len(rlvr),
    }


if __name__ == "__main__":
    print(json.dumps(build_codebot_datasets(include_repairs=True), indent=2))
