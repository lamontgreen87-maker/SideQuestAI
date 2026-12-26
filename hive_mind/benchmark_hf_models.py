"""Reproducible Head-to-Head Benchmark Suite for SideQuestAI Hugging Face Models.

Evaluates models via local Ollama GPU (RX 9060 XT ROCm) across:
  1. Standard HF Benchmarks (210 official test items):
     - GSM8K (50 test items, exact numeric equivalence)
     - MATH-500 (50 test items, SymPy + LaTeX boxed equivalence)
     - MMLU-STEM (60 test items: College Physics, Chemistry, Math, Astronomy)
     - ARC-Challenge (50 test items: hard science multiple choice)
  2. SideQuestAI Executable Scientific Suites (21 Python-verified tests):
     - Equation Maze (5)
     - 5-Step Physics & Engineering Workups (8)
     - Double-Blind Physics Discovery vs Null (2)
     - PhD Multi-Catalog Exam (6)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import shutil
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import sympy as sp

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

CACHE_DIR = BASE_DIR / "memory" / "training" / "hf_bench_cache"
OUT_JSON = BASE_DIR / "memory" / "training" / "hf_benchmark_results.json"


def _ollama_chat(
    ollama_base: str,
    model: str,
    system: str,
    user: str,
    *,
    num_predict: int = 1600,
    temperature: float = 0.1,
    think: bool = True,
    timeout_s: int = 180,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "think": think,
        "options": {
            "temperature": temperature,
            "num_ctx": 8192,
            "num_predict": num_predict,
        },
    }
    r = requests.post(f"{ollama_base.rstrip('/')}/api/chat", json=payload, timeout=(15, timeout_s))
    r.raise_for_status()
    data = r.json()
    dt = time.perf_counter() - t0
    msg = data.get("message") or {}
    content = str(msg.get("content") or "")
    thinking = str(msg.get("thinking") or "")
    eval_count = int(data.get("eval_count") or 0)
    eval_ns = int(data.get("eval_duration") or 0)
    tps = (eval_count / (eval_ns / 1e9)) if eval_ns > 0 and eval_count > 0 else 0.0
    return {
        "content": content,
        "thinking": thinking,
        "eval_count": eval_count,
        "tps": tps,
        "latency_s": dt,
    }


def _extract_last_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def _clean_latex_expr(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("$", "").replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("\\left", "").replace("\\right", "").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace("\\%", "").replace("%", "").replace(",", "").strip()
    # Convert \frac{a}{b} -> ((a)/(b)) iteratively
    for _ in range(4):
        s_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        if s_new == s:
            break
        s = s_new
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("\\pi", "pi").replace("^", "**")
    s = re.sub(r"(\d)(pi|sqrt\()", r"\1*\2", s)
    return s.strip().rstrip(".")


def _math_equiv(pred: Optional[str], gold: str) -> bool:
    if not pred:
        return False
    p_clean = _clean_latex_expr(pred)
    g_clean = _clean_latex_expr(gold)
    if p_clean.lower() == g_clean.lower():
        return True
    try:
        pf = float(p_clean)
        gf = float(g_clean)
        if math.isfinite(pf) and math.isfinite(gf):
            return abs(pf - gf) <= max(1e-4, 1e-4 * abs(gf))
    except Exception:
        pass
    try:
        pe = sp.sympify(p_clean, locals={"pi": sp.pi, "sqrt": sp.sqrt, "e": sp.E})
        ge = sp.sympify(g_clean, locals={"pi": sp.pi, "sqrt": sp.sqrt, "e": sp.E})
        if sp.simplify(pe - ge) == 0:
            return True
        pf = complex(pe.evalf())
        gf = complex(ge.evalf())
        if abs(pf - gf) <= max(1e-4, 1e-4 * abs(gf)):
            return True
    except Exception:
        pass
    return False


def _extract_numeric_answer(text: str) -> Optional[str]:
    boxed = _extract_last_boxed(text)
    if boxed:
        m = re.search(r"[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?", boxed)
        if m:
            return m.group(0).replace(",", "")
    for pat in (
        r"FINAL\s*ANSWER\s*[:=]\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)",
        r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)",
        r"ANSWER\s*[:=]\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)",
    ):
        matches = list(re.finditer(pat, text, re.I))
        if matches:
            return matches[-1].group(1).replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def _extract_math_answer(text: str) -> Optional[str]:
    boxed = _extract_last_boxed(text)
    if boxed:
        return boxed
    m = list(re.finditer(r"FINAL\s*ANSWER\s*[:=]\s*([^\n]+)", text, re.I))
    if m:
        return m[-1].group(1).strip().strip("$").rstrip(".")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1][:120] if lines else None


def _extract_mc_letter(text: str, valid_letters: str = "ABCD") -> Optional[str]:
    boxed = _extract_last_boxed(text)
    if boxed:
        m = re.search(rf"\b([{valid_letters}])\b", boxed.upper())
        if m:
            return m.group(1)
    for pat in (
        rf"FINAL\s*ANSWER\s*[:=]\s*\(?([{valid_letters}])\)?",
        rf"(?:answer|choice|option)\s*(?:is|:)\s*\**\(?([{valid_letters}])\)?\**",
        rf"^\s*\(?([{valid_letters}])\)?[\.\s]*$",
    ):
        matches = list(re.finditer(pat, text, re.I | re.M))
        if matches:
            return matches[-1].group(1).upper()
    matches = list(re.finditer(rf"\b([{valid_letters}])\b", text.upper()))
    return matches[-1].group(1) if matches else None


def _eval_gsm8k(ollama_base: str, model: str, workers: int = 4) -> Dict[str, Any]:
    rows = json.loads((CACHE_DIR / "gsm8k_50.json").read_text(encoding="utf-8"))
    sys_p = "Solve the math word problem carefully. End your response with `FINAL ANSWER: <number>`."

    def _one(idx_row: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        idx, row = idx_row
        gold_m = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", str(row["answer"]))
        gold = gold_m.group(1).replace(",", "") if gold_m else ""
        res = _ollama_chat(ollama_base, model, sys_p, str(row["question"]), num_predict=1400)
        text = res["content"] or res["thinking"]
        pred = _extract_numeric_answer(text)
        ok = _math_equiv(pred, gold)
        return {"idx": idx, "ok": ok, "pred": pred, "gold": gold, "tps": res["tps"], "latency_s": res["latency_s"], "eval_count": res["eval_count"]}

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        items = list(ex.map(_one, enumerate(rows)))
    correct = sum(1 for x in items if x["ok"])
    tps_list = [x["tps"] for x in items if x["tps"] > 0]
    return {
        "benchmark": "GSM8K (50 test)",
        "correct": correct,
        "total": len(items),
        "accuracy_pct": round(100.0 * correct / len(items), 1),
        "avg_tps": round(statistics.mean(tps_list), 1) if tps_list else 0.0,
        "median_latency_s": round(statistics.median([x["latency_s"] for x in items]), 2),
        "wall_time_s": round(time.perf_counter() - t0, 1),
    }


def _eval_math500(ollama_base: str, model: str, workers: int = 4) -> Dict[str, Any]:
    rows = json.loads((CACHE_DIR / "math500_50.json").read_text(encoding="utf-8"))
    sys_p = "Solve the competition math problem rigorously. Put ONLY your final simplified answer inside \\boxed{...}."

    def _one(idx_row: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        idx, row = idx_row
        gold = str(row["answer"]).strip()
        res = _ollama_chat(ollama_base, model, sys_p, str(row["problem"]), num_predict=2200)
        text = res["content"] or res["thinking"]
        pred = _extract_math_answer(text)
        ok = _math_equiv(pred, gold)
        return {"idx": idx, "ok": ok, "level": row.get("level"), "subject": row.get("subject"), "pred": pred, "gold": gold, "tps": res["tps"], "latency_s": res["latency_s"]}

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        items = list(ex.map(_one, enumerate(rows)))
    correct = sum(1 for x in items if x["ok"])
    tps_list = [x["tps"] for x in items if x["tps"] > 0]
    return {
        "benchmark": "MATH-500 (50 test)",
        "correct": correct,
        "total": len(items),
        "accuracy_pct": round(100.0 * correct / len(items), 1),
        "avg_tps": round(statistics.mean(tps_list), 1) if tps_list else 0.0,
        "median_latency_s": round(statistics.median([x["latency_s"] for x in items]), 2),
        "wall_time_s": round(time.perf_counter() - t0, 1),
    }


def _eval_mmlu_stem(ollama_base: str, model: str, workers: int = 4) -> Dict[str, Any]:
    rows = json.loads((CACHE_DIR / "mmlu_stem_60.json").read_text(encoding="utf-8"))
    letters = "ABCD"
    sys_p = "Answer the college-level STEM multiple-choice question accurately. End your response with `FINAL ANSWER: A`, `B`, `C`, or `D`."

    def _one(idx_row: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        idx, row = idx_row
        ch = row["choices"]
        q = str(row["question"]) + "\n" + "\n".join(f"{letters[i]}) {ch[i]}" for i in range(len(ch)))
        gold = letters[int(row["answer"])]
        res = _ollama_chat(ollama_base, model, sys_p, q, num_predict=1400)
        text = res["content"] or res["thinking"]
        pred = _extract_mc_letter(text, letters)
        return {"idx": idx, "subject": row.get("subject", "stem"), "ok": pred == gold, "pred": pred, "gold": gold, "tps": res["tps"], "latency_s": res["latency_s"]}

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        items = list(ex.map(_one, enumerate(rows)))
    correct = sum(1 for x in items if x["ok"])
    by_subj: Dict[str, Dict[str, Any]] = {}
    for s in sorted({x["subject"] for x in items}):
        sub = [x for x in items if x["subject"] == s]
        sc = sum(1 for x in sub if x["ok"])
        by_subj[s] = {"correct": sc, "total": len(sub), "accuracy_pct": round(100.0 * sc / len(sub), 1)}
    tps_list = [x["tps"] for x in items if x["tps"] > 0]
    return {
        "benchmark": "MMLU-STEM (60 test: Phys/Chem/Math/Astro)",
        "correct": correct,
        "total": len(items),
        "accuracy_pct": round(100.0 * correct / len(items), 1),
        "by_subject": by_subj,
        "avg_tps": round(statistics.mean(tps_list), 1) if tps_list else 0.0,
        "median_latency_s": round(statistics.median([x["latency_s"] for x in items]), 2),
        "wall_time_s": round(time.perf_counter() - t0, 1),
    }


def _eval_arc_challenge(ollama_base: str, model: str, workers: int = 4) -> Dict[str, Any]:
    rows = json.loads((CACHE_DIR / "arc_challenge_50.json").read_text(encoding="utf-8"))
    sys_p = "Answer the science multiple-choice question accurately. End your response with `FINAL ANSWER: <letter>`."

    def _one(idx_row: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        idx, row = idx_row
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        # Normalize numeric labels (1,2,3,4) to A,B,C,D
        norm_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
        norm_labels = [norm_map.get(str(l), str(l).upper()) for l in labels]
        gold = norm_map.get(str(row["answerKey"]), str(row["answerKey"]).upper())
        valid = "".join(norm_labels)
        q = str(row["question"]) + "\n" + "\n".join(f"{norm_labels[i]}) {texts[i]}" for i in range(len(texts)))
        res = _ollama_chat(ollama_base, model, sys_p, q, num_predict=1000)
        text = res["content"] or res["thinking"]
        pred = _extract_mc_letter(text, valid)
        return {"idx": idx, "ok": pred == gold, "pred": pred, "gold": gold, "tps": res["tps"], "latency_s": res["latency_s"]}

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        items = list(ex.map(_one, enumerate(rows)))
    correct = sum(1 for x in items if x["ok"])
    tps_list = [x["tps"] for x in items if x["tps"] > 0]
    return {
        "benchmark": "ARC-Challenge (50 test)",
        "correct": correct,
        "total": len(items),
        "accuracy_pct": round(100.0 * correct / len(items), 1),
        "avg_tps": round(statistics.mean(tps_list), 1) if tps_list else 0.0,
        "median_latency_s": round(statistics.median([x["latency_s"] for x in items]), 2),
        "wall_time_s": round(time.perf_counter() - t0, 1),
    }


def _eval_sidequest_suites(ollama_base: str, model: str) -> Dict[str, Any]:
    """Run SideQuestAI's 4 executable Python-sandbox scientific suites without clobbering saved Mk3 files."""
    import v8_synthetic_lab as v8
    import v9_scientific_method_lab as v9

    train_dir = BASE_DIR / "memory" / "training"
    backups: List[Tuple[Path, Optional[bytes]]] = []
    for fname in ("v9_maze_benchmark.json", "v9_workup_benchmark.json", "v9_double_blind_eval.json", "v8_phd_exam.json"):
        p = train_dir / fname
        backups.append((p, p.read_bytes() if p.exists() else None))
    try:
        t0 = time.perf_counter()
        maze = v9.run_equation_maze_benchmark(ollama_base=ollama_base, model=model, max_retries=2)
        print(f"  [{model}] Equation Maze: {maze.get('score')}/{maze.get('total')}", flush=True)
        workup = v9.run_v9_workup_benchmark(ollama_base=ollama_base, model=model, max_retries=3)
        print(f"  [{model}] 5-Step Physics Workups: {workup.get('score')}/{workup.get('total')}", flush=True)
        dbl = v9.run_double_blind_physics_test(ollama_base=ollama_base, model=model)
        dbl_cases = dbl.get("cases") or {}
        dbl_passed = sum(1 for c in dbl_cases.values() if isinstance(c, dict) and c.get("experiment_passed"))
        print(f"  [{model}] Double-Blind Field Data: {dbl_passed}/{len(dbl_cases)}", flush=True)
        phd = v8.run_v8_phd_exam(ollama_base=ollama_base, model=model, max_repairs=1)
        print(f"  [{model}] PhD Multi-Catalog Exam: {phd.get('score')}/{phd.get('total')}", flush=True)
        return {
            "equation_maze": {"score": maze.get("score", 0), "total": maze.get("total", 5), "pct": round(100.0 * maze.get("score", 0) / max(1, maze.get("total", 5)), 1), "results": maze.get("results")},
            "physics_workups": {"score": workup.get("score", 0), "total": workup.get("total", 8), "pct": round(100.0 * workup.get("score", 0) / max(1, workup.get("total", 8)), 1), "results": workup.get("results")},
            "double_blind": {"score": dbl_passed, "total": len(dbl_cases), "pct": round(100.0 * dbl_passed / max(1, len(dbl_cases)), 1), "cases": dbl_cases},
            "phd_exam": {"score": phd.get("score", 0), "total": phd.get("total", 6), "pct": round(100.0 * phd.get("score", 0) / max(1, phd.get("total", 6)), 1), "tests": phd.get("tests")},
            "wall_time_s": round(time.perf_counter() - t0, 1),
        }
    finally:
        for p, raw in backups:
            if raw is not None:
                p.write_bytes(raw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    ap.add_argument("--models", nargs="+", default=["sciencebot-mk6-8b", "qwen3:8b", "sciencebot-mk3"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--merge", action="store_true", help="Preserve previously saved models in OUT_JSON and merge new results")
    args = ap.parse_args()

    results: Dict[str, Any] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "hardware": "AMD Radeon RX 9060 XT (16 GB ROCm v7.1) · 32 GB DDR5",
        "models": {},
    }
    if args.merge and OUT_JSON.exists():
        try:
            prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
            if isinstance(prev, dict) and isinstance(prev.get("models"), dict):
                results["models"].update(prev["models"])
        except Exception:
            pass

    def _save() -> None:
        results["updated_at"] = datetime.now(timezone.utc).isoformat()
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    for model in args.models:
        print(f"\n================ BENCHMARKING: {model} ================", flush=True)
        # Unload any previously loaded models so 100% of RX 9060 XT VRAM is free for this model
        try:
            ps = requests.get(f"{args.ollama.rstrip('/')}/api/ps", timeout=5).json()
            for loaded in ps.get("models") or []:
                lname = loaded.get("name")
                if lname and lname != model:
                    requests.post(f"{args.ollama.rstrip('/')}/api/generate", json={"model": lname, "keep_alive": 0}, timeout=10)
        except Exception:
            pass
        # Warm up single call to load model cleanly on GPU
        try:
            _ollama_chat(args.ollama, model, "Reply OK.", "Say OK.", num_predict=16, think=False)
        except Exception as e:
            print(f"  [ERROR] Failed to warm up {model}: {e}", flush=True)
            results["models"][model] = {"error": str(e)}
            _save()
            continue

        mres: Dict[str, Any] = {}
        results["models"][model] = mres

        for key, fn in (
            ("arc_challenge", _eval_arc_challenge),
            ("gsm8k", _eval_gsm8k),
            ("mmlu_stem", _eval_mmlu_stem),
            ("math500", _eval_math500),
        ):
            r = fn(args.ollama, model, workers=args.workers)
            mres[key] = r
            print(f"  [{model}] {r['benchmark']}: {r['correct']}/{r['total']} ({r['accuracy_pct']}%) | {r['avg_tps']} tok/s | {r['wall_time_s']}s", flush=True)
            _save()

        mres["sidequest_suites"] = _eval_sidequest_suites(args.ollama, model)
        _save()

    results["finished_at"] = datetime.now(timezone.utc).isoformat()
    _save()
    print(f"\nALL BENCHMARKS COMPLETE -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
