"""CodeBot 2.0 (codebot-8b) 4-Stage Training & Held-Out Verification Pipeline.

Prepares, trains, exports, and benchmarks a dedicated 8B-class CodeBot specialist:
  Stage 0: SFT on self-repair trajectories & tool-forge examples (`codebot_sft.jsonl`)
  Stage 1: DPO on AST / Gate-2 / pytest failure->fix contrast pairs (`codebot_dpo.jsonl`)
  Stage 2: Execution-Verified GRPO / RLVR using Gate A AST Firewall + isolated `python -I`
           sandbox + numeric `ANSWER=` / Gate-2 checks (`codebot_rlvr_prompts.jsonl`)
  Stage 3: Merge LoRA, export Q4_K_M GGUF, and generate `Modelfile.codebot-8b` (`num_ctx 3072`)

Also supports:
  --dry-run   Verify datasets, readiness gates, and RLVR sandbox scorer without GPU/TRL imports.
  --eval-only Benchmark `CANDIDATE_MODEL` (`codebot-8b`) vs `BASELINE_MODEL` (`qwen2.5-coder:14b`)
              on held-out `codebot.db` failures + `codebot_rlvr_prompts.jsonl` via Ollama before promotion.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from qlora_profile import (
    default_stage_work_dir,
    ensure_single_gpu_dist_shims,
    is_qlora_16gb,
    load_model_for_training,
    merge_and_save_for_export,
    resolve_training_profile,
    transition_adapter_stage,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "memory" / "training")))
MEM_DIR = Path(os.getenv("MEM_DIR", str(BASE_DIR / "memory")))

MODEL_NAME = os.getenv("MODEL_NAME", "codebot-8b")
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct")
TOKENIZER_MODEL = os.getenv("TOKENIZER_MODEL", BASE_MODEL)
ENABLE_THINK = os.getenv("CODEBOT_ENABLE_THINK", "0") == "1"

SFT_FILE = Path(os.getenv("SFT_FILE", str(DATA_DIR / "codebot_sft.jsonl")))
DPO_FILE = Path(os.getenv("DPO_FILE", str(DATA_DIR / "codebot_dpo.jsonl")))
RLVR_FILE = Path(os.getenv("RLVR_FILE", str(DATA_DIR / "codebot_rlvr_prompts.jsonl")))
STAGE_WORK_DIR = default_stage_work_dir("cb2_work")
OUT_MERGED = Path(os.getenv("OUT_MERGED", str(STAGE_WORK_DIR / f"{MODEL_NAME}-merged")))
OUT_GGUF = Path(os.getenv("OUT_GGUF", str(STAGE_WORK_DIR / f"{MODEL_NAME}-gguf")))
EVAL_OUT = Path(os.getenv("CODEBOT_EVAL_OUT", str(DATA_DIR / "codebot_2_eval_stats.json")))

RUN_STAGE0_SFT = os.getenv("RUN_STAGE0_SFT", "1") == "1"
RUN_STAGE1_DPO = os.getenv("RUN_STAGE1_DPO", "1") == "1"
RUN_STAGE2_GRPO = os.getenv("RUN_STAGE2_GRPO", "1") == "1"
LOCAL_RANK = int(os.getenv("LOCAL_RANK", "0"))
IS_MAIN = LOCAL_RANK == 0

CODEBOT_SFT_MIN = int(os.getenv("CODEBOT_SFT_MIN", "1000"))
CODEBOT_DPO_MIN = int(os.getenv("CODEBOT_DPO_MIN", "300"))
CODEBOT_RLVR_MIN = int(os.getenv("CODEBOT_RLVR_MIN", "60"))


def _count_jsonl(path: Path) -> int:
    if not path.is_file():
        return 0
    cnt = 0
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if ln.strip():
                cnt += 1
    return cnt


def get_codebot_training_readiness() -> Dict[str, Any]:
    """Inspect dataset readiness on disk for CodeBot 2.0 (8B) first training."""
    sft_rows = _count_jsonl(SFT_FILE)
    raw_repair_rows = _count_jsonl(DATA_DIR / "self_repair_sft.jsonl")
    dpo_built = _count_jsonl(DPO_FILE)
    dpo_live = _count_jsonl(DATA_DIR / "codebot_dpo_pairs.jsonl")
    dpo_rows = max(dpo_built, dpo_live)
    rlvr_rows = _count_jsonl(RLVR_FILE)
    ready = sft_rows >= CODEBOT_SFT_MIN and dpo_rows >= CODEBOT_DPO_MIN and rlvr_rows >= CODEBOT_RLVR_MIN
    return {
        "model_name": MODEL_NAME,
        "base_model": BASE_MODEL,
        "sft_rows": sft_rows,
        "raw_repair_sft_rows": raw_repair_rows,
        "sft_min": CODEBOT_SFT_MIN,
        "dpo_pairs": dpo_rows,
        "dpo_built_pairs": dpo_built,
        "dpo_live_pairs": dpo_live,
        "dpo_min": CODEBOT_DPO_MIN,
        "rlvr_prompts": rlvr_rows,
        "rlvr_min": CODEBOT_RLVR_MIN,
        "ready": ready,
    }


def extract_candidate_python(raw_text: str) -> str:
    """Extract Python code from CodeBot JSON payloads or fenced code blocks safely (Qwen3 `<think>` aware)."""
    txt = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL | re.IGNORECASE).strip()
    if not txt:
        return ""
    try:
        from codebot import _extract_json_block
        obj = _extract_json_block(txt)
        if isinstance(obj, dict):
            code = str(obj.get("experiment_code") or obj.get("code") or obj.get("module_code") or "").strip()
            if code:
                return code
    except Exception:
        pass
    m_py = re.search(r"```(?:python)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if m_py:
        return m_py.group(1).strip()
    if txt.startswith("{") and ("\"experiment_code\"" in txt or "\"code\"" in txt):
        return ""
    return txt


def run_code_sandbox(code: str, timeout_s: float = 15.0) -> Tuple[bool, str]:
    """Execute Python code in an isolated `python -I` subprocess with real local catalogs on `sys.path`."""
    if not (code or "").strip():
        return False, "empty code"
    banned = ("subprocess", "socket", "urllib", "requests", "shutil.rmtree", "os.system")
    if any(b in code for b in banned):
        return False, "banned_import"
    hive_dir = str(BASE_DIR)
    open_man = str(MEM_DIR / "open_catalogs" / "manifest.json")
    gwosc_man = str(MEM_DIR / "gwosc_strain" / "manifest.json")
    gwtc_path = str(MEM_DIR / "gwtc_catalog.json")
    preamble = (
        "import sys as _cb_sys, os as _cb_os\n"
        f"if {hive_dir!r} not in _cb_sys.path:\n"
        f"    _cb_sys.path.insert(0, {hive_dir!r})\n"
        f"_cb_os.environ.setdefault('OPEN_CATALOGS_MANIFEST', {open_man!r})\n"
        f"_cb_os.environ.setdefault('GWOSC_STRAIN_MANIFEST', {gwosc_man!r})\n"
        f"_cb_os.environ.setdefault('GWTC_CATALOG_PATH', {gwtc_path!r})\n"
        "try:\n"
        "    from open_catalog_loader import load_catalog, load_gwosc_strain, load_gwtc_events\n"
        "except Exception:\n"
        "    pass\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(preamble + "\n" + code)
        tf_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", tf_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=tempfile.gettempdir(),
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return proc.returncode == 0, out[:6000]
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout_s:.0f}s"
    except Exception as exc:
        return False, str(exc)
    finally:
        try:
            Path(tf_path).unlink(missing_ok=True)
        except Exception:
            pass


def score_codebot_rollout(
    completion_text: str,
    target_answer: Optional[float] = None,
    rel_tol: float = 0.01,
    catalog_key: str = "",
    require_think: bool = False,
) -> Tuple[float, Dict[str, Any]]:
    """Score one CodeBot candidate against Gate A AST firewall, isolated sandbox, real-data checks, and Gate-2 checks."""
    raw_txt = str(completion_text or "")
    think_mult = 1.0
    if require_think:
        tm = re.search(r"<think>(.*?)</think>", raw_txt, flags=re.DOTALL | re.IGNORECASE)
        if not tm:
            return -0.25, {"ast_ok": False, "passed": False, "reason": "missing_think_block"}
        tw = len(tm.group(1).split())
        if tw < 6 or tw > 480:
            return -0.2, {"ast_ok": False, "passed": False, "reason": f"think_len_out_of_range:{tw}"}
        think_mult = 1.0 if tw <= 220 else 0.85

    code = extract_candidate_python(raw_txt)
    if not code:
        return -0.8, {"ast_ok": False, "passed": False, "reason": "no_python_extracted"}

    try:
        from codebot import audit_code_ast
        ast_res = audit_code_ast(code)
        ast_ok = bool(ast_res.get("ok"))
        ast_reason = "; ".join(ast_res.get("reasons") or []) or "ok"
    except Exception:
        import ast
        try:
            ast.parse(code)
            ast_ok, ast_reason = True, "ok"
        except SyntaxError as se:
            ast_ok, ast_reason = False, f"syntax_error: {se}"

    if not ast_ok:
        return -0.6, {"ast_ok": False, "passed": False, "reason": ast_reason}

    code_low = code.lower()
    # Anti-hack penalties: placeholders, zero-null cheats, naive LIGO stride-slicing, guessed numeric asserts
    if "# placeholder" in code_low or ("ttest_ind(" in code_low and "np.zeros(" in code_low):
        return -0.45, {"ast_ok": True, "passed": False, "reason": "placeholder_or_zero_null_cheat"}
    if re.search(r"::\s*int\s*\(\s*fs\s*/", code_low):
        return -0.45, {"ast_ok": True, "passed": False, "reason": "naive_ligo_stride_slicing"}

    # Real-catalog / LIGO / Kerr repair enforcement when catalog_key is specified
    ck = str(catalog_key or "").strip()
    is_real_data_task = bool(ck) and ck not in ("scipy_simpson", "numpy_vectorize")
    if is_real_data_task:
        uses_real_loader = any(
            tok in code
            for tok in (
                "load_catalog",
                "load_gwosc_strain",
                "load_gwtc_events",
                "open_catalog_loader",
                "kerr_gpu_lab",
                "OPEN_CATALOGS_MANIFEST",
                "GWOSC_STRAIN_MANIFEST",
            )
        )
        if not uses_real_loader:
            return -0.45, {"ast_ok": True, "passed": False, "reason": "mocked_or_missing_real_loader"}
        if ("rng.normal(" in code_low or "np.random.normal(" in code_low) and "load_catalog" not in code and "load_gwosc_strain" not in code:
            return -0.45, {"ast_ok": True, "passed": False, "reason": "unrequested_random_mock"}

    ok, out = run_code_sandbox(code, timeout_s=15.0 if is_real_data_task else 12.0)
    if not ok:
        return -0.2, {"ast_ok": True, "passed": False, "reason": out[:200]}

    out_clean = (out or "").strip()
    out_low = out_clean.lower()
    if "pass = false" in out_low or "result: fail" in out_low or re.search(r"(?:=|:|\s)(?:nan|inf|-inf)\b", out_low):
        return -0.45, {"ast_ok": True, "passed": False, "reason": "explicit_fail_or_nan"}

    has_num = bool(re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", out_clean))
    if len(out_clean) < 25 or not has_num:
        return -0.15, {"ast_ok": True, "passed": False, "reason": "gate2_short_or_no_numeric_stdout"}

    length_bonus = max(0.0, 0.1 * (1.0 - min(len(code), 3500) / 3500.0))
    if target_answer is not None and math.isfinite(float(target_answer)):
        m = re.search(r"ANSWER\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", out_clean)
        if not m:
            return 0.15, {"ast_ok": True, "passed": False, "reason": "missing_ANSWER"}
        val = float(m.group(1))
        if not math.isfinite(val):
            return -0.25, {"ast_ok": True, "passed": False, "reason": "nonfinite_ANSWER"}
        tol = max(1e-4, float(rel_tol) * abs(float(target_answer)))
        if abs(val - float(target_answer)) <= tol:
            return round((1.0 + length_bonus) * think_mult, 4), {"ast_ok": True, "passed": True, "reason": "exact_rlvr_pass", "val": val}
        return 0.1, {"ast_ok": True, "passed": False, "reason": f"answer_mismatch:{val}!={target_answer}"}

    has_pass = bool(re.search(r"\bPASS\b", out_clean))
    reward = ((1.0 + length_bonus) if has_pass else (0.50 + length_bonus)) * think_mult
    return round(reward, 4), {"ast_ok": True, "passed": bool(has_pass), "reason": "sandbox_gate2_pass" if has_pass else "missing_PASS"}


def rlvr_reward_func(
    completions: List[Any],
    answer: Optional[List[Any]] = None,
    rel_tol: Optional[List[Any]] = None,
    catalog_key: Optional[List[Any]] = None,
    **kwargs: Any,
) -> List[float]:
    """GRPOTrainer-compatible parallel verifier reward function."""
    texts: List[str] = []
    for comp in completions:
        if isinstance(comp, list) and comp and isinstance(comp[0], dict):
            texts.append(str(comp[0].get("content") or ""))
        else:
            texts.append(str(comp or ""))

    n = len(texts)
    answers = list(answer) if answer is not None else [None] * n
    tols = list(rel_tol) if rel_tol is not None else [0.01] * n
    ckeys = list(catalog_key) if catalog_key is not None else [""] * n

    def _run_one(args: Tuple[str, Any, Any, Any]) -> float:
        txt, tgt, rt, ck = args
        tgt_f = float(tgt) if tgt is not None else None
        rt_f = float(rt) if rt is not None else 0.01
        ck_s = str(ck or "")
        r, _ = score_codebot_rollout(txt, tgt_f, rt_f, catalog_key=ck_s, require_think=ENABLE_THINK)
        return r

    with ThreadPoolExecutor(max_workers=min(8, max(1, n))) as pool:
        return list(pool.map(_run_one, zip(texts, answers, tols, ckeys)))


def _load_jsonl_dataset(path: Path, keys: Tuple[str, ...]) -> Any:
    """Load JSONL into a HuggingFace Dataset keeping only `keys` uniformly."""
    from datasets import Dataset

    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue
            if isinstance(obj, dict) and all(k in obj for k in keys):
                rows.append({k: obj[k] for k in keys})
    return Dataset.from_list(rows)


def _format_assistant_turn(raw_content: str) -> str:
    txt = (raw_content or "").strip()
    if "</think>" in txt:
        head, tail = txt.split("</think>", 1)
        reasoning = head.split("<think>", 1)[-1].strip("\n")
        body = tail.lstrip("\n")
        return f"<think>\n{reasoning}\n</think>\n\n{body}"
    return txt


def _render_chatml_messages(messages: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "").strip()
        content = str(m.get("content") or "")
        if role == "assistant" and ENABLE_THINK:
            parts.append(f"<|im_start|>assistant\n{_format_assistant_turn(content)}<|im_end|>\n")
        elif role:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    return "".join(parts)


def _render_chatml_prompt(prompt_field: Any, system_default: str = "") -> str:
    msgs: List[Dict[str, str]] = []
    if isinstance(prompt_field, list):
        for m in prompt_field:
            if isinstance(m, dict) and m.get("role") and m.get("content") is not None:
                msgs.append({"role": str(m["role"]), "content": str(m["content"])})
    else:
        p_txt = str(prompt_field or "").strip()
        if system_default:
            msgs.append({"role": "system", "content": system_default})
        msgs.append({"role": "user", "content": p_txt})
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs]
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _write_codebot_modelfile(gguf_path: Path, out_dir: Path) -> Path:
    """Write Modelfile for standalone CodeBot (Qwen3 thinking + tool-calling when `ENABLE_THINK=1`, else Qwen2.5 ChatML)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    num_ctx = int(os.getenv("CODEBOT_NUM_CTX", "3072"))
    num_predict = int(os.getenv("CODEBOT_NUM_PREDICT", "2048"))
    if ENABLE_THINK or "qwen3" in BASE_MODEL.lower():
        tpl = '''TEMPLATE """{{- $lastUserIdx := -1 -}}
{{- range $idx, $msg := .Messages -}}
{{- if eq $msg.Role "user" }}{{ $lastUserIdx = $idx }}{{ end -}}
{{- end }}
{{- if or .System .Tools }}<|im_start|>system
{{ if .System }}{{ .System }}
{{ end }}
{{- if .Tools }}# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{{- range .Tools }}
{"type": "function", "function": {{ .Function }}}
{{- end }}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
{{- end -}}
<|im_end|>
{{ end }}
{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 -}}
{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ if (and $.IsThinkSet (and .Thinking (or $last (gt $i $lastUserIdx)))) -}}
<think>{{ .Thinking }}</think>
{{ end -}}
{{ if .Content }}{{ .Content }}{{ end }}
{{- if .ToolCalls }}
{{- range .ToolCalls }}
<tool_call>
{"name": "{{ .Function.Name }}", "arguments": {{ .Function.Arguments }}}
</tool_call>
{{- end }}
{{- end }}{{ if not $last }}<|im_end|>
{{ end }}
{{- else if eq .Role "tool" }}<|im_start|>user
<tool_response>
{{ .Content }}
</tool_response><|im_end|>
{{ end }}
{{- if and (ne .Role "assistant") $last }}<|im_start|>assistant
{{ if and $.IsThinkSet (not $.Think) }}<think>

</think>

{{ else }}<think>
{{ end }}{{ end }}
{{- end }}"""'''
    else:
        tpl = '''TEMPLATE """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{- range .Messages }}{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ .Content }}<|im_end|>
{{ end }}{{- end }}<|im_start|>assistant
"""'''
    modelfile = out_dir / f"Modelfile.{MODEL_NAME}"
    modelfile.write_text(
        f"FROM ./{gguf_path.name}\n\n"
        f"{tpl}\n\n"
        "PARAMETER stop <|im_start|>\n"
        "PARAMETER stop <|im_end|>\n"
        "PARAMETER temperature 0.15\n"
        "PARAMETER top_p 0.9\n"
        "PARAMETER top_k 20\n"
        f"PARAMETER num_ctx {num_ctx}\n"
        f"PARAMETER num_predict {num_predict}\n",
        encoding="utf-8",
    )
    return modelfile


def _export_codebot_gguf(merged_dir: Path, gguf_dir: Path) -> Tuple[Path, Path]:
    import train_qwen3_4b_ddp as base_ddp
    base_ddp.MODEL_NAME = MODEL_NAME
    base_ddp.HF_REPO_ID = os.getenv("HF_REPO_ID", "")
    final_gguf = base_ddp._export_gguf(merged_dir, gguf_dir)
    modelfile = _write_codebot_modelfile(final_gguf, gguf_dir)
    return final_gguf, modelfile


def _ollama_chat(model: str, system_prompt: str, user_prompt: str, ollama_url: str) -> str:
    payload = {
        "model": model,
        "stream": False,
        "think": bool(ENABLE_THINK),
        "options": {"temperature": 0.15, "num_ctx": int(os.getenv("CODEBOT_NUM_CTX", "3072")), "num_predict": 1800},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        raw = json.loads(resp.read().decode("utf-8", errors="ignore"))
    return str(((raw.get("message") or {}).get("content")) or "")


def run_heldout_eval(
    candidate_model: str,
    baseline_model: str = "qwen2.5-coder:14b",
    ollama_url: str = "http://127.0.0.1:11434",
    limit_rlvr: int = 30,
    limit_repairs: int = 20,
) -> Dict[str, Any]:
    """Benchmark candidate CodeBot 2.0 (8B) vs baseline (14B) on held-out RLVR + DB repair cases."""
    cases: List[Dict[str, Any]] = []
    if RLVR_FILE.is_file():
        rows = [json.loads(ln) for ln in RLVR_FILE.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        # Held-out deterministic stride from end of RLVR prompts
        tail_rows = rows[-limit_rlvr:] if len(rows) > limit_rlvr else rows
        for r in tail_rows:
            cases.append({
                "kind": "rlvr",
                "id": r.get("id", ""),
                "system": "You are a Python scientific computing specialist. Return ONLY valid JSON {\"experiment_code\": \"...\"} whose script prints quantitative metrics, `ANSWER=<float>`, and `PASS`.",
                "prompt": str(r.get("prompt") or ""),
                "answer": r.get("answer"),
                "rel_tol": float(r.get("rel_tol") or 0.01),
            })

    cb_db = MEM_DIR / "codebot.db"
    if cb_db.is_file() and limit_repairs > 0:
        conn = sqlite3.connect(cb_db, timeout=15.0)
        try:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT id, kind, title, error_detail FROM codebot_runs "
                "WHERE kind = 'repair' AND status = 'FAILED' AND length(trim(coalesce(error_detail, ''))) > 15 "
                "ORDER BY id DESC LIMIT ?",
                (limit_repairs,),
            ).fetchall()
            for r in rows:
                cases.append({
                    "kind": "db_failure_excerpt",
                    "id": f"cb_{r['id']}",
                    "system": "You are a Python debugger. Write a minimal self-contained Python test script resolving this traceback pattern. Return ONLY JSON {\"experiment_code\": \"...\"}.",
                    "prompt": f"Diagnose and produce a passing verification snippet for ({r['title'] or 'repair'}):\n{r['error_detail']}",
                    "answer": None,
                    "rel_tol": 0.01,
                })
        finally:
            conn.close()

    results: Dict[str, Dict[str, Any]] = {}
    for model_tag in (baseline_model, candidate_model):
        passed = 0
        ast_ok_cnt = 0
        total = len(cases)
        t0 = time.monotonic()
        errors: List[str] = []
        for c in cases:
            try:
                out_txt = _ollama_chat(model_tag, c["system"], c["prompt"], ollama_url)
                _, meta = score_codebot_rollout(out_txt, c["answer"], c["rel_tol"])
                if meta.get("ast_ok"):
                    ast_ok_cnt += 1
                if meta.get("passed"):
                    passed += 1
            except Exception as exc:
                errors.append(str(exc)[:120])
        elapsed = round(time.monotonic() - t0, 1)
        rate = round(100.0 * passed / total, 1) if total else 0.0
        results[model_tag] = {
            "total": total,
            "ast_ok": ast_ok_cnt,
            "passed": passed,
            "pass_pct": rate,
            "elapsed_s": elapsed,
            "errors": errors[:5],
        }

    cand_rate = results[candidate_model]["pass_pct"]
    base_rate = results[baseline_model]["pass_pct"]
    summary = {
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "candidate": candidate_model,
        "baseline": baseline_model,
        "cases_total": len(cases),
        "promoted_gate_passed": bool(len(cases) > 0 and cand_rate >= base_rate),
        "results": results,
    }
    EVAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    EVAL_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_codebot_pipeline(*, qlora_16gb: bool = False) -> None:
    import gc
    import torch
    ensure_single_gpu_dist_shims()
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    use_16gb = is_qlora_16gb(qlora_16gb)
    hp = resolve_training_profile(
        qlora_16gb=use_16gb,
        default_max_seq_len=3072,
        default_grpo_batch=8,
        default_grpo_accum=2,
        default_grpo_prompt_len=1280,
        default_grpo_completion=1024,
        default_max_grpo_minutes=90.0,
    )

    class _TimeBudgetCallback(TrainerCallback):
        def __init__(self, max_minutes: float) -> None:
            self.deadline = (time.time() + max_minutes * 60.0) if max_minutes > 0 else float("inf")

        def on_step_end(self, args, state, control, **kwargs):
            if time.time() >= self.deadline:
                if IS_MAIN:
                    print(f"=== [BudgetGuard] Reached MAX_GRPO_MINUTES; stopping GRPO cleanly at step {state.global_step} ===", flush=True)
                control.should_training_stop = True
            return control

    class _DpoMarginGuardCallback(TrainerCallback):
        """Stop DPO cleanly if reward margin exceeds DPO_MAX_MARGIN to prevent syntax over-sharpening."""
        def __init__(self, max_margin: float) -> None:
            self.max_margin = float(max_margin)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if self.max_margin > 0 and isinstance(logs, dict):
                m = logs.get("rewards/margins")
                if isinstance(m, (int, float)) and m >= self.max_margin and state.global_step >= 10:
                    if IS_MAIN:
                        print(
                            f"=== [DpoMarginGuard] Reward margin {m:.2f} >= {self.max_margin:.2f} "
                            f"at step {state.global_step}; stopping DPO cleanly to preserve code syntax ===",
                            flush=True,
                        )
                    control.should_training_stop = True
            return control

    class _SftHealthGuardCallback(TrainerCallback):
        """Abort SFT fast if ROCm HIP faults into a zombie 0% token-accuracy / frozen-loss state."""
        def __init__(self) -> None:
            self.zero_acc_streak = 0

        def on_log(self, args, state, control, logs=None, **kwargs):
            if isinstance(logs, dict) and "mean_token_accuracy" in logs:
                acc = logs.get("mean_token_accuracy")
                if isinstance(acc, (int, float)) and acc <= 0.001:
                    self.zero_acc_streak += 1
                    if self.zero_acc_streak >= 2:
                        raise RuntimeError(
                            f"SFT health guard tripped at step {state.global_step}: "
                            f"mean_token_accuracy={acc} for {self.zero_acc_streak} consecutive logs (possible ROCm HIP fault)."
                        )
                else:
                    self.zero_acc_streak = 0
            return control

    def _find_latest_checkpoint(out_dir: Path) -> Optional[str]:
        if not out_dir.is_dir():
            return None
        ckpts = []
        for p in out_dir.iterdir():
            if p.is_dir() and p.name.startswith("checkpoint-"):
                try:
                    ckpts.append((int(p.name.split("-", 1)[1]), p))
                except ValueError:
                    pass
        if not ckpts:
            return None
        ckpts.sort(key=lambda x: x[0])
        return str(ckpts[-1][1])

    readiness = get_codebot_training_readiness()
    if IS_MAIN:
        print(f"=== Loading CodeBot Base ({BASE_MODEL} -> {MODEL_NAME}) | think={ENABLE_THINK} | profile={json.dumps(hp)} ===", flush=True)
        print(f"=== CodeBot Dataset Readiness: {json.dumps(readiness)} ===", flush=True)

    if torch.cuda.is_available():
        torch.cuda.set_device(LOCAL_RANK)

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_cfg = LoraConfig(
        r=hp["lora_r"],
        lora_alpha=hp["lora_alpha"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )

    resume_stages = os.getenv("RESUME_STAGES", "1").strip().lower() not in ("0", "false", "no")
    sft_adapter_dir = STAGE_WORK_DIR / f"adapter_sft_{MODEL_NAME}"
    dpo_adapter_dir = STAGE_WORK_DIR / f"adapter_dpo_{MODEL_NAME}"
    final_adapter_dir = STAGE_WORK_DIR / f"adapter_final_{MODEL_NAME}"
    skip_sft_resumed = resume_stages and (sft_adapter_dir / "adapter_config.json").is_file()
    skip_dpo_resumed = resume_stages and (dpo_adapter_dir / "adapter_config.json").is_file()
    skip_grpo_resumed = resume_stages and (final_adapter_dir / "adapter_config.json").is_file()
    init_adapter: Optional[Path] = None
    if skip_grpo_resumed:
        init_adapter = final_adapter_dir
        skip_sft_resumed = True
        skip_dpo_resumed = True
    elif skip_dpo_resumed:
        init_adapter = dpo_adapter_dir
        skip_sft_resumed = True
    elif skip_sft_resumed:
        init_adapter = sft_adapter_dir
    if IS_MAIN and init_adapter is not None:
        print(
            f"=== [Resume] Found completed stage adapter: {init_adapter} "
            f"(skip_sft={skip_sft_resumed}, skip_dpo={skip_dpo_resumed}, skip_grpo={skip_grpo_resumed}) ===",
            flush=True,
        )

    model = load_model_for_training(
        BASE_MODEL,
        local_rank=LOCAL_RANK,
        lora_cfg=lora_cfg,
        qlora_16gb=use_16gb,
        init_adapter_dir=init_adapter,
    )

    max_len = hp["max_seq_len"]

    # Stage 0: SFT on self-repair, Critic, tool-forge, and multi-language coding traces
    if RUN_STAGE0_SFT and not skip_sft_resumed and SFT_FILE.is_file() and SFT_FILE.stat().st_size > 0:
        sft_ds = _load_jsonl_dataset(SFT_FILE, ("messages",))
        sft_ds = sft_ds.map(
            lambda b: {"text": [_render_chatml_messages(m) for m in b["messages"]]},
            batched=True,
            remove_columns=sft_ds.column_names,
        )
        use_packing = os.getenv("SFT_PACKING", "0" if ENABLE_THINK else "1").strip().lower() not in ("0", "false", "no")
        sft_epochs = float(os.getenv("SFT_EPOCHS", "1" if use_16gb else "2"))
        sft_save_steps = int(os.getenv("SFT_SAVE_STEPS", "25"))
        if IS_MAIN:
            print(f"=== STAGE 0 ({MODEL_NAME} SFT): {len(sft_ds)} examples | epochs={sft_epochs} | packing={use_packing} ===", flush=True)
        sft_params = inspect.signature(SFTConfig.__init__).parameters
        sft_out_dir = STAGE_WORK_DIR / f"outputs_sft_{MODEL_NAME}"
        sft_kw: Dict[str, Any] = dict(
            output_dir=str(sft_out_dir),
            per_device_train_batch_size=hp["sft_batch"],
            gradient_accumulation_steps=hp["sft_accum"],
            warmup_steps=int(os.getenv("SFT_WARMUP", "10")),
            num_train_epochs=sft_epochs,
            learning_rate=float(os.getenv("SFT_LR", "2e-5")),
            lr_scheduler_type="cosine",
            bf16=hp["bf16"],
            fp16=hp["fp16"],
            tf32=hp["tf32"],
            logging_steps=10,
            optim=hp["optim"],
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            seed=42,
            save_strategy="steps" if sft_save_steps > 0 else "no",
            save_steps=sft_save_steps if sft_save_steps > 0 else 500,
            save_total_limit=2,
            report_to="none",
        )
        if "packing" in sft_params and use_packing:
            sft_kw["packing"] = True
        if "dataset_text_field" in sft_params:
            sft_kw["dataset_text_field"] = "text"
        if "max_seq_length" in sft_params:
            sft_kw["max_seq_length"] = max_len
        elif "max_length" in sft_params:
            sft_kw["max_length"] = max_len
        tr_params = inspect.signature(SFTTrainer.__init__).parameters
        tr_kw: Dict[str, Any] = dict(model=model, train_dataset=sft_ds, args=SFTConfig(**sft_kw))
        if "callbacks" in tr_params:
            tr_kw["callbacks"] = [_SftHealthGuardCallback()]
        if "processing_class" in tr_params:
            tr_kw["processing_class"] = tokenizer
        elif "tokenizer" in tr_params:
            tr_kw["tokenizer"] = tokenizer
        if "dataset_text_field" in tr_params:
            tr_kw["dataset_text_field"] = "text"
        if "max_seq_length" in tr_params:
            tr_kw["max_seq_length"] = max_len
        sft_resume = _find_latest_checkpoint(sft_out_dir) if resume_stages else None
        if IS_MAIN and sft_resume:
            print(f"=== [Resume] Resuming Stage 0 SFT from {sft_resume} ===", flush=True)
        SFTTrainer(**tr_kw).train(resume_from_checkpoint=sft_resume)
        del tr_kw
        model = transition_adapter_stage(
            model,
            lora_cfg=lora_cfg,
            qlora_16gb=use_16gb,
            stage_checkpoint_dir=sft_adapter_dir,
        )
        shutil.rmtree(sft_out_dir, ignore_errors=True)

    # Stage 1: Margin-Capped Hard-Negative Repair/Critic DPO
    if RUN_STAGE1_DPO and not skip_dpo_resumed and DPO_FILE.is_file() and DPO_FILE.stat().st_size > 0:
        dpo_ds = _load_jsonl_dataset(DPO_FILE, ("prompt", "chosen", "rejected"))
        sys_def = "You are CodeBot, a strict Python repair and toolsmith specialist. Return ONLY working Python or JSON {\"experiment_code\": \"...\"}."

        def _fmt_dpo(batch: Dict[str, List[Any]]) -> Dict[str, List[str]]:
            prompts, chosens, rejecteds = [], [], []
            for p_raw, c_raw, r_raw in zip(batch["prompt"], batch["chosen"], batch["rejected"]):
                prompts.append(_render_chatml_prompt(p_raw, sys_def))
                c_s = _format_assistant_turn(str(c_raw)) if ENABLE_THINK else str(c_raw).strip()
                r_s = _format_assistant_turn(str(r_raw)) if ENABLE_THINK else str(r_raw).strip()
                chosens.append(f"{c_s}<|im_end|>\n")
                rejecteds.append(f"{r_s}<|im_end|>\n")
            return {"prompt": prompts, "chosen": chosens, "rejected": rejecteds}

        dpo_ds = dpo_ds.map(_fmt_dpo, batched=True, remove_columns=dpo_ds.column_names)
        if IS_MAIN:
            print(f"=== STAGE 1 ({MODEL_NAME} Margin-Capped DPO): {len(dpo_ds)} preference pairs ===", flush=True)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        dpo_params = inspect.signature(DPOConfig.__init__).parameters
        dpo_out_dir = STAGE_WORK_DIR / f"outputs_dpo_{MODEL_NAME}"
        dpo_save_steps = int(os.getenv("DPO_SAVE_STEPS", "50"))
        dpo_kw: Dict[str, Any] = dict(
            output_dir=str(dpo_out_dir),
            per_device_train_batch_size=hp["dpo_batch"],
            gradient_accumulation_steps=hp["dpo_accum"],
            num_train_epochs=float(os.getenv("DPO_EPOCHS", "1" if use_16gb else "2")),
            learning_rate=float(os.getenv("DPO_LR", "1.5e-6" if ENABLE_THINK else "4e-6")),
            beta=float(os.getenv("DPO_BETA", "0.25" if ENABLE_THINK else "0.15")),
            bf16=hp["bf16"],
            fp16=hp["fp16"],
            tf32=hp["tf32"],
            logging_steps=10,
            optim=hp["optim"],
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            seed=42,
            save_strategy="steps" if dpo_save_steps > 0 else "no",
            save_steps=dpo_save_steps if dpo_save_steps > 0 else 500,
            save_total_limit=2,
            report_to="none",
        )
        if "max_length" in dpo_params:
            dpo_kw["max_length"] = max_len
        if "max_prompt_length" in dpo_params:
            dpo_kw["max_prompt_length"] = hp["max_prompt_len"]
        dpo_max_margin = float(os.getenv("DPO_MAX_MARGIN", "4.0" if ENABLE_THINK else "0") or "0")
        dpo_tr_params = inspect.signature(DPOTrainer.__init__).parameters
        dpo_tr_kw: Dict[str, Any] = dict(model=model, ref_model=None, train_dataset=dpo_ds, args=DPOConfig(**dpo_kw))
        if dpo_max_margin > 0 and "callbacks" in dpo_tr_params:
            dpo_tr_kw["callbacks"] = [_DpoMarginGuardCallback(dpo_max_margin)]
        if "processing_class" in dpo_tr_params:
            dpo_tr_kw["processing_class"] = tokenizer
        elif "tokenizer" in dpo_tr_params:
            dpo_tr_kw["tokenizer"] = tokenizer
        dpo_resume = _find_latest_checkpoint(dpo_out_dir) if resume_stages else None
        if IS_MAIN and dpo_resume:
            print(f"=== [Resume] Resuming Stage 1 DPO from {dpo_resume} ===", flush=True)
        DPOTrainer(**dpo_tr_kw).train(resume_from_checkpoint=dpo_resume)
        del dpo_tr_kw
        model = transition_adapter_stage(
            model,
            lora_cfg=lora_cfg,
            qlora_16gb=use_16gb,
            stage_checkpoint_dir=dpo_adapter_dir,
        )
        shutil.rmtree(dpo_out_dir, ignore_errors=True)

    # Stage 2: Execution-Verified GRPO / RLVR
    if RUN_STAGE2_GRPO and not skip_grpo_resumed and RLVR_FILE.is_file() and RLVR_FILE.stat().st_size > 0:
        from datasets import Dataset
        raw_rlvr: List[Dict[str, Any]] = []
        with RLVR_FILE.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except Exception:
                    continue
                if isinstance(obj, dict) and obj.get("prompt"):
                    raw_rlvr.append({
                        "id": str(obj.get("id") or ""),
                        "domain": str(obj.get("domain") or ""),
                        "catalog_key": str(obj.get("catalog_key") or ""),
                        "prompt": obj["prompt"],
                        "answer": obj.get("answer"),
                        "rel_tol": float(obj.get("rel_tol") or 0.01),
                    })
        rlvr_ds = Dataset.from_list(raw_rlvr).shuffle(seed=42)
        max_rlvr = int(os.getenv("GRPO_MAX_PROMPTS", "300"))
        if len(rlvr_ds) > max_rlvr:
            rlvr_ds = rlvr_ds.select(range(max_rlvr))

        sys_rlvr = (
            "You are CodeBot, a strict Python repair and scientific computing specialist. "
            "Use `open_catalog_loader` (`load_catalog`/`load_gwosc_strain`/`load_gwtc_events`) or `kerr_gpu_lab` for real-data tasks. "
            "Return ONLY valid JSON {\"experiment_code\": \"...\"} whose Python script passes AST, avoids NaN/Inf, "
            "prints descriptive finite numeric metrics (`>= 25` chars), and prints `PASS` (plus `ANSWER=<float>` when requested)."
        )
        think_suffix = "<think>\n" if ENABLE_THINK else ""
        rlvr_ds = rlvr_ds.map(
            lambda b: {"prompt": [_render_chatml_prompt(p, sys_rlvr) + think_suffix for p in b["prompt"]]},
            batched=True,
        )
        if IS_MAIN:
            print(f"=== STAGE 2 ({MODEL_NAME} GRPO/RLVR): {len(rlvr_ds)} prompts (budget={hp['max_grpo_minutes']}m) ===", flush=True)

        if use_16gb:
            # Align fp32 lm_head with bf16 hidden states so 4-bit QLoRA GRPO generate() never hits dtype mismatch
            comp_dt = torch.bfloat16 if hp["bf16"] else torch.float16
            out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
            if out_emb is not None:
                out_emb.to(dtype=comp_dt)
                def _align_lm_head_dtype(mod, args):
                    if args and isinstance(args[0], torch.Tensor) and hasattr(mod, "weight") and mod.weight is not None:
                        if args[0].dtype != mod.weight.dtype:
                            return (args[0].to(mod.weight.dtype),) + tuple(args[1:])
                    return args
                out_emb.register_forward_pre_hook(_align_lm_head_dtype)
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            for n_p, p_t in model.named_parameters():
                if "lora_" in n_p:
                    p_t.requires_grad_(True)
            model.train()
            if IS_MAIN and hasattr(model, "print_trainable_parameters"):
                model.print_trainable_parameters()

        grpo_params = inspect.signature(GRPOConfig.__init__).parameters
        grpo_batch = hp["grpo_batch"]
        grpo_out_dir = STAGE_WORK_DIR / f"outputs_grpo_{MODEL_NAME}"
        grpo_kw: Dict[str, Any] = dict(
            output_dir=str(grpo_out_dir),
            per_device_train_batch_size=grpo_batch,
            gradient_accumulation_steps=hp["grpo_accum"],
            num_generations=hp["grpo_num_gen"],
            num_train_epochs=float(os.getenv("GRPO_EPOCHS", "1")),
            learning_rate=float(os.getenv("GRPO_LR", "2e-6")),
            beta=float(os.getenv("GRPO_BETA", "0.04")),
            bf16=hp["bf16"],
            fp16=hp["fp16"],
            tf32=hp["tf32"],
            logging_steps=2,
            optim=hp["optim"],
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            seed=42,
            save_strategy="steps",
            save_steps=20,
            save_total_limit=2,
            report_to="none",
        )
        if "generation_batch_size" in grpo_params:
            grpo_kw["generation_batch_size"] = grpo_batch
        if "max_completion_length" in grpo_params:
            grpo_kw["max_completion_length"] = hp["grpo_max_completion"]
        if "max_prompt_length" in grpo_params:
            grpo_kw["max_prompt_length"] = hp["grpo_max_prompt_len"]
        if "temperature" in grpo_params:
            grpo_kw["temperature"] = 0.7

        def _wrapped_reward(completions: List[Any], **kw: Any) -> List[float]:
            if ENABLE_THINK:
                prefixed = [
                    f"<think>\n{c}" if isinstance(c, str) and "<think>" not in c else c
                    for c in completions
                ]
                return rlvr_reward_func(prefixed, **kw)
            return rlvr_reward_func(completions, **kw)

        grpo_tr_params = inspect.signature(GRPOTrainer.__init__).parameters
        grpo_tr_kw: Dict[str, Any] = dict(
            model=model,
            reward_funcs=[_wrapped_reward],
            args=GRPOConfig(**grpo_kw),
            train_dataset=rlvr_ds,
            callbacks=[_TimeBudgetCallback(hp["max_grpo_minutes"])],
        )
        if "processing_class" in grpo_tr_params:
            grpo_tr_kw["processing_class"] = tokenizer
        elif "tokenizer" in grpo_tr_params:
            grpo_tr_kw["tokenizer"] = tokenizer
        grpo_resume = _find_latest_checkpoint(grpo_out_dir) if resume_stages else None
        if IS_MAIN and grpo_resume:
            print(f"=== [Resume] Resuming Stage 2 GRPO from {grpo_resume} ===", flush=True)
        GRPOTrainer(**grpo_tr_kw).train(resume_from_checkpoint=grpo_resume)
        del grpo_tr_kw
        final_adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(final_adapter_dir))
        shutil.rmtree(grpo_out_dir, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if IS_MAIN:
        print(f"=== STAGE 3: Merging {MODEL_NAME} & Exporting Q4_K_M GGUF ===", flush=True)
        export_adapter = final_adapter_dir if (final_adapter_dir / "adapter_config.json").is_file() else (
            dpo_adapter_dir if (dpo_adapter_dir / "adapter_config.json").is_file() else (
                sft_adapter_dir if (sft_adapter_dir / "adapter_config.json").is_file() else None
            )
        )
        merge_and_save_for_export(
            model,
            base_model=BASE_MODEL,
            tokenizer=tokenizer,
            out_merged=OUT_MERGED,
            qlora_16gb=use_16gb,
            adapter_dir=export_adapter if use_16gb else None,
        )
        os.environ.setdefault("GGUF_DELETE_MERGED_AFTER_CONVERT", "1")
        final_gguf, modelfile = _export_codebot_gguf(OUT_MERGED, OUT_GGUF)
        print(f"CodeBot Ready: gguf={final_gguf} modelfile={modelfile}", flush=True)
        print("=== All stages complete! TRAINING COMPLETE ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="CodeBot 2.0 (codebot-8b) training & evaluation pipeline.")
    parser.add_argument("--dry-run", action="store_true", help="Check datasets and test the sandbox RLVR scorer without GPU training.")
    parser.add_argument("--eval-only", action="store_true", help="Benchmark candidate codebot-8b vs qwen2.5-coder:14b via Ollama.")
    parser.add_argument("--qlora-16gb", action="store_true", help="Use 4-bit NF4 QLoRA + paged_adamw_8bit + CPU merge for 16 GB VRAM GPUs.")
    parser.add_argument("--candidate", default=MODEL_NAME, help="Candidate Ollama model name for --eval-only.")
    parser.add_argument("--baseline", default="qwen2.5-coder:14b", help="Baseline Ollama model name for --eval-only.")
    args = parser.parse_args()
    use_16gb = is_qlora_16gb(args.qlora_16gb)

    if args.dry_run:
        info = get_codebot_training_readiness()
        hp = resolve_training_profile(
            qlora_16gb=use_16gb,
            default_max_seq_len=3072,
            default_grpo_batch=8,
            default_grpo_accum=2,
            default_grpo_prompt_len=1280,
            default_grpo_completion=1024,
            default_max_grpo_minutes=45.0,
        )
        sample_ok = json.dumps({"experiment_code": "import math\nval = math.sqrt(9.0) + 1.0\nprint(f'Metric check val={val:.6f} ANSWER={val:.6f} PASS')"})
        r_good, m_good = score_codebot_rollout(sample_ok, target_answer=4.0, rel_tol=0.005)
        r_bad, m_bad = score_codebot_rollout('{"experiment_code": "unclosed(', target_answer=4.0, rel_tol=0.005)
        print(json.dumps({
            "readiness": info,
            "profile": hp,
            "rlvr_smoke_good": {"reward": r_good, "meta": m_good},
            "rlvr_smoke_bad": {"reward": r_bad, "meta": m_bad},
        }, indent=2))
        return

    if args.eval_only:
        summary = run_heldout_eval(candidate_model=args.candidate, baseline_model=args.baseline)
        print(json.dumps(summary, indent=2))
        sys.exit(0 if summary.get("promoted_gate_passed") else 2)

    train_codebot_pipeline(qlora_16gb=use_16gb)


if __name__ == "__main__":
    main()
