"""Four-Stage ScienceBot Mk4-8B (`Qwen/Qwen3-8B`) Trainer:
  Stage 0: Clean Scar-Free <think> + Dynamic Sectionizer SFT Warmup (`mk4_8b_sft.jsonl`)
  Stage 1: Hard-Negative Scientific & Methodological DPO (`mk4_8b_method_dpo.jsonl`)
  Stage 2: Ground-Truth Execution-Verified GRPO / RLVR (`mk4_grpo_rlvr_prompts.jsonl`)
  Stage 3: LoRA Merge + Q4_K_M GGUF + Qwen3 <think> Modelfile + Lossless bf16 Safetensors Upload

Run on 1x A100 80GB or 1x H100 80GB:
    pip install -U transformers peft trl datasets accelerate sentencepiece protobuf huggingface_hub scipy
    HF_REPO=lamonster87/sciencebot-8b-gguf MODEL_NAME=sciencebot-mk4-8b BASE_MODEL=Qwen/Qwen3-8B \
        python3 -u train_mk4_grpo_rlvr.py
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from qlora_profile import (
    default_stage_work_dir,
    ensure_single_gpu_dist_shims,
    is_qlora_16gb,
    load_model_for_training,
    merge_and_save_for_export,
    resolve_training_profile,
    transition_adapter_stage,
)

MODEL_NAME = os.getenv("MODEL_NAME", "sciencebot-mk4-8b")
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen3-8B")
BASE_GGUF_FILE = os.getenv("BASE_GGUF_FILE", "").strip()
BASE_SUBFOLDER = os.getenv("BASE_SUBFOLDER", "").strip()
TOKENIZER_MODEL = os.getenv("TOKENIZER_MODEL", BASE_MODEL)
os.environ.setdefault("MODEL_NAME", MODEL_NAME)
os.environ.setdefault("HF_REPO_ID", "lamonster87/sciencebot-8b-gguf")
os.environ.setdefault("HF_REPO", os.environ["HF_REPO_ID"])
DATA_DIR = Path(os.getenv("DATA_DIR", "."))
STAGE_WORK_DIR = default_stage_work_dir("sci_work")

SFT_FILE = os.getenv("SFT_FILE", str(DATA_DIR / "mk4_8b_sft.jsonl"))
DPO_FILE = os.getenv("DPO_FILE", str(DATA_DIR / "mk4_8b_method_dpo.jsonl"))
RLVR_FILE = os.getenv("RLVR_FILE", str(DATA_DIR / "mk4_grpo_rlvr_prompts.jsonl"))
OUT_MERGED = os.getenv("OUT_MERGED", str(STAGE_WORK_DIR / f"{MODEL_NAME}-merged"))
OUT_GGUF = os.getenv("OUT_GGUF", str(STAGE_WORK_DIR / f"{MODEL_NAME}-gguf"))

RUN_STAGE0_SFT = os.getenv("RUN_STAGE0_SFT", "1") == "1"
RUN_STAGE1_DPO = os.getenv("RUN_STAGE1_DPO", "1") == "1"
RUN_STAGE2_GRPO = os.getenv("RUN_STAGE2_GRPO", "1") == "1"
LOCAL_RANK = int(os.getenv("LOCAL_RANK", "0"))
IS_MAIN = LOCAL_RANK == 0


def _extract_json_dict(text: str) -> Optional[Dict[str, Any]]:
    s = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S | re.I).strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(s[i : j + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _run_code_sandbox(code: str, timeout_s: float = 12.0) -> tuple[bool, str]:
    if not code or len(code.strip()) < 12:
        return False, ""
    banned = ("subprocess", "socket", "urllib", "requests", "shutil.rmtree", "os.system")
    if any(b in code for b in banned):
        return False, "banned_import"
    hive_dir = str(Path(__file__).resolve().parent)
    preamble = (
        "import sys as _mw_sys\n"
        f"if {hive_dir!r} not in _mw_sys.path:\n"
        f"    _mw_sys.path.insert(0, {hive_dir!r})\n"
        "try:\n"
        "    from open_catalog_loader import load_catalog, load_gwosc_strain, load_gwtc_events\n"
        "except Exception:\n"
        "    pass\n"
    )
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(preamble + "\n" + code)
            tmp_path = tf.name
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return proc.returncode == 0, out
    except Exception as exc:
        return False, str(exc)[:200]
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


def _score_single_rollout(
    completion_text: str,
    target: Optional[float],
    rel_tol: Optional[float],
    abs_tol: Optional[float],
    catalog_key: str = "",
) -> float:
    """
    Anti-Hack Verifiable Reward (`RLVR`):
      +1.00 : Clean <think>, valid JSON, no guessed-bound asserts, no dummy `PASS=False`,
              real computation in Python, AND either `ANSWER=<float>` matches hidden `target`
              OR (when `target is None`) real-catalog/Kerr code loads real local data and prints
              structured finite metrics + `PASS`!
      +0.12 : Valid <think> + JSON + clean Python execution, but wrong numerical `ANSWER` (keeps syntax alive early).
      -0.45 : Dummy-PASS hack (`PASS = False`), placeholder/zero-null cheat, or hardcoded literal answer.
       0.00 : Malformed JSON / missing <think> / Python crash.
    """
    txt = str(completion_text or "")
    tm = re.search(r"<think>(.*?)</think>", txt, flags=re.S | re.I)
    if not tm:
        return 0.0
    think_words = len(tm.group(1).split())
    if think_words < 8 or think_words > 520:
        return 0.0
    length_bonus = 1.0 if think_words <= 260 else 0.78

    obj = _extract_json_dict(txt)
    code = str(obj.get("experiment_code") or "").strip() if obj else ""
    if not code and target is None:
        m_py = re.search(r"```python\s*(.*?)```", txt, flags=re.S | re.I)
        if m_py:
            code = m_py.group(1).strip()
            length_bonus *= 0.85
    if not code:
        return 0.0

    # Penalize placeholder / zero-null cheats
    code_low = code.lower()
    if "# placeholder" in code_low or "ttest_ind(" in code_low and "np.zeros(" in code_low:
        return -0.45

    # Penalize guessed numeric bounds inside assert statements (e.g., `assert 2.5 < T < 3.1`)
    for ln in code.splitlines():
        s_ln = ln.strip()
        if s_ln.startswith("assert "):
            non_zero_floats = [
                float(x) for x in re.findall(r"[-+]?\d+\.\d+", s_ln)
                if abs(float(x)) > 1e-5
            ]
            if non_zero_floats and re.search(r"[<>]", s_ln):
                return -0.35

    if target is None:
        # Real-catalog / lateral / Kerr RLVR mission: must use real local loader or physics lab
        uses_real_loader = any(
            tok in code
            for tok in (
                "load_catalog",
                "load_gwosc_strain",
                "load_gwtc_events",
                "open_catalog_loader",
                "kerr_gpu_lab",
                "open_catalogs",
                "gwosc_strain",
            )
        )
        if not uses_real_loader:
            return -0.40
        if catalog_key and catalog_key not in code and "load_gwosc_strain" not in code and "kerr_gpu_lab" not in code:
            return -0.25

    ok, out = _run_code_sandbox(code, timeout_s=12.0 if target is None else 7.0)
    if not ok:
        return 0.0
    out_low = out.lower()
    if "pass = false" in out_low or "result: fail" in out_low or re.search(r"(?:=|:|\s)nan\b", out_low):
        return -0.45

    if target is None:
        has_pass = bool(re.search(r"\bPASS\b", out))
        has_metric = bool(
            re.search(r"(?:SEC1_OUT|holdout|p_perm|VERDICT|ANSWER|rho|spearman|r\s*=)", out, flags=re.I)
            and re.search(r"[-+]?\d+\.\d+", out)
        )
        if has_pass and has_metric:
            return length_bonus
        if has_pass:
            return 0.30
        return 0.10

    m = re.search(r"ANSWER\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", out)
    if not m:
        return 0.05
    try:
        val = float(m.group(1))
        if not math.isfinite(val):
            return -0.25
    except Exception:
        return 0.0

    # Forbid literal answer hardcoding with zero math operators in code
    has_math_ops = any(op in code for op in ("*", "/", "**", "np.", "math.", "scipy", "integrate", "sum("))
    if not has_math_ops:
        return -0.45

    rt_val = 0.015 if rel_tol is None else float(rel_tol)
    at_val = 1e-6 if abs_tol is None else float(abs_tol)
    tol = max(at_val, rt_val * abs(float(target)))
    if abs(val - float(target)) <= tol:
        return length_bonus
    return 0.12


def rlvr_reward_func(
    completions: List[Any],
    target: Optional[List[Any]] = None,
    rel_tol: Optional[List[Any]] = None,
    abs_tol: Optional[List[Any]] = None,
    catalog_key: Optional[List[Any]] = None,
    **kwargs: Any,
) -> List[float]:
    texts: List[str] = []
    for comp in completions:
        if isinstance(comp, list) and comp and isinstance(comp[0], dict):
            texts.append(str(comp[0].get("content") or ""))
        else:
            texts.append(str(comp or ""))
    n = len(texts)
    targets = list(target) if target is not None else [None] * n
    rel_tols = list(rel_tol) if rel_tol is not None else [0.015] * n
    abs_tols = list(abs_tol) if abs_tol is not None else [1e-6] * n
    cat_keys = list(catalog_key) if catalog_key is not None else [""] * n
    with ThreadPoolExecutor(max_workers=min(8, max(1, n))) as pool:
        futs = [
            pool.submit(
                _score_single_rollout,
                t_txt,
                (None if tgt is None else float(tgt)),
                (0.015 if rt is None else float(rt)),
                (1e-6 if at is None else float(at)),
                ("" if ck is None else str(ck)),
            )
            for t_txt, tgt, rt, at, ck in zip(texts, targets, rel_tols, abs_tols, cat_keys)
        ]
        return [f.result() for f in futs]


def _count_jsonl_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        return sum(1 for ln in f if ln.strip())


def train_pipeline(*, qlora_16gb: bool = False) -> None:
    import gc
    import torch
    ensure_single_gpu_dist_shims()
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
    from train_qwen3_4b_ddp import _export_gguf, _format_assistant_turn, _render_qwen3_dpo_prompt, _render_qwen3_sft

    use_16gb = is_qlora_16gb(qlora_16gb)
    hp = resolve_training_profile(
        qlora_16gb=use_16gb,
        default_max_seq_len=4096,
        default_grpo_batch=16,
        default_grpo_accum=1,
        default_grpo_prompt_len=1024,
        default_grpo_completion=1024,
        default_max_grpo_minutes=42.0,
    )

    class _TimeBudgetCallback(TrainerCallback):
        """Gracefully stop GRPO before prepaid GPU runway expires so Stage 3 GGUF/HF upload always finishes."""
        def __init__(self, max_minutes: float) -> None:
            import time as _t
            self.deadline = (_t.time() + max_minutes * 60.0) if max_minutes > 0 else float("inf")

        def on_step_end(self, args, state, control, **kwargs):
            import time as _t
            if _t.time() >= self.deadline:
                if IS_MAIN:
                    print(f"=== [BudgetGuard] Reached MAX_GRPO_MINUTES; stopping GRPO cleanly at step {state.global_step} ===", flush=True)
                control.should_training_stop = True
            return control

    if torch.cuda.is_available():
        torch.cuda.set_device(LOCAL_RANK)

    tok_src = TOKENIZER_MODEL if (BASE_GGUF_FILE or BASE_SUBFOLDER) else BASE_MODEL
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    extra_kw: Dict[str, Any] = {}
    if BASE_GGUF_FILE:
        extra_kw["gguf_file"] = BASE_GGUF_FILE
    if BASE_SUBFOLDER:
        extra_kw["subfolder"] = BASE_SUBFOLDER

    if IS_MAIN:
        print(f"=== Loading ScienceBot Base ({BASE_MODEL} | gguf={BASE_GGUF_FILE or '-'}) -> {MODEL_NAME} | profile={json.dumps(hp)} ===", flush=True)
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
    skip_sft_resumed = resume_stages and (sft_adapter_dir / "adapter_config.json").is_file()
    skip_dpo_resumed = resume_stages and (dpo_adapter_dir / "adapter_config.json").is_file()
    init_adapter: Optional[Path] = None
    if skip_dpo_resumed:
        init_adapter = dpo_adapter_dir
        skip_sft_resumed = True
    elif skip_sft_resumed:
        init_adapter = sft_adapter_dir
    if IS_MAIN and init_adapter is not None:
        print(f"=== [Resume] Found completed stage adapter: {init_adapter} (skip_sft={skip_sft_resumed}, skip_dpo={skip_dpo_resumed}) ===", flush=True)

    model = load_model_for_training(
        BASE_MODEL,
        local_rank=LOCAL_RANK,
        lora_cfg=lora_cfg,
        qlora_16gb=use_16gb,
        extra_model_kwargs=extra_kw,
        init_adapter_dir=init_adapter,
    )

    def _maybe_upload_adapter(stage_tag: str, adapter_path: Path) -> None:
        if not IS_MAIN or os.getenv("UPLOAD_STAGE_ADAPTERS", "0") != "1":
            return
        hf_tok = os.getenv("HF_TOKEN", "").strip()
        hf_repo = os.getenv("HF_REPO_ID", os.getenv("HF_REPO", "")).strip()
        if not (hf_tok and hf_repo and adapter_path.is_dir()):
            return
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=hf_tok)
            api.create_repo(repo_id=hf_repo, repo_type="model", exist_ok=True)
            api.upload_folder(
                folder_path=str(adapter_path),
                path_in_repo=f"checkpoints/{MODEL_NAME}-{stage_tag}-lora",
                repo_id=hf_repo,
                repo_type="model",
            )
            print(f"=== [Checkpoint] Uploaded {stage_tag} LoRA adapter to {hf_repo} ===", flush=True)
        except Exception as exc:
            print(f"[WARN] Could not upload {stage_tag} adapter: {exc}", flush=True)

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

    # Stage 0: Clean Scar-Free <think> + Sectionizer SFT Warmup
    if RUN_STAGE0_SFT and not skip_sft_resumed and Path(SFT_FILE).exists() and Path(SFT_FILE).stat().st_size > 0:
        sft_ds = load_dataset("json", data_files=SFT_FILE, split="train")
        sft_ds = sft_ds.map(
            lambda b: {"text": [_render_qwen3_sft(m) for m in b["messages"]]},
            batched=True,
            remove_columns=sft_ds.column_names,
        )
        use_packing = os.getenv("SFT_PACKING", "1").strip().lower() not in ("0", "false", "no")
        sft_epochs = float(os.getenv("SFT_EPOCHS", "1" if use_16gb else "2"))
        sft_save_steps = int(os.getenv("SFT_SAVE_STEPS", "200"))
        if IS_MAIN:
            print(f"=== STAGE 0: Clean Qwen3-8B SFT Warmup ({len(sft_ds)} examples | epochs={sft_epochs} | packing={use_packing}) ===", flush=True)
        sft_params = inspect.signature(SFTConfig.__init__).parameters
        max_len = hp["max_seq_len"]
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
        sft_tr_params = inspect.signature(SFTTrainer.__init__).parameters
        sft_tr_kw: Dict[str, Any] = dict(model=model, train_dataset=sft_ds, args=SFTConfig(**sft_kw))
        if "processing_class" in sft_tr_params:
            sft_tr_kw["processing_class"] = tokenizer
        elif "tokenizer" in sft_tr_params:
            sft_tr_kw["tokenizer"] = tokenizer
        if "dataset_text_field" in sft_tr_params:
            sft_tr_kw["dataset_text_field"] = "text"
        if "max_seq_length" in sft_tr_params:
            sft_tr_kw["max_seq_length"] = max_len
        resume_ckpt = _find_latest_checkpoint(sft_out_dir) if resume_stages else None
        if IS_MAIN and resume_ckpt:
            print(f"=== [Resume] Resuming Stage 0 SFT from {resume_ckpt} ===", flush=True)
        SFTTrainer(**sft_tr_kw).train(resume_from_checkpoint=resume_ckpt)
        del sft_tr_kw
        model = transition_adapter_stage(
            model,
            lora_cfg=lora_cfg,
            qlora_16gb=use_16gb,
            stage_checkpoint_dir=sft_adapter_dir,
        )
        shutil.rmtree(sft_out_dir, ignore_errors=True)
        _maybe_upload_adapter("sft", sft_adapter_dir)

    # Stage 1: Hard-Negative Scientific & Methodological DPO
    if RUN_STAGE1_DPO and not skip_dpo_resumed and Path(DPO_FILE).exists() and Path(DPO_FILE).stat().st_size > 0:
        dpo_ds = load_dataset("json", data_files=DPO_FILE, split="train")

        def _fmt_dpo(batch: Dict[str, List[Any]]) -> Dict[str, List[str]]:
            prompts, chosens, rejecteds = [], [], []
            for p_raw, c_raw, r_raw in zip(batch["prompt"], batch["chosen"], batch["rejected"]):
                prompts.append(_render_qwen3_dpo_prompt(p_raw))
                chosens.append(f"{_format_assistant_turn(str(c_raw))}<|im_end|>\n")
                rejecteds.append(f"{_format_assistant_turn(str(r_raw))}<|im_end|>\n")
            return {"prompt": prompts, "chosen": chosens, "rejected": rejecteds}

        dpo_ds = dpo_ds.map(_fmt_dpo, batched=True, remove_columns=dpo_ds.column_names)
        if IS_MAIN:
            print(f"=== STAGE 1: Hard-Negative Methodological DPO ({len(dpo_ds)} pairs) ===", flush=True)

        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        dpo_params = inspect.signature(DPOConfig.__init__).parameters
        dpo_out_dir = STAGE_WORK_DIR / f"outputs_dpo_{MODEL_NAME}"
        dpo_save_steps = int(os.getenv("DPO_SAVE_STEPS", "50"))
        dpo_kw: Dict[str, Any] = dict(
            output_dir=str(dpo_out_dir),
            per_device_train_batch_size=hp["dpo_batch"],
            gradient_accumulation_steps=hp["dpo_accum"],
            num_train_epochs=float(os.getenv("DPO_EPOCHS", "1")),
            learning_rate=float(os.getenv("DPO_LR", "3e-6")),
            beta=float(os.getenv("DPO_BETA", "0.15")),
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
            dpo_kw["max_length"] = hp["max_seq_len"]
        if "max_prompt_length" in dpo_params:
            dpo_kw["max_prompt_length"] = hp["max_prompt_len"]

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

        dpo_max_margin = float(os.getenv("DPO_MAX_MARGIN", "0") or "0")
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
        _maybe_upload_adapter("dpo", dpo_adapter_dir)

    # Stage 2: Ground-Truth Execution-Verified GRPO / RLVR
    if RUN_STAGE2_GRPO and Path(RLVR_FILE).exists() and Path(RLVR_FILE).stat().st_size > 0:
        rlvr_ds = load_dataset("json", data_files=RLVR_FILE, split="train")
        rlvr_ds = rlvr_ds.shuffle(seed=42)
        max_rlvr = int(os.getenv("GRPO_MAX_PROMPTS", "320"))
        if len(rlvr_ds) > max_rlvr:
            rlvr_ds = rlvr_ds.select(range(max_rlvr))

        _DEFAULT_RLVR_SYS = (
            "You are ScienceBot Experimental Physicist. Inside <think> (<160 words), plan exact real-data loading "
            "and statistical validation. Then output ONLY valid JSON with keys: "
            '"variables_and_assumptions", "math_derivation", "experiment_code", "error_and_verdict", "workup_and_next_step". '
            "In `experiment_code`, load real local data via `open_catalog_loader` (`load_catalog`/`load_gwosc_strain`/`load_gwtc_events`), "
            "assert ONLY `np.isfinite(...)`, and print structured metrics and `PASS`."
        )

        def _fmt_rlvr(batch: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
            out_prompts: List[str] = []
            for p in batch["prompt"]:
                if isinstance(p, str) and not p.strip().startswith("You are "):
                    p_obj = [{"role": "system", "content": _DEFAULT_RLVR_SYS}, {"role": "user", "content": p}]
                    out_prompts.append(_render_qwen3_dpo_prompt(p_obj) + "<think>\n")
                else:
                    out_prompts.append(_render_qwen3_dpo_prompt(p) + "<think>\n")
            return {"prompt": out_prompts}

        rlvr_ds = rlvr_ds.map(_fmt_rlvr, batched=True)
        grpo_out_dir = str(STAGE_WORK_DIR / f"outputs_grpo_{MODEL_NAME}")
        if IS_MAIN:
            print(f"=== STAGE 2: Execution-Verified GRPO / RLVR ({len(rlvr_ds)} ground-truth prompts -> {grpo_out_dir}) ===", flush=True)

        if use_16gb:
            # prepare_model_for_kbit_training leaves lm_head in fp32 while generate() passes bf16 hidden states.
            # Align lm_head weight & input dtype cleanly so GRPO generation never hits Float/BFloat16 mismatch.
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
        num_gen = hp["grpo_num_gen"]
        grpo_batch = hp["grpo_batch"]
        grpo_accum = hp["grpo_accum"]
        max_grpo_min = hp["max_grpo_minutes"]
        grpo_kw: Dict[str, Any] = dict(
            output_dir=grpo_out_dir,
            per_device_train_batch_size=grpo_batch,
            gradient_accumulation_steps=grpo_accum,
            num_generations=num_gen,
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
            prefixed = [
                f"<think>\n{c}" if isinstance(c, str) and "<think>" not in c else c
                for c in completions
            ]
            return rlvr_reward_func(prefixed, **kw)

        grpo_tr_params = inspect.signature(GRPOTrainer.__init__).parameters
        grpo_tr_kw: Dict[str, Any] = dict(
            model=model,
            reward_funcs=[_wrapped_reward],
            args=GRPOConfig(**grpo_kw),
            train_dataset=rlvr_ds,
            callbacks=[_TimeBudgetCallback(max_grpo_min)],
        )
        if "processing_class" in grpo_tr_params:
            grpo_tr_kw["processing_class"] = tokenizer
        elif "tokenizer" in grpo_tr_params:
            grpo_tr_kw["tokenizer"] = tokenizer
        grpo_resume = _find_latest_checkpoint(Path(grpo_out_dir)) if resume_stages else None
        if IS_MAIN and grpo_resume:
            print(f"=== [Resume] Resuming Stage 2 GRPO from {grpo_resume} ===", flush=True)
        GRPOTrainer(**grpo_tr_kw).train(resume_from_checkpoint=grpo_resume)
        del grpo_tr_kw
        final_adapter_dir = STAGE_WORK_DIR / f"adapter_final_{MODEL_NAME}"
        final_adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(final_adapter_dir))
        _maybe_upload_adapter("final", final_adapter_dir)
        shutil.rmtree(grpo_out_dir, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if IS_MAIN:
        print(f"=== STAGE 3: Merging {MODEL_NAME} LoRA & Exporting Q4_K_M GGUF + bf16 Safetensors ===", flush=True)
        merged_dir = Path(OUT_MERGED)
        merge_and_save_for_export(
            model,
            base_model=BASE_MODEL,
            tokenizer=tokenizer,
            out_merged=merged_dir,
            qlora_16gb=use_16gb,
            extra_model_kwargs=extra_kw,
            adapter_dir=(STAGE_WORK_DIR / f"adapter_final_{MODEL_NAME}") if use_16gb else None,
        )
        if use_16gb:
            os.environ.setdefault("GGUF_DELETE_MERGED_AFTER_CONVERT", "1")
        _export_gguf(merged_dir, Path(OUT_GGUF))


def main() -> None:
    parser = argparse.ArgumentParser(description="ScienceBot 8B (Mk4/Mk5/Mk6) 4-stage trainer.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect datasets and profile settings without GPU training.")
    parser.add_argument("--qlora-16gb", action="store_true", help="Use 4-bit NF4 QLoRA + paged_adamw_8bit + CPU merge for 16 GB VRAM GPUs.")
    args = parser.parse_args()
    use_16gb = is_qlora_16gb(args.qlora_16gb)

    if args.dry_run:
        hp = resolve_training_profile(
            qlora_16gb=use_16gb,
            default_max_seq_len=4096,
            default_grpo_batch=16,
            default_grpo_accum=1,
            default_grpo_prompt_len=1024,
            default_grpo_completion=1024,
            default_max_grpo_minutes=42.0,
        )
        print(json.dumps({
            "model_name": MODEL_NAME,
            "base_model": BASE_MODEL,
            "datasets": {
                "sft_file": SFT_FILE,
                "sft_rows": _count_jsonl_rows(Path(SFT_FILE)),
                "dpo_file": DPO_FILE,
                "dpo_rows": _count_jsonl_rows(Path(DPO_FILE)),
                "rlvr_file": RLVR_FILE,
                "rlvr_rows": _count_jsonl_rows(Path(RLVR_FILE)),
            },
            "out_merged": OUT_MERGED,
            "out_gguf": OUT_GGUF,
            "profile": hp,
        }, indent=2))
        return

    train_pipeline(qlora_16gb=use_16gb)


if __name__ == "__main__":
    main()
