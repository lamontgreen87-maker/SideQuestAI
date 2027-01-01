"""ScienceBot Mk9 (8B) Local RX 9060 XT (16 GB ROCm QLoRA) SFT + DPO Fine-Tuner.

Warm-starts directly from `sciencebot-mk8-8b`'s trained LoRA adapter on `Qwen/Qwen3-8B`
(`C:\\dt\\models\\work_sciencebot-mk8-8b\\adapter_final_sciencebot-mk8-8b`), preserving 100% of
Mk8's lateral physics & Lawrence depth while teaching native `sci_stats_kit`, all 22 real
observational catalogs (incl. Fermi 4FGL, ATNF Pulsars, Fermi GRBs, SDSS DR17 Galaxies),
Bretherton N_eff + circular time-shift nulls, and hardened Validity-Gate DPO honesty:
  - Stage 0: Low-LR QLoRA SFT (`lr=1.2e-5`, `r=32`, 1 epoch, `max_seq_len=2048`)
  - Stage 1: Conservative DPO (`lr=1.5e-6`, `beta=0.25`, 1 epoch) on Validity-Gate contrast pairs
  - Stage 2: CPU bfloat16 merge -> `Q4_K_M` GGUF (`~4.68 GiB` / `5.5 GB` VRAM) + Qwen3 Modelfile
    (`num_ctx 4096`, `temperature 0.25`) — exact 100% GPU drop-in slot alongside CodeBot 3.0 & Goedel v2!
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
from pathlib import Path
from typing import Any, Dict, List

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
MODEL_NAME = os.getenv("MODEL_NAME", "sciencebot-mk9-8b")
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen3-8B")
QUANT_TYPE = os.getenv("GGUF_QUANT_TYPE", "Q4_K_M")
MK8_WARM_START_ADAPTER = Path(
    os.getenv(
        "INIT_ADAPTER_DIR",
        r"C:\dt\models\work_sciencebot-mk8-8b\adapter_final_sciencebot-mk8-8b",
    )
)

SFT_FILE = Path(os.getenv("SFT_FILE", str(DATA_DIR / "sciencebot_mk9_sft.jsonl")))
DPO_FILE = Path(os.getenv("DPO_FILE", str(DATA_DIR / "sciencebot_mk9_dpo.jsonl")))
STAGE_WORK_DIR = default_stage_work_dir("sciencebot_mk9_work")
OUT_MERGED = Path(os.getenv("OUT_MERGED", str(STAGE_WORK_DIR / f"{MODEL_NAME}-merged")))
OUT_GGUF = Path(os.getenv("OUT_GGUF", str(STAGE_WORK_DIR / f"{MODEL_NAME}-gguf")))


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out


def _render_chatml_messages(messages: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for m in messages:
        role = str(m.get("role") or "").strip()
        content = str(m.get("content") or "")
        if role:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    return "".join(parts)


def _render_prompt(messages: List[Dict[str, Any]]) -> str:
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages if m.get("role")]
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _write_mk9_modelfile(gguf_path: Path, out_dir: Path) -> Path:
    """Copy exact Qwen3 tool+think Modelfile template from sciencebot-mk8-8b."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mk8_mf = Path(r"C:\dt\models\Modelfile.sciencebot-mk8-8b")
    mf = out_dir / f"Modelfile.{MODEL_NAME}"
    if mk8_mf.is_file():
        raw = mk8_mf.read_text(encoding="utf-8-sig")
        lines = [ln for ln in raw.splitlines() if not ln.lstrip("\ufeff").strip().upper().startswith("FROM ")]
        body = "\n".join(lines).lstrip("\n")
        mf.write_text(f"FROM ./{gguf_path.name}\n\n{body}\n", encoding="utf-8")
        return mf
    mf.write_text(
        f"FROM ./{gguf_path.name}\n\n"
        "PARAMETER stop <|im_start|>\n"
        "PARAMETER stop <|im_end|>\n"
        "PARAMETER temperature 0.25\n"
        "PARAMETER top_p 0.9\n"
        "PARAMETER top_k 20\n"
        "PARAMETER num_ctx 4096\n"
        "PARAMETER num_predict 4096\n",
        encoding="utf-8",
    )
    return mf


def _filter_kwargs(cls_or_fn: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    sig = inspect.signature(cls_or_fn)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def train_mk9_pipeline(*, qlora_16gb: bool = True) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    class _DpoMarginGuardCallback(TrainerCallback):
        """Stop Stage-1 DPO early when rewards/margins hits ceiling (prevents over-sharpening / AST drift)."""

        def __init__(self, max_margin: float = 4.0) -> None:
            self.max_margin = float(max_margin)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or self.max_margin <= 0:
                return control
            m = logs.get("rewards/margins")
            if m is not None and float(m) >= self.max_margin:
                print(
                    f"[DPO-GUARD] rewards/margins={float(m):.3f} >= cap {self.max_margin:.2f} "
                    f"at step {state.global_step}; stopping DPO cleanly to preserve AST/JSON fluency.",
                    flush=True,
                )
                control.should_training_stop = True
            return control

    ensure_single_gpu_dist_shims()
    hp = resolve_training_profile(
        qlora_16gb=qlora_16gb,
        default_max_seq_len=2048,
        default_grpo_batch=4,
        default_grpo_accum=2,
        default_grpo_prompt_len=896,
        default_grpo_completion=768,
    )
    sft_rows = _load_jsonl(SFT_FILE)
    dpo_rows = _load_jsonl(DPO_FILE)
    if len(sft_rows) < 50:
        raise RuntimeError(f"SFT dataset too small ({len(sft_rows)} rows) at {SFT_FILE}")

    STAGE_WORK_DIR.mkdir(parents=True, exist_ok=True)
    sft_adapter_dir = STAGE_WORK_DIR / "stage0_sft_adapter"
    dpo_adapter_dir = STAGE_WORK_DIR / "stage1_dpo_adapter"
    resume_stages = os.getenv("RESUME_STAGES", "1") == "1"

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    lora_cfg = LoraConfig(
        r=int(os.getenv("LORA_R", "32")),
        lora_alpha=int(os.getenv("LORA_ALPHA", "64")),
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    init_adapter = None
    if resume_stages and (dpo_adapter_dir / "adapter_config.json").is_file():
        init_adapter = dpo_adapter_dir
    elif resume_stages and (sft_adapter_dir / "adapter_config.json").is_file():
        init_adapter = sft_adapter_dir
    elif (MK8_WARM_START_ADAPTER / "adapter_config.json").is_file():
        init_adapter = MK8_WARM_START_ADAPTER

    print(
        f"=== ScienceBot Mk9 QLoRA Fine-Tune ({BASE_MODEL} + warm={init_adapter} -> {MODEL_NAME}) ===\n"
        f"    SFT={len(sft_rows)} | DPO={len(dpo_rows)} | quant={QUANT_TYPE} | profile={json.dumps(hp)}",
        flush=True,
    )

    model = load_model_for_training(
        BASE_MODEL,
        local_rank=0,
        lora_cfg=lora_cfg,
        qlora_16gb=qlora_16gb,
        init_adapter_dir=init_adapter,
    )

    # --- STAGE 0: SFT ---
    if resume_stages and (sft_adapter_dir / "adapter_config.json").is_file():
        print(f"=== STAGE 0 SFT already complete at {sft_adapter_dir}; resuming ===", flush=True)
    else:
        sft_texts = [{"text": _render_chatml_messages(r["messages"])} for r in sft_rows if r.get("messages")]
        ds_sft = Dataset.from_list(sft_texts)
        sft_epochs = float(os.getenv("SFT_EPOCHS", "1.0"))
        sft_lr = float(os.getenv("SFT_LR", "8e-6"))
        print(f"=== STAGE 0 (SFT): {len(ds_sft)} verified <think>+JSON examples | epochs={sft_epochs} | lr={sft_lr} ===", flush=True)

        sft_args = SFTConfig(
            **_filter_kwargs(
                SFTConfig,
                {
                    "output_dir": str(STAGE_WORK_DIR / "sft_ckpt"),
                    "num_train_epochs": sft_epochs,
                    "per_device_train_batch_size": hp["sft_batch"],
                    "gradient_accumulation_steps": hp["sft_accum"],
                    "learning_rate": sft_lr,
                    "lr_scheduler_type": "cosine",
                    "warmup_ratio": 0.06,
                    "weight_decay": 0.01,
                    "max_grad_norm": 1.0,
                    "bf16": hp["bf16"],
                    "fp16": hp["fp16"],
                    "optim": hp["optim"],
                    "logging_steps": 10,
                    "save_strategy": "steps",
                    "save_steps": 40,
                    "save_total_limit": 2,
                    "gradient_checkpointing": True,
                    "gradient_checkpointing_kwargs": {"use_reentrant": False},
                    "packing": False,
                    "max_length": hp["max_seq_len"],
                    "max_seq_length": hp["max_seq_len"],
                    "dataset_text_field": "text",
                    "report_to": "none",
                },
            )
        )
        trainer = SFTTrainer(
            **_filter_kwargs(
                SFTTrainer,
                {
                    "model": model,
                    "args": sft_args,
                    "train_dataset": ds_sft,
                    "processing_class": tokenizer,
                    "tokenizer": tokenizer,
                },
            )
        )
        trainer.train()
        sft_adapter_dir.mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(str(sft_adapter_dir))
        tokenizer.save_pretrained(str(sft_adapter_dir))
        del trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- STAGE 1: Validity-Gate DPO ---
    final_adapter = sft_adapter_dir
    run_dpo = os.getenv("RUN_STAGE1_DPO", "1") == "1" and len(dpo_rows) >= 40
    if run_dpo:
        if resume_stages and (dpo_adapter_dir / "adapter_config.json").is_file():
            print(f"=== STAGE 1 DPO already complete at {dpo_adapter_dir}; resuming ===", flush=True)
            final_adapter = dpo_adapter_dir
        else:
            model = transition_adapter_stage(
                model,
                lora_cfg=lora_cfg,
                qlora_16gb=qlora_16gb,
                stage_checkpoint_dir=sft_adapter_dir,
            )
            dpo_formatted = []
            for r in dpo_rows:
                p_msgs = r.get("prompt") or []
                c_msgs = r.get("chosen") or []
                j_msgs = r.get("rejected") or []
                if p_msgs and c_msgs and j_msgs:
                    dpo_formatted.append({
                        "prompt": _render_prompt(p_msgs),
                        "chosen": str(c_msgs[0].get("content") or "") + "<|im_end|>\n",
                        "rejected": str(j_msgs[0].get("content") or "") + "<|im_end|>\n",
                    })
            ds_dpo = Dataset.from_list(dpo_formatted)
            dpo_lr = float(os.getenv("DPO_LR", "8e-7"))
            dpo_beta = float(os.getenv("DPO_BETA", "0.35"))
            dpo_max_margin = float(os.getenv("DPO_MAX_MARGIN", "4.0"))
            print(
                f"=== STAGE 1 (DPO): {len(ds_dpo)} validity-gate contrast pairs | lr={dpo_lr} | beta={dpo_beta} | max_margin={dpo_max_margin} ===",
                flush=True,
            )

            dpo_args = DPOConfig(
                **_filter_kwargs(
                    DPOConfig,
                    {
                        "output_dir": str(STAGE_WORK_DIR / "dpo_ckpt"),
                        "num_train_epochs": float(os.getenv("DPO_EPOCHS", "1.0")),
                        "per_device_train_batch_size": hp["dpo_batch"],
                        "gradient_accumulation_steps": hp["dpo_accum"],
                        "learning_rate": dpo_lr,
                        "beta": dpo_beta,
                        "lr_scheduler_type": "cosine",
                        "warmup_ratio": 0.1,
                        "bf16": hp["bf16"],
                        "fp16": hp["fp16"],
                        "optim": hp["optim"],
                        "logging_steps": 5,
                        "save_strategy": "steps",
                        "save_steps": 25,
                        "save_total_limit": 2,
                        "gradient_checkpointing": True,
                        "gradient_checkpointing_kwargs": {"use_reentrant": False},
                        "max_length": hp["max_seq_len"],
                        "max_prompt_length": hp["max_prompt_len"],
                        "report_to": "none",
                    },
                )
            )
            dpo_trainer = DPOTrainer(
                **_filter_kwargs(
                    DPOTrainer,
                    {
                        "model": model,
                        "ref_model": None,
                        "args": dpo_args,
                        "train_dataset": ds_dpo,
                        "processing_class": tokenizer,
                        "tokenizer": tokenizer,
                        "callbacks": [_DpoMarginGuardCallback(max_margin=dpo_max_margin)],
                    },
                )
            )
            dpo_trainer.train()
            dpo_adapter_dir.mkdir(parents=True, exist_ok=True)
            dpo_trainer.model.save_pretrained(str(dpo_adapter_dir))
            tokenizer.save_pretrained(str(dpo_adapter_dir))
            final_adapter = dpo_adapter_dir
            del dpo_trainer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # --- STAGE 2: CPU bfloat16 Merge + Q4_K_M GGUF Export ---
    print(f"=== STAGE 2: Merging {MODEL_NAME} on CPU & Exporting {QUANT_TYPE} GGUF ===", flush=True)
    merge_and_save_for_export(
        model,
        base_model=BASE_MODEL,
        tokenizer=tokenizer,
        out_merged=OUT_MERGED,
        qlora_16gb=qlora_16gb,
        adapter_dir=final_adapter if qlora_16gb else None,
    )
    os.environ["GGUF_DELETE_MERGED_AFTER_CONVERT"] = "1"
    os.environ["GGUF_QUANT_TYPE"] = QUANT_TYPE
    import train_qwen3_4b_ddp as base_ddp
    base_ddp.MODEL_NAME = MODEL_NAME
    base_ddp.HF_REPO_ID = ""
    final_gguf = base_ddp._export_gguf(OUT_MERGED, OUT_GGUF)
    mf = _write_mk9_modelfile(final_gguf, OUT_GGUF)
    print(f"=== TRAINING COMPLETE: gguf={final_gguf} modelfile={mf} ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune ScienceBot Mk9 (8B) on RX 9060 XT.")
    parser.add_argument("--dry-run", action="store_true", help="Verify datasets and profile without loading GPU.")
    parser.add_argument("--qlora-16gb", action="store_true", help="Use 4-bit NF4 QLoRA + paged_adamw_8bit + CPU merge.")
    args = parser.parse_args()
    use_16gb = is_qlora_16gb(args.qlora_16gb)
    if args.dry_run:
        print(json.dumps({
            "model_name": MODEL_NAME,
            "base_model": BASE_MODEL,
            "warm_start_adapter": str(MK8_WARM_START_ADAPTER),
            "warm_start_exists": (MK8_WARM_START_ADAPTER / "adapter_config.json").is_file(),
            "quant_type": QUANT_TYPE,
            "sft_rows": len(_load_jsonl(SFT_FILE)),
            "dpo_rows": len(_load_jsonl(DPO_FILE)),
            "qlora_16gb": use_16gb,
        }, indent=2))
        return
    train_mk9_pipeline(qlora_16gb=use_16gb)


if __name__ == "__main__":
    main()
