"""Fast 2-Stage Trainer for Navi (`navi-1.7b` · Qwen/Qwen3-1.7B) — Head of LocalGravity.

Runs locally on RX 9060 XT (16 GB ROCm) in ~20-30 minutes:
  Stage 0: Non-packed SFT (`navi_1_7b_sft.jsonl`, ~1,800 routing/chaining/filtering rows)
  Stage 1: Margin-Capped DPO (`navi_1_7b_dpo.jsonl`, ~460 preference pairs, DPO_MAX_MARGIN=4.0)
  Stage 2: Merge LoRA, export Q4_K_M GGUF (`~1.2 GB`) & Qwen3 Modelfile (`Modelfile.navi-1.7b`)
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import shutil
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
MODEL_NAME = os.getenv("MODEL_NAME", "navi-1.7b")
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen3-1.7B")
SFT_FILE = Path(os.getenv("SFT_FILE", str(DATA_DIR / "navi_1_7b_sft.jsonl")))
DPO_FILE = Path(os.getenv("DPO_FILE", str(DATA_DIR / "navi_1_7b_dpo.jsonl")))
STAGE_WORK_DIR = default_stage_work_dir(f"work_{MODEL_NAME}")
OUT_MERGED = Path(os.getenv("OUT_MERGED", str(STAGE_WORK_DIR / f"{MODEL_NAME}-merged")))
OUT_GGUF = Path(os.getenv("OUT_GGUF", str(STAGE_WORK_DIR / f"{MODEL_NAME}-gguf")))


def _render_chatml(messages: List[Dict[str, Any]]) -> str:
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages if m.get("role"))


def _render_prompt(msgs: List[Dict[str, Any]]) -> str:
    return _render_chatml(msgs) + "<|im_start|>assistant\n"


def _write_navi_modelfile(gguf_path: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tpl = '''TEMPLATE """{{- $lastUserIdx := -1 -}}
{{- range $idx, $msg := .Messages -}}
{{- if eq $msg.Role "user" }}{{ $lastUserIdx = $idx }}{{ end -}}
{{- end }}
{{- if or .System .Tools }}<|im_start|>system
{{ if .System }}{{ .System }}
{{ end }}
{{- if .Tools }}# Tools

You may call one or more functions to assist with the user query.
<tools>
{{- range .Tools }}
{"type": "function", "function": {{ .Function }}}
{{- end }}
</tools>
For each function call, return a json object within <tool_call></tool_call> XML tags:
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
{{ if .Content }}{{ .Content }}{{ end }}
{{- if .ToolCalls }}{{- range .ToolCalls }}
<tool_call>
{"name": "{{ .Function.Name }}", "arguments": {{ .Function.Arguments }}}
</tool_call>
{{- end }}{{- end }}{{ if not $last }}<|im_end|>
{{ end }}
{{- else if eq .Role "tool" }}<|im_start|>user
<tool_response>
{{ .Content }}
</tool_response><|im_end|>
{{ end }}
{{- if and (ne .Role "assistant") $last }}<|im_start|>assistant
<think>

</think>

{{ end }}
{{- end }}"""'''
    mf = out_dir / f"Modelfile.{MODEL_NAME}"
    mf.write_text(
        f"FROM ./{gguf_path.name}\n\n"
        f"{tpl}\n\n"
        "PARAMETER stop <|im_start|>\n"
        "PARAMETER stop <|im_end|>\n"
        "PARAMETER temperature 0.15\n"
        "PARAMETER top_p 0.9\n"
        "PARAMETER num_ctx 4096\n"
        "PARAMETER num_predict 1024\n",
        encoding="utf-8",
    )
    return mf


def train_navi(*, qlora_16gb: bool = True) -> None:
    import torch
    ensure_single_gpu_dist_shims()
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer
    import train_qwen3_4b_ddp as base_ddp

    use_16gb = is_qlora_16gb(qlora_16gb)
    hp = resolve_training_profile(
        qlora_16gb=use_16gb,
        default_max_seq_len=2048,
        default_grpo_batch=4,
        default_grpo_accum=2,
        default_grpo_prompt_len=896,
        default_grpo_completion=512,
    )

    class _DpoMarginGuard(TrainerCallback):
        def __init__(self, max_m: float = 4.0) -> None:
            self.max_m = max_m
        def on_log(self, args, state, control, logs=None, **kwargs):
            if isinstance(logs, dict) and isinstance(logs.get("rewards/margins"), (int, float)):
                if logs["rewards/margins"] >= self.max_m and state.global_step >= 10:
                    print(f"=== [Navi DPO Guard] Margin {logs['rewards/margins']:.2f} >= {self.max_m}; stopping DPO cleanly ===", flush=True)
                    control.should_training_stop = True
            return control

    print(f"=== Loading Navi Base ({BASE_MODEL} -> {MODEL_NAME}) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = load_model_for_training(BASE_MODEL, local_rank=0, lora_cfg=lora_cfg, qlora_16gb=use_16gb)

    # Stage 0: SFT
    sft_ds = load_dataset("json", data_files=str(SFT_FILE), split="train")
    sft_ds = sft_ds.map(lambda b: {"text": [_render_chatml(m) for m in b["messages"]]}, batched=True, remove_columns=sft_ds.column_names)
    print(f"=== STAGE 0 ({MODEL_NAME} SFT): {len(sft_ds)} examples ===", flush=True)
    sft_out = STAGE_WORK_DIR / f"outputs_sft_{MODEL_NAME}"
    sft_params = inspect.signature(SFTConfig.__init__).parameters
    sft_kw: Dict[str, Any] = dict(
        output_dir=str(sft_out),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=float(os.getenv("SFT_EPOCHS", "2")),
        learning_rate=float(os.getenv("SFT_LR", "3e-5")),
        lr_scheduler_type="cosine",
        warmup_steps=10,
        bf16=hp["bf16"],
        fp16=hp["fp16"],
        logging_steps=10,
        optim=hp["optim"],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        report_to="none",
        seed=42,
    )
    if "dataset_text_field" in sft_params:
        sft_kw["dataset_text_field"] = "text"
    if "max_seq_length" in sft_params:
        sft_kw["max_seq_length"] = 1536
    elif "max_length" in sft_params:
        sft_kw["max_length"] = 1536
    tr_kw: Dict[str, Any] = dict(model=model, train_dataset=sft_ds, args=SFTConfig(**sft_kw))
    tr_params = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in tr_params:
        tr_kw["processing_class"] = tokenizer
    elif "tokenizer" in tr_params:
        tr_kw["tokenizer"] = tokenizer
    SFTTrainer(**tr_kw).train()
    sft_ad = STAGE_WORK_DIR / f"adapter_sft_{MODEL_NAME}"
    model = transition_adapter_stage(model, lora_cfg=lora_cfg, qlora_16gb=use_16gb, stage_checkpoint_dir=sft_ad)
    shutil.rmtree(sft_out, ignore_errors=True)

    # Stage 1: Margin-Capped DPO
    dpo_ds = load_dataset("json", data_files=str(DPO_FILE), split="train")
    dpo_ds = dpo_ds.map(
        lambda b: {
            "prompt": [_render_prompt(p) for p in b["prompt"]],
            "chosen": [f"{c.strip()}<|im_end|>\n" for c in b["chosen"]],
            "rejected": [f"{r.strip()}<|im_end|>\n" for r in b["rejected"]],
        },
        batched=True,
        remove_columns=dpo_ds.column_names,
    )
    print(f"=== STAGE 1 ({MODEL_NAME} Margin-Capped DPO): {len(dpo_ds)} pairs ===", flush=True)
    dpo_out = STAGE_WORK_DIR / f"outputs_dpo_{MODEL_NAME}"
    dpo_kw: Dict[str, Any] = dict(
        output_dir=str(dpo_out),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=1.0,
        learning_rate=2e-6,
        beta=0.25,
        bf16=hp["bf16"],
        fp16=hp["fp16"],
        logging_steps=10,
        optim=hp["optim"],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="no",
        report_to="none",
        seed=42,
    )
    dpo_tr_kw: Dict[str, Any] = dict(model=model, ref_model=None, train_dataset=dpo_ds, args=DPOConfig(**dpo_kw), callbacks=[_DpoMarginGuard(4.0)])
    dpo_tr_params = inspect.signature(DPOTrainer.__init__).parameters
    if "processing_class" in dpo_tr_params:
        dpo_tr_kw["processing_class"] = tokenizer
    elif "tokenizer" in dpo_tr_params:
        dpo_tr_kw["tokenizer"] = tokenizer
    DPOTrainer(**dpo_tr_kw).train()
    final_ad = STAGE_WORK_DIR / f"adapter_final_{MODEL_NAME}"
    final_ad.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_ad))
    shutil.rmtree(dpo_out, ignore_errors=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"=== STAGE 3: Merging {MODEL_NAME} & Exporting Q4_K_M GGUF ===", flush=True)
    merge_and_save_for_export(model, base_model=BASE_MODEL, tokenizer=tokenizer, out_merged=OUT_MERGED, qlora_16gb=use_16gb, adapter_dir=final_ad)
    os.environ.setdefault("GGUF_DELETE_MERGED_AFTER_CONVERT", "1")
    base_ddp.MODEL_NAME = MODEL_NAME
    base_ddp.HF_REPO_ID = ""
    gguf_path = base_ddp._export_gguf(OUT_MERGED, OUT_GGUF)
    mf = _write_navi_modelfile(gguf_path, OUT_GGUF)
    print(f"Navi Ready: gguf={gguf_path} modelfile={mf}", flush=True)
    print("=== All stages complete! TRAINING COMPLETE ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--qlora-16gb", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        print(json.dumps({"model_name": MODEL_NAME, "base_model": BASE_MODEL, "sft_exists": SFT_FILE.is_file(), "dpo_exists": DPO_FILE.is_file()}, indent=2))
    else:
        train_navi(qlora_16gb=True)
