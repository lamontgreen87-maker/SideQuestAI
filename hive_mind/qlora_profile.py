"""Shared 16 GB QLoRA + 32 GB CPU-Merge Profile for Hive Mind 8B Trainers.

Preserves existing full-bfloat16 Runpod (24 GB / 48 GB+) defaults when `qlora_16gb`
is False, and switches safely to 4-bit NF4 QLoRA + `paged_adamw_8bit` + single-adapter
stage transitions + CPU bfloat16 merge when `--qlora-16gb` (or `QLORA_16GB=1`) is set
(e.g. AMD RX 9060 XT 16 GB / RTX 4060 Ti 16 GB + 32 GB system DDR5).
"""
from __future__ import annotations

import gc
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional


def is_qlora_16gb(cli_flag: bool = False) -> bool:
    """Return True when the 16 GB VRAM QLoRA profile is requested."""
    if cli_flag:
        return True
    raw = (os.getenv("QLORA_16GB") or "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    return (os.getenv("VRAM_PROFILE") or "").strip().lower() == "16gb"


def default_stage_work_dir(subdir: str, env_var: str = "STAGE_WORK_DIR") -> Path:
    """Resolve scratch work directory, using /workspace only when writable."""
    explicit = (os.getenv(env_var) or "").strip()
    if explicit:
        return Path(explicit)
    ws = Path("/workspace")
    if ws.is_dir() and os.access(ws, os.W_OK):
        return ws / subdir
    return Path(tempfile.gettempdir()) / subdir


def resolve_training_profile(
    *,
    qlora_16gb: bool,
    default_max_seq_len: int,
    default_grpo_batch: int,
    default_grpo_accum: int,
    default_grpo_prompt_len: int,
    default_grpo_completion: int,
    default_max_grpo_minutes: float = 42.0,
) -> Dict[str, Any]:
    """Return normalized LoRA/batch/precision hyperparameters for 48 GB bf16 or 16 GB QLoRA."""
    lora_r = int(os.getenv("LORA_R", "32" if qlora_16gb else "64"))
    lora_alpha = int(os.getenv("LORA_ALPHA", str(lora_r * 2) if qlora_16gb else "128"))
    max_seq_len = int(
        os.getenv(
            "MAX_SEQ_LEN",
            str(min(2048, default_max_seq_len)) if qlora_16gb else str(default_max_seq_len),
        )
    )
    max_prompt_len = int(os.getenv("MAX_PROMPT_LEN", "1024" if qlora_16gb else "1536"))
    sft_batch = int(os.getenv("SFT_BATCH", "1" if qlora_16gb else "2"))
    sft_accum = int(os.getenv("SFT_ACCUM", "8" if qlora_16gb else "4"))
    dpo_batch = int(os.getenv("DPO_BATCH", "1" if qlora_16gb else "2"))
    dpo_accum = int(os.getenv("DPO_ACCUM", "8" if qlora_16gb else "4"))

    grpo_num_gen = max(2, int(os.getenv("GRPO_NUM_GEN", "4")))
    grpo_batch = int(os.getenv("GRPO_BATCH", str(grpo_num_gen) if qlora_16gb else str(default_grpo_batch)))
    if grpo_batch < grpo_num_gen or (grpo_batch % grpo_num_gen != 0):
        # TRL GRPO requires generation/train batch size divisible by num_generations.
        grpo_batch = grpo_num_gen
    grpo_accum = int(os.getenv("GRPO_ACCUM", "2" if qlora_16gb else str(default_grpo_accum)))
    grpo_max_prompt_len = int(
        os.getenv(
            "GRPO_MAX_PROMPT_LEN",
            str(min(896, default_grpo_prompt_len)) if qlora_16gb else str(default_grpo_prompt_len),
        )
    )
    grpo_max_completion = int(
        os.getenv(
            "GRPO_MAX_COMPLETION",
            str(min(768, default_grpo_completion)) if qlora_16gb else str(default_grpo_completion),
        )
    )
    max_grpo_minutes = float(
        os.getenv(
            "MAX_GRPO_MINUTES",
            "180" if qlora_16gb else str(default_max_grpo_minutes),
        )
    )
    use_bf16 = os.getenv("TRAIN_BF16", "1").strip().lower() not in ("0", "false", "no")
    use_tf32 = False if qlora_16gb else (os.getenv("TRAIN_TF32", "1").strip().lower() not in ("0", "false", "no"))
    optim = os.getenv("TRAIN_OPTIM", "paged_adamw_8bit" if qlora_16gb else "adamw_torch_fused")
    return {
        "qlora_16gb": bool(qlora_16gb),
        "load_in_4bit": bool(qlora_16gb),
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "max_seq_len": max_seq_len,
        "max_prompt_len": max_prompt_len,
        "sft_batch": sft_batch,
        "sft_accum": sft_accum,
        "dpo_batch": dpo_batch,
        "dpo_accum": dpo_accum,
        "grpo_num_gen": grpo_num_gen,
        "grpo_batch": grpo_batch,
        "grpo_accum": grpo_accum,
        "grpo_max_prompt_len": grpo_max_prompt_len,
        "grpo_max_completion": grpo_max_completion,
        "max_grpo_minutes": max_grpo_minutes,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "tf32": use_tf32,
        "optim": optim,
    }


def _release_device_memory() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ensure_single_gpu_dist_shims() -> None:
    """Register harmless FSDP/DTensor shims on single-GPU builds compiled without c10d (e.g. Windows ROCm)."""
    import sys
    import types
    import torch

    if getattr(torch.distributed, "is_available", lambda: False)():
        return
    if "torch.distributed.fsdp" not in sys.modules:
        try:
            import torch.distributed.fsdp  # noqa: F401
        except ModuleNotFoundError:
            mod = types.ModuleType("torch.distributed.fsdp")
            mod.FullyShardedDataParallel = type("_NoFSDP", (), {})  # type: ignore[attr-defined]
            sys.modules["torch.distributed.fsdp"] = mod
    if "torch.distributed.tensor" not in sys.modules:
        try:
            import torch.distributed.tensor  # noqa: F401
        except ModuleNotFoundError:
            mod = types.ModuleType("torch.distributed.tensor")
            mod.DTensor = type("_NoDTensor", (), {})  # type: ignore[attr-defined]
            sys.modules["torch.distributed.tensor"] = mod
    if "torch.distributed.distributed_c10d" not in sys.modules:
        try:
            import torch.distributed.distributed_c10d  # noqa: F401
        except ModuleNotFoundError:
            mod = types.ModuleType("torch.distributed.distributed_c10d")
            sys.modules["torch.distributed.distributed_c10d"] = mod


def load_model_for_training(
    base_model: str,
    *,
    local_rank: int,
    lora_cfg: Any,
    qlora_16gb: bool,
    extra_model_kwargs: Optional[Dict[str, Any]] = None,
    init_adapter_dir: Optional[Path] = None,
) -> Any:
    """Load base CausalLM in bf16 (standard) or 4-bit NF4 QLoRA (16 GB VRAM) and attach or resume LoRA."""
    import torch
    from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM

    model_kw: Dict[str, Any] = dict(extra_model_kwargs or {})
    model_kw.setdefault("attn_implementation", "sdpa")
    model_kw.setdefault("device_map", {"": local_rank})
    model_kw.setdefault("trust_remote_code", True)
    model_kw.setdefault("use_cache", False)

    if qlora_16gb:
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if os.getenv("TRAIN_BF16", "1") != "0" else torch.float16
        model_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model_kw["torch_dtype"] = compute_dtype
    else:
        model_kw.setdefault("torch_dtype", torch.bfloat16)

    model = AutoModelForCausalLM.from_pretrained(base_model, **model_kw)
    if qlora_16gb:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if init_adapter_dir is not None and (Path(init_adapter_dir) / "adapter_config.json").is_file():
        model = PeftModel.from_pretrained(model, str(init_adapter_dir), is_trainable=True)
    else:
        model = get_peft_model(model, lora_cfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model


def transition_adapter_stage(
    model: Any,
    *,
    lora_cfg: Any,
    qlora_16gb: bool,
    stage_checkpoint_dir: Optional[Path] = None,
) -> Any:
    """Prepare PEFT model for next stage: in-place merge on bf16, keep/checkpoint adapter on 4-bit QLoRA."""
    if not qlora_16gb:
        from peft import get_peft_model

        model = model.merge_and_unload()
        model = get_peft_model(model, lora_cfg)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        _release_device_memory()
        return model

    if stage_checkpoint_dir is not None:
        stage_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(stage_checkpoint_dir))
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.train()
    _release_device_memory()
    return model


def merge_and_save_for_export(
    model: Any,
    *,
    base_model: str,
    tokenizer: Any,
    out_merged: Path,
    qlora_16gb: bool,
    extra_model_kwargs: Optional[Dict[str, Any]] = None,
    adapter_dir: Optional[Path] = None,
) -> None:
    """Merge trained LoRA weights and save full bf16 safetensors (via CPU offloaded merge for 4-bit QLoRA)."""
    out_merged.mkdir(parents=True, exist_ok=True)
    if not qlora_16gb:
        merged = model.merge_and_unload()
        merged.save_pretrained(out_merged, safe_serialization=True)
        tokenizer.save_pretrained(out_merged)
        del model, merged
        _release_device_memory()
        return

    import shutil
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    saved_adapter = adapter_dir or (out_merged.parent / f"{out_merged.name}_adapter")
    saved_adapter.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(saved_adapter))
    del model
    _release_device_memory()

    # Load clean unquantized bf16 base weights on host CPU (fits inside 32 GB DDR5 / swap) to merge losslessly.
    cpu_kw: Dict[str, Any] = dict(extra_model_kwargs or {})
    cpu_kw.pop("quantization_config", None)
    cpu_kw["torch_dtype"] = torch.bfloat16
    cpu_kw["device_map"] = "cpu"
    cpu_kw["low_cpu_mem_usage"] = True
    cpu_kw.setdefault("trust_remote_code", True)

    base_cpu = AutoModelForCausalLM.from_pretrained(base_model, **cpu_kw)
    peft_cpu = PeftModel.from_pretrained(base_cpu, str(saved_adapter))
    merged_cpu = peft_cpu.merge_and_unload()
    merged_cpu.save_pretrained(out_merged, safe_serialization=True, max_shard_size="2GB")
    tokenizer.save_pretrained(out_merged)
    del base_cpu, peft_cpu, merged_cpu
    gc.collect()
    if adapter_dir is None:
        shutil.rmtree(saved_adapter, ignore_errors=True)
