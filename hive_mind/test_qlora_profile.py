"""Tests for 16 GB QLoRA profile + --dry-run --qlora-16gb support in 8B trainers."""
from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import pytest
import torch

HIVE_DIR = Path(__file__).resolve().parent
if str(HIVE_DIR) not in sys.path:
    sys.path.insert(0, str(HIVE_DIR))

import qlora_profile  # noqa: E402


def test_resolve_training_profile_16gb_vs_standard(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LORA_R", "LORA_ALPHA", "MAX_SEQ_LEN", "MAX_PROMPT_LEN",
        "SFT_BATCH", "SFT_ACCUM", "DPO_BATCH", "DPO_ACCUM",
        "GRPO_BATCH", "GRPO_ACCUM", "GRPO_NUM_GEN",
        "GRPO_MAX_COMPLETION", "GRPO_MAX_PROMPT_LEN", "MAX_GRPO_MINUTES",
        "TRAIN_OPTIM", "TRAIN_TF32", "TRAIN_BF16",
    ):
        monkeypatch.delenv(var, raising=False)

    std = qlora_profile.resolve_training_profile(
        qlora_16gb=False,
        default_max_seq_len=4096,
        default_grpo_batch=16,
        default_grpo_accum=1,
        default_grpo_prompt_len=1024,
        default_grpo_completion=1024,
        default_max_grpo_minutes=42.0,
    )
    assert std["load_in_4bit"] is False
    assert std["lora_r"] == 64
    assert std["lora_alpha"] == 128
    assert std["max_seq_len"] == 4096
    assert std["grpo_batch"] == 16
    assert std["optim"] == "adamw_torch_fused"
    assert std["tf32"] is True

    low = qlora_profile.resolve_training_profile(
        qlora_16gb=True,
        default_max_seq_len=4096,
        default_grpo_batch=16,
        default_grpo_accum=1,
        default_grpo_prompt_len=1024,
        default_grpo_completion=1024,
        default_max_grpo_minutes=42.0,
    )
    assert low["load_in_4bit"] is True
    assert low["lora_r"] == 32
    assert low["lora_alpha"] == 64
    assert low["max_seq_len"] == 2048
    assert low["sft_batch"] == 1 and low["sft_accum"] == 8
    assert low["dpo_batch"] == 1 and low["dpo_accum"] == 8
    assert low["grpo_batch"] == 4 and low["grpo_batch"] % low["grpo_num_gen"] == 0
    assert low["grpo_max_completion"] == 768
    assert low["grpo_max_prompt_len"] == 896
    assert low["max_grpo_minutes"] == 180.0
    assert low["optim"] == "paged_adamw_8bit"
    assert low["tf32"] is False

    # Divisibility guard if caller passes mismatched GRPO batch vs num_gen
    monkeypatch.setenv("GRPO_NUM_GEN", "4")
    monkeypatch.setenv("GRPO_BATCH", "3")
    fixed = qlora_profile.resolve_training_profile(
        qlora_16gb=True,
        default_max_seq_len=3072,
        default_grpo_batch=8,
        default_grpo_accum=2,
        default_grpo_prompt_len=1280,
        default_grpo_completion=1024,
    )
    assert fixed["grpo_batch"] == 4


def test_transition_and_cpu_merge_for_qlora_16gb(tmp_path: Path) -> None:
    calls: dict[str, object] = {}

    class _FakePeftModel:
        def __init__(self) -> None:
            self.saved_paths: list[str] = []
            self.merge_called = False
            self.grad_enabled = False
            self.trained = False

        def save_pretrained(self, path: str, **kwargs: object) -> None:
            self.saved_paths.append(str(path))
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "adapter_config.json").write_text("{}", encoding="utf-8")

        def merge_and_unload(self) -> "_FakeMerged":
            self.merge_called = True
            return _FakeMerged()

        def enable_input_require_grads(self) -> None:
            self.grad_enabled = True

        def train(self) -> None:
            self.trained = True

    class _FakeMerged:
        def save_pretrained(self, path: Path, **kwargs: object) -> None:
            calls["merged_saved_to"] = str(path)
            calls["merged_save_kwargs"] = kwargs
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "model.safetensors").write_bytes(b"ok")

    class _FakeTok:
        def save_pretrained(self, path: Path) -> None:
            calls["tok_saved_to"] = str(path)

    m = _FakePeftModel()
    ckpt_dir = tmp_path / "ckpt_s0"
    m_after = qlora_profile.transition_adapter_stage(m, lora_cfg=object(), qlora_16gb=True, stage_checkpoint_dir=ckpt_dir)
    assert m_after is m
    assert not m.merge_called  # Never merge into 4-bit quantized weights in-place!
    assert m.grad_enabled and m.trained
    assert (ckpt_dir / "adapter_config.json").is_file()

    fake_auto = types.SimpleNamespace(
        from_pretrained=lambda base_name, **kw: (calls.setdefault("cpu_load_kw", kw), {"base": base_name})[1]
    )
    fake_peft_cls = types.SimpleNamespace(
        from_pretrained=lambda base_cpu, adapter_path: (
            calls.setdefault("peft_from_adapter", adapter_path),
            _FakePeftModel(),
        )[1]
    )
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModelForCausalLM = fake_auto  # type: ignore[attr-defined]
    fake_peft = types.ModuleType("peft")
    fake_peft.PeftModel = fake_peft_cls  # type: ignore[attr-defined]

    out_merged = tmp_path / "out_merged"
    with mock.patch.dict(sys.modules, {"transformers": fake_transformers, "peft": fake_peft}):
        qlora_profile.merge_and_save_for_export(
            m,
            base_model="Qwen/Qwen3-8B",
            tokenizer=_FakeTok(),
            out_merged=out_merged,
            qlora_16gb=True,
        )

    assert calls["cpu_load_kw"]["device_map"] == "cpu"  # type: ignore[index]
    assert calls["cpu_load_kw"]["torch_dtype"] == torch.bfloat16  # type: ignore[index]
    assert calls["cpu_load_kw"]["low_cpu_mem_usage"] is True  # type: ignore[index]
    assert (out_merged / "model.safetensors").is_file()
    assert calls["tok_saved_to"] == str(out_merged)
    # Ephemeral adapter folder cleaned up after merge when adapter_dir=None
    assert not (tmp_path / "out_merged_adapter").exists()


def test_trainer_scripts_dry_run_qlora_16gb_cli() -> None:
    for script in ("train_codebot_2.py", "train_mk4_grpo_rlvr.py"):
        proc = subprocess.run(
            [sys.executable, str(HIVE_DIR / script), "--dry-run", "--qlora-16gb"],
            cwd=str(HIVE_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{script} failed: {proc.stderr or proc.stdout}"
        payload = json.loads(proc.stdout)
        prof = payload["profile"]
        assert prof["qlora_16gb"] is True
        assert prof["load_in_4bit"] is True
        assert prof["lora_r"] == 32
        assert prof["optim"] == "paged_adamw_8bit"
        assert prof["tf32"] is False
