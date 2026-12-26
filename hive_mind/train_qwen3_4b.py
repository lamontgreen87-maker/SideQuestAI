"""Unsloth QLoRA SFT + DPO training script for ScienceBot Qwen3-4B (run on rented GPU).

Setup on RunPod (PyTorch 2.4+ / CUDA 12.1+):
    pip install unsloth trl datasets accelerate bitsandbytes
    python train_qwen3_4b.py
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path

from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

BASE_MODEL = os.getenv("BASE_MODEL", "unsloth/Qwen3-4B")
DATA_DIR = Path(os.getenv("DATA_DIR", "."))
SFT_FILE = str(DATA_DIR / "sft_train.jsonl")
DPO_FILE = str(DATA_DIR / "dpo_pairs.jsonl")
OUT_GGUF = os.getenv("OUT_GGUF", "sciencebot-4b-gguf")
MAX_SEQ_LEN = int(os.getenv("MAX_SEQ_LEN", "8192"))


def main() -> None:
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LEN,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=64,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=128,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    # Stage 1: Multi-role SFT (Writer + Critic + Judge)
    sft_ds = load_dataset("json", data_files=SFT_FILE, split="train")

    def _fmt(batch):
        texts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            for msgs in batch["messages"]
        ]
        return {"text": texts}

    sft_ds = sft_ds.map(_fmt, batched=True, remove_columns=sft_ds.column_names)

    sft_cfg_params = inspect.signature(SFTConfig.__init__).parameters
    sft_cfg_kw = dict(
        output_dir="outputs_sft",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=15,
        num_train_epochs=3,
        learning_rate=2e-4,
        fp16=not os.getenv("USE_BF16", "1") == "1",
        bf16=os.getenv("USE_BF16", "1") == "1",
        logging_steps=10,
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        seed=42,
        save_strategy="no",
    )
    if "dataset_text_field" in sft_cfg_params:
        sft_cfg_kw["dataset_text_field"] = "text"
    if "max_length" in sft_cfg_params:
        sft_cfg_kw["max_length"] = MAX_SEQ_LEN
    elif "max_seq_length" in sft_cfg_params:
        sft_cfg_kw["max_seq_length"] = MAX_SEQ_LEN

    sft_tr_params = inspect.signature(SFTTrainer.__init__).parameters
    sft_tr_kw = dict(model=model, train_dataset=sft_ds, args=SFTConfig(**sft_cfg_kw))
    if "processing_class" in sft_tr_params:
        sft_tr_kw["processing_class"] = tokenizer
    elif "tokenizer" in sft_tr_params:
        sft_tr_kw["tokenizer"] = tokenizer
    if "dataset_text_field" in sft_tr_params:
        sft_tr_kw["dataset_text_field"] = "text"
    if "max_seq_length" in sft_tr_params:
        sft_tr_kw["max_seq_length"] = MAX_SEQ_LEN

    sft_trainer = SFTTrainer(**sft_tr_kw)
    sft_trainer.train()

    # Stage 2: DPO preference tuning (avoid stubs/unit errors)
    if Path(DPO_FILE).exists() and Path(DPO_FILE).stat().st_size > 0:
        dpo_ds = load_dataset("json", data_files=DPO_FILE, split="train")
        dpo_cfg_params = inspect.signature(DPOConfig.__init__).parameters
        dpo_cfg_kw = dict(
            output_dir="outputs_dpo",
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            num_train_epochs=1,
            learning_rate=5e-6,
            beta=0.1,
            fp16=not os.getenv("USE_BF16", "1") == "1",
            bf16=os.getenv("USE_BF16", "1") == "1",
            logging_steps=10,
            optim="adamw_8bit",
            seed=42,
            save_strategy="no",
        )
        if "max_length" in dpo_cfg_params:
            dpo_cfg_kw["max_length"] = MAX_SEQ_LEN
        if "max_prompt_length" in dpo_cfg_params:
            dpo_cfg_kw["max_prompt_length"] = 1536

        dpo_tr_params = inspect.signature(DPOTrainer.__init__).parameters
        dpo_tr_kw = dict(model=model, ref_model=None, train_dataset=dpo_ds, args=DPOConfig(**dpo_cfg_kw))
        if "processing_class" in dpo_tr_params:
            dpo_tr_kw["processing_class"] = tokenizer
        elif "tokenizer" in dpo_tr_params:
            dpo_tr_kw["tokenizer"] = tokenizer

        dpo_trainer = DPOTrainer(**dpo_tr_kw)
        dpo_trainer.train()

    # Stage 3: Export Q4_K_M GGUF for Ollama and remove intermediate safetensors shards
    model.save_pretrained_gguf(OUT_GGUF, tokenizer, quantization_method="q4_k_m")
    for p in Path(".").rglob("*.safetensors"):
        if OUT_GGUF in str(p):
            p.unlink(missing_ok=True)
    ggufs = list(Path(".").rglob("*.gguf"))
    print("DOWNLOAD THESE GGUF FILE(S):", [f"{g} ({g.stat().st_size / 1e9:.2f} GB)" for g in ggufs])


if __name__ == "__main__":
    main()

