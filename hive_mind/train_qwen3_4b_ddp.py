"""Multi-GPU / Single-GPU bf16 LoRA SFT + <think>-Contrastive DPO + Auto-GGUF script for ScienceBot Mk3 (Qwen3-4B).

Run on 1 or N GPUs:
    pip install -U transformers peft trl datasets accelerate bitsandbytes sentencepiece protobuf huggingface_hub
    torchrun --nproc_per_node=N train_qwen3_4b_ddp.py
"""
from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

MODEL_NAME = os.getenv("MODEL_NAME", "sciencebot-mk3")
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen3-4B")
BASE_GGUF_FILE = os.getenv("BASE_GGUF_FILE", "").strip()
BASE_SUBFOLDER = os.getenv("BASE_SUBFOLDER", "").strip()
TOKENIZER_MODEL = os.getenv("TOKENIZER_MODEL", "Qwen/Qwen3-4B")
SKIP_SFT = os.getenv("SKIP_SFT", "0") == "1"
UPLOAD_MERGED_BF16 = os.getenv("UPLOAD_MERGED_BF16", "1") == "1"
DATA_DIR = Path(os.getenv("DATA_DIR", "."))


def _resolve_data_file(preferred: str, fallback: str) -> str:
    p1 = DATA_DIR / preferred
    if p1.exists():
        return str(p1)
    return str(DATA_DIR / fallback)


SFT_FILE = os.getenv("SFT_FILE", _resolve_data_file("mk3_sft_train.jsonl", "sft_train.jsonl"))
DPO_FILE = os.getenv("DPO_FILE", _resolve_data_file("mk3_dpo_pairs.jsonl", "dpo_pairs.jsonl"))
OUT_MERGED = os.getenv("OUT_MERGED", f"/workspace/{MODEL_NAME}-merged")
OUT_GGUF = os.getenv("OUT_GGUF", f"/workspace/{MODEL_NAME}-gguf")
HF_REPO_ID = os.getenv("HF_REPO_ID", os.getenv("HF_REPO", "lamonster87/sciencebot-4b-gguf"))
MAX_SEQ_LEN = int(os.getenv("MAX_SEQ_LEN", "4096"))
MAX_PROMPT_LEN = int(os.getenv("MAX_PROMPT_LEN", "1536"))
LOCAL_RANK = int(os.getenv("LOCAL_RANK", "0"))
IS_MAIN = LOCAL_RANK == 0


def _format_assistant_turn(raw_content: str) -> str:
    """
    Normalize `<think>...</think>\\n\\n{body}` exactly matching Qwen3's ChatML layout
    on EVERY assistant turn (including earlier turns in multi-round experiments).
    """
    txt = (raw_content or "").strip()
    if "</think>" in txt:
        head, tail = txt.split("</think>", 1)
        reasoning = head.split("<think>", 1)[-1].strip("\n")
        body = tail.lstrip("\n")
        return f"<think>\n{reasoning}\n</think>\n\n{body}"
    return txt


def _render_qwen3_sft(messages: List[Dict[str, Any]]) -> str:
    """Render full SFT conversation in exact Qwen3 ChatML while preserving `<think>` across all turns."""
    parts: List[str] = []
    for m in messages:
        role = str(m.get("role") or "").strip()
        content = str(m.get("content") or "")
        if role == "assistant":
            parts.append(f"<|im_start|>assistant\n{_format_assistant_turn(content)}<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    return "".join(parts)


def _render_qwen3_dpo_prompt(prompt_field: Any) -> str:
    """Render DPO prompt (either `list[dict]` or legacy `str`) with `<|im_start|>assistant\\n` generation prefix."""
    msgs: List[Dict[str, str]] = []
    if isinstance(prompt_field, list):
        for m in prompt_field:
            if isinstance(m, dict) and m.get("role") and m.get("content") is not None:
                msgs.append({"role": str(m["role"]), "content": str(m["content"])})
    elif isinstance(prompt_field, str):
        p_txt = prompt_field.strip()
        if "\n\n" in p_txt and p_txt.startswith("You are "):
            sys_part, usr_part = p_txt.split("\n\n", 1)
            msgs = [
                {"role": "system", "content": sys_part.strip()},
                {"role": "user", "content": usr_part.strip()},
            ]
        else:
            msgs = [{"role": "user", "content": p_txt}]
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs]
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _export_gguf(merged_dir: Path, gguf_dir: Path) -> Path:
    gguf_dir.mkdir(parents=True, exist_ok=True)
    ws_root = Path("/workspace")
    default_tools_root = (
        ws_root
        if (ws_root.is_dir() and os.access(ws_root, os.W_OK))
        else (Path.home() / ".cache" / "hive_mind_gguf")
    )
    tools_root = Path(os.getenv("LLAMA_CPP_WORK_DIR") or str(default_tools_root))
    tools_root.mkdir(parents=True, exist_ok=True)
    llama_repo = tools_root / "llama.cpp"
    if not (llama_repo / "convert_hf_to_gguf.py").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_repo)],
            check=True,
        )
    # Install matching in-tree gguf-py so convert_hf_to_gguf.py never hits version drift
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(llama_repo / "gguf-py")], check=True)

    conv_py = llama_repo / "convert_hf_to_gguf.py"
    quant_type = (os.getenv("GGUF_QUANT_TYPE") or "Q4_K_M").strip().upper()
    bf16_gguf = gguf_dir / f"{MODEL_NAME}-bf16.gguf"
    q4_gguf = gguf_dir / f"{MODEL_NAME}.{quant_type}.gguf"
    subprocess.run(
        [sys.executable, str(conv_py), str(merged_dir), "--outfile", str(bf16_gguf), "--outtype", "bf16"],
        check=True,
    )
    if (
        os.getenv("GGUF_DELETE_MERGED_AFTER_CONVERT", "0") == "1"
        and bf16_gguf.is_file()
        and bf16_gguf.stat().st_size > 1_000_000_000
    ):
        shutil.rmtree(merged_dir, ignore_errors=True)

    llama_bin_dir = tools_root / "llama_cpp_bin"
    llama_bin_dir.mkdir(parents=True, exist_ok=True)
    is_win = sys.platform == "win32"
    quant_exe_name = "llama-quantize.exe" if is_win else "llama-quantize"
    quant_bin = next(
        (
            p
            for base in (llama_bin_dir, llama_repo / "build" / "bin", llama_repo / "build_cpu" / "bin")
            if base.exists()
            for p in base.rglob(quant_exe_name)
            if p.is_file()
        ),
        None,
    )
    if quant_bin is None:
        try:
            req = urllib.request.Request(
                "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
                headers={"User-Agent": "ScienceBot-Mk7"},
            )
            rels = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
            asset_url = None
            for rel in rels:
                for a in rel.get("assets", []):
                    name = a.get("name", "")
                    if is_win:
                        if name.startswith("llama-") and "win-cpu-x64" in name and name.endswith(".zip"):
                            asset_url = a["browser_download_url"]
                            break
                    else:
                        if (
                            "ubuntu-x64" in name
                            and (name.endswith(".zip") or name.endswith(".tar.gz"))
                            and "vulkan" not in name
                            and "rocm" not in name
                            and "cuda" not in name
                        ):
                            asset_url = a["browser_download_url"]
                            break
                if asset_url:
                    break
            if not asset_url:
                raise RuntimeError(f"No prebuilt llama.cpp binary asset found for platform={sys.platform}")
            arc = llama_bin_dir / Path(asset_url).name
            urllib.request.urlretrieve(asset_url, str(arc))
            if arc.name.endswith(".tar.gz"):
                subprocess.run(["tar", "-xzf", str(arc), "-C", str(llama_bin_dir)], check=True)
            else:
                subprocess.run([sys.executable, "-m", "zipfile", "-e", str(arc), str(llama_bin_dir)], check=True)
            for cand in llama_bin_dir.rglob(quant_exe_name):
                if cand.is_file():
                    if not is_win:
                        os.chmod(cand, 0o755)
                    quant_bin = cand
                    break
            if not is_win:
                for so in llama_bin_dir.rglob("*.so*"):
                    os.chmod(so, 0o755)
        except Exception as exc:
            print(f"[WARN] Prebuilt {quant_exe_name} fetch failed ({exc}); building from source...", flush=True)
            build_dir = llama_repo / "build_cpu"
            subprocess.run(["cmake", "-B", str(build_dir), "-S", str(llama_repo), "-DGGML_CUDA=OFF"], check=True)
            subprocess.run(["cmake", "--build", str(build_dir), "--target", "llama-quantize", "-j", "8"], check=True)
            quant_bin = next((p for p in build_dir.rglob(quant_exe_name) if p.is_file()), None)

    final_gguf = bf16_gguf
    if quant_bin is not None:
        env = os.environ.copy()
        if is_win:
            env["PATH"] = f"{quant_bin.parent};{env.get('PATH', '')}"
        else:
            env["LD_LIBRARY_PATH"] = f"{quant_bin.parent}:{env.get('LD_LIBRARY_PATH', '')}"
        subprocess.run([str(quant_bin), str(bf16_gguf), str(q4_gguf), quant_type], check=True, env=env)
        bf16_gguf.unlink(missing_ok=True)
        final_gguf = q4_gguf

    qwen3_template = '''TEMPLATE """{{- $lastUserIdx := -1 -}}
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

    modelfile = gguf_dir / f"Modelfile.{MODEL_NAME}"
    modelfile.write_text(
        f"FROM ./{final_gguf.name}\n\n"
        f"{qwen3_template}\n\n"
        "PARAMETER stop <|im_start|>\n"
        "PARAMETER stop <|im_end|>\n"
        "PARAMETER temperature 0.25\n"
        "PARAMETER top_p 0.9\n"
        "PARAMETER top_k 20\n"
        "PARAMETER num_ctx 8192\n"
        "PARAMETER num_predict 4096\n",
        encoding="utf-8",
    )
    print(f"DOWNLOAD THESE GGUF FILE(S): ['{final_gguf} ({final_gguf.stat().st_size / 1e9:.2f} GB)']", flush=True)

    hf_token = os.getenv("HF_TOKEN", "").strip()
    if hf_token and HF_REPO_ID:
        from huggingface_hub import HfApi

        print(f"=== STAGE 4: Uploading {final_gguf.name} to HuggingFace ({HF_REPO_ID}) ===", flush=True)
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=HF_REPO_ID, repo_type="model", exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(final_gguf),
            path_in_repo=final_gguf.name,
            repo_id=HF_REPO_ID,
            repo_type="model",
        )
        api.upload_file(
            path_or_fileobj=str(modelfile),
            path_in_repo=modelfile.name,
            repo_id=HF_REPO_ID,
            repo_type="model",
        )
        if UPLOAD_MERGED_BF16 and merged_dir.exists():
            print(f"=== Uploading lossless bf16 safetensors to {HF_REPO_ID}/{MODEL_NAME}-bf16 ===", flush=True)
            api.upload_folder(
                folder_path=str(merged_dir),
                path_in_repo=f"{MODEL_NAME}-bf16",
                repo_id=HF_REPO_ID,
                repo_type="model",
            )
        print(f"=== UPLOAD COMPLETE: https://huggingface.co/{HF_REPO_ID}/resolve/main/{final_gguf.name} ===", flush=True)
    return final_gguf


def main() -> None:
    if torch.cuda.is_available():
        torch.cuda.set_device(LOCAL_RANK)

    if IS_MAIN:
        print(
            f"=== ScienceBot Trainer: MODEL_NAME={MODEL_NAME} BASE_MODEL={BASE_MODEL} "
            f"BASE_GGUF_FILE={BASE_GGUF_FILE or '-'} BASE_SUBFOLDER={BASE_SUBFOLDER or '-'} SKIP_SFT={SKIP_SFT} ===",
            flush=True,
        )
        print(f"=== SFT_FILE={SFT_FILE} | DPO_FILE={DPO_FILE} ===", flush=True)

    tok_src = TOKENIZER_MODEL if (BASE_GGUF_FILE or BASE_SUBFOLDER) else BASE_MODEL
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_sft_ckpt = os.getenv("SFT_GRAD_CKPT", os.getenv("GRAD_CKPT", "0")) == "1"
    use_dpo_ckpt = os.getenv("DPO_GRAD_CKPT", "1") == "1"
    model_kw: Dict[str, Any] = dict(
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": LOCAL_RANK},
        trust_remote_code=True,
        use_cache=False,
    )
    if BASE_GGUF_FILE:
        model_kw["gguf_file"] = BASE_GGUF_FILE
    if BASE_SUBFOLDER:
        model_kw["subfolder"] = BASE_SUBFOLDER
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **model_kw)
    if use_sft_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=int(os.getenv("LORA_R", "64")),
        lora_alpha=int(os.getenv("LORA_ALPHA", "128")),
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    # Stage 1: Multi-GPU DDP SFT (optional when SKIP_SFT=1 for continual <think>-only DPO)
    if not SKIP_SFT and Path(SFT_FILE).exists() and Path(SFT_FILE).stat().st_size > 0:
        sft_ds = load_dataset("json", data_files=SFT_FILE, split="train")

        def _fmt_sft(batch: Dict[str, List[Any]]) -> Dict[str, List[str]]:
            return {"text": [_render_qwen3_sft(msgs) for msgs in batch["messages"]]}

        sft_ds = sft_ds.map(_fmt_sft, batched=True, remove_columns=sft_ds.column_names)
        sft_cfg_params = inspect.signature(SFTConfig.__init__).parameters
        sft_cfg_kw: Dict[str, Any] = dict(
            output_dir=f"outputs_sft_{MODEL_NAME}",
            per_device_train_batch_size=int(os.getenv("SFT_BATCH", "4")),
            gradient_accumulation_steps=int(os.getenv("SFT_ACCUM", "2")),
            warmup_steps=int(os.getenv("SFT_WARMUP", "20")),
            num_train_epochs=float(os.getenv("SFT_EPOCHS", "2")),
            learning_rate=float(os.getenv("SFT_LR", "2e-4")),
            bf16=True,
            tf32=True,
            logging_steps=10,
            optim="adamw_torch_fused",
            lr_scheduler_type="cosine",
            ddp_find_unused_parameters=False,
            gradient_checkpointing=use_sft_ckpt,
            seed=42,
            save_strategy="no",
            report_to="none",
        )
        if use_sft_ckpt:
            sft_cfg_kw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
        if os.getenv("SFT_PACKING", "1") == "1" and "packing" in sft_cfg_params:
            sft_cfg_kw["packing"] = True
        if "dataset_text_field" in sft_cfg_params:
            sft_cfg_kw["dataset_text_field"] = "text"
        if "max_length" in sft_cfg_params:
            sft_cfg_kw["max_length"] = MAX_SEQ_LEN
        elif "max_seq_length" in sft_cfg_params:
            sft_cfg_kw["max_seq_length"] = MAX_SEQ_LEN

        sft_tr_params = inspect.signature(SFTTrainer.__init__).parameters
        sft_tr_kw: Dict[str, Any] = dict(model=model, train_dataset=sft_ds, args=SFTConfig(**sft_cfg_kw))
        if "processing_class" in sft_tr_params:
            sft_tr_kw["processing_class"] = tokenizer
        elif "tokenizer" in sft_tr_params:
            sft_tr_kw["tokenizer"] = tokenizer
        if "dataset_text_field" in sft_tr_params:
            sft_tr_kw["dataset_text_field"] = "text"
        if "max_seq_length" in sft_tr_params:
            sft_tr_kw["max_seq_length"] = MAX_SEQ_LEN

        if IS_MAIN:
            print(f"=== STAGE 1: MULTI-GPU DDP SFT ({len(sft_ds)} examples) ===", flush=True)
        SFTTrainer(**sft_tr_kw).train()
        del sft_tr_kw
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    elif IS_MAIN:
        print("=== STAGE 1: SKIPPED SFT (Continual <think>-Contrastive DPO Mode) ===", flush=True)

    # Stage 2: Multi-GPU DDP <think>-Contrastive DPO
    if Path(DPO_FILE).exists() and Path(DPO_FILE).stat().st_size > 0:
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
            print(f"=== STAGE 2: MULTI-GPU DDP DPO ({len(dpo_ds)} pairs) ===", flush=True)

        dpo_cfg_params = inspect.signature(DPOConfig.__init__).parameters
        if use_dpo_ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        dpo_max_len = int(os.getenv("DPO_MAX_LEN", str(MAX_SEQ_LEN)))
        dpo_cfg_kw: Dict[str, Any] = dict(
            output_dir=f"outputs_dpo_{MODEL_NAME}",
            per_device_train_batch_size=int(os.getenv("DPO_BATCH", "1")),
            gradient_accumulation_steps=int(os.getenv("DPO_ACCUM", "2")),
            num_train_epochs=float(os.getenv("DPO_EPOCHS", "1")),
            learning_rate=float(os.getenv("DPO_LR", "3e-6" if SKIP_SFT else "5e-6")),
            beta=float(os.getenv("DPO_BETA", "0.15" if SKIP_SFT else "0.1")),
            bf16=True,
            tf32=True,
            logging_steps=10,
            optim="adamw_torch_fused",
            ddp_find_unused_parameters=False,
            gradient_checkpointing=use_dpo_ckpt,
            seed=42,
            save_strategy="no",
            report_to="none",
        )
        if use_dpo_ckpt:
            dpo_cfg_kw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
        if "max_length" in dpo_cfg_params:
            dpo_cfg_kw["max_length"] = dpo_max_len
        if "max_prompt_length" in dpo_cfg_params:
            dpo_cfg_kw["max_prompt_length"] = MAX_PROMPT_LEN

        dpo_tr_params = inspect.signature(DPOTrainer.__init__).parameters
        dpo_tr_kw: Dict[str, Any] = dict(model=model, ref_model=None, train_dataset=dpo_ds, args=DPOConfig(**dpo_cfg_kw))
        if "processing_class" in dpo_tr_params:
            dpo_tr_kw["processing_class"] = tokenizer
        elif "tokenizer" in dpo_tr_params:
            dpo_tr_kw["tokenizer"] = tokenizer
        DPOTrainer(**dpo_tr_kw).train()

    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    if IS_MAIN:
        print("=== STAGE 3: Merging LoRA & Exporting Q4_K_M GGUF ===", flush=True)
        merged = model.merge_and_unload()
        merged_dir = Path(OUT_MERGED)
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        _export_gguf(merged_dir, Path(OUT_GGUF))


if __name__ == "__main__":
    main()
