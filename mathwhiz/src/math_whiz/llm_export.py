"""LLM SFT/DPO Fine-Tune Exporter, Ollama Modelfile Builder & LoRA Recipe Generator.

Consolidates verified `theorem_runs` + `frontier_conjectures` + `lean_prover`
trajectories from `ExperienceStore` into clean deduplicated SFT & DPO JSONL
datasets plus a ready-to-run Ollama Modelfile and PEFT/LoRA training script.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from math_whiz.memory import ExperienceStore


def export_llm_finetune_bundle(
    store: ExperienceStore,
    *,
    out_dir: str | Path = "data/finetune",
    base_hf_model: str = "Qwen/Qwen2.5-Math-7B-Instruct",
    base_ollama_model: str = "qwen2.5-math:7b",
) -> dict[str, Any]:
    """Export unified SFT/DPO theorem datasets, Ollama Modelfile, and LoRA training starter script."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    # Pull all proved/refuted theorems + Stage 7/8 frontier DAG records + proved Stage 8/9 queue items
    thms = store.list_theorem_runs(status="ALL", limit=50000)
    frontier_rows = store.list_frontier_conjectures(status="ALL", limit=10000)
    stage8_rows = store.fetch_stage8_queue(status="PROVED", limit=20000)

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    seen_sft: set[str] = set()
    seen_dpo: set[str] = set()
    stage8_exported = 0
    geometry_sft_count = 0
    defi_sft_count = 0

    for r in thms:
        if r.get("status") not in ("PROVED", "REFUTED"):
            continue
        msgs = r.get("sft_messages") or []
        if msgs:
            sig = str(r.get("canonical_sig") or r.get("statement") or len(sft_rows))
            if sig not in seen_sft:
                seen_sft.add(sig)
                if str(r.get("rung") or "") == "defi_z3":
                    defi_sft_count += 1
                sft_rows.append(
                    {
                        "id": sig,
                        "rung": r.get("rung", "rung2"),
                        "lean4_verified": bool(r.get("lean4_verified")),
                        "messages": msgs,
                    }
                )
        for pair in r.get("contrastive_pairs") or []:
            prompt = str(pair.get("prompt") or r.get("statement") or "")
            chosen = str(pair.get("chosen") or "")
            rejected = str(pair.get("rejected") or "")
            if prompt and chosen and rejected:
                d_sig = f"{prompt}::{chosen[:64]}"
                if d_sig not in seen_dpo:
                    seen_dpo.add(d_sig)
                    dpo_rows.append(
                        {
                            "prompt": prompt,
                            "chosen": chosen,
                            "rejected": rejected,
                            "rung": r.get("rung", "rung2"),
                        }
                    )

    for fr in frontier_rows:
        if fr.get("status") != "PROVED" or not fr.get("lean4_verified"):
            continue
        sig = str(fr.get("signature") or fr.get("title"))
        if sig not in seen_sft and fr.get("lean4_code"):
            seen_sft.add(sig)
            sft_rows.append(
                {
                    "id": sig,
                    "rung": fr.get("rung", "stage7_frontier"),
                    "lean4_verified": True,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are Math Whiz Formal Prover. Write sorry-free Lean 4 + Mathlib proofs.",
                        },
                        {"role": "user", "content": str(fr.get("statement", ""))},
                        {"role": "assistant", "content": f"```lean\n{str(fr.get('lean4_code', '')).strip()}\n```"},
                    ],
                }
            )

    for s8 in stage8_rows:
        code = str(s8.get("proof_code") or "").strip()
        if not code or "sorry" in code:
            continue
        sig = str(s8.get("signature") or s8.get("title") or len(sft_rows))
        if sig in seen_sft:
            continue
        seen_sft.add(sig)
        trk = str(s8.get("track") or "stage8")
        dom = str(s8.get("domain") or "open_research")
        if dom == "euclidean_geometry" or trk == "euclidean_geometry":
            geometry_sft_count += 1
        if dom == "defi_invariants" or trk == "defi_invariants":
            defi_sft_count += 1
        stage8_exported += 1
        sft_rows.append(
            {
                "id": sig,
                "rung": f"stage8:{trk}",
                "domain": dom,
                "lean4_verified": True,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are Math Whiz Formal Prover. Write sorry-free Lean 4 + Mathlib proofs.",
                    },
                    {"role": "user", "content": f"Prove ({dom}): {s8.get('statement') or s8.get('title') or ''}"},
                    {"role": "assistant", "content": f"```lean\n{code}\n```"},
                ],
            }
        )

    sft_path = target / "math_whiz_sft_all.jsonl"
    dpo_path = target / "math_whiz_dpo_all.jsonl"
    sft_path.write_text("\n".join(json.dumps(x) for x in sft_rows) + ("\n" if sft_rows else ""), encoding="utf-8")
    dpo_path.write_text("\n".join(json.dumps(x) for x in dpo_rows) + ("\n" if dpo_rows else ""), encoding="utf-8")

    modelfile_path = target / "Modelfile.mathwhiz"
    modelfile_src = (
        f"FROM {base_ollama_model}\n"
        "PARAMETER temperature 0.0\n"
        'SYSTEM """You are the Math Whiz Autoformalizer and Lean 4 Mathlib Prover.\n'
        "When translating English problems, output strict ASCII JSON with keys: "
        "problem_kind, equations, lhs_str, rhs_str, strict, domain, integer_vars, "
        "positive_vars, rung3_params, target_quantity, target_aggregator, lean4_code.\n"
        'When proving theorems in Lean 4, NEVER use sorry, admit, or custom axioms."""\n'
    )
    modelfile_path.write_text(modelfile_src, encoding="utf-8")

    lora_script_path = target / "train_lora_mathwhiz.py"
    lora_src = (
        '"""Ready-to-run LoRA SFT script generated from Math Whiz verified proof traces."""\n\n'
        "from datasets import load_dataset\n"
        "from peft import LoraConfig\n"
        "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
        "from trl import SFTConfig, SFTTrainer\n\n"
        f'MODEL_ID = "{base_hf_model}"\n'
        f'DATASET_PATH = "{sft_path.as_posix()}"\n'
        f'OUT_DIR = "{(target / "lora_checkpoint").as_posix()}"\n\n'
        "def main() -> None:\n"
        '    ds = load_dataset("json", data_files=DATASET_PATH, split="train")\n'
        "    tok = AutoTokenizer.from_pretrained(MODEL_ID)\n"
        "    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)\n"
        '    lora = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")\n'
        "    cfg = SFTConfig(output_dir=OUT_DIR, num_train_epochs=2, per_device_train_batch_size=2, learning_rate=2e-4)\n"
        "    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, peft_config=lora, tokenizer=tok)\n"
        "    trainer.train()\n"
        "    trainer.save_model(OUT_DIR)\n\n"
        'if __name__ == "__main__":\n'
        "    main()\n"
    )
    lora_script_path.write_text(lora_src, encoding="utf-8")

    return {
        "sft_count": len(sft_rows),
        "dpo_count": len(dpo_rows),
        "stage8_exported": stage8_exported,
        "geometry_sft_count": geometry_sft_count,
        "defi_sft_count": defi_sft_count,
        "sft_path": str(sft_path),
        "dpo_path": str(dpo_path),
        "modelfile_path": str(modelfile_path),
        "lora_script_path": str(lora_script_path),
    }
