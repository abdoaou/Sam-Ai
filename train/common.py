"""Shared QLoRA SFT training utilities for sam-chat, sam-assessor, and multitask mode.

Implements:
- Deterministic seeding across Python, NumPy, PyTorch, and CUDA
- YAML config loading + CLI overrides
- Assistant-only loss via TRL prompt-completion data (each assistant turn is a completion)
- TRL SFTTrainer + PEFT QLoRA (4-bit NF4 double-quant, cosine LR, gradient checkpointing,
  bf16 auto-detection, val eval, checkpoint resume, early stopping, TensorBoard/W&B logging)
- Optional Unsloth acceleration on Linux/WSL2
- `--smoke-test` mode (50 examples, 20 steps) for fast end-to-end verification
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Training config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_jsonl_messages(path: str | Path, max_examples: int | None = None) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}. Run data preparation scripts first."
        )
    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if "messages" in row and isinstance(row["messages"], list):
                rows.append({"messages": row["messages"]})
            if max_examples is not None and len(rows) >= max_examples:
                break
    return rows


def to_prompt_completion(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert {"messages": [...]} rows into TRL conversational prompt-completion examples.

    Every assistant turn becomes its own example: prompt = everything before it (system + history),
    completion = that assistant turn. TRL computes loss on the completion only for prompt-completion
    data (completion_only_loss defaults to True), so the model learns Sam's replies / the assessor
    JSON and not the patient's text. This replaces DataCollatorForCompletionOnlyLM, which is not
    available in current TRL releases.
    """
    out: list[dict[str, Any]] = []
    for row in rows:
        msgs = row["messages"]
        for idx, msg in enumerate(msgs):
            if msg["role"] != "assistant" or idx == 0:
                continue
            prompt = [{"role": m["role"], "content": m["content"]} for m in msgs[:idx]]
            out.append({"prompt": prompt, "completion": [{"role": "assistant", "content": msg["content"]}]})
    return out


def run_sft_qlora(
    cfg: dict[str, Any],
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    smoke_test: bool = False,
    resume_from_checkpoint: str | None = None,
) -> dict[str, Any]:
    """Execute TRL SFTTrainer + PEFT QLoRA fine-tuning end to end."""
    try:
        from datasets import Dataset
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            EarlyStoppingCallback,
        )
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "Full training dependencies (transformers, peft, trl, datasets, bitsandbytes) are "
            "required. Install them with: pip install -r requirements.txt"
        ) from exc

    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    has_cuda = bool(torch is not None and torch.cuda.is_available())
    use_bf16 = bool(has_cuda and torch.cuda.is_bf16_supported())
    use_fp16 = bool(has_cuda and not use_bf16)
    use_4bit = bool(cfg.get("use_4bit", True)) and has_cuda

    model_name = str(cfg["base_model"])
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    if smoke_test:
        train_rows = train_rows[:50]
        val_rows = val_rows[:10] if val_rows else train_rows[:10]

    train_pc = to_prompt_completion(train_rows)
    val_pc = to_prompt_completion(val_rows) if val_rows else []
    if not train_pc:
        raise ValueError("No assistant turns found in training rows; nothing to learn from.")
    train_ds = Dataset.from_list(train_pc)
    val_ds = Dataset.from_list(val_pc) if val_pc else None

    use_unsloth = bool(cfg.get("use_unsloth", False)) and has_cuda
    model = None
    tokenizer = None

    if use_unsloth:
        try:
            from unsloth import FastLanguageModel

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_name,
                max_seq_length=int(cfg.get("max_seq_length", 2048)),
                dtype=None,
                load_in_4bit=use_4bit,
            )
            model = FastLanguageModel.get_peft_model(
                model,
                r=int(cfg.get("lora_r", 32)),
                lora_alpha=int(cfg.get("lora_alpha", 64)),
                lora_dropout=float(cfg.get("lora_dropout", 0.05)),
                target_modules=list(cfg.get("lora_target_modules", [])),
                use_gradient_checkpointing="unsloth",
                random_state=seed,
            )
            peft_config = None
        except ImportError:
            print("[train] Unsloth not installed; falling back to standard Transformers + PEFT.")
            use_unsloth = False

    if not use_unsloth:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=bool(cfg.get("trust_remote_code", False)),
            use_fast=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        quant_config = None
        if use_4bit:
            compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=str(cfg.get("bnb_4bit_quant_type", "nf4")),
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=bool(cfg.get("bnb_4bit_use_double_quant", True)),
            )

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": bool(cfg.get("trust_remote_code", False)),
        }
        if quant_config is not None:
            model_kwargs["quantization_config"] = quant_config
            model_kwargs["device_map"] = "auto"
        elif has_cuda:
            model_kwargs["dtype"] = torch.bfloat16 if use_bf16 else torch.float16
            model_kwargs["device_map"] = "auto"

        model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        model.config.use_cache = False

        if use_4bit:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
            )

        peft_config = LoraConfig(
            r=int(cfg.get("lora_r", 32)),
            lora_alpha=int(cfg.get("lora_alpha", 64)),
            lora_dropout=float(cfg.get("lora_dropout", 0.05)),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(
                cfg.get(
                    "lora_target_modules",
                    ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                )
            ),
        )

    assert tokenizer is not None and model is not None

    max_steps = 20 if smoke_test else -1
    eval_steps = 10 if smoke_test else int(cfg.get("eval_steps", 100))
    save_steps = 10 if smoke_test else int(cfg.get("save_steps", 100))
    logging_steps = 2 if smoke_test else int(cfg.get("logging_steps", 10))
    max_seq_len = min(512, int(cfg.get("max_seq_length", 2048))) if smoke_test else int(cfg.get("max_seq_length", 2048))

    sft_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=float(cfg.get("num_train_epochs", 3)),
        max_steps=max_steps,
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 1)),
        per_device_eval_batch_size=int(cfg.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=2 if smoke_test else int(cfg.get("gradient_accumulation_steps", 16)),
        learning_rate=float(cfg.get("learning_rate", 1.5e-4)),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
        warmup_steps=2 if smoke_test else int(cfg.get("warmup_steps", 100)),  # warmup_ratio was removed in transformers 5
        lr_scheduler_type=str(cfg.get("lr_scheduler_type", "cosine")),
        max_grad_norm=float(cfg.get("max_grad_norm", 0.3)),
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        packing=False,  # Always off for multi-turn dialogues
        max_length=max_seq_len,  # renamed from max_seq_length in current TRL
        logging_steps=logging_steps,
        eval_strategy="steps" if val_ds is not None else "no",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=int(cfg.get("save_total_limit", 3)),
        load_best_model_at_end=bool(val_ds is not None),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=[str(cfg.get("report_to", "tensorboard"))],
        seed=seed,
        data_seed=seed,
    )

    callbacks = []
    if val_ds is not None and not smoke_test:
        patience = int(cfg.get("early_stopping_patience", 3))
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=patience))

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=callbacks,
    )

    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(str(output_dir / "final_adapter"))
    tokenizer.save_pretrained(str(output_dir / "final_adapter"))

    summary = {
        "experiment_name": cfg.get("experiment_name"),
        "base_model": model_name,
        "adapter_mode": cfg.get("adapter_mode", "separate"),
        "smoke_test": smoke_test,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "train_loss": float(train_result.training_loss),
        "global_step": int(train_result.global_step),
        "log_history": trainer.state.log_history,
        "adapter_dir": str(output_dir / "final_adapter"),
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
