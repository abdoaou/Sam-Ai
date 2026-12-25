#!/usr/bin/env python3
"""CPU-only end-to-end plumbing check for Sam's training, adapter inference, and merge code.

It builds a TINY randomly initialised Qwen2 model (2 layers, hidden 64) that uses the real
Qwen2.5 tokenizer and chat template, then runs:
  1. train.common.run_sft_qlora (TRL SFTTrainer + PEFT LoRA, 20 smoke steps)
  2. app.llm_local.LocalLLMClient with base and chat adapters (incl. the fail-loud check)
  3. train.merge_and_export.merge_lora_to_hf

The model is NOT trained in any meaningful sense, so its outputs are gibberish and say nothing
about quality. This only proves that the code paths run with the installed library versions.
Needs internet access once, to download the Qwen2.5-0.5B-Instruct tokenizer.

Usage:  python scripts/cpu_smoke_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

WORK = ROOT_DIR / "checkpoints" / "cpu_smoke"
TOKENIZER_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def build_tiny_base(base_dir: Path) -> None:
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    cfg = Qwen2Config(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
    )
    Qwen2ForCausalLM(cfg).save_pretrained(base_dir)
    tok.save_pretrained(base_dir)


def main() -> int:
    from app.llm_local import LocalLLMClient
    from train.common import run_sft_qlora, to_prompt_completion
    from train.merge_and_export import merge_lora_to_hf

    base_dir = WORK / "tiny_base"
    if not (base_dir / "config.json").exists():
        print("[smoke] building tiny base model ...")
        build_tiny_base(base_dir)

    dialogue = {
        "messages": [
            {"role": "system", "content": "You are Sam, a reflective interviewer."},
            {"role": "user", "content": "I feel low most days."},
            {"role": "assistant", "content": "That sounds heavy. How long has this been going on?"},
            {"role": "user", "content": "About three weeks."},
            {"role": "assistant", "content": "Thank you for sharing that. What helps even a little?"},
        ]
    }
    rows = [dialogue] * 24
    pc = to_prompt_completion(rows)
    print(f"[smoke] prompt-completion examples: {len(pc)} (from {len(rows)} dialogues)")

    cfg = {
        "base_model": str(base_dir),
        "output_dir": str(WORK / "tiny_chat"),
        "use_4bit": False,
        "lora_r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.05,
        "lora_target_modules": ["q_proj", "v_proj"],
        "max_seq_length": 256,
        "num_train_epochs": 1,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 2,
        "learning_rate": 1e-3,
        "report_to": "none",
        "gradient_checkpointing": False,
        "save_steps": 10,
        "eval_steps": 10,
        "logging_steps": 2,
        "seed": 42,
    }
    print("[smoke] training (20 steps) ...")
    summary = run_sft_qlora(cfg, rows, rows[:4], smoke_test=True)
    adapter_dir = Path(summary["adapter_dir"])
    assert summary["global_step"] == 20, summary["global_step"]
    assert (adapter_dir / "adapter_config.json").exists()
    print(f"[smoke] OK train: steps={summary['global_step']} loss={summary['train_loss']:.3f} adapter={adapter_dir}")

    llm = LocalLLMClient(
        backend="transformers_4bit", base_model=str(base_dir), chat_adapter=str(adapter_dir)
    )
    msgs = [{"role": "system", "content": "You are Sam."}, {"role": "user", "content": "I feel low."}]
    llm.generate(msgs, role="chat", adapter="base")
    llm.generate(msgs, role="chat", adapter="chat")
    try:
        llm.generate(msgs, role="assessor", adapter="assessor")
    except RuntimeError:
        print("[smoke] OK inference: base + chat adapters run; missing assessor adapter fails loudly")
    else:
        raise AssertionError("missing adapter did not raise")

    merged = merge_lora_to_hf(adapter_dir, WORK / "tiny_merged", base_model_override=str(base_dir))
    assert (merged / "config.json").exists()
    print(f"[smoke] OK merge: {merged}")
    print("[smoke] ALL CPU PLUMBING CHECKS PASSED (outputs are meaningless: random weights)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
