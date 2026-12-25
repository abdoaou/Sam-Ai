#!/usr/bin/env python3
"""Fine-tune the `sam-chat` LoRA adapter (or shared `multitask` adapter).

Trains on Stream A (cleaned public counseling conversations) + Stream B dialogue turns
(synthetic clinical interviews + crisis safety responses) with loss computed on assistant
tokens only.

Supports:
- `--smoke-test`: verifies the full pipeline on 50 examples for 20 steps in minutes
  (auto-generates a small synthetic split if processed data does not exist yet).
- `--adapter-mode separate|multitask`: optionally mixes Stream C assessor pairs into a
  single multi-task adapter for ablation comparison in `eval/run_eval.py`.

Usage:
    python train/train_chat.py --config configs/train_chat.yaml --smoke-test
    python train/train_chat.py --config configs/train_chat.yaml
    python train/train_chat.py --config configs/train_chat.yaml --adapter-mode multitask
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.generate_synthetic import generate_synthetic_dataset
from data.prepare_assessor_data import prepare_assessor_dataset
from data.prepare_chat_data import prepare_chat_dataset
from train.common import load_jsonl_messages, load_yaml_config, run_sft_qlora


def _ensure_smoke_data(cfg: dict) -> tuple[Path, Path]:
    """Ensure chat train/val JSONL exist for --smoke-test even on a fresh checkout."""
    train_path = ROOT_DIR / cfg["train_file"]
    val_path = ROOT_DIR / cfg["val_file"]
    if train_path.exists() and val_path.exists():
        return train_path, val_path

    print("[train_chat] Processed chat data not found; generating 65 synthetic dialogues for smoke test...")
    proc_dir = ROOT_DIR / "data" / "processed"
    syn_path = proc_dir / "synthetic_dialogues.jsonl"
    generate_synthetic_dataset(num_dialogues=65, backend="template", output_path=syn_path, seed=42)
    prepare_chat_dataset(raw_dir=ROOT_DIR / "data" / "raw", output_dir=proc_dir, synthetic_path=syn_path, seed=42)
    prepare_assessor_dataset(synthetic_path=syn_path, output_dir=proc_dir, seed=42)
    return train_path, val_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune sam-chat (or multitask) QLoRA adapter.")
    parser.add_argument("--config", default=str(ROOT_DIR / "configs" / "train_chat.yaml"))
    parser.add_argument("--base-model", default=None, help="Override base_model from YAML.")
    parser.add_argument("--output-dir", default=None, help="Override output_dir from YAML.")
    parser.add_argument("--adapter-mode", choices=["separate", "multitask"], default=None)
    parser.add_argument("--smoke-test", action="store_true", help="Train 20 steps on 50 examples.")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate config & data loading without training.")
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    if args.base_model:
        cfg["base_model"] = args.base_model
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.adapter_mode:
        cfg["adapter_mode"] = args.adapter_mode

    if args.smoke_test:
        train_path, val_path = _ensure_smoke_data(cfg)
    else:
        train_path = ROOT_DIR / cfg["train_file"]
        val_path = ROOT_DIR / cfg["val_file"]

    train_rows = load_jsonl_messages(train_path, max_examples=50 if args.smoke_test else None)
    val_rows = load_jsonl_messages(val_path, max_examples=10 if args.smoke_test else None)

    if cfg.get("adapter_mode") == "multitask":
        a_train = ROOT_DIR / cfg.get("multitask_assessor_train_file", "data/processed/assessor_train.jsonl")
        a_val = ROOT_DIR / cfg.get("multitask_assessor_val_file", "data/processed/assessor_val.jsonl")
        if a_train.exists():
            train_rows.extend(load_jsonl_messages(a_train, max_examples=25 if args.smoke_test else None))
        if a_val.exists():
            val_rows.extend(load_jsonl_messages(a_val, max_examples=5 if args.smoke_test else None))
        rng = random.Random(int(cfg.get("seed", 42)))
        rng.shuffle(train_rows)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "experiment": cfg.get("experiment_name"),
                    "adapter_mode": cfg.get("adapter_mode"),
                    "base_model": cfg.get("base_model"),
                    "train_examples": len(train_rows),
                    "val_examples": len(val_rows),
                    "smoke_test": args.smoke_test,
                },
                indent=2,
            )
        )
        return 0

    summary = run_sft_qlora(
        cfg=cfg,
        train_rows=train_rows,
        val_rows=val_rows,
        smoke_test=args.smoke_test,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "log_history"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
