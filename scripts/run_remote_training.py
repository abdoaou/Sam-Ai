#!/usr/bin/env python3
"""End-to-end Remote Desktop / Lab GPU training & export orchestrator for Sam.

Designed specifically for running unattended on a remote GPU workstation (Windows RDP,
WSL2, or Linux SSH):
- Automatically runs `scripts/check_gpu.py --write-configs` to match the remote GPU VRAM.
- Supports custom `--hf-cache-dir` (recommended: local SSD outside OneDrive/home quota).
- Automatically resumes from the latest `checkpoint-*` when `--resume` is passed so RDP
  disconnects or lab timeouts never lose training progress.
- Writes timestamped logs to `runs/remote_pipeline.log` for easy monitoring after reconnect.
- Stages: `data` -> `smoke` -> `train` -> `export` -> `eval` (or `all`).

Usage:
    # Full overnight pipeline on a remote GPU desktop:
    python scripts/run_remote_training.py --stage all --resume --hf-cache-dir D:/hf_cache

    # Quick 5-minute verification on the remote desktop first:
    python scripts/run_remote_training.py --stage smoke --hf-cache-dir D:/hf_cache

    # Train only (after data is prepared), including multi-task ablation:
    python scripts/run_remote_training.py --stage train --include-multitask --resume
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def find_latest_checkpoint(checkpoint_root: Path) -> Path | None:
    """Return the highest-step `checkpoint-*` directory inside `checkpoint_root`, if any."""
    if not checkpoint_root.exists():
        return None
    candidates: list[tuple[int, Path]] = []
    for p in checkpoint_root.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            suffix = p.name.split("-", 1)[1]
            if suffix.isdigit():
                candidates.append((int(suffix), p))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def run_step(cmd: list[str], env: dict[str, str], log_file: Path, dry_run: bool = False) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    cmd_str = " ".join(cmd)
    header = f"\n[{ts}] >>> {cmd_str}\n"
    print(header, flush=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(header)

    if dry_run:
        return

    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    with log_file.open("a", encoding="utf-8") as lf:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
    rc = proc.wait()
    elapsed = time.time() - t0
    footer = f"[done in {elapsed:.1f}s | exit_code={rc}]\n"
    print(footer, flush=True)
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(footer)
    if rc != 0:
        raise RuntimeError(f"Step failed with exit code {rc}: {cmd_str}")


def build_stage_commands(args: argparse.Namespace) -> list[list[str]]:
    py = sys.executable
    cmds: list[list[str]] = []

    # Always inspect GPU & auto-configure configs/*.yaml first
    gpu_cmd = [py, "scripts/check_gpu.py"]
    if not args.keep_configs:
        gpu_cmd.append("--write-configs")
    cmds.append(gpu_cmd)

    stages = (
        ["data", "smoke", "train", "export", "eval"]
        if args.stage == "all"
        else [args.stage]
    )

    if "data" in stages:
        if not args.skip_download:
            cmds.append([py, "data/download_datasets.py"])
        cmds.append(
            [
                py,
                "data/generate_synthetic.py",
                "--num-dialogues",
                str(args.num_dialogues),
                "--backend",
                args.synthetic_backend,
            ]
        )
        cmds.append([py, "data/prepare_chat_data.py"])
        cmds.append([py, "data/prepare_assessor_data.py"])

    if "smoke" in stages:
        cmds.append(
            [
                py,
                "train/train_chat.py",
                "--config",
                "configs/train_chat.yaml",
                "--output-dir",
                "checkpoints/smoke-chat",
                "--smoke-test",
            ]
        )
        cmds.append(
            [
                py,
                "train/train_assessor.py",
                "--config",
                "configs/train_assessor.yaml",
                "--output-dir",
                "checkpoints/smoke-assessor",
                "--smoke-test",
            ]
        )

    if "train" in stages:
        chat_cmd = [py, "train/train_chat.py", "--config", "configs/train_chat.yaml"]
        if args.resume:
            latest = find_latest_checkpoint(ROOT_DIR / "checkpoints" / "sam-chat")
            if latest:
                chat_cmd.extend(["--resume-from-checkpoint", str(latest)])
        cmds.append(chat_cmd)

        assessor_cmd = [py, "train/train_assessor.py", "--config", "configs/train_assessor.yaml"]
        if args.resume:
            latest = find_latest_checkpoint(ROOT_DIR / "checkpoints" / "sam-assessor")
            if latest:
                assessor_cmd.extend(["--resume-from-checkpoint", str(latest)])
        cmds.append(assessor_cmd)

        if args.include_multitask:
            mt_cmd = [
                py,
                "train/train_chat.py",
                "--config",
                "configs/train_chat.yaml",
                "--adapter-mode",
                "multitask",
                "--output-dir",
                "checkpoints/sam-multitask",
            ]
            if args.resume:
                latest = find_latest_checkpoint(ROOT_DIR / "checkpoints" / "sam-multitask")
                if latest:
                    mt_cmd.extend(["--resume-from-checkpoint", str(latest)])
            cmds.append(mt_cmd)

    if "export" in stages:
        for role, adapter_dir, out_dir in [
            ("chat", "checkpoints/sam-chat/final_adapter", "exports/sam-chat"),
            ("assessor", "checkpoints/sam-assessor/final_adapter", "exports/sam-assessor"),
        ]:
            exp_cmd = [
                py,
                "train/merge_and_export.py",
                "--adapter",
                adapter_dir,
                "--output",
                out_dir,
                "--quantize",
                args.quantize,
                "--role",
                role,
            ]
            if args.llama_cpp_dir:
                exp_cmd.extend(["--llama-cpp-dir", args.llama_cpp_dir])
            cmds.append(exp_cmd)

    if "eval" in stages:
        eval_cmd = [
            py,
            "eval/run_eval.py",
            "--mode",
            args.eval_mode,
            "--chat-adapter",
            "checkpoints/sam-chat/final_adapter",
            "--assessor-adapter",
            "checkpoints/sam-assessor/final_adapter",
            "--output-dir",
            "eval/results",
        ]
        if args.daic_woz_dir:
            eval_cmd.extend(["--daic-woz-dir", args.daic_woz_dir])
        cmds.append(eval_cmd)

    return cmds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Remote Desktop GPU training & export runner for Sam.")
    parser.add_argument(
        "--stage",
        choices=["all", "data", "smoke", "train", "export", "eval"],
        default="all",
        help="Pipeline stage to execute.",
    )
    parser.add_argument("--resume", action="store_true", help="Auto-resume from latest checkpoint-* if present.")
    parser.add_argument("--keep-configs", action="store_true", help="Do not overwrite configs/*.yaml from check_gpu.py.")
    parser.add_argument("--skip-download", action="store_true", help="Skip HuggingFace public dataset downloads.")
    parser.add_argument("--num-dialogues", type=int, default=3000, help="Number of Stream B synthetic dialogues.")
    parser.add_argument(
        "--synthetic-backend",
        choices=["template", "transformers", "vllm"],
        default="transformers",
        help="Synthetic dialogue generator. 'transformers' = LLM-naturalised via the local base model (chosen "
        "by the project owner); use 'template' only for a fast deterministic run.",
    )
    parser.add_argument("--include-multitask", action="store_true", help="Also train single multitask adapter ablation.")
    parser.add_argument("--quantize", default="q4_k_m", help="GGUF quantization format.")
    parser.add_argument("--llama-cpp-dir", default=None, help="Path to local llama.cpp directory on remote desktop.")
    parser.add_argument("--eval-mode", choices=["local_llm", "offline"], default="local_llm")
    parser.add_argument("--daic-woz-dir", default=None, help="Optional local DAIC-WOZ path for PHQ-8 correlation.")
    parser.add_argument("--hf-cache-dir", default=None, help="Optional fast local SSD directory for HF_HOME cache.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without executing.")
    args = parser.parse_args(argv)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if args.hf_cache_dir:
        cache_path = Path(args.hf_cache_dir)
        if not args.dry_run:  # a dry run must not touch the filesystem
            cache_path.mkdir(parents=True, exist_ok=True)
        env["HF_HOME"] = str(cache_path)
        env["HF_DATASETS_CACHE"] = str(cache_path / "datasets")

    # Warn if running inside OneDrive on Windows (multi-GB checkpoints slow down OneDrive sync)
    if "onedrive" in str(ROOT_DIR).lower():
        print(
            "[WARNING] Project path appears to be inside OneDrive. On your remote desktop, "
            "place the repo on a local non-synced SSD folder (e.g., C:\\sam or D:\\sam) "
            "before full training to avoid OneDrive syncing multi-GB checkpoints.",
            flush=True,
        )

    log_file = ROOT_DIR / "runs" / "remote_pipeline.log"
    cmds = build_stage_commands(args)
    for cmd in cmds:
        run_step(cmd, env=env, log_file=log_file, dry_run=args.dry_run)

    print(f"\n[remote_pipeline] All requested stages completed. Log saved to: {log_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
