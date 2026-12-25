#!/usr/bin/env python3
"""Hardware inspection & training config recommender for Sam.

Prints GPU name, VRAM, CUDA version, bf16 support, and recommends a QLoRA/LoRA
training configuration tailored to the detected hardware.

Usage:
    python scripts/check_gpu.py
    python scripts/check_gpu.py --json
    python scripts/check_gpu.py --simulate-vram 8
    python scripts/check_gpu.py --write-configs
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


@dataclass
class HardwareInfo:
    os_name: str
    python_version: str
    torch_version: str
    cuda_available: bool
    cuda_version: str
    gpu_count: int
    gpu_name: str
    vram_gb: float
    bf16_supported: bool
    recommended_backend: str


@dataclass
class RecommendedConfig:
    tier: str
    base_model: str
    alternative_models: list[str]
    quantization: str
    use_4bit: bool
    chat_max_seq_length: int
    assessor_max_seq_length: int
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    lora_r: int
    lora_alpha: int
    compute_dtype: str
    estimated_vram_gb: str
    notes: str


def _query_nvidia_smi() -> tuple[str, float, str] | None:
    """Fallback GPU probe using nvidia-smi if torch lacks CUDA."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.check_output(
            [
                smi,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 2:
            name = parts[0]
            vram_gb = round(float(parts[1]) / 1024.0, 2)
            driver = parts[2] if len(parts) >= 3 else "unknown"
            return name, vram_gb, f"driver {driver} (torch CPU build)"
    except Exception:
        return None
    return None


def detect_hardware(simulate_vram_gb: float | None = None) -> HardwareInfo:
    """Detect GPU, VRAM, CUDA, and PyTorch capabilities."""
    os_name = f"{platform.system()} {platform.release()}"
    python_version = platform.python_version()
    torch_version = getattr(torch, "__version__", "not installed") if torch else "not installed"

    if simulate_vram_gb is not None:
        bf16 = simulate_vram_gb >= 12.0
        backend = "vllm" if (platform.system() == "Linux" and simulate_vram_gb >= 12.0) else "transformers_4bit"
        return HardwareInfo(
            os_name=os_name,
            python_version=python_version,
            torch_version=torch_version,
            cuda_available=simulate_vram_gb > 0,
            cuda_version="12.1 (simulated)" if simulate_vram_gb > 0 else "none",
            gpu_count=1 if simulate_vram_gb > 0 else 0,
            gpu_name=f"Simulated NVIDIA GPU ({simulate_vram_gb:.1f} GB)" if simulate_vram_gb > 0 else "CPU Only (simulated)",
            vram_gb=float(simulate_vram_gb),
            bf16_supported=bf16,
            recommended_backend=backend if simulate_vram_gb > 0 else "llama_cpp_or_cpu",
        )

    if torch is not None and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024**3), 2)
        bf16 = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        backend = "vllm" if (platform.system() == "Linux" and vram_gb >= 12.0) else "transformers_4bit"
        return HardwareInfo(
            os_name=os_name,
            python_version=python_version,
            torch_version=torch_version,
            cuda_available=True,
            cuda_version=str(torch.version.cuda or "unknown"),
            gpu_count=torch.cuda.device_count(),
            gpu_name=props.name,
            vram_gb=vram_gb,
            bf16_supported=bf16,
            recommended_backend=backend,
        )

    smi_info = _query_nvidia_smi()
    if smi_info is not None:
        name, vram_gb, cuda_note = smi_info
        return HardwareInfo(
            os_name=os_name,
            python_version=python_version,
            torch_version=torch_version,
            cuda_available=False,
            cuda_version=cuda_note,
            gpu_count=1,
            gpu_name=name,
            vram_gb=vram_gb,
            bf16_supported=False,
            recommended_backend="transformers_4bit (reinstall CUDA PyTorch)",
        )

    return HardwareInfo(
        os_name=os_name,
        python_version=python_version,
        torch_version=torch_version,
        cuda_available=False,
        cuda_version="none",
        gpu_count=0,
        gpu_name="No CUDA GPU detected (CPU mode)",
        vram_gb=0.0,
        bf16_supported=False,
        recommended_backend="llama_cpp_or_cpu",
    )


def recommend_config(hw: HardwareInfo) -> RecommendedConfig:
    """Map detected VRAM & hardware capabilities to a concrete training profile."""
    compute_dtype = "bfloat16" if hw.bf16_supported else "float16"

    if hw.vram_gb <= 0:
        return RecommendedConfig(
            tier="cpu_only_dev",
            base_model="Qwen/Qwen2.5-3B-Instruct",
            alternative_models=["Qwen/Qwen2.5-1.5B-Instruct", "meta-llama/Llama-3.2-3B-Instruct"],
            quantization="GGUF q4_k_m for local CPU inference; use a CUDA GPU for full fine-tuning",
            use_4bit=False,
            chat_max_seq_length=1024,
            assessor_max_seq_length=1536,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            lora_r=16,
            lora_alpha=32,
            compute_dtype="float32",
            estimated_vram_gb="N/A (CPU RAM ~8-16 GB for inference; GPU required for full training)",
            notes=(
                "No CUDA GPU detected. You can run all unit tests, data preparation, baselines, "
                "offline GGUF inference (llama.cpp), and --smoke-test on CPU. For full QLoRA "
                "training, run on a CUDA GPU (>=8 GB VRAM) or WSL2 with NVIDIA drivers."
            ),
        )

    if hw.vram_gb <= 8.5:
        return RecommendedConfig(
            tier="low_vram_8gb",
            base_model="Qwen/Qwen2.5-3B-Instruct",
            alternative_models=["meta-llama/Llama-3.2-3B-Instruct"],
            quantization="4-bit QLoRA (NF4 + double quantization)",
            use_4bit=True,
            chat_max_seq_length=2048,
            assessor_max_seq_length=2048,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            lora_r=16,
            lora_alpha=32,
            compute_dtype=compute_dtype,
            estimated_vram_gb="5.5 - 7.5 GB",
            notes=(
                "<=8 GB VRAM tier: uses Qwen2.5-3B-Instruct (Apache-2.0) with 4-bit QLoRA, "
                "gradient checkpointing, batch size 1, and grad_accum 16 (effective batch 16). "
                "Enable Unsloth on Linux/WSL2 if available for extra VRAM headroom."
            ),
        )

    if hw.vram_gb <= 20.0:
        assessor_seq = 3072 if hw.vram_gb >= 15.0 else 2048
        chat_seq = 2560 if hw.vram_gb >= 15.0 else 2048
        return RecommendedConfig(
            tier="mid_vram_12_16gb",
            base_model="Qwen/Qwen2.5-7B-Instruct",
            alternative_models=["meta-llama/Llama-3.1-8B-Instruct"],
            quantization="4-bit QLoRA (NF4 + double quantization)",
            use_4bit=True,
            chat_max_seq_length=chat_seq,
            assessor_max_seq_length=assessor_seq,
            per_device_train_batch_size=1 if hw.vram_gb < 15.0 else 2,
            gradient_accumulation_steps=16 if hw.vram_gb < 15.0 else 8,
            lora_r=32,
            lora_alpha=64,
            compute_dtype=compute_dtype,
            estimated_vram_gb="10.5 - 14.5 GB",
            notes=(
                "12-16 GB VRAM tier: Qwen2.5-7B-Instruct (Apache-2.0) with 4-bit QLoRA, "
                "seq len 2048-3072, r=32/alpha=64, and gradient checkpointing."
            ),
        )

    return RecommendedConfig(
        tier="high_vram_24gb_plus",
        base_model="Qwen/Qwen2.5-7B-Instruct",
        alternative_models=["meta-llama/Llama-3.1-8B-Instruct"],
        quantization="4-bit QLoRA (seq 4096) or 16-bit LoRA (bf16)",
        use_4bit=True,
        chat_max_seq_length=4096,
        assessor_max_seq_length=4096,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        lora_r=64,
        lora_alpha=128,
        compute_dtype=compute_dtype,
        estimated_vram_gb="16 - 22 GB (QLoRA) / 22 - 24 GB (16-bit LoRA)",
        notes=(
            "24 GB+ VRAM tier: Qwen2.5-7B-Instruct at 4096 context with r=64/alpha=128. "
            "You can also set use_4bit: false for full 16-bit LoRA."
        ),
    )


def apply_recommendation_to_configs(rec: RecommendedConfig, config_dir: Path) -> list[Path]:
    """Update configs/train_chat.yaml and configs/train_assessor.yaml with recommended settings."""
    updated: list[Path] = []
    mapping = [
        (config_dir / "train_chat.yaml", rec.chat_max_seq_length),
        (config_dir / "train_assessor.yaml", rec.assessor_max_seq_length),
    ]
    for cfg_path, seq_len in mapping:
        if not cfg_path.exists():
            continue
        data: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        data["base_model"] = rec.base_model
        data["use_4bit"] = rec.use_4bit
        data["bnb_4bit_compute_dtype"] = rec.compute_dtype
        data["max_seq_length"] = seq_len
        data["per_device_train_batch_size"] = rec.per_device_train_batch_size
        data["gradient_accumulation_steps"] = rec.gradient_accumulation_steps
        data["lora_r"] = rec.lora_r
        data["lora_alpha"] = rec.lora_alpha
        cfg_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        updated.append(cfg_path)
    return updated


def format_report(hw: HardwareInfo, rec: RecommendedConfig) -> str:
    lines = [
        "=" * 70,
        "SAM - HARDWARE INSPECTION & TRAINING CONFIG RECOMMENDER",
        "=" * 70,
        f"OS / Python       : {hw.os_name} | Python {hw.python_version}",
        f"PyTorch / CUDA    : {hw.torch_version} | CUDA {hw.cuda_version} (available={hw.cuda_available})",
        f"GPU               : {hw.gpu_name} (count={hw.gpu_count})",
        f"VRAM              : {hw.vram_gb:.2f} GB | bf16={hw.bf16_supported}",
        f"Serving Backend   : {hw.recommended_backend}",
        "-" * 70,
        f"Recommended Tier  : {rec.tier}",
        f"Base Model        : {rec.base_model} (Apache-2.0, non-gated)",
        f"Alternatives      : {', '.join(rec.alternative_models)}",
        f"Quantization      : {rec.quantization}",
        f"Max Seq Length    : chat={rec.chat_max_seq_length}, assessor={rec.assessor_max_seq_length}",
        f"Batch / GradAccum : batch={rec.per_device_train_batch_size}, grad_accum={rec.gradient_accumulation_steps}",
        f"LoRA r / alpha    : r={rec.lora_r}, alpha={rec.lora_alpha}",
        f"Compute Dtype     : {rec.compute_dtype}",
        f"Est. VRAM Usage   : {rec.estimated_vram_gb}",
        "-" * 70,
        f"Notes: {rec.notes}",
        "=" * 70,
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect GPU/VRAM and recommend Sam training configs.")
    parser.add_argument("--json", action="store_true", help="Print output as JSON.")
    parser.add_argument(
        "--simulate-vram",
        type=float,
        default=None,
        help="Simulate a GPU with the given VRAM in GB (e.g. 8, 12, 16, 24).",
    )
    parser.add_argument(
        "--write-configs",
        action="store_true",
        help="Update configs/train_chat.yaml and configs/train_assessor.yaml with recommended values.",
    )
    args = parser.parse_args(argv)

    hw = detect_hardware(simulate_vram_gb=args.simulate_vram)
    rec = recommend_config(hw)

    if args.write_configs:
        root = Path(__file__).resolve().parent.parent
        updated = apply_recommendation_to_configs(rec, root / "configs")
        if not args.json:
            print(f"Updated config files: {[str(p) for p in updated]}")

    if args.json:
        print(json.dumps({"hardware": asdict(hw), "recommendation": asdict(rec)}, indent=2))
    else:
        print(format_report(hw, rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
