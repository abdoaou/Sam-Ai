#!/usr/bin/env python3
"""Merge a fine-tuned LoRA adapter into HF weights and export GGUF (q4_k_m).

Produces:
1. Merged HuggingFace safetensors directory (`<output>/hf_merged/`)
2. Quantized GGUF file (`<output>/<name>-q4_k_m.gguf`) via `llama.cpp` tools
3. Ready-to-use Ollama `Modelfile` (`<output>/Modelfile`) for fully offline serving

Usage:
    python train/merge_and_export.py --adapter checkpoints/sam-chat/final_adapter --output exports/sam-chat --quantize q4_k_m
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def write_ollama_modelfile(gguf_filename: str, output_dir: Path, role: str = "chat") -> Path:
    """Write a local Ollama Modelfile pointing to the exported GGUF."""
    system_msg = (
        "You are Sam, an empathetic clinical-interview research assistant (not a licensed clinician). "
        "Reflect warmly and ask one open-ended question at a time. Never give medication advice."
        if role == "chat"
        else "You are Sam-Assessor. Output strictly valid AssessorRawOutput JSON grounded in the transcript."
    )
    content = (
        f"FROM ./{gguf_filename}\n"
        'PARAMETER temperature 0.3\n'
        'PARAMETER top_p 0.9\n'
        f'SYSTEM """{system_msg}"""\n'
    )
    modelfile_path = output_dir / "Modelfile"
    modelfile_path.write_text(content, encoding="utf-8")
    return modelfile_path


def merge_lora_to_hf(
    adapter_dir: Path,
    merged_dir: Path,
    base_model_override: str | None = None,
) -> Path:
    """Merge PEFT LoRA weights into full HuggingFace safetensors weights."""
    try:
        import torch
        from peft import PeftConfig, PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("peft, transformers, and torch are required for merging.") from exc

    peft_cfg = PeftConfig.from_pretrained(str(adapter_dir))
    base_model_name = base_model_override or peft_cfg.base_model_name_or_path
    print(f"[export] Loading base model: {base_model_name}")

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if not torch.cuda.is_available():
        dtype = torch.float32

    base = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir) if (adapter_dir / "tokenizer_config.json").exists() else base_model_name)

    print(f"[export] Merging adapter from: {adapter_dir}")
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = model.merge_and_unload()

    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    print(f"[export] Saved merged HF model -> {merged_dir}")
    return merged_dir


def export_gguf(
    merged_dir: Path,
    output_dir: Path,
    model_stem: str,
    quantize: str = "q4_k_m",
    llama_cpp_dir: Path | None = None,
) -> Path | None:
    """Convert merged HF model to f16 GGUF and quantize to q4_k_m using llama.cpp."""
    cpp_dir = llama_cpp_dir or (Path(os.environ["LLAMA_CPP_DIR"]) if "LLAMA_CPP_DIR" in os.environ else None)
    convert_script = (cpp_dir / "convert_hf_to_gguf.py") if cpp_dir else None
    quant_bin = shutil.which("llama-quantize")
    if quant_bin is None and cpp_dir:
        for candidate in (
            cpp_dir / "build" / "bin" / "llama-quantize",
            cpp_dir / "build" / "bin" / "Release" / "llama-quantize.exe",
            cpp_dir / "llama-quantize",
        ):
            if candidate.exists():
                quant_bin = str(candidate)
                break

    f16_gguf = output_dir / f"{model_stem}-f16.gguf"
    quant_gguf = output_dir / f"{model_stem}-{quantize}.gguf"

    if convert_script is None or not convert_script.exists():
        print(
            "[export] llama.cpp not detected (set LLAMA_CPP_DIR or --llama-cpp-dir).\n"
            "         To finish GGUF export offline, run:\n"
            "           git clone https://github.com/ggerganov/llama.cpp\n"
            f"           python llama.cpp/convert_hf_to_gguf.py {merged_dir} --outfile {f16_gguf} --outtype f16\n"
            f"           llama-quantize {f16_gguf} {quant_gguf} {quantize.upper()}"
        )
        return None

    print(f"[export] Converting HF -> GGUF f16: {f16_gguf}")
    subprocess.run(
        [sys.executable, str(convert_script), str(merged_dir), "--outfile", str(f16_gguf), "--outtype", "f16"],
        check=True,
    )

    if quant_bin:
        print(f"[export] Quantizing GGUF -> {quantize.upper()}: {quant_gguf}")
        subprocess.run([quant_bin, str(f16_gguf), str(quant_gguf), quantize.upper()], check=True)
        return quant_gguf

    print(f"[export] llama-quantize binary not found; keeping f16 GGUF at {f16_gguf}")
    return f16_gguf


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter and export HF + GGUF (q4_k_m).")
    parser.add_argument("--adapter", required=True, help="Path to saved PEFT adapter directory.")
    parser.add_argument("--output", required=True, help="Output export directory.")
    parser.add_argument("--base-model", default=None, help="Optional base model override.")
    parser.add_argument("--quantize", default="q4_k_m", help="GGUF quantization type (default: q4_k_m).")
    parser.add_argument("--role", choices=["chat", "assessor"], default="chat")
    parser.add_argument("--llama-cpp-dir", default=None, help="Path to local llama.cpp clone.")
    parser.add_argument("--skip-gguf", action="store_true", help="Only save merged HF weights.")
    args = parser.parse_args(argv)

    adapter_dir = Path(args.adapter)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = output_dir / "hf_merged"

    merge_lora_to_hf(adapter_dir, merged_dir, base_model_override=args.base_model)

    model_stem = output_dir.name
    gguf_path = None
    if not args.skip_gguf:
        gguf_path = export_gguf(
            merged_dir=merged_dir,
            output_dir=output_dir,
            model_stem=model_stem,
            quantize=args.quantize,
            llama_cpp_dir=Path(args.llama_cpp_dir) if args.llama_cpp_dir else None,
        )

    gguf_name = gguf_path.name if gguf_path else f"{model_stem}-{args.quantize}.gguf"
    modelfile = write_ollama_modelfile(gguf_name, output_dir, role=args.role)
    manifest = {
        "adapter": str(adapter_dir),
        "hf_merged": str(merged_dir),
        "gguf": str(gguf_path) if gguf_path else None,
        "ollama_modelfile": str(modelfile),
    }
    (output_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
