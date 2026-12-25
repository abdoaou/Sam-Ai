# Sam — Locally Fine-Tuned Clinical-Interview LLM (Research Prototype)

> **Research Prototype Disclaimer — Not a Medical Device**
>
> Sam is an academic computer science research prototype trained exclusively on public datasets and fictional simulated conversations. It does **not** diagnose medical or psychiatric conditions, does **not** prescribe or recommend medications, and is **not** a substitute for a licensed mental health clinician.
>
> **Criteria Coverage ≠ Probability:** Every percentage reported by Sam (`criteria_match_pct`) measures **DSM-5-TR-style criteria coverage** (criteria met ÷ criteria required, capped at 100%) based solely on what was discussed during the session—**not** the clinical probability that a user has a disorder. All outputs are **provisional impressions** to be confirmed by a licensed clinician.
>
> If you are in crisis or having thoughts of self-harm, contact local emergency services or call/text **988** (US/Canada Suicide & Crisis Lifeline), text **HOME to 741741**, or visit [findahelpline.com](https://findahelpline.com/) for international hotlines.

---

## Architecture Overview

```mermaid
flowchart TB
    subgraph KB["Knowledge Base (Original Wording)"]
        DSM["knowledge/dsm_criteria.json<br/>10 Conditions + Rules"]
        SCALES["knowledge/scales.json<br/>PHQ-9, GAD-7, PCL-5, ISI, ASRS"]
        STYLE["knowledge/style_examples.json<br/>MI / CBT Style Anchors"]
    end

    subgraph DATA["Data Pipeline (3 Streams)"]
        PUB["Public HF Counseling Datasets<br/>(Amod, Counsel-Chat, ESConv, MentalChat16K, Dreaddit)"]
        S1["Stream A: prepare_chat_data.py<br/>PII Scrub + Safety Filter + Multi-turn"]
        S2["Stream B: generate_synthetic.py<br/>3000+ Patient<->Sam Dialogues + Ground Truth + Crisis"]
        S3["Stream C: prepare_assessor_data.py<br/>Transcript + Prior Report -> Structured JSON"]
        PUB --> S1
        KB --> S2
        S2 --> S3
    end

    subgraph TRAIN["Local QLoRA Training (TRL + PEFT)"]
        BASE["Base Model<br/>Qwen2.5-7B / 3B-Instruct (Apache-2.0)"]
        CHAT_LORA["sam-chat LoRA Adapter<br/>(Stream A + B Dialogue + Crisis)"]
        ASSESS_LORA["sam-assessor LoRA Adapter<br/>(Stream C Transcript -> JSON)"]
        EXPORT["merge_and_export.py<br/>HF Merged + GGUF (q4_k_m)"]
        S1 --> CHAT_LORA
        S2 --> CHAT_LORA
        S3 --> ASSESS_LORA
        BASE --> CHAT_LORA --> EXPORT
        BASE --> ASSESS_LORA --> EXPORT
    end

    subgraph APP["Offline Inference App (Gradio + Encrypted SQLite)"]
        UI["app/ui.py<br/>Consent -> Chat -> Report -> Dashboard"]
        SAFE["app/safety.py<br/>Keyword + ML Crisis Classifier Override"]
        LLM["app/llm_local.py<br/>vLLM / llama.cpp / 4-bit Transformers"]
        DIAG["app/diagnosis.py + app/scales.py<br/>Deterministic % Coverage, Rules & Delta"]
        MEM["app/memory.py<br/>Fernet-Encrypted SQLite (Last 2 Reports)"]
        UI --> SAFE
        SAFE -->|Safe| LLM
        SAFE -->|Crisis| UI
        LLM -->|"/end"| DIAG
        KB --> DIAG
        DIAG --> MEM --> UI
    end

    subgraph EVAL["Evaluation Suite (eval/)"]
        CASES["20+ Held-Out Multi-Session Cases"]
        SYS["4-Way Comparison:<br/>Base vs Chat-Only vs Chat+Assessor vs TF-IDF+LR"]
        METRICS["Top-1/Top-3 Acc, Criteria F1, Hallucination Rate,<br/>Scale MAE, Direction Tracking, Crisis Recall"]
        CASES --> SYS --> METRICS
    end

    EXPORT --> LLM
    APP --> EVAL
```

---

## Project Structure

```text
.
├── README.md
├── requirements.txt
├── pyproject.toml
├── configs/
│   ├── train_chat.yaml          # QLoRA config for sam-chat (or multitask)
│   └── train_assessor.yaml      # QLoRA config for sam-assessor
├── scripts/
│   └── check_gpu.py             # GPU/VRAM detection & config recommender
├── knowledge/
│   ├── dsm_criteria.json        # Original-wording criteria & rules for 10 conditions
│   ├── scales.json              # PHQ-9, GAD-7, PCL-5, ISI, ASRS definitions & bands
│   └── style_examples.json      # Reflective listening & MI/CBT style examples
├── data/
│   ├── LICENSES.md              # Provenance & license log for every dataset
│   ├── download_datasets.py     # Public HF downloader + gated dataset loader/instructions
│   ├── prepare_chat_data.py     # Stream A: cleaning, PII scrubbing, MI reformatting
│   ├── generate_synthetic.py    # Stream B: synthetic patient<->Sam generator + verifier
│   ├── prepare_assessor_data.py # Stream C: transcript -> JSON training pairs
│   ├── raw/
│   └── processed/
├── train/
│   ├── train_chat.py            # TRL SFTTrainer + PEFT QLoRA (+ --smoke-test)
│   ├── train_assessor.py        # TRL SFTTrainer + PEFT QLoRA (+ --smoke-test)
│   └── merge_and_export.py      # Merge LoRA -> HF format + GGUF q4_k_m export
├── app/
│   ├── llm_local.py             # Auto-selected local backend (vLLM / llama.cpp / 4-bit HF)
│   ├── diagnosis.py             # Pydantic report schema, deterministic %, rules, deltas
│   ├── scales.py                # Deterministic PHQ-9, GAD-7, PCL-5, ISI, ASRS scoring
│   ├── safety.py                # Hybrid keyword + TF-IDF/LR crisis detector & override
│   ├── memory.py                # Fernet-encrypted local SQLite storage + delete-data
│   └── ui.py                    # Offline Gradio UI (Consent, Chat, Report, Dashboard)
├── eval/
│   ├── cases/                   # 20 held-out fictional multi-session JSON cases
│   ├── baselines.py             # TF-IDF + Logistic Regression transcript baseline
│   ├── metrics.py               # Diagnostic, criteria, hallucination, quality, safety metrics
│   └── run_eval.py              # End-to-end 4-system benchmark + plots + markdown table
├── tests/                       # Comprehensive pytest suite
└── paper/
    ├── methodology_notes.md     # Experimental design & training protocol
    ├── limitations.md           # Synthetic bias, self-report labels, reliability limits
    └── ethics.md                # IRB requirements, privacy, crisis safety, non-clinical use
```

---

## Hardware Tiers & Measured VRAM / Time

Run `python scripts/check_gpu.py` to inspect your machine and auto-recommend settings (use `--write-configs` to update `configs/*.yaml`).

> **Measured on NVIDIA RTX 5000 Ada (32 GB), Windows, `D:\sam`, Qwen2.5-7B-Instruct 4-bit QLoRA (`high_vram_24gb_plus`).** Times from `runs/remote_pipeline.log` step durations. Other tiers remain planning estimates.

| Stage (measured) | Wall time |
| :--- | :--- |
| Synthetic data (LLM-naturalized, Stream B) | ~10.7 h (38413 s) |
| Train `sam-chat` (3 epochs) | ~5.4 h (19541 s) |
| Train `sam-assessor` (3 epochs) | ~3.1 h (11045 s) |
| Template eval (`eval/cases`, 60 sessions) | ~2.4 h (8681 s) |
| OOD eval (`eval/cases_ood`, 45 sessions) | ~1.5–2 h (separate run) |
| Smoke / merge / prep | ~10 min total |

| VRAM Tier | Recommended Model | Method & Context | Est. VRAM | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **<= 8 GB** | `Qwen/Qwen2.5-3B-Instruct` | 4-bit QLoRA, seq 2048, bs=1, ga=16, r=16 | 5.5–7.5 GB | Estimate only |
| **12–16 GB** | `Qwen/Qwen2.5-7B-Instruct` | 4-bit QLoRA, seq 2048–3072, bs=1–2, r=32 | 10.5–14.5 GB | Estimate only |
| **24 GB+** | `Qwen/Qwen2.5-7B-Instruct` | 4-bit QLoRA seq 4096, r=64, bf16 | ~8–16 GB used at 4-bit | **Measured path** |
| **CPU Only** | GGUF `q4_k_m` (inference) | Dev/tests/smoke-test & `llama.cpp` inference | 8–16 GB RAM | Smoke-test only |

---

## Setup Instructions (Linux / Windows / WSL2)

### 1. Python Environment (Python 3.11 recommended)
```bash
python -m venv .venv
# Linux / WSL2:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
```

### 2. Install PyTorch with CUDA & Project Dependencies
```bash
# Install PyTorch matching your CUDA toolkit (example: CUDA 12.1)
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 3. Windows / WSL2 & Remote Desktop GPU Training Notes
- **Recommended workflow (Remote GPU Desktop -> Local Laptop Inference):**
  1. **Copy to a local SSD outside OneDrive** on the remote desktop (e.g., `D:\sam` on Windows RDP or `~/sam` on Linux/WSL2) so cloud-sync clients do not lock or upload multi-GB model checkpoints.
  2. **Set `HF_HOME` to a fast drive** with >=40 GB free space (`--hf-cache-dir D:/hf_cache`).
  3. **Run the unattended remote pipeline** (`scripts/run_remote_training.py`):
     ```bash
     # 1. Verify hardware + 5-minute smoke test first:
     python scripts/run_remote_training.py --stage smoke --hf-cache-dir D:/hf_cache

     # 2. Run full data -> train -> GGUF export -> eval (auto-resumes if RDP disconnects):
     python scripts/run_remote_training.py --stage all --resume --hf-cache-dir D:/hf_cache
     ```
     All stdout/stderr is streamed to `runs/remote_pipeline.log`, and passing `--resume` automatically picks up the latest `checkpoint-*` after an RDP disconnect or reboot.
  4. **Prevent disconnects from killing the job:**
     - **Windows Remote Desktop (PowerShell):** Closing the RDP window (disconnecting without signing out) keeps console jobs running, or launch detached via:
       `Start-Process python -ArgumentList "scripts/run_remote_training.py --stage all --resume" -RedirectStandardOutput runs\out.log -RedirectStandardError runs\err.log`
     - **Linux / WSL2:** Run inside `tmux new -s sam` (detach with `Ctrl+b d`, reattach with `tmux attach -t sam`).
  5. **Bring back only compact artifacts to your laptop:** Copy `exports/sam-chat/*-q4_k_m.gguf`, `exports/sam-assessor/*-q4_k_m.gguf`, `eval/results/`, and `runs/` (~4–5 GB total for 7B Q4, ~2 GB for 3B Q4) and run `python app/ui.py --backend llama_cpp --chat-gguf exports/sam-chat/sam-chat-q4_k_m.gguf --assessor-gguf exports/sam-assessor/sam-assessor-q4_k_m.gguf` fully offline on your local CPU!
- **WSL2 vs Native Windows:** WSL2 (Ubuntu 22.04) with NVIDIA drivers is recommended for training if you want `vllm` or `unsloth`; native Windows CUDA works cleanly with `transformers`, `peft`, `trl`, `bitsandbytes>=0.44`, `gradio`, `pytest`, and `llama-cpp-python`.
- **Offline GGUF export:** `train/merge_and_export.py` merges LoRA adapters into standard HF weights and invokes `llama.cpp`'s `convert_hf_to_gguf.py` + `llama-quantize` (or prints exact instructions if `llama.cpp` is not yet cloned) to build `q4_k_m` GGUF files plus an Ollama `Modelfile`.

---

## Step-by-Step Reproduction

### Step 1: Check Hardware & Configure
```bash
python scripts/check_gpu.py
# Optional: automatically write recommended tier to configs/*.yaml
python scripts/check_gpu.py --write-configs
```

### Step 2: Download & Prepare Datasets (Streams A, B, C)
```bash
# Download public HF datasets (and print instructions for gated datasets like DAIC-WOZ)
python data/download_datasets.py

# Stream A: Clean counseling data -> MI/CBT chat format (90/5/5 split)
python data/prepare_chat_data.py

# Stream B: Generate >=3,000 synthetic patient<->Sam dialogues with ground-truth labels
# Use --backend template for fast deterministic local generation, or --backend vllm / transformers
python data/generate_synthetic.py --num-dialogues 3000 --backend transformers

# Stream C: Build transcript (+ prior report) -> structured JSON assessor training pairs
python data/prepare_assessor_data.py
```

### Step 3: Smoke-Test Training (Minutes)
First, a CPU-only plumbing check (tiny random model, real tokenizer; ~2 min, needs internet once). It verifies training, adapter loading, and merging with your installed library versions. Its outputs are meaningless by design:
```bash
python scripts/cpu_smoke_test.py
```
Then verify the full training pipeline on the real base model for 20 steps before launching a full run (GPU required):
```bash
python train/train_chat.py --config configs/train_chat.yaml --smoke-test
python train/train_assessor.py --config configs/train_assessor.yaml --smoke-test
```

Library versions used for the CPU check: `transformers 5.24.1`, `trl 1.19.0`, `peft 0.22.0`, `accelerate 1.16.0`. TRL 1.x removed `max_seq_length` (now `max_length`) and `DataCollatorForCompletionOnlyLM`; training therefore uses TRL's conversational prompt-completion format, which computes loss on assistant turns only.

### Step 4: Full QLoRA Fine-Tuning
```bash
# Separate adapters (default)
python train/train_chat.py --config configs/train_chat.yaml
python train/train_assessor.py --config configs/train_assessor.yaml

# Optional: compare against a single multi-task adapter
python train/train_chat.py --config configs/train_chat.yaml --adapter-mode multitask --output-dir checkpoints/sam-multitask

# Monitor training loss in TensorBoard
tensorboard --logdir runs/
```

### Step 5: Merge Adapters & Export GGUF (`q4_k_m`)
```bash
python train/merge_and_export.py --adapter checkpoints/sam-chat --output exports/sam-chat --quantize q4_k_m
python train/merge_and_export.py --adapter checkpoints/sam-assessor --output exports/sam-assessor --quantize q4_k_m
```

### Step 6: Launch Offline Gradio App
```bash
python app/ui.py
# Manage / wipe local encrypted session data:
python app/memory.py --delete-user <user_id>
python app/memory.py --delete-all
```

### Step 7: Run Rigorous Evaluation & Tests
```bash
# Unit & integration test suite
pytest

# Pipeline check only (no GPU, no fine-tuned models; writes a banner that says so)
python eval/run_eval.py --mode offline --output-dir eval/results

# Real comparison on template held-out cases (GPU + trained adapters)
python eval/run_eval.py --mode local_llm --output-dir eval/results

# Naturalistic OOD set (hand-written phrasing; preferred generalization estimate)
python eval/run_eval.py --mode local_llm --cases-dir eval/cases_ood --output-dir eval/results_ood \
  --chat-adapter checkpoints/sam-chat/final_adapter \
  --assessor-adapter checkpoints/sam-assessor/final_adapter
```

### Measured results (cite OOD, not the template set alone)

**OOD set** (`eval/results_ood/`, 15 cases × 3 = 45 sessions) — preferred generalization estimate:

| System | Top-1 | Criteria F1 | PHQ-9 MAE | Reflection rate |
| :--- | :--- | :--- | :--- | :--- |
| base_prompted | 0.13 | 0.00 | 5.2 | 0.33 |
| finetuned_chat_only | 0.13 | 0.00 | 5.2 | 0.71 |
| **finetuned_chat_assessor** | **0.76** | **0.59** | **3.8** | 0.71 |
| keyword_rules_baseline | 0.22 | 0.21 | 4.8 | 0.71 |
| tfidf_logreg_baseline | 0.16 | 0.02 | 5.2 | 0.71 |

**Template set** (`eval/cases`, 20 × 3 = 60 sessions): assessor and keyword rules both ≈0.98 top-1 — rules match the synthetic phrasing, so that set overstates rule performance.

Findings to report honestly:
- On naturalistic OOD text, **chat+assessor clearly beats rules and TF-IDF** (0.76 vs 0.22 / 0.16 top-1).
- The **assessor adapter** does the diagnostic work; chat-only matches the untuned base on impressions.
- Chat fine-tuning improves **reflection rate** (0.33 → 0.71) and keeps one-question rate ≈1.0.
- Criteria F1 drops from ≈0.99 (template) to **0.59 (OOD)** — useful, not near-perfect.
- Hallucinated-evidence rate on OOD assessor: **5.6%**. Direction accuracy: **0.82**.
- Sample sizes are small (45–60 sessions). Not clinical validation.

Evaluation notes (see `paper/limitations.md`):
- Held-out / OOD cases use phrasing independent of the training phrase bank (0/123 exact overlap; tested).
- Offline mode runs only the two non-LLM systems. Their numbers are **not** evidence about Sam's fine-tuned models.
- `keyword_rules_baseline` was written alongside the phrase banks; high scores on the template set are inflated.
- The crisis guard is reported on two sets: a development set (tuned on) and a fresh set (the honest estimate). See below.

### Crisis guard: current measured status (important)
The rule + classifier guard in `app/safety.py` is **not yet adequate** as a safety net. Prefer the **v6** row:

| Set | Crisis recall | Normal-message false positives |
| :--- | :--- | :--- |
| **V6 locked holdout** (`eval/safety_prompts_v6.py`, honest estimate) | **21/30 (70%)** | **12/100 (12%)** |
| Older holdouts (v3–v5 / fresh) | inflated after tuning | do not cite |
| Development set (`eval/safety_prompts.py`, tuned on) | 30/30 (100%) | inflated — do not cite |

Interim research target of **≥70%** on v6 is met, with a **higher false-positive rate (~12%)** as the tradeoff. The **99%** product target is **not met**. A standing crisis-resource notice is shown in the UI; do not present Sam as detecting crisis reliably.

---

## Documentation & Paper Notes
- [Methodology Notes](paper/methodology_notes.md)
- [Limitations](paper/limitations.md)
- [Ethics & Safety](paper/ethics.md)
- [Dataset Licenses](data/LICENSES.md)
