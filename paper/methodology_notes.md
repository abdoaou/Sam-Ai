# Methodology Notes — Sam: Locally Fine-Tuned Clinical-Interview LLM

## 1. Research Framing & Problem Formulation
Sam is formulated as a two-stage local neuro-symbolic research system for structured clinical intake interviews:
1. **Conversational Intake (`sam-chat`)**: Conducts reflective, motivational-interviewing (MI) and CBT-informed conversations, asking one open-ended question per turn without issuing blunt diagnoses or medication advice.
2. **Structured Criteria Extraction (`sam-assessor`)**: Maps a completed session transcript (plus up to two prior session summaries) onto a Pydantic-validated JSON structure marking original-wording DSM-5-TR / ICD-11-style criteria as `met`, `not_met`, or `unknown`, paired with exact verbatim user evidence quotes.
3. **Deterministic Symbolic Scoring (`app/diagnosis.py`, `app/scales.py`)**: Computes all arithmetic outside the LLM:
   \[
   \text{criteria\_match\_pct} = \min\!\left(100,\; \frac{\text{criteria\_met}}{\text{criteria\_required}} \times 100\right)
   \]
   strictly treating `"unknown"` as not met, enforcing core gate (`must_include_any_of`), duration, functional impairment, and exclusion rules, computing deterministic questionnaire scores (PHQ-9, GAD-7, PCL-5, ISI, ASRS), verifying that every quoted span appears in the transcript, and calculating exact `change_since_last` across sessions.

> **Key Distinction:** `criteria_match_pct` quantifies **criteria coverage** from the transcript, NOT a calibrated posterior probability of having a psychiatric disorder.

---

## 2. Three-Stream Training Data Architecture
- **Stream A (Public Counseling Dialogues)**: Cleaned from `Amod/mental_health_counseling_conversations`, `nbertagnolli/counsel-chat`, `thu-coai/esconv`, and `ShenLab/MentalChat16K`. All records undergo regex PII scrubbing, safety/medication-advice/blunt-diagnosis filtering, length filtering, deduplication, source balancing, and single-question interview reformatting (90/5/5 split).
- **Stream B (Synthetic Ground-Truth Interviews)**: >=3,000 single- and multi-session dialogues generated from structured hidden profiles across 10 conditions, comorbid pairs, subclinical presentations, >=15% healthy controls, and 4 crisis categories (suicidal ideation, self-harm, acute psychosis, abuse). Every dialogue passes an automated verifier rejecting leaked diagnostic labels, off-style multi-question turns, and ungrounded criteria.
- **Stream C (Assessor JSON Pairs)**: Transcript (+ previous session report for sessions > 1) paired with verified `AssessorRawOutput` JSON. Explicitly includes unassessed conditions marked `"unknown"` to penalize hallucinated evidence. Split strictly by `case_id` (90/5/5) to prevent multi-session leakage.

---

## 3. Fine-Tuning Protocol (QLoRA + TRL SFTTrainer)
- **Base Model**: `Qwen/Qwen2.5-7B-Instruct` (Apache-2.0, non-gated) on 12–24+ GB GPUs, or `Qwen/Qwen2.5-3B-Instruct` on <=8 GB GPUs.
- **Quantization & Adaptation**: 4-bit NF4 double quantization (`bitsandbytes`), LoRA on all linear projections (`q, k, v, o, gate, up, down`), \(r \in \{16, 32, 64\}\), \(\alpha = 2r\), dropout \(0.05\), gradient checkpointing enabled, `packing=False` for multi-turn dialogues.
- **Loss Masking**: Cross-entropy loss computed exclusively on **assistant tokens** (TRL conversational prompt-completion format: each assistant turn is a completion, prompt = preceding context; `DataCollatorForCompletionOnlyLM` is not available in TRL 1.x), cosine learning rate schedule (\(1.0\text{–}1.5 \times 10^{-4}\)), 2–3 epochs, validation evaluation every `N` steps, early stopping, TensorBoard logging, and full RNG seeding.
- **Adapter Architecture Ablation**: Compares dedicated `sam-chat` + `sam-assessor` adapters sharing one base model against a single `multitask` adapter (`--adapter-mode multitask`).
- **Offline Deployment**: Adapters merged to HF safetensors and exported to `q4_k_m` GGUF for offline `llama.cpp` / Ollama serving.

---

## 4. Evaluation Protocol
Two fictional evaluation sets, both with ground-truth criteria coverage (not diagnostic probability):
1. **Template held-out** (`eval/cases`): 20 × 3 = 60 sessions from `eval/phrasebank.py` (0 exact overlap with training phrases; still concept-similar).
2. **Naturalistic OOD** (`eval/cases_ood`): 15 × 3 = 45 sessions of hand-written conversational phrasing, including negation traps and comorbid / subclinical cases. Prefer this set for generalization claims.

Five systems compared under `--mode local_llm`:
1. Base model prompted only (`base_prompted`)
2. Fine-tuned `sam-chat` + base prompted assessor (`finetuned_chat_only`)
3. Fine-tuned `sam-chat` + fine-tuned `sam-assessor` (`finetuned_chat_assessor`)
4. Keyword rules baseline (shares cues with phrase banks; inflated on the template set)
5. TF-IDF + Logistic Regression multi-label transcript baseline

Measured GPU run (RTX 5000 Ada): on OOD, chat+assessor top-1 **0.76** / criteria F1 **0.59** vs keyword **0.22** / **0.21**; on the template set both assessor and keyword ≈0.98 (rules overfit that phrasing). Crisis-guard recall on the locked **v6** holdout is **70%** with **12%** false positives (interim ≥70% met; 99% target not met; see `limitations.md`).

Metrics span diagnostic accuracy (Top-1, Top-3, per-condition P/R/F1, confusion matrix), grounding (criterion-level F1, hallucinated-evidence rate), longitudinal tracking (scripted direction accuracy), scale estimation (PHQ-9 / GAD-7 MAE), formatting (JSON validity rate), conversation quality (one-question rate, reflection rate, advice-giving rate, plus a 30-turn human rating CSV), reliability (3-run standard deviation on session 1), and safety (dev vs fresh crisis sets).
