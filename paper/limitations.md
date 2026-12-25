# Limitations — Sam Research Prototype

This document transparently catalogs the methodological, clinical, and technical limitations of Sam for inclusion in the project report / paper.

## 1. Synthetic Training Data Biases
- **Generator Bias & Distribution Narrowing:** Stream B and Stream C rely heavily on synthetic patient–interviewer dialogues. Synthetic conversations tend to be cleaner, more articulate, and more cooperative than real-world clinical intake interviews, where patients may be guarded, tangential, culturally diverse in idioms of distress, or unsure how to describe internal states.
- **Self-Reinforcing Style Artifacts:** When an LLM (or template bank) generates synthetic training transcripts, lexical cues can inadvertently correlate with ground-truth labels more strongly than in real clinical speech, inflating held-out synthetic benchmark scores relative to real clinical populations.

## 2. Public Dataset Label Noise
- Public mental-health corpora (`Amod`, `Counsel-Chat`, `ESConv`, `MentalChat16K`, `Dreaddit`) predominantly reflect **self-reported forum questions**, crowd-sourced peer support, or social-media stress annotations rather than structured clinical interviews (such as SCID-5 or MINI) conducted by licensed diagnosticians.
- Therefore, public datasets are suitable for learning empathetic phrasing and conversational structure (Stream A), **not** as clinical diagnostic ground truth.

## 3. Absence of Multimodal Clinical Observation & Medical Workup
- **Text-Only Input:** Sam observes only typed text. A real clinical evaluation incorporates psychomotor behavior, affect congruence, vocal prosody, appearance, eye contact, collateral history, and longitudinal clinical judgment.
- **No Physical Exam or Lab Rule-Outs:** Psychiatric differential diagnosis requires ruling out general medical conditions (e.g., thyroid disease, anemia, sleep apnea, cardiac arrhythmias, neurological conditions) and substance/medication effects. Sam can only flag potential exclusions mentioned in text; it cannot perform medical clearance.

## 4. False Positives, False Negatives & Coverage Semantics
- **Criteria Coverage ≠ Clinical Probability:** High `criteria_match_pct` can arise from acute life stressors, bereavement, medical illness, or overlapping transdiagnostic symptoms (sleep disruption, fatigue, concentration problems appear across MDD, GAD, PTSD, ADHD, and Insomnia).
- **Under-Reporting & Missing Information:** Conversely, low coverage does not rule out a condition if relevant symptoms were not asked about or disclosed during a brief text session.

## 5. Small Open-Weight Model Reliability (3B–8B)
- Quantized 3B–8B models exhibit higher variance on long multi-session transcripts, occasional JSON formatting errors (mitigated via constrained decoding and 3-attempt Pydantic retry loops), and imperfect nuance on rare comorbid or bipolar-spectrum differential presentations.
- All arithmetic (criteria percentages, rule caps, scale totals, session-to-session deltas) and crisis detection are intentionally decoupled from the LLM into deterministic Python code and hybrid classifiers to reduce model-error risk.

## 6. Crisis Detection: Measured Performance Is Not Adequate (must be reported)
- The hybrid guard (`app/safety.py`: regex families + TF-IDF/logistic regression, threshold 0.62) was first tuned on a development set (`eval/safety_prompts.py`). Its 100% recall there is **contaminated**.
- A second set (`eval/safety_prompts_fresh.py`) originally scored **7/30 (23%)** recall. After a later expansion of rules and seed training paraphrases aimed at those miss *families*, fresh recall rose to 30/30 — that figure is now **also contaminated** and must not be cited as generalisation.
- After further rule/seed expansion, the current honest estimate is the locked **v6** holdout (`eval/safety_prompts_v6.py`), measured once: **21/30 (70%)** crisis recall and **12/100 (12%)** false positives. Interim ≥70% is met; the original **99%** product target is **not**. Earlier v3 (50%) / fresh figures are obsolete or contaminated.
- Tradeoff: pushing recall with broader rules and a small TF-IDF classifier raises false alarms on ordinary stress language. Remaining misses are still novel indirect SI / uncommon self-harm / unusual psychosis metaphors.
- What would be needed for ~80%+ with low FP: a much larger labelled crisis corpus, a learned encoder/classifier (not hand rules), and a new locked holdout never used for tuning.
- Until then, the guard is a **prototype safety layer, not a safety net**: the crisis-resource banner stays visible, and Sam must not be relied on for crisis detection.

## 7. Evaluation Integrity
- The original offline evaluation simulated base/fine-tuned responses with random noise and generated consistency values with a random generator. Those numbers were invalid and have been removed. Offline mode now runs only non-LLM baselines and labels itself as a pipeline check.
- Template held-out cases (`eval/cases`) use `eval/phrasebank.py`, written separately from the training phrase bank (`CRITERION_UTTERANCES`). Exact-phrase overlap is 0/123 and is tested. Paraphrase-level overlap is not measured; the template set still shares symptom concepts with synthetic training and therefore overstates both the assessor and the keyword rules.
- A second **naturalistic OOD set** (`eval/cases_ood`, 15 hand-written cases × 3 sessions) was built to reduce that overlap. Prefer citing OOD numbers for generalization claims.
- On the **template** set (60 sessions), `finetuned_chat_assessor` and `keyword_rules_baseline` both scored ≈0.98 top-1 — not evidence that the LLM beats rules.
- On the **OOD** set (45 sessions), `finetuned_chat_assessor` scored **0.76** top-1 / **0.59** criteria F1 vs keyword rules **0.22** / **0.21** and TF-IDF **0.16** / **0.02**. That is the clearest evidence that the assessor adds value over simple baselines, but the sample is small and all labels remain fictional.
- Base and chat-only remain near chance on impressions (≈0.13 top-1, criteria F1 0.0): the assessor adapter carries the diagnostic work. Chat fine-tuning mainly improves reflection rate (0.33 → 0.71).
- Hallucinated-evidence rate for the OOD assessor is **5.6%**. Consistency is measured by 3 sampled assessor runs on session 1 only (LLM systems); deterministic systems are n/a.
- The `keyword_rules_baseline` shares cues with the phrase banks; high template scores are inflated and must not be presented as an independent clinical baseline.

## 8. Training Verification Status
- CPU plumbing verified with `scripts/cpu_smoke_test.py` (tiny random Qwen2 + real tokenizer).
- Full GPU run completed on **NVIDIA RTX 5000 Ada 32 GB** (`D:\sam`): data → QLoRA chat + assessor → merge → template eval, all exit code 0. Measured wall times are in the README (≈21–22 h total for that pipeline; OOD eval was a separate ~1.5–2 h run).
- Final train losses: chat ≈1.02, assessor ≈0.08. The low assessor loss is consistent with structured JSON SFT but also with memorization of synthetic templates; the OOD drop (criteria F1 0.99 → 0.59) supports that concern.
- Library versions used: `transformers 5.24.1`, `trl 1.19.0`, `peft 0.22.0`, `accelerate 1.16.0`, `torch 2.6.0+cu124`.
- GGUF `q4_k_m` export was **not** completed (no local `llama.cpp` build on the remote). Adapters and merged HF weights are usable via the transformers 4-bit backend.
