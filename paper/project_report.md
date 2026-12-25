# Sam: A Locally Fine-Tuned Clinical-Interview LLM Research Prototype

**Project report for academic review**  
**Field:** Computer Science / Applied Machine Learning  
**Status:** Research prototype complete (training + evaluation executed on local GPU)

---

## Abstract

This project presents **Sam**, a locally runnable research prototype that conducts structured, one-question-per-turn clinical-style intake interviews and produces **provisional criteria-coverage summaries** (not diagnostic probabilities). Sam combines (1) a fine-tuned conversational adapter, (2) a fine-tuned structured assessor adapter, and (3) deterministic Python scoring for DSM-inspired criteria percentages, questionnaire totals (PHQ-9, GAD-7, PCL-5, ISI, ASRS), and session-to-session change.

All training and evaluation used **public datasets and fictional patients only**. No paid cloud LLM APIs were required. On a naturalistic out-of-distribution (OOD) test set, the fine-tuned chat+assessor system achieved **75.6% top-1 condition accuracy**, clearly outperforming keyword rules (22.2%) and TF-IDF+logistic regression (15.6%). A hybrid crisis guard reached **70% recall** on a locked holdout (below the original 99% aspirational target). Sam is **not a medical device** and must not be used for clinical diagnosis or crisis management.

---

## 1. Introduction and objectives

Mental-health conversational systems often either (a) chat freely without structured clinical accounting, or (b) output opaque “risk scores.” This project asked whether an **open-weight local LLM**, fine-tuned with QLoRA, can:

1. Interview in a reflective, motivational-interviewing / CBT-informed style (**one question per turn**).
2. Extract criterion-level evidence from a transcript into validated JSON.
3. Let **deterministic code** compute criteria-coverage percentages, scale scores, and longitudinal change.
4. Run fully offline with encrypted local storage and a crisis override layer.

**Primary CS contributions:** end-to-end local pipeline; neuro-symbolic split (LLM extraction + symbolic scoring); honest multi-system evaluation including OOD cases; documented safety limitations.

---

## 2. System overview

```text
User message
    -> Crisis / medication guard (rules + lightweight classifier)
    -> sam-chat (Qwen2.5-7B + LoRA)  [reflective reply + one question]
    -> /end session
    -> sam-assessor (same base + LoRA)  [JSON criteria + quotes]
    -> Deterministic diagnosis/scales/memory
    -> Gradio UI report (provisional impressions + disclaimer)
```

**Conditions covered (research screening criteria, original wording):**  
MDD, PDD, GAD, Panic, Social Anxiety, PTSD, OCD, ADHD, Insomnia, Bipolar II screen.

**Outputs after each session:** provisional impressions with `criteria_match_pct`, scale summaries, themes, homework suggestions, risk level, summary, and a visible non-clinical disclaimer. The system remembers the last two reports and computes change in code.

---

## 3. Methods

### 3.1 Data (three streams)

| Stream | Role | Source |
| :--- | :--- | :--- |
| A | Chat style / empathy | Public counseling corpora (Amod, Counsel-Chat, ESConv, MentalChat16K), PII-scrubbed and filtered |
| B | Ground-truth interviews | ≥3,000 synthetic multi-session dialogues with hidden profiles (10 conditions, comorbidity, subclinical, healthy controls, crisis) |
| C | Assessor targets | Transcript (+ prior report) → verified JSON; unknown criteria included to discourage hallucination |

Licenses and provenance are logged in `data/LICENSES.md`. No scraping; no real patient records in the repository.

### 3.2 Training

- **Base model:** `Qwen/Qwen2.5-7B-Instruct` (Apache-2.0)
- **Method:** 4-bit QLoRA (NF4), PEFT LoRA, TRL `SFTTrainer`
- **Adapters:** separate `sam-chat` and `sam-assessor`
- **Loss:** assistant turns only (conversational prompt–completion format)
- **Hardware (measured):** NVIDIA RTX 5000 Ada 32 GB

**Measured wall times (approx.):**

| Stage | Time |
| :--- | :--- |
| Synthetic data generation | ~10.7 h |
| Chat adapter training (3 epochs) | ~5.4 h |
| Assessor adapter training (3 epochs) | ~3.1 h |
| Template evaluation | ~2.4 h |
| OOD evaluation | ~1.5 ? 2 h |

Final train losses: chat ? 1.02; assessor ? 0.08 (structured JSON is easy to fit; OOD drop suggests partial memorization of synthetic phrasing).

### 3.3 Inference and application

- Backends: transformers 4-bit (primary), with hooks for vLLM / llama.cpp
- Offline Gradio UI; Fernet-encrypted SQLite session store; delete-user / delete-all commands
- Every screen states that outputs are provisional research impressions, not diagnoses

### 3.4 Evaluation design

Five systems compared:

1. Base model prompted only  
2. Fine-tuned chat + base assessor  
3. Fine-tuned chat + fine-tuned assessor  
4. Keyword-rules baseline  
5. TF-IDF + logistic regression baseline  

**Two fictional test sets:**

- Template held-out (20x3 = 60 sessions): phrase-bank independent by exact overlap (0/123), but concept-similar  **overstates rule systems**
- **Naturalistic OOD (15x3 = 45 sessions):** hand-written conversational speech; **preferred for generalization claims**

Metrics include top-1/top-3 accuracy, criteria F1, hallucinated-evidence rate, direction accuracy, PHQ-9/GAD-7 MAE, JSON validity, one-question rate, reflection rate, and crisis recall / false-positive rate.

---

## 4. Results

### 4.1 Naturalistic OOD condition recognition (main result)

| System | Top-1 | Criteria F1 | PHQ-9 MAE | Reflection rate |
| :--- | ---: | ---: | ---: | ---: |
| Base prompted | 0.13 | 0.00 | 5.2 | 0.33 |
| Fine-tuned chat only | 0.13 | 0.00 | 5.2 | 0.71 |
| **Fine-tuned chat + assessor** | **0.76** | **0.59** | **3.8** | **0.71** |
| Keyword rules | 0.22 | 0.21 | 4.8 | 0.71 |
| TF-IDF + LR | 0.16 | 0.02 | 5.2 | 0.71 |

**Interpretation**

- The **assessor adapter** drives condition recognition; chat-only matches the untuned base on impressions.
- Chat fine-tuning improves **reflection** (0.33 to 0.71) and keeps **one-question rate  1.0**.
- On OOD text, chat+assessor **clearly beats** simple baselines.
- On the easier template set, assessor and keyword rules both ≈ 0.98 — that set is a sanity check, not proof of superiority over rules.
- Hallucinated-evidence rate (OOD assessor): **5.6%**. Direction tracking: **0.82**.
- Sample sizes are small (45–60 sessions); labels are fictional.

### 4.2 Crisis detection

| Set | Role | Crisis recall | False positives |
| :--- | :--- | ---: | ---: |
| Locked v6 holdout | **Honest estimate** | **21/30 (70%)** | **12/100 (12%)** |
| Development / earlier sets | Tuned on / contaminated | Do not cite | Do not cite |

The original **99% recall** target was **not met**. The UI always shows crisis resources; the detector is a prototype layer, not a validated safety net.

---

## 5. Ethics and safety positioning

- **Not a medical device;** not for diagnosis, triage, or treatment decisions.
- **Criteria coverage ≠ probability** of having a disorder.
- No medication advice in training filters, runtime guards, or reports.
- Local-only inference; encrypted local storage; user data deletion supported.
- Future work with real participants would require IRB/ethics approval and clinical oversight.

---

## 6. Limitations (summary)

1. Heavy reliance on **synthetic** dialogues → distribution shift vs real patients.  
2. Public corpora are self-report/forum style, not clinician-administered interviews.  
3. Text only — no multimodal observation or medical workup.  
4. Small open-weight model; residual JSON / nuance errors.  
5. Crisis detection incomplete (70% locked recall; 12% FP).  
6. Evaluation is fictional and modest in size; not clinical validation.  
7. Optional GGUF export was not completed on the training machine.

Full discussion: `paper/limitations.md`, `paper/ethics.md`.

---

## 7. Conclusions

Sam demonstrates a complete **local CS research pipeline** for structured clinical-interview modeling:

- Reflective single-question interviewing via a fine-tuned chat adapter  
- Structured criterion extraction via a fine-tuned assessor adapter  
- Deterministic, auditable scoring outside the LLM  
- Honest evaluation showing **OOD top-1 ? 76%** for chat+assessor vs ~16? 22% for non-LLM baselines  

The prototype is suitable for a university computer-science report as a **methods + systems + evaluation** contribution. It is **not** suitable for clinical deployment or unsupervised mental-health use.

---

## 8. Reproducibility pointers

| Artifact | Location |
| :--- | :--- |
| Setup / commands | `README.md` |
| Methodology notes | `paper/methodology_notes.md` |
| Limitations | `paper/limitations.md` |
| Ethics | `paper/ethics.md` |
| OOD results table | `eval/results_ood/results_table.md` |
| Tests | `pytest` (35 passed, 1 xfailed for unmet 99% crisis target) |

**Suggested citation line for the report cover:**  
*Sam — Locally Fine-Tuned Clinical-Interview LLM (Research Prototype). Computer Science project report. Not a medical device.*

---

## Appendix A — Disclaimer (include on any shared PDF)

Sam is an academic research prototype trained on public data and fictional patients. It does not diagnose psychiatric conditions, does not prescribe medication, and is not a substitute for a licensed clinician. Percentages measure **criteria coverage from conversation**, not the probability of illness. If you or someone else is in crisis, contact local emergency services or call/text **988** (US/Canada), text **HOME to 741741**, or visit [https://findahelpline.com/](https://findahelpline.com/).

