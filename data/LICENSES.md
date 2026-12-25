# Dataset Licenses & Provenance Log

> **Policy:** Sam uses ONLY public datasets obtained via official APIs (HuggingFace `datasets`),
> formally licensed academic datasets obtained through their respective Data Use Agreements (DUAs),
> and fictional synthetic dialogues generated locally. **No web scraping is ever performed.**

---

## 1. Public Datasets (Auto-Downloaded via `data/download_datasets.py`)

| Dataset | HuggingFace / Source ID | License / Terms | Usage in Sam | Label Caveats |
| :--- | :--- | :--- | :--- | :--- |
| **Mental Health Counseling Conversations** | `Amod/mental_health_counseling_conversations` | Open / Public research dataset (check HF dataset card for attribution) | Stream A (`sam-chat` empathy & counseling phrasing after PII scrubbing & MI reformatting) | Q&A pairs from public counseling forums; single-turn, variable counselor style |
| **Counsel Chat** | `nbertagnolli/counsel-chat` | MIT / Public research dataset (Bertagnolli, 2020) | Stream A (`sam-chat` supportive language; filtered for advice/medication/blunt diagnosis) | Licensed therapist replies to anonymous public questions; not diagnostic interviews |
| **ESConv (Emotional Support Conversations)** | `thu-coai/esconv` | MIT / CC-BY-4.0 (Liu et al., ACL 2021) | Stream A (`sam-chat` multi-turn emotional support with strategy labels: Question, Reflection, Affirmation) | Crowd-sourced peer support dialogues, not licensed clinical sessions |
| **MentalChat16K** | `ShenLab/MentalChat16K` | CC-BY-4.0 / Research use (Xu et al., 2025; verify HF card) | Stream A (`sam-chat` empathetic counseling dialogues) | Mix of synthetic and public counseling interactions |
| **Dreaddit** | `andreagasparini/dreaddit` (Turcan & McKeown, EMNLP 2019) | Research / Academic use (Reddit public posts curated by Columbia NLP) | Evaluation baseline stress-detection benchmark (`eval/baselines.py`) | Crowd-annotated stress labels on short social posts, not clinical diagnoses |

---

## 2. Gated / License-Required Clinical Datasets (Optional — Manual DUA Required)

Sam runs end-to-end **without** these datasets. If you obtain formal academic approval, pass the local path to the loaders in `data/download_datasets.py` or `eval/run_eval.py`.

| Dataset | Custodian | Access / License Requirement | Intended Role in Sam |
| :--- | :--- | :--- | :--- |
| **DAIC-WOZ / E-DAIC** | USC Institute for Creative Technologies (ICT) | Signed EULA / academic researcher approval via `https://dcapswoz.ict.usc.edu/` | Optional external validation: Spearman correlation between Sam's MDD coverage % and ground-truth PHQ-8 |
| **eRisk (CLEF Labs)** | University of A Coruña / CLEF eRisk | Signed User Agreement for CLEF eRisk tasks (`https://erisk.irlab.org/`) | Optional depression / self-harm early-risk evaluation |
| **RSDD / SMHD** | Georgetown University IR Lab | Signed Data Usage Agreement (`https://ir.cs.georgetown.edu/resources/`) | Optional self-reported mental health classification baseline |
| **CLPsych Shared Tasks** | CLPsych Organizing Committee / UMD | IRB / ethics approval + Task DUA (`https://clpsych.org/`) | Optional suicide-risk / longitudinal clinical language evaluation |
| **AnnoMI** | Wu et al. (ICASSP 2022) | Research license / check GitHub repository terms (`https://github.com/uccollab/AnnoMI`) | Optional Motivational Interviewing adherence benchmark (reflection & open-question coding) |

---

## 3. Locally Generated Synthetic Data (Stream B & C)

- Generated locally by `data/generate_synthetic.py` using fictional case profiles and an open-weights base model (e.g., `Qwen/Qwen2.5-7B-Instruct`, Apache-2.0) or deterministic template simulator.
- Contains **zero real patient data** and **zero personally identifiable information (PII)**.
- Known limitations of synthetic data (generator style bias, simplified symptom presentation) are documented in `paper/limitations.md`.
