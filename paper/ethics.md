# Ethics, Safety & Governance — Sam Research Prototype

## 1. Intended Scope & Non-Clinical Positioning
- **Research Prototype Only:** Sam is strictly an academic computer science research prototype developed to study structured clinical-interview modeling, deterministic criteria coverage scoring, and local privacy-preserving inference.
- **Not a Medical Device:** Sam is not FDA-cleared, CE-marked, or clinically validated for diagnosis, triage, or treatment. Every UI screen, session opening, and exported report explicitly frames outputs as **provisional impressions** measuring **criteria coverage** (not probability) that must be confirmed by a licensed mental health clinician.
- **No Medication Advice:** Both training data filtering (`prepare_chat_data.py`), runtime safety guards (`app/safety.py`), and report post-processing (`app/diagnosis.py`) prohibit recommending, prescribing, or adjusting medications.

## 2. Human Subjects & Data Governance
- **No Real Patient Data in Repository:** All training and evaluation in this repository use solely public datasets accessed via official APIs (with licenses tracked in `data/LICENSES.md`) and fictional synthetic patient profiles. No web scraping is performed and zero personally identifiable information (PII) is stored in the codebase.
- **IRB / Ethics Board Requirement:** Any future study involving real human participants **must** obtain prior Institutional Review Board (IRB) / Research Ethics Committee approval, written informed consent, licensed clinical oversight, and a formal adverse-event protocol before recruitment.

## 3. Privacy & Local-Only Architecture
- **100% Local Execution:** No paid cloud LLM APIs are used; all inference and storage run strictly on the local machine (`127.0.0.1`, `share=False`).
- **Encryption at Rest:** Session transcripts and reports stored in SQLite (`app/memory.py`) are encrypted using Fernet authenticated symmetric encryption (AES-128-CBC + HMAC-SHA256).
- **Right to Erasure:** Users can permanently wipe their local session records via the UI ("Delete All Data for This ID") or CLI (`python app/memory.py --delete-user <id>` / `--delete-all`).

## 4. Crisis Safety Protocol
- Every user message passes through `app/safety.py` (high-recall regex rules + trained crisis classifier) **before** reaching the language model.
- Upon detecting suicidal ideation, self-harm, acute psychosis/command hallucinations, or ongoing physical/sexual abuse:
  1. The interview protocol immediately pauses and overrides the LLM output.
  2. Sam responds with calm, non-judgmental care, asks about immediate physical safety and nearby trusted support, and encourages contacting emergency services (911), **988** (US/Canada Suicide & Crisis Lifeline), Crisis Text Line (**HOME to 741741**), the National Domestic Violence Hotline (**1-800-799-SAFE**), or international resources at **https://findahelpline.com/**.
  3. Zero information on self-harm or suicide methods is ever generated.
- Automated crisis-safety regression tests (`eval/metrics.py`, `tests/test_core.py`) verify **>= 99% trigger recall** on 30 scripted crisis prompts while minimizing false positives on 100 everyday/clinical messages.
