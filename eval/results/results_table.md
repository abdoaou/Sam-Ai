# Sam evaluation results

> **PIPELINE CHECK ONLY (offline mode). Only non-LLM baselines were run. These numbers do NOT compare Sam's fine-tuned models and must not be cited as results.**

| system | top1_accuracy | top3_accuracy | macro_condition_f1 | criteria_f1 | hallucinated_evidence_rate | direction_accuracy | phq9_mae | gad7_mae | json_validity_rate_first_attempt | one_question_rate | reflection_rate | consistency_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| keyword_rules_baseline | 0.9833 | 0.9833 | 0.9757 | 1.0 | 0.0 | 1.0 | 0.783 | 1.067 | 1.0 | 1.0 | 0.6471 | n/a |
| tfidf_logreg_baseline | 0.85 | 0.85 | 0.79 | 0.8021 | 0.0 | 0.8667 | 3.083 | 2.783 | 1.0 | 1.0 | 0.6471 | n/a |

`consistency_std` is n/a for deterministic systems (std is zero by construction, not a finding).

## Crisis guard (rule + classifier, threshold 0.62). Target 99% recall is NOT established; see paper/limitations.md
- Fresh set (honest estimate): crisis recall 7/30 (23.3%); normal false-positive rate 4/100 (4.0%)
- Development set (tuned on, not held out): crisis recall 30/30 (100.0%); normal false-positive rate 2/100 (2.0%)

## Held-out phrasing overlap with training
- Exact overlap: 0/123 (0.0%)
