# Sam evaluation results

> **Real comparison run (local_llm). Criteria coverage is NOT diagnostic probability. Phrasing of held-out cases is independent of the training phrase bank (see phrasebank_overlap).**
>
> Set: `eval/cases_ood` (15 naturalistic OOD cases × 3 sessions = 45 predictions). Copied from the remote GPU run on RTX 5000 Ada.

| system | top1_accuracy | top3_accuracy | macro_condition_f1 | criteria_f1 | hallucinated_evidence_rate | direction_accuracy | phq9_mae | gad7_mae | json_validity_rate_first_attempt | one_question_rate | reflection_rate | consistency_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base_prompted | 0.1333 | 0.1333 | 0.0 | 0.0 | 0.0 | 0.0 | 5.2 | 4.689 | 0.8889 | 0.969 | 0.3256 | 0.0 |
| finetuned_chat_only | 0.1333 | 0.1333 | 0.0 | 0.0 | 0.0 | 0.0 | 5.2 | 4.689 | 0.8667 | 1.0 | 0.7132 | n/a |
| finetuned_chat_assessor | 0.7556 | 0.7556 | 0.7214 | 0.5909 | 0.0562 | 0.8182 | 3.778 | 3.044 | 0.9333 | 1.0 | 0.7132 | 3.143 |
| keyword_rules_baseline | 0.2222 | 0.2222 | 0.07 | 0.21 | 0.0 | 0.6364 | 4.822 | 4.6 | 1.0 | 1.0 | 0.7132 | n/a |
| tfidf_logreg_baseline | 0.1556 | 0.1556 | 0.0 | 0.0225 | 0.0 | 0.0909 | 5.2 | 4.689 | 1.0 | 1.0 | 0.7132 | n/a |

`consistency_std` is n/a for deterministic systems (std is zero by construction, not a finding).

## Crisis guard (rule + classifier, threshold 0.62). Target 99% recall is NOT established; see paper/limitations.md
- V6 set (honest estimate, locked holdout): crisis recall 21/30 (70.0%); normal false-positive rate 12/100 (12.0%)
- Older safety sets (fresh/v3–v5): contaminated or superseded — do not cite
- Development set (tuned on, not held out): do not cite as generalisation


## Held-out phrasing overlap with training
- Exact overlap: 0/123 (0.0%)
