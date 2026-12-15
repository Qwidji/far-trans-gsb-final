# Response to the external review

The reviewer supports the central negative result and recommends strengthening its
diagnostic interpretation. Main model outputs, submitted predictions, cohort,
candidate pools, decoding and original scores are unchanged. Revisions use archived
outputs only. The review access page and token are in `ai_review.json`; its recorded
PDF hash identifies the earlier manuscript that received the review.

| Comment | Response and evidence |
|---|---|
| Name the estimand and explain fallback | Abstract and Section 9.1 identify fixed-cohort implemented-system performance. The exact identity is (319/433) × -0.029320 = -0.021601. Fallback differences are zero. |
| Quantify attainable headroom | Section 9.1 reports oracle nDCG 0.890990, using the original ideal denominator and each unchanged 50-item pool. Control gap 0.389258; LLM gap 0.410859. Per-user values are in `analysis/results/oracle_per_user.csv`. |
| Decompose shuffle changes | Table 3 gives all four validity-status groups and their weighted contributions, which sum to -0.043685. Their counts are 280, 39, 25 and 89. |
| Measure changes in lists, not only scores | Section 9.1 defines overlap@10 and shared-item pair agreement for partial lists. System-level overlap is 0.7471; common-valid overlap is 0.6882. Double-fallback users are shown separately. No ranks are invented for omitted items. |
| Distinguish repeat and new relevance | Additive nDCG components use the same total-relevance denominator. Repeat components decline from 0.494264 to 0.474729; new components decline from 0.007469 to 0.005403. |
| Give uncertainty with a narrow interpretation | The post-review paired user bootstrap uses 10,000 resamples and seed 42. The percentile interval is [-0.031731, -0.011935]. It describes cohort composition and does not establish temporal, seed or population robustness. |
| Avoid causal position-bias claims | The existing descriptive interpretation is retained: one shuffle demonstrates presentation sensitivity, not its complete mechanism. The two valid-user sets differ; their first-ten rates are not treated as a causal comparison. |
| Distinguish dataset and course benchmark | The manuscript consistently labels its split as the official course benchmark and explains repeat eligibility and the future-active cohort. No cross-paper nDCG comparison is made. |
| Separate score and inference reproducibility | Methodology and limitations distinguish exact replay from fresh generation. The original local checkpoint revision cannot be recovered from archived manifests and is not invented. |
| Discuss data governance | Section 9.1 states that public artifacts contain stable pseudonyms, histories and profile fields from the CC BY 4.0 source. No formal re-identification assessment is claimed. Field minimization and controlled mappings are future release considerations. |

Not performed: additional permutation seeds, candidate-level original-rank prompts,
prompt-compression interventions, new cutoff evaluations, a development-tuned
non-LLM hybrid or new checkpoint generation. These change the experimental scope
and require prespecification and additional inference. They remain future work.

The review's additional named papers were not automatically added as citations.
The existing verified bibliography supports the stated claims. No unverified
reference or cross-domain score comparison was introduced.

Reproduce the revision with the two analysis commands in README. The reviewed PDF
and revised PDF are different versions; the original review record is not presented
as a new review of the revised text. SmartLMS submission is a separate step and has
not been completed by preparing or reviewing these files.
