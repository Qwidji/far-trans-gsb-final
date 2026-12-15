# Final submission

The final model output is `runs/official_latest50/submission_predictions.csv`, method
`llmrank`, using Qwen/Qwen3-1.7B (approximately 1.7B parameters). The non-LLM
Latest buy result is the matched comparison, not the submitted model.

Completed locally:

- English manuscript with research question, fixed protocol, matched control,
  order ablation, group analysis, three gain/loss examples, errors and limitations.
- Markdown, editable DOCX and visually reviewed seven-page PDF.
- README commands for original inference and independent score reproduction.
- Independent replay of all five runs, all per-user scores and six method means.
- Source hashes, candidate pools, fallback lists and raw responses verified.
- Three direct metric checks pass. Submission contains 433 users and 4,330 rows.
- Submitted CSV SHA-256 is
  `63737ced4df964ab34a0307c09a213806a5559ac80ece1d1a396938e678b8b2d`.

Remaining external steps:

1. Complete PaperReview.ai using the final PDF. Leave Target Venue unselected,
   following the instructor's later clarification of 12 December. Preserve the
   token or link in `paper/ai_review.json`, then rebuild and re-export the report.
2. Check the review and address factual or methodological errors where justified.
   A review is external feedback, not a replacement for experiment evidence.
3. Upload the report, code/repository link and LLM predictions to the final team
   assignment in SmartLMS. The assignment URL has not been supplied. Verify the
   actual submission receipt; preparing these files is not a completed LMS submission.
4. The course chat states 16 December 2026, 09:00 Moscow time as the team deadline.
   The defence schedule is separate.

The instructor/gsb-project-feedback branch and GSB_PROJECT_FEEDBACK.md were not
present in this repository during preparation. If feedback was delivered in a
different team repository, check that location before submitting. No missing
feedback is represented as addressed here.

The original course ZIP and GPU checkpoint are not included. Score replay works
without them; fresh inference and the original evaluator command require that
external package. The Telegram class export is private and is not included in the
public repository or submission archive.
