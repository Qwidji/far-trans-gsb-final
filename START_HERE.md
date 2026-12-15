# Final team submission

Authors: Bui Duc Trung and Aleksandr Ivanov. Course: LLM4Rec GSB.
Repository: https://github.com/Qwidji/far-trans-gsb-final
Merged main snapshot: f0e422a3a3ddd8ffb39e7692366b710812e81f76

## Files to assess

- `paper/final_report.pdf`: final English report, including the AI review access
  link and token. `paper/final_report.md` is its matching editable source.
- `runs/official_latest50/submission_predictions.csv`: submitted LLM method
  `llmrank`; 433 investors, ten unique eligible assets each, 4,330 rows.
- `README.md`: experiment settings and original generation/evaluation commands.
- `trung_ranker.py`: method code, including order/history ablations.
- `runs/`: all nine saved development and official-course runs, with per-user
  scores, predictions, prompts, raw generations and failure records.
- `analysis/results/`: independently recomputed scores and diagnostics.

The report corrections (36/4 overflows, 8.1 previously bought picks and 69.7%
first-ten share) are merged in main. For this archive, an explicit review access
link was added next to the existing token and the PDF was exported again. A new author-supplied review token was then inserted into both manuscript formats.
All experiment artifacts, submitted CSV and original model scores are unchanged. The standalone analysis tools are supplied as additional verification
utilities; they do not replace the method or regenerate model outputs.

## Verify saved scores without GPU inference

Use Python 3.12 from this directory:

```bash
python -m pip install -r requirements_verification.txt
python -m unittest discover -s analysis -p 'test_*.py'
python analysis/reproduce.py --data-dir /absolute/path/to/FAR-Trans
python analysis/review_diagnostics.py --data-dir /absolute/path/to/FAR-Trans
```

The data directory directly contains the four original CSV files. Source hashes
and every individual and aggregate score are checked. Generation is not rerun.
The original course ZIP and model checkpoint are external dependencies for fresh
GPU inference and the original course evaluator; see README. Data, model weights,
credentials and Git history are not included in this submission archive.

## Main result

Latest buy control: 0.5017324973355878 nDCG@10.
Submitted LLM: 0.48013159388944915 nDCG@10.
Submitted CSV SHA-256:
63737ced4df964ab34a0307c09a213806a5559ac80ece1d1a396938e678b8b2d.

These scores measure purchase prediction on the official course cohort, not
profitability or suitability. Preparing this archive does not itself submit it to
SmartLMS.

## Final manuscript clarification

This revision adds the explicit main bootstrap procedure, a matched valid/fallback cohort table, and a sharper conclusion. No model outputs or selected method were changed. The included review token refers to the preceding manuscript version; these subsequent clarifications have not been independently reviewed again.
