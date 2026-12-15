# FAR-Trans GSB Final — LLM reranker over a Latest-buy candidate pool

Bui Duc Trung and Aleksandr Ivanov · LLM4Rec (GSB), final project, December 2026.

**Question.** Given a strong recency candidate pool, does a zero-shot LLM reranker improve on the
pool's own original order, and how much of its ranking follows the order in which candidates are presented?

**Submitted method:** `llmrank` — `Qwen/Qwen3-1.7B` (1.7B parameters) reranks a 50-asset Latest-buy pool.
Submission file: [`runs/official_latest50/submission_predictions.csv`](runs/official_latest50/submission_predictions.csv)
(4,330 rows, sha256 `63737ced4df964ab34a0307c09a213806a5559ac80ece1d1a396938e678b8b2d`), scored by the official
evaluator in [`runs/official_latest50/evaluator_output.json`](runs/official_latest50/evaluator_output.json).

## Results (mean nDCG@10)

| Method | Dev (200 users, cutoff 2021-06-01) | Official (433 users, cutoff 2021-09-01) | Invalid → fallback (official) | Run folder |
|---|---:|---:|---:|---|
| Popularity | 0.2694 | 0.2164 | — | any run (`popularity`) |
| Latest buy = original order of the same pool (matched control) | 0.5053 | **0.5017** | — | any run (`latest_buy`, `candidate_order_first10`) |
| **LLM rerank, pool of 50, recency order (submitted)** | 0.4852 | **0.4801** | 114 / 433 | `dev_latest_shuffle_none`, `official_latest50` |
| LLM rerank, same 50 candidates, shuffled presentation (seed 42) | 0.4211 | 0.4364 | 128 / 433 | `dev_latest_shuffle_42`, `official_latest50_shuffle42` |
| LLM rerank, pool of 20 | 0.4736 | not run | — | `dev_latest20` |

Main comparison (C1): `llmrank` vs `candidate_order_first10` on identical candidates (0.4801 vs 0.5017).
Order ablation: same candidates, only presentation order shuffled (0.4801 vs 0.4364).
The method was chosen on the development set only; the official list was run once for the chosen
variant and once for the order ablation.
Under these conditions the tested LLM reranker did not improve on Latest buy; this is not a claim
about LLMs for recommendation in general.

Official fallback breakdown (submitted run): 79 prompts exceeded the 8,192-token context budget,
28 outputs contained duplicate ISINs, 7 contained an ISIN outside the candidate set. Every failed user
receives the pool's original top 10 (= Latest buy); no user is dropped (`--on-invalid fallback`).

## What this repository contains

| File | Purpose |
|---|---|
| `trung_ranker.py` | Our only method code. Builds the Latest-buy pool (all eligible assets the user bought before the cutoff, newest first, ISIN tie-break, popularity fill to N) and calls the course `ranker.py` unchanged (prompt, parser, validation, fallback, logging). Asserts that the pool's first 10 equal `latest_buy` for every user. |
| `make_dev_users.py` | Builds the development user list with the official selection rule at an earlier cutoff. With `--cutoff 2021-09-01 --selection-start 2021-06-01` it reproduces the official 433 users (sorted sha256 `eaf915bb…`, as in `protocol.json`). |
| `dev_users_200.txt` | Development users: cutoff 2021-06-01, selection history from 2021-03-01, 60-day window to 2021-07-31 (458 qualify; first 200 by sha256('42:'+id)). The dev window ends before the official cutoff. |
| `extract_submission.py` | Copies the `llmrank` rows out of a multi-method `predictions.csv`. |
| `runs/<run>/` | `predictions.csv` (all methods), `metrics.json`, `per_user.json`, `run_manifest.json` (settings, runtime, failures), `generations.jsonl` (every prompt and raw response), `final_responses.jsonl` (parse result and fallback per user). |
| `*.log` | Console output of each run. |

Not included: the FAR-Trans data (download from the University of Glasgow) and the course package
`FAR_Trans_GSB_Final_433_v2.zip` (starter, LLM baselines, evaluator, `users.txt`).

## Environment

## C2: reproduce every reported score without a GPU

The completed English manuscript is in `paper/final_report.md`, with an editable
`paper/final_report.docx` and rendered `paper/final_report.pdf`. Its scores refer to
the archived experiment snapshot `8b6b1b7f112b30113a178bc18e66b6a51993cd0c`.

From this repository root, use Python 3.12:

```bash
python -m pip install -r analysis/requirements.txt
python -m unittest discover -s analysis -p 'test_*.py'
python analysis/reproduce.py --data-dir /absolute/path/to/FAR-Trans
python analysis/review_diagnostics.py --data-dir /absolute/path/to/FAR-Trans
python analysis/build_report.py
```

`--data-dir` must directly contain `transactions.csv`, `asset_information.csv`,
`customer_information.csv`, and `close_prices.csv`. For the existing Windows
workspace, use `--data-dir ../FAR-Trans/FAR-Trans`.

The score replay requires only NumPy and pandas; it does not require the external
course package, Qwen, CUDA, an API key or new model inference. It verifies all four
source hashes, temporal eligibility, all individual nDCG scores, all six method
means for each of the five runs, reconstructed candidate pools, original fallback
lists and parsed raw model responses. It also regenerates candidate recall,
presentation-position diagnostics, timing summaries, subgroup tables and selected
gain/loss examples. Differences above numerical tolerance stop execution with an
assertion failure. Results are saved in `analysis/results/verification.json`,
`recomputed_scores.csv`, `user_analysis.csv`, `subgroups.csv`, and `examples.json`.

The two key official means must be `latest_buy = 0.5017324973355878` and
`llmrank = 0.48013159388944915`. The official shuffle mean must be
`0.4364468099990392`. This reproduces measurement from archived outputs; the GPU
commands below reproduce inference and require the original course package.

The final analysis corrects three draft diagnostics using raw records: the official
valid-output first-ten presentation share is 69.7% (shuffle 18.2%); the mean number
of previously bought picks is 8.1; development overflow counts are 36 of 58 total
fallbacks for pool 50 and 4 of 35 for pool 20. Main nDCG scores and submitted
predictions are unchanged. `analysis/results/verification.json` records each value.

`python analysis/build_report.py` regenerates Markdown, DOCX and the figure. Export
the DOCX to PDF with a document renderer; on Windows with Microsoft Word installed:

```powershell
powershell -File analysis/export_report.ps1
```

The optional `paper/ai_review.json` supplies the completed PaperReview link when
the manuscript is rebuilt. The link is a review record, not an experimental input.

## Revisions following external review

The completed review token and access page are recorded in `paper/ai_review.json`
and the final manuscript. `paper/review_response.md` maps substantive comments to
changes and identifies follow-up experiments that were not run. The review applies
to the earlier seven-page PDF; its SHA-256 is retained in the review record.

`analysis/review_diagnostics.py` reproduces the added oracle ceiling, the four-group
shuffle decomposition, partial top-ten agreement, repeat/new relevance components
and a descriptive user-bootstrap interval. It uses the unchanged saved outputs;
no generation or model selection is performed. New CSV/JSON diagnostics are saved
under `analysis/results`. The final revised PDF contains eight pages.

## Original inference environment

- GPU: NVIDIA RTX 3080 Ti 12 GB (course machine), CUDA, bfloat16.
- Python 3.12, PyTorch 2.8.0+cu128, Transformers 4.57.6.
- Model: `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, local checkpoint.
- Decoding: greedy, thinking disabled, 512 new tokens, 8,192-token context, 15 most recent Buy events in the prompt.
- Data sha256 checked against `protocol.json` (all four files match).

## Reproduce

Assume the package is unzipped at `$PKG`, FAR-Trans at `$DATA`, the model at `$MODEL`, this repo at `$REPO`.

```bash
cp $REPO/trung_ranker.py $PKG/far_trans_llm_baselines/
cd $PKG/far_trans_llm_baselines

# Check the evaluator on a bundled reference (expect 0.501732)
(cd $PKG && python3 fkn_final_evaluate.py --data-dir $DATA --predictions reference_metrics/predictions.csv --method latest_buy)

# Development user list
python3 $REPO/make_dev_users.py --starter-dir $PKG/far_trans_starter --data-dir $DATA \
  --cutoff 2021-06-01 --selection-start 2021-03-01 --max-users 200 --out dev_users_200.txt

COMMON="--data-dir $DATA --horizon-days 60 --model $MODEL --device cuda --on-invalid fallback --pool latest"

# Development runs
python3 trung_ranker.py $COMMON --users-file dev_users_200.txt --cutoff 2021-06-01 --candidate-count 50 --output-dir runs/dev_latest_shuffle_none
python3 trung_ranker.py $COMMON --users-file dev_users_200.txt --cutoff 2021-06-01 --candidate-count 50 --shuffle-seed 42 --output-dir runs/dev_latest_shuffle_42
python3 trung_ranker.py $COMMON --users-file dev_users_200.txt --cutoff 2021-06-01 --candidate-count 20 --output-dir runs/dev_latest20

# Official runs (chosen variant + order ablation)
python3 trung_ranker.py $COMMON --users-file $PKG/users.txt --cutoff 2021-09-01 --candidate-count 50 --output-dir runs/official_latest50
python3 trung_ranker.py $COMMON --users-file $PKG/users.txt --cutoff 2021-09-01 --candidate-count 50 --shuffle-seed 42 --output-dir runs/official_latest50_shuffle42

# Submission file and official score (expect 0.480132)
python3 $REPO/extract_submission.py --predictions runs/official_latest50/predictions.csv --method llmrank \
  --out runs/official_latest50/submission_predictions.csv
(cd $PKG && python3 fkn_final_evaluate.py --data-dir $DATA --predictions $PKG/far_trans_llm_baselines/runs/official_latest50/submission_predictions.csv)
```

Generation is deterministic (greedy); numeric differences on other GPUs or dtypes are possible.
Model outputs are an experiment, not investment advice.
