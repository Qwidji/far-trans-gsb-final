---
title: "Does a Zero-Shot LLM Reranker Improve a Strong Recency Ranking? Evidence from FAR-Trans"
---

**Authors:** Bui Duc Trung, Aleksandr Ivanov · **Course:** LLM4Rec (GSB), final project, December 2026
**Repository:** https://github.com/Qwidji/far-trans-gsb-final · **Commit:** `e7ca239` (update before submission)
**AI review (PaperReview.ai, no target venue):** [PASTE TOKEN OR LINK]

## Abstract

We study a large language model used as a *ranker* for financial asset recommendation on FAR-Trans.
On the official 433-user benchmark, Latest buy, which re-recommends a user's most recently bought assets,
is the strongest bundled method (nDCG@10 0.5017). We build a 50-asset candidate pool whose original top
ten is exactly Latest buy and ask a zero-shot Qwen3-1.7B model to rerank it. The matched control is
therefore also the strongest non-LLM baseline. The reranker scores 0.4801 (−0.022). On the 319 users with
a valid model output it improves 94 users, worsens 132 and ties 93. When the same candidates are presented
in a shuffled order, the score falls to 0.4364, and the share of the model's picks taken from the first ten
presented positions drops from 54% to 18%. The model therefore relies mostly on the order in which
candidates are shown rather than on the dated purchase history in its prompt. 114 of 433 outputs (26%)
could not be used, mostly because the prompt exceeded the 8,192-token context. Under these conditions the
tested reranker did not improve on Latest buy; we do not claim that LLMs cannot help this task.

## 1 Introduction

FAR-Trans customers buy the same assets repeatedly, so simple recency rules are hard to beat: on the
official benchmark Latest buy (0.5017) is more than twice as strong as Popularity (0.2164) or content-based
filtering (0.1919). An LLM reranker can only reorder what retrieval gives it, so if the course LLMRank
adaptation is fed CBF candidates it starts from a weak pool. In our earlier development study (HW3) moving
the reranker to a recency pool raised its score, but a shuffle ablation suggested that the gain came from
the presented order rather than from the model's reasoning.

**Research question.** *When a zero-shot LLM reranker receives a candidate pool whose original order is
already the strongest non-LLM ranking, does reranking improve nDCG@10 over that original order, and how
much of the model's ranking follows the presentation order rather than the user's history?*

The design follows the course constraint that the LLM is the object of study, not a means to the highest
score. The LLM acts only as a **Ranker**: it cannot add assets, so any difference from the control is due
to reordering.

[TEAMMATE: expand motivation if needed — why recency matters in retail investing, what a ranker could add
in principle (e.g. using asset categories or profile), 1 short paragraph.]

## 2 Related Work

Hou et al. (ECIR 2024, arXiv:2305.08845) show that LLMs can act as zero-shot rankers for sequential
recommendation, but that they are sensitive to the order in which candidates are presented (position bias)
and benefit from prompts that make recency explicit. The course LLMRank adaptation uses their sequential,
recency-focused prompt without in-context examples or multi-permutation aggregation. Retrieve-then-rerank
pipelines are bounded by first-stage recall, which motivates matching the pool to the strongest retrieval
rule. LLM-Rec (arXiv:2307.15780) instead uses the LLM as an encoder that paraphrases item descriptions;
the course Encoder reference follows that route. FAR-Trans (Sanz-Cruzado et al., 2024) provides the
customer, asset, price and transaction records used here.

[TEAMMATE: add 2–3 recent works on LLM rerankers / position bias / repeat consumption, one sentence each,
and say how our question differs.]

## 3 Method

**Protocol (official, unchanged).** Course package `FAR_Trans_GSB_Final_433_v2`: prediction cutoff
1 September 2021; relevant items are distinct eligible assets bought from 1 September to 30 October 2021;
785 eligible assets; 433 official users; 10 distinct eligible assets per user; mean nDCG@10 over all users.
All four data files match the hashes in `protocol.json`, and the bundled references reproduce exactly
(e.g. Latest buy 0.501732).

**Development set.** Methods were chosen on a separate development set and the official list was run
only for the chosen variant and its order ablation. We applied the official selection rule at an earlier
cutoff: 1 June 2021, at least one eligible Buy from 1 March, and at least three distinct eligible Buys in
the 60-day window that ends 31 July 2021, before the official cutoff. 458 users qualify; we use the first
200 in sha256 order. As a check, the same script with the official dates reproduces the official 433 users.

**Candidate pool (our change).** For each user: every eligible asset bought before the cutoff, newest
first (ISIN tie-break), then filled by popularity to 50 assets. By construction the first ten candidates
equal the official Latest buy list, and the code asserts this for every user. The median user has 15 past
bought assets (maximum 113), so most pools contain the full purchase history.

**Ranker.** The course `ranker.py` is reused unchanged: prompt, parser, validation and fallback. The
prompt contains the as-of profile, buy counts for every past asset with metadata, the 15 most recent dated
Buy events, and the 50 candidates; the model returns ten candidate ISINs. Model `Qwen/Qwen3-1.7B`
(1.7 billion parameters), revision `70d244cc…`, bfloat16 on an RTX 3080 Ti, Transformers 4.57.6, greedy
decoding, thinking disabled, 512 new tokens, 8,192-token context. On invalid output (wrong count,
duplicate, out-of-pool ID, or a prompt that exceeds the context) the user receives the pool's original top
ten, which equals Latest buy; no user is dropped.

**Comparisons.** (1) *Main claim:* `llmrank` vs the original order of the identical candidates.
(2) *Order ablation:* identical candidates and prompt, only the presentation order is shuffled (seed 42).
(3) *Pool size* (development only): 20 instead of 50 candidates, to reduce context overflow.

## 4 Results

| Method | Dev (200) | Official (433) | Unusable outputs (official) |
|---|---:|---:|---:|
| Popularity | 0.2694 | 0.2164 | — |
| CBF | 0.1894 | 0.1919 | — |
| Latest buy = original pool order (control) | 0.5053 | **0.5017** | — |
| **LLM rerank, 50 candidates, recency order (submitted)** | 0.4852 | **0.4801** | 114 |
| LLM rerank, same candidates, shuffled order | 0.4211 | 0.4364 | 128 |
| LLM rerank, 20 candidates | 0.4736 | — | — |

*Rows testing the main claim:* control 0.5017 vs reranker 0.4801 on the same 433 users and the same
50 candidates per user. The submitted official score is reproduced by the course evaluator
(`runs/official_latest50/evaluator_output.json`, predictions sha256 `63737ced…`).

**Selection on development data.** Both LLM variants were below the control on the development set.
We submit the better one (50 candidates). Part of its advantage over the 20-candidate variant is
mechanical: with 50 candidates more prompts overflow (58 vs 35 of 200) and fall back to Latest buy, which
is the stronger ranking. Fewer fallbacks mean more users actually reranked, and a lower mean.

**Where the model actually reranked.** On the 319 official users with a valid output the mean change is
−0.029: 94 users improve, 132 get worse and 93 tie. The reranker rarely keeps the control's set of ten
(13 of 319 users) and on average 7.1 of its 10 picks are assets the user has bought before, so it mostly
reshuffles the user's history rather than introducing new assets.

**Order ablation.** Shuffling only the presentation order lowers the official score from 0.4801 to 0.4364
(dev: 0.4852 to 0.4211). With the recency order, 54% of the model's picks come from the first ten
presented positions (median position 9); with shuffled order this drops to 18% (median 24), and on valid
outputs the mean change against the control falls from −0.029 to −0.093 (71 better, 187 worse). The model
does receive the dated Buy events, but it does not recover the recency order from them: its quality
depends mainly on being shown candidates in a good order, consistent with the position bias reported by
Hou et al.

[TEAMMATE: **4.x When does the reranker help or hurt?** Split the 319 valid official users by number of
past bought assets (e.g. ≤5, 6–20, >20) and by number of relevant assets; report mean Δ and better/worse
counts per group (data: `runs/official_latest50/per_user.json`, `final_responses.jsonl`). One table + a
paragraph. Then 2–3 short examples of large gains and losses: what the model moved up or down.]

## 5 Failure Analysis

114 of 433 official outputs were unusable and fell back to the original order:

- **Context overflow (79 users).** The prompt lists every past bought asset with metadata plus 50
  candidates; for users with long histories it exceeds 8,192 tokens and the model is never called. These
  users are effectively served by Latest buy, which inflates the reranker's mean.
- **Duplicate ISINs (28).** The model repeated an asset instead of returning ten distinct IDs.
- **Out-of-pool ISIN (7).** The model produced an ID not in the candidate list. In HW3 such errors were
  near-miss codes that differ from a real candidate by one or two characters.

No parse repairs were needed for valid outputs. Two prompts per run were identical to an earlier one and
were served from the cache.

## 6 Limitations

One model of 1.7B parameters, one prompt, greedy decoding and one shuffle seed; no significance tests.
A quarter of official users never reached the model, so the measured effect describes the 319 reranked
users mixed with Latest buy for the rest. Prompt compression (fewer history items, shorter metadata) or a
larger context was not tried within the deadline. The development set comes from an earlier period than
the official window and may differ in behaviour. nDCG@10 measures purchase prediction, not suitability or
returns; nothing here is investment advice. All results are for this protocol: they show that *this*
reranker did not improve on Latest buy here, not that LLMs cannot help financial recommendation.

## 7 Conclusion

Given a candidate pool already ordered by the strongest non-LLM rule, zero-shot reranking with
Qwen3-1.7B lowered nDCG@10 from 0.5017 to 0.4801 on the official benchmark. The model's output follows the
presentation order: shuffling the same candidates costs a further 0.044. For this task the useful signal
lies in recency, and the tested reranker does not extract it from dated events on its own. Natural next
steps are shorter prompts that avoid context overflow and order-robust prompting (several permutations
with aggregation, as in Hou et al.).

## Reproducibility

Code, development user list, all run outputs (predictions, per-user scores, manifests, every prompt and raw
response) and the exact commands are in the repository README. Commit `e7ca239`.

## References

- Hou, Y. et al. Large Language Models are Zero-Shot Rankers for Recommender Systems. ECIR 2024. arXiv:2305.08845.
- Lyu, H. et al. LLM-Rec: Personalized Recommendation via Prompting Large Language Models. arXiv:2307.15780.
- Sanz-Cruzado, J. et al. FAR-Trans: An Investment Dataset for Financial Asset Recommendation. 2024.
- Qwen Team. Qwen3 Technical Report. 2025. Model: https://huggingface.co/Qwen/Qwen3-1.7B
