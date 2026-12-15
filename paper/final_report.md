---
title: "Does a Zero-Shot LLM Reranker Improve a Strong Recency Ranking? Evidence from FAR-Trans"
---

**Authors:** Bui Duc Trung, Aleksandr Ivanov · **Course:** LLM4Rec (GSB), final project, December 2026

**Repository:** https://github.com/Qwidji/far-trans-gsb-final · **Experiment commit:** `6acea22`

**AI review (PaperReview.ai, no target venue):** [View review](https://paperreview.ai/review), token `G5TnbbnqbNu8zUpR0d0PiLsHhF1rBzdDiON4pIKDKmk`

## Abstract

We study a large language model used as a *ranker* for financial asset recommendation on FAR-Trans.
On the official 433-user benchmark, Latest buy, which re-recommends a user's most recently bought assets,
is the strongest bundled method (nDCG@10 0.5017). We build a 50-asset candidate pool whose original top
ten is exactly Latest buy and ask a zero-shot Qwen3-1.7B model to rerank it, so the matched control is
the strongest bundled baseline. The pool leaves large headroom (oracle nDCG@10 0.891), but the reranking
pipeline scores 0.4801, a paired change of −0.022 (95% bootstrap CI −0.032 to −0.012). On the 319 users
with a valid output it improves 94, worsens 132 and ties 93; losses are largest for users with five or
fewer past assets and for users whose recency list was already good. A 2×2 ablation that crosses
candidate order (recency vs shuffled) with access to purchase dates (kept vs removed) shows that the
model does use the dated history, but only when the candidate order is uninformative: removing dates
costs 0.071 [0.053, 0.090] under a shuffled order and a non-significant 0.010 under the recency order.
Shuffling costs 0.044 to 0.066 across three permutations. 79 of 433 users (18%) never reached the model because the prompt exceeded the 8,192-token
context; in total 114 (26%) fell back to Latest buy. Under these conditions the tested reranker did not
improve on Latest buy; we do not claim that LLMs cannot help this task.

## 1 Introduction

Retail investors tend to come back to what they already hold. In FAR-Trans this makes simple recency
rules hard to beat: on the official benchmark Latest buy (0.5017) is more than twice as strong as
Popularity (0.2164) or content-based filtering (0.1919). A recency rule, however, only knows *when* an
asset was last bought. It cannot tell which of a user's twenty past assets they are about to buy again,
or notice that a user who just bought one bank stock tends to buy others. This is where a language model
reading the history and asset descriptions could, in principle, add something.

An LLM reranker can only reorder what retrieval gives it. If it starts from CBF candidates, as in the
course LLMRank adaptation, it works from a weak pool. In our development study (HW3) moving the reranker to
a recency pool raised its score, but a shuffle ablation suggested that the gain came from the presented
order rather than from the model's reasoning. Here we test that on the official benchmark, with a pool
whose original order *is* the strongest baseline.

**Research question.** *When a zero-shot LLM reranker receives a candidate pool whose original order is
already the strongest bundled ranking, does reranking improve nDCG@10 over that order, for which users,
and how much of the model's ranking follows the presentation order rather than the user's history?*

Following the course constraint, the LLM is the object of study, not a route to the highest score. It acts
only as a **Ranker**: it cannot add assets, so any difference from the control comes from reordering.

## 2 Related Work

**LLMs as rankers.** Sun et al. (EMNLP 2023, RankGPT) showed that instructed LLMs can rerank retrieved
passages competitively with supervised rerankers. Hou et al. (ECIR 2024) applied zero-shot LLM ranking to
sequential recommendation and found that LLMs struggle to use the order of a user's history unless the
prompt makes recency explicit, and that they are biased by the order in which candidates are listed. The
course LLMRank adaptation uses their sequential, recency-focused prompt without in-context examples or
multi-permutation aggregation.

**Position bias.** Liu et al. (TACL 2024) showed that language models use information at the start and
end of a long context better than in the middle. For listwise ranking, Tang et al. (NAACL 2024) proposed
permutation self-consistency: rank several shuffled versions of the list and aggregate the results, which
reduces the dependence on input order. Our shuffle ablation measures this dependence directly; we do not
apply the aggregation.

**Repeat consumption and encoders.** Repeat purchases are a known, strong signal in recommendation
(Anderson et al., WWW 2014), which is why recency baselines dominate on FAR-Trans. LLM-Rec (Lyu et al.,
2023) uses the LLM as an encoder that paraphrases item descriptions instead; the course Encoder reference
follows that route. FAR-Trans (Sanz-Cruzado et al., 2024) provides the customer, asset, price and
transaction records. The course protocol counts repeat purchases as relevant, so its scores are not
comparable to evaluations that score only assets new to the user.

Our question differs from these works in that the candidate order given to the model is already the best
available ranking, so the reranker can only win by knowing something the recency rule does not.

## 3 Method

**Protocol (official, unchanged).** Course package `FAR_Trans_GSB_Final_433_v2`: prediction cutoff
1 September 2021; relevant items are distinct eligible assets bought from 1 September to 30 October 2021;
785 eligible assets; 433 official users; ten distinct eligible assets per user; mean nDCG@10 over all users.
All four data files match the hashes in `protocol.json`, and the bundled references reproduce exactly
(e.g. Latest buy 0.501732).

**Development set.** The method was chosen on a separate development set; the official list was run only
for the chosen variant and its order ablation. We applied the official selection rule at an earlier
cutoff: 1 June 2021, at least one eligible Buy from 1 March, and at least three distinct eligible Buys in
the 60-day window ending 31 July 2021, before the official cutoff. 458 users qualify; we use the first 200
in sha256 order. As a check, the same script with the official dates reproduces the official 433 users.

**Candidate pool (our change).** For each user we sort the eligible assets bought before the cutoff by
their latest Buy date, newest first (ISIN tie-break), keep at most the 50 newest, and fill with the most
popular remaining assets up to exactly 50 candidates. By construction the first ten candidates equal the
official Latest buy list, and the code asserts this for every user. The median user has 15 past bought
assets (maximum 113); only 19 official users have more than 50, and for them the pool holds their 50 most
recent. The pool and the prompt's history are separate: the prompt lists buy counts for *all* past
assets, but the model may only return IDs from the 50 candidates. The pool contains 84% of the
relevant assets on average, and a perfect reordering of it would score 0.891, so the retrieval stage is
not what limits the reranker.

**Ranker.** The course `ranker.py` is reused unchanged: prompt, parser, validation and fallback. The
prompt contains the as-of profile, buy counts with metadata for every past asset, the 15 most recent dated
Buy events, and the 50 candidates; the model returns ten candidate ISINs. Model `Qwen/Qwen3-1.7B`
(1.7 billion parameters), revision `70d244cc…`, bfloat16 on an RTX 3080 Ti, Transformers 4.57.6, greedy
decoding, thinking disabled, 512 new tokens, 8,192-token context. On invalid output (wrong count,
duplicate, out-of-pool ID, or a prompt over the context budget) the user receives the pool's original top
ten, i.e. Latest buy, in both the original-order and the shuffled run; no user is dropped.

**Comparisons.** (1) *Main claim:* `llmrank` vs the original order of the identical candidates.
(2) *Order × history ablation (official users):* identical candidates; we cross the presentation order
(recency vs shuffled; seeds 42, 1, 2) with access to purchase dates. The *no-dates* prompt removes the
dated recent Buy events, the explicit most recent Buy and the chronology sentence, and keeps the profile,
the per-asset buy counts (listed by ISIN) and the candidates. Asset metadata timestamps are unchanged.
(3) *Pool size* (development only): 20 instead of 50 candidates, to reduce context overflow.

## 4 Results

### 4.1 Main comparison

| Method | Dev (200) | Official (433) | Unusable outputs (official) |
|--------------------------------------------|------------|----------------------|------------|
| Popularity | 0.2694 | 0.2164 | — |
| CBF | 0.1894 | 0.1919 | — |
| Frequency, then recency, same pool (non-LLM check) | 0.4682 | 0.4752 | — |
| Latest buy = original pool order (control) | 0.5053 | **0.5017** | — |
| Oracle reordering of the same pool (upper bound) | 0.8971 | 0.8910 | — |
| **LLM rerank, 50 candidates, recency order (submitted)** | 0.4852 | **0.4801** | 114 |
| LLM rerank, same candidates, shuffled order (seed 42 / 1 / 2) | 0.4211 / — / — | 0.4364 / 0.4350 / 0.4141 | 128 / 123 / 121 |
| LLM rerank, recency order, no purchase dates | — | 0.4698 | 84 |
| LLM rerank, shuffled order (seed 42), no purchase dates | — | 0.3652 | 80 |
| LLM rerank, 20 candidates | 0.4736 | — | — |

*Rows testing the main claim:* control 0.5017 vs reranker 0.4801 on the same 433 users and the same
50 candidates per user; paired change −0.022, 95% bootstrap CI over users [−0.032, −0.012]. As a check on
"strongest baseline", a simple repeat-aware rule on the same pool (most-bought first, recency tie-break)
scores below Latest buy on both sets. The submitted score is reproduced by the course evaluator
(`runs/official_latest50/evaluator_output.json`, predictions sha256 `63737ced…`).

**Statistical procedure.** For the main comparison we resample the 433 paired user-level
LLM-minus-control differences with replacement, using 10,000 bootstrap samples and NumPy
`default_rng(42)`. The 2.5th and 97.5th percentiles give a 95% interval of
[-0.0317, -0.0119] around the observed mean difference of -0.0216. The interval excludes zero:
the tested pipeline performs worse than Latest buy under this protocol. This interval measures
variation across users, not uncertainty across models, prompts or time periods. The exact
calculation is in `analysis/review_diagnostics.py`.

**Choice on development data.** Both LLM variants were below the control on the development set; we
submit the better one (50 candidates). Part of its advantage over the 20-candidate variant is mechanical:
with 50 candidates more prompts overflow (36 vs 4 of 200). Total fallbacks, including invalid
generations, are 58 vs 35; each falls back to Latest buy, the stronger ranking. Fewer fallbacks mean
more users actually reranked, and a lower mean.

### 4.2 What the model does when it reranks

On the 319 official users with a valid output the mean change against the control is −0.029: 94 users
improve, 132 get worse and 93 tie. The model rarely keeps the control's set of ten (13 of 319 users);
on average 8.1 of its 10 picks are assets the user has bought before, averaged over these 319 valid
outputs. It mostly reshuffles the user's own
history rather than bringing in new assets.

**Separate pipeline quality from valid-output ranking.** The primary score evaluates the
complete system, including fallback. The matched valid-output comparison below uses exactly the
same users for both methods; invalid responses are never silently excluded from the primary score.

| Matched cohort | Users | Latest buy | LLM pipeline | Mean difference |
|---|---:|---:|---:|---:|
| All official users (primary) | 433 | 0.5017 | 0.4801 | -0.0216 |
| Valid LLM outputs only (diagnostic) | 319 | 0.5202 | 0.4909 | -0.0293 |
| Fallback users only (diagnostic) | 114 | 0.4501 | 0.4501 | +0.0000 |

Fallback preserves the control result, so the overall change equals
(319/433) times the valid-output change. It masks part of the reranking loss; it does not explain
away that loss. The valid cohort is selected by successful generation and excludes long histories,
so its result must not be generalized to all users.

### 4.3 Candidate order versus dated history

The AI review of an earlier draft pointed out that a single shuffle cannot tell whether the model ignores
the dated history or merely prefers a good order. We therefore crossed candidate order with access to
purchase dates, and added two more permutations. All four cells use the same 433 users and the same
50 candidates per user; only presentation order and the dated part of the history change.

| Official, nDCG@10 (all 433 users) | Dates kept | Dates removed | Effect of removing dates |
|------------------|--------------|--------------|----------------------|
| Recency order | 0.4801 | 0.4698 | −0.010 [−0.024, +0.003] |
| Shuffled order (seed 42) | 0.4364 | 0.3652 | **−0.071 [−0.090, −0.053]** |
| Effect of shuffling | −0.044 [−0.058, −0.029] | −0.105 [−0.125, −0.084] | interaction −0.061 [−0.082, −0.039] |

Brackets are 95% paired bootstrap intervals over users. Removing dates shortens the prompt, so fewer users
overflow (52 instead of 79) and the cells do not fail on the same users. On the 202 users with a valid
output in all six official LLM runs the picture is the same: removing dates costs −0.012 [−0.030, +0.007]
under the recency order and −0.081 [−0.109, −0.054] under the shuffled order.

Three findings follow. **First, the model does use the dated history**, but only when the candidate order
does not already carry recency: with shuffled candidates, the dates recover a large part of the lost
quality. **Second, when the recency order is shown, the dates add nothing we can detect**: the model's
picks follow the order (69.7% from the first ten presented positions among the 319 valid original-order
outputs, against 18.2% among the 305 valid shuffled outputs, close to the 20% expected if picks were
spread evenly), and the history becomes redundant. **Third, the order
effect is robust but its size varies by permutation**: on the common cohort the three shuffles cost
−0.056, −0.055 and −0.102 against the recency order. Neither cue lets the model beat the control: even its
best cell (recency order, dates kept) stays 0.025 [0.011, 0.041] below Latest buy on the common cohort.

### 4.4 When does the reranker help or hurt?

We split the 319 valid official users by history length and by how good the control list already was.
Δ is the mean change in nDCG@10 against the control.

| Group (valid users) | n | Control nDCG@10 | Δ | Better / worse |
|---|---:|---:|---:|---:|
| ≤ 5 past bought assets | 53 | 0.457 | −0.064 | 3 / 19 |
| 6–10 past assets | 63 | 0.592 | −0.028 | 16 / 25 |
| 11–20 past assets | 147 | 0.525 | −0.010 | 55 / 60 |
| 21–26 past assets | 56 | 0.488 | −0.047 | 20 / 28 |
| Control nDCG@10 < 0.2 | 60 | 0.075 | **+0.025** | 17 / 8 |
| Control 0.2–0.5 | 81 | 0.347 | −0.023 | 27 / 39 |
| Control 0.5–0.8 | 113 | 0.653 | −0.047 | 38 / 54 |
| Control > 0.8 | 65 | 0.915 | −0.056 | 12 / 31 |

Three patterns stand out. **Short histories are where the model hurts most** (≤5 assets: 3 better,
19 worse). Their pools are mostly popularity fill, and the model moves popular assets the user never
bought above the few they did. **Mid-length histories are closest to neutral** (11–20 assets: −0.010,
55 vs 60). Here the pool is mostly the user's own history, and reshuffling it costs little.
**The model helps only where the recency list was poor** (control < 0.2: +0.025, 17 vs 8) and hurts
more the better that list was. This split uses the users' outcomes, so it is descriptive, not a rule we
could apply in advance, we give no per-group intervals, and part of it is mechanical: a near-perfect list can only get worse and a
near-zero list can only get better. Still, it shows that the reranker's changes are close to undirected:
it does not preferentially improve the lists that need it. Users with more than 26 past assets never
reached the model at all: every one of them exceeded the context budget.

**Examples (official set, IDs truncated).** For user `204876…` (3 past assets, control 0.531) the model
kept the most recent purchase first but replaced the other two history assets with popularity-fill
candidates, eight of them from positions 35–49 at the end of the list, dropping to 0.000. For user `35352C…` (14 past assets, control 0.796 → 0.261) all ten picks were still past
assets, but the model moved three bank stocks from positions 8–10 to the top. For user `4879C2…`
(20 past assets, control 0.188 → 0.465) it did much the same, raising bank stocks from positions 9, 10 and
13 to the top, and this time it paid off. The model seems to group assets by sector, which is sometimes
what the user does next and sometimes not; two examples are illustrations, not evidence.

## 5 Failure Analysis

114 of 433 official outputs were unusable and fell back to the original order:

- **Context overflow (79 users).** The prompt lists every past bought asset with metadata plus
  50 candidates; for users with more than about 26 past assets it exceeds 8,192 tokens and the model is
  never called. These users are served by Latest buy, which raises the reranker's mean.
- **Duplicate ISINs (28).** The model repeated an asset instead of returning ten distinct IDs.
- **Out-of-pool ISIN (7).** The model produced an ID not in the candidate list; in HW3 such errors were
  near-miss codes one or two characters away from a real candidate.

No parse repairs were needed for valid outputs. Two prompts per official run were identical to an earlier
one and were served from the generation cache.

## 6 Limitations

One model of 1.7B parameters, one prompt, greedy decoding. The order ablation uses three permutations and
one history ablation; other ways of hiding time (e.g. shuffling event order) were not tried, and the
ablation cells were run on the official users after the method had been chosen, as analysis rather than
selection. 79 users (18%) never reached the model and 35 more returned invalid output, so the overall
score mixes 319 reranked users with Latest buy for the rest, and users with more than 26 past assets are
not studied at all. A compact prompt that keeps the same 50 candidates (e.g. short candidate IDs, less
metadata) would separate context and formatting failures from ranking quality; we did not try it within
the deadline. Intervals are bootstrap over users for the main and ablation differences only; subgroup
results are descriptive. The development set comes from an earlier period than the official window.
nDCG@10 measures purchase prediction, not suitability or returns; nothing here is investment advice. All
results are for this protocol: they show that *this* reranker did not improve on Latest buy here, not
that LLMs cannot help financial recommendation.

**Data.** FAR-Trans is a public research dataset with pseudonymous customer IDs. Prompts contain only
dataset fields (as-of profile category values, past asset IDs, names and dates), and the repository
contains no data beyond what the dataset already publishes.

## 7 Conclusion

Given a candidate pool already ordered by the strongest non-LLM rule, zero-shot reranking with
Qwen3-1.7B lowered nDCG@10 from 0.5017 to 0.4801 on the official benchmark, even though a perfect
reordering of the same pool would reach 0.891. The model mostly reshuffles the user's own history and
hurts most where the recency list is already good or the history is short. It can read recency from
dated events, but leans on the candidate order whenever that order carries recency, and neither source
lets it improve on the plain recency rule. Thus the answer to our research question is negative
for this model and protocol: a strong initial ranking is not improved by zero-shot reranking,
and the observed ordering sensitivity makes an uncontrolled reranking gain difficult to interpret.
Natural next steps are a compact prompt that fits every user
into the context and order-robust prompting that aggregates several permutations (Tang et al., 2024).

## Reproducibility

Code, the development user list, all run outputs (predictions, per-user scores, manifests, every prompt
and raw response) and the exact generation commands are in the repository README. Experiment commit `6acea22`.
For independent verification without inference, run `python analysis/reproduce.py --data-dir DATA`
and then `python analysis/review_diagnostics.py --data-dir DATA` from the archive root, where
`DATA` is the directory containing the original CSV files. The latter reproduces the main
bootstrap interval and the valid-output diagnostics from saved per-user outcomes.

## References

- Anderson, A., Kumar, R., Tomkins, A., Vassilvitskii, S. The Dynamics of Repeat Consumption. WWW 2014.
- Hou, Y. et al. Large Language Models are Zero-Shot Rankers for Recommender Systems. ECIR 2024. arXiv:2305.08845.
- Liu, N. F. et al. Lost in the Middle: How Language Models Use Long Contexts. TACL 12, 2024.
- Lyu, H. et al. LLM-Rec: Personalized Recommendation via Prompting Large Language Models. arXiv:2307.15780.
- Sanz-Cruzado, J. et al. FAR-Trans: An Investment Dataset for Financial Asset Recommendation. 2024.
- Sun, W. et al. Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents. EMNLP 2023.
- Tang, R. et al. Found in the Middle: Permutation Self-Consistency Improves Listwise Ranking in Large Language Models. NAACL 2024.
- Qwen Team. Qwen3 Technical Report. 2025. Model: https://huggingface.co/Qwen/Qwen3-1.7B
