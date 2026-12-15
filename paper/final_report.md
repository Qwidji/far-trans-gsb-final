# Does a Zero-Shot LLM Reranker Improve a Strong Recency Ranking? Evidence from FAR-Trans

Bui Duc Trung and Aleksandr Ivanov

LLM4Rec GSB Final Project, December 2026

Repository: https://github.com/Qwidji/far-trans-gsb-final

Experiment snapshot: 8b6b1b7f112b30113a178bc18e66b6a51993cd0c


AI review: https://paperreview.ai/review

Review token: Fv6S2Oiqninskrgc_2flmlcFE81yxKBT65gsBLWJLwY

## Abstract

We evaluate a zero-shot Qwen3-1.7B reranker against the original order of the same 50-asset candidate pool. On the official course FAR-Trans benchmark of 433 investors, Latest buy obtains nDCG@10 of 0.501732, while the LLM obtains 0.480132, an absolute decrease of 0.021601 (4.31%). Shuffling candidate presentation lowers the system score further to 0.436447. Among 280 users with valid outputs in both runs, the corresponding decrease is 0.066666. The submitted method uses fallback for 114 users, including 79 whose prompts exceed the fixed context limit. The primary estimand is implemented-system performance on this fixed cohort. The result supports a narrow conclusion: this model and prompt do not improve on the matched recency control under this protocol. It does not show that LLMs are generally ineffective for recommendation.

## 1 Introduction and research question

Financial asset recommendation can predict what an investor will buy, using past transactions and available asset information. Such predictions do not establish investment suitability or returns. FAR-Trans supplies the transaction and metadata records for an offline evaluation (Sanz-Cruzado et al., 2024).

Repeat purchases are permitted in the course benchmark. This makes recency a plausible and empirically strong signal: Latest buy scores 0.501732, compared with 0.216381 for Popularity and 0.191892 for content-based filtering. Replacing a weak retrieval pool can raise a pipeline's score without demonstrating that the language model contributes useful ranking information. A matched control is therefore essential.

Our question is: when a zero-shot LLM receives candidates already ordered by the strongest bundled non-LLM method, does it improve nDCG@10, and how sensitive is its result to candidate presentation order? The LLM is the object of study and a design constraint. It cannot introduce new assets, change the cohort or access future transactions. We submit the LLM-based variant selected on development data even though it underperforms the non-LLM control.

The contributions are a recency candidate pool with an asserted matched control, a candidate-order ablation, and an analysis of valid outputs and fallback failures. All reported scores and diagnostic tables can be recomputed from the released predictions and local FAR-Trans data without repeating model inference.

<!-- PAGEBREAK -->

## 2 Related work

Hou et al. (2024) investigate LLMs as zero-shot sequential recommendation rankers and identify candidate-order sensitivity. Their work motivates the course ranker and our emphasis on recency and presentation order. Our experiment concerns financial assets and compares reranking directly with the original order of an identical pool.

Qin et al. (2024) study pairwise prompting for text ranking. Their results show that the ranking formulation itself matters; they do not imply that a small listwise financial reranker should outperform a strong transaction baseline. We retain the course listwise formulation rather than importing a different comparison algorithm.

Tang et al. (2024) address order dependence by aggregating rankings from multiple permutations. Bito, Ren and He (2025) examine position bias specifically in LLM recommendations and propose iterative selection. These studies motivate order-robust follow-ups, but our single-shuffle ablation tests sensitivity rather than implementing their remedies. None of these external findings establishes performance on this benchmark.

## 3 Protocol and data availability

We retain the official course FAR_Trans_GSB_Final_433_v2 evaluation setting: cutoff 1 September 2021, a 60-day label window [2021-09-01, 2021-10-31), 433 fixed users and ten distinct eligible recommendations per user. Repeat purchases are allowed. The relevant set contains distinct eligible assets genuinely bought in the label window, including previously purchased assets. The fixed official course cohort has at least three relevant assets per user. Results are conditional on this active cohort and should not be generalized to all investors.

The universe contains 785 assets with metadata timestamp strictly before cutoff and at least one positive price observation strictly before cutoff. Latest pre-cutoff metadata and investor profile records are used. Full-period profitability and future price availability are not ranking inputs. An eligible asset is an offline data-availability definition, not a regulatory suitability or current tradability guarantee.

Negative transaction IDs identify 38,019 reconstructed initial-position rows, which are excluded from genuine purchase history and labels. Exact duplicate transaction rows are removed by the starter; the local file contains no exact duplicates. Sales are not negative preference labels. Four source CSV hashes match the recorded manifests. Source preprocessing can include adjusted dates, so this remains a retrospective benchmark rather than a live point-in-time market simulation.

Development uses the same selection rule at an earlier cutoff: 1 June 2021, at least one eligible Buy since 1 March, an available historical profile and at least three distinct eligible purchases in the next 60 days. Of 458 qualifying users, the first 200 under sha256("42:" + user ID) are retained. Their label window ends before September. This label-conditioned development cohort is intentional, follows the stated benchmark rule, and is not a history-only random sample. Development outcomes select the submitted variant; official course outcomes are used only for final evaluation and its declared order ablation.

<!-- PAGEBREAK -->

## 4 Method and controlled comparisons

For each user, collect eligible assets bought before cutoff and order them by their latest genuine Buy date, descending, with ascending ISIN ties. Fill any remaining positions by Popularity, measured as the number of distinct historical buying users per asset. The candidate count is 50. The pool's first ten items must equal the bundled Latest buy baseline for every user; the code asserts this invariant. The official course median history contains 15 distinct purchased assets, with a maximum of 113.

The only method change is this candidate pool. The course ranker retains its prompt, parser, eligibility validation, fallback and logging. Its zero-shot prompt includes as-of profile information, purchase counts and metadata for past assets, 15 dated recent Buy events, and candidate metadata. Missing and estimated profile values remain labelled. The model is instructed to use supplied past facts, allow repeat purchases, avoid inferred returns or suitability, and return exactly ten unique original candidate ISINs in a JSON array. No training, fine-tuning, external retrieval or few-shot demonstrations are used.

The model is Qwen/Qwen3-1.7B, with approximately 1.7 billion parameters, below the course's 8B limit (Qwen Team, 2025). Recorded execution uses an RTX 3080 Ti 12 GB, bfloat16, PyTorch 2.8.0+cu128 and Transformers 4.57.6. Decoding is greedy with thinking disabled, at most 512 new tokens and a fixed 8,192-token context budget. The manifests identify a local checkpoint path but do not resolve a checkpoint revision; the model revision stated in the original README is declared provenance rather than a verified checkpoint digest. Exact score reproduction from archived outputs is therefore distinct from fresh inference reproducibility; the latter remains limited by the unresolved checkpoint identity.

Invalid responses include wrong length, duplicate IDs, IDs outside the pool and prompts exceeding the context budget. The course implementation falls back to the unshuffled pool's original first ten. No user is dropped. The shuffle changes only candidate presentation, retaining candidate membership, historical information, model settings and the same Latest buy fallback. We independently checked the canonicalized logged contexts and candidate sets across both official course runs.

The main comparison is the submitted LLM against candidate_order_first10 on identical candidates. The order ablation uses seed 42. The development-only pool-size comparison uses 20 versus 50 candidates; this changes both retrieval coverage and the chance of context overflow, so it is a pipeline comparison, not a pure context-length experiment.

## 5 Evaluation

Binary DCG@10 sums 1/log2(r+1) for each relevant recommendation at rank r. nDCG divides by the ideal DCG for all eligible relevant assets, up to ten. The primary score is the equally weighted mean across all fixed users. The scorer retains empty-truth users with zero; this cohort contains none. Per-user differences and valid-output subsets are descriptive diagnostics. A valid-only subset is selected by model behavior and does not replace the all-user result. No statistical significance claim is made.

<!-- PAGEBREAK -->

## 6 Results

| Method | Development, 200 | Official course, 433 |
|---|---:|---:|
| Popularity | 0.269421 | 0.216381 |
| CBF | 0.189404 | 0.191892 |
| Latest buy / matched control | 0.505273 | 0.501732 |
| Latest buy or sell | 0.479495 | 0.487530 |
| LLM, 50, recency order | 0.485186 | 0.480132 |
| LLM, 50, shuffled | 0.421119 | 0.436447 |
| LLM, 20 | 0.473552 | Not run |

Table 1. Mean nDCG@10. The two key official course rows are Latest buy / matched control and LLM with 50 candidates in recency order. All users and labels are identical within each split.

The matched control scores 0.501732 and the submitted LLM scores 0.480132: absolute change -0.021601 and relative change -4.31%. Both development pool-size variants underperform the control. The 50-candidate variant is selected because it is the stronger LLM system on development data; the official course non-LLM method is retained as the control, not substituted as the final output.

The 50-candidate development run has 58 total fallbacks, of which 36 are context overflows. The 20-candidate run has 35 total fallbacks, of which 4 are overflows. The higher score of the former cannot be attributed solely to better LLM decisions: it combines broader retrieval coverage with more fallback to a stronger control. Development candidate recall rises from 0.672881 to 0.839367 when the pool grows from 20 to 50. Official candidate recall at 50 is 0.837933.

![Official ranking comparison](figures/official_comparison.png)

Figure 1. Official course system scores. The shuffle retains the same candidates and matched fallback.

### 6.1 Candidate order

Shuffling decreases the all-user LLM system score by 0.043685, from 0.480132 to 0.436447. Fallback changes from 114 to 128 users, so these means mix generation behavior and validation failures. On the identical 280 users with valid outputs in both runs, nDCG falls from 0.497624 to 0.430959, a paired decrease of 0.066666. This diagnostic confirms order sensitivity within a common valid subset, without claiming a population causal effect.

Among valid responses in each run, 69.7% of selected ISINs occur in the first ten presented positions for recency order, versus 18.2% after shuffle; median positions are 7 and 24. Because recency and input position coincide in the original condition, this contrast alone does not prove that the model follows position instead of history. The performance loss under shuffle shows sensitivity to presentation, while one permutation cannot identify its full mechanism.

<!-- PAGEBREAK -->

## 7 When reranking helps and hurts

Of 433 official course users, 319 receive a valid model output. Within this subset, 94 improve, 132 worsen and 93 tie the control. Mean delta is -0.029320. Only 13 retain exactly the control's set of ten; on average, 8.1 selected assets were previously bought. These are valid-output diagnostics and exclude 114 fallback users, whose recommendation lists equal the control.

| Subgroup of valid users | n | Mean delta | Better | Worse | Tie |
|---|---:|---:|---:|---:|---:|
| History 1-5 | 53 | -0.0644 | 3 | 19 | 31 |
| History 6-20 | 210 | -0.0156 | 71 | 85 | 54 |
| History 21+ | 56 | -0.0474 | 20 | 28 | 8 |
| Relevant 3 | 128 | -0.0375 | 28 | 47 | 53 |
| Relevant 4-5 | 126 | -0.0267 | 40 | 53 | 33 |
| Relevant 6+ | 65 | -0.0183 | 26 | 32 | 7 |

Table 2. LLM minus Latest buy nDCG@10, conditional on a valid output. History denotes distinct genuine historical assets; Relevant denotes distinct evaluation positives. Row groups partition the same 319 users in two different ways.

All three history bands have a negative mean change. Users with 1-5 historical assets have the largest decrease (-0.0644), with only 3 improvements against 19 deteriorations. The 6-20 group accounts for most users and has a smaller mean decrease (-0.0156). All relevance-count groups also have negative means. These descriptive groups do not establish that history size causes the ranking change, particularly because context overflow removes many long-history users from this table.

### 7.1 Examples selected by observed score difference

The largest loss among valid users is investor 35352C1E3739FEEB3B92: nDCG decreases from 0.7958 to 0.2611 (-0.5347). Relevant GRS359353000 moves from rank 1 to 7 and GRS015003007 from 2 to 9. GRS191213008 and GRS419003009 disappear from the top ten. This illustrates how displacing correctly ordered recent purchases can damage a strong starting list.

The largest gain is investor 4879C28C9CB2D498ED97: 0.1883 to 0.4646 (+0.2762). Relevant GRS014003032 moves from 10 to 3 and GRS260333000 from 7 to 4. Relevant GRS426003000 and GRS495003006 enter at ranks 8 and 10. The model can therefore recover relevant candidates that the control places below the output cutoff.

A second gain, investor C03B55092E37B477CFD0, increases from 0.4367 to 0.7039 (+0.2672): relevant GRS014003032 moves from 3 to 1 and GRS015003007 from 4 to 3. These examples are selected after evaluation to explain outcomes; they are not a representative sample or evidence about expected returns. Exact lists and selection rules are saved in analysis/results/examples.json.

<!-- PAGEBREAK -->

## 8 Failure analysis and runtime

The submitted run uses fallback for 114 of 433 users (26.33%): 79 context overflows, 28 duplicate-ID outputs and 7 out-of-pool outputs. Thus 354 users reach a generation result, while 319 users (73.67% of the cohort, 90.11% of users with generation results) have usable output. Two generated contexts are served from cache. These denominators separate inability to fit a prompt from invalid generation. No user is silently removed from scoring.

Overflow is a real limitation of the tested prompt. Full per-asset purchase history and metadata, combined with 50 candidates, exceed 8,192 tokens for 79 users. Since fallback is the stronger Latest buy control, failures partially mask the ranking degradation on users actually reranked. This should not be interpreted as evidence that longer prompts improve the language model.

The official course shuffle has the same 79 overflows but 26 duplicate and 23 out-of-pool outputs, yielding 128 fallbacks. The result therefore evaluates the full system, including its parser and fallback policy. Invalid cases should not be repaired selectively after inspecting ground truth.

Logged non-cache generation time averages 1.984 seconds in the submitted run, totaling 698.2 seconds across 352 new calls. This excludes model loading, preprocessing, overflow checks and other wall-clock overhead. It is recorded generation latency, not a benchmark of total system runtime. No paid model API is used; electricity and GPU rental cost were not measured.

## 9 Limitations and next controlled experiment

This is one 1.7B model, one course prompt and one shuffle seed. Greedy decoding and saved outputs support replay, but numerically different hardware or model files may alter fresh generation. The local checkpoint revision is not resolved in the runtime manifest. The external official course package is required for original inference and evaluation commands, although all reported scores can also be independently recomputed from saved predictions.

The benchmark deliberately selects future-active users and allows repeat consumption. Its high recency scores are not comparable with discovery-only experiments that exclude previously bought assets. Development and official course periods may differ, and conditioning subgroup analysis on valid output excludes many difficult long-context users. A post-review paired bootstrap is reported in Section 9.1; no temporal robustness or general superiority claim is made. Purchase prediction does not measure suitability, risk-adjusted returns or investor welfare.

The next controlled experiment should vary only presentation order across a prespecified set of permutation seeds, holding the model, candidate membership, context content, users, labels, decoding and original fallback fixed. The hypothesis is that permutation-to-permutation nDCG variation is material relative to the main -0.021601 effect. Report paired all-user changes, variance and validation failures, plus a shared-valid diagnostic. Fix the number of seeds on development data before running the official course list. Prompt compression is a separate follow-up because it changes information content as well as overflow frequency.

<!-- PAGEBREAK -->

### 9.1 Additional diagnostics following external review

The primary estimand is the paired change in mean nDCG of the implemented LLM-plus-fallback system on the fixed course cohort. A fallback user contributes exactly zero to the LLM-minus-control difference. Consequently, (319/433) times the valid-output mean change of -0.029320 equals the all-user change of -0.021601. Failures attenuate the observed degradation; they do not directly produce that negative difference.

An oracle orders all retrieved positives before nonpositives, using the same ideal-DCG denominator as the scorer. Its mean nDCG@10 is 0.890990. Latest buy is 0.389258 below this ceiling and the LLM is 0.410859 below it. There is substantial attainable ranking headroom despite high candidate recall; this negative result is not explained by retrieval alone. The oracle uses labels only as an evaluation diagnostic, never for recommendations.

| Status, original / shuffle | n | Mean shuffle delta | Weighted contribution |
|---|---:|---:|---:|
| Valid / valid | 280 | -0.066666 | -0.043109 |
| Valid / fallback | 39 | +0.055576 | +0.005006 |
| Fallback / valid | 25 | -0.096665 | -0.005581 |
| Fallback / fallback | 89 | +0.000000 | +0.000000 |

Table 3. Shuffle minus original LLM score. Weighted contribution is n/433 times the group mean; contributions sum to -0.043685. The common-valid group drives the loss, while the two changing-status groups largely offset each other.

Mean top-ten overlap, defined as intersection size divided by ten, is 0.7471 over all users and 0.6882 over the 280 common-valid users. Mean agreement on the relative order of all unordered pairs of shared items is 0.7878 and 0.7292, respectively. Omitted items are excluded from this order statistic rather than assigned a fabricated rank; lists sharing fewer than two items would be omitted from its average. The 89 double-fallback users have identical lists and inflate system-level agreement. These measures describe one permutation, not stability across seeds.

Using the same total-relevance ideal denominator for both components, Latest buy nDCG is 0.494264 from repeat-purchase hits plus 0.007469 from new-asset hits; the LLM gives 0.474729 plus 0.005403. Most degradation comes from repeats, although both components decline. A paired user bootstrap (10,000 resamples, seed 42) gives a 95% percentile interval [-0.031731, -0.011935] for the primary change. This post-review descriptive interval concerns cohort composition, not new periods, permutations or all investors.

Public artifacts contain stable pseudonymous investor IDs, detailed histories and profile fields from the CC BY 4.0 source release. The source's anonymization and license do not establish that distinctive histories cannot be linked. No formal re-identification assessment is claimed. Further releases should minimize profile fields and map example IDs where possible, while preserving a controlled mapping for score audits. No additional raw profiles are released by these diagnostics.

<!-- PAGEBREAK -->

## 10 Conclusion

The submitted zero-shot Qwen3-1.7B reranker does not improve the matched Latest buy control: nDCG@10 falls from 0.501732 to 0.480132. The same pool presented in a shuffled order scores 0.436447. A common-valid-user comparison also declines, supporting sensitivity to presentation order. The results do not justify a general claim that LLMs cannot help recommendation.

The contribution is a controlled diagnosis of a specific ranker: a strong recency order is difficult to improve, valid outputs often displace relevant assets, and a substantial share of users fall back because of context or output constraints. Reliable follow-ups should examine order robustness and context handling independently rather than hiding failures or replacing the submitted LLM with the stronger non-LLM baseline.

## 11 Reproducibility and submission

The repository contains method code, development identities, raw prompts and generations, final parsing records, per-user metrics, five complete prediction runs and the LLM-only submission. analysis/reproduce.py verifies source hashes, recomputes every published nDCG score from transactions, reconstructs candidate pools, checks fallback and raw outputs, and regenerates the subgroup and example records. It requires no GPU or model download. Exact execution and original GPU generation commands are documented in README.md.

The final submitted predictions contain 4,330 rows: ten unique eligible ISINs for each of 433 official course users, under method llmrank. The archived official course evaluator result and the independent recomputation both give 0.48013159388944915. The comparison control uses identical candidates and labels. No inference is rerun or method selected using official course results during preparation of this report.

## References

[1] Sanz-Cruzado, Javier, Nikolaos Droukas, and Richard McCreadie. 2024. FAR-Trans: An Investment Dataset for Financial Asset Recommendation. IJCAI Workshop on Recommender Systems in Finance. https://arxiv.org/abs/2407.08692. Data: https://doi.org/10.5525/gla.researchdata.1658.

[2] Hou, Yupeng, et al. 2024. Large Language Models are Zero-Shot Rankers for Recommender Systems. ECIR. https://arxiv.org/abs/2305.08845.

[3] Qin, Zhen, et al. 2024. Large Language Models are Effective Text Rankers with Pairwise Ranking Prompting. Findings of NAACL. https://aclanthology.org/2024.findings-naacl.97/.

[4] Tang, Raphael, Crystina Zhang, Xueguang Ma, Jimmy Lin, and Ferhan Ture. 2024. Found in the Middle: Permutation Self-Consistency Improves Listwise Ranking in Large Language Models. NAACL, 2327-2340. https://aclanthology.org/2024.naacl-long.129/.

[5] Bito, Ethan, Yongli Ren, and Estrid He. 2025. Evaluating Position Bias in Large Language Model Recommendations. https://arxiv.org/abs/2508.02020.

[6] Qwen Team. 2025. Qwen3 model documentation and Qwen3-1.7B model card. https://huggingface.co/Qwen/Qwen3-1.7B.
