# Controlled experiment analysis

## Design

The independent variable was the maximum number of previous tokens used to score the next token. Model A (Unigram) used zero, Model B (Bigram) used one, and Model C (Trigram) used two. The primary dependent variable was perplexity, the exponential of mean negative log-likelihood (NLL). Mean NLL and top-1 and top-5 accuracy describe the probability and rank assigned to reference tokens. Unseen context and n-gram rates describe training coverage of evaluation events. The observed count-table size and serialized file size describe model storage.

All three models used UD English EWT v2.15, the same deduplicated 11,712 training sentences and 210,868 target events, one train-only vocabulary built at `min_freq = 2`, and one shared add-alpha coefficient of `0.01`. The vocabulary contains 9,642 saved entries and 9,641 legal prediction targets. CoNLL-U integer-ID `FORM` tokens were scored with teacher forcing, one EOS target per sentence, and BOS used only to pad contexts. All orders shared 26,677 ordered primary validation targets and 26,450 ordered primary test targets within their respective splits. The duplicate policy, token IDs, and ascending-ID tie rule were fixed. Alpha was selected from the validation sweep before final test scoring. [Frozen configuration](../results/final_test_config.json) · [Artifact fingerprints](../results/final_test_fingerprints.json)

## Final comparison

| Model | Context length | Training targets | Observed n-grams | Shared alpha | Validation PPL | Primary test PPL | Test mean NLL | Test top-1 | Test top-5 | Test unseen context | Test unseen n-gram | Model bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Unigram | 0 | 210,868 | 9,641 | 0.01 | 422.45 | 401.47 | 5.995138 | 7.18% | 28.57% | 0.00% | 0.00% | 209,657 |
| B · Bigram | 1 | 210,868 | 90,398 | 0.01 | **321.65** | **303.47** | **5.715268** | **19.42%** | **40.04%** | 0.00% | 26.95% | 1,301,574 |
| C · Trigram | 2 | 210,868 | 159,816 | 0.01 | 1,565.96 | 1,483.65 | 7.302263 | 17.53% | 32.53% | 26.50% | 62.59% | 2,923,475 |

The consolidated CSV preserves the stored precision and expresses rates as fractions. The figures and tables in the reports round only for presentation. The secondary official-test sensitivity results are stored separately and describe a different target set scored by the same models. [Final comparison CSV](../results/final_model_comparison.csv) · [Validation versus test figure](../results/figures/07_validation_vs_test_perplexity.png) · [Official test CSV](../results/test_official.csv)

### Changes with context length

Perplexity changes below are the compared model minus the reference model, with relative change divided by the reference perplexity. Accuracy differences are signed percentage points derived from the stored hit counts and the common target count for each split.

| Split | Compared model versus reference | PPL difference | Relative PPL change | Top-1 change (pp) | Top-5 change (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation | Bigram vs Unigram | −100.79 | −23.86% | +11.96 | +11.70 |
| Validation | Trigram vs Bigram | +1,244.31 | +386.85% | −1.77 | −7.44 |
| Validation | Trigram vs Unigram | +1,143.51 | +270.69% | +10.19 | +4.26 |
| Primary test | Bigram vs Unigram | −98.01 | −24.41% | +12.25 | +11.47 |
| Primary test | Trigram vs Bigram | +1,180.19 | +388.90% | −1.89 | −7.52 |
| Primary test | Trigram vs Unigram | +1,082.18 | +269.55% | +10.36 | +3.96 |

Both splits ranked Bigram first, Unigram second, and Trigram third by perplexity. Both accuracy measures ranked Bigram first, Trigram second, and Unigram third. Trigram moved more correct tokens into its top ranks than Unigram while assigning lower probability to the reference tokens on average in log space. Perplexity reflects probabilities across all targets, including misses.

Bigram's file is 1,091,917 bytes larger than Unigram's (6.21× the size). Trigram adds 1,621,901 bytes over Bigram (2.25×), and adds 2,713,818 bytes over Unigram (13.94×). These are sizes of the saved JSON artifacts, including vocabulary and format overhead. Unigram stores an indexed count vector, while Bigram and Trigram store observed count rows and their context IDs. The measured byte ratios apply to this serialization. [Primary test metrics](../results/test_primary.csv) · [Validation sweep](../results/validation_sweep.csv)

## Training and evaluation sparsity

Counting positive stored counts gives 9,641 distinct unigrams, 90,398 bigrams, and 159,816 trigrams. All are drawn from the same 210,868 training target events. The wider history spreads these events across many more contexts. Unigram has one global context of frequency 210,868. Bigram has 9,641 observed contexts with mean frequency 21.8720 and median 4. Trigram has 89,746 observed contexts with mean 2.3496 and median 1. Exactly 66,169 Trigram contexts (73.73%) occur once. Bigram has zero singleton contexts under the frozen training vocabulary and boundary scheme.

| Training frequency | Bigram observed contexts | Trigram observed contexts |
| --- | ---: | ---: |
| 1 | 0 | 66,169 |
| 2 | 3,083 | 12,063 |
| 3–5 | 3,148 | 7,453 |
| 6–10 | 1,492 | 2,273 |
| 11–20 | 947 | 1,034 |
| 21–50 | 587 | 500 |
| 51–100 | 178 | 156 |
| 101+ | 206 | 98 |

| Model | Validation unseen context | Test unseen context | Validation unseen n-gram | Test unseen n-gram |
| --- | ---: | ---: | ---: | ---: |
| Unigram | 0.00% | 0.00% | 0.00% | 0.00% |
| Bigram | 0.00% | 0.00% | 27.90% | 26.95% |
| Trigram | 27.53% | 26.50% | 63.76% | 62.59% |

Unseen rates above are measured against evaluation events. The unseen n-gram rate includes events with unseen contexts and events whose context was seen but whose reference successor was unseen. [Trigram training distribution](../results/figures/04_trigram_training_context_frequency.png) · [Validation unseen rates](../results/figures/03_validation_unseen_rates.png) · [Test unseen rates](../results/figures/09_test_unseen_rates.png)

### Context frequency, perplexity, and loss share

For each model and split, target share is group targets divided by all targets. Loss share is group total NLL divided by the model's stored total NLL. Validation provides stored subgroup NLL totals directly. The test-group CSV stores full-precision subgroup means and counts, so test subtotals are reconstructed as stored mean multiplied by the exact count. Subtotals were checked against each exact stored model total. The largest reconciliation residual across the four model/split combinations was `1.9e-11` NLL units. Dashes mark empty groups. [Validation subgroup data](../results/validation_context_groups.csv) · [Test subgroup data](../results/test_context_groups.csv)

| Model | Context count | Validation targets (share) | Validation NLL (share) | Validation PPL | Test targets (share) | Test NLL (share) | Test PPL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bigram | 0 | 0 (0.00%) | 0 (0.00%) | — | 0 (0.00%) | 0 (0.00%) | — |
| Bigram | 1 | 0 (0.00%) | 0 (0.00%) | — | 0 (0.00%) | 0 (0.00%) | — |
| Bigram | 2–5 | 1,581 (5.93%) | 12,715.45 (8.26%) | 3,110.88 | 1,528 (5.78%) | 12,428.32 (8.22%) | 3,407.44 |
| Bigram | 6–20 | 2,732 (10.24%) | 19,849.25 (12.89%) | 1,430.05 | 2,668 (10.09%) | 19,024.38 (12.58%) | 1,249.60 |
| Bigram | 21+ | 22,364 (83.83%) | 121,454.14 (78.86%) | 228.33 | 22,254 (84.14%) | 119,716.14 (79.19%) | 216.92 |
| Trigram | 0 | 7,345 (27.53%) | 67,381.41 (34.34%) | 9,641.00 | 7,008 (26.50%) | 64,289.85 (33.29%) | 9,641.00 |
| Trigram | 1 | 2,454 (9.20%) | 20,447.13 (10.42%) | 4,155.40 | 2,489 (9.41%) | 20,740.88 (10.74%) | 4,158.95 |
| Trigram | 2–5 | 3,850 (14.43%) | 29,755.32 (15.16%) | 2,272.54 | 3,714 (14.04%) | 28,576.61 (14.80%) | 2,195.78 |
| Trigram | 6–20 | 3,379 (12.67%) | 23,702.94 (12.08%) | 1,112.96 | 3,439 (13.00%) | 23,847.64 (12.35%) | 1,027.07 |
| Trigram | 21+ | 9,649 (36.17%) | 54,955.99 (28.00%) | 297.53 | 9,800 (37.05%) | 55,689.86 (28.83%) | 293.72 |

Contexts occurring at most five times provide 5.93% of Bigram validation targets and 8.26% of the loss. On test they provide 5.78% of targets and 8.22% of loss. For Trigram, the shares are 51.16% of validation targets and 59.92% of loss, and 49.95% of test targets and 58.82% of loss. Perplexity decreases across nonempty bins as context frequency rises on both splits. Group perplexities are exponentials of group mean NLL, so the overall perplexity is obtained from a target-weighted mean NLL. The groups contain different mixes of reference targets, so the association is descriptive. [Validation context perplexity](../results/figures/05_perplexity_by_context_frequency.png) · [Test context perplexity](../results/figures/10_test_perplexity_by_context_frequency.png)

For an unseen context, both the context count and every successor count are zero. Add-alpha with positive alpha therefore gives `alpha / (alpha × V) = 1 / V` to each eligible token. With `V = 9,641`, every such Trigram event contributes `ln(9,641)` NLL, and the group's perplexity equals 9,641. Deterministic top-k on that group is an ID-based tie, so a top-k hit there reflects the reference ID's position in the tie.

Specific histories can be useful. For example, the training-count predictions after `in the` and `of the` differed for Trigram, while Bigram used the same history `the`. That qualitative example demonstrates what the extra position can express. The observed coverage and loss tables are consistent with sparsity contributing to the held-out result. More specific histories can supply relevant evidence when repeated, while many rare or unseen histories leave little evidence for choosing a successor. Their frequency was measured descriptively under the shared corpus and smoothing rule.

## Smoothing sensitivity

| Alpha | Unigram validation PPL | Bigram validation PPL | Trigram validation PPL | Mean validation NLL across orders |
| ---: | ---: | ---: | ---: | ---: |
| 0.0001 | 422.40 | 608.54 | 2,256.91 | 6.726258 |
| 0.001 | 422.40 | 375.19 | 1,501.98 | 6.429313 |
| **0.01** | **422.45** | **321.65** | **1,565.96** | **6.391928** |
| 0.1 | 422.87 | 440.07 | 2,344.64 | 6.631293 |
| 1.0 | 428.12 | 986.77 | 4,120.51 | 7.092525 |

Unigram's one global count is 210,868, and all eligible targets were observed. The uniform component of add-alpha has weight `alpha × V / (context count + alpha × V)`, which is about 0.046% for Unigram at `0.01` and 4.37% even at `1.0`. Bigram and Trigram have many smaller context counts, so the same added mass has more influence. For observed contexts, a very small alpha puts little probability on unseen successors, while a large alpha spreads more mass across the vocabulary. For an unseen context all five positive alpha values yield the same uniform row. Top-k rankings stay fixed across positive alphas because every target receives the same count offset within its row.

The pre-test rule minimized the equally weighted mean validation NLL across the three orders, with smaller alpha breaking ties. The selected shared value was `0.01`. Individual grid minima were Unigram `0.0001` (422.4001), Bigram `0.01` (321.6517), and Trigram `0.001` (1,501.9763). These supplementary minima describe sensitivity. The controlled context-length comparison holds alpha at the same selected value for all orders. At the initial `0.1`, even Bigram validation perplexity was slightly higher than Unigram's. Together the results show that a longer history's value depends on available counts and the probability estimator. [Validation sweep](../results/validation_sweep.csv) · [Smoothing sensitivity figure](../results/figures/02_smoothing_sensitivity.png)

## Provenance and integrity

The consolidation joins the `0.01` validation sweep rows with `test_primary.csv` by model and reads the saved count arrays and artifact lengths. Derived metrics use the full stored decimal values, or exact stored rank hits and target counts. The three model files, canonical vocabulary, and final test configuration were checked against the Stage 7 SHA-256 manifest. This analysis uses archived measurements and does not rescore the test corpus. [Fingerprint manifest](../results/final_test_fingerprints.json)
