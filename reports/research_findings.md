# Research findings and presentation notes

## Original question and hypothesis record

The Stage 1 project brief sets the objective “Investigate the effect of context length on statistical language model performance.” It names n-gram order as the independent variable and perplexity as the main evaluation metric. The operational question is how zero, one, and two preceding tokens affect next-token perplexity under one controlled setup on UD English EWT v2.15.

The review covered the original brief, the project change log, and pages 1–2 of the assignment handout `DNLP_Project_WSJung.pdf`. The handout gives next-word prediction as a project example and asks students to vary one factor and hold the evaluation targets fixed. The review found zero prespecified directional hypotheses. The findings below answer the recorded exploratory question. [Project change log](../changes.md)

## Findings

| Question or finding | Evidence | Interpretation and limits |
| --- | --- | --- |
| Original question about the effect of context length | At shared `alpha = 0.01`, validation perplexity was 422.45, 321.65, and 1,565.96 for Unigram, Bigram, and Trigram. Primary test perplexity was 401.47, 303.47, and 1,483.65 in the same order. | The observed ordering was Bigram, Unigram, Trigram on both splits. Going from zero to one preceding token improved perplexity. Going from one to two increased it. The conclusion applies to the frozen data and add-alpha comparison. |
| Ranking accuracy on the same targets | Primary test top-1 accuracy was 7.18%, 19.42%, and 17.53%. Top-5 was 28.57%, 40.04%, and 32.53%. | Bigram led both accuracy measures. Trigram ranked more reference tokens highly than Unigram, while its mean log loss was higher. Ranking and probability-based metrics answer different questions. |
| Sparse contexts as a possible explanation | Trigram's test unseen context rate was 26.50%, and 62.59% of its context–target pairs were unseen. Its contexts seen at most five times accounted for 49.95% of test targets and 58.82% of total NLL. | The measurements are consistent with sparse histories limiting generalization in this setup. The context bins contain different targets, so their differences are descriptive. |
| Supplementary smoothing sensitivity | The 15 validation runs selected shared `alpha = 0.01`. The three individual grid minima occurred at `0.0001`, `0.01`, and `0.001`, respectively. | Smoothing affected the conditional models more strongly than Unigram. This was a supplementary validation analysis. The held-out comparison retained the one shared setting. |

[Full controlled analysis](experimental_analysis.md) · [Primary test CSV](../results/test_primary.csv) · [Validation versus test figure](../results/figures/07_validation_vs_test_perplexity.png)

## Short presentation explanation

> I compared three ways to predict the next token using zero, one, or two previous tokens. I kept the training data, vocabulary, smoothing, and scored reference tokens fixed, and selected the common smoothing coefficient using validation. On the held-out test, Bigram had the lowest perplexity at 303.47, followed by Unigram at 401.47 and Trigram at 1,483.65. The extra token helped when moving from Unigram to Bigram. In this corpus the two-token histories were often rare or unseen, which is consistent with the Trigram's greater loss. The same model order ranking appeared on validation and test. This is a comparison of established count-based models on one corpus, and its conclusion is specific to this setup.
