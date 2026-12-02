# Five qualitative autocomplete examples

These are the five original example prefixes supplied in the Stage 10 brief. The same prediction interface serves this CSV and the local demo. All probabilities use the approved shared `alpha = 0.01`. The tables show the first five candidates from the full distribution. These demonstration inputs provide no additional measurement of benchmark accuracy.

[Full-precision predictions](../results/demo_predictions.csv) · [Application setup and demonstration instructions](demo_setup.md)

## I want to learn

Original input `I want to learn`.

Tokenized input `I` `want` `to` `learn`.

Vocabulary-mapped input `I` `want` `to` `learn`.

| Model | Context | Training context count | Unseen | Top five (probability) |
| --- | --- | ---: | --- | --- |
| Unigram | Global | 210,868 | No | `<EOS>` (5.5517%), `<UNK>` (4.7553%), `.` (3.9623%), `the` (3.7878%), `,` (3.2323%) |
| Bigram | `learn` | 23 | No | `the` (4.1956%), `about` (2.5207%), `to` (2.5207%), `how` (1.6833%), `more` (1.6833%) |
| Trigram | `to` `learn` | 12 | No | `about` (1.8541%), `more` (1.8541%), `the` (1.8541%), `!` (0.9316%), `how` (0.9316%) |

Bigram sees `learn` 23 times and ranks `the` first with five training successors. Trigram uses `to learn` and has 12 observations. Its first three candidates each have count two and equal probability, so the frozen token IDs determine their order.

## The doctor is

Original input `The doctor is`.

Tokenized input `The` `doctor` `is`.

Vocabulary-mapped input `The` `doctor` `is`.

| Model | Context | Training context count | Unseen | Top five (probability) |
| --- | --- | ---: | --- | --- |
| Unigram | Global | 210,868 | No | `<EOS>` (5.5517%), `<UNK>` (4.7553%), `.` (3.9623%), `the` (3.7878%), `,` (3.2323%) |
| Bigram | `is` | 2,103 | No | `a` (9.5939%), `the` (8.0481%), `<UNK>` (5.0473%), `not` (4.1834%), `that` (2.5011%) |
| Trigram | `doctor` `is` | 1 | No | `wonderful` (1.0369%), `<UNK>` (0.0103%), `<EOS>` (0.0103%), `!` (0.0103%), `!!` (0.0103%) |

Bigram can use 2,103 observations of `is`. Trigram sees `doctor is` once, followed by `wonderful`. That single occurrence makes `wonderful` rank first with probability about 1.04%. The result is an illustration of a sparse context.

## She is going to

Original input `She is going to`.

Tokenized input `She` `is` `going` `to`.

Vocabulary-mapped input `She` `is` `going` `to`.

| Model | Context | Training context count | Unseen | Top five (probability) |
| --- | --- | ---: | --- | --- |
| Unigram | Global | 210,868 | No | `<EOS>` (5.5517%), `<UNK>` (4.7553%), `.` (3.9623%), `the` (3.7878%), `,` (3.2323%) |
| Bigram | `to` | 4,972 | No | `the` (8.6025%), `be` (5.3273%), `<UNK>` (4.9130%), `get` (2.5454%), `do` (1.9929%) |
| Trigram | `going` `to` | 113 | No | `be` (8.6004%), `the` (4.7801%), `go` (2.3924%), `do` (1.4374%), `get` (1.4374%) |

Bigram uses `to`, where `the` has the largest count. The 113 observations of `going to` give Trigram a more specific context, where `be` ranks first with count 18.

## My university has

Original input `My university has`.

Tokenized input `My` `university` `has`.

Vocabulary-mapped input `My` `university` `has`.

| Model | Context | Training context count | Unseen | Top five (probability) |
| --- | --- | ---: | --- | --- |
| Unigram | Global | 210,868 | No | `<EOS>` (5.5517%), `<UNK>` (4.7553%), `.` (3.9623%), `the` (3.7878%), `,` (3.2323%) |
| Bigram | `has` | 491 | No | `been` (13.2803%), `a` (6.6410%), `<UNK>` (4.4279%), `to` (2.5553%), `not` (2.2148%) |
| Trigram | `university` `has` | 0 | Yes | `<UNK>` (0.0104%), `<EOS>` (0.0104%), `!` (0.0104%), `!!` (0.0104%), `!!!` (0.0104%) |

All input tokens are in the vocabulary. Bigram has 491 observations of `has` and ranks `been` first. The two-token `university has` context is unseen. Every legal target ties at `1 / 9,641`, and the displayed five are the first eligible IDs.

## Neuroprosthetics can

Original input `Neuroprosthetics can`.

Tokenized input `Neuroprosthetics` `can`.

Vocabulary-mapped input `<UNK>` `can`.

| Model | Context | Training context count | Unseen | Top five (probability) |
| --- | --- | ---: | --- | --- |
| Unigram | Global | 210,868 | No | `<EOS>` (5.5517%), `<UNK>` (4.7553%), `.` (3.9623%), `the` (3.7878%), `,` (3.2323%) |
| Bigram | `can` | 572 | No | `be` (9.2772%), `not` (6.8835%), `get` (3.5921%), `do` (2.9937%), `<UNK>` (2.8441%) |
| Trigram | `<UNK>` `can` | 9 | No | `be` (3.8042%), `also` (0.9582%), `argue` (0.9582%), `assist` (0.9582%), `lead` (0.9582%) |

The original word `Neuroprosthetics` remains in the typed and tokenized views and maps to UNK. The pooled context `<UNK> can` occurred nine times, including four `be` successors. Both context models rank `be` first. These counts describe the pooled category, so the demo gives no word-specific estimate for `Neuroprosthetics`.
