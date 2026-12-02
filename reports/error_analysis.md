# Ten held-out error examples

The reference is the next vocabulary-mapped token under teacher forcing. In the table, the history shows the Trigram context. Bigram uses its last token and Unigram has an empty context. `c_B / c_T` gives the Bigram and Trigram context counts. A1 and A3 retain their reference category with the names withheld. Full source sentences and document identifiers were excluded from this distribution copy.

| Case | History | Mapped reference | Unigram top 1 | Bigram top 1 | Trigram top 1 | c_B / c_T | Evidence and possible explanation |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| A1 | `<BOS> <BOS>` | Name withheld | `<EOS>` | `I` | `I` | 11,712 / 11,712 | The reference occurs twice globally and zero times at a sentence start. `I` starts 1,348 training sentences. |
| A2 | `<BOS> <BOS>` | `UN` | `<EOS>` | `I` | `I` | 11,712 / 11,712 | The target occurs six times overall with zero sentence starts. |
| A3 | `<BOS> <BOS>` | Name withheld | `<EOS>` | `I` | `I` | 11,712 / 11,712 | Another six-count word that never starts a training sentence. All three A cases tie at a Bigram target probability of about 8.47 × 10⁻⁷. |
| B1 | `What if` | `Google` | `<EOS>` | `you` | `<UNK>` | 433 / 0 | The longer context yields a uniform distribution. Bigram sees `if` frequently, with zero target count. |
| B2 | `What if` | `Google` | `<EOS>` | `you` | `<UNK>` | 433 / 0 | A different retained sentence from the same source document repeats the prefix. The fixed ordering selects both. |
| B3 | `[ via` | `Microsoft` | `<EOS>` | `the` | `<UNK>` | 15 / 0 | The bracketed two-token history has no training examples. |
| C1 | `else just` | `a` | `<EOS>` | `a` | `<UNK>` | 348 / 0 | Bigram observes 16 matching successors and Trigram has an unseen history. |
| C2 | `Google is` | `a` | `<EOS>` | `a` | `more` | 2,103 / 1 | Bigram observes `a` 211 times. The single Trigram example has a different successor. |
| D1 | `<UNK> post` | `<UNK>` | `<EOS>` | `,` | `<UNK>` | 23 / 0 | The uniform Trigram ranks UNK first by ID. Bigram assigns the reference a higher probability despite its rank miss. |
| D2 | `, of` | `course` | `<EOS>` | `the` | `course` | 3,535 / 14 | Five of 14 longer histories continue as `course`. The reference probability rises from 0.386% to 4.538%. |

The planned selection took three Bigram misses with the highest reference NLL (A), three Trigram misses with unseen contexts (B), two Bigram-only hits (C), and two Trigram-only hits (D). It visited groups in that order, selected unique events, and preferred distinct sentences. A was sorted by descending loss, with ties by original record order and position. B–D used original record order and position. All ten sentences were distinct. These examples illustrate behavior on specific events. Their proportions do not estimate how often each explanation applies.

Across 26,450 scored targets, both models were top-1 correct on 3,015 targets. Bigram alone was correct on 2,122 and Trigram alone was correct on 1,622. Both missed 19,691. Trigram ranked UNK first on 691 mapped-UNK targets in unseen contexts. This accounts for some exact-match hits while leaving the probability uniform.

[Full-precision case probabilities and NLL](../results/error_cases_public.csv) · [Aggregate errors](../results/error_summary.csv) · [Paired outcomes](../results/pairwise_prediction_comparison.csv) · [Paired outcome figure](../results/figures/11_bigram_trigram_paired_outcomes.png)
