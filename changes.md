# Project change log

Historical stage entries use the paths and commands from the original flat source layout. See the [README](README.md#reproduce-the-experiment) for the current commands.

## Stage 1 — Dataset exploration

**Date:** 2026-12-01  
**Status:** Dataset audit complete. The student approved moving to Stage 2.

### Project and dataset

The supplied project directory initially contained only `.venv`, which runs Python 3.12.2. There was no Git repository, project code, dataset, or prior change log. Stage 1 adds a standard-library Python audit, an aggregate JSON report, and the three official split files with their upstream license.

Universal Dependencies English Web Treebank (UD English EWT) is a collection of English web sentences with linguistic annotations, including the token boundaries, part of speech, and grammatical relationships between words. The source genres are blogs, newsgroups, email, reviews, and Yahoo! Answers. The annotations and database rights are licensed under CC BY-SA 4.0. The upstream README describes the separate copyright status of the original texts. [Pinned v2.15 README](https://github.com/UniversalDependencies/UD_English-EWT/blob/r2.15/README.md)

The three `.conllu` files and `LICENSE.txt` were downloaded from the official Universal Dependencies repository at commit `4dc8e10cf32352e11ab2c46e024b19853b91546e`, the commit referenced by `r2.15`, released November 15, 2024. The filenames use `dev` for validation. The files are stored unmodified in `data/ud-english-ewt-v2.15/`. [Pinned source tree](https://github.com/UniversalDependencies/UD_English-EWT/tree/4dc8e10cf32352e11ab2c46e024b19853b91546e), [official UD release archive](https://universaldependencies.org/download.html)

### How to read CoNLL-U

CoNLL-U is UTF-8 plain text. Blank lines separate sentences. Lines beginning with `#` hold metadata, such as `sent_id`, `text`, and a `newdoc id` when a document starts. Data rows contain ten tab-separated columns.

| Column | Meaning |
| --- | --- |
| `ID` | Word number, multiword token range, or empty-node index |
| `FORM` | Recorded word form or punctuation |
| `LEMMA` | Base form, such as `walk` for `walked` |
| `UPOS` | Universal part-of-speech tag |
| `XPOS` | Treebank-specific part-of-speech tag |
| `FEATS` | Grammatical features, such as `Number=Plur` |
| `HEAD` | ID of the governing word, with `0` for the sentence root |
| `DEPREL` | Basic grammatical relationship to the head |
| `DEPS` | Enhanced dependency links |
| `MISC` | Other annotations, such as `SpaceAfter=No` |

Integer IDs count as syntactic words, including punctuation. For example, train has a range row `2-3` with `FORM=can't`, followed by `2` with `FORM=ca` and `3` with `FORM=n't`. That span contributes two syntactic word rows and one surface token. A decimal ID such as `5.1` records an empty node used in enhanced syntax. It contributes zero to both counts. These are counting conventions for this audit. [Official CoNLL-U specification](https://universaldependencies.org/format.html), [training example](https://github.com/UniversalDependencies/UD_English-EWT/blob/r2.15/en_ewt-ud-train.conllu#L4743-L4747)

### Split sizes

Train supplies observations for fitting and for building the vocabulary. Validation (`dev`) is for selecting settings. Test is reserved for the final model evaluation. Stage 1 reads test data to calculate corpus counts and aggregate overlap.

| Split | Sentences | Syntactic word rows | Surface tokens | Multiword range rows | Empty nodes | Document IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 12,544 | 204,579 | 201,964 | 2,614 | 37 | 540 |
| Validation | 2,001 | 25,149 | 24,789 | 359 | 4 | 318 |
| Test | 2,077 | 25,094 | 24,740 | 354 | 2 | 316 |
| **Total** | **16,622** | **254,822** | **251,493** | **3,327** | **43** | **1,174** |

All 12 per-split sentence, word, surface-token, and multiword-range counts match the release's `stats.xml`. Its README says 254,820 words. The files and `stats.xml` both give 254,822 syntactic word rows, which is the total reported here. [Release statistics](https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/4dc8e10cf32352e11ab2c46e024b19853b91546e/stats.xml), [release README](https://github.com/UniversalDependencies/UD_English-EWT/blob/r2.15/README.md)

### Missing values

All 16,622 sentences have a nonblank `sent_id`, a nonblank `text` comment, and at least one word row. Every data row had ten fields, and there were zero literally blank cells. The table shows literal `_` counts on integer-ID rows. In CoNLL-U, `_` generally marks an unspecified field. For example, punctuation often has no `FEATS`, and `MISC` is unspecified when there is no extra annotation. Range rows and empty nodes have their own field rules, and their counts are in the JSON. [Official CoNLL-U field rules](https://universaldependencies.org/format.html)

| Column with `_` on word rows | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| `FORM` | 5 | 0 | 0 |
| `LEMMA` | 135 | 26 | 15 |
| `FEATS` | 64,458 | 7,822 | 7,790 |
| `MISC` | 174,005 | 21,090 | 21,087 |

All other columns had zero underscores on word rows. The five train `FORM` values of `_` are literal punctuation visible in the corresponding `# text` comments. The `LEMMA` row reports raw underscores, including those on the five punctuation rows.

### Repeated sentences and leakage

The audit compares exact `# text` strings, compares the same text after case folding, NFC normalization, and whitespace collapsing, and compares exact sequences of integer-row `FORM` values. Punctuation is retained and the case and whitespace normalization applies only to the second comparison. For each comparison, a distinct key counts once even if it occurs many times. For example, three occurrences of the same text within a split count as one repeated key and two extra occurrences.

| Split | Distinct repeated exact texts | Extra occurrences of those texts |
| --- | ---: | ---: |
| Train | 425 | 809 |
| Validation | 45 | 88 |
| Test | 56 | 106 |

| Pair | Shared exact texts | Shared normalized texts | Shared exact word sequences | Occurrences of shared word sequences in the right split |
| --- | ---: | ---: | ---: | ---: |
| Train / Validation | 35 | 38 | 36 | 68 |
| Train / Test | 46 | 52 | 47 | 94 |
| Validation / Test | 27 | 29 | 27 | 73 |

Sentence IDs and `newdoc id` values are unique within each split and disjoint across every pair. Text can still recur under different IDs. Of the 47 exact word sequences shared by train and test, 44 have fewer than five word rows, including punctuation. The 47 sequences account for 94 of 2,077 test records (4.5%). A common short expression can recur independently, while repeated longer text can make a portion of an evaluation more familiar. These counts flag possible contamination and do not quantify any effect on perplexity. The audit covers full-sentence matches and the recorded IDs. Paraphrases, partial overlap, and reprints under different IDs are outside those checks.

### Reproduction and AI-assisted contributions

From the project directory, run the audit with the existing virtual environment.

```sh
.venv/bin/python audit_dataset.py
```

The command prints the aggregate report reproduced in `dataset_audit.json`, including SHA-256 fingerprints for the three inputs. It reads the splits as supplied and writes to standard output. It uses the CoNLL-U range span to derive the surface count and preserves both the exact sentence text and exact word sequences for counting within the process. Matching keys are summarized as counts in the JSON. Stage 1 does not select a model tokenizer, build a vocabulary, choose a smoothing value, train a model, or calculate perplexity.

Codex inspected the project, identified and downloaded the pinned release, wrote and ran the audit, cross-checked the counts against upstream statistics, inspected the five literal punctuation cases, and drafted this change log. A small temporary fixture verified a three-word multiword range, an empty node, the last sentence block, repeat counting, and case-normalized overlap.

## Stage 2 — Tokenization and training vocabulary

**Date:** 2026-12-01  
**Status:** Initial preprocessing baseline implemented and verified. The refinement below extends this baseline.

### Decisions

- Use the exact `FORM` values of integer-ID CoNLL-U rows for all three future models. Preserve case, punctuation, literal underscores, and each sentence's token order and boundaries. A range row like `2-3` gives the fused display form, while its integer rows supply the modeled tokens. Skip range rows and empty nodes when producing the token sequence.
- Build an immutable vocabulary from the distinct training token types and add one reserved `<UNK>` symbol. Keep every observed training type, including singletons, as the Stage 2 baseline. With this rule, train contributes zero `<UNK>` occurrences. The reader rejects a literal raw `<UNK>` to keep it distinct from a replacement.
- Map every occurrence of a token outside the training vocabulary to `<UNK>` without changing sentence length. The validation CLI uses `train` and `dev`. The test split remains reserved for final model evaluation. The CLI reports coverage without using it to choose a threshold or other model setting.
- Keep the release split membership and sentence repetitions. At this stage, each sequence contains only the extracted words and punctuation. Sentence-boundary symbols and probability calculations belong to model implementation. Future comparisons will apply one preprocessing and evaluation-token policy across all orders.

For example, the two training sequences `cat cat` and `Cat .` contain four token occurrences and three observed types. Adding `<UNK>` gives a vocabulary of four entries. With that vocabulary, validation `cat dog dog .` maps to `cat <UNK> <UNK> .`. The unknown-token rate is two unknown occurrences divided by four validation tokens, or 50%. The calculation counts both occurrences of `dog`.

### Measured coverage on v2.15

| Measurement | Result |
| --- | ---: |
| Training sentences | 12,544 |
| Training token occurrences | 204,579 |
| Distinct training token types | 19,674 |
| Vocabulary entries including `<UNK>` | 19,675 |
| Validation sentences | 2,001 |
| Validation token occurrences | 25,149 |
| Validation occurrences mapped to `<UNK>` | 2,088 |
| Validation unknown-token rate | 8.3025% |

The unknown-token rate measures vocabulary coverage before any model is fitted. It is calculated as `2,088 / 25,149`. The distinct type count is case-sensitive.

### Reproduction and AI-assisted contributions

From the project directory, run the preprocessing report and the unit tests.

```sh
.venv/bin/python -B preprocessing.py
.venv/bin/python -B -m unittest discover -s tests -v
```

`preprocessing.py` exposes `read_tokenized_sentences`, `build_vocabulary`, and `map_unknown_tokens` for reuse across model orders. It recomputes the same frozen vocabulary from the pinned training file. The report is written to standard output.

Codex proposed the preprocessing baseline, factored the Stage 1 CoNLL-U parser into `conllu.py`, implemented the vocabulary and validation report, wrote seven unit tests, independently reproduced the type and unknown-token counts with `awk`, and verified the Stage 1 train and validation statistics against the saved audit. The tests cover contraction handling, punctuation and capitalization, sentence separation, unknown-token mapping and occurrence counts, reserved tokens, malformed rows, and missing or empty data. Codex recorded these decisions and results in this change log.

### Stage 2 final verification and refinement

**Status:** Both candidates were verified. The student approved `min_freq = 2` for Stage 3.

#### Training-only vocabulary candidates

Count exact, case-sensitive integer-row `FORM` values in the official training split. Retain types whose training frequency is at least `min_freq`. Map every other occurrence to `<UNK>` in both train and validation. Build both vocabularies before reading validation. Preserve each sentence's token count and order. The lexical unknown-token rates use the 25,149 original validation word rows as the denominator. There are 204,579 training word rows.

| `min_freq` | Retained training types | Saved vocabulary size | Prediction vocabulary size | Training `<UNK>` occurrences | Validation `<UNK>` occurrences | Validation `<UNK>` rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 19,674 | 19,677 | 19,676 | 0 | 2,088 | 8.3025% |
| 2 | 9,873 | 9,876 | 9,875 | 9,801 | 2,792 | 11.1018% |

The saved size includes `<UNK>`, `<BOS>`, and `<EOS>`. The prediction vocabulary excludes `<BOS>`. The earlier baseline report counted `<UNK>` as its only special entry.

- **`min_freq = 1`** preserves observed word identities and gives better lexical coverage in validation. The larger vocabulary retains sparsely observed types and contexts, and the training sequence contains zero `<UNK>` occurrences. Future smoothing will need to allocate probability to unseen outcomes.
- **`min_freq = 2`** reduces the vocabulary and pools 9,801 singleton training occurrences into `<UNK>`. That gives the unknown class direct training evidence. Individual rare words lose their identity, and more validation tokens collapse into the shared class.

The intended perplexity experiment compares unigram, bigram, and trigram with one approved vocabulary and the same scored targets. Changing vocabulary changes the outcome set and can change the identities of evaluation targets. The coverage comparison above measures unknown-token counts and rates.

#### Shared context and target policy

Encode each sentence independently. Add `<EOS>` exactly once after the last lexical token, including any final punctuation. A sentence with `L` lexical tokens contributes `L + 1` targets to the fitting counts and perplexity denominator for every model order. `<BOS>` is context-only and is excluded from the candidate set for predicted outcomes. Reset context at every sentence boundary.

| Model | Left padding | Events for a two-token sentence `x y` |
| --- | --- | --- |
| Unigram | None | `() → x`, `() → y`, `() → EOS` |
| Bigram | One `<BOS>` | `(BOS) → x`, `(x) → y`, `(y) → EOS` |
| Trigram | Two `<BOS>` | `(BOS, BOS) → x`, `(BOS, x) → y`, `(x, y) → EOS` |

This produces 217,123 train targets and 27,150 validation targets for every order under either cutoff. `prediction_events` implements these contexts and targets without fitting any model. The stage verified train and validation preprocessing. The test split is reserved for final evaluation.

#### Deterministic IDs and new inputs

Both `vocab.json` files use the index of `id_to_token` as the ID. IDs `0`, `1`, and `2` are reserved for `<UNK>`, `<BOS>`, and `<EOS>`, respectively. All other tokens are sorted by Unicode code point and start at ID `3`. Literal reserved markers are rejected in ordinary input. The loader checks the prefix, uniqueness, and sort order. The same ordinary token can have a different ID under a different candidate. Load the candidate used to produce the original IDs when decoding or comparing them.

| Input sentence | Extracted tokens | Target IDs at cutoff 1 | Target IDs at cutoff 2 |
| --- | --- | --- | --- |
| `I can't go.` | `I`, `ca`, `n't`, `go`, `.` | `3927, 9139, 14614, 12229, 111, 2` | `1640, 4140, 7136, 5882, 60, 2` |
| `The quokka danced.` | `The`, `quokka`, `danced`, `.` | `7011, 0, 10314, 111, 2` | `3036, 0, 0, 60, 2` |
| `Well-known dogs bark.` | `Well`, `-`, `known`, `dogs`, `bark`, `.` | `7510, 83, 13623, 10853, 8601, 111, 2` | `3264, 47, 6576, 5086, 0, 60, 2` |

In these examples `quokka` occurs zero times in train, and `danced` and `bark` each occur once. The last ID in each target sequence is `<EOS>`. `<BOS>` is added to contexts only.

For new annotated CoNLL-U input, `--conllu` uses the exact corpus reader and preserves the supplied segmentation. `--text` accepts one caller-delimited raw sentence and applies simple rules for case-preserving word extraction, punctuation, hyphens, common clitics, and numeric separators. This is an approximation for interactive input, because raw text lacks the original segmentation annotation. The raw path matched the entire annotated token sequence for 1,640 of 2,001 validation sentences (81.96%). Observed differences include `Dr.`, URLs, and informal contractions such as `dont`. Use CoNLL-U when exact segmentation is required. Benchmark coverage and future language model evaluation use the annotated input path. [English UD tokenization](https://universaldependencies.org/en/), [CoNLL-U format](https://universaldependencies.org/format.html)

#### Duplicate and overlap policy

Keep every record in its official release split, including repeats within a split and matching texts across splits. Count repeated training occurrences toward the frequency cutoff. Report the Stage 1 overlaps alongside the future official-split evaluation as a limitation. The audit counted 36 exact word sequences shared between train and validation and 47 between train and test. This policy preserves the official benchmark composition. Train-derived counts and the vocabulary use only the train records, and validation remains the split for model configuration.

#### Reproduction and AI-assisted contributions

From the project directory, generate both candidate files, check input tokenization against validation, and run the tests.

```sh
.venv/bin/python -B preprocessing.py --write-candidates vocab_candidates
.venv/bin/python -B encode_input.py --check-validation data/ud-english-ewt-v2.15/en_ewt-ud-dev.conllu
.venv/bin/python -B -m unittest discover -s tests -v
```

To encode a new sentence, pass an explicit candidate file. Swap `--text` for `--conllu PATH` for annotated input.

```sh
.venv/bin/python -B encode_input.py --vocab vocab_candidates/min_freq_1/vocab.json --text "I can't go."
```

Codex implemented the train-only cutoff comparison, candidate JSON writer and loader, common context and target generator, and input encoder. Vocabulary construction and input encoding take an explicit cutoff or candidate file, respectively. Codex ran both candidates against train and validation, independently checked counts with `awk`, confirmed byte-identical JSON files across two Python hash seeds, verified the example IDs from the saved files, and added or updated tests. All 13 unit tests passed. Codex measured raw-text agreement and documented the known limitations and the split policy.

## Stage 3 — Unigram language model

**Date:** 2026-12-01

### Shared configuration

The approved `min_freq = 2` candidate was copied byte for byte to the project-root `vocab.json`. It was built from the complete official training split in Stage 2. To preserve the approved shared IDs and sizes, the same file is used with the deduplicated training run and the planned official-split comparison. The SHA-256 is `8c7c9a4e4ff5457d765a6bc047de70410243d2bd96fe3b0bb4c24091a6d67200`.

| Setting | Value |
| --- | --- |
| Dataset | UD English EWT v2.15 |
| CoNLL-U tokens | Exact integer-ID `FORM` values, including punctuation and original case |
| Vocabulary | 9,876 saved entries, including `<UNK>`, `<BOS>`, and `<EOS>` |
| Prediction vocabulary | 9,875 entries, excluding `<BOS>` |
| Reserved IDs | `<UNK>` = `0`, `<BOS>` = `1`, `<EOS>` = `2` |
| Sentence targets | Encoded words followed by exactly one `<EOS>` |
| Initial smoothing coefficient | Add-alpha with `alpha = 0.1` |

### Finalized duplicate policy

Section 2(1), page 2 of the provided assignment handout `DNLP_Project_WSJung.pdf` asks students to handle empty and duplicate sentences, prefer official train/validation/test splits, and keep variants of the same source text or question together. The following policy applies that guidance to this project and keeps the official split files intact.

- **Primary training.** Iterate over the official train records in file order. Keep the first record whose exact integer-row word sequence and available normalized `# text` have not been seen. Normalize only the duplicate key using case folding, NFC, and whitespace collapsing. Record keys from skipped rows too, so a later matching variant can be caught. Keep the original case and punctuation in the retained model input. Sentence blocks without word rows or with blank word forms are rejected by the reader. Stage 1 found zero such records. The primary model was fit using training records only.
- **Planned non-overlapping evaluation.** Reuse the two sentence keys before vocabulary mapping, plus the released `newdoc id` for original-source groups. Keep records in the released split membership. Within each evaluation split, retain the first record under the same duplicate rule. Exclude validation records matching any official train record. Exclude test records matching any official train or validation record. Compare against source records even if an earlier duplicate was removed. If a source document ID matches an earlier split, exclude its later-split records as a group. The official document ID audit found no such shared IDs. These keys catch known overlap and simple textual variants. Paraphrases, partial overlap, and reprints with different identifiers or wording are outside the automated check.
- **Official-split comparison.** Keep the original train, validation, and test files for a separate full-record comparison. Use `--keep-duplicates` to reproduce its training input for unigram. Future comparisons within each track use a shared training policy, vocabulary, tokenization, smoothing coefficient, and scored targets for all model orders. Report overlap as a limitation of the official track. Stage 3 produces the primary trained unigram and leaves evaluation for a later stage.

### Counting and smoothing

`UnigramLanguageModel.fit` reuses the shared encoder and target generator, then builds a `collections.Counter` over target IDs. The unsmoothed probability is `count(token) / N`. The add-alpha probability is `(count(token) + alpha) / (N + alpha * V)`, where `N` is the target total and `V` is the prediction vocabulary size. The same distribution applies regardless of the preceding tokens. An out-of-vocabulary query uses `<UNK>`. `<BOS>` receives zero probability and is absent from both distributions and rankings.

`top_k` ranks by descending count, breaking ties by ascending vocabulary ID. For unigram, the ranking is the same with or without add-alpha because all candidates receive the same addition and share a denominator. The JSON writer saves the ID order, counts, and alpha. The loader validates the saved data and recomputes probabilities from those counts.

### Hand-worked toy corpus

The toy sentences are `a a b` and `a rare`. The fixed toy vocabulary includes `a`, `b`, `zero`, and the three markers. `rare` maps to `<UNK>`, `zero` is an unobserved prediction token, and each sentence contributes one `<EOS>`. The seven targets and five possible outcomes give a smoothed denominator of `7 + 0.1 * 5 = 7.5`.

| Target | Count | Manual unsmoothed | Manual add-alpha |
| --- | ---: | ---: | ---: |
| `a` | 3 | `3 / 7` | `3.1 / 7.5` |
| `b` | 1 | `1 / 7` | `1.1 / 7.5` |
| `<UNK>` | 1 | `1 / 7` | `1.1 / 7.5` |
| `<EOS>` | 2 | `2 / 7` | `2.1 / 7.5` |
| `zero` | 0 | `0 / 7` | `0.1 / 7.5` |

Python matched every manual probability in both columns. All probabilities were nonnegative, both distributions summed to 1 within floating-point tolerance, and the zero-count token received positive smoothed mass. The tests verified that `<BOS>` never appears as a candidate and that the toy JSON round trip preserves both distributions.

### Primary training results

The duplicate filter removed 832 of the 12,544 official training records. The retained 11,712 sentences contain 199,156 word tokens. The independently computed expectation of `199,156 + 11,712 = 210,868` targets matches the actual model count. The model supports 9,875 prediction entries. Unsmoothed and smoothed probability mass each sums to `1.0` using `math.fsum`. The fixed vocabulary token `df` has zero occurrences in the retained sentences. Its smoothed probability is approximately `4.72019844e-7`.

| Token | Count | Unsmoothed probability | Add-alpha probability |
| --- | ---: | ---: | ---: |
| `<UNK>` | 9,799 | 0.0464698295 | 0.0462536965 |
| `<EOS>` | 11,712 | 0.0555418556 | 0.0552834361 |

| Rank | Token | Count | Rank | Token | Count |
| ---: | --- | ---: | ---: | --- | ---: |
| 1 | `<EOS>` | 11,712 | 11 | `in` | 2,859 |
| 2 | `<UNK>` | 9,799 | 12 | `is` | 2,103 |
| 3 | `.` | 8,359 | 13 | `that` | 1,909 |
| 4 | `the` | 7,991 | 14 | `you` | 1,846 |
| 5 | `,` | 6,819 | 15 | `for` | 1,736 |
| 6 | `to` | 4,972 | 16 | `it` | 1,456 |
| 7 | `and` | 4,777 | 17 | `-` | 1,387 |
| 8 | `a` | 3,542 | 18 | `"` | 1,283 |
| 9 | `of` | 3,535 | 19 | `have` | 1,265 |
| 10 | `I` | 3,046 | 20 | `was` | 1,212 |

### Reproduction and AI-assisted contributions

Run from the project directory with Python 3.12. The normal command fits the deduplicated primary model. Test perplexity is reserved for the final evaluation stage.

```sh
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B unigram.py --train data/ud-english-ewt-v2.15/en_ewt-ud-train.conllu --vocab vocab.json --alpha 0.1 --output unigram_model.json
```

Codex checked the assignment handout, translated its data-preparation requirement into the duplicate policy, promoted and verified the approved vocabulary, implemented and tested the unigram model and training filter, calculated the toy probabilities, independently counted retained training targets, fit the primary model, verified its saved JSON and reported the measured token counts and probabilities. All 22 unit tests passed before the full primary fit. The unigram and tests use Python standard libraries and the project's preprocessing code.

## Stage 4 — Shared pipeline refinement and bigram language model

**Status:** Shared pipeline and primary unigram and bigram verified and approved for Stage 5.

### Canonical training pipeline

The Stage 3 vocabulary was estimated from the entire official train split, while the primary models count targets after deduplication. Re-estimating the vocabulary from the same retained training corpus makes `min_freq = 2` mean that an ordinary vocabulary type occurs at least twice in the records the primary models actually fit. This also removes `df`, the one zero-count prediction entry in the Stage 3 primary model. Read the 11,712 retained training records in official file order, build the new vocabulary before reading validation, and assign ordinary IDs by sorted token order. Use the new `vocab.json` with both models. Reserved IDs remain `<UNK>` = `0`, `<BOS>` = `1`, and `<EOS>` = `2`. Both models use the same CoNLL-U `FORM` extraction and `alpha = 0.1`.

| Measurement on common data | Stage 3 vocabulary | Stage 4 canonical vocabulary |
| --- | ---: | ---: |
| Saved vocabulary entries | 9,876 | 9,642 |
| Prediction entries | 9,875 | 9,641 |
| `<UNK>` occurrences on deduplicated train | 9,799 | 10,032 |
| Zero-count prediction entries on deduplicated train | 1 (`df`) | 0 |
| Official validation `<UNK>` | 2,792 / 25,149 (11.1018%) | 2,811 / 25,149 (11.1774%) |
| Non-overlapping validation `<UNK>` | 2,713 / 24,807 (10.9364%) | 2,731 / 24,807 (11.0090%) |

Vocabulary size includes all three reserved IDs. Zero-count figures cover prediction entries and exclude the context-only `<BOS>`. Both validation measures use lexical token counts before sentence markers. The canonical vocabulary SHA-256 is `0ba48b692417992a94e4a4fbb53590536fb265d9512861f99e5bf77ce9418138`. The Stage 3 vocabulary is retained as `vocab_candidates/min_freq_2/vocab.json`. Retraining unigram gave 199,156 word targets plus 11,712 `<EOS>` targets, or 210,868 total. Its `<UNK>` count is 10,032, and its unsmoothed and smoothed probability masses are both 1.0.

### Finalized evaluation policy

Use the deduplicated training corpus and `read_nonoverlapping_evaluation_sentences` for the primary comparison. Preserve the official split membership and original order. Before vocabulary encoding, compare exact `FORM` sequences and normalized `# text` (case folding, NFC, and whitespace collapsing). Index all official train keys for validation and all official train and validation keys for test, including keys of records excluded by a duplicate rule. Exclude records from a source document if its official `newdoc id` occurs in an earlier split. Carry that ID through the document's sentence records. Within the scored split, keep the first eligible record under the same sentence-key rule and register keys from skipped records for later checks. This detects overlap under the stated keys. Paraphrases and changed-source variants can remain.

The primary validation subset contains 1,870 of 2,001 records, 24,807 lexical tokens, and 26,677 targets including EOS. Every model order in a track will score exactly the same encoded target sequence. The separate official-split comparison keeps every released record and uses the same frozen vocabulary for all model orders. Both model training commands provide `--keep-duplicates` for that comparison. Record the official track's known overlap alongside its results. Stage 4 verified the real filter on validation and both split rules on synthetic fixtures. Reserve the real test split for final evaluation.

### Sparse bigram implementation and toy verification

`BigramLanguageModel.fit` consumes the shared `prediction_events` stream. For a given context ID, a `Counter` stores the observed target counts. Its sum is the context count. Sentence events start from `<BOS>` and end at one `<EOS>` target. No `<EOS>` context is learned. Unknown target and context strings map to the frozen `<UNK>` ID. The JSON stores sorted context ID, target ID, count triples and the shared vocabulary order. `load` rebuilds the counts, and `top_k` ranks observed successors by count with ID order used to break ties. Only one prediction row at a time is expanded to a full distribution, when explicitly requested.

With previous-token context `h`, the unsmoothed probability is `count(h, w) / count(h)`. Add-alpha uses `(count(h, w) + alpha) / (count(h) + alpha * V)`, where `V` excludes `<BOS>`. A smoothed unseen context is uniform over the `V` targets. Unsmoothed probability and ranking raise `ValueError` for an unseen context because the conditional distribution is undefined. A known context and unseen target have unsmoothed probability zero.

The toy corpus `a b`, `a b`, `b a` uses five prediction entries (`<UNK>`, `<EOS>`, `a`, `b`, `zero`). It yields nine targets, six observed pairs, and three observed contexts. Context `a` has three successors counted with multiplicity, `b` twice and `<EOS>` once. Python matched `P(b | a) = 2 / 3`, `P_alpha(b | a) = 2.1 / 3.5 = 0.6`, `P(zero | a) = 0`, `P_alpha(zero | a) = 0.1 / 3.5`, and `P_alpha(a | zero) = 1 / 5`. The tests check context-dependent rankings, normalization, unknown mapping, sentence boundaries, identical unigram and bigram targets, and the JSON round trip.

### Actual primary bigram results

| Measurement | Result |
| --- | ---: |
| Training targets | 210,868 |
| Unique observed bigrams | 90,398 |
| Observed contexts | 9,641 |
| Prediction vocabulary entries | 9,641 |
| Maximum normalization error over observed contexts, unsmoothed | `1.11e-16` |
| Maximum normalization error over observed contexts, smoothed | `2.22e-16` |
| Bigram JSON file size | 1,301,574 bytes |
| Unit tests | 32 passed |

The saved training counts were verified independently by zipping each sentence's preceding-token sequence with its targets. `<BOS>` has 11,712 observed successor events and `<EOS>` has zero. The smoothed `<EOS>` query represents an unseen context and has uniform mass over the 9,641 targets. Full one-row normalization was also checked for the five contexts below.

Unigram's top five are `<EOS>`, `<UNK>`, `.`, `the`, and `,` for each example. Bigram ranks different targets by context. Parentheses give observed context–target counts.

| Previous token | Total context count | Bigram top five |
| --- | ---: | --- |
| `<BOS>` | 11,712 | `I` (1,348), `<UNK>` (948), `The` (751), `It` (320), `We` (277) |
| `the` | 7,991 | `<UNK>` (657), `same` (105), `best` (88), `US` (78), `United` (69) |
| `of` | 3,535 | `the` (857), `<UNK>` (226), `a` (109), `this` (58), `my` (55) |
| `I` | 3,046 | `have` (251), `am` (186), `'m` (181), `was` (156), `would` (147) |
| `.` | 8,359 | `<EOS>` (8,054), `"` (119), `)` (29), `.` (20), `<UNK>` (13) |

These examples use known CoNLL-U-style tokens directly. The separate raw-text rules matched 1,640 of 2,001 official validation sentences exactly in Stage 2. Raw spelling and segmentation differences can change which token reaches the model, especially for abbreviations and URLs. With exact tokens, bigram still uses only the immediately preceding token. It combines rare types under `<UNK>` and falls back to uniform smoothing when a context has no successors in training.

### Reproduction and AI-assisted contributions

Run from the project directory with the existing Python 3.12 environment.

```sh
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B finalize_vocabulary.py --output vocab.json
.venv/bin/python -B unigram.py --train data/ud-english-ewt-v2.15/en_ewt-ud-train.conllu --output unigram_model.json
.venv/bin/python -B bigram.py --train data/ud-english-ewt-v2.15/en_ewt-ud-train.conllu --output bigram_model.json
```

After loading a bigram with `BigramLanguageModel.load(Path("bigram_model.json"))`, call `model.top_k("of", 5)` to get token/probability pairs. `context_count("of")` and `count("of", "the")` expose the corresponding training counts.

Codex implemented and verified the canonical vocabulary rebuild and non-overlap rule, retrained unigram, extracted common model configuration and JSON code, implemented sparse bigram counts and queries, added tests, and verified counts, normalization and example rankings on the saved models. Codex recorded the train/validation vocabulary comparison and the toy calculations. The implementations use Python standard libraries and the existing project preprocessing.

## Stage 5 — Trigram language model

**Date:** 2026-12-02  
**Status:** Trigram trained and verified. The student approved Stage 6 validation.

### Frozen experiment

The primary run uses UD English EWT v2.15, `min_freq = 2`, and add-alpha with `alpha = 0.1`. The canonical `vocab.json` has 9,642 entries and 9,641 prediction entries. The 11,712 retained train sentences contribute 199,156 lexical targets plus 11,712 EOS targets, or 210,868 total. The vocabulary, source corpus, deduplication and evaluation rules are unchanged. The Stage 4 primary validation subset remains defined as 1,870 sentences and 26,677 targets. The Stage 5 rankings use hand-entered, case-sensitive tokens and are qualitative examples. Quantitative evaluation and alpha selection are later stages.

### Implementation and hand calculation

`TrigramLanguageModel` sets the order to 3 and uses the shared conditional implementation in `conditional_model.py`. `fit` uses `encode_words` and `prediction_events` to map unknown tokens and produce fixed two-token histories. Each sentence starts with two BOS context markers, ends with one predicted EOS, and has an independent context stream. For each observed history, one `Counter` holds its observed successors. The sum of that row is its context frequency. `top_k` ranks observed successors by count and breaks ties by token ID. The Bigram adapter preserves its one-token API and JSON format. Retraining Bigram with the shared code reproduced the Stage 4 model file byte for byte.

For history `h = (u, v)`, unsmoothed probability is `count(h, w) / count(h)`. Add-alpha uses `(count(h, w) + alpha) / (count(h) + alpha * V)`. `V` excludes BOS. An unseen history with positive alpha is uniform. An unsmoothed query for an unseen history raises `ValueError` because its denominator is zero. The normalization check sums the stored successor probabilities, then adds `(V - distinct_observed_successors) * alpha / denominator` for the remaining mass. Its work is proportional to the number of stored successor counts.

The toy corpus `x a b`, `x a b`, `y a c`, `x a` has 15 targets, nine observed trigrams, and seven observed histories. Its prediction vocabulary has eight entries. After `x a`, `b` appears twice and EOS once, so `P(b | x a) = 2 / 3`, `P_alpha(b | x a) = 2.1 / 3.8`, and the unobserved target `zero` gets `0.1 / 3.8` with smoothing. Every smoothed target after unseen `y b` has probability `1 / 8`. The top targets after `x a` and `y a` are `b` and `c`, respectively.

Unit tests verify manual counts and probabilities, sparse and full-row normalization on the toy set, both BOS markers, EOS inclusion, sentence boundaries, unknown mapping, and identical target sequences for all three orders. Deterministic JSON stores sorted rows `[first_context_id, second_context_id, target_id, count]`. Saving equivalent toy counts in different iteration orders gives identical bytes. Loading restores both smoothed and unsmoothed probabilities. The loader rejects invalid boundaries and duplicate rows.

### Measured training results

| Measure | Result |
| --- | ---: |
| Training targets | 210,868 |
| Unique observed trigrams | 159,816 |
| Unique observed two-token histories | 89,746 |
| Prediction vocabulary size | 9,641 |
| Mean context frequency | 2.3496 |
| Median context frequency | 1 |
| Singleton contexts | 66,169 (73.7292%) |
| Maximum mass error, observed contexts unsmoothed | `1.11e-16` |
| Maximum mass error, observed contexts smoothed | `2.22e-16` |
| Saved Trigram JSON | 2,923,475 bytes |
| Unit tests | 41 passed |

The context frequency is the number of target events following that history. The CLI's JSON report includes the exact histogram.

| Context frequency | Histories |
| --- | ---: |
| 1 | 66,169 |
| 2 | 12,063 |
| 3–5 | 7,453 |
| 6–10 | 2,273 |
| 11–20 | 1,034 |
| 21–50 | 500 |
| 51–100 | 156 |
| 101+ | 98 |

Independently zipping each sentence's target stream with its padded histories reproduced all saved unigram, bigram, and trigram counts. There are 11,712 events with context `(BOS, BOS)` and 11,712 EOS targets. No BOS target or EOS context was stored. Full per-target distributions for the example histories sum to one within floating-point tolerance, including unseen `you am`.

### Qualitative examples at alpha 0.1

Unigram has one global context count of 210,868. For all six histories it ranks `<EOS>` (5.5290%), `<UNK>` (4.7359%), `.` (3.9461%), `the` (3.7724%), and `,` (3.2191%). The Bigram uses the final token in each explicit history. The table shows smoothed percentages and training context counts.

| History | Bigram count | Bigram top five | Trigram count | Trigram top five |
| --- | ---: | --- | ---: | --- |
| `I have` | 1,265 | `a` 6.6439%, `been` 5.9710%, `to` 5.7019%, `the` 2.5616%, `<UNK>` 1.7541% | 251 | `a` 2.9709%, `been` 2.1480%, `to` 1.8188%, `ever` 0.9958%, `never` 0.9958% |
| `They have` | 1,265 | `a` 6.6439%, `been` 5.9710%, `to` 5.7019%, `the` 2.5616%, `<UNK>` 1.7541% | 27 | `a` 0.8173%, `been` 0.4137%, `the` 0.3128%, `absolutely` 0.1110%, `all` 0.1110% |
| `in the` | 7,991 | `<UNK>` 7.3377%, `same` 1.1736%, `best` 0.9838%, `US` 0.8721%, `United` 0.7716% | 689 | `<UNK>` 3.6356%, `world` 1.2159%, `United` 0.7925%, `area` 0.7925%, `same` 0.6715% |
| `of the` | 7,991 | `<UNK>` 7.3377%, `same` 1.1736%, `best` 0.9838%, `US` 0.8721%, `United` 0.7716% | 857 | `<UNK>` 3.4100%, `United` 0.8292%, `world` 0.7743%, `year` 0.7743%, `"` 0.6644% |
| `I am` | 240 | `not` 1.1710%, `going` 1.0879%, `a` 1.0049%, `very` 0.8388%, `in` 0.6727% | 186 | `not` 1.0521%, `a` 0.9651%, `going` 0.8782%, `very` 0.7912%, `in` 0.6173% |
| `you am` | 240 | `not` 1.1710%, `going` 1.0879%, `a` 1.0049%, `very` 0.8388%, `in` 0.6727% | 0 | `<UNK>`, `<EOS>`, `!`, `!!`, `!!!`, each 0.0104% |

Both tokens in `you am` are in the frozen vocabulary. Their combination is unseen, so all 9,641 targets tie at `1 / 9,641`. The displayed five are the first eligible IDs under the deterministic tie rule. These examples show what the models compute on chosen inputs. They do not measure prediction performance on a held-out corpus. Raw-text tokenization is bypassed here.

### Training sparsity and smoothing

Let `V = 9,641` be the prediction vocabulary size and `L = V - 1 = 9,640` be the number of possible lexical history tokens, including UNK and excluding BOS and EOS. Count `V` potential targets per eligible history. For Bigram, eligible histories are one BOS or one lexical token. For Trigram, they are `(BOS, BOS)`, `(BOS, lexical)`, and `(lexical, lexical)`. The table gives padding-aware theoretical spaces under that convention. In particular, it allows a candidate EOS at the start of a sentence even though retained corpus sentences contain at least one lexical token.

| Model | Observed distinct n-grams | Theoretical context-target space | Occupied in training |
| --- | ---: | ---: | ---: |
| Unigram | 9,641 | `V` = 9,641 | 100% |
| Bigram | 90,398 | `(1 + L) * V` = 92,948,881 | 0.09726% |
| Trigram | 159,816 | `(1 + L + L^2) * V` = 896,027,222,481 | 0.00001784% |

Adding a context position multiplies the possible combinations, while all orders still receive 210,868 target instances from the corpus. Histories share those events unevenly. For a singleton history, `alpha * V = 964.1` and the uniform part of the smoothed distribution gets `964.1 / 965.1`, about 99.90% of the probability mass. A longer context can distinguish histories that Bigram pools together, while sparse counts can flatten the distribution assigned to an actual next token. Perplexity depends on probabilities assigned to the fixed held-out targets. Theoretical occupancy describes the training parameter space. The validation unseen n-gram rate would require counting actual validation events.

### Reproduction and AI-assisted contributions

From the project directory with Python 3.12, run the tests and train the primary Trigram with the frozen vocabulary.

```sh
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B trigram.py --train data/ud-english-ewt-v2.15/en_ewt-ud-train.conllu --output trigram_model.json
```

The command prints the training metrics and exact context frequency histogram in JSON. Load the model with `TrigramLanguageModel.load(Path("trigram_model.json"))` and call `model.top_k(("I", "have"), 5)` to query the explicit two-token history. `context_count(("I", "have"))` returns its training frequency. The saved model SHA-256 is `3f1635691d4b7eb438aacd50ed45115e8095ac090565b40ef802a938d363a279`.

Codex shared the Bigram and Trigram sparse implementation, preserved the existing Bigram file and API, wrote and ran the toy and regression tests, trained the Trigram from the frozen train inputs, independently verified counts and normalization, and generated the six example rankings and training sparsity calculations. All language model code uses Python standard libraries.

## Stage 6 — Validation perplexity and smoothing sensitivity

**Date:** 2026-12-02  
**Status:** Validation complete. The student approved the frozen Stage 7 test evaluation.

### Shared evaluator

Use the 1,870-sentence primary non-overlapping validation subset, frozen CoNLL-U `FORM` preprocessing, and canonical vocabulary. Load the existing model files and verify their token IDs and 210,868 training targets. The three models score the same 26,677 reference targets, including one EOS per sentence and excluding BOS. Contexts come from the actual preceding encoded reference tokens. Each sentence resets its context with the appropriate BOS padding. The sweep leaves the vocabulary, training corpus, and all fitted count tables intact.

`evaluation.py` caches the ID-tie-broken top-five ranking for each distinct context and collects a histogram of `(training context count, training context–target count)` pairs. Each alpha scores that same histogram. Add-alpha applies a common offset and denominator within each context, preserving the count ranking and token-ID tie rule. For an unseen context, every candidate has probability `1 / V`. A top-k hit is therefore determined by the target's token ID among tied candidates. For Trigram, 705 unseen-context targets matched top-1 because the lowest eligible ID is `<UNK>`. This is a property of the tie rule.

The negative log-likelihood for one target is `log(context_count + alpha * V) - log(ngram_count + alpha)`. Total NLL uses `math.fsum` over the weighted log losses. Mean NLL divides by the number of targets, and perplexity is `exp(mean_nll)`. Top-k accuracy divides the number of reference targets in the first `k` predictions by the same target count. The unseen context rate uses zero training context count. The unseen n-gram rate uses zero training context–target count and includes cases with an unseen context. These rates do not depend on alpha.

Toy tests verify a target probability product of `1/36`, total NLL `ln(36)`, and perplexity `36^(1/3)` for probabilities `2/6`, `1/6`, and `3/6`. Additional tests cover uniform perplexity `V`, infinite perplexity from an unsmoothed zero-probability target in an observed context, empty input, undefined unsmoothed unseen contexts, sentence resets, equal target counts, top-k accuracy, and unseen rates. The toy tests passed before scoring validation. A separate per-event recomputation using direct probabilities agreed with the histogram calculation on all 15 validation configurations, and its fixed-alpha scores agreed with the saved-model probability methods.

### Fixed alpha baseline

All rows use `alpha = 0.1` and 26,677 targets. NLL is in natural-log units.

| Model | Total NLL | Mean NLL | Perplexity | Top-1 | Top-5 | Unseen contexts | Unseen n-grams |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unigram | 161,317.43 | 6.047061 | 422.87 | 7.01% | 27.56% | 0.00% | 0.00% |
| Bigram | 162,381.13 | 6.086934 | 440.07 | 18.97% | 39.26% | 0.00% | 27.90% |
| Trigram | 207,010.47 | 7.759886 | 2,344.64 | 17.20% | 31.82% | 27.53% | 63.76% |

### Smoothing sensitivity

The experiment evaluates five alpha values on each saved model. Select the single shared alpha by minimizing the equally weighted mean of the three model mean NLLs, with ties resolved in favor of the smaller alpha.

| Alpha | Unigram perplexity | Bigram perplexity | Trigram perplexity | Mean NLL across orders |
| ---: | ---: | ---: | ---: | ---: |
| 0.0001 | 422.40 | 608.54 | 2,256.91 | 6.726258 |
| 0.001 | 422.40 | 375.19 | 1,501.98 | 6.429313 |
| **0.01** | **422.45** | **321.65** | **1,565.96** | **6.391928** |
| 0.1 | 422.87 | 440.07 | 2,344.64 | 6.631293 |
| 1.0 | 428.12 | 986.77 | 4,120.51 | 7.092525 |

The selected shared alpha is `0.01`. The individual grid optima are Unigram `0.0001` (mean NLL 6.045953, perplexity 422.40), Bigram `0.01` (5.773469, 321.65), and Trigram `0.001` (7.314537, 1,501.98). The individual optima are a secondary sensitivity result. The controlled comparison uses one alpha for all orders. Unigram changes little over the grid, while Bigram and Trigram show a stronger penalty from both very small and very large alpha. Top-k accuracy is constant across this positive-alpha grid because rankings stay fixed.

### Validation sparsity at shared alpha 0.01

| Model | Training context frequency | Targets | Share | Mean NLL | Perplexity | Top-1 | Unseen n-gram |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bigram | Unseen (0) | 0 | 0.00% | — | — | — | — |
| Bigram | Rare (1) | 0 | 0.00% | — | — | — | — |
| Bigram | Low (2–5) | 1,581 | 5.93% | 8.0427 | 3,110.88 | 14.36% | 76.47% |
| Bigram | Medium (6–20) | 2,732 | 10.24% | 7.2655 | 1,430.05 | 15.23% | 61.68% |
| Bigram | High (21+) | 22,364 | 83.83% | 5.4308 | 228.33 | 19.75% | 20.34% |
| Trigram | Unseen (0) | 7,345 | 27.53% | 9.1738 | 9,641.00 | 9.60% | 100.00% |
| Trigram | Rare (1) | 2,454 | 9.20% | 8.3322 | 4,155.40 | 18.46% | 81.54% |
| Trigram | Low (2–5) | 3,850 | 14.43% | 7.7287 | 2,272.54 | 19.90% | 71.14% |
| Trigram | Medium (6–20) | 3,379 | 12.67% | 7.0148 | 1,112.96 | 22.61% | 59.87% |
| Trigram | High (21+) | 9,649 | 36.17% | 5.6955 | 297.53 | 19.70% | 30.08% |

Contexts with counts from 0 to 5 account for 5.93% of Bigram targets, 6.26% of Bigram top-1 errors, and 8.26% of Bigram total NLL. The corresponding Trigram shares are 51.16%, 53.08%, and 59.92%. The excess loss share is clearer than the excess error share. Trigram's medium group actually has higher top-1 accuracy than its high group, so accuracy does not follow a strict frequency ordering. These are descriptive comparisons with different target mixes across groups.

### Interpretation

Bigram improves top-1 and top-5 accuracy over Unigram at every tested alpha. At `alpha = 0.1` its perplexity is slightly higher. At the selected shared `alpha = 0.01`, its perplexity is 321.65, about 24% below Unigram's 422.45. This distinction matters because rank alone ignores how much probability was assigned to the reference token. Trigram trails Bigram in both accuracy measures and perplexity. Its empirical unseen context and pair rates are 27.53% and 63.76%. The unseen contexts produce uniform predictions, and adding the same mass to every candidate pulls low-count rows towards uniformity. The results support a context-length effect and show that validation perplexity does not improve monotonically with order in this experiment. The measured validation rates come from reference events, separate from the theoretical occupancy analysis of Stage 5.

### Results and reproduction

The standard-library evaluator writes `results/validation_sweep.csv` (15 rows), `results/validation_context_groups.csv` (10 bins), and `results/validation_summary.json` (selection, metrics, and frozen model fingerprints). The Matplotlib figure script reads those files and generates five sets of SVG and 300 dpi PNG files in `results/figures`. SVG and PNG show the same measured results.

```sh
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B validate.py
.venv/bin/python -B plot_validation.py
```

Codex implemented the evaluator and experiment runner, added six unit tests, scored the validation sweep, verified every NLL by a separate per-event calculation, measured context-group error and loss shares, generated and inspected the five figures, and compared input fingerprints. All 47 unit tests passed. The scoring code uses Python standard libraries, and figures were rendered with Matplotlib 3.11.2.

## Stage 7 — Final held-out test evaluation

**Date:** 2026-12-02  
**Status:** Primary and secondary test evaluations complete and approved for Stage 8 analysis.

### Pre-test lock and evaluator

Before opening the official test file in Stage 7, `evaluate_test.py --freeze` independently recomputed selection from the 15 Stage 6 validation rows, using the minimum equally weighted mean NLL across orders and the smaller alpha for a tie. It selected the approved `alpha = 0.01` with mean NLL 6.3919276075. Prior test use consisted of the Stage 1 dataset and overlap audit. The model selection evidence consists of the Stage 6 primary validation sweep. All 47 existing tests passed, and the suite increased to 49 passing tests with the overlap-accounting and target-digest checks. The instrumented filter and scorer regenerated all three Stage 6 result files byte for byte before test scoring.

`results/final_test_config.json` records the frozen training count of 210,868 targets, vocabulary sizes 9,642 and 9,641, `min_freq = 2`, the approved alpha, and scoring policies. Its SHA-256 is `caadefca82534ca0aec5cc1628f5cdb5b4e49a0949ab33a3e0e656fa06fbda00`. `results/final_test_fingerprints.json` records the configuration, vocabulary, three trained model artifacts, train/dev input, validation result, and evaluation code hashes. The count artifacts matched their Stage 6 fingerprints. The test command verifies the lock and loads the models before reading the test file. Both test tracks use the same 11,712-sentence deduplicated-training models.

The scorer reuses `collect_evaluation` for teacher-forced scoring, natural-log NLL, sparse top-k ranking with ascending token-ID ties, one EOS target per sentence, and BOS padding only for context. Each model's ordered target stream is fingerprinted using four-byte big-endian token IDs. Both tracks have one digest shared by all three models. Primary digest `427fade281d6df3344cad0969b47d44e77bb5a9d93907a7b2fa0a33d011ccd7c`. Official digest `893d4c8795ef18395a273e6742ea86024c9704b6b9a879b85325264ab2b742a4`. An independent per-event check from the stored counts confirmed the digests, likelihood sums, rank hits, unseen counts, and subgroup results.

### Test preparation

The original Stage 4 filter returned the same ordered records as the Stage 7 filter with diagnostic counting. Both index the entire official train and validation splits, use exact integer-`FORM` token sequences and normalized `# text`, and carry known source-document IDs through their records. All keys are checked before `<UNK>` mapping. The original split membership and file order are preserved. Removed records still register their sentence keys for later tests of overlap.

Removal reporting is exclusive. Attribution checks earlier source-document ID first, then earlier exact token sequence, earlier normalized text, within-test exact token sequence, and within-test normalized text. If several earlier splits match the same key, attribute it to the first in original train-then-validation order. This precedence affects reporting only.

| Attributed reason | Official train | Official validation | Earlier test record | Total |
| --- | ---: | ---: | ---: | ---: |
| Source-document ID | 0 | 0 | — | 0 |
| Exact token sequence | 94 | 21 | 51 | 166 |
| Normalized text | 11 | 2 | 0 | 13 |
| **Total removed** | **105** | **23** | **51** | **179** |

| Count | Primary non-overlapping test | Full official test |
| --- | ---: | ---: |
| Sentences | 1,898 | 2,077 |
| Word tokens | 24,552 | 25,094 |
| EOS tokens | 1,898 | 2,077 |
| Scored targets | 26,450 | 27,171 |
| UNK among word tokens | 2,907 (11.8402%) | 3,015 (12.0148%) |

Normalization is case folding, NFC, and whitespace collapsing for the duplicate key. The original case-sensitive token sequences go to the models. The filter covers the recorded keys. Paraphrases, partial overlap, and reprints with changed wording or document IDs can remain, and ordinary shared n-grams are expected in natural text.

### Primary results at shared alpha 0.01

| Model | Targets | Total NLL | Mean NLL | Perplexity | Top-1 | Top-5 | Unseen context | Unseen n-gram |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unigram | 26,450 | 158,571.41 | 5.995138 | 401.47 | 7.18% | 28.57% | 0.00% | 0.00% |
| Bigram | 26,450 | 151,168.84 | 5.715268 | 303.47 | 19.42% | 40.04% | 0.00% | 26.95% |
| Trigram | 26,450 | 193,144.85 | 7.302263 | 1,483.65 | 17.53% | 32.53% | 26.50% | 62.59% |

### Secondary full-official test sensitivity comparison

All 27,171 official test targets are scored with the same frozen models trained on the deduplicated corpus and the same shared alpha. The two tracks contain different reference targets, so their results describe sensitivity to subset composition. They do not isolate an effect of duplicate filtering on a fixed target set.

| Model | Targets | Total NLL | Mean NLL | Perplexity | Top-1 | Top-5 | Unseen context | Unseen n-gram |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unigram | 27,171 | 162,500.04 | 5.980643 | 395.69 | 7.64% | 29.09% | 0.00% | 0.00% |
| Bigram | 27,171 | 154,665.72 | 5.692309 | 296.58 | 19.40% | 40.35% | 0.00% | 26.58% |
| Trigram | 27,171 | 197,262.56 | 7.260041 | 1,422.31 | 17.84% | 33.09% | 26.11% | 61.68% |

### Primary validation versus primary test

| Model | Validation perplexity | Test perplexity | Test minus validation | Absolute difference | Relative change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unigram | 422.45 | 401.47 | −20.97 | 20.97 | −4.96% |
| Bigram | 321.65 | 303.47 | −18.19 | 18.19 | −5.65% |
| Trigram | 1,565.96 | 1,483.65 | −82.31 | 82.31 | −5.26% |

At shared `0.01` the primary test reproduces the validation ranking by perplexity, with Bigram first, Unigram second, and Trigram third. Compared with Unigram on the same primary test targets, Bigram reduces perplexity by 98.01 units (24.41%). Compared with Bigram, Trigram increases perplexity by 1,180.19 units (388.90%). Validation's corresponding changes are a 100.79-unit reduction (23.86%) and a 1,244.31-unit increase (386.85%). Test perplexity is lower for all three on its distinct reference set. These are cross-split observations with the same frozen settings.

### Primary test context sparsity

| Model | Training context frequency | Targets | Mean NLL | Perplexity | Top-1 | Unseen n-gram |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Bigram | Unseen (0) | 0 | — | — | — | — |
| Bigram | Rare (1) | 0 | — | — | — | — |
| Bigram | Low (2–5) | 1,528 | 8.1337 | 3,407.44 | 13.55% | 78.21% |
| Bigram | Medium (6–20) | 2,668 | 7.1306 | 1,249.60 | 16.45% | 59.00% |
| Bigram | High (21+) | 22,254 | 5.3795 | 216.92 | 20.18% | 19.59% |
| Trigram | Unseen (0) | 7,008 | 9.1738 | 9,641.00 | 9.86% | 100.00% |
| Trigram | Rare (1) | 2,489 | 8.3330 | 4,158.95 | 18.44% | 81.56% |
| Trigram | Low (2–5) | 3,714 | 7.6943 | 2,195.78 | 20.71% | 70.41% |
| Trigram | Medium (6–20) | 3,439 | 6.9345 | 1,027.07 | 22.30% | 58.04% |
| Trigram | High (21+) | 9,800 | 5.6826 | 293.72 | 19.91% | 29.66% |

For both Bigram and Trigram, perplexity decreases across increasingly frequent nonempty context groups on validation and on test. Trigram's 7,008 unseen contexts produce a uniform probability distribution and perplexity equal to 9,641. Trigram's top-1 accuracy peaks in the medium group in both splits, so accuracy follows a different pattern from log loss. These comparisons are descriptive. The groups contain different target mixes, and the observed association does not establish a causal effect of context frequency.

### Saved results and reproduction

Run these commands from the project directory with the existing Python 3.12 environment. The freeze command reproduces the pre-test record from the same Stage 6 artifacts and verifies any existing lock. The score command loads the locked configuration and does not reselect alpha. The figure command uses the saved result tables.

```sh
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B evaluate_test.py --freeze
.venv/bin/python -B evaluate_test.py
.venv/bin/python -B plot_test.py
```

The two test CSVs are `results/test_primary.csv` and `results/test_official.csv`. `results/validation_test_comparison.csv`, `results/test_context_groups.csv`, and `results/test_summary.json` preserve comparison deltas, subgroup scores, and test preparation counts. Five test figures are available as SVG and 300 dpi PNG in `results/figures`, numbered 06 through 10. The standard-library evaluator and plotting script reuse prior project code. Figures were generated with Matplotlib 3.11.2.

Codex verified the prior test suite and validation-only selection, saved the pre-test configuration and fingerprints, added exclusive removal accounting and target-stream verification, wrote two tests, scored both test tracks, independently checked the metrics, and generated and inspected the figures. All 49 unit tests passed. The vocabulary, training corpus, and trained count tables remained byte-identical to Stage 6.

## Stage 8 — Controlled experiment analysis and research findings

**Date:** 2026-12-02  
**Status:** Analysis artifacts complete and approved for Stage 9 error analysis.

Consolidated the saved validation and primary test measurements at shared `alpha = 0.01` in `results/final_model_comparison.csv`. The CSV retains the precision of stored metrics. `reports/experimental_analysis.md` documents the controlled variables, pairwise differences, storage, training-context distributions, loss shares, and validation sensitivity. `reports/research_findings.md` preserves the exploratory objective from Stage 1 and provides a concise presentation explanation. The available brief, change log, and assignment handout record zero prespecified directional hypotheses. Smoothing sensitivity is presented as supplementary evidence. `reports/limitations.md` states the scope of the controlled results and the teacher-forcing, data, and preprocessing limitations.

Calculations read only saved evaluation artifacts and model counts. Validation subgroup NLL uses the stored totals. Test subgroup NLL uses the exact target counts multiplied by the archived full-precision means because the test subgroup CSV stores means. Subtotals reconcile with the stored full-model NLLs within `1.9e-11` NLL units. Percentage-point differences use exact ranking hit counts. Bigram reduced primary test perplexity by 24.41% relative to Unigram, and Trigram increased it by 388.90% relative to Bigram. Both validation and test ranked the models in the same order. Existing figures were reused.

Codex audited the original objective, joined the archived results, computed and checked derived statistics, drafted the reports, and verified the vocabulary, three model artifacts, and final configuration against the Stage 7 SHA-256 manifest before and after the analysis. The research artifacts use the completed training and scoring runs with the frozen configuration.

## Stage 9 — Detailed error analysis

**Date:** 2026-12-02  
**Status:** Detailed error analysis complete and approved for the Stage 10 demo.

`analyze_errors.py` recovers original metadata for the frozen 1,898-sentence primary test subset without altering the filter. It reuses the existing teacher-forced events and top-k ranking rule. It computes reference and candidate probabilities at the locked shared `alpha = 0.01` from the frozen counts, and verifies its per-event aggregates and the shared evaluator against every Stage 7 primary metric and the ordered target-stream digest. Each model has 26,450 events. The three CSVs preserve overall and category-specific errors, the paired top-one outcomes, and all selected example rows. The full 79,350-row gzip diagnostic was generated locally and kept out of the project deliverables.

The selection and fallback rules were written before the cases were read. Group A uses descending Bigram reference NLL followed by original position. Groups B through D use original position. Events remain unique, and ten distinct sentences filled the 3/3/2/2 quotas without fallback. The report presents evidence-based error categories, reference and mapped tokens, and exact rankings and training counts. A Trigram hit due to a uniform `<UNK>` tie and a Trigram hit based on an observed history are discussed separately. The examples are purposive.

Codex implemented and verified the event diagnostic, wrote four unit tests, selected and interpreted the ten cases, produced the paired-outcome SVG and PNG, and documented reproducibility. All 53 unit tests passed. The Stage 7 configuration, test input, preprocessing, evaluation code, vocabulary, trained artifacts, and archived metrics were verified before and after the analysis. This stage records descriptive diagnostic results with the frozen settings.

## Stage 10 — Local n-gram autocomplete demo

**Date:** 2026-12-02  
**Status:** Demo implemented and verified. Student approval pending.

`prediction.py` verifies and loads the frozen model counts, vocabulary IDs, and approved configuration. It supports the existing raw tokenizer and exact tokens. The final line is the active sentence prefix. An empty final line uses sentence-start BOS padding, and punctuation within a line remains part of the prefix. `Predictor` obtains the original count ranking and scores the unchanged counts at the approved `alpha = 0.01`. Its top-k results include context counts, successor counts, and unseen-context indicators. EOS is an eligible suggestion and BOS is context padding. The input history ends at the last supplied prefix token.

`app.py` displays the typed and mapped tokens, the three model panels, full top-five distributions with their original probabilities, and archived test metrics. The suggestion rows are read-only and include EOS, UNK, and punctuation. The cache keeps the read-only resources for widget reruns. The app highlights uniform unseen contexts, explains the pooled UNK class, and displays the measured 81.96% raw tokenizer agreement and the boundary between corpus evaluation and raw-text autocomplete. The Streamlit configuration limits the demo to loopback. The separate `.venv-demo` contains Streamlit 1.51.0. During setup, the existing analysis environment's original pandas, packaging, and Pillow versions were restored and the temporary Streamlit install was removed from that environment.

`generate_demo.py` exports the five original user-supplied prefixes, with three model rows per prefix, to `results/demo_predictions.csv`. `reports/demo_examples.md` records all candidates, context counts and interpretations. `reports/demo_setup.md` describes installation, the active-line policy, demonstration steps, and reproduction commands. The examples are qualitative.

Codex implemented the predictor, UI, exporter, English documentation, and 11 tests. Verification covered frozen input loading, all required prefix cases, API consistency, mode and example switching through Streamlit AppTest, and rendered desktop and mobile layouts through headless Chrome. All 64 tests passed in the demo environment. The post-demo hashes matched the pre-demo snapshots of the vocabulary, trained models, final configuration, and every archived results file. The demo uses the completed experiment artifacts.

## Stage 11 — Publication draft and final report

Stage 10 approval was supplied in the Stage 11 brief. The student requested an unpublished repository draft, set an explicit no-publish boundary, and selected English for the final report. Earlier student contributions in the conversation include the task and comparison factor, stage constraints and approvals, and the five original demo prefixes. The available project record does not establish independent authorship of the AI-generated Python code or any team roster.

Codex audited the assignment handout and existing artifacts, authored the repository README and submission checklist, added a checksum-pinned downloader and a reproduction verifier, and prepared the English academic report. The analysis uses the archived approved scores. The exploratory objective remains unchanged. The publication draft excludes raw corpus copies, trained count tables, the exact corpus-derived vocabulary with contact-like strings, and full diagnostic source excerpts. It supplies a recipe that rebuilds the canonical JSON with the exact fingerprint. The published-case draft retains all ten selected events and their original statistics with two reference names withheld. The included MIT text is a software license proposal. Source dataset licensing is credited separately.

Codex installed dependencies and reran preprocessing, the three count fits, validation, both test tracks, all 64 tests, and the 15 model-by-input demo records in an isolated copy. The canonical vocabulary, all three models and eleven regenerated result files matched their frozen bytes. Codex verified Streamlit on a local port and reviewed the report page renders. No GitHub publication or course submission was performed. Complete commands, test evidence and unresolved submission items are in the reproducibility report and checklist.

## Stage 11.1 — Final pre-publication audit

The student requested a final compliance and privacy review, retained control of publication and submission, and instructed that the experiment remain frozen. Codex reviewed the professor’s handout, checked the release file list, scanned text and image assets, reviewed the embedded-font and dependency notices, and edited the publication documentation. The English PDF was refined with clearer wording, a grouped summary of the ten screened error cases, and font attribution. Codex checked the five exported pages against stored measurements and visually reviewed each page.

A fresh install reran the vocabulary builder, validation, both test scoring tracks, the demo exporter, and all 64 tests. The audit used the existing model artifacts. The vocabulary matched the original byte for byte, and frozen files and archived results passed the hash checks. The staged package continues to exclude vocabulary/model JSONs, raw data, and raw diagnostic examples. No sensitive values are reproduced in the audit reports. The pending sign-offs are instructor acceptance of the vocabulary submission alternative, the software license proposal, and authorization to publish or submit.

## Stage 11.2 — Vocabulary publication decision

The student requested inclusion of the original vocabulary subject to privacy and redistribution checks. Codex traced the flagged tokens to the pinned training corpus. The review found historical email and fax contacts, including a name-form employer email address. Upstream terms distinguish the licensed annotations and database rights from rights in the underlying source texts. The public ZIP excludes the original vocabulary and generated models. The instructor’s approval of the byte-identical rebuild as an alternative to the required GitHub vocabulary file is pending.

Codex updated the publication documentation and regenerated the ZIP. All 64 tests passed using verified copies of the existing vocabulary and trained models. The original vocabulary and IDs, trained models, frozen fingerprint manifest, and experimental results retained their original bytes. Stage 11.2 performed no model training.

## Stage 11.3 — Final GitHub publication preparation

The student approved byte-identical local vocabulary reconstruction for the public repository and reserved approval to push. Professor acceptance of the proposed submission method is pending. Codex added a dedicated README section with the exact commands, vocabulary sizes, and frozen fingerprint, strengthened the exclusions for generated research artifacts, and prepared the GitHub commands.

Codex verified the README workflow with a fresh Python 3.12 environment. The pinned data download, vocabulary rebuild, and three model builds reproduced the original artifacts. The evaluation outputs matched the archive and all 64 tests passed. A local audit commit used the screened publication tree, and the ZIP was checked separately. The existing research files, vocabulary IDs, and metrics retained their original bytes. The rebuild served reproducibility verification.

## GitHub README presentation

The student selected Braindecode as a reference for repository presentation. Codex reorganized the README around an overview, navigation, measured results, the interactive demo, reproducibility, and source locations. Badges identify the Python version, dataset release, and verified unit test results. Both reproduction command blocks retain the Stage 11.3 commands. Existing source, assets, frozen results, and repository paths provide the linked material.

Codex added a separate contributor guide covering issue reports, local testing, frozen experiment records, and the publication privacy policy. The README links to the guide.

## README visual sections

The student chose separate Interactive demo, Results, and Dataset and methods sections and supplied the Gemini workflow illustration. Codex arranged the three sections and added captions and image descriptions. The Results section displays the existing primary test chart. The README credits the Gemini illustration and keeps both reproduction command blocks identical.

The student approved a tighter frame for the local demo screenshot. Codex exported the approved crop as `assets/demo-readme.png` and linked it in the Interactive demo section. The frame retains the input, all three prediction tables, and the frozen test results.

## Repository source layout

The student approved grouping the model code under `ngram_lm/` and the experiment commands under `scripts/`. Codex moved the modules, updated imports and command examples, and kept `app.py` and `app_public.py` as the Streamlit entry points. The stylesheet moved to `assets/` and the byte-identical dataset audit moved to `results/`. The public app still reads the screened prediction and benchmark tables. The original report, assets, scores, and frozen artifacts were retained.

The replay now fingerprints the reorganized evaluation source and writes its lock under `.repro/results/`. The archived Stage 7 manifest remains the historical record. The verifier compares frozen input hashes and reproduced outputs with that archive and checks the replay source hashes against the current files. [Reproduction record](reports/reproducibility.md#repository-layout-verification)

Verification rebuilt the vocabulary and all three model files byte for byte, replayed validation and both test tracks, and passed all 64 unit tests. Both Streamlit entry points passed their app checks. The generated error summary and pairwise outcome table matched their archives.
