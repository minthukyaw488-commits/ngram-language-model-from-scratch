# From Scratch: N-gram Language Modeling for Next-word Prediction

How does using zero, one, or two preceding tokens affect next-token prediction? This undergraduate project implements Unigram, Bigram, and Trigram language models with Python's standard library. It combines sparse count tables, a controlled comparison on UD English EWT v2.15, ten held-out error cases, and a local Streamlit demo.

## Main results

All models scored the same 26,450 primary test targets with validation-selected add-alpha smoothing at **α = 0.01**. Lower perplexity is better. The accuracy columns show the share of vocabulary-mapped reference tokens in the indicated ranks.

| Model | History | Validation PPL | Primary test PPL | Test top-1 | Test top-5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unigram (A) | 0 | 422.45 | 401.47 | 7.18% | 28.57% |
| Bigram (B) | 1 | 321.65 | **303.47** | **19.42%** | **40.04%** |
| Trigram (C) | 2 | 1,565.96 | 1,483.65 | 17.53% | 32.53% |

![Primary test perplexity for the three models](results/figures/06_test_primary_perplexity.png)

Bigram had 24.41% lower test perplexity than Unigram. Trigram had 388.90% higher perplexity than Bigram and encountered unseen two-token contexts on 26.50% of test targets. Of 89,746 training Trigram contexts, 66,169 occurred once. The shared alpha was chosen by minimizing equally weighted mean validation negative log likelihood across orders over 0.0001, 0.001, 0.01, 0.1, and 1. Unigram was comparatively insensitive to this choice, while conditional models had much larger changes in perplexity. [Full precision comparison](results/final_model_comparison.csv) · [Validation sweep](results/validation_sweep.csv) · [Sensitivity figure](results/figures/02_smoothing_sensitivity.png) · [Analysis](reports/experimental_analysis.md)

The secondary overlap-sensitivity run scored 27,171 targets from the full official test split with the same deduplicated-training models. Its Unigram, Bigram, and Trigram perplexities were 395.69, 296.58, and 1,422.31 on that distinct target set. [Official-test results](results/test_official.csv)

## Dataset, vocabulary, and model

UD English EWT contains annotated English web text from blogs, newsgroups, email, reviews, and Yahoo! Answers. The CoNLL-U reader keeps case and punctuation in integer-ID `FORM` rows and skips range rows and decimal empty nodes. Official split assignments are preserved. Training keeps the first exact token sequence. Before UNK mapping, primary evaluation drops repeats and screens against earlier official splits using known source document IDs, exact tokens, and normalized text. The primary train, validation, and test sets contain 11,712, 1,870, and 1,898 sentences, respectively. Train fits counts and the vocabulary, validation chooses alpha, and the held-out test measures the locked experiment. [Data attribution](DATA_ATTRIBUTION.md) · [Official CoNLL-U format](https://universaldependencies.org/format.html)

The train-only threshold is two. The canonical JSON stores 9,642 entries, of which 9,641 are prediction targets. IDs 0, 1, and 2 represent `<UNK>`, `<BOS>`, and `<EOS>`. Other entries are sorted by Unicode code point. Each sentence adds one EOS target and resets its context. BOS pads contexts only. PAD is absent. Validation has 2,731 unknowns among 24,807 lexical tokens (11.01%).

| Example | Tokens | Target IDs, including EOS |
| --- | --- | --- |
| `I can't go.` | `I ca n't go .` | `1532 3972 6931 5689 51 2` |
| `The quokka danced.` | `The quokka danced .` | `2889 0 0 51 2` |
| `Well-known dogs bark.` | `Well - known dogs bark .` | `3109 44 6377 4907 0 51 2` |

For history *h* and target *w*, the smoothed probability is **(c(h, w) + α) / (c(h) + αV)**, where *V* is the prediction vocabulary size. Unigram uses an empty history and global frequencies. Bigram and Trigram count successors for one- and two-token histories using dictionaries and `Counter`. A zero-count history with positive alpha yields a uniform distribution. Under teacher forcing, histories use the observed reference tokens. Perplexity is the exponential of average reference negative log probability. For the context-length comparison, the tokenizer, training data, vocabulary, smoothing coefficient, split and targets remain fixed. Ranking ties use ascending token ID. [N-gram background](https://web.stanford.edu/~jurafsky/slp3/3.pdf)

## Errors and interactive demo

After `else just`, Bigram correctly predicts `a`; Trigram has an unseen history. After `, of`, Trigram correctly predicts `course` because that phrase occurred in five of 14 matching histories. A uniform Trigram context may rank UNK first by ID. The ten selected cases illustrate individual outcomes. [Error analysis](reports/error_analysis.md)

The app shows both raw-tokenized and vocabulary-mapped input, history counts, and five candidates per model. For the five original prefixes, see the [demo examples](reports/demo_examples.md) and [full probability CSV](results/demo_predictions.csv). The examples are a functional demonstration outside the test benchmark.

![Local Streamlit demo for the prefix I want to learn](assets/demo_desktop.png)

[Mobile screenshot](assets/demo_mobile.png) · [Input and demo guide](reports/demo_setup.md)

## Vocabulary Reconstruction and Privacy

Build the vocabulary locally in a fresh checkout with Python 3.12 and internet access for package installation and the pinned UD English EWT v2.15 download. The original `vocab.json` and model JSONs contain historical contact tokens from the corpus, so the public repository excludes these files. The checksum verifies the exact local vocabulary, including the original token IDs. The professor’s acceptance of local reconstruction as a substitute for committing the artifact is pending. [Privacy audit](reports/privacy_audit.md)

The builder reads case-sensitive integer-ID CoNLL-U `FORM` tokens and retains the first occurrence of each exact training token sequence. From that deduplicated training split, it keeps ordinary tokens with `min_freq = 2` and assigns their IDs in Unicode sort order after the reserved IDs. The result has **9,642 saved entries** and **9,641 prediction entries**. BOS is used for context only. The expected SHA-256 is `0ba48b692417992a94e4a4fbb53590536fb265d9512861f99e5bf77ce9418138`.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --no-cache-dir -r requirements.txt
python -m pip check
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1

python -B download_data.py
mkdir -p .repro/results
python -B audit_dataset.py > .repro/dataset_audit.json
python -B preprocessing.py --write-candidates .repro/candidates
python -B finalize_vocabulary.py --previous .repro/candidates/min_freq_2/vocab.json --output vocab.json
python - <<'PYVERIFY'
from hashlib import sha256
from pathlib import Path

expected = "0ba48b692417992a94e4a4fbb53590536fb265d9512861f99e5bf77ce9418138"
actual = sha256(Path("vocab.json").read_bytes()).hexdigest()
if actual != expected:
    raise SystemExit(f"Unexpected vocabulary SHA-256 {actual}")
print(f"Verified vocab.json SHA-256 {actual}")
PYVERIFY
```

## Reproduce the experiment

Continue in the same activated environment after [building and verifying the vocabulary](#vocabulary-reconstruction-and-privacy). This rebuilds all three trained models from the original training split with the original deduplication policy, then verifies their SHA-256 fingerprints and compares evaluation and demo outputs with the archive. The validation-only selection rule and held-out test tracks use the frozen experimental configuration.

```sh
for model in unigram bigram trigram; do
  python -B "$model.py" --train data/ud-english-ewt-v2.15/en_ewt-ud-train.conllu --output "${model}_model.json"
done

python -B validate.py --results-dir .repro/results
python -B evaluate_test.py --validation-dir .repro/results --results-dir .repro/results --freeze
python -B evaluate_test.py --validation-dir .repro/results --results-dir .repro/results
python -B -m unittest discover -s tests -v
python -B generate_demo.py --output .repro/results/demo_predictions.csv
python -B verify_reproduction.py

python -B -m streamlit run app.py
```

Open [the local demo](http://127.0.0.1:8501). To inspect token IDs separately, run `python -B encode_input.py --text "I can't go." --vocab vocab.json`. Count fitting uses deterministic data and ID order and has no random training step. The explicit Python hash seed is for reproduction. Generated evaluation outputs go to `.repro/results/`. [Verification results and hashes](reports/reproducibility.md)

## Repository guide

| Path | Purpose |
| --- | --- |
| `download_data.py`, `conllu.py`, `preprocessing.py`, `finalize_vocabulary.py` | Pinned data download, parsing, filtering, and vocabulary |
| `unigram.py`, `bigram.py`, `trigram.py`, `conditional_model.py`, `model_support.py` | Sparse language models, ranking, and JSON I/O |
| `validate.py`, `evaluate_test.py`, `evaluation.py`, `analyze_errors.py` | Validation, held-out evaluation, and diagnostics |
| `encode_input.py`, `prediction.py`, `generate_demo.py`, `app.py` | Input encoding, predictions, and Streamlit UI |
| `results/`, `reports/`, `assets/`, `tests/` | Frozen configuration, results, analysis, screenshots, and verification |

## Scope and credits

The evidence is specific to one modest-sized treebank, one vocabulary, and add-alpha smoothing. Pooled UNK hits obscure exact word identity. Raw interactive tokenization approximates CoNLL-U, and teacher-forced test metrics measure prediction with true preceding tokens. The split checks can miss paraphrases and source variants. Larger corpora, interpolation, backoff, and Kneser–Ney smoothing are possible future comparisons. [Limitations](reports/limitations.md)

The student supplied the research objective, experimental constraints, approvals, and five original demo inputs. Codex assisted with implementation, debugging, planning, verification, and writing. The stage log distinguishes these contributions. [Changes and AI disclosure](changes.md) · [Submission checklist](reports/submission_checklist.md)

Data sources and terms appear in [DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md). The included [MIT text](LICENSE) is the proposed software license for release, pending confirmation by the copyright holder. See the [third-party notices](THIRD_PARTY_NOTICES.md) for dependency and font terms.
