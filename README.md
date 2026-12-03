# N-gram Language Modeling from Scratch

[![Python 3.12](https://img.shields.io/badge/Python-3.12-356A99?style=flat-square)](#vocabulary-reconstruction-and-privacy)
[![UD English EWT v2.15](https://img.shields.io/badge/UD_English_EWT-v2.15-287D72?style=flat-square)](DATA_ATTRIBUTION.md)
[![64 unit tests passed](https://img.shields.io/badge/Unit_tests-64_passed-348456?style=flat-square)](reports/reproducibility.md#repository-layout-verification)

An undergraduate NLP experiment on next-word prediction. Three count-based models share the same training data, vocabulary, and scoring rules. The experiment varies how many preceding tokens each model can use.

[Interactive demo](#interactive-demo) · [Results](#results) · [Dataset and methods](#dataset-and-methods) · [Build the vocabulary](#vocabulary-reconstruction-and-privacy) · [Reproduce the experiment](#reproduce-the-experiment) · [Repository layout](#repository-layout) · [Contributing](CONTRIBUTING.md)

## Interactive demo

The public demo lets you select from five examples and uses the archived predictions. Launch it with `python -B -m streamlit run app_public.py` after installing the requirements. [Demo guide](reports/demo_setup.md#public-demo)

In the local app, enter a sentence prefix such as `I want to learn` to compare the top five predictions from all three models. The app displays the tokenized prefix, mapped vocabulary tokens, context counts, and candidate probabilities.

![Local Streamlit demo showing Unigram, Bigram, and Trigram predictions for I want to learn](assets/demo-readme.png)

Create the local artifacts using the [vocabulary setup](#vocabulary-reconstruction-and-privacy) and [three model build commands](#reproduce-the-experiment). Then launch the app with `python -B -m streamlit run app.py`. [Open the local demo](http://127.0.0.1:8501) · [Mobile screenshot](assets/demo_mobile.png) · [Five demonstration inputs](reports/demo_examples.md) · [Demo guide](reports/demo_setup.md)

## Results

Bigram achieved the lowest primary test perplexity at **303.47**, a **24.41% reduction** from the Unigram baseline. All three models scored the same 26,450 held-out targets with shared add-alpha smoothing at **α = 0.01**, selected on validation.

![Primary test perplexity on 26,450 held-out targets. Unigram 401.47, Bigram 303.47, Trigram 1,483.65. Lower is better.](results/figures/06_test_primary_perplexity.png)

| Model | Previous tokens | Validation PPL | Primary test PPL ↓ | Test top-1 ↑ | Test top-5 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unigram | 0 | 422.45 | 401.47 | 7.18% | 28.57% |
| **Bigram** | **1** | **321.65** | **303.47** | **19.42%** | **40.04%** |
| Trigram | 2 | 1,565.96 | 1,483.65 | 17.53% | 32.53% |

Lower perplexity indicates higher average probability on the reference targets. Accuracy uses the vocabulary-mapped targets. The Trigram encountered unseen two-token contexts on 26.50% of test targets, and 66,169 of its 89,746 training contexts occurred once. These observations describe sparsity in this experiment. [Full comparison CSV](results/final_model_comparison.csv) · [Perplexity figure](results/figures/06_test_primary_perplexity.png) · [Experimental analysis](reports/experimental_analysis.md)

The secondary comparison used the same models on all 27,171 official test targets. Perplexity was 395.69 for Unigram, 296.58 for Bigram, and 1,422.31 for Trigram on that separate target set. [Official-test results](results/test_official.csv)

## Dataset and methods

![Workflow from UD English EWT v2.15 through the deduplicated training vocabulary, the three count models, and validation and held-out evaluation.](assets/dataset-methods.png)

*Workflow illustration generated with Gemini. Vocabulary counts use the deduplicated training split. Validation selects α, and the held-out test scores the models.*

- **Tokenization.** The CoNLL-U reader keeps case and punctuation from integer-ID `FORM` rows. It skips range rows and decimal empty nodes. Training retains the first exact copy of each token sequence. Primary evaluation screens for repeats and cross-split matches using known document IDs, exact token sequences, and normalized text before UNK mapping. The primary train, validation, and test sets contain 11,712, 1,870, and 1,898 sentences, respectively. [Data attribution](DATA_ATTRIBUTION.md) · [CoNLL-U format](https://universaldependencies.org/format.html)
- **Vocabulary.** IDs 0, 1, and 2 represent `<UNK>`, `<BOS>`, and `<EOS>`. Remaining IDs follow Unicode sort order. Each sentence adds one EOS target. BOS provides left context, and the prediction vocabulary excludes it. Primary validation has 2,731 unknowns among 24,807 lexical tokens (11.01%).
- **Modeling.** Unigram counts tokens globally. Bigram and Trigram use sparse successor counts for one- and two-token histories. The smoothed probability is **(c(h, w) + α) / (c(h) + αV)** for history *h*, target *w*, and prediction vocabulary size *V*. A zero-count history with positive alpha yields a uniform distribution. Probability ties use ascending token ID. [N-gram background](https://web.stanford.edu/~jurafsky/slp3/3.pdf)
- **Evaluation.** Teacher forcing provides the observed history. Perplexity is the exponential of the mean negative log probability of the reference tokens. The validation rule minimized equally weighted mean negative log likelihood across orders for α in {0.0001, 0.001, 0.01, 0.1, 1}. [Validation sweep](results/validation_sweep.csv) · [Sensitivity figure](results/figures/02_smoothing_sensitivity.png)

<details>
<summary>Token-to-ID examples</summary>

| Input | Tokens | Target IDs including EOS |
| --- | --- | --- |
| `I can't go.` | `I ca n't go .` | `1532 3972 6931 5689 51 2` |
| `The quokka danced.` | `The quokka danced .` | `2889 0 0 51 2` |
| `Well-known dogs bark.` | `Well - known dogs bark .` | `3109 44 6377 4907 0 51 2` |

</details>

## Vocabulary Reconstruction and Privacy

Use Python 3.12 and internet access to install dependencies and download the pinned UD English EWT v2.15 release. The public repository omits `vocab.json` and generated model JSONs because they contain historical contact tokens from the corpus. The local build uses only deduplicated training data for token counts, keeps tokens with `min_freq = 2`, and assigns IDs deterministically. It produces **9,642 saved entries** and **9,641 prediction entries**, preserving the original token IDs. The SHA-256 check below verifies the exact bytes. [Privacy audit](reports/privacy_audit.md)

**Expected SHA-256** `0ba48b692417992a94e4a4fbb53590536fb265d9512861f99e5bf77ce9418138`

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --no-cache-dir -r requirements.txt
python -m pip check
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1

python -B -m scripts.download_data
mkdir -p .repro/results
python -B -m scripts.audit_dataset > .repro/dataset_audit.json
cmp .repro/dataset_audit.json results/dataset_audit.json
python -B -m ngram_lm.preprocessing --write-candidates .repro/candidates
python -B -m scripts.finalize_vocabulary --previous .repro/candidates/min_freq_2/vocab.json --output vocab.json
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

Keep the same activated environment and run from the repository root. These commands rebuild the three models, replay validation and both test tracks, run the tests, and check the frozen fingerprints and reproduced outputs against the archive.

```sh
for model in unigram bigram trigram; do
  python -B -m "ngram_lm.$model" --train data/ud-english-ewt-v2.15/en_ewt-ud-train.conllu --output "${model}_model.json"
done

python -B -m scripts.validate --results-dir .repro/results
python -B -m scripts.evaluate_test --validation-dir .repro/results --results-dir .repro/results --freeze
python -B -m scripts.evaluate_test --validation-dir .repro/results --results-dir .repro/results
python -B -m unittest discover -s tests -v
python -B -m scripts.generate_demo --output .repro/results/demo_predictions.csv
python -B -m scripts.verify_reproduction

python -B -m streamlit run app.py
```

The replay writes to `.repro/results/`. Start from a fresh checkout if this directory contains a lock from the previous layout. The verifier checks the frozen inputs and archived scores and matches the replay source hashes to the current code. [Verified commands and hashes](reports/reproducibility.md)

## Repository layout

| Location | What to look for |
| --- | --- |
| [`app.py`](app.py), [`app_public.py`](app_public.py) | Local and public Streamlit entry points |
| [`ngram_lm/`](ngram_lm/) | Preprocessing, count models, evaluation, and prediction |
| [`ngram_lm/demo/`](ngram_lm/demo/) | Streamlit views for local input and public examples |
| [`scripts/`](scripts/) | Data download, vocabulary build, scoring, error analysis, plots, and verification |
| [`tests/`](tests/) | Probability, preprocessing, evaluation, and app tests |
| [`results/`](results/) | Archived data audit, frozen configuration, metrics, and figures |
| [`reports/`](reports/) | Analysis, examples, privacy review, and reproduction record |
| [`assets/`](assets/) | README visuals, screenshots, and the local demo stylesheet |
| [`licenses/`](licenses/) | Third-party license texts |

## Limitations and credits

The comparison uses one treebank and add-alpha smoothing. UNK pooling loses exact word identity. Raw interactive tokenization approximates CoNLL-U, and teacher-forced scoring supplies the true preceding tokens. The overlap checks can miss paraphrases and source variants. [Limitations](reports/limitations.md) · [Ten held-out error cases](reports/error_analysis.md)

I supplied the objective, experimental constraints, approvals, and five demonstration inputs. Codex assisted with implementation, debugging, planning, verification, and documentation. To protect privacy, I chose not to publish the original vocabulary file. Instead, I provide a deterministic reconstruction procedure with SHA-256 verification to reproduce the exact vocabulary locally. [Change log and AI disclosure](changes.md) · [Submission checklist](reports/submission_checklist.md)

The project uses **UD English EWT v2.15**. Its annotation and database rights are CC BY-SA 4.0. See the attribution file for the underlying text terms and citation. The project software’s proposed MIT license is pending rights-holder confirmation. [Dataset and citation](DATA_ATTRIBUTION.md) · [Software license proposal](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
