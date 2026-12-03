# N-gram Language Model Explorer

## Install and launch

Complete the [README training steps](../README.md#reproduce-the-experiment) once before launching. Run these commands from the repository root with Python 3.12. The `.venv-demo` environment keeps the frontend dependency separate from the analysis tools. Streamlit 1.51.0 is pinned in `requirements-demo.txt`. The prediction, ranking, and CSV code uses Python's standard library and the existing project modules.

```sh
python3.12 -m venv .venv-demo
.venv-demo/bin/python -m pip install -r requirements-demo.txt
.venv-demo/bin/python -B -m streamlit run app.py
```

Open `http://127.0.0.1:8501`. The repository's `.streamlit/config.toml` binds the demo to the loopback interface and disables Streamlit usage statistics. Stop the local server with `Ctrl+C` in its terminal. [Streamlit configuration](https://docs.streamlit.io/develop/api-reference/configuration/config.toml)

The app reads `vocab.json`, `unigram_model.json`, `bigram_model.json`, `trigram_model.json`, `results/final_test_config.json`, `results/final_test_fingerprints.json`, and the archived `results/test_primary.csv`. Use the verified artifacts from the completed experiment.

## Public demo

Run `python -B -m streamlit run app_public.py` from the repository root after installing the demo requirements. Choose one of five screened examples. This entry point reads the archived [example predictions](../results/demo_predictions.csv) and [primary test scores](../results/test_primary.csv).

## Input and special tokens

- **Raw English** uses the existing case-sensitive raw tokenizer. It matched 81.96% of the official validation sentences exactly. The frozen benchmark uses official CoNLL-U tokens and teacher forcing. Raw-text autocomplete performance remains unmeasured by that benchmark.
- **Explicit tokens** uses the supplied whitespace-delimited tokens exactly. Separate punctuation and contraction parts, such as `I ca n't` or `Hello , world !`. The Python `predict_tokens()` method also accepts a sequence of strings directly.
- **Sentence boundaries.** Use one sentence prefix per line. Prediction uses only the final line. If the final line is empty, the app uses a new sentence-start context. Punctuation in a line stays among the tokens. This applies to both input modes.
- **Special tokens.** UNK pools words outside the vocabulary. The original input remains visible and the mapped row shows the pooled class. EOS is a prediction that the sentence could end. BOS is inserted as context padding when needed. The prediction panels display the original top five, including special tokens and punctuation, as read-only suggestions.

## Architecture and scoring flow

[`app.py`](../app.py) launches the [local view](../ngram_lm/demo/local.py), which renders the input controls, token views, three model comparisons, and archived benchmark. Its `load_demo()` function uses `st.cache_resource` to keep the read-only model objects across widget reruns. [The stylesheet](../assets/demo_theme.css) handles presentation and the layout adapts to the available width. [Streamlit resource caching](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource)

[`ngram_lm/prediction.py`](../ngram_lm/prediction.py) verifies the final configuration, vocabulary, and model fingerprints before it loads the count tables. It picks the active line, tokenizes it or reads exact tokens, and calls the original encoder for the frozen vocabulary mapping. Unigram uses the global count. Bigram uses the last mapped token, and Trigram uses the last two. Missing history positions use BOS. EOS is available as a candidate and the current input history contains only prefix tokens and applicable BOS padding.

The model API provides its count-based top-k ranking, including deterministic ascending-ID ties. The JSON artifacts store the original alpha metadata from training, while the demo scores their unchanged counts using the final approved `alpha = 0.01`. For the candidate count `c(h,w)` and context count `c(h)`, the displayed probability is `(c(h,w) + 0.01) / (c(h) + 0.01 × 9,641)`. On an unseen context, this becomes `1 / 9,641` for every legal candidate, so the panel identifies an ID-ordered uniform tie. The candidate table's `Count` column gives `c(h,w)`.

## Classroom demonstration

1. Start in **Raw English** and use **Try an example** to load `I want to learn`, `The doctor is`, `She is going to`, `My university has`, and `Neuroprosthetics can` in that order. Compare the token rows, model histories, training counts, and top-five predictions. [Actual examples and interpretations](demo_examples.md) · [Full-precision CSV](../results/demo_predictions.csv)
2. Use `My university has` to demonstrate the unseen-context warning. Use `Neuroprosthetics can` to show how the typed prefix and its mapped representation differ.
3. Compare raw `I can't` with explicit `I ca n't` to demonstrate reusable token boundaries. Enter an empty prefix or a trailing newline to see sentence-start padding. When typing in the text box, use its displayed keyboard shortcut to apply the edit.

The five inputs demonstrate predictions qualitatively. The separate frozen benchmark panel reads previously scored teacher-forced metrics. [Primary test archive](../results/test_primary.csv)

## Reproduce and verify

```sh
.venv-demo/bin/python -B -m scripts.generate_demo --output .repro/results/demo_predictions.csv
.venv-demo/bin/python -B -m unittest discover -s tests -v
```

[The demo export script](../scripts/generate_demo.py) calls the same prediction interface and writes one row per example and model to the local replay directory. The tests check prefix handling, counts, rankings and probabilities, the frozen inputs, and the Streamlit input controls using AppTest. [Streamlit app testing](https://docs.streamlit.io/develop/api-reference/app-testing)
