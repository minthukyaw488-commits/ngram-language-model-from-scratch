"""Local Streamlit explorer for the frozen n-gram models."""

from html import escape

import streamlit as st

from ngram_lm.experiment import APPROVED_ALPHA
from ngram_lm.paths import PROJECT_DIR as ROOT
from ngram_lm.prediction import DEMO_PREFIXES, Predictor, read_primary_benchmark
from ngram_lm.preprocessing import BOS_TOKEN, EOS_TOKEN, UNKNOWN_TOKEN


OWN_PREFIX = "Write your own"
MODE_EXPLANATIONS = {
    "Unigram": "Ranks by token counts across training.",
    "Bigram": "Uses the immediately preceding token.",
    "Trigram": "Uses the two preceding tokens.",
}


@st.cache_resource(show_spinner="Loading frozen counts…")
def load_demo():
    """Keep immutable prediction resources across widget reruns."""
    return Predictor.load(ROOT), read_primary_benchmark(ROOT)


def load_example():
    choice = st.session_state.example
    if choice != OWN_PREFIX:
        st.session_state.prefix = choice


def edit_prefix():
    st.session_state.example = OWN_PREFIX


def token_chip(token):
    style = {UNKNOWN_TOKEN: " unk", EOS_TOKEN: " eos", BOS_TOKEN: " bos"}.get(token, "")
    return f'<span class="token-chip{style}">{escape(token)}</span>'


def token_chips(tokens, empty="Empty prefix"):
    return " ".join(map(token_chip, tokens)) if tokens else f'<span class="muted">{escape(empty)}</span>'


def model_panel(model):
    warning = (
        '<div class="context-unseen" role="status">Unseen context · all token probabilities tie.</div>'
        if model.unseen_context else ""
    )
    rows = []
    for rank, candidate in enumerate(model.candidates, 1):
        percentage = candidate.probability * 100
        rows.append(
            f'<tr><td class="rank">{rank}</td><td>{token_chip(candidate.token)}</td>'
            f'<td class="numeric">{percentage:.4f}%</td>'
            f'<td class="numeric count">{candidate.context_target_count:,}</td></tr>'
        )
    return (
        f'<section class="model-panel {model.model.lower()}" aria-label="{model.model} predictions">'
        f'<h3>{model.model}</h3><p class="model-note">{MODE_EXPLANATIONS[model.model]}</p>'
        '<dl class="context-stats"><dt>Context</dt>'
        f'<dd>{token_chips(model.context, "Global")}</dd>'
        f'<dt>Training context count</dt><dd class="numeric">{model.context_frequency:,}</dd></dl>'
        f'<div class="context-status">{warning}</div>'
        '<table class="prediction-table"><thead><tr><th scope="col">Rank</th><th scope="col">Token</th>'
        '<th scope="col">Probability</th><th scope="col">Count</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></section>'
    )


def benchmark_panel(rows):
    targets = int(rows[0]["targets"])
    cells = "".join(
        f'<tr><th scope="row">{escape(row["model"])}</th>'
        f'<td>{float(row["perplexity"]):,.2f}</td><td>{float(row["top1_accuracy"]):.2%}</td>'
        f'<td>{float(row["top5_accuracy"]):.2%}</td></tr>'
        for row in rows
    )
    return (
        '<section class="benchmark-panel" aria-label="Frozen test results">'
        '<div><h2>Frozen test results</h2>'
        f'<p>{targets:,} primary test targets scored with official CoNLL-U tokens and teacher forcing.</p>'
        '</div><table class="benchmark-table"><thead><tr><th scope="col">Model</th>'
        '<th scope="col">Perplexity ↓</th><th scope="col">Top-1 ↑</th><th scope="col">Top-5 ↑</th>'
        f'</tr></thead><tbody>{cells}</tbody></table></section>'
    )


def main():
    st.set_page_config(page_title="N-gram Language Model Explorer", layout="wide")
    st.html(f'<style>{(ROOT / "assets" / "demo_theme.css").read_text(encoding="utf-8")}</style>')
    st.title("N-gram Language Model Explorer")
    st.markdown('<p class="intro">Compare next-token predictions from three frozen models.</p>', unsafe_allow_html=True)
    try:
        predictor, benchmark = load_demo()
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Unable to load the frozen demo files. {error}")
        st.stop()

    if "prefix" not in st.session_state:
        st.session_state.prefix = DEMO_PREFIXES[0]
    left, right = st.columns((1.1, 1), gap="medium")
    with left:
        mode = st.radio("Input mode", ("Raw English", "Explicit tokens"), horizontal=True, key="input_mode")
    with right:
        st.selectbox("Try an example", (OWN_PREFIX, *DEMO_PREFIXES), index=1, key="example", on_change=load_example)
    text = st.text_area("Sentence prefix", key="prefix", height=80,
                        placeholder="Enter an English sentence prefix", on_change=edit_prefix)
    if mode == "Explicit tokens":
        st.caption("Separate tokens with spaces, including punctuation. For example, enter `I ca n't`.")
    st.caption("Prediction uses the final line. Start a new line for a new sentence. Punctuation on a line stays in context.")
    st.html('<aside class="tokenizer-note"><strong>Raw-text tokenizer limitation.</strong> '
            'It matched 81.96% of official validation sentences exactly. The benchmark used official CoNLL-U '
            'tokens. Raw-text autocomplete performance remains unmeasured by that benchmark.</aside>')

    try:
        result = predictor.predict(text, mode="raw" if mode == "Raw English" else "explicit")
    except ValueError as error:
        st.error(str(error))
    else:
        st.html(
            '<dl class="token-panel"><dt>Tokenized input</dt>'
            f'<dd>{token_chips(result.tokens)}</dd><dt>Vocabulary-mapped input</dt>'
            f'<dd>{token_chips(result.mapped_tokens)}</dd></dl>'
        )
        st.html('<div class="prediction-heading"><h2>Next-token predictions</h2>'
                f'<span>Add-alpha · α = {APPROVED_ALPHA:g}</span></div>')
        for column, model in zip(st.columns(3, gap="medium"), result.predictions, strict=True):
            with column:
                st.html(model_panel(model))
        st.caption("`<UNK>` pools words outside the vocabulary. `<EOS>` ends a sentence. `<BOS>` pads context only.")

    st.html(benchmark_panel(benchmark))


if __name__ == "__main__":
    main()
