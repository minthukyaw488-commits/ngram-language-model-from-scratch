"""Explore the archived predictions from five screened examples."""

from csv import DictReader
from json import loads
from pathlib import Path

import streamlit as st


RESULTS = Path(__file__).resolve().parent / "results"


def read_rows(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as source:
        return list(DictReader(source))


def render_predictions(row):
    context = loads(row["model_context"])
    history = " ".join(context) if context else "Global counts"
    candidates = loads(row["top5_predictions"])

    with st.container(border=True):
        st.subheader(row["model"])
        st.caption(f"Context · {history}")
        st.caption(f"Training context count · {int(row['context_frequency']):,}")
        if row["unseen_context"] == "True":
            st.info("Unseen context. All candidate probabilities tie.")
        st.dataframe({
            "Rank": list(range(1, len(candidates) + 1)),
            "Token": [item["token"] for item in candidates],
            "Probability": [f"{item['probability']:.4%}" for item in candidates],
            "Count": [item["context_target_count"] for item in candidates],
        }, hide_index=True)


def main():
    st.set_page_config(page_title="N-gram Language Model Explorer", layout="wide")
    st.title("N-gram Language Model Explorer")
    st.write("Compare the five highest-ranked next tokens from three count-based models.")

    rows = read_rows("demo_predictions.csv")
    options = tuple(dict.fromkeys(row["original_text"] for row in rows))
    prefix = st.selectbox("Choose an example prefix", options)
    selected = [row for row in rows if row["original_text"] == prefix]

    left, right = st.columns(2)
    with left:
        st.caption("Tokenized input")
        st.code(" ".join(loads(selected[0]["tokenized_input"])), language=None)
    with right:
        st.caption("Vocabulary mapping")
        st.code(" ".join(loads(selected[0]["mapped_tokens"])), language=None)

    st.header("Next-token predictions")
    st.caption("Archived predictions · add-alpha smoothing · α = 0.01")
    for column, row in zip(st.columns(3), selected, strict=True):
        with column:
            render_predictions(row)
    st.caption("`<UNK>` groups out-of-vocabulary words. `<EOS>` marks the end of a sentence.")

    benchmark = read_rows("test_primary.csv")
    st.header("Held-out test results")
    st.caption(f"{int(benchmark[0]['targets']):,} primary test targets from UD English EWT v2.15.")
    st.table({
        "Model": [row["model"] for row in benchmark],
        "Perplexity": [f"{float(row['perplexity']):,.2f}" for row in benchmark],
        "Top-1 accuracy": [f"{float(row['top1_accuracy']):.2%}" for row in benchmark],
        "Top-5 accuracy": [f"{float(row['top5_accuracy']):.2%}" for row in benchmark],
    })
    st.markdown(
        "[Source project and full local demo]"
        "(https://github.com/minthukyaw488-commits/ngram-language-model-from-scratch) · "
        "[Dataset attribution]"
        "(https://github.com/minthukyaw488-commits/ngram-language-model-from-scratch/blob/main/DATA_ATTRIBUTION.md)"
    )


if __name__ == "__main__":
    main()
