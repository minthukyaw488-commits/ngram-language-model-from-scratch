"""Train and inspect a sparse trigram model with a fixed vocabulary."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median

from ngram_lm.conditional_model import SparseConditionalModel
from ngram_lm.model_support import DEFAULT_ALPHA, VOCAB_PATH
from ngram_lm.preprocessing import load_vocabulary, read_tokenized_sentences, read_unique_training_sentences


class TrigramLanguageModel(SparseConditionalModel):
    """Estimate next-token probabilities from a two-token history."""

    order = 3
    ngram_name = "trigram"

    @property
    def unique_trigram_count(self):
        return self.unique_ngram_count


def summarize_model(model):
    """Report context frequencies and check normalization using sparse counts."""
    frequencies = [model.context_count(context) for context in model.observed_contexts]
    histogram = dict(sorted(Counter(frequencies).items()))
    bins = (
        ("1", 1, 1), ("2", 2, 2), ("3–5", 3, 5), ("6–10", 6, 10),
        ("11–20", 11, 20), ("21–50", 21, 50), ("51–100", 51, 100),
        ("101+", 101, max(frequencies)),
    )
    grouped = {
        label: sum(count for frequency, count in histogram.items() if low <= frequency <= high)
        for label, low, high in bins
    }
    singletons = histogram.get(1, 0)
    return {
        "alpha": model.alpha,
        "training_targets": model.total_count,
        "unique_observed_trigrams": model.unique_trigram_count,
        "observed_two_token_contexts": len(frequencies),
        "prediction_vocabulary_size": model.prediction_vocabulary_size,
        "mean_context_frequency": mean(frequencies),
        "median_context_frequency": median(frequencies),
        "singleton_contexts": singletons,
        "singleton_context_percentage": 100 * singletons / len(frequencies),
        "context_frequency_bins": grouped,
        "exact_context_frequency_histogram": histogram,
        "max_observed_normalization_error": model.max_normalization_error(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, metavar="TRAIN_CONLLU")
    parser.add_argument("--vocab", type=Path, default=VOCAB_PATH)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--output", type=Path, required=True, metavar="MODEL_JSON")
    parser.add_argument("--keep-duplicates", action="store_true", help="Use the untouched official train split")
    args = parser.parse_args()

    read_sentences = read_tokenized_sentences if args.keep_duplicates else read_unique_training_sentences
    model = TrigramLanguageModel(load_vocabulary(args.vocab), args.alpha).fit(read_sentences(args.train))
    model.save(args.output)
    report = summarize_model(model)
    report["model_file_bytes"] = args.output.stat().st_size
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
