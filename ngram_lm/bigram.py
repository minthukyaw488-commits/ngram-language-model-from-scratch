"""Train and inspect a sparse bigram model with a fixed vocabulary."""

import argparse
import json
from pathlib import Path

from ngram_lm.conditional_model import SparseConditionalModel
from ngram_lm.model_support import DEFAULT_ALPHA, VOCAB_PATH
from ngram_lm.preprocessing import load_vocabulary, read_tokenized_sentences, read_unique_training_sentences


class BigramLanguageModel(SparseConditionalModel):
    """Estimate next-token probabilities given the immediately previous token."""

    order = 2
    ngram_name = "bigram"

    @property
    def unique_bigram_count(self):
        return self.unique_ngram_count

    def _context_ids(self, context):
        return super()._context_ids((context,))

    def _context_tokens(self, context_ids):
        return super()._context_tokens(context_ids)[0]


def summarize_model(model):
    """Check normalization across the observed contexts without a dense matrix."""
    return {
        "alpha": model.alpha,
        "training_targets": model.total_count,
        "unique_observed_bigrams": model.unique_bigram_count,
        "observed_contexts": len(model.observed_contexts),
        "prediction_vocabulary_size": model.prediction_vocabulary_size,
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
    model = BigramLanguageModel(load_vocabulary(args.vocab), args.alpha).fit(read_sentences(args.train))
    model.save(args.output)
    report = summarize_model(model)
    report["model_file_bytes"] = args.output.stat().st_size
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
