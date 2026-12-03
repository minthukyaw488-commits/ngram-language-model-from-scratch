"""Train and inspect a unigram model with a fixed vocabulary."""

import argparse
from collections import Counter
import json
from math import fsum
from pathlib import Path

from ngram_lm.model_support import DEFAULT_ALPHA, VOCAB_PATH, read_model_json, validate_configuration, write_model_json
from ngram_lm.preprocessing import (
    BOS_ID,
    EOS_TOKEN,
    UNKNOWN_TOKEN,
    UNK_ID,
    encode_words,
    load_vocabulary,
    prediction_events,
    read_tokenized_sentences,
    read_unique_training_sentences,
)


class UnigramLanguageModel:
    """Estimate the next-token distribution from corpus-wide target counts."""

    def __init__(self, token_to_id, alpha=DEFAULT_ALPHA):
        self._id_to_token, self._alpha = validate_configuration(token_to_id, alpha)
        self._token_to_id = dict(token_to_id)
        self._prediction_ids = tuple(token_id for token_id in range(len(token_to_id)) if token_id != BOS_ID)
        self._counts = Counter()
        self._total_count = 0

    @property
    def alpha(self):
        return self._alpha

    @property
    def total_count(self):
        return self._total_count

    @property
    def prediction_vocabulary_size(self):
        return len(self._prediction_ids)

    def fit(self, sentences):
        """Count one target for each word and one end marker per sentence."""
        counts = Counter()
        for words in sentences:
            word_ids = encode_words(words, self._token_to_id)
            counts.update(target for _, target in prediction_events(word_ids, order=1))
        if not counts:
            raise ValueError("Provide at least one training sentence")
        self._counts = counts
        self._total_count = counts.total()
        return self

    def count(self, token):
        """Return the training count of a token, using UNK for unseen forms."""
        return self._counts[self._token_to_id.get(token, UNK_ID)]

    def probability(self, token, *, smoothed=True):
        """Return the token's probability with add-alpha smoothing or raw counts."""
        if self.total_count == 0:
            raise ValueError("Fit the model before computing probabilities")
        token_id = self._token_to_id.get(token, UNK_ID)
        if token_id == BOS_ID:
            return 0.0
        count = self._counts[token_id]
        if not smoothed:
            return count / self.total_count
        denominator = self.total_count + self.alpha * self.prediction_vocabulary_size
        return (count + self.alpha) / denominator

    def distribution(self, *, smoothed=True):
        """Return one probability per prediction token."""
        return {
            self._id_to_token[token_id]: self.probability(
                self._id_to_token[token_id], smoothed=smoothed
            )
            for token_id in self._prediction_ids
        }

    def top_k(self, k, *, smoothed=True):
        """Return up to k (token, probability) pairs, breaking ties by token ID."""
        if type(k) is not int or k < 0:
            raise ValueError("k must be a nonnegative integer")
        ranked = sorted(
            self._prediction_ids, key=lambda token_id: (-self._counts[token_id], token_id)
        )
        return [
            (token, self.probability(token, smoothed=smoothed))
            for token in (self._id_to_token[token_id] for token_id in ranked[:k])
        ]

    def save(self, path):
        """Save the vocabulary, smoothing coefficient, and counts as JSON."""
        if self.total_count == 0:
            raise ValueError("Fit the model before saving")
        data = {
            "format_version": 1,
            "alpha": self.alpha,
            "id_to_token": self._id_to_token,
            "counts_by_id": [self._counts[token_id] for token_id in range(len(self._id_to_token))],
        }
        write_model_json(path, data)

    @classmethod
    def load(cls, path):
        """Restore a trained distribution from a saved JSON model."""
        data, token_to_id = read_model_json(path)
        counts = data.get("counts_by_id")
        model = cls(token_to_id, data.get("alpha"))
        if not isinstance(counts, list) or len(counts) != len(token_to_id):
            raise ValueError("The model must store one count per vocabulary ID")
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError("Model counts must be nonnegative integers")
        if counts[BOS_ID] != 0 or sum(counts) == 0:
            raise ValueError("Model counts must contain targets and omit BOS")
        model._counts = Counter({token_id: count for token_id, count in enumerate(counts) if count})
        model._total_count = model._counts.total()
        return model


def summarize_model(model):
    """Show observed frequencies and verify the mass of both distributions."""
    return {
        "alpha": model.alpha,
        "training_targets": model.total_count,
        "prediction_vocabulary_size": model.prediction_vocabulary_size,
        "total_unsmoothed_probability": fsum(model.distribution(smoothed=False).values()),
        "total_smoothed_probability": fsum(model.distribution().values()),
        "most_frequent_tokens": [
            {"token": token, "count": model.count(token)} for token, _ in model.top_k(20)
        ],
        "special_tokens": {
            token: {
                "count": model.count(token),
                "unsmoothed_probability": model.probability(token, smoothed=False),
                "smoothed_probability": model.probability(token),
            }
            for token in (UNKNOWN_TOKEN, EOS_TOKEN)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, metavar="TRAIN_CONLLU")
    parser.add_argument("--vocab", type=Path, default=VOCAB_PATH)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--output", type=Path, required=True, metavar="MODEL_JSON")
    parser.add_argument(
        "--keep-duplicates", action="store_true", help="Use the untouched official train split"
    )
    args = parser.parse_args()

    read_sentences = read_tokenized_sentences if args.keep_duplicates else read_unique_training_sentences
    model = UnigramLanguageModel(load_vocabulary(args.vocab), args.alpha)
    model.fit(read_sentences(args.train))
    model.save(args.output)
    report = summarize_model(model)
    report["training_policy"] = "official_all_records" if args.keep_duplicates else "deduplicated_train"
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
