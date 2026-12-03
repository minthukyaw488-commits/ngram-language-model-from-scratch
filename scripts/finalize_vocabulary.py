"""Build the shared vocabulary from deduplicated training data only."""

import argparse
from collections import Counter
from itertools import chain
import json
from pathlib import Path

from ngram_lm.paths import PROJECT_DIR
from ngram_lm.preprocessing import (
    BOS_TOKEN,
    DATA_DIR,
    EOS_TOKEN,
    UNKNOWN_TOKEN,
    build_vocabulary,
    load_vocabulary,
    read_nonoverlapping_evaluation_sentences,
    read_tokenized_sentences,
    read_unique_training_sentences,
    save_vocabulary,
)


MIN_FREQ = 2
PREVIOUS_VOCAB = PROJECT_DIR / "vocab_candidates" / "min_freq_2" / "vocab.json"


def vocabulary_statistics(vocabulary, train_counts, validation_counts):
    """Compare candidates against the same lexical counts and EOS policy."""
    train_unknowns = sum(count for token, count in train_counts.items() if token not in vocabulary)
    observed = (vocabulary & train_counts.keys()) | {EOS_TOKEN}
    if train_unknowns:
        observed.add(UNKNOWN_TOKEN)
    validation = {}
    for name, counts in validation_counts.items():
        total = counts.total()
        unknowns = sum(count for token, count in counts.items() if token not in vocabulary)
        validation[name] = {
            "tokens": total,
            "unknown_tokens": unknowns,
            "unknown_token_rate": unknowns / total if total else None,
        }
    return {
        "saved_vocabulary_size": len(vocabulary),
        "prediction_vocabulary_size": len(vocabulary) - 1,
        "training_unknown_tokens": train_unknowns,
        "zero_count_prediction_tokens": sorted(vocabulary - observed - {BOS_TOKEN}),
        "validation": validation,
    }


def finalize_vocabulary(data_dir, previous_path, output_path):
    """Freeze the training vocabulary before loading any validation records."""
    train = list(read_unique_training_sentences(data_dir / "en_ewt-ud-train.conllu"))
    canonical = build_vocabulary(train, MIN_FREQ)
    previous = set(load_vocabulary(previous_path))
    official_dev = list(read_tokenized_sentences(data_dir / "en_ewt-ud-dev.conllu"))
    primary_dev = list(read_nonoverlapping_evaluation_sentences(data_dir, "dev"))
    train_counts = Counter(chain.from_iterable(train))
    validation_counts = {
        "official": Counter(chain.from_iterable(official_dev)),
        "nonoverlapping": Counter(chain.from_iterable(primary_dev)),
    }
    save_vocabulary(output_path, canonical, MIN_FREQ)
    return {
        "min_freq": MIN_FREQ,
        "training_sentences": len(train),
        "training_word_tokens": train_counts.total(),
        "training_targets": train_counts.total() + len(train),
        "official_validation_sentences": len(official_dev),
        "nonoverlapping_validation_sentences": len(primary_dev),
        "previous": vocabulary_statistics(previous, train_counts, validation_counts),
        "canonical": vocabulary_statistics(canonical, train_counts, validation_counts),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--previous", type=Path, default=PREVIOUS_VOCAB)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = finalize_vocabulary(args.data_dir, args.previous, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
