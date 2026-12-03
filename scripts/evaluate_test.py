"""Lock the approved configuration, then evaluate the frozen models on test."""

import argparse
from collections import Counter
import csv
import json
from math import fsum
from pathlib import Path

from ngram_lm.evaluation import collect_evaluation
from ngram_lm.experiment import (
    APPROVED_ALPHA, CONFIG_NAME, FINGERPRINT_NAME, MODELS, PRIMARY_TRACK, file_hash, fingerprints, read_json,
)
from ngram_lm.model_support import read_model_json, write_model_json
from ngram_lm.paths import PROJECT_DIR, REPLAY_RESULTS
from ngram_lm.preprocessing import DATA_DIR, load_vocabulary, read_nonoverlapping_evaluation_sentences, read_tokenized_sentences
from scripts.validate import GROUP_METRICS, write_csv


OFFICIAL_TRACK = "secondary_full_official_test_same_frozen_models"
CODE_FILES = (
    "ngram_lm/__init__.py",
    "ngram_lm/bigram.py",
    "ngram_lm/conditional_model.py",
    "ngram_lm/conllu.py",
    "ngram_lm/evaluation.py",
    "ngram_lm/experiment.py",
    "ngram_lm/model_support.py",
    "ngram_lm/paths.py",
    "ngram_lm/preprocessing.py",
    "ngram_lm/trigram.py",
    "ngram_lm/unigram.py",
    "scripts/__init__.py",
    "scripts/evaluate_test.py",
    "scripts/validate.py",
)
VALIDATION_FILES = ("validation_summary.json", "validation_sweep.csv")


def freeze_configuration(data_dir, model_dir, validation_dir, results_dir):
    """Reproduce selection from validation and lock artifacts without opening test."""
    validation = read_json(validation_dir / VALIDATION_FILES[0])
    with (validation_dir / VALIDATION_FILES[1]).open(encoding="utf-8", newline="") as source:
        sweep = list(csv.DictReader(source))
    model_names = {name for name, _ in MODELS}
    losses_by_alpha = {}
    for row in sweep:
        alpha = float(row["alpha"])
        losses = losses_by_alpha.setdefault(alpha, {})
        if row["model"] in losses or int(row["targets"]) != 26677:
            raise ValueError("Invalid validation sweep record")
        losses[row["model"]] = float(row["mean_nll"])
    if (
        validation["split"] != "primary non-overlapping validation"
        or set(losses_by_alpha) != {0.0001, 0.001, 0.01, 0.1, 1.0}
        or any(losses.keys() != model_names for losses in losses_by_alpha.values())
    ):
        raise ValueError("Expected the complete Stage 6 primary validation sweep")
    means = {alpha: fsum(losses.values()) / len(MODELS) for alpha, losses in losses_by_alpha.items()}
    selected = min(means, key=lambda alpha: (means[alpha], alpha))
    if selected != APPROVED_ALPHA or validation["selected_shared_alpha"] != APPROVED_ALPHA:
        raise ValueError("Validation selection does not match the approved shared alpha")

    models = fingerprints(model_dir, validation["model_input_sha256"])
    data = fingerprints(data_dir, validation["data_input_sha256"])
    if models != validation["model_input_sha256"] or data != validation["data_input_sha256"]:
        raise ValueError("Frozen model or train/validation data differs from Stage 6")
    config = {
        "dataset": "UD English EWT v2.15",
        "models": [name for name, _ in MODELS],
        "training_policy": "deduplicated primary training for both test tracks",
        "training_sentences": 11712,
        "training_targets": 210868,
        "saved_vocabulary_size": 9642,
        "prediction_vocabulary_size": 9641,
        "min_freq": 2,
        "shared_alpha": selected,
        "selection_source": validation["split"],
        "selection_rule": "minimum equally weighted mean validation NLL across orders, then smaller alpha",
        "selection_mean_nll": means[selected],
        "smoothing": "add-alpha",
        "evaluation": "teacher forcing",
        "primary_metric": "perplexity",
        "tokenization": "CoNLL-U integer-ID FORM",
        "boundaries": "one EOS target per sentence; BOS used only for context padding",
        "top_k_ties": "ascending token ID",
        "primary_test_policy": "Stage 4 non-overlap filter against all official train/dev and earlier test records",
        "secondary_test_policy": "all official test records, same frozen primary-trained models",
        "filter_accounting_order": [
            "earlier source document ID", "earlier exact token sequence", "earlier normalized text",
            "within-test exact token sequence", "within-test normalized text",
        ],
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    config_path = results_dir / CONFIG_NAME
    write_lock(config_path, config)
    manifest = {
        "configuration_sha256": file_hash(config_path),
        "model_input_sha256": models,
        "train_dev_sha256": data,
        "validation_result_sha256": fingerprints(validation_dir, VALIDATION_FILES),
        "evaluation_code_sha256": fingerprints(PROJECT_DIR, CODE_FILES),
    }
    write_lock(results_dir / FINGERPRINT_NAME, manifest)
    return config


def write_lock(path, data):
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f"Existing pre-test lock differs: {path}")
    else:
        write_model_json(path, data)


def load_lock(data_dir, model_dir, validation_dir, results_dir):
    config_path = results_dir / CONFIG_NAME
    manifest = read_json(results_dir / FINGERPRINT_NAME)
    config = read_json(config_path)
    if file_hash(config_path) != manifest["configuration_sha256"] or config["shared_alpha"] != APPROVED_ALPHA:
        raise ValueError("Final test configuration differs from the pre-test lock")
    for key, directory in (
        ("model_input_sha256", model_dir), ("train_dev_sha256", data_dir),
        ("validation_result_sha256", validation_dir),
    ):
        expected = manifest[key]
        if fingerprints(directory, expected) != expected:
            raise ValueError(f"Frozen inputs differ from the pre-test lock: {key}")
    if manifest["evaluation_code_sha256"] != fingerprints(PROJECT_DIR, CODE_FILES):
        raise ValueError("Evaluation code differs from the pre-test lock. Use a fresh replay directory.")
    return config, manifest


def subset_counts(sentences, vocabulary):
    words = sum(map(len, sentences))
    unknowns = sum(word not in vocabulary for sentence in sentences for word in sentence)
    return {
        "sentences": len(sentences), "word_tokens": words, "eos_tokens": len(sentences),
        "targets": words + len(sentences), "unknown_word_tokens": unknowns,
        "unknown_word_rate": unknowns / words,
    }


def score_subset(models, vocabulary, sentences, alpha, track, expected_targets):
    statistics = collect_evaluation(models, vocabulary, sentences)
    if {overall.targets for overall, _ in statistics.values()} != {expected_targets}:
        raise ValueError("Model order changed the target count")
    digests = {overall.target_sequence_sha256 for overall, _ in statistics.values()}
    if len(digests) != 1 or None in digests:
        raise ValueError("Model order changed the target sequence digest")
    rows = [
        {
            "evaluation_track": track, "model": name, "order": order, "alpha": alpha,
            **statistics[order][0].metrics(alpha, len(vocabulary) - 1),
            "target_sequence_sha256": statistics[order][0].target_sequence_sha256,
        }
        for order, (name, _) in enumerate(MODELS, 1)
    ]
    return rows, statistics


def context_groups(statistics, alpha, vocabulary_size):
    for order in (2, 3):
        overall, groups = statistics[order]
        for name, counts in groups.items():
            metrics = counts.metrics(alpha, vocabulary_size) if counts.targets else {}
            yield {
                "model": MODELS[order - 1][0], "alpha": alpha, "context_frequency_group": name,
                "targets": counts.targets, "target_fraction": counts.targets / overall.targets,
                **{metric: metrics.get(metric) for metric in GROUP_METRICS},
            }


def compare_perplexities(validation_rows, primary):
    validation = {row["model"]: row["perplexity"] for row in validation_rows}
    return [
        {
            "model": row["model"], "validation_perplexity": validation[row["model"]],
            "primary_test_perplexity": row["perplexity"],
            "test_minus_validation": row["perplexity"] - validation[row["model"]],
            "relative_perplexity_change": row["perplexity"] / validation[row["model"]] - 1.0,
        }
        for row in primary
    ]


def adjacent_order_changes(rows):
    return [
        {
            "reference_model": left["model"], "compared_model": right["model"],
            "perplexity_difference": right["perplexity"] - left["perplexity"],
            "relative_perplexity_change": right["perplexity"] / left["perplexity"] - 1.0,
        }
        for left, right in zip(rows, rows[1:])
    ]


def run_test(data_dir, model_dir, validation_dir, results_dir):
    config, manifest = load_lock(data_dir, model_dir, validation_dir, results_dir)
    alpha = config["shared_alpha"]
    vocabulary = load_vocabulary(model_dir / "vocab.json")
    if len(vocabulary) != config["saved_vocabulary_size"]:
        raise ValueError("Unexpected saved vocabulary size")
    models = {}
    for order, (name, model_class) in enumerate(MODELS, 1):
        path = model_dir / f"{name.lower()}_model.json"
        _, model_vocabulary = read_model_json(path)
        model = model_class.load(path)
        if model_vocabulary != vocabulary or model.total_count != config["training_targets"]:
            raise ValueError(f"{name} does not match the frozen vocabulary and training counts")
        models[order] = model

    test_file = data_dir / "en_ewt-ud-test.conllu"
    official_sentences = list(read_tokenized_sentences(test_file))
    removals = Counter()
    primary_sentences = list(read_nonoverlapping_evaluation_sentences(data_dir, "test", removal_counts=removals))
    if len(official_sentences) - len(primary_sentences) != removals.total():
        raise ValueError("Removal counts do not partition excluded records")
    primary_subset = subset_counts(primary_sentences, vocabulary)
    official_subset = subset_counts(official_sentences, vocabulary)
    primary, statistics = score_subset(models, vocabulary, primary_sentences, alpha, PRIMARY_TRACK, primary_subset["targets"])
    official, _ = score_subset(models, vocabulary, official_sentences, alpha, OFFICIAL_TRACK, official_subset["targets"])
    groups = list(context_groups(statistics, alpha, len(vocabulary) - 1))
    validation_rows = read_json(validation_dir / VALIDATION_FILES[0])["selected_shared_rows"]
    comparison = compare_perplexities(validation_rows, primary)

    summary = {
        "configuration_sha256": manifest["configuration_sha256"],
        "test_data_sha256": file_hash(test_file),
        "alpha": alpha,
        "primary_subset": primary_subset,
        "official_subset": official_subset,
        "removed_records": removals.total(),
        "removal_breakdown": [
            {"matched_split": split, "reason": reason, "records": removals[split, reason]}
            for reason in ("source_document_id", "exact_token_sequence", "normalized_text")
            for split in ("train", "dev", "test") if not (reason == "source_document_id" and split == "test")
        ],
        "primary": primary,
        "secondary_official": official,
        "validation_to_primary_test": comparison,
        "adjacent_model_changes": {
            "validation": adjacent_order_changes(validation_rows),
            "primary_test": adjacent_order_changes(primary),
        },
    }
    write_csv(results_dir / "test_primary.csv", primary)
    write_csv(results_dir / "test_official.csv", official)
    write_csv(results_dir / "validation_test_comparison.csv", comparison)
    write_csv(results_dir / "test_context_groups.csv", groups)
    write_model_json(results_dir / "test_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=PROJECT_DIR)
    parser.add_argument("--validation-dir", type=Path, default=REPLAY_RESULTS)
    parser.add_argument("--results-dir", type=Path, default=REPLAY_RESULTS)
    parser.add_argument("--freeze", action="store_true", help="Write the pre-test lock without reading test")
    args = parser.parse_args()
    action = freeze_configuration if args.freeze else run_test
    print(json.dumps(action(args.data_dir, args.model_dir, args.validation_dir, args.results_dir), indent=2))


if __name__ == "__main__":
    main()
