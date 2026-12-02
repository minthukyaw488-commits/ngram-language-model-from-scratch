"""Run the fixed primary validation experiment from the saved training counts."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from math import fsum
from pathlib import Path

from bigram import BigramLanguageModel
from evaluation import collect_evaluation
from model_support import read_model_json
from preprocessing import DATA_DIR, load_vocabulary, read_nonoverlapping_evaluation_sentences
from trigram import TrigramLanguageModel
from unigram import UnigramLanguageModel


MODELS = (
    ("Unigram", UnigramLanguageModel),
    ("Bigram", BigramLanguageModel),
    ("Trigram", TrigramLanguageModel),
)
ALPHAS = (0.0001, 0.001, 0.01, 0.1, 1.0)
BASELINE_ALPHA = 0.1
PROJECT_DIR = Path(__file__).resolve().parent
GROUP_METRICS = ("mean_nll", "perplexity", "top1_accuracy", "unseen_ngram_rate")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_validation(data_dir, model_dir, results_dir):
    vocab_path = model_dir / "vocab.json"
    vocabulary = load_vocabulary(vocab_path)
    vocabulary_size = len(vocabulary) - 1
    if vocabulary_size != 9641:
        raise ValueError("Expected the frozen 9,641-entry prediction vocabulary")
    models = {}
    fingerprints = {vocab_path.name: sha256(vocab_path.read_bytes()).hexdigest()}
    for order, (name, model_class) in enumerate(MODELS, 1):
        path = model_dir / f"{name.lower()}_model.json"
        _, model_vocabulary = read_model_json(path)
        if model_vocabulary != vocabulary:
            raise ValueError(f"{name} does not use the frozen token IDs")
        model = model_class.load(path)
        if model.total_count != 210868:
            raise ValueError(f"{name} does not use the frozen training target count")
        models[order] = model
        fingerprints[path.name] = sha256(path.read_bytes()).hexdigest()

    sentences = list(read_nonoverlapping_evaluation_sentences(data_dir, "dev"))
    targets = sum(len(sentence) + 1 for sentence in sentences)
    if (len(sentences), targets) != (1870, 26677):
        raise ValueError("The primary validation subset does not match the frozen configuration")
    statistics = collect_evaluation(models, vocabulary, sentences)
    if any(overall.targets != targets for overall, _ in statistics.values()):
        raise ValueError("Model orders evaluated different numbers of targets")

    def evaluate_alpha(alpha):
        return [
            {
                "model": name, "order": order, "alpha": alpha,
                **statistics[order][0].metrics(alpha, vocabulary_size),
            }
            for order, (name, _) in enumerate(MODELS, 1)
        ]

    baseline = evaluate_alpha(BASELINE_ALPHA)
    score_rows = {alpha: baseline if alpha == BASELINE_ALPHA else evaluate_alpha(alpha) for alpha in ALPHAS}
    sweep = [row for rows in score_rows.values() for row in rows]
    shared = [
        {
            "alpha": alpha,
            "mean_nll_across_orders": fsum(row["mean_nll"] for row in rows) / len(models),
        }
        for alpha, rows in score_rows.items()
    ]
    selected_alpha = min(shared, key=lambda row: (row["mean_nll_across_orders"], row["alpha"]))["alpha"]
    individual = [
        min((row for row in sweep if row["model"] == name), key=lambda row: (row["mean_nll"], row["alpha"]))
        for name, _ in MODELS
    ]

    grouped = []
    for order in (2, 3):
        overall, groups = statistics[order]
        for name, counts in groups.items():
            metrics = counts.metrics(selected_alpha, vocabulary_size) if counts.targets else {}
            grouped.append({
                "model": MODELS[order - 1][0], "alpha": selected_alpha, "context_frequency_group": name,
                "targets": counts.targets, "target_fraction": counts.targets / overall.targets,
                **{metric: metrics.get(metric) for metric in GROUP_METRICS},
                "top1_errors": counts.targets - counts.top1_correct,
                "total_nll": metrics.get("total_nll", 0.0),
            })

    histogram = Counter(models[3].context_count(context) for context in models[3].observed_contexts)
    data_fingerprints = {}
    for split in ("train", "dev"):
        source = data_dir / f"en_ewt-ud-{split}.conllu"
        data_fingerprints[source.name] = sha256(source.read_bytes()).hexdigest()
    summary = {
        "dataset": "UD English EWT v2.15",
        "split": "primary non-overlapping validation",
        "validation_sentences": len(sentences), "validation_targets": targets,
        "prediction_vocabulary_size": vocabulary_size,
        "data_input_sha256": data_fingerprints,
        "model_input_sha256": fingerprints,
        "baseline_alpha": BASELINE_ALPHA, "baseline": baseline,
        "shared_alpha_selection": shared, "selected_shared_alpha": selected_alpha,
        "selected_shared_rows": [row for row in sweep if row["alpha"] == selected_alpha],
        "individually_optimal_rows": individual,
        "trigram_training_context_histogram": dict(sorted(histogram.items())),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    write_csv(results_dir / "validation_sweep.csv", sweep)
    write_csv(results_dir / "validation_context_groups.csv", grouped)
    (results_dir / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=PROJECT_DIR)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_DIR / "results")
    args = parser.parse_args()
    summary = run_validation(args.data_dir, args.model_dir, args.results_dir)
    print(json.dumps({"selected_shared_alpha": summary["selected_shared_alpha"], "validation_targets": summary["validation_targets"]}))


if __name__ == "__main__":
    main()
