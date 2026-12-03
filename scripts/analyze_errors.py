"""Analyze prediction events from the locked Stage 7 primary test run."""

import argparse
import csv
from dataclasses import asdict, dataclass
import gzip
from hashlib import sha256
from io import TextIOWrapper
import json
from math import exp, fsum, isclose, log
from pathlib import Path

from ngram_lm.evaluation import _context_ranking, collect_evaluation
from ngram_lm.experiment import MODELS, PRIMARY_TRACK, file_hash, read_json
from ngram_lm.paths import PROJECT_DIR, REPLAY_RESULTS
from ngram_lm.preprocessing import (
    DATA_DIR, EOS_TOKEN, UNKNOWN_TOKEN, encode_words, load_vocabulary,
    prediction_events, read_annotated_sentences, read_nonoverlapping_evaluation_sentences,
)
from scripts.evaluate_test import load_lock
from scripts.validate import write_csv


CATEGORIES = ("known", "unk", "eos")


@dataclass(frozen=True)
class Sentence:
    source_order: int
    sentence_id: str
    text: str
    words: tuple


@dataclass(frozen=True)
class Candidate:
    token: str
    count: int
    probability: float


@dataclass(frozen=True)
class Prediction:
    context: tuple
    context_frequency: int
    reference_ngram_frequency: int
    reference_probability: float
    nll: float
    top5: tuple
    top1_correct: bool
    top5_correct: bool


@dataclass(frozen=True)
class Event:
    sentence: Sentence
    position: int
    original_target: str
    mapped_target: str
    predictions: tuple

    @property
    def key(self):
        return self.sentence.source_order, self.position

    @property
    def category(self):
        return {EOS_TOKEN: "eos", UNKNOWN_TOKEN: "unk"}.get(self.mapped_target, "known")


def retained_records(data_dir):
    """Recover metadata without changing the frozen token-only filter."""
    originals = {}
    path = data_dir / "en_ewt-ud-test.conllu"
    for index, (metadata, words) in enumerate(read_annotated_sentences(path), 1):
        # Skipped records also register their words, so any retained sequence is its first occurrence.
        originals.setdefault(words, Sentence(index, metadata["sent_id"], metadata["text"], words))
    records = [originals[words] for words in read_nonoverlapping_evaluation_sentences(data_dir, "test")]
    positions = [sentence.source_order for sentence in records]
    if positions != sorted(set(positions)) or len({r.sentence_id for r in records}) != len(records):
        raise ValueError("Retained metadata does not identify one ordered source record per sentence")
    return records


def reference_count(model, order, context, target):
    return model.count(target) if order == 1 else model.count(context, target)


def iter_prediction_events(models, vocabulary, records, alpha):
    """Score each reference position through the shared teacher-forced event generator."""
    id_to_token = tuple(sorted(vocabulary, key=vocabulary.get))
    caches = {order: {} for order in models}
    added_mass = alpha * (len(vocabulary) - 1)
    for sentence in records:
        word_ids = encode_words(sentence.words, vocabulary)
        streams = [prediction_events(word_ids, order) for order in models]
        original_targets = (*sentence.words, EOS_TOKEN)
        for position, aligned in enumerate(zip(original_targets, *streams, strict=True), 1):
            original, *model_events = aligned
            target_ids = {target for _, target in model_events}
            if len(target_ids) != 1:
                raise ValueError("Model orders disagree about the reference target")
            target = id_to_token[target_ids.pop()]
            predictions = []
            for (order, model), (context_ids, _) in zip(models.items(), model_events, strict=True):
                cache = caches[order]
                if context_ids not in cache:
                    context, frequency, ranking = _context_ranking(model, order, id_to_token, context_ids)
                    denominator = frequency + added_mass
                    candidates = []
                    for token, _ in ranking:
                        count = reference_count(model, order, context, token)
                        candidates.append(Candidate(token, count, (count + alpha) / denominator))
                    cache[context_ids] = context, frequency, denominator, tuple(candidates)
                context, frequency, denominator, candidates = cache[context_ids]
                count = reference_count(model, order, context, target)
                predictions.append(Prediction(
                    tuple(id_to_token[i] for i in context_ids), frequency, count,
                    (count + alpha) / denominator, log(denominator) - log(count + alpha), candidates,
                    candidates[0].token == target, any(candidate.token == target for candidate in candidates),
                ))
            yield Event(sentence, position, original, target, tuple(predictions))


def summarize_predictions(predictions):
    """Return event-based totals using an accurate sum of individual log losses."""
    targets = len(predictions)
    top1 = sum(prediction.top1_correct for prediction in predictions)
    top5 = sum(prediction.top5_correct for prediction in predictions)
    unseen_contexts = sum(prediction.context_frequency == 0 for prediction in predictions)
    unseen_ngrams = sum(prediction.reference_ngram_frequency == 0 for prediction in predictions)
    total = fsum(prediction.nll for prediction in predictions)
    mean = total / targets if targets else None
    return {
        "targets": targets, "total_nll": total, "mean_nll": mean,
        "perplexity": exp(mean) if mean is not None else None,
        "top1_correct": top1, "top1_accuracy": top1 / targets if targets else None,
        "top5_correct": top5, "top5_accuracy": top5 / targets if targets else None,
        "unseen_contexts": unseen_contexts,
        "unseen_context_rate": unseen_contexts / targets if targets else None,
        "unseen_ngrams": unseen_ngrams, "unseen_ngram_rate": unseen_ngrams / targets if targets else None,
    }


def verify_against_archive(events, models, vocabulary, records, alpha, expected_rows):
    shared = collect_evaluation(models, vocabulary, (r.words for r in records))
    ids = sha256()
    for event in events:
        ids.update(vocabulary[event.mapped_target].to_bytes(4, "big"))
    for order, (name, _) in enumerate(MODELS, 1):
        expected = expected_rows[name]
        overall, _ = shared[order]
        if not ids.hexdigest() == overall.target_sequence_sha256 == expected["target_sequence_sha256"]:
            raise ValueError(f"{name} target sequence differs from Stage 7")
        direct = summarize_predictions([event.predictions[order - 1] for event in events])
        for observed in (direct, overall.metrics(alpha, len(vocabulary) - 1)):
            for key, value in observed.items():
                correct = (value == int(expected[key]) if isinstance(value, int)
                           else isclose(value, float(expected[key]), rel_tol=1e-12, abs_tol=1e-12))
                if not correct:
                    raise ValueError(f"{name} {key} does not reproduce Stage 7")
    return ids.hexdigest()


def paired_outcomes(events):
    for bigram_correct, trigram_correct in ((True, True), (True, False), (False, True), (False, False)):
        count = sum((event.predictions[1].top1_correct, event.predictions[2].top1_correct)
                    == (bigram_correct, trigram_correct) for event in events)
        yield {
            "bigram_top1_correct": bigram_correct, "trigram_top1_correct": trigram_correct,
            "events": count, "event_fraction": count / len(events),
        }


def select_examples(events):
    """Apply the prewritten selection order, with unique sentences preferred."""
    specifications = (
        ("A", 3, lambda e: not e.predictions[1].top1_correct),
        ("B", 3, lambda e: not e.predictions[2].top1_correct and e.predictions[2].context_frequency == 0),
        ("C", 2, lambda e: e.predictions[1].top1_correct and not e.predictions[2].top1_correct),
        ("D", 2, lambda e: e.predictions[2].top1_correct and not e.predictions[1].top1_correct),
    )
    used_events, used_sentences = set(), set()
    selections, report = [], []
    for group, requested, eligible in specifications:
        key = (lambda e: (-e.predictions[1].nll, *e.key)) if group == "A" else (lambda e: e.key)
        pool = sorted((event for event in events if eligible(event)), key=key)
        selected, repeated_sentences = 0, 0
        for allow_repeat in (False, True):
            for event in pool:
                if selected == requested:
                    break
                if event.key in used_events or (event.sentence.source_order in used_sentences and not allow_repeat):
                    continue
                repeated_sentences += event.sentence.source_order in used_sentences
                selected += 1
                selections.append((f"{group}{selected}", event))
                used_events.add(event.key)
                used_sentences.add(event.sentence.source_order)
        report.append({"group": group, "requested": requested, "selected": selected,
                       "eligible_events": len(pool), "repeated_sentences": repeated_sentences})
    return selections, report


def evidence_categories(event, focus_order):
    """Label observable count and token conditions for the case's focal model."""
    prediction = event.predictions[focus_order - 1]
    labels = []
    if prediction.context_frequency == 0:
        labels += ["unseen context", "uniform ID tie"]
    elif prediction.context_frequency <= 5:
        labels.append("rare context")
    if prediction.context_frequency and not prediction.reference_ngram_frequency:
        labels.append("unseen context-target combination")
    if event.mapped_target == UNKNOWN_TOKEN or (prediction.context_frequency and prediction.top5[0].token == UNKNOWN_TOKEN):
        labels.append("unknown-token pooling")
    if prediction.top5[0].count > prediction.reference_ngram_frequency:
        labels.append("more frequent competing successor")
    elif prediction.context_frequency and not prediction.top1_correct:
        labels.append("observed-count ID tie")
    return labels


def event_rows(event):
    for order, ((name, _), prediction) in enumerate(zip(MODELS, event.predictions, strict=True), 1):
        yield {
            "original_sentence_order": event.sentence.source_order,
            "original_sentence_id": event.sentence.sentence_id,
            "original_sentence": event.sentence.text, "token_position": event.position,
            "original_reference_token": event.original_target, "mapped_reference_token": event.mapped_target,
            "reference_history": event.sentence.words[:event.position - 1],
            "target_category": event.category, "model": name, "model_order": order,
            "model_context": prediction.context, "context_frequency": prediction.context_frequency,
            "reference_ngram_frequency": prediction.reference_ngram_frequency,
            "reference_probability": prediction.reference_probability, "nll": prediction.nll,
            "top1_prediction": prediction.top5[0].token,
            "top5_predictions": [asdict(candidate) for candidate in prediction.top5],
            "top1_correct": prediction.top1_correct, "top5_correct": prediction.top5_correct,
            "unseen_context": prediction.context_frequency == 0,
            "unseen_ngram": prediction.reference_ngram_frequency == 0,
        }


def csv_example_rows(selections):
    for case, event in selections:
        focus = {"A": 2, "B": 3, "C": 3, "D": 2}[case[0]]
        labels = "; ".join(evidence_categories(event, focus))
        for row in event_rows(event):
            for key in ("reference_history", "model_context", "top5_predictions"):
                row[key] = json.dumps(row[key], ensure_ascii=False)
            yield {"case": case, "group": case[0], "focal_model_order": focus,
                   "possible_categories": labels, **row}


def write_event_archive(path, events):
    """Optionally stream the full diagnostic export to a local gzip JSONL file."""
    with path.open("wb") as raw, gzip.GzipFile(
        filename="", fileobj=raw, mode="wb", compresslevel=6, mtime=0
    ) as compressed, TextIOWrapper(compressed, encoding="utf-8", newline="\n") as destination:
        for event in events:
            for row in event_rows(event):
                destination.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def run_analysis(data_dir, model_dir, archive_dir, results_dir, events_path=None):
    config, _ = load_lock(data_dir, model_dir, archive_dir, archive_dir)
    summary = read_json(archive_dir / "test_summary.json")
    if file_hash(data_dir / "en_ewt-ud-test.conllu") != summary["test_data_sha256"]:
        raise ValueError("The test input differs from the Stage 7 record")
    with (archive_dir / "test_primary.csv").open(encoding="utf-8", newline="") as source:
        stored = {row["model"]: row for row in csv.DictReader(source)}
    alpha = config["shared_alpha"]
    vocabulary = load_vocabulary(model_dir / "vocab.json")
    models = {order: cls.load(model_dir / f"{name.lower()}_model.json")
              for order, (name, cls) in enumerate(MODELS, 1)}
    if any(float(row["alpha"]) != alpha or row["evaluation_track"] != PRIMARY_TRACK for row in stored.values()):
        raise ValueError("Expected the Stage 7 primary result at the locked alpha")
    records = retained_records(data_dir)
    events = list(iter_prediction_events(models, vocabulary, records, alpha))
    if (len(records), len(events)) != (1898, 26450):
        raise ValueError("Primary test sentence or target counts differ from Stage 7")
    digest = verify_against_archive(events, models, vocabulary, records, alpha, stored)

    summary_rows = []
    for index, (name, _) in enumerate(MODELS):
        for category in ("all", *CATEGORIES):
            predictions = [e.predictions[index] for e in events if category == "all" or e.category == category]
            totals = summarize_predictions(predictions)
            count = totals["targets"]
            errors = {f"top{k}_errors": count - totals[f"top{k}_correct"] for k in (1, 5)}
            summary_rows.append({
                "model": name, "model_order": index + 1, "target_category": category, **totals, **errors,
                **{f"top{k}_error_rate": errors[f"top{k}_errors"] / count if count else None for k in (1, 5)},
            })
    pairs = list(paired_outcomes(events))
    selections, selection_report = select_examples(events)
    results_dir.mkdir(parents=True, exist_ok=True)
    write_csv(results_dir / "error_summary.csv", summary_rows)
    write_csv(results_dir / "pairwise_prediction_comparison.csv", pairs)
    examples = list(csv_example_rows(selections))
    if examples:
        write_csv(results_dir / "error_examples.csv", examples)
    if events_path is not None:
        write_event_archive(events_path, events)
    return {"sentences": len(records), "targets_per_order": len(events), "target_sequence_sha256": digest,
            "selection": selection_report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=PROJECT_DIR)
    parser.add_argument("--archive-dir", type=Path, default=REPLAY_RESULTS)
    parser.add_argument("--results-dir", type=Path, default=REPLAY_RESULTS)
    parser.add_argument("--events-jsonl-gz", type=Path, help="Optional local diagnostic export")
    args = parser.parse_args()
    report = run_analysis(args.data_dir, args.model_dir, args.archive_dir, args.results_dir, args.events_jsonl_gz)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
