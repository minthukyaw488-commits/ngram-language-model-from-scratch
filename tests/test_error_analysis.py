"""Check diagnostic metadata, scoring, and deterministic case selection."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.analyze_errors import (
    Candidate, Event, Prediction, Sentence, event_rows, iter_prediction_events,
    paired_outcomes, retained_records, select_examples,
)
from ngram_lm.bigram import BigramLanguageModel
from ngram_lm.preprocessing import BOS_TOKEN, EOS_TOKEN, SPECIAL_TOKENS, UNKNOWN_TOKEN
from ngram_lm.trigram import TrigramLanguageModel
from ngram_lm.unigram import UnigramLanguageModel


def fake_event(source_order, position, *, bigram_correct=False, trigram_correct=False, nll=1):
    sentence = Sentence(source_order, str(source_order), "a b", ("a", "b"))
    models = tuple(Prediction((), 1, 1, 0.5, nll, (Candidate("a", 1, 0.5),), correct, correct)
                   for correct in (False, bigram_correct, trigram_correct))
    return Event(sentence, position, "a", "a", models)


class TestErrorAnalysis(unittest.TestCase):
    def test_preserves_retained_source_metadata_and_order(self):
        def block(record_id, text, word):
            return (f"# sent_id = {record_id}\n# text = {text}\n"
                    + "\t".join(("1", word, *(["_"] * 8))) + "\n\n")

        with TemporaryDirectory() as directory:
            path = Path(directory)
            records = {"train": block("tr", "A", "a"), "dev": block("dv", "B", "b"),
                       "test": block("1", "A", "a") + block("2", "C", "c") + block("3", "D", "c")}
            for split, text in records.items():
                (path / f"en_ewt-ud-{split}.conllu").write_text(text, encoding="utf-8")
            self.assertEqual(retained_records(path), [Sentence(2, "2", "C", ("c",))])

    def test_reference_history_padding_and_probabilities_use_approved_alpha(self):
        vocab = dict(zip((*SPECIAL_TOKENS, "a", "b"), range(5), strict=True))
        models = {i: cls(vocab, 0.1).fit([("a", "b")])
                  for i, cls in enumerate((UnigramLanguageModel, BigramLanguageModel, TrigramLanguageModel), 1)}
        sentences = [Sentence(1, "first", "a...", ("a", "rare")), Sentence(2, "second", "a", ("a",))]
        events = list(iter_prediction_events(models, vocab, sentences, 0.01))
        self.assertEqual([event.mapped_target for event in events], ["a", UNKNOWN_TOKEN, EOS_TOKEN, "a", EOS_TOKEN])
        event = events[1]
        bigram = list(event_rows(event))[1]
        self.assertEqual(bigram["reference_history"], ("a",))
        self.assertEqual(bigram["original_reference_token"], "rare")
        self.assertAlmostEqual(bigram["reference_probability"], 0.01 / 1.04)
        self.assertAlmostEqual(bigram["top5_predictions"][0]["probability"], 1.01 / 1.04)
        self.assertEqual(events[3].predictions[2].context, (BOS_TOKEN, BOS_TOKEN))
        self.assertEqual(list(event_rows(events[2]))[0]["token_position"], 3)

    def test_pairwise_partition_includes_both_disagreement_directions(self):
        events = [fake_event(i, 1, bigram_correct=b, trigram_correct=t)
                  for i, (b, t) in enumerate(((True, True), (True, False), (False, True), (False, False)), 1)]
        self.assertEqual([row["events"] for row in paired_outcomes(events)], [1, 1, 1, 1])

    def test_top_loss_selection_prefers_distinct_sentences_then_uses_fallback(self):
        events = [fake_event(3, 1, nll=8), fake_event(1, 2, nll=9),
                  fake_event(2, 1, nll=8), fake_event(1, 1, nll=9)]
        selected, report = select_examples(events)
        self.assertEqual([(case, event.key) for case, event in selected],
                         [("A1", (1, 1)), ("A2", (2, 1)), ("A3", (3, 1))])
        self.assertEqual(report[0]["repeated_sentences"], 0)
        selected, report = select_examples([event for event in events if event.sentence.source_order == 1])
        self.assertEqual([(case, event.key) for case, event in selected], [("A1", (1, 1)), ("A2", (1, 2))])
        self.assertEqual(report[0]["repeated_sentences"], 1)
        self.assertEqual(report[0]["selected"], 2)
