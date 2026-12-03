"""Compare trigram counts and probabilities with a hand-worked corpus."""

import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ngram_lm.bigram import BigramLanguageModel
from ngram_lm.preprocessing import (
    BOS_ID,
    BOS_TOKEN,
    EOS_ID,
    EOS_TOKEN,
    SPECIAL_TOKENS,
    UNKNOWN_TOKEN,
    encode_words,
    prediction_events,
)
from ngram_lm.trigram import TrigramLanguageModel, summarize_model
from ngram_lm.unigram import UnigramLanguageModel


class TestTrigramLanguageModel(unittest.TestCase):
    def setUp(self):
        self.vocabulary = {
            token: token_id
            for token_id, token in enumerate((*SPECIAL_TOKENS, "a", "b", "c", "x", "y", "zero"))
        }
        self.sentences = (("x", "a", "b"), ("x", "a", "b"), ("y", "a", "c"), ("x", "a"))
        self.model = TrigramLanguageModel(self.vocabulary).fit(self.sentences)

    def test_counts_and_probabilities_match_manual_calculations(self):
        context = ("x", "a")
        self.assertEqual(self.model.total_count, 15)
        self.assertEqual(self.model.unique_trigram_count, 9)
        self.assertEqual(len(self.model.observed_contexts), 7)
        self.assertEqual(self.model.prediction_vocabulary_size, 8)
        self.assertEqual(self.model.context_count(context), 3)
        self.assertEqual(self.model.count(context, "b"), 2)
        self.assertEqual(self.model.count(context, EOS_TOKEN), 1)
        self.assertAlmostEqual(self.model.probability("b", context, smoothed=False), 2 / 3)
        self.assertAlmostEqual(self.model.probability("b", context), 2.1 / 3.8)
        self.assertEqual(self.model.probability("zero", context, smoothed=False), 0)
        self.assertAlmostEqual(self.model.probability("zero", context), 0.1 / 3.8)

    def test_unseen_context_is_uniform_or_explicitly_undefined(self):
        context = ("y", "b")
        self.assertEqual(self.model.context_count(context), 0)
        self.assertTrue(all(value == 1 / 8 for value in self.model.distribution(context).values()))
        for query in (
            lambda: self.model.probability("a", context, smoothed=False),
            lambda: self.model.distribution(context, smoothed=False),
            lambda: self.model.top_k(context, 5, smoothed=False),
        ):
            with self.assertRaisesRegex(ValueError, "undefined for an unseen context"):
                query()

    def test_sparse_mass_and_bos_exclusion(self):
        for context in (*self.model.observed_contexts, ("y", "b")):
            modes = (True, False) if self.model.context_count(context) else (True,)
            for smoothed in modes:
                with self.subTest(context=context, smoothed=smoothed):
                    distribution = self.model.distribution(context, smoothed=smoothed)
                    self.assertNotIn(BOS_TOKEN, distribution)
                    self.assertEqual(self.model.probability(BOS_TOKEN, context, smoothed=smoothed), 0)
                    self.assertTrue(all(probability >= 0 for probability in distribution.values()))
                    self.assertAlmostEqual(fsum(distribution.values()), 1.0)
                    self.assertAlmostEqual(self.model.probability_mass(context, smoothed=smoothed), 1.0)

    def test_sentence_resets_and_identical_targets_for_all_orders(self):
        models = (
            UnigramLanguageModel(self.vocabulary).fit(self.sentences),
            BigramLanguageModel(self.vocabulary).fit(self.sentences),
            self.model,
        )
        for sentence in self.sentences:
            words = encode_words(sentence, self.vocabulary)
            for order in (1, 2, 3):
                events = list(prediction_events(words, order=order))
                self.assertEqual(tuple(target for _, target in events), (*words, EOS_ID))
                self.assertEqual(events[0][0], (BOS_ID,) * (order - 1))
        self.assertEqual({model.total_count for model in models}, {15})
        self.assertEqual(self.model.context_count((BOS_TOKEN, BOS_TOKEN)), 4)
        self.assertEqual(self.model.count((BOS_TOKEN, BOS_TOKEN), "x"), 3)
        self.assertEqual(self.model.count(("b", EOS_TOKEN), "x"), 0)
        self.assertEqual(sum(self.model.count(context, EOS_TOKEN) for context in self.model.observed_contexts), 4)

    def test_two_histories_with_same_final_token_rank_differently(self):
        self.assertEqual(self.model.top_k(("x", "a"), 1)[0][0], "b")
        self.assertEqual(self.model.top_k(["y", "a"], 1)[0][0], "c")
        with self.assertRaisesRegex(ValueError, "context with 2 tokens"):
            self.model.top_k("xa", 1)

    def test_unknown_words_share_the_frozen_unknown_class(self):
        model = TrigramLanguageModel(self.vocabulary).fit([("rare", "a", "rare")])
        self.assertEqual(model.top_k(("other unknown", "a"), 1)[0][0], UNKNOWN_TOKEN)
        self.assertEqual(model.count(("other unknown", "a"), "unknown target"), 1)

    def test_save_load_is_deterministic(self):
        with TemporaryDirectory() as directory:
            first = Path(directory) / "first.json"
            second = Path(directory) / "second.json"
            self.model.save(first)
            TrigramLanguageModel(self.vocabulary).fit(reversed(self.sentences)).save(second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            restored = TrigramLanguageModel.load(first)
            restored.save(second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            data = json.loads(first.read_text(encoding="utf-8"))
        self.assertEqual(len(data["trigrams"]), 9)
        for context in (*self.model.observed_contexts, ("y", "b")):
            self.assertEqual(restored.top_k(context, 5), self.model.top_k(context, 5))
            self.assertEqual(restored.distribution(context), self.model.distribution(context))
            if self.model.context_count(context):
                self.assertEqual(restored.distribution(context, smoothed=False), self.model.distribution(context, smoothed=False))

    def test_load_rejects_invalid_boundaries_and_duplicate_rows(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            self.model.save(path)
            data = json.loads(path.read_text(encoding="utf-8"))
            invalid_rows = ([EOS_ID, 3, 4, 1], [3, BOS_ID, 4, 1], [3, 4, BOS_ID, 1], data["trigrams"][0])
            for row in invalid_rows:
                with self.subTest(row=row):
                    bad = {**data, "trigrams": [*data["trigrams"], row]}
                    path.write_text(json.dumps(bad), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "Invalid or repeated trigram"):
                        TrigramLanguageModel.load(path)

    def test_frequency_summary_reports_histogram_for_observed_contexts(self):
        report = summarize_model(self.model)
        self.assertEqual(report["exact_context_frequency_histogram"], {1: 3, 2: 1, 3: 2, 4: 1})
        self.assertEqual(report["median_context_frequency"], 2)
        self.assertEqual(report["singleton_contexts"], 3)
