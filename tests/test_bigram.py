"""Verify a sparse bigram model with a manually counted toy corpus."""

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
from ngram_lm.unigram import UnigramLanguageModel


class TestBigramLanguageModel(unittest.TestCase):
    def setUp(self):
        self.vocabulary = {
            token: token_id for token_id, token in enumerate((*SPECIAL_TOKENS, "a", "b", "zero"))
        }
        self.sentences = (("a", "b"), ("a", "b"), ("b", "a"))
        self.model = BigramLanguageModel(self.vocabulary).fit(iter(self.sentences))

    def test_observed_and_unseen_transition_probabilities(self):
        self.assertEqual(self.model.total_count, 9)
        self.assertEqual(self.model.unique_bigram_count, 6)
        self.assertEqual(self.model.observed_contexts, (BOS_TOKEN, "a", "b"))
        self.assertEqual(self.model.context_count("a"), 3)
        self.assertEqual(self.model.count("a", "b"), 2)
        self.assertEqual(self.model.count("a", EOS_TOKEN), 1)
        self.assertAlmostEqual(self.model.probability("b", "a", smoothed=False), 2 / 3)
        self.assertAlmostEqual(self.model.probability("b", "a"), 2.1 / 3.5)
        self.assertEqual(self.model.probability("zero", "a", smoothed=False), 0)
        self.assertAlmostEqual(self.model.probability("zero", "a"), 0.1 / 3.5)

    def test_unseen_context_uniform_or_explicitly_undefined(self):
        self.assertEqual(self.model.context_count("zero"), 0)
        self.assertTrue(all(value == 1 / 5 for value in self.model.distribution("zero").values()))
        with self.assertRaisesRegex(ValueError, "undefined for an unseen context"):
            self.model.probability("a", "zero", smoothed=False)
        with self.assertRaisesRegex(ValueError, "undefined for an unseen context"):
            self.model.top_k("zero", 1, smoothed=False)

    def test_normalization_and_bos_exclusion(self):
        for context in self.vocabulary:
            modes = (False, True) if self.model.context_count(context) else (True,)
            for smoothed in modes:
                with self.subTest(context=context, smoothed=smoothed):
                    row = self.model.distribution(context, smoothed=smoothed)
                    self.assertNotIn(BOS_TOKEN, row)
                    self.assertEqual(self.model.probability(BOS_TOKEN, context, smoothed=smoothed), 0)
                    self.assertTrue(all(value >= 0 for value in row.values()))
                    self.assertAlmostEqual(fsum(row.values()), 1.0)
                    self.assertAlmostEqual(self.model.probability_mass(context, smoothed=smoothed), 1.0)

    def test_sentence_boundaries_and_shared_unigram_targets(self):
        unigram = UnigramLanguageModel(self.vocabulary).fit(self.sentences)
        for words in self.sentences:
            word_ids = encode_words(words, self.vocabulary)
            expected = (*word_ids, EOS_ID)
            for order in (1, 2):
                self.assertEqual(tuple(target for _, target in prediction_events(word_ids, order)), expected)
        self.assertEqual(self.model.context_count(BOS_TOKEN), len(self.sentences))
        self.assertEqual(self.model.context_count(EOS_TOKEN), 0)
        self.assertEqual(self.model.count(EOS_TOKEN, "a"), 0)
        self.assertEqual(self.model.total_count, unigram.total_count)
        for token in unigram.distribution():
            self.assertEqual(
                sum(self.model.count(context, token) for context in self.model.observed_contexts),
                unigram.count(token),
            )

    def test_different_contexts_change_ranking_and_ties_follow_ids(self):
        self.assertEqual(self.model.top_k("a", 1)[0][0], "b")
        self.assertEqual(self.model.top_k("b", 1)[0][0], EOS_TOKEN)
        self.assertEqual(self.model.top_k(BOS_TOKEN, 1)[0][0], "a")
        self.assertEqual(
            [token for token, _ in self.model.top_k("zero", 9)],
            [UNKNOWN_TOKEN, EOS_TOKEN, "a", "b", "zero"],
        )

    def test_unknown_words_map_to_unk_as_context_and_target(self):
        model = BigramLanguageModel(self.vocabulary).fit([("rare", "a")])
        self.assertEqual(model.count(BOS_TOKEN, "other unknown"), 1)
        self.assertEqual(model.context_count("other unknown"), 1)
        self.assertEqual(model.top_k("other unknown", 2), model.top_k(UNKNOWN_TOKEN, 2))

    def test_sparse_json_round_trip_preserves_counts_and_predictions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bigram.json"
            self.model.save(path)
            data = json.loads(path.read_text(encoding="utf-8"))
            restored = BigramLanguageModel.load(path)
        self.assertEqual(len(data["bigrams"]), 6)
        self.assertEqual(restored.total_count, 9)
        for context in self.vocabulary:
            self.assertEqual(restored.distribution(context), self.model.distribution(context))
            self.assertEqual(restored.top_k(context, 5), self.model.top_k(context, 5))
            if self.model.context_count(context):
                self.assertEqual(
                    restored.distribution(context, smoothed=False),
                    self.model.distribution(context, smoothed=False),
                )

    def test_load_rejects_pairs_that_violate_boundaries(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bigram.json"
            self.model.save(path)
            data = json.loads(path.read_text(encoding="utf-8"))
            for forbidden in ([EOS_ID, 3, 1], [3, BOS_ID, 1]):
                with self.subTest(pair=forbidden):
                    bad = {**data, "bigrams": [*data["bigrams"], forbidden]}
                    path.write_text(json.dumps(bad), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "Invalid or repeated bigram"):
                        BigramLanguageModel.load(path)
