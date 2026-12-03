"""Check unigram counts and probabilities on a hand-worked toy corpus."""

import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ngram_lm.preprocessing import BOS_TOKEN, EOS_TOKEN, SPECIAL_TOKENS, UNKNOWN_TOKEN
from ngram_lm.unigram import UnigramLanguageModel


class TestUnigramLanguageModel(unittest.TestCase):
    def setUp(self):
        self.token_to_id = {
            token: token_id for token_id, token in enumerate((*SPECIAL_TOKENS, "a", "b", "zero"))
        }
        self.sentences = (("a", "a", "b"), ("a", "rare"))
        self.model = UnigramLanguageModel(self.token_to_id, alpha=0.1).fit(iter(self.sentences))

    def test_matches_manual_unsmoothed_probabilities_and_counts(self):
        expected = {"a": 3, "b": 1, "zero": 0, UNKNOWN_TOKEN: 1, EOS_TOKEN: 2}
        self.assertEqual(self.model.total_count, 7)
        self.assertEqual(self.model.prediction_vocabulary_size, 5)
        for token, count in expected.items():
            with self.subTest(token=token):
                self.assertEqual(self.model.count(token), count)
                self.assertAlmostEqual(self.model.probability(token, smoothed=False), count / 7)

    def test_matches_manual_add_alpha_probabilities(self):
        expected = {
            "a": 3.1 / 7.5,
            "b": 1.1 / 7.5,
            "zero": 0.1 / 7.5,
            UNKNOWN_TOKEN: 1.1 / 7.5,
            EOS_TOKEN: 2.1 / 7.5,
        }
        for token, probability in expected.items():
            with self.subTest(token=token):
                self.assertAlmostEqual(self.model.probability(token), probability)
        self.assertGreater(self.model.probability("zero"), 0)

    def test_distributions_are_nonnegative_and_unit_mass_excluding_bos(self):
        for smoothed in (False, True):
            with self.subTest(smoothed=smoothed):
                probabilities = self.model.distribution(smoothed=smoothed)
                self.assertTrue(all(value >= 0 for value in probabilities.values()))
                self.assertAlmostEqual(fsum(probabilities.values()), 1.0)
                self.assertNotIn(BOS_TOKEN, probabilities)
                self.assertEqual(self.model.probability(BOS_TOKEN, smoothed=smoothed), 0.0)
        self.assertEqual(self.model.count(BOS_TOKEN), 0)

    def test_unknowns_share_the_frozen_unknown_class(self):
        self.assertEqual(self.model.count("rare"), 1)
        self.assertEqual(self.model.probability("anything"), self.model.probability(UNKNOWN_TOKEN))
        self.assertNotIn("rare", self.model.distribution())

    def test_top_k_groups_ties_by_token_id(self):
        expected = ["a", EOS_TOKEN, UNKNOWN_TOKEN, "b", "zero"]
        for smoothed in (False, True):
            ranked = self.model.top_k(10, smoothed=smoothed)
            self.assertEqual([token for token, _ in ranked], expected)
        self.assertEqual([token for token, _ in self.model.top_k(2)], expected[:2])
        self.assertEqual(self.model.top_k(0), [])

    def test_json_round_trip_preserves_both_distributions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            self.model.save(path)
            restored = UnigramLanguageModel.load(path)
        self.assertEqual(restored.alpha, 0.1)
        self.assertEqual(restored.total_count, 7)
        self.assertEqual(restored.distribution(), self.model.distribution())
        self.assertEqual(restored.distribution(smoothed=False), self.model.distribution(smoothed=False))
        self.assertEqual(restored.top_k(5), self.model.top_k(5))

    def test_load_rejects_bos_count(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            self.model.save(path)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["counts_by_id"][1] = 1
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "omit BOS"):
                UnigramLanguageModel.load(path)

    def test_failed_refit_preserves_last_training_counts(self):
        with self.assertRaisesRegex(ValueError, "Reserved token"):
            self.model.fit([("a",), (BOS_TOKEN,)])
        self.assertEqual(self.model.total_count, 7)
        with self.assertRaisesRegex(ValueError, "at least one training sentence"):
            self.model.fit([])
        self.assertEqual(self.model.total_count, 7)
