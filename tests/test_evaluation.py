"""Verify teacher-forced likelihood and accuracy against hand calculations."""

from math import isinf, log
import unittest

from ngram_lm.bigram import BigramLanguageModel
from ngram_lm.evaluation import EvaluationCounts, collect_evaluation
from ngram_lm.preprocessing import SPECIAL_TOKENS
from ngram_lm.trigram import TrigramLanguageModel
from ngram_lm.unigram import UnigramLanguageModel


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        self.vocabulary = {
            token: token_id
            for token_id, token in enumerate((*SPECIAL_TOKENS, "a", "b", "c", "d", "e", "f", "z"))
        }
        self.vocabulary_size = len(self.vocabulary) - 1

    def test_hand_calculated_perplexity(self):
        model = UnigramLanguageModel(self.vocabulary).fit([("a",), ("a",), ("b",)])
        counts, _ = collect_evaluation({1: model}, self.vocabulary, [("a", "b")])[1]
        result = counts.metrics(0.0, self.vocabulary_size)
        # (2/6) * (1/6) * (3/6) = 1/36, including EOS as the third target.
        self.assertEqual(result["targets"], 3)
        self.assertAlmostEqual(result["total_nll"], log(36))
        self.assertAlmostEqual(result["mean_nll"], log(36) / 3)
        self.assertAlmostEqual(result["perplexity"], 36 ** (1 / 3))

    def test_uniform_perplexity_equals_vocabulary_size(self):
        counts = EvaluationCounts()
        for _ in range(3):
            counts.record(context_count=0, ngram_count=0, rank=0)
        for alpha in (0.0001, 0.1, 1.0):
            with self.subTest(alpha=alpha):
                result = counts.metrics(alpha, self.vocabulary_size)
                self.assertAlmostEqual(result["mean_nll"], log(self.vocabulary_size))
                self.assertAlmostEqual(result["perplexity"], self.vocabulary_size)

    def test_zero_probability_target_gives_infinite_perplexity(self):
        model = UnigramLanguageModel(self.vocabulary).fit([("a",)])
        counts, _ = collect_evaluation({1: model}, self.vocabulary, [("z",)])[1]
        result = counts.metrics(0, self.vocabulary_size)
        self.assertTrue(isinf(result["total_nll"]))
        self.assertTrue(isinf(result["perplexity"]))
        self.assertEqual(result["unseen_ngram_rate"], 1 / 2)

    def test_empty_input_and_unsmoothed_unseen_context_are_errors(self):
        with self.assertRaisesRegex(ValueError, "at least one sentence"):
            collect_evaluation({}, self.vocabulary, [])
        with self.assertRaisesRegex(ValueError, "at least one target"):
            EvaluationCounts().metrics(0.1, self.vocabulary_size)
        counts = EvaluationCounts()
        counts.record(context_count=0, ngram_count=0, rank=0)
        with self.assertRaisesRegex(ValueError, "undefined for an unseen context"):
            counts.metrics(0, self.vocabulary_size)

    def test_teacher_forcing_accuracy_and_unseen_rates(self):
        model = BigramLanguageModel(self.vocabulary).fit([("a", "b"), ("b", "a")])
        examples = [("a", "b"), ("z",)]
        counts, groups = collect_evaluation({2: model}, self.vocabulary, examples)[2]
        for alpha in (0.0001, 0.1, 1.0):
            with self.subTest(alpha=alpha):
                result = counts.metrics(alpha, self.vocabulary_size)
                self.assertEqual(result["targets"], 5)
                self.assertEqual(result["top1_accuracy"], 2 / 5)
                self.assertEqual(result["top5_accuracy"], 4 / 5)
                self.assertEqual(result["unseen_context_rate"], 1 / 5)
                self.assertEqual(result["unseen_ngram_rate"], 2 / 5)
                manual = -(
                    log((1 + alpha) / (2 + alpha * self.vocabulary_size)) * 3
                    + log(alpha / (2 + alpha * self.vocabulary_size))
                    + log(1 / self.vocabulary_size)
                )
                self.assertAlmostEqual(result["total_nll"], manual)
        unseen = groups["Unseen (0)"].metrics(0.1, self.vocabulary_size)
        self.assertEqual(unseen["top1_correct"], 0)
        self.assertEqual(unseen["top5_correct"], 1)  # EOS is second by ID in the uniform row.

    def test_all_orders_reset_and_include_one_eos_per_sentence(self):
        examples = [("a", "b"), ("b", "a")]
        models = {
            1: UnigramLanguageModel(self.vocabulary).fit(examples),
            2: BigramLanguageModel(self.vocabulary).fit(examples),
            3: TrigramLanguageModel(self.vocabulary).fit(examples),
        }
        results = collect_evaluation(models, self.vocabulary, iter(examples))
        for order, model in models.items():
            counts, _ = results[order]
            self.assertEqual(counts.targets, 6)
            self.assertEqual(counts.metrics(0.1, model.prediction_vocabulary_size)["unseen_ngrams"], 0)
        self.assertEqual(results[3][0].frequency_pairs, {(2, 1): 2, (1, 1): 4})
