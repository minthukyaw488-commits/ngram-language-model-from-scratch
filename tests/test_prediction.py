"""Verify next-token scoring, sentence starts, and frozen artifact loading."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ngram_lm.bigram import BigramLanguageModel
from ngram_lm.paths import PROJECT_DIR
from ngram_lm.prediction import Predictor, read_primary_benchmark
from ngram_lm.preprocessing import BOS_TOKEN, EOS_TOKEN, SPECIAL_TOKENS, UNKNOWN_TOKEN
from ngram_lm.trigram import TrigramLanguageModel
from ngram_lm.unigram import UnigramLanguageModel


class TestPrediction(unittest.TestCase):
    def setUp(self):
        self.vocabulary = {token: i for i, token in enumerate((*SPECIAL_TOKENS, ".", "I", "a", "b", "ca", "n't"))}
        sentences = [("a", "b"), ("a", "b"), ("I", "ca", "n't"), (".",)]
        self.models = tuple(cls(self.vocabulary, alpha=0.01).fit(sentences)
                            for cls in (UnigramLanguageModel, BigramLanguageModel, TrigramLanguageModel))
        self.predictor = Predictor(self.vocabulary, self.models)

    def test_empty_input_uses_correct_sentence_start_contexts(self):
        for mode in ("raw", "explicit"):
            result = self.predictor.predict(" \t", mode=mode)
            self.assertEqual(result.tokens, ())
            self.assertEqual([m.context for m in result.predictions], [(), (BOS_TOKEN,), (BOS_TOKEN, BOS_TOKEN)])
            self.assertEqual([m.context_frequency for m in result.predictions], [12, 4, 4])

    def test_one_token_pads_only_missing_positions(self):
        result = self.predictor.predict("a")
        self.assertEqual([m.context for m in result.predictions], [(), ("a",), (BOS_TOKEN, "a")])

    def test_multiple_tokens_use_history_without_adding_eos(self):
        result = self.predictor.predict("I ca n't", mode="explicit")
        self.assertEqual(result.tokens, ("I", "ca", "n't"))
        self.assertEqual([m.context for m in result.predictions], [(), ("n't",), ("ca", "n't")])
        self.assertNotIn(EOS_TOKEN, result.mapped_tokens)
        self.assertEqual(result, self.predictor.predict("I can't"))

    def test_unknown_tokens_are_mapped_without_editing_the_original(self):
        result = self.predictor.predict("unseen-word", mode="explicit")
        self.assertEqual(result.tokens, ("unseen-word",))
        self.assertEqual(result.mapped_tokens, (UNKNOWN_TOKEN,))
        self.assertEqual(result.predictions[2].context, (BOS_TOKEN, UNKNOWN_TOKEN))
        with self.assertRaisesRegex(ValueError, "Reserved token"):
            self.predictor.predict("<EOS>", mode="explicit")

    def test_punctuation_and_final_line_policy(self):
        result = self.predictor.predict("a. b")
        self.assertEqual(result.tokens, ("a", ".", "b"))
        self.assertEqual(result.predictions[2].context, (".", "b"))
        self.assertEqual(self.predictor.predict("a.\r\nb"), self.predictor.predict("b"))
        self.assertEqual(self.predictor.predict("a\nb", mode="explicit"), self.predictor.predict("b"))
        self.assertEqual(self.predictor.predict("a\n").predictions[2].context, (BOS_TOKEN, BOS_TOKEN))

    def test_bos_never_appears_and_eos_can_rank_first(self):
        result = self.predictor.predict("a b", k=100)
        for model in result.predictions:
            self.assertNotIn(BOS_TOKEN, [c.token for c in model.candidates])
            self.assertEqual(len(model.candidates), len(self.vocabulary) - 1)
        for model in result.predictions[1:]:
            self.assertEqual(model.candidates[0].token, EOS_TOKEN)
            self.assertEqual(model.candidates[0].context_target_count, 2)

    def test_unseen_context_is_uniform_with_stable_id_ties(self):
        first = self.predictor.predict("b a").predictions[2]
        self.assertEqual(first, self.predictor.predict("b a").predictions[2])
        self.assertTrue(first.unseen_context)
        self.assertEqual(first.context_frequency, 0)
        self.assertEqual([c.token for c in first.candidates], [UNKNOWN_TOKEN, EOS_TOKEN, ".", "I", "a"])
        for candidate in first.candidates:
            self.assertAlmostEqual(candidate.probability, 1 / (len(self.vocabulary) - 1))
            self.assertEqual(candidate.context_target_count, 0)

    def test_candidate_probabilities_and_ranks_match_the_model_api(self):
        predictions = self.predictor.predict("a b", k=4).predictions
        direct = [self.models[0].top_k(4), self.models[1].top_k("b", 4), self.models[2].top_k(("a", "b"), 4)]
        for predicted, expected in zip(predictions, direct, strict=True):
            self.assertEqual([(c.token, c.probability) for c in predicted.candidates], expected)


class TestFrozenPrediction(unittest.TestCase):
    def test_loads_registered_artifacts_and_archived_display_results(self):
        predictor = Predictor.load()
        self.assertEqual(predictor.prediction_vocabulary_size, 9641)
        result = predictor.predict("I want to learn")
        self.assertEqual(result.predictions[0].context_frequency, 210868)
        self.assertEqual(result.predictions[2].context, ("to", "learn"))
        baseline = read_primary_benchmark()
        self.assertEqual({row["targets"] for row in baseline}, {"26450"})
        self.assertAlmostEqual(float(baseline[1]["perplexity"]), 303.46553673051545)

    def test_rejects_tampered_model_hash_without_modifying_frozen_inputs(self):
        with TemporaryDirectory() as folder:
            sandbox = Path(folder)
            (sandbox / "results").symlink_to(PROJECT_DIR / "results", target_is_directory=True)
            (sandbox / "vocab.json").symlink_to(PROJECT_DIR / "vocab.json")
            (sandbox / "unigram_model.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Frozen artifact differs.*unigram_model.json"):
                Predictor.load(sandbox)
