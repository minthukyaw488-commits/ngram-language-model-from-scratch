"""Check exclusive overlap accounting and ordered target fingerprints."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ngram_lm.bigram import BigramLanguageModel
from ngram_lm.evaluation import collect_evaluation
from ngram_lm.preprocessing import EOS_ID, SPECIAL_TOKENS, read_nonoverlapping_evaluation_sentences
from ngram_lm.trigram import TrigramLanguageModel
from ngram_lm.unigram import UnigramLanguageModel


def sentence(word, text=None, document=None):
    comments = [] if document is None else [f"# newdoc id = {document}"]
    if text is not None:
        comments.append(f"# text = {text}")
    return "\n".join((*comments, "\t".join(("1", word, *(["_"] * 8)))))


class TestFinalEvaluation(unittest.TestCase):
    def test_removal_counts_use_one_reason_and_do_not_change_retention(self):
        with TemporaryDirectory() as directory:
            data = Path(directory)
            records = {
                "train": [sentence("a", "Alpha", "shared")],
                "dev": [sentence("b", "Beta")],
                "test": [
                    sentence("a", "Alpha", "shared"), sentence("different"),
                    sentence("a", "Alpha", "fresh"), sentence("alias", " ALPHA "),
                    sentence("b", "Beta"), sentence("other", "BETA"),
                    sentence("g", "Novel"), sentence("g", "Alternate"), sentence("h", "NOVEL"),
                ],
            }
            for split, blocks in records.items():
                (data / f"en_ewt-ud-{split}.conllu").write_text("\n\n".join(blocks) + "\n\n", encoding="utf-8")
            removals = Counter()
            retained = list(read_nonoverlapping_evaluation_sentences(data, "test", removal_counts=removals))
            self.assertEqual(retained, list(read_nonoverlapping_evaluation_sentences(data, "test")))
        self.assertEqual(retained, [("g",)])
        self.assertEqual(removals, {
            ("train", "source_document_id"): 2,
            ("train", "exact_token_sequence"): 1,
            ("train", "normalized_text"): 1,
            ("dev", "exact_token_sequence"): 1,
            ("dev", "normalized_text"): 1,
            ("test", "exact_token_sequence"): 1,
            ("test", "normalized_text"): 1,
        })

    def test_target_sha256_is_shared_and_encodes_order_and_eos_boundaries(self):
        vocabulary = {word: token_id for token_id, word in enumerate((*SPECIAL_TOKENS, "a", "b"))}
        examples = [("a",), ("b",)]
        models = {
            order: cls(vocabulary).fit(examples)
            for order, cls in enumerate((UnigramLanguageModel, BigramLanguageModel, TrigramLanguageModel), 1)
        }
        counts = collect_evaluation(models, vocabulary, examples)
        expected_ids = (vocabulary["a"], EOS_ID, vocabulary["b"], EOS_ID)
        expected = sha256(b"".join(word.to_bytes(4, "big") for word in expected_ids)).hexdigest()
        self.assertEqual({overall.target_sequence_sha256 for overall, _ in counts.values()}, {expected})
        reordered = collect_evaluation(models, vocabulary, reversed(examples))
        joined = collect_evaluation(models, vocabulary, [("a", "b")])
        self.assertNotEqual(reordered[1][0].target_sequence_sha256, expected)
        self.assertNotEqual(joined[1][0].target_sequence_sha256, expected)
