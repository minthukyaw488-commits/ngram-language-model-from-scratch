"""Check annotated and raw inputs, vocabulary IDs, and boundary handling."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ngram_lm.encode_input import measure_raw_agreement, tokenize_text
from scripts.finalize_vocabulary import finalize_vocabulary
from ngram_lm.preprocessing import (
    BOS_ID,
    EOS_ID,
    SPECIAL_TOKENS,
    UNKNOWN_TOKEN,
    UNK_ID,
    build_vocabulary,
    encode_words,
    load_vocabulary,
    map_unknown_tokens,
    prediction_events,
    read_nonoverlapping_evaluation_sentences,
    read_tokenized_sentences,
    read_unique_training_sentences,
    save_vocabulary,
    summarize_preprocessing,
)


def row(row_id, form):
    return "\t".join((row_id, form, *(["_"] * 8)))


class TestPreprocessing(unittest.TestCase):
    def setUp(self):
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.data_dir = Path(temporary_directory.name)

    def write_split(self, split, *lines):
        path = self.data_dir / f"en_ewt-ud-{split}.conllu"
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def test_tokenizes_word_rows_and_preserves_sentences(self):
        path = self.write_split(
            "train",
            "# text = I can't.",
            row("1", "I"),
            row("2-3", "can't"),
            row("2", "ca"),
            row("2.1", "implied"),
            row("3", "n't"),
            row("4", "."),
            "",
            "# text = _",
            row("1", "_"),
        )
        self.assertEqual(
            list(read_tokenized_sentences(path)),
            [("I", "ca", "n't", "."), ("_",)],
        )

    def test_ignores_dev_types_when_building_the_vocabulary(self):
        vocabulary = build_vocabulary([("cat", "cat"), ("Cat", ".")], min_freq=1)
        self.assertIsInstance(vocabulary, frozenset)
        self.assertEqual(vocabulary, {"cat", "Cat", ".", *SPECIAL_TOKENS})
        self.assertEqual(
            map_unknown_tokens(("cat", "dog", "CAT", "."), vocabulary),
            ("cat", UNKNOWN_TOKEN, UNKNOWN_TOKEN, "."),
        )
        self.assertNotIn("dog", vocabulary)

    def test_validation_summary_works_with_only_train_and_dev_files(self):
        self.write_split("train", row("1", "cat"), row("2", "cat"), row("3", "Cat"))
        self.write_split("dev", row("1", "cat"), row("2", "dog"), row("3", "Cat"), row("4", "dog"))
        artifacts = self.data_dir / "vocab_candidates"
        report = summarize_preprocessing(self.data_dir, artifacts)
        self.assertEqual(report["validation_tokens"], 4)

        for cutoff, size, train_unknowns, dev_unknowns in ((1, 5, 0, 2), (2, 4, 1, 3)):
            with self.subTest(min_freq=cutoff):
                candidate = report["candidates"][f"min_freq_{cutoff}"]
                token_ids = load_vocabulary(artifacts / f"min_freq_{cutoff}" / "vocab.json")
                self.assertEqual(candidate["vocabulary_size"], size)
                self.assertEqual(candidate["prediction_vocabulary_size"], size - 1)
                self.assertEqual(candidate["training_unknown_tokens"], train_unknowns)
                self.assertEqual(candidate["validation_unknown_tokens"], dev_unknowns)
                self.assertAlmostEqual(candidate["validation_unknown_token_rate"], dev_unknowns / 4)
                self.assertNotIn("dog", token_ids)
                self.assertEqual("Cat" in token_ids, cutoff == 1)

    def test_empty_validation_has_no_unknown_token_rate(self):
        self.write_split("train", row("1", "cat"))
        self.write_split("dev")
        with self.assertRaisesRegex(ValueError, "validation split has no tokens"):
            summarize_preprocessing(self.data_dir)

    def test_rejects_a_literal_reserved_token(self):
        for token in SPECIAL_TOKENS:
            with self.subTest(token=token):
                path = self.write_split("train", row("1", token))
                with self.assertRaisesRegex(ValueError, "Reserved token"):
                    list(read_tokenized_sentences(path))
                with self.assertRaisesRegex(ValueError, "Reserved token"):
                    build_vocabulary([(token,)], min_freq=1)
                with self.assertRaisesRegex(ValueError, "Reserved token"):
                    tokenize_text(f"Text {token}.")
                with self.assertRaisesRegex(ValueError, "Reserved token"):
                    encode_words((token,), {})

    def test_rejects_a_blank_word_form(self):
        path = self.write_split("train", row("1", ""))
        with self.assertRaisesRegex(ValueError, "Missing word forms"):
            list(read_tokenized_sentences(path))

    def test_rejects_a_malformed_row(self):
        path = self.write_split("train", "1\tcat")
        with self.assertRaisesRegex(ValueError, "Invalid CoNLL-U row"):
            list(read_tokenized_sentences(path))

    def test_training_deduplication_keeps_first_record_using_both_keys(self):
        path = self.write_split(
            "train",
            "# text = Cat", row("1", "Cat"), "",
            "# text =  CAT ", row("1", "CAT"), "",
            "# text = Other spelling", row("1", "CAT"), "",
            "# text = Dog", row("1", "Dog"), "",
            "# text = Another mention", row("1", "Dog"),
        )
        self.assertEqual(list(read_unique_training_sentences(path)), [("Cat",), ("Dog",)])
        self.assertEqual(len(list(read_tokenized_sentences(path))), 5)

    def test_nonoverlapping_evaluation_checks_earlier_splits_and_source_documents(self):
        self.write_split("train", "# newdoc id = source", "# text = Cat", row("1", "Cat"))
        self.write_split(
            "dev",
            "# newdoc id = source", row("1", "other"), "",
            row("1", "same document"), "",
            "# newdoc id = heldout", "# text = CAT", row("1", "variant"), "",
            "# text = Fish", row("1", "Fish"), "",
            row("1", "Fish"),
        )
        self.write_split(
            "test",
            "# text = Unrelated verbal form", row("1", "variant"), "",
            row("1", "Fish"), "", row("1", "Bird"),
        )
        self.assertEqual(list(read_nonoverlapping_evaluation_sentences(self.data_dir, "dev")), [("Fish",)])
        self.assertEqual(list(read_nonoverlapping_evaluation_sentences(self.data_dir, "test")), [("Bird",)])

    def test_canonical_cutoff_is_computed_on_deduplicated_train_only(self):
        self.write_split(
            "train", row("1", "cat"), row("2", "cat"), row("3", "rare"), "",
            row("1", "cat"), row("2", "cat"), row("3", "rare"),
        )
        self.write_split("dev", row("1", "heldout"), row("2", "heldout"))
        previous = self.data_dir / "previous.json"
        save_vocabulary(previous, frozenset((*SPECIAL_TOKENS, "cat", "rare", "zero")), 2)
        canonical = self.data_dir / "vocab.json"
        report = finalize_vocabulary(self.data_dir, previous, canonical)
        self.assertEqual(set(load_vocabulary(canonical)), {"cat", *SPECIAL_TOKENS})
        self.assertEqual(report["training_targets"], 4)
        self.assertEqual(report["canonical"]["training_unknown_tokens"], 1)
        self.assertEqual(report["previous"]["zero_count_prediction_tokens"], [UNKNOWN_TOKEN, "zero"])

    def test_ids_are_sorted_and_stable_with_different_input_order(self):
        first_path = self.data_dir / "first" / "vocab.json"
        second_path = self.data_dir / "second" / "vocab.json"
        save_vocabulary(first_path, build_vocabulary([("zoo", "α", "A")], min_freq=1), 1)
        save_vocabulary(second_path, build_vocabulary([("α", "A", "zoo")], min_freq=1), 1)
        self.assertEqual(first_path.read_bytes(), second_path.read_bytes())
        self.assertEqual(
            json.loads(first_path.read_text(encoding="utf-8"))["id_to_token"],
            [*SPECIAL_TOKENS, "A", "zoo", "α"],
        )
        token_ids = load_vocabulary(first_path)
        self.assertEqual(tuple(token_ids[token] for token in SPECIAL_TOKENS), (0, 1, 2))
        self.assertEqual(encode_words(("A", "unknown", "α"), token_ids), (3, UNK_ID, 5))

    def test_vocabulary_loader_rejects_colliding_ids(self):
        path = self.data_dir / "vocab.json"
        bad_vocabulary = {"min_freq": 1, "id_to_token": [*SPECIAL_TOKENS, SPECIAL_TOKENS[0]]}
        path.write_text(json.dumps(bad_vocabulary), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid token IDs"):
            load_vocabulary(path)

    def test_prediction_events_share_targets_across_model_orders(self):
        targets = (10, UNK_ID, EOS_ID)
        self.assertEqual(list(prediction_events((10, UNK_ID), 1)), [((), t) for t in targets])
        self.assertEqual(
            list(prediction_events((10, UNK_ID), 2)),
            [((BOS_ID,), 10), ((10,), UNK_ID), ((UNK_ID,), EOS_ID)],
        )
        self.assertEqual(
            list(prediction_events((10, UNK_ID), 3)),
            [((BOS_ID, BOS_ID), 10), ((BOS_ID, 10), UNK_ID), ((10, UNK_ID), EOS_ID)],
        )
        self.assertEqual(next(prediction_events((20,), 3)), ((BOS_ID, BOS_ID), 20))

    def test_prediction_events_reject_boundary_symbols_in_word_ids(self):
        for token_id in (BOS_ID, EOS_ID):
            with self.subTest(token_id=token_id):
                with self.assertRaisesRegex(ValueError, "omit BOS and EOS"):
                    list(prediction_events((10, token_id), 3))

    def test_raw_text_matches_annotated_contraction_and_punctuation(self):
        path = self.write_split(
            "dev", "# text = I can't.", row("1", "I"), row("2-3", "can't"),
            row("2", "ca"), row("3", "n't"), row("4", "."), "",
            "# text = Dr. Smith", row("1", "Dr."), row("2", "Smith"),
        )
        self.assertEqual(tokenize_text("I can't."), next(read_tokenized_sentences(path)))
        self.assertEqual(measure_raw_agreement(path), {"sentences": 2, "exact_matches": 1})

    def test_raw_text_preserves_case_and_splits_common_hyphens_and_clitics(self):
        self.assertEqual(
            tokenize_text("Well-known dogs wouldn’t’ve paid 3.50."),
            ("Well", "-", "known", "dogs", "would", "n’t", "’ve", "paid", "3.50", "."),
        )
        self.assertEqual(tokenize_text("Cannot."), ("Can", "not", "."))
