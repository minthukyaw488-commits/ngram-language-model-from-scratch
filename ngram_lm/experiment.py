"""Shared model registry and frozen experiment identifiers."""

from hashlib import sha256
import json

from ngram_lm.bigram import BigramLanguageModel
from ngram_lm.trigram import TrigramLanguageModel
from ngram_lm.unigram import UnigramLanguageModel


MODELS = (
    ("Unigram", UnigramLanguageModel),
    ("Bigram", BigramLanguageModel),
    ("Trigram", TrigramLanguageModel),
)
APPROVED_ALPHA = 0.01
CONFIG_NAME = "final_test_config.json"
FINGERPRINT_NAME = "final_test_fingerprints.json"
PRIMARY_TRACK = "primary_nonoverlapping_test"


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def fingerprints(directory, filenames):
    return {name: file_hash(directory / name) for name in filenames}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
