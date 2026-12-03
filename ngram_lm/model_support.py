"""Shared vocabulary validation and JSON file handling for count-based models."""

import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from ngram_lm.paths import PROJECT_DIR
from ngram_lm.preprocessing import SPECIAL_TOKENS


DEFAULT_ALPHA = 0.1
VOCAB_PATH = PROJECT_DIR / "vocab.json"


def validate_configuration(token_to_id, alpha):
    """Return the ordered vocabulary and alpha after validating both."""
    if any(not isinstance(token, str) or not token for token in token_to_id):
        raise ValueError("Vocabulary entries must be nonempty strings")
    ids = list(token_to_id.values())
    if any(type(token_id) is not int for token_id in ids) or sorted(ids) != list(range(len(ids))):
        raise ValueError("Vocabulary IDs must be consecutive and unique")
    if any(token_to_id.get(token) != token_id for token_id, token in enumerate(SPECIAL_TOKENS)):
        raise ValueError("Vocabulary must contain UNK, BOS, and EOS at IDs 0, 1, and 2")
    if type(alpha) not in (int, float) or not 0 < alpha or not isfinite(alpha * (len(ids) - 1)):
        raise ValueError("alpha must be positive and finite for this vocabulary")
    return tuple(sorted(token_to_id, key=token_to_id.get)), float(alpha)


def write_model_json(path, data, *, compact=False):
    """Replace the destination only after its JSON has been fully written."""
    options = {"separators": (",", ":")} if compact else {"indent": 2}
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(data, ensure_ascii=False, **options) + "\n", encoding="utf-8")
        temporary.replace(path)


def read_model_json(path):
    """Read shared model fields and reconstruct a unique token-to-ID mapping."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format_version") != 1:
        raise ValueError("Unrecognized model format")
    tokens = data.get("id_to_token")
    if not isinstance(tokens, list) or any(not isinstance(token, str) for token in tokens):
        raise ValueError("Invalid model vocabulary")
    token_to_id = {token: token_id for token_id, token in enumerate(tokens)}
    if len(token_to_id) != len(tokens):
        raise ValueError("Model vocabulary contains duplicate tokens")
    return data, token_to_id
