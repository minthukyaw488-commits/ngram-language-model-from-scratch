"""Read-only next-token prediction for the frozen three-model experiment."""

import csv
from dataclasses import dataclass
from pathlib import Path

from encode_input import tokenize_text
from evaluate_test import APPROVED_ALPHA, CONFIG_NAME, FINGERPRINT_NAME, PRIMARY_TRACK, file_hash, read_json
from model_support import read_model_json
from preprocessing import BOS_TOKEN, encode_words, load_vocabulary
from validate import MODELS


PROJECT_DIR = Path(__file__).resolve().parent
DEMO_PREFIXES = (
    "I want to learn",
    "The doctor is",
    "She is going to",
    "My university has",
    "Neuroprosthetics can",
)


@dataclass(frozen=True)
class Candidate:
    token: str
    probability: float
    context_target_count: int


@dataclass(frozen=True)
class ModelPrediction:
    model: str
    order: int
    context: tuple[str, ...]
    context_frequency: int
    unseen_context: bool
    candidates: tuple[Candidate, ...]


@dataclass(frozen=True)
class PredictionResult:
    tokens: tuple[str, ...]
    mapped_tokens: tuple[str, ...]
    predictions: tuple[ModelPrediction, ...]


def active_prefix(text):
    """Use the final line, including an empty line after a trailing newline."""
    return text.replace("\r\n", "\n").replace("\r", "\n").rsplit("\n", 1)[-1]


class Predictor:
    """Reuse the saved counts and rankings with the approved scoring alpha."""

    def __init__(self, vocabulary, models):
        self._vocabulary = dict(vocabulary)
        self._id_to_token = tuple(sorted(vocabulary, key=vocabulary.get))
        self._models = tuple(models)
        self.prediction_vocabulary_size = len(vocabulary) - 1

    @classmethod
    def load(cls, project_dir=PROJECT_DIR):
        """Verify fingerprints and load only the demo's frozen JSON inputs."""
        config_path = project_dir / "results" / CONFIG_NAME
        manifest = read_json(project_dir / "results" / FINGERPRINT_NAME)
        if file_hash(config_path) != manifest["configuration_sha256"]:
            raise ValueError("The final configuration differs from the frozen fingerprint")
        config = read_json(config_path)
        if config["shared_alpha"] != APPROVED_ALPHA:
            raise ValueError("The demo requires the approved shared alpha of 0.01")

        model_paths = [project_dir / f"{name.lower()}_model.json" for name, _ in MODELS]
        vocab_path = project_dir / "vocab.json"
        for path in (vocab_path, *model_paths):
            if file_hash(path) != manifest["model_input_sha256"][path.name]:
                raise ValueError(f"Frozen artifact differs from its fingerprint: {path.name}")
        vocabulary = load_vocabulary(vocab_path)
        if len(vocabulary) != config["saved_vocabulary_size"] or read_json(vocab_path)["min_freq"] != config["min_freq"]:
            raise ValueError("The vocabulary differs from the final configuration")

        models = []
        for (name, model_class), path in zip(MODELS, model_paths, strict=True):
            _, saved_vocabulary = read_model_json(path)
            model = model_class.load(path)
            if (
                saved_vocabulary != vocabulary
                or model.total_count != config["training_targets"]
                or model.prediction_vocabulary_size != config["prediction_vocabulary_size"]
            ):
                raise ValueError(f"{name} differs from the final training configuration")
            models.append(model)
        return cls(vocabulary, models)

    def predict(self, text, *, mode="raw", k=5):
        """Predict for raw English or whitespace-separated explicit tokens."""
        prefix = active_prefix(text)
        if mode == "raw":
            tokens = tokenize_text(prefix) if prefix.strip() else ()
        elif mode == "explicit":
            tokens = tuple(prefix.split())
        else:
            raise ValueError("Choose raw or explicit token input")
        return self.predict_tokens(tokens, k=k)

    def predict_tokens(self, tokens, *, k=5):
        """Predict from exact token boundaries with BOS padding and no EOS target."""
        if isinstance(tokens, str):
            raise ValueError("Explicit tokens must be a sequence, not one string")
        tokens = tuple(tokens)
        if any(not isinstance(token, str) or not token or token.isspace() for token in tokens):
            raise ValueError("Explicit tokens must be nonempty strings")
        mapped = tuple(self._id_to_token[i] for i in encode_words(tokens, self._vocabulary))
        if type(k) is not int or k < 0:
            raise ValueError("k must be a nonnegative integer")
        k = min(k, self.prediction_vocabulary_size)

        predictions = []
        for order, ((name, _), model) in enumerate(zip(MODELS, self._models, strict=True), 1):
            width = order - 1
            context = ((BOS_TOKEN,) * width + mapped)[-width:] if width else ()
            if order == 1:
                frequency = model.total_count
                ranking = model.top_k(k)
                counts = [model.count(token) for token, _ in ranking]
            else:
                history = context[0] if order == 2 else context
                frequency = model.context_count(history)
                ranking = model.top_k(history, k)
                counts = [model.count(history, token) for token, _ in ranking]

            # Positive add-alpha keeps the count ranking and its ascending-ID tie rule.
            denominator = frequency + APPROVED_ALPHA * self.prediction_vocabulary_size
            candidates = tuple(
                Candidate(token, (count + APPROVED_ALPHA) / denominator, count)
                for (token, _), count in zip(ranking, counts, strict=True)
            )
            predictions.append(ModelPrediction(name, order, context, frequency, frequency == 0, candidates))
        return PredictionResult(tokens, mapped, tuple(predictions))


def read_primary_benchmark(project_dir=PROJECT_DIR):
    """Read the archived benchmark for the display panel without evaluating anything."""
    with (project_dir / "results" / "test_primary.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if [row["model"] for row in rows] != [name for name, _ in MODELS] or any(
        row["evaluation_track"] != PRIMARY_TRACK or float(row["alpha"]) != APPROVED_ALPHA for row in rows
    ):
        raise ValueError("Expected the archived primary test benchmark at alpha 0.01")
    return tuple(rows)
