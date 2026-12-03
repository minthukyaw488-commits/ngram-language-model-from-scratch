"""Compare train-only vocabularies and prepare common prediction targets."""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize

from ngram_lm.conllu import DATA_DIR, parse_sentences


UNKNOWN_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
SPECIAL_TOKENS = (UNKNOWN_TOKEN, BOS_TOKEN, EOS_TOKEN)
UNK_ID, BOS_ID, EOS_ID = range(len(SPECIAL_TOKENS))


def read_annotated_sentences(path):
    """Yield sentence metadata and the exact FORM values of integer-ID rows."""
    text = path.read_text(encoding="utf-8")
    for metadata, rows in parse_sentences(text, path.name):
        tokens = tuple(fields[1] for kind, fields in rows if kind == "word")
        if not tokens or "" in tokens:
            sentence_id = metadata.get("sent_id", "<unknown>")
            raise ValueError(f"Missing word forms in {path.name}, sentence {sentence_id}")
        if set(SPECIAL_TOKENS).intersection(tokens):
            raise ValueError(f"Reserved token in {path.name}")
        yield metadata, tokens


def read_tokenized_sentences(path):
    """Yield one token tuple per annotated sentence."""
    for _, tokens in read_annotated_sentences(path):
        yield tokens


def normalize_sentence_text(text):
    """Ignore casing and whitespace differences when comparing source text."""
    return " ".join(normalize("NFC", text.casefold()).split())


def read_unique_training_sentences(path):
    """Keep the first training record with a new word sequence and source text."""
    yield from _read_filtered_sentences(path, earlier_paths=())


def read_nonoverlapping_evaluation_sentences(data_dir, split, *, removal_counts=None):
    """Deduplicate dev/test and exclude matches to the earlier official splits."""
    if split not in ("dev", "test"):
        raise ValueError("Evaluation split must be dev or test")
    earlier = ("train",) if split == "dev" else ("train", "dev")
    earlier_paths = tuple(data_dir / f"en_ewt-ud-{name}.conllu" for name in earlier)
    yield from _read_filtered_sentences(
        data_dir / f"en_ewt-ud-{split}.conllu", earlier_paths, removal_counts
    )


def _read_filtered_sentences(path, earlier_paths, removal_counts=None):
    """Index both sentence keys and carry document IDs through their records."""
    seen_words = {}
    seen_texts = {}
    earlier_documents = {}
    sources = (*earlier_paths, path)
    for source_index, source in enumerate(sources):
        is_earlier_split = source_index < len(earlier_paths)
        document_id = None
        for metadata, tokens in read_annotated_sentences(source):
            document_id = metadata.get("newdoc id", document_id)
            text_key = normalize_sentence_text(metadata.get("text", ""))
            word_source = seen_words.get(tokens)
            text_source = seen_texts.get(text_key)
            seen_words.setdefault(tokens, source_index)
            if text_key:
                seen_texts.setdefault(text_key, source_index)
            if is_earlier_split:
                if document_id:
                    earlier_documents.setdefault(document_id, source_index)
                continue
            document_source = earlier_documents.get(document_id)
            if word_source is None and text_source is None and document_source is None:
                yield tokens
            elif removal_counts is not None:
                origin, reason = _removal_reason(document_source, word_source, text_source, source_index)
                origin_split = sources[origin].stem.removeprefix("en_ewt-ud-")
                removal_counts[origin_split, reason] += 1


def _removal_reason(document_source, word_source, text_source, current):
    """Attribute one reason; precedence affects reporting only."""
    if document_source is not None:
        return document_source, "source_document_id"
    if word_source is not None and word_source < current:
        return word_source, "exact_token_sequence"
    if text_source is not None and text_source < current:
        return text_source, "normalized_text"
    if word_source is not None:
        return word_source, "exact_token_sequence"
    return text_source, "normalized_text"


def build_vocabulary(training_sentences, min_freq):
    """Freeze training types with at least min_freq occurrences and add markers."""
    if type(min_freq) is not int or min_freq < 1:
        raise ValueError("min_freq must be a positive integer")
    counts = Counter(token for sentence in training_sentences for token in sentence)
    if not counts:
        raise ValueError("The training split has no tokens")
    if counts.keys() & set(SPECIAL_TOKENS):
        raise ValueError("Reserved token in training data")
    observed = frozenset(token for token, count in counts.items() if count >= min_freq)
    return observed.union(SPECIAL_TOKENS)


def map_unknown_tokens(sentence, vocabulary):
    """Replace out-of-vocabulary tokens without changing order or length."""
    return tuple(token if token in vocabulary else UNKNOWN_TOKEN for token in sentence)


def save_vocabulary(path, vocabulary, min_freq):
    """Save a reproducible ID list with reserved tokens in the first three slots."""
    ordinary_tokens = sorted(vocabulary.difference(SPECIAL_TOKENS))
    data = {"min_freq": min_freq, "id_to_token": [*SPECIAL_TOKENS, *ordinary_tokens]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)


def load_vocabulary(path):
    """Read a candidate file and recover its token-to-ID mapping."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or type(data.get("min_freq")) is not int or data["min_freq"] < 1:
        raise ValueError(f"Invalid frequency cutoff in {path}")
    tokens = data.get("id_to_token")
    if not isinstance(tokens, list) or any(not isinstance(token, str) or not token for token in tokens):
        raise ValueError(f"Invalid token in {path}")
    ordered = [*SPECIAL_TOKENS, *sorted(set(tokens).difference(SPECIAL_TOKENS))]
    if tokens != ordered:
        raise ValueError(f"Invalid token IDs in {path}")
    return {token: token_id for token_id, token in enumerate(tokens)}


def encode_words(tokens, token_to_id):
    """Encode ordinary input tokens using one of the saved vocabularies."""
    tokens = tuple(tokens)
    if set(SPECIAL_TOKENS).intersection(tokens):
        raise ValueError("Reserved token in input words")
    return tuple(token_to_id[token] for token in map_unknown_tokens(tokens, token_to_id))


def prediction_events(word_ids, order):
    """Yield (context IDs, target ID) with BOS only in context and one EOS target."""
    if type(order) is not int or order not in (1, 2, 3):
        raise ValueError("order must be 1, 2, or 3")
    word_ids = tuple(word_ids)
    if BOS_ID in word_ids or EOS_ID in word_ids:
        raise ValueError("Word IDs must omit BOS and EOS")
    context_length = order - 1
    targets = (*word_ids, EOS_ID)
    padded = (BOS_ID,) * context_length + targets
    for index, target in enumerate(targets):
        yield padded[index : index + context_length], target


def summarize_preprocessing(data_dir, candidate_dir=None):
    """Measure both cutoffs with the same train and dev data, optionally saving them."""
    training = list(read_tokenized_sentences(data_dir / "en_ewt-ud-train.conllu"))
    candidates = {min_freq: build_vocabulary(training, min_freq) for min_freq in (1, 2)}
    validation = list(read_tokenized_sentences(data_dir / "en_ewt-ud-dev.conllu"))
    train_tokens = sum(map(len, training))
    validation_tokens = sum(map(len, validation))
    if validation_tokens == 0:
        raise ValueError("The validation split has no tokens")

    results = {}
    for min_freq, vocabulary in candidates.items():
        train_unknowns = sum(
            token not in vocabulary for sentence in training for token in sentence
        )
        validation_unknowns = sum(
            token not in vocabulary for sentence in validation for token in sentence
        )
        if candidate_dir is not None:
            path = candidate_dir / f"min_freq_{min_freq}" / "vocab.json"
            save_vocabulary(path, vocabulary, min_freq)
        results[f"min_freq_{min_freq}"] = {
            "retained_training_types": len(vocabulary) - len(SPECIAL_TOKENS),
            "vocabulary_size": len(vocabulary),
            "prediction_vocabulary_size": len(vocabulary) - 1,
            "training_unknown_tokens": train_unknowns,
            "validation_unknown_tokens": validation_unknowns,
            "validation_unknown_token_rate": validation_unknowns / validation_tokens,
        }

    return {
        "train_sentences": len(training),
        "train_tokens": train_tokens,
        "validation_sentences": len(validation),
        "validation_tokens": validation_tokens,
        "candidates": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--write-candidates", type=Path, metavar="DIRECTORY")
    args = parser.parse_args()
    report = summarize_preprocessing(args.data_dir, args.write_candidates)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
