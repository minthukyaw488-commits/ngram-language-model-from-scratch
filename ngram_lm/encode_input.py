"""Encode example sentences or check raw-text tokenization against annotations."""

import argparse
import json
from pathlib import Path
import re

from ngram_lm.preprocessing import (
    SPECIAL_TOKENS,
    encode_words,
    load_vocabulary,
    prediction_events,
    read_annotated_sentences,
    read_tokenized_sentences,
)


RAW_TOKEN = re.compile(r"[0-9]+(?:[.,][0-9]+)+|\.{2,}|[^\W_]+(?:['’][^\W_]+)*|[^\s]")
FINAL_CLITIC = re.compile(r"(n['’]t|['’](?:s|m|re|ve|ll|d))$", re.IGNORECASE)


def tokenize_text(text):
    """Apply simple English UD-style word rules to one caller-delimited sentence."""
    if "\n" in text or "\r" in text:
        raise ValueError("Provide one raw sentence on one line")
    if any(token in text for token in SPECIAL_TOKENS):
        raise ValueError("Reserved token in raw text")

    tokens = []
    for word in RAW_TOKEN.findall(text):
        if word.lower() == "cannot":
            tokens.extend((word[:3], word[3:]))
            continue
        # Work from the right so a word such as "wouldn't've" can split twice.
        suffixes = []
        match = FINAL_CLITIC.search(word)
        while match and match.start() > 0:
            suffixes.append(match.group())
            word = word[: match.start()]
            match = FINAL_CLITIC.search(word)
        tokens.append(word)
        tokens.extend(reversed(suffixes))
    if not tokens:
        raise ValueError("The raw sentence has no tokens")
    return tuple(tokens)


def measure_raw_agreement(path):
    """Count full sentence token sequences that match the CoNLL-U annotations."""
    sentences = 0
    exact_matches = 0
    for metadata, tokens in read_annotated_sentences(path):
        if not metadata.get("text"):
            raise ValueError(f"Missing # text in {path}")
        sentences += 1
        exact_matches += tokenize_text(metadata["text"]) == tokens
    return {"sentences": sentences, "exact_matches": exact_matches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--text", metavar="SENTENCE")
    modes.add_argument("--conllu", type=Path, metavar="PATH")
    modes.add_argument("--check-validation", type=Path, metavar="DEV_CONLLU")
    parser.add_argument("--vocab", type=Path, metavar="VOCAB_JSON")
    args = parser.parse_args()

    if args.check_validation is not None:
        print(json.dumps(measure_raw_agreement(args.check_validation), indent=2))
        return
    if args.vocab is None:
        parser.error("--vocab is required to encode a sentence")

    token_to_id = load_vocabulary(args.vocab)
    if args.text is not None:
        sentences = [tokenize_text(args.text)]
    else:
        sentences = read_tokenized_sentences(args.conllu)
    for tokens in sentences:
        word_ids = encode_words(tokens, token_to_id)
        target_ids = [target for _, target in prediction_events(word_ids, order=1)]
        result = {"tokens": tokens, "word_ids": word_ids, "target_ids": target_ids}
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
