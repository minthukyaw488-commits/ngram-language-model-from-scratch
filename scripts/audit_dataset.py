"""Report aggregate counts and overlaps for the official UD English EWT splits."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from ngram_lm.conllu import COLUMNS, DATA_DIR, parse_sentences
from ngram_lm.preprocessing import normalize_sentence_text

SPLITS = ("train", "dev", "test")


def inspect_split(path):
    """Count rows and collect sentence keys used only to measure overlap."""
    data = path.read_bytes()
    summary = Counter()
    underscores = {
        kind: Counter(dict.fromkeys(COLUMNS, 0))
        for kind in ("word", "multiword_token", "empty_node")
    }
    keys = {
        name: Counter()
        for name in (
            "exact_text", "normalized_text", "word_forms", "sentence_id", "document_id"
        )
    }

    for metadata, rows in parse_sentences(data.decode("utf-8"), path.name):
        summary["sentences"] += 1
        forms = []
        merged_words = 0
        for kind, fields in rows:
            if kind == "multiword_token":
                start, end = map(int, fields[0].split("-"))
                merged_words += end - start
            elif kind == "word":
                forms.append(fields[1])
            summary[f"{kind}_rows"] += 1
            summary["blank_cells"] += fields.count("")
            for column, field in zip(COLUMNS, fields):
                if field == "_":
                    underscores[kind][column] += 1

        summary["surface_tokens"] += len(forms) - merged_words
        if forms:
            keys["word_forms"][tuple(forms)] += 1
        else:
            summary["sentences_without_word_rows"] += 1

        sentence_id = metadata.get("sent_id", "").strip()
        if sentence_id:
            keys["sentence_id"][sentence_id] += 1
        else:
            summary["sentences_without_id"] += 1

        sentence_text = metadata.get("text", "")
        if sentence_text.strip():
            keys["exact_text"][sentence_text] += 1
            keys["normalized_text"][normalize_sentence_text(sentence_text)] += 1
        else:
            summary["sentences_without_text"] += 1

        document_id = metadata.get("newdoc id", "").strip()
        if document_id:
            keys["document_id"][document_id] += 1

    stats = {
        name: summary[name]
        for name in (
            "sentences", "word_rows", "surface_tokens", "multiword_token_rows",
            "empty_node_rows", "blank_cells", "sentences_without_word_rows",
            "sentences_without_id", "sentences_without_text",
        )
    }
    stats["document_markers"] = keys["document_id"].total()
    stats["sha256"] = sha256(data).hexdigest()
    stats["underscore_cells_by_row_type"] = underscores
    stats["within_split_repeats"] = {
        name: {
            "repeated_keys": sum(count > 1 for count in counts.values()),
            "extra_occurrences": sum(count - 1 for count in counts.values()),
        }
        for name, counts in keys.items()
    }
    return stats, keys


def measure_overlap(left, right):
    """Count shared keys and the occurrences each split contributes."""
    overlap = {}
    for name, left_counts in left.items():
        right_counts = right[name]
        shared = left_counts.keys() & right_counts.keys()
        overlap[name] = {
            "shared_keys": len(shared),
            "left_occurrences": sum(left_counts[key] for key in shared),
            "right_occurrences": sum(right_counts[key] for key in shared),
        }
        if name == "word_forms":
            overlap[name]["shared_keys_with_at_least_five_word_rows"] = sum(
                len(key) >= 5 for key in shared
            )
    return overlap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    stats = {}
    keys = {}
    for split in SPLITS:
        path = args.data_dir / f"en_ewt-ud-{split}.conllu"
        stats[split], keys[split] = inspect_split(path)

    report = {
        "splits": stats,
        "cross_split_overlap": {
            f"{left}_vs_{right}": measure_overlap(keys[left], keys[right])
            for left, right in combinations(SPLITS, 2)
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
