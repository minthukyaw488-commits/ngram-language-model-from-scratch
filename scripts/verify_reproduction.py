"""Compare a local rebuild with the archived experiment fingerprints."""

import argparse
from pathlib import Path

from ngram_lm.experiment import FINGERPRINT_NAME, file_hash, fingerprints, read_json
from ngram_lm.paths import PROJECT_DIR, REPLAY_RESULTS
from scripts.evaluate_test import CODE_FILES


ARCHIVE = PROJECT_DIR / "results"
RESULTS = (
    "demo_predictions.csv",
    "final_test_config.json",
    "test_context_groups.csv",
    "test_official.csv",
    "test_primary.csv",
    "test_summary.json",
    "validation_context_groups.csv",
    "validation_summary.json",
    "validation_sweep.csv",
    "validation_test_comparison.csv",
)


def check(path, expected):
    """Fail on a missing file or a fingerprint mismatch."""
    actual = file_hash(path)
    if actual != expected:
        raise SystemExit(f"SHA-256 mismatch for {path.name}: {actual}")
    print(f"{path.name}: {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=REPLAY_RESULTS)
    args = parser.parse_args()
    archived_lock = read_json(ARCHIVE / FINGERPRINT_NAME)
    for name, expected in archived_lock["model_input_sha256"].items():
        check(PROJECT_DIR / name, expected)
    for name in RESULTS:
        check(args.results_dir / name, file_hash(ARCHIVE / name))

    # The historical manifest records the original flat source tree.
    # A replay must retain all input hashes and lock the currently executed source.
    expected_lock = {
        **archived_lock,
        "evaluation_code_sha256": fingerprints(PROJECT_DIR, CODE_FILES),
    }
    if read_json(args.results_dir / FINGERPRINT_NAME) != expected_lock:
        raise SystemExit("Replay lock does not match archived inputs and current evaluation source")
    print(f"{FINGERPRINT_NAME}: frozen input and current source hashes verified")


if __name__ == "__main__":
    main()
