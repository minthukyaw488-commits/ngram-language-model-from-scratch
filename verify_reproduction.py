"""Compare a local rebuild with the archived experiment fingerprints."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "results"
RESULTS = (
    "demo_predictions.csv",
    "final_test_config.json",
    "final_test_fingerprints.json",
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
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"SHA-256 mismatch for {path.name}: {actual}")
    print(f"{path.name}: {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / ".repro" / "results")
    args = parser.parse_args()
    lock = json.loads((ARCHIVE / "final_test_fingerprints.json").read_text(encoding="utf-8"))
    for name, expected in lock["model_input_sha256"].items():
        check(ROOT / name, expected)
    for name in RESULTS:
        check(args.results_dir / name, sha256((ARCHIVE / name).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
