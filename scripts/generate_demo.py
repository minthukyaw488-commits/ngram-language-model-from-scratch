"""Export qualitative predictions from the same interface used by Streamlit."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from ngram_lm.experiment import APPROVED_ALPHA
from ngram_lm.paths import REPLAY_RESULTS
from ngram_lm.prediction import DEMO_PREFIXES, Predictor
from scripts.validate import write_csv


def demo_rows(predictor):
    for text in DEMO_PREFIXES:
        result = predictor.predict(text)
        for model in result.predictions:
            yield {
                "original_text": text,
                "tokenized_input": json.dumps(result.tokens, ensure_ascii=False),
                "mapped_tokens": json.dumps(result.mapped_tokens, ensure_ascii=False),
                "model": model.model, "model_order": model.order, "alpha": APPROVED_ALPHA,
                "model_context": json.dumps(model.context, ensure_ascii=False),
                "context_frequency": model.context_frequency, "unseen_context": model.unseen_context,
                "top5_predictions": json.dumps([asdict(candidate) for candidate in model.candidates], ensure_ascii=False),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPLAY_RESULTS / "demo_predictions.csv")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, list(demo_rows(Predictor.load())))


if __name__ == "__main__":
    main()
