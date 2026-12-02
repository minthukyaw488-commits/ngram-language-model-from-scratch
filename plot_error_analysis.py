"""Plot paired Bigram and Trigram top-one outcomes from the saved CSV."""

import argparse
from pathlib import Path

from plot_validation import plt, read_csv, save


DEFAULT_RESULTS = Path(__file__).resolve().parent / "results"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    rows = read_csv(args.results_dir / "pairwise_prediction_comparison.csv")
    counts = {(r["bigram_top1_correct"] == "True", r["trigram_top1_correct"] == "True"):
              int(r["events"]) for r in rows}
    outcomes = (True, False)
    matrix = [[counts[b, t] for t in outcomes] for b in outcomes]
    total = sum(counts.values())

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                        "svg.fonttype": "none", "svg.hashsalt": "ngram-error-analysis"})
    fig, ax = plt.subplots(figsize=(6.8, 4.6), layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(counts.values()), aspect="auto")
    ax.set_title(f"Paired top-1 outcomes · {total:,} primary test targets", loc="left", pad=14, weight="bold")
    ax.set_xticks(range(2), labels=("Correct", "Incorrect"))
    ax.set_yticks(range(2), labels=("Correct", "Incorrect"))
    ax.set_xlabel("Trigram")
    ax.set_ylabel("Bigram")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            color = "white" if value > max(counts.values()) / 2 else "#18314D"
            ax.text(j, i - 0.09, f"{value:,}", ha="center", va="center", color=color,
                    fontsize=17, weight="bold")
            ax.text(j, i + 0.11, f"{value / total:.2%}", ha="center", va="center", color=color, fontsize=11)
    destination = args.results_dir / "figures"
    destination.mkdir(exist_ok=True)
    save(fig, destination, "11_bigram_trigram_paired_outcomes")


if __name__ == "__main__":
    main()
