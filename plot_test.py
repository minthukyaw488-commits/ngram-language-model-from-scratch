"""Render Stage 7 figures from the frozen test and validation measurements."""

import argparse
from pathlib import Path

from plot_validation import COLORS, MARKERS, MODELS, axes, plt, read_csv, save
from matplotlib.ticker import FuncFormatter, PercentFormatter


DEFAULT_RESULTS = Path(__file__).resolve().parent / "results"
FORMAT_COUNT = FuncFormatter(lambda value, _: f"{value:,.0f}")


def primary_figure(rows, destination):
    alpha = float(rows[0]["alpha"])
    fig, ax = axes(f"Primary test perplexity at α = {alpha:g}", "Perplexity (lower is better)")
    values = [float(row["perplexity"]) for row in rows]
    bars = ax.bar(MODELS, values, color=[COLORS[model] for model in MODELS], width=0.55)
    ax.bar_label(bars, labels=[f"{value:,.2f}" for value in values], padding=5, fontsize=11)
    ax.set_ylim(0, max(values) * 1.15)
    ax.yaxis.set_major_formatter(FORMAT_COUNT)
    save(fig, destination, "06_test_primary_perplexity")


def paired_figure(rows, series, title, ylabel, destination, name, *, percentage=False):
    fig, ax = axes(title, ylabel)
    max_value = 0
    for offset, (key, label, color) in zip((-0.18, 0.18), series, strict=True):
        values = [float(row[key]) for row in rows]
        max_value = max(max_value, *values)
        bars = ax.bar([i + offset for i in range(len(rows))], values, width=0.32, color=color, label=label)
        labels = [f"{value:.1%}" if percentage else f"{value:,.2f}" for value in values]
        ax.bar_label(bars, labels=labels, padding=4, fontsize=10)
    ax.set_xticks(range(len(rows)), labels=[row["model"] for row in rows])
    ax.set_ylim(0, max_value * 1.21)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0) if percentage else FORMAT_COUNT)
    ax.legend(frameon=False, loc="upper left")
    save(fig, destination, name)


def grouped_figure(rows, destination):
    alpha = float(rows[0]["alpha"])
    fig, ax = axes(f"Primary test perplexity by training context frequency (α = {alpha:g})",
                   "Perplexity (log scale)", "Training occurrences of the reference context", size=(9.0, 5.0))
    labels = [row["context_frequency_group"] for row in rows if row["model"] == "Bigram"]
    for model, offset, final_offset in (("Bigram", 8, -15), ("Trigram", -15, 15)):
        groups = [row for row in rows if row["model"] == model]
        values = [float(row["perplexity"]) if row["perplexity"] else float("nan") for row in groups]
        ax.plot(range(len(groups)), values, color=COLORS[model], marker=MARKERS[model], label=model, linewidth=2.1)
        for i, (group, value) in enumerate(zip(groups, values, strict=True)):
            if group["perplexity"]:
                label_offset = final_offset if i == len(groups) - 1 else offset
                ax.annotate(f"{value:,.0f}", (i, value), xytext=(0, label_offset), textcoords="offset points",
                            ha="center", color=COLORS[model], fontsize=10)
    ax.set_xticks(range(len(labels)), labels=labels)
    ax.set_yscale("log")
    ax.set_ylim(155, 17000)
    ax.set_yticks([200, 500, 1000, 2000, 5000, 10000])
    ax.yaxis.set_major_formatter(FORMAT_COUNT)
    ax.minorticks_off()
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.02, 0.025, "Bigram has zero test targets in the first two groups.",
            transform=ax.transAxes, color="#4A5565", fontsize=10)
    save(fig, destination, "10_test_perplexity_by_context_frequency")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    directory = args.results_dir
    rows = read_csv(directory / "test_primary.csv")
    comparison = read_csv(directory / "validation_test_comparison.csv")
    groups = read_csv(directory / "test_context_groups.csv")
    destination = directory / "figures"
    destination.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 14,
                        "svg.fonttype": "none", "svg.hashsalt": "ngram-final-test"})
    primary_figure(rows, destination)
    paired_figure(
        comparison,
        (("validation_perplexity", "Primary validation", "#345478"),
         ("primary_test_perplexity", "Primary test", "#087C83")),
        "Perplexity on primary validation and test at shared α = 0.01",
        "Perplexity (lower is better)", destination, "07_validation_vs_test_perplexity",
    )
    paired_figure(
        rows,
        (("top1_accuracy", "Top-1", "#345478"), ("top5_accuracy", "Top-5", "#087C83")),
        "Prediction accuracy on primary test", "Share of test targets",
        destination, "08_test_top_k_accuracy", percentage=True,
    )
    paired_figure(
        rows,
        (("unseen_context_rate", "Unseen context", "#345478"),
         ("unseen_ngram_rate", "Unseen context–target pair", "#BC5328")),
        "Unseen events on primary test", "Share of test targets",
        destination, "09_test_unseen_rates", percentage=True,
    )
    grouped_figure(groups, destination)


if __name__ == "__main__":
    main()
