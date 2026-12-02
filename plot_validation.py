"""Render publication figures from the saved Stage 6 measurements."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter


DEFAULT_RESULTS = Path(__file__).resolve().parent / "results"
MODELS = ("Unigram", "Bigram", "Trigram")
COLORS = dict(zip(MODELS, ("#345478", "#087C83", "#BC5328"), strict=True))
MARKERS = dict(zip(MODELS, ("o", "s", "^"), strict=True))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def axes(title, ylabel, xlabel=None, *, size=(8.1, 4.7)):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.set_title(title, loc="left", pad=14, weight="bold")
    ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#DFE4EA", linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, destination, name):
    fig.savefig(destination / f"{name}.svg", metadata={"Date": None})
    fig.savefig(destination / f"{name}.png", dpi=300)
    plt.close(fig)


def baseline_figure(summary, destination):
    fig, ax = axes("Primary validation perplexity at α = 0.1", "Perplexity (lower is better)")
    rows = summary["baseline"]
    values = [row["perplexity"] for row in rows]
    bars = ax.bar(MODELS, values, color=[COLORS[model] for model in MODELS], width=0.55)
    ax.bar_label(bars, labels=[f"{value:,.2f}" for value in values], padding=5, fontsize=11)
    ax.set_ylim(0, max(values) * 1.15)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    save(fig, destination, "01_baseline_perplexity")


def sensitivity_figure(summary, sweep, destination):
    fig, ax = axes("Validation perplexity across smoothing strengths", "Perplexity (log scale)", "Add-alpha coefficient α (log scale)")
    for model in MODELS:
        rows = [row for row in sweep if row["model"] == model]
        ax.plot([float(row["alpha"]) for row in rows], [float(row["perplexity"]) for row in rows],
                color=COLORS[model], marker=MARKERS[model], label=model, linewidth=2.1)
    alphas = [row["alpha"] for row in summary["shared_alpha_selection"]]
    selected = summary["selected_shared_alpha"]
    ax.axvline(selected, color="#586373", linestyle="--", linewidth=1.2, label=f"Shared α = {selected:g}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(alphas, labels=[f"{alpha:g}" for alpha in alphas])
    ax.set_yticks([300, 500, 1000, 2000, 4000])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.minorticks_off()
    ax.legend(frameon=False, loc="upper left", ncols=2)
    save(fig, destination, "02_smoothing_sensitivity")


def unseen_figure(summary, destination):
    fig, ax = axes("Unseen events on primary validation", "Share of validation targets")
    rows = summary["baseline"]
    for offset, key, label, color in (
        (-0.19, "unseen_context_rate", "Unseen context", "#345478"),
        (0.19, "unseen_ngram_rate", "Unseen context–target pair", "#BC5328"),
    ):
        values = [row[key] for row in rows]
        bars = ax.bar([i + offset for i in range(3)], values, width=0.34, color=color, label=label)
        ax.bar_label(bars, labels=[f"{value:.1%}" for value in values], padding=3, fontsize=10)
    ax.set_xticks(range(3), labels=MODELS)
    ax.set_ylim(0, 0.78)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(frameon=False, loc="upper left")
    save(fig, destination, "03_validation_unseen_rates")


def frequency_figure(summary, destination):
    fig, ax = axes("Training frequency of observed Trigram contexts", "Number of contexts (log scale)", "Occurrences in training")
    histogram = {int(frequency): count for frequency, count in summary["trigram_training_context_histogram"].items()}
    bins = ((1, 1, "1"), (2, 2, "2"), (3, 5, "3–5"), (6, 10, "6–10"), (11, 20, "11–20"),
            (21, 50, "21–50"), (51, 100, "51–100"), (101, max(histogram), "101+"))
    values = [sum(count for frequency, count in histogram.items() if low <= frequency <= high)
              for low, high, _ in bins]
    indices = range(len(bins))
    ax.vlines(indices, 65, values, color="#A6B5C5", linewidth=2)
    ax.scatter(indices, values, color=COLORS["Trigram"], zorder=3, s=44)
    for i, value in enumerate(values):
        ax.annotate(f"{value:,}", (i, value), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=10)
    ax.set_yscale("log")
    ax.set_ylim(65, max(values) * 1.95)
    ax.set_xticks(indices, labels=[label for _, _, label in bins])
    ax.set_yticks([100, 1000, 10000, 100000])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.minorticks_off()
    save(fig, destination, "04_trigram_training_context_frequency")


def grouped_figure(summary, groups, destination):
    alpha = summary["selected_shared_alpha"]
    fig, ax = axes(f"Validation perplexity by training context frequency (α = {alpha:g})",
                   "Perplexity (log scale)", "Training occurrences of the reference context", size=(9.0, 5.0))
    labels = [row["context_frequency_group"] for row in groups if row["model"] == "Bigram"]
    for model, offset in (("Bigram", 8), ("Trigram", -15)):
        rows = [row for row in groups if row["model"] == model]
        values = [float(row["perplexity"]) if row["perplexity"] else float("nan") for row in rows]
        ax.plot(range(len(rows)), values, color=COLORS[model], marker=MARKERS[model], label=model, linewidth=2.1)
        for i, (row, value) in enumerate(zip(rows, values, strict=True)):
            if row["perplexity"]:
                label_offset = -offset if i == len(rows) - 1 else offset
                ax.annotate(f"{value:,.0f}", (i, value), xytext=(0, label_offset), textcoords="offset points",
                            ha="center", color=COLORS[model], fontsize=10)
    ax.set_xticks(range(len(labels)), labels=labels)
    ax.set_yscale("log")
    ax.set_ylim(155, 17000)
    ax.set_yticks([200, 500, 1000, 2000, 5000, 10000])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.minorticks_off()
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.02, 0.025, "Bigram has zero validation targets in the first two groups.",
            transform=ax.transAxes, color="#4A5565", fontsize=10)
    save(fig, destination, "05_perplexity_by_context_frequency")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    directory = args.results_dir
    summary = json.loads((directory / "validation_summary.json").read_text(encoding="utf-8"))
    sweep = read_csv(directory / "validation_sweep.csv")
    groups = read_csv(directory / "validation_context_groups.csv")
    destination = directory / "figures"
    destination.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 14,
                        "svg.fonttype": "none", "svg.hashsalt": "ngram-validation"})
    baseline_figure(summary, destination)
    sensitivity_figure(summary, sweep, destination)
    unseen_figure(summary, destination)
    frequency_figure(summary, destination)
    grouped_figure(summary, groups, destination)


if __name__ == "__main__":
    main()
