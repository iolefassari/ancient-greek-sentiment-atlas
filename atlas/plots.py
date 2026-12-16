"""Step 4 - figures from the result tables.

    python -m atlas.plots --results results

Reads `genre_summary.csv` and writes two charts to `results/figures/`:
the mean sentiment of each genre and its emotional density. If `robustness` has
written `genre_robustness.csv`, the first chart also shows each genre's 95%
confidence interval.
"""

import argparse
import csv
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#191919"
SECONDARY_INK = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
BLUE = "#257de0"  # positive scores, and the single hue of the density chart
RED = "#ec4647"  # negative scores


def read_summary(results_dir):
    with open(os.path.join(results_dir, "genre_summary.csv"), encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["words"] = int(row["words"])
        row["emotive_lemmas"] = int(row["emotive_lemmas"])
        row["emotional_density_pct"] = float(row["emotional_density_pct"])
        row["mean_sentiment"] = float(row["mean_sentiment"])
    return rows


def read_intervals(results_dir):
    """Return {genre: (low, high)} from genre_robustness.csv, or {} if it is missing."""
    path = os.path.join(results_dir, "genre_robustness.csv")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8", newline="") as handle:
        return {row["genre"]: (float(row["ci_low"]), float(row["ci_high"]))
                for row in csv.DictReader(handle)}


def new_chart(title, subtitle, n_rows):
    fig, ax = plt.subplots(figsize=(8.4, 0.3 * n_rows + 1.6))
    height = fig.get_figheight()
    fig.subplots_adjust(left=0.30, right=0.86, top=1 - 1.0 / height, bottom=0.65 / height)
    fig.text(0.02, 1 - 0.32 / fig.get_figheight(), title, fontsize=13, fontweight="bold", color=INK)
    fig.text(0.02, 1 - 0.62 / fig.get_figheight(), subtitle, fontsize=9.5, color=SECONDARY_INK)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, labelsize=9.5)
    ax.tick_params(axis="x", colors=SECONDARY_INK)
    ax.tick_params(axis="y", colors=INK)
    return fig, ax


def add_count_column(ax, rows, key, header):
    """Print one figure per row to the right of the bars, like a table column."""
    ax.text(1.17, 1.0, header, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.5, color=SECONDARY_INK)
    for position, row in enumerate(rows):
        ax.text(1.17, position, f"{row[key]:,}", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=9, color=SECONDARY_INK)


def plot_mean_sentiment(rows, path, intervals=None):
    """Bars, or dots with their confidence intervals when `intervals` is given."""
    rows = sorted(rows, key=lambda row: row["mean_sentiment"])
    values = [row["mean_sentiment"] for row in rows]
    colours = [BLUE if value >= 0 else RED for value in values]
    labels = [row["genre_en"] for row in rows]
    if intervals:
        subtitle = ("Mean lexicon score of the emotive lemmas found in each genre (dot), "
                    "with its 95% confidence interval (line)")
    else:
        subtitle = "Mean lexicon score of the emotive lemmas found in each genre, on a scale from -1 to +1"
    fig, ax = new_chart("Mean sentiment by literary genre", subtitle, len(rows))

    if intervals:
        lows = [intervals[row["genre"]][0] for row in rows]
        highs = [intervals[row["genre"]][1] for row in rows]
        ax.hlines(range(len(rows)), lows, highs, colors=colours, linewidth=2)
        ax.scatter(values, range(len(rows)), s=64, color=colours, zorder=3,
                   edgecolors="white", linewidths=1.5)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(labels)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        span = lows + highs
    else:
        ax.barh(labels, values, height=0.6, color=colours)
        span = values

    ax.axvline(0, color=BASELINE, linewidth=1)
    lowest = min(0, math.floor(min(span) * 10))  # in tenths, and always showing 0
    highest = max(0, math.ceil(max(span) * 10))
    ticks = [tenth / 10 for tenth in range(lowest, highest + 1)]
    ax.set_xlim(ticks[0] - 0.05, ticks[-1] + 0.05)
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0" if tick == 0 else f"{tick:+.1f}" for tick in ticks])
    ax.set_xlabel("Mean sentiment score", fontsize=9.5, color=SECONDARY_INK, labelpad=8)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    add_count_column(ax, rows, "emotive_lemmas", "emotive lemmas\nfound")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_emotional_density(rows, path):
    rows = sorted(rows, key=lambda row: row["emotional_density_pct"])
    values = [row["emotional_density_pct"] for row in rows]
    fig, ax = new_chart(
        "Emotional density by literary genre",
        "Emotive lemmas per 100 words of text",
        len(rows),
    )
    ax.barh([row["genre_en"] for row in rows], values, height=0.6, color=BLUE)
    ax.axvline(0, color=BASELINE, linewidth=1)
    ticks = [half / 2 for half in range(0, math.ceil(max(values) * 2) + 1)]
    ax.set_xlim(0, ticks[-1] + 0.1)
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0" if tick == 0 else f"{tick:.1f}" for tick in ticks])
    ax.set_xlabel("Emotive lemmas per 100 words", fontsize=9.5, color=SECONDARY_INK, labelpad=8)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    add_count_column(ax, rows, "words", "words\nin the genre")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    rows = read_summary(args.results)
    figures = os.path.join(args.results, "figures")
    os.makedirs(figures, exist_ok=True)
    plot_mean_sentiment(rows, os.path.join(figures, "mean_sentiment_by_genre.png"),
                        read_intervals(args.results))
    plot_emotional_density(rows, os.path.join(figures, "emotional_density_by_genre.png"))
    print(f"figures written to {figures}/")


if __name__ == "__main__":
    main()
