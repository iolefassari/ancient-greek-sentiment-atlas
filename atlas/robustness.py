"""Check - how far does each genre score depend on chance, on one author, on one word?

    python -m atlas.robustness --lemmatized data/lemmatized

A genre's mean sentiment is a single number computed from many occurrences, but
those occurrences are not independent: a passage repeats its words, an author has
habits, and one frequent lemma can carry a whole genre. For each genre the script
reports four things.

* A 95% confidence interval. The text of the genre is cut into blocks of about
  1,000 words of running text, and the blocks are resampled with replacement 2,000
  times (a block bootstrap). The interval is wide when the genre is short or uneven.
* The author-balanced mean: the mean of the author means, every author with at
  least 50 emotive occurrences counting the same. It differs from the genre mean
  when a large author pulls the genre one way.
* Leaving one author out: the genre mean is computed again without each author in
  turn; the table gives the lowest and the highest value and the author whose
  absence moves the mean most.
* The most influential lemma: the one whose removal moves the genre mean most.

A last test concerns the whole corpus. The most frequent lexicon lemmas are common
words with several senses, such as δύναμις and φίλος, and they weigh on every
genre. The genre means are computed again without the 3 and without the 10 most
frequent emotive lemmas of the corpus, and the ranking of the genres is compared with
the full one (Spearman's rank correlation).

It also writes the mean sentiment of every author file. Nothing here changes the
results of `analyze`; it says how much weight they can bear.
"""

import argparse
import csv
import os
import unicodedata
from collections import Counter

import numpy as np

from .analyze import TOKEN, author_name, genre_folders, read_genre_labels, text_files
from .lexicon import build_maps, load_lexicon

BLOCK_WORDS = 1000
RESAMPLES = 2000
MIN_AUTHOR_OCCURRENCES = 50
SEED = 2026
LEAVE_OUT_TOP = (3, 10)  # how many of the corpus's most frequent emotive lemmas to drop


def read_author(path, score_map, block_words=BLOCK_WORDS):
    """Return (Counter of lexicon lemmas, list of (score sum, occurrences) per block)."""
    with open(path, encoding="utf-8") as handle:
        return read_author_text(handle.read(), score_map, block_words)


def read_author_text(text, score_map, block_words=BLOCK_WORDS):
    """The same as `read_author`, for a text already read; blocks end at a line end."""
    lemmas = Counter()
    blocks = []
    size = total = found = 0
    for line in unicodedata.normalize("NFC", text).lower().splitlines():
        tokens = TOKEN.findall(line)
        for token in tokens:
            if token in score_map:
                lemmas[token] += 1
                total += score_map[token]
                found += 1
        size += len(tokens)
        if size >= block_words:
            blocks.append((total, found))
            size = total = found = 0
    if size:
        blocks.append((total, found))
    return lemmas, blocks


def mean_of(counts, score_map):
    occurrences = sum(counts.values())
    if not occurrences:
        return float("nan")
    return sum(score_map[lemma] * n for lemma, n in counts.items()) / occurrences


def bootstrap_interval(blocks, resamples=RESAMPLES, seed=SEED):
    """95% percentile interval of the mean, resampling blocks with replacement."""
    sums = np.array([block[0] for block in blocks], dtype=float)
    counts = np.array([block[1] for block in blocks], dtype=float)
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, resamples, 100):
        draws = rng.integers(0, len(blocks), size=(min(100, resamples - start), len(blocks)))
        found = counts[draws].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            means.append(sums[draws].sum(axis=1) / found)
    means = np.concatenate(means)
    means = means[~np.isnan(means)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def ranks(values):
    """Ranks from 1, ties sharing their average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for position in range(start, end + 1):
            result[order[position]] = (start + end) / 2 + 1
        start = end + 1
    return result


def spearman(first, second):
    """Spearman's rank correlation of two lists of numbers."""
    return float(np.corrcoef(ranks(first), ranks(second))[0, 1])


def genre_report(authors, score_map, min_author_occurrences=MIN_AUTHOR_OCCURRENCES):
    """`authors` maps author -> (Counter, blocks). Return one dict of figures."""
    total = Counter()
    blocks = []
    for counts, author_blocks in authors.values():
        total.update(counts)
        blocks.extend(author_blocks)
    occurrences = sum(total.values())
    mean = mean_of(total, score_map)
    low, high = bootstrap_interval(blocks)

    author_means = [
        mean_of(counts, score_map) for counts, _ in authors.values()
        if sum(counts.values()) >= min_author_occurrences
    ]
    balanced = float(np.mean(author_means)) if author_means else float("nan")

    without = []
    for author in authors:
        rest = total - authors[author][0]
        if sum(rest.values()):
            without.append((mean_of(rest, score_map), author))
    if without:
        moved = max(without, key=lambda item: abs(item[0] - mean))
        lowest, highest = min(without)[0], max(without)[0]
    else:  # a genre with one author: nothing to leave out
        moved, lowest, highest = (mean, ""), mean, mean

    weighted_sum = mean * occurrences
    lemma, shift, share = "", 0.0, 0.0
    for candidate, n in total.items():
        if n < occurrences:
            change = (weighted_sum - score_map[candidate] * n) / (occurrences - n) - mean
            if abs(change) > abs(shift):
                lemma, shift, share = candidate, change, n / occurrences

    return {
        "occurrences": occurrences, "blocks": len(blocks), "mean": mean,
        "ci_low": low, "ci_high": high,
        "author_balanced_mean": balanced, "authors_balanced": len(author_means),
        "authors": len(authors), "leave_one_out_min": lowest, "leave_one_out_max": highest,
        "author_moving_mean_most": moved[1], "mean_without_that_author": moved[0],
        "most_influential_lemma": lemma, "its_share_pct": 100 * share,
        "mean_without_that_lemma": mean + shift,
    }


def run(lemmatized_dir, lexicon_path, out_dir, genres_csv=None):
    score_map, _ = build_maps(load_lexicon(lexicon_path))
    labels = read_genre_labels(genres_csv)
    os.makedirs(out_dir, exist_ok=True)

    genres, author_rows = {}, []
    for genre in genre_folders(lemmatized_dir):
        folder = os.path.join(lemmatized_dir, genre)
        genres[genre] = {
            author_name(filename): read_author(os.path.join(folder, filename), score_map)
            for filename in text_files(folder)
        }
        for author, (counts, _) in genres[genre].items():
            author_rows.append([genre, labels.get(genre, genre), author, sum(counts.values()),
                                round(mean_of(counts, score_map), 4)])

    corpus = Counter()
    for authors in genres.values():
        for counts, _ in authors.values():
            corpus.update(counts)
    frequent = [lemma for lemma, _ in sorted(corpus.items(), key=lambda item: (-item[1], item[0]))]

    reports = {}
    for genre, authors in genres.items():
        reports[genre] = genre_report(authors, score_map)
        total = Counter()
        for counts, _ in authors.values():
            total.update(counts)
        for k in LEAVE_OUT_TOP:
            kept = Counter({lemma: n for lemma, n in total.items() if lemma not in frequent[:k]})
            reports[genre][f"mean_without_top{k}_corpus_lemmas"] = mean_of(kept, score_map)

    header = list(next(iter(reports.values())))
    genre_rows = [
        [genre, labels.get(genre, genre)] + [
            round(value, 4) if isinstance(value, float) else value for value in report.values()
        ]
        for genre, report in reports.items()
    ]
    with open(os.path.join(out_dir, "genre_robustness.csv"), "w", encoding="utf-8",
              newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["genre", "genre_en"] + header)
        writer.writerows(genre_rows)
    with open(os.path.join(out_dir, "author_summary.csv"), "w", encoding="utf-8",
              newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["genre", "genre_en", "author", "emotive_lemmas", "mean_sentiment"])
        writer.writerows(author_rows)

    print(f"{'genre':<34}{'mean':>7}{'95% interval':>18}{'balanced':>10}"
          f"{'one author out':>18}  most influential lemma")
    for genre, report in sorted(reports.items(), key=lambda item: -item[1]["mean"]):
        print(f"{labels.get(genre, genre):<34}{report['mean']:>+7.3f}"
              f"   [{report['ci_low']:+.3f}, {report['ci_high']:+.3f}]"
              f"{report['author_balanced_mean']:>+10.3f}"
              f"   [{report['leave_one_out_min']:+.3f}, {report['leave_one_out_max']:+.3f}]"
              f"  {report['most_influential_lemma']} ({report['its_share_pct']:.0f}%)"
              f" -> {report['mean_without_that_lemma']:+.3f}")
    full = [report["mean"] for report in reports.values()]
    for k in LEAVE_OUT_TOP:
        reduced = [report[f"mean_without_top{k}_corpus_lemmas"] for report in reports.values()]
        share = 100 * sum(corpus[lemma] for lemma in frequent[:k]) / sum(corpus.values())
        print(f"without the {k} most frequent emotive lemmas ({', '.join(frequent[:min(k, 3)])}"
              f"{'...' if k > 3 else ''}; {share:.1f}% of all matches): genre means change by "
              f"{min(r - f for r, f in zip(reduced, full)):+.3f} to "
              f"{max(r - f for r, f in zip(reduced, full)):+.3f}; "
              f"rank correlation with the full ranking {spearman(full, reduced):.2f}")
    print(f"tables written to {out_dir}/")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lemmatized", default="data/lemmatized")
    parser.add_argument("--lexicon", default="lexicon/affective_lexicon.json")
    parser.add_argument("--genres", default="corpus/genres.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    run(args.lemmatized, args.lexicon, args.out, args.genres)


if __name__ == "__main__":
    main()
