"""Step 3 - sentiment analysis of the lemmatised corpus, genre by genre.

    python -m atlas.analyze --clean data/clean --lemmatized data/lemmatized

Two readings of every genre, meant to be used together:

* the "thermometer": one mean sentiment score per genre, the mean of the lexicon
  scores of all emotive lemmas found in it;
* the "map": the most frequent emotive lemmas of the genre, each with its full
  emotional profile (all the categories the lexicon files it under).

The script also reports how emotive each genre is (emotive lemmas per 100 words) and
how often each lemma and each emotion category occurs in the whole corpus. Results
are written as CSV files to the output folder.
"""

import argparse
import csv
import os
import re
import unicodedata
from collections import Counter

from .lexicon import build_maps, load_lexicon

GREEK_WORD = re.compile(r"[ΐά-ώἀ-ῼ]+")  # words of the cleaned corpus, punctuation excluded
GREEK_WORD_2025 = re.compile(r"[α-ώἀ-ῼς]+")  # as in 2025: ΐ ά έ ή ί ΰ stored as tonos break a word
TOKEN = re.compile(r"\b\w+\b")  # tokens of the lemmatised corpus


def genre_folders(root):
    """The genre folders of `root` that hold at least one text."""
    return sorted(name for name in os.listdir(root) if os.path.isdir(os.path.join(root, name))
                  and any(file.endswith(".txt") for file in os.listdir(os.path.join(root, name))))


def text_files(folder):
    return sorted(name for name in os.listdir(folder) if name.endswith(".txt"))


def author_name(filename):
    return os.path.splitext(filename)[0].replace("_pulito", "")


def read_genre_labels(csv_path):
    """Return {folder name: English label}; empty if the file is missing."""
    if not csv_path or not os.path.exists(csv_path):
        return {}
    with open(csv_path, encoding="utf-8", newline="") as handle:
        return {row["genre"]: row["genre_en"] for row in csv.DictReader(handle)}


def count_words(clean_dir, normalize=True):
    """Return {genre: {author: number of Greek words}} for the cleaned corpus."""
    counts = {}
    for genre in genre_folders(clean_dir):
        counts[genre] = {}
        for filename in text_files(os.path.join(clean_dir, genre)):
            with open(os.path.join(clean_dir, genre, filename), encoding="utf-8") as handle:
                text = handle.read()
            if normalize:
                words = GREEK_WORD.findall(unicodedata.normalize("NFC", text))
            else:
                words = GREEK_WORD_2025.findall(text)
            counts[genre][author_name(filename)] = len(words)
    return counts


def count_emotive_lemmas(genre_dir, score_map, normalize=True):
    """Return a Counter of the lexicon lemmas found in one genre folder.

    Unicode has two code points for a Greek vowel with an acute accent: "tonos"
    (U+03AC ά) and "oxia" (U+1F71 ά). They look the same but are different strings.
    The lexicon uses the first, the corpus mixes both, so the text is brought to the
    composed form (NFC) before the comparison; otherwise φόβος written with an oxia
    would never match the lexicon entry φόβος.
    """
    found = Counter()
    for filename in text_files(genre_dir):
        with open(os.path.join(genre_dir, filename), encoding="utf-8") as handle:
            text = handle.read()
        if normalize:
            text = unicodedata.normalize("NFC", text)
        tokens = TOKEN.findall(text.lower())
        found.update(token for token in tokens if token in score_map)
    return found


def mean_sentiment(lemma_counts, score_map):
    """Mean lexicon score over all emotive lemma occurrences (0 if there are none)."""
    occurrences = sum(lemma_counts.values())
    if occurrences == 0:
        return 0.0
    return sum(score_map[lemma] * n for lemma, n in lemma_counts.items()) / occurrences


def most_common(lemma_counts, n=None):
    """Like Counter.most_common, with ties broken alphabetically so runs are repeatable."""
    ranked = sorted(lemma_counts.items(), key=lambda item: (-item[1], item[0]))
    return ranked if n is None else ranked[:n]


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def run(clean_dir, lemmatized_dir, lexicon_path, out_dir, genres_csv=None, top_n=20,
        normalize=True):
    lexicon = load_lexicon(lexicon_path)
    score_map, profile_map = build_maps(lexicon)
    labels = read_genre_labels(genres_csv)
    os.makedirs(out_dir, exist_ok=True)

    words = count_words(clean_dir, normalize)
    emotive = {
        genre: count_emotive_lemmas(os.path.join(lemmatized_dir, genre), score_map, normalize)
        for genre in genre_folders(lemmatized_dir)
    }

    # Corpus composition: words per author.
    write_csv(
        os.path.join(out_dir, "corpus_stats.csv"),
        ["genre", "genre_en", "author", "words"],
        [
            [genre, labels.get(genre, genre), author, n]
            for genre, authors in words.items()
            for author, n in authors.items()
        ],
    )

    # Thermometer and emotional density, one row per genre.
    summary = []
    for genre, lemma_counts in emotive.items():
        total_words = sum(words.get(genre, {}).values())
        occurrences = sum(lemma_counts.values())
        density = 100 * occurrences / total_words if total_words else 0.0
        summary.append([
            genre, labels.get(genre, genre), len(words.get(genre, {})), total_words,
            occurrences, round(density, 3), round(mean_sentiment(lemma_counts, score_map), 4),
        ])
    write_csv(
        os.path.join(out_dir, "genre_summary.csv"),
        ["genre", "genre_en", "authors", "words", "emotive_lemmas",
         "emotional_density_pct", "mean_sentiment"],
        summary,
    )

    # Map: the most frequent emotive lemmas of each genre with their profiles.
    top_rows = []
    categories_in_top = Counter()
    for genre, lemma_counts in emotive.items():
        seen = set()
        for rank, (lemma, n) in enumerate(most_common(lemma_counts, top_n), start=1):
            top_rows.append([
                genre, labels.get(genre, genre), rank, lemma, n,
                round(score_map[lemma], 3), "|".join(profile_map[lemma]),
            ])
            seen.update(profile_map[lemma])
        categories_in_top.update(seen)
    write_csv(
        os.path.join(out_dir, "top_lemmas_by_genre.csv"),
        ["genre", "genre_en", "rank", "lemma", "occurrences", "score", "categories"],
        top_rows,
    )

    # Whole corpus: every emotive lemma, and every emotion category.
    corpus_counts = Counter()
    genres_per_lemma = Counter()
    for lemma_counts in emotive.values():
        corpus_counts.update(lemma_counts)
        genres_per_lemma.update(lemma_counts.keys())
    write_csv(
        os.path.join(out_dir, "emotive_lemma_frequencies.csv"),
        ["lemma", "occurrences", "genres", "score", "categories"],
        [
            [lemma, n, genres_per_lemma[lemma], round(score_map[lemma], 3),
             "|".join(profile_map[lemma])]
            for lemma, n in most_common(corpus_counts)
        ],
    )

    # A lemma filed under several categories counts towards each of them.
    category_counts = Counter()
    for lemma, n in corpus_counts.items():
        for category in profile_map[lemma]:
            category_counts[category] += n
    write_csv(
        os.path.join(out_dir, "category_frequencies.csv"),
        ["category", "lemmas_in_lexicon", "occurrences", "genres_with_category_in_top_lemmas"],
        [
            [category, len(lexicon[category]), category_counts[category],
             categories_in_top[category]]
            for category in sorted(lexicon, key=lambda c: (-category_counts[c], c))
        ],
    )

    print(f"{'genre':<32}{'words':>12}{'emotive':>9}{'density %':>11}{'mean':>9}")
    for genre, _, _, total_words, occurrences, density, mean in summary:
        print(f"{genre:<32}{total_words:>12,}{occurrences:>9,}{density:>11.3f}{mean:>+9.4f}")
    print(f"{'whole corpus':<32}{sum(row[3] for row in summary):>12,}"
          f"{sum(row[4] for row in summary):>9,}")
    print(f"results written to {out_dir}/")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--clean", default="data/clean")
    parser.add_argument("--lemmatized", default="data/lemmatized")
    parser.add_argument("--lexicon", default="lexicon/affective_lexicon.json")
    parser.add_argument("--genres", default="corpus/genres.csv")
    parser.add_argument("--out", default="results")
    parser.add_argument("--top", type=int, default=20, help="lemmas listed per genre")
    parser.add_argument(
        "--no-unicode-normalization", action="store_true",
        help="compare strings exactly as stored, as the September 2025 course report did",
    )
    args = parser.parse_args()
    run(args.clean, args.lemmatized, args.lexicon, args.out, args.genres, args.top,
        normalize=not args.no_unicode_normalization)


if __name__ == "__main__":
    main()
