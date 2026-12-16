"""Check - how far can the lemmas be trusted?

    python -m atlas.audit --clean data/clean --lemmatized data/lemmatized

Stanza's Ancient Greek lemmatiser is trained on the Perseus treebank of Universal
Dependencies, where every word carries a lemma assigned by a philologist. For a word
form that has one and the same lemma throughout the treebank we therefore know what
the lemmatiser should answer. The script lines the cleaned corpus up with the
lemmatised one, word by word, and counts how often Stanza's lemma is the treebank's.

Two kinds of forms are kept apart:

* forms that occur in the training part of the treebank, which Stanza can look up;
* forms that occur only in the development and test parts, which it has to work out.

The words are also split by whether they contain one of the nine letters that
Unicode encodes twice (ά έ ή ί ό ύ ώ ΐ ΰ, as "tonos" or as "oxia"), because a
lemmatiser that receives the encoding it was not trained on fails on exactly those.

The treebank is downloaded on first use and is not part of this repository.
"""

import argparse
import csv
import os
import unicodedata
from collections import Counter, defaultdict

from .analyze import genre_folders, read_genre_labels, text_files
from .treebanks import fetch_ud_perseus, normalise, read_conllu

PUNCTUATION = {".", ",", ";", "·"}
DOUBLY_ENCODED = set("άέήίόύώΐΰ")  # the tonos code points, as in NFC text
ACCENTS = {"̀", "́", "͂"}  # grave, acute, circumflex
ACCENTED = {
    chr(code) for code in range(0x0370, 0x2000)
    if ACCENTS & set(unicodedata.normalize("NFD", chr(code)))
}
GROUPS = ("all words", "with ά έ ή ί ό ύ ώ ΐ ΰ", "other words")


def read_treebank(paths):
    """Return ({form: lemma} for forms with a single lemma, {forms of the training part})."""
    lemmas_of = defaultdict(set)
    in_training = set()
    for part, path in paths.items():
        for form, lemma in read_conllu(path):
            lemmas_of[form].add(lemma)
            if part == "train":
                in_training.add(form)
    reference = {form: next(iter(lemmas)) for form, lemmas in lemmas_of.items() if len(lemmas) == 1}
    return reference, in_training


def segments(tokens):
    """Split a list of tokens at punctuation marks; the marks themselves are dropped."""
    current, result = [], []
    for token in tokens:
        if token in PUNCTUATION:
            result.append(current)
            current = []
        else:
            current.append(token)
    result.append(current)
    return result


def align(words, lemmas, look_ahead=6, run=4):
    """Pair each stretch of words with its stretch of lemmas.

    Both texts are cut at punctuation. Stanza occasionally splits a token, so a stretch
    of words and its lemmas can differ in length: such a pair is skipped, and the two
    lists are brought back in step at the next point where `run` consecutive stretches
    have equal lengths again.
    """
    i = j = 0
    while i < len(words) and j < len(lemmas):
        if len(words[i]) == len(lemmas[j]):
            yield words[i], lemmas[j]
            i += 1
            j += 1
            continue
        step = (1, 1)
        for total in range(1, 2 * look_ahead + 1):
            candidates = [
                (di, total - di) for di in range(0, min(look_ahead, total) + 1)
                if total - di <= look_ahead
            ]
            in_step = [
                (di, dj) for di, dj in candidates
                if all(
                    i + di + k < len(words) and j + dj + k < len(lemmas)
                    and len(words[i + di + k]) == len(lemmas[j + dj + k])
                    for k in range(run)
                )
            ]
            if in_step:
                step = in_step[0]
                break
        i += step[0]
        j += step[1]


def audit_file(clean_path, lemmatized_path, reference, in_training):
    """Return {group: Counter} for one author file."""
    with open(clean_path, encoding="utf-8") as handle:
        words = segments(normalise(handle.read()).split())
    with open(lemmatized_path, encoding="utf-8") as handle:
        lemmas = segments(normalise(handle.read()).split())

    counts = {group: Counter() for group in GROUPS}
    counts["all words"]["words"] = sum(len(stretch) for stretch in words)
    for word_stretch, lemma_stretch in align(words, lemmas):
        for word, lemma in zip(word_stretch, lemma_stretch):
            group = GROUPS[1] if DOUBLY_ENCODED.intersection(word) else GROUPS[2]
            expected = reference.get(word)
            for key in ("all words", group):
                tally = counts[key]
                tally["aligned"] += 1
                if sum(character in ACCENTED for character in lemma) >= 2:
                    tally["malformed"] += 1
                if expected is not None:
                    part = "training" if word in in_training else "held_out"
                    tally[part] += 1
                    tally[part + "_agree"] += lemma == expected
    return counts


def percentage(part, whole):
    return round(100 * part / whole, 1) if whole else ""


def audit(clean_dir, lemmatized_dir, treebank_dir, out_dir, genres_csv=None):
    reference, in_training = read_treebank(fetch_ud_perseus(treebank_dir))
    labels = read_genre_labels(genres_csv)
    corpus = {group: Counter() for group in GROUPS}
    by_genre = {}
    for genre in genre_folders(lemmatized_dir):
        by_genre[genre] = {group: Counter() for group in GROUPS}
        for filename in text_files(os.path.join(lemmatized_dir, genre)):
            clean_path = os.path.join(clean_dir, genre, filename)
            if not os.path.exists(clean_path):
                continue
            counts = audit_file(clean_path, os.path.join(lemmatized_dir, genre, filename),
                                reference, in_training)
            for group in GROUPS:
                by_genre[genre][group].update(counts[group])
                corpus[group].update(counts[group])

    def row(scope, label, group, tally):
        return [
            scope, label, group, tally["aligned"],
            tally["training"], percentage(tally["training_agree"], tally["training"]),
            tally["held_out"], percentage(tally["held_out_agree"], tally["held_out"]),
            percentage(tally["malformed"], tally["aligned"]),
        ]

    rows = [row("whole corpus", "Whole corpus", group, corpus[group]) for group in GROUPS]
    rows += [
        row(genre, labels.get(genre, genre), "all words", counts["all words"])
        for genre, counts in by_genre.items()
    ]
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "lemmatiser_audit.csv")
    with open(out_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "scope", "scope_en", "words", "words_aligned",
            "forms_in_training_part", "agreement_training_pct",
            "forms_held_out", "agreement_held_out_pct", "lemmas_with_two_accents_pct",
        ])
        writer.writerows(rows)

    total = corpus["all words"]
    print(f"words lined up with their lemma: {total['aligned']:,} of {total['words']:,}")
    print(f"{'':<26}{'share':>7}{'looked up':>12}{'agree':>8}{'worked out':>12}{'agree':>8}"
          f"{'two accents':>13}")
    for group in GROUPS:
        tally = corpus[group]
        share = percentage(tally["aligned"], total["aligned"])
        print(f"{group:<26}{share:>6}%{tally['training']:>12,}"
              f"{percentage(tally['training_agree'], tally['training']):>7}%"
              f"{tally['held_out']:>12,}"
              f"{percentage(tally['held_out_agree'], tally['held_out']):>7}%"
              f"{percentage(tally['malformed'], tally['aligned']):>12}%")
    print(f"table written to {out_path}")
    return corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--clean", default="data/clean")
    parser.add_argument("--lemmatized", default="data/lemmatized")
    parser.add_argument("--treebank", default="data/treebank",
                        help="folder for the Perseus treebank files")
    parser.add_argument("--genres", default="corpus/genres.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    audit(args.clean, args.lemmatized, args.treebank, args.out, args.genres)


if __name__ == "__main__":
    main()
