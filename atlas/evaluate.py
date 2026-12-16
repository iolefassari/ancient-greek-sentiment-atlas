"""Check - which way of lemmatising is the most accurate?

    python -m atlas.evaluate --treebank data/treebank

Fifteen files of Gorman's prose treebank (65,000 words of Thucydides, Xenophon,
Lysias, Demosthenes, Aeschines, Aristotle, Polybius, Dionysius, Josephus and Appian)
are kept aside. Their text occurs in no other treebank: Stanza was not trained on it
and it is left out of the dictionary, so it is new to every method compared here.
Each word is written the way the cleaned corpus would write it, lemmatised, and
compared with the lemma the treebank gives it.

The configurations:

* as in 2025 - the acute accents are passed to Stanza as "oxia" code points, the
  encoding of the source pages, as in the September 2025 run;
* NFC - the same text in Unicode normal form, which is what Stanza was trained on;
* NFC + POS tagger - Stanza also tags the part of speech, which its lemmatiser uses;
* NFC + treebank dictionary - a word form that the treebanks lemmatise in one way is
  looked up, and only the other forms are left to Stanza;
* NFC + treebank dictionary + POS tagger.

Besides the share of correct lemmas, the table reports what matters most for the
sentiment analysis: how many of the words whose lemma is in the affective lexicon
are recognised, and how many words are matched to a lexicon lemma by mistake.
"""

import argparse
import csv
import os

from .lexicon import build_maps, load_lexicon
from .treebanks import (
    corpus_form,
    fetch_repository,
    fetch_ud_perseus,
    form_lemma_dictionary,
    held_out_split,
    normalise,
    read_sentences,
)

DOUBLY_ENCODED = "άέήίόύώΐΰ"  # tonos code points (NFC) ...
AS_OXIA = "άέήίόύώΐΰ"  # ... and their oxia twins
TO_OXIA = str.maketrans(DOUBLY_ENCODED, AS_OXIA)


def held_out_sentences(files):
    """Return the held-out sentences as lists of (corpus form, treebank lemma, is_word)."""
    sentences = []
    for path in files:
        for sentence in read_sentences(path):
            words = [(corpus_form(form), lemma, is_word) for form, lemma, is_word in sentence]
            words = [word for word in words if word[0]]
            if words:
                sentences.append(words)
    return sentences


def stanza_lemmas(sentences, with_pos=False, as_oxia=False):
    """Lemmatise pre-tokenised sentences with Stanza; return one list of lemmas per sentence."""
    import stanza

    processors = "tokenize,pos,lemma" if with_pos else "tokenize,lemma"
    stanza.download("grc", verbose=False)
    nlp = stanza.Pipeline("grc", processors=processors, tokenize_pretokenized=True, verbose=False)
    tokens = [[form.translate(TO_OXIA) if as_oxia else form for form, _, _ in sentence]
              for sentence in sentences]
    lemmas = []
    for start in range(0, len(tokens), 200):
        document = nlp(tokens[start:start + 200])
        lemmas.extend([word.lemma or "" for word in sentence.words]
                      for sentence in document.sentences)
    return lemmas


def score(sentences, lemmas, lexicon_lemmas, dictionary=None):
    """Compare predicted lemmas with the treebank's; return the counts as a dict."""
    counts = {key: 0 for key in (
        "words", "correct", "doubly_encoded", "doubly_encoded_correct",
        "lexicon_words", "lexicon_found", "lexicon_false_matches", "looked_up",
    )}
    for sentence, predicted in zip(sentences, lemmas):
        if len(sentence) != len(predicted):
            continue  # cannot happen with pre-tokenised input; a guard, not a method
        for (form, expected, is_word), lemma in zip(sentence, predicted):
            if not is_word:
                continue
            if dictionary is not None and form in dictionary:
                lemma = dictionary[form]
                counts["looked_up"] += 1
            lemma = normalise(lemma)
            correct = lemma == expected
            counts["words"] += 1
            counts["correct"] += correct
            if any(letter in form for letter in DOUBLY_ENCODED):
                counts["doubly_encoded"] += 1
                counts["doubly_encoded_correct"] += correct
            if expected in lexicon_lemmas:
                counts["lexicon_words"] += 1
                counts["lexicon_found"] += correct
            elif lemma in lexicon_lemmas:
                counts["lexicon_false_matches"] += 1
    return counts


def percentage(part, whole):
    return round(100 * part / whole, 1) if whole else ""


def evaluate(treebank_dir, lexicon_path, out_dir, lemmatise=stanza_lemmas):
    agdt_files, _ = fetch_repository("agdt", treebank_dir)
    gorman_files, _ = fetch_repository("gorman", treebank_dir)
    dictionary_files, held_out_files = held_out_split(
        gorman_files, agdt_files, fetch_ud_perseus(treebank_dir))
    dictionary = form_lemma_dictionary(agdt_files + dictionary_files)
    sentences = held_out_sentences(held_out_files)
    lexicon_lemmas = set(build_maps(load_lexicon(lexicon_path))[0])

    as_in_2025 = lemmatise(sentences, with_pos=False, as_oxia=True)
    plain = lemmatise(sentences, with_pos=False)
    with_pos = lemmatise(sentences, with_pos=True)
    configurations = [
        ("as in 2025", as_in_2025, None),
        ("NFC", plain, None),
        ("NFC + POS tagger", with_pos, None),
        ("NFC + treebank dictionary", plain, dictionary),
        ("NFC + treebank dictionary + POS tagger", with_pos, dictionary),
    ]

    rows = []
    for name, lemmas, lookup in configurations:
        counts = score(sentences, lemmas, lexicon_lemmas, lookup)
        other = counts["words"] - counts["doubly_encoded"]
        rows.append([
            name, counts["words"],
            percentage(counts["correct"], counts["words"]),
            percentage(counts["doubly_encoded_correct"], counts["doubly_encoded"]),
            percentage(counts["correct"] - counts["doubly_encoded_correct"], other),
            percentage(counts["looked_up"], counts["words"]) if lookup is not None else "",
            counts["lexicon_words"],
            percentage(counts["lexicon_found"], counts["lexicon_words"]),
            counts["lexicon_false_matches"],
        ])

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "lemmatiser_evaluation.csv")
    with open(out_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "configuration", "words", "correct_pct", "correct_with_doubly_encoded_letter_pct",
            "correct_other_words_pct", "looked_up_pct", "lexicon_words",
            "lexicon_words_found_pct", "lexicon_false_matches",
        ])
        writer.writerows(rows)

    print(f"{len(held_out_files)} held-out files, {rows[0][1]:,} words, "
          f"{rows[0][6]:,} of them with a lemma of the affective lexicon")
    print(f"{'configuration':<42}{'correct':>9}{'with ά έ ή…':>13}{'other':>8}"
          f"{'lexicon words found':>21}{'false matches':>15}")
    for name, _, correct, doubly, other, _, _, found, false_matches in rows:
        print(f"{name:<42}{correct:>8}%{doubly:>12}%{other:>7}%{found:>20}%{false_matches:>15}")
    print(f"table written to {out_path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--treebank", default="data/treebank",
                        help="folder for the treebank files")
    parser.add_argument("--lexicon", default="lexicon/affective_lexicon.json")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    evaluate(args.treebank, args.lexicon, args.out)


if __name__ == "__main__":
    main()
