"""Step 2 - lemmatise the cleaned corpus with Stanza's Ancient Greek models.

    python -m atlas.lemmatize --clean data/clean --out data/lemmatized

The output mirrors the input: same genre folders, same file names, every word
replaced by its lemma. Files are processed in blocks of sentences to keep memory
use flat on long texts, and files that already exist in the output are skipped, so
an interrupted run can simply be started again.

Two things decide how good the lemmas are.

* Encoding. The text is brought to Unicode normal form NFC before it reaches Stanza.
  Stanza's models were trained on text whose acute accents use the "tonos" code
  points; a vowel stored as "oxia", the other code point for the same letter, is a
  character the model has never seen, and the lemma it returns is unreliable.
* Known forms. With `--dictionary`, a word form that hand-annotated treebanks
  lemmatise in one way gets that lemma, and only the remaining forms are left to
  Stanza (see `atlas/treebanks.py`). `--with-pos` adds Stanza's part-of-speech
  tagger, which its lemmatiser can use for the forms it has to work out.

`python -m atlas.evaluate` measures each of these choices on text the lemmatiser has
not seen.
"""

import argparse
import csv
import json
import os
import unicodedata

from tqdm.auto import tqdm

from .treebanks import ELISION_MARKS, load_dictionary

PUNCTUATION = {".", ",", ";", "·"}


def load_pipeline(with_pos=False):
    import stanza  # imported here so the other steps run without Stanza installed

    stanza.download("grc", verbose=False)
    processors = "tokenize,pos,lemma" if with_pos else "tokenize,lemma"
    return stanza.Pipeline("grc", processors=processors, verbose=False)


def lemmatize_file(nlp, source_path, batch_size=200, normalize=True, dictionary=None):
    """Return (lemmatised text, words, words looked up) for one file.

    The text has one sentence per line, as Stanza segments it.
    """
    with open(source_path, encoding="utf-8") as handle:
        lines = [line for line in handle.readlines() if line.strip()]

    sentences = []
    words = looked_up = 0
    for start in range(0, len(lines), batch_size):
        batch_text = "\n".join(lines[start:start + batch_size])
        if not batch_text.strip():
            continue
        if normalize:
            batch_text = unicodedata.normalize("NFC", batch_text)
        document = nlp(batch_text)
        for sentence in document.sentences:
            lemmas = []
            for word in sentence.words:
                lemma = word.lemma
                if word.text not in PUNCTUATION:
                    words += 1
                    if dictionary is not None:
                        known = dictionary.get(ELISION_MARKS.sub("", word.text))
                        if known is not None:
                            lemma = known
                            looked_up += 1
                if lemma is not None:
                    lemmas.append(lemma)
            sentences.append(" ".join(lemmas))
    return "\n".join(sentences), words, looked_up


def describe_run(nlp, normalize, batch_size, with_pos, dictionary_path):
    """What produced the lemmas: written next to them, so the run can be repeated."""
    import stanza

    models = {}
    try:
        for name, processor in nlp.processors.items():
            models[name] = os.path.basename(processor.config["model_path"])
    except (AttributeError, KeyError, TypeError):
        pass  # the record is a convenience; it must never stop a run
    return {
        "stanza_version": stanza.__version__,
        "language": "grc",
        "processors": "tokenize,pos,lemma" if with_pos else "tokenize,lemma",
        "models": models,
        "input_normalised_to_nfc": normalize,
        "treebank_dictionary": os.path.basename(dictionary_path) if dictionary_path else None,
        "sentences_per_block": batch_size,
    }


def lemmatize_corpus(clean_dir, out_dir, batch_size=200, normalize=True, only=None,
                     with_pos=False, dictionary_path=None):
    dictionary = load_dictionary(dictionary_path) if dictionary_path else None
    nlp = load_pipeline(with_pos)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "lemmatisation_info.json"), "w", encoding="utf-8") as handle:
        json.dump(describe_run(nlp, normalize, batch_size, with_pos, dictionary_path), handle,
                  indent=2)

    coverage_path = os.path.join(out_dir, "lemmatisation_coverage.csv")
    if not os.path.exists(coverage_path):
        with open(coverage_path, "w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerow(["genre", "file", "words", "words_looked_up"])

    genres = sorted(
        name for name in os.listdir(clean_dir)
        if os.path.isdir(os.path.join(clean_dir, name)) and (not only or name in only)
    )
    for genre in tqdm(genres, desc="Genres"):
        os.makedirs(os.path.join(out_dir, genre), exist_ok=True)
        files = sorted(f for f in os.listdir(os.path.join(clean_dir, genre)) if f.endswith(".txt"))
        for filename in tqdm(files, desc=genre, leave=False):
            out_path = os.path.join(out_dir, genre, filename)
            if os.path.exists(out_path):
                continue
            text, words, looked_up = lemmatize_file(
                nlp, os.path.join(clean_dir, genre, filename), batch_size, normalize, dictionary)
            # written under a temporary name first: a file that exists is always complete
            with open(out_path + ".part", "w", encoding="utf-8") as handle:
                handle.write(text)
            os.replace(out_path + ".part", out_path)
            with open(coverage_path, "a", encoding="utf-8", newline="") as handle:
                csv.writer(handle).writerow([genre, filename, words, looked_up])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--clean", default="data/clean")
    parser.add_argument("--out", default="data/lemmatized")
    parser.add_argument("--batch-size", type=int, default=200, help="sentences per block")
    parser.add_argument("--only", nargs="+", metavar="GENRE", help="genre folders to lemmatise")
    parser.add_argument("--dictionary", metavar="TSV",
                        help="form-to-lemma table written by `python -m atlas.treebanks`")
    parser.add_argument("--with-pos", action="store_true",
                        help="run Stanza's part-of-speech tagger before the lemmatiser")
    parser.add_argument(
        "--no-unicode-normalization", action="store_true",
        help="pass the text to Stanza as stored, as the September 2025 run did",
    )
    args = parser.parse_args()
    lemmatize_corpus(args.clean, args.out, batch_size=args.batch_size,
                     normalize=not args.no_unicode_normalization, only=args.only,
                     with_pos=args.with_pos, dictionary_path=args.dictionary)


if __name__ == "__main__":
    main()
