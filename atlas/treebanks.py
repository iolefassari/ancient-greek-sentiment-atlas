"""Hand-annotated Greek treebanks: the yardstick for the lemmatiser.

In a treebank every word of a text carries the lemma a philologist assigned to it.
Three open treebanks are used here, none of them redistributed in this repository:

* the Perseus treebank of Universal Dependencies (UD), which Stanza's Ancient Greek
  models are trained on (CC BY-NC-SA 2.5);
* the Ancient Greek Dependency Treebank 2.1 of the Perseus Digital Library
  (Homer, Hesiod, tragedy, some prose; CC BY-SA 3.0);
* Vanessa Gorman's treebank of Greek prose (historians, orators, Athenaeus;
  CC BY-SA 4.0).

    python -m atlas.treebanks --out data/treebank

downloads them (git is required) and writes `form_lemma.tsv`: for every word form
that the last two treebanks lemmatise in one way, or in one way at least 95 times
out of 100, the form and that lemma. Forms are stored as the cleaning step of this
project would leave them (lower case, no elision mark), so that they can be looked
up in the corpus.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import unicodedata
import urllib.request
import xml.etree.ElementTree as ElementTree
from collections import Counter, defaultdict

from .cleaning import clean_text

UD_PERSEUS_URL = "https://raw.githubusercontent.com/UniversalDependencies/UD_Ancient_Greek-Perseus/master/"
UD_PERSEUS_FILES = {
    "train": "grc_perseus-ud-train.conllu",
    "dev": "grc_perseus-ud-dev.conllu",
    "test": "grc_perseus-ud-test.conllu",
}
REPOSITORIES = {
    "agdt": ("https://github.com/PerseusDL/treebank_data.git", "v2.1/Greek/texts"),
    "gorman": ("https://github.com/perseids-publications/gorman-trees.git", "public/xml"),
}
HOMONYM_NUMBER = re.compile(r"\d+$")  # λέγω1, λέγω2 -> λέγω
ELISION_MARKS = re.compile("[\u1fbd\u1fbf\u02bc\u2019]")  # δι᾽ -> δι, as in the corpus
HELD_OUT_EVERY = 5  # one in five of the eligible Gorman files is kept aside as a test
MIN_SENTENCE = 6  # shorter sentences recur by chance and say nothing about shared text


def normalise(text):
    """Composed Unicode form (NFC) and lower case: how forms and lemmas are compared."""
    return unicodedata.normalize("NFC", text).lower()


def corpus_form(form):
    """Return a treebank word as it would look in the cleaned corpus ("" if nothing is left).

    The source pages mark elision with an apostrophe, which the cleaning step removes,
    so δι᾽ is δι in the corpus. A word the cleaner would split in two is not usable.
    """
    cleaned = ELISION_MARKS.sub("", clean_text(form))
    return "" if " " in cleaned else cleaned


# ---- download -----------------------------------------------------------------------

def fetch_ud_perseus(folder):
    """Download the three UD Perseus files unless present; return {part: path}."""
    os.makedirs(folder, exist_ok=True)
    paths = {}
    for part, filename in UD_PERSEUS_FILES.items():
        paths[part] = os.path.join(folder, filename)
        if not os.path.exists(paths[part]):
            print(f"downloading {filename}")
            urllib.request.urlretrieve(UD_PERSEUS_URL + filename, paths[part])
    return paths


def run_git(*arguments):
    """Run a git command quietly and return what it printed."""
    return subprocess.run(["git", *arguments], check=True, capture_output=True, text=True).stdout


def fetch_repository(name, folder):
    """Clone the part of a treebank repository that holds the Greek files.

    Returns the list of XML files and the commit they come from.
    """
    url, subfolder = REPOSITORIES[name]
    target = os.path.join(folder, name)
    if not os.path.isdir(os.path.join(target, subfolder)):
        print(f"downloading the {name} treebank")
        run_git("clone", "--quiet", "--depth", "1", "--filter=blob:none", "--sparse", url, target)
        run_git("-C", target, "sparse-checkout", "set", subfolder)
    files = sorted(
        os.path.join(target, subfolder, filename)
        for filename in os.listdir(os.path.join(target, subfolder)) if filename.endswith(".xml")
    )
    return files, run_git("-C", target, "rev-parse", "HEAD").strip()


def held_out_split(gorman_files, other_files, ud_paths):
    """Return (Gorman files for the dictionary, Gorman files held out as a test).

    The treebanks overlap: Gorman's annotation of Herodotus 1 or Thucydides 1 is also
    part of the Perseus treebank, and a few passages exist in two versions. A file is
    eligible as a test only if none of its sentences occurs anywhere else, so that
    neither the dictionary nor Stanza has seen its text.
    """
    elsewhere = set()
    for path in other_files:
        elsewhere.update(sentence_keys(read_sentences(path)))
    for path in ud_paths.values():
        elsewhere.update(sentence_keys(read_conllu_sentences(path)))

    keys_of = {path: sentence_keys(read_sentences(path)) for path in gorman_files}
    files_with = Counter(key for keys in keys_of.values() for key in set(keys))
    eligible = [
        path for path in gorman_files
        if not any(key in elsewhere or files_with[key] > 1 for key in keys_of[path])
    ]
    held_out = eligible[::HELD_OUT_EVERY]
    return [path for path in gorman_files if path not in held_out], held_out


# ---- reading ------------------------------------------------------------------------

def read_conllu(path):
    """Yield (form, lemma) for every word of a UD file, punctuation excluded."""
    for sentence in read_conllu_sentences(path):
        for form, lemma, _ in sentence:
            yield normalise(form), lemma


def read_conllu_sentences(path):
    """Yield the sentences of a UD file as lists of (form, lemma, True), words only."""
    sentence = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) > 3 and fields[0].isdigit():
                if fields[3] != "PUNCT":
                    sentence.append((fields[1], normalise(fields[2]), True))
            elif not line.strip() and sentence:
                yield sentence
                sentence = []
    if sentence:
        yield sentence


def sentence_keys(sentences):
    """Return one key per sentence of `MIN_SENTENCE` words or more: its words in order."""
    keys = []
    for sentence in sentences:
        words = tuple(normalise(form) for form, _, is_word in sentence if is_word)
        if len(words) >= MIN_SENTENCE:
            keys.append(words)
    return keys


def read_sentences(path):
    """Yield the sentences of a Perseus-style XML file as lists of (form, lemma, is_word).

    `is_word` is False for punctuation and for tokens without a lemma, which stay in the
    sentence (the lemmatiser should see them) and are left out of every count.
    """
    for _, element in ElementTree.iterparse(path):
        if element.tag != "sentence":
            continue
        sentence = []
        for word in element.iter("word"):
            form = (word.get("form") or "").strip()
            lemma = HOMONYM_NUMBER.sub("", normalise(word.get("lemma") or ""))
            if not form or word.get("insertion_id"):
                continue  # an elided word supplied by the annotator: not in the text
            is_word = bool(lemma) and not (word.get("postag") or "u").startswith("u")
            sentence.append((form, lemma, is_word))
        if sentence:
            yield sentence
        element.clear()


# ---- the dictionary -----------------------------------------------------------------

def form_lemma_dictionary(files, min_share=0.95):
    """Return {form: lemma} for the forms lemmatised in one way in `min_share` of cases."""
    lemmas_of = defaultdict(Counter)
    for path in files:
        for sentence in read_sentences(path):
            for form, lemma, is_word in sentence:
                form = corpus_form(form)
                if is_word and form:
                    lemmas_of[form][lemma] += 1
    dictionary = {}
    for form, counts in lemmas_of.items():
        lemma, occurrences = counts.most_common(1)[0]
        if occurrences >= min_share * sum(counts.values()):
            dictionary[form] = lemma
    return dictionary


def save_dictionary(dictionary, path):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["form", "lemma"])
        writer.writerows(sorted(dictionary.items()))


def load_dictionary(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return {row["form"]: row["lemma"] for row in csv.DictReader(handle, delimiter="\t")}


def build(folder, min_share=0.95):
    """Download the treebanks and write the form-to-lemma dictionary; return its path."""
    agdt_files, agdt_commit = fetch_repository("agdt", folder)
    gorman_files, gorman_commit = fetch_repository("gorman", folder)
    dictionary = form_lemma_dictionary(agdt_files + gorman_files, min_share)
    path = os.path.join(folder, "form_lemma.tsv")
    save_dictionary(dictionary, path)
    with open(os.path.join(folder, "form_lemma_sources.json"), "w", encoding="utf-8") as handle:
        json.dump({
            "agdt": {"repository": REPOSITORIES["agdt"][0], "commit": agdt_commit,
                     "files": len(agdt_files)},
            "gorman": {"repository": REPOSITORIES["gorman"][0], "commit": gorman_commit,
                       "files": len(gorman_files)},
            "min_share": min_share,
            "forms": len(dictionary),
        }, handle, indent=2)
    print(f"{len(dictionary):,} forms written to {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="data/treebank")
    parser.add_argument("--min-share", type=float, default=0.95,
                        help="how often a form must have the same lemma to enter the dictionary")
    args = parser.parse_args()
    build(args.out, args.min_share)


if __name__ == "__main__":
    main()
