"""The affective lexicon: loading and handling of polysemy.

The lexicon maps each emotion category to its lemmas and their scores (-1.0 to +1.0).
A lemma may sit in several categories, sometimes with opposite signs: αἰδώς is
admiration (+0.7), moderation (+0.6) and shame (-0.6). Nothing is thrown away:

* the *score* of a lemma is the mean of its scores (αἰδώς: +0.233);
* the *profile* of a lemma is the full list of its categories.
"""

import json
import unicodedata
from collections import defaultdict


def load_lexicon(path):
    """Return {category: {lemma: score}} from the JSON file."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def build_maps(lexicon):
    """Return ({lemma: mean score}, {lemma: [categories]})."""
    scores = defaultdict(list)
    profiles = defaultdict(list)
    for category, lemmas in lexicon.items():
        for lemma, score in lemmas.items():
            lemma = unicodedata.normalize("NFC", lemma)
            scores[lemma].append(score)
            profiles[lemma].append(category)
    mean_scores = {lemma: sum(values) / len(values) for lemma, values in scores.items()}
    return mean_scores, dict(profiles)
